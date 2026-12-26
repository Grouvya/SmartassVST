#pragma once

#include "AudioFeatures.h"
#include <algorithm>
#include <cmath>

namespace aiautopan
{

struct DrumTransientProtection
{
    bool buried = false;
    float transientPunchBoost = 0.0f; // [0..0.18]
    float snapEqBoostDb = 0.0f;       // [0..+1.5 dB]
    float minCompAttackMs = 0.0f;     // [0 or 18..28 ms]
};

// Cross-compares a drum anchor's level & transient punch against competing tracks to
// protect Kick/Snare impact when dense bass or midrange layers threaten to bury attacks.
template <typename TrackRange, typename TrackSnapshot>
inline DrumTransientProtection computeDrumTransientProtection(const TrackRange& tracks,
                                                              const TrackSnapshot& self) noexcept
{
    DrumTransientProtection out;
    if (!self.isActive || !std::isfinite(self.rmsDb) || self.rmsDb <= -48.0f)
        return out;
    const bool isKick = (self.role == InstrumentRole::Kick);
    const bool isSnare = (self.role == InstrumentRole::SnareClap);
    if (!isKick && !isSnare)
        return out;

    float maxCompetingRmsDb = -90.0f;
    for (const auto& t : tracks)
    {
        if (t.instanceId == self.instanceId || !t.isActive || !std::isfinite(t.rmsDb) || t.rmsDb <= -48.0f)
            continue;
        if (t.role == InstrumentRole::MasterBus)
            continue;
        if (isKick)
        {
            if (getRoleProfile(t.role).stemGroup == StemGroup::Bass)
                maxCompetingRmsDb = std::max(maxCompetingRmsDb, t.rmsDb);
        }
        else if (isSnare)
        {
            const auto grp = getRoleProfile(t.role).stemGroup;
            if (grp == StemGroup::Synths || grp == StemGroup::Vocals)
                maxCompetingRmsDb = std::max(maxCompetingRmsDb, t.rmsDb);
        }
    }

    if (maxCompetingRmsDb > self.rmsDb + 2.0f)
    {
        const float deficitDb = std::clamp(maxCompetingRmsDb - self.rmsDb - 2.0f, 0.0f, 8.0f);
        const float norm = deficitDb / 8.0f;
        out.buried = true;
        out.transientPunchBoost = 0.06f + 0.12f * norm;
        out.snapEqBoostDb = 0.5f + 1.0f * norm;
        out.minCompAttackMs = isKick ? (20.0f + 8.0f * norm) : (16.0f + 6.0f * norm);
    }
    return out;
}

struct DrumLayerSplitPlan
{
    bool hasLayerConflict = false;
    float highPassHz = 0.0f;         // Complementary HPF on secondary drum loop / top layer
    float lowPassHz = 20000.0f;      // Complementary LPF when sub-kick owns < 140 Hz
    bool punchPolarityCheck = false; // Flagged when two percussive layers clash in 80-250 Hz
};

// Assigns complementary spectral roles when overlapping drum layers (Kick + DrumLoop, Snare + Percussion) fire together.
template <typename TrackRange, typename TrackSnapshot>
inline DrumLayerSplitPlan computeDrumLayerSplit(const TrackRange& tracks,
                                                const TrackSnapshot& self) noexcept
{
    DrumLayerSplitPlan plan;
    if (!self.isActive || !std::isfinite(self.rmsDb) || self.rmsDb <= -48.0f)
        return plan;

    if (self.role == InstrumentRole::DrumLoop || self.role == InstrumentRole::Percussion)
    {
        bool hasDedicatedKick = false;
        bool hasDedicatedSnare = false;
        for (const auto& t : tracks)
        {
            if (t.instanceId == self.instanceId || !t.isActive || !std::isfinite(t.rmsDb) || t.rmsDb <= -42.0f)
                continue;
            if (t.role == InstrumentRole::Kick)
                hasDedicatedKick = true;
            else if (t.role == InstrumentRole::SnareClap)
                hasDedicatedSnare = true;
        }
        if (hasDedicatedKick && self.role == InstrumentRole::DrumLoop)
        {
            plan.hasLayerConflict = true;
            plan.highPassHz = 125.0f;
            plan.punchPolarityCheck = (self.bandEnergies[0] + self.bandEnergies[1] > 0.25f);
        }
        else if (hasDedicatedSnare && self.role == InstrumentRole::Percussion)
        {
            plan.hasLayerConflict = true;
            plan.highPassHz = 180.0f;
        }
    }
    return plan;
}

struct DrumCrestClipPlan
{
    bool shouldClip = false;
    float clipCeilingLinear = 0.891f;
    float reclaimedHeadroomDb = 0.0f;
};

// Reclaims 1.0-1.8 dB of master headroom on spiky Drum Bus / Kick / Snare transients.
inline DrumCrestClipPlan computeDrumCrestClipPlan(float dynamicRangePlr, float peakLinear) noexcept
{
    DrumCrestClipPlan p;
    const float plr = std::isfinite(dynamicRangePlr) ? dynamicRangePlr : 10.0f;
    const float pk = std::isfinite(peakLinear) ? std::max(0.0f, peakLinear) : 0.5f;
    if (plr > 10.5f && pk > 0.35f)
    {
        p.shouldClip = true;
        const float shaveDb = std::clamp((plr - 10.0f) * 0.25f, 0.8f, 1.8f);
        p.clipCeilingLinear = pk * std::pow(10.0f, -shaveDb / 20.0f);
        p.reclaimedHeadroomDb = shaveDb;
    }
    return p;
}

struct KickSnareBalancePlan
{
    bool imbalanced = false;
    float trimDb = 0.0f; // [-2.5..+2.5 dB]
};

// Keeps Kick punch and Snare snap balanced within +/-2.5 dB in electronic/pop mixes.
template <typename TrackRange, typename TrackSnapshot>
inline KickSnareBalancePlan computeKickSnareImpactBalance(const TrackRange& tracks,
                                                          const TrackSnapshot& self) noexcept
{
    KickSnareBalancePlan plan;
    if (!self.isActive || !std::isfinite(self.rmsDb) || (self.role != InstrumentRole::Kick && self.role != InstrumentRole::SnareClap))
        return plan;
    const InstrumentRole peerRole = (self.role == InstrumentRole::Kick) ? InstrumentRole::SnareClap : InstrumentRole::Kick;
    for (const auto& t : tracks)
    {
        if (t.isActive && t.role == peerRole && std::isfinite(t.rmsDb) && t.rmsDb > -42.0f)
        {
            const float diffDb = self.rmsDb - t.rmsDb;
            if (std::abs(diffDb) > 3.5f)
            {
                plan.imbalanced = true;
                plan.trimDb = std::clamp((diffDb > 0.0f ? -(diffDb - 3.0f) : (-diffDb - 3.0f)) * 0.45f, -2.5f, 2.5f);
            }
            break;
        }
    }
    return plan;
}

} // namespace aiautopan
