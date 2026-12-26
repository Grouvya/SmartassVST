#pragma once

#include "AudioFeatures.h"
#include <algorithm>

namespace aiautopan
{

struct ArrangementDensityPlan
{
    int activeMidTrackCount = 0;
    bool hasLowAnchor = false;
    float density01 = 0.0f;            // [0..1]
    float secondaryWidthScale = 1.0f;  // [0.85..1.06]
    float reverbTightenScale = 1.0f;   // [0.78..1.08]
    float secondaryHpfLiftHz = 0.0f;   // [0..35 Hz] clears low-end mud on dense mixes
};

// Computes arrangement density from simultaneously active midrange tracks and derives
// bounded width/reverb choreography and HPF clearance scales: dense choruses narrow
// secondary layers, tighten reverb tails, and lift non-bass HPFs; sparse verses let them bloom.
template <typename TrackRange>
inline ArrangementDensityPlan computeArrangementDensityPlan(const TrackRange& tracks) noexcept
{
    ArrangementDensityPlan plan;
    for (const auto& t : tracks)
    {
        if (!t.isActive || !std::isfinite(t.rmsDb) || t.rmsDb <= -42.0f)
            continue;
        if (t.role == InstrumentRole::MasterBus)
            continue;
        if (t.role == InstrumentRole::Kick
            || t.role == InstrumentRole::Sub808
            || t.role == InstrumentRole::BassReese
            || t.role == InstrumentRole::ElectricBass
            || t.role == InstrumentRole::SubBassSynth)
        {
            plan.hasLowAnchor = true;
            continue;
        }
        ++plan.activeMidTrackCount;
    }

    plan.density01 = std::clamp(static_cast<float>(plan.activeMidTrackCount - 2) / 6.0f, 0.0f, 1.0f);
    if (plan.activeMidTrackCount <= 2)
    {
        plan.secondaryWidthScale = 1.05f;
        plan.reverbTightenScale = 1.06f;
    }
    else if (plan.activeMidTrackCount >= 5)
    {
        plan.secondaryWidthScale = std::clamp(1.0f - 0.14f * plan.density01, 0.86f, 1.0f);
        plan.reverbTightenScale = std::clamp(1.0f - 0.22f * plan.density01, 0.78f, 1.0f);
    }
    if (plan.hasLowAnchor && plan.activeMidTrackCount >= 4)
        plan.secondaryHpfLiftHz = std::clamp(18.0f + 17.0f * plan.density01, 0.0f, 35.0f);
    return plan;
}

struct MidDensityBudgetResult
{
    float occupancyPct = 0.0f; // [0..100%]
    bool overBudget = false;   // true when > 85%
    float demoteGainDb = 0.0f; // [-2.0..0.0 dB]
    float raiseHpfHz = 0.0f;   // [0..40 Hz]
};

// Computes live mid-range occupancy budget and auto-demotes non-hero filler pads/loops above 85%.
template <typename TrackRange, typename TrackSnapshot>
inline MidDensityBudgetResult computeMidDensityBudget(const TrackRange& tracks,
                                                      const TrackSnapshot& self) noexcept
{
    MidDensityBudgetResult res;
    float midSum = 0.0f;
    int activeMid = 0;
    for (const auto& t : tracks)
    {
        if (!t.isActive || !std::isfinite(t.rmsDb) || t.rmsDb <= -45.0f || t.role == InstrumentRole::MasterBus)
            continue;
        const float b2 = std::isfinite(t.bandEnergies[2]) ? std::clamp(t.bandEnergies[2], 0.0f, 1.0f) : 0.0f;
        const float b3 = std::isfinite(t.bandEnergies[3]) ? std::clamp(t.bandEnergies[3], 0.0f, 1.0f) : 0.0f;
        const float b4 = std::isfinite(t.bandEnergies[4]) ? std::clamp(t.bandEnergies[4], 0.0f, 1.0f) : 0.0f;
        const float midShare = b2 + b3 + b4;
        if (midShare > 0.25f)
        {
            ++activeMid;
            midSum += midShare;
        }
    }
    res.occupancyPct = std::clamp((static_cast<float>(activeMid) * 14.0f) + midSum * 12.0f, 0.0f, 100.0f);
    if (res.occupancyPct > 85.0f && self.userPriority != 1
        && (self.role == InstrumentRole::PadFXRiser || self.role == InstrumentRole::DrumLoop
            || self.role == InstrumentRole::FoleyAmbience || self.userPriority == 3))
    {
        res.overBudget = true;
        const float over = std::clamp((res.occupancyPct - 85.0f) / 15.0f, 0.2f, 1.0f);
        res.demoteGainDb = -1.5f * over;
        res.raiseHpfHz = 32.0f * over;
    }
    return res;
}

} // namespace aiautopan
