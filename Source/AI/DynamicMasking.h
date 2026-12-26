#pragma once

#include "AudioFeatures.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aiautopan
{

struct TrackMaskingRule
{
    uint64_t priorityTrackId = 0;
    uint64_t yieldingTrackId = 0;
    std::string priorityTrackName;
    std::string yieldingTrackName;
    float maxCutDb = 3.0f;
    float minFrequencyHz = 25.0f;
    float maxFrequencyHz = 16000.0f;
};

inline bool isValidTrackMaskingRule(const TrackMaskingRule& rule) noexcept
{
    return rule.priorityTrackId != 0 && rule.yieldingTrackId != 0
        && rule.priorityTrackId != rule.yieldingTrackId
        && !rule.priorityTrackName.empty() && !rule.yieldingTrackName.empty()
        && std::isfinite(rule.maxCutDb) && rule.maxCutDb >= 0.5f && rule.maxCutDb <= 6.0f
        && std::isfinite(rule.minFrequencyHz) && std::isfinite(rule.maxFrequencyHz)
        && rule.minFrequencyHz >= 20.0f && rule.maxFrequencyHz <= 20000.0f
        && rule.minFrequencyHz < rule.maxFrequencyHz;
}

// Layers inside one stem family (two synths, vocal doubles, percussion) are written to blend, so
// carving them apart as hard as rival families over-thins the group. Low-end anchors and lead
// roles are exempt: kick/bass overlap and lead-vs-support clearance are always fully resolved.
// Returns the factor applied to the pair's masking cuts.
inline float intraGroupMaskingScale(InstrumentRole a, InstrumentRole b, float relief = 0.25f) noexcept
{
    if (a == InstrumentRole::MasterBus || b == InstrumentRole::MasterBus
        || isGroupBusRole(a) || isGroupBusRole(b)
        || isDrumAnchorRole(a) || isDrumAnchorRole(b)
        || isBassFamilyRole(a) || isBassFamilyRole(b)
        || isLeadFocusRole(a) || isLeadFocusRole(b))
        return 1.0f;
    if (getRoleProfile(a).stemGroup != getRoleProfile(b).stemGroup)
        return 1.0f;
    return 1.0f - std::clamp(std::isfinite(relief) ? relief : 0.0f, 0.0f, 0.5f);
}

template <size_t BandCount>
inline float spreadMaskingOverlap(const std::array<float, BandCount>& overlap,
                                  size_t band) noexcept
{
    if (band >= BandCount)
        return 0.0f;

    constexpr float kCenterWeight = 0.8f;
    constexpr float kAdjacentWeight = 0.1f;
    float weightedOverlap = 0.0f;
    float totalWeight = 0.0f;
    const auto addBand = [&](size_t index, float weight) {
        const float value = overlap[index];
        weightedOverlap += (std::isfinite(value) ? std::clamp(value, 0.0f, 1.5f) : 0.0f) * weight;
        totalWeight += weight;
    };

    addBand(band, kCenterWeight);
    if (band > 0)
        addBand(band - 1, kAdjacentWeight);
    if (band + 1 < BandCount)
        addBand(band + 1, kAdjacentWeight);

    return totalWeight > 0.0f ? weightedOverlap / totalWeight : 0.0f;
}

inline float combineDynamicMaskingDb(float combinedDb, float maskingDb, float activity) noexcept
{
    return std::clamp(combinedDb - maskingDb
                          + maskingDb * std::clamp(activity, 0.0f, 1.0f),
                      -5.5f, 1.8f);
}

// Frequency-selective dynamic sidechain ducking: scales a yielding track's masking cut
// by the simultaneous overlap of the priority masker and the yielding track, so when
// the priority track is silent the yielding track recovers its full tone.
inline float computeDynamicSidechainMaskDb(float staticCutDb,
                                           float maskerActivity01,
                                           float yieldingActivity01,
                                           float sidechainStrength01 = 1.0f) noexcept
{
    if (!std::isfinite(staticCutDb) || staticCutDb >= 0.0f)
        return 0.0f;
    const float m = std::isfinite(maskerActivity01) ? std::clamp(maskerActivity01, 0.0f, 1.0f) : 0.0f;
    const float y = std::isfinite(yieldingActivity01) ? std::clamp(yieldingActivity01, 0.0f, 1.0f) : 0.0f;
    const float s = std::isfinite(sidechainStrength01) ? std::clamp(sidechainStrength01, 0.0f, 1.5f) : 1.0f;
    // Joint activity drives dynamic ducking; a small 15% static floor preserves separation on fast transients.
    const float gate = std::clamp(0.15f + 0.85f * (m * y), 0.0f, 1.0f);
    return std::clamp(staticCutDb * gate * s, -6.0f, 0.0f);
}

// Envelope-followed per-pair sidechain ducking for an explicit TrackMaskingRule.
// Returns bounded gain reduction in [-rule.maxCutDb, 0.0f] whenever the priority track's
// band energy in [rule.minFrequencyHz, rule.maxFrequencyHz] exceeds thresholdDb.
inline float computePairwiseDynamicSidechainGainDb(const TrackMaskingRule& rule,
                                                   float priorityBandEnvDb,
                                                   float thresholdDb = -28.0f,
                                                   float ratio = 2.5f) noexcept
{
    if (!isValidTrackMaskingRule(rule) || !std::isfinite(priorityBandEnvDb)
        || !std::isfinite(thresholdDb) || !std::isfinite(ratio) || ratio <= 1.0f)
        return 0.0f;
    const float overDb = priorityBandEnvDb - thresholdDb;
    if (overDb <= 0.0f)
        return 0.0f;
    const float gr = -overDb * (1.0f - 1.0f / ratio);
    return std::clamp(gr, -rule.maxCutDb, 0.0f);
}

// Anti-pump asymmetric hysteresis smoothing for 24-band dynamic unmasking curves.
// Carves engage quickly (attackAlpha) and recover smoothly (releaseAlpha) to prevent pad pumping.
inline std::array<float, kNumBands24> smoothUnmask24Hysteresis(
    const std::array<float, kNumBands24>& prevDb,
    const std::array<float, kNumBands24>& targetDb,
    float attackAlpha = 0.45f,
    float releaseAlpha = 0.14f) noexcept
{
    std::array<float, kNumBands24> out {};
    const float att = std::clamp(attackAlpha, 0.05f, 1.0f);
    const float rel = std::clamp(releaseAlpha, 0.02f, 1.0f);
    for (size_t b = 0; b < static_cast<size_t>(kNumBands24); ++b)
    {
        const float p = std::isfinite(prevDb[b]) ? prevDb[b] : 0.0f;
        const float t = std::isfinite(targetDb[b]) ? targetDb[b] : 0.0f;
        const float alpha = (t < p) ? att : rel;
        out[b] = p + alpha * (t - p);
    }
    return out;
}

enum class MaskingTemplatePreset : int
{
    EDMClub = 0,
    HipHopVocal808 = 1,
    LiveBand = 2
};

// Generates validated TrackMaskingRule pairs across linked tracks from a genre/bus template.
template <typename TrackRange>
inline std::vector<TrackMaskingRule> generateMaskingTemplateRules(MaskingTemplatePreset preset,
                                                                  const TrackRange& tracks)
{
    std::vector<TrackMaskingRule> rules;
    auto addRule = [&](const auto& priority, const auto& yielding,
                       float maxCutDb, float minHz, float maxHz) {
        TrackMaskingRule r;
        r.priorityTrackId = priority.instanceId;
        r.yieldingTrackId = yielding.instanceId;
        r.priorityTrackName = priority.trackName;
        r.yieldingTrackName = yielding.trackName;
        r.maxCutDb = std::clamp(maxCutDb, 0.5f, 6.0f);
        r.minFrequencyHz = std::clamp(minHz, 20.0f, 19000.0f);
        r.maxFrequencyHz = std::clamp(maxHz, r.minFrequencyHz + 10.0f, 20000.0f);
        if (isValidTrackMaskingRule(r))
            rules.push_back(std::move(r));
    };

    for (const auto& pri : tracks)
    {
        if (pri.instanceId == 0 || pri.trackName.empty() || pri.role == InstrumentRole::MasterBus)
            continue;
        for (const auto& yld : tracks)
        {
            if (yld.instanceId == 0 || yld.instanceId == pri.instanceId
                || yld.trackName.empty() || yld.role == InstrumentRole::MasterBus)
                continue;

            const bool priKick = (pri.role == InstrumentRole::Kick);
            const bool priSub = isBassFamilyRole(pri.role);
            const bool priLead = isLeadFocusRole(pri.role);
            const bool yldBass = isBassFamilyRole(yld.role);
            const bool yldMidSupport = (getRoleProfile(yld.role).stemGroup == StemGroup::Synths
                                     || yld.role == InstrumentRole::BackingVocals
                                     || yld.role == InstrumentRole::Guitar
                                     || yld.role == InstrumentRole::PianoKeys);

            if (priKick && yldBass)
            {
                const float cut = (preset == MaskingTemplatePreset::EDMClub) ? 4.2f
                                : ((preset == MaskingTemplatePreset::HipHopVocal808) ? 3.5f : 2.8f);
                addRule(pri, yld, cut, 28.0f, 140.0f);
            }
            else if (priLead && yldMidSupport)
            {
                const float cut = (preset == MaskingTemplatePreset::HipHopVocal808) ? 3.8f
                                : ((preset == MaskingTemplatePreset::LiveBand) ? 3.0f : 3.2f);
                addRule(pri, yld, cut, 320.0f, 5200.0f);
            }
            else if (preset == MaskingTemplatePreset::LiveBand
                     && priSub && (yld.role == InstrumentRole::ElectricGuitar || yld.role == InstrumentRole::PianoKeys))
            {
                addRule(pri, yld, 2.5f, 60.0f, 220.0f);
            }
        }
    }
    return rules;
}

} // namespace aiautopan
