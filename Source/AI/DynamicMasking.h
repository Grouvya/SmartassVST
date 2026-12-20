#pragma once

#include "AudioFeatures.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace aiautopan
{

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

}
