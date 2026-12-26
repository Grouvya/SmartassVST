#pragma once

#include "AudioFeatures.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace aiautopan
{

// Asymmetric psychoacoustic upward spread of masking across 24 1/3-octave bands.
// Human hearing exhibits much stronger upward masking (low/low-mid energy masking
// higher frequencies) than downward masking. Applying this asymmetric kernel to a
// masker's 24-band spectrum focuses unmasking cuts on mud/low-mid bloat before
// over-carving high-frequency air.
inline std::array<float, kNumBands24> applyUpwardMaskingSpread(
    const std::array<float, kNumBands24>& rawMaskerBands) noexcept
{
    std::array<float, kNumBands24> spread {};
    for (int b = 0; b < kNumBands24; ++b)
    {
        const float e = std::isfinite(rawMaskerBands[static_cast<size_t>(b)])
            ? std::max(0.0f, rawMaskerBands[static_cast<size_t>(b)])
            : 0.0f;
        if (e <= 0.0f)
            continue;

        const float fc = kBand24CenterHz[static_cast<size_t>(b)];
        // Upward spread is strongest in the 100-900 Hz low-mid / mud region
        const float upwardBoost = (fc >= 90.0f && fc <= 900.0f) ? 1.0f : 0.72f;

        spread[static_cast<size_t>(b)] += e;
        if (b + 1 < kNumBands24)
            spread[static_cast<size_t>(b + 1)] += e * (0.40f * upwardBoost);
        if (b + 2 < kNumBands24)
            spread[static_cast<size_t>(b + 2)] += e * (0.16f * upwardBoost);
        if (b - 1 >= 0)
            spread[static_cast<size_t>(b - 1)] += e * 0.12f;
    }
    return spread;
}

} // namespace aiautopan
