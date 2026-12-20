#pragma once

#include <algorithm>
#include <cmath>

namespace aiautopan
{

inline float compressorMixedReductionDb(float reductionDb, float wetMix) noexcept
{
    const float mix = std::clamp(wetMix, 0.0f, 1.0f);
    const float gain = std::pow(10.0f, std::min(0.0f, reductionDb) / 20.0f);
    return 20.0f * std::log10(std::max(1.0e-6f, 1.0f + mix * (gain - 1.0f)));
}

}
