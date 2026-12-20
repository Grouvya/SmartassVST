#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

namespace aiautopan
{

inline std::optional<float> estimateLoudnessPeakPressure(float measuredLufs,
                                                         float targetLufs,
                                                         float truePeakDbTp,
                                                         float ceilingDbTp) noexcept
{
    if (!std::isfinite(measuredLufs) || measuredLufs <= -70.0f
        || !std::isfinite(targetLufs) || !std::isfinite(truePeakDbTp)
        || !std::isfinite(ceilingDbTp))
        return std::nullopt;
    const float gainDb = targetLufs - measuredLufs;
    if (gainDb <= 0.0f)
        return 0.0f;
    return std::max(0.0f, truePeakDbTp + gainDb - ceilingDbTp);
}

}
