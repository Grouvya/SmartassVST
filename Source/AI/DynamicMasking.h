#pragma once

#include <algorithm>

namespace aiautopan
{

inline float combineDynamicMaskingDb(float combinedDb, float maskingDb, float activity) noexcept
{
    return std::clamp(combinedDb - maskingDb
                          + maskingDb * std::clamp(activity, 0.0f, 1.0f),
                      -5.5f, 1.8f);
}

}
