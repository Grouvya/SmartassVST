#pragma once

#include "TruePeakCoefficients.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace aiautopan
{

class TruePeakLimiter
{
public:
    static constexpr int latencySamples = 11;

    void reset() noexcept
    {
        leftHistory.fill(0.0f);
        rightHistory.fill(0.0f);
        gains.fill(1.0f);
        position = 0;
        activePreset = 0;
    }

    bool process(float* left, float* right, int samples, int preset) noexcept
    {
        if (preset < 1 || preset > 3)
        {
            if (activePreset != 0)
                reset();
            return false;
        }
        if (preset != activePreset)
            reset();
        activePreset = preset;
        constexpr float ceilings[] { 1.0f, 0.89125094f, 0.70794576f, 0.50118721f };
        const float ceiling = ceilings[preset] * 0.99999f;
        bool invalid = false;
        for (int i = 0; i < samples; ++i)
        {
            float l = left[i], r = right[i];
            if (!std::isfinite(l)) { l = 0.0f; invalid = true; }
            if (!std::isfinite(r)) { r = 0.0f; invalid = true; }
            leftHistory[position] = l;
            rightHistory[position] = r;
            gains[position] = 1.0f;
            float bound = std::max(std::abs(l), std::abs(r));
            for (const auto& phase : truePeakPhases)
            {
                float boundL = 0.0f, boundR = 0.0f;
                for (size_t tap = 0; tap < leftHistory.size(); ++tap)
                {
                    const auto index = (position + leftHistory.size() - tap) % leftHistory.size();
                    const float coefficient = std::abs(phase[tap]);
                    boundL += coefficient * std::abs(leftHistory[index]);
                    boundR += coefficient * std::abs(rightHistory[index]);
                }
                bound = std::max(bound, std::max(boundL, boundR));
            }
            const float allowed = bound > ceiling ? ceiling / bound : 1.0f;
            for (auto& gain : gains)
                gain = std::min(gain, allowed);
            position = (position + 1) % leftHistory.size();
            left[i] = leftHistory[position] * gains[position];
            right[i] = rightHistory[position] * gains[position];
        }
        return invalid;
    }

private:
    std::array<float, 12> leftHistory {};
    std::array<float, 12> rightHistory {};
    std::array<float, 12> gains {};
    size_t position = 0;
    int activePreset = 0;
};

}
