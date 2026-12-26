#pragma once

#include "TruePeakCoefficients.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>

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
        return processCeiling(left, right, samples, ceilings[preset]);
    }

    // Strict 4x oversampled true-peak ceiling limiter for arbitrary linear ceiling (e.g. -1.0 / -1.2 dBTP).
    bool processCeiling(float* left, float* right, int samples, float ceilingLinear) noexcept
    {
        if (left == nullptr || right == nullptr || samples <= 0
            || !std::isfinite(ceilingLinear) || ceilingLinear <= 0.0f)
            return false;
        const float ceiling = ceilingLinear * 0.99999f;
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

    // Offline helper: applies processCeiling in-place with exact 11-sample lookahead latency compensation.
    static void processBufferLatencyCompensated(float* left, float* right, int numSamples, float ceilingLinear) noexcept
    {
        if (left == nullptr || right == nullptr || numSamples <= 0
            || !std::isfinite(ceilingLinear) || ceilingLinear <= 0.0f)
            return;
        TruePeakLimiter limiter;
        limiter.reset();
        constexpr int lat = latencySamples;
        std::array<float, lat> tailL {};
        std::array<float, lat> tailR {};
        limiter.processCeiling(left, right, numSamples, ceilingLinear);
        limiter.processCeiling(tailL.data(), tailR.data(), lat, ceilingLinear);
        if (numSamples > lat)
        {
            std::memmove(left, left + lat, static_cast<size_t>(numSamples - lat) * sizeof(float));
            std::memmove(right, right + lat, static_cast<size_t>(numSamples - lat) * sizeof(float));
            for (int i = 0; i < lat; ++i)
            {
                left[numSamples - lat + i] = tailL[static_cast<size_t>(i)];
                right[numSamples - lat + i] = tailR[static_cast<size_t>(i)];
            }
        }
        else
        {
            for (int i = 0; i < numSamples; ++i)
            {
                left[i] = tailL[static_cast<size_t>(lat - numSamples + i)];
                right[i] = tailR[static_cast<size_t>(lat - numSamples + i)];
            }
        }
    }

private:
    std::array<float, 12> leftHistory {};
    std::array<float, 12> rightHistory {};
    std::array<float, 12> gains {};
    size_t position = 0;
    int activePreset = 0;
};

}
