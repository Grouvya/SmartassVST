#pragma once

#include <algorithm>
#include <cmath>

namespace aiautopan
{

class SamplePeakGuard
{
public:
    void prepare(double sampleRate) noexcept
    {
        const auto rate = std::isfinite(sampleRate) && sampleRate >= 8000.0 ? sampleRate : 44100.0;
        releaseCoefficient = static_cast<float>(1.0 - std::exp(-1.0 / (0.1 * rate)));
        gain = 1.0f;
    }

    bool process(float* left, float* right, int samples, int preset) noexcept
    {
        if (preset < 1 || preset > 3)
        {
            gain = 1.0f;
            return false;
        }

        constexpr float ceilings[] { 1.0f, 0.89125094f, 0.70794576f, 0.50118721f };
        const float ceiling = ceilings[preset];
        bool invalid = false;
        for (int i = 0; i < samples; ++i)
        {
            float l = left[i];
            float r = right[i];
            if (!std::isfinite(l)) { l = 0.0f; invalid = true; }
            if (!std::isfinite(r)) { r = 0.0f; invalid = true; }
            const float peak = std::max(std::abs(l), std::abs(r));
            const float target = peak > ceiling ? ceiling / peak : 1.0f;
            gain = target < gain ? target : std::min(target, gain + releaseCoefficient * (1.0f - gain));
            left[i] = std::clamp(l * gain, -ceiling, ceiling);
            right[i] = std::clamp(r * gain, -ceiling, ceiling);
        }
        return invalid;
    }

private:
    float gain = 1.0f;
    float releaseCoefficient = 0.0f;
};

}
