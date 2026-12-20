#pragma once

#include <juce_core/juce_core.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace aiautopan
{

class WindowedSincKernel
{
public:
    template <typename ShouldCancel>
    bool prepare(double speedRatio, int phaseCount, ShouldCancel shouldCancel)
    {
        ratio = speedRatio;
        phases = phaseCount;
        radius = 48 * static_cast<int>(std::ceil(std::max(1.0, ratio)));
        taps = radius * 2;
        const double cutoff = std::min(1.0, 1.0 / ratio) * 0.94;
        const double pi = juce::MathConstants<double>::pi;
        coefficients.resize(static_cast<size_t>(phases) * static_cast<size_t>(taps));
        for (int phase = 0; phase < phases; ++phase)
        {
            if (shouldCancel())
                return false;
            const double fraction = static_cast<double>(phase) / phases;
            double sum = 0.0;
            for (int tap = 0; tap < taps; ++tap)
            {
                const double x = static_cast<double>(tap - radius + 1) - fraction;
                const double z = pi * cutoff * x;
                const double sinc = std::abs(z) < 1.0e-12 ? 1.0 : std::sin(z) / z;
                const double window = 0.42 + 0.5 * std::cos(pi * x / radius)
                                    + 0.08 * std::cos(2.0 * pi * x / radius);
                const float value = static_cast<float>(cutoff * sinc * window);
                coefficients[static_cast<size_t>(phase) * taps + tap] = value;
                sum += value;
            }
            for (int tap = 0; tap < taps; ++tap)
                coefficients[static_cast<size_t>(phase) * taps + tap] /= static_cast<float>(sum);
        }
        return true;
    }

    double getRatio() const noexcept { return ratio; }
    int getRadius() const noexcept { return radius; }
    int getTaps() const noexcept { return taps; }

    const float* getCoefficients(double fraction) const noexcept
    {
        const int phase = std::clamp(static_cast<int>(fraction * phases), 0, phases - 1);
        return coefficients.data() + static_cast<size_t>(phase) * taps;
    }

private:
    double ratio = 0.0;
    int radius = 0;
    int taps = 0;
    int phases = 0;
    std::vector<float> coefficients;
};

} // namespace aiautopan
