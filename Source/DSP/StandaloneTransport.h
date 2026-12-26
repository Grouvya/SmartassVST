#pragma once

#include <algorithm>
#include <cmath>

namespace aiautopan
{

// Returns false once a non-looping source has finished.
inline bool renderStandaloneTransport(const float* sourceLeft, const float* sourceRight,
                                      int sourceSamples, float* outputLeft, float* outputRight,
                                      int outputSamples, double sourceStep, bool loop,
                                      double& position) noexcept
{
    if (sourceLeft == nullptr || sourceRight == nullptr || outputLeft == nullptr || outputRight == nullptr
        || sourceSamples <= 0 || outputSamples <= 0)
    {
        if (outputLeft != nullptr && outputSamples > 0)
            std::fill(outputLeft, outputLeft + outputSamples, 0.0f);
        if (outputRight != nullptr && outputSamples > 0)
            std::fill(outputRight, outputRight + outputSamples, 0.0f);
        return false;
    }
    if (!std::isfinite(position) || position < 0.0)
        position = 0.0;
    if (!std::isfinite(sourceStep) || sourceStep < 0.0)
        sourceStep = 0.0;

    const double length = static_cast<double>(sourceSamples);
    for (int i = 0; i < outputSamples; ++i)
    {
        if (position >= length)
        {
            if (loop)
                position = std::fmod(position, length);
            else
            {
                std::fill(outputLeft + i, outputLeft + outputSamples, 0.0f);
                std::fill(outputRight + i, outputRight + outputSamples, 0.0f);
                position = length;
                return false;
            }
        }

        const int first = static_cast<int>(position);
        const int second = first + 1 < sourceSamples ? first + 1 : (loop ? 0 : first);
        const float fraction = static_cast<float>(position - static_cast<double>(first));
        outputLeft[i] = sourceLeft[first] + fraction * (sourceLeft[second] - sourceLeft[first]);
        outputRight[i] = sourceRight[first] + fraction * (sourceRight[second] - sourceRight[first]);
        position += sourceStep;
    }

    if (loop && position >= length)
        position = std::fmod(position, length);
    else if (!loop && position >= length)
    {
        position = length;
        return false;
    }
    return true;
}

}
