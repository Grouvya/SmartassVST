#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace aiautopan
{

struct PhaseDelayAlignmentResult
{
    bool valid = false;
    float delayMs = 0.0f;       // Positive = delay `target` relative to `reference` [0..maxDelayMs]
    bool invertPolarity = false;
    float beforeCorrelation = 0.0f;
    float afterCorrelation = 0.0f;
};

// Broadband normalized cross-correlation aligner for layered drums (SnareClap + DrumLoop),
// doubled guitars, and vocal stacks. Searches [0 .. maxDelayMs] and polarity inversion
// to maximize phase coherence before EQ unmasking is applied.
inline PhaseDelayAlignmentResult computeBroadbandPhaseAndDelayAlignment(
    const float* reference,
    const float* target,
    int numSamples,
    double sampleRate,
    float maxDelayMs = 5.0f)
{
    PhaseDelayAlignmentResult res;
    if (reference == nullptr || target == nullptr || numSamples < 64 || !std::isfinite(sampleRate) || sampleRate < 8000.0)
        return res;

    const float safeMaxDelayMs = std::isfinite(maxDelayMs) ? std::clamp(maxDelayMs, 0.5f, 15.0f) : 5.0f;
    const int maxLag = std::clamp(
        static_cast<int>(std::round(safeMaxDelayMs * 0.001 * sampleRate)),
        1,
        std::min(numSamples / 4, 1024));

    const auto corrAtLag = [&](int lag) -> float {
        const int count = numSamples - lag;
        if (count < 32)
            return 0.0f;
        double dot = 0.0, normA = 1.0e-12, normB = 1.0e-12;
        for (int i = 0; i < count; ++i)
        {
            const double a = std::isfinite(reference[i + lag]) ? reference[i + lag] : 0.0;
            const double b = std::isfinite(target[i]) ? target[i] : 0.0;
            dot += a * b;
            normA += a * a;
            normB += b * b;
        }
        const double r = dot / std::sqrt(normA * normB);
        return std::isfinite(r) ? static_cast<float>(std::clamp(r, -1.0, 1.0)) : 0.0f;
    };

    res.beforeCorrelation = corrAtLag(0);
    const float zeroAbsCorr = std::abs(res.beforeCorrelation);
    float bestAbsCorr = zeroAbsCorr;
    float bestSignedCorr = res.beforeCorrelation;
    int bestLag = 0;

    for (int lag = 1; lag <= maxLag; ++lag)
    {
        const float c = corrAtLag(lag);
        const float absC = std::abs(c);
        if (absC > bestAbsCorr && absC > zeroAbsCorr + 0.02f)
        {
            bestAbsCorr = absC;
            bestSignedCorr = c;
            bestLag = lag;
        }
    }

    res.valid = true;
    res.delayMs = static_cast<float>(bestLag * 1000.0 / sampleRate);
    res.invertPolarity = (bestSignedCorr < -0.15f);
    res.afterCorrelation = std::abs(bestSignedCorr);
    return res;
}

struct AllPassPhaseResult
{
    bool valid = false;
    float bestPhaseDeg = 0.0f; // [0..345 deg]
    float allPassFreqHz = 65.0f;
    float beforeCorrelation = 0.0f;
    float afterCorrelation = 0.0f;
};

// Sweeps a 1st-order all-pass phase rotation around centerHz to maximize low-end correlation.
inline AllPassPhaseResult findOptimalSubAllPassPhaseDeg(const float* reference,
                                                        const float* target,
                                                        int numSamples,
                                                        double sampleRate,
                                                        float centerHz = 65.0f) noexcept
{
    AllPassPhaseResult res;
    if (reference == nullptr || target == nullptr || numSamples < 128 || !std::isfinite(sampleRate) || sampleRate < 8000.0)
        return res;

    res.allPassFreqHz = std::isfinite(centerHz) ? std::clamp(centerHz, 35.0f, 140.0f) : 65.0f;
    auto corrWithAllPass = [&](float a, float pol) noexcept -> float {
        double dot = 0.0, normA = 1.0e-12, normB = 1.0e-12;
        float xPrev = 0.0f, yPrev = 0.0f;
        for (int i = 0; i < numSamples; ++i)
        {
            const float ref = std::isfinite(reference[i]) ? reference[i] : 0.0f;
            const float tgt = std::isfinite(target[i]) ? target[i] : 0.0f;
            const float x = tgt * pol;
            const float y = a * (x - yPrev) + xPrev;
            xPrev = x;
            yPrev = y;
            dot += static_cast<double>(ref) * static_cast<double>(y);
            normA += static_cast<double>(ref) * static_cast<double>(ref);
            normB += static_cast<double>(y) * static_cast<double>(y);
        }
        const double r = dot / std::sqrt(normA * normB);
        return std::isfinite(r) ? static_cast<float>(std::clamp(r, -1.0, 1.0)) : 0.0f;
    };

    {
        double dot = 0.0, normA = 1.0e-12, normB = 1.0e-12;
        for (int i = 0; i < numSamples; ++i)
        {
            const double ref = std::isfinite(reference[i]) ? static_cast<double>(reference[i]) : 0.0;
            const double tgt = std::isfinite(target[i]) ? static_cast<double>(target[i]) : 0.0;
            dot += ref * tgt;
            normA += ref * ref;
            normB += tgt * tgt;
        }
        const double r = dot / std::sqrt(normA * normB);
        res.beforeCorrelation = std::isfinite(r) ? static_cast<float>(std::clamp(r, -1.0, 1.0)) : 0.0f;
    }

    float bestCorr = res.beforeCorrelation;
    float bestDeg = 0.0f;
    for (int polIdx = 0; polIdx < 2; ++polIdx)
    {
        const float pol = (polIdx == 0) ? 1.0f : -1.0f;
        for (int step = 0; step < 12; ++step)
        {
            const float deg = static_cast<float>(polIdx * 180 + step * 15);
            const float freq = std::clamp(res.allPassFreqHz * (0.4f + static_cast<float>(step) * 0.14f), 25.0f, 350.0f);
            const float t = std::tan(3.14159265f * freq / static_cast<float>(sampleRate));
            const float a = (t - 1.0f) / (t + 1.0f);
            const float c = corrWithAllPass(a, pol);
            if (c > bestCorr)
            {
                bestCorr = c;
                bestDeg = deg;
            }
        }
    }

    res.valid = true;
    res.bestPhaseDeg = bestDeg;
    res.afterCorrelation = bestCorr;
    return res;
}

} // namespace aiautopan
