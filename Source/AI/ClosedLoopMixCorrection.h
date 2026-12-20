#pragma once

#include "RenderVerification.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace aiautopan
{

/**
 * Corrective changes derived from measuring a finished render. The renderer folds these back
 * into the solver settings and renders again; the better of the two renders is kept.
 */
struct MixCorrectionPlan
{
    bool needed = false;
    float widthScale = 1.0f;          // Multiplies the solver's stereo-width amount.
    float spreadScale = 1.0f;         // Multiplies the solver's pan spread.
    float bassMonoMinHz = 0.0f;       // Raises the mono-bass crossover floor when > 0.
    float peakCeilingTrimDb = 0.0f;   // Added to the sample-peak ceiling (<= 0 lowers it).
    std::vector<std::string> reasons;

    static constexpr float kMinWidthScale = 0.35f;
    static constexpr float kMinSpreadScale = 0.6f;
    static constexpr float kMaxBassMonoHz = 220.0f;
    static constexpr float kMinPeakTrimDb = -3.0f;

    // Combines this plan with a later one so repeated passes keep tightening the same limits.
    void merge(const MixCorrectionPlan& later)
    {
        needed = needed || later.needed;
        widthScale = std::max(kMinWidthScale, widthScale * later.widthScale);
        spreadScale = std::max(kMinSpreadScale, spreadScale * later.spreadScale);
        bassMonoMinHz = std::min(kMaxBassMonoHz, std::max(bassMonoMinHz, later.bassMonoMinHz));
        peakCeilingTrimDb = std::max(kMinPeakTrimDb, peakCeilingTrimDb + later.peakCeilingTrimDb);
        reasons.insert(reasons.end(), later.reasons.begin(), later.reasons.end());
    }
};

// Lower is better. Only counts conditions the render itself can verify; it is not a quality score.
inline float mixVerificationPenalty(const RenderVerificationResult& r) noexcept
{
    if (!r.valid)
        return 1.0e3f;

    float penalty = 0.0f;
    if (r.nonFiniteSampleCount > 0)
        penalty += 100.0f;
    if (r.clippedSampleCount > 0)
        penalty += 2.0f;
    if (r.dcOffsetDbfs > -40.0f)
        penalty += 1.0f;
    if (r.hasPeakCeiling && r.maxTruePeakDbTp > r.peakCeilingDbTp + 0.1f)
        penalty += 4.0f * (r.maxTruePeakDbTp - r.peakCeilingDbTp - 0.1f);
    if (r.monoFoldAvailable && r.monoFoldLossDb < -2.5f)
        penalty += 1.5f * (-2.5f - r.monoFoldLossDb);
    if (r.lowBandMonoFoldAvailable && r.lowBandMonoFoldDb < -3.0f)
        penalty += 1.5f * (-3.0f - r.lowBandMonoFoldDb);
    if (r.upperMidMonoFoldAvailable && r.upperMidMonoFoldDb < -3.0f)
        penalty += 0.75f * (-3.0f - r.upperMidMonoFoldDb);
    if (r.integratedLufs > -70.0f && std::abs(r.integratedLufs - r.targetLufs) > 1.0f)
        penalty += std::abs(r.integratedLufs - r.targetLufs) - 1.0f;
    return penalty;
}

inline std::string formatDb(float value)
{
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.1f", static_cast<double>(value));
    return buffer;
}

inline MixCorrectionPlan planMixCorrection(const RenderVerificationResult& r)
{
    MixCorrectionPlan plan;
    if (!r.valid)
        return plan;

    if (r.monoFoldAvailable && r.monoFoldLossDb < -2.5f)
    {
        const float shortfall = -2.5f - r.monoFoldLossDb;
        plan.widthScale *= std::clamp(1.0f - 0.12f * shortfall, 0.5f, 1.0f);
        plan.spreadScale *= std::clamp(1.0f - 0.05f * shortfall, 0.8f, 1.0f);
        plan.reasons.push_back("Mono fold-down lost " + formatDb(-r.monoFoldLossDb)
                               + " dB, so stereo width and pan spread were reduced.");
    }
    if (r.lowBandMonoFoldAvailable && r.lowBandMonoFoldDb < -3.0f)
    {
        const float shortfall = -3.0f - r.lowBandMonoFoldDb;
        plan.bassMonoMinHz = std::clamp(150.0f + 20.0f * shortfall, 150.0f, MixCorrectionPlan::kMaxBassMonoHz);
        plan.reasons.push_back("20-160 Hz lost " + formatDb(-r.lowBandMonoFoldDb)
                               + " dB on mono fold-down, so the mono-bass crossover was raised.");
    }
    if (r.upperMidMonoFoldAvailable && r.upperMidMonoFoldDb < -3.0f)
    {
        const float shortfall = -3.0f - r.upperMidMonoFoldDb;
        plan.widthScale *= std::clamp(1.0f - 0.18f * shortfall, 0.5f, 1.0f);
        plan.spreadScale *= std::clamp(1.0f - 0.10f * shortfall, 0.7f, 1.0f);
        plan.reasons.push_back("2-6 kHz lost " + formatDb(-r.upperMidMonoFoldDb)
                               + " dB on mono fold-down, so stereo width and pan spread were reduced.");
    }
    if (r.hasPeakCeiling && r.maxTruePeakDbTp > r.peakCeilingDbTp + 0.1f)
    {
        const float excess = r.maxTruePeakDbTp - r.peakCeilingDbTp;
        plan.peakCeilingTrimDb = std::max(MixCorrectionPlan::kMinPeakTrimDb, -(excess + 0.15f));
        plan.reasons.push_back("True peak exceeded the ceiling by " + formatDb(excess)
                               + " dB, so the sample-peak ceiling was lowered.");
    }
    else if (r.clippedSampleCount > 0)
    {
        plan.peakCeilingTrimDb = -0.3f;
        plan.reasons.push_back("Samples reached full scale, so the sample-peak ceiling was lowered.");
    }

    plan.needed = !plan.reasons.empty();
    return plan;
}

} // namespace aiautopan
