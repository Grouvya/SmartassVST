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
    float lowMudTrimDb = 0.0f;        // Closed-loop 20-160 Hz / low-mid tonal correction (dB).
    float upperMidTrimDb = 0.0f;      // Closed-loop 2-6 kHz presence/harshness correction (dB).
    float drumPeakTrimDb = 0.0f;      // Selective peak-culprit drum trim when loudness is peak-constrained (dB).
    std::vector<std::string> reasons;

    static constexpr float kMinWidthScale = 0.35f;
    static constexpr float kMinSpreadScale = 0.6f;
    static constexpr float kMaxBassMonoHz = 220.0f;
    static constexpr float kMinPeakTrimDb = -3.0f;
    static constexpr float kMinLowMudTrimDb = -3.0f;
    static constexpr float kMaxLowMudTrimDb = 2.0f;
    static constexpr float kMinUpperMidTrimDb = -2.5f;
    static constexpr float kMaxUpperMidTrimDb = 2.5f;
    static constexpr float kMinDrumPeakTrimDb = -2.5f;

    // Combines this plan with a later one so repeated passes keep tightening the same limits.
    void merge(const MixCorrectionPlan& later)
    {
        needed = needed || later.needed;
        widthScale = std::max(kMinWidthScale, widthScale * later.widthScale);
        spreadScale = std::max(kMinSpreadScale, spreadScale * later.spreadScale);
        bassMonoMinHz = std::min(kMaxBassMonoHz, std::max(bassMonoMinHz, later.bassMonoMinHz));
        peakCeilingTrimDb = std::max(kMinPeakTrimDb, peakCeilingTrimDb + later.peakCeilingTrimDb);
        lowMudTrimDb = std::clamp(lowMudTrimDb + later.lowMudTrimDb, kMinLowMudTrimDb, kMaxLowMudTrimDb);
        upperMidTrimDb = std::clamp(upperMidTrimDb + later.upperMidTrimDb, kMinUpperMidTrimDb, kMaxUpperMidTrimDb);
        drumPeakTrimDb = std::max(kMinDrumPeakTrimDb, drumPeakTrimDb + later.drumPeakTrimDb);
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
        plan.widthScale *= std::clamp(1.0f - 0.28f * shortfall, MixCorrectionPlan::kMinWidthScale, 1.0f);
        plan.spreadScale *= std::clamp(1.0f - 0.15f * shortfall, MixCorrectionPlan::kMinSpreadScale, 1.0f);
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

    // Tonal balance feedback: address excessive low-end buildup or upper-mid harshness/burial.
    if (r.spectralBalanceAvailable && r.lowBandShareDb > -2.5f)
    {
        const float excess = r.lowBandShareDb + 2.5f;
        plan.lowMudTrimDb = std::clamp(-0.6f * excess, -1.8f, -0.4f);
        plan.reasons.push_back("Low-end energy share (" + formatDb(r.lowBandShareDb)
                               + " dB) was heavy, so low-mid mud was trimmed.");
    }
    if (r.upperMidBalanceAvailable && r.upperMidBandShareDb > -5.5f)
    {
        const float excess = r.upperMidBandShareDb + 5.5f;
        plan.upperMidTrimDb = std::clamp(-0.5f * excess, -1.5f, -0.4f);
        plan.reasons.push_back("2-6 kHz share (" + formatDb(r.upperMidBandShareDb)
                               + " dB) was aggressive, so upper-mid bite was tamed.");
    }
    else if (r.upperMidBalanceAvailable && r.upperMidBandShareDb < -18.0f && r.upperMidBandShareDb > -50.0f)
    {
        const float deficit = -18.0f - r.upperMidBandShareDb;
        plan.upperMidTrimDb = std::clamp(0.45f * deficit, 0.4f, 1.5f);
        plan.reasons.push_back("2-6 kHz presence share (" + formatDb(r.upperMidBandShareDb)
                               + " dB) was recessed, so upper-mid clarity was lifted.");
    }

    // Headroom-constrained loudness shortfall: trim peak-culprit drums rather than sacrificing mix loudness.
    if (r.integratedLufs > -70.0f && r.integratedLufs < r.targetLufs - 1.5f
        && r.hasPeakCeiling && r.maxTruePeakDbTp >= r.peakCeilingDbTp - 0.35f)
    {
        const float shortfall = r.targetLufs - r.integratedLufs;
        plan.drumPeakTrimDb = std::clamp(-0.45f * shortfall, -1.5f, -0.4f);
        plan.reasons.push_back("Loudness fell " + formatDb(shortfall)
                               + " LU short of target at the peak ceiling, so transient drum peaks were trimmed.");
    }

    plan.needed = !plan.reasons.empty();
    return plan;
}

// Live DAW Master-Bus "Refine Pass" planner: converts live master analyzer observations
// into the same bounded MixCorrectionPlan used by offline closed-loop correction.
inline MixCorrectionPlan planLiveRefineFromMasterObservations(
    float integratedLufs,
    float maxTruePeakDbTp,
    float targetLufs,
    float peakCeilingDbTp,
    float stereoCorrelation,
    float lowBandCorr,
    float upperMidCorr,
    const std::array<float, kNumBands24>& bands24)
{
    RenderVerificationResult obs;
    obs.valid = true;
    obs.integratedLufs = integratedLufs;
    obs.targetLufs = targetLufs;
    obs.hasPeakCeiling = true;
    obs.peakCeilingDbTp = peakCeilingDbTp;
    obs.maxTruePeakDbTp = maxTruePeakDbTp;
    obs.stereoCorrelationAvailable = true;
    obs.stereoCorrelation = stereoCorrelation;

    // Estimate mono-fold losses from observed band stereo correlation: L+R power ratio = 0.5 * (1 + corr)
    if (stereoCorrelation < 0.25f)
    {
        obs.monoFoldAvailable = true;
        obs.monoFoldLossDb = 10.0f * std::log10(std::max(0.05f, 0.5f * (1.0f + stereoCorrelation)));
    }
    if (lowBandCorr < 0.35f)
    {
        obs.lowBandMonoFoldAvailable = true;
        obs.lowBandMonoFoldDb = 10.0f * std::log10(std::max(0.05f, 0.5f * (1.0f + lowBandCorr)));
    }
    if (upperMidCorr < 0.15f)
    {
        obs.upperMidMonoFoldAvailable = true;
        obs.upperMidMonoFoldDb = 10.0f * std::log10(std::max(0.05f, 0.5f * (1.0f + upperMidCorr)));
    }

    double lowSum = 0.0, upperMidSum = 0.0, totalSum = 0.0;
    for (int b = 0; b < kNumBands24; ++b)
    {
        const float v = std::isfinite(bands24[static_cast<size_t>(b)]) ? std::max(0.0f, bands24[static_cast<size_t>(b)]) : 0.0f;
        totalSum += v;
        if (b <= 8) // 25..158 Hz
            lowSum += v;
        else if (b >= 19 && b <= 22) // 2..6.7 kHz
            upperMidSum += v;
    }
    if (totalSum > 1.0e-6)
    {
        obs.spectralBalanceAvailable = true;
        obs.upperMidBalanceAvailable = true;
        obs.lowBandShareDb = static_cast<float>(10.0 * std::log10(std::max(1.0e-9, lowSum / totalSum)));
        obs.upperMidBandShareDb = static_cast<float>(10.0 * std::log10(std::max(1.0e-9, upperMidSum / totalSum)));
    }
    return planMixCorrection(obs);
}

} // namespace aiautopan
