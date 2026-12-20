#pragma once

#include "AudioFeatures.h"
#include "MixBusIPC.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace aiautopan
{

// Per-track telemetry gathered while listening to a whole song (0 = Drop, 1 = Breakdown, 2 = Buildup).
struct SectionSongStats
{
    float rmsRatio[3] = { 1.0f, 1.0f, 1.0f };   // Relative to track overall RMS
    float activeFrac[3] = { 0.0f, 0.0f, 0.0f }; // Fraction of listening time active in section
    int activeFrames = 0;
    int sectionFrames[3] = {};
    float sectionBands24[3][kNumBands24] = {};  // v52.0: Per-section 24-band spectral profile
    float integratedLufs = -70.0f;              // v52.0: Gated integrated track LUFS-I
};

struct SectionAutomationContext
{
    bool isLowAnchor = false;
    bool isBassFamily = false;
    bool isLeadOrVox = false;
    bool intimacyCurveEnabled = false;
    bool dynamicAutoMixMode = false;
    int userPriority = 0;
    float trackAvgCoOcc = 1.0f;
    // How hard and how patiently measured section-level differences are corrected.
    float levelStrength = 1.0f;      // 0 = never correct, 1 = the original behaviour, up to 1.5
    float levelToleranceDb = 0.0f;   // Differences smaller than this are left alone
};

// Gain trim that pulls a section toward the track's overall level, by a quarter of the
// out-of-tolerance deviation (the original -5*log10(ratio) rule when strength is 1 and tolerance 0).
inline float sectionLevelCompensationDb(float rmsRatio, float strength, float toleranceDb) noexcept
{
    const float ratio = std::isfinite(rmsRatio) ? std::clamp(rmsRatio, 0.25f, 3.0f) : 1.0f;
    const float deviationDb = 20.0f * std::log10(ratio);
    const float tolerance = std::isfinite(toleranceDb) ? std::clamp(toleranceDb, 0.0f, 12.0f) : 0.0f;
    const float scale = std::isfinite(strength) ? std::clamp(strength, 0.0f, 1.5f) : 1.0f;
    const float excess = std::max(0.0f, std::abs(deviationDb) - tolerance);
    const float signedExcess = deviationDb < 0.0f ? -excess : excess;
    const float limit = 1.2f * std::max(1.0f, scale);
    return std::clamp(-0.25f * signedExcess * scale, -limit, limit);
}

/**
 * Fills a directive's Drop / Breakdown / Buildup trims. `stats` may be null when the song was
 * not listened to; the role-based defaults then apply on their own.
 */
inline void applySectionAutomation(SharedTrackDirective& d,
                                   const SectionAutomationContext& ctx,
                                   const SectionSongStats* stats,
                                   const std::array<float, kNumBands24>& trackBands24) noexcept
{
    d.hasSectionAutomation = 1;
    const bool hasTelemetry = (stats != nullptr);
    const SectionSongStats secSt = hasTelemetry ? *stats : SectionSongStats {};
    const bool isLowAnchor = ctx.isLowAnchor;
    const bool isLeadOrVox = ctx.isLeadOrVox;

    // Drop: forward punch & crisp focus
    d.sectionGainTrimDb[0]  = (isLowAnchor || isLeadOrVox) ? 0.35f : 0.0f;
    d.sectionDepthTrim[0]   = (!isLowAnchor && d.depthAmount > 15.0f) ? -0.06f : 0.0f;
    d.sectionWidthTrim[0]   = (!isLowAnchor && !isLeadOrVox && ctx.trackAvgCoOcc > 0.45f && d.widthAmount > 48.0f) ? -0.05f : 0.0f;
    d.sectionEq6TrimDb[0][2] = (!isLowAnchor && !isLeadOrVox) ? -0.45f : 0.0f;
    d.sectionEq6TrimDb[0][4] = isLeadOrVox ? 0.35f : 0.0f;

    // Breakdown: open lush ambient depth & calm intense breakdown build-ups
    float breakdownGain = (!isLowAnchor && ctx.intimacyCurveEnabled)
        ? (isLeadOrVox ? 0.45f : -1.10f)
        : 0.0f;
    if (hasTelemetry && secSt.activeFrac[1] > 0.05f && secSt.activeFrac[0] > 0.05f
        && secSt.rmsRatio[1] > secSt.rmsRatio[0] * 1.25f)
        breakdownGain = std::clamp(breakdownGain - 0.85f, -2.5f, 1.5f);
    d.sectionGainTrimDb[1]  = breakdownGain;
    d.sectionDepthTrim[1]   = isLowAnchor ? 0.0f : 0.14f;
    d.sectionWidthTrim[1]   = isLowAnchor ? 0.0f : 0.10f;
    d.sectionEq6TrimDb[1][5] = (!isLowAnchor && !isLeadOrVox) ? -0.75f : 0.0f;

    // Buildup: disciplined pre-drop clearance & subtle low-end contraction for Drop impact
    d.sectionGainTrimDb[2]  = (!isLowAnchor && !isLeadOrVox && ctx.userPriority >= 2) ? -0.55f : 0.0f;
    d.sectionDepthTrim[2]   = 0.0f;
    d.sectionWidthTrim[2]   = (!isLowAnchor) ? -0.06f : 0.0f;
    d.sectionEq6TrimDb[2][0] = (!isLowAnchor && !ctx.isBassFamily && !isLeadOrVox) ? -0.85f : 0.0f;
    d.sectionEq6TrimDb[2][1] = (!isLowAnchor && !isLeadOrVox) ? -0.45f : 0.0f;

    // Compensate measured section-level changes only when there is enough audio.
    if (hasTelemetry && ctx.dynamicAutoMixMode)
    {
        for (int sec = 0; sec < 3; ++sec)
        {
            if (secSt.sectionFrames[sec] < 50 || secSt.activeFrac[sec] < 0.05f)
                continue;
            const float correction = sectionLevelCompensationDb(secSt.rmsRatio[sec], ctx.levelStrength,
                                                               ctx.levelToleranceDb);
            d.sectionGainTrimDb[sec] = std::clamp(d.sectionGainTrimDb[sec] + correction, -2.0f, 2.0f);
        }
    }

    // v52.0: Per-section 24-band spectral unmasking trim (adapts Drop/Breakdown/Buildup mud & presence)
    if (hasTelemetry && !isLowAnchor)
    {
        for (int sec = 0; sec < 3; ++sec)
        {
            if (secSt.activeFrac[sec] <= 0.05f)
                continue;
            float secMud = 0.0f, secPres = 0.0f, baseMud = 0.0f, basePres = 0.0f;
            for (int b = 10; b <= 13; ++b) { secMud += secSt.sectionBands24[sec][b]; baseMud += trackBands24[static_cast<size_t>(b)]; }
            for (int b = 19; b <= 21; ++b) { secPres += secSt.sectionBands24[sec][b]; basePres += trackBands24[static_cast<size_t>(b)]; }
            if (secMud > 0.14f && secMud > baseMud * 1.15f && !isLeadOrVox)
                d.sectionEq6TrimDb[sec][2] = std::clamp(d.sectionEq6TrimDb[sec][2] - (secMud - 0.14f) * 4.0f, -2.5f, 1.5f);
            if (secPres > 0.16f && secPres > basePres * 1.15f && !isLeadOrVox && ctx.userPriority >= 2)
                d.sectionEq6TrimDb[sec][4] = std::clamp(d.sectionEq6TrimDb[sec][4] - (secPres - 0.16f) * 3.5f, -2.0f, 1.5f);
        }
    }

    // v53.0: Per-section Compressor Threshold & Reverb/Delay Tail scaling
    d.sectionCompThreshTrimDb[0] = -1.0f;  // Drop: tighter glue
    d.sectionCompThreshTrimDb[1] = 1.5f;   // Breakdown: open natural sustain
    d.sectionCompThreshTrimDb[2] = -0.4f;  // Buildup: controlled tension
    d.sectionTailScale[0] = 0.88f;
    d.sectionTailScale[1] = 1.18f;
    d.sectionTailScale[2] = 0.80f;
}

} // namespace aiautopan
