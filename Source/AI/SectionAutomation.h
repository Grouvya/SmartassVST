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

struct TemporalSectionFrame
{
    float rmsDb = -60.0f;
    float lowBandShare = 0.0f;    // Sub + Bass energy share [0..1]
    float highBandShare = 0.0f;   // Presence + Brilliance + Air share [0..1]
    float transientDensity = 0.0f;// [0..1]
};

// Multi-cue temporal section classifier with hysteresis for acoustic, live, and electronic tracks.
// Scores Drop vs Breakdown vs Buildup over a recent frame window rather than relying on a single frame.
inline MixSection classifySectionWithTemporalContext(const TemporalSectionFrame* frames,
                                                     int numFrames,
                                                     float songAvgRmsDb,
                                                     MixSection previousSection = MixSection::Idle) noexcept
{
    if (frames == nullptr || numFrames <= 0)
        return MixSection::Idle;

    double meanRmsDb = 0.0, meanLow = 0.0, meanHigh = 0.0, meanTran = 0.0;
    for (int i = 0; i < numFrames; ++i)
    {
        meanRmsDb += std::clamp(frames[i].rmsDb, -70.0f, 0.0f);
        meanLow += std::clamp(frames[i].lowBandShare, 0.0f, 1.0f);
        meanHigh += std::clamp(frames[i].highBandShare, 0.0f, 1.0f);
        meanTran += std::clamp(frames[i].transientDensity, 0.0f, 1.0f);
    }
    const double inv = 1.0 / static_cast<double>(numFrames);
    meanRmsDb *= inv;
    meanLow *= inv;
    meanHigh *= inv;
    meanTran *= inv;

    if (meanRmsDb < -56.0)
        return MixSection::Idle;

    // Temporal energy & brightness slope across the window (second half minus first half)
    double rmsSlopeDb = 0.0, highSlope = 0.0;
    if (numFrames >= 4)
    {
        const int half = numFrames / 2;
        double r1 = 0.0, r2 = 0.0, h1 = 0.0, h2 = 0.0;
        for (int i = 0; i < half; ++i)
        {
            r1 += frames[i].rmsDb;
            h1 += frames[i].highBandShare;
        }
        for (int i = half; i < numFrames; ++i)
        {
            r2 += frames[i].rmsDb;
            h2 += frames[i].highBandShare;
        }
        rmsSlopeDb = (r2 / std::max(1, numFrames - half)) - (r1 / half);
        highSlope = (h2 / std::max(1, numFrames - half)) - (h1 / half);
    }

    const double rmsRelDb = meanRmsDb - static_cast<double>(std::clamp(songAvgRmsDb, -60.0f, 0.0f));
    double dropScore = 0.35 * std::clamp((rmsRelDb + 2.0) / 6.0, 0.0, 1.0)
                     + 0.35 * std::clamp(meanLow / 0.45, 0.0, 1.0)
                     + 0.30 * std::clamp(meanTran / 0.65, 0.0, 1.0);
    double brkScore  = 0.45 * std::clamp((-rmsRelDb) / 8.0, 0.0, 1.0)
                     + 0.35 * std::clamp((0.30 - meanLow) / 0.30, 0.0, 1.0)
                     + 0.20 * std::clamp((0.40 - meanTran) / 0.40, 0.0, 1.0);
    double bldScore  = 0.45 * std::clamp(rmsSlopeDb / 4.5, 0.0, 1.0)
                     + 0.30 * std::clamp(highSlope / 0.15, 0.0, 1.0)
                     + 0.25 * std::clamp(meanHigh / 0.45, 0.0, 1.0);

    // Hysteresis bonus to avoid rapid flicker at section boundaries
    constexpr double kHysteresis = 0.08;
    if (previousSection == MixSection::Drop) dropScore += kHysteresis;
    else if (previousSection == MixSection::Breakdown) brkScore += kHysteresis;
    else if (previousSection == MixSection::Buildup) bldScore += kHysteresis;

    if (bldScore >= dropScore && bldScore >= brkScore && bldScore > 0.32)
        return MixSection::Buildup;
    if (dropScore >= brkScore)
        return MixSection::Drop;
    return MixSection::Breakdown;
}

struct MacroAutomationResult
{
    float gainDb = 0.0f;      // [-24..+1.0 dB] Musical macro gain trim
    float fadeScale01 = 1.0f; // [0..1] Exponential outro fade multiplier
};

// Computes musical macro automation: Drop impact swell (+0.6 dB), Breakdown/Bridge pullback (-0.9 dB),
// and smooth exponential end-of-song fade-out when songProgress01 > 0.92.
inline MacroAutomationResult computeMusicalMacroGainDb(MixSection section,
                                                       float songProgress01,
                                                       bool isOutroFade = false) noexcept
{
    MacroAutomationResult res;
    const float p = std::isfinite(songProgress01) ? std::clamp(songProgress01, 0.0f, 1.0f) : 0.5f;
    if (section == MixSection::Drop)
        res.gainDb = 0.6f;
    else if (section == MixSection::Breakdown)
        res.gainDb = -0.9f;
    else if (section == MixSection::Buildup)
        res.gainDb = -0.35f + 0.35f * p;

    if (isOutroFade && p > 0.92f)
    {
        const float u = std::clamp((p - 0.92f) / 0.08f, 0.0f, 1.0f);
        res.fadeScale01 = std::pow(1.0f - u, 2.2f);
        res.gainDb += 20.0f * std::log10(std::max(1.0e-4f, res.fadeScale01));
    }
    return res;
}

struct SectionContrastEq
{
    float subShelfDb = 0.0f;
    float airShelfDb = 0.0f;
};

// Applies subtle Breakdown/Buildup bandwidth pullback so Drop beat 1 hits with maximum bloom.
inline SectionContrastEq computeSectionContrastEq(MixSection section) noexcept
{
    SectionContrastEq eq;
    if (section == MixSection::Breakdown)
    {
        eq.subShelfDb = -1.0f;
        eq.airShelfDb = -1.0f;
    }
    else if (section == MixSection::Buildup)
    {
        eq.subShelfDb = -0.6f;
        eq.airShelfDb = -0.4f;
    }
    else if (section == MixSection::Drop)
    {
        eq.subShelfDb = 0.5f;
        eq.airShelfDb = 0.5f;
    }
    return eq;
}

// Progressively narrows stereo width across Buildup bars (1.0 -> 0.78) and snaps back to 1.0 on Drop.
inline float computeBuildupWidthCollapseScale(MixSection section, float buildupProgress01) noexcept
{
    if (section != MixSection::Buildup)
        return 1.0f;
    const float p = std::isfinite(buildupProgress01) ? std::clamp(buildupProgress01, 0.0f, 1.0f) : 0.5f;
    return std::clamp(1.0f - 0.22f * p, 0.78f, 1.0f);
}

struct SectionProblemSpotRefinement
{
    float extraMudDipDb = 0.0f;    // [-2.5..0.0 dB]
    float extraDeHarshDb = 0.0f;   // [-2.5..0.0 dB]
    float widthCapScale = 1.0f;    // [0.75..1.0]
};

// Converts recurring logged problem-spot issues for a given MixSection into bounded
// section-aware EQ and stereo-width refinements.
template <typename IssueRange>
inline SectionProblemSpotRefinement refineSectionTargetsFromProblemSpots(MixSection section,
                                                                         const IssueRange& issues) noexcept
{
    SectionProblemSpotRefinement out;
    int harshHits = 0;
    int mudHits = 0;
    int phaseHits = 0;
    const auto hasSub = [](const auto& text, const char* needle) noexcept -> bool {
        if constexpr (requires { text.find(needle); })
            return text.find(needle) != std::remove_cvref_t<decltype(text)>::npos;
        else
            return text.contains(needle);
    };
    for (const auto& entry : issues)
    {
        if (entry.section != section)
            continue;
        if (hasSub(entry.issue, "Harsh") || hasSub(entry.issue, "Sibil"))
            ++harshHits;
        if (hasSub(entry.issue, "Mud") || hasSub(entry.issue, "Low"))
            ++mudHits;
        if (hasSub(entry.issue, "Phase") || hasSub(entry.issue, "Mono"))
            ++phaseHits;
    }
    if (mudHits > 0)
        out.extraMudDipDb = -std::clamp(static_cast<float>(mudHits) * 0.65f, 0.0f, 2.5f);
    if (harshHits > 0)
        out.extraDeHarshDb = -std::clamp(static_cast<float>(harshHits) * 0.65f, 0.0f, 2.5f);
    if (phaseHits > 0)
        out.widthCapScale = std::clamp(1.0f - static_cast<float>(phaseHits) * 0.08f, 0.75f, 1.0f);
    return out;
}

} // namespace aiautopan
