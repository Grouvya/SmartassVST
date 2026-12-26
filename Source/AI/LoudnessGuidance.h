#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

namespace aiautopan
{

inline std::optional<float> estimateLoudnessPeakPressure(float measuredLufs,
                                                         float targetLufs,
                                                         float truePeakDbTp,
                                                         float ceilingDbTp) noexcept
{
    if (!std::isfinite(measuredLufs) || measuredLufs <= -70.0f
        || !std::isfinite(targetLufs) || !std::isfinite(truePeakDbTp)
        || !std::isfinite(ceilingDbTp))
        return std::nullopt;
    const float gainDb = targetLufs - measuredLufs;
    if (gainDb <= 0.0f)
        return 0.0f;
    return std::max(0.0f, truePeakDbTp + gainDb - ceilingDbTp);
}

struct Iso226FatigueResult
{
    float fatigueScore01 = 0.0f;   // [0..1] 2.5-5 kHz ear-fatigue index
    float presenceCompDb = 0.0f;   // [-2.2..0.0 dB] fatigue-taming 3.2 kHz attenuation
    float lowEndContourDb = 0.0f;  // [0.0..+2.5 dB] Fletcher-Munson quiet-level bass contour
    float highAirContourDb = 0.0f; // [0.0..+1.8 dB] Fletcher-Munson quiet-level air contour
};

// Computes ISO 226 equal-loudness contour compensation and 2.5-5 kHz listener-fatigue guard.
inline Iso226FatigueResult computeIso226FatigueAndContour(float integratedLufs,
                                                         float midHigh2to5kShare,
                                                         float listeningLevelLufs = -14.0f) noexcept
{
    Iso226FatigueResult out;
    const float lufs = std::isfinite(integratedLufs) ? integratedLufs : -14.0f;
    const float share = std::isfinite(midHigh2to5kShare) ? std::clamp(midHigh2to5kShare, 0.0f, 1.0f) : 0.20f;
    const float listen = std::isfinite(listeningLevelLufs) ? std::clamp(listeningLevelLufs, -30.0f, -5.0f) : -14.0f;

    const float loudStress = std::clamp((lufs + 12.0f) / 6.0f, 0.0f, 1.0f);
    const float harshStress = std::clamp((share - 0.24f) / 0.22f, 0.0f, 1.0f);
    out.fatigueScore01 = std::clamp(0.45f * loudStress + 0.55f * harshStress, 0.0f, 1.0f);
    out.presenceCompDb = (out.fatigueScore01 > 0.30f)
        ? -std::clamp((out.fatigueScore01 - 0.30f) * 3.0f, 0.0f, 2.2f)
        : 0.0f;

    // Quiet monitoring (-18..-26 LUFS) loses perceived bass and air per ISO 226
    const float quietDropDb = std::max(0.0f, -14.0f - listen);
    out.lowEndContourDb = std::clamp(quietDropDb * 0.22f, 0.0f, 2.5f);
    out.highAirContourDb = std::clamp(quietDropDb * 0.14f, 0.0f, 1.8f);
    return out;
}

struct LoudnessTargetAdvice
{
    int recommendedTargetIndex = 0; // 0=ClubPA (-7), 1=Streaming (-14), 2=Vinyl (-9)
    float recommendedLufs = -14.0f;
    const char* reason = "Balanced streaming target";
};

// Context-aware Loudness Target Advisor from dynamic crest factor, genre, and BPM.
inline LoudnessTargetAdvice adviseLoudnessTarget(float dynamicRangePlr,
                                                 int genreIdx,
                                                 float bpm) noexcept
{
    LoudnessTargetAdvice adv;
    const float plr = std::isfinite(dynamicRangePlr) ? dynamicRangePlr : 10.0f;
    const float safeBpm = std::isfinite(bpm) ? bpm : 124.0f;
    const bool isClubGenre = (genreIdx == 0 || genreIdx == 1 || genreIdx == 2 || genreIdx == 5);
    if (plr > 13.0f || genreIdx == 6 || genreIdx == 7)
    {
        adv.recommendedTargetIndex = 1; // Streaming (-14 LUFS)
        adv.recommendedLufs = -14.0f;
        adv.reason = "High dynamic range or acoustic genre: preserve transients at -14 LUFS.";
    }
    else if (isClubGenre && plr <= 9.5f && safeBpm >= 118.0f)
    {
        adv.recommendedTargetIndex = 0; // ClubPA (-7 LUFS)
        adv.recommendedLufs = -7.0f;
        adv.reason = "Dense club/electronic track: -7 LUFS Club PA target.";
    }
    else
    {
        adv.recommendedTargetIndex = 2; // Vinyl (-9 LUFS)
        adv.recommendedLufs = -9.0f;
        adv.reason = "Moderate dynamics: -9 LUFS warm punch target.";
    }
    return adv;
}

}
