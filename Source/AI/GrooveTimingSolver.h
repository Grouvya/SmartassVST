#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace aiautopan
{

struct GrooveTimingPlan
{
    float sidechainReleaseMs = 90.0f; // [45..180 ms] groove-synced bass recovery
    float reverbPreDelayMs = 18.0f;   // [8..45 ms]   1/64-1/32 note pre-delay
    float reverbDecayScale = 1.0f;    // [0.65..1.25] tightens tails at fast tempos
};

// Computes musically time-aligned sidechain release and reverb pre-delay/decay scaling
// from host BPM and kick transient punchiness so ducks and tails breathe with the groove.
inline GrooveTimingPlan computeGrooveTimingPlan(float hostBpm, float kickTransientRatio = 0.5f) noexcept
{
    GrooveTimingPlan plan;
    const float bpm = std::isfinite(hostBpm) ? std::clamp(hostBpm, 60.0f, 200.0f) : 124.0f;
    const float tr = std::isfinite(kickTransientRatio) ? std::clamp(kickTransientRatio, 0.0f, 1.0f) : 0.5f;

    const float quarterMs = 60000.0f / bpm;
    const float sixteenthMs = quarterMs * 0.25f;
    const float thirtySecondMs = quarterMs * 0.125f;

    // Punchy kicks allow tighter 16th-note recovery; boomy/long kicks need slightly smoother release
    const float releaseMult = 0.72f + (1.0f - tr) * 0.34f;
    plan.sidechainReleaseMs = std::clamp(sixteenthMs * releaseMult, 45.0f, 180.0f);
    plan.reverbPreDelayMs = std::clamp(thirtySecondMs * 0.5f, 8.0f, 45.0f);
    plan.reverbDecayScale = std::clamp(124.0f / bpm, 0.68f, 1.22f);
    return plan;
}

struct PocketAlignmentResult
{
    float pocketOffsetMs = 0.0f; // [0..8.0 ms] micro-timing delay nudge for pocket lock
    bool isLayback = false;      // true = deliberate groove layback; false = tight transient offset
};

// Computes sub-10ms micro-timing pocket alignment from BPM and transient punchiness.
// Locks soft bass attacks slightly behind sharp kick transients (avoiding phase smear),
// and adds subtle groove layback on snares/hats at mid/downtempo BPMs.
inline PocketAlignmentResult computePocketAlignment(float hostBpm,
                                                    int roleIndex,
                                                    float kickTransientRatio,
                                                    float trackTransientRatio) noexcept
{
    PocketAlignmentResult res;
    const float bpm = std::isfinite(hostBpm) ? std::clamp(hostBpm, 60.0f, 200.0f) : 124.0f;
    const float kickTr = std::isfinite(kickTransientRatio) ? std::clamp(kickTransientRatio, 0.0f, 1.0f) : 0.5f;
    const float tr = std::isfinite(trackTransientRatio) ? std::clamp(trackTransientRatio, 0.0f, 1.0f) : 0.5f;

    // Role indices: 1=Sub808, 2=BassReese, 3=SnareClap, 4=HiHatPerc
    if (roleIndex == 1 || roleIndex == 2)
    {
        if (kickTr > 0.45f && tr < 0.35f)
            res.pocketOffsetMs = std::clamp((kickTr - tr) * 3.2f, 0.0f, 2.2f);
    }
    else if (roleIndex == 3 || roleIndex == 4)
    {
        if (bpm <= 135.0f)
        {
            const float tempoScale = std::clamp(124.0f / bpm, 0.75f, 1.45f);
            res.pocketOffsetMs = std::clamp((1.4f + (1.0f - tr) * 1.6f) * tempoScale, 0.0f, 4.5f);
            res.isLayback = true;
        }
    }
    return res;
}

struct TempoEstimateResult
{
    bool valid = false;
    float estimatedBpm = 124.0f;
    float confidence = 0.0f; // [0..1]
    int downbeatSampleOffset = 0;
};

// Lightweight onset-flux autocorrelation tempo & downbeat estimator for Standalone / un-gridded audio.
inline TempoEstimateResult estimateAudioTempoFromOnsets(const float* monoSamples,
                                                        int numSamples,
                                                        double sampleRate) noexcept
{
    TempoEstimateResult out;
    if (monoSamples == nullptr || numSamples < 4096 || !std::isfinite(sampleRate) || sampleRate < 8000.0)
        return out;

    const int hop = std::max(128, static_cast<int>(std::llround(sampleRate * 0.010))); // ~10 ms frames
    const int numFrames = numSamples / hop;
    if (numFrames < 64)
        return out;

    std::vector<float> flux(static_cast<size_t>(numFrames), 0.0f);
    float prevE = 0.0f;
    int firstPeakFrame = 0;
    float maxFlux = 0.0f;
    for (int f = 0; f < numFrames; ++f)
    {
        double e = 0.0;
        const int base = f * hop;
        for (int i = 0; i < hop; ++i)
        {
            const float raw = monoSamples[base + i];
            const float s = std::isfinite(raw) ? raw : 0.0f;
            e += static_cast<double>(s) * static_cast<double>(s);
        }
        const float rms = static_cast<float>(std::sqrt(e / static_cast<double>(hop)));
        const float diff = std::max(0.0f, rms - prevE);
        flux[static_cast<size_t>(f)] = diff;
        if (diff > maxFlux)
        {
            maxFlux = diff;
            firstPeakFrame = f;
        }
        prevE = rms;
    }

    if (maxFlux < 1.0e-5f)
        return out;

    const double frameRate = sampleRate / static_cast<double>(hop);
    const int minLag = std::max(4, static_cast<int>(std::floor(frameRate * 60.0 / 180.0)));
    const int maxLag = std::min(numFrames / 2, static_cast<int>(std::ceil(frameRate * 60.0 / 70.0)));
    if (maxLag <= minLag)
        return out;

    double bestScore = 0.0;
    double meanScore = 0.0;
    int bestLag = minLag;
    int lagCount = 0;
    for (int lag = minLag; lag <= maxLag; ++lag)
    {
        double ac = 0.0;
        for (int f = 0; f + lag < numFrames; ++f)
            ac += static_cast<double>(flux[static_cast<size_t>(f)]) * static_cast<double>(flux[static_cast<size_t>(f + lag)]);
        ac /= static_cast<double>(numFrames - lag);
        meanScore += ac;
        ++lagCount;
        if (ac > bestScore)
        {
            bestScore = ac;
            bestLag = lag;
        }
    }

    if (lagCount <= 0 || bestScore <= 1.0e-10)
        return out;

    const double avg = meanScore / static_cast<double>(lagCount);
    out.valid = true;
    out.estimatedBpm = std::clamp(static_cast<float>(60.0 * frameRate / static_cast<double>(bestLag)), 70.0f, 180.0f);
    out.confidence = std::clamp(static_cast<float>((bestScore - avg) / (bestScore + 1.0e-9)), 0.0f, 1.0f);
    out.downbeatSampleOffset = (firstPeakFrame % bestLag) * hop;
    return out;
}

struct MusicalReverbSync
{
    float preDelay1_64Ms = 15.0f;
    float preDelay1_32Ms = 30.0f;
    float decayQuarterMs = 480.0f;
    float decayHalfMs = 960.0f;
};

// Snaps reverb pre-delay and decay tail to exact musical note subdivisions of hostBpm.
inline MusicalReverbSync computeMusicalReverbSync(float hostBpm) noexcept
{
    MusicalReverbSync s;
    const float bpm = std::isfinite(hostBpm) ? std::clamp(hostBpm, 60.0f, 200.0f) : 124.0f;
    const float quarterMs = 60000.0f / bpm;
    s.preDelay1_64Ms = quarterMs * 0.0625f;
    s.preDelay1_32Ms = quarterMs * 0.125f;
    s.decayQuarterMs = quarterMs;
    s.decayHalfMs = quarterMs * 2.0f;
    return s;
}

} // namespace aiautopan
