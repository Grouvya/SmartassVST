#pragma once

#include <juce_dsp/juce_dsp.h>
#include "../AI/AudioFeatures.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>

namespace aiautopan
{

struct StemRemixTelemetry
{
    std::array<float, 4> stemLevels { 0.0f, 0.0f, 0.0f, 0.0f };     // Live Bass, Drums, Vocals, Synths [0..1]
    std::array<float, 4> aiAutoGainsDb { 0.0f, 0.0f, 0.0f, 0.0f };  // Real-time AI rescue gain trims (dB)
    std::array<float, 6> subLaneGainsDb { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }; // v41.0: Kick, Snare, Hats, Gtr/Keys, Synths, Choir (dB)
    float adaptiveNoiseFloorDb = -60.0f;                            // v41.0: Tracked room/hiss noise floor (dBFS)
};

/**
 * Real-Time Zero-Latency AI 4-Stem Separator & Re-Mixer ("AI Stem Rescue").
 *
 * Takes a single badly mixed stereo track (muddy bass, buried vocals, weak drums,
 * harsh/out-of-phase synths), separates it in real time into 4 stems using
 * Linkwitz-Riley crossovers + Dual-Envelope Percussive/Tonal separation + Mid/Side
 * Vocal/Synth isolation, and runs an independent AI mixing chain on each stem:
 *
 *   Stem 0 (Bass < 180 Hz):      Forced club-mono, sub compression, auto-leveling, ducks for Drums
 *   Stem 1 (Drums / Perc):       Transient punch boost, crisp center anchor, triggers internal sidechain
 *   Stem 2 (Vocals / Lead Mid):  Center focus, presence lift, auto-rides above Synths, triggers vocal unmask
 *   Stem 3 (Synths / Wide):      310Hz mud scoop, internal Drum/Vocal ducking, Phase Guard, wide stereo sheen
 *
 * 100% real-time safe (zero heap allocations in processSample).
 */
class StemRemixEngine
{
public:
    void prepare(double sampleRate, int samplesPerBlock)
    {
        sr = (sampleRate > 8000.0) ? sampleRate : 44100.0;

        juce::dsp::ProcessSpec spec;
        spec.sampleRate = sr;
        spec.maximumBlockSize = static_cast<juce::uint32>(std::max(1, samplesPerBlock));
        spec.numChannels = 2;

        // 180 Hz Bass / Rest split
        bassLp.prepare(spec);
        bassLp.setType(juce::dsp::LinkwitzRileyFilterType::lowpass);
        bassLp.setCutoffFrequency(180.0f);
        bassHp.prepare(spec);
        bassHp.setType(juce::dsp::LinkwitzRileyFilterType::highpass);
        bassHp.setCutoffFrequency(180.0f);

        // 280 Hz & 4200 Hz Vocal core bandpass split
        voxLowHp.prepare(spec);
        voxLowHp.setType(juce::dsp::LinkwitzRileyFilterType::highpass);
        voxLowHp.setCutoffFrequency(280.0f);
        voxLowLp.prepare(spec);
        voxLowLp.setType(juce::dsp::LinkwitzRileyFilterType::lowpass);
        voxLowLp.setCutoffFrequency(280.0f);

        voxHighLp.prepare(spec);
        voxHighLp.setType(juce::dsp::LinkwitzRileyFilterType::lowpass);
        voxHighLp.setCutoffFrequency(4200.0f);
        voxHighHp.prepare(spec);
        voxHighHp.setType(juce::dsp::LinkwitzRileyFilterType::highpass);
        voxHighHp.setCutoffFrequency(4200.0f);
        voxHighAp.prepare(spec);
        voxHighAp.setType(juce::dsp::LinkwitzRileyFilterType::allpass);
        voxHighAp.setCutoffFrequency(4200.0f);
        voxLowAp.prepare(spec);
        voxLowAp.setType(juce::dsp::LinkwitzRileyFilterType::allpass);
        voxLowAp.setCutoffFrequency(280.0f);

        // v40.0 Steep 24 dB/oct LR4 crossovers for 10-stem sub-splits + all-pass phase alignment
        auto prepLr4 = [&spec](juce::dsp::LinkwitzRileyFilter<float>& f, juce::dsp::LinkwitzRileyFilterType t, float hz) {
            f.prepare(spec);
            f.setType(t);
            f.setCutoffFrequency(hz);
        };
        prepLr4(sub80Lp,   juce::dsp::LinkwitzRileyFilterType::lowpass,  80.0f);
        prepLr4(sub80Hp,   juce::dsp::LinkwitzRileyFilterType::highpass, 80.0f);
        prepLr4(kick450Lp, juce::dsp::LinkwitzRileyFilterType::lowpass,  450.0f);
        prepLr4(kick450Hp, juce::dsp::LinkwitzRileyFilterType::highpass, 450.0f);
        prepLr4(kick450Ap, juce::dsp::LinkwitzRileyFilterType::allpass,  450.0f);
        prepLr4(perc6k5Lp, juce::dsp::LinkwitzRileyFilterType::lowpass,  6500.0f);
        prepLr4(perc6k5Hp, juce::dsp::LinkwitzRileyFilterType::highpass, 6500.0f);
        prepLr4(air10kLp,     juce::dsp::LinkwitzRileyFilterType::lowpass,  10000.0f);
        prepLr4(air10kHp,     juce::dsp::LinkwitzRileyFilterType::highpass, 10000.0f);
        prepLr4(air10kAp,     juce::dsp::LinkwitzRileyFilterType::allpass,  10000.0f);
        prepLr4(airBand6k5Ap, juce::dsp::LinkwitzRileyFilterType::allpass,  6500.0f);
        prepLr4(airBand10kAp, juce::dsp::LinkwitzRileyFilterType::allpass,  10000.0f);
        prepLr4(voxBand450Ap, juce::dsp::LinkwitzRileyFilterType::allpass,  450.0f);

        const float srF = static_cast<float>(sr);
        widthSmoothCoeff = 1.0f - std::exp(-1.0f / (0.030f * srF));
        percMaskCoeff    = 1.0f - std::exp(-1.0f / (0.004f * srF));
        fastAttCoeff    = 1.0f - std::exp(-1.0f / (0.002f * srF));
        fastRelCoeff    = 1.0f - std::exp(-1.0f / (0.024f * srF));
        slowAttCoeff    = 1.0f - std::exp(-1.0f / (0.032f * srF));
        slowRelCoeff    = 1.0f - std::exp(-1.0f / (0.140f * srF));
        rmsTrackCoeff   = 1.0f - std::exp(-1.0f / (0.350f * srF));
        gainSmoothCoeff = 1.0f - std::exp(-1.0f / (0.220f * srF));
        scAttCoeff      = 1.0f - std::exp(-1.0f / (0.005f * srF));
        scRelCoeff      = 1.0f - std::exp(-1.0f / (0.105f * srF));
        synMudCoeff     = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 300.0f / srF), 0.001f, 0.5f);
        bassRumbleCoeff  = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 32.0f / srF), 0.0005f, 0.25f);
        voxHiCoeff       = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 3200.0f / srF), 0.01f, 0.85f);
        voxPresCoeff     = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 2200.0f / srF), 0.01f, 0.80f);
        synPocketLoCoeff = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 900.0f / srF), 0.005f, 0.65f);
        synPocketHiCoeff = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 3500.0f / srF), 0.01f, 0.85f);
        drumBoxCoeff     = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 250.0f / srF), 0.001f, 0.5f);
        drumHiCoeff      = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 4200.0f / srF), 0.01f, 0.85f);
        noiseDownCoeff   = 1.0f - std::exp(-1.0f / (0.080f * srF));
        noiseUpCoeff     = 1.0f - std::exp(-1.0f / (2.500f * srF));

        reset();
    }

    void reset() noexcept
    {
        bassLp.reset();
        bassHp.reset();
        voxLowHp.reset();
        voxLowLp.reset();
        voxHighLp.reset();
        voxHighHp.reset();
        voxHighAp.reset();
        voxLowAp.reset();
        bassAdaaPrev = 0.0f;
        synMidEnv = synSideEnv = 0.001f;
        widthMultSmoothed = 1.0f;
        stemCeilAdaaL = stemCeilAdaaR = 0.0f;
        bassRumbleHpState = 0.0f;
        voxMudLp = voxHiLp = voxPresLp = voxAdaaPrev = 0.0f;
        voxLevelEnv = 0.02f;
        voxHiEnv = 0.001f;
        voxCrossEnv = 0.0f;
        voxPowEnv = 0.001f;
        voxMidPowEnv = 0.001f;
        voxSidePowEnv = 0.001f;
        synPocketLoL = synPocketLoR = synPocketHiL = synPocketHiR = 0.0f;
        roomTailGainSmoothed = 1.0f;
        noiseFloorEnv = 0.002f;
        drumBoxLpL = drumBoxLpR = drumHiLpL = drumHiLpR = 0.0f;
        drumLevelEnv = 0.02f;
        drumHiEnv = 0.001f;
        sub80Lp.reset(); sub80Hp.reset();
        kick450Lp.reset(); kick450Hp.reset(); kick450Ap.reset();
        perc6k5Lp.reset(); perc6k5Hp.reset();
        air10kLp.reset(); air10kHp.reset(); air10kAp.reset();
        airBand6k5Ap.reset(); airBand10kAp.reset(); voxBand450Ap.reset();
        bandFastEnv.fill(0.001f);
        bandSlowEnv.fill(0.001f);
        bandPercMaskSmoothed.fill(0.0f);
        subLaneRmsEnv.fill(0.01f);
        subLaneGainLin.fill(1.0f);
        subLaneGainDb.fill(0.0f);

        drumScEnv = voxScEnv = 0.0f;
        cleanEnv.fill(0.01f);
        cleanGain.fill(1.0f);
        stemRmsEnv.fill(0.01f);
        aiGainLin.fill(1.0f);
        aiGainDb.fill(0.0f);
        synMudLpL = synMudLpR = 0.0f;
        telemetryCounter = 0;
        for (auto& a : atomicLevels) a.store(0.0f, std::memory_order_relaxed);
        for (auto& a : atomicAutoGainsDb) a.store(0.0f, std::memory_order_relaxed);
        for (auto& a : atomicSubLaneGainsDb) a.store(0.0f, std::memory_order_relaxed);
        atomicNoiseFloorDb.store(-54.0f, std::memory_order_relaxed);
    }

    // Process one stereo sample in-place (zero allocations)
    void processSample(float& l,
                       float& r,
                       GenreProfile genre,
                       float aiRescueStrength01,
                       const std::array<float, 4>& userTrimDb,
                       bool phaseGuardOn,
                       int soloStemIdx = 0) noexcept
    {
        const float fastAtt = fastAttCoeff;
        const float fastRel = fastRelCoeff;
        const float slowAtt = slowAttCoeff;
        const float slowRel = slowRelCoeff;
        const float rmsTrack = rmsTrackCoeff;
        const float gainSmooth = gainSmoothCoeff;
        const float scAtt = scAttCoeff;
        const float scRel = scRelCoeff;

        // 1. SEPARATE INTO 4 STEMS
        // Stem 0: Bass (< 180 Hz, forced club-mono to rescue muddy/wide stereo bass!)
        const float loL = bassLp.processSample(0, l);
        const float loR = bassLp.processSample(1, r);
        float bassStem = voxLowAp.processSample(0, 0.5f * (loL + loR));
        // v35.1: 32 Hz sub-rumble high-pass on Bass stem to clean mic thumps & DC on bad recordings
        bassRumbleHpState += bassRumbleCoeff * (bassStem - bassRumbleHpState);
        bassStem -= bassRumbleHpState;

        // Rest (>= 180 Hz)
        const float restL = bassHp.processSample(0, l);
        const float restR = bassHp.processSample(1, r);

        // 3-Band Independent Harmonic-Percussive Separation (v41.0: prevents vocal consonants/kicks from bleeding across bands)
        const float restDet = std::max(std::abs(restL), std::abs(restR));
        const float bandLowL  = voxHighAp.processSample(0, voxLowLp.processSample(0, restL));
        const float bandLowR  = voxHighAp.processSample(1, voxLowLp.processSample(1, restR));
        const float aboveLowL = voxLowHp.processSample(0, restL);
        const float aboveLowR = voxLowHp.processSample(1, restR);
        const float bandMidL  = voxHighLp.processSample(0, aboveLowL);
        const float bandMidR  = voxHighLp.processSample(1, aboveLowR);
        const float bandHiL   = voxHighHp.processSample(0, aboveLowL);
        const float bandHiR   = voxHighHp.processSample(1, aboveLowR);

        const std::array<float, 3> bandDet = {
            std::max(std::abs(bandLowL), std::abs(bandLowR)),
            std::max(std::abs(bandMidL), std::abs(bandMidR)),
            std::max(std::abs(bandHiL),  std::abs(bandHiR))
        };
        static constexpr std::array<float, 3> kBandThresh = { 0.10f, 0.18f, 0.10f };
        for (size_t b = 0; b < 3; ++b)
        {
            const float d = bandDet[b];
            bandFastEnv[b] += ((d > bandFastEnv[b]) ? fastAtt : fastRel) * (d - bandFastEnv[b]);
            bandSlowEnv[b] += ((d > bandSlowEnv[b]) ? slowAtt : slowRel) * (d - bandSlowEnv[b]);
            const float rawP = std::clamp((bandFastEnv[b] - bandSlowEnv[b]) / (bandFastEnv[b] + 0.012f) * 2.2f, 0.0f, 1.0f);
            const float shapedP = std::clamp((rawP - kBandThresh[b]) / (1.0f - kBandThresh[b]), 0.0f, 1.0f);
            bandPercMaskSmoothed[b] += percMaskCoeff * (shapedP - bandPercMaskSmoothed[b]);
        }

        const float kickMask  = bandPercMaskSmoothed[0];
        const float snareMask = bandPercMaskSmoothed[1];
        const float hatMask   = bandPercMaskSmoothed[2];

        // Stem 1: Drums / Percussion (reconstructed from per-band percussive components)
        float drumL = bandLowL * kickMask + bandMidL * snareMask + bandHiL * hatMask;
        float drumR = bandLowR * kickMask + bandMidR * snareMask + bandHiR * hatMask;

        // Sustained tonal bands (each independently shielded from other-band transients)
        const float belowVoxL = bandLowL * (1.0f - kickMask);
        const float belowVoxR = bandLowR * (1.0f - kickMask);
        const float voxBandL  = voxBand450Ap.processSample(0, bandMidL * (1.0f - snareMask));
        const float voxBandR  = voxBand450Ap.processSample(1, bandMidR * (1.0f - snareMask));
        const float airBandL  = airBand10kAp.processSample(0, airBand6k5Ap.processSample(0, bandHiL * (1.0f - hatMask)));
        const float airBandR  = airBand10kAp.processSample(1, airBand6k5Ap.processSample(1, bandHiR * (1.0f - hatMask)));

        // Stem 2: Vocals / Center Lead (Wiener M/S Soft Masking + Correlation Focus in 280 Hz - 4.2 kHz)
        const float rawVoxMid  = 0.5f * (voxBandL + voxBandR);
        const float voxBandSide = 0.5f * (voxBandL - voxBandR);
        voxCrossEnv += rmsTrack * (voxBandL * voxBandR - voxCrossEnv);
        voxPowEnv   += rmsTrack * (0.5f * (voxBandL * voxBandL + voxBandR * voxBandR) - voxPowEnv);
        voxMidPowEnv  += rmsTrack * (rawVoxMid * rawVoxMid - voxMidPowEnv);
        voxSidePowEnv += rmsTrack * (voxBandSide * voxBandSide - voxSidePowEnv);
        const float voxCorr = std::clamp(voxCrossEnv / (voxPowEnv + 1.0e-6f), -1.0f, 1.0f);
        const float wienerCenterMask = std::clamp(voxMidPowEnv / (voxMidPowEnv + voxSidePowEnv + 1.0e-7f), 0.35f, 1.0f);
        const float centerFocus = std::clamp((voxCorr - 0.35f) / 0.65f, 0.0f, 1.0f) * wienerCenterMask;
        float voxMid = rawVoxMid * (0.88f + 0.24f * wienerCenterMask)
                     * (1.0f + 0.12f * std::clamp(aiRescueStrength01, 0.0f, 1.0f) * centerFocus);

        // v38.0/v40.0/v41.0: 10-Stem Expansion with Steep 24 dB/oct LR4 Crossovers + Full Phase-Aligned All-Pass
        const float rawMidL = belowVoxL;
        const float rawMidR = belowVoxR;
        const float choirTrim = 1.0f - 0.15f * std::clamp(aiRescueStrength01, 0.0f, 1.0f) * centerFocus;
        const float rawChoirL = voxBandSide * choirTrim;
        const float rawChoirR = -voxBandSide * choirTrim;
        const float synthL  = airBandL;
        const float synthR  = airBandR;

        const float drumLowMidL = perc6k5Lp.processSample(0, drumL);
        const float drumLowMidR = perc6k5Lp.processSample(1, drumR);
        const float percAirL    = kick450Ap.processSample(0, perc6k5Hp.processSample(0, drumL));
        const float percAirR    = kick450Ap.processSample(1, perc6k5Hp.processSample(1, drumR));

        const float kickPunchL = air10kAp.processSample(0, kick450Lp.processSample(0, drumLowMidL));
        const float kickPunchR = air10kAp.processSample(1, kick450Lp.processSample(1, drumLowMidR));
        drumL = air10kAp.processSample(0, kick450Hp.processSample(0, drumLowMidL));
        drumR = air10kAp.processSample(1, kick450Hp.processSample(1, drumLowMidR));

        // 2. MEASURE LIVE PER-STEM LOUDNESS & COMPUTE REAL-TIME AI RESCUE GAINS
        const float eBass  = bassStem * bassStem;
        const float eDrums = 0.5f * (kickPunchL * kickPunchL + kickPunchR * kickPunchR
                                   + drumL * drumL + drumR * drumR
                                   + percAirL * percAirL + percAirR * percAirR);
        const float eVox   = voxMid * voxMid;
        const float eSynth = 0.5f * (synthL * synthL + synthR * synthR);

        stemRmsEnv[0] += rmsTrack * (eBass  - stemRmsEnv[0]);
        stemRmsEnv[1] += rmsTrack * (eDrums - stemRmsEnv[1]);
        stemRmsEnv[2] += rmsTrack * (eVox   - stemRmsEnv[2]);
        stemRmsEnv[3] += rmsTrack * (eSynth - stemRmsEnv[3]);

        const float rBass  = std::sqrt(stemRmsEnv[0] + 1e-8f);
        const float rDrums = std::sqrt(stemRmsEnv[1] + 1e-8f);
        const float rVox   = std::sqrt(stemRmsEnv[2] + 1e-8f);
        const float rSynth = std::sqrt(stemRmsEnv[3] + 1e-8f);
        const float totalR = rBass + rDrums + rVox + rSynth + 1e-5f;

        // Target stem ratios per genre (Bass, Drums, Vocals, Synths/Instruments)
        std::array<float, 4> targetRatio = { 0.28f, 0.26f, 0.24f, 0.22f };
        switch (genre)
        {
            case GenreProfile::TechnoHouse:         targetRatio = { 0.30f, 0.30f, 0.18f, 0.22f }; break;
            case GenreProfile::MelodicEDM:          targetRatio = { 0.26f, 0.24f, 0.26f, 0.24f }; break;
            case GenreProfile::DnBDubstepTrap:      targetRatio = { 0.32f, 0.30f, 0.18f, 0.20f }; break;
            case GenreProfile::SynthwaveAmbient:    targetRatio = { 0.22f, 0.20f, 0.26f, 0.32f }; break;
            case GenreProfile::PopRnBVocal:         targetRatio = { 0.24f, 0.24f, 0.32f, 0.20f }; break;
            case GenreProfile::HipHop808Drill:      targetRatio = { 0.33f, 0.25f, 0.27f, 0.15f }; break;
            case GenreProfile::RockIndieLive:       targetRatio = { 0.22f, 0.28f, 0.26f, 0.24f }; break;
            case GenreProfile::CinematicOrchestral: targetRatio = { 0.23f, 0.18f, 0.22f, 0.37f }; break;
            default: break;
        }

        const std::array<float, 4> actualRatio = {
            rBass / totalR, rDrums / totalR, rVox / totalR, rSynth / totalR
        };

        const float strength = std::clamp(aiRescueStrength01, 0.0f, 1.0f);
        for (size_t s = 0; s < 4; ++s)
        {
            const float curDb = 20.0f * std::log10(std::max(actualRatio[s], 0.02f));
            const float tgtDb = 20.0f * std::log10(targetRatio[s]);
            const float rescueDb = std::clamp((tgtDb - curDb) * 0.55f * strength, -6.0f, 6.0f);
            const float combinedDb = std::clamp(rescueDb + userTrimDb[s], -9.0f, 9.0f);
            aiGainDb[s] = rescueDb;
            const float targetLin = std::pow(10.0f, combinedDb / 20.0f);
            aiGainLin[s] += gainSmooth * (targetLin - aiGainLin[s]);
        }

        // 3. INDEPENDENT PER-STEM AI MIXING & INTERNAL CROSS-STEM SIDECHAINING
        // Drum & Vocal sidechain envelopes (v41.0: Kick-aware so 180-450 Hz Kick hits lock Bass ducking!)
        const float drumHit = std::max(std::max(std::abs(kickPunchL), std::abs(kickPunchR)),
                                       std::max(std::abs(drumL), std::abs(drumR)));
        drumScEnv += ((drumHit > drumScEnv) ? scAtt : scRel) * (drumHit - drumScEnv);

        const float voxHit = std::abs(voxMid);
        voxScEnv += ((voxHit > voxScEnv) ? scAtt : scRel) * (voxHit - voxScEnv);

        const float drumDuckBass  = 1.0f - std::clamp(drumScEnv * 2.4f, 0.0f, 0.45f) * strength;
        const float drumDuckSynth = 1.0f - std::clamp(drumScEnv * 2.2f, 0.0f, 0.40f) * strength;
        const float voxDuckSynth  = 1.0f - std::clamp(voxScEnv  * 2.0f, 0.0f, 0.35f) * strength;

        // Bass stem: v39.0/v40.0 24 dB/oct LR4 split into Sub-Bass (<80 Hz) & Upper Bass (80-180 Hz)
        const float sub80Stem = sub80Lp.processSample(0, bassStem);
        const float upperBassStem = sub80Hp.processSample(0, bassStem);
        float outSub80 = adaaTanh(sub80Stem * aiGainLin[0] * drumDuckBass * 1.12f, bassAdaaPrev) / 1.10f;
        float outUpperBass = upperBassStem * aiGainLin[0] * drumDuckBass;
        float outBass = outSub80 + outUpperBass;

        // v40.0 Independent Sub-Lane Auto-Leveling (Kick vs Snare vs Hats | Guitar/Keys vs Synths vs Choir)
        const std::array<float, 6> lanePow = {
            0.5f * (kickPunchL * kickPunchL + kickPunchR * kickPunchR),
            0.5f * (drumL * drumL + drumR * drumR),
            0.5f * (percAirL * percAirL + percAirR * percAirR),
            0.5f * (rawMidL * rawMidL + rawMidR * rawMidR),
            0.5f * (synthL * synthL + synthR * synthR),
            0.5f * (rawChoirL * rawChoirL + rawChoirR * rawChoirR)
        };
        for (size_t ln = 0; ln < 6; ++ln)
            subLaneRmsEnv[ln] += rmsTrack * (lanePow[ln] - subLaneRmsEnv[ln]);
        const float drumSubTotal = std::sqrt(subLaneRmsEnv[0] + 1e-8f) + std::sqrt(subLaneRmsEnv[1] + 1e-8f) + std::sqrt(subLaneRmsEnv[2] + 1e-8f) + 1e-5f;
        const float melSubTotal  = std::sqrt(subLaneRmsEnv[3] + 1e-8f) + std::sqrt(subLaneRmsEnv[4] + 1e-8f) + std::sqrt(subLaneRmsEnv[5] + 1e-8f) + 1e-5f;
        static constexpr std::array<float, 6> kLaneTargets = { 0.42f, 0.36f, 0.22f, 0.34f, 0.38f, 0.28f };
        for (size_t ln = 0; ln < 6; ++ln)
        {
            const float tot = (ln < 3) ? drumSubTotal : melSubTotal;
            const float ratio = std::max(0.04f, std::sqrt(subLaneRmsEnv[ln] + 1e-8f) / tot);
            const float diffDb = std::clamp((20.0f * std::log10(kLaneTargets[ln]) - 20.0f * std::log10(ratio)) * 0.35f * strength, -3.5f, 3.5f);
            subLaneGainDb[ln] = diffDb;
            subLaneGainLin[ln] += gainSmooth * (std::pow(10.0f, diffDb / 20.0f) - subLaneGainLin[ln]);
        }

        // Drums stem: per-band transient punch boost + v36.0 250 Hz boxiness scoop & >4.2 kHz harshness softener
        const float kickPunchBoost  = 1.0f + 0.22f * strength * kickMask;
        const float snarePunchBoost = 1.0f + 0.22f * strength * snareMask;
        // Stem 1 (Kick/LowDrums) + Stem 2 (Snare/MidDrums)
        float outKickL = kickPunchL * aiGainLin[1] * subLaneGainLin[0] * kickPunchBoost;
        float outKickR = kickPunchR * aiGainLin[1] * subLaneGainLin[0] * kickPunchBoost;
        float outDrumL = drumL * aiGainLin[1] * subLaneGainLin[1] * snarePunchBoost;
        float outDrumR = drumR * aiGainLin[1] * subLaneGainLin[1] * snarePunchBoost;
        drumBoxLpL += drumBoxCoeff * (outDrumL - drumBoxLpL);
        drumBoxLpR += drumBoxCoeff * (outDrumR - drumBoxLpR);
        outDrumL -= drumBoxLpL * 0.18f * strength;
        outDrumR -= drumBoxLpR * 0.18f * strength;
        const float absDrum = std::max(std::abs(outDrumL), std::abs(outDrumR));
        drumLevelEnv += ((absDrum > drumLevelEnv) ? slowAtt : slowRel) * (absDrum - drumLevelEnv);
        drumHiLpL += drumHiCoeff * (outDrumL - drumHiLpL);
        drumHiLpR += drumHiCoeff * (outDrumR - drumHiLpR);
        const float dHiL = outDrumL - drumHiLpL;
        const float dHiR = outDrumR - drumHiLpR;
        const float absDHi = std::max(std::abs(dHiL), std::abs(dHiR));
        drumHiEnv += ((absDHi > drumHiEnv) ? fastAtt : fastRel) * (absDHi - drumHiEnv);
        if (drumHiEnv > drumLevelEnv * 0.85f && drumHiEnv > 0.015f)
        {
            const float dAtten = 1.0f - std::clamp((drumHiEnv / (drumLevelEnv + 1e-4f) - 0.85f) * 0.50f * strength, 0.0f, 0.42f);
            outDrumL = drumHiLpL + dHiL * dAtten;
            outDrumR = drumHiLpR + dHiR * dAtten;
        }

        // Vocals stem: v35.1/v41.0 Bad-Recording Polisher (320 Hz mud scoop + phrase leveler + 2.2 kHz presence + ADAA warmth + sibilance tamer)
        voxMudLp += synMudCoeff * (voxMid - voxMudLp);
        float cleanVox = voxMid - voxMudLp * 0.20f * strength;
        const float absVox = std::abs(cleanVox);
        voxLevelEnv += ((absVox > voxLevelEnv) ? slowAtt : slowRel) * (absVox - voxLevelEnv);
        const float voxLevelGain = (voxLevelEnv > 0.012f)
            ? std::clamp(std::pow(0.085f / voxLevelEnv, 0.35f * strength), 0.72f, 1.45f)
            : 1.0f;
        cleanVox *= voxLevelGain;
        voxPresLp += voxPresCoeff * (cleanVox - voxPresLp);
        const float voxPresBand = cleanVox - voxPresLp;
        cleanVox += voxPresBand * (0.16f * strength);
        const float voxWarm = adaaTanh(cleanVox * 1.15f, voxAdaaPrev) / 1.12f;
        cleanVox += (voxWarm - cleanVox) * (0.22f * strength);
        voxHiLp += voxHiCoeff * (cleanVox - voxHiLp);
        const float voxHiBand = cleanVox - voxHiLp;
        const float absVoxHi = std::abs(voxHiBand);
        voxHiEnv += ((absVoxHi > voxHiEnv) ? fastAtt : fastRel) * (absVoxHi - voxHiEnv);
        const float postVoxRef = voxLevelEnv * voxLevelGain;
        if (voxHiEnv > postVoxRef * 0.75f && voxHiEnv > 0.015f)
        {
            const float sibAtten = 1.0f - std::clamp((voxHiEnv / (postVoxRef + 1e-4f) - 0.75f) * 0.55f * strength, 0.0f, 0.45f);
            cleanVox = voxHiLp + voxHiBand * sibAtten;
        }

        // v41.0 Adaptive Noise-Floor Tracker + Downward Expander (tracks actual room/hiss floor instead of fixed -46 dBFS)
        noiseFloorEnv += ((restDet < noiseFloorEnv) ? noiseDownCoeff : noiseUpCoeff) * (restDet - noiseFloorEnv);
        noiseFloorEnv = std::clamp(noiseFloorEnv, 0.0002f, 0.025f);
        const float gateThresh = std::max(0.003f, noiseFloorEnv * 2.2f);
        const float targetTailGate = (restDet < gateThresh)
            ? (1.0f - 0.55f * strength * (1.0f - restDet / gateThresh))
            : 1.0f;
        roomTailGainSmoothed += ((targetTailGate < roomTailGainSmoothed) ? slowAtt : fastAtt) * (targetTailGate - roomTailGainSmoothed);
        float outVox = cleanVox * aiGainLin[2] * roomTailGainSmoothed;

        // Stem 4 (Guitar/Keys body) + Stem 5 (Synths/Leads) + Stem 6 (Strings/Choir wide) + Stem 7/8 (Hats 6.5-10k + Air >10k via LR4)
        float outGtrL = rawMidL * aiGainLin[3] * subLaneGainLin[3] * drumDuckSynth * voxDuckSynth * roomTailGainSmoothed;
        float outGtrR = rawMidR * aiGainLin[3] * subLaneGainLin[3] * drumDuckSynth * voxDuckSynth * roomTailGainSmoothed;
        float outChoirL = rawChoirL * aiGainLin[3] * subLaneGainLin[5] * drumDuckSynth * voxDuckSynth * roomTailGainSmoothed;
        float outChoirR = rawChoirR * aiGainLin[3] * subLaneGainLin[5] * drumDuckSynth * voxDuckSynth * roomTailGainSmoothed;
        const float hats6kL = air10kLp.processSample(0, percAirL);
        const float hats6kR = air10kLp.processSample(1, percAirR);
        const float air10kL = air10kHp.processSample(0, percAirL);
        const float air10kR = air10kHp.processSample(1, percAirR);
        float outHatsL = hats6kL * aiGainLin[1] * subLaneGainLin[2] * (1.0f - 0.15f * strength);
        float outHatsR = hats6kR * aiGainLin[1] * subLaneGainLin[2] * (1.0f - 0.15f * strength);
        float outAirShimmerL = air10kL * aiGainLin[1] * subLaneGainLin[2] * (1.0f - 0.22f * strength);
        float outAirShimmerR = air10kR * aiGainLin[1] * subLaneGainLin[2] * (1.0f - 0.22f * strength);

        // Synths stem: sample-rate-normalized 300 Hz mud scoop + Dynamic 900-3500 Hz Vocal Pocket + Drum/Vocal ducking
        synMudLpL += synMudCoeff * (synthL - synMudLpL);
        synMudLpR += synMudCoeff * (synthR - synMudLpR);
        float cleanSynL = (synthL - synMudLpL * 0.22f * strength) * aiGainLin[3] * subLaneGainLin[4] * drumDuckSynth * voxDuckSynth * roomTailGainSmoothed;
        float cleanSynR = (synthR - synMudLpR * 0.22f * strength) * aiGainLin[3] * subLaneGainLin[4] * drumDuckSynth * voxDuckSynth * roomTailGainSmoothed;

        // Carve dynamic 900-3500 Hz vocal pocket on Choir/Wide Mid (280 Hz - 4.2 kHz) when Vocal stem is active
        synPocketLoL += synPocketLoCoeff * (outChoirL - synPocketLoL);
        synPocketLoR += synPocketLoCoeff * (outChoirR - synPocketLoR);
        synPocketHiL += synPocketHiCoeff * (outChoirL - synPocketHiL);
        synPocketHiR += synPocketHiCoeff * (outChoirR - synPocketHiR);
        const float choirVocBandL = synPocketHiL - synPocketLoL;
        const float choirVocBandR = synPocketHiR - synPocketLoR;
        const float pocketCarve = std::clamp(voxScEnv * 2.8f, 0.0f, 0.42f) * strength;
        outChoirL -= choirVocBandL * pocketCarve;
        outChoirR -= choirVocBandR * pocketCarve;

        // Widen synths smoothly using Mid/Side envelopes (zero audio-rate switching distortion!)
        const float synMid = 0.5f * (cleanSynL + cleanSynR);
        float synSide = 0.5f * (cleanSynL - cleanSynR);
        const float aMid = std::abs(synMid);
        const float aSide = std::abs(synSide);
        synMidEnv  += ((aMid  > synMidEnv)  ? fastAtt : slowRel) * (aMid  - synMidEnv);
        synSideEnv += ((aSide > synSideEnv) ? fastAtt : slowRel) * (aSide - synSideEnv);
        const float targetWidthMult = (phaseGuardOn && synSideEnv > synMidEnv * 1.8f) ? 0.72f : (1.0f + 0.25f * strength);
        widthMultSmoothed += widthSmoothCoeff * (targetWidthMult - widthMultSmoothed);
        synSide *= widthMultSmoothed;
        cleanSynL = synMid + synSide;
        cleanSynR = synMid - synSide;

        // v42.0 Stem Artifact & Noise Cleaner: per-stem adaptive downward expander. Fades out the low-level
        // residue/bleed/hiss that separation leaves in a stem when it should be silent, using the tracked noise floor.
        // Only acts below ~-52 dBFS (scaled by AI Rescue strength) so sustained musical content is untouched.
        auto cleanStem = [&](size_t idx, float& a, float& b) noexcept
        {
            const float d = std::max(std::abs(a), std::abs(b));
            cleanEnv[idx] += ((d > cleanEnv[idx]) ? fastAtt : slowRel) * (d - cleanEnv[idx]);
            const float thr = std::clamp(noiseFloorEnv * 1.5f, 0.0008f, 0.006f);
            float target = 1.0f;
            if (cleanEnv[idx] < thr)
                target = 1.0f - 0.65f * strength * (1.0f - cleanEnv[idx] / thr);
            cleanGain[idx] += ((target < cleanGain[idx]) ? slowAtt : fastAtt) * (target - cleanGain[idx]);
            a *= cleanGain[idx];
            b *= cleanGain[idx];
        };
        {
            float voxDup = outVox;
            cleanStem(0, outVox, voxDup);
            outVox = voxDup;
            cleanStem(1, outGtrL, outGtrR);
            cleanStem(2, cleanSynL, cleanSynR);
            cleanStem(3, outChoirL, outChoirR);
            cleanStem(4, outHatsL, outHatsR);
            cleanStem(5, outAirShimmerL, outAirShimmerR);
            cleanStem(6, outDrumL, outDrumR);
        }

        // 4. RE-SUM ALL 10 RESCUED STEMS (OR SOLO AUDITION ONE STEM) WITH ADAA -0.3 dBFS SOFT CEILING
        float sumL = outBass + outKickL + outDrumL + outVox + outGtrL + cleanSynL + outChoirL + outHatsL + outAirShimmerL;
        float sumR = outBass + outKickR + outDrumR + outVox + outGtrR + cleanSynR + outChoirR + outHatsR + outAirShimmerR;
        if (soloStemIdx == 1)       { sumL = outSub80;       sumR = outSub80; }
        else if (soloStemIdx == 2)  { sumL = outUpperBass;   sumR = outUpperBass; }
        else if (soloStemIdx == 3)  { sumL = outKickL;       sumR = outKickR; }
        else if (soloStemIdx == 4)  { sumL = outDrumL;       sumR = outDrumR; }
        else if (soloStemIdx == 5)  { sumL = outVox;         sumR = outVox; }
        else if (soloStemIdx == 6)  { sumL = outGtrL;        sumR = outGtrR; }
        else if (soloStemIdx == 7)  { sumL = cleanSynL;      sumR = cleanSynR; }
        else if (soloStemIdx == 8)  { sumL = outChoirL;      sumR = outChoirR; }
        else if (soloStemIdx == 9)  { sumL = outHatsL;       sumR = outHatsR; }
        else if (soloStemIdx == 10) { sumL = outAirShimmerL; sumR = outAirShimmerR; }

        auto softCeil = [](float x, float& prev) noexcept -> float {
            constexpr float kKnee = 0.85f;
            constexpr float kCeil = 0.966f;
            const float ax = std::abs(x);
            const float excess = (ax > kKnee) ? ((ax - kKnee) / (kCeil - kKnee)) : 0.0f;
            const float t = adaaTanh(excess, prev);
            if (ax <= kKnee)
                return x;
            const float shaped = kKnee + (kCeil - kKnee) * t;
            return (x >= 0.0f) ? shaped : -shaped;
        };
        l = softCeil(sumL, stemCeilAdaaL);
        r = softCeil(sumR, stemCeilAdaaR);

        // Publish telemetry periodically (lock-free atomics)
        if ((++telemetryCounter & 63) == 0)
        {
            atomicLevels[0].store(std::clamp(rBass * 3.5f, 0.0f, 1.0f), std::memory_order_relaxed);
            atomicLevels[1].store(std::clamp(rDrums * 3.5f, 0.0f, 1.0f), std::memory_order_relaxed);
            atomicLevels[2].store(std::clamp(rVox * 3.5f, 0.0f, 1.0f), std::memory_order_relaxed);
            atomicLevels[3].store(std::clamp(rSynth * 3.5f, 0.0f, 1.0f), std::memory_order_relaxed);
            for (size_t s = 0; s < 4; ++s)
                atomicAutoGainsDb[s].store(aiGainDb[s], std::memory_order_relaxed);
            for (size_t ln = 0; ln < 6; ++ln)
                atomicSubLaneGainsDb[ln].store(subLaneGainDb[ln], std::memory_order_relaxed);
            atomicNoiseFloorDb.store(20.0f * std::log10(std::max(noiseFloorEnv, 1.0e-5f)), std::memory_order_relaxed);
        }
    }

    StemRemixTelemetry getTelemetry() const noexcept
    {
        StemRemixTelemetry t;
        for (size_t s = 0; s < 4; ++s)
        {
            t.stemLevels[s] = atomicLevels[s].load(std::memory_order_relaxed);
            t.aiAutoGainsDb[s] = atomicAutoGainsDb[s].load(std::memory_order_relaxed);
        }
        for (size_t ln = 0; ln < 6; ++ln)
            t.subLaneGainsDb[ln] = atomicSubLaneGainsDb[ln].load(std::memory_order_relaxed);
        t.adaptiveNoiseFloorDb = atomicNoiseFloorDb.load(std::memory_order_relaxed);
        return t;
    }

private:
    static float tanhF1(float x) noexcept
    {
        const float ax = std::abs(x);
        return ax + std::log1p(std::exp(-2.0f * ax)) - 0.69314718056f;
    }
    static float adaaTanh(float x, float& xPrev) noexcept
    {
        const float diff = x - xPrev;
        const float y = (std::abs(diff) < 1.0e-4f)
            ? std::tanh(0.5f * (x + xPrev))
            : (tanhF1(x) - tanhF1(xPrev)) / diff;
        xPrev = x;
        return y;
    }

    double sr = 44100.0;

    juce::dsp::LinkwitzRileyFilter<float> bassLp;
    juce::dsp::LinkwitzRileyFilter<float> bassHp;
    juce::dsp::LinkwitzRileyFilter<float> voxLowHp;
    juce::dsp::LinkwitzRileyFilter<float> voxLowLp;
    juce::dsp::LinkwitzRileyFilter<float> voxHighLp;
    juce::dsp::LinkwitzRileyFilter<float> voxHighHp;
    juce::dsp::LinkwitzRileyFilter<float> voxHighAp;
    juce::dsp::LinkwitzRileyFilter<float> voxLowAp;

    float fastAttCoeff = 0.011f, fastRelCoeff = 0.001f;
    float slowAttCoeff = 0.0007f, slowRelCoeff = 0.00016f;
    float rmsTrackCoeff = 0.00006f, gainSmoothCoeff = 0.0001f;
    float scAttCoeff = 0.0045f, scRelCoeff = 0.0002f;
    float synMudCoeff = 0.042f;
    float bassAdaaPrev = 0.0f;
    float widthSmoothCoeff = 0.0008f;
    float synMidEnv = 0.001f, synSideEnv = 0.001f;
    float widthMultSmoothed = 1.0f;
    float stemCeilAdaaL = 0.0f, stemCeilAdaaR = 0.0f;

    // v35.1/v41.0 Bad-recording stem automix, correlation focus, presence & adaptive noise-floor state
    float bassRumbleCoeff = 0.0045f;
    float voxHiCoeff = 0.36f;
    float voxPresCoeff = 0.27f;
    float synPocketLoCoeff = 0.12f;
    float synPocketHiCoeff = 0.39f;
    float noiseDownCoeff = 0.0003f;
    float noiseUpCoeff = 0.00001f;
    float bassRumbleHpState = 0.0f;
    float voxMudLp = 0.0f, voxHiLp = 0.0f, voxPresLp = 0.0f, voxAdaaPrev = 0.0f;
    float voxLevelEnv = 0.02f, voxHiEnv = 0.001f;
    float voxCrossEnv = 0.0f, voxPowEnv = 0.001f;
    float voxMidPowEnv = 0.001f, voxSidePowEnv = 0.001f;
    float synPocketLoL = 0.0f, synPocketLoR = 0.0f;
    float synPocketHiL = 0.0f, synPocketHiR = 0.0f;
    float roomTailGainSmoothed = 1.0f;
    float noiseFloorEnv = 0.002f;

    // v36.0 Drum-stem boxiness & harshness tamer
    float drumBoxCoeff = 0.035f;
    float drumHiCoeff = 0.45f;
    float drumBoxLpL = 0.0f, drumBoxLpR = 0.0f;
    float drumHiLpL = 0.0f, drumHiLpR = 0.0f;
    float drumLevelEnv = 0.02f, drumHiEnv = 0.001f;

    // v40.0/v41.0 Steep 24 dB/oct LR4 crossovers + all-pass alignment + 3-band HPR + sub-lane auto-leveling
    juce::dsp::LinkwitzRileyFilter<float> sub80Lp, sub80Hp;
    juce::dsp::LinkwitzRileyFilter<float> kick450Lp, kick450Hp, kick450Ap;
    juce::dsp::LinkwitzRileyFilter<float> perc6k5Lp, perc6k5Hp;
    juce::dsp::LinkwitzRileyFilter<float> air10kLp, air10kHp, air10kAp;
    juce::dsp::LinkwitzRileyFilter<float> airBand6k5Ap, airBand10kAp, voxBand450Ap;
    float percMaskCoeff = 0.006f;
    std::array<float, 3> bandFastEnv { 0.001f, 0.001f, 0.001f };
    std::array<float, 3> bandSlowEnv { 0.001f, 0.001f, 0.001f };
    std::array<float, 3> bandPercMaskSmoothed { 0.0f, 0.0f, 0.0f };
    std::array<float, 6> subLaneRmsEnv { 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f };
    std::array<float, 6> subLaneGainLin { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    std::array<float, 6> subLaneGainDb { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    std::array<float, 7> cleanEnv { 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f };
    std::array<float, 7> cleanGain { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    float drumScEnv = 0.0f;
    float voxScEnv = 0.0f;
    float synMudLpL = 0.0f;
    float synMudLpR = 0.0f;

    std::array<float, 4> stemRmsEnv { 0.01f, 0.01f, 0.01f, 0.01f };
    std::array<float, 4> aiGainLin { 1.0f, 1.0f, 1.0f, 1.0f };
    std::array<float, 4> aiGainDb { 0.0f, 0.0f, 0.0f, 0.0f };

    std::array<std::atomic<float>, 4> atomicLevels {};
    std::array<std::atomic<float>, 4> atomicAutoGainsDb {};
    std::array<std::atomic<float>, 6> atomicSubLaneGainsDb {};
    std::atomic<float> atomicNoiseFloorDb { -60.0f };
    uint32_t telemetryCounter = 0;
};

} // namespace aiautopan
