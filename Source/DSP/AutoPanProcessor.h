#pragma once

#include <juce_dsp/juce_dsp.h>
#include "StemRemixEngine.h"
#include "CompressorMeter.h"
#include "../AI/DynamicMasking.h"
#include <algorithm>
#include <array>
#include <cmath>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  #include <emmintrin.h>
  #ifndef SMARTASS_HAS_SSE2
    #define SMARTASS_HAS_SSE2 1
  #endif
#endif

namespace aiautopan
{

inline constexpr double kTwoPi = 6.28318530717958647692;

inline float finiteClamp(float value, float minVal, float maxVal, float fallback) noexcept
{
    return std::isfinite(value) ? std::clamp(value, minVal, maxVal) : fallback;
}

struct StereoBiquad
{
    void reset() noexcept
    {
        z1L = z2L = z1R = z2R = 0.0f;
        lastSampleRate = 0.0;
        lastQ = 0.0f;
        lastGainDb = 0.0f;
    }

    void setIdentity() noexcept
    {
        b0 = 1.0f; b1 = 0.0f; b2 = 0.0f; a1 = 0.0f; a2 = 0.0f;
        reset();
    }

    void setPeak(double sampleRate, float freqHz, float q, float gainDb) noexcept
    {
        const double sr = std::max(8000.0, sampleRate);
        if (std::abs(sr - lastSampleRate) < 1.0 && std::abs(q - lastQ) < 0.02f
            && std::abs(gainDb - lastGainDb) < 0.04f && std::abs(freqHz - lastFreq) < 2.0f)
            return;
        lastSampleRate = sr;
        lastQ = q;
        lastGainDb = gainDb;
        lastFreq = freqHz;

        const double A = std::pow(10.0, static_cast<double>(gainDb) / 40.0);
        const double w0 = 6.28318530717958647692 * std::clamp(static_cast<double>(freqHz), 20.0, sr * 0.45) / sr;
        const double cosW0 = std::cos(w0);
        const double alpha = std::sin(w0) / (2.0 * static_cast<double>(std::max(0.1f, q)));

        const double a0 = 1.0 + alpha / A;
        b0 = static_cast<float>((1.0 + alpha * A) / a0);
        b1 = static_cast<float>((-2.0 * cosW0) / a0);
        b2 = static_cast<float>((1.0 - alpha * A) / a0);
        a1 = static_cast<float>((-2.0 * cosW0) / a0);
        a2 = static_cast<float>((1.0 - alpha / A) / a0);
    }

    void setHighShelf(double sampleRate, float freqHz, float gainDb) noexcept
    {
        const double sr = std::max(8000.0, sampleRate);
        if (std::abs(sr - lastSampleRate) < 1.0 && std::abs(lastQ - 0.7071f) < 0.02f
            && std::abs(gainDb - lastGainDb) < 0.04f && std::abs(freqHz - lastFreq) < 2.0f)
            return;
        lastSampleRate = sr;
        lastQ = 0.7071f;
        lastGainDb = gainDb;
        lastFreq = freqHz;

        const double A = std::pow(10.0, static_cast<double>(gainDb) / 40.0);
        const double w0 = 6.28318530717958647692 * std::clamp(static_cast<double>(freqHz), 200.0, sr * 0.45) / sr;
        const double cosW0 = std::cos(w0);
        const double sinW0 = std::sin(w0);
        const double alpha = sinW0 * 0.7071067811865475;
        const double twoSqrtAAlpha = 2.0 * std::sqrt(A) * alpha;

        const double a0 = (A + 1.0) - (A - 1.0) * cosW0 + twoSqrtAAlpha;
        b0 = static_cast<float>((A * ((A + 1.0) + (A - 1.0) * cosW0 + twoSqrtAAlpha)) / a0);
        b1 = static_cast<float>((-2.0 * A * ((A - 1.0) + (A + 1.0) * cosW0)) / a0);
        b2 = static_cast<float>((A * ((A + 1.0) + (A - 1.0) * cosW0 - twoSqrtAAlpha)) / a0);
        a1 = static_cast<float>((2.0 * ((A - 1.0) - (A + 1.0) * cosW0)) / a0);
        a2 = static_cast<float>(((A + 1.0) - (A - 1.0) * cosW0 - twoSqrtAAlpha) / a0);
    }

    void setLowShelf(double sampleRate, float freqHz, float gainDb) noexcept
    {
        const double sr = std::max(8000.0, sampleRate);
        if (std::abs(sr - lastSampleRate) < 1.0 && std::abs(lastQ - 0.7071f) < 0.02f
            && std::abs(gainDb - lastGainDb) < 0.04f && std::abs(freqHz - lastFreq) < 2.0f)
            return;
        lastSampleRate = sr;
        lastQ = 0.7071f;
        lastGainDb = gainDb;
        lastFreq = freqHz;

        const double A = std::pow(10.0, static_cast<double>(gainDb) / 40.0);
        const double w0 = 6.28318530717958647692 * std::clamp(static_cast<double>(freqHz), 20.0, sr * 0.45) / sr;
        const double cosW0 = std::cos(w0);
        const double sinW0 = std::sin(w0);
        const double alpha = sinW0 * 0.7071067811865475;
        const double twoSqrtAAlpha = 2.0 * std::sqrt(A) * alpha;

        const double a0 = (A + 1.0) + (A - 1.0) * cosW0 + twoSqrtAAlpha;
        b0 = static_cast<float>((A * ((A + 1.0) - (A - 1.0) * cosW0 + twoSqrtAAlpha)) / a0);
        b1 = static_cast<float>((2.0 * A * ((A - 1.0) - (A + 1.0) * cosW0)) / a0);
        b2 = static_cast<float>((A * ((A + 1.0) - (A - 1.0) * cosW0 - twoSqrtAAlpha)) / a0);
        a1 = static_cast<float>((-2.0 * ((A - 1.0) + (A + 1.0) * cosW0)) / a0);
        a2 = static_cast<float>(((A + 1.0) + (A - 1.0) * cosW0 - twoSqrtAAlpha) / a0);
    }

    void setHighPass(double sampleRate, float freqHz, float q = 0.7071f) noexcept
    {
        const double sr = std::max(8000.0, sampleRate);
        if (std::abs(sr - lastSampleRate) < 1.0 && std::abs(q - lastQ) < 0.02f
            && std::abs(freqHz - lastFreq) < 2.0f && lastGainDb > 900.0f)
            return;
        lastSampleRate = sr;
        lastQ = q;
        lastFreq = freqHz;
        lastGainDb = 999.0f;
        const double w0 = 6.28318530717958647692 * std::clamp(static_cast<double>(freqHz), 20.0, sr * 0.45) / sr;
        const double cosW0 = std::cos(w0);
        const double alpha = std::sin(w0) / (2.0 * static_cast<double>(std::max(0.1f, q)));
        const double a0 = 1.0 + alpha;
        b0 = static_cast<float>(((1.0 + cosW0) * 0.5) / a0);
        b1 = static_cast<float>((-(1.0 + cosW0)) / a0);
        b2 = static_cast<float>(((1.0 + cosW0) * 0.5) / a0);
        a1 = static_cast<float>((-2.0 * cosW0) / a0);
        a2 = static_cast<float>((1.0 - alpha) / a0);
    }

    float magnitudeAtOmega(double w) const noexcept
    {
        if (lastSampleRate <= 0.0 || (std::abs(b0 - 1.0f) < 1e-6f && std::abs(b1) < 1e-6f && std::abs(a1) < 1e-6f))
            return 1.0f;
        const double c1 = std::cos(w);
        const double s1 = std::sin(w);
        const double c2 = std::cos(2.0 * w);
        const double s2 = std::sin(2.0 * w);
        const double numRe = static_cast<double>(b0) + static_cast<double>(b1) * c1 + static_cast<double>(b2) * c2;
        const double numIm = -(static_cast<double>(b1) * s1 + static_cast<double>(b2) * s2);
        const double denRe = 1.0 + static_cast<double>(a1) * c1 + static_cast<double>(a2) * c2;
        const double denIm = -(static_cast<double>(a1) * s1 + static_cast<double>(a2) * s2);
        const double denMagSq = std::max(1.0e-12, denRe * denRe + denIm * denIm);
        const double magSq = (numRe * numRe + numIm * numIm) / denMagSq;
        return static_cast<float>(std::sqrt(std::max(0.0, magSq)));
    }

    void setLowPass(double sampleRate, float freqHz, float q = 0.7071f) noexcept
    {
        const double sr = std::max(8000.0, sampleRate);
        if (std::abs(sr - lastSampleRate) < 1.0 && std::abs(q - lastQ) < 0.02f
            && std::abs(freqHz - lastFreq) < 2.0f && lastGainDb < -900.0f)
            return;
        lastSampleRate = sr;
        lastQ = q;
        lastFreq = freqHz;
        lastGainDb = -999.0f;
        const double w0 = 6.28318530717958647692 * std::clamp(static_cast<double>(freqHz), 20.0, sr * 0.45) / sr;
        const double cosW0 = std::cos(w0);
        const double alpha = std::sin(w0) / (2.0 * static_cast<double>(std::max(0.1f, q)));
        const double a0 = 1.0 + alpha;
        b0 = static_cast<float>(((1.0 - cosW0) * 0.5) / a0);
        b1 = static_cast<float>((1.0 - cosW0) / a0);
        b2 = static_cast<float>(((1.0 - cosW0) * 0.5) / a0);
        a1 = static_cast<float>((-2.0 * cosW0) / a0);
        a2 = static_cast<float>((1.0 - alpha) / a0);
    }

    void processStereo(float& l, float& r) noexcept
    {
#if defined(SMARTASS_HAS_SSE2)
        // v44.0: Dual-channel SSE2 SIMD DF-II Transposed Biquad (processes Left & Right simultaneously)
        const __m128 inVec  = _mm_set_ps(0.0f, 0.0f, r, l);
        const __m128 z1Vec  = _mm_set_ps(0.0f, 0.0f, z1R, z1L);
        const __m128 z2Vec  = _mm_set_ps(0.0f, 0.0f, z2R, z2L);
        const __m128 outVec = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(b0), inVec), z1Vec);
        const __m128 nz1    = _mm_add_ps(_mm_sub_ps(_mm_mul_ps(_mm_set1_ps(b1), inVec),
                                                    _mm_mul_ps(_mm_set1_ps(a1), outVec)), z2Vec);
        const __m128 nz2    = _mm_sub_ps(_mm_mul_ps(_mm_set1_ps(b2), inVec),
                                         _mm_mul_ps(_mm_set1_ps(a2), outVec));
        alignas(16) float oA[4], z1A[4], z2A[4];
        _mm_store_ps(oA, outVec);
        _mm_store_ps(z1A, nz1);
        _mm_store_ps(z2A, nz2);
        l = oA[0];   r = oA[1];
        z1L = z1A[0]; z1R = z1A[1];
        z2L = z2A[0]; z2R = z2A[1];
#else
        const float outL = b0 * l + z1L;
        z1L = b1 * l - a1 * outL + z2L;
        z2L = b2 * l - a2 * outL;
        l = outL;

        const float outR = b0 * r + z1R;
        z1R = b1 * r - a1 * outR + z2R;
        z2R = b2 * r - a2 * outR;
        r = outR;
#endif
    }

    double lastSampleRate = 0.0;
    float lastQ = 0.0f;
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float z1L = 0.0f, z2L = 0.0f, z1R = 0.0f, z2R = 0.0f;
    float lastGainDb = 0.0f;
    float lastFreq = 1000.0f;
};

/**
 * Full v3.0 Electronic AI Mixing & Mastering DSP Chain (zero heap allocations):
 *  1. 4-Band AI Unmasking EQ + Reference Track Tonal Tilt
 *  2. AI Dynamic Resonance Tamer / De-Harsh Notch (Q=3.2)
 *  3. AI Role-Adaptive Transient Shaper (punch vs smooth)
 *  4. AI Role-Adaptive Harmonic Saturation & Sub-Harmonic Exciter
 *  5. Zero-Routing AI Sidechain Ducker (Kick + Lead envelopes)
 *  6. AI Mid/Side Stereo Width + Club Phase Guard
 *  7. AI 3D Front-to-Back Depth (air high-shelf + subtle early reflections)
 *  8. Constant-Power Panner + BPM-Synced AI Motion + Club Bass Mono Crossover
 *  9. Master Bus AI Glue Compression + Soft-Clip Safety Limiter (MasterBus mode)
 * 10. AI Auto-Gain Staging + Wet/Dry Mix + Club Mono Check
 */
// ============================================================================
// v47.0: 8-Channel Modulated Hadamard FDN Stereo Reverb
// Zero-allocation audio-thread FDN with mutually incommensurate prime delay
// lengths, orthonormal Fast Walsh-Hadamard feedback matrix (passive BIBO-safe),
// per-line 1-pole HF damping, quadrature LFO tap diffusion, and stereo width.
// ============================================================================
struct HadamardFdnReverb
{
    static constexpr int kNumLines = 8;

    struct Parameters
    {
        float roomSize   = 0.50f;
        float damping    = 0.50f;
        float wetLevel   = 1.0f;
        float dryLevel   = 0.0f;
        float width      = 1.0f;
        bool  freezeMode = false;
    };

    void prepare(double newSampleRate, int /*maxBlockSize*/)
    {
        sampleRate = std::max(8000.0, newSampleRate);
        const size_t minCap = static_cast<size_t>(std::ceil(sampleRate * 0.115)) + 64u;
        size_t pow2Cap = 1024u;
        while (pow2Cap < minCap)
            pow2Cap <<= 1u;
        mask = pow2Cap - 1u;
        for (int i = 0; i < kNumLines; ++i)
            delayLines[static_cast<size_t>(i)].assign(pow2Cap, 0.0f);
        reset();
        updateCoefficients();
    }

    void reset() noexcept
    {
        writePos = 0u;
        modPhase = 0.0;
        for (int i = 0; i < kNumLines; ++i)
        {
            auto& buf = delayLines[static_cast<size_t>(i)];
            if (!buf.empty())
                std::fill(buf.begin(), buf.end(), 0.0f);
            lpState[static_cast<size_t>(i)] = 0.0f;
        }
    }

    void setParameters(const Parameters& p, bool modulated = true) noexcept
    {
        params = p;
        enableModulation = modulated;
        updateCoefficients();
    }

    void setModulation(bool enabled) noexcept { enableModulation = enabled; }

    void processStereo(float* left, float* right, int numSamples) noexcept
    {
        if (left == nullptr || right == nullptr || numSamples <= 0 || mask == 0u)
            return;

        constexpr float kInvSqrt8 = 0.35355339059327376f;
        const float dampCoeff = std::clamp(0.04f + 0.70f * params.damping, 0.02f, 0.78f);
        const float oneMinusDamp = 1.0f - dampCoeff;
        const double modInc = 6.283185307179586 * 0.55 / sampleRate;
        const float modExcursion = (enableModulation && !params.freezeMode)
            ? static_cast<float>(std::clamp(sampleRate / 44100.0 * 3.5, 1.0, 12.0))
            : 0.0f;
        const float stereoWidth = std::clamp(params.width, 0.0f, 1.5f);
        const float wetG = params.wetLevel;
        const float dryG = params.dryLevel;

        for (int s = 0; s < numSamples; ++s)
        {
            const float inL = left[s];
            const float inR = right[s];

            float tap[kNumLines];
            for (int i = 0; i < kNumLines; ++i)
            {
                const auto idx = static_cast<size_t>(i);
                float dSamp = delaySamples[idx];
                if (modExcursion > 0.0f)
                {
                    const float lfo = std::sin(static_cast<float>(modPhase + static_cast<double>(i) * 0.78539816339));
                    dSamp = std::max(8.0f, dSamp + modExcursion * lfo);
                }
                const uint32_t dInt = static_cast<uint32_t>(dSamp);
                const float frac = dSamp - static_cast<float>(dInt);
                const size_t p0 = (writePos - static_cast<size_t>(dInt)) & mask;
                const size_t p1 = (p0 - 1u) & mask;
                const float y = delayLines[idx][p0] + frac * (delayLines[idx][p1] - delayLines[idx][p0]);

                float lp = oneMinusDamp * y + dampCoeff * lpState[idx];
                if (std::abs(lp) < 1e-18f)
                    lp = 0.0f;
                lpState[idx] = lp;
                tap[i] = lp * loopGains[idx];
            }

            if (modExcursion > 0.0f)
            {
                modPhase += modInc;
                if (modPhase >= 6.283185307179586)
                    modPhase -= 6.283185307179586;
            }

            const float rawWetL = (tap[0] + tap[2] - tap[5] - tap[7]) * 0.56f;
            const float rawWetR = (tap[1] - tap[3] + tap[4] - tap[6]) * 0.56f;
            const float wetMid  = 0.5f * (rawWetL + rawWetR);
            const float wetSide = 0.5f * (rawWetL - rawWetR) * stereoWidth;
            const float outWetL = wetMid + wetSide;
            const float outWetR = wetMid - wetSide;

            const float h0 = tap[0] + tap[1], h1 = tap[0] - tap[1];
            const float h2 = tap[2] + tap[3], h3 = tap[2] - tap[3];
            const float h4 = tap[4] + tap[5], h5 = tap[4] - tap[5];
            const float h6 = tap[6] + tap[7], h7 = tap[6] - tap[7];

            const float a0 = h0 + h2, a1 = h1 + h3, a2 = h0 - h2, a3 = h1 - h3;
            const float a4 = h4 + h6, a5 = h5 + h7, a6 = h4 - h6, a7 = h5 - h7;

            float fb[kNumLines] = {
                (a0 + a4) * kInvSqrt8, (a1 + a5) * kInvSqrt8, (a2 + a6) * kInvSqrt8, (a3 + a7) * kInvSqrt8,
                (a0 - a4) * kInvSqrt8, (a1 - a5) * kInvSqrt8, (a2 - a6) * kInvSqrt8, (a3 - a7) * kInvSqrt8
            };

            const float injL = inL * 0.36f;
            const float injR = inR * 0.36f;
            fb[0] += injL;  fb[1] += injR;
            fb[2] += injL;  fb[3] -= injR;
            fb[4] -= injL;  fb[5] += injR;
            fb[6] -= injL;  fb[7] -= injR;

            const size_t nextW = (writePos + 1u) & mask;
            for (int i = 0; i < kNumLines; ++i)
            {
                const float v = std::isfinite(fb[i]) ? std::clamp(fb[i], -8.0f, 8.0f) : 0.0f;
                delayLines[static_cast<size_t>(i)][nextW] = v;
            }
            writePos = nextW;

            left[s]  = dryG * inL + wetG * outWetL;
            right[s] = dryG * inR + wetG * outWetR;
        }
    }

private:
    void updateCoefficients() noexcept
    {
        static constexpr float kBaseDelaysSec[kNumLines] = {
            0.02971f, 0.03713f, 0.04111f, 0.04373f,
            0.05333f, 0.06173f, 0.07193f, 0.07933f
        };
        const float rs = std::clamp(params.roomSize, 0.05f, 1.0f);
        const float sizeScale = 0.42f + 0.78f * rs;
        const float t60Sec = std::clamp(0.32f + 2.35f * rs * rs, 0.25f, 3.20f);
        const float srF = static_cast<float>(std::max(8000.0, sampleRate));

        for (int i = 0; i < kNumLines; ++i)
        {
            const float maxAllowed = static_cast<float>(mask > 32u ? (mask - 32u) : 64u);
            const float dSamp = std::clamp(kBaseDelaysSec[i] * sizeScale * srF, 16.0f, maxAllowed);
            delaySamples[static_cast<size_t>(i)] = dSamp;
            const float tauSec = dSamp / srF;
            loopGains[static_cast<size_t>(i)] = params.freezeMode
                ? 0.996f
                : std::clamp(std::exp(-6.907755f * tauSec / t60Sec), 0.0f, 0.992f);
        }
    }

    double sampleRate = 44100.0;
    size_t mask = 0u;
    size_t writePos = 0u;
    double modPhase = 0.0;
    bool enableModulation = true;
    Parameters params {};
    std::array<std::vector<float>, kNumLines> delayLines {};
    std::array<float, kNumLines> delaySamples {};
    std::array<float, kNumLines> loopGains {};
    std::array<float, kNumLines> lpState {};
};

class AutoPanProcessor
{
public:
    void prepare(double sampleRate, int samplesPerBlock)
    {
        currentSampleRate = (sampleRate > 8000.0) ? sampleRate : 44100.0;
        const float srPrep = static_cast<float>(std::max(8000.0, currentSampleRate));
        auto onePoleCoeff = [srPrep](float fcHz) noexcept {
            return std::clamp(1.0f - std::exp(-static_cast<float>(kTwoPi) * fcHz / srPrep), 0.0005f, 0.99f);
        };

        const int safeMaxBlock = std::max(4096, samplesPerBlock);
        maxPreparedBlockSamples = safeMaxBlock;

        juce::dsp::ProcessSpec spec;
        spec.sampleRate = currentSampleRate;
        spec.maximumBlockSize = static_cast<juce::uint32>(safeMaxBlock);
        spec.numChannels = 2;

        lowPass.prepare(spec);
        lowPass.setType(juce::dsp::LinkwitzRileyFilterType::lowpass);
        lowPass.setCutoffFrequency(140.0f);

        highPass.prepare(spec);
        highPass.setType(juce::dsp::LinkwitzRileyFilterType::highpass);
        highPass.setCutoffFrequency(140.0f);

        // v5.0 / v54.0: Unified 8-Channel Hadamard FDN Reverb (shared by Depth & Hall Space)
        hallReverb.prepare(currentSampleRate, safeMaxBlock);
        HadamardFdnReverb::Parameters hp;
        hp.roomSize = 0.72f;
        hp.damping = 0.45f;
        hp.wetLevel = 1.0f;
        hp.dryLevel = 0.0f;
        hp.width = 1.0f;
        hp.freezeMode = false;
        hallReverb.setParameters(hp);
        lastBlockSec = 512.0 / std::max(8000.0, currentSampleRate);
        specScBands24.fill(0.0f);
        hasSpectralSidechainData24 = false;
        linChEqCache.fill(0.0f);
        linChEqCachedSr = 0.0;
        hallReverbScratch.setSize(2, safeMaxBlock, false, true, true);

        // v6.0: 3-Band Stereo Imager crossovers + 2x Oversampled True-Peak Master Limiter
        imgLowLp.prepare(spec);
        imgLowLp.setType(juce::dsp::LinkwitzRileyFilterType::lowpass);
        imgLowLp.setCutoffFrequency(200.0f);
        imgLowHp.prepare(spec);
        imgLowHp.setType(juce::dsp::LinkwitzRileyFilterType::highpass);
        imgLowHp.setCutoffFrequency(200.0f);
        imgHighLp.prepare(spec);
        imgHighLp.setType(juce::dsp::LinkwitzRileyFilterType::lowpass);
        imgHighLp.setCutoffFrequency(2500.0f);
        imgHighHp.prepare(spec);
        imgHighHp.setType(juce::dsp::LinkwitzRileyFilterType::highpass);
        imgHighHp.setCutoffFrequency(2500.0f);
        imgLowAp.prepare(spec);
        imgLowAp.setType(juce::dsp::LinkwitzRileyFilterType::allpass);
        imgLowAp.setCutoffFrequency(2500.0f);

        // v43.0: Coherent All-Pass Phase-Aligned Dry/Wet & Delta Listen compensation filters
        auto prepDryAp = [&spec](juce::dsp::LinkwitzRileyFilter<float>& f, float hz) {
            f.prepare(spec);
            f.setType(juce::dsp::LinkwitzRileyFilterType::allpass);
            f.setCutoffFrequency(hz);
        };
        prepDryAp(dryApImg200, 200.0f);
        prepDryAp(dryApImg2500, 2500.0f);
        prepDryAp(dryApSc120, 120.0f);
        prepDryAp(dryApBassMono, lastCutoffHz);
        prepDryAp(dryApMaster90, 90.0f);
        deltaMixSmoothed.reset(currentSampleRate, 0.020);
        deltaMixSmoothed.setCurrentAndTargetValue(deltaListenMode ? 1.0f : 0.0f);
        surgFastEnv = surgSlowEnv = 0.001f;
        surgHoldSamples = 0;
        surgTransProtect = 1.0f;
        initLinearPhaseFirKernels();
        linFirBufL.fill(0.0f);
        linFirBufR.fill(0.0f);
        linFirDryBufL.fill(0.0f);
        linFirDryBufR.fill(0.0f);
        linFirWritePos = 0;
        linFirDryPos = 0;
        dynLaBufLen = std::max(1024, static_cast<int>(currentSampleRate * 0.006));
        dynLaBuf.setSize(4, dynLaBufLen, false, true, true);
        dynLaBuf.clear();
        dynWetLaPos = 0;
        dynDryLaPos = 0;
        midGlueEnv = 0.0f;
        highGlueEnv = 0.0f;
        imgTransFastEnv = imgTransSlowEnv = 0.01f;
        linChEqHalf.fill(0.0f);
        linChEqHalf[0] = 1.0f;
        linChEqCache.fill(0.0f);
        linChEqCachedSr = 0.0;
        idleSilentSamples = 0;
        idleSleeping = false;
        deBleedGainSmoothed = 1.0f;
        specSidechainEnv.fill(0.0f);
        hasSpectralSidechainData = false;
        consolidatedEq6Db.fill(0.0f);
        hallDiffL = hallDiffR = 0.0f;
        hallModPhase = 0.0f;

        masterOversampler.initProcessing(static_cast<size_t>(safeMaxBlock));
        masterOversampler4x.initProcessing(static_cast<size_t>(safeMaxBlock));
        masterScratch.setSize(2, safeMaxBlock, false, true, true);
        autoHpf.reset();
        autoHpf2.reset();
        sideHpf.reset();
        sideHpf.setHighPass(currentSampleRate, 200.0f, 0.7071f);
        scSubLp.prepare(spec);
        scSubLp.setType(juce::dsp::LinkwitzRileyFilterType::lowpass);
        scSubLp.setCutoffFrequency(120.0f);
        scSubHp.prepare(spec);
        scSubHp.setType(juce::dsp::LinkwitzRileyFilterType::highpass);
        scSubHp.setCutoffFrequency(120.0f);
        lastScSubHz = 120.0f;
        monoSafeWidthScale = 1.0f;
        dynUnmaskEnv = 1.0f;
        leadPocketEq.reset();
        leadPocketDb = 0.0f;
        tpLookaheadLen = std::max(512, static_cast<int>(currentSampleRate * 4.0 * 0.0025));
        tpLookaheadBuf.setSize(2, tpLookaheadLen, false, true, true);
        tpLookaheadBuf.clear();
        tpLaWritePos = 0;
        tpLimEnv = 0.0f;
        tpHoldSamples = 0;
        masterSideHpf.reset();
        phaseDelaySmoothed = 0.0f;
        tightenHoldSamples = 0;
        tightenGainSmoothed = 1.0f;
        aiCompScHpL = aiCompScHpR = 0.0f;
        masterDcLpL = masterDcLpR = 0.0f;
        snarePocketTrig = 0.0f;
        for (auto& eq : pairwiseScEqBank)
            eq.reset();
        smoothedPairwiseScDbBank.fill(0.0f);
        consoleAdaaPrevL = consoleAdaaPrevR = 0.0f;
        masterGlueScHpL = masterGlueScHpR = 0.0f;
        deClipAdaaPrevL = deClipAdaaPrevR = 0.0f;
        dynMudUnmaskEq.reset();
        dynMudPocketDb = 0.0f;
        dynSubPocketEq.reset();
        dynSubPocketDb = 0.0f;
        for (auto& sn : surgicalNotch24)
            sn.reset();
        smoothedSurgicalDipDb = { 0.0f, 0.0f, 0.0f };
        for (auto& sb : surgBank24)
            sb.reset();
        smoothedBand24Db.fill(0.0f);
        masterGlueLowLp.reset();
        masterGlueLowHp.reset();
        masterGlueHiLp.reset();
        masterGlueHiHp.reset();
        highMasterGlueEnv = 0.0f;
        subGlueEnv = 0.0f;
        fxPreRmsEnv = fxPostRmsEnv = 0.001f;

        // v7.0: Silky 12kHz Air Lifter + Vocal Rider + Groove Pump (zero-crossing sub synth retired)

        // v8.0: NY Parallel Crush + Clip Guard
        nyCrushEnv = 0.01f;
        satAdaaPrevL = satAdaaPrevR = 0.0f;
        nyAdaaPrevL = nyAdaaPrevR = 0.0f;
        tubeDcLpL = tubeDcLpR = 0.0f;
        cleanGainSmoothed = popDuckSmoothed = boomDuckSmoothed = 1.0f;
        hrAdaaPrevL = hrAdaaPrevR = 0.0f;
        clipAdaaPrevL = clipAdaaPrevR = 0.0f;
        tpHoldSamples = 0;
        deBleedLowLpL = deBleedLowLpR = 0.0f;
        masterCorrXY = masterCorrXX = masterCorrYY = 0.0f;
        masterSideGuardGain = 1.0f;
        masterSideHpf.reset();
        masterSideHpf.setHighPass(currentSampleRate, 100.0f, 0.7071f);
        phaseDelaySmoothed = 0.0f;
        phaseDelaySmoothCoeff = std::clamp(1.0f - std::exp(-1.0f / (0.050f * srPrep)), 0.0005f, 0.25f);
        tightenHoldSamples = 0;
        tightenHoldMax = std::max(1, static_cast<int>(0.020f * srPrep));
        tightenGainSmoothed = 1.0f;
        phoneBassHpCoeff  = onePoleCoeff(110.0f);
        preMonoLpCoeff    = onePoleCoeff(90.0f);
        aiCompScHpCoeff   = onePoleCoeff(120.0f);
        aiCompScHpL = aiCompScHpR = 0.0f;
        masterDcLpL = masterDcLpR = 0.0f;
        snarePocketTrig = 0.0f;
        for (auto& eq : pairwiseScEqBank)
            eq.reset();
        smoothedPairwiseScDbBank.fill(0.0f);
        neveDcCoeff = onePoleCoeff(14.0f);
        tapeLpCoeff = onePoleCoeff(2900.0f);
        consoleAdaaPrevL = consoleAdaaPrevR = 0.0f;
        masterGlueScHpCoeff   = onePoleCoeff(90.0f);
        masterCleanLowCoeff   = onePoleCoeff(240.0f);
        masterCleanHiCoeff    = onePoleCoeff(3400.0f);
        masterBalCoeff        = std::clamp(1.0f - std::exp(-1.0f / (2.0f * srPrep)), 1.0e-6f, 0.1f);
        finisherAttCoeff      = std::clamp(1.0f - std::exp(-1.0f / (0.00005f * srPrep)), 0.01f, 0.99f);
        finisherRelCoeff      = std::clamp(1.0f - std::exp(-1.0f / (0.028f * srPrep)), 0.0001f, 0.5f);
        crossfeedLpCoeff      = onePoleCoeff(720.0f);
        crossfeedDelaySamples = std::clamp(static_cast<int>(std::round(0.00026 * currentSampleRate)), 4, kCrossfeedBufLen - 2);
        crossfeedBufL.fill(0.0f);
        crossfeedBufR.fill(0.0f);
        crossfeedWritePos = 0;
        crossfeedLpL = crossfeedLpR = 0.0f;
        masterGlueScHpL = masterGlueScHpR = 0.0f;
        dcBlockCoeff = std::clamp(std::exp(-static_cast<float>(kTwoPi) * 6.0f / srPrep), 0.99f, 0.99995f);
        deClipAdaaPrevL = deClipAdaaPrevR = 0.0f;
        dynMudUnmaskEq.reset();
        dynMudPocketDb = 0.0f;
        dynSubPocketEq.reset();
        dynSubPocketDb = 0.0f;
        for (auto& sn : surgicalNotch24)
            sn.reset();
        smoothedSurgicalDipDb = { 0.0f, 0.0f, 0.0f };
        masterGlueLowLp.reset();
        masterGlueLowHp.reset();
        masterGlueHiLp.reset();
        masterGlueHiHp.reset();
        highMasterGlueEnv = 0.0f;
        subGlueEnv = 0.0f;
        fxPreRmsEnv = fxPostRmsEnv = 0.001f;
        delayInHpf.setHighPass(currentSampleRate, 260.0f, 0.7071f);
        dynMudUnmaskEq.reset();
        dynMudPocketDb = 0.0f;
        dynSubPocketEq.reset();
        dynSubPocketDb = 0.0f;
        for (auto& sn : surgicalNotch24)
            sn.reset();
        smoothedSurgicalDipDb = { 0.0f, 0.0f, 0.0f };
        masterGlueLowLp.prepare(spec);
        masterGlueLowLp.setType(juce::dsp::LinkwitzRileyFilterType::lowpass);
        masterGlueLowLp.setCutoffFrequency(120.0f);
        masterGlueLowHp.prepare(spec);
        masterGlueLowHp.setType(juce::dsp::LinkwitzRileyFilterType::highpass);
        masterGlueLowHp.setCutoffFrequency(120.0f);
        lastMasterGlueLowHz = 120.0f;
        masterGlueHiLp.prepare(spec);
        masterGlueHiLp.setType(juce::dsp::LinkwitzRileyFilterType::lowpass);
        masterGlueHiLp.setCutoffFrequency(4000.0f);
        masterGlueHiHp.prepare(spec);
        masterGlueHiHp.setType(juce::dsp::LinkwitzRileyFilterType::highpass);
        masterGlueHiHp.setCutoffFrequency(4000.0f);
        highMasterGlueEnv = 0.0f;
        subGlueEnv = 0.0f;
        fxRmsCoeff = std::clamp(1.0f - std::exp(-1.0f / (0.300f * srPrep)), 0.00005f, 0.05f);
        specSidechainEnv.fill(0.0f);
        hasSpectralSidechainData = false;
        consolidatedEq6Db.fill(0.0f);
        hallDiffL = hallDiffR = 0.0f;
        hallModPhase = 0.0f;
        fxPreRmsEnv = fxPostRmsEnv = 0.001f;

        // v9.0: DC Blocker + Contrast Space + Standalone 4-Stem De-Mix Splitter
        dcPrevInL = dcPrevOutL = dcPrevInR = dcPrevOutR = 0.0f;
        spaceLowLpL = spaceLowLpR = 0.0f;
        stemEngine.prepare(currentSampleRate, safeMaxBlock);
        deHarshFastEnv = deHarshSlowEnv = 0.01f;
        finisherGain = 1.0f;
        masterCleanMudEq.reset();
        masterCleanGlareEq.reset();
        masterCleanMudDb = 0.0f;
        masterCleanGlareDb = 0.0f;
        masterCleanLowEnv = masterCleanHiEnv = masterCleanBroadEnv = 0.001f;
        bypassMixSmoothed.reset(currentSampleRate, 0.020);
        bypassMixSmoothed.setCurrentAndTargetValue(aiBypassed ? 1.0f : 0.0f);
        cleanAirLp.reset();
        cleanAirLp.setLowPass(currentSampleRate, std::min(18500.0f, static_cast<float>(currentSampleRate) * 0.43f), 0.7071f);
        nyHpCoeff         = onePoleCoeff(110.0f);
        masterDcLpCoeff   = onePoleCoeff(8.0f);
        nyHpL = nyHpR = 0.0f;
        delayLpCoeff      = onePoleCoeff(3100.0f);
        airExcHpCoeff     = onePoleCoeff(2000.0f);
        scLowLpCoeff      = onePoleCoeff(140.0f);
        tubeDcCoeff       = onePoleCoeff(18.0f);
        plosiveLpCoeff    = onePoleCoeff(130.0f);
        breathHpCoeff     = onePoleCoeff(3200.0f);
        boomLp250Coeff    = onePoleCoeff(250.0f);
        boomLp100Coeff    = onePoleCoeff(100.0f);
        cleanSmoothAtt    = std::clamp(1.0f - std::exp(-1.0f / (0.003f * srPrep)), 0.001f, 0.99f);
        cleanSmoothRel    = std::clamp(1.0f - std::exp(-1.0f / (0.045f * srPrep)), 0.0005f, 0.99f);
        cleanGainSmoothed = popDuckSmoothed = boomDuckSmoothed = 1.0f;
        spaceLowLpCoeff   = onePoleCoeff(250.0f);
        delayWetHpf.reset();
        delayWetHpf.setHighPass(currentSampleRate, 260.0f, 0.7071f);
        wetVerbHpf.reset();
        wetVerbHpf.setHighPass(currentSampleRate, 260.0f, 0.7071f);
        wetVerbLpf.reset();
        wetVerbLpf.setLowPass(currentSampleRate, 6500.0f, 0.7071f);
        wetHallHpf.reset();
        wetHallHpf.setHighPass(currentSampleRate, 260.0f, 0.7071f);
        wetHallLpf.reset();
        wetHallLpf.setLowPass(currentSampleRate, 6500.0f, 0.7071f);
        resonanceNotch2.reset();
        aiCompEnvLDb = aiCompEnvRDb = -60.0f;
        aiCompFastEnvDb = -60.0f;
        aiCompFastRelCoeff = 1.0f - std::exp(-1.0f / (0.035f * static_cast<float>(currentSampleRate)));
        masterBalEnvL = masterBalEnvR = 0.01f;
        masterBalGainL = masterBalGainR = 1.0f;
        deEssHpf.reset();
        deEssHpf.setHighPass(currentSampleRate, 6500.0f, 0.7071f);
        hallPreDelayLen = std::max(256, static_cast<int>(currentSampleRate * 0.080));
        hallPreDelayBuf.setSize(2, hallPreDelayLen, false, true, true);
        hallPreDelayBuf.clear();
        hallPdWritePos = 0;
        preMonoLpL = preMonoLpR = 0.0f;
        sideHpf.reset();
        sideHpf.setHighPass(currentSampleRate, 200.0f, 0.7071f);
        scSubLp.reset();
        scSubHp.reset();
        monoSafeWidthScale = 1.0f;
        dynUnmaskEnv = 1.0f;
        leadPocketEq.reset();
        leadPocketDb = 0.0f;
        tpLookaheadBuf.clear();
        tpLaWritePos = 0;

        // v12.0: 6-Band Intelligent AI Pocket EQ + Adaptive Channel Compressor
        for (auto& bq : aiEq6)
            bq.reset();
        smoothedAiEq6Db.fill(0.0f);
        aiCompEnvDb = -60.0f;
        lastAiCompGrDb = 0.0f;
        smoothedPultecBoostDb = 0.0f;
        smoothedPultecDipDb = 0.0f;
        smoothedMaagAirDb = 0.0f;
        consolidatedEq6Db.fill(0.0f);
        linFirBufL.fill(0.0f);
        linFirBufR.fill(0.0f);
        linFirDryBufL.fill(0.0f);
        linFirDryBufR.fill(0.0f);
        linFirWritePos = 0;
        linFirDryPos = 0;
        linChEqHalf.fill(0.0f);
        linChEqHalf[0] = 1.0f;
        linChEqCache.fill(0.0f);
        linChEqCachedSr = 0.0;
        tapeLpL = tapeLpR = 0.0f;
        neveDcL = neveDcR = 0.0f;

        // v14.0: Input Auto-Trim & De-Clipper, Floor Gate, Vocal De-Plosive/Breath
        inputTrimSmoothed.reset(currentSampleRate, 0.25);
        inputTrimSmoothed.setCurrentAndTargetValue(1.0f);
        noiseGateEnv = 0.001f;
        plosiveLpL = plosiveLpR = 0.0f;
        plosiveLowEnv = plosiveMidEnv = 0.001f;
        breathHpL = breathHpR = 0.0f;
        breathHiEnv = 0.001f;

        // v14.1: AI Automatic Note Clash Fixer (Surgical 3-Harmonic Clash Notch)
        for (auto& n : noteClashNotch)
            n.reset();
        smoothedClashNotchDb = 0.0f;
        noteClashNotchHz = 0.0f;
        for (auto& h : humNotch)
            h.reset();
        roomModeNotch.reset();
        humTargetHz = 0.0f;
        smoothedHumDipDb = 0.0f;
        roomModeTargetHz = 0.0f;
        smoothedRoomModeDipDb = 0.0f;
        ttSplitLpL = ttSplitLpR = 0.0f;
        ttFastEnv = ttSlowEnv = 0.0f;
        headroomEnv = 0.0f;

        // v15.0: AI Spotlight Fader Rider + Dynamic Proximity De-Boomer
        spotlightSmoothed.reset(currentSampleRate, 0.12);
        spotlightSmoothed.setCurrentAndTargetValue(1.0f);
        boomLp250L = boomLp250R = 0.0f;
        boomLp100L = boomLp100R = 0.0f;
        boomEnv = boomMidEnv = 0.001f;

        // v16.0: Master M/S Finishing EQ + Dead-Air Auto-Muter
        masterMidMudEq.reset();
        masterSideAirEq.reset();
        masterAutoSubEq.reset();
        masterAutoMudEq.reset();
        masterAutoMudSideEq.reset();
        masterAutoNasalEq.reset();
        masterAutoBiteEq.reset();
        masterAutoPresEq.reset();
        autoMasterNasalDb = autoMasterBiteDb = 0.0f;
        autoMasterSecDriveLin = 1.0f;
        autoMasterSecWidthScale = 1.0f;
        autoMasterLufsServoLin = 1.0f;
        leadPocketCenterHz = 1800.0f;
        masterAutoAirEq.reset();
        masterAutoAirSideEq.reset();
        masterDynMudMidEq.reset();
        masterDynMudEnv = 0.0f;
        masterDynMudDb = 0.0f;
        masterDynMudLpM = 0.0f;
        masterSibEq.reset();
        masterAutoSubHpf.reset();
        masterSideLowCutEq.reset();
        masterDynPresMidEq.reset();
        masterDynPresSideEq.reset();
        masterSibSideEq.reset();
        masterDynPresEnv = masterDynPresSideEnv = 0.0f;
        masterDynPresDb = masterDynPresSideDb = 0.0f;
        masterSibSideEnv = masterSibSideDb = 0.0f;
        masterSibHpMid = masterSibHpSide = 0.0f;
        masterDynPresLp2kM = masterDynPresLp2kS = masterDynPresLp4kM = masterDynPresLp4kS = 0.0f;
        subGlueSlowEnv = midGlueSlowEnv = highGlueSlowEnv = 0.0f;
        lastMbGrDb = { 0.0f, 0.0f, 0.0f };
        masterWidthLowLpL = masterWidthLowLpR = 0.0f;
        masterWidthLowLpCoeff = 1.0f - std::exp(-static_cast<float>(kTwoPi) * 350.0f / std::max(8000.0f, static_cast<float>(currentSampleRate)));
        masterNoiseFloorGain = 1.0f;
        masterTapeAdaaPrevL = masterTapeAdaaPrevR = 0.0f;
        chClipAdaaPrevL = chClipAdaaPrevR = 0.0f;
        masterTransFastEnv = masterTransSlowEnv = 0.001f;
        autoMasterMixSmoothed.reset(currentSampleRate, 0.015);
        autoMasterMixSmoothed.setCurrentAndTargetValue(0.0f);
        masterSibEnv = 0.0f;
        masterSibDb = 0.0f;
        lastMasterLimiterGrDb = 0.0f;
        overLimitBackoffGain = 1.0f;
        hiCorrXY = hiCorrXX = hiCorrYY = 0.0f;
        hiSideGuardGain = 1.0f;
        smoothedMasterMidCutDb = 0.0f;
        smoothedMasterSideAirDb = 0.0f;

        // v17.0: Sub-Only <140Hz Sidechain
        scLowLpL = scLowLpR = 0.0f;

        // v29.0 Psychoacoustic 3D Room Space retired in v52.0 (clean panning + HadamardFdnReverb)

        sibHpL = sibHpR = 0.0f;
        sibEnv = broadEnv = 0.001f;
        hallDuckEnv = 0.0f;
        monFilter1.reset();
        monFilter2.reset();

        // Pre-allocate Phase Align micro-delay (up to 10 ms) & BPM Ducking Stereo Delay (up to 2.0 s)
        phaseDelayBufLen = std::max(512, static_cast<int>(currentSampleRate * 0.012));
        phaseDelayBuf.setSize(2, phaseDelayBufLen, false, true, true);
        phaseDelayWritePos = 0;

        pingPongBufLen = std::max(4096, static_cast<int>(currentSampleRate * 2.1));
        pingPongBuf.setSize(2, pingPongBufLen, false, true, true);
        pingPongWritePos = 0;
        delayLpL = 0.0f;
        delayLpR = 0.0f;
        delayDuckEnv = 0.0f;
        tightenEnv = 0.0f;
        dryRmsEnv = 0.01f;
        wetRmsEnv = 0.01f;

        panSmoothed.reset(currentSampleRate, 0.28);
        panSmoothed.setCurrentAndTargetValue(0.0f);

        widthSmoothed.reset(currentSampleRate, 0.12);
        widthSmoothed.setCurrentAndTargetValue(1.0f);

        depthSmoothed.reset(currentSampleRate, 0.18);
        depthSmoothed.setCurrentAndTargetValue(0.0f);

        autoGainSmoothed.reset(currentSampleRate, 0.65);
        autoGainSmoothed.setCurrentAndTargetValue(1.0f);

        mixSmoothed.reset(currentSampleRate, 0.03);
        mixSmoothed.setCurrentAndTargetValue(1.0f);

        bypassMixSmoothed.reset(currentSampleRate, 0.020);
        bypassMixSmoothed.setCurrentAndTargetValue(aiBypassed ? 1.0f : 0.0f);

        cleanAirLp.reset();
        cleanAirLp.setLowPass(currentSampleRate, std::min(18500.0f, static_cast<float>(currentSampleRate) * 0.43f), 0.7071f);
        hrAttCoeff = std::clamp(1.0f - std::exp(-1.0f / (0.0015f * srPrep)), 0.001f, 0.99f);
        hrRelCoeff = std::clamp(1.0f - std::exp(-1.0f / (0.750f * srPrep)), 0.00005f, 0.5f);
        motionDepthSmoothed.reset(currentSampleRate, 0.08);
        motionDepthSmoothed.setCurrentAndTargetValue(0.0f);

        for (auto& eq : unmaskEq)
            eq.reset();
        for (auto& eq : pairwiseScEqBank)
            eq.reset();
        smoothedPairwiseScDbBank.fill(0.0f);
        resonanceNotch.reset();
        airShelf.reset();

        lfoPhaseRad = 0.0;
        sidechainGain = 1.0f;
        lastSidechainGrDb = 0.0f;
        fastEnv = 0.0f;
        slowEnv = 0.0f;
        glueEnv = 0.0f;
        airHpStateL = 0.0f;
        airHpStateR = 0.0f;
    }

    // Strictly allocation-free reset (safe on audio thread during idle-sleep wake or releaseResources)
    void reset() noexcept
    {
        lowPass.reset();
        highPass.reset();
        hallReverb.reset();
        lastBlockSec = 512.0 / std::max(8000.0, currentSampleRate);
        specScBands24.fill(0.0f);
        hasSpectralSidechainData24 = false;
        linChEqCache.fill(0.0f);
        linChEqCachedSr = 0.0;
        imgLowLp.reset();
        imgLowHp.reset();
        imgHighLp.reset();
        imgHighHp.reset();
        imgLowAp.reset();
        dryApImg200.reset();
        dryApImg2500.reset();
        dryApSc120.reset();
        dryApBassMono.reset();
        dryApMaster90.reset();
        surgFastEnv = surgSlowEnv = 0.001f;
        surgHoldSamples = 0;
        surgTransProtect = 1.0f;
        linFirBufL.fill(0.0f);
        linFirBufR.fill(0.0f);
        linFirDryBufL.fill(0.0f);
        linFirDryBufR.fill(0.0f);
        linFirWritePos = 0;
        linFirDryPos = 0;
        dynLaBuf.clear();
        dynWetLaPos = 0;
        dynDryLaPos = 0;
        midGlueEnv = 0.0f;
        highGlueEnv = 0.0f;
        imgTransFastEnv = imgTransSlowEnv = 0.01f;
        idleSilentSamples = 0;
        idleSleeping = false;
        deBleedGainSmoothed = 1.0f;
        specSidechainEnv.fill(0.0f);
        hasSpectralSidechainData = false;
        consolidatedEq6Db.fill(0.0f);
        hallDiffL = hallDiffR = 0.0f;
        hallModPhase = 0.0f;
        delayWetHpf.reset();
        delayInHpf.reset();
        masterOversampler.reset();
        masterOversampler4x.reset();
        masterScratch.clear();
        hallReverbScratch.clear();
        autoHpf.reset();
        autoHpf2.reset();
        tpLookaheadBuf.clear();
        tpLaWritePos = 0;
        tpLimEnv = 0.0f;
        tpLimSlowEnv = 0.0f;
        tpHoldSamples = 0;
        deBleedLowLpL = deBleedLowLpR = 0.0f;
        masterCorrXY = masterCorrXX = masterCorrYY = 0.0f;
        masterSideGuardGain = 1.0f;
        masterSideHpf.reset();
        masterSideHpf.setHighPass(currentSampleRate, 100.0f, 0.7071f);
        phaseDelaySmoothed = 0.0f;
        tightenHoldSamples = 0;
        tightenGainSmoothed = 1.0f;
        aiCompScHpL = aiCompScHpR = 0.0f;
        masterDcLpL = masterDcLpR = 0.0f;
        snarePocketTrig = 0.0f;
        for (auto& eq : pairwiseScEqBank)
            eq.reset();
        smoothedPairwiseScDbBank.fill(0.0f);
        consoleAdaaPrevL = consoleAdaaPrevR = 0.0f;
        masterGlueScHpL = masterGlueScHpR = 0.0f;
        deClipAdaaPrevL = deClipAdaaPrevR = 0.0f;
        dynMudUnmaskEq.reset();
        dynMudPocketDb = 0.0f;
        dynSubPocketEq.reset();
        dynSubPocketDb = 0.0f;
        for (auto& sn : surgicalNotch24)
            sn.reset();
        smoothedSurgicalDipDb = { 0.0f, 0.0f, 0.0f };
        for (auto& sb : surgBank24)
            sb.reset();
        smoothedBand24Db.fill(0.0f);
        masterGlueLowLp.reset();
        masterGlueLowHp.reset();
        masterGlueHiLp.reset();
        masterGlueHiHp.reset();
        highMasterGlueEnv = 0.0f;
        subGlueEnv = 0.0f;
        fxPreRmsEnv = fxPostRmsEnv = 0.001f;
        nyCrushEnv = 0.01f;
        satAdaaPrevL = satAdaaPrevR = 0.0f;
        nyAdaaPrevL = nyAdaaPrevR = 0.0f;
        nyHpL = nyHpR = 0.0f;
        tubeDcLpL = tubeDcLpR = 0.0f;
        cleanGainSmoothed = popDuckSmoothed = boomDuckSmoothed = 1.0f;
        hrAdaaPrevL = hrAdaaPrevR = 0.0f;
        clipAdaaPrevL = clipAdaaPrevR = 0.0f;
        crossfeedBufL.fill(0.0f);
        crossfeedBufR.fill(0.0f);
        crossfeedWritePos = 0;
        crossfeedLpL = crossfeedLpR = 0.0f;
        dcPrevInL = dcPrevOutL = dcPrevInR = dcPrevOutR = 0.0f;
        spaceLowLpL = spaceLowLpR = 0.0f;
        stemEngine.reset();
        deHarshFastEnv = deHarshSlowEnv = 0.01f;
        finisherGain = 1.0f;
        masterCleanMudEq.reset();
        masterCleanGlareEq.reset();
        masterCleanMudDb = masterCleanGlareDb = 0.0f;
        masterCleanLowEnv = masterCleanHiEnv = masterCleanBroadEnv = 0.001f;
        bypassMixSmoothed.reset(currentSampleRate, 0.020);
        bypassMixSmoothed.setCurrentAndTargetValue(aiBypassed ? 1.0f : 0.0f);
        deltaMixSmoothed.reset(currentSampleRate, 0.020);
        deltaMixSmoothed.setCurrentAndTargetValue(deltaListenMode ? 1.0f : 0.0f);
        cleanAirLp.reset();
        cleanAirLp.setLowPass(currentSampleRate, std::min(18500.0f, static_cast<float>(currentSampleRate) * 0.43f), 0.7071f);
        wetVerbHpf.reset();
        wetVerbLpf.reset();
        wetHallHpf.reset();
        wetHallLpf.reset();
        resonanceNotch2.reset();
        aiCompEnvLDb = aiCompEnvRDb = -60.0f;
        aiCompFastEnvDb = -60.0f;
        aiCompEnvDb = -60.0f;
        lastAiCompGrDb = 0.0f;
        masterBalEnvL = masterBalEnvR = 0.01f;
        masterBalGainL = masterBalGainR = 1.0f;
        deEssHpf.reset();
        hallPreDelayBuf.clear();
        hallPdWritePos = 0;
        preMonoLpL = preMonoLpR = 0.0f;
        sideHpf.reset();
        scSubLp.reset();
        scSubHp.reset();
        monoSafeWidthScale = 1.0f;
        dynUnmaskEnv = 1.0f;
        leadPocketEq.reset();
        leadPocketDb = 0.0f;
        for (auto& bq : aiEq6)
            bq.reset();
        smoothedAiEq6Db.fill(0.0f);
        smoothedPultecBoostDb = smoothedPultecDipDb = smoothedMaagAirDb = 0.0f;
        tapeLpL = tapeLpR = 0.0f;
        neveDcL = neveDcR = 0.0f;
        inputTrimSmoothed.reset(currentSampleRate, 0.25);
        inputTrimSmoothed.setCurrentAndTargetValue(1.0f);
        noiseGateEnv = 0.001f;
        plosiveLpL = plosiveLpR = 0.0f;
        plosiveLowEnv = plosiveMidEnv = 0.001f;
        breathHpL = breathHpR = 0.0f;
        breathHiEnv = 0.001f;
        for (auto& n : noteClashNotch)
            n.reset();
        smoothedClashNotchDb = 0.0f;
        for (auto& h : humNotch)
            h.reset();
        roomModeNotch.reset();
        smoothedHumDipDb = 0.0f;
        smoothedRoomModeDipDb = 0.0f;
        ttSplitLpL = ttSplitLpR = 0.0f;
        ttFastEnv = ttSlowEnv = 0.0f;
        headroomEnv = 0.0f;
        spotlightSmoothed.reset(currentSampleRate, 0.12);
        spotlightSmoothed.setCurrentAndTargetValue(1.0f);
        boomLp250L = boomLp250R = 0.0f;
        boomLp100L = boomLp100R = 0.0f;
        boomEnv = boomMidEnv = 0.001f;
        masterMidMudEq.reset();
        masterSideAirEq.reset();
        masterAutoSubEq.reset();
        masterAutoMudEq.reset();
        masterAutoMudSideEq.reset();
        masterAutoNasalEq.reset();
        masterAutoBiteEq.reset();
        masterAutoPresEq.reset();
        autoMasterNasalDb = autoMasterBiteDb = 0.0f;
        autoMasterSecDriveLin = 1.0f;
        autoMasterSecWidthScale = 1.0f;
        autoMasterLufsServoLin = 1.0f;
        leadPocketCenterHz = 1800.0f;
        masterAutoAirEq.reset();
        masterAutoAirSideEq.reset();
        masterDynMudMidEq.reset();
        masterDynMudEnv = 0.0f;
        masterDynMudDb = 0.0f;
        masterDynMudLpM = 0.0f;
        masterSibEq.reset();
        masterAutoSubHpf.reset();
        masterSideLowCutEq.reset();
        masterDynPresMidEq.reset();
        masterDynPresSideEq.reset();
        masterSibSideEq.reset();
        masterDynPresEnv = masterDynPresSideEnv = 0.0f;
        masterDynPresDb = masterDynPresSideDb = 0.0f;
        masterSibSideEnv = masterSibSideDb = 0.0f;
        masterSibHpMid = masterSibHpSide = 0.0f;
        masterDynPresLp2kM = masterDynPresLp2kS = masterDynPresLp4kM = masterDynPresLp4kS = 0.0f;
        subGlueSlowEnv = midGlueSlowEnv = highGlueSlowEnv = 0.0f;
        lastMbGrDb = { 0.0f, 0.0f, 0.0f };
        masterWidthLowLpL = masterWidthLowLpR = 0.0f;
        masterWidthLowLpCoeff = 1.0f - std::exp(-static_cast<float>(kTwoPi) * 350.0f / std::max(8000.0f, static_cast<float>(currentSampleRate)));
        masterNoiseFloorGain = 1.0f;
        masterTapeAdaaPrevL = masterTapeAdaaPrevR = 0.0f;
        chClipAdaaPrevL = chClipAdaaPrevR = 0.0f;
        masterTransFastEnv = masterTransSlowEnv = 0.001f;
        autoMasterMixSmoothed.reset(currentSampleRate, 0.015);
        autoMasterMixSmoothed.setCurrentAndTargetValue(0.0f);
        masterSibEnv = 0.0f;
        masterSibDb = 0.0f;
        lastMasterLimiterGrDb = 0.0f;
        overLimitBackoffGain = 1.0f;
        hiCorrXY = hiCorrXX = hiCorrYY = 0.0f;
        hiSideGuardGain = 1.0f;
        smoothedMasterMidCutDb = smoothedMasterSideAirDb = 0.0f;
        scLowLpL = scLowLpR = 0.0f;
        sibHpL = sibHpR = 0.0f;
        sibEnv = broadEnv = 0.001f;
        hallDuckEnv = 0.0f;
        monFilter1.reset();
        monFilter2.reset();
        for (auto& eq : unmaskEq)
            eq.reset();
        for (auto& eq : pairwiseScEqBank)
            eq.reset();
        smoothedPairwiseScDbBank.fill(0.0f);
        resonanceNotch.reset();
        airShelf.reset();
        lfoPhaseRad = 0.0;
        sidechainGain = 1.0f;
        fastEnv = slowEnv = glueEnv = 0.0f;
        airHpStateL = airHpStateR = 0.0f;
        phaseDelayBuf.clear();
        phaseDelayWritePos = 0;
        pingPongBuf.clear();
        pingPongWritePos = 0;
        delayLpL = delayLpR = 0.0f;
        delayDuckEnv = 0.0f;
        tightenEnv = 0.0f;
        dryRmsEnv = wetRmsEnv = 0.01f;
    }

    void setMasterBusMode(bool enabled) noexcept { masterBusMode = enabled; }
    void setMasterMakeupDb(float db) noexcept
    {
        const float safeDb = std::isfinite(db) ? std::clamp(db, -5.0f, 10.0f) : 0.0f;
        masterMakeupLinear = std::pow(10.0f, safeDb / 20.0f);
    }
    void setAutoMasterProfile(bool active,
                              float inputTrimDb, float lrBalanceDb,
                              float subDb, float subShelfFreqHz,
                              float mudDb, float mudFreqHz,
                              float presDb, float presFreqHz, float airDb,
                              float midSideWidth, float bassMonoHz,
                              float subRumbleHpfHz, float sideLowCutHz,
                              float analogTapeWarmth,
                              bool equalLoudnessMatch,
                              float lowTh, float lowRatio,
                              float midTh, float midRatio,
                              float hiTh, float hiRatio,
                              float lowMkDb, float midMkDb, float hiMkDb,
                              float limDriveDb, float limCeilDb, float limRelMs, float limKneeRatio = 0.84f) noexcept
    {
        autoMasterActive = active;
        autoMasterMixSmoothed.setTargetValue(active ? 1.0f : 0.0f);
        autoMasterMatchBypass = equalLoudnessMatch;
        autoMasterTapeWarmth = finiteClamp(analogTapeWarmth, 0.0f, 0.20f, 0.0f);
        autoMasterInputTrimLin = std::pow(10.0f, finiteClamp(inputTrimDb, -4.5f, 0.0f, 0.0f) / 20.0f);
        const float balDb = finiteClamp(lrBalanceDb, -1.0f, 1.0f, 0.0f);
        autoMasterLrBalL = std::pow(10.0f, (-0.5f * balDb) / 20.0f);
        autoMasterLrBalR = std::pow(10.0f, ( 0.5f * balDb) / 20.0f);
        autoMasterSubDb  = finiteClamp(subDb,  -2.5f, 2.5f, 0.0f);
        autoMasterSubLin = std::pow(10.0f, autoMasterSubDb / 20.0f);
        const float effSubHz = finiteClamp(subShelfFreqHz, 45.0f, 65.0f, 55.0f);
        autoMasterMudDb  = finiteClamp(mudDb,  -3.2f, 0.4f, 0.0f);
        autoMasterPresDb = finiteClamp(presDb, -2.0f, 2.0f, 0.0f);
        autoMasterAirDb  = finiteClamp(airDb,  -1.8f, 2.8f, 0.0f);
        autoMasterAirLin = std::pow(10.0f, autoMasterAirDb / 20.0f);
        autoMasterMidSideWidth = finiteClamp(midSideWidth, 0.88f, 1.15f, 1.0f);
        autoMasterSubHpfHz = finiteClamp(subRumbleHpfHz, 20.0f, 36.0f, 24.0f);
        autoMasterSideLowCutHz = (std::isfinite(sideLowCutHz) && sideLowCutHz > 40.0f)
            ? std::clamp(sideLowCutHz, 80.0f, 160.0f) : 0.0f;
        const float effMudHz  = finiteClamp(mudFreqHz,  158.0f, 400.0f, 260.0f);
        const float effPresHz = finiteClamp(presFreqHz, 1580.0f, 5000.0f, 3200.0f);
        if (active)
        {
            const float effBmHz = finiteClamp(bassMonoHz, 80.0f, 145.0f, 120.0f);
            if (std::abs(effBmHz - lastCutoffHz) > 2.0f)
            {
                lastCutoffHz = effBmHz;
                lowPass.setCutoffFrequency(effBmHz);
                highPass.setCutoffFrequency(effBmHz);
                dryApBassMono.setCutoffFrequency(effBmHz);
            }
        }
        if (currentSampleRate > 1000.0)
        {
            masterAutoSubHpf.setHighPass(currentSampleRate, autoMasterSubHpfHz, 0.7071f);
            if (autoMasterSideLowCutHz > 40.0f)
                masterSideLowCutEq.setHighPass(currentSampleRate, autoMasterSideLowCutHz, 0.7071f);
            masterAutoSubEq.setLowShelf(currentSampleRate, effSubHz, autoMasterSubDb);
            masterAutoMudEq.setPeak(currentSampleRate, effMudHz, 1.15f, autoMasterMudDb);
            masterAutoMudSideEq.setPeak(currentSampleRate, effMudHz, 1.15f, autoMasterMudDb * 0.40f);
            masterAutoPresEq.setPeak(currentSampleRate, effPresHz, 0.95f, autoMasterPresDb);
            masterAutoAirEq.setHighShelf(currentSampleRate, 11000.0f, autoMasterAirDb);
            masterAutoAirSideEq.setHighShelf(currentSampleRate, 11000.0f, autoMasterAirDb * ((autoMasterMidSideWidth < 1.0f) ? 0.75f : 1.0f));
        }
        autoMbLowThresh  = finiteClamp(lowTh, 0.07f, 0.72f, 0.35f);
        autoMbMidThresh  = finiteClamp(midTh, 0.07f, 0.72f, 0.35f);
        autoMbHighThresh = finiteClamp(hiTh,  0.07f, 0.68f, 0.35f);
        autoMbLowExp     = (1.0f / finiteClamp(lowRatio, 1.20f, 3.00f, 1.50f)) - 1.0f;
        autoMbMidExp     = (1.0f / finiteClamp(midRatio, 1.15f, 2.60f, 1.50f)) - 1.0f;
        autoMbHighExp    = (1.0f / finiteClamp(hiRatio,  1.15f, 2.50f, 1.40f)) - 1.0f;
        autoMbLowMakeupLin  = std::pow(10.0f, finiteClamp(lowMkDb, -1.2f, 1.2f, 0.0f) / 20.0f);
        autoMbMidMakeupLin  = std::pow(10.0f, finiteClamp(midMkDb, -1.2f, 1.2f, 0.0f) / 20.0f);
        autoMbHighMakeupLin = std::pow(10.0f, finiteClamp(hiMkDb,  -1.2f, 1.2f, 0.0f) / 20.0f);
        autoMasterLimDriveLin = std::pow(10.0f, finiteClamp(limDriveDb, -3.0f, 6.0f, 0.0f) / 20.0f);
        autoMasterLimCeilLin  = std::pow(10.0f, finiteClamp(limCeilDb, -2.0f, -0.2f, -1.0f) / 20.0f);
        autoMasterLimRelSec   = finiteClamp(limRelMs, 20.0f, 75.0f, 40.0f) * 0.001f;
        autoMasterLimKneeRatio = finiteClamp(limKneeRatio, 0.80f, 0.92f, 0.84f);
    }
    void setAutoMasterExtendedEq(float nasalDb, float nasalHz, float biteDb, float biteHz) noexcept
    {
        autoMasterNasalDb = finiteClamp(nasalDb, -2.5f, 0.5f, 0.0f);
        autoMasterBiteDb  = finiteClamp(biteDb,  -2.2f, 0.5f, 0.0f);
        if (currentSampleRate > 1000.0)
        {
            masterAutoNasalEq.setPeak(currentSampleRate, finiteClamp(nasalHz, 630.0f, 1260.0f, 800.0f), 1.3f, autoMasterNasalDb);
            masterAutoBiteEq.setPeak(currentSampleRate,  finiteClamp(biteHz, 3980.0f, 6685.0f, 5000.0f), 1.2f, autoMasterBiteDb);
        }
    }
    void setAutoMasterDynamic(int sectionIdx, float closedLoopLufsTrimDb, float sectionLufsOffsetDb = 0.0f) noexcept
    {
        // v84.0: Macro-Dynamic Mastering (Breakdown=-0.6dB/0.94x, Buildup=-0.3dB/0.97x, Drop=+0.5dB/1.04x) + Section LUFS offset
        const float secDb = (sectionIdx == 0) ? 0.5f : ((sectionIdx == 1) ? -0.6f : ((sectionIdx == 2) ? -0.3f : 0.0f));
        const float safeSecOffsetDb = finiteClamp(sectionLufsOffsetDb, -6.0f, 3.0f, 0.0f);
        autoMasterSecDriveLin   = std::pow(10.0f, (secDb + safeSecOffsetDb) / 20.0f);
        autoMasterSecWidthScale = (sectionIdx == 0) ? 1.04f : ((sectionIdx == 1) ? 0.94f : ((sectionIdx == 2) ? 0.97f : 1.0f));
        autoMasterLufsServoLin  = std::pow(10.0f, finiteClamp(closedLoopLufsTrimDb, -1.8f, 1.8f, 0.0f) / 20.0f);
    }

    static constexpr size_t kMaxPairwiseScRules = 4;

    void setBandLimitedPairwiseSidechainBank(const std::array<float, kMaxPairwiseScRules>& centerHz,
                                             const std::array<float, kMaxPairwiseScRules>& q,
                                             const std::array<float, kMaxPairwiseScRules>& gainReductionDb) noexcept
    {
        const float slew = blockSlewCoeff(0.28f);
        for (size_t k = 0; k < kMaxPairwiseScRules; ++k)
        {
            const float safeHz = finiteClamp(centerHz[k], 40.0f, 16000.0f, 1000.0f);
            const float safeQ = finiteClamp(q[k], 0.4f, 6.0f, 1.2f);
            const float safeDb = finiteClamp(gainReductionDb[k], -6.0f, 0.0f, 0.0f);
            smoothedPairwiseScDbBank[k] += slew * (safeDb - smoothedPairwiseScDbBank[k]);
            if (smoothedPairwiseScDbBank[k] < -0.08f)
                pairwiseScEqBank[k].setPeak(currentSampleRate, safeHz, safeQ, smoothedPairwiseScDbBank[k]);
            else if (std::abs(pairwiseScEqBank[k].lastGainDb) > 0.01f)
                pairwiseScEqBank[k].setIdentity();
        }
    }

    void setBandLimitedPairwiseSidechain(float centerHz, float q, float gainReductionDb) noexcept
    {
        setBandLimitedPairwiseSidechainBank(
            { centerHz, 1000.0f, 1000.0f, 1000.0f },
            { q, 1.2f, 1.2f, 1.2f },
            { gainReductionDb, 0.0f, 0.0f, 0.0f });
    }
    void setLeadPocketCenterHz(float hz) noexcept
    {
        leadPocketCenterHz = (std::isfinite(hz) && hz > 150.0f) ? std::clamp(hz, 400.0f, 4000.0f) : 1800.0f;
    }
    void setMasterGlueLowHz(float hz) noexcept
    {
        const float clamped = finiteClamp(hz, 90.0f, 140.0f, 110.0f);
        if (std::abs(clamped - lastMasterGlueLowHz) > 3.0f)
        {
            lastMasterGlueLowHz = clamped;
            masterGlueLowLp.setCutoffFrequency(lastMasterGlueLowHz);
            masterGlueLowHp.setCutoffFrequency(lastMasterGlueLowHz);
        }
    }
    void setPhaseAlignment(bool invertPolarity, float delayMs) noexcept
    {
        phaseInvert = invertPolarity;
        const float safeDelayMs = std::isfinite(delayMs) ? delayMs : 0.0f;
        phaseDelaySamples = std::clamp(safeDelayMs * 0.001f * static_cast<float>(currentSampleRate), 0.0f, static_cast<float>(phaseDelayBufLen - 4));
    }
    void setDuckingDelayAndTighten(float delayMix01, float tighten01) noexcept
    {
        targetDelayMix = finiteClamp(delayMix01, 0.0f, 0.38f, 0.0f);
        targetTighten = finiteClamp(tighten01, 0.0f, 1.0f, 0.0f);
    }
    void setV59VocalPreDelayFloor(bool isVocalLead) noexcept
    {
        vocalPreDelayFloorActive = isVocalLead;
    }

    void setV54RoleDeEssFreqHz(float hz) noexcept
    {
        const float clamped = std::clamp(hz, 3500.0f, 9500.0f);
        if (std::abs(clamped - lastDeEssFreqHz) > 50.0f)
        {
            lastDeEssFreqHz = clamped;
            deEssHpf.setHighPass(currentSampleRate, lastDeEssFreqHz, 0.7071f);
        }
    }

    void setV5Engines(bool midOnlyEq, float deEss01, float hallVerbMix01, int monitorModeIdx) noexcept
    {
        midOnlyUnmask = midOnlyEq;
        targetDeEss = finiteClamp(deEss01, 0.0f, 1.0f, 0.0f);
        targetHallVerbMix = finiteClamp(hallVerbMix01, 0.0f, 0.42f, 0.0f);
        const int clampedMonitor = std::clamp(monitorModeIdx, 0, 4);
        if (clampedMonitor != currentMonitorMode)
        {
            currentMonitorMode = clampedMonitor;
            monFilter1.reset();
            monFilter2.reset();
            if (currentMonitorMode == 1) // Club PA
            {
                monFilter1.setPeak(currentSampleRate, 55.0f, 0.9f, 2.5f);
                monFilter2.setHighShelf(currentSampleRate, 10000.0f, -2.0f);
            }
            else if (currentMonitorMode == 2) // Phone Speaker
            {
                monFilter1.setHighPass(currentSampleRate, 280.0f, 0.8f);
                monFilter2.setLowPass(currentSampleRate, 4500.0f, 0.8f);
            }
            else if (currentMonitorMode == 3) // Car Stereo
            {
                monFilter1.setPeak(currentSampleRate, 70.0f, 0.85f, 3.0f);
                monFilter2.setPeak(currentSampleRate, 1500.0f, 1.0f, -2.0f);
            }
            else if (currentMonitorMode == 4) // Earbuds
            {
                monFilter1.setHighPass(currentSampleRate, 45.0f, 0.707f);
                monFilter2.setPeak(currentSampleRate, 3500.0f, 1.1f, 1.8f);
            }
        }
    }
    void setLoudnessMatchedBypass(bool bypassed) noexcept
    {
        aiBypassed = bypassed;
        bypassMixSmoothed.setTargetValue(bypassed ? 1.0f : 0.0f);
    }
    void setV6Engines(float hpfHz, float wLow, float wMid, float wHigh, int limiterCharIdx) noexcept
    {
        autoHpfCutoffHz = finiteClamp(hpfHz, 0.0f, 300.0f, 0.0f);
        const float effHpf = (masterBusMode && proCleanMix) ? std::max(autoHpfCutoffHz, 28.0f) : autoHpfCutoffHz;
        if (effHpf >= 20.0f)
        {
            autoHpf.setHighPass(currentSampleRate, effHpf, 0.7071f);
            autoHpf2.setHighPass(currentSampleRate, effHpf, 0.7071f);
        }
        targetWidthLow = finiteClamp(wLow, 0.0f, 1.5f, 1.0f);
        targetWidthMid = finiteClamp(wMid, 0.0f, 1.75f, 1.0f);
        targetWidthHigh = finiteClamp(wHigh, 0.0f, 1.85f, 1.0f);
        limiterCharacter = std::clamp(limiterCharIdx, 0, 2);
    }
    void setV7Engines(float airLiftDb) noexcept
    {
        airLiftGainDb = finiteClamp(airLiftDb, 0.0f, 3.5f, 0.0f);
        updateConsolidatedChannelEq();
    }
    void setV8Engines(float mudDipDb, float parallelMix01) noexcept
    {
        smoothedMudDipDb += blockSlewCoeff(0.22f) * (finiteClamp(mudDipDb, -4.5f, 0.0f, 0.0f) - smoothedMudDipDb);
        targetParallelCrush = finiteClamp(parallelMix01, 0.0f, 0.45f, 0.0f);
        updateConsolidatedChannelEq();
    }
    void setV9Engines(float contrastPan,
                      bool stemRemixOn,
                      GenreProfile genre,
                      float stemRescueStrength01,
                      bool phaseGuardOn,
                      const std::array<float, 4>& userStemTrimDb) noexcept
    {
        contrastSpacePan = finiteClamp(contrastPan, -0.85f, 0.85f, 0.0f);
        stemRemixEnabled = stemRemixOn;
        stemGenre = genre;
        stemRescueStrength = finiteClamp(stemRescueStrength01, 0.0f, 1.0f, 0.0f);
        stemPhaseGuard = phaseGuardOn;
        for (size_t i = 0; i < 4; ++i)
            stemUserTrimDb[i] = finiteClamp(userStemTrimDb[i], -12.0f, 12.0f, 0.0f);
    }
    void setInLinkedMultiTrackMix(bool linked) noexcept { inLinkedMultiTrackMix = linked; }
    void setSidechainReleaseMs(float relMs) noexcept { customScReleaseMs = finiteClamp(relMs, 0.0f, 600.0f, 0.0f); }
    void setSidechainCrestScale(float scale) noexcept { scCrestScale = finiteClamp(scale, 0.60f, 1.15f, 1.0f); }

    StemRemixTelemetry getStemTelemetry() const noexcept { return stemEngine.getTelemetry(); }

    void setV12AiEqAndComp(const std::array<float, 6>& eq6Db,
                           float threshDb,
                           float ratio,
                           float attackMs,
                           float releaseMs,
                           float makeupDb,
                           float compMix01) noexcept
    {
        for (size_t i = 0; i < 6; ++i)
        {
            float target = finiteClamp(eq6Db[i], -5.5f, 3.2f, 0.0f);
            // v52.0: Dynamic Vocal-Gated aiEq6 for upper-mid unmasking cuts so backing instruments breathe during vocal rests
            if (hasSpectralSidechainData && !masterBusMode && (i == 3 || i == 4) && target < -0.15f)
            {
                const float dynScale = 0.45f + 0.55f * std::max(targetLeadEnv, dynUnmaskEnv);
                target *= dynScale;
            }
            smoothedAiEq6Db[i] += blockSlewCoeff(0.07f) * (target - smoothedAiEq6Db[i]); // Ultra-smooth time-constant ear slewing!
        }
        updateConsolidatedChannelEq();

        aiCompThreshDb = finiteClamp(threshDb, -44.0f, -4.0f, -18.0f);
        aiCompRatio = finiteClamp(ratio, 1.2f, 6.0f, 2.0f);
        const float safeAtkMs = finiteClamp(attackMs, 1.0f, 500.0f, 15.0f);
        const float safeRelMs = finiteClamp(releaseMs, 10.0f, 2000.0f, 120.0f);
        aiCompAttackCoeff = 1.0f - std::exp(-1.0f / (safeAtkMs * 0.001f * static_cast<float>(currentSampleRate)));
        aiCompReleaseCoeff = 1.0f - std::exp(-1.0f / (safeRelMs * 0.001f * static_cast<float>(currentSampleRate)));
        aiCompMakeupLin = std::pow(10.0f, finiteClamp(makeupDb, 0.0f, 5.5f, 0.0f) / 20.0f);
        aiCompMix = finiteClamp(compMix01, 0.0f, 1.0f, 0.0f);
    }

    float getLastAiCompGrDb() const noexcept { return lastAiCompGrDb; }

    void setV13StudioShaper(StudioConsoleFlavor flavor,
                            float pultecBoostDb,
                            float pultecDipDb,
                            float maagAirDb,
                            float consoleDrive01,
                            float tapeGlue01) noexcept
    {
        studioFlavor = flavor;
        const float sCoeff13 = blockSlewCoeff(0.20f);
        smoothedPultecBoostDb += sCoeff13 * (finiteClamp(pultecBoostDb, 0.0f, 3.0f, 0.0f) - smoothedPultecBoostDb);
        smoothedPultecDipDb   += sCoeff13 * (finiteClamp(pultecDipDb, -2.5f, 0.0f, 0.0f) - smoothedPultecDipDb);
        smoothedMaagAirDb     += sCoeff13 * (finiteClamp(maagAirDb, 0.0f, 3.0f, 0.0f) - smoothedMaagAirDb);

        studioConsoleDrive = finiteClamp(consoleDrive01, 0.0f, 1.0f, 0.0f);
        studioTapeGlue = finiteClamp(tapeGlue01, 0.0f, 1.0f, 0.0f);
        updateConsolidatedChannelEq();
    }

    void setV14ZeroKnowledgeStudio(float cleanerAmt01,
                                   bool vocalDePlosiveOn,
                                   float inputTrimDb,
                                   bool inputDeClipOn) noexcept
    {
        studioCleanerAmt = finiteClamp(cleanerAmt01, 0.0f, 1.0f, 0.0f);
        vocalDePlosiveActive = vocalDePlosiveOn;
        inputTrimSmoothed.setTargetValue(std::pow(10.0f, finiteClamp(inputTrimDb, -9.0f, 9.0f, 0.0f) / 20.0f));
        inputDeClipEnabled = inputDeClipOn;
    }

    // v75.0 AI De-Clipper & Parabolic Peak Reconstructor (reconstructs flat-topped digital clips >= 3 samples)
    static int reconstructClippedPeaks(float* samples, int numSamples, float clipThreshold = 0.995f) noexcept
    {
        if (samples == nullptr || numSamples < 6)
            return 0;
        int repairedRuns = 0;
        int i = 1;
        while (i < numSamples - 1)
        {
            const float v = samples[i];
            if (std::abs(v) >= clipThreshold)
            {
                const float sign = (v >= 0.0f) ? 1.0f : -1.0f;
                int runEnd = i;
                while (runEnd + 1 < numSamples - 1 && (samples[runEnd + 1] * sign) >= clipThreshold)
                    ++runEnd;
                const int runLen = runEnd - i + 1;
                if (runLen >= 3 && runLen <= 48)
                {
                    const float slopeIn = std::max(0.0f, (samples[i] - samples[i - 1]) * sign);
                    const float slopeOut = std::max(0.0f, (samples[runEnd] - samples[runEnd + 1]) * sign);
                    const float archHeight = std::clamp(0.25f * (slopeIn + slopeOut) * static_cast<float>(runLen), 0.01f, 0.28f);
                    for (int k = 0; k < runLen; ++k)
                    {
                        const float u = (static_cast<float>(k) + 0.5f) / static_cast<float>(runLen);
                        const float parabola = 4.0f * u * (1.0f - u);
                        samples[i + k] = sign * (clipThreshold + archHeight * parabola);
                    }
                    ++repairedRuns;
                }
                i = runEnd + 1;
            }
            else
            {
                ++i;
            }
        }
        return repairedRuns;
    }

    // v77.0 AI Vocal Breath & Room-Tone Continuity Filler (fills dead-silent gaps with -54 dBFS room tone)
    static int fillVocalSilenceContinuity(float* samples,
                                          int numSamples,
                                          float gateThreshold = 0.004f,
                                          float roomToneLinear = 0.002f) noexcept
    {
        if (samples == nullptr || numSamples < 32)
            return 0;
        int filledSamples = 0;
        uint32_t rng = 0x12345678u;
        for (int i = 0; i < numSamples; ++i)
        {
            if (std::abs(samples[i]) < gateThreshold * 0.25f)
            {
                rng = rng * 1664525u + 1013904223u;
                const float noise = (static_cast<float>(rng & 0xFFFFu) / 32768.0f - 1.0f);
                samples[i] = noise * roomToneLinear;
                ++filledSamples;
            }
        }
        return filledSamples;
    }

    // v81.0 Analog Console L/R Transformer Crosstalk Helper
    static void applyConsoleCrosstalk(float& l, float& r, float crosstalkLinear = 0.008f) noexcept
    {
        const float c = std::clamp(crosstalkLinear, 0.0f, 0.05f);
        const float inL = l;
        const float inR = r;
        l = inL * (1.0f - c) + inR * c;
        r = inR * (1.0f - c) + inL * c;
    }

    // v82.0 Consonant-vs-Air Transient-Aware De-Esser Gain Helper (attenuates only sharp sibilant bursts)
    static float computeTransientDeEssGain(float hiSample,
                                           float& fastEnv,
                                           float& slowEnv,
                                           float strength01) noexcept
    {
        const float ax = std::abs(hiSample);
        fastEnv += ((ax > fastEnv) ? 0.18f : 0.02f) * (ax - fastEnv);
        slowEnv += ((ax > slowEnv) ? 0.015f : 0.004f) * (ax - slowEnv);
        const float burst = std::max(0.0f, fastEnv - slowEnv * 1.25f);
        const float excess = std::clamp(burst * 6.0f, 0.0f, 1.0f);
        return 1.0f - std::clamp(strength01, 0.0f, 1.0f) * 0.55f * excess;
    }

    // v83.0 L/R Harmonic Symmetry Checker for Stereo Saturators
    static void balanceStereoSaturationSymmetry(float& driveL, float& driveR, float rmsL, float rmsR) noexcept
    {
        const float sum = rmsL + rmsR;
        if (sum <= 1.0e-5f)
            return;
        const float ratioL = std::clamp(rmsL / sum, 0.15f, 0.85f);
        const float ratioR = 1.0f - ratioL;
        driveL *= std::clamp(0.5f / ratioL, 0.70f, 1.35f);
        driveR *= std::clamp(0.5f / ratioR, 0.70f, 1.35f);
    }

    void setV14NoteClashFix(float clashHz, float notchDb) noexcept
    {
        noteClashNotchHz = finiteClamp(clashHz, 0.0f, 3500.0f, 0.0f);
        const float targetDb = (noteClashNotchHz >= 35.0f) ? finiteClamp(notchDb, -9.5f, 0.0f, 0.0f) : 0.0f;
        smoothedClashNotchDb += blockSlewCoeff(0.12f) * (targetDb - smoothedClashNotchDb);
        if (smoothedClashNotchDb < -0.08f && noteClashNotchHz >= 35.0f)
        {
            const float nyqCap = static_cast<float>(currentSampleRate) * 0.44f;
            for (int h = 0; h < 3; ++h)
            {
                const float f = noteClashNotchHz * static_cast<float>(h + 1);
                const float db = (h == 2) ? (smoothedClashNotchDb * 0.65f) : smoothedClashNotchDb;
                if (f < nyqCap)
                    noteClashNotch[static_cast<size_t>(h)].setPeak(currentSampleRate, f, 5.5f, db);
            }
        }
    }

    void setHumAndRoomCleanup(float humHz, float humDipDb, float roomHz, float roomDipDb) noexcept
    {
        humTargetHz = (std::isfinite(humHz) && humHz >= 45.0f && humHz <= 65.0f) ? humHz : 0.0f;
        const float targetHumDb = (humTargetHz > 0.0f) ? finiteClamp(humDipDb, -12.0f, 0.0f, 0.0f) : 0.0f;
        smoothedHumDipDb += blockSlewCoeff(0.15f) * (targetHumDb - smoothedHumDipDb);
        if (smoothedHumDipDb < -0.10f && humTargetHz > 0.0f)
        {
            const float nyqCap = static_cast<float>(currentSampleRate) * 0.44f;
            if (humTargetHz < nyqCap)
                humNotch[0].setPeak(currentSampleRate, humTargetHz, 9.0f, smoothedHumDipDb);
            if (humTargetHz * 2.0f < nyqCap)
                humNotch[1].setPeak(currentSampleRate, humTargetHz * 2.0f, 8.0f, smoothedHumDipDb * 0.55f);
        }

        roomModeTargetHz = (std::isfinite(roomHz) && roomHz >= 160.0f && roomHz <= 560.0f) ? roomHz : 0.0f;
        const float targetRoomDb = (roomModeTargetHz > 0.0f) ? finiteClamp(roomDipDb, -6.0f, 0.0f, 0.0f) : 0.0f;
        smoothedRoomModeDipDb += blockSlewCoeff(0.15f) * (targetRoomDb - smoothedRoomModeDipDb);
        if (smoothedRoomModeDipDb < -0.08f && roomModeTargetHz > 0.0f)
            roomModeNotch.setPeak(currentSampleRate, roomModeTargetHz, 4.8f, smoothedRoomModeDipDb);
    }

    void setTransientTonalSplit(float transBrightDb, float tonalTiltDb) noexcept
    {
        targetTransientBrightDb = finiteClamp(transBrightDb, -3.0f, 3.5f, 0.0f);
        targetTonalBodyTiltDb = finiteClamp(tonalTiltDb, -3.0f, 3.0f, 0.0f);
    }

    void setV14MixHeadroom(bool enabled) noexcept
    {
        mixHeadroomEnabled = enabled;
    }

    void setV15StudioSuite(float spotlightDb,
                           float proximityDeBoom01) noexcept
    {
        spotlightSmoothed.setTargetValue(std::pow(10.0f, finiteClamp(spotlightDb, -3.0f, 2.0f, 0.0f) / 20.0f));
        proximityDeBoomAmt = finiteClamp(proximityDeBoom01, 0.0f, 1.0f, 0.0f);
    }

    void setV16UltimateStudio(float masterMidCutDb,
                              float masterSideAirDb) noexcept
    {
        const float sCoeff16 = blockSlewCoeff(0.20f);
        smoothedMasterMidCutDb += sCoeff16 * (finiteClamp(masterMidCutDb, -2.5f, 0.0f, 0.0f) - smoothedMasterMidCutDb);
        smoothedMasterSideAirDb += sCoeff16 * (finiteClamp(masterSideAirDb, 0.0f, 2.5f, 0.0f) - smoothedMasterSideAirDb);
        if (smoothedMasterMidCutDb < -0.05f)
            masterMidMudEq.setPeak(currentSampleRate, 250.0f, 1.1f, smoothedMasterMidCutDb);
        if (smoothedMasterSideAirDb > 0.05f)
            masterSideAirEq.setHighShelf(currentSampleRate, 10000.0f, smoothedMasterSideAirDb);
    }

    void setSubOnlySidechain(bool subOnlyScOn) noexcept
    {
        subOnlySidechainActive = subOnlyScOn;
    }
    void setSubSidechainCrossoverHz(float hz) noexcept
    {
        const float clamped = finiteClamp(hz, 85.0f, 140.0f, 110.0f);
        if (std::abs(clamped - lastScSubHz) > 3.0f)
        {
            lastScSubHz = clamped;
            scSubLp.setCutoffFrequency(lastScSubHz);
            scSubHp.setCutoffFrequency(lastScSubHz);
        }
    }
    void setStemSoloMode(int soloIdx) noexcept { stemSoloIdx = std::clamp(soloIdx, 0, 10); }


    // Freeze mode: removes the Doubler's LFO delay modulation (no pitch wobble at all)
    void setV23FreezeStable(bool frozen) noexcept
    {
        freezeStable = frozen;
        hallReverb.setModulation(!freezeStable);
    }

    // v29.0: Psychoacoustic 3D Space (ITD + Head-Shadowing + Early Reflections)

    // v24.0 Master Loudness Finisher: target-matched glue + peak-safe ceiling (0=Club -7, 1=SoundCloud -11, 2=Stream -14)
    void setV27ProCleanMix(bool enabled) noexcept
    {
        proCleanMix = enabled;
        if (!enabled)
        {
            masterCleanMudDb = 0.0f;
            masterCleanGlareDb = 0.0f;
        }
        updateConsolidatedChannelEq();
    }

    // v29.8: Level & Pan Only mode (places pre-mixed stems/acapellas without changing tone or dynamics)
    void setV29LevelPanOnly(bool enabled) noexcept { levelPanOnly = enabled; }

    // v43.0: Delta Listen mode ("Hear What AI Changed": outputs Processed - PhaseAlignedLoudnessMatchedDry)
    void setDeltaListenMode(bool enabled) noexcept
    {
        deltaListenMode = enabled;
        deltaMixSmoothed.setTargetValue(enabled ? 1.0f : 0.0f);
    }

    // v44.0: True 65-Tap Symmetric Linear-Phase FIR Mastering Mode (0.000 deg phase distortion, exact 32-sample group delay)
    void setLinearPhaseMasteringMode(bool enabled) noexcept
    {
        if (linearPhaseMasterMode != enabled)
        {
            linearPhaseMasterMode = enabled;
            if (masterBusMode || !linearPhaseChannelMode)
            {
                linFirBufL.fill(0.0f);
                linFirBufR.fill(0.0f);
                linFirDryBufL.fill(0.0f);
                linFirDryBufR.fill(0.0f);
                linFirWritePos = 0;
                linFirDryPos = 0;
            }
            midGlueEnv = 0.0f;
            highGlueEnv = 0.0f;
        }
    }
    bool isLinearPhaseMasteringMode() const noexcept { return linearPhaseMasterMode; }

    // v48.0: Optional 65-Tap Linear-Phase Channel EQ / Bus Mode & 3ms Lookahead Channel Dynamics
    void setV48LinearPhaseChannel(bool enabled) noexcept
    {
        if (linearPhaseChannelMode != enabled)
        {
            linearPhaseChannelMode = enabled;
            if (!masterBusMode || !linearPhaseMasterMode)
            {
                linFirBufL.fill(0.0f);
                linFirBufR.fill(0.0f);
                linFirDryBufL.fill(0.0f);
                linFirDryBufR.fill(0.0f);
                linFirWritePos = 0;
                linFirDryPos = 0;
            }
            if (enabled && !masterBusMode)
                rebuildCustomChannelFirIfNeeded();
        }
    }
    bool isLinearPhaseChannelMode() const noexcept { return linearPhaseChannelMode; }
    bool getHasFullBand24Unmask() const noexcept { return hasFullBand24Unmask; }
    const std::array<float, kNumBands24>& getFullBand24FilterDb() const noexcept { return smoothedBand24Db; }

    void setV48LookaheadDynamics(bool enabled) noexcept
    {
        if (lookaheadDynamicsEnabled != enabled)
        {
            lookaheadDynamicsEnabled = enabled;
            if (!masterBusMode)
            {
                dynLaBuf.clear();
                dynWetLaPos = 0;
                dynDryLaPos = 0;
            }
        }
    }
    bool isLookaheadDynamicsEnabled() const noexcept { return lookaheadDynamicsEnabled; }

    // v44.0: Cross-Track Live Mic De-Bleed Gate & Smart Idle Sleep state
    void setCrossTrackDeBleed(float amount01) noexcept
    {
        crossTrackDeBleedAmt = finiteClamp(amount01, 0.0f, 0.95f, 0.0f);
    }
    bool isIdleSleeping() const noexcept { return idleSleeping; }

    // v45.0: Headphone Crossfeed & Virtual Studio Monitor Simulation (auto-bypassed when offlineRenderMode == true)
    void setHeadphoneCrossfeed(bool enabled, float amount01 = 0.48f) noexcept
    {
        headphoneCrossfeedEnabled = enabled;
        headphoneCrossfeedAmt = finiteClamp(amount01, 0.0f, 1.0f, 0.48f);
    }
    bool isHeadphoneCrossfeedEnabled() const noexcept { return headphoneCrossfeedEnabled; }

    // v76.0 AI Nearfield Studio Monitor Virtualizer (ITD + pinna/chest crossfeed calibration)
    void setNearfieldMonitorVirtualizer(bool enabled, float amount01 = 0.55f) noexcept
    {
        nearfieldVirtualizerEnabled = enabled;
        nearfieldVirtualizerAmt = finiteClamp(amount01, 0.0f, 1.0f, 0.55f);
        if (enabled)
            setHeadphoneCrossfeed(true, std::clamp(0.35f + 0.45f * nearfieldVirtualizerAmt, 0.0f, 1.0f));
    }
    bool isNearfieldMonitorVirtualizerEnabled() const noexcept { return nearfieldVirtualizerEnabled; }

    void setV24Finisher(bool enabled, int lufsTargetIdx) noexcept
    {
        finisherOn = enabled;
        if (!enabled)
        {
            glueThresh = 0.42f;
            glueExp = -0.45f;
            return;
        }
        const int idx = std::clamp(lufsTargetIdx, 0, static_cast<int>(LoudnessTarget::Count) - 1);
        static constexpr float kThresh[6]  = { 0.34f, 0.38f, 0.42f, 0.42f, 0.48f, 0.38f };
        static constexpr float kExp[6]     = { -0.55f, -0.50f, -0.42f, -0.42f, -0.35f, -0.46f };
        static constexpr float kCeilDb[6]  = { -0.85f, -1.05f, -1.5f, -1.5f, -1.5f, -1.05f }; // includes inter-sample-peak margin
        static_assert(std::size(kThresh) == static_cast<size_t>(LoudnessTarget::Count));
        glueThresh = kThresh[idx];
        glueExp = kExp[idx];
        finisherCeilLin = std::pow(10.0f, kCeilDb[idx] / 20.0f);
    }
    float getFinisherGainReductionDb() const noexcept { return 20.0f * std::log10(std::max(finisherGain, 0.05f)); }

    void setV22UnifiedStudioRoom(int roomPresetIdx) noexcept
    {
        const int clamped = std::clamp(roomPresetIdx, 0, 2);
        if (clamped == currentUnifiedRoom)
            return;
        currentUnifiedRoom = clamped;

        HadamardFdnReverb::Parameters hallP;
        hallP.wetLevel = 1.0f;
        hallP.dryLevel = 0.0f;
        hallP.freezeMode = 0.0f;
        if (clamped == 0) // Tight Studio Booth
        {
            hallP.roomSize = 0.36f;
            hallP.damping = 0.62f;
            hallP.width = 0.85f;
        }
        else if (clamped == 2) // Wide Concert Hall
        {
            hallP.roomSize = 0.84f;
            hallP.damping = 0.34f;
            hallP.width = 1.0f;
        }
        else // Warm Live Room (default)
        {
            hallP.roomSize = 0.62f;
            hallP.damping = 0.48f;
            hallP.width = 0.96f;
        }
        // v53.0: BPM-adaptive decay scaling (tighten on fast >128 BPM mixes, breathe on <105 BPM mixes)
        const float bpmDecayScale = (currentBpm > 128.0)
            ? std::clamp(1.0f - static_cast<float>(currentBpm - 128.0) * 0.0035f, 0.78f, 1.0f)
            : ((currentBpm < 105.0) ? std::clamp(1.0f + static_cast<float>(105.0 - currentBpm) * 0.003f, 1.0f, 1.12f) : 1.0f);
        hallP.roomSize = std::clamp(hallP.roomSize * bpmDecayScale, 0.28f, 0.90f);
        hallReverb.setParameters(hallP);
    }

    void setTargetPan(float pan, float smoothingMs, bool immediate = false) noexcept
    {
        const double safeSmoothMs = std::isfinite(smoothingMs) ? static_cast<double>(smoothingMs) : 50.0;
        const double rampSec = std::clamp(safeSmoothMs * 0.001, 0.015, 2.5);
        if (std::abs(rampSec - lastRampSec) > 0.005)
        {
            lastRampSec = rampSec;
            const float cur = panSmoothed.getCurrentValue();
            panSmoothed.reset(currentSampleRate, rampSec);
            panSmoothed.setCurrentAndTargetValue(cur);
        }
        const float target = std::isfinite(pan) ? std::clamp(pan, -1.0f, 1.0f) : 0.0f;
        if (immediate)
            panSmoothed.setCurrentAndTargetValue(target);
        else
            panSmoothed.setTargetValue(target);
    }

    void setBassMono(bool enabled, float cutoffHz) noexcept
    {
        bassMonoEnabled = enabled;
        const float clamped = std::isfinite(cutoffHz) ? std::clamp(cutoffHz, 20.0f, 350.0f) : 140.0f;
        if (std::abs(clamped - lastCutoffHz) > 0.5f)
        {
            lastCutoffHz = clamped;
            lowPass.setCutoffFrequency(clamped);
            highPass.setCutoffFrequency(clamped);
            dryApBassMono.setCutoffFrequency(clamped);
        }
    }

    void setMotion(float effectiveDepth01,
                   double bpm,
                   float beatsPerCycle,
                   double phaseOffsetRad,
                   bool hasTransportPpq,
                   double transportPpq) noexcept
    {
        const float safeDepth = std::isfinite(effectiveDepth01) ? std::clamp(effectiveDepth01, 0.0f, 0.65f) : 0.0f;
        motionDepthSmoothed.setTargetValue(safeDepth);
        currentBpm = std::isfinite(bpm) ? std::clamp(bpm, 40.0, 240.0) : 128.0;
        currentBeatsPerCycle = std::isfinite(beatsPerCycle) ? std::max(0.25f, beatsPerCycle) : 4.0f;
        userPhaseOffsetRad = std::isfinite(phaseOffsetRad) ? phaseOffsetRad : 0.0;

        if (hasTransportPpq && std::isfinite(transportPpq) && currentBeatsPerCycle > 0.0f)
        {
            const double cycles = transportPpq / static_cast<double>(currentBeatsPerCycle);
            lfoPhaseRad = std::fmod(cycles * kTwoPi, kTwoPi);
            if (lfoPhaseRad < 0.0)
                lfoPhaseRad += kTwoPi;
        }
    }

    // v42.0: High-precision offline render flag (enables 4x polyphase oversampled True-Peak ISP limiting)
    void setOfflineRenderMode(bool offline) noexcept
    {
        if (offlineRenderMode != offline)
        {
            offlineRenderMode = offline;
            masterOversampler.reset();
            masterOversampler4x.reset();
            tpLookaheadBuf.clear();
            tpLaWritePos = 0;
        }
    }

    // v42.0: Exact sample latency reported to DAW for Plugin Delay Compensation (PDC)
    void setBlockNumSamples(int numSamples) noexcept
    {
        if (numSamples > 0)
            lastBlockSec = static_cast<double>(numSamples) / std::max(8000.0, currentSampleRate);
    }

    void setVocalFundamentalHz(float hz) noexcept
    {
        vocalFundCarveHz = (hz > 70.0f) ? std::clamp(hz * 1.5f, 180.0f, 450.0f) : 340.0f;
    }

    int getLatencySamples() const noexcept
    {
        if (!masterBusMode)
        {
            if (levelPanOnly)
                return 0;
            const int linChDelay = linearPhaseChannelMode ? kLinFirCenter : 0;
            const int laChSamples = (lookaheadDynamicsEnabled && dynLaBuf.getNumChannels() >= 4 && dynLaBuf.getNumSamples() > 8)
                ? std::clamp(static_cast<int>(currentSampleRate * 0.003), 8, dynLaBuf.getNumSamples() - 2)
                : 0;
            return linChDelay + laChSamples;
        }
        const int osFactor = offlineRenderMode ? 4 : 2;
        const float osLatency = offlineRenderMode
            ? masterOversampler4x.getLatencyInSamples()
            : masterOversampler.getLatencyInSamples();
        const float osSr = static_cast<float>(currentSampleRate * static_cast<double>(osFactor));
        const int laOsSamples = (proCleanMix && tpLookaheadBuf.getNumSamples() > 32)
            ? std::clamp(static_cast<int>(0.0015f * osSr), 16, tpLookaheadLen - 2)
            : 0;
        const int linFirDelay = linearPhaseMasterMode ? kLinFirCenter : 0;
        return std::max(0, linFirDelay + static_cast<int>(std::round(osLatency)) + (laOsSamples / osFactor));
    }

    int getMaximumLatencySamples() const noexcept
    {
        const int channelMax = kLinFirCenter + std::max(8, dynLaBuf.getNumSamples() - 2);
        const auto osMax = std::max(masterOversampler.getLatencyInSamples(),
                                    masterOversampler4x.getLatencyInSamples());
        const int masterMax = kLinFirCenter + static_cast<int>(std::ceil(osMax))
                            + std::max(16, tpLookaheadBuf.getNumSamples() - 2) / 2;
        return std::max(channelMax, masterMax);
    }

    static int specBandForFreq(float hz) noexcept
    {
        if (hz < 80.0f)   return 0;
        if (hz < 200.0f)  return 1;
        if (hz < 500.0f)  return 2;
        if (hz < 1200.0f) return 3;
        if (hz < 3000.0f) return 4;
        if (hz < 6000.0f) return 5;
        if (hz < 12000.0f)return 6;
        return 7;
    }

    static int specBand24ForFreq(float hz) noexcept
    {
        const float f = std::clamp(hz, 16.0f, 20000.0f);
        int best = 0;
        float bestErr = 1.0e9f;
        for (int b = 0; b < kNumBands24; ++b)
        {
            const float ratio = std::abs(std::log2(f / kBand24CenterHz[static_cast<size_t>(b)]));
            if (ratio < bestErr)
            {
                bestErr = ratio;
                best = b;
            }
        }
        return best;
    }

    static constexpr int broadBandFor24(int b24) noexcept
    {
        if (b24 <= 3)  return 0;
        if (b24 <= 8)  return 1;
        if (b24 <= 12) return 2;
        if (b24 <= 16) return 3;
        if (b24 <= 20) return 4;
        if (b24 == 21) return 5;
        if (b24 == 22) return 6;
        return 7;
    }

    // Backwards-compatible 8-band priority spectral sidechain inputs
    void setSpectralSidechainTargets(const std::array<float, 8>& bands8, float strength01) noexcept
    {
        specSidechainStrength = std::clamp(strength01, 0.0f, 1.0f);
        hasSpectralSidechainData = true;
        hasSpectralSidechainData24 = false;
        const float cAtt = blockSlewCoeff(0.45f);
        const float cRel = blockSlewCoeff(0.18f);
        for (size_t b = 0; b < 8; ++b)
        {
            const float target = std::clamp(bands8[b], 0.0f, 1.5f);
            const float coeff = (target > specSidechainEnv[b]) ? cAtt : cRel;
            specSidechainEnv[b] += coeff * (target - specSidechainEnv[b]);
        }
    }

    // v47.0: High-precision 24-band (1/3-octave) real-time priority spectral sidechain inputs
    void setSpectralSidechainTargets24(const std::array<float, kNumBands24>& bands24, float strength01) noexcept
    {
        specSidechainStrength = finiteClamp(strength01, 0.0f, 1.0f, 0.0f);
        hasSpectralSidechainData = true;
        hasSpectralSidechainData24 = true;
        const float cAtt = blockSlewCoeff(0.45f);
        const float cRel = blockSlewCoeff(0.18f);
        specSidechainEnv.fill(0.0f);
        for (int b = 0; b < kNumBands24; ++b)
        {
            const size_t idx = static_cast<size_t>(b);
            const float target = finiteClamp(bands24[idx], 0.0f, 1.5f, 0.0f);
            const float coeff = (target > specScBands24[idx]) ? cAtt : cRel;
            specScBands24[idx] += coeff * (target - specScBands24[idx]);
            const size_t b8 = static_cast<size_t>(broadBandFor24(b));
            specSidechainEnv[b8] = std::max(specSidechainEnv[b8], specScBands24[idx]);
        }
    }

    // v46.0 / v51.0: Consolidate all static channel EQ / Pultec / Maag / Air / Mud / Sub curves
    // across all modes + build 65-tap custom Linear-Phase Channel FIR kernel when active
    void updateConsolidatedChannelEq() noexcept
    {
        consolidatedEq6Db = smoothedAiEq6Db;
        const float effMudDipDb       = smoothedMudDipDb;
        const float effPultecBoostDb  = smoothedPultecBoostDb;
        const float effPultecDipDb    = smoothedPultecDipDb;
        const float effAirLiftDb      = airLiftGainDb;
        const float effMaagAirDb      = smoothedMaagAirDb;

        if (!masterBusMode)
        {
            consolidatedEq6Db[0] = std::clamp(consolidatedEq6Db[0] + effPultecBoostDb * 0.85f, -5.5f, 5.2f);
            consolidatedEq6Db[1] = std::clamp(consolidatedEq6Db[1] + effPultecDipDb * 0.85f, -5.5f, 3.2f);
            consolidatedEq6Db[2] = std::clamp(consolidatedEq6Db[2] + effMudDipDb * 0.85f, -6.5f, 3.2f);

            if (!midOnlyUnmask)
            {
                // v54.0: Fold full-stereo unmaskEq4 into aiEq6 to eliminate 4 redundant biquads
                consolidatedEq6Db[1] = std::clamp(consolidatedEq6Db[1] + smoothedEqDb[0] * 0.85f, -6.5f, 3.2f);
                consolidatedEq6Db[2] = std::clamp(consolidatedEq6Db[2] + smoothedEqDb[1] * 0.95f, -6.5f, 3.2f);
                consolidatedEq6Db[3] = std::clamp(consolidatedEq6Db[3] + smoothedEqDb[2] * 0.70f, -6.5f, 3.2f);
                consolidatedEq6Db[4] = std::clamp(consolidatedEq6Db[4] + smoothedEqDb[2] * 0.30f + smoothedEqDb[3] * 0.75f, -6.5f, 3.8f);
                consolidatedEq6Db[5] = std::clamp(consolidatedEq6Db[5] + smoothedEqDb[3] * 0.25f, -5.5f, 4.5f);
            }

            const float netAirDb = consolidatedEq6Db[5] + effAirLiftDb * 0.85f + effMaagAirDb * 0.75f;
            consolidatedEq6Db[5] = std::clamp(netAirDb, -5.5f, 4.5f);
        }

        static constexpr std::array<float, 6> kEqFreqs = { 65.0f, 160.0f, 400.0f, 1200.0f, 3500.0f, 9500.0f };
        static constexpr std::array<float, 6> kEqQs    = { 0.80f, 0.95f, 1.00f, 0.95f, 1.00f, 0.75f };
        const float airWeight = std::max(0.0f, airLiftGainDb + smoothedMaagAirDb);
        const float effAirFreqHz = (!masterBusMode && consolidatedEq6Db[5] > 0.1f && airWeight > 0.1f)
            ? std::clamp(9500.0f + 2800.0f * std::min(1.0f, airWeight / 2.5f), 9500.0f, 12800.0f)
            : kEqFreqs[5];

        for (size_t i = 0; i < 6; ++i)
        {
            if (std::abs(consolidatedEq6Db[i]) > 0.06f)
            {
                if (i == 5)
                    aiEq6[i].setHighShelf(currentSampleRate, effAirFreqHz, consolidatedEq6Db[i]);
                else
                    aiEq6[i].setPeak(currentSampleRate, kEqFreqs[i], kEqQs[i], consolidatedEq6Db[i]);
            }
            else if (std::abs(aiEq6[i].lastGainDb) > 0.01f)
            {
                aiEq6[i].setIdentity();
            }
        }
        if (!masterBusMode && linearPhaseChannelMode)
            rebuildCustomChannelFirIfNeeded();
    }

    void setSurgicalExcludedBands24(const std::array<bool, kNumBands24>& excluded) noexcept
    {
        surgicalExcludedBands24 = excluded;
    }

    bool toggleSurgicalExcludedBand24(int bandIdx) noexcept
    {
        if (bandIdx < 0 || bandIdx >= kNumBands24)
            return false;
        const size_t idx = static_cast<size_t>(bandIdx);
        surgicalExcludedBands24[idx] = !surgicalExcludedBands24[idx];
        return surgicalExcludedBands24[idx];
    }

    const std::array<bool, kNumBands24>& getSurgicalExcludedBands24() const noexcept
    {
        return surgicalExcludedBands24;
    }

    // v48.0: Continuous 24-Band (1/3-Octave, Q=4.32) Surgical Dynamic Spectral Unmasking
    void setSurgicalUnmaskFull24(const std::array<float, kNumBands24>& dips24Db) noexcept
    {
        setSurgicalUnmaskFull24(dips24Db, {}, false);
    }

    void setSurgicalUnmaskFull24(const std::array<float, kNumBands24>& dips24Db,
                                 const std::array<float, kNumBands24>& masking24Db,
                                 bool separatedMasking) noexcept
    {
        hasFullBand24Unmask = true;
        for (int b = 0; b < kNumBands24; ++b)
        {
            const size_t idx = static_cast<size_t>(b);
            const float f = kBand24CenterHz[idx];
            const float rawDip = std::isfinite(dips24Db[idx]) ? dips24Db[idx] : 0.0f;
            const float rawMask = std::isfinite(masking24Db[idx]) ? masking24Db[idx] : 0.0f;
            float targetDip = 0.0f;
            if (masterBusMode)
            {
                targetDip = std::clamp(rawDip, -3.8f, 2.8f);
            }
            else
            {
                const float rawSpecEnv = hasSpectralSidechainData24
                    ? specScBands24[idx]
                    : specSidechainEnv[static_cast<size_t>(broadBandFor24(b))];
                const float specDrive = std::clamp(rawSpecEnv * 2.5f * (0.35f + 0.65f * specSidechainStrength), 0.0f, 1.0f);
                const float roleFallback = (f < 180.0f) ? targetKickEnv : std::max(targetLeadEnv, dynUnmaskEnv);
                const float bandActivity = hasSpectralSidechainData ? specDrive : roleFallback;
                const float floorRatio = hasSpectralSidechainData ? 0.15f : ((f < 180.0f) ? 0.40f : 0.35f);
                const float dynWeight = std::clamp(floorRatio + (1.0f - floorRatio) * bandActivity, hasSpectralSidechainData ? 0.15f : 0.35f, 1.0f);
                targetDip = separatedMasking
                    ? combineDynamicMaskingDb(rawDip, rawMask, bandActivity)
                    : std::clamp(rawDip * dynWeight, -5.5f, 0.0f);
                if (surgicalExcludedBands24[idx])
                    targetDip = 0.0f;
            }
            // Asymmetric dynamic unmasking ballistics: fast attack into cuts, frequency-adaptive musical release
            const bool attacking = (targetDip < smoothedBand24Db[idx]);
            const float slewRate = masterBusMode ? 0.14f
                : (attacking ? 0.26f : (f >= 1800.0f ? 0.16f : 0.09f));
            smoothedBand24Db[idx] += blockSlewCoeff(slewRate) * (targetDip - smoothedBand24Db[idx]);
            if (std::abs(smoothedBand24Db[idx]) > 0.06f)
                surgBank24[idx].setPeak(currentSampleRate, f, masterBusMode ? 2.4f : 4.32f, smoothedBand24Db[idx]);
            else if (std::abs(surgBank24[idx].lastGainDb) > 0.01f)
                surgBank24[idx].setIdentity();
        }
    }

    // v42.0 / v45.0 / v46.0: 24-Band Surgical Dynamic Spectral Unmasking + Per-Band Live Masker Tracking
    void setSurgicalUnmask24(const std::array<float, 3>& freqsHz, const std::array<float, 3>& dipsDb) noexcept
    {
        for (size_t i = 0; i < 3; ++i)
        {
            const float f = finiteClamp(freqsHz[i], 30.0f, 16000.0f, 1000.0f);
            const float rawDip = std::isfinite(dipsDb[i]) ? dipsDb[i] : 0.0f;
            float targetDip = 0.0f;
            if (masterBusMode)
            {
                targetDip = std::clamp(rawDip, -3.8f, 2.8f);
            }
            else
            {
                const float rawSpecEnv = hasSpectralSidechainData24
                    ? specScBands24[static_cast<size_t>(specBand24ForFreq(f))]
                    : specSidechainEnv[static_cast<size_t>(specBandForFreq(f))];
                const float specDrive = std::clamp(rawSpecEnv * 2.5f * (0.35f + 0.65f * specSidechainStrength), 0.0f, 1.0f);
                const float roleFallback = (f < 180.0f) ? targetKickEnv : std::max(targetLeadEnv, dynUnmaskEnv);
                const float bandActivity = hasSpectralSidechainData ? specDrive : roleFallback;
                const float floorRatio = hasSpectralSidechainData ? 0.15f : ((f < 180.0f) ? 0.40f : 0.35f);
                const float dynWeight = std::clamp(floorRatio + (1.0f - floorRatio) * bandActivity, hasSpectralSidechainData ? 0.15f : 0.35f, 1.0f);
                targetDip = std::clamp(rawDip * dynWeight, -5.5f, 0.0f);
            }
            smoothedSurgicalFreqHz[i] = (std::abs(smoothedSurgicalDipDb[i]) < 0.08f)
                ? f
                : (smoothedSurgicalFreqHz[i] + blockSlewCoeff(0.25f) * (f - smoothedSurgicalFreqHz[i]));
            smoothedSurgicalDipDb[i] += blockSlewCoeff(0.14f) * (targetDip - smoothedSurgicalDipDb[i]);
            surgicalNotch24[i].setPeak(currentSampleRate, smoothedSurgicalFreqHz[i], masterBusMode ? 2.4f : 4.32f, smoothedSurgicalDipDb[i]);
        }
    }

    void setUnmaskEq(const std::array<float, 4>& bandDipsDb) noexcept
    {
        static constexpr std::array<float, 4> kFreqs = { 120.0f, 360.0f, 1800.0f, 4500.0f };
        static constexpr std::array<float, 4> kQs    = { 0.90f,  0.95f,  1.00f,   0.95f  };

        for (size_t i = 0; i < 4; ++i)
        {
            float specDrive = dynUnmaskEnv;
            if (hasSpectralSidechainData)
            {
                float bandAct = 0.0f;
                if (i == 0)      bandAct = std::max(specSidechainEnv[0], specSidechainEnv[1]);
                else if (i == 1) bandAct = specSidechainEnv[2];
                else if (i == 2) bandAct = std::max(specSidechainEnv[3], specSidechainEnv[4]);
                else             bandAct = std::max(specSidechainEnv[5], specSidechainEnv[6]);
                specDrive = std::clamp(bandAct * 2.4f, 0.0f, 1.0f);
            }
            const float dynScale = (proCleanMix && (i == 1 || i == 2 || hasSpectralSidechainData)) ? (0.35f + 0.65f * specDrive) : 1.0f;
            const float safeDip = finiteClamp(bandDipsDb[i] * dynScale, -6.0f, 3.0f, 0.0f);
            smoothedEqDb[i] += blockSlewCoeff(0.07f) * (safeDip - smoothedEqDb[i]);
            if (std::abs(smoothedEqDb[i]) > 0.06f)
                unmaskEq[i].setPeak(currentSampleRate, kFreqs[i], kQs[i], smoothedEqDb[i]);
        }
    }

    void setResonanceTamer(float freqHz, float dipDb) noexcept
    {
        const float safeFreq = std::isfinite(freqHz) ? freqHz : 2500.0f;
        const float safeDip = std::isfinite(dipDb) ? std::clamp(dipDb, -5.0f, 0.0f) : 0.0f;
        smoothedResDipDb += blockSlewCoeff(0.20f) * (safeDip - smoothedResDipDb);
        if (proCleanMix)
        {
            const float harm2Hz = std::clamp(safeFreq * 2.0f, 400.0f, 15500.0f);
            resonanceNotch.setPeak(currentSampleRate, std::clamp(safeFreq, 200.0f, 6500.0f), 2.4f, smoothedResDipDb * 0.72f);
            resonanceNotch2.setPeak(currentSampleRate, harm2Hz, 3.6f, smoothedResDipDb * 0.42f);
        }
        else
        {
            resonanceNotch.setPeak(currentSampleRate, std::clamp(safeFreq, 200.0f, 6500.0f), 3.2f, smoothedResDipDb);
        }
    }

    void setTransientAndSaturation(float transientDrive, float satDrive, int satStyle) noexcept
    {
        targetTransientDrive = std::isfinite(transientDrive) ? std::clamp(transientDrive, -1.0f, 1.0f) : 0.0f;
        targetSatDrive = std::isfinite(satDrive) ? std::clamp(satDrive, 0.0f, 1.0f) : 0.0f;
        targetSatStyle = std::clamp(satStyle, 0, 2);
    }

    void setWidthAndDepth(float width, float depth, bool immediate = false) noexcept
    {
        const float clampedWidth = std::isfinite(width) ? std::clamp(width, 0.0f, 1.8f) : 1.0f;
        const float clampedDepth = std::isfinite(depth) ? std::clamp(depth, 0.0f, 1.0f) : 0.0f;
        if (immediate)
        {
            widthSmoothed.setCurrentAndTargetValue(clampedWidth);
            depthSmoothed.setCurrentAndTargetValue(clampedDepth);
        }
        else
        {
            widthSmoothed.setTargetValue(clampedWidth);
            depthSmoothed.setTargetValue(clampedDepth);
        }
        airShelf.setHighShelf(currentSampleRate, 5500.0f, -4.5f * clampedDepth);
    }

    void setSidechainTarget(float kickEnv, float kickStrength, float leadEnv, float leadStrength) noexcept
    {
        const float safeKick = std::isfinite(kickEnv) ? kickEnv : 0.0f;
        const float safeLead = std::isfinite(leadEnv) ? leadEnv : 0.0f;
        const float safeKickStr = finiteClamp(kickStrength, 0.0f, 1.0f, 0.0f);
        const float safeLeadStr = finiteClamp(leadStrength, 0.0f, 1.0f, 0.0f);
        lastKickEnvForVerb = std::clamp(safeKick, 0.0f, 1.5f);
        targetKickEnv = std::clamp(safeKick * 2.5f, 0.0f, 1.0f);
        targetLeadEnv = std::clamp(safeLead * 2.2f, 0.0f, 1.0f);
        const float kickTrig = std::clamp(safeKick * 2.8f, 0.0f, 1.0f) * safeKickStr;
        const float leadTrig = std::clamp(safeLead * 2.2f, 0.0f, 1.0f) * safeLeadStr;
        if (proCleanMix)
        {
            const float midMaskTrig = std::clamp(std::max(specSidechainEnv[3], specSidechainEnv[4]) * 2.2f, 0.0f, 1.0f) * specSidechainStrength;
            const float mudMaskTrig = std::clamp(specSidechainEnv[2] * 2.2f, 0.0f, 1.0f) * specSidechainStrength;
            const float subMaskTrig = std::clamp(std::max(specSidechainEnv[0], specSidechainEnv[1]) * 2.2f, 0.0f, 1.0f) * specSidechainStrength;

            // v29.2/v60.0: Keep Kick volume ducking for sub groove; dynamically carve 1.5-4 kHz presence pocket
            // with fast attack (alpha 0.55) & smooth vocal-phrase release (alpha 0.10) on the audio thread!
            sidechainTargetGain = 1.0f - 0.75f * std::clamp(kickTrig, 0.0f, 0.85f);
            const float bpmRelScale = std::clamp(128.0f / std::max(60.0f, static_cast<float>(currentBpm)), 0.5f, 1.8f);
            const float effLeadTrig = std::max(leadTrig, midMaskTrig * 0.78f);
            const float targetPocketDb = std::clamp(-3.6f * effLeadTrig - 1.8f * snarePocketTrig, -4.4f, 0.0f);
            const float pocketSlew = (targetPocketDb < leadPocketDb) ? blockSlewCoeff(0.55f) : blockSlewCoeff(0.10f * bpmRelScale);
            leadPocketDb += pocketSlew * (targetPocketDb - leadPocketDb);
            if (leadPocketDb < -0.05f)
                leadPocketEq.setPeak(currentSampleRate, leadPocketCenterHz, 0.65f, leadPocketDb);
            // v34.0/v60.0/v78.0: Dynamic 150-600 Hz Low-Mid Unmasking with BPM-synced release
            const float effMudTrig = std::max({ kickTrig, leadTrig * 0.85f, mudMaskTrig });
            const float targetMudPocketDb = -2.6f * std::clamp(effMudTrig, 0.0f, 1.0f);
            const float mudSlew = (targetMudPocketDb < dynMudPocketDb) ? blockSlewCoeff(0.50f) : blockSlewCoeff(0.09f * bpmRelScale);
            dynMudPocketDb += mudSlew * (targetMudPocketDb - dynMudPocketDb);
            if (dynMudPocketDb < -0.05f)
                dynMudUnmaskEq.setPeak(currentSampleRate, vocalFundCarveHz, 1.00f, dynMudPocketDb);
            // v35.0/v46.0 Kick/Sub-triggered dynamic 65 Hz Sub Pocket
            const float effSubTrig = std::max(kickTrig, subMaskTrig * 0.80f);
            const float targetSubPocketDb = subOnlySidechainActive ? (-2.6f * std::clamp(effSubTrig, 0.0f, 1.0f)) : 0.0f;
            dynSubPocketDb += blockSlewCoeff(0.30f) * (targetSubPocketDb - dynSubPocketDb);
            if (dynSubPocketDb < -0.05f)
                dynSubPocketEq.setPeak(currentSampleRate, 65.0f, 1.15f, dynSubPocketDb);
            // v29.3/v46.0: Envelope-triggered dynamic unmasking scale
            float maxSpec = std::max(kickEnv, leadEnv);
            for (size_t b = 0; b < 8; ++b)
                maxSpec = std::max(maxSpec, specSidechainEnv[b]);
            const float compAct = std::clamp(maxSpec * 2.5f, 0.0f, 1.0f);
            dynUnmaskEnv += blockSlewCoeff(0.15f) * (compAct - dynUnmaskEnv);
        }
        else
        {
            const float combined = std::clamp(std::max(kickTrig, leadTrig * 0.70f), 0.0f, 0.85f);
            sidechainTargetGain = 1.0f - 0.75f * combined;
            leadPocketDb = 0.0f;
        }
    }

    void setSnarePocketEnv(float snareEnv, float strength) noexcept
    {
        const float safeSnare = std::isfinite(snareEnv) ? snareEnv : 0.0f;
        const float safeStr = finiteClamp(strength, 0.0f, 1.0f, 0.0f);
        snarePocketTrig = std::clamp(safeSnare * 2.4f, 0.0f, 1.0f) * safeStr;
    }

    void setAutoGainDb(float gainDb, bool immediate = false) noexcept
    {
        const float clamped = std::isfinite(gainDb) ? std::clamp(gainDb, -10.5f, 10.5f) : 0.0f;
        const float gain = std::pow(10.0f, clamped / 20.0f);
        if (immediate)
            autoGainSmoothed.setCurrentAndTargetValue(gain);
        else
            autoGainSmoothed.setTargetValue(gain);
    }

    void setMonoCheck(bool enabled) noexcept { monoCheckEnabled = enabled; }
    void setMix(float mix01) noexcept { mixSmoothed.setTargetValue(std::isfinite(mix01) ? std::clamp(mix01, 0.0f, 1.0f) : 1.0f); }

    float getCurrentPan() const noexcept { return lastInstantPan; }
#if defined(AIAUTOPAN_TEST_ACCESS)
    float testPanTarget() const noexcept { return panSmoothed.getTargetValue(); }
    float testPanCurrent() const noexcept { return panSmoothed.getCurrentValue(); }
    float testWidthCurrent() const noexcept { return widthSmoothed.getCurrentValue(); }
    float testDepthCurrent() const noexcept { return depthSmoothed.getCurrentValue(); }
    float testGainTarget() const noexcept { return autoGainSmoothed.getTargetValue(); }
    float testGainCurrent() const noexcept { return autoGainSmoothed.getCurrentValue(); }
    float testCompRatio() const noexcept { return aiCompRatio; }
    float testEqBand(size_t index) const noexcept { return smoothedAiEq6Db[index]; }
    float testMasterInputTrim() const noexcept { return autoMasterInputTrimLin; }
    bool testMasterActive() const noexcept { return autoMasterActive; }
    float testMasterMix() const noexcept { return autoMasterMixSmoothed.getCurrentValue(); }
    float testMasterServo() const noexcept { return autoMasterLufsServoLin; }
#endif
    float getSidechainGrDb() const noexcept { return lastSidechainGrDb; }
    float getMasterLimiterGrDb() const noexcept { return lastMasterLimiterGrDb; }
    float getMasterLrDriftDb() const noexcept
    {
        return 20.0f * std::log10((masterBalEnvL + 1e-5f) / (masterBalEnvR + 1e-5f));
    }
    float getMasterMbGrDb(int band) const noexcept
    {
        return lastMbGrDb[static_cast<size_t>(std::clamp(band, 0, 2))];
    }
    void resetMasterMeters() noexcept
    {
        lastMasterLimiterGrDb = 0.0f;
        lastMbGrDb = { 0.0f, 0.0f, 0.0f };
    }

    void process(juce::AudioBuffer<float>& buffer) noexcept
    {
        const int numChannels = buffer.getNumChannels();
        const int numSamples = buffer.getNumSamples();
        if (numChannels < 2 || numSamples <= 0)
            return;

        for (int ch = 0; ch < 2; ++ch)
        {
            float* ptr = buffer.getWritePointer(ch);
            for (int i = 0; i < numSamples; ++i)
            {
                if (!std::isfinite(ptr[i]))
                    ptr[i] = 0.0f;
            }
        }

        const int maxChunk = std::max(512, maxPreparedBlockSamples);
        if (numSamples <= maxChunk)
        {
            processChunk(buffer);
            return;
        }

        for (int offset = 0; offset < numSamples; offset += maxChunk)
        {
            const int chunk = std::min(maxChunk, numSamples - offset);
            float* subPtrs[2] = { buffer.getWritePointer(0) + offset, buffer.getWritePointer(1) + offset };
            juce::AudioBuffer<float> subBuf(subPtrs, 2, chunk);
            processChunk(subBuf);
        }
    }

private:
    void processChunk(juce::AudioBuffer<float>& buffer) noexcept
    {
        const int numChannels = buffer.getNumChannels();
        const int numSamples = buffer.getNumSamples();
        if (numChannels < 2 || numSamples <= 0)
            return;
        setBlockNumSamples(numSamples);

        float* left = buffer.getWritePointer(0);
        float* right = buffer.getWritePointer(1);

        // v44.0: Smart Zero-Cost Idle Sleep (zero CPU on silent tracks after 0.65s tail decay; instant 0-sample wake!)
        if (!masterBusMode)
        {
            float blkPeak = 0.0f;
            for (int i = 0; i < numSamples; ++i)
                blkPeak = std::max(blkPeak, std::max(std::abs(left[i]), std::abs(right[i])));
            if (blkPeak < 1.0e-5f)
            {
                idleSilentSamples += numSamples;
                const bool hasWetTail = (targetHallVerbMix > 0.01f) || (targetDelayMix > 0.01f) || (depthSmoothed.getCurrentValue() > 0.05f);
                const float idleHoldSec = hasWetTail ? 1.80f : 0.65f;
                const int sleepThresh = std::max(4096, static_cast<int>(currentSampleRate * idleHoldSec));
                if (idleSilentSamples > sleepThresh)
                {
                    if (!idleSleeping)
                    {
                        reset();
                        idleSilentSamples = sleepThresh + 1;
                        idleSleeping = true;
                    }
                    buffer.clear();
                    return;
                }
            }
            else
            {
                idleSilentSamples = 0;
                idleSleeping = false;
            }
        }
        else
        {
            idleSleeping = false;
        }

        const bool applyDepthVerb = (!masterBusMode)
                                      && (depthSmoothed.getCurrentValue() > 0.01f || depthSmoothed.getTargetValue() > 0.01f);
        const bool applyHallVerb = (!masterBusMode) && (targetHallVerbMix > 0.005f || applyDepthVerb)
                                   && (hallReverbScratch.getNumSamples() >= numSamples);
        if (applyHallVerb)
        {
            hallReverbScratch.copyFrom(0, 0, left, numSamples);
            hallReverbScratch.copyFrom(1, 0, right, numSamples);
            hallReverb.processStereo(hallReverbScratch.getWritePointer(0), hallReverbScratch.getWritePointer(1), numSamples);
            // v47.0 / v54.0: Single unified Hadamard FDN with 260 Hz..6.5 kHz shaping & Mid scoop
            float* hL = hallReverbScratch.getWritePointer(0);
            float* hR = hallReverbScratch.getWritePointer(1);
            for (int s = 0; s < numSamples; ++s)
            {
                wetHallHpf.processStereo(hL[s], hR[s]);
                wetHallLpf.processStereo(hL[s], hR[s]);
                const float m = 0.5f * (hL[s] + hR[s]) * 0.67f;
                const float sd = 0.5f * (hL[s] - hR[s]);
                hL[s] = m + sd;
                hR[s] = m - sd;
            }
        }
        const float* hallL = applyHallVerb ? hallReverbScratch.getReadPointer(0) : nullptr;
        const float* hallR = applyHallVerb ? hallReverbScratch.getReadPointer(1) : nullptr;
        const float* revL = applyDepthVerb ? hallL : nullptr;
        const float* revR = applyDepthVerb ? hallR : nullptr;
        const bool applyReverb = applyDepthVerb;
        double postWidthSumLR = 0.0;
        double postWidthSumSq = 0.0;

        constexpr float kHalfPi = 1.5707963267948966f;
        constexpr float kSqrt2 = 1.4142135623730951f;

        const double cyclesPerSec = (currentBpm / 60.0) / static_cast<double>(currentBeatsPerCycle);
        const double phaseInc = kTwoPi * cyclesPerSec / currentSampleRate;

        const float sr = static_cast<float>(currentSampleRate);
        const float scAttSec = (stemGenre == GenreProfile::TechnoHouse ||
                                stemGenre == GenreProfile::DnBDubstepTrap ||
                                stemGenre == GenreProfile::HipHop808Drill)
            ? 0.0020f
            : ((stemGenre == GenreProfile::RockIndieLive || stemGenre == GenreProfile::CinematicOrchestral) ? 0.0075f : 0.0050f);
        const float scAttackCoeff  = 1.0f - std::exp(-1.0f / (scAttSec * sr));
        const float scRelSec       = (customScReleaseMs > 5.0f)
            ? (customScReleaseMs * 0.001f)
            : std::clamp((15.0f / std::max(60.0f, static_cast<float>(currentBpm))) * scCrestScale, 0.045f, 0.200f);
        const float scReleaseCoeff = 1.0f - std::exp(-1.0f / (scRelSec * sr));
        const float fastAtt = 1.0f - std::exp(-1.0f / (0.002f * sr));
        const float fastRel = 1.0f - std::exp(-1.0f / (0.025f * sr));
        const float slowAtt = 1.0f - std::exp(-1.0f / (0.035f * sr));
        const float slowRel = 1.0f - std::exp(-1.0f / (0.140f * sr));
        const float glueAtt = 1.0f - std::exp(-1.0f / ((proCleanMix ? 0.030f : 0.025f) * sr));
        const float glueRel = 1.0f - std::exp(-1.0f / (0.120f * sr));
        // v72.0: Band-specific mastering multiband ballistics (Sub slow, Mid medium, High fast)
        const float mbLowAtt = 1.0f - std::exp(-1.0f / (0.035f * sr));
        const float mbLowRel = 1.0f - std::exp(-1.0f / (0.180f * sr));
        const float mbMidAtt = 1.0f - std::exp(-1.0f / (0.020f * sr));
        const float mbMidRel = 1.0f - std::exp(-1.0f / (0.110f * sr));
        const float mbHiAtt  = 1.0f - std::exp(-1.0f / (0.008f * sr));
        const float mbHiRel  = 1.0f - std::exp(-1.0f / (0.065f * sr));
        const float rmsTrack = 1.0f - std::exp(-1.0f / (0.250f * sr));

        const float deHarshAtt = 1.0f - std::exp(-1.0f / (0.002f * sr));
        const float deHarshRel = 1.0f - std::exp(-1.0f / (0.045f * sr));

        // v29.1 Master Bus Cumulative Anti-Buildup Cleaner (once per block)
        if (masterBusMode && proCleanMix && masterCleanBroadEnv > 0.02f)
        {
            const float lowR = masterCleanLowEnv / (masterCleanBroadEnv + 1e-5f);
            const float hiR  = masterCleanHiEnv  / (masterCleanBroadEnv + 1e-5f);
            const float tgtMud   = (lowR > 0.56f) ? -std::clamp((lowR - 0.56f) * 7.5f, 0.0f, 2.5f) : 0.0f;
            const float tgtGlare = (hiR  > 0.44f) ? -std::clamp((hiR  - 0.44f) * 8.0f, 0.0f, 2.5f) : 0.0f;
            const float mcAlpha = blockSlewCoeff(0.15f);
            masterCleanMudDb   += mcAlpha * (tgtMud - masterCleanMudDb);
            masterCleanGlareDb += mcAlpha * (tgtGlare - masterCleanGlareDb);
            if (masterCleanMudDb < -0.05f)
                masterCleanMudEq.setPeak(currentSampleRate, 240.0f, 0.90f, masterCleanMudDb);
            if (masterCleanGlareDb < -0.05f)
                masterCleanGlareEq.setPeak(currentSampleRate, 4200.0f, 1.00f, masterCleanGlareDb);

            // v46.0: Preserve intentional stereo asymmetry on Master Bus (no automatic blind L/R re-balancing in Pro Clean Mix)
            masterBalGainL = 1.0f;
            masterBalGainR = 1.0f;
        }

        // 1/8 Dotted BPM ping-pong delay (0.75 beats L, 0.50 beats R for lush electronic groove)
        const int dlySamplesL = std::clamp(static_cast<int>((60.0 / currentBpm) * 0.75 * currentSampleRate), 64, pingPongBufLen - 4);
        const int dlySamplesR = std::clamp(static_cast<int>((60.0 / currentBpm) * 0.50 * currentSampleRate), 64, pingPongBufLen - 4);
        float* phBufL = phaseDelayBuf.getWritePointer(0);
        float* phBufR = phaseDelayBuf.getWritePointer(1);
        float* ppBufL = pingPongBuf.getWritePointer(0);
        float* ppBufR = pingPongBuf.getWritePointer(1);
        const int chLaSamples = (!masterBusMode && !levelPanOnly && lookaheadDynamicsEnabled
                                 && dynLaBuf.getNumChannels() >= 4 && dynLaBuf.getNumSamples() > 8)
            ? std::clamp(static_cast<int>(currentSampleRate * 0.003), 8, dynLaBuf.getNumSamples() - 2)
            : 0;
        const float imgFastAtt = 1.0f - std::exp(-1.0f / (0.002f * sr));
        const float imgFastRel = 1.0f - std::exp(-1.0f / (0.015f * sr));
        const float imgSlowRel = 1.0f - std::exp(-1.0f / (0.065f * sr));
        float* dynLaW0 = (dynLaBuf.getNumChannels() >= 4) ? dynLaBuf.getWritePointer(0) : nullptr;
        float* dynLaW1 = (dynLaBuf.getNumChannels() >= 4) ? dynLaBuf.getWritePointer(1) : nullptr;
        float* dynLaD0 = (dynLaBuf.getNumChannels() >= 4) ? dynLaBuf.getWritePointer(2) : nullptr;
        float* dynLaD1 = (dynLaBuf.getNumChannels() >= 4) ? dynLaBuf.getWritePointer(3) : nullptr;

        if (inputDeClipEnabled && !masterBusMode && !levelPanOnly && !aiBypassed
            && bypassMixSmoothed.getTargetValue() < 0.5f && mixSmoothed.getTargetValue() > 0.99f)
        {
            reconstructClippedPeaks(left, numSamples);
            if (right != left)
                reconstructClippedPeaks(right, numSamples);
        }

        for (int i = 0; i < numSamples; ++i)
        {
            const float dryL = left[i];
            const float dryR = right[i];

            float l = dryL;
            float r = dryR;

            if (levelPanOnly && !masterBusMode)
            {
                // Advance unused smoothers cleanly so toggling off is click-free
                (void) inputTrimSmoothed.getNextValue();
                (void) spotlightSmoothed.getNextValue();
                (void) widthSmoothed.getNextValue();
                (void) depthSmoothed.getNextValue();

                const float basePan = panSmoothed.getNextValue();
                const float motionDepth = motionDepthSmoothed.getNextValue();
                const float autoGain = autoGainSmoothed.getNextValue();
                const float mixVal = mixSmoothed.getNextValue();
                const float bypVal = bypassMixSmoothed.getNextValue();

                const float lfoMod = (motionDepth > 0.0005f)
                    ? static_cast<float>(std::sin(lfoPhaseRad + userPhaseOffsetRad)) * motionDepth
                    : 0.0f;
                lfoPhaseRad += phaseInc;
                if (lfoPhaseRad >= kTwoPi) lfoPhaseRad -= kTwoPi;

                const float pan = std::clamp(basePan + lfoMod, -1.0f, 1.0f);
                lastInstantPan = pan;
                const float angle = (pan + 1.0f) * 0.5f * kHalfPi;
                const float gainL = std::cos(angle) * kSqrt2 * autoGain;
                const float gainR = std::sin(angle) * kSqrt2 * autoGain;

                float wetL = l * gainL;
                float wetR = r * gainR;
                if (monoCheckEnabled)
                {
                    const float cm = 0.5f * (wetL + wetR);
                    wetL = cm; wetR = cm;
                }
                const float dryPow = 0.5f * (dryL * dryL + dryR * dryR);
                const float wetPow = 0.5f * (wetL * wetL + wetR * wetR);
                dryRmsEnv += rmsTrack * (dryPow - dryRmsEnv);
                wetRmsEnv += rmsTrack * (wetPow - wetRmsEnv);

                const float procL = dryL + mixVal * (wetL - dryL);
                const float procR = dryR + mixVal * (wetR - dryR);
                float lpOutL = procL;
                float lpOutR = procR;
                if (bypVal > 0.001f)
                {
                    const float matchGain = std::clamp(std::sqrt((wetRmsEnv + 1e-7f) / (dryRmsEnv + 1e-7f)), 0.45f, 2.2f);
                    lpOutL = procL + bypVal * (dryL * matchGain - procL);
                    lpOutR = procR + bypVal * (dryR * matchGain - procR);
                }
                left[i]  = lpOutL;
                right[i] = lpOutR;
                continue;
            }

            // -1.4. v14.0/v31.5 AI Input Sweet-Spot Auto-Trim & ADAA Soft De-Clipper
            const float inTrim = inputTrimSmoothed.getNextValue();
            if (inputDeClipEnabled)
            {
                auto softDeClip = [](float x, float& prev) noexcept -> float {
                    const float ax = std::abs(x);
                    const float excess = (ax > 0.92f) ? ((ax - 0.92f) / 0.075f) : 0.0f;
                    const float t = adaaTanh(excess, prev);
                    if (ax <= 0.92f)
                        return x;
                    const float rounded = 0.92f + 0.075f * t;
                    return (x >= 0.0f) ? rounded : -rounded;
                };
                l = softDeClip(l, deClipAdaaPrevL);
                r = softDeClip(r, deClipAdaaPrevR);
            }
            l *= inTrim;
            r *= inTrim;

            // -1.35. v29.4 Per-Channel DC-Offset Blocker (keeps asymmetric synth/sub waveforms clean)
            if (proCleanMix && !masterBusMode)
            {
                const float dcOutL = l - dcPrevInL + dcBlockCoeff * dcPrevOutL;
                dcPrevInL = l; dcPrevOutL = dcOutL; l = dcOutL;
                const float dcOutR = r - dcPrevInR + dcBlockCoeff * dcPrevOutR;
                dcPrevInR = r; dcPrevOutR = dcOutR; r = dcOutR;
            }

            // -1.3. v51.0 Transparent Threshold Floor Gate (blind 50/60Hz notches & tail chopper removed)
            if (studioCleanerAmt > 0.03f)
            {
                const float det = std::max(std::abs(l), std::abs(r));
                noiseGateEnv += ((det > noiseGateEnv) ? fastAtt : slowRel) * (det - noiseGateEnv);

                float targetCleanGain = 1.0f;
                constexpr float kNoiseThresh = 0.0032f; // ~ -50 dBFS floor gate only
                if (noiseGateEnv < kNoiseThresh)
                {
                    const float ratio = noiseGateEnv / kNoiseThresh;
                    targetCleanGain = 1.0f - studioCleanerAmt * 0.72f * (1.0f - ratio * ratio);
                }
                cleanGainSmoothed += ((targetCleanGain < cleanGainSmoothed) ? cleanSmoothAtt : cleanSmoothRel) * (targetCleanGain - cleanGainSmoothed);
                l *= cleanGainSmoothed;
                r *= cleanGainSmoothed;
            }

            // -1.2. v14.0/v30.4 AI Vocal De-Plosive (<130Hz P/B pop killer) & High-Band Breath Tamer
            if (vocalDePlosiveActive)
            {
                // Split <130Hz low band (sample-rate normalized) for plosive detection
                plosiveLpL += plosiveLpCoeff * (l - plosiveLpL);
                plosiveLpR += plosiveLpCoeff * (r - plosiveLpR);
                const float midL = l - plosiveLpL;
                const float midR = r - plosiveLpR;

                const float lowDet = std::max(std::abs(plosiveLpL), std::abs(plosiveLpR));
                const float midDet = std::max(std::abs(midL), std::abs(midR));
                plosiveLowEnv += ((lowDet > plosiveLowEnv) ? fastAtt : fastRel) * (lowDet - plosiveLowEnv);
                plosiveMidEnv += ((midDet > plosiveMidEnv) ? fastAtt : slowRel) * (midDet - plosiveMidEnv);

                float targetPopDuck = 1.0f;
                if (plosiveLowEnv > plosiveMidEnv * 1.25f && plosiveLowEnv > 0.025f)
                {
                    const float popRatio = std::clamp((plosiveLowEnv / (plosiveMidEnv + 1e-5f) - 1.25f) * 1.2f, 0.0f, 1.0f);
                    targetPopDuck = 1.0f - 0.68f * popRatio;
                }
                popDuckSmoothed += ((targetPopDuck < popDuckSmoothed) ? cleanSmoothAtt : cleanSmoothRel) * (targetPopDuck - popDuckSmoothed);
                if (popDuckSmoothed < 0.998f)
                {
                    l = midL + plosiveLpL * popDuckSmoothed;
                    r = midR + plosiveLpR * popDuckSmoothed;
                }
            }

            // -1.1. v15.0 Spotlight Rider Gain (Drop Impact automation removed)
            const float spotMul = spotlightSmoothed.getNextValue();
            l *= spotMul;
            r *= spotMul;

            // -1.05. v15.0/v30.4 AI Dynamic Proximity De-Boomer (sample-rate normalized 100-250Hz + smooth gain)
            if (proximityDeBoomAmt > 0.03f)
            {
                boomLp250L += boomLp250Coeff * (l - boomLp250L);
                boomLp250R += boomLp250Coeff * (r - boomLp250R);
                boomLp100L += boomLp100Coeff * (l - boomLp100L);
                boomLp100R += boomLp100Coeff * (r - boomLp100R);
                const float bandL = boomLp250L - boomLp100L;
                const float bandR = boomLp250R - boomLp100R;

                const float bDet = std::max(std::abs(bandL), std::abs(bandR));
                const float mDet = std::max(std::abs(l - bandL), std::abs(r - bandR));
                boomEnv += ((bDet > boomEnv) ? fastAtt : fastRel) * (bDet - boomEnv);
                boomMidEnv += ((mDet > boomMidEnv) ? fastAtt : slowRel) * (mDet - boomMidEnv);

                float targetBoomDuck = 1.0f;
                if (boomEnv > boomMidEnv * 0.50f && boomEnv > 0.02f)
                {
                    const float boomExcess = std::clamp((boomEnv / (boomMidEnv + 1e-5f) - 0.50f) * 3.5f, 0.0f, 1.0f);
                    targetBoomDuck = 1.0f - 0.48f * proximityDeBoomAmt * boomExcess;
                }
                boomDuckSmoothed += ((targetBoomDuck < boomDuckSmoothed) ? cleanSmoothAtt : cleanSmoothRel) * (targetBoomDuck - boomDuckSmoothed);
                if (boomDuckSmoothed < 0.998f)
                {
                    l = (l - bandL) + bandL * boomDuckSmoothed;
                    r = (r - bandR) + bandR * boomDuckSmoothed;
                }
            }

            // -1.02. v51.0: Key-tuned sine/noise Drum Layerer removed for phase-pure mixing.

            // -1. v6.0 / v29.1 / v29.6 AI Dynamic High-Pass Filter (24 dB/oct Linkwitz-Riley cascade; 28Hz subsonic cut on Master)
            if (autoHpfCutoffHz >= 20.0f || (masterBusMode && proCleanMix))
            {
                autoHpf.processStereo(l, r);
                if (proCleanMix && (masterBusMode || autoHpfCutoffHz >= 45.0f))
                    autoHpf2.processStereo(l, r);
            }

            // -0.9. v29.2/v31.1 Side-Channel Mud Cleanup (100 Hz on Master to preserve 100-200 Hz warmth, 200 Hz on tracks)
            if (proCleanMix && (masterBusMode || autoHpfCutoffHz >= 60.0f))
            {
                const float m = 0.5f * (l + r);
                float s = 0.5f * (l - r);
                float sCopy = s;
                if (masterBusMode)
                    masterSideHpf.processStereo(s, sCopy);
                else
                    sideHpf.processStereo(s, sCopy);
                l = m + s;
                r = m - s;
            }

            // -0.85. v29.2/v34.0 Dynamic 1-4 kHz Vocal/Lead Pocket + 250-500 Hz Low-Mid Unmasking
            if (proCleanMix && !masterBusMode && leadPocketDb < -0.05f)
                leadPocketEq.processStereo(l, r);
            if (proCleanMix && !masterBusMode && dynMudPocketDb < -0.05f)
                dynMudUnmaskEq.processStereo(l, r);
            if (proCleanMix && !masterBusMode && dynSubPocketDb < -0.05f)
                dynSubPocketEq.processStereo(l, r);

            // -0.6. v51.0: Standalone-only 4-Stem AI Re-Mixer (disabled in multi-track linked mixing for phase purity)
            if (stemRemixEnabled && !masterBusMode && !inLinkedMultiTrackMix)
                stemEngine.processSample(l, r, stemGenre, stemRescueStrength, stemUserTrimDb, stemPhaseGuard, stemSoloIdx);

            // 0. AI Kick & Sub Low-End Phase Alignment (v31.1: smoothed fractional micro-delay)
            phaseDelaySmoothed += phaseDelaySmoothCoeff * (phaseDelaySamples - phaseDelaySmoothed);
            if (!masterBusMode && (phaseInvert || phaseDelaySmoothed > 0.25f))
            {
                phBufL[phaseDelayWritePos] = l;
                phBufR[phaseDelayWritePos] = r;
                if (phaseDelaySmoothed > 0.25f)
                {
                    float readPos = static_cast<float>(phaseDelayWritePos) - phaseDelaySmoothed;
                    if (readPos < 0.0f) readPos += static_cast<float>(phaseDelayBufLen);
                    const int i0 = static_cast<int>(readPos) % phaseDelayBufLen;
                    const int i1 = (i0 + 1) % phaseDelayBufLen;
                    const float frac = readPos - std::floor(readPos);
                    l = phBufL[i0] + frac * (phBufL[i1] - phBufL[i0]);
                    r = phBufR[i0] + frac * (phBufR[i1] - phBufR[i0]);
                }
                if (phaseInvert)
                {
                    l = -l;
                    r = -r;
                }
                phaseDelayWritePos = (phaseDelayWritePos + 1) % phaseDelayBufLen;
            }

            // 0b. AI Surgical Expander / Tail Tightener (v57.0: unified with studioCleaner to prevent double-gating)
            if (!masterBusMode && targetTighten > 0.02f && studioCleanerAmt < 0.08f)
            {
                const float det = std::max(std::abs(l), std::abs(r));
                tightenEnv += ((det > tightenEnv) ? fastAtt : slowRel) * (det - tightenEnv);
                constexpr float kGateThresh = 0.018f; // ~ -35 dBFS
                float targetExpGain = 1.0f;
                if (tightenEnv >= kGateThresh)
                {
                    tightenHoldSamples = tightenHoldMax;
                }
                else if (tightenHoldSamples > 0)
                {
                    --tightenHoldSamples;
                }
                else
                {
                    const float ratio = tightenEnv / kGateThresh;
                    targetExpGain = 1.0f - targetTighten * 0.65f * (1.0f - ratio * ratio);
                }
                tightenGainSmoothed += ((targetExpGain < tightenGainSmoothed) ? cleanSmoothRel : cleanSmoothAtt) * (targetExpGain - tightenGainSmoothed);
                l *= tightenGainSmoothed;
                r *= tightenGainSmoothed;
            }

            // v43.0: Transient-Protected Surgical Unmasking (protects first ~8 ms of sharp drum/pluck attacks, engages by ~22 ms on sustain!)
            {
                const float inAbs = 0.5f * (std::abs(l) + std::abs(r));
                const float trSlowAtt = 1.0f - std::exp(-1.0f / (0.010f * sr));
                const float trRecov   = 1.0f - std::exp(-1.0f / (0.007f * sr));
                surgFastEnv += ((inAbs > surgFastEnv) ? fastAtt : fastRel) * (inAbs - surgFastEnv);
                surgSlowEnv += ((inAbs > surgSlowEnv) ? trSlowAtt : slowRel) * (inAbs - surgSlowEnv);
                if (surgFastEnv > surgSlowEnv * 1.85f && surgFastEnv > 0.015f)
                {
                    surgHoldSamples = std::max(1, static_cast<int>(0.005f * sr));
                    surgTransProtect = 0.0f;
                }
                else if (surgHoldSamples > 0)
                {
                    --surgHoldSamples;
                }
                else
                {
                    surgTransProtect += trRecov * (1.0f - surgTransProtect);
                }

                // v44.0 / v64.0: Sub-Band Weighted Cross-Track Live Mic De-Bleed Gate (<160 Hz priority prevents chatter)
                if (!masterBusMode && crossTrackDeBleedAmt > 0.02f)
                {
                    float targetBleedG = 1.0f;
                    if (surgFastEnv < 0.026f && targetKickEnv > 0.18f)
                        targetBleedG = 1.0f - 0.72f * crossTrackDeBleedAmt * std::clamp(targetKickEnv, 0.0f, 1.0f);
                    const float bleedCoeff = (targetBleedG > deBleedGainSmoothed) ? fastAtt : cleanSmoothAtt;
                    deBleedGainSmoothed += bleedCoeff * (targetBleedG - deBleedGainSmoothed);
                    deBleedLowLpL += scLowLpCoeff * (l - deBleedLowLpL);
                    deBleedLowLpR += scLowLpCoeff * (r - deBleedLowLpR);
                    const float hiBleedL = l - deBleedLowLpL;
                    const float hiBleedR = r - deBleedLowLpR;
                    const float hiBleedGain = 0.20f + 0.80f * deBleedGainSmoothed;
                    l = deBleedLowLpL * deBleedGainSmoothed + hiBleedL * hiBleedGain;
                    r = deBleedLowLpR * deBleedGainSmoothed + hiBleedR * hiBleedGain;
                }
            }

            // v34.0 Track pre-FX RMS for strict Pro Clean loudness-neutral FX matching (measured post-gate/de-bleed!)
            if (proCleanMix && !masterBusMode)
                fxPreRmsEnv += fxRmsCoeff * (0.5f * (l * l + r * r) - fxPreRmsEnv);

            // 1. AI Unmasking EQ + v42.0/v43.0/v50.0 Transient-Protected 24-Band Surgical Dynamic Spectral Unmasking
            const float eqTransMix = masterBusMode ? 1.0f : (0.55f + 0.45f * surgTransProtect);
            if (midOnlyUnmask)
            {
                float mid = 0.5f * (l + r);
                const float side = 0.5f * (l - r);
                float midCopy = mid;
                const float midPreEq = mid;
                for (size_t b = 0; b < 4; ++b)
                {
                    if (std::abs(smoothedEqDb[b]) > 0.08f)
                        unmaskEq[b].processStereo(mid, midCopy);
                }
                mid = midPreEq + eqTransMix * (mid - midPreEq);
                const float midPreSurg = mid;
                if (hasFullBand24Unmask)
                {
                    for (size_t b = 0; b < static_cast<size_t>(kNumBands24); ++b)
                    {
                        if (smoothedBand24Db[b] < -0.08f
                            || (!masterBusMode && smoothedBand24Db[b] > 0.08f))
                            surgBank24[b].processStereo(mid, midCopy);
                    }
                }
                else
                {
                    for (size_t sIdx = 0; sIdx < 3; ++sIdx)
                    {
                        if (smoothedSurgicalDipDb[sIdx] < -0.08f)
                            surgicalNotch24[sIdx].processStereo(mid, midCopy);
                    }
                }
                mid = midPreSurg + surgTransProtect * (mid - midPreSurg);
                l = mid + side;
                r = mid - side;
            }
            else
            {
                if (masterBusMode)
                {
                    for (size_t b = 0; b < 4; ++b)
                    {
                        if (std::abs(smoothedEqDb[b]) > 0.08f)
                            unmaskEq[b].processStereo(l, r);
                    }
                }
                const float lPreSurg = l;
                const float rPreSurg = r;
                if (hasFullBand24Unmask)
                {
                    for (size_t b = 0; b < static_cast<size_t>(kNumBands24); ++b)
                    {
                        if (std::abs(smoothedBand24Db[b]) > 0.08f)
                            surgBank24[b].processStereo(l, r);
                    }
                }
                else
                {
                    for (size_t sIdx = 0; sIdx < 3; ++sIdx)
                    {
                        if ((masterBusMode && std::abs(smoothedSurgicalDipDb[sIdx]) > 0.08f) ||
                            (!masterBusMode && smoothedSurgicalDipDb[sIdx] < -0.08f))
                            surgicalNotch24[sIdx].processStereo(l, r);
                    }
                }
                if (!masterBusMode)
                {
                    l = lPreSurg + surgTransProtect * (l - lPreSurg);
                    r = rPreSurg + surgTransProtect * (r - rPreSurg);
                }
            }
            if (!masterBusMode)
            {
                for (size_t k = 0; k < kMaxPairwiseScRules; ++k)
                    if (smoothedPairwiseScDbBank[k] < -0.08f)
                        pairwiseScEqBank[k].processStereo(l, r);
            }

            // 1b. v12.0/v46.0/v51.0 Channel 6-Band Pocket EQ (hybrid precision: IIR for <200Hz zero pre-ringing + 65-Tap Custom Linear-Phase FIR >=400Hz)
            const bool useLinChEq = (!masterBusMode && linearPhaseChannelMode);
            if (useLinChEq)
            {
                for (size_t k = 0; k < 2; ++k)
                {
                    if (std::abs(consolidatedEq6Db[k]) > 0.08f)
                        aiEq6[k].processStereo(l, r);
                }
                runCustomLinearPhaseChannelFir(l, r);
            }
            else
            {
                for (size_t k = 0; k < 6; ++k)
                {
                    if (std::abs(consolidatedEq6Db[k]) > 0.08f)
                        aiEq6[k].processStereo(l, r);
                }
            }

            // 2. AI Dynamic Resonance Tamer / De-Harsh Notch (Dual-Band & Transient-Preserving in Pro Clean Mix)
            if (smoothedResDipDb < -0.08f)
            {
                const float dhDet = std::max(std::abs(l), std::abs(r));
                deHarshFastEnv += ((dhDet > deHarshFastEnv) ? deHarshAtt : deHarshRel) * (dhDet - deHarshFastEnv);
                deHarshSlowEnv += ((dhDet > deHarshSlowEnv) ? deHarshRel : slowRel) * (dhDet - deHarshSlowEnv);
                const float dhRatio = deHarshFastEnv / (deHarshSlowEnv + 1e-5f);
                const float dhSustainBlend = proCleanMix
                    ? (1.0f - std::clamp((dhRatio - 1.35f) * 0.85f, 0.0f, 0.70f))
                    : 1.0f;

                float nl = l, nr = r;
                resonanceNotch.processStereo(nl, nr);
                if (proCleanMix)
                    resonanceNotch2.processStereo(nl, nr);
                l += dhSustainBlend * (nl - l);
                r += dhSustainBlend * (nr - r);
            }

            // 2-clash. v22.1/v51.0 Surgical 3-Harmonic Clash Notch (real-time granular pitch shifter removed)
            if (smoothedClashNotchDb < -0.08f && noteClashNotchHz >= 35.0f)
            {
                const float nyqCap = static_cast<float>(currentSampleRate) * 0.44f;
                for (int h = 0; h < 3; ++h)
                {
                    if (noteClashNotchHz * static_cast<float>(h + 1) < nyqCap)
                        noteClashNotch[static_cast<size_t>(h)].processStereo(l, r);
                }
            }

            // 2-hum/room. v72.0 AI Mains Hum (50/60 Hz) & Boxy Room-Mode Cleanup
            if (smoothedHumDipDb < -0.10f && humTargetHz > 0.0f)
            {
                humNotch[0].processStereo(l, r);
                humNotch[1].processStereo(l, r);
            }
            if (smoothedRoomModeDipDb < -0.08f && roomModeTargetHz > 0.0f)
                roomModeNotch.processStereo(l, r);

            // 2c. v12.0 / v29.6 / v31.2 Intelligent AI Adaptive Channel Compressor (70% Linked / 30% Dual-Mono + 120 Hz SC HPF)
            if (proCleanMix && bassMonoEnabled && !masterBusMode)
            {
                // v29.7/v31.2 Pre-Saturation/Pre-Comp <90 Hz Mono Anchor (sample-rate normalized)
                preMonoLpL += preMonoLpCoeff * (l - preMonoLpL);
                preMonoLpR += preMonoLpCoeff * (r - preMonoLpR);
                const float lowM = 0.5f * (preMonoLpL + preMonoLpR);
                l = lowM + (l - preMonoLpL);
                r = lowM + (r - preMonoLpR);
            }
            if (aiCompMix > 0.02f)
            {
                aiCompScHpL += aiCompScHpCoeff * (l - aiCompScHpL);
                aiCompScHpR += aiCompScHpCoeff * (r - aiCompScHpR);
                const bool useCompScHpf = proCleanMix && !masterBusMode && (autoHpfCutoffHz >= 55.0f);
                const float detSigL = useCompScHpf ? (l - aiCompScHpL) : l;
                const float detSigR = useCompScHpf ? (r - aiCompScHpR) : r;
                const float absL = std::abs(detSigL) + 1e-6f;
                const float absR = std::abs(detSigR) + 1e-6f;
                const float detDb = 20.0f * std::log10(std::max(absL, absR));
                const float c = (detDb > aiCompEnvDb) ? aiCompAttackCoeff : aiCompReleaseCoeff;
                aiCompEnvDb += c * (detDb - aiCompEnvDb);
                const float cFast = (detDb > aiCompFastEnvDb) ? aiCompAttackCoeff : aiCompFastRelCoeff;
                aiCompFastEnvDb += cFast * (detDb - aiCompFastEnvDb);
                if (proCleanMix && !masterBusMode)
                {
                    const float dLDb = 20.0f * std::log10(absL);
                    const float dRDb = 20.0f * std::log10(absR);
                    aiCompEnvLDb += ((dLDb > aiCompEnvLDb) ? aiCompAttackCoeff : aiCompReleaseCoeff) * (dLDb - aiCompEnvLDb);
                    aiCompEnvRDb += ((dRDb > aiCompEnvRDb) ? aiCompAttackCoeff : aiCompReleaseCoeff) * (dRDb - aiCompEnvRDb);
                }
            }

            if (chLaSamples > 0 && dynLaW0 != nullptr && dynLaW1 != nullptr)
            {
                dynLaW0[dynWetLaPos] = l;
                dynLaW1[dynWetLaPos] = r;
                const int rd = (dynWetLaPos - chLaSamples + dynLaBufLen) % dynLaBufLen;
                l = dynLaW0[rd];
                r = dynLaW1[rd];
                dynWetLaPos = (dynWetLaPos + 1) % dynLaBufLen;
            }

            if (aiCompMix > 0.02f)
            {
                // v29.9 Program-dependent dual-release (35ms fast recovery on spikes, smooth hold on sustain)
                const float linkedEnvDb = proCleanMix ? (0.55f * aiCompEnvDb + 0.45f * aiCompFastEnvDb) : aiCompEnvDb;

                auto calcGrDb = [&](float envDb) noexcept -> float {
                    constexpr float kKneeDb = 6.0f;
                    const float overDb = envDb - aiCompThreshDb;
                    float g = 0.0f;
                    if (overDb > 0.5f * kKneeDb)
                        g = -overDb * (1.0f - 1.0f / aiCompRatio);
                    else if (overDb > -0.5f * kKneeDb)
                    {
                        const float x = overDb + 0.5f * kKneeDb;
                        g = -(1.0f - 1.0f / aiCompRatio) * (x * x) / (2.0f * kKneeDb);
                    }
                    return std::clamp(g, -14.0f, 0.0f);
                };

                if (proCleanMix && !masterBusMode)
                {
                    const float grL = calcGrDb(0.70f * linkedEnvDb + 0.30f * aiCompEnvLDb);
                    const float grR = calcGrDb(0.70f * linkedEnvDb + 0.30f * aiCompEnvRDb);
                    if (i == numSamples - 1)
                        lastAiCompGrDb = 0.5f * (compressorMixedReductionDb(grL, aiCompMix)
                                                   + compressorMixedReductionDb(grR, aiCompMix));
                    const float effL = 1.0f + aiCompMix * (std::pow(10.0f, grL / 20.0f) * aiCompMakeupLin - 1.0f);
                    const float effR = 1.0f + aiCompMix * (std::pow(10.0f, grR / 20.0f) * aiCompMakeupLin - 1.0f);
                    l *= effL;
                    r *= effR;
                }
                else
                {
                    const float grDb = calcGrDb(aiCompEnvDb);
                    if (i == numSamples - 1)
                        lastAiCompGrDb = compressorMixedReductionDb(grDb, aiCompMix);
                    const float compGain = std::pow(10.0f, grDb / 20.0f) * aiCompMakeupLin;
                    const float effGain = 1.0f + aiCompMix * (compGain - 1.0f);
                    l *= effGain;
                    r *= effGain;
                }
            }
            else
            {
                lastAiCompGrDb = 0.0f;
            }

            // 2d. v13.0/v46.0 AI PRO STUDIO SHAPER (Console/Tape ADAA; Pultec/Maag folded into aiEq6)
            // 2a. v13.0/v69.0 Studio Console Shaper (Analog mode only; Pro Clean Mix stays linear)
            if (!proCleanMix && (studioConsoleDrive > 0.02f || studioTapeGlue > 0.02f))
            {
                if (studioFlavor == StudioConsoleFlavor::NeveWarm)
                {
                    // Neve 1073 Class-A transformer: ADAA + normalized DC tracker
                    const float amt = studioConsoleDrive * 0.22f;
                    const float hL = l * l;
                    const float hR = r * r;
                    neveDcL += neveDcCoeff * (hL - neveDcL);
                    neveDcR += neveDcCoeff * (hR - neveDcR);
                    l = adaaTanh(l * (1.0f + amt * 1.1f), consoleAdaaPrevL) / (1.0f + amt * 0.55f) + amt * 0.35f * (hL - neveDcL);
                    r = adaaTanh(r * (1.0f + amt * 1.1f), consoleAdaaPrevR) / (1.0f + amt * 0.55f) + amt * 0.35f * (hR - neveDcR);
                }
                else if (studioFlavor == StudioConsoleFlavor::SSLPunch)
                {
                    // SSL 4000G console: ADAA 3rd-order punch + center-safe L/R match in Pro Clean Mix
                    const float drive = 1.0f + studioConsoleDrive * 0.55f;
                    const float norm = std::max(0.1f, std::tanh(drive));
                    const float skewL = proCleanMix ? 1.0f : 1.008f;
                    const float skewR = proCleanMix ? 1.0f : 0.992f;
                    l = (adaaTanh(l * drive, consoleAdaaPrevL) / norm) * skewL;
                    r = (adaaTanh(r * drive, consoleAdaaPrevR) / norm) * skewR;
                }
                else if (studioFlavor == StudioConsoleFlavor::StuderTape)
                {
                    // Studer A800 2-inch tape: ADAA saturation + sample-rate-normalized HF smoothing
                    const float drive = 1.0f + studioTapeGlue * 0.65f;
                    const float norm = std::max(0.1f, std::tanh(drive));
                    const float satL = adaaTanh(l * drive, consoleAdaaPrevL) / norm;
                    const float satR = adaaTanh(r * drive, consoleAdaaPrevR) / norm;
                    tapeLpL += tapeLpCoeff * (satL - tapeLpL);
                    tapeLpR += tapeLpCoeff * (satR - tapeLpR);
                    const float peak = std::max(std::abs(satL), std::abs(satR));
                    const float hfSmooth = std::clamp((peak - 0.35f) * 1.2f, 0.0f, 0.32f) * studioTapeGlue;
                    l = satL + hfSmooth * (tapeLpL - satL);
                    r = satR + hfSmooth * (tapeLpR - satR);
                }
                else
                {
                    // Clean Modern mastering stage: ADAA ultra-transparent soft sheen
                    const float drive = 1.0f + studioConsoleDrive * 0.25f;
                    const float norm = std::max(0.1f, std::tanh(drive));
                    l = adaaTanh(l * drive, consoleAdaaPrevL) / norm;
                    r = adaaTanh(r * drive, consoleAdaaPrevR) / norm;
                }
            }

            // 2b. AI Smart Split-Band De-Esser (12 dB/oct >6.5 kHz in Pro Clean Mix to protect 2.5-5 kHz vocal clarity!)
            if (targetDeEss > 0.02f)
            {
                float hiL = 0.0f, hiR = 0.0f;
                if (proCleanMix)
                {
                    hiL = l;
                    hiR = r;
                    deEssHpf.processStereo(hiL, hiR);
                }
                else
                {
                    hiL = l - sibHpL;
                    sibHpL += 0.42f * hiL;
                    hiR = r - sibHpR;
                    sibHpR += 0.42f * hiR;
                }

                const float hiDet = std::max(std::abs(hiL), std::abs(hiR));
                const float brDet = std::max(std::abs(l), std::abs(r));
                sibEnv += ((hiDet > sibEnv) ? fastAtt : fastRel) * (hiDet - sibEnv);
                broadEnv += ((brDet > broadEnv) ? fastAtt : slowRel) * (brDet - broadEnv);

                if (sibEnv > broadEnv * 0.28f && sibEnv > 0.0025f)
                {
                    const float normRatio = sibEnv / (broadEnv + 1e-5f);
                    const float excess = std::clamp((normRatio - 0.28f) * 2.3f, 0.0f, 1.0f);
                    const float deEssAtten = 1.0f - 0.56f * targetDeEss * excess;
                    // Attenuate only the sibilant high-band component, preserving warm body!
                    l = (l - hiL) + hiL * deEssAtten;
                    r = (r - hiR) + hiR * deEssAtten;
                }
            }

            // 3. AI Role-Adaptive Transient Shaper
            if (std::abs(targetTransientDrive) > 0.02f)
            {
                const float det = std::max(std::abs(l), std::abs(r));
                fastEnv += ((det > fastEnv) ? fastAtt : fastRel) * (det - fastEnv);
                slowEnv += ((det > slowEnv) ? slowAtt : slowRel) * (det - slowEnv);
                const float trans = std::max(0.0f, fastEnv - slowEnv);
                const float shapedGain = std::clamp(1.0f + targetTransientDrive * trans * 2.8f, 0.55f, 1.75f);
                l *= shapedGain;
                r *= shapedGain;
            }

            // 3a. v72.0 Per-Track Transient vs. Tonal Split Processing
            if (std::abs(targetTransientBrightDb) > 0.08f || std::abs(targetTonalBodyTiltDb) > 0.08f)
            {
                const float det = std::max(std::abs(l), std::abs(r));
                ttFastEnv += ((det > ttFastEnv) ? fastAtt : fastRel) * (det - ttFastEnv);
                ttSlowEnv += ((det > ttSlowEnv) ? slowAtt : slowRel) * (det - ttSlowEnv);
                const float transWeight = std::clamp((ttFastEnv - ttSlowEnv) / std::max(1e-4f, ttFastEnv + 1e-4f) * 3.0f, 0.0f, 1.0f);
                const float sustainWeight = 1.0f - transWeight;
                const float lpCoeff = std::clamp(2.0f * 3.14159265f * 2600.0f / static_cast<float>(std::max(8000.0, currentSampleRate)), 0.01f, 0.65f);
                ttSplitLpL += lpCoeff * (l - ttSplitLpL);
                ttSplitLpR += lpCoeff * (r - ttSplitLpR);
                const float hiL = l - ttSplitLpL;
                const float hiR = r - ttSplitLpR;
                const float transHiLinear = std::pow(10.0f, (targetTransientBrightDb * transWeight) / 20.0f);
                const float tonalLoLinear = std::pow(10.0f, (targetTonalBodyTiltDb * sustainWeight) / 20.0f);
                l = ttSplitLpL * tonalLoLinear + hiL * transHiLinear;
                r = ttSplitLpR * tonalLoLinear + hiR * transHiLinear;
            }

                // 3b. v8.0/v30.1 AI Parallel "NY Punch" Compression (Analog mode only; Clean mode preserves transients)
                if (targetParallelCrush > 0.01f && !masterBusMode && !proCleanMix)
                {
                    nyHpL += nyHpCoeff * (l - nyHpL);
                    nyHpR += nyHpCoeff * (r - nyHpR);
                    const float nyInL = l - nyHpL;
                    const float nyInR = r - nyHpR;
                    const float nyDet = std::max(std::abs(nyInL), std::abs(nyInR));
                    nyCrushEnv += ((nyDet > nyCrushEnv) ? fastAtt : slowRel) * (nyDet - nyCrushEnv);
                    constexpr float kNyThresh = 0.09f;
                    float nyGain = 1.0f;
                    if (nyCrushEnv > kNyThresh)
                        nyGain = std::pow(nyCrushEnv / kNyThresh, -0.78f); // Heavy 5:1 NY crush
                    const float crushedL = adaaTanh(nyInL * nyGain * 2.1f, nyAdaaPrevL);
                    const float crushedR = adaaTanh(nyInR * nyGain * 2.1f, nyAdaaPrevR);
                    l = l * (1.0f - targetParallelCrush * 0.45f) + crushedL * (targetParallelCrush * 0.55f);
                    r = r * (1.0f - targetParallelCrush * 0.45f) + crushedR * (targetParallelCrush * 0.55f);
                }

            // 4. AI Role-Adaptive Console Saturation (Analog mode only; skipped if Stage 2a console shaper already ran)
            if (targetSatDrive > 0.02f && !proCleanMix && studioConsoleDrive <= 0.02f && studioTapeGlue <= 0.02f)
            {
                if (targetSatStyle == 0)
                {
                    // Sub / Bass warm asymmetric tube harmonics (DC-blocked + ADAA anti-aliased)
                    const float drive = 1.0f + targetSatDrive * 2.2f;
                    const float bias = 0.08f * targetSatDrive;
                    float satL = adaaTanh(l * drive + bias, satAdaaPrevL) / drive * 1.15f;
                    float satR = adaaTanh(r * drive + bias, satAdaaPrevR) / drive * 1.15f;
                    tubeDcLpL += tubeDcCoeff * (satL - tubeDcLpL);
                    tubeDcLpR += tubeDcCoeff * (satR - tubeDcLpR);
                    satL -= tubeDcLpL;
                    satR -= tubeDcLpR;
                    const float blend = targetSatDrive * 0.55f;
                    l = l + blend * (satL - l);
                    r = r + blend * (satR - r);
                }
                else if (targetSatStyle == 1)
                {
                    // Punchy symmetric tape saturation (ADAA anti-aliased)
                    const float drive = 1.0f + targetSatDrive * 1.8f;
                    const float norm = std::max(0.1f, std::tanh(drive));
                    const float satL = adaaTanh(l * drive, satAdaaPrevL) / norm;
                    const float satR = adaaTanh(r * drive, satAdaaPrevR) / norm;
                    const float blend = targetSatDrive * 0.45f;
                    l = l + blend * (satL - l);
                    r = r + blend * (satR - r);
                }
                else
                {
                    // Air sheen exciter (sample-rate-normalized HPF + ADAA anti-aliased sparkle)
                    const float hpL = l - airHpStateL;
                    airHpStateL += airExcHpCoeff * hpL;
                    const float hpR = r - airHpStateR;
                    airHpStateR += airExcHpCoeff * hpR;
                    const float exc = targetSatDrive * 0.16f;
                    l += adaaTanh(hpL * 2.5f, satAdaaPrevL) * exc;
                    r += adaaTanh(hpR * 2.5f, satAdaaPrevR) * exc;
                }
            }
            // v29.4 Gentle 18.5 kHz anti-aliasing silky air filter after channel saturation
            if (proCleanMix && !masterBusMode && (targetSatDrive > 0.02f || studioConsoleDrive > 0.02f))
                cleanAirLp.processStereo(l, r);

            // v34.0 Strict RMS-locked channel FX gain matching in Pro Clean Mix
            if (proCleanMix && !masterBusMode)
            {
                fxPostRmsEnv += fxRmsCoeff * (0.5f * (l * l + r * r) - fxPostRmsEnv);
                if (fxPreRmsEnv > 1e-6f && fxPostRmsEnv > 1e-6f)
                {
                    const float fxMatch = std::clamp(std::sqrt(fxPreRmsEnv / fxPostRmsEnv), 0.75f, 1.35f);
                    l *= fxMatch;
                    r *= fxMatch;
                }
            }

            float wetL = l;
            float wetR = r;
            const float mix = mixSmoothed.getNextValue();

            if (masterBusMode)
            {
                // v9.0: Master Bus DC-Offset Removal Blocker
                const float dcOutL = l - dcPrevInL + dcBlockCoeff * dcPrevOutL;
                dcPrevInL = l; dcPrevOutL = dcOutL; l = dcOutL;
                const float dcOutR = r - dcPrevInR + dcBlockCoeff * dcPrevOutR;
                dcPrevInR = r; dcPrevOutR = dcOutR; r = dcOutR;

                const float preAmL = l, preAmR = r;
                const float amFade = autoMasterMixSmoothed.getNextValue();
                const bool runAutoMaster = autoMasterActive || (amFade > 0.001f);

                // v71.0/v79.0: AI Automatic Master Pre-MB EQ (In Linear-Phase mode, Sub & Air run zero-phase inside FIR bands!)
                if (runAutoMaster)
                {
                    l *= autoMasterInputTrimLin;
                    r *= autoMasterInputTrimLin;
                    if (autoMasterSubHpfHz > 20.0f)       masterAutoSubHpf.processStereo(l, r);
                    if (!linearPhaseMasterMode && std::abs(autoMasterSubDb) > 0.04f)
                        masterAutoSubEq.processStereo(l, r);
                    if (!linearPhaseMasterMode && std::abs(autoMasterMudDb) > 0.04f)
                    {
                        float mMud = 0.5f * (l + r);
                        float sMud = 0.5f * (l - r);
                        float mMudC = mMud, sMudC = sMud;
                        masterAutoMudEq.processStereo(mMud, mMudC);
                        masterAutoMudSideEq.processStereo(sMud, sMudC);
                        l = mMud + sMud;
                        r = mMud - sMud;
                    }
                    if (!linearPhaseMasterMode && std::abs(autoMasterPresDb) > 0.04f)  masterAutoPresEq.processStereo(l, r);
                    if (!linearPhaseMasterMode && std::abs(autoMasterNasalDb) > 0.04f) masterAutoNasalEq.processStereo(l, r);
                    if (!linearPhaseMasterMode && std::abs(autoMasterBiteDb) > 0.04f)  masterAutoBiteEq.processStereo(l, r);
                }

                float glueGain = 1.0f;
                if (linearPhaseMasterMode)
                {
                    // v44.0/v48.0: True 65-Tap Symmetric Linear-Phase FIR Crossover + 3-Band Independent Multiband Master Glue
                    float lowL = 0.0f, lowR = 0.0f, midL = 0.0f, midR = 0.0f, highL = 0.0f, highR = 0.0f;
                    runLinearPhaseFir3Band(l, r, lowL, lowR, midL, midR, highL, highR);

                    const float outLowL = (bassMonoEnabled ? (0.5f * (lowL + lowR)) : lowL) * (runAutoMaster ? autoMasterSubLin : 1.0f);
                    const float outLowR = (bassMonoEnabled ? (0.5f * (lowL + lowR)) : lowR) * (runAutoMaster ? autoMasterSubLin : 1.0f);

                    const float midCutLin  = std::pow(10.0f, std::clamp(smoothedMasterMidCutDb, -3.5f, 1.5f) / 20.0f);
                    const float sideAirLin = std::pow(10.0f, std::clamp(smoothedMasterSideAirDb, -1.5f, 3.5f) / 20.0f);
                    const float firMidMLin = runAutoMaster ? std::pow(10.0f, std::clamp(0.35f * autoMasterMudDb + 0.45f * autoMasterNasalDb + 0.35f * autoMasterPresDb, -3.5f, 2.5f) / 20.0f) : 1.0f;
                    const float firMidSLin = runAutoMaster ? std::pow(10.0f, std::clamp(0.14f * autoMasterMudDb + 0.35f * autoMasterPresDb, -2.5f, 2.0f) / 20.0f) : 1.0f;
                    const float firBiteLin = runAutoMaster ? std::pow(10.0f, std::clamp(0.55f * autoMasterBiteDb, -2.0f, 1.0f) / 20.0f) : 1.0f;
                    const float midM = 0.5f * (midL + midR) * midCutLin * firMidMLin;
                    const float midS = 0.5f * (midL - midR) * firMidSLin;
                    const float hiGainFir = (runAutoMaster ? autoMasterAirLin : 1.0f) * firBiteLin;
                    const float hiM  = 0.5f * (highL + highR) * hiGainFir;
                    const float hiS  = 0.5f * (highL - highR) * sideAirLin * hiGainFir;

                    const float outMidL = midM + midS;
                    const float outMidR = midM - midS;
                    const float outHiL  = hiM + hiS;
                    const float outHiR  = hiM - hiS;

                    const float mbLowTh  = autoMasterActive ? autoMbLowThresh  : (glueThresh * 0.85f);
                    const float mbLowEx  = autoMasterActive ? autoMbLowExp     : -0.44f;
                    const float mbMidTh  = autoMasterActive ? autoMbMidThresh  : glueThresh;
                    const float mbMidEx  = autoMasterActive ? autoMbMidExp     : std::max(glueExp, -0.355f);
                    const float mbHiTh   = autoMasterActive ? autoMbHighThresh : (glueThresh * 0.90f);
                    const float mbHiEx   = autoMasterActive ? autoMbHighExp    : std::max(glueExp, -0.285f);

                    const float subDet = std::max(std::abs(outLowL), std::abs(outLowR));
                    subGlueSlowEnv += ((subDet > subGlueSlowEnv) ? slowAtt : slowRel) * (subDet - subGlueSlowEnv);
                    const float subEffRel = (subGlueEnv / std::max(subGlueSlowEnv, 1e-4f) > 1.45f) ? std::min(0.25f, mbLowRel * 2.0f) : mbLowRel;
                    subGlueEnv += ((subDet > subGlueEnv) ? mbLowAtt : subEffRel) * (subDet - subGlueEnv);
                    float subGlueGain = 1.0f;
                    if (subGlueEnv > mbLowTh)
                        subGlueGain = std::pow(subGlueEnv / mbLowTh, mbLowEx);
                    if (autoMasterActive) subGlueGain *= autoMbLowMakeupLin;

                    const float midDet = std::max(std::abs(outMidL), std::abs(outMidR));
                    midGlueSlowEnv += ((midDet > midGlueSlowEnv) ? slowAtt : slowRel) * (midDet - midGlueSlowEnv);
                    const float midEffRel = (midGlueEnv / std::max(midGlueSlowEnv, 1e-4f) > 1.45f) ? std::min(0.25f, mbMidRel * 2.0f) : mbMidRel;
                    midGlueEnv += ((midDet > midGlueEnv) ? mbMidAtt : midEffRel) * (midDet - midGlueEnv);
                    float midGlueGain = 1.0f;
                    if (midGlueEnv > mbMidTh)
                        midGlueGain = std::pow(midGlueEnv / mbMidTh, mbMidEx);
                    if (autoMasterActive) midGlueGain *= autoMbMidMakeupLin;

                    const float hiDet = std::max(std::abs(outHiL), std::abs(outHiR));
                    highGlueSlowEnv += ((hiDet > highGlueSlowEnv) ? slowAtt : slowRel) * (hiDet - highGlueSlowEnv);
                    const float hiEffRel = (highGlueEnv / std::max(highGlueSlowEnv, 1e-4f) > 1.45f) ? std::min(0.25f, mbHiRel * 2.0f) : mbHiRel;
                    highGlueEnv += ((hiDet > highGlueEnv) ? mbHiAtt : hiEffRel) * (hiDet - highGlueEnv);
                    float hiGlueGain = 1.0f;
                    if (highGlueEnv > mbHiTh)
                        hiGlueGain = std::pow(highGlueEnv / mbHiTh, mbHiEx);
                    if (autoMasterActive) hiGlueGain *= autoMbHighMakeupLin;

                    lastMbGrDb[0] = 20.0f * std::log10(std::clamp(subGlueGain / std::max(0.1f, autoMasterActive ? autoMbLowMakeupLin : 1.0f), 0.05f, 1.0f));
                    lastMbGrDb[1] = 20.0f * std::log10(std::clamp(midGlueGain / std::max(0.1f, autoMasterActive ? autoMbMidMakeupLin : 1.0f), 0.05f, 1.0f));
                    lastMbGrDb[2] = 20.0f * std::log10(std::clamp(hiGlueGain  / std::max(0.1f, autoMasterActive ? autoMbHighMakeupLin : 1.0f), 0.05f, 1.0f));
                    glueGain = std::min({ subGlueGain, midGlueGain, hiGlueGain });
                    l = outLowL * subGlueGain + outMidL * midGlueGain + outHiL * hiGlueGain;
                    r = outLowR * subGlueGain + outMidR * midGlueGain + outHiR * hiGlueGain;
                }
                else
                {
                // v16.0: Master Mid/Side Finishing EQ (suppressed for Mud when autoMasterActive handles 24-band mud)
                if ((smoothedMasterMidCutDb < -0.05f && !autoMasterActive) || smoothedMasterSideAirDb > 0.05f)
                {
                    float m = 0.5f * (l + r);
                    float s = 0.5f * (l - r);
                    float mCopy = m, sCopy = s;
                    if (smoothedMasterMidCutDb < -0.05f && !proCleanMix && !autoMasterActive)
                        masterMidMudEq.processStereo(m, mCopy);
                    if (smoothedMasterSideAirDb > 0.05f)
                        masterSideAirEq.processStereo(s, sCopy);
                    l = m + s;
                    r = m - s;
                }

                // Master Bus AI Glue Compression (2:1 soft knee) + Bass Mono + Soft-Clip Limiter
                if (bassMonoEnabled)
                {
                    const float lowL = lowPass.processSample(0, l);
                    const float lowR = lowPass.processSample(1, r);
                    const float lowMono = 0.5f * (lowL + lowR);
                    const float highL = highPass.processSample(0, l);
                    const float highR = highPass.processSample(1, r);
                    l = lowMono + highL;
                    r = lowMono + highR;
                }

                if (proCleanMix)
                {
                    // v54.0 3-Band LR4 Master Bus Glue (<120 Hz Sub + 120-4k Hz Mid + >4k Hz Air)
                    const float subL = masterGlueLowLp.processSample(0, l);
                    const float subR = masterGlueLowLp.processSample(1, r);
                    const float upL  = masterGlueLowHp.processSample(0, l);
                    const float upR  = masterGlueLowHp.processSample(1, r);
                    const float midL = masterGlueHiLp.processSample(0, upL);
                    const float midR = masterGlueHiLp.processSample(1, upR);
                    const float hiL  = masterGlueHiHp.processSample(0, upL);
                    const float hiR  = masterGlueHiHp.processSample(1, upR);

                    const float mbLowTh  = autoMasterActive ? autoMbLowThresh  : (glueThresh * 0.85f);
                    const float mbLowEx  = autoMasterActive ? autoMbLowExp     : -0.44f;
                    const float mbMidTh  = autoMasterActive ? autoMbMidThresh  : glueThresh;
                    const float mbMidEx  = autoMasterActive ? autoMbMidExp     : std::max(glueExp, -0.375f);
                    const float mbHiTh   = autoMasterActive ? autoMbHighThresh : (glueThresh * 0.90f);
                    const float mbHiEx   = autoMasterActive ? autoMbHighExp    : -0.333f;

                    const float subDet = std::max(std::abs(subL), std::abs(subR));
                    subGlueSlowEnv += ((subDet > subGlueSlowEnv) ? slowAtt : slowRel) * (subDet - subGlueSlowEnv);
                    const float subEffRel = (subGlueEnv / std::max(subGlueSlowEnv, 1e-4f) > 1.45f) ? std::min(0.25f, mbLowRel * 2.0f) : mbLowRel;
                    subGlueEnv += ((subDet > subGlueEnv) ? mbLowAtt : subEffRel) * (subDet - subGlueEnv);
                    float subGlueGain = 1.0f;
                    if (subGlueEnv > mbLowTh)
                        subGlueGain = std::pow(subGlueEnv / mbLowTh, mbLowEx); // 1.8:1 default or AI MB ratio
                    if (autoMasterActive) subGlueGain *= autoMbLowMakeupLin;

                    // v60.0/v82.0 Center-protected Mid-Band Glue detector (0.85x Mid + 0.15x Side prevents wide reverb pumping)
                    const float midGlueW  = 0.5f * std::abs(midL + midR);
                    const float sideGlueW = 0.5f * std::abs(midL - midR);
                    const float midDet = 0.85f * midGlueW + 0.15f * sideGlueW;
                    midGlueSlowEnv += ((midDet > midGlueSlowEnv) ? slowAtt : slowRel) * (midDet - midGlueSlowEnv);
                    const float midEffRel = (glueEnv / std::max(midGlueSlowEnv, 1e-4f) > 1.45f) ? std::min(0.25f, mbMidRel * 2.0f) : mbMidRel;
                    glueEnv += ((midDet > glueEnv) ? mbMidAtt : midEffRel) * (midDet - glueEnv);
                    if (glueEnv > mbMidTh)
                        glueGain = std::pow(glueEnv / mbMidTh, mbMidEx);
                    if (autoMasterActive) glueGain *= autoMbMidMakeupLin;

                    const float hiDet = std::max(std::abs(hiL), std::abs(hiR));
                    highGlueSlowEnv += ((hiDet > highGlueSlowEnv) ? slowAtt : slowRel) * (hiDet - highGlueSlowEnv);
                    const float hiEffRel = (highMasterGlueEnv / std::max(highGlueSlowEnv, 1e-4f) > 1.45f) ? std::min(0.25f, mbHiRel * 2.0f) : mbHiRel;
                    highMasterGlueEnv += ((hiDet > highMasterGlueEnv) ? mbHiAtt : hiEffRel) * (hiDet - highMasterGlueEnv);
                    float hiGlueGain = 1.0f;
                    if (highMasterGlueEnv > mbHiTh)
                        hiGlueGain = std::pow(highMasterGlueEnv / mbHiTh, mbHiEx);
                    if (autoMasterActive) hiGlueGain *= autoMbHighMakeupLin;

                    lastMbGrDb[0] = 20.0f * std::log10(std::clamp(subGlueGain / std::max(0.1f, autoMasterActive ? autoMbLowMakeupLin : 1.0f), 0.05f, 1.0f));
                    lastMbGrDb[1] = 20.0f * std::log10(std::clamp(glueGain    / std::max(0.1f, autoMasterActive ? autoMbMidMakeupLin : 1.0f), 0.05f, 1.0f));
                    lastMbGrDb[2] = 20.0f * std::log10(std::clamp(hiGlueGain  / std::max(0.1f, autoMasterActive ? autoMbHighMakeupLin : 1.0f), 0.05f, 1.0f));

                    // v83.0: High-band (>4 kHz) stereo correlation guard (reins in >4 kHz Side if hiCorr < +0.10)
                    float hiOutL = hiL * hiGlueGain;
                    float hiOutR = hiR * hiGlueGain;
                    hiCorrXY += slowRel * (hiOutL * hiOutR - hiCorrXY);
                    hiCorrXX += slowRel * (hiOutL * hiOutL - hiCorrXX);
                    hiCorrYY += slowRel * (hiOutR * hiOutR - hiCorrYY);
                    const float hiDen = std::sqrt(std::max(1e-12f, hiCorrXX * hiCorrYY));
                    const float hiCorr = (hiDen > 1e-5f) ? (hiCorrXY / hiDen) : 1.0f;
                    const float tgtHiGuard = (hiCorr < 0.10f) ? std::clamp(0.75f + (hiCorr + 0.10f) * 1.2f, 0.65f, 1.0f) : 1.0f;
                    hiSideGuardGain += slowRel * (tgtHiGuard - hiSideGuardGain);
                    if (hiSideGuardGain < 0.998f)
                    {
                        const float hm = 0.5f * (hiOutL + hiOutR);
                        const float hs = 0.5f * (hiOutL - hiOutR) * hiSideGuardGain;
                        hiOutL = hm + hs;
                        hiOutR = hm - hs;
                    }
                    l = subL * subGlueGain + midL * glueGain + hiOutL;
                    r = subR * subGlueGain + midR * glueGain + hiOutR;
                }
                else
                {
                    const float midGlueW  = 0.5f * std::abs(l + r);
                    const float sideGlueW = 0.5f * std::abs(l - r);
                    const float det = std::max(midGlueW, sideGlueW * 0.70f);
                    glueEnv += ((det > glueEnv) ? glueAtt : glueRel) * (det - glueEnv);
                    if (glueEnv > glueThresh)
                        glueGain = std::pow(glueEnv / glueThresh, glueExp);
                }
                } // end minimum-phase Master EQ & Glue branch

                // v72.0/v81.0: Post-MB Correlation-Safe Air Shelf + M/S-Independent 260Hz/3.2kHz/6.5kHz Dynamic Guards
                if (runAutoMaster)
                {
                    float mG = 0.5f * (l + r);
                    float sG = 0.5f * (l - r);
                    const float broadRef = std::max(masterCleanBroadEnv, 0.02f);

                    if (!linearPhaseMasterMode && std::abs(autoMasterAirDb) > 0.04f)
                    {
                        float mAirC = mG, sAirC = sG;
                        masterAutoAirEq.processStereo(mG, mAirC);
                        masterAutoAirSideEq.processStereo(sG, sAirC);
                    }

                    // v81.0: Dynamic Mid-only 260 Hz anti-swell (0 to -1.8 dB on drop low-mid buildup)
                    masterDynMudLpM += masterWidthLowLpCoeff * (mG - masterDynMudLpM);
                    const float mudDetM = std::abs(masterDynMudLpM);
                    masterDynMudEnv += ((mudDetM > masterDynMudEnv) ? fastAtt : slowRel) * (mudDetM - masterDynMudEnv);
                    const float tgtDynMudM = (masterDynMudEnv / broadRef > 0.42f)
                        ? -std::clamp((masterDynMudEnv / broadRef - 0.42f) * 5.0f, 0.0f, 1.8f)
                        : 0.0f;
                    masterDynMudDb += ((tgtDynMudM < masterDynMudDb) ? fastAtt : slowRel) * (tgtDynMudM - masterDynMudDb);
                    if (masterDynMudDb < -0.05f && currentSampleRate > 1000.0)
                    {
                        masterDynMudMidEq.setPeak(currentSampleRate, 260.0f, 1.1f, masterDynMudDb);
                        float mMudC = mG;
                        masterDynMudMidEq.processStereo(mG, mMudC);
                    }

                    masterSibHpMid  += masterCleanHiCoeff * (mG - masterSibHpMid);
                    masterSibHpSide += masterCleanHiCoeff * (sG - masterSibHpSide);
                    const float sibDetM = std::abs(mG - masterSibHpMid);
                    const float sibDetS = std::abs(sG - masterSibHpSide);
                    masterSibEnv     += ((sibDetM > masterSibEnv) ? fastAtt : slowRel) * (sibDetM - masterSibEnv);
                    masterSibSideEnv += ((sibDetS > masterSibSideEnv) ? fastAtt : slowRel) * (sibDetS - masterSibSideEnv);
                    const float tgtSibM = (masterSibEnv / broadRef > 0.36f) ? -std::clamp((masterSibEnv / broadRef - 0.36f) * 6.5f, 0.0f, 2.2f) : 0.0f;
                    const float tgtSibS = (masterSibSideEnv / broadRef > 0.32f) ? -std::clamp((masterSibSideEnv / broadRef - 0.32f) * 6.5f, 0.0f, 2.2f) : 0.0f;
                    masterSibDb     += ((tgtSibM < masterSibDb) ? fastAtt : slowRel) * (tgtSibM - masterSibDb);
                    masterSibSideDb += ((tgtSibS < masterSibSideDb) ? fastAtt : slowRel) * (tgtSibS - masterSibSideDb);
                    if (masterSibDb < -0.05f && currentSampleRate > 1000.0)
                    {
                        masterSibEq.setHighShelf(currentSampleRate, 6500.0f, masterSibDb);
                        float mC = mG; masterSibEq.processStereo(mG, mC);
                    }
                    if (masterSibSideDb < -0.05f && currentSampleRate > 1000.0)
                    {
                        masterSibSideEq.setHighShelf(currentSampleRate, 6500.0f, masterSibSideDb);
                        float sC = sG; masterSibSideEq.processStereo(sG, sC);
                    }

                    masterDynPresLp2kM += 0.25f * (mG - masterDynPresLp2kM);
                    masterDynPresLp4kM += 0.45f * (mG - masterDynPresLp4kM);
                    masterDynPresLp2kS += 0.25f * (sG - masterDynPresLp2kS);
                    masterDynPresLp4kS += 0.45f * (sG - masterDynPresLp4kS);
                    const float presDetM = std::abs(masterDynPresLp4kM - masterDynPresLp2kM);
                    const float presDetS = std::abs(masterDynPresLp4kS - masterDynPresLp2kS);
                    masterDynPresEnv     += ((presDetM > masterDynPresEnv) ? fastAtt : slowRel) * (presDetM - masterDynPresEnv);
                    masterDynPresSideEnv += ((presDetS > masterDynPresSideEnv) ? fastAtt : slowRel) * (presDetS - masterDynPresSideEnv);
                    const float tgtPresM = (masterDynPresEnv / broadRef > 0.34f) ? -std::clamp((masterDynPresEnv / broadRef - 0.34f) * 6.0f, 0.0f, 2.0f) : 0.0f;
                    const float tgtPresS = (masterDynPresSideEnv / broadRef > 0.30f) ? -std::clamp((masterDynPresSideEnv / broadRef - 0.30f) * 6.0f, 0.0f, 2.0f) : 0.0f;
                    masterDynPresDb     += ((tgtPresM < masterDynPresDb) ? fastAtt : slowRel) * (tgtPresM - masterDynPresDb);
                    masterDynPresSideDb += ((tgtPresS < masterDynPresSideDb) ? fastAtt : slowRel) * (tgtPresS - masterDynPresSideDb);
                    if (masterDynPresDb < -0.05f && currentSampleRate > 1000.0)
                    {
                        masterDynPresMidEq.setPeak(currentSampleRate, 3200.0f, 1.2f, masterDynPresDb);
                        float mC = mG; masterDynPresMidEq.processStereo(mG, mC);
                    }
                    if (masterDynPresSideDb < -0.05f && currentSampleRate > 1000.0)
                    {
                        masterDynPresSideEq.setPeak(currentSampleRate, 3200.0f, 1.2f, masterDynPresSideDb);
                        float sC = sG; masterDynPresSideEq.processStereo(sG, sC);
                    }
                    l = mG + sG;
                    r = mG - sG;

                    if (autoMasterSideLowCutHz > 40.0f)
                    {
                        const float mCut = 0.5f * (l + r);
                        float sCut = 0.5f * (l - r);
                        float sCutCopy = sCut;
                        masterSideLowCutEq.processStereo(sCut, sCutCopy);
                        l = mCut + sCut;
                        r = mCut - sCut;
                    }

                    l *= autoMasterLrBalL;
                    r *= autoMasterLrBalR;

                    if (std::abs(autoMasterMidSideWidth - 1.0f) > 0.005f)
                    {
                        // v76.0/v80.0: Transient-preserving & Frequency-Selective (>350 Hz) Master M/S Width
                        const float mDet = std::max(std::abs(l), std::abs(r));
                        masterTransFastEnv += ((mDet > masterTransFastEnv) ? fastAtt : fastRel) * (mDet - masterTransFastEnv);
                        masterTransSlowEnv += ((mDet > masterTransSlowEnv) ? slowAtt : slowRel) * (mDet - masterTransSlowEnv);
                        const float transRatioM = masterTransFastEnv / std::max(masterTransSlowEnv, 1e-4f);
                        const float transBlend = std::clamp((transRatioM - 1.15f) * 1.4f, 0.0f, 1.0f);
                        const float effWidthM = (autoMasterMidSideWidth * autoMasterSecWidthScale)
                            + (1.0f - autoMasterMidSideWidth * autoMasterSecWidthScale) * transBlend;
                        const float mW = 0.5f * (l + r);
                        const float sW = 0.5f * (l - r);
                        masterWidthLowLpL += masterWidthLowLpCoeff * (sW - masterWidthLowLpL);
                        const float sLow = masterWidthLowLpL;
                        const float sHi  = sW - sLow;
                        const float sOut = sLow + sHi * effWidthM;
                        l = mW + sOut;
                        r = mW - sOut;
                    }

                    // v80.0: Ultra-gentle -62 dBFS Master Noise-Floor Guard (250 ms release) + Analog Tape Warmth
                    const float nfPk = std::max(std::abs(l), std::abs(r));
                    const float tgtNf = (nfPk < 0.00079f) ? 0.50f : 1.0f;
                    masterNoiseFloorGain += ((tgtNf > masterNoiseFloorGain) ? fastAtt : slowRel) * (tgtNf - masterNoiseFloorGain);
                    l *= masterNoiseFloorGain;
                    r *= masterNoiseFloorGain;

                    if (!proCleanMix && autoMasterTapeWarmth > 0.01f)
                    {
                        const float drv = 1.0f + autoMasterTapeWarmth * 1.5f;
                        const float norm = std::max(0.1f, std::tanh(drv));
                        const float tL = adaaTanh(l * drv, masterTapeAdaaPrevL) / norm;
                        const float tR = adaaTanh(r * drv, masterTapeAdaaPrevR) / norm;
                        l += autoMasterTapeWarmth * (tL - l);
                        r += autoMasterTapeWarmth * (tR - r);
                    }

                    if (amFade < 0.999f)
                    {
                        l = preAmL + amFade * (l - preAmL);
                        r = preAmR + amFade * (r - preAmR);
                    }
                }
                // v29.1/v31.4 Master Bus Cumulative Anti-Buildup Cleaner (sample-rate normalized 240 Hz & 3.4 kHz)
                if (proCleanMix)
                {
                    const float loDet = std::max(std::abs(l), std::abs(r));
                    masterCleanBroadEnv += ((loDet > masterCleanBroadEnv) ? fastAtt : slowRel) * (loDet - masterCleanBroadEnv);
                    if (masterCleanMudDb < -0.05f && !autoMasterActive)
                    {
                        // v55.0: Dynamic Mid-only 240 Hz mud dip preserves Side stereo width
                        float mM = 0.5f * (l + r);
                        const float sM = 0.5f * (l - r);
                        float mCopy = mM;
                        masterCleanMudEq.processStereo(mM, mCopy);
                        l = mM + sM;
                        r = mM - sM;
                    }
                    if (masterCleanGlareDb < -0.05f)
                        masterCleanGlareEq.processStereo(l, r);
                    // Track 240Hz and 3.4kHz band envelopes
                    masterCleanLowLpL += masterCleanLowCoeff * (l - masterCleanLowLpL);
                    masterCleanLowLpR += masterCleanLowCoeff * (r - masterCleanLowLpR);
                    masterCleanHiHpL += masterCleanHiCoeff * (l - masterCleanHiHpL);
                    masterCleanHiHpR += masterCleanHiCoeff * (r - masterCleanHiHpR);
                    const float mLow = std::max(std::abs(masterCleanLowLpL), std::abs(masterCleanLowLpR));
                    const float mHi  = std::max(std::abs(l - masterCleanHiHpL), std::abs(r - masterCleanHiHpR));
                    masterCleanLowEnv += ((mLow > masterCleanLowEnv) ? fastAtt : slowRel) * (mLow - masterCleanLowEnv);
                    masterCleanHiEnv  += ((mHi > masterCleanHiEnv) ? fastAtt : slowRel) * (mHi - masterCleanHiEnv);

                    // v29.6/v31.4 Master L/R Energy Balancer (precomputed coeff)
                    masterBalEnvL += masterBalCoeff * (std::abs(l) - masterBalEnvL);
                    masterBalEnvR += masterBalCoeff * (std::abs(r) - masterBalEnvR);
                    l *= masterBalGainL;
                    r *= masterBalGainR;

                    // v64.0: Master Bus Stereo Correlation Floor Guard (corr < 0.20)
                    masterCorrXY += slowRel * (l * r - masterCorrXY);
                    masterCorrXX += slowRel * (l * l - masterCorrXX);
                    masterCorrYY += slowRel * (r * r - masterCorrYY);
                    const float corrDenom = std::sqrt(std::max(1e-12f, masterCorrXX * masterCorrYY));
                    const float instCorr = (corrDenom > 1e-5f) ? (masterCorrXY / corrDenom) : 1.0f;
                    const float tgtSideGuard = (instCorr < 0.20f)
                        ? std::clamp(0.72f + (instCorr + 0.20f) * 0.70f, 0.65f, 1.0f)
                        : 1.0f;
                    masterSideGuardGain += slowRel * (tgtSideGuard - masterSideGuardGain);
                    if (masterSideGuardGain < 0.998f)
                    {
                        const float mG = 0.5f * (l + r);
                        const float sG = 0.5f * (l - r) * masterSideGuardGain;
                        l = mG + sG;
                        r = mG - sG;
                    }
                }

                // v65.0: Transparent 8 Hz Master Bus DC blocker before 4x ISP Limiter (legacy tanh soft-clip retired)
                masterDcLpL += masterDcLpCoeff * (l - masterDcLpL);
                masterDcLpR += masterDcLpCoeff * (r - masterDcLpR);
                const float dcCleanL = l - masterDcLpL;
                const float dcCleanR = r - masterDcLpR;
                const float postGlue = proCleanMix ? 1.0f : glueGain;
                if (autoMasterActive)
                {
                    wetL = dcCleanL * postGlue * autoMasterLimDriveLin * autoMasterSecDriveLin * autoMasterLufsServoLin * overLimitBackoffGain;
                    wetR = dcCleanR * postGlue * autoMasterLimDriveLin * autoMasterSecDriveLin * autoMasterLufsServoLin * overLimitBackoffGain;
                }
                else if (autoMasterMatchBypass)
                {
                    wetL = dcCleanL * postGlue * autoMasterLimDriveLin;
                    wetR = dcCleanR * postGlue * autoMasterLimDriveLin;
                }
                else
                {
                    wetL = dcCleanL * postGlue * 1.06f * masterMakeupLinear;
                    wetR = dcCleanR * postGlue * 1.06f * masterMakeupLinear;
                }

                // v24.0/v31.4/v46.0 Peak-safe riding (oversampled True-Peak ISP limiter handles strict brickwall ceiling cleanly when ProCleanMix=true)
                if (finisherOn)
                {
                    const float pk = std::max(std::abs(wetL), std::abs(wetR));
                    const float tgt = (pk > finisherCeilLin) ? (finisherCeilLin / pk) : 1.0f;
                    finisherGain += ((tgt < finisherGain) ? finisherAttCoeff : finisherRelCoeff) * (tgt - finisherGain);
                    if (proCleanMix)
                    {
                        wetL *= finisherGain;
                        wetR *= finisherGain;
                    }
                    else
                    {
                        wetL = std::clamp(wetL * finisherGain, -finisherCeilLin, finisherCeilLin);
                        wetR = std::clamp(wetR * finisherGain, -finisherCeilLin, finisherCeilLin);
                    }
                }
                lastInstantPan = 0.0f;
                lastSidechainGrDb = 20.0f * std::log10(std::max(glueGain, 0.1f));
            }
            else
            {
                // 5. Zero-Routing AI Sidechain Ducker + Vocal Phrase Rider (blind LFO groovePump retired in v52.0)
                const float scCoeff = (sidechainTargetGain < sidechainGain) ? scAttackCoeff : scReleaseCoeff;
                sidechainGain += scCoeff * (sidechainTargetGain - sidechainGain);

                if (subOnlySidechainActive)
                {
                    if (proCleanMix)
                    {
                        // v29.3: Pure 12 dB/oct <120 Hz Sub-Only Kick Sidechain (0% mid pumping!)
                        const float lowL = scSubLp.processSample(0, l);
                        const float lowR = scSubLp.processSample(1, r);
                        const float hiL  = scSubHp.processSample(0, l);
                        const float hiR  = scSubHp.processSample(1, r);
                        l = lowL * sidechainGain + hiL;
                        r = lowR * sidechainGain + hiR;
                    }
                    else
                    {
                        // v17.0/v30.3 Frequency-Selective Sub-Only Sidechain (sample-rate normalized ~140 Hz)
                        scLowLpL += scLowLpCoeff * (l - scLowLpL);
                        scLowLpR += scLowLpCoeff * (r - scLowLpR);
                        const float hiL = l - scLowLpL;
                        const float hiR = r - scLowLpR;
                        const float midDuck = 1.0f - 0.30f * (1.0f - sidechainGain);
                        l = scLowLpL * sidechainGain + hiL * midDuck;
                        r = scLowLpR * sidechainGain + hiR * midDuck;
                    }
                }
                else
                {
                    l *= sidechainGain;
                    r *= sidechainGain;
                }

                // 6. v6.0/v48.0 AI 3-Band Frequency-Dependent Stereo Imager with Transient/Sustain Separation (Haas comb-delay retired)
                const float imgDet = std::max(std::abs(l), std::abs(r));
                imgTransFastEnv += ((imgDet > imgTransFastEnv) ? imgFastAtt : imgFastRel) * (imgDet - imgTransFastEnv);
                imgTransSlowEnv += ((imgDet > imgTransSlowEnv) ? imgFastRel : imgSlowRel) * (imgDet - imgTransSlowEnv);
                const float imgTransRatio = imgTransFastEnv / (imgTransSlowEnv + 1e-5f);
                const float imgTransFocus = (imgTransRatio > 1.25f)
                    ? std::clamp((imgTransRatio - 1.25f) * 0.90f, 0.0f, 0.75f)
                    : 0.0f;
                const float width = widthSmoothed.getNextValue();
                auto focusW = [&](float wIn) noexcept -> float {
                    return (wIn > 1.0f) ? (1.0f + (wIn - 1.0f) * (1.0f - imgTransFocus)) : wIn;
                };
                if (std::abs(width - 1.0f) > 0.005f || std::abs(targetWidthHigh - targetWidthMid) > 0.02f)
                {
                    const float loL = imgLowAp.processSample(0, imgLowLp.processSample(0, l));
                    const float loR = imgLowAp.processSample(1, imgLowLp.processSample(1, r));
                    const float restL = imgLowHp.processSample(0, l);
                    const float restR = imgLowHp.processSample(1, r);
                    const float mdL = imgHighLp.processSample(0, restL);
                    const float mdR = imgHighLp.processSample(1, restR);
                    const float hiL = imgHighHp.processSample(0, restL);
                    const float hiR = imgHighHp.processSample(1, restR);

                    auto msScale = [](float& chL, float& chR, float w) noexcept {
                        const float m = 0.5f * (chL + chR);
                        const float s = 0.5f * (chL - chR) * w;
                        // v30.2: Gentle constant-power energy compensation so widening/narrowing keeps loudness consistent
                        const float comp = std::clamp(1.0f / std::sqrt(0.65f + 0.35f * w * w), 0.78f, 1.15f);
                        chL = (m + s) * comp;
                        chR = (m - s) * comp;
                    };

                    float sLoL = loL, sLoR = loR;
                    float sMdL = mdL, sMdR = mdR;
                    float sHiL = hiL, sHiR = hiR;
                    const float vocalMidWidthTrim = (targetLeadEnv > 0.25f)
                        ? (1.0f - 0.10f * std::clamp((targetLeadEnv - 0.25f) * 2.0f, 0.0f, 1.0f))
                        : 1.0f;
                    msScale(sLoL, sLoR, targetWidthLow);
                    msScale(sMdL, sMdR, focusW(width * (proCleanMix ? monoSafeWidthScale : 1.0f)) * vocalMidWidthTrim);
                    msScale(sHiL, sHiR, focusW(targetWidthHigh * (proCleanMix ? monoSafeWidthScale : 1.0f)));

                    l = sLoL + sMdL + sHiL;
                    r = sLoR + sMdR + sHiR;
                }
                postWidthSumLR += static_cast<double>(l * r);
                postWidthSumSq += 0.5 * static_cast<double>(l * l + r * r);

                // 7. AI 3D Front-to-Back Depth
                const float depth = depthSmoothed.getNextValue();
                if (depth > 0.01f)
                {
                    if (depth > 0.15f)
                        airShelf.processStereo(l, r);
                    if (applyReverb && revL != nullptr && revR != nullptr)
                    {
                        const float revWet = depth * 0.24f;
                        l += revL[i] * revWet;
                        r += revR[i] * revWet;
                    }
                }

                // 8. Constant-Power Stereo Panner + BPM-Synced AI Motion + Bass Mono Crossover
                const float basePan = panSmoothed.getNextValue();
                const float motionDepth = motionDepthSmoothed.getNextValue();
                const float autoGain = autoGainSmoothed.getNextValue();

                const float lfoMod = (motionDepth > 0.0005f)
                    ? static_cast<float>(std::sin(lfoPhaseRad + userPhaseOffsetRad)) * motionDepth
                    : 0.0f;
                lfoPhaseRad += phaseInc;
                if (lfoPhaseRad >= kTwoPi)
                    lfoPhaseRad -= kTwoPi;

                const float pan = std::clamp(basePan + lfoMod, -1.0f, 1.0f);
                lastInstantPan = pan;

                const float angle = (pan + 1.0f) * 0.5f * kHalfPi;
                const float gainL = std::cos(angle) * kSqrt2;
                const float gainR = std::sin(angle) * kSqrt2;

                const float absPan = std::abs(pan);
                const float crossFeed = 0.32f * absPan;
                const float monoFeed = 0.5f * (l + r);

                if (bassMonoEnabled)
                {
                    const float lowL = lowPass.processSample(0, l);
                    const float lowR = lowPass.processSample(1, r);
                    const float lowMono = 0.5f * (lowL + lowR);

                    const float highL = highPass.processSample(0, l);
                    const float highR = highPass.processSample(1, r);
                    const float highMono = 0.5f * (highL + highR);

                    const float srcL = highL * (1.0f - crossFeed) + highMono * crossFeed;
                    const float srcR = highR * (1.0f - crossFeed) + highMono * crossFeed;

                    wetL = lowMono + srcL * gainL;
                    wetR = lowMono + srcR * gainR;
                }
                else
                {
                    const float srcL = l * (1.0f - crossFeed) + monoFeed * crossFeed;
                    const float srcR = r * (1.0f - crossFeed) + monoFeed * crossFeed;

                    wetL = srcL * gainL;
                    wetR = srcR * gainR;
                }

                wetL *= autoGain;
                wetR *= autoGain;

                // 8b. AI BPM-Synced Ducking Stereo Delay (ear candy that ducks while dry note plays)
                if (targetDelayMix > 0.005f)
                {
                    const int rPosL = (pingPongWritePos - dlySamplesL + pingPongBufLen) % pingPongBufLen;
                    const int rPosR = (pingPongWritePos - dlySamplesR + pingPongBufLen) % pingPongBufLen;
                    const float tapL = ppBufL[rPosL];
                    const float tapR = ppBufR[rPosR];

                    // Warm low-pass damping in feedback loop (sample-rate normalized)
                    delayLpL += delayLpCoeff * (tapL - delayLpL);
                    delayLpR += delayLpCoeff * (tapR - delayLpR);

                    // Ping-pong cross-feedback (v31.6: high-pass input above 260 Hz so sub-bass never recirculates)
                    float dInL = wetL;
                    float dInR = wetR;
                    delayInHpf.processStereo(dInL, dInR);
                    const float fbScale = 0.34f * (1.0f - 0.35f * targetLeadEnv);
                    ppBufL[pingPongWritePos] = dInL + delayLpR * fbScale;
                    ppBufR[pingPongWritePos] = dInR + delayLpL * fbScale;
                    pingPongWritePos = (pingPongWritePos + 1) % pingPongBufLen;

                    // Duck wet delay whenever dry signal or Lead Vocal is loud
                    const float dryDet = std::max(std::abs(wetL), std::abs(wetR));
                    delayDuckEnv += ((dryDet > delayDuckEnv) ? scAttackCoeff : scReleaseCoeff) * (dryDet - delayDuckEnv);
                    const float duck = 1.0f / (1.0f + delayDuckEnv * 5.5f + targetLeadEnv * 3.5f);

                    // v9.0/v30.2 Contrast-Panned Space: pan wet echo opposite dry track + 260 Hz HPF on delay return
                    const float cAngle = (contrastSpacePan + 1.0f) * 0.5f * kHalfPi;
                    const float cGainL = std::cos(cAngle) * kSqrt2;
                    const float cGainR = std::sin(cAngle) * kSqrt2;
                    float dOutL = delayLpL;
                    float dOutR = delayLpR;
                    delayWetHpf.processStereo(dOutL, dOutR);
                    wetL += dOutL * targetDelayMix * duck * cGainL;
                    wetR += dOutR * targetDelayMix * duck * cGainR;
                }

                // 8c. AI Dynamic Ducking Hall Reverb + v44.0 "Abbey Road" Mid-Ducked / Side-Lush Vocal Reverb
                if (applyHallVerb && hallL != nullptr && hallR != nullptr)
                {
                    const float dryDet = std::max(std::abs(wetL), std::abs(wetR));
                    hallDuckEnv += ((dryDet > hallDuckEnv) ? scAttackCoeff : scReleaseCoeff) * (dryDet - hallDuckEnv);
                    const float kickDuck = 1.0f / (1.0f + lastKickEnvForVerb * 3.5f);

                    float hL = hallL[i];
                    float hR = hallR[i];
                    if (hallPreDelayLen >= 256)
                    {
                        // v29.7/v67.0 BPM-synced 1/32nd-note pre-delay (18..55 ms; 32 ms floor on VocalLead)
                        float* pdL = hallPreDelayBuf.getWritePointer(0);
                        float* pdR = hallPreDelayBuf.getWritePointer(1);
                        pdL[hallPdWritePos] = hL;
                        pdR[hallPdWritePos] = hR;
                        const double minPd = vocalPreDelayFloorActive ? 0.032 : 0.006;
                        const float d01 = std::clamp(depthSmoothed.getCurrentValue(), 0.0f, 1.0f);
                        const double depthPd = 0.028 - static_cast<double>(d01) * 0.022;
                        const double pdSec = std::clamp(depthPd, minPd, 0.055);
                        const int pdSamp = std::clamp(static_cast<int>(pdSec * currentSampleRate), 64, hallPreDelayLen - 2);
                        const int rPos = (hallPdWritePos - pdSamp + hallPreDelayLen) % hallPreDelayLen;
                        hL = pdL[rPos];
                        hR = pdR[rPos];
                        hallPdWritePos = (hallPdWritePos + 1) % hallPreDelayLen;
                    }
                    spaceLowLpL += spaceLowLpCoeff * (hL - spaceLowLpL);
                    spaceLowLpR += spaceLowLpCoeff * (hR - spaceLowLpR);
                    const float vLowMono = 0.5f * (spaceLowLpL + spaceLowLpR);
                    const float vHiL = hL - spaceLowLpL;
                    const float vHiR = hR - spaceLowLpR;

                    // Strongly duck Mid & Side reverb behind dry vocals/leads while keeping tails lush in gaps!
                    const float midDuck  = 1.0f / (1.0f + hallDuckEnv * 7.5f + targetLeadEnv * 5.0f);
                    const float sideDuck = 1.0f / (1.0f + hallDuckEnv * 1.6f + targetLeadEnv * 2.5f);
                    const float vMid  = 0.5f * (vHiL + vHiR) * midDuck;
                    const float vSide = 0.5f * (vHiL - vHiR) * sideDuck;
                    const float mDuckedHiL = vMid + vSide;
                    const float mDuckedHiR = vMid - vSide;

                    const float cAngle = (contrastSpacePan + 1.0f) * 0.5f * kHalfPi;
                    const float cGainL = std::cos(cAngle) * kSqrt2;
                    const float cGainR = std::sin(cAngle) * kSqrt2;

                    wetL += (vLowMono * midDuck + mDuckedHiL * cGainL) * targetHallVerbMix * kickDuck;
                    wetR += (vLowMono * midDuck + mDuckedHiR * cGainR) * targetHallVerbMix * kickDuck;
                }
            }

            // Track dry vs wet RMS for honest Loudness-Matched Bypass & Delta Listen
            const float dryPow = 0.5f * (dryL * dryL + dryR * dryR);
            const float wetPow = 0.5f * (wetL * wetL + wetR * wetR);
            dryRmsEnv += rmsTrack * (dryPow - dryRmsEnv);
            wetRmsEnv += rmsTrack * (wetPow - wetRmsEnv);

            const float byp = bypassMixSmoothed.getNextValue();
            const float dlt = deltaMixSmoothed.getNextValue();
            const float effMix = (masterBusMode && proCleanMix) ? 1.0f : mix;

            // v43.0: Coherent All-Pass Phase-Aligned Dry Reference (eliminates LR4 crossover phase cancellation!)
            float phaseDryL = dryL;
            float phaseDryR = dryR;
            if (!levelPanOnly && ((masterBusMode && linearPhaseMasterMode) || (!masterBusMode && linearPhaseChannelMode)))
            {
                // Keep Linear-Phase dry delay buffer continuously warm across Master & Channel modes
                linFirDryBufL[static_cast<size_t>(linFirDryPos)] = phaseDryL;
                linFirDryBufR[static_cast<size_t>(linFirDryPos)] = phaseDryR;
                const int rd = (linFirDryPos - kLinFirCenter + (kLinFirCenter + 1)) % (kLinFirCenter + 1);
                phaseDryL = linFirDryBufL[static_cast<size_t>(rd)];
                phaseDryR = linFirDryBufR[static_cast<size_t>(rd)];
                linFirDryPos = (linFirDryPos + 1) % (kLinFirCenter + 1);
            }
            if (chLaSamples > 0 && dynLaD0 != nullptr && dynLaD1 != nullptr)
            {
                dynLaD0[dynDryLaPos] = phaseDryL;
                dynLaD1[dynDryLaPos] = phaseDryR;
                const int rd = (dynDryLaPos - chLaSamples + dynLaBufLen) % dynLaBufLen;
                phaseDryL = dynLaD0[rd];
                phaseDryR = dynLaD1[rd];
                dynDryLaPos = (dynDryLaPos + 1) % dynLaBufLen;
            }
            if (!levelPanOnly && (effMix < 0.999f || dlt > 0.001f || byp > 0.001f))
            {
                if (masterBusMode)
                {
                    if (!linearPhaseMasterMode)
                    {
                        if (bassMonoEnabled)
                        {
                            phaseDryL = dryApBassMono.processSample(0, phaseDryL);
                            phaseDryR = dryApBassMono.processSample(1, phaseDryR);
                        }
                        if (proCleanMix)
                        {
                            phaseDryL = dryApMaster90.processSample(0, phaseDryL);
                            phaseDryR = dryApMaster90.processSample(1, phaseDryR);
                        }
                    }
                }
                else
                {
                    if (subOnlySidechainActive && proCleanMix)
                    {
                        phaseDryL = dryApSc120.processSample(0, phaseDryL);
                        phaseDryR = dryApSc120.processSample(1, phaseDryR);
                    }
                    const float curW = widthSmoothed.getCurrentValue();
                    if (std::abs(curW - 1.0f) > 0.005f || std::abs(targetWidthHigh - targetWidthMid) > 0.02f)
                    {
                        phaseDryL = dryApImg2500.processSample(0, dryApImg200.processSample(0, phaseDryL));
                        phaseDryR = dryApImg2500.processSample(1, dryApImg200.processSample(1, phaseDryR));
                    }
                    if (bassMonoEnabled)
                    {
                        phaseDryL = dryApBassMono.processSample(0, phaseDryL);
                        phaseDryR = dryApBassMono.processSample(1, phaseDryR);
                    }
                }
            }

            const float processedL = phaseDryL + effMix * (wetL - phaseDryL);
            const float processedR = phaseDryR + effMix * (wetR - phaseDryR);
            float outL = processedL;
            float outR = processedR;
            const float matchGain = std::clamp(std::sqrt((wetRmsEnv + 1e-7f) / (dryRmsEnv + 1e-7f)), 0.45f, 2.2f);
            if (byp > 0.001f)
            {
                outL = processedL + byp * (phaseDryL * matchGain - processedL);
                outR = processedR + byp * (phaseDryR * matchGain - processedR);
            }
            if (dlt > 0.001f)
            {
                const float diffL = processedL - phaseDryL * matchGain;
                const float diffR = processedR - phaseDryR * matchGain;
                outL = outL + dlt * (diffL - outL);
                outR = outR + dlt * (diffR - outR);
            }

            // v55.0: Dead-Air Auto-Muter retired (StudioCleaner handles floor rumble without chopping reverb tails)

            // 8c. v14.3/v30.5/v46.0 Automatic -6.0 dBFS Mixing Headroom Guard (linear envelope leveling + clean safety lip)
            if (mixHeadroomEnabled && !aiBypassed)
            {
                constexpr float kHeadroomCeil = 0.501187f; // Exact -6.0 dBFS
                constexpr float kHeadroomKnee = 0.495000f; // Pure linear below -6.1 dBFS, emergency safety lip above
                const float pk = std::max(std::abs(outL), std::abs(outR));
                headroomEnv += ((pk > headroomEnv) ? hrAttCoeff : hrRelCoeff) * (pk - headroomEnv);
                if (headroomEnv > kHeadroomCeil)
                {
                    const float g = kHeadroomCeil / headroomEnv;
                    outL *= g;
                    outR *= g;
                }
                auto capHeadroom = [](float x, float& prev) noexcept -> float {
                    const float ax = std::abs(x);
                    if (ax <= kHeadroomKnee)
                    {
                        adaaTanh(0.0f, prev);
                        return x;
                    }
                    const float excess = (ax - kHeadroomKnee) / (kHeadroomCeil - kHeadroomKnee);
                    const float t = adaaTanh(excess, prev);
                    const float shaped = kHeadroomKnee + (kHeadroomCeil - kHeadroomKnee) * t;
                    return (x >= 0.0f) ? shaped : -shaped;
                };
                outL = capHeadroom(outL, hrAdaaPrevL);
                outR = capHeadroom(outR, hrAdaaPrevR);
            }
            else if (!masterBusMode && !aiBypassed && !levelPanOnly)
            {
                // v80.0: Per-channel -1.0 dBFS ADAA soft-safety guard (100% linear below -1.0 dBFS)
                auto capCh = [](float x, float& prev) noexcept -> float {
                    constexpr float kChKnee = 0.89125f; // -1.0 dBFS
                    constexpr float kChCeil = 0.98855f; // -0.1 dBFS
                    const float ax = std::abs(x);
                    if (ax <= kChKnee)
                    {
                        adaaTanh(0.0f, prev);
                        return x;
                    }
                    const float excess = (ax - kChKnee) / (kChCeil - kChKnee);
                    const float shaped = kChKnee + (kChCeil - kChKnee) * adaaTanh(excess, prev);
                    return (x >= 0.0f) ? shaped : -shaped;
                };
                outL = capCh(outL, chClipAdaaPrevL);
                outR = capCh(outR, chClipAdaaPrevR);
            }

            // v53.0: Per-channel soft-clipper retired so channel transients stay intact; Master Bus limits safely

            left[i] = outL;
            right[i] = outR;
        }

        if (!masterBusMode)
        {
            lastSidechainGrDb = 20.0f * std::log10(std::max(sidechainGain, 0.05f));
            // v29.3: Post-Widening Mono-Compatibility Guard (keeps correlation >= +0.25)
            if (proCleanMix && postWidthSumSq > 1e-5)
            {
                const float corr = static_cast<float>(postWidthSumLR / (postWidthSumSq + 1e-7));
                const float tgtW = (corr < 0.25f) ? std::clamp(0.55f + corr * 1.4f, 0.45f, 1.0f) : 1.0f;
                monoSafeWidthScale += 0.15f * (tgtW - monoSafeWidthScale);
            }
        }
        else if (masterScratch.getNumSamples() >= numSamples)
        {
            // v47.0: Always traverse oversampler + lookahead FIFO on Master Bus so Matched Bypass keeps exact PDC latency
            masterScratch.copyFrom(0, 0, left, numSamples);
            masterScratch.copyFrom(1, 0, right, numSamples);
            juce::dsp::AudioBlock<float> baseBlock(masterScratch.getArrayOfWritePointers(), 2, static_cast<size_t>(numSamples));
            auto& activeOs = offlineRenderMode ? masterOversampler4x : masterOversampler;
            const double osMult = offlineRenderMode ? 4.0 : 2.0;
            auto osBlock = activeOs.processSamplesUp(baseBlock);

            const size_t osLen = osBlock.getNumSamples();
            float* osL = osBlock.getChannelPointer(0);
            float* osR = osBlock.getChannelPointer(1);
            const float osSr = static_cast<float>(currentSampleRate * osMult);
            const float limRelSec = autoMasterActive
                ? autoMasterLimRelSec
                : ((limiterCharacter == 0) ? 0.025f : ((limiterCharacter == 1) ? 0.040f : 0.060f));
            const float limRel = 1.0f - std::exp(-1.0f / (limRelSec * osSr));
            const float limAtt = 1.0f - std::exp(-1.0f / (0.0005f * osSr));
            const float limSlowAtt = 1.0f - std::exp(-1.0f / (0.012f * osSr));
            const float limSlowRel = 1.0f - std::exp(-1.0f / (0.115f * osSr));
            const float baseCeiling = mixHeadroomEnabled
                ? 0.501187f
                : (autoMasterActive ? autoMasterLimCeilLin : 0.891f);
            const float ceiling = finisherOn ? std::min(baseCeiling, finisherCeilLin) : baseCeiling;
            const int laSamples = (proCleanMix && tpLookaheadBuf.getNumSamples() > 32)
                ? std::clamp(static_cast<int>(0.0015f * osSr), 16, tpLookaheadLen - 2)
                : 0;
            float* laL = tpLookaheadBuf.getWritePointer(0);
            float* laR = tpLookaheadBuf.getWritePointer(1);
            const bool pureBypassOut = aiBypassed && !bypassMixSmoothed.isSmoothing() && bypassMixSmoothed.getCurrentValue() >= 0.999f;

            if (pureBypassOut)
            {
                tpLimEnv = 0.0f;
                tpLimSlowEnv = 0.0f;
                tpHoldSamples = 0;
                lastMasterLimiterGrDb = 0.0f;
                if (laSamples > 0)
                {
                    for (size_t s = 0; s < osLen; ++s)
                    {
                        laL[tpLaWritePos] = osL[s];
                        laR[tpLaWritePos] = osR[s];
                        const int rPos = (tpLaWritePos - laSamples + tpLookaheadLen) % tpLookaheadLen;
                        osL[s] = laL[rPos];
                        osR[s] = laR[rPos];
                        tpLaWritePos = (tpLaWritePos + 1) % tpLookaheadLen;
                    }
                }
            }
            else
            {
                float minLimGain = 1.0f;
                const float kneeStart = ceiling * (autoMasterActive ? autoMasterLimKneeRatio : 0.84f);
                // v81.0: Sub-weighted adaptive limiter release (slower on sub-heavy drops, faster on mid breaks)
                const float subLimBias = std::clamp(0.80f + 0.55f * (subGlueEnv / std::max(subGlueEnv + midGlueEnv, 1e-4f)), 0.80f, 1.35f);
                const float effLimRelBase = limRel / subLimBias;
                for (size_t s = 0; s < osLen; ++s)
                {
                    float sl = osL[s];
                    float srVal = osR[s];
                    float kGain = 1.0f;
                    // v73.0: 4x/2x Oversampled Soft-Knee Crest Rounder (-1.5 dB below ceiling) before brickwall limiter
                    if (autoMasterActive)
                    {
                        const float osPk = std::max(std::abs(sl), std::abs(srVal));
                        if (osPk > kneeStart && osPk > 1e-6f)
                        {
                            const float head = std::max(ceiling - kneeStart, 1e-4f);
                            const float softPk = kneeStart + head * std::tanh((osPk - kneeStart) / head);
                            kGain = softPk / osPk;
                            sl *= kGain;
                            srVal *= kGain;
                        }
                    }
                    if (laSamples > 0)
                    {
                        // v29.2/v31.0/v31.6: 1.5 ms lookahead True-Peak Limiter with dual-stage release & zero-overshoot guard
                        laL[tpLaWritePos] = sl;
                        laR[tpLaWritePos] = srVal;
                        const float pk = std::max(std::abs(sl), std::abs(srVal));
                        if (pk >= tpLimEnv)
                        {
                            tpLimEnv += limAtt * (pk - tpLimEnv);
                            tpHoldSamples = laSamples;
                        }
                        else if (tpHoldSamples > 0)
                        {
                            --tpHoldSamples;
                        }
                        else
                        {
                            // v55.0/v81.0: Program & Sub-Dependent Release
                            const float crestRatio = tpLimEnv / std::max(tpLimSlowEnv, 1e-4f);
                            const float effRel = (crestRatio > 1.35f) ? std::min(0.25f, effLimRelBase * 2.2f) : effLimRelBase;
                            tpLimEnv += effRel * (pk - tpLimEnv);
                        }
                        tpLimSlowEnv += ((pk > tpLimSlowEnv) ? limSlowAtt : limSlowRel) * (pk - tpLimSlowEnv);

                        const int rPos = (tpLaWritePos - laSamples + tpLookaheadLen) % tpLookaheadLen;
                        const float effLimEnv = std::max(tpLimEnv, tpLimSlowEnv);
                        float g = (effLimEnv > ceiling) ? (ceiling / effLimEnv) : 1.0f;
                        const float delayedPk = std::max(std::abs(laL[rPos]), std::abs(laR[rPos]));
                        if (delayedPk * g > ceiling && delayedPk > 1e-6f)
                            g = ceiling / delayedPk;
                        minLimGain = std::min(minLimGain, g * kGain);
                        sl = laL[rPos] * g;
                        srVal = laR[rPos] * g;
                        tpLaWritePos = (tpLaWritePos + 1) % tpLookaheadLen;
                    }
                    else
                    {
                        const float pk = std::max(std::abs(sl), std::abs(srVal));
                        if (pk > tpLimEnv)
                            tpLimEnv = pk;
                        else
                            tpLimEnv += effLimRelBase * (pk - tpLimEnv);

                        const float g = (tpLimEnv > ceiling) ? (ceiling / tpLimEnv) : 1.0f;
                        minLimGain = std::min(minLimGain, g * kGain);
                        sl *= g;
                        srVal *= g;
                    }
                    osL[s] = std::clamp(sl, -ceiling, ceiling);
                    osR[s] = std::clamp(srVal, -ceiling, ceiling);
                }
                lastMasterLimiterGrDb = 20.0f * std::log10(std::max(minLimGain, 0.05f));
                const float tgtBackoff = (autoMasterActive && lastMasterLimiterGrDb < -5.5f)
                    ? std::clamp(1.0f + (lastMasterLimiterGrDb + 5.5f) * 0.04f, 0.84f, 1.0f)
                    : 1.0f;
                overLimitBackoffGain += blockSlewCoeff(0.08f) * (tgtBackoff - overLimitBackoffGain);
            }

            activeOs.processSamplesDown(baseBlock);
            const float* downL = masterScratch.getReadPointer(0);
            const float* downR = masterScratch.getReadPointer(1);
            if (pureBypassOut)
            {
                for (int i = 0; i < numSamples; ++i)
                {
                    left[i]  = downL[i];
                    right[i] = downR[i];
                }
            }
            else
            {
                for (int i = 0; i < numSamples; ++i)
                {
                    left[i]  = std::clamp(downL[i], -ceiling, ceiling);
                    right[i] = std::clamp(downR[i], -ceiling, ceiling);
                }
            }
        }

        // v46.0: Post-Limiter Monitoring Section (Translation EQ + Mono Check + Crossfeed — NEVER baked into offline renders or active during AI Bypass!)
        if (!offlineRenderMode && !aiBypassed)
        {
            if (currentMonitorMode > 0)
            {
                for (int i = 0; i < numSamples; ++i)
                {
                    float ml = left[i];
                    float mr = right[i];
                    monFilter1.processStereo(ml, mr);
                    monFilter2.processStereo(ml, mr);
                    if (currentMonitorMode == 2) // Phone Speaker mono sum
                    {
                        const float m = 0.5f * (ml + mr);
                        ml = m;
                        mr = m;
                    }
                    left[i] = ml;
                    right[i] = mr;
                }
            }

            if (monoCheckEnabled)
            {
                for (int i = 0; i < numSamples; ++i)
                {
                    const float clubMono = 0.5f * (left[i] + right[i]);
                    left[i] = clubMono;
                    right[i] = clubMono;
                }
            }
        }

        // v45.0: Post-Limiter Headphone Crossfeed & Virtual Nearfield Monitors (NEVER printed into offline bounces or active during AI Bypass!)
        if (headphoneCrossfeedEnabled && headphoneCrossfeedAmt > 0.01f && !offlineRenderMode && !monoCheckEnabled && !aiBypassed)
        {
            const float cfFeed = 0.28f * headphoneCrossfeedAmt;
            const float dryKeep = 1.0f - 0.12f * headphoneCrossfeedAmt;
            for (int i = 0; i < numSamples; ++i)
            {
                const float inL = left[i];
                const float inR = right[i];
                crossfeedBufL[static_cast<size_t>(crossfeedWritePos)] = inL;
                crossfeedBufR[static_cast<size_t>(crossfeedWritePos)] = inR;
                const int rd = (crossfeedWritePos - crossfeedDelaySamples + kCrossfeedBufLen) % kCrossfeedBufLen;
                crossfeedLpL += crossfeedLpCoeff * (crossfeedBufL[static_cast<size_t>(rd)] - crossfeedLpL);
                crossfeedLpR += crossfeedLpCoeff * (crossfeedBufR[static_cast<size_t>(rd)] - crossfeedLpR);
                left[i]  = inL * dryKeep + crossfeedLpR * cfFeed;
                right[i] = inR * dryKeep + crossfeedLpL * cfFeed;
                crossfeedWritePos = (crossfeedWritePos + 1) % kCrossfeedBufLen;
            }
        }
    }

private:
    double currentSampleRate = 44100.0;
    double lastRampSec = 0.28;
    float lastCutoffHz = 140.0f;
    bool bassMonoEnabled = true;
    bool monoCheckEnabled = false;
    bool masterBusMode = false;
    bool aiBypassed = false;
    bool phaseInvert = false;
    float phaseDelaySamples = 0.0f;
    float masterMakeupLinear = 1.0f;
    float targetDelayMix = 0.0f;
    float targetTighten = 0.0f;

    int phaseDelayBufLen = 512;
    int phaseDelayWritePos = 0;
    juce::AudioBuffer<float> phaseDelayBuf;

    int pingPongBufLen = 4096;
    int pingPongWritePos = 0;
    juce::AudioBuffer<float> pingPongBuf;
    float delayLpL = 0.0f;
    float delayLpR = 0.0f;
    float delayDuckEnv = 0.0f;
    float tightenEnv = 0.0f;
    float dryRmsEnv = 0.01f;
    float wetRmsEnv = 0.01f;

    // v5.0 state
    bool midOnlyUnmask = false;
    float targetDeEss = 0.0f;
    float targetHallVerbMix = 0.0f;
    float lastKickEnvForVerb = 0.0f;
    int currentMonitorMode = 0;

    float sibHpL = 0.0f, sibHpR = 0.0f;
    float sibEnv = 0.001f, broadEnv = 0.001f;
    float hallDuckEnv = 0.0f;

    juce::dsp::LinkwitzRileyFilter<float> imgLowAp;
    StereoBiquad delayWetHpf {};
    float delayLpCoeff = 0.35f;
    HadamardFdnReverb hallReverb;
    juce::AudioBuffer<float> hallReverbScratch;
    StereoBiquad monFilter1 {};
    StereoBiquad monFilter2 {};

    double currentBpm = 128.0;
    float currentBeatsPerCycle = 4.0f;
    double userPhaseOffsetRad = 0.0;
    double lfoPhaseRad = 0.0;
    float lastInstantPan = 0.0f;

    float sidechainTargetGain = 1.0f;
    float sidechainGain = 1.0f;
    float lastSidechainGrDb = 0.0f;

    float targetTransientDrive = 0.0f;
    float targetTransientBrightDb = 0.0f;
    float targetTonalBodyTiltDb = 0.0f;
    float ttSplitLpL = 0.0f;
    float ttSplitLpR = 0.0f;
    float ttFastEnv = 0.0f;
    float ttSlowEnv = 0.0f;
    std::array<StereoBiquad, 2> humNotch {};
    StereoBiquad roomModeNotch {};
    float humTargetHz = 0.0f;
    float smoothedHumDipDb = 0.0f;
    float roomModeTargetHz = 0.0f;
    float smoothedRoomModeDipDb = 0.0f;
    float targetSatDrive = 0.0f;
    int targetSatStyle = 1;
    float fastEnv = 0.0f;
    float slowEnv = 0.0f;
    float glueEnv = 0.0f;
    float airHpStateL = 0.0f;
    float airHpStateR = 0.0f;

    std::array<float, 4> smoothedEqDb { 0.0f, 0.0f, 0.0f, 0.0f };
    float smoothedResDipDb = 0.0f;
    std::array<StereoBiquad, 4> unmaskEq {};
    StereoBiquad resonanceNotch {};
    StereoBiquad airShelf {};

    juce::dsp::LinkwitzRileyFilter<float> lowPass;
    juce::dsp::LinkwitzRileyFilter<float> highPass;
    bool vocalPreDelayFloorActive = false;
    float lastDeEssFreqHz = 6500.0f;

    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> panSmoothed;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> widthSmoothed;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> depthSmoothed;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> autoGainSmoothed;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> mixSmoothed;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> motionDepthSmoothed;

    // v6.0 state
    float autoHpfCutoffHz = 0.0f;
    float targetWidthLow = 0.25f;
    float targetWidthMid = 1.0f;
    float targetWidthHigh = 1.2f;
    int limiterCharacter = 0;
    float tpLimEnv = 0.0f;
    StereoBiquad autoHpf {};
    StereoBiquad autoHpf2 {};
    juce::dsp::LinkwitzRileyFilter<float> imgLowLp;
    juce::dsp::LinkwitzRileyFilter<float> imgLowHp;
    juce::dsp::LinkwitzRileyFilter<float> imgHighLp;
    juce::dsp::LinkwitzRileyFilter<float> imgHighHp;
    juce::dsp::Oversampling<float> masterOversampler { 2, 1, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR };
    juce::dsp::Oversampling<float> masterOversampler4x { 2, 2, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR, true };
    bool offlineRenderMode = false;
    juce::AudioBuffer<float> masterScratch;

    // v7.0 state
    float airLiftGainDb = 0.0f;
    float customScReleaseMs = 0.0f;
    float scCrestScale = 1.0f;
    bool inLinkedMultiTrackMix = false;

    // v8.0 state
    float smoothedMudDipDb = 0.0f;
    float targetParallelCrush = 0.0f;
    float nyCrushEnv = 0.01f;

    // v9.0 / v11.0 state
    float contrastSpacePan = 0.0f;
    bool stemRemixEnabled = false;
    GenreProfile stemGenre = GenreProfile::TechnoHouse;
    float stemRescueStrength = 0.75f;
    bool stemPhaseGuard = true;
    std::array<float, 4> stemUserTrimDb { 0.0f, 0.0f, 0.0f, 0.0f };
    float dcPrevInL = 0.0f, dcPrevOutL = 0.0f, dcPrevInR = 0.0f, dcPrevOutR = 0.0f;
    float spaceLowLpL = 0.0f, spaceLowLpR = 0.0f;
    StemRemixEngine stemEngine;

    // v12.0 Intelligent AI 6-Band Pocket EQ + Adaptive Channel Compressor state
    std::array<StereoBiquad, 6> aiEq6 {};
    std::array<float, 6> smoothedAiEq6Db { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float aiCompThreshDb = -18.0f;
    float aiCompRatio = 2.5f;
    float aiCompAttackCoeff = 0.002f;
    float aiCompReleaseCoeff = 0.0003f;
    float aiCompMakeupLin = 1.0f;
    float aiCompMix = 0.0f;
    float aiCompEnvDb = -60.0f;
    float lastAiCompGrDb = 0.0f;

    // v13.0 Pro Studio Shaper state
    StudioConsoleFlavor studioFlavor = StudioConsoleFlavor::AutoAI;
    float smoothedPultecBoostDb = 0.0f;
    float smoothedPultecDipDb = 0.0f;
    float smoothedMaagAirDb = 0.0f;
    float studioConsoleDrive = 0.0f;
    float studioTapeGlue = 0.0f;
    float tapeLpL = 0.0f, tapeLpR = 0.0f;
    float neveDcL = 0.0f, neveDcR = 0.0f;

    // v14.0 Zero-Knowledge Studio Suite state
    float studioCleanerAmt = 0.0f;
    bool vocalDePlosiveActive = false;
    bool inputDeClipEnabled = true;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> inputTrimSmoothed;
    float noiseGateEnv = 0.001f;
    float plosiveLpL = 0.0f, plosiveLpR = 0.0f;
    float plosiveLowEnv = 0.001f, plosiveMidEnv = 0.001f;
    float breathHpL = 0.0f, breathHpR = 0.0f;
    float breathHiEnv = 0.001f;

    // v14.1 AI Automatic Note Clash Fixer state (Surgical 3-Harmonic EQ Notch)
    std::array<StereoBiquad, 3> noteClashNotch {};
    float smoothedClashNotchDb = 0.0f;
    float noteClashNotchHz = 0.0f;

    // v14.3 Automatic -6 dBFS Mixing Headroom Guard state
    bool mixHeadroomEnabled = true;
    float headroomEnv = 0.0f;

    // v15.0 Spotlight Fader Rider + Dynamic Proximity De-Boomer state
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> spotlightSmoothed;
    float proximityDeBoomAmt = 0.0f;
    float boomLp250L = 0.0f, boomLp250R = 0.0f;
    float boomLp100L = 0.0f, boomLp100R = 0.0f;
    float boomEnv = 0.001f, boomMidEnv = 0.001f;

    // v16.0 Master M/S Finishing EQ + Dead-Air Auto-Muter state
    StereoBiquad masterMidMudEq {};
    StereoBiquad masterSideAirEq {};
    float smoothedMasterMidCutDb = 0.0f;
    float smoothedMasterSideAirDb = 0.0f;

    // v71.0 AI Automatic Master (4-Band EQ + 3-Band MB Comp + Limiter)
    bool autoMasterActive = false;
    bool autoMasterMatchBypass = false;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> autoMasterMixSmoothed;
    float autoMasterInputTrimLin = 1.0f;
    float autoMasterLrBalL = 1.0f, autoMasterLrBalR = 1.0f;
    StereoBiquad masterAutoSubEq {}, masterAutoMudEq {}, masterAutoMudSideEq {}, masterAutoNasalEq {}, masterAutoPresEq {}, masterAutoBiteEq {}, masterAutoAirEq {}, masterAutoAirSideEq {}, masterSibEq {}, masterSibSideEq {};
    float autoMasterNasalDb = 0.0f, autoMasterBiteDb = 0.0f;
    float autoMasterSecDriveLin = 1.0f, autoMasterSecWidthScale = 1.0f, autoMasterLufsServoLin = 1.0f;
    float leadPocketCenterHz = 1800.0f;
    StereoBiquad masterAutoSubHpf {}, masterSideLowCutEq {}, masterDynPresMidEq {}, masterDynPresSideEq {}, masterDynMudMidEq {};
    float masterDynMudLpM = 0.0f, masterDynMudEnv = 0.0f, masterDynMudDb = 0.0f;
    float masterDynPresLp2kM = 0.0f, masterDynPresLp2kS = 0.0f, masterDynPresLp4kM = 0.0f, masterDynPresLp4kS = 0.0f;
    float masterDynPresEnv = 0.0f, masterDynPresSideEnv = 0.0f, masterDynPresDb = 0.0f, masterDynPresSideDb = 0.0f;
    float autoMasterSubDb = 0.0f, autoMasterMudDb = 0.0f, autoMasterPresDb = 0.0f, autoMasterAirDb = 0.0f;
    float autoMasterSubLin = 1.0f, autoMasterAirLin = 1.0f;
    float autoMasterMidSideWidth = 1.0f;
    float masterTransFastEnv = 0.001f, masterTransSlowEnv = 0.001f;
    float subGlueSlowEnv = 0.0f, midGlueSlowEnv = 0.0f, highGlueSlowEnv = 0.0f;
    std::array<float, 3> lastMbGrDb {};
    float masterWidthLowLpL = 0.0f, masterWidthLowLpR = 0.0f, masterWidthLowLpCoeff = 0.05f;
    float masterNoiseFloorGain = 1.0f;
    float autoMasterTapeWarmth = 0.0f;
    float masterTapeAdaaPrevL = 0.0f, masterTapeAdaaPrevR = 0.0f;
    float chClipAdaaPrevL = 0.0f, chClipAdaaPrevR = 0.0f;
    float autoMasterSubHpfHz = 26.0f, autoMasterSideLowCutHz = 0.0f;
    float masterSibHpMid = 0.0f, masterSibHpSide = 0.0f, masterSibEnv = 0.0f, masterSibSideEnv = 0.0f, masterSibDb = 0.0f, masterSibSideDb = 0.0f;
    float lastMasterLimiterGrDb = 0.0f;
    float overLimitBackoffGain = 1.0f;
    float autoMasterLimKneeRatio = 0.84f;
    float hiCorrXY = 0.0f, hiCorrXX = 0.0f, hiCorrYY = 0.0f, hiSideGuardGain = 1.0f;
    float autoMbLowThresh = 0.36f, autoMbMidThresh = 0.46f, autoMbHighThresh = 0.35f;
    float autoMbLowExp = -0.44f, autoMbMidExp = -0.375f, autoMbHighExp = -0.333f;
    float autoMbLowMakeupLin = 1.0f, autoMbMidMakeupLin = 1.0f, autoMbHighMakeupLin = 1.0f;
    float autoMasterLimDriveLin = 1.0f;
    float autoMasterLimCeilLin = 0.89125f;
    float autoMasterLimRelSec = 0.040f;

    // v17.0 Sub-Only Sidechain state
    bool subOnlySidechainActive = false;
    float scLowLpL = 0.0f, scLowLpR = 0.0f;

    // v18.0 Unified Room state + v60.0 Transient-Preserving De-Harsh Envelopes
    float deHarshFastEnv = 0.01f, deHarshSlowEnv = 0.01f;
    int currentUnifiedRoom = 1;

    // Freeze-stable state
    bool freezeStable = false;
    bool finisherOn = false;
    float glueThresh = 0.42f;
    float glueExp = -0.45f;
    float finisherCeilLin = 0.891f;
    float finisherGain = 1.0f;

    // v29.1 Pro Clean Mix state (24dB HPF + Master Anti-Buildup + Clean True-Peak)
    bool proCleanMix = true;
    StereoBiquad masterCleanMudEq {};
    StereoBiquad masterCleanGlareEq {};
    float masterCleanMudDb = 0.0f;
    float masterCleanGlareDb = 0.0f;
    float masterCleanLowLpL = 0.0f, masterCleanLowLpR = 0.0f;
    float masterCleanHiHpL = 0.0f, masterCleanHiHpR = 0.0f;
    float masterCleanLowEnv = 0.001f, masterCleanHiEnv = 0.001f, masterCleanBroadEnv = 0.001f;

    // v29.2 Side HPF + Dynamic 1-4kHz Lead Pocket + 1.5ms Lookahead Limiter state
    StereoBiquad sideHpf {};
    StereoBiquad leadPocketEq {};
    float leadPocketDb = 0.0f;
    juce::AudioBuffer<float> tpLookaheadBuf;
    int tpLookaheadLen = 256;
    int tpLaWritePos = 0;

    // v29.3 Pure 120Hz LR Sub-Sidechain + Mono-Safe Width Guard + Dynamic Unmasking
    juce::dsp::LinkwitzRileyFilter<float> scSubLp;
    juce::dsp::LinkwitzRileyFilter<float> scSubHp;
    float monoSafeWidthScale = 1.0f;
    float dynUnmaskEnv = 1.0f;

    // v29.4 Clean Air Anti-Aliasing + 20ms Click-Free A/B Crossfade
    StereoBiquad cleanAirLp {};
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> bypassMixSmoothed;

    // v29.5 Clean Wet-FX Filtering (260 Hz HPF + 6.5 kHz damping on wet reverbs)
    StereoBiquad wetVerbHpf {};
    StereoBiquad wetVerbLpf {};
    StereoBiquad wetHallHpf {};
    StereoBiquad wetHallLpf {};

    // v29.6 Dual De-Harsh + 70/30 Dual-Mono Comp + Master L/R Balancer
    StereoBiquad resonanceNotch2 {};
    float aiCompEnvLDb = -60.0f;
    float aiCompEnvRDb = -60.0f;
    float masterBalEnvL = 0.01f, masterBalEnvR = 0.01f;
    float masterBalGainL = 1.0f, masterBalGainR = 1.0f;

    // v29.7 6.5kHz Precision De-Esser + 20ms Hall Pre-Delay + Pre-Comp <90Hz Mono
    StereoBiquad deEssHpf {};
    juce::AudioBuffer<float> hallPreDelayBuf;
    int hallPreDelayLen = 256;
    int hallPdWritePos = 0;
    float preMonoLpL = 0.0f, preMonoLpR = 0.0f;
    bool levelPanOnly = false;
    float aiCompFastEnvDb = -60.0f;
    float aiCompFastRelCoeff = 0.002f;

    // v30.1 Sample-rate-normalized 1-pole coeffs + Sub-clean NY punch HPF
    float lastScSubHz = 120.0f;
    float lastMasterGlueLowHz = 120.0f;
    float nyHpCoeff = 0.015f;
    float nyHpL = 0.0f, nyHpR = 0.0f;

    // v30.3 Zero-latency ADAA tanh + DC-blocked tube + normalized exciter/halo/sidechain coeffs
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
    float satAdaaPrevL = 0.0f, satAdaaPrevR = 0.0f;
    float nyAdaaPrevL = 0.0f, nyAdaaPrevR = 0.0f;
    float tubeDcLpL = 0.0f, tubeDcLpR = 0.0f;
    float airExcHpCoeff = 0.25f;
    float scLowLpCoeff = 0.020f;
    float tubeDcCoeff = 0.0025f;

    // v30.4 Sample-rate-normalized vocal cleaner & de-boomer coeffs + chatter-free gain smoothing
    float plosiveLpCoeff = 0.018f;
    float breathHpCoeff = 0.36f;
    float boomLp250Coeff = 0.035f;
    float boomLp100Coeff = 0.014f;
    float cleanSmoothAtt = 0.008f;
    float cleanSmoothRel = 0.0005f;
    float cleanGainSmoothed = 1.0f;
    float popDuckSmoothed = 1.0f;
    float boomDuckSmoothed = 1.0f;

    // v30.5 Normalized hall low-mono + precomputed headroom ballistics + ADAA headroom/clip knees
    float spaceLowLpCoeff = 0.035f;
    float hrAttCoeff = 0.015f;
    float hrRelCoeff = 0.00003f;
    float hrAdaaPrevL = 0.0f, hrAdaaPrevR = 0.0f;
    float clipAdaaPrevL = 0.0f, clipAdaaPrevR = 0.0f;

    // v31.0 Lookahead True-Peak Limiter peak-hold + v64.0 Master Correlation Guard & Sub De-Bleed
    int tpHoldSamples = 0;
    float deBleedLowLpL = 0.0f, deBleedLowLpR = 0.0f;
    float masterCorrXY = 0.0f, masterCorrXX = 0.0f, masterCorrYY = 0.0f;
    float masterSideGuardGain = 1.0f;

    // v31.1 Master 100 Hz Side HPF + smoothed phase alignment + tightener hold
    StereoBiquad masterSideHpf {};
    float phaseDelaySmoothed = 0.0f;
    float phaseDelaySmoothCoeff = 0.001f;
    int tightenHoldSamples = 0;
    int tightenHoldMax = 882;
    float tightenGainSmoothed = 1.0f;

    // v31.2 120 Hz Compressor SC HPF + normalized pre-mono & ADAA phone bass
    float phoneBassHpCoeff = 0.016f;
    float preMonoLpCoeff = 0.0125f;
    float aiCompScHpCoeff = 0.017f;
    float aiCompScHpL = 0.0f, aiCompScHpR = 0.0f;
    float masterDcLpCoeff = 0.0011f;
    float masterDcLpL = 0.0f, masterDcLpR = 0.0f;
    float snarePocketTrig = 0.0f;

    // v31.3 ADAA Studio Console & normalized Neve/Tape coeffs
    float neveDcCoeff = 0.002f;
    float tapeLpCoeff = 0.34f;
    float consoleAdaaPrevL = 0.0f, consoleAdaaPrevR = 0.0f;

    // v31.4 90 Hz Master Glue SC HPF + normalized Master anti-buildup, balancer & finisher coeffs
    float masterGlueScHpCoeff = 0.013f;
    float masterCleanLowCoeff = 0.034f;
    float masterCleanHiCoeff = 0.38f;
    float masterBalCoeff = 0.000011f;
    float finisherAttCoeff = 0.35f;
    float finisherRelCoeff = 0.0008f;
    float masterGlueScHpL = 0.0f, masterGlueScHpR = 0.0f;

    // v31.5 ADAA input de-clipper + sample-rate-normalized 6 Hz DC blocker
    float dcBlockCoeff = 0.9992f;
    float deClipAdaaPrevL = 0.0f, deClipAdaaPrevR = 0.0f;

    // v31.6 Dual-stage True-Peak Limiter release + 260 Hz Delay Input HPF
    float tpLimSlowEnv = 0.0f;
    StereoBiquad delayInHpf {};

    // v34.0 Dynamic 250-500 Hz unmasking EQ + 2-band Master Glue + RMS-locked FX matching
    StereoBiquad dynMudUnmaskEq {};
    float dynMudPocketDb = 0.0f;
    juce::dsp::LinkwitzRileyFilter<float> masterGlueLowLp;
    juce::dsp::LinkwitzRileyFilter<float> masterGlueLowHp;
    juce::dsp::LinkwitzRileyFilter<float> masterGlueHiLp;
    juce::dsp::LinkwitzRileyFilter<float> masterGlueHiHp;
    float highMasterGlueEnv = 0.0f;
    float subGlueEnv = 0.0f;
    float fxRmsCoeff = 0.000075f;
    float fxPreRmsEnv = 0.001f;
    float fxPostRmsEnv = 0.001f;

    // v35.0 Kick-triggered dynamic 65 Hz Sub Pocket EQ
    StereoBiquad dynSubPocketEq {};
    float dynSubPocketDb = 0.0f;
    int stemSoloIdx = 0;

    // v42.0 24-Band (1/3-Octave) Surgical Dynamic Spectral Unmasking state
    std::array<StereoBiquad, 3> surgicalNotch24 {};
    std::array<StereoBiquad, kMaxPairwiseScRules> pairwiseScEqBank {};
    std::array<float, kMaxPairwiseScRules> smoothedPairwiseScDbBank {};
    std::array<float, 3> smoothedSurgicalFreqHz { 250.0f, 1250.0f, 3200.0f };
    std::array<float, 3> smoothedSurgicalDipDb { 0.0f, 0.0f, 0.0f };
    std::array<bool, kNumBands24> surgicalExcludedBands24 {};
    float targetKickEnv = 0.0f;
    float targetLeadEnv = 0.0f;

    // v43.0 Coherent All-Pass Phase-Aligned Dry/Wet, Delta Listen & Transient-Protected Surgical Unmasking state
    juce::dsp::LinkwitzRileyFilter<float> dryApImg200;
    juce::dsp::LinkwitzRileyFilter<float> dryApImg2500;
    juce::dsp::LinkwitzRileyFilter<float> dryApSc120;
    juce::dsp::LinkwitzRileyFilter<float> dryApBassMono;
    juce::dsp::LinkwitzRileyFilter<float> dryApMaster90;
    bool deltaListenMode = false;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> deltaMixSmoothed;
    float surgFastEnv = 0.001f;
    float surgSlowEnv = 0.001f;
    int surgHoldSamples = 0;
    float surgTransProtect = 1.0f;

    // v44.0 True 65-Tap Symmetric Linear-Phase FIR Mastering, Smart Idle Sleep & Cross-Track De-Bleed state
    static constexpr int kLinFirTaps = 65;
    static constexpr int kLinFirCenter = 32;
    bool linearPhaseMasterMode = false;
    std::array<float, kLinFirCenter + 1> linFirLowHalf {};
    std::array<float, kLinFirCenter + 1> linFirHiLpHalf {};
    std::array<float, kLinFirTaps> linFirBufL {};
    std::array<float, kLinFirTaps> linFirBufR {};
    std::array<float, kLinFirCenter + 1> linFirDryBufL {};
    std::array<float, kLinFirCenter + 1> linFirDryBufR {};
    int linFirWritePos = 0;
    int linFirDryPos = 0;

    // v48.0 / v51.0 Full 24-Band Surgical Bank, Lookahead Dynamics, 65-Tap Custom Linear-Phase Channel EQ & 3-Band Master Glue
    std::array<StereoBiquad, kNumBands24> surgBank24 {};
    std::array<float, kNumBands24> smoothedBand24Db {};
    bool hasFullBand24Unmask = false;
    bool linearPhaseChannelMode = false;
    std::array<float, kLinFirCenter + 1> linChEqHalf {};
    std::array<float, 6> linChEqCache {};
    double linChEqCachedSr = 0.0;
    bool lookaheadDynamicsEnabled = false;
    juce::AudioBuffer<float> dynLaBuf;
    int dynLaBufLen = 1024;
    int dynWetLaPos = 0;
    int dynDryLaPos = 0;
    float midGlueEnv = 0.0f;
    float highGlueEnv = 0.0f;
    float imgTransFastEnv = 0.01f;
    float imgTransSlowEnv = 0.01f;

    void rebuildCustomChannelFirIfNeeded() noexcept
    {
        bool changed = (std::abs(currentSampleRate - linChEqCachedSr) > 1.0);
        for (size_t i = 2; i < 6 && !changed; ++i)
            changed = (std::abs(consolidatedEq6Db[i] - linChEqCache[i]) > 0.04f);
        if (!changed)
            return;
        linChEqCachedSr = currentSampleRate;
        linChEqCache = consolidatedEq6Db;

        constexpr int kM = 64;
        constexpr double kPi = 3.14159265358979323846;
        std::array<double, kM + 1> mag {};
        for (int m = 0; m <= kM; ++m)
        {
            const double w = kPi * static_cast<double>(m) / static_cast<double>(kM);
            double H = 1.0;
            for (size_t b = 2; b < 6; ++b)
                H *= static_cast<double>(aiEq6[b].magnitudeAtOmega(w));
            mag[static_cast<size_t>(m)] = std::clamp(H, 0.25, 3.5);
        }

        double dcSum = 0.0;
        for (int k = 0; k <= kLinFirCenter; ++k)
        {
            double sum = mag[0] + ((k & 1) ? -mag[kM] : mag[kM]);
            for (int m = 1; m < kM; ++m)
                sum += 2.0 * mag[static_cast<size_t>(m)] * std::cos(kPi * static_cast<double>(m * k) / static_cast<double>(kM));
            const double hIdeal = sum / static_cast<double>(2 * kM);
            const double n = static_cast<double>(kLinFirCenter - k);
            const double win = 0.42 - 0.50 * std::cos(kTwoPi * n / 64.0) + 0.08 * std::cos(2.0 * kTwoPi * n / 64.0);
            const float val = static_cast<float>(hIdeal * win);
            linChEqHalf[static_cast<size_t>(k)] = val;
            dcSum += (k == 0) ? static_cast<double>(val) : (2.0 * static_cast<double>(val));
        }
        const float dcScale = (std::abs(dcSum) > 1e-6) ? static_cast<float>(mag[0] / dcSum) : 1.0f;
        for (auto& v : linChEqHalf)
            v *= dcScale;
    }

    void runCustomLinearPhaseChannelFir(float& ioL, float& ioR) noexcept
    {
        linFirBufL[static_cast<size_t>(linFirWritePos)] = ioL;
        linFirBufR[static_cast<size_t>(linFirWritePos)] = ioR;
        const int centerIdx = (linFirWritePos - kLinFirCenter + kLinFirTaps) % kLinFirTaps;
        float outL = linFirBufL[static_cast<size_t>(centerIdx)] * linChEqHalf[0];
        float outR = linFirBufR[static_cast<size_t>(centerIdx)] * linChEqHalf[0];
        for (int k = 1; k <= kLinFirCenter; ++k)
        {
            const int idxA = (centerIdx - k + kLinFirTaps) % kLinFirTaps;
            const int idxB = (centerIdx + k) % kLinFirTaps;
            const float c = linChEqHalf[static_cast<size_t>(k)];
            outL += (linFirBufL[static_cast<size_t>(idxA)] + linFirBufL[static_cast<size_t>(idxB)]) * c;
            outR += (linFirBufR[static_cast<size_t>(idxA)] + linFirBufR[static_cast<size_t>(idxB)]) * c;
        }
        linFirWritePos = (linFirWritePos + 1) % kLinFirTaps;
        ioL = outL;
        ioR = outR;
    }

    void runLinearPhaseFir3Band(float inL, float inR,
                                float& outLowL, float& outLowR,
                                float& outMidL, float& outMidR,
                                float& outHiL, float& outHiR) noexcept
    {
        linFirBufL[static_cast<size_t>(linFirWritePos)] = inL;
        linFirBufR[static_cast<size_t>(linFirWritePos)] = inR;
        const int centerIdx = (linFirWritePos - kLinFirCenter + kLinFirTaps) % kLinFirTaps;
        const float cL = linFirBufL[static_cast<size_t>(centerIdx)];
        const float cR = linFirBufR[static_cast<size_t>(centerIdx)];

        float lowL = cL * linFirLowHalf[0];
        float lowR = cR * linFirLowHalf[0];
        float lpHiL = cL * linFirHiLpHalf[0];
        float lpHiR = cR * linFirHiLpHalf[0];
        for (int k = 1; k <= kLinFirCenter; ++k)
        {
            const int idxA = (centerIdx - k + kLinFirTaps) % kLinFirTaps;
            const int idxB = (centerIdx + k) % kLinFirTaps;
            const float sumL = linFirBufL[static_cast<size_t>(idxA)] + linFirBufL[static_cast<size_t>(idxB)];
            const float sumR = linFirBufR[static_cast<size_t>(idxA)] + linFirBufR[static_cast<size_t>(idxB)];
            lowL  += sumL * linFirLowHalf[static_cast<size_t>(k)];
            lowR  += sumR * linFirLowHalf[static_cast<size_t>(k)];
            lpHiL += sumL * linFirHiLpHalf[static_cast<size_t>(k)];
            lpHiR += sumR * linFirHiLpHalf[static_cast<size_t>(k)];
        }
        linFirWritePos = (linFirWritePos + 1) % kLinFirTaps;

        outHiL  = cL - lpHiL;
        outHiR  = cR - lpHiR;
        outMidL = lpHiL - lowL;
        outMidR = lpHiR - lowR;
        outLowL = lowL;
        outLowR = lowR;
    }
    int idleSilentSamples = 0;
    bool idleSleeping = false;
    float crossTrackDeBleedAmt = 0.0f;
    float deBleedGainSmoothed = 1.0f;

    void initLinearPhaseFirKernels() noexcept
    {
        auto buildLpHalf = [this](float cutoffHz, std::array<float, kLinFirCenter + 1>& outHalf) noexcept {
            const double fc = std::clamp(static_cast<double>(cutoffHz) / currentSampleRate, 0.001, 0.45);
            double sum = 0.0;
            for (int k = 0; k <= kLinFirCenter; ++k)
            {
                const double sinc = (k == 0)
                    ? (2.0 * fc)
                    : (std::sin(kTwoPi * fc * static_cast<double>(k)) / (3.14159265358979323846 * static_cast<double>(k)));
                // Blackman window centered at n = 32 (N - 1 = 64)
                const double n = static_cast<double>(kLinFirCenter - k);
                const double w = 0.42 - 0.50 * std::cos(kTwoPi * n / 64.0) + 0.08 * std::cos(2.0 * kTwoPi * n / 64.0);
                const float val = static_cast<float>(sinc * w);
                outHalf[static_cast<size_t>(k)] = val;
                sum += (k == 0) ? static_cast<double>(val) : (2.0 * static_cast<double>(val));
            }
            const float inv = (sum > 1e-9) ? static_cast<float>(1.0 / sum) : 1.0f;
            for (auto& v : outHalf)
                v *= inv;
        };
        buildLpHalf(180.0f, linFirLowHalf);
        buildLpHalf(3500.0f, linFirHiLpHalf);
    }

    // v45.0 Headphone Crossfeed & Virtual Studio Monitor state
    static constexpr int kCrossfeedBufLen = 128;
    bool headphoneCrossfeedEnabled = false;
    bool nearfieldVirtualizerEnabled = false;
    float nearfieldVirtualizerAmt = 0.55f;
    float headphoneCrossfeedAmt = 0.48f;
    float crossfeedLpCoeff = 0.09f;
    int crossfeedDelaySamples = 12;
    int crossfeedWritePos = 0;
    float crossfeedLpL = 0.0f, crossfeedLpR = 0.0f;
    std::array<float, kCrossfeedBufLen> crossfeedBufL {};
    std::array<float, kCrossfeedBufLen> crossfeedBufR {};

    // v46.0 Multi-band Spectral Sidechain, Consolidated EQ & Stereo Reverb Diffusion state
    std::array<float, 8> specSidechainEnv {};
    float specSidechainStrength = 0.40f;
    float vocalFundCarveHz = 340.0f;
    float blockSlewCoeff(float alphaAt512_44k1) const noexcept
    {
        const float dtRefSec = 512.0f / 44100.0f;
        const float ratio = std::clamp(static_cast<float>(lastBlockSec) / dtRefSec, 0.002f, 8.0f);
        const float base = std::clamp(1.0f - alphaAt512_44k1, 1e-4f, 0.9999f);
        return std::clamp(1.0f - std::pow(base, ratio), 0.0f, 1.0f);
    }

    bool hasSpectralSidechainData = false;
    bool hasSpectralSidechainData24 = false;
    std::array<float, kNumBands24> specScBands24 {};
    double lastBlockSec = 512.0 / 44100.0;
    int maxPreparedBlockSamples = 4096;
    std::array<float, 6> consolidatedEq6Db {};
    float hallDiffL = 0.0f, hallDiffR = 0.0f;
    float hallModPhase = 0.0f;
};

} // namespace aiautopan
