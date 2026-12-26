#pragma once

#include "TruePeakCoefficients.h"

#include <juce_dsp/juce_dsp.h>
#include "../AI/AudioFeatures.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  #include <emmintrin.h>
  #define SMARTASS_HAS_SSE2 1
#endif

namespace aiautopan
{

template <typename T>
class AnalyzerSnapshot
{
public:
    static_assert(std::atomic<int>::is_always_lock_free);

    void publish(const T& value) noexcept
    {
        const int current = published.load(std::memory_order_acquire);
        for (int i = 0; i < static_cast<int>(slots.size()); ++i)
        {
            if (i == current)
                continue;
            int free = 0;
            if (slots[static_cast<size_t>(i)].users.compare_exchange_strong(
                    free, -1, std::memory_order_acquire, std::memory_order_relaxed))
            {
                slots[static_cast<size_t>(i)].value = value;
                slots[static_cast<size_t>(i)].users.store(0, std::memory_order_release);
                published.store(i, std::memory_order_release);
                return;
            }
        }
    }

    T read() const noexcept
    {
        for (;;)
        {
            const int index = published.load(std::memory_order_acquire);
            auto& slot = slots[static_cast<size_t>(index)];
            int users = slot.users.load(std::memory_order_relaxed);
            while (users >= 0)
            {
                if (slot.users.compare_exchange_weak(users, users + 1,
                                                    std::memory_order_acquire,
                                                    std::memory_order_relaxed))
                {
                    T result = slot.value;
                    slot.users.fetch_sub(1, std::memory_order_release);
                    return result;
                }
            }
        }
    }

private:
    struct Slot
    {
        T value {};
        mutable std::atomic<int> users { 0 };
    };
    std::array<Slot, 3> slots {};
    std::atomic<int> published { 0 };
};

/**
 * Lock-free real-time spectral & temporal audio feature extractor.
 * Runs on the audio thread (zero heap allocations) and publishes smoothed
 * AudioFeatures snapshots for the AI classifier on the control/timer thread.
 */
class SpectralAnalyzer
{
public:
    static constexpr int kFftOrder = 11;
    static constexpr int kFftSize = 1 << kFftOrder; // 2048 (~21.5 Hz/bin at 44.1 kHz for deeper sub & mid resolution)
    static constexpr int kHopSize = 512;
    static constexpr int kScopePoints = 128;

    struct ScopeSnapshot
    {
        std::array<float, kScopePoints> left {};
        std::array<float, kScopePoints> right {};
    };

    SpectralAnalyzer()
        : fft(kFftOrder),
          window(kFftSize, juce::dsp::WindowingFunction<float>::hann)
    {
        reset(44100.0);
    }

    void reset(double newSampleRate)
    {
        sampleRate = (std::isfinite(newSampleRate) && newSampleRate >= 8000.0) ? newSampleRate : 44100.0;
        fifoIndex = 0;
        hopCounter = 0;
        fifo.fill(0.0f);
        fftBuffer.fill(0.0f);
        prevMagnitudes.fill(0.0f);

        sumSqL = 0.0f;
        sumSqR = 0.0f;
        sumLR = 0.0f;
        sumSqK = 0.0f;
        band3SumSqL.fill(0.0f);
        band3SumSqR.fill(0.0f);
        band3SumLR.fill(0.0f);
        peakAbs = 0.0f;
        truePeakAbs = 0.0f;
        tpHistL.fill(0.0f);
        tpHistR.fill(0.0f);
        resetIntegratedAndTruePeak();
        requestedAnalysisPeakEpoch.store(0, std::memory_order_relaxed);
        publishedAnalysisPeakEpoch.store(0, std::memory_order_relaxed);
        analysisPeakLinear.store(0.0f, std::memory_order_relaxed);
        activeAnalysisPeakEpoch = 0;
        analysisPeakWarmup = 0;
        lowPolarityAcc = 0.0f;
        lowLpState = 0.0f;
        rmsBlockCount = 0;
        holdFrames = 0;

        k1z1 = k1z2 = k2z1 = k2z2 = 0.0f;
        k1z1R = k1z2R = k2z1R = k2z2R = 0.0f;
        lowLpCoeff = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 120.0f / static_cast<float>(sampleRate)), 0.001f, 0.5f);
        corrLp200Coeff = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 200.0f / static_cast<float>(sampleRate)), 0.001f, 0.6f);
        corrLp2kCoeff  = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 2000.0f / static_cast<float>(sampleRate)), 0.01f, 0.9f);
        corrLp200L = corrLp200R = corrLp2kL = corrLp2kR = 0.0f;
        band3SumSqL.fill(0.0f);
        band3SumSqR.fill(0.0f);
        band3SumLR.fill(0.0f);
        precomputeKWeightCoeffs();

        pulseRingLength = std::clamp(static_cast<int>(std::round(sampleRate / static_cast<double>(kHopSize))),
                                     16, kPulseRingCapacity);
        pulseHopRms.fill(-1.0f);
        pulseRingWrite = 0;
        pulseRingFilled = 0;

        smoothed = AudioFeatures{};
        precomputeBandBins();
        for (auto& w : liveBandWeights)
            w.store(0.0f, std::memory_order_relaxed);
        for (auto& w : liveBand24Weights)
            w.store(0.0f, std::memory_order_relaxed);
        publishSnapshot(smoothed);
    }

    void resetIntegratedAndTruePeak() noexcept
    {
        resetLoudnessRequested.store(true, std::memory_order_relaxed);
    }

    void startAnalysisPeakCapture(uint32_t epoch) noexcept
    {
        requestedAnalysisPeakEpoch.store(epoch, std::memory_order_release);
    }

    float getAnalysisPeakDb(uint32_t& epoch) const noexcept
    {
        const auto first = publishedAnalysisPeakEpoch.load(std::memory_order_acquire);
        const float peak = analysisPeakLinear.load(std::memory_order_relaxed);
        epoch = publishedAnalysisPeakEpoch.load(std::memory_order_acquire);
        if (first != epoch)
            epoch = 0;
        return peak > 1.0e-6f ? 20.0f * std::log10(peak) : -90.0f;
    }

    // Call from processBlock (audio thread, lock-free, no allocations)
    void pushBlock(const float* left, const float* right, int numSamples) noexcept
    {
        if (left == nullptr || numSamples <= 0)
            return;

        const auto requestedEpoch = requestedAnalysisPeakEpoch.load(std::memory_order_acquire);
        if (requestedEpoch != activeAnalysisPeakEpoch)
        {
            activeAnalysisPeakEpoch = requestedEpoch;
            analysisPeakLinear.store(0.0f, std::memory_order_relaxed);
            analysisPeakWarmup = 11;
            publishedAnalysisPeakEpoch.store(requestedEpoch, std::memory_order_release);
        }

        if (resetLoudnessRequested.exchange(false, std::memory_order_relaxed))
        {
            lufsRingWrite = 0;
            lufsRingCount = 0;
            lufsBlockKAccum = 0.0;
            lufsBlockSamples = 0;
            lufsGateRing.fill(0.0f);
            lufsHistogramCounts.fill(0);
            lufsHistogramEnergy.fill(0.0);
            lufsAbsoluteCount = 0;
            lufsAbsoluteEnergy = 0.0;
            lufsIntegratedDirty = false;
            tpHistL.fill(0.0f);
            tpHistR.fill(0.0f);
            truePeakAbs = 0.0f;
            peakAbs = 0.0f;
            heldMaxTruePeakLin.store(0.0f, std::memory_order_relaxed);
            smoothed.integratedLufs = -70.0f;
            smoothed.loudnessRangeLu = 0.0f;
            smoothed.maxTruePeakDbTp = -90.0f;
        }

        float analysisBlockPeak = 0.0f;
        for (int i = 0; i < numSamples; ++i)
        {
            const float l = std::isfinite(left[i]) ? std::clamp(left[i], -32.0f, 32.0f) : 0.0f;
            const float rRaw = (right != nullptr) ? right[i] : l;
            const float r = std::isfinite(rRaw) ? std::clamp(rRaw, -32.0f, 32.0f) : 0.0f;
            const float mono = 0.5f * (l + r);

            sumSqL += l * l;
            sumSqR += r * r;
            sumLR += l * r;
            corrLp200L += corrLp200Coeff * (l - corrLp200L);
            corrLp200R += corrLp200Coeff * (r - corrLp200R);
            corrLp2kL  += corrLp2kCoeff  * (l - corrLp2kL);
            corrLp2kR  += corrLp2kCoeff  * (r - corrLp2kR);
            const float b0L = corrLp200L, b0R = corrLp200R;
            const float b1L = corrLp2kL - corrLp200L, b1R = corrLp2kR - corrLp200R;
            const float b2L = l - corrLp2kL, b2R = r - corrLp2kR;
            band3SumSqL[0] += b0L * b0L; band3SumSqR[0] += b0R * b0R; band3SumLR[0] += b0L * b0R;
            band3SumSqL[1] += b1L * b1L; band3SumSqR[1] += b1R * b1R; band3SumLR[1] += b1L * b1R;
            band3SumSqL[2] += b2L * b2L; band3SumSqR[2] += b2R * b2R; band3SumLR[2] += b2L * b2R;
            const float kwL = processKWeight(l, k1z1, k1z2, k2z1, k2z2);
            const float kwR = processKWeight(r, k1z1R, k1z2R, k2z1R, k2z2R);
            const float kwMeanSq = 0.5f * (kwL * kwL + kwR * kwR);
            sumSqK += kwMeanSq;
            peakAbs = std::max(peakAbs, std::max(std::abs(l), std::abs(r)));

            // v43.0: Official ITU-R BS.1770-4 Annex 2 (Table 4) 12-tap 4-phase True-Peak (dBTP) FIR detector
            for (size_t k = 0; k < 11; ++k)
            {
                tpHistL[k] = tpHistL[k + 1];
                tpHistR[k] = tpHistR[k + 1];
            }
            tpHistL[11] = l;
            tpHistR[11] = r;
            const float ispL = ituTruePeak4x(tpHistL);
            const float ispR = ituTruePeak4x(tpHistR);
            truePeakAbs = std::max(truePeakAbs, std::max(ispL, ispR));
            const float analysisSamplePeak = std::max(std::abs(l), std::abs(r));
            if (analysisPeakWarmup > 0)
            {
                --analysisPeakWarmup;
                analysisBlockPeak = std::max(analysisBlockPeak, analysisSamplePeak);
            }
            else
                analysisBlockPeak = std::max(analysisBlockPeak,
                                             std::max(analysisSamplePeak, std::max(ispL, ispR)));

            // v43.0: Accumulate 400ms K-weighted blocks for ITU-R BS.1770-4 gated Integrated LUFS
            lufsBlockKAccum += static_cast<double>(kwMeanSq);
            const int gateBlockSamples = std::max(1024, static_cast<int>(sampleRate * 0.400));
            if (++lufsBlockSamples >= gateBlockSamples)
            {
                const float blkMeanK = static_cast<float>(lufsBlockKAccum / static_cast<double>(lufsBlockSamples));
                lufsBlockKAccum = 0.0;
                lufsBlockSamples = 0;
                // Absolute -70 LUFS gate: -0.691 + 10*log10(z) > -70 => z > 1.172e-7
                if (blkMeanK > 1.172e-7f)
                {
                    lufsGateRing[static_cast<size_t>(lufsRingWrite)] = blkMeanK;
                    lufsRingWrite = (lufsRingWrite + 1) & 255;
                    if (lufsRingCount < 256)
                        ++lufsRingCount;
                    const float blockLufs = -0.691f + 10.0f * std::log10(blkMeanK);
                    const int bin = std::clamp(static_cast<int>((blockLufs + 70.0f) * 10.0f),
                                               0, kLufsHistogramBins - 1);
                    ++lufsHistogramCounts[static_cast<size_t>(bin)];
                    lufsHistogramEnergy[static_cast<size_t>(bin)] += blkMeanK;
                    ++lufsAbsoluteCount;
                    lufsAbsoluteEnergy += blkMeanK;
                    lufsIntegratedDirty = true;
                }
            }
            if (activeAnalysisPeakEpoch != 0
                && analysisBlockPeak > analysisPeakLinear.load(std::memory_order_relaxed))
                analysisPeakLinear.store(analysisBlockPeak, std::memory_order_relaxed);
            lowLpState += lowLpCoeff * (mono - lowLpState);
            if (std::abs(lowLpState) > 0.02f)
                lowPolarityAcc += lowLpState * std::abs(lowLpState);
            ++rmsBlockCount;

            fifo[static_cast<size_t>(fifoIndex)] = mono;
            fifoIndex = (fifoIndex + 1) & (kFftSize - 1);

            if ((++scopeDecim & 3) == 0)
            {
                scopeWriteBuf.left[static_cast<size_t>(scopeWriteIdx)] = l;
                scopeWriteBuf.right[static_cast<size_t>(scopeWriteIdx)] = r;
                if (++scopeWriteIdx >= kScopePoints)
                {
                    scopeWriteIdx = 0;
                    scopeSnapshots.publish(scopeWriteBuf);
                }
            }

            if (++hopCounter >= kHopSize)
            {
                hopCounter = 0;
                analyzeFrame();
            }
        }
    }

    // Safe to call from timer / UI thread
    AudioFeatures getLatestFeatures() const noexcept
    {
        return featureSnapshots.read();
    }

    // Only the thread calling pushBlock/reset may use this non-atomic view.
    AudioFeatures getAudioThreadFeatures() const noexcept
    {
        return audioThreadFeatures;
    }

    ScopeSnapshot getLatestScope() const noexcept
    {
        return scopeSnapshots.read();
    }

    // v46.0: Lock-free audio-thread accessor for instantaneous normalized per-band sqrt energy weights
    void getLiveBandWeights(std::array<float, kNumFreqBands>& outWeights) const noexcept
    {
        for (size_t b = 0; b < static_cast<size_t>(kNumFreqBands); ++b)
            outWeights[b] = liveBandWeights[b].load(std::memory_order_relaxed);
    }

    void getLiveBand24Weights(std::array<float, kNumBands24>& outWeights) const noexcept
    {
        for (size_t b = 0; b < static_cast<size_t>(kNumBands24); ++b)
            outWeights[b] = liveBand24Weights[b].load(std::memory_order_relaxed);
    }

private:
#if defined(AIAUTOPAN_TEST_ACCESS) && AIAUTOPAN_TEST_ACCESS
    friend struct SpectralAnalyzerTestAccess;
#endif
    void precomputeBandBins() noexcept
    {
        // 8 log-spaced frequency band edges (Hz)
        static constexpr std::array<float, kNumFreqBands + 1> kEdges = {
            20.0f, 80.0f, 200.0f, 500.0f, 1200.0f, 3000.0f, 6000.0f, 12000.0f, 20000.0f
        };

        const float binHz = static_cast<float>(sampleRate) / static_cast<float>(kFftSize);
        const int maxBin = kFftSize / 2;

        for (int b = 0; b <= kNumFreqBands; ++b)
        {
            int bin = static_cast<int>(std::round(kEdges[static_cast<size_t>(b)] / binHz));
            bandBinEdges[static_cast<size_t>(b)] = std::clamp(bin, 1, maxBin);
        }
        // Ensure strictly non-empty bands where possible
        for (int b = 0; b < kNumFreqBands; ++b)
        {
            if (bandBinEdges[static_cast<size_t>(b + 1)] <= bandBinEdges[static_cast<size_t>(b)])
                bandBinEdges[static_cast<size_t>(b + 1)] = std::min(maxBin, bandBinEdges[static_cast<size_t>(b)] + 1);
        }

        // 24 1/3-octave bin edges (25 Hz .. 16 kHz)
        static constexpr std::array<float, kNumBands24 + 1> kEdges24 = {
            22.0f, 28.0f, 35.0f, 44.0f, 56.0f, 70.0f, 89.0f, 112.0f, 141.0f,
            178.0f, 224.0f, 282.0f, 355.0f, 447.0f, 562.0f, 708.0f, 891.0f,
            1122.0f, 1413.0f, 1778.0f, 2239.0f, 3162.0f, 5012.0f, 8913.0f, 16000.0f
        };
        for (int b = 0; b <= kNumBands24; ++b)
            band24BinEdges[static_cast<size_t>(b)] = std::clamp(
                static_cast<int>(std::round(kEdges24[static_cast<size_t>(b)] / binHz)), 1, maxBin);
        for (int b = 0; b < kNumBands24; ++b)
        {
            if (band24BinEdges[static_cast<size_t>(b + 1)] <= band24BinEdges[static_cast<size_t>(b)])
                band24BinEdges[static_cast<size_t>(b + 1)] = std::min(maxBin, band24BinEdges[static_cast<size_t>(b)] + 1);
        }
    }

    void precomputeKWeightCoeffs() noexcept
    {
        // ITU-R BS.1770-4 Stage 1 (+4 dB high-shelf @ 1681 Hz) + Stage 2 (RLB 38 Hz HPF)
        const double fs = sampleRate;
        {
            constexpr double f0 = 1681.974450955533;
            constexpr double G  = 3.999843853973347;
            constexpr double Q  = 0.7071752369554196;
            const double K = std::tan(3.14159265358979323846 * f0 / fs);
            const double Vh = std::pow(10.0, G / 20.0);
            const double Vb = std::pow(Vh, 0.4996667741545416);
            const double a0 = 1.0 + K / Q + K * K;
            k1b0 = static_cast<float>((Vh + Vb * K / Q + K * K) / a0);
            k1b1 = static_cast<float>(2.0 * (K * K - Vh) / a0);
            k1b2 = static_cast<float>((Vh - Vb * K / Q + K * K) / a0);
            k1a1 = static_cast<float>(2.0 * (K * K - 1.0) / a0);
            k1a2 = static_cast<float>((1.0 - K / Q + K * K) / a0);
        }
        {
            constexpr double f0 = 38.13547087602444;
            constexpr double Q  = 0.5003270373238773;
            const double K = std::tan(3.14159265358979323846 * f0 / fs);
            const double a0 = 1.0 + K / Q + K * K;
            k2b0 = static_cast<float>(1.0 / a0);
            k2b1 = static_cast<float>(-2.0 / a0);
            k2b2 = static_cast<float>(1.0 / a0);
            k2a1 = static_cast<float>(2.0 * (K * K - 1.0) / a0);
            k2a2 = static_cast<float>((1.0 - K / Q + K * K) / a0);
        }
    }

    float processKWeight(float x, float& z11, float& z12, float& z21, float& z22) const noexcept
    {
        const float y1 = k1b0 * x + z11;
        z11 = k1b1 * x - k1a1 * y1 + z12;
        z12 = k1b2 * x - k1a2 * y1;

        const float y2 = k2b0 * y1 + z21;
        z21 = k2b1 * y1 - k2a1 * y2 + z22;
        z22 = k2b2 * y1 - k2a2 * y2;
        return y2;
    }

    void analyzeFrame() noexcept
    {
        // 1. Loudness, crest factor, stereo correlation
        const float n = static_cast<float>(std::max(1, rmsBlockCount));
        const float meanSqL = sumSqL / n;
        const float meanSqR = sumSqR / n;
        const float rms = std::sqrt(0.5f * (meanSqL + meanSqR) + 1e-12f);
        const float rmsDb = 20.0f * std::log10(std::max(rms, 1e-6f));

        float corr = 1.0f;
        std::array<float, 3> b3Corr = { 1.0f, 1.0f, 1.0f };
        if (rmsDb >= -56.0f)
        {
            const float denom = std::sqrt(sumSqL * sumSqR);
            if (denom > 1e-9f)
                corr = std::clamp(sumLR / denom, -1.0f, 1.0f);
            for (size_t k = 0; k < 3; ++k)
            {
                const float d3 = std::sqrt(band3SumSqL[k] * band3SumSqR[k]);
                if (d3 > 1e-9f)
                    b3Corr[k] = std::clamp(band3SumLR[k] / d3, -1.0f, 1.0f);
            }
        }

        const float crest = (rms > 1e-6f) ? std::clamp((peakAbs / rms - 1.0f) / 6.0f, 0.0f, 1.0f) : 0.0f;
        const float peakDb = 20.0f * std::log10(std::max(peakAbs, 1e-6f));
        const float lowPolSign = (std::abs(lowPolarityAcc) > 1e-5f) ? (lowPolarityAcc >= 0.0f ? 1.0f : -1.0f) : 1.0f;

        const float meanSqK = sumSqK / n;
        const float frameTpLin = std::max(peakAbs, truePeakAbs);
        float prevMaxTp = heldMaxTruePeakLin.load(std::memory_order_relaxed);
        if (frameTpLin > prevMaxTp)
        {
            prevMaxTp = frameTpLin;
            heldMaxTruePeakLin.store(prevMaxTp, std::memory_order_relaxed);
        }
        const float instTpDb = 20.0f * std::log10(std::max(frameTpLin, 1e-6f));
        const float maxTpDb  = (prevMaxTp > 1e-6f) ? (20.0f * std::log10(prevMaxTp)) : -90.0f;
        sumSqL = 0.0f;
        sumSqR = 0.0f;
        sumLR = 0.0f;
        sumSqK = 0.0f;
        band3SumSqL.fill(0.0f);
        band3SumSqR.fill(0.0f);
        band3SumLR.fill(0.0f);
        peakAbs = 0.0f;
        truePeakAbs = 0.0f;
        lowPolarityAcc = 0.0f;
        rmsBlockCount = 0;

        // Activity gate with ~1.5s hold (sample-rate normalized for 512-sample hops)
        const bool frameActive = (rmsDb > -65.0f);
        if (frameActive)
            holdFrames = std::max(64, static_cast<int>(std::round(1.5 * sampleRate / static_cast<double>(kHopSize))));
        else if (holdFrames > 0)
            --holdFrames;

        // 2. Copy ring buffer into FFT buffer in chronological order
        for (int i = 0; i < kFftSize; ++i)
        {
            const int src = (fifoIndex + i) & (kFftSize - 1);
            fftBuffer[static_cast<size_t>(i)] = fifo[static_cast<size_t>(src)];
        }
        std::fill(fftBuffer.begin() + kFftSize, fftBuffer.end(), 0.0f);
        window.multiplyWithWindowingTable(fftBuffer.data(), kFftSize);
        fft.performFrequencyOnlyForwardTransform(fftBuffer.data());

        // 3. Band energies, spectral centroid, flatness, and onset flux
        std::array<float, kNumFreqBands> bands {};
        float totalEnergy = 0.0f;
        float weightedLogFreq = 0.0f;
        float magSum = 0.0f;
        float logMagSum = 0.0f;
        float spectralFlux = 0.0f;
        int validBins = 0;

        const float binHz = static_cast<float>(sampleRate) / static_cast<float>(kFftSize);
        const float logMin = std::log2(20.0f);
        const float logRange = std::log2(20000.0f) - logMin;

        const int halfSize = kFftSize / 2;
        for (int bin = 1; bin < halfSize; ++bin)
        {
            const float mag = fftBuffer[static_cast<size_t>(bin)];
            const float power = mag * mag;
            totalEnergy += power;

            const float freq = static_cast<float>(bin) * binHz;
            const float logNorm = std::clamp((std::log2(std::max(freq, 20.0f)) - logMin) / logRange, 0.0f, 1.0f);
            weightedLogFreq += power * logNorm;

            magSum += mag;
            logMagSum += std::log(mag + 1e-9f);
            ++validBins;

            const float diff = mag - prevMagnitudes[static_cast<size_t>(bin)];
            if (diff > 0.0f)
                spectralFlux += diff;
            prevMagnitudes[static_cast<size_t>(bin)] = mag;
        }

        for (int b = 0; b < kNumFreqBands; ++b)
        {
            float e = 0.0f;
            const int startBin = bandBinEdges[static_cast<size_t>(b)];
            const int endBin = std::min(halfSize, std::max(bandBinEdges[static_cast<size_t>(b + 1)], startBin + 1));
            for (int bin = startBin; bin < endBin; ++bin)
            {
                const float mag = fftBuffer[static_cast<size_t>(bin)];
                e += mag * mag;
            }
            bands[static_cast<size_t>(b)] = e;
        }

        const float normTotal = totalEnergy + 1e-12f;
        for (int b = 0; b < kNumFreqBands; ++b)
        {
            bands[static_cast<size_t>(b)] /= normTotal;
            liveBandWeights[static_cast<size_t>(b)].store(
                frameActive ? std::clamp(std::sqrt(std::max(0.0f, bands[static_cast<size_t>(b)])), 0.0f, 1.0f) : 0.0f,
                std::memory_order_relaxed);
        }

        // Kick-vs-sustained-bass envelope evidence: unsmoothed hop RMS of low-dominant hops over the last ~1 s.
        // A pulsed kick decays between hits (high peak/mean); a held sub or bass line stays near its mean.
        const bool lowActiveHop = frameActive && (bands[0] + bands[1]) >= 0.35f;
        pulseHopRms[static_cast<size_t>(pulseRingWrite)] = lowActiveHop ? rms : -1.0f;
        pulseRingWrite = (pulseRingWrite + 1) % pulseRingLength;
        pulseRingFilled = std::min(pulseRingFilled + 1, pulseRingLength);
        int pulseLowHops = 0;
        float pulseRmsSum = 0.0f;
        float pulseRmsPeak = 0.0f;
        for (int i = 0; i < pulseRingFilled; ++i)
        {
            const float hopRms = pulseHopRms[static_cast<size_t>(i)];
            if (hopRms < 0.0f)
                continue;
            ++pulseLowHops;
            pulseRmsSum += hopRms;
            pulseRmsPeak = std::max(pulseRmsPeak, hopRms);
        }
        if (pulseLowHops >= std::max(4, pulseRingLength / 4) && pulseRmsSum > 1.0e-9f)
        {
            const float ratio = std::clamp(pulseRmsPeak * static_cast<float>(pulseLowHops) / pulseRmsSum, 1.0f, 20.0f);
            smoothed.lowPulseRatio = smoothed.lowPulseRatio <= 0.0f
                ? ratio : smoothed.lowPulseRatio + 0.05f * (ratio - smoothed.lowPulseRatio);
        }

        std::array<float, kNumBands24> bands24Inst {};
        for (int b = 0; b < kNumBands24; ++b)
        {
            float e = 0.0f;
            const int sBin = band24BinEdges[static_cast<size_t>(b)];
            const int eBin = std::min(halfSize, std::max(band24BinEdges[static_cast<size_t>(b + 1)], sBin + 1));
            for (int bin = sBin; bin < eBin; ++bin)
            {
                const float mag = fftBuffer[static_cast<size_t>(bin)];
                e += mag * mag;
            }
            bands24Inst[static_cast<size_t>(b)] = e / normTotal;
            liveBand24Weights[static_cast<size_t>(b)].store(
                frameActive ? std::clamp(std::sqrt(std::max(0.0f, bands24Inst[static_cast<size_t>(b)])), 0.0f, 1.0f) : 0.0f,
                std::memory_order_relaxed);
        }

        const float centroid = (totalEnergy > 1e-12f) ? std::clamp(weightedLogFreq / totalEnergy, 0.0f, 1.0f) : 0.5f;

        float flatness = 0.0f;
        if (validBins > 0 && magSum > 1e-9f)
        {
            const float geomMean = std::exp(logMagSum / static_cast<float>(validBins));
            const float arithMean = magSum / static_cast<float>(validBins);
            flatness = std::clamp(geomMean / (arithMean + 1e-9f), 0.0f, 1.0f);
        }

        const float normFlux = (magSum > 1e-6f) ? std::clamp(spectralFlux / (magSum + 1e-6f), 0.0f, 1.0f) : 0.0f;
        const float transientScore = std::clamp(0.55f * crest + 0.45f * normFlux, 0.0f, 1.0f);

        // 3b. Narrow-band harsh resonance spike detection (450 Hz - 6500 Hz, protects <450 Hz musical fundamentals)
        const int resMinBin = std::clamp(static_cast<int>(std::round(450.0f / binHz)), 4, halfSize - 5);
        const int resMaxBin = std::clamp(static_cast<int>(std::round(6500.0f / binHz)), resMinBin + 1, halfSize - 5);
        float bestRatio = 1.0f;
        float bestResFreq = smoothed.resonanceFreqHz;
        int bestResBin = -1;

        for (int bin = resMinBin; bin < resMaxBin; ++bin)
        {
            const float mag = fftBuffer[static_cast<size_t>(bin)];
            if (mag < 1e-4f)
                continue;
            // Local 6-bin neighborhood baseline (excluding +/-1 immediate neighbors)
            const float localAvg = (fftBuffer[static_cast<size_t>(bin - 3)]
                                  + fftBuffer[static_cast<size_t>(bin - 2)]
                                  + fftBuffer[static_cast<size_t>(bin + 2)]
                                  + fftBuffer[static_cast<size_t>(bin + 3)]) * 0.25f + 1e-5f;
            const float ratio = mag / localAvg;
            if (ratio > bestRatio)
            {
                bestRatio = ratio;
                bestResBin = bin;
            }
        }
        if (bestResBin > 1 && bestResBin < halfSize - 1)
        {
            // v31.9: 3-point parabolic sub-bin interpolation for exact notch centering
            const float mL = fftBuffer[static_cast<size_t>(bestResBin - 1)];
            const float mC = fftBuffer[static_cast<size_t>(bestResBin)];
            const float mR = fftBuffer[static_cast<size_t>(bestResBin + 1)];
            const float denom = mL - 2.0f * mC + mR;
            const float delta = (std::abs(denom) > 1e-9f)
                ? std::clamp(0.5f * (mL - mR) / denom, -0.5f, 0.5f)
                : 0.0f;
            bestResFreq = (static_cast<float>(bestResBin) + delta) * binHz;
        }
        const float resSeverity = std::clamp((bestRatio - 2.2f) / 4.0f, 0.0f, 1.0f);

        // 3c. Dominant musical fundamental pitch detection (32 Hz - 1000 Hz)
        const int pitchMinBin = std::clamp(static_cast<int>(std::round(32.0f / binHz)), 1, halfSize - 2);
        const int pitchMaxBin = std::clamp(static_cast<int>(std::round(1000.0f / binHz)), pitchMinBin + 1, halfSize - 2);
        float bestPitchScore = 0.0f;
        int bestPitchBin = -1;
        for (int bin = pitchMinBin; bin < pitchMaxBin; ++bin)
        {
            const float m0 = fftBuffer[static_cast<size_t>(bin)];
            const float m2 = (bin * 2 < halfSize) ? fftBuffer[static_cast<size_t>(bin * 2)] : 0.0f;
            const float score = m0 * (1.0f + 0.45f * m2); // Harmonic product reinforcement
            if (score > bestPitchScore)
            {
                bestPitchScore = score;
                bestPitchBin = bin;
            }
        }
        float detectedFundHz = 0.0f;
        int detectedMidi = -1;
        if (bestPitchBin > 0 && flatness < 0.55f && frameActive)
        {
            // Parabolic peak interpolation for sub-bin fundamental accuracy
            float delta = 0.0f;
            if (bestPitchBin > 1 && bestPitchBin < halfSize - 1)
            {
                const float ym = fftBuffer[static_cast<size_t>(bestPitchBin - 1)];
                const float y0 = fftBuffer[static_cast<size_t>(bestPitchBin)];
                const float yp = fftBuffer[static_cast<size_t>(bestPitchBin + 1)];
                const float denomP = ym - 2.0f * y0 + yp;
                if (std::abs(denomP) > 1e-6f)
                    delta = std::clamp(0.5f * (ym - yp) / denomP, -0.5f, 0.5f);
            }
            detectedFundHz = (static_cast<float>(bestPitchBin) + delta) * binHz;
            const float midiFloat = 69.0f + 12.0f * std::log2(std::max(detectedFundHz, 20.0f) / 440.0f);
            detectedMidi = std::clamp(static_cast<int>(std::round(midiFloat)), 0, 127);
        }

        // v27.0 Spectral Tilt (dB): high-mid/air (1.2-12kHz) vs low-body (80-500Hz)
        const float lowBodyE = bands[1] + bands[2] + 1e-5f;
        const float hiAirE   = bands[4] + bands[5] + bands[6] + 1e-5f;
        const float instTiltDb = std::clamp(10.0f * std::log10(hiAirE / lowBodyE), -12.0f, 12.0f);

        // True ITU-R BS.1770 K-weighted LUFS from 2-stage biquad filter
        const float instLufs = -0.691f + 10.0f * std::log10(std::max(meanSqK, 1e-10f));
        const float instPlr = std::clamp(peakDb - instLufs, 2.0f, 24.0f);

        // 4. Smooth features (faster when active, hold LUFS/PLR during silent pauses)
        const float alpha = frameActive ? 0.12f : 0.015f;
        smoothed.rmsLinear = smoothed.rmsLinear + 0.25f * (rms - smoothed.rmsLinear);
        smoothed.rmsDb = 20.0f * std::log10(std::max(smoothed.rmsLinear, 1e-6f));
        smoothed.truePeakDbTp = instTpDb;
        smoothed.maxTruePeakDbTp = maxTpDb;
        if (lufsIntegratedDirty && lufsAbsoluteCount > 0)
        {
            const double relativeGate = (lufsAbsoluteEnergy / static_cast<double>(lufsAbsoluteCount)) * 0.1;
            const double gateLufs = -0.691 + 10.0 * std::log10(relativeGate);
            const int firstBin = std::clamp(static_cast<int>(std::floor((gateLufs + 70.0) * 10.0)),
                                            0, kLufsHistogramBins - 1);
            double gatedEnergy = 0.0;
            uint64_t gatedCount = 0;
            for (int i = firstBin; i < kLufsHistogramBins; ++i)
            {
                gatedEnergy += lufsHistogramEnergy[static_cast<size_t>(i)];
                gatedCount += lufsHistogramCounts[static_cast<size_t>(i)];
            }
            if (gatedCount > 0)
                smoothed.integratedLufs = std::clamp(
                    static_cast<float>(-0.691 + 10.0 * std::log10(gatedEnergy / static_cast<double>(gatedCount))),
                    -70.0f, 6.0f);
            lufsIntegratedDirty = false;
        }
        if (lufsRingCount > 0)
        {
            double absSum = 0.0;
            for (int i = 0; i < lufsRingCount; ++i)
                absSum += static_cast<double>(lufsGateRing[static_cast<size_t>(i)]);
            // v44.0: EBU Tech 3342 Loudness Range (LRA): -20 LU relative gate, 10th to 95th percentile span (zero heap allocs)
            if (lufsRingCount >= 4)
            {
                const double lraRelGate = (absSum / static_cast<double>(lufsRingCount)) * 0.01; // -20 LU relative threshold
                std::array<float, 256> lraDb {};
                int lraCnt = 0;
                for (int i = 0; i < lufsRingCount; ++i)
                {
                    const double v = static_cast<double>(lufsGateRing[static_cast<size_t>(i)]);
                    if (v >= lraRelGate)
                        lraDb[static_cast<size_t>(lraCnt++)] = -0.691f + 10.0f * std::log10(static_cast<float>(std::max(v, 1e-9)));
                }
                if (lraCnt >= 4)
                {
                    std::sort(lraDb.begin(), lraDb.begin() + lraCnt);
                    const int idx10 = std::clamp(static_cast<int>(std::floor(0.10f * static_cast<float>(lraCnt - 1))), 0, lraCnt - 1);
                    const int idx95 = std::clamp(static_cast<int>(std::ceil(0.95f * static_cast<float>(lraCnt - 1))), 0, lraCnt - 1);
                    smoothed.loudnessRangeLu = std::clamp(lraDb[static_cast<size_t>(idx95)] - lraDb[static_cast<size_t>(idx10)], 0.0f, 35.0f);
                }
            }
        }
        smoothed.isActive = (holdFrames > 0);

        if (frameActive)
        {
            smoothed.shortTermLufs += 0.06f * (instLufs - smoothed.shortTermLufs);
            smoothed.dynamicRangePlr += 0.08f * (instPlr - smoothed.dynamicRangePlr);
            for (int b = 0; b < kNumFreqBands; ++b)
            {
                smoothed.bandEnergies[static_cast<size_t>(b)] +=
                    alpha * (bands[static_cast<size_t>(b)] - smoothed.bandEnergies[static_cast<size_t>(b)]);
            }
            for (int b = 0; b < kNumBands24; ++b)
            {
                smoothed.bands24[static_cast<size_t>(b)] +=
                    alpha * (bands24Inst[static_cast<size_t>(b)] - smoothed.bands24[static_cast<size_t>(b)]);
            }
            smoothed.centroidNorm += alpha * (centroid - smoothed.centroidNorm);
            smoothed.spectralTiltDb += alpha * (instTiltDb - smoothed.spectralTiltDb);
            smoothed.flatness += alpha * (flatness - smoothed.flatness);
            smoothed.transientRatio += alpha * (transientScore - smoothed.transientRatio);
            smoothed.stereoCorrelation += alpha * (corr - smoothed.stereoCorrelation);
            for (size_t k = 0; k < 3; ++k)
                smoothed.band3Corr[k] += alpha * (b3Corr[k] - smoothed.band3Corr[k]);
            if (resSeverity > 0.05f)
            {
                if (smoothed.resonanceSeverity < 0.12f)
                    smoothed.resonanceFreqHz = bestResFreq; // v32.0: Snap without midrange sweep when notch is off
                else
                    smoothed.resonanceFreqHz += 0.20f * (bestResFreq - smoothed.resonanceFreqHz);
            }
            smoothed.resonanceSeverity += 0.18f * (resSeverity - smoothed.resonanceSeverity);
            if (detectedMidi >= 0)
            {
                smoothed.fundamentalHz = detectedFundHz;
                smoothed.midiNote = detectedMidi;
            }
            smoothed.lowBandPhaseSign += 0.15f * (lowPolSign - smoothed.lowBandPhaseSign);
        }

        publishSnapshot(smoothed);
    }

    void publishSnapshot(const AudioFeatures& f) noexcept
    {
        audioThreadFeatures = f;
        featureSnapshots.publish(f);
    }

    juce::dsp::FFT fft;
    juce::dsp::WindowingFunction<float> window;

    double sampleRate = 44100.0;
    std::array<float, kFftSize> fifo {};
    std::array<float, kFftSize * 2> fftBuffer {};
    std::array<float, kFftSize / 2> prevMagnitudes {};
    std::array<int, kNumFreqBands + 1> bandBinEdges {};
    std::array<int, kNumBands24 + 1> band24BinEdges {};

    int fifoIndex = 0;
    int hopCounter = 0;
    static constexpr int kPulseRingCapacity = 512; // ~1 s of 512-sample hops up to 256 kHz
    std::array<float, kPulseRingCapacity> pulseHopRms {};
    int pulseRingLength = 86;
    int pulseRingWrite = 0;
    int pulseRingFilled = 0;
    float sumSqL = 0.0f;
    float sumSqR = 0.0f;
    float sumLR = 0.0f;
    float sumSqK = 0.0f;
    float truePeakAbs = 0.0f;
    std::array<float, 12> tpHistL {};
    std::array<float, 12> tpHistR {};
    std::array<float, 256> lufsGateRing {};
    int lufsRingWrite = 0;
    int lufsRingCount = 0;
    static constexpr int kLufsHistogramBins = 1101; // 0.1 LU bins from -70 to +40 LUFS
    std::array<uint64_t, kLufsHistogramBins> lufsHistogramCounts {};
    std::array<double, kLufsHistogramBins> lufsHistogramEnergy {};
    uint64_t lufsAbsoluteCount = 0;
    double lufsAbsoluteEnergy = 0.0;
    bool lufsIntegratedDirty = false;
    double lufsBlockKAccum = 0.0;
    int lufsBlockSamples = 0;
    std::atomic<float> heldMaxTruePeakLin { 0.0f };
    std::atomic<bool> resetLoudnessRequested { false };
    std::atomic<uint32_t> requestedAnalysisPeakEpoch { 0 };
    std::atomic<uint32_t> publishedAnalysisPeakEpoch { 0 };
    std::atomic<float> analysisPeakLinear { 0.0f };
    uint32_t activeAnalysisPeakEpoch = 0;
    int analysisPeakWarmup = 0;
    std::array<std::atomic<float>, kNumFreqBands> liveBandWeights {};
    std::array<std::atomic<float>, kNumBands24> liveBand24Weights {};

public:
    // ITU-R BS.1770-4 Table 4 official 4-phase x 12-tap polyphase True-Peak FIR
    static float ituTruePeak4x(const std::array<float, 12>& h) noexcept
    {
        const auto& kPhases = truePeakPhases;
        float maxAbs = std::abs(h[6]);
#if defined(SMARTASS_HAS_SSE2)
        // Reverse history into aligned order once, then run 3 SSE2 4-wide SIMD dot products per phase
        alignas(16) const float rev[12] = {
            h[11], h[10], h[9], h[8], h[7], h[6], h[5], h[4], h[3], h[2], h[1], h[0]
        };
        const __m128 r0 = _mm_loadu_ps(rev);
        const __m128 r1 = _mm_loadu_ps(rev + 4);
        const __m128 r2 = _mm_loadu_ps(rev + 8);
        for (int p = 0; p < 4; ++p)
        {
            __m128 sum = _mm_mul_ps(_mm_loadu_ps(kPhases[p]), r0);
            sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(kPhases[p] + 4), r1));
            sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(kPhases[p] + 8), r2));
            alignas(16) float lanes[4];
            _mm_store_ps(lanes, sum);
            const float acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            maxAbs = std::max(maxAbs, std::abs(acc));
        }
#else
        for (int p = 0; p < 4; ++p)
        {
            float acc = 0.0f;
            for (int t = 0; t < 12; ++t)
                acc += kPhases[p][t] * h[static_cast<size_t>(11 - t)];
            maxAbs = std::max(maxAbs, std::abs(acc));
        }
#endif
        return maxAbs;
    }

private:
    float k1b0 = 1.0f, k1b1 = 0.0f, k1b2 = 0.0f, k1a1 = 0.0f, k1a2 = 0.0f;
    float k2b0 = 1.0f, k2b1 = 0.0f, k2b2 = 0.0f, k2a1 = 0.0f, k2a2 = 0.0f;
    float k1z1 = 0.0f, k1z2 = 0.0f, k2z1 = 0.0f, k2z2 = 0.0f;
    float k1z1R = 0.0f, k1z2R = 0.0f, k2z1R = 0.0f, k2z2R = 0.0f;
    float peakAbs = 0.0f;
    float lowPolarityAcc = 0.0f;
    float lowLpState = 0.0f;
    float lowLpCoeff = 0.017f;
    float corrLp200Coeff = 0.028f, corrLp2kCoeff = 0.24f;
    float corrLp200L = 0.0f, corrLp200R = 0.0f, corrLp2kL = 0.0f, corrLp2kR = 0.0f;
    std::array<float, 3> band3SumSqL {}, band3SumSqR {}, band3SumLR {};
    int rmsBlockCount = 0;
    int holdFrames = 0;

    AudioFeatures smoothed {};
    AudioFeatures audioThreadFeatures {};
    AnalyzerSnapshot<AudioFeatures> featureSnapshots;

    ScopeSnapshot scopeWriteBuf {};
    AnalyzerSnapshot<ScopeSnapshot> scopeSnapshots;
    int scopeWriteIdx = 0;
    int scopeDecim = 0;
};

} // namespace aiautopan
