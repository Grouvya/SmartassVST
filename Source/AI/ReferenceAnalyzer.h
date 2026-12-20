#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_dsp/juce_dsp.h>
#include "AudioFeatures.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace aiautopan
{

struct ReferenceProfile
{
    bool valid = false;
    std::string fileName;
    std::array<float, kNumFreqBands> bandEnergies {};
    std::array<float, kNumBands24> bands24 {};
    float avgStereoWidth = 0.5f;
    float estimatedLufs = -9.5f; // v14.0: Reference target loudness for 1-Click Reference Clone
    float estimatedPlr = 7.5f;   // v14.0: Reference dynamic punch / crest factor (dB)
};

// v43.0 / v44.0: Pre-decoded Reference Track audio buffer + Auto Loudest Chorus/Drop Loop points
struct ReferenceAudioData
{
    bool valid = false;
    bool truncated = false;
    double sampleRate = 44100.0;
    float referenceLufs = -9.5f;
    int chorusLoopStartSample = 0;
    int chorusLoopEndSample = 0;
    ReferenceProfile profile;
    juce::AudioBuffer<float> stereoBuffer;
};

/**
 * Offline Reference Track Analyzer ("Mix Like This Track").
 * Loads WAV / AIFF / FLAC / MP3 via JUCE AudioFormatManager, samples up to
 * 60 evenly-spaced FFT windows across the track, and extracts its 8-band
 * tonal balance and stereo width target for the entire linked mix.
 */
class ReferenceAnalyzer
{
public:
    static ReferenceProfile analyzeFile(const juce::File& file)
    {
        ReferenceProfile profile;
        if (!file.existsAsFile())
            return profile;

        juce::AudioFormatManager formatManager;
        formatManager.registerBasicFormats();

        std::unique_ptr<juce::AudioFormatReader> reader(formatManager.createReaderFor(file));
        if (reader == nullptr || reader->lengthInSamples < 2048 || reader->sampleRate < 8000.0)
            return profile;

        constexpr int kFftSize = 1024;
        constexpr int kNumFrames = 60;
        const int64_t totalLen = reader->lengthInSamples;
        const int64_t startOffset = totalLen / 10; // Skip silent intro
        const int64_t usableLen = std::max<int64_t>(kFftSize, totalLen - 2 * startOffset);
        const int64_t step = std::max<int64_t>(kFftSize, usableLen / kNumFrames);

        juce::AudioBuffer<float> buf(static_cast<int>(std::min<unsigned int>(2, reader->numChannels)), kFftSize);
        std::vector<juce::AudioBuffer<float>> slices;
        slices.reserve(kNumFrames);
        for (int f = 0; f < kNumFrames; ++f)
        {
            const int64_t pos = startOffset + static_cast<int64_t>(f) * step;
            if (pos + kFftSize > totalLen)
                break;
            buf.clear();
            if (reader->read(&buf, 0, kFftSize, pos, true, true))
                slices.push_back(buf);
        }

        profile = analyzeFrames(slices, reader->sampleRate);
        if (profile.valid)
            profile.fileName = file.getFileName().toStdString();
        return profile;
    }

    static std::shared_ptr<ReferenceAudioData> loadAudioForAudition(const juce::File& file, float measuredLufs)
    {
        auto out = std::make_shared<ReferenceAudioData>();
        if (!file.existsAsFile())
            return out;

        juce::AudioFormatManager formatManager;
        formatManager.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> reader(formatManager.createReaderFor(file));
        if (reader == nullptr || reader->lengthInSamples < 512 || reader->sampleRate < 8000.0)
            return out;

        // Cap audition buffer to 10 minutes max to bound memory cleanly
        const int64_t maxSamples = static_cast<int64_t>(reader->sampleRate * 600.0);
        const int numSamples = static_cast<int>(std::min<int64_t>(reader->lengthInSamples, maxSamples));
        out->truncated = reader->lengthInSamples > maxSamples;
        out->stereoBuffer.setSize(2, numSamples, false, true, false);
        if (!reader->read(&out->stereoBuffer, 0, numSamples, 0, true, true))
            return out;
        if (reader->numChannels == 1)
            out->stereoBuffer.copyFrom(1, 0, out->stereoBuffer, 0, 0, numSamples);

        out->sampleRate = reader->sampleRate;
        out->referenceLufs = measuredLufs;

        // v44.0: Automatically locate the loudest ~16-second Chorus / Drop loop region
        const int targetWin = std::clamp(static_cast<int>(reader->sampleRate * 16.0),
                                         std::min(numSamples, 2048),
                                         std::max(std::min(numSamples, 2048), numSamples / 2));
        if (numSamples > targetWin + 1024)
        {
            const int hop = std::max(1024, static_cast<int>(reader->sampleRate * 0.5));
            const float* bL = out->stereoBuffer.getReadPointer(0);
            const float* bR = out->stereoBuffer.getReadPointer(1);
            double bestEnergy = -1.0;
            int bestStart = 0;
            for (int start = 0; start + targetWin <= numSamples; start += hop)
            {
                double e = 0.0;
                for (int k = start; k < start + targetWin; k += 16)
                    e += static_cast<double>(bL[k]) * bL[k] + static_cast<double>(bR[k]) * bR[k];
                if (e > bestEnergy)
                {
                    bestEnergy = e;
                    bestStart = start;
                }
            }
            out->chorusLoopStartSample = bestStart;
            out->chorusLoopEndSample = bestStart + targetWin;
        }
        else
        {
            out->chorusLoopStartSample = 0;
            out->chorusLoopEndSample = numSamples;
        }

        out->valid = true;
        return out;
    }

    static ReferenceProfile analyzeFrames(const std::vector<juce::AudioBuffer<float>>& framesIn, double sampleRate)
    {
        ReferenceProfile profile;
        if (framesIn.empty() || sampleRate < 8000.0)
            return profile;

        constexpr int kFftOrder = 10;
        constexpr int kFftSize = 1 << kFftOrder;
        juce::dsp::FFT fft(kFftOrder);
        juce::dsp::WindowingFunction<float> window(kFftSize, juce::dsp::WindowingFunction<float>::hann);

        static constexpr std::array<float, kNumFreqBands + 1> kEdges = {
            20.0f, 80.0f, 200.0f, 500.0f, 1200.0f, 3000.0f, 6000.0f, 12000.0f, 20000.0f
        };
        const float binHz = static_cast<float>(sampleRate) / static_cast<float>(kFftSize);
        const int maxBin = kFftSize / 2;
        std::array<int, kNumFreqBands + 1> bandBins {};
        for (int b = 0; b <= kNumFreqBands; ++b)
            bandBins[static_cast<size_t>(b)] = std::clamp(static_cast<int>(std::round(kEdges[static_cast<size_t>(b)] / binHz)), 1, maxBin);
        for (int b = 0; b < kNumFreqBands; ++b)
            if (bandBins[static_cast<size_t>(b + 1)] <= bandBins[static_cast<size_t>(b)])
                bandBins[static_cast<size_t>(b + 1)] = std::min(maxBin, bandBins[static_cast<size_t>(b)] + 1);

        static constexpr std::array<float, kNumBands24 + 1> kEdges24 = {
            20.0f, 35.0f, 50.0f, 70.0f, 100.0f, 140.0f, 200.0f, 250.0f,
            315.0f, 400.0f, 500.0f, 630.0f, 800.0f, 1000.0f, 1250.0f, 1600.0f,
            2000.0f, 2500.0f, 3150.0f, 4000.0f, 5000.0f, 6300.0f, 8000.0f, 12000.0f, 20000.0f
        };
        std::array<int, kNumBands24 + 1> bandBins24 {};
        for (int b = 0; b <= kNumBands24; ++b)
            bandBins24[static_cast<size_t>(b)] = std::clamp(static_cast<int>(std::round(kEdges24[static_cast<size_t>(b)] / binHz)), 1, maxBin);
        for (int b = 0; b < kNumBands24; ++b)
            if (bandBins24[static_cast<size_t>(b + 1)] <= bandBins24[static_cast<size_t>(b)])
                bandBins24[static_cast<size_t>(b + 1)] = std::min(maxBin, bandBins24[static_cast<size_t>(b)] + 1);

        // ITU-R BS.1770 2-stage K-weighting coefficients
        auto makeBiquad = [sampleRate](double f0, double Q, double dbGain, bool isShelf) {
            struct Coeffs { double b0, b1, b2, a1, a2; };
            if (isShelf)
            {
                const double K = std::tan(3.14159265358979323846 * f0 / sampleRate);
                const double Vh = std::pow(10.0, dbGain / 20.0);
                const double Vb = std::pow(Vh, 0.4996667741545416);
                const double a0 = 1.0 + K / Q + K * K;
                return Coeffs {
                    (Vh + Vb * K / Q + K * K) / a0,
                    2.0 * (K * K - Vh) / a0,
                    (Vh - Vb * K / Q + K * K) / a0,
                    2.0 * (K * K - 1.0) / a0,
                    (1.0 - K / Q + K * K) / a0
                };
            }
            const double K = std::tan(3.14159265358979323846 * f0 / sampleRate);
            const double a0 = 1.0 + K / Q + K * K;
            return Coeffs { 1.0 / a0, -2.0 / a0, 1.0 / a0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0 };
        };
        const auto k1 = makeBiquad(1681.974450955533, 0.7071752369554196, 3.999843853973347, true);
        const auto k2 = makeBiquad(38.13547087602444, 0.5003270373238773, 0.0, false);

        struct FrameStats
        {
            std::array<double, kNumFreqBands> bands {};
            std::array<double, kNumBands24> bands24 {};
            double width = 0.0;
            double meanSqK = 0.0;
            double peak = 0.0;
        };

        std::vector<FrameStats> frames;
        frames.reserve(framesIn.size());
        std::array<float, kFftSize * 2> fftBufL {};
        std::array<float, kFftSize * 2> fftBufR {};

        for (const auto& buf : framesIn)
        {
            if (buf.getNumSamples() < kFftSize || buf.getNumChannels() < 1)
                continue;

            const float* l = buf.getReadPointer(0);
            const float* r = (buf.getNumChannels() > 1) ? buf.getReadPointer(1) : l;

            double sumSqL = 0.0, sumSqR = 0.0, sumLR = 0.0, sumSqK = 0.0;
            float framePeak = 0.0f;
            double z11L = 0.0, z12L = 0.0, z21L = 0.0, z22L = 0.0;
            double z11R = 0.0, z12R = 0.0, z21R = 0.0, z22R = 0.0;

            for (int i = 0; i < kFftSize; ++i)
            {
                const float sl = l[i];
                const float sr = r[i];
                fftBufL[static_cast<size_t>(i)] = sl;
                fftBufR[static_cast<size_t>(i)] = sr;
                sumSqL += static_cast<double>(sl) * sl;
                sumSqR += static_cast<double>(sr) * sr;
                sumLR  += static_cast<double>(sl) * sr;
                framePeak = std::max(framePeak, std::max(std::abs(sl), std::abs(sr)));

                auto runK = [&](double x, double& z11, double& z12, double& z21, double& z22) {
                    const double y1 = k1.b0 * x + z11;
                    z11 = k1.b1 * x - k1.a1 * y1 + z12;
                    z12 = k1.b2 * x - k1.a2 * y1;
                    const double y2 = k2.b0 * y1 + z21;
                    z21 = k2.b1 * y1 - k2.a1 * y2 + z22;
                    z22 = k2.b2 * y1 - k2.a2 * y2;
                    return y2;
                };
                const double kwL = runK(sl, z11L, z12L, z21L, z22L);
                const double kwR = runK(sr, z11R, z12R, z21R, z22R);
                sumSqK += 0.5 * (kwL * kwL + kwR * kwR);
            }
            std::fill(fftBufL.begin() + kFftSize, fftBufL.end(), 0.0f);
            std::fill(fftBufR.begin() + kFftSize, fftBufR.end(), 0.0f);

            const double rms = std::sqrt(0.5 * (sumSqL + sumSqR) / kFftSize);
            if (rms < 0.005)
                continue;

            window.multiplyWithWindowingTable(fftBufL.data(), kFftSize);
            window.multiplyWithWindowingTable(fftBufR.data(), kFftSize);
            fft.performFrequencyOnlyForwardTransform(fftBufL.data());
            fft.performFrequencyOnlyForwardTransform(fftBufR.data());

            FrameStats fs;
            fs.meanSqK = sumSqK / kFftSize;
            fs.peak = static_cast<double>(framePeak);
            const double corr = (sumSqL * sumSqR > 1e-12) ? std::clamp(sumLR / std::sqrt(sumSqL * sumSqR), -1.0, 1.0) : 1.0;
            fs.width = std::clamp(1.0 - std::max(0.0, corr), 0.0, 1.0);

            double frameTotal = 1e-12;
            for (int b = 0; b < kNumFreqBands; ++b)
            {
                double e = 0.0;
                for (int bin = bandBins[static_cast<size_t>(b)]; bin < bandBins[static_cast<size_t>(b + 1)]; ++bin)
                {
                    const double mL = fftBufL[static_cast<size_t>(bin)];
                    const double mR = fftBufR[static_cast<size_t>(bin)];
                    e += 0.5 * (mL * mL + mR * mR);
                }
                fs.bands[static_cast<size_t>(b)] = e;
                frameTotal += e;
            }
            for (int b = 0; b < kNumFreqBands; ++b)
                fs.bands[static_cast<size_t>(b)] /= frameTotal;

            double frameTotal24 = 1e-12;
            for (int b24 = 0; b24 < kNumBands24; ++b24)
            {
                double e24 = 0.0;
                for (int bin = bandBins24[static_cast<size_t>(b24)]; bin < bandBins24[static_cast<size_t>(b24 + 1)]; ++bin)
                {
                    const double mL = fftBufL[static_cast<size_t>(bin)];
                    const double mR = fftBufR[static_cast<size_t>(bin)];
                    e24 += 0.5 * (mL * mL + mR * mR);
                }
                fs.bands24[static_cast<size_t>(b24)] = e24;
                frameTotal24 += e24;
            }
            for (int b24 = 0; b24 < kNumBands24; ++b24)
                fs.bands24[static_cast<size_t>(b24)] /= frameTotal24;

            frames.push_back(fs);
        }

        if (frames.empty())
            return profile;

        // v32.2 ITU-style -10 LU relative loudness gate so breakdowns don't skew Chorus/Drop reference
        double meanKAll = 0.0;
        for (const auto& f : frames)
            meanKAll += f.meanSqK;
        meanKAll /= static_cast<double>(frames.size());
        const double relGateK = meanKAll * 0.1;

        std::array<double, kNumFreqBands> accumBands {};
        std::array<double, kNumBands24> accumBands24 {};
        double accumWidth = 0.0, accumK = 0.0, accumPeak = 0.0;
        int gatedCount = 0;
        for (const auto& f : frames)
        {
            if (f.meanSqK < relGateK)
                continue;
            for (int b = 0; b < kNumFreqBands; ++b)
                accumBands[static_cast<size_t>(b)] += f.bands[static_cast<size_t>(b)];
            for (int b24 = 0; b24 < kNumBands24; ++b24)
                accumBands24[static_cast<size_t>(b24)] += f.bands24[static_cast<size_t>(b24)];
            accumWidth += f.width;
            accumK += f.meanSqK;
            accumPeak += f.peak;
            ++gatedCount;
        }
        if (gatedCount == 0)
        {
            for (const auto& f : frames)
            {
                for (int b = 0; b < kNumFreqBands; ++b)
                    accumBands[static_cast<size_t>(b)] += f.bands[static_cast<size_t>(b)];
                for (int b24 = 0; b24 < kNumBands24; ++b24)
                    accumBands24[static_cast<size_t>(b24)] += f.bands24[static_cast<size_t>(b24)];
                accumWidth += f.width;
                accumK += f.meanSqK;
                accumPeak += f.peak;
                ++gatedCount;
            }
        }

        double sum = 1e-12;
        for (int b = 0; b < kNumFreqBands; ++b)
        {
            profile.bandEnergies[static_cast<size_t>(b)] = static_cast<float>(accumBands[static_cast<size_t>(b)] / gatedCount);
            sum += profile.bandEnergies[static_cast<size_t>(b)];
        }
        for (int b = 0; b < kNumFreqBands; ++b)
            profile.bandEnergies[static_cast<size_t>(b)] = static_cast<float>(profile.bandEnergies[static_cast<size_t>(b)] / sum);

        double sum24 = 1e-12;
        for (int b24 = 0; b24 < kNumBands24; ++b24)
        {
            profile.bands24[static_cast<size_t>(b24)] = static_cast<float>(accumBands24[static_cast<size_t>(b24)] / gatedCount);
            sum24 += profile.bands24[static_cast<size_t>(b24)];
        }
        for (int b24 = 0; b24 < kNumBands24; ++b24)
            profile.bands24[static_cast<size_t>(b24)] = static_cast<float>(profile.bands24[static_cast<size_t>(b24)] / sum24);

        profile.avgStereoWidth = static_cast<float>(accumWidth / gatedCount);
        const double avgK = std::max(1e-10, accumK / gatedCount);
        const double avgPeak = std::max(std::sqrt(avgK), accumPeak / gatedCount);
        profile.estimatedLufs = std::clamp(static_cast<float>(-0.691 + 10.0 * std::log10(avgK)), -20.0f, -4.5f);
        profile.estimatedPlr  = std::clamp(static_cast<float>(20.0 * std::log10(avgPeak / std::sqrt(avgK))), 3.5f, 16.0f);
        profile.valid = true;
        return profile;
    }
};

} // namespace aiautopan
