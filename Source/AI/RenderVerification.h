#pragma once

#include "../DSP/SpectralAnalyzer.h"
#include "LoudnessGuidance.h"
#include <juce_audio_formats/juce_audio_formats.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace aiautopan
{

struct RenderAnalysisRange
{
    double startSeconds = 0.0;
    double durationSeconds = 0.0;
};

struct PeakFirstGainPlan
{
    bool valid = false;
    bool peakConstrained = false;
    float gainDb = 0.0f;
    float loudnessShortfallLu = 0.0f;
};

inline PeakFirstGainPlan planPeakFirstGain(float measuredLufs,
                                           float measuredTruePeakDbTp,
                                           float targetLufs,
                                           float peakCeilingDbTp,
                                           bool normalizeToTarget,
                                           float safetyMarginDb = 0.2f) noexcept
{
    PeakFirstGainPlan plan;
    if (!std::isfinite(measuredLufs) || !std::isfinite(measuredTruePeakDbTp)
        || !std::isfinite(targetLufs) || !std::isfinite(peakCeilingDbTp)
        || !std::isfinite(safetyMarginDb) || safetyMarginDb < 0.0f || safetyMarginDb > 2.0f)
        return plan;

    plan.valid = true;
    const float requestedGainDb = normalizeToTarget ? targetLufs - measuredLufs : 0.0f;
    const float peakLimitedGainDb = peakCeilingDbTp - measuredTruePeakDbTp - safetyMarginDb;
    plan.gainDb = std::min(requestedGainDb, peakLimitedGainDb);
    plan.peakConstrained = normalizeToTarget && requestedGainDb > plan.gainDb + 0.01f;
    if (plan.peakConstrained)
        plan.loudnessShortfallLu = std::max(0.0f, targetLufs - (measuredLufs + plan.gainDb));
    return plan;
}

struct RenderVerificationResult
{
    bool valid = false;
    bool cancelled = false;
    juce::String errorMessage;
    juce::String fileName;
    double sampleRate = 0.0;
    unsigned int channelCount = 0;
    int64_t sampleCount = 0;
    int64_t startSample = 0;
    bool isExcerpt = false;
    float integratedLufs = -70.0f;
    float loudnessRangeLu = 0.0f;
    float maxTruePeakDbTp = -90.0f;
    float maxSamplePeakDbfs = -90.0f;
    float stereoCorrelation = 1.0f;
    float monoFoldLossDb = 0.0f;
    bool stereoCorrelationAvailable = false;
    bool monoFoldAvailable = false;
    bool spectralBalanceAvailable = false;
    bool upperMidBalanceAvailable = false;
    bool lowBandMonoFoldAvailable = false;
    bool upperMidMonoFoldAvailable = false;
    float lowBandShareDb = -90.0f;
    float upperMidBandShareDb = -90.0f;
    float lowBandMonoFoldDb = 0.0f;
    float upperMidMonoFoldDb = 0.0f;
    float dcOffsetDbfs = -90.0f;
    int64_t clippedSampleCount = 0;
    int64_t nonFiniteSampleCount = 0;
    float targetLufs = -14.0f;
    bool hasPeakCeiling = false;
    float peakCeilingDbTp = -1.0f;

    double getDurationSeconds() const noexcept
    {
        return sampleRate > 0.0 ? static_cast<double>(sampleCount) / sampleRate : 0.0;
    }

    juce::String describeScope() const
    {
        return isExcerpt && sampleRate > 0.0
            ? "Selected passage: " + juce::String(static_cast<double>(startSample) / sampleRate, 3)
                + " s start, " + juce::String(getDurationSeconds(), 3) + " s duration"
            : "complete decoded file";
    }

    int getTechnicalChecksAvailable() const noexcept
    {
        return valid ? 3 + (monoFoldAvailable ? 1 : 0) + (hasPeakCeiling ? 1 : 0) : 0;
    }

    int getTechnicalChecksPassed() const noexcept
    {
        if (!valid)
            return 0;
        int passed = (integratedLufs > -70.0f && std::abs(integratedLufs - targetLufs) <= 1.0f ? 1 : 0)
                   + (clippedSampleCount == 0 && nonFiniteSampleCount == 0 ? 1 : 0)
                   + (dcOffsetDbfs <= -40.0f ? 1 : 0);
        if (monoFoldAvailable && monoFoldLossDb >= -2.5f)
            ++passed;
        if (hasPeakCeiling && maxTruePeakDbTp <= peakCeilingDbTp + 0.1f)
            ++passed;
        return passed;
    }

    int getTechnicalScorePercent() const noexcept
    {
        const int available = getTechnicalChecksAvailable();
        return available > 0
            ? static_cast<int>(std::lround(100.0 * getTechnicalChecksPassed() / available))
            : 0;
    }

    juce::String createSummary() const
    {
        if (!valid)
            return errorMessage.isNotEmpty() ? errorMessage : "The rendered audio could not be analyzed.";

        juce::String text;
        text << "File: " << fileName << "\n"
             << "Duration: " << juce::String(getDurationSeconds(), 1) << " seconds; "
             << juce::String(static_cast<int>(sampleRate)) << " Hz; "
             << juce::String(static_cast<int>(channelCount)) << " channel(s)\n"
             << "Scope: " << describeScope() << "\n\n"
             << "Integrated loudness: " << juce::String(integratedLufs, 1) << " LUFS-I; target "
             << juce::String(targetLufs, 1) << " LUFS ("
             << (std::abs(integratedLufs - targetLufs) <= 1.0f ? "within 1 LU" : "outside 1 LU") << ")\n"
             << "Loudness range: " << juce::String(loudnessRangeLu, 1) << " LU\n"
             << "Maximum true peak: " << juce::String(maxTruePeakDbTp, 2) << " dBTP\n"
             << "Maximum sample peak: " << juce::String(maxSamplePeakDbfs, 2) << " dBFS\n";
        text << "Stereo correlation: "
             << (stereoCorrelationAvailable ? juce::String(stereoCorrelation, 2) : "unavailable")
             << "; mono-fold level change: "
             << (monoFoldAvailable
                    ? juce::String(monoFoldLossDb, 2) + " dB (" + (monoFoldLossDb >= -2.5f ? "within check" : "review") + ")"
                    : (channelCount <= 1 ? "not applicable to mono" : "unavailable: insufficient stereo signal"))
             << "\n"
             << "20-160 Hz mono-fold level change: "
             << (lowBandMonoFoldAvailable ? juce::String(lowBandMonoFoldDb, 2) + " dB"
                                        : (channelCount <= 1 ? "not applicable to mono" : "unavailable: insufficient valid low-frequency data"))
             << " (relative to average channel energy; complete 4096-sample FFT windows)\n"
             << "2-6 kHz mono-fold level change: "
             << (upperMidMonoFoldAvailable ? juce::String(upperMidMonoFoldDb, 2) + " dB"
                                          : (channelCount <= 1 ? "not applicable to mono" : "unavailable: insufficient valid upper-mid data"))
             << " (relative to average channel energy; complete 4096-sample FFT windows)\n"
             << "DC offset: " << juce::String(dcOffsetDbfs, 1) << " dBFS ("
             << (dcOffsetDbfs <= -40.0f ? "within check" : "review") << ")\n"
             << "Technical delivery checks: " << getTechnicalChecksPassed() << "/"
             << getTechnicalChecksAvailable() << " (" << getTechnicalScorePercent()
             << "%; not a subjective mix-quality score)\n";

        if (hasPeakCeiling)
            text << "Configured true-peak ceiling: " << juce::String(peakCeilingDbTp, 1) << " dBTP ("
                 << (maxTruePeakDbTp <= peakCeilingDbTp + 0.1f ? "within ceiling" : "exceeds ceiling") << ")\n";
        else
            text << "True-peak ceiling check: unavailable; no active Auto Master ceiling is configured.\n";

        if (spectralBalanceAvailable)
        {
            text << "Spectral energy share, 20-160 Hz: " << juce::String(lowBandShareDb, 1)
                 << " dB relative to 20 Hz-20 kHz (or Nyquist).\n";
            if (upperMidBalanceAvailable)
                text << "Spectral energy share, 2-6 kHz: " << juce::String(upperMidBandShareDb, 1)
                     << " dB relative to the same range.\n";
            text << "These broad FFT measurements use complete 4096-sample windows; any shorter trailing segment is excluded. "
                    "They are not judgments of bass buildup or harshness; compare matching material and listen.\n";
        }
        else
            text << "Spectral energy shares: unavailable (insufficient valid spectral data).\n";

        if (lowBandMonoFoldAvailable && lowBandMonoFoldDb < -3.0f)
            text << "Listening cue: 20-160 Hz loses over 3 dB on mono fold-down; listen for bass cancellation.\n";
        if (upperMidMonoFoldAvailable && upperMidMonoFoldDb < -3.0f)
            text << "Listening cue: 2-6 kHz loses over 3 dB on mono fold-down; listen for upper-mid cancellation.\n";
        if (clippedSampleCount > 0)
            text << "Warning: " << juce::String(static_cast<int64_t>(clippedSampleCount))
                 << " samples reached or exceeded -0.0001 dBFS; inspect the render for clipping.\n";
        if (nonFiniteSampleCount > 0)
            text << "Warning: " << juce::String(static_cast<int64_t>(nonFiniteSampleCount))
                 << " samples were non-finite (NaN or infinity) and were excluded from these measurements.\n";
        if (integratedLufs <= -70.0f)
            text << "Warning: no program loudness above the absolute measurement gate was detected.\n";
        else if (integratedLufs < targetLufs - 1.0f)
        {
            const float gainCorrectionDb = targetLufs - integratedLufs;
            if (hasPeakCeiling && maxTruePeakDbTp + gainCorrectionDb > peakCeilingDbTp + 0.1f)
            {
                text << "Warning: a loudness-only gain correction of +" << juce::String(gainCorrectionDb, 1)
                     << " dB would put estimated true peak at "
                     << juce::String(maxTruePeakDbTp + gainCorrectionDb, 2) << " dBTP, above the configured ceiling. "
                        "Do not use gain alone; adjust limiting/dynamics and analyze the revised render.\n";
                const auto pressure = estimateLoudnessPeakPressure(
                    integratedLufs, targetLufs, maxTruePeakDbTp, peakCeilingDbTp);
                if (pressure && *pressure > 3.0f)
                    text << "Warning: the estimated peak overshoot is " << juce::String(*pressure, 1)
                         << " dB. Reaching the target may require substantial dynamics changes; "
                            "this is not measured limiter gain reduction.\n";
            }
            else if (hasPeakCeiling)
            {
                text << "Suggestion: approximately +" << juce::String(gainCorrectionDb, 1)
                     << " dB of gain would approach the loudness target, within the configured true-peak ceiling.\n";
            }
            else
                text << "Suggestion: approximately +" << juce::String(gainCorrectionDb, 1)
                     << " dB of gain would approach the loudness target; no peak ceiling is configured, so check headroom first.\n";
        }
        else if (integratedLufs > targetLufs + 1.0f)
            text << "Suggestion: approximately -" << juce::String(integratedLufs - targetLufs, 1)
                 << " dB of gain would approach the loudness target; re-check true peak afterward.\n";

        if (hasPeakCeiling && maxTruePeakDbTp > peakCeilingDbTp + 0.1f)
            text << "Suggestion: reduce the final output or limiter ceiling, then analyze the revised render.\n";
        text << "\nThese measurements describe only the analyzed audio; they do not certify sound quality or replace listening.";
        return text;
    }

    juce::String createMarkdownReport() const
    {
        juce::String md;
        md << "# Render Verification Report\n\n"
           << "- **Analyzed file:** " << fileName << "\n"
           << "- **Duration:** " << juce::String(getDurationSeconds(), 2) << " seconds\n"
           << "- **Format details:** " << juce::String(static_cast<int>(channelCount)) << " channel(s), "
           << juce::String(static_cast<int>(sampleRate)) << " Hz\n"
           << "- **Analysis scope:** " << describeScope() << " (" << juce::String(static_cast<int64_t>(sampleCount))
           << " frames)\n\n"
           << "## Loudness and Peak Checks\n\n"
           << "- **Integrated loudness:** " << juce::String(integratedLufs, 2) << " LUFS-I; target "
           << juce::String(targetLufs, 1) << " LUFS; delta "
           << (integratedLufs - targetLufs >= 0.0f ? "+" : "")
           << juce::String(integratedLufs - targetLufs, 2) << " LU\n"
           << "- **Loudness target check:** "
           << (std::abs(integratedLufs - targetLufs) <= 1.0f ? "within 1 LU" : "outside 1 LU") << "\n"
           << "- **Loudness range:** " << juce::String(loudnessRangeLu, 2) << " LU\n"
           << "- **Maximum true peak:** " << juce::String(maxTruePeakDbTp, 2) << " dBTP\n"
           << "- **Maximum sample peak:** " << juce::String(maxSamplePeakDbfs, 2) << " dBFS\n";
        md << "- **Stereo correlation:** "
           << (stereoCorrelationAvailable ? juce::String(stereoCorrelation, 3) : "unavailable") << "\n"
           << "- **Mono-fold level change:** "
           << (monoFoldAvailable
                ? juce::String(monoFoldLossDb, 2) + " dB; "
                    + (monoFoldLossDb >= -2.5f ? "within -2.5 dB check" : "review mono compatibility")
                : (channelCount <= 1 ? "not applicable to mono" : "unavailable: insufficient stereo signal")) << "\n"
           << "- **20-160 Hz mono-fold level change:** "
           << (lowBandMonoFoldAvailable ? juce::String(lowBandMonoFoldDb, 2) + " dB"
                                       : (channelCount <= 1 ? "not applicable to mono" : "unavailable: insufficient valid low-frequency data"))
           << " (complete 4096-sample FFT windows; listening cue, not a delivery check)\n"
           << "- **2-6 kHz mono-fold level change:** "
           << (upperMidMonoFoldAvailable ? juce::String(upperMidMonoFoldDb, 2) + " dB"
                                        : (channelCount <= 1 ? "not applicable to mono" : "unavailable: insufficient valid upper-mid data"))
           << " (complete 4096-sample FFT windows; listening cue, not a delivery check)\n"
           << "- **DC offset:** " << juce::String(dcOffsetDbfs, 2) << " dBFS; "
           << (dcOffsetDbfs <= -40.0f ? "within -40 dBFS check" : "review DC offset") << "\n"
           << "- **Technical delivery checks:** " << getTechnicalChecksPassed() << "/"
           << getTechnicalChecksAvailable() << " (" << getTechnicalScorePercent()
           << "%; configurable delivery checks only, not a subjective mix-quality score)\n";
        if (integratedLufs > -70.0f && std::abs(integratedLufs - targetLufs) > 1.0f)
        {
            const float gainCorrectionDb = targetLufs - integratedLufs;
            md << "- **Estimated true peak after loudness-only gain correction:** "
               << juce::String(maxTruePeakDbTp + gainCorrectionDb, 2)
               << " dBTP (estimate; processing and codec changes may alter the result)\n";
        }
        if (hasPeakCeiling)
            md << "- **Configured true-peak ceiling:** " << juce::String(peakCeilingDbTp, 1) << " dBTP; "
               << (maxTruePeakDbTp <= peakCeilingDbTp + 0.1f ? "within ceiling" : "exceeds ceiling") << "\n";
        else
            md << "- **True-peak ceiling check:** unavailable; no active Auto Master ceiling was configured.\n";
        md << "- **Samples at or above -0.0001 dBFS:** "
           << juce::String(static_cast<int64_t>(clippedSampleCount)) << "\n"
           << "- **Non-finite samples excluded:** "
           << juce::String(static_cast<int64_t>(nonFiniteSampleCount)) << "\n\n"
           << "## Interpretation\n\n" << createSummary()
           << "\n\nMeasurements are calculated from the analyzed audio only. They do not certify sound quality, "
              "delivery compliance, mono compatibility, or the absence of audible distortion; listen to the result "
              "and confirm the delivery requirements for its destination. The technical score only counts the checks shown above; "
              "it is not a measure of artistic quality.\n";
        return md;
    }
};

class RenderVerificationAnalyzer
{
    friend class OfflineBatchStemRenderer;

    static bool measureBufferTruePeakDbTp(const juce::AudioBuffer<float>& buffer,
                                          float& truePeakDbTp,
                                          const std::atomic<bool>* cancelRequested = nullptr)
    {
        std::array<float, 12> historyLeft {};
        std::array<float, 12> historyRight {};
        float peak = 0.0f;
        const int channels = buffer.getNumChannels();
        if (channels < 1)
            return false;

        for (int position = 0; position < buffer.getNumSamples(); ++position)
        {
            if ((position & 16383) == 0 && cancelRequested != nullptr
                && cancelRequested->load(std::memory_order_relaxed))
                return false;
            const float left = buffer.getSample(0, position);
            const float right = channels > 1 ? buffer.getSample(1, position) : left;
            if (!std::isfinite(left) || !std::isfinite(right))
                return false;
            for (size_t tap = 0; tap + 1 < historyLeft.size(); ++tap)
            {
                historyLeft[tap] = historyLeft[tap + 1];
                historyRight[tap] = historyRight[tap + 1];
            }
            historyLeft.back() = left;
            historyRight.back() = right;
            peak = std::max(peak, std::max(SpectralAnalyzer::ituTruePeak4x(historyLeft),
                                           SpectralAnalyzer::ituTruePeak4x(historyRight)));
        }
        for (size_t tail = 0; tail < historyLeft.size(); ++tail)
        {
            for (size_t tap = 0; tap + 1 < historyLeft.size(); ++tap)
            {
                historyLeft[tap] = historyLeft[tap + 1];
                historyRight[tap] = historyRight[tap + 1];
            }
            historyLeft.back() = historyRight.back() = 0.0f;
            peak = std::max(peak, std::max(SpectralAnalyzer::ituTruePeak4x(historyLeft),
                                           SpectralAnalyzer::ituTruePeak4x(historyRight)));
        }
        truePeakDbTp = 20.0f * std::log10(std::max(peak, 1.0e-9f));
        return std::isfinite(truePeakDbTp);
    }

    static bool measureBufferLoudness(const juce::AudioBuffer<float>& buffer, double sampleRate,
                                      float& integratedLufs, const std::atomic<bool>* cancelRequested = nullptr)
    {
        FullProgramMeter meter(sampleRate, 2);
        constexpr int blockSize = 8192;
        for (int position = 0; position < buffer.getNumSamples(); position += blockSize)
        {
            if (cancelRequested != nullptr && cancelRequested->load(std::memory_order_relaxed))
                return false;
            const int count = std::min(blockSize, buffer.getNumSamples() - position);
            meter.pushBlock(buffer.getReadPointer(0) + position, buffer.getReadPointer(1) + position, count);
        }
        integratedLufs = meter.finish().integratedLufs;
        return true;
    }

public:
    static RenderVerificationResult analyzeFile(const juce::File& file,
                                                float targetLufs,
                                                bool hasPeakCeiling,
                                                float peakCeilingDbTp,
                                                const std::atomic<bool>* cancelRequested = nullptr,
                                                const RenderAnalysisRange* range = nullptr)
    {
        RenderVerificationResult result;
        result.fileName = file.getFileName();
        result.targetLufs = targetLufs;
        result.hasPeakCeiling = hasPeakCeiling;
        result.peakCeilingDbTp = peakCeilingDbTp;

        if (!file.existsAsFile())
        {
            result.errorMessage = "The selected file does not exist.";
            return result;
        }

        juce::AudioFormatManager formatManager;
        formatManager.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> reader(formatManager.createReaderFor(file));
        if (reader == nullptr)
        {
            result.errorMessage = "The selected file format could not be decoded.";
            return result;
        }
        if (reader->lengthInSamples <= 0 || !std::isfinite(reader->sampleRate)
            || reader->sampleRate < 8000.0 || reader->sampleRate > 384000.0)
        {
            result.errorMessage = "The selected file has an invalid duration or unsupported sample rate.";
            return result;
        }
        if (reader->numChannels == 0 || reader->numChannels > 2)
        {
            result.errorMessage = "Render verification supports mono or stereo files; this file has "
                                + juce::String(static_cast<int>(reader->numChannels)) + " channels.";
            return result;
        }

        result.sampleRate = reader->sampleRate;
        result.channelCount = reader->numChannels;
        result.sampleCount = reader->lengthInSamples;
        if (range != nullptr)
        {
            const double fileDuration = static_cast<double>(reader->lengthInSamples) / reader->sampleRate;
            if (!std::isfinite(range->startSeconds) || !std::isfinite(range->durationSeconds)
                || range->startSeconds < 0.0 || range->durationSeconds < 3.0
                || range->startSeconds >= fileDuration
                || range->durationSeconds > fileDuration - range->startSeconds)
            {
                result.errorMessage = "The passage must start within the file, last at least 3 seconds, and fit entirely within it.";
                return result;
            }
            result.startSample = static_cast<int64_t>(std::llround(range->startSeconds * reader->sampleRate));
            result.sampleCount = static_cast<int64_t>(std::llround(range->durationSeconds * reader->sampleRate));
            if (result.startSample >= reader->lengthInSamples
                || result.sampleCount > reader->lengthInSamples - result.startSample)
            {
                result.errorMessage = "The selected passage extends beyond the file after sample rounding.";
                return result;
            }
            result.isExcerpt = true;
        }

        FullProgramMeter meter(reader->sampleRate, reader->numChannels);
        constexpr int blockSize = 8192;
        juce::AudioBuffer<float> buffer(static_cast<int>(reader->numChannels), blockSize);
        int64_t position = result.startSample;
        const auto endPosition = result.startSample + result.sampleCount;
        while (position < endPosition)
        {
            if (cancelRequested != nullptr && cancelRequested->load(std::memory_order_relaxed))
            {
                result.cancelled = true;
                result.errorMessage = "Render verification was cancelled.";
                return result;
            }

            const int count = static_cast<int>(std::min<int64_t>(blockSize, endPosition - position));
            buffer.clear();
            if (!reader->read(&buffer, 0, count, position, true, reader->numChannels > 1))
            {
                result.errorMessage = "The selected file could not be read completely.";
                return result;
            }

            const float* left = buffer.getReadPointer(0);
            const float* right = reader->numChannels > 1 ? buffer.getReadPointer(1) : nullptr;
            meter.pushBlock(left, right, count);
            position += count;
        }

        const auto measurements = meter.finish();
        result.integratedLufs = measurements.integratedLufs;
        result.loudnessRangeLu = measurements.loudnessRangeLu;
        result.maxTruePeakDbTp = measurements.maxTruePeakDbTp;
        result.maxSamplePeakDbfs = measurements.maxSamplePeakDbfs;
        result.stereoCorrelation = measurements.stereoCorrelation;
        result.monoFoldLossDb = measurements.monoFoldLossDb;
        result.stereoCorrelationAvailable = measurements.stereoCorrelationAvailable;
        result.monoFoldAvailable = measurements.monoFoldAvailable;
        result.spectralBalanceAvailable = measurements.spectralBalanceAvailable;
        result.upperMidBalanceAvailable = measurements.upperMidBalanceAvailable;
        result.lowBandMonoFoldAvailable = measurements.lowBandMonoFoldAvailable;
        result.upperMidMonoFoldAvailable = measurements.upperMidMonoFoldAvailable;
        result.lowBandShareDb = measurements.lowBandShareDb;
        result.upperMidBandShareDb = measurements.upperMidBandShareDb;
        result.lowBandMonoFoldDb = measurements.lowBandMonoFoldDb;
        result.upperMidMonoFoldDb = measurements.upperMidMonoFoldDb;
        result.dcOffsetDbfs = measurements.dcOffsetDbfs;
        result.clippedSampleCount = measurements.clippedSampleCount;
        result.nonFiniteSampleCount = measurements.nonFiniteSampleCount;
        result.valid = true;
        return result;
    }

    static bool canLevelMatch(const RenderVerificationResult& before,
                              const RenderVerificationResult& after) noexcept
    {
        return before.valid && after.valid
            && before.integratedLufs > -70.0f && after.integratedLufs > -70.0f;
    }

    static float getLevelMatchGainDb(const RenderVerificationResult& before,
                                     const RenderVerificationResult& after) noexcept
    {
        return before.integratedLufs - after.integratedLufs;
    }

    static float getLevelMatchedAfterPeakDbTp(const RenderVerificationResult& before,
                                              const RenderVerificationResult& after) noexcept
    {
        return after.maxTruePeakDbTp + getLevelMatchGainDb(before, after);
    }

    static bool haveComparableTechnicalChecks(const RenderVerificationResult& before,
                                               const RenderVerificationResult& after) noexcept
    {
        return before.valid && after.valid
            && before.monoFoldAvailable == after.monoFoldAvailable
            && before.hasPeakCeiling == after.hasPeakCeiling
            && std::abs(before.targetLufs - after.targetLufs) <= 0.01f
            && (!before.hasPeakCeiling || std::abs(before.peakCeilingDbTp - after.peakCeilingDbTp) <= 0.01f);
    }

    static juce::String createComparisonSummary(const RenderVerificationResult& before,
                                                const RenderVerificationResult& after)
    {
        if (!before.valid || !after.valid)
            return "Both the before and after renders must be analyzed successfully.";

        const auto signedDelta = [](float delta, int decimals) {
            return juce::String(delta >= 0.0f ? "+" : "") + juce::String(delta, decimals);
        };
        juce::String text;
        text << "Before: " << before.fileName << "\n"
             << before.describeScope() << "\n"
             << "After: " << after.fileName << "\n"
             << after.describeScope() << "\n\n"
             << "Technical delivery checks: " << before.getTechnicalChecksPassed() << "/"
             << before.getTechnicalChecksAvailable() << " (" << before.getTechnicalScorePercent() << "%) -> "
             << after.getTechnicalChecksPassed() << "/" << after.getTechnicalChecksAvailable()
             << " (" << after.getTechnicalScorePercent() << "%); change ";
        if (haveComparableTechnicalChecks(before, after))
            text << signedDelta(static_cast<float>(after.getTechnicalScorePercent() - before.getTechnicalScorePercent()), 0)
                 << " points\n";
        else
            text << "not comparable\n";
        text
             << "Integrated loudness: " << juce::String(before.integratedLufs, 2) << " -> "
             << juce::String(after.integratedLufs, 2) << " LUFS-I; change "
             << signedDelta(after.integratedLufs - before.integratedLufs, 2) << " LU\n"
             << "Maximum true peak: " << juce::String(before.maxTruePeakDbTp, 2) << " -> "
             << juce::String(after.maxTruePeakDbTp, 2) << " dBTP; change "
             << signedDelta(after.maxTruePeakDbTp - before.maxTruePeakDbTp, 2) << " dB\n"
             << "Mono-fold level change: "
             << (before.monoFoldAvailable ? juce::String(before.monoFoldLossDb, 2) + " dB" : "unavailable")
             << " -> "
             << (after.monoFoldAvailable ? juce::String(after.monoFoldLossDb, 2) + " dB" : "unavailable") << "\n"
             << "20-160 Hz mono-fold level change: "
             << (before.lowBandMonoFoldAvailable ? juce::String(before.lowBandMonoFoldDb, 2) + " dB" : "unavailable")
             << " -> "
             << (after.lowBandMonoFoldAvailable ? juce::String(after.lowBandMonoFoldDb, 2) + " dB" : "unavailable")
             << " (complete FFT windows; listen for cancellation)\n";
        text << "2-6 kHz mono-fold level change: "
             << (before.upperMidMonoFoldAvailable ? juce::String(before.upperMidMonoFoldDb, 2) + " dB" : "unavailable")
             << " -> "
             << (after.upperMidMonoFoldAvailable ? juce::String(after.upperMidMonoFoldDb, 2) + " dB" : "unavailable")
             << " (complete FFT windows; listen for cancellation)\n";
        if (before.spectralBalanceAvailable && after.spectralBalanceAvailable && before.sampleRate == after.sampleRate)
        {
            text << "Relative 20-160 Hz energy: " << juce::String(before.lowBandShareDb, 1)
                 << " -> " << juce::String(after.lowBandShareDb, 1) << " dB of total spectral energy\n";
            if (before.upperMidBalanceAvailable && after.upperMidBalanceAvailable)
                text << "Relative 2-6 kHz energy: " << juce::String(before.upperMidBandShareDb, 1)
                     << " -> " << juce::String(after.upperMidBandShareDb, 1) << " dB of total spectral energy\n";
            text << "Spectral shares use complete 4096-sample windows; compare matching material and listen.\n";
        }
        if (canLevelMatch(before, after))
        {
            const float levelMatchGainDb = getLevelMatchGainDb(before, after);
            text << "Level-match guide: adjust AFTER playback by " << signedDelta(levelMatchGainDb, 2)
                 << " dB to match BEFORE integrated loudness; estimated AFTER true peak would be "
                 << juce::String(getLevelMatchedAfterPeakDbTp(before, after), 2)
                 << " dBTP. Use monitor gain, not destructive file gain.\n";
        }
        text << "DC offset: " << juce::String(before.dcOffsetDbfs, 2) << " -> "
             << juce::String(after.dcOffsetDbfs, 2) << " dBFS\n\n"
             << createComparisonWarnings(before, after)
             << createComparisonRecommendations(before, after)
             << "\nThese are technical measurements of the two selected files, not proof of improved sound quality. "
             << "Confirm matching arrangement and export settings, then level-match and listen.";
        if (before.isExcerpt || after.isExcerpt)
            text << "\nPassage measurements do not assess the complete render. Matched WAV export includes only the selected passages.";
        return text;
    }

    static juce::String createComparisonWarnings(const RenderVerificationResult& before,
                                                 const RenderVerificationResult& after)
    {
        juce::StringArray warnings;
        const double durationTolerance = std::max(0.1, before.getDurationSeconds() * 0.001);
        if (std::abs(before.getDurationSeconds() - after.getDurationSeconds()) > durationTolerance)
            warnings.add("duration differs");
        if (before.sampleRate != after.sampleRate)
            warnings.add("sample rate differs (spectral shares are not compared)");
        if (before.channelCount != after.channelCount)
            warnings.add("channel count differs");
        if (before.monoFoldAvailable != after.monoFoldAvailable)
            warnings.add("available technical checks differ");
        if (std::abs(before.targetLufs - after.targetLufs) > 0.01f)
            warnings.add("loudness targets differ");
        if (before.hasPeakCeiling != after.hasPeakCeiling
            || (before.hasPeakCeiling && std::abs(before.peakCeilingDbTp - after.peakCeilingDbTp) > 0.01f))
            warnings.add("true-peak ceiling settings differ");

        return warnings.isEmpty()
            ? juce::String()
            : "Comparability warning: " + warnings.joinIntoString(", ")
                + "; score and deltas may not be directly comparable.\n\n";
    }

    static juce::String createComparisonRecommendations(const RenderVerificationResult& before,
                                                        const RenderVerificationResult& after)
    {
        if (!before.valid || !after.valid)
            return {};

        juce::StringArray recommendations;
        if (after.clippedSampleCount > 0 || after.nonFiniteSampleCount > 0)
            recommendations.add("The after render contains clipping or non-finite samples; fix the signal path and re-export.");
        if (after.hasPeakCeiling && after.maxTruePeakDbTp > after.peakCeilingDbTp + 0.1f)
            recommendations.add("The after render exceeds its true-peak ceiling; reduce the final output or revise limiting, then verify again.");
        if (after.integratedLufs > -70.0f && std::abs(after.integratedLufs - after.targetLufs) > 1.0f)
        {
            const float gainCorrectionDb = after.targetLufs - after.integratedLufs;
            const bool gainWouldExceedCeiling = gainCorrectionDb > 0.0f && after.hasPeakCeiling
                && after.maxTruePeakDbTp + gainCorrectionDb > after.peakCeilingDbTp + 0.1f;
            recommendations.add(gainWouldExceedCeiling
                ? "The after render is below its loudness target, but gain alone would exceed the true-peak ceiling; do not use gain-only correction."
                : "The after render is outside its loudness target; consider a small output-level adjustment, then re-check true peak.");
        }
        if (after.monoFoldAvailable && after.monoFoldLossDb < -2.5f)
            recommendations.add("The after render loses more than 2.5 dB on mono fold-down; inspect phase and side content, then re-check mono.");
        if (after.lowBandMonoFoldAvailable && after.lowBandMonoFoldDb < -3.0f)
            recommendations.add("The after render loses over 3 dB of 20-160 Hz energy on mono fold-down; listen for bass cancellation.");
        if (after.upperMidMonoFoldAvailable && after.upperMidMonoFoldDb < -3.0f)
            recommendations.add("The after render loses over 3 dB of 2-6 kHz energy on mono fold-down; listen for upper-mid cancellation.");
        if (after.dcOffsetDbfs > -40.0f)
            recommendations.add("The after render has measurable DC offset; remove it before further dynamics or loudness processing.");
        if (before.spectralBalanceAvailable && after.spectralBalanceAvailable && before.sampleRate == after.sampleRate)
        {
            if (after.lowBandShareDb > -50.0f && after.lowBandShareDb - before.lowBandShareDb > 3.0f)
                recommendations.add("The after render has over 3 dB more relative 20-160 Hz energy than the before render; listen for low-end buildup.");
            if (before.upperMidBalanceAvailable && after.upperMidBalanceAvailable
                && after.upperMidBandShareDb > -50.0f
                && after.upperMidBandShareDb - before.upperMidBandShareDb > 3.0f)
                recommendations.add("The after render has over 3 dB more relative 2-6 kHz energy than the before render; listen for harshness.");
        }
        if (!haveComparableTechnicalChecks(before, after))
            recommendations.add("The technical checks differ between renders; do not interpret the score change as an improvement or regression.");
        else if (after.getTechnicalScorePercent() < before.getTechnicalScorePercent())
            recommendations.add("Fewer technical checks pass after the change; review each failed check and revert or adjust if listening also regresses.");
        else if (after.getTechnicalScorePercent() > before.getTechnicalScorePercent())
            recommendations.add("More technical checks pass after the change; still level-match and listen because this score is not subjective quality.");
        else
            recommendations.add("The technical check count is unchanged; use level-matched listening to judge audible differences.");

        juce::String text("\nSuggested review:\n");
        for (const auto& recommendation : recommendations)
            text << "- " << recommendation << "\n";
        return text;
    }

    static juce::String createComparisonMarkdownReport(const RenderVerificationResult& before,
                                                       const RenderVerificationResult& after)
    {
        juce::String report;
        report << "# Before / After Render Comparison\n\n"
               << "- **Before render:** " << before.fileName << "\n"
               << "- **After render:** " << after.fileName << "\n"
               << "- **Before scope:** " << before.describeScope() << "\n"
               << "- **After scope:** " << after.describeScope() << "\n"
               << "- **Comparability:** ensure the arrangement and export settings match.\n";
        if (before.isExcerpt || after.isExcerpt)
            report << "- **Passage limitation:** these measurements do not assess the complete render.\n";
        report << "\n"
               << "| Technical measure | Before | After | Change |\n"
               << "|---|---:|---:|---:|\n"
               << "| Delivery checks passed | " << before.getTechnicalChecksPassed() << "/"
               << before.getTechnicalChecksAvailable() << " (" << before.getTechnicalScorePercent() << "%) | "
               << after.getTechnicalChecksPassed() << "/" << after.getTechnicalChecksAvailable()
               << " (" << after.getTechnicalScorePercent() << "%) | "
               << (haveComparableTechnicalChecks(before, after)
                    ? juce::String(after.getTechnicalScorePercent() - before.getTechnicalScorePercent()) + " points"
                    : "not comparable") << " |\n"
               << "| Integrated loudness (LUFS-I) | " << juce::String(before.integratedLufs, 2) << " | "
               << juce::String(after.integratedLufs, 2) << " | "
               << juce::String(after.integratedLufs - before.integratedLufs, 2) << " LU |\n"
               << "| AFTER playback gain to match BEFORE (estimated) | — | "
               << (canLevelMatch(before, after)
                       ? juce::String(getLevelMatchGainDb(before, after), 2) + " dB"
                       : "unavailable")
               << " | — |\n"
               << "| AFTER true peak at matched loudness (estimated) | — | "
               << (canLevelMatch(before, after)
                       ? juce::String(getLevelMatchedAfterPeakDbTp(before, after), 2) + " dBTP"
                       : "unavailable")
               << " | — |\n"
               << "| Maximum true peak (dBTP) | " << juce::String(before.maxTruePeakDbTp, 2) << " | "
               << juce::String(after.maxTruePeakDbTp, 2) << " | "
               << juce::String(after.maxTruePeakDbTp - before.maxTruePeakDbTp, 2) << " dB |\n"
               << "| Mono-fold level change (dB) | "
               << (before.monoFoldAvailable ? juce::String(before.monoFoldLossDb, 2) : "unavailable") << " | "
               << (after.monoFoldAvailable ? juce::String(after.monoFoldLossDb, 2) : "unavailable") << " | — |\n"
               << "| 20-160 Hz mono-fold level change (dB) | "
               << (before.lowBandMonoFoldAvailable ? juce::String(before.lowBandMonoFoldDb, 2) : "unavailable") << " | "
               << (after.lowBandMonoFoldAvailable ? juce::String(after.lowBandMonoFoldDb, 2) : "unavailable") << " | — |\n"
               << "| 2-6 kHz mono-fold level change (dB) | "
               << (before.upperMidMonoFoldAvailable ? juce::String(before.upperMidMonoFoldDb, 2) : "unavailable") << " | "
               << (after.upperMidMonoFoldAvailable ? juce::String(after.upperMidMonoFoldDb, 2) : "unavailable") << " | — |\n"
               << "| DC offset (dBFS) | " << juce::String(before.dcOffsetDbfs, 2) << " | "
               << juce::String(after.dcOffsetDbfs, 2) << " | — |\n";
        if (before.spectralBalanceAvailable && after.spectralBalanceAvailable && before.sampleRate == after.sampleRate)
        {
            report << "| Relative 20-160 Hz energy (dB) | " << juce::String(before.lowBandShareDb, 1)
                   << " | " << juce::String(after.lowBandShareDb, 1) << " | "
                   << juce::String(after.lowBandShareDb - before.lowBandShareDb, 1) << " dB |\n";
            if (before.upperMidBalanceAvailable && after.upperMidBalanceAvailable)
                report << "| Relative 2-6 kHz energy (dB) | " << juce::String(before.upperMidBandShareDb, 1)
                       << " | " << juce::String(after.upperMidBandShareDb, 1) << " | "
                       << juce::String(after.upperMidBandShareDb - before.upperMidBandShareDb, 1) << " dB |\n";
            report << "\nSpectral shares use complete 4096-sample windows relative to 20 Hz-20 kHz (or Nyquist). "
                      "They describe the analyzed audio, not mix quality.\n";
        }
        report << "\n## Review guidance\n\n"
               << createComparisonWarnings(before, after)
               << createComparisonRecommendations(before, after) << "\n"
               << "The score counts only the configurable delivery checks shown in each render report. "
                  "It does not measure artistic quality or replace level-matched listening.\n\n"
               << "## Listening checklist (not yet assessed)\n\n"
               << "- [ ] Compare matching passages at a safe, level-matched monitoring level.\n"
               << "- [ ] Check vocal and instrument balance, low-end clarity, and transient punch.\n"
               << "- [ ] Listen for harshness, distortion, pumping, and changes to reverb tails.\n"
               << "- [ ] Check mono compatibility and listen on headphones and speakers.\n"
               << "- [ ] Repeat with representative material from different genres; record preferences and notes.\n";
        return report;
    }

private:
    struct Measurements
    {
        float integratedLufs = -70.0f;
        float loudnessRangeLu = 0.0f;
        float maxTruePeakDbTp = -90.0f;
        float maxSamplePeakDbfs = -90.0f;
        float stereoCorrelation = 1.0f;
        float monoFoldLossDb = 0.0f;
        bool stereoCorrelationAvailable = false;
        bool monoFoldAvailable = false;
        bool spectralBalanceAvailable = false;
        bool upperMidBalanceAvailable = false;
        bool lowBandMonoFoldAvailable = false;
        bool upperMidMonoFoldAvailable = false;
        float lowBandShareDb = -90.0f;
        float upperMidBandShareDb = -90.0f;
        float lowBandMonoFoldDb = 0.0f;
        float upperMidMonoFoldDb = 0.0f;
        float dcOffsetDbfs = -90.0f;
        int64_t clippedSampleCount = 0;
        int64_t nonFiniteSampleCount = 0;
    };

    class KWeightingFilter
    {
    public:
        explicit KWeightingFilter(double sampleRate)
        {
            constexpr double pi = 3.14159265358979323846;
            {
                constexpr double f0 = 1681.974450955533;
                constexpr double gainDb = 3.999843853973347;
                constexpr double q = 0.7071752369554196;
                const double k = std::tan(pi * f0 / sampleRate);
                const double vh = std::pow(10.0, gainDb / 20.0);
                const double vb = std::pow(vh, 0.4996667741545416);
                const double a0 = 1.0 + k / q + k * k;
                b10 = (vh + vb * k / q + k * k) / a0;
                b11 = 2.0 * (k * k - vh) / a0;
                b12 = (vh - vb * k / q + k * k) / a0;
                a11 = 2.0 * (k * k - 1.0) / a0;
                a12 = (1.0 - k / q + k * k) / a0;
            }
            {
                constexpr double f0 = 38.13547087602444;
                constexpr double q = 0.5003270373238773;
                const double k = std::tan(pi * f0 / sampleRate);
                const double a0 = 1.0 + k / q + k * k;
                b20 = 1.0 / a0;
                b21 = -2.0 / a0;
                b22 = 1.0 / a0;
                a21 = 2.0 * (k * k - 1.0) / a0;
                a22 = (1.0 - k / q + k * k) / a0;
            }
        }

        double process(double input) noexcept
        {
            const double stage1 = b10 * input + z11;
            z11 = b11 * input - a11 * stage1 + z12;
            z12 = b12 * input - a12 * stage1;
            const double stage2 = b20 * stage1 + z21;
            z21 = b21 * stage1 - a21 * stage2 + z22;
            z22 = b22 * stage1 - a22 * stage2;
            return stage2;
        }

    private:
        double b10 = 1.0, b11 = 0.0, b12 = 0.0, a11 = 0.0, a12 = 0.0;
        double b20 = 1.0, b21 = 0.0, b22 = 0.0, a21 = 0.0, a22 = 0.0;
        double z11 = 0.0, z12 = 0.0, z21 = 0.0, z22 = 0.0;
    };

    class FullProgramMeter
    {
    public:
        FullProgramMeter(double sampleRate, unsigned int channelCount)
            : channelCount(channelCount),
              sampleRate(sampleRate),
              spectrumFft(kSpectrumOrder),
              spectrumWindow(kSpectrumSize, juce::dsp::WindowingFunction<float>::hann),
              leftFilter(sampleRate),
              rightFilter(sampleRate),
              integratedWindow(static_cast<size_t>(std::max(1, static_cast<int>(std::lround(sampleRate * 0.4)))), 0.0),
              shortTermWindow(static_cast<size_t>(std::max(1, static_cast<int>(std::lround(sampleRate * 3.0)))), 0.0),
              integratedHop(std::max(1, static_cast<int>(std::lround(sampleRate * 0.1)))),
              shortTermHop(std::max(1, static_cast<int>(std::lround(sampleRate))))
        {
        }

        void pushBlock(const float* left, const float* right, int numSamples)
        {
            for (int i = 0; i < numSamples; ++i)
            {
                const bool leftNonFinite = !std::isfinite(left[i]);
                const bool rightNonFinite = right != nullptr && !std::isfinite(right[i]);
                if (leftNonFinite)
                    ++nonFiniteSampleCount;
                if (rightNonFinite)
                    ++nonFiniteSampleCount;
                float l = leftNonFinite ? 0.0f : left[i];
                float r = right == nullptr ? l : (rightNonFinite ? 0.0f : right[i]);
                const bool spectrumInputSafe = std::abs(l) <= 1000000.0f && std::abs(r) <= 1000000.0f;
                spectrumInvalid = spectrumInvalid || leftNonFinite || rightNonFinite || !spectrumInputSafe;
                spectrumLeft[static_cast<size_t>(spectrumIndex)] = spectrumInputSafe ? l : 0.0f;
                spectrumRight[static_cast<size_t>(spectrumIndex)] = spectrumInputSafe ? r : 0.0f;
                spectrumMono[static_cast<size_t>(spectrumIndex)] = spectrumInputSafe ? (l + r) * 0.5f : 0.0f;
                if (++spectrumIndex == kSpectrumSize)
                {
                    accumulateSpectrum(spectrumLeft);
                    if (channelCount > 1)
                    {
                        accumulateSpectrum(spectrumRight);
                        accumulateMonoSpectrum();
                    }
                    ++spectrumWindows;
                    spectrumIndex = 0;
                }
                const double weightedL = leftFilter.process(static_cast<double>(l));
                const double weightedR = channelCount > 1 ? rightFilter.process(static_cast<double>(r)) : 0.0;
                const double energy = weightedL * weightedL + weightedR * weightedR;

                integratedEnergy += energy - integratedWindow[integratedWindowIndex];
                integratedWindow[integratedWindowIndex] = energy;
                if (++integratedWindowIndex == integratedWindow.size())
                    integratedWindowIndex = 0;

                shortTermEnergy += energy - shortTermWindow[shortTermWindowIndex];
                shortTermWindow[shortTermWindowIndex] = energy;
                if (++shortTermWindowIndex == shortTermWindow.size())
                    shortTermWindowIndex = 0;

                ++samplesProcessed;
                if (samplesProcessed >= static_cast<int64_t>(integratedWindow.size())
                    && (samplesProcessed - static_cast<int64_t>(integratedWindow.size())) % integratedHop == 0)
                {
                    integratedBlocks.push_back(integratedEnergy / static_cast<double>(integratedWindow.size()));
                }
                if (samplesProcessed >= static_cast<int64_t>(shortTermWindow.size())
                    && (samplesProcessed - static_cast<int64_t>(shortTermWindow.size())) % shortTermHop == 0)
                {
                    shortTermBlocks.push_back(shortTermEnergy / static_cast<double>(shortTermWindow.size()));
                }

                const float peakL = std::abs(l);
                const float peakR = std::abs(r);
                sumLeft += l;
                sumRight += r;
                sumLeftSquared += static_cast<double>(l) * l;
                sumRightSquared += static_cast<double>(r) * r;
                sumLeftRight += static_cast<double>(l) * r;
                const double mono = (static_cast<double>(l) + r) * 0.5;
                sumMonoSquared += mono * mono;
                ++sampleCount;
                maxSamplePeak = std::max(maxSamplePeak, std::max(peakL, peakR));
                if (peakL >= 0.99999f) ++clippedSampleCount;
                if (channelCount > 1 && peakR >= 0.99999f) ++clippedSampleCount;

                for (size_t h = 0; h < 11; ++h)
                {
                    truePeakHistoryL[h] = truePeakHistoryL[h + 1];
                    truePeakHistoryR[h] = truePeakHistoryR[h + 1];
                }
                truePeakHistoryL[11] = l;
                truePeakHistoryR[11] = r;
                maxTruePeak = std::max(maxTruePeak,
                    std::max(SpectralAnalyzer::ituTruePeak4x(truePeakHistoryL),
                             channelCount > 1 ? SpectralAnalyzer::ituTruePeak4x(truePeakHistoryR) : 0.0f));
            }
        }

        Measurements finish() const
        {
            Measurements measurements;
            const double absoluteGateEnergy = std::pow(10.0, (-70.0 + 0.691) / 10.0);
            std::vector<double> absoluteGated;
            absoluteGated.reserve(integratedBlocks.size());
            for (const double energy : integratedBlocks)
                if (energy >= absoluteGateEnergy)
                    absoluteGated.push_back(energy);

            if (!absoluteGated.empty())
            {
                double ungatedMean = 0.0;
                for (const double energy : absoluteGated)
                    ungatedMean += energy;
                ungatedMean /= static_cast<double>(absoluteGated.size());
                const double relativeGateEnergy = ungatedMean * 0.1;
                double gatedSum = 0.0;
                int gatedCount = 0;
                for (const double energy : absoluteGated)
                {
                    if (energy >= relativeGateEnergy)
                    {
                        gatedSum += energy;
                        ++gatedCount;
                    }
                }
                if (gatedCount > 0)
                {
                    const double meanEnergy = gatedSum / static_cast<double>(gatedCount);
                    measurements.integratedLufs = static_cast<float>(
                        -0.691 + 10.0 * std::log10(std::max(meanEnergy, 1e-12)));
                }
            }

            if (measurements.integratedLufs > -70.0f)
            {
                const double lraGateDb = std::max(-70.0, static_cast<double>(measurements.integratedLufs) - 20.0);
                std::vector<float> shortTermLufs;
                shortTermLufs.reserve(shortTermBlocks.size());
                for (const double energy : shortTermBlocks)
                {
                    if (energy < absoluteGateEnergy)
                        continue;
                    const float lufs = static_cast<float>(-0.691 + 10.0 * std::log10(std::max(energy, 1e-12)));
                    if (lufs >= lraGateDb)
                        shortTermLufs.push_back(lufs);
                }
                if (shortTermLufs.size() >= 2)
                {
                    std::sort(shortTermLufs.begin(), shortTermLufs.end());
                    const auto last = static_cast<int>(shortTermLufs.size() - 1);
                    const int idx10 = static_cast<int>(std::floor(0.10 * last));
                    const int idx95 = static_cast<int>(std::ceil(0.95 * last));
                    measurements.loudnessRangeLu = std::clamp(
                        shortTermLufs[static_cast<size_t>(idx95)] - shortTermLufs[static_cast<size_t>(idx10)],
                        0.0f, 35.0f);
                }
            }

            auto tailLeft = truePeakHistoryL;
            auto tailRight = truePeakHistoryR;
            float completeTruePeak = std::max(maxTruePeak, maxSamplePeak);
            for (size_t sample = 0; sample < tailLeft.size() - 1; ++sample)
            {
                std::move(tailLeft.begin() + 1, tailLeft.end(), tailLeft.begin());
                std::move(tailRight.begin() + 1, tailRight.end(), tailRight.begin());
                tailLeft.back() = 0.0f;
                tailRight.back() = 0.0f;
                completeTruePeak = std::max(completeTruePeak,
                    std::max(SpectralAnalyzer::ituTruePeak4x(tailLeft),
                             channelCount > 1 ? SpectralAnalyzer::ituTruePeak4x(tailRight) : 0.0f));
            }
            measurements.maxTruePeakDbTp = completeTruePeak > 1e-6f
                ? 20.0f * std::log10(completeTruePeak) : -90.0f;
            measurements.maxSamplePeakDbfs = maxSamplePeak > 1e-6f
                ? 20.0f * std::log10(maxSamplePeak) : -90.0f;
            if (sampleCount > 0)
            {
                const double count = static_cast<double>(sampleCount);
                const double meanLeft = sumLeft / count;
                const double meanRight = sumRight / count;
                const double covariance = sumLeftRight - sumLeft * sumRight / count;
                const double varianceLeft = std::max(0.0, sumLeftSquared - sumLeft * sumLeft / count);
                const double varianceRight = std::max(0.0, sumRightSquared - sumRight * sumRight / count);
                const double correlationDenominator = std::sqrt(varianceLeft * varianceRight);
                if (channelCount > 1 && correlationDenominator > 1e-12)
                {
                    measurements.stereoCorrelation = static_cast<float>(
                        std::clamp(covariance / correlationDenominator, -1.0, 1.0));
                    measurements.stereoCorrelationAvailable = true;
                }

                if (channelCount > 1)
                {
                    const double stereoMeanSquare = (sumLeftSquared + sumRightSquared) / (2.0 * count);
                    const double monoMeanSquare = sumMonoSquared / count;
                    if (stereoMeanSquare > 1e-12)
                    {
                        measurements.monoFoldLossDb = monoMeanSquare > 1e-12
                            ? static_cast<float>(10.0 * std::log10(monoMeanSquare / stereoMeanSquare))
                            : -90.0f;
                        measurements.monoFoldAvailable = true;
                    }
                }
                const double dcOffset = std::max(std::abs(meanLeft), std::abs(meanRight));
                measurements.dcOffsetDbfs = dcOffset > 1e-6
                    ? static_cast<float>(20.0 * std::log10(dcOffset))
                    : -90.0f;
            }
            measurements.clippedSampleCount = clippedSampleCount;
            measurements.nonFiniteSampleCount = nonFiniteSampleCount;
            if (!spectrumInvalid && std::isfinite(spectrumTotalEnergy) && spectrumTotalEnergy > 1e-12)
            {
                measurements.spectralBalanceAvailable = true;
                measurements.upperMidBalanceAvailable = sampleRate >= 12000.0;
                measurements.lowBandShareDb = static_cast<float>(10.0 * std::log10(
                    std::max(spectrumLowEnergy / spectrumTotalEnergy, 1e-9)));
                measurements.upperMidBandShareDb = static_cast<float>(10.0 * std::log10(
                    std::max(spectrumUpperMidEnergy / spectrumTotalEnergy, 1e-9)));
            }
            const double lowEnergyFloor = static_cast<double>(spectrumWindows) * kSpectrumSize * kSpectrumSize * 1e-10;
            if (channelCount > 1 && !spectrumInvalid && spectrumWindows > 0
                && std::isfinite(spectrumLowEnergy) && std::isfinite(spectrumMonoLowEnergy)
                && spectrumLowEnergy > lowEnergyFloor)
            {
                measurements.lowBandMonoFoldAvailable = true;
                measurements.lowBandMonoFoldDb = static_cast<float>(10.0 * std::log10(
                    std::max(spectrumMonoLowEnergy / (0.5 * spectrumLowEnergy), 1e-9)));
            }
            if (channelCount > 1 && sampleRate >= 12000.0 && !spectrumInvalid && spectrumWindows > 0
                && std::isfinite(spectrumUpperMidEnergy) && std::isfinite(spectrumMonoUpperMidEnergy)
                && spectrumUpperMidEnergy > lowEnergyFloor)
            {
                measurements.upperMidMonoFoldAvailable = true;
                measurements.upperMidMonoFoldDb = static_cast<float>(10.0 * std::log10(
                    std::max(spectrumMonoUpperMidEnergy / (0.5 * spectrumUpperMidEnergy), 1e-9)));
            }
            return measurements;
        }

    private:
        static constexpr int kSpectrumOrder = 12;
        static constexpr int kSpectrumSize = 1 << kSpectrumOrder;

        void accumulateSpectrum(std::array<float, kSpectrumSize * 2>& data)
        {
            spectrumWindow.multiplyWithWindowingTable(data.data(), kSpectrumSize);
            spectrumFft.performFrequencyOnlyForwardTransform(data.data());
            for (int bin = 1; bin <= kSpectrumSize / 2; ++bin)
            {
                const double frequency = static_cast<double>(bin) * sampleRate / kSpectrumSize;
                if (frequency < 20.0 || frequency > 20000.0)
                    continue;
                const double magnitude = data[static_cast<size_t>(bin)];
                const double energy = magnitude * magnitude;
                spectrumTotalEnergy += energy;
                if (frequency <= 160.0)
                    spectrumLowEnergy += energy;
                if (frequency >= 2000.0 && frequency <= 6000.0)
                    spectrumUpperMidEnergy += energy;
            }
        }

        void accumulateMonoSpectrum()
        {
            spectrumWindow.multiplyWithWindowingTable(spectrumMono.data(), kSpectrumSize);
            spectrumFft.performFrequencyOnlyForwardTransform(spectrumMono.data());
            for (int bin = 1; bin <= kSpectrumSize / 2; ++bin)
            {
                const double frequency = static_cast<double>(bin) * sampleRate / kSpectrumSize;
                if (frequency >= 20.0 && frequency <= 160.0)
                {
                    const double magnitude = spectrumMono[static_cast<size_t>(bin)];
                    spectrumMonoLowEnergy += magnitude * magnitude;
                }
                if (frequency >= 2000.0 && frequency <= 6000.0)
                {
                    const double magnitude = spectrumMono[static_cast<size_t>(bin)];
                    spectrumMonoUpperMidEnergy += magnitude * magnitude;
                }
            }
        }

        unsigned int channelCount;
        double sampleRate;
        juce::dsp::FFT spectrumFft;
        juce::dsp::WindowingFunction<float> spectrumWindow;
        std::array<float, kSpectrumSize * 2> spectrumLeft {};
        std::array<float, kSpectrumSize * 2> spectrumRight {};
        std::array<float, kSpectrumSize * 2> spectrumMono {};
        int spectrumIndex = 0;
        int64_t spectrumWindows = 0;
        double spectrumTotalEnergy = 0.0;
        double spectrumLowEnergy = 0.0;
        double spectrumUpperMidEnergy = 0.0;
        double spectrumMonoLowEnergy = 0.0;
        double spectrumMonoUpperMidEnergy = 0.0;
        bool spectrumInvalid = false;
        KWeightingFilter leftFilter;
        KWeightingFilter rightFilter;
        std::vector<double> integratedWindow;
        std::vector<double> shortTermWindow;
        int integratedHop;
        int shortTermHop;
        size_t integratedWindowIndex = 0;
        size_t shortTermWindowIndex = 0;
        int64_t samplesProcessed = 0;
        double integratedEnergy = 0.0;
        double shortTermEnergy = 0.0;
        std::vector<double> integratedBlocks;
        std::vector<double> shortTermBlocks;
        std::array<float, 12> truePeakHistoryL {};
        std::array<float, 12> truePeakHistoryR {};
        float maxTruePeak = 0.0f;
        float maxSamplePeak = 0.0f;
        int64_t clippedSampleCount = 0;
        int64_t nonFiniteSampleCount = 0;
        int64_t sampleCount = 0;
        double sumLeft = 0.0;
        double sumRight = 0.0;
        double sumLeftSquared = 0.0;
        double sumRightSquared = 0.0;
        double sumLeftRight = 0.0;
        double sumMonoSquared = 0.0;
    };
};

struct StemPackPreflightReport
{
    bool hasSilentStem = false;
    bool hasSumClipRisk = false;
    bool hasMonoPhaseRisk = false;
    std::vector<std::string> silentStemNames;
    std::vector<std::string> warnings;
};

// Pre-flight audit for multi-stem WAV/FLAC export packs: checks dead/silent stems, summed-bus clipping, and mono fold-down loss.
inline StemPackPreflightReport validateStemPackPreflight(const std::vector<std::string>& names,
                                                         const std::vector<float>& rmsDb,
                                                         const std::vector<float>& peakLinear,
                                                         const std::vector<float>& monoLossDb)
{
    StemPackPreflightReport rep;
    const size_t n = std::min({ names.size(), rmsDb.size(), peakLinear.size(), monoLossDb.size() });
    double sumPeak = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(rmsDb[i]) || rmsDb[i] <= -72.0f)
        {
            rep.hasSilentStem = true;
            rep.silentStemNames.push_back(names[i]);
            rep.warnings.push_back("Silent or near-dead stem: " + names[i]);
        }
        if (std::isfinite(peakLinear[i]))
            sumPeak += static_cast<double>(std::max(0.0f, peakLinear[i]));
        if (std::isfinite(monoLossDb[i]) && monoLossDb[i] < -3.0f)
        {
            rep.hasMonoPhaseRisk = true;
            rep.warnings.push_back("Mono fold-down phase loss (>3 dB) on stem: " + names[i]);
        }
    }
    if (sumPeak > 1.05)
    {
        rep.hasSumClipRisk = true;
        rep.warnings.push_back("Summed stem pack peak risk exceeds 0 dBFS (" + std::to_string(static_cast<int>(sumPeak * 100.0)) + "% FS).");
    }
    return rep;
}

struct PreExportLoudnessForecast
{
    bool valid = false;
    float predictedLufs = -14.0f;
    float predictedTruePeakDbTp = -1.0f;
    float shortfallLu = 0.0f;
    bool warnHighShortfall = false;
};

// Fast pre-export loudness & true-peak simulator predicting shortfall before running a full batch render.
inline PreExportLoudnessForecast forecastPreExportLoudness(float measuredLufs,
                                                           float measuredTruePeakDbTp,
                                                           float targetLufs,
                                                           float ceilingDbTp) noexcept
{
    PreExportLoudnessForecast f;
    const auto plan = planPeakFirstGain(measuredLufs, measuredTruePeakDbTp, targetLufs, ceilingDbTp, true);
    if (!plan.valid)
        return f;
    f.valid = true;
    f.predictedLufs = measuredLufs + plan.gainDb;
    f.predictedTruePeakDbTp = measuredTruePeakDbTp + plan.gainDb;
    f.shortfallLu = plan.loudnessShortfallLu;
    f.warnHighShortfall = (f.shortfallLu > 1.5f);
    return f;
}

struct DitherAdvice
{
    bool useNoiseShaping = true;
    bool warnQuietTailTruncation = false;
    std::string recommendation;
};

// Recommends TPDF vs F-weighted noise-shaped dithering and checks 16-bit tail truncation risk.
inline DitherAdvice adviseExportDither(int bitDepth,
                                       float dynamicRangePlr,
                                       float quietestStemRmsDb = -30.0f)
{
    DitherAdvice adv;
    if (bitDepth >= 32)
    {
        adv.useNoiseShaping = false;
        adv.recommendation = "32-bit float export: no dithering required.";
    }
    else if (bitDepth == 16)
    {
        adv.useNoiseShaping = (dynamicRangePlr >= 9.0f);
        adv.warnQuietTailTruncation = (quietestStemRmsDb < -42.0f);
        adv.recommendation = adv.warnQuietTailTruncation
            ? "16-bit export with quiet stems: enable F-weighted noise shaping or upgrade to 24-bit."
            : "16-bit export: apply TPDF / psychoacoustic noise-shaped dither.";
    }
    else
    {
        adv.useNoiseShaping = true;
        adv.recommendation = "24-bit export: apply subtle TPDF dither.";
    }
    return adv;
}

struct ReleaseGateVerdict
{
    bool readyForRelease = true;
    int score0to100 = 100;
    std::vector<std::string> blockers;
};

// Unified Pre-Release Mastering Gate combining LUFS, True Peak, Mono Fold, Mix Health, and Stem Integrity.
inline ReleaseGateVerdict evaluatePreReleaseGate(float integratedLufs,
                                                 float maxTruePeakDbTp,
                                                 float monoFoldLossDb,
                                                 int mixHealthScore,
                                                 bool anySilentStem)
{
    ReleaseGateVerdict v;
    int score = std::clamp(mixHealthScore, 0, 100);
    if (maxTruePeakDbTp > -0.8f)
    {
        v.readyForRelease = false;
        v.blockers.push_back("True-Peak ceiling exceeds -0.8 dBTP; risk of inter-sample clipping.");
        score -= 20;
    }
    if (monoFoldLossDb < -3.0f)
    {
        v.readyForRelease = false;
        v.blockers.push_back("Mono fold-down loss exceeds 3 dB; check phase/stereo width.");
        score -= 18;
    }
    if (anySilentStem)
    {
        v.readyForRelease = false;
        v.blockers.push_back("Silent or dead stem detected in export pack.");
        score -= 15;
    }
    if (integratedLufs < -20.0f)
    {
        v.blockers.push_back("Integrated loudness below -20 LUFS; consider raising limiter drive.");
        score -= 10;
    }
    if (mixHealthScore < 75)
    {
        v.readyForRelease = false;
        v.blockers.push_back("Mix Health below 75%; run Mix Doctor fixes.");
    }
    v.score0to100 = std::clamp(score, 0, 100);
    return v;
}

} // namespace aiautopan
