#pragma once

#include "RenderVerification.h"
#include <limits>

namespace aiautopan
{

struct PassageMatchResult
{
    bool valid = false;
    bool cancelled = false;
    bool ambiguous = false;
    double afterStartSeconds = 0.0;
    double similarity = 0.0;
    juce::String error;
};

inline PassageMatchResult findMatchingPassage(const juce::File& beforeFile, const juce::File& afterFile,
                                             double beforeStart, double afterApproximateStart, double duration,
                                             const std::atomic<bool>* cancelRequested = nullptr)
{
    PassageMatchResult result;
    if (!std::isfinite(beforeStart) || !std::isfinite(afterApproximateStart) || !std::isfinite(duration)
        || beforeStart < 0.0 || afterApproximateStart < 0.0 || duration < 3.0 || duration > 60.0)
    {
        result.error = "Matching requires nonnegative start positions and a duration between 3 and 60 seconds.";
        return result;
    }

    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> before(formats.createReaderFor(beforeFile));
    std::unique_ptr<juce::AudioFormatReader> after(formats.createReaderFor(afterFile));
    const auto supported = [](const std::unique_ptr<juce::AudioFormatReader>& reader) {
        return reader != nullptr && reader->lengthInSamples > 0
            && std::isfinite(reader->sampleRate) && reader->sampleRate >= 8000.0
            && reader->sampleRate <= 384000.0 && reader->numChannels >= 1 && reader->numChannels <= 2;
    };
    if (!supported(before) || !supported(after))
    {
        result.error = "Both files must be readable mono or stereo audio at a supported sample rate.";
        return result;
    }
    const double beforeLength = static_cast<double>(before->lengthInSamples) / before->sampleRate;
    const double afterLength = static_cast<double>(after->lengthInSamples) / after->sampleRate;
    if (beforeStart >= beforeLength || duration > beforeLength - beforeStart
        || duration > afterLength || afterApproximateStart > afterLength)
    {
        result.error = "The selected passage or approximate position is outside the file.";
        return result;
    }

    constexpr double frameSeconds = 0.1;
    const int frames = static_cast<int>(std::floor(duration / frameSeconds + 1.0e-8));
    const double searchStart = std::ceil(std::max(0.0, afterApproximateStart - 30.0) / frameSeconds - 1.0e-8) * frameSeconds;
    const double searchEnd = std::min(afterLength - duration, afterApproximateStart + 30.0);
    if (searchEnd < searchStart)
    {
        result.error = "No complete passage fits near the approximate after position.";
        return result;
    }
    const int candidates = 1 + static_cast<int>(std::floor((searchEnd - searchStart) / frameSeconds + 1.0e-8));
    const auto readEnvelope = [&](juce::AudioFormatReader& reader, double start, int count,
                                  std::vector<double>& envelope) {
        const int maxFrameSamples = static_cast<int>(std::ceil(reader.sampleRate * frameSeconds)) + 1;
        juce::AudioBuffer<float> buffer(static_cast<int>(reader.numChannels), maxFrameSamples);
        envelope.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i)
        {
            if (cancelRequested != nullptr && cancelRequested->load(std::memory_order_relaxed))
            {
                result.cancelled = true;
                result.error = "Passage matching was cancelled.";
                return false;
            }
            const auto first = static_cast<int64_t>(std::llround((start + i * frameSeconds) * reader.sampleRate));
            const auto last = static_cast<int64_t>(std::llround((start + (i + 1) * frameSeconds) * reader.sampleRate));
            const int samples = static_cast<int>(last - first);
            if (first < 0 || samples <= 0 || last > reader.lengthInSamples
                || !reader.read(&buffer, 0, samples, first, true, reader.numChannels > 1))
            {
                result.error = "The selected audio could not be read completely.";
                return false;
            }
            double energy = 0.0;
            for (unsigned int channel = 0; channel < reader.numChannels; ++channel)
                for (int sample = 0; sample < samples; ++sample)
                {
                    const float value = buffer.getSample(static_cast<int>(channel), sample);
                    if (!std::isfinite(value))
                    {
                        result.error = "Passage matching cannot use non-finite audio samples.";
                        return false;
                    }
                    energy += static_cast<double>(value) * value;
                }
            const auto rms = std::sqrt(energy / (samples * reader.numChannels));
            envelope.push_back(std::log(std::max(1.0e-5, rms)));
        }
        return true;
    };
    std::vector<double> reference, search;
    if (!readEnvelope(*before, beforeStart, frames, reference)
        || !readEnvelope(*after, searchStart, frames + candidates - 1, search))
        return result;

    double referenceMean = 0.0;
    for (double value : reference)
        referenceMean += value;
    referenceMean /= frames;
    double referenceVariance = 0.0;
    for (double value : reference)
        referenceVariance += (value - referenceMean) * (value - referenceMean);
    if (referenceMean < std::log(0.001) || referenceVariance / frames < 0.0001)
    {
        result.error = "The before passage is too quiet or too uniform to match reliably.";
        return result;
    }
    std::vector<double> scores(static_cast<size_t>(candidates), -1.0);
    int bestIndex = -1;
    double best = -1.0;
    for (int offset = 0; offset < candidates; ++offset)
    {
        double mean = 0.0;
        for (int i = 0; i < frames; ++i)
            mean += search[static_cast<size_t>(offset + i)];
        mean /= frames;
        double covariance = 0.0, variance = 0.0;
        for (int i = 0; i < frames; ++i)
        {
            const double value = search[static_cast<size_t>(offset + i)] - mean;
            covariance += (reference[static_cast<size_t>(i)] - referenceMean) * value;
            variance += value * value;
        }
        if (mean >= std::log(0.001) && variance / frames >= 0.0001)
            scores[static_cast<size_t>(offset)] = covariance / std::sqrt(referenceVariance * variance);
        if (scores[static_cast<size_t>(offset)] > best)
        {
            best = scores[static_cast<size_t>(offset)];
            bestIndex = offset;
        }
    }
    if (bestIndex < 0 || best < 0.6)
    {
        result.error = "No sufficiently similar passage was found within 30 seconds of the approximate position.";
        return result;
    }
    double alternate = -1.0;
    for (int i = 0; i < candidates; ++i)
        if (std::abs(i - bestIndex) >= 10)
            alternate = std::max(alternate, scores[static_cast<size_t>(i)]);
    result.valid = true;
    result.ambiguous = alternate >= best - 0.03;
    result.afterStartSeconds = searchStart + bestIndex * frameSeconds;
    result.similarity = best;
    return result;
}

}
