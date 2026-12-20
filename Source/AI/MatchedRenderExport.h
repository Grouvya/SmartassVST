#pragma once

#include "RenderVerification.h"

namespace aiautopan
{

struct MatchedRenderExportResult
{
    bool success = false;
    juce::String error;
    juce::File directory;
    juce::File beforeFile;
    juce::File afterFile;
    float beforeGainDb = 0.0f;
    float afterGainDb = 0.0f;
    float measuredDifferenceLu = 0.0f;
};

inline MatchedRenderExportResult exportMatchedRenders(
    const juce::File& beforeFile, const juce::File& afterFile,
    const RenderVerificationResult& before, const RenderVerificationResult& after,
    const juce::File& parent, const std::atomic<bool>* cancelFlag = nullptr)
{
    MatchedRenderExportResult result;
    if (!RenderVerificationAnalyzer::canLevelMatch(before, after)
        || !std::isfinite(before.integratedLufs) || !std::isfinite(after.integratedLufs)
        || before.nonFiniteSampleCount != 0 || after.nonFiniteSampleCount != 0)
    {
        result.error = "Both renders must have measurable loudness and contain no non-finite samples.";
        return result;
    }
    if (!parent.isDirectory())
    {
        result.error = "The selected output folder is unavailable.";
        return result;
    }

    const auto beforeTime = beforeFile.getLastModificationTime();
    const auto afterTime = afterFile.getLastModificationTime();
    const auto beforeSize = beforeFile.getSize();
    const auto afterSize = afterFile.getSize();
    if ((before.isExcerpt && (!std::isfinite(before.sampleRate) || before.sampleRate <= 0.0
                              || before.startSample < 0 || before.sampleCount <= 0))
        || (after.isExcerpt && (!std::isfinite(after.sampleRate) || after.sampleRate <= 0.0
                                || after.startSample < 0 || after.sampleCount <= 0)))
    {
        result.error = "The selected passage range is invalid; analyze both files again.";
        return result;
    }
    const RenderAnalysisRange beforeRange { before.isExcerpt ? static_cast<double>(before.startSample) / before.sampleRate : 0.0,
                                            before.isExcerpt ? static_cast<double>(before.sampleCount) / before.sampleRate : 0.0 };
    const RenderAnalysisRange afterRange { after.isExcerpt ? static_cast<double>(after.startSample) / after.sampleRate : 0.0,
                                           after.isExcerpt ? static_cast<double>(after.sampleCount) / after.sampleRate : 0.0 };
    const auto currentBefore = RenderVerificationAnalyzer::analyzeFile(
        beforeFile, before.targetLufs, false, 0.0f, cancelFlag, before.isExcerpt ? &beforeRange : nullptr);
    const auto currentAfter = RenderVerificationAnalyzer::analyzeFile(
        afterFile, after.targetLufs, false, 0.0f, cancelFlag, after.isExcerpt ? &afterRange : nullptr);
    if (currentBefore.cancelled || currentAfter.cancelled)
    {
        result.error = "Export cancelled.";
        return result;
    }
    if (!RenderVerificationAnalyzer::canLevelMatch(currentBefore, currentAfter)
        || !std::isfinite(currentBefore.integratedLufs) || !std::isfinite(currentAfter.integratedLufs)
        || currentBefore.nonFiniteSampleCount != 0 || currentAfter.nonFiniteSampleCount != 0
        || (before.isExcerpt && (currentBefore.startSample != before.startSample
                                 || currentBefore.sampleCount != before.sampleCount
                                 || currentBefore.sampleRate != before.sampleRate))
        || (after.isExcerpt && (currentAfter.startSample != after.startSample
                                || currentAfter.sampleCount != after.sampleCount
                                || currentAfter.sampleRate != after.sampleRate))
        || beforeFile.getLastModificationTime() != beforeTime || afterFile.getLastModificationTime() != afterTime
        || beforeFile.getSize() != beforeSize || afterFile.getSize() != afterSize)
    {
        result.error = "The inputs could not be measured safely or changed during analysis.";
        return result;
    }

    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    auto beforeReader = std::unique_ptr<juce::AudioFormatReader>(formats.createReaderFor(beforeFile));
    auto afterReader = std::unique_ptr<juce::AudioFormatReader>(formats.createReaderFor(afterFile));
    if (!beforeReader || !afterReader
        || currentBefore.startSample > beforeReader->lengthInSamples
        || currentBefore.sampleCount > beforeReader->lengthInSamples - currentBefore.startSample
        || currentAfter.startSample > afterReader->lengthInSamples
        || currentAfter.sampleCount > afterReader->lengthInSamples - currentAfter.startSample
        || (!currentBefore.isExcerpt && beforeReader->lengthInSamples != currentBefore.sampleCount)
        || (!currentAfter.isExcerpt && afterReader->lengthInSamples != currentAfter.sampleCount)
        || beforeReader->sampleRate != currentBefore.sampleRate || afterReader->sampleRate != currentAfter.sampleRate
        || beforeReader->numChannels != currentBefore.channelCount || afterReader->numChannels != currentAfter.channelCount)
    {
        result.error = "An input file changed or could not be reopened. Analyze both files again.";
        return result;
    }
    if (currentBefore.channelCount < 1 || currentBefore.channelCount > 2 || currentAfter.channelCount < 1 || currentAfter.channelCount > 2)
    {
        result.error = "Only mono or stereo renders are supported.";
        return result;
    }

    const float target = std::min(currentBefore.integratedLufs, currentAfter.integratedLufs);
    result.beforeGainDb = std::min(0.0f, target - currentBefore.integratedLufs);
    result.afterGainDb = std::min(0.0f, target - currentAfter.integratedLufs);
    result.directory = parent.getChildFile("Smartass AB " + juce::Uuid().toString());
    if (result.directory.exists() || result.directory.createDirectory().failed())
    {
        result.error = "Could not create a new output folder.";
        return result;
    }
    result.beforeFile = result.directory.getChildFile("Before - matched.wav");
    result.afterFile = result.directory.getChildFile("After - matched.wav");

    auto writeFile = [cancelFlag](juce::AudioFormatReader& reader, const juce::File& file,
                                  float gainDb, int64_t start, int64_t length) -> juce::String {
        juce::WavAudioFormat format;
        auto stream = file.createOutputStream();
        if (!stream)
            return "Could not create " + file.getFullPathName();
        auto* output = stream.get();
        auto writer = std::unique_ptr<juce::AudioFormatWriter>(
            format.createWriterFor(stream.get(), reader.sampleRate, reader.numChannels, 32, {}, 0));
        if (!writer)
            return "Could not create a WAV writer for " + file.getFullPathName();
        stream.release();
        constexpr int blockSize = 8192;
        juce::AudioBuffer<float> buffer(static_cast<int>(reader.numChannels), blockSize);
        const float gain = juce::Decibels::decibelsToGain(gainDb);
        const auto end = start + length;
        for (int64_t position = start; position < end;)
        {
            if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_relaxed))
                return "Export cancelled. Partial files may remain.";
            const int count = static_cast<int>(std::min<int64_t>(blockSize, end - position));
            buffer.clear();
            if (!reader.read(&buffer, 0, count, position, true, true))
                return "Could not read the entire source; partial files may remain.";
            buffer.applyGain(0, count, gain);
            if (!writer->writeFromAudioSampleBuffer(buffer, 0, count))
                return "Could not write the entire output; partial files may remain.";
            position += count;
        }
        if (!writer->flush())
            return "Could not finalize the WAV output; partial files may remain.";
        output->flush();
        if (output->getStatus().failed())
            return "Could not flush the WAV output; partial files may remain.";
        return {};
    };
    result.error = writeFile(*beforeReader, result.beforeFile, result.beforeGainDb,
                             currentBefore.startSample, currentBefore.sampleCount);
    if (result.error.isEmpty())
        result.error = writeFile(*afterReader, result.afterFile, result.afterGainDb,
                                 currentAfter.startSample, currentAfter.sampleCount);
    if (result.error.isNotEmpty())
        return result;
    if (beforeFile.getLastModificationTime() != beforeTime || afterFile.getLastModificationTime() != afterTime
        || beforeFile.getSize() != beforeSize || afterFile.getSize() != afterSize)
    {
        result.error = "An input changed during export; do not use the generated files.";
        return result;
    }

    const auto measuredBefore = RenderVerificationAnalyzer::analyzeFile(
        result.beforeFile, before.targetLufs, false, 0.0f, cancelFlag);
    const auto measuredAfter = RenderVerificationAnalyzer::analyzeFile(
        result.afterFile, after.targetLufs, false, 0.0f, cancelFlag);
    if (!RenderVerificationAnalyzer::canLevelMatch(measuredBefore, measuredAfter)
        || !std::isfinite(measuredBefore.integratedLufs) || !std::isfinite(measuredAfter.integratedLufs)
        || measuredBefore.nonFiniteSampleCount != 0 || measuredAfter.nonFiniteSampleCount != 0
        || measuredBefore.sampleCount != currentBefore.sampleCount || measuredAfter.sampleCount != currentAfter.sampleCount)
    {
        result.error = "Exported files could not be remeasured; check the files in the output folder.";
        return result;
    }
    result.measuredDifferenceLu = measuredAfter.integratedLufs - measuredBefore.integratedLufs;
    result.success = true;
    return result;
}

}
