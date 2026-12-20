#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>

namespace aiautopan
{

struct CodecAuditionData
{
    juce::AudioBuffer<float> original;
    juce::AudioBuffer<float> encoded;
    double sampleRate = 0.0;
    juce::String fileName;
    bool truncated = false;
};

struct CodecAuditionResult
{
    std::shared_ptr<const CodecAuditionData> data;
    juce::String error;
    bool cancelled = false;
};

inline CodecAuditionResult prepareCodecAudition(const juce::File& file,
                                               const std::atomic<bool>* cancel = nullptr)
{
    auto cancelled = [cancel] { return cancel != nullptr && cancel->load(std::memory_order_relaxed); };
    if (cancelled())
        return { {}, {}, true };

    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    auto reader = std::unique_ptr<juce::AudioFormatReader>(formats.createReaderFor(file));
    if (!reader)
        return { {}, "The selected audio file could not be decoded.", false };
    if (!std::isfinite(reader->sampleRate) || reader->sampleRate < 8000.0 || reader->sampleRate > 192000.0
        || reader->lengthInSamples <= 0 || reader->numChannels < 1 || reader->numChannels > 2)
        return { {}, "Choose a non-empty mono or stereo file between 8 and 192 kHz.", false };

    try
    {
        const auto limit = static_cast<juce::int64>(std::floor(reader->sampleRate * 30.0));
        const int samples = static_cast<int>(std::min(reader->lengthInSamples, limit));
        auto data = std::make_shared<CodecAuditionData>();
        data->sampleRate = reader->sampleRate;
        data->fileName = file.getFileName();
        data->truncated = reader->lengthInSamples > samples;
        data->original.setSize(2, samples);
        if (!reader->read(&data->original, 0, samples, 0, true, true))
            return { {}, "The selected audio could not be read completely.", false };
        if (reader->numChannels == 1)
            data->original.copyFrom(1, 0, data->original, 0, 0, samples);
        for (int channel = 0; channel < 2; ++channel)
            for (int i = 0; i < samples; ++i)
                if (!std::isfinite(data->original.getSample(channel, i)))
                    return { {}, "The selected audio contains non-finite samples.", false };
        if (cancelled())
            return { {}, {}, true };

        juce::MemoryBlock compressed;
        juce::OggVorbisAudioFormat vorbis;
        auto stream = std::make_unique<juce::MemoryOutputStream>(compressed, false);
        auto writer = std::unique_ptr<juce::AudioFormatWriter>(
            vorbis.createWriterFor(stream.get(), data->sampleRate, 2, 32, {}, 4));
        if (!writer)
            return { {}, "The Vorbis encoder does not support this audio format.", false };
        stream.release();
        for (int offset = 0; offset < samples; offset += 4096)
        {
            if (cancelled())
                return { {}, {}, true };
            const int count = std::min(4096, samples - offset);
            if (!writer->writeFromAudioSampleBuffer(data->original, offset, count))
                return { {}, "Could not encode the Vorbis preview.", false };
        }
        writer.reset();
        if (cancelled())
            return { {}, {}, true };
        auto encodedReader = std::unique_ptr<juce::AudioFormatReader>(
            vorbis.createReaderFor(new juce::MemoryInputStream(compressed, false), true));
        if (!encodedReader || encodedReader->sampleRate != data->sampleRate
            || encodedReader->numChannels != 2 || encodedReader->lengthInSamples != samples)
            return { {}, "The decoded Vorbis preview has an unexpected format or length.", false };
        data->encoded.setSize(2, samples);
        if (!encodedReader->read(&data->encoded, 0, samples, 0, true, true))
            return { {}, "Could not decode the Vorbis preview.", false };
        for (int channel = 0; channel < 2; ++channel)
            for (int i = 0; i < samples; ++i)
                if (!std::isfinite(data->encoded.getSample(channel, i)))
                    return { {}, "The decoded Vorbis preview contains non-finite samples.", false };
        if (cancelled())
            return { {}, {}, true };
        return { std::move(data), {}, false };
    }
    catch (const std::bad_alloc&)
    {
        return { {}, "Not enough memory to prepare the codec preview.", false };
    }
}

}
