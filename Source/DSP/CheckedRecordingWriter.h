#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include <atomic>
#include <memory>

namespace aiautopan
{

class CheckedRecordingOutputStream final : public juce::FileOutputStream
{
public:
    CheckedRecordingOutputStream(const juce::File& file, std::atomic<bool>& failed)
        : juce::FileOutputStream(file, 1), writeFailed(failed) {}

    ~CheckedRecordingOutputStream() override { flush(); }

    bool write(const void* data, size_t size) override
    {
        const bool ok = juce::FileOutputStream::write(data, size);
        if (!ok || getStatus().failed())
            writeFailed.store(true, std::memory_order_release);
        return ok;
    }

    bool writeRepeatedByte(juce::uint8 byte, size_t size) override
    {
        const bool ok = juce::FileOutputStream::writeRepeatedByte(byte, size);
        if (!ok || getStatus().failed())
            writeFailed.store(true, std::memory_order_release);
        return ok;
    }

    bool setPosition(juce::int64 position) override
    {
        const bool ok = juce::FileOutputStream::setPosition(position);
        if (!ok || getStatus().failed())
            writeFailed.store(true, std::memory_order_release);
        return ok;
    }

    void flush() override
    {
        juce::FileOutputStream::flush();
        if (getStatus().failed())
            writeFailed.store(true, std::memory_order_release);
    }

private:
    std::atomic<bool>& writeFailed;
};

class CheckedRecordingWriter final : public juce::AudioFormatWriter
{
public:
    CheckedRecordingWriter(std::unique_ptr<juce::AudioFormatWriter> inner,
                           std::atomic<bool>& failed)
        : juce::AudioFormatWriter(nullptr, inner->getFormatName(), inner->getSampleRate(),
                                  inner->getNumChannels(), inner->getBitsPerSample()),
          writer(std::move(inner)), writeFailed(failed)
    {
        usesFloatingPointData = writer->isFloatingPoint();
    }

    bool write(const int** samples, int count) override
    {
        const bool ok = writer->write(samples, count);
        if (!ok)
            writeFailed.store(true, std::memory_order_release);
        return ok;
    }

    bool flush() override
    {
        const bool ok = writer->flush();
        if (!ok)
            writeFailed.store(true, std::memory_order_release);
        return ok;
    }

private:
    std::unique_ptr<juce::AudioFormatWriter> writer;
    std::atomic<bool>& writeFailed;
};

} // namespace aiautopan
