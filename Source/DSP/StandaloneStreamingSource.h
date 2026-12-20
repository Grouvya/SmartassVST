#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <memory>

namespace aiautopan
{

// One background reader and one audio-thread consumer.
class StandaloneStreamingSource final : private juce::Thread
{
public:
    struct RenderResult
    {
        bool playing = true;
        bool underrun = false;
        bool readError = false;
    };

    static std::shared_ptr<StandaloneStreamingSource> open(const juce::File& file)
    {
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();
        auto reader = std::unique_ptr<juce::AudioFormatReader>(formats.createReaderFor(file));
        if (!reader || reader->lengthInSamples < 512 || !std::isfinite(reader->sampleRate) || reader->sampleRate < 8000.0
            || reader->numChannels == 0)
            return {};

        auto source = std::shared_ptr<StandaloneStreamingSource>(
            new StandaloneStreamingSource(file, std::move(reader)));
        for (int page = 0; page < 3 && static_cast<int64_t>(page) * pageSize < source->length; ++page)
            if (!source->fillPage(page))
                return {};
        if (!source->startThread())
            return {};
        return source;
    }

    ~StandaloneStreamingSource() override
    {
        signalThreadShouldExit();
        waitForThreadToExit(-1);
    }

    double getSampleRate() const noexcept { return sampleRate; }
    int64_t getLength() const noexcept { return length; }
    juce::String getFileName() const { return file.getFileName(); }
    const juce::File& getFile() const noexcept { return file; }

    RenderResult render(float* left, float* right, int count, double step,
                        bool loop, double& position) const noexcept
    {
        PageLease current, next;
        RenderResult result;
        const double end = static_cast<double>(length);
        for (int i = 0; i < count; ++i)
        {
            if (position >= end)
            {
                if (!loop)
                {
                    std::fill(left + i, left + count, 0.0f);
                    std::fill(right + i, right + count, 0.0f);
                    position = end;
                    result.playing = false;
                    return result;
                }
                position = std::fmod(position, end);
            }

            const auto first = static_cast<int64_t>(position);
            const auto second = first + 1 < length ? first + 1 : (loop ? int64_t { 0 } : first);
            const auto firstPage = first / pageSize;
            const auto secondPage = second / pageSize;
            wantedPage.store(firstPage, std::memory_order_relaxed);
            if (next.matches(firstPage))
                current.swap(next);
            const Page* a = current.get(firstPage, pages);
            const Page* b = secondPage == firstPage ? a : next.get(secondPage, pages);
            if (a == nullptr || b == nullptr)
            {
                std::fill(left + i, left + count, 0.0f);
                std::fill(right + i, right + count, 0.0f);
                result.readError = readFailed.load(std::memory_order_acquire);
                result.underrun = !result.readError;
                return result;
            }
            const auto firstOffset = static_cast<size_t>(first % pageSize);
            const auto secondOffset = static_cast<size_t>(second % pageSize);
            const float fraction = static_cast<float>(position - static_cast<double>(first));
            left[i] = a->left[firstOffset] + fraction * (b->left[secondOffset] - a->left[firstOffset]);
            right[i] = a->right[firstOffset] + fraction * (b->right[secondOffset] - a->right[firstOffset]);
            position += step;
        }
        if (position >= end)
        {
            if (loop)
                position = std::fmod(position, end);
            else
            {
                position = end;
                result.playing = false;
            }
        }
        return result;
    }

private:
    static constexpr int pageSize = 32768;
    static constexpr size_t pageCount = 8;
    enum : int { empty = 0, ready = 1, reading = 2, writing = 3 };

    struct Page
    {
        std::atomic<int> state { empty };
        int64_t number = -1;
        std::array<float, pageSize> left {};
        std::array<float, pageSize> right {};
    };

    class PageLease
    {
    public:
        ~PageLease() { release(); }
        bool matches(int64_t number) const noexcept { return page != nullptr && page->number == number; }
        void swap(PageLease& other) noexcept { std::swap(page, other.page); }
        const Page* get(int64_t number, std::array<Page, pageCount>& cache) noexcept
        {
            if (page != nullptr && page->number == number)
                return page;
            release();
            for (auto& candidate : cache)
            {
                int expected = ready;
                if (candidate.state.compare_exchange_strong(expected, reading, std::memory_order_acquire))
                {
                    if (candidate.number == number)
                    {
                        page = &candidate;
                        return page;
                    }
                    candidate.state.store(ready, std::memory_order_release);
                }
            }
            return nullptr;
        }

    private:
        void release() noexcept
        {
            if (page != nullptr)
                page->state.store(ready, std::memory_order_release);
            page = nullptr;
        }
        Page* page = nullptr;
    };

    StandaloneStreamingSource(juce::File sourceFile, std::unique_ptr<juce::AudioFormatReader> sourceReader)
        : juce::Thread("Smartass standalone read-ahead"), file(std::move(sourceFile)),
          sampleRate(sourceReader->sampleRate), length(sourceReader->lengthInSamples),
          reader(std::move(sourceReader)), readBuffer(2, pageSize)
    {
    }

    bool fillPage(int64_t number)
    {
        for (const auto& page : pages)
            if (page.number == number && page.state.load(std::memory_order_acquire) != empty)
                return true;

        const auto wanted = wantedPage.load(std::memory_order_relaxed);
        for (auto& page : pages)
        {
            auto state = page.state.load(std::memory_order_acquire);
            if (state != empty && state != ready)
                continue;
            if (state == ready && (page.number == wanted || page.number == wanted + 1
                                   || page.number == wanted + 2 || page.number == 0))
                continue;
            if (!page.state.compare_exchange_strong(state, writing, std::memory_order_acquire))
                continue;
            readBuffer.clear();
            const auto start = number * pageSize;
            const int count = static_cast<int>(std::min<int64_t>(pageSize, length - start));
            const bool ok = count > 0 && reader->read(&readBuffer, 0, count, start, true, true);
            if (ok)
            {
                if (reader->numChannels == 1)
                    readBuffer.copyFrom(1, 0, readBuffer, 0, 0, count);
                std::copy_n(readBuffer.getReadPointer(0), count, page.left.data());
                std::copy_n(readBuffer.getReadPointer(1), count, page.right.data());
                page.number = number;
                page.state.store(ready, std::memory_order_release);
                return true;
            }
            page.number = -1;
            page.state.store(empty, std::memory_order_release);
            readFailed.store(true, std::memory_order_release);
            return false;
        }
        return true;
    }

    void run() override
    {
        const auto totalPages = (length + pageSize - 1) / pageSize;
        while (!threadShouldExit() && !readFailed.load(std::memory_order_acquire))
        {
            const auto first = wantedPage.load(std::memory_order_relaxed);
            for (int offset = 0; offset < 3 && !threadShouldExit(); ++offset)
            {
                const auto page = first + offset;
                if (page < totalPages && !fillPage(page))
                    return;
            }
            if (!fillPage(0))
                return;
            wait(5);
        }
    }

    const juce::File file;
    const double sampleRate;
    const int64_t length;
    std::unique_ptr<juce::AudioFormatReader> reader;
    juce::AudioBuffer<float> readBuffer;
    mutable std::array<Page, pageCount> pages {};
    mutable std::atomic<int64_t> wantedPage { 0 };
    std::atomic<bool> readFailed { false };
};

}
