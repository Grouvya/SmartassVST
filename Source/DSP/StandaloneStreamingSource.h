#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include "WindowedSincKernel.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <memory>
#include <new>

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
        bool filterBuffering = false;
    };

    static std::shared_ptr<StandaloneStreamingSource> open(const juce::File& file)
    {
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();
        auto reader = std::unique_ptr<juce::AudioFormatReader>(formats.createReaderFor(file));
        if (!reader || reader->lengthInSamples < 512 || !std::isfinite(reader->sampleRate) || reader->sampleRate < 8000.0
            || reader->sampleRate > 384000.0 || reader->numChannels == 0 || reader->numChannels > 2)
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
        std::array<PageLease, 3> leases;
        size_t nextLease = 0;
        FilterLease filter;
        RenderResult result;
        if (left == nullptr || right == nullptr || count <= 0 || length <= 0)
        {
            result.playing = false;
            return result;
        }
        if (!std::isfinite(position) || position < 0.0)
            position = 0.0;
        const double end = static_cast<double>(length);
        wantedLoop.store(loop, std::memory_order_relaxed);
        if (!std::isfinite(step) || step <= 0.0 || step > 48.0)
        {
            std::fill_n(left, count, 0.0f);
            std::fill_n(right, count, 0.0f);
            result.readError = true;
            return result;
        }
        requestedRatio.store(step, std::memory_order_release);
        wantedPage.store(static_cast<int64_t>(std::min(position, end - 1.0)) / pageSize,
                         std::memory_order_relaxed);
        const WindowedSincKernel* kernel = step > 1.0 ? filter.get(step, filters) : nullptr;
        if (step > 1.0 && kernel == nullptr)
        {
            std::fill_n(left, count, 0.0f);
            std::fill_n(right, count, 0.0f);
            result.readError = readFailed.load(std::memory_order_acquire);
            result.underrun = !result.readError;
            result.filterBuffering = result.underrun;
            return result;
        }
        auto getPage = [&](int64_t number) noexcept -> const Page*
        {
            for (auto& lease : leases)
                if (lease.matches(number))
                    return lease.get(number, pages);
            auto& lease = leases[nextLease];
            nextLease = (nextLease + 1) % leases.size();
            return lease.get(number, pages);
        };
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
            const auto firstPage = first / pageSize;
            wantedPage.store(firstPage, std::memory_order_relaxed);
            bool available = true;
            if (kernel != nullptr)
            {
                const int radius = kernel->getRadius();
                const int taps = kernel->getTaps();
                const float* coefficients = kernel->getCoefficients(position - first);
                const int64_t start = first - radius + 1;
                double sumL = 0.0, sumR = 0.0;
                if (start >= 0 && start + taps <= length)
                {
                    for (int tap = 0; tap < taps;)
                    {
                        const int64_t index = start + tap;
                        const Page* page = getPage(index / pageSize);
                        if (page == nullptr) { available = false; break; }
                        const auto offset = static_cast<size_t>(index % pageSize);
                        const int segment = std::min(taps - tap, pageSize - static_cast<int>(offset));
                        for (int j = 0; j < segment; ++j)
                        {
                            sumL += page->left[offset + j] * coefficients[tap + j];
                            sumR += page->right[offset + j] * coefficients[tap + j];
                        }
                        tap += segment;
                    }
                }
                else
                {
                    for (int tap = 0; tap < taps; ++tap)
                    {
                        int64_t index = start + tap;
                        if (loop)
                        {
                            index %= length;
                            if (index < 0) index += length;
                        }
                        else
                            index = std::clamp<int64_t>(index, 0, length - 1);
                        const Page* page = getPage(index / pageSize);
                        if (page == nullptr) { available = false; break; }
                        const auto offset = static_cast<size_t>(index % pageSize);
                        sumL += page->left[offset] * coefficients[tap];
                        sumR += page->right[offset] * coefficients[tap];
                    }
                }
                left[i] = static_cast<float>(sumL);
                right[i] = static_cast<float>(sumR);
            }
            else
            {
                const auto second = first + 1 < length ? first + 1 : (loop ? int64_t { 0 } : first);
                const Page* a = getPage(firstPage);
                if (a == nullptr)
                    available = false;
                else
                {
                    const auto firstOffset = static_cast<size_t>(first % pageSize);
                    const float firstL = a->left[firstOffset];
                    const float firstR = a->right[firstOffset];
                    const Page* b = second / pageSize == firstPage ? a : getPage(second / pageSize);
                    if (b == nullptr)
                        available = false;
                    else
                    {
                        const auto secondOffset = static_cast<size_t>(second % pageSize);
                        const float fraction = static_cast<float>(position - static_cast<double>(first));
                        left[i] = firstL + fraction * (b->left[secondOffset] - firstL);
                        right[i] = firstR + fraction * (b->right[secondOffset] - firstR);
                    }
                }
            }
            if (!available)
            {
                std::fill(left + i, left + count, 0.0f);
                std::fill(right + i, right + count, 0.0f);
                result.readError = readFailed.load(std::memory_order_acquire);
                result.underrun = !result.readError;
                return result;
            }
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
    static constexpr size_t pageCount = 10;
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

    struct FilterSlot
    {
        std::atomic<int> state { empty };
        WindowedSincKernel kernel;
    };

    class FilterLease
    {
    public:
        ~FilterLease()
        {
            if (slot != nullptr)
                slot->state.store(ready, std::memory_order_release);
        }

        const WindowedSincKernel* get(double ratio, std::array<FilterSlot, 2>& cache) noexcept
        {
            for (auto& candidate : cache)
            {
                int expected = ready;
                if (candidate.state.compare_exchange_strong(expected, reading, std::memory_order_acquire))
                {
                    if (candidate.kernel.getRatio() == ratio)
                    {
                        slot = &candidate;
                        return &candidate.kernel;
                    }
                    candidate.state.store(ready, std::memory_order_release);
                }
            }
            return nullptr;
        }
    private:
        FilterSlot* slot = nullptr;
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
            const auto lastPage = (length - 1) / pageSize;
            if (state == ready && (page.number == wanted - 1 || page.number == wanted
                                   || page.number == wanted + 1 || page.number == wanted + 2
                                   || page.number == 0
                                   || (wantedLoop.load(std::memory_order_relaxed)
                                       && (page.number == lastPage || page.number == lastPage - 1))))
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
            if (!prepareRequestedFilter())
                return;
            const auto first = wantedPage.load(std::memory_order_relaxed);
            for (int offset = -1; offset < 3 && !threadShouldExit(); ++offset)
            {
                const auto page = first + offset;
                if (page >= 0 && page < totalPages && !fillPage(page))
                    return;
            }
            if (!fillPage(0))
                return;
            if (wantedLoop.load(std::memory_order_relaxed))
            {
                if (!fillPage(totalPages - 1))
                    return;
                if (totalPages > 1 && !fillPage(totalPages - 2))
                    return;
            }
            wait(5);
        }
    }

    bool prepareRequestedFilter()
    {
        const double ratio = requestedRatio.load(std::memory_order_acquire);
        if (ratio <= 1.0)
            return true;
        for (const auto& slot : filters)
        {
            const int state = slot.state.load(std::memory_order_acquire);
            if ((state == ready || state == reading) && slot.kernel.getRatio() == ratio)
                return true;
        }
        for (auto& slot : filters)
        {
            int state = slot.state.load(std::memory_order_acquire);
            if (state != empty && state != ready)
                continue;
            if (!slot.state.compare_exchange_strong(state, writing, std::memory_order_acquire))
                continue;
            bool prepared = false;
            try
            {
                prepared = slot.kernel.prepare(ratio, 512, [this, ratio] {
                    return threadShouldExit() || requestedRatio.load(std::memory_order_acquire) != ratio;
                });
            }
            catch (const std::bad_alloc&)
            {
                slot.state.store(empty, std::memory_order_release);
                readFailed.store(true, std::memory_order_release);
                return false;
            }
            slot.state.store(prepared ? ready : empty, std::memory_order_release);
            return true;
        }
        return true;
    }

    const juce::File file;
    const double sampleRate;
    const int64_t length;
    std::unique_ptr<juce::AudioFormatReader> reader;
    juce::AudioBuffer<float> readBuffer;
    mutable std::array<Page, pageCount> pages {};
    mutable std::atomic<int64_t> wantedPage { 0 };
    mutable std::atomic<bool> wantedLoop { false };
    mutable std::atomic<double> requestedRatio { 1.0 };
    mutable std::array<FilterSlot, 2> filters {};
    std::atomic<bool> readFailed { false };
};

}
