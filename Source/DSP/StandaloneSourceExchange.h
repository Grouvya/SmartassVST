#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace aiautopan
{

// One message-thread publisher and one audio-thread reader.
template <typename Source>
class StandaloneSourceExchange
{
public:
    struct Snapshot
    {
        std::shared_ptr<const Source> source;
        uint64_t generation;
    };

    class AudioRead
    {
    public:
        AudioRead(const AudioRead&) = delete;
        AudioRead& operator=(const AudioRead&) = delete;
        ~AudioRead() { owner.audioHazard.store(nullptr); }

        const Snapshot* get() const noexcept { return snapshot; }

    private:
        friend class StandaloneSourceExchange;
        AudioRead(StandaloneSourceExchange& exchange, const Snapshot* value) noexcept
            : owner(exchange), snapshot(value) {}

        StandaloneSourceExchange& owner;
        const Snapshot* snapshot;
    };

    AudioRead readAudio() noexcept
    {
        const Snapshot* candidate = nullptr;
        do
        {
            candidate = published.load();
            audioHazard.store(candidate);
        }
        while (candidate != published.load());
        return AudioRead(*this, candidate);
    }

    // Called only on the message thread, as is currentOnMessageThread().
    void publish(std::shared_ptr<const Source> source)
    {
        auto replacement = std::make_unique<Snapshot>(Snapshot { std::move(source), ++generation });
        if (current)
            retired.push_back(std::move(current));
        current = std::move(replacement);
        published.store(current.get());

        const auto* inUse = audioHazard.load();
        retired.erase(std::remove_if(retired.begin(), retired.end(),
                                    [inUse](const auto& entry) { return entry.get() != inUse; }),
                      retired.end());
    }

    const Snapshot* currentOnMessageThread() const noexcept { return current.get(); }
    bool hasSource() const noexcept { return published.load() != nullptr; }

private:
    std::atomic<const Snapshot*> published { nullptr };
    std::atomic<const Snapshot*> audioHazard { nullptr };
    std::unique_ptr<Snapshot> current;
    std::vector<std::unique_ptr<Snapshot>> retired;
    uint64_t generation = 0;
};

}
