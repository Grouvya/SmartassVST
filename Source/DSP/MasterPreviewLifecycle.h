#pragma once

#include <atomic>
#include <cstdint>

namespace aiautopan
{

class MasterPreviewLifecycle
{
public:
    uint64_t prepareStart() noexcept
    {
        const auto candidate = epoch.fetch_add(1) + 1;
        active.store(0);
        return candidate;
    }

    bool canStart() const noexcept { return restores.load() == 0; }

    bool commit(uint64_t candidate) noexcept
    {
        active.store(candidate);
        return canStart() && isActive();
    }

    void stop() noexcept
    {
        epoch.fetch_add(1);
        active.store(0);
    }

    void beginRestore() noexcept
    {
        restores.fetch_add(1);
        stop();
    }

    void endRestore() noexcept
    {
        stop();
        restores.fetch_sub(1);
    }

    bool isActive() const noexcept
    {
        const auto before = epoch.load();
        const auto current = active.load();
        const auto restoring = restores.load();
        return current != 0 && current == before && restoring == 0 && epoch.load() == before;
    }

    uint64_t activeEpoch() const noexcept { return active.load(); }
    uint64_t currentEpoch() const noexcept { return epoch.load(); }

private:
    std::atomic<uint64_t> epoch { 1 };
    std::atomic<uint64_t> active { 0 };
    std::atomic<unsigned> restores { 0 };
};

}
