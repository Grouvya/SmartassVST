#pragma once

#include "MixBusIPC.h"
#include <array>
#include <string>
#include <vector>

namespace aiautopan
{

// 4-slot A/B/C/D mix snapshot bank for comparing AI solver iterations side by side.
class MixSnapshotBank
{
public:
    static constexpr size_t kNumSlots = 4;

    struct Slot
    {
        bool populated = false;
        std::string label;
        std::vector<SharedTrackDirective> directives;
    };

    bool saveSlot(size_t slotIdx, const std::string& label, std::vector<SharedTrackDirective> directives)
    {
        if (slotIdx >= kNumSlots)
            return false;
        slots[slotIdx].populated = true;
        slots[slotIdx].label = label.empty() ? defaultLabel(slotIdx) : label;
        slots[slotIdx].directives = std::move(directives);
        activeSlot = static_cast<int>(slotIdx);
        return true;
    }

    bool hasSlot(size_t slotIdx) const noexcept
    {
        return slotIdx < kNumSlots && slots[slotIdx].populated;
    }

    const Slot* getSlot(size_t slotIdx) const noexcept
    {
        return hasSlot(slotIdx) ? &slots[slotIdx] : nullptr;
    }

    const Slot* recallSlot(size_t slotIdx) noexcept
    {
        if (!hasSlot(slotIdx))
            return nullptr;
        activeSlot = static_cast<int>(slotIdx);
        return &slots[slotIdx];
    }

    int getActiveSlot() const noexcept { return activeSlot; }

    void clear() noexcept
    {
        for (auto& s : slots)
        {
            s.populated = false;
            s.label.clear();
            s.directives.clear();
        }
        activeSlot = -1;
    }

private:
    static std::string defaultLabel(size_t idx)
    {
        static constexpr const char* kNames[kNumSlots] = { "A", "B", "C", "D" };
        return kNames[idx % kNumSlots];
    }

    std::array<Slot, kNumSlots> slots {};
    int activeSlot = -1;
};

} // namespace aiautopan
