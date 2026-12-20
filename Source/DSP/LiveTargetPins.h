#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace aiautopan
{

inline constexpr uint8_t pinGain = 1u;
inline constexpr uint8_t pinPan = 2u;
inline constexpr uint8_t pinEq = 4u;
inline constexpr uint8_t pinCompressor = 8u;
inline constexpr uint8_t allLiveTargetPins = pinGain | pinPan | pinEq | pinCompressor;

struct LiveTargets
{
    float gainDb = 0.0f;
    float pan = 0.0f;
    std::array<float, 6> eq {};
    // Threshold dB, ratio, attack ms, release ms, makeup dB, mix.
    std::array<float, 6> compressor { -16.0f, 2.5f, 12.0f, 80.0f, 0.0f, 0.0f };
};

class LiveTargetPins
{
public:
    struct Snapshot
    {
        uint8_t mask = 0;
        LiveTargets targets;
    };

    struct Applied
    {
        LiveTargets targets;
        uint8_t mask = 0;
    };

    uint8_t getMask() const noexcept { return mask.load(); }

    bool set(uint8_t pin, bool enabled, const LiveTargets& values)
    {
        if (pin != pinGain && pin != pinPan && pin != pinEq && pin != pinCompressor)
            return false;
        if (enabled && !valid(pin, values))
            return false;
        const std::lock_guard<std::mutex> lock(controlMutex);
        revision.fetch_add(1);
        if (!enabled)
        {
            mask.fetch_and(static_cast<uint8_t>(~pin));
            revision.fetch_add(1);
            return true;
        }
        store(pin, values);
        mask.fetch_or(pin);
        revision.fetch_add(1);
        return true;
    }

    Snapshot snapshot() const
    {
        const std::lock_guard<std::mutex> lock(controlMutex);
        const auto pinned = readSnapshot();
        return { pinned.mask, applySnapshot({}, pinned) };
    }

    uint8_t restore(uint8_t requested, const LiveTargets& values)
    {
        const std::lock_guard<std::mutex> lock(controlMutex);
        revision.fetch_add(1);
        uint8_t restored = 0;
        for (const auto pin : { pinGain, pinPan, pinEq, pinCompressor })
        {
            if ((requested & pin) != 0 && valid(pin, values))
            {
                store(pin, values);
                restored = static_cast<uint8_t>(restored | pin);
            }
        }
        mask.store(restored);
        revision.fetch_add(1);
        return restored;
    }

    // One audio-thread reader; use the last complete snapshot if a write overlaps.
    Applied applyForAudio(LiveTargets values) noexcept
    {
        const auto before = revision.load();
        if ((before & 1u) == 0)
        {
            const auto candidate = readSnapshot();
            if (revision.load() == before)
                audioSnapshot = candidate;
        }
        return { applySnapshot(values, audioSnapshot), audioSnapshot.mask };
    }

private:
    void store(uint8_t pin, const LiveTargets& values) noexcept
    {
        if (pin == pinGain) gain.store(values.gainDb);
        if (pin == pinPan) pan.store(values.pan);
        if (pin == pinEq)
            for (size_t i = 0; i < eq.size(); ++i) eq[i].store(values.eq[i]);
        if (pin == pinCompressor)
            for (size_t i = 0; i < compressor.size(); ++i)
                compressor[i].store(values.compressor[i]);
    }

    Snapshot readSnapshot() const noexcept
    {
        Snapshot result;
        result.mask = mask.load();
        result.targets.gainDb = gain.load();
        result.targets.pan = pan.load();
        for (size_t i = 0; i < eq.size(); ++i) result.targets.eq[i] = eq[i].load();
        for (size_t i = 0; i < compressor.size(); ++i) result.targets.compressor[i] = compressor[i].load();
        return result;
    }

    static LiveTargets applySnapshot(LiveTargets values, const Snapshot& pinned) noexcept
    {
        if ((pinned.mask & pinGain) != 0) values.gainDb = pinned.targets.gainDb;
        if ((pinned.mask & pinPan) != 0) values.pan = pinned.targets.pan;
        if ((pinned.mask & pinEq) != 0) values.eq = pinned.targets.eq;
        if ((pinned.mask & pinCompressor) != 0) values.compressor = pinned.targets.compressor;
        return values;
    }

    static bool valid(uint8_t pin, const LiveTargets& v) noexcept
    {
        auto inRange = [](float x, float lo, float hi) {
            return std::isfinite(x) && x >= lo && x <= hi;
        };
        if (pin == pinGain) return inRange(v.gainDb, -10.5f, 10.5f);
        if (pin == pinPan) return inRange(v.pan, -1.0f, 1.0f);
        if (pin == pinEq)
        {
            for (const float x : v.eq) if (!inRange(x, -24.0f, 24.0f)) return false;
            return true;
        }
        return inRange(v.compressor[0], -100.0f, 12.0f)
            && inRange(v.compressor[1], 0.0f, 20.0f)
            && inRange(v.compressor[2], 0.0f, 1000.0f)
            && inRange(v.compressor[3], 0.0f, 5000.0f)
            && inRange(v.compressor[4], -24.0f, 24.0f)
            && inRange(v.compressor[5], 0.0f, 1.0f);
    }

    mutable std::mutex controlMutex;
    std::atomic<uint64_t> revision { 0 };
    Snapshot audioSnapshot;
    std::atomic<uint8_t> mask { 0 };
    std::atomic<float> gain { 0.0f }, pan { 0.0f };
    std::array<std::atomic<float>, 6> eq {};
    std::array<std::atomic<float>, 6> compressor {};
};

}
