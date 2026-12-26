#pragma once

#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace aiautopan
{

inline constexpr size_t kMaxTimelineSections = 64;

struct SectionTrim
{
    std::array<float, 6> eq6Db {};
    float gainTrimDb = 0.0f;
    float depthTrim = 0.0f;
    float widthTrim = 0.0f;
    float panTrim = 0.0f;
    float compThreshTrimDb = 0.0f;
    float tailScale = 1.0f;
};

inline float advanceSectionTrim(SectionTrim& current, const SectionTrim& target, float alpha) noexcept
{
    float remaining = 0.0f;
    const auto approach = [&remaining, alpha](float& value, float destination)
    {
        value += alpha * (destination - value);
        remaining = std::max(remaining, std::abs(destination - value));
    };
    for (size_t i = 0; i < current.eq6Db.size(); ++i)
        approach(current.eq6Db[i], target.eq6Db[i]);
    approach(current.gainTrimDb, target.gainTrimDb);
    approach(current.depthTrim, target.depthTrim);
    approach(current.widthTrim, target.widthTrim);
    approach(current.panTrim, target.panTrim);
    approach(current.compThreshTrimDb, target.compThreshTrimDb);
    approach(current.tailScale, target.tailScale);
    return remaining;
}

struct SectionTargetBase
{
    std::array<float, 6> eq {};
    std::array<float, 6> userEq {};
    float compressorThreshold = -16.0f;
    float width = 1.0f;
    float depth = 0.0f;
    float gainDb = 0.0f;
    float vocalRiderDb = 0.0f;
    float delayMix = 0.0f;
    float reverbMix = 0.0f;
    float preMatchGainDb = 0.0f;
    bool master = false;
    bool showPreMix = false;
};

struct SectionTargets
{
    std::array<float, 6> eq {};
    float compressorThreshold = -16.0f;
    float width = 1.0f;
    float depth = 0.0f;
    float gainDb = 0.0f;
    float delayMix = 0.0f;
    float reverbMix = 0.0f;
};

inline SectionTargets calculateSectionTargets(const SectionTargetBase& base, const SectionTrim& trim,
                                              bool active) noexcept
{
    SectionTargets result;
    for (size_t i = 0; i < result.eq.size(); ++i)
        result.eq[i] = std::clamp(base.eq[i] + (active ? trim.eq6Db[i] : base.userEq[i]), -9.0f, 9.0f);
    result.compressorThreshold = std::clamp(base.compressorThreshold
        + (active ? trim.compThreshTrimDb : 0.0f), -34.0f, -2.0f);
    result.width = std::clamp(base.width + (active ? trim.widthTrim : 0.0f), 0.0f, 1.75f);
    result.depth = std::clamp(base.depth + (active ? trim.depthTrim : 0.0f), 0.0f, 1.0f);
    float gain = base.gainDb;
    if (active && !base.master)
        gain = std::clamp(gain + trim.gainTrimDb, -10.5f, 10.5f);
    result.gainDb = std::clamp(gain + base.vocalRiderDb, -10.5f, 10.5f);
    if (base.showPreMix && !base.master)
        result.gainDb = base.preMatchGainDb;
    const float tail = active ? std::clamp(trim.tailScale, 0.5f, 1.4f) : 1.0f;
    result.delayMix = std::clamp(base.delayMix * tail, 0.0f, 0.45f);
    result.reverbMix = std::clamp(base.reverbMix * tail, 0.0f, 0.45f);
    return result;
}

struct SectionTimelineEntry
{
    double startPpq = 0.0;
    double endPpq = 0.0;
    int32_t scene = 0;
    float lufsOffsetDb = 0.0f; // [-6.0 .. +3.0 LU] per-section loudness offset
};

struct SectionTimeline
{
    std::array<SectionTimelineEntry, kMaxTimelineSections> sections {};
    uint32_t count = 0;
    bool enabled = false;
};

inline bool isValidSectionTimeline(const SectionTimeline& timeline) noexcept
{
    if (timeline.count > kMaxTimelineSections || (timeline.enabled && timeline.count == 0))
        return false;
    double previousEnd = 0.0;
    for (uint32_t i = 0; i < timeline.count; ++i)
    {
        const auto& section = timeline.sections[i];
        if (!std::isfinite(section.startPpq) || !std::isfinite(section.endPpq)
            || section.startPpq < 0.0 || section.endPpq <= section.startPpq
            || section.startPpq < previousEnd || section.scene < 0 || section.scene > 2)
            return false;
        previousEnd = section.endPpq;
    }
    return true;
}

inline int sectionTimelineSceneAt(const SectionTimeline& timeline, double ppq) noexcept
{
    if (!timeline.enabled || !std::isfinite(ppq))
        return -1;
    for (uint32_t i = 0; i < timeline.count; ++i)
    {
        const auto& section = timeline.sections[i];
        if (ppq >= section.startPpq && ppq < section.endPpq)
            return section.scene;
    }
    return -1;
}

struct SectionTimelineCapture
{
    SectionTimeline timeline {};
    double lastPpq = -1.0;
    bool interrupted = false;

    void add(double ppq, int scene) noexcept
    {
        if (interrupted || !std::isfinite(ppq) || ppq < 0.0 || scene < 0 || scene > 2)
            return;
        if (lastPpq >= 0.0 && (ppq < lastPpq || ppq - lastPpq > 1.0))
            interrupted = true;
        else if (timeline.count == 0 || timeline.sections[timeline.count - 1].scene != scene)
        {
            if (timeline.count > 0 && timeline.sections[timeline.count - 1].startPpq == ppq)
                timeline.sections[timeline.count - 1].scene = scene;
            else if (timeline.count >= kMaxTimelineSections)
                interrupted = true;
            else
            {
                if (timeline.count > 0)
                    timeline.sections[timeline.count - 1].endPpq = ppq;
                timeline.sections[timeline.count++] = { ppq, ppq, scene };
            }
        }
        else
            timeline.sections[timeline.count - 1].endPpq = ppq;
        lastPpq = ppq;
    }

    SectionTimeline snapshot() const noexcept
    {
        auto result = timeline;
        while (result.count > 0 && result.sections[result.count - 1].endPpq <= result.sections[result.count - 1].startPpq)
            --result.count;
        return result;
    }
};

}
