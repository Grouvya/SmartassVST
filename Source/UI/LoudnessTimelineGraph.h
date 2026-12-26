#pragma once

#include <juce_gui_basics/juce_gui_basics.h>
#include <algorithm>
#include <array>
#include <cmath>

namespace aiautopan::ui
{

// Renders a compact real-time Short-Term LUFS & Gain-Reduction timeline graph
// with a dashed delivery target LUFS reference line inside MasterSummaryPage.
template <size_t N>
inline void drawLoudnessTimelineGraph(juce::Graphics& g,
                                      const juce::Rectangle<float>& rect,
                                      const std::array<float, N>& lufsHistory,
                                      const std::array<float, N>& grHistory,
                                      float targetLufs,
                                      juce::Colour accentCyan,
                                      juce::Colour accentRose,
                                      juce::Colour warnAmber,
                                      juce::Colour borderColour,
                                      float sectionOffsetDb = 0.0f)
{
    if constexpr (N < 2)
        return;
    if (rect.getWidth() < 48.0f || rect.getHeight() < 12.0f)
        return;

    g.setColour(juce::Colour(0xFF0A0F1A));
    g.fillRoundedRectangle(rect, 3.5f);
    g.setColour(borderColour);
    g.drawRoundedRectangle(rect, 3.5f, 0.8f);

    const auto inner = rect.reduced(3.0f, 2.0f);
    constexpr float minLufs = -36.0f;
    constexpr float maxLufs = -4.0f;
    const auto yForLufs = [&](float lufs) {
        const float safeL = std::isfinite(lufs) ? lufs : minLufs;
        const float norm = std::clamp((safeL - minLufs) / (maxLufs - minLufs), 0.0f, 1.0f);
        return inner.getBottom() - norm * inner.getHeight();
    };

    // Dashed target LUFS reference line
    const float tgtY = yForLufs(targetLufs);
    juce::Path tgtPath;
    tgtPath.startNewSubPath(inner.getX(), tgtY);
    tgtPath.lineTo(inner.getRight(), tgtY);
    const float dashes[2] = { 3.0f, 2.5f };
    juce::Path dashedTgt;
    juce::PathStrokeType(0.9f).createDashedStroke(dashedTgt, tgtPath, dashes, 2);
    g.setColour(warnAmber.withAlpha(0.55f));
    g.fillPath(dashedTgt);

    // Optional per-section LUFS offset target line (SectionTimeline)
    if (std::isfinite(sectionOffsetDb) && std::abs(sectionOffsetDb) > 0.05f)
    {
        const float secY = yForLufs(targetLufs + sectionOffsetDb);
        juce::Path secPath;
        secPath.startNewSubPath(inner.getX(), secY);
        secPath.lineTo(inner.getRight(), secY);
        juce::Path dashedSec;
        juce::PathStrokeType(1.0f).createDashedStroke(dashedSec, secPath, dashes, 2);
        g.setColour(juce::Colour(0xFF34D399).withAlpha(0.78f));
        g.fillPath(dashedSec);
    }

    // Gain-reduction envelope (hanging downward from top)
    juce::Path grPath;
    bool hasGr = false;
    for (size_t i = 0; i < N; ++i)
    {
        const float rawGr = std::isfinite(grHistory[i]) ? std::abs(grHistory[i]) : 0.0f;
        const float gr = std::clamp(rawGr, 0.0f, 12.0f);
        if (gr > 0.1f) hasGr = true;
        const float x = inner.getX() + inner.getWidth() * (static_cast<float>(i) / static_cast<float>(N - 1));
        const float y = inner.getY() + (gr / 12.0f) * (inner.getHeight() * 0.55f);
        if (i == 0) grPath.startNewSubPath(x, y);
        else grPath.lineTo(x, y);
    }
    if (hasGr)
    {
        g.setColour(accentRose.withAlpha(0.75f));
        g.strokePath(grPath, juce::PathStrokeType(1.0f));
    }

    // Short-term LUFS curve
    juce::Path lufsPath;
    bool hasLufs = false;
    for (size_t i = 0; i < N; ++i)
    {
        const float l = std::isfinite(lufsHistory[i]) ? lufsHistory[i] : -70.0f;
        if (l > -60.0f) hasLufs = true;
        const float x = inner.getX() + inner.getWidth() * (static_cast<float>(i) / static_cast<float>(N - 1));
        const float y = yForLufs(l > -60.0f ? l : minLufs);
        if (i == 0) lufsPath.startNewSubPath(x, y);
        else lufsPath.lineTo(x, y);
    }
    if (hasLufs)
    {
        g.setColour(accentCyan);
        g.strokePath(lufsPath, juce::PathStrokeType(1.3f));
    }
}

} // namespace aiautopan::ui
