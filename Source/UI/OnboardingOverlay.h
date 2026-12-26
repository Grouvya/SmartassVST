#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

namespace aiautopan::ui
{

// Draws a compact, non-intrusive onboarding / quick-start hint inside the stage radar
// when no peer tracks are linked and audio is idle. Disappears automatically once audio
// plays or another Smartass VST instance links.
inline void drawStageOnboardingHint(juce::Graphics& g,
                                    const juce::Rectangle<float>& radarArea,
                                    bool isStandalone,
                                    bool masterBusMode,
                                    juce::Colour accentCyan,
                                    juce::Colour textPrimary,
                                    juce::Colour textMuted)
{
    if (radarArea.getWidth() < 220.0f || radarArea.getHeight() < 120.0f)
        return;

    const float cardW = std::min(radarArea.getWidth() - 28.0f, 360.0f);
    const float cardH = isStandalone ? 58.0f : 72.0f;
    auto card = juce::Rectangle<float>(
        radarArea.getCentreX() - cardW * 0.5f,
        radarArea.getBottom() - cardH - 26.0f,
        cardW,
        cardH);

    g.setColour(juce::Colour(0xD8111622));
    g.fillRoundedRectangle(card, 8.0f);
    g.setColour(accentCyan.withAlpha(0.38f));
    g.drawRoundedRectangle(card, 8.0f, 1.0f);

    auto inner = card.reduced(10.0f, 6.0f);
    g.setColour(accentCyan);
    g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
    g.drawText(isStandalone ? "QUICK START — STANDALONE" : "QUICK START — LINK TRACKS",
               inner.removeFromTop(15.0f), juce::Justification::centredLeft, true);

    g.setColour(textPrimary.withAlpha(0.92f));
    g.setFont(juce::FontOptions(10.5f, juce::Font::plain));
    if (isStandalone)
    {
        g.drawFittedText("Drag 2-32 stems (or 1 stereo mix for Neural 4-Stem Separation) onto this window, or load a song in the player bar below.",
                         inner.toNearestInt(), juce::Justification::centredLeft, 2);
    }
    else
    {
        const juce::String steps = masterBusMode
            ? "1. Insert Smartass VST on your mix tracks.\n2. Play the song & click Analyze & Master.\n3. Review proposed moves, then Apply Selected."
            : "1. Insert Smartass VST on tracks + Master Bus.\n2. On Master, set Role = Master Bus (Conductor).\n3. Play audio & click Analyze & Master.";
        g.setColour(textMuted.brighter(0.28f));
        g.drawFittedText(steps, inner.toNearestInt(), juce::Justification::centredLeft, 3);
    }
}

} // namespace aiautopan::ui
