#pragma once

#include <juce_gui_basics/juce_gui_basics.h>
#include "../AI/AudioFeatures.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>

namespace aiautopan::ui::theme
{

inline bool parseFiniteNumber(const juce::String& text, float& value)
{
    auto str = text.trim().toStdString();
    if (!str.empty() && str.front() == '+')
        str.erase(str.begin());
    if (str.empty())
        return false;
    const auto parsed = std::from_chars(str.data(), str.data() + str.size(), value);
    return parsed.ec == std::errc{} && parsed.ptr == str.data() + str.size() && std::isfinite(value);
}

inline const juce::Colour kBgDark       = juce::Colour(0xFF090C10);
inline const juce::Colour kPanelBg      = juce::Colour(0xFF131820);
inline juce::Colour kPanelBorder        = juce::Colour(0xFF303947);
inline const std::array<juce::Colour, 6> kAccentPalette {
    juce::Colour(0xFF60CDFF), juce::Colour(0xFF22D3EE), juce::Colour(0xFF34D399),
    juce::Colour(0xFFA78BFA), juce::Colour(0xFFFBBF24), juce::Colour(0xFFFB7185)
};
inline const std::array<const char*, 6> kAccentNames {
    "Sky Blue", "Aero Cyan", "Emerald", "Violet", "Amber", "Rose"
};
inline juce::Colour kAccentCyan         = kAccentPalette[0];
inline const juce::Colour kAccentViolet = juce::Colour(0xFFA855F7);
inline const juce::Colour kAccentRose   = juce::Colour(0xFFF43F5E);
inline const juce::Colour kAccentGreen  = juce::Colour(0xFF10B981);
inline const juce::Colour kWarnAmber    = juce::Colour(0xFFF59E0B);
inline const juce::Colour kTextPrimary  = juce::Colour(0xFFF4F7FA);
inline juce::Colour kTextMuted          = juce::Colour(0xFFAEB8C4);
inline int gGlassStyle = 0;
inline int gGlassOpacityPercent = 62;
inline int gAccentIndex = 0;
inline bool gHighContrast = false;

inline void updateContrastPalette()
{
    kPanelBorder = juce::Colour(gHighContrast ? 0xFFB8C6D8 : 0xFF303947);
    kTextMuted = juce::Colour(gHighContrast ? 0xFFF4F7FA : 0xFFAEB8C4);
}

inline void replaceMutedTextColour(juce::Component& component, juce::Colour previous)
{
    if (auto* label = dynamic_cast<juce::Label*>(&component))
        if (label->isColourSpecified(juce::Label::textColourId)
            && label->findColour(juce::Label::textColourId) == previous)
            label->setColour(juce::Label::textColourId, kTextMuted);
    if (auto* button = dynamic_cast<juce::TextButton*>(&component))
        for (auto id : { juce::TextButton::textColourOffId, juce::TextButton::textColourOnId })
            if (button->isColourSpecified(id) && button->findColour(id) == previous)
                button->setColour(id, kTextMuted);
    for (auto* child : component.getChildren())
        replaceMutedTextColour(*child, previous);
}

inline juce::File appearanceSettingsFile()
{
    const auto localAppData = juce::SystemStats::getEnvironmentVariable("LOCALAPPDATA", {});
    const auto settingsRoot = localAppData.isNotEmpty()
        ? juce::File(localAppData)
        : juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
    return settingsRoot
        .getChildFile("Grouvya")
        .getChildFile("SmartassVST")
        .getChildFile("settings.ini");
}

inline void loadAppearanceSettings()
{
    const auto file = appearanceSettingsFile();
    if (!file.existsAsFile())
        return;

    for (const auto& line : juce::StringArray::fromLines(file.loadFileAsString()))
    {
        const int separator = line.indexOfChar('=');
        if (separator <= 0)
            continue;
        const auto key = line.substring(0, separator).trim();
        const int value = line.substring(separator + 1).trim().getIntValue();
        if (key == "GlassStyle")
            gGlassStyle = std::clamp(value, 0, 2);
        else if (key == "GlassOpacity")
            gGlassOpacityPercent = std::clamp(value, 45, 100);
        else if (key == "AccentKey")
            gAccentIndex = std::clamp(value, 0, static_cast<int>(kAccentPalette.size()) - 1);
        else if (key == "HighContrast")
            gHighContrast = value != 0;
    }
    kAccentCyan = kAccentPalette[static_cast<size_t>(gAccentIndex)];
    updateContrastPalette();
}

inline bool saveAppearanceSettings()
{
    const auto file = appearanceSettingsFile();
    const auto directory = file.getParentDirectory();
    if (!directory.exists() && !directory.createDirectory().wasOk())
        return false;

    return file.replaceWithText(
        "GlassStyle=" + juce::String(gGlassStyle) + "\n"
        + "GlassOpacity=" + juce::String(gGlassOpacityPercent) + "\n"
        + "AccentKey=" + juce::String(gAccentIndex) + "\n"
        + "HighContrast=" + juce::String(gHighContrast ? 1 : 0) + "\n");
}

inline juce::String formatPanText(float pan)
{
    const int pct = static_cast<int>(std::round(std::abs(pan) * 100.0f));
    if (pct <= 1)
        return "C";
    return (pan < 0.0f ? "L" : "R") + juce::String(pct);
}

inline juce::Colour sectionColour(aiautopan::MixSection s)
{
    switch (s)
    {
        case aiautopan::MixSection::Drop:      return kAccentRose;
        case aiautopan::MixSection::Buildup:   return kWarnAmber;
        case aiautopan::MixSection::Breakdown: return kAccentViolet;
        default:                               return kTextMuted;
    }
}

inline void drawGlassCard(juce::Graphics& g, juce::Rectangle<float> bounds, float radius)
{
    if (gHighContrast)
    {
        g.setColour(juce::Colour(0xFF090C10));
        g.fillRoundedRectangle(bounds, radius);
        g.setColour(kPanelBorder);
        g.drawRoundedRectangle(bounds.reduced(0.7f), radius, 1.5f);
        return;
    }
    const float opacity = gGlassStyle == 2 ? 1.0f : static_cast<float>(gGlassOpacityPercent) / 100.0f;
    const auto top = gGlassStyle == 1 ? juce::Colour(0xFF202731) : juce::Colour(0xFF1A2028);
    const auto bottom = gGlassStyle == 2 ? juce::Colour(0xFF10151B) : juce::Colour(0xFF11171E);
    juce::ColourGradient fill(top.withAlpha(opacity), bounds.getX(), bounds.getY(),
                              bottom.withAlpha(opacity), bounds.getX(), bounds.getBottom(), false);
    g.setColour(juce::Colours::black.withAlpha(0.30f));
    g.fillRoundedRectangle(bounds.translated(0.0f, 3.0f), radius);
    g.setGradientFill(fill);
    g.fillRoundedRectangle(bounds, radius);
    g.setColour(juce::Colours::white.withAlpha(gGlassStyle == 0 ? 0.14f : 0.05f));
    g.drawRoundedRectangle(bounds.reduced(0.7f), radius, 1.0f);
    g.setColour(kAccentCyan.withAlpha(gGlassStyle == 0 ? 0.30f : 0.14f));
    g.drawLine(bounds.getX() + radius, bounds.getY() + 1.0f,
               bounds.getRight() - radius, bounds.getY() + 1.0f, 1.1f);
}

} // namespace aiautopan::ui::theme
