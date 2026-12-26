#pragma once

#include <juce_gui_basics/juce_gui_basics.h>
#include "../AI/AudioFeatures.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace aiautopan::ui
{

// Draws the 24-band (1/3-octave) surgical dynamic unmasking curve, live per-band
// gain-reduction bars, and the peak-cut frequency/dB tag on the spectrum display.
inline void drawSurgicalMaskingHeatmap(juce::Graphics& g,
                                       const juce::Rectangle<float>& specRect,
                                       const std::array<float, kNumBands24>& unmask24Db,
                                       bool masterBusMode,
                                       juce::Colour accentRose,
                                       juce::Colour warnAmber)
{
    if (specRect.getWidth() < 24.0f || specRect.getHeight() < 12.0f)
        return;

    bool anySurg24 = false;
    int worstClashBand = -1;
    float worstClashDip = -0.35f;

    const float zeroY = specRect.getY() + specRect.getHeight() * 0.18f;
    const float maxDropH = specRect.getHeight() * 0.72f;
    const float usableW = std::max(1.0f, specRect.getWidth() - 12.0f);
    const float bandW = std::max(3.0f, (usableW / static_cast<float>(kNumBands24)) * 0.78f);

    for (int b24 = 0; b24 < kNumBands24; ++b24)
    {
        const float rawD24 = unmask24Db[static_cast<size_t>(b24)];
        const float d24 = std::isfinite(rawD24) ? rawD24 : 0.0f;
        if (std::abs(d24) > 0.15f)
            anySurg24 = true;
        if (d24 < worstClashDip)
        {
            worstClashDip = d24;
            worstClashBand = b24;
        }
        if (d24 < -0.25f)
        {
            const float hx = specRect.getX() + 6.0f + usableW * (static_cast<float>(b24) / 23.0f);
            const float normCut = std::clamp((-d24) / 6.0f, 0.0f, 1.0f);
            const float barH = std::max(3.0f, normCut * maxDropH);
            const float alpha = std::clamp(0.10f + normCut * 0.34f, 0.10f, 0.44f);

            // Soft full-height collision column glow for stronger cuts
            if (d24 < -0.55f)
            {
                g.setColour(accentRose.withAlpha(alpha * 0.45f));
                g.fillRect(hx - bandW * 0.5f, specRect.getY() + 2.0f, bandW, specRect.getHeight() - 4.0f);
            }

            // Live gain-reduction bar hanging downward from the 0 dB line
            g.setColour(accentRose.interpolatedWith(warnAmber, normCut * 0.35f).withAlpha(alpha + 0.18f));
            g.fillRoundedRectangle(hx - bandW * 0.42f, zeroY, bandW * 0.84f, barH, 1.5f);
        }
    }

    if (anySurg24)
    {
        juce::Path surgPath;
        for (int b24 = 0; b24 < kNumBands24; ++b24)
        {
            const float fx = specRect.getX() + 6.0f + usableW * (static_cast<float>(b24) / 23.0f);
            const float rawD = unmask24Db[static_cast<size_t>(b24)];
            const float d24 = std::clamp(std::isfinite(rawD) ? rawD : 0.0f, -5.5f, 1.8f);
            const float fy = zeroY - (d24 / 5.5f) * (specRect.getHeight() * 0.55f);
            if (b24 == 0)
                surgPath.startNewSubPath(fx, fy);
            else
                surgPath.lineTo(fx, fy);
        }
        g.setColour(accentRose.brighter(0.22f));
        g.strokePath(surgPath, juce::PathStrokeType(1.35f));
    }

    if (worstClashBand >= 0 && !masterBusMode)
    {
        const float fc = kBand24CenterHz[static_cast<size_t>(worstClashBand)];
        const juce::String hzTag = (fc >= 1000.0f)
            ? (juce::String(fc / 1000.0f, 1) + "kHz " + juce::String(worstClashDip, 1) + "dB GR")
            : (juce::String(static_cast<int>(std::round(fc))) + "Hz " + juce::String(worstClashDip, 1) + "dB GR");
        g.setColour(warnAmber);
        g.setFont(juce::FontOptions(9.0f, juce::Font::bold));
        g.drawText(hzTag, specRect.reduced(4.0f, 1.0f), juce::Justification::topRight);
    }
}

// Draws a subtle dashed Pre-AI vs Post-AI 8-band spectral contour so producers can see
// the tonal shift at a glance right over the live spectrum bars.
inline void drawBeforeAfterSpectrumTrace(juce::Graphics& g,
                                         const juce::Rectangle<float>& specRect,
                                         const std::array<float, kNumFreqBands>& bandEnergies,
                                         const std::array<float, kNumFreqBands>& eqShiftDb,
                                         juce::Colour postColour)
{
    if (specRect.getWidth() < 24.0f || specRect.getHeight() < 12.0f)
        return;

    bool anyShift = false;
    for (float db : eqShiftDb)
        if (std::isfinite(db) && std::abs(db) > 0.25f) { anyShift = true; break; }
    if (!anyShift)
        return;

    const float barGap = 4.0f;
    const float barW = (specRect.getWidth() - barGap * 9.0f) / 8.0f;
    juce::Path postPath;
    for (int b = 0; b < kNumFreqBands; ++b)
    {
        const float rawB = bandEnergies[static_cast<size_t>(b)];
        const float rawShift = eqShiftDb[static_cast<size_t>(b)];
        const float rawE = std::clamp((std::isfinite(rawB) ? rawB : 0.0f) * 2.6f, 0.04f, 1.0f);
        const float linShift = std::pow(10.0f, std::clamp(std::isfinite(rawShift) ? rawShift : 0.0f, -9.0f, 9.0f) / 20.0f);
        const float postE = std::clamp(rawE * linShift, 0.04f, 1.0f);
        const float cx = specRect.getX() + barGap + static_cast<float>(b) * (barW + barGap) + barW * 0.5f;
        const float cy = specRect.getBottom() - 4.0f - postE * (specRect.getHeight() - 8.0f);
        if (b == 0) postPath.startNewSubPath(cx, cy);
        else postPath.lineTo(cx, cy);
    }
    const float dashes[2] = { 4.0f, 3.0f };
    juce::Path dashed;
    juce::PathStrokeType(1.3f).createDashedStroke(dashed, postPath, dashes, 2);
    g.setColour(postColour.withAlpha(0.75f));
    g.fillPath(dashed);
}

// Hit-tests an X coordinate inside specRect to the nearest 24-band (1/3-octave) index [0..23],
// or -1 if outside specRect. Used for interactive surgical band pinning/exclusion.
inline int band24IndexForX(const juce::Rectangle<float>& specRect, float x) noexcept
{
    if (specRect.getWidth() < 24.0f || x < specRect.getX() || x > specRect.getRight())
        return -1;
    const float usableW = std::max(1.0f, specRect.getWidth() - 12.0f);
    const float norm = std::clamp((x - (specRect.getX() + 6.0f)) / usableW, 0.0f, 1.0f);
    return std::clamp(static_cast<int>(std::llround(norm * static_cast<float>(kNumBands24 - 1))),
                      0, kNumBands24 - 1);
}

// Draws pinned/excluded band markers over the 24-band surgical unmasking heatmap.
inline void drawSurgicalBandPins(juce::Graphics& g,
                                 const juce::Rectangle<float>& specRect,
                                 const std::array<bool, kNumBands24>& excludedBands,
                                 juce::Colour pinColour)
{
    if (specRect.getWidth() < 24.0f || specRect.getHeight() < 12.0f)
        return;
    const float usableW = std::max(1.0f, specRect.getWidth() - 12.0f);
    for (int b = 0; b < kNumBands24; ++b)
    {
        if (!excludedBands[static_cast<size_t>(b)])
            continue;
        const float hx = specRect.getX() + 6.0f + usableW * (static_cast<float>(b) / 23.0f);
        g.setColour(pinColour.withAlpha(0.75f));
        g.drawVerticalLine(static_cast<int>(std::round(hx)), specRect.getY() + 2.0f, specRect.getBottom() - 2.0f);
        g.fillEllipse(hx - 2.5f, specRect.getY() + 2.5f, 5.0f, 5.0f);
    }
}

// Draws up to 4 active pairwise sidechain dynamic bell notches (center Hz, Q, live GR dB)
// directly over the spectrum display so multi-track ducking rules are visible at a glance.
inline void drawPairwiseSidechainBankOverlay(juce::Graphics& g,
                                            const juce::Rectangle<float>& specRect,
                                            const std::array<float, 4>& centerHz,
                                            const std::array<float, 4>& qValues,
                                            const std::array<float, 4>& grDb,
                                            juce::Colour scColour)
{
    if (specRect.getWidth() < 24.0f || specRect.getHeight() < 12.0f)
        return;

    const float usableW = std::max(1.0f, specRect.getWidth() - 12.0f);
    const float zeroY = specRect.getY() + specRect.getHeight() * 0.18f;
    const float maxDropH = specRect.getHeight() * 0.65f;
    const float logMin = std::log2(40.0f);
    const float logSpan = std::log2(16000.0f / 40.0f);

    juce::StringArray activeTags;
    for (size_t k = 0; k < 4; ++k)
    {
        const float hz = centerHz[k];
        const float q = qValues[k];
        const float gr = grDb[k];
        if (!std::isfinite(hz) || !std::isfinite(q) || !std::isfinite(gr) || hz < 25.0f || gr >= -0.05f)
            continue;

        const float normX = std::clamp((std::log2(std::clamp(hz, 40.0f, 16000.0f)) - logMin) / logSpan, 0.0f, 1.0f);
        const float cx = specRect.getX() + 6.0f + usableW * normX;
        const float halfW = std::clamp(usableW * (0.14f / std::clamp(q, 0.5f, 8.0f)), 7.0f, 44.0f);
        const float depthNorm = std::clamp((-gr) / 8.0f, 0.05f, 1.0f);
        const float dipY = zeroY + depthNorm * maxDropH;

        juce::Path bell;
        bell.startNewSubPath(std::max(specRect.getX() + 2.0f, cx - halfW), zeroY);
        bell.quadraticTo(cx, dipY + depthNorm * 8.0f, std::min(specRect.getRight() - 2.0f, cx + halfW), zeroY);
        g.setColour(scColour.withAlpha(0.18f + 0.25f * depthNorm));
        g.fillPath(bell);
        g.setColour(scColour.withAlpha(0.85f));
        g.strokePath(bell, juce::PathStrokeType(1.3f));

        const juce::String hzTxt = (hz >= 1000.0f)
            ? (juce::String(hz / 1000.0f, 1) + "k")
            : juce::String(static_cast<int>(std::round(hz)));
        activeTags.add("SC" + juce::String(static_cast<int>(k + 1)) + " " + hzTxt + " " + juce::String(gr, 1) + "dB");
    }

    if (!activeTags.isEmpty())
    {
        g.setColour(scColour.brighter(0.2f));
        g.setFont(juce::FontOptions(8.5f, juce::Font::bold));
        g.drawText(activeTags.joinIntoString(" | "), specRect.reduced(4.0f, 2.0f), juce::Justification::bottomLeft, true);
    }
}

} // namespace aiautopan::ui
