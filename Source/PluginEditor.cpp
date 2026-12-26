#include "PluginEditor.h"
#include "ActionMenuSearch.h"
#include "AI/MatchedRenderExport.h"
#include "AI/PassageMatcher.h"
#include "UI/BatchStemInspectorDialog.h"
#include "UI/DiagnosticExporter.h"
#include "UI/EditorTheme.h"
#include "UI/HeatmapGrOverlay.h"
#include "UI/OnboardingOverlay.h"
#include "BinaryData.h"
#include <charconv>
#include <cmath>

using namespace aiautopan::ui::theme;

// ============================================================================
// StudioLookAndFeel
// ============================================================================
StudioLookAndFeel::StudioLookAndFeel()
{
    setColour(juce::ResizableWindow::backgroundColourId, kBgDark);
    setColour(juce::ComboBox::backgroundColourId, juce::Colour(0xFF171D24));
    setColour(juce::ComboBox::outlineColourId, kPanelBorder);
    setColour(juce::ComboBox::textColourId, kTextPrimary);
    setColour(juce::ComboBox::arrowColourId, kAccentCyan);
    setColour(juce::PopupMenu::backgroundColourId, juce::Colour(0xFF151A20));
    setColour(juce::PopupMenu::textColourId, kTextPrimary);
    setColour(juce::PopupMenu::highlightedBackgroundColourId, kAccentViolet.withAlpha(0.32f));
    setColour(juce::Slider::textBoxTextColourId, kTextPrimary);
    setColour(juce::Slider::textBoxBackgroundColourId, juce::Colour(0xFF0B1016));
    setColour(juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
    setColour(juce::ToggleButton::textColourId, kTextPrimary);
    setColour(juce::ToggleButton::tickColourId, kAccentCyan);
    setColour(juce::TextButton::textColourOffId, kTextPrimary);
    setColour(juce::TextButton::textColourOnId, kTextPrimary);
}

void StudioLookAndFeel::drawRotarySlider(juce::Graphics& g,
                                         int x, int y, int width, int height,
                                         float sliderPosProportional,
                                         float rotaryStartAngle,
                                         float rotaryEndAngle,
                                         juce::Slider& slider)
{
    const auto bounds = juce::Rectangle<float>(static_cast<float>(x), static_cast<float>(y),
                                               static_cast<float>(width), static_cast<float>(height)).reduced(4.0f);
    const float radius = std::min(bounds.getWidth(), bounds.getHeight()) * 0.5f;
    if (radius < 6.0f)
        return;

    const auto centre = bounds.getCentre();
    const float angle = rotaryStartAngle + sliderPosProportional * (rotaryEndAngle - rotaryStartAngle);

    juce::Path ticks;
    for (int i = 0; i <= 10; ++i)
    {
        const float tickAngle = rotaryStartAngle + (rotaryEndAngle - rotaryStartAngle) * (i / 10.0f);
        const float outerR = radius - 6.0f;
        const float innerR = (i % 5 == 0) ? outerR - 5.0f : outerR - 3.0f;
        const float cosA = std::cos(tickAngle);
        const float sinA = std::sin(tickAngle);
        ticks.startNewSubPath(centre.x + cosA * innerR, centre.y + sinA * innerR);
        ticks.lineTo(centre.x + cosA * outerR, centre.y + sinA * outerR);
    }
    g.setColour(kPanelBorder.brighter(0.22f).withAlpha(0.62f));
    g.strokePath(ticks, juce::PathStrokeType(1.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    juce::Path bgArc;
    bgArc.addCentredArc(centre.x, centre.y, radius - 2.5f, radius - 2.5f,
                        0.0f, rotaryStartAngle, rotaryEndAngle, true);
    g.setColour(juce::Colour(0xFF2A3440));
    g.strokePath(bgArc, juce::PathStrokeType(3.3f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    juce::Path valArc;
    const bool isBipolar = (slider.getMinimum() < 0.0 && slider.getMaximum() > 0.0);
    const float startArcAngle = isBipolar ? (rotaryStartAngle + 0.5f * (rotaryEndAngle - rotaryStartAngle))
                                          : rotaryStartAngle;
    valArc.addCentredArc(centre.x, centre.y, radius - 2.5f, radius - 2.5f,
                         0.0f, std::min(startArcAngle, angle), std::max(startArcAngle, angle), true);
    const auto arcCol = kAccentCyan.interpolatedWith(kAccentViolet, sliderPosProportional * 0.48f);
    g.setColour(arcCol.withAlpha(0.16f));
    g.strokePath(valArc, juce::PathStrokeType(6.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    g.setColour(arcCol);
    g.strokePath(valArc, juce::PathStrokeType(3.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    const float tipR = radius - 2.5f;
    const float tipX = centre.x + std::sin(angle) * tipR;
    const float tipY = centre.y - std::cos(angle) * tipR;
    g.setColour(juce::Colours::white.withAlpha(0.90f));
    g.fillEllipse(tipX - 2.2f, tipY - 2.2f, 4.4f, 4.4f);

    const float innerR = radius * 0.70f;
    juce::ColourGradient grad(juce::Colour(0xFF2E3743), centre.x, centre.y - innerR,
                              juce::Colour(0xFF10151B), centre.x, centre.y + innerR, false);
    g.setGradientFill(grad);
    g.fillEllipse(centre.x - innerR, centre.y - innerR, innerR * 2.0f, innerR * 2.0f);
    g.setColour(juce::Colours::white.withAlpha(0.10f));
    g.drawEllipse(centre.x - innerR + 1.0f, centre.y - innerR + 1.0f, (innerR - 1.0f) * 2.0f, (innerR - 1.0f) * 2.0f, 1.0f);
    g.setColour(kPanelBorder);
    g.drawEllipse(centre.x - innerR, centre.y - innerR, innerR * 2.0f, innerR * 2.0f, 1.1f);
    if (slider.hasKeyboardFocus(false))
    {
        g.setColour(kTextPrimary);
        g.drawEllipse(bounds, 1.5f);
    }

    juce::Path pointer;
    pointer.addRoundedRectangle(-1.4f, -innerR + 2.5f, 2.8f, innerR * 0.45f, 1.3f);
    g.setColour(kTextPrimary);
    g.fillPath(pointer, juce::AffineTransform::rotation(angle).translated(centre.x, centre.y));
}

void StudioLookAndFeel::drawButtonBackground(juce::Graphics& g,
                                             juce::Button& button,
                                             const juce::Colour&,
                                             bool shouldDrawButtonAsHighlighted,
                                             bool shouldDrawButtonAsDown)
{
    auto bounds = button.getLocalBounds().toFloat().reduced(0.5f);
    const bool isActive = button.getToggleState();
    const auto txt = button.getButtonText();
    const bool isPrimaryCta = txt.containsIgnoreCase("Analyze") || txt.containsIgnoreCase("Apply")
                           || txt.containsIgnoreCase("Stop & Review");
    if (isPrimaryCta && !shouldDrawButtonAsDown)
    {
        juce::ColourGradient ctaGrad(kAccentCyan.withAlpha(shouldDrawButtonAsHighlighted ? 0.38f : 0.26f),
                                     bounds.getX(), bounds.getY(),
                                     kAccentViolet.withAlpha(shouldDrawButtonAsHighlighted ? 0.26f : 0.16f),
                                     bounds.getRight(), bounds.getBottom(), false);
        g.setGradientFill(ctaGrad);
        g.fillRoundedRectangle(bounds, 6.0f);
        g.setColour(kAccentCyan.withAlpha(shouldDrawButtonAsHighlighted ? 0.95f : 0.72f));
        g.drawRoundedRectangle(bounds, 6.0f, 1.3f);
    }
    else
    {
        auto base = isActive ? kAccentCyan.withAlpha(0.30f)
                  : shouldDrawButtonAsDown ? kAccentViolet.darker(0.20f)
                  : shouldDrawButtonAsHighlighted ? kAccentCyan.withAlpha(0.24f)
                  : juce::Colour(0xFF171D24);

        g.setColour(base);
        g.fillRoundedRectangle(bounds, 6.0f);
        g.setColour(isActive ? kAccentCyan : (shouldDrawButtonAsHighlighted ? kAccentCyan.withAlpha(0.9f) : kPanelBorder.brighter(0.25f)));
        g.drawRoundedRectangle(bounds, 6.0f, isActive ? 1.5f : 1.1f);
    }
    if (button.hasKeyboardFocus(false))
    {
        g.setColour(kTextPrimary);
        g.drawRoundedRectangle(bounds.reduced(2.0f), 4.0f, 1.5f);
    }
}

void StudioLookAndFeel::drawToggleButton(juce::Graphics& g,
                                         juce::ToggleButton& button,
                                         bool shouldDrawButtonAsHighlighted,
                                         bool /*shouldDrawButtonAsDown*/)
{
    auto bounds = button.getLocalBounds().toFloat().reduced(0.5f);
    const bool on = button.getToggleState();
    const bool isStem = button.getButtonText().containsIgnoreCase("4-Stem");
    const bool isWarn = button.getButtonText().containsIgnoreCase("Bypass") ||
                        button.getButtonText().containsIgnoreCase("Raw/AI") ||
                        button.getButtonText().containsIgnoreCase("Mono");
    const auto activeCol = isStem ? kAccentViolet : (isWarn ? kWarnAmber : kAccentCyan);

    g.setColour(on ? activeCol.withAlpha(0.26f)
                   : (shouldDrawButtonAsHighlighted ? juce::Colour(0xFF222A33) : juce::Colour(0xFF171D24)));
    g.fillRoundedRectangle(bounds, 6.0f);

    g.setColour(on ? activeCol : (shouldDrawButtonAsHighlighted ? kPanelBorder.brighter(0.35f) : kPanelBorder));
    g.drawRoundedRectangle(bounds, 6.0f, on ? 1.4f : 1.0f);
    if (button.hasKeyboardFocus(false))
    {
        g.setColour(kTextPrimary);
        g.drawRoundedRectangle(bounds.reduced(2.0f), 4.0f, 1.5f);
    }

    // Status LED dot on left
    const float dotR = 3.5f;
    const float dotX = bounds.getX() + 10.0f;
    const float dotY = bounds.getCentreY();
    g.setColour(on ? activeCol : juce::Colour(0xFF475569));
    g.fillEllipse(dotX - dotR, dotY - dotR, dotR * 2.0f, dotR * 2.0f);

    g.setColour(on ? kTextPrimary : kTextMuted);
    g.setFont(juce::FontOptions(11.5f, on ? juce::Font::bold : juce::Font::plain));
    g.drawText(button.getButtonText(),
               bounds.withTrimmedLeft(18.0f).withTrimmedRight(4.0f),
               juce::Justification::centredLeft, true);
}

juce::Font StudioLookAndFeel::getTextButtonFont(juce::TextButton&, int buttonHeight)
{
    return juce::Font(juce::FontOptions(std::clamp(static_cast<float>(buttonHeight) * 0.44f, 11.5f, 13.0f), juce::Font::bold));
}

juce::Font StudioLookAndFeel::getComboBoxFont(juce::ComboBox&)
{
    return juce::Font(juce::FontOptions(12.0f, juce::Font::plain));
}

void StudioLookAndFeel::drawComboBox(juce::Graphics& g, int width, int height, bool isButtonDown,
                                     int buttonX, int /*buttonY*/, int buttonW, int /*buttonH*/,
                                     juce::ComboBox& box)
{
    auto bounds = juce::Rectangle<float>(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height)).reduced(0.5f);
    const bool focused = box.hasKeyboardFocus(false);
    juce::ColourGradient bg(juce::Colour(0xFF1A212B), bounds.getX(), bounds.getY(),
                            juce::Colour(0xFF12171E), bounds.getX(), bounds.getBottom(), false);
    g.setGradientFill(bg);
    g.fillRoundedRectangle(bounds, 6.0f);
    g.setColour(juce::Colours::white.withAlpha(0.08f));
    g.drawLine(bounds.getX() + 6.0f, bounds.getY() + 1.0f, bounds.getRight() - 6.0f, bounds.getY() + 1.0f, 1.0f);
    g.setColour(focused || isButtonDown ? kAccentCyan.withAlpha(0.85f) : kPanelBorder.brighter(0.20f));
    g.drawRoundedRectangle(bounds, 6.0f, focused ? 1.4f : 1.0f);

    const float cx = static_cast<float>(buttonX) + static_cast<float>(buttonW) * 0.5f;
    const float cy = bounds.getCentreY();
    juce::Path chevron;
    chevron.startNewSubPath(cx - 4.0f, cy - 1.8f);
    chevron.lineTo(cx, cy + 2.2f);
    chevron.lineTo(cx + 4.0f, cy - 1.8f);
    g.setColour(kTextMuted);
    g.strokePath(chevron, juce::PathStrokeType(1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
}

void StudioLookAndFeel::drawPopupMenuItem(juce::Graphics& g, const juce::Rectangle<int>& area,
                                          bool isSeparator, bool isActive, bool isHighlighted,
                                          bool isTicked, bool hasSubMenu,
                                          const juce::String& text, const juce::String& shortcutKeyText,
                                          const juce::Drawable* icon, const juce::Colour* textColour)
{
    if (isSeparator)
    {
        auto r = area.reduced(8, 0).toFloat();
        g.setColour(kPanelBorder.withAlpha(0.55f));
        g.drawLine(r.getX(), r.getCentreY(), r.getRight(), r.getCentreY(), 1.0f);
        return;
    }

    auto r = area.reduced(4, 1).toFloat();
    if (isHighlighted && isActive)
    {
        g.setColour(kAccentCyan.withAlpha(0.22f));
        g.fillRoundedRectangle(r, 5.0f);
        g.setColour(kAccentCyan.withAlpha(0.55f));
        g.drawRoundedRectangle(r, 5.0f, 0.9f);
    }
    juce::LookAndFeel_V4::drawPopupMenuItem(g, area, false, isActive, false, isTicked, hasSubMenu,
                                            text, shortcutKeyText, icon, textColour);
}

// ============================================================================
// StereoRadarComponent (3D Soundstage + Arrangement Section Badge)
// ============================================================================
StereoRadarComponent::StereoRadarComponent(AIAutoPanAudioProcessor& proc)
    : processor(proc)
{
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}

void StereoRadarComponent::updateSnapshot(const AIAutoPanAudioProcessor::UIStateSnapshot& snap)
{
    snapshot = snap;
    repaint();
}

float StereoRadarComponent::panFromPoint(juce::Point<float> pt) const noexcept
{
    const auto b = getLocalBounds().toFloat().reduced(16.0f, 12.0f);
    const float cx = b.getCentreX();
    const float cy = b.getBottom() - 18.0f;
    const float dx = pt.x - cx;
    const float dy = std::max(8.0f, cy - pt.y);
    const float angle = std::atan2(dx, dy);
    return std::clamp(angle / juce::MathConstants<float>::halfPi, -1.0f, 1.0f);
}

float StereoRadarComponent::depthFromPoint(juce::Point<float> pt) const noexcept
{
    const auto area = getLocalBounds().toFloat().reduced(16.0f, 12.0f);
    const float cx = area.getCentreX();
    const float cy = area.getBottom() - 22.0f;
    const float maxR = std::max(30.0f, std::min(area.getWidth() * 0.47f, area.getHeight() - 32.0f));
    const float dist = std::hypot(pt.x - cx, pt.y - cy);
    const float normR = std::clamp((dist / maxR - 0.24f) / 0.68f, 0.0f, 1.0f);
    return normR;
}

juce::Point<float> StereoRadarComponent::trackToRadarPoint(float pan, float depth, float centroidNorm) const noexcept
{
    const auto area = getLocalBounds().toFloat().reduced(16.0f, 12.0f);
    const float cx = area.getCentreX();
    const float cy = area.getBottom() - 22.0f;
    const float maxR = std::min(area.getWidth() * 0.47f, area.getHeight() - 32.0f);
    const float angle = std::clamp(pan, -1.0f, 1.0f) * juce::MathConstants<float>::halfPi * 0.92f;
    const float depthMix = 0.65f * std::clamp(depth, 0.0f, 1.0f) + 0.35f * std::clamp(centroidNorm, 0.0f, 1.0f);
    const float r = maxR * (0.24f + 0.68f * depthMix);
    return { cx + std::sin(angle) * r, cy - std::cos(angle) * r };
}

void StereoRadarComponent::mouseDown(const juce::MouseEvent& e)
{
    // v45.0: Full 2D Radar Dragging (Pan X + 3D Depth Y) for ANY linked track OR self!
    draggingTrackId = 0;
    draggingManualPan = false;

    for (const auto& t : snapshot.allTracks)
    {
        if (t.role == aiautopan::InstrumentRole::MasterBus || t.instanceId == snapshot.selfId)
            continue;
        const auto pt = trackToRadarPoint(t.currentPan, t.currentDepth, t.centroidNorm);
        if (e.position.getDistanceFrom(pt) <= 17.0f)
        {
            inspectedTrackId = t.instanceId;
            draggingTrackId = t.instanceId;
            if (onTrackSelected)
                onTrackSelected(inspectedTrackId);
            repaint();
            return;
        }
    }

    draggingTrackId = snapshot.selfId;
    draggingManualPan = true;
    processor.setManualPanAndDepthFromRadar(panFromPoint(e.position), depthFromPoint(e.position));
}

void StereoRadarComponent::mouseDrag(const juce::MouseEvent& e)
{
    const float newPan = panFromPoint(e.position);
    const float newDepth = depthFromPoint(e.position);
    if (draggingManualPan)
    {
        processor.setManualPanAndDepthFromRadar(newPan, newDepth);
    }
    else if (draggingTrackId != 0)
    {
        aiautopan::RemoteTrackCommand cmd;
        cmd.targetInstanceId = draggingTrackId;
        cmd.setPan = 1;
        cmd.pan = newPan;
        cmd.setDepth = 1;
        cmd.depth = newDepth;
        processor.sendRemoteTrackCommand(cmd);
    }
}

void StereoRadarComponent::mouseUp(const juce::MouseEvent&)
{
    draggingTrackId = 0;
    draggingManualPan = false;
}

void StereoRadarComponent::mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    const float step = (wheel.deltaY >= 0.0f ? 0.06f : -0.06f);
    for (const auto& t : snapshot.allTracks)
    {
        if (t.role == aiautopan::InstrumentRole::MasterBus || t.instanceId == snapshot.selfId)
            continue;
        const auto pt = trackToRadarPoint(t.currentPan, t.currentDepth, t.centroidNorm);
        if (e.position.getDistanceFrom(pt) <= 22.0f)
        {
            aiautopan::RemoteTrackCommand cmd;
            cmd.targetInstanceId = t.instanceId;
            cmd.setWidth = 1;
            cmd.width = std::clamp(t.currentWidth + step, 0.0f, 1.0f);
            processor.sendRemoteTrackCommand(cmd);
            return;
        }
    }
    processor.adjustLocalWidthFromRadar(step);
}

void StereoRadarComponent::paint(juce::Graphics& g)
{
    auto bounds = getLocalBounds().toFloat();

    drawGlassCard(g, bounds, 10.0f);
    const bool monWarn = snapshot.monoCheckActive || (snapshot.monitorModeIdx > 0);
    if (monWarn || snapshot.masterBusMode)
    {
        g.setColour(monWarn ? kWarnAmber : kAccentCyan);
        g.drawRoundedRectangle(bounds.reduced(0.5f), 10.0f, 1.8f);
    }

    // Top-left Live Arrangement Section Pill (DROP / BUILDUP / BREAKDOWN)
    auto displayedSection = snapshot.detectedSection;
    const bool manualScene = snapshot.sectionSceneMorphActive && snapshot.sectionSceneSelection >= 1
                             && snapshot.sectionSceneSelection <= 3;
    const bool timelineActive = snapshot.sectionSceneMorphActive && snapshot.sectionTimelineScene >= 1
                                && snapshot.sectionTimelineScene <= 3 && !manualScene;
    const int chosenScene = manualScene ? snapshot.sectionSceneSelection : snapshot.sectionTimelineScene;
    if (manualScene || timelineActive)
        displayedSection = chosenScene == 1 ? aiautopan::MixSection::Drop
                         : chosenScene == 2 ? aiautopan::MixSection::Breakdown
                                            : aiautopan::MixSection::Buildup;
    const auto secCol = sectionColour(displayedSection);
    auto secPill = juce::Rectangle<float>(bounds.getX() + 12.0f, bounds.getY() + 10.0f, 108.0f, 24.0f);
    g.setColour(secCol.withAlpha(0.20f));
    g.fillRoundedRectangle(secPill, 6.0f);
    g.setColour(secCol);
    g.drawRoundedRectangle(secPill, 6.0f, 1.2f);
    g.setFont(juce::FontOptions(11.5f, juce::Font::bold));
    const juce::String sectionLabel = manualScene || timelineActive
        ? juce::String(manualScene ? "SCENE: " : "MAP: ")
            + (chosenScene == 1 ? "DROP" : chosenScene == 2 ? "BREAK" : "BUILD")
        : aiautopan::getMixSectionName(snapshot.detectedSection);
    g.drawText(sectionLabel, secPill, juce::Justification::centred);

    // Top-right Master Conductor / Reference Track pill
    if (snapshot.masterBusMode || snapshot.masterLinked || snapshot.refLoaded || snapshot.receivedMasterDirective || snapshot.isMasterListening || snapshot.stemRescueActive)
    {
        auto topRight = juce::Rectangle<float>(bounds.getRight() - 255.0f, bounds.getY() + 10.0f, 243.0f, 24.0f);
        const int totSec = static_cast<int>(std::floor(snapshot.masterListenSeconds));
        const juce::String timeStr = juce::String(totSec / 60) + ":" + juce::String(totSec % 60).paddedLeft('0', 2);
        const juce::String statusText = snapshot.isMasterListening
                                      ? ("LISTENING " + timeStr + " (" + juce::String(snapshot.masterListenBars) + "B) — STOP TO REVIEW")
                                      : snapshot.stemRescueActive ? "10-STEM AI RESCUE ACTIVE"
                                      : snapshot.masterBusMode ? "MASTER CONDUCTOR"
                                      : snapshot.receivedMasterDirective ? "MASTER AI MIXED"
                                      : snapshot.refLoaded ? ("REF: " + snapshot.refName.substring(0, 16))
                                      : "LINKED TO MASTER";
        const auto pillCol = snapshot.isMasterListening ? kWarnAmber
                           : snapshot.stemRescueActive ? kAccentViolet
                           : snapshot.receivedMasterDirective ? kAccentGreen
                           : kAccentCyan;
        g.setColour(pillCol.withAlpha(0.20f));
        g.fillRoundedRectangle(topRight, 6.0f);
        g.setColour(pillCol.withAlpha(0.90f));
        g.drawRoundedRectangle(topRight, 6.0f, 1.2f);
        g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
        g.drawText(statusText, topRight, juce::Justification::centred, true);
    }

    // v43.0: 30-Second Scrolling Loudness (LUFS) & Gain-Reduction History + LUFS-I / 4x True-Peak dBTP HUD Card
    if (bounds.getWidth() >= 480.0f && bounds.getHeight() >= 210.0f)
    {
        auto histCard = juce::Rectangle<float>(bounds.getRight() - 190.0f, bounds.getY() + 40.0f, 178.0f, 60.0f);
        g.setColour(juce::Colour(0xFF0A0F1A).withAlpha(0.86f));
        g.fillRoundedRectangle(histCard, 6.0f);
        g.setColour(kPanelBorder.withAlpha(0.85f));
        g.drawRoundedRectangle(histCard, 6.0f, 1.0f);

        auto hIn = histCard.reduced(6.0f, 4.0f);
        auto hTop = hIn.removeFromTop(14.0f);
        g.setFont(juce::FontOptions(9.0f, juce::Font::bold));
        const juce::String lufsIStr = (snapshot.integratedLufs > -65.0f)
            ? (juce::String(snapshot.integratedLufs, 1) + "I")
            : "--I";
        const juce::String lraStr = (snapshot.loudnessRangeLu > 0.05f)
            ? (" • " + juce::String(snapshot.loudnessRangeLu, 1) + "LU")
            : "";
        const bool hotTp = (snapshot.maxTruePeakDbTp > -1.0f);
        const juce::String tpStr = (snapshot.maxTruePeakDbTp > -80.0f)
            ? (juce::String(snapshot.maxTruePeakDbTp, 1) + "TP")
            : "--TP";
        g.setColour(kAccentCyan);
        g.drawText(lufsIStr + lraStr, hTop.removeFromLeft(108.0f), juce::Justification::centredLeft);
        g.setColour(hotTp ? kWarnAmber : kAccentGreen);
        g.drawText(tpStr, hTop, juce::Justification::centredRight);

        hIn.removeFromTop(2.0f);
        juce::Path lufsPath;
        juce::Path grPath;
        constexpr int nPts = AIAutoPanAudioProcessor::UIStateSnapshot::kHistoryPoints;
        for (int idx = 0; idx < nPts; ++idx)
        {
            const float x = hIn.getX() + (static_cast<float>(idx) / static_cast<float>(nPts - 1)) * hIn.getWidth();
            const float lNorm = std::clamp((snapshot.lufsHistory[static_cast<size_t>(idx)] + 48.0f) / 48.0f, 0.0f, 1.0f);
            const float ly = hIn.getBottom() - lNorm * hIn.getHeight();
            const float gNorm = std::clamp(-snapshot.grHistory[static_cast<size_t>(idx)] / 12.0f, 0.0f, 1.0f);
            const float gy = hIn.getY() + gNorm * (hIn.getHeight() * 0.75f);
            if (idx == 0)
            {
                lufsPath.startNewSubPath(x, ly);
                grPath.startNewSubPath(x, gy);
            }
            else
            {
                lufsPath.lineTo(x, ly);
                grPath.lineTo(x, gy);
            }
        }
        g.setColour(kAccentViolet.withAlpha(0.75f));
        g.strokePath(grPath, juce::PathStrokeType(1.2f));
        g.setColour(kAccentCyan.withAlpha(0.90f));
        g.strokePath(lufsPath, juce::PathStrokeType(1.5f));
    }

    auto area = bounds.reduced(16.0f, 12.0f);
    const float cx = area.getCentreX();
    const float cy = area.getBottom() - 22.0f;
    const float maxR = std::min(area.getWidth() * 0.47f, area.getHeight() - 32.0f);

    if (maxR < 30.0f)
        return;

    const float subR = maxR * 0.28f;
    juce::ColourGradient domeVignette(kAccentCyan.withAlpha(0.06f), cx, cy - maxR * 0.25f,
                                      juce::Colours::transparentBlack, cx, cy - maxR, true);
    juce::Path domePie;
    domePie.addPieSegment(cx - maxR, cy - maxR, maxR * 2.0f, maxR * 2.0f,
                          -juce::MathConstants<float>::halfPi,
                           juce::MathConstants<float>::halfPi, 0.0f);
    g.setGradientFill(domeVignette);
    g.fillPath(domePie);

    juce::Path subArc;
    subArc.addPieSegment(cx - subR, cy - subR, subR * 2.0f, subR * 2.0f,
                         -juce::MathConstants<float>::halfPi,
                          juce::MathConstants<float>::halfPi, 0.0f);
    g.setColour(kAccentRose.withAlpha(0.06f));
    g.fillPath(subArc);

    for (int ring = 1; ring <= 4; ++ring)
    {
        const float r = maxR * (static_cast<float>(ring) / 4.0f);
        juce::Path arc;
        arc.addCentredArc(cx, cy, r, r, 0.0f,
                          -juce::MathConstants<float>::halfPi,
                           juce::MathConstants<float>::halfPi, true);
        g.setColour(kPanelBorder.withAlpha(ring == 4 ? 0.90f : 0.45f));
        g.strokePath(arc, juce::PathStrokeType(ring == 4 ? 1.4f : 1.0f));
    }

    g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
    g.setColour(kTextMuted.withAlpha(0.75f));
    g.drawText("FRONT", static_cast<int>(cx - 28.0f), static_cast<int>(cy - maxR * 0.24f), 56, 14, juce::Justification::centred);
    g.drawText("DEEP", static_cast<int>(cx - 28.0f), static_cast<int>(cy - maxR * 0.88f), 56, 14, juce::Justification::centred);

    const std::array<float, 5> angles = { -1.0f, -0.5f, 0.0f, 0.5f, 1.0f };
    const std::array<const char*, 5> labels = { "L100", "L50", "C", "R50", "R100" };
    g.setFont(juce::FontOptions(12.0f, juce::Font::bold));

    for (size_t i = 0; i < angles.size(); ++i)
    {
        const float a = angles[i] * juce::MathConstants<float>::halfPi;
        const float ex = cx + std::sin(a) * maxR;
        const float ey = cy - std::cos(a) * maxR;

        g.setColour(kPanelBorder.withAlpha(i == 2 ? 0.85f : 0.45f));
        g.drawLine(cx, cy, ex, ey, i == 2 ? 1.4f : 1.0f);

        const float lx = cx + std::sin(a) * (maxR + 16.0f);
        const float ly = cy - std::cos(a) * (maxR + 12.0f);
        g.setColour(kTextMuted);
        g.drawText(labels[i],
                   static_cast<int>(lx - 22.0f), static_cast<int>(ly - 8.0f), 44, 16,
                   juce::Justification::centred);
    }

    g.setColour(kPanelBorder);
    g.drawLine(cx - maxR, cy, cx + maxR, cy, 1.2f);

    // v7.0: Live Lissajous Stereo Vectorscope (Goniometer) inside Radar Dome
    if (showVectorscope)
    {
        juce::Path scopePath;
        bool started = false;
        const float scopeScale = maxR * 0.72f;
        for (int i = 0; i < aiautopan::SpectralAnalyzer::kScopePoints; ++i)
        {
            const float l = std::clamp(scopeSnapshot.left[static_cast<size_t>(i)], -1.0f, 1.0f);
            const float r = std::clamp(scopeSnapshot.right[static_cast<size_t>(i)], -1.0f, 1.0f);
            // 45-degree rotated Goniometer: X = Side (R - L), Y = Mid (L + R) upward
            const float sx = (r - l) * 0.7071f;
            const float sy = std::abs(l + r) * 0.7071f;
            const float px = cx + sx * scopeScale;
            const float py = cy - sy * scopeScale;
            if (!started)
            {
                scopePath.startNewSubPath(px, py);
                started = true;
            }
            else
            {
                scopePath.lineTo(px, py);
            }
        }
        g.setColour(kAccentCyan.withAlpha(0.11f));
        g.strokePath(scopePath, juce::PathStrokeType(3.4f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour(kAccentCyan.withAlpha(0.42f));
        g.strokePath(scopePath, juce::PathStrokeType(1.4f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    auto trackToPoint = [&](float pan, float depth, float centroidNorm) -> juce::Point<float> {
        const float angle = std::clamp(pan, -1.0f, 1.0f) * juce::MathConstants<float>::halfPi * 0.92f;
        const float depthMix = 0.65f * std::clamp(depth, 0.0f, 1.0f) + 0.35f * std::clamp(centroidNorm, 0.0f, 1.0f);
        const float r = maxR * (0.24f + 0.68f * depthMix);
        return { cx + std::sin(angle) * r, cy - std::cos(angle) * r };
    };

    const auto& tracks = snapshot.allTracks;
    int drawnClashLines = 0;
    for (size_t i = 0; i < tracks.size() && drawnClashLines < 28; ++i)
    {
        if (!tracks[i].isActive || tracks[i].rmsDb < -55.0f || tracks[i].role == aiautopan::InstrumentRole::MasterBus)
            continue;
        for (size_t j = i + 1; j < tracks.size() && drawnClashLines < 28; ++j)
        {
            if (!tracks[j].isActive || tracks[j].rmsDb < -55.0f || tracks[j].role == aiautopan::InstrumentRole::MasterBus)
                continue;
            const float overlap = aiautopan::MultiTrackPanSolver::computeSpectralOverlap(
                tracks[i].bandEnergies, tracks[j].bandEnergies);
            if (overlap > 0.65f)
            {
                ++drawnClashLines;
                const auto p1 = trackToPoint(tracks[i].currentPan, tracks[i].currentDepth, tracks[i].centroidNorm);
                const auto p2 = trackToPoint(tracks[j].currentPan, tracks[j].currentDepth, tracks[j].centroidNorm);
                g.setColour(kAccentViolet.withAlpha(0.22f * overlap));
                const float dash[] = { 4.0f, 4.0f };
                g.drawDashedLine(juce::Line<float>(p1, p2), dash, 2, 1.0f);
            }
        }
    }

    std::vector<juce::Rectangle<float>> placedLabels;
    for (const auto& t : tracks)
    {
        if (t.role == aiautopan::InstrumentRole::MasterBus)
            continue;

        const bool isSelf = (t.instanceId == snapshot.selfId);
        const auto& profile = aiautopan::getRoleProfile(t.role);
        const juce::Colour col(profile.argbColor);
        const auto pt = trackToPoint(t.currentPan, t.currentDepth, t.centroidNorm);

        const float energyScale = std::clamp(t.rmsLinear * 4.5f, 0.0f, 1.0f);
        const float baseR = isSelf ? 10.5f : 7.5f;
        const float haloR = baseR + 5.0f + energyScale * 14.0f;

        const float wingW = std::clamp(t.currentWidth, 0.2f, 1.8f) * baseR * 1.4f;
        g.setColour(col.withAlpha(0.26f));
        g.drawEllipse(pt.x - wingW, pt.y - baseR * 0.75f, wingW * 2.0f, baseR * 1.5f, 1.2f);

        g.setColour((t.phaseGuardActive ? kWarnAmber : col).withAlpha(isSelf ? 0.28f : 0.14f));
        g.fillEllipse(pt.x - haloR, pt.y - haloR, haloR * 2.0f, haloR * 2.0f);

        g.setColour(col);
        g.fillEllipse(pt.x - baseR, pt.y - baseR, baseR * 2.0f, baseR * 2.0f);

        if (isSelf)
        {
            g.setColour(juce::Colours::white);
            g.drawEllipse(pt.x - baseR - 2.0f, pt.y - baseR - 2.0f,
                          (baseR + 2.0f) * 2.0f, (baseR + 2.0f) * 2.0f, 1.7f);
        }
        else if (t.instanceId == inspectedTrackId && inspectedTrackId != 0)
        {
            g.setColour(kWarnAmber);
            g.drawEllipse(pt.x - baseR - 3.0f, pt.y - baseR - 3.0f,
                          (baseR + 3.0f) * 2.0f, (baseR + 3.0f) * 2.0f, 2.0f);
        }

        const juce::String label = juce::String(t.trackName).substring(0, 16) + " (" + formatPanText(t.currentPan) + ")";
        auto lblRect = juce::Rectangle<float>(pt.x - 69.0f, pt.y + baseR + 3.0f, 138.0f, 17.0f);
        for (int attempt = 0; attempt < 4; ++attempt)
        {
            const bool overlaps = std::any_of(placedLabels.begin(), placedLabels.end(),
                [&lblRect](const auto& prev) { return prev.intersects(lblRect); });
            if (!overlaps)
                break;
            if (attempt == 0)
                lblRect.setY(pt.y - baseR - 20.0f);
            else
                lblRect.translate(0.0f, (attempt % 2 == 1) ? -19.0f : 38.0f);
        }
        placedLabels.push_back(lblRect);
        g.setColour(kBgDark.withAlpha(0.84f));
        g.fillRoundedRectangle(lblRect, 4.0f);
        g.setColour(col.withAlpha(0.35f));
        g.drawRoundedRectangle(lblRect, 4.0f, 0.8f);
        g.setFont(juce::FontOptions(isSelf ? 12.0f : 11.0f, isSelf ? juce::Font::bold : juce::Font::plain));
        g.setColour(isSelf ? kTextPrimary : kTextMuted);
        g.drawText(label, lblRect, juce::Justification::centred, true);
    }

    if (snapshot.allTracks.size() <= 1 && snapshot.features.rmsDb < -55.0f && !snapshot.batchRenderActive)
    {
        aiautopan::ui::drawStageOnboardingHint(
            g, area,
            processor.wrapperType == juce::AudioProcessor::wrapperType_Standalone,
            snapshot.masterBusMode,
            kAccentCyan, kTextPrimary, kTextMuted);
    }
    else if (snapshot.allTracks.size() > 1 && area.getWidth() > 260.0f)
    {
        const bool dense = snapshot.arrangementDensity01 >= 0.60f;
        const bool sparse = snapshot.arrangementActiveMidCount <= 2;
        const juce::String densLabel = dense ? "DENSE" : (sparse ? "SPARSE" : "BALANCED");
        const juce::Colour densCol = dense ? kWarnAmber : (sparse ? kAccentGreen : kAccentCyan);
        juce::String densText = "DENSITY: " + densLabel + " (" + juce::String(snapshot.arrangementActiveMidCount) + " mid)";
        if (snapshot.arrangementHpfLiftHz > 1.0f)
            densText += " | HPF +" + juce::String(static_cast<int>(std::round(snapshot.arrangementHpfLiftHz))) + "Hz";
        else if (std::abs(snapshot.arrangementWidthScale - 1.0f) > 0.02f)
            densText += " | W x" + juce::String(snapshot.arrangementWidthScale, 2);
        auto pill = juce::Rectangle<float>(area.getRight() - 214.0f, area.getY() + 8.0f, 204.0f, 20.0f);
        g.setColour(kBgDark.withAlpha(0.84f));
        g.fillRoundedRectangle(pill, 4.0f);
        g.setColour(densCol.withAlpha(0.55f));
        g.drawRoundedRectangle(pill, 4.0f, 1.0f);
        g.setColour(densCol);
        g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
        g.drawText(densText, pill.reduced(6.0f, 0.0f), juce::Justification::centred, true);
    }

    const juce::uint32 nowMs = juce::Time::getMillisecondCounter();
    if (lastPeerMismatchCheckMs == 0 || (nowMs - lastPeerMismatchCheckMs) > 5000u)
    {
        lastPeerMismatchCheckMs = nowMs;
        cachedPeerMismatchWarning = processor.getPeerVersionMismatchWarning();
    }

    g.setFont(juce::FontOptions(12.0f, juce::Font::bold));
    const bool hasWarn = cachedPeerMismatchWarning.isNotEmpty()
        || snapshot.codecAuditionMode != 0 || snapshot.listenRefActive
        || snapshot.deltaListenActive || snapshot.monoCheckActive || snapshot.aiBypassActive;
    g.setColour(hasWarn ? kWarnAmber : kTextPrimary);
    const juce::String statusBanner = cachedPeerMismatchWarning.isNotEmpty()
        ? ("   [" + cachedPeerMismatchWarning + "]")
        : snapshot.codecAuditionMode != 0
        ? (snapshot.codecAuditionMode == 1 ? "   [CODEC ORIGINAL - LIVE OUTPUT REPLACED]"
                                           : (snapshot.codecAuditionMode == 3 ? "   [CODEC DELTA (ORIG - ENC) - LIVE OUTPUT REPLACED]"
                                                                              : "   [VORBIS PREVIEW - LIVE OUTPUT REPLACED]"))
        : snapshot.listenRefActive
        ? juce::String::fromUTF8("   [AUDITIONING REFERENCE A/B \xE2\x80\x94 LOUDNESS MATCHED]")
        : snapshot.deltaListenActive
            ? juce::String::fromUTF8("   [DELTA LISTEN \xE2\x80\x94 HEARING AI DIFFERENCE]")
            : snapshot.aiBypassActive
                ? juce::String::fromUTF8("   [RAW BEFORE \xE2\x80\x94 LOUDNESS MATCHED]")
                : (snapshot.monoCheckActive
                    ? juce::String("   [MONO CHECK]")
                    : ("   |   GRADE " + juce::String(snapshot.scorecard.grade) + (snapshot.mixHeadroomEnabled ? " \xE2\x80\xA2 -6dB SAFE" : "")));
    const juce::String readout = "PAN: " + formatPanText(snapshot.currentPan)
        + "  |  DEPTH: " + juce::String(static_cast<int>(std::round(snapshot.currentDepth * 100.0f))) + "%"
        + "  |  WIDTH: " + juce::String(static_cast<int>(std::round(snapshot.currentWidth * 100.0f))) + "%"
        + "  |  " + juce::String(snapshot.hostBpm, 1) + " BPM"
        + statusBanner;
    g.drawText(readout, area.removeFromBottom(20.0f), juce::Justification::centred, true);
}

// ============================================================================
// AIAutoPanAudioProcessorEditor (v3.0 Complete AI Mixing & Mastering Suite)
// ============================================================================
AIAutoPanAudioProcessorEditor::AIAutoPanAudioProcessorEditor(AIAutoPanAudioProcessor& p)
    : AudioProcessorEditor(&p),
      audioProcessor(p),
      radar(p),
      presetBrowserOverlay(*this),
      batchProgressOverlay(*this),
      mixReviewOverlay(*this),
      licenseOverlay(*this),
      remoteMixerOverlay(*this),
      masterSummaryPage(*this),
      demoExpiredOverlay(*this)
{
    blindAutoMixAb = audioProcessor.isBlindAutoMixAbMode();
    if (blindAutoMixAb)
        blindAutoMixPreIsA = juce::Random::getSystemRandom().nextBool();
    const auto previousMuted = kTextMuted;
    loadAppearanceSettings();
    studioLnf.setColour(juce::ComboBox::outlineColourId, kPanelBorder);
    studioLnf.setColour(juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
    setLookAndFeel(&studioLnf);
    brandIcon = juce::ImageCache::getFromMemory(BinaryData::SmartassVST_Icon_png, BinaryData::SmartassVST_Icon_pngSize);
    setSize(1320, 840);
    setResizable(true, true);
    setResizeLimits(1054, 686, 1860, 1212);
    setWantsKeyboardFocus(true);
    coachGeorgian = loadSavedCoachGeorgian();
    applyUiScaleFactor(loadSavedUiScaleFactor(), false);

    trackNameEditor.setEditable(true, true, false);
    trackNameEditor.setFont(juce::FontOptions(13.0f, juce::Font::bold));
    trackNameEditor.setColour(juce::Label::textColourId, kTextPrimary);
    trackNameEditor.setColour(juce::Label::backgroundColourId, juce::Colour(0xFF161F31));
    trackNameEditor.setColour(juce::Label::outlineColourId, kPanelBorder);
    trackNameEditor.setJustificationType(juce::Justification::centredLeft);
    trackNameEditor.onTextChange = [this]() {
        audioProcessor.setCustomTrackName(trackNameEditor.getText());
    };
    addAndMakeVisible(trackNameEditor);

    genreBox.addItemList({
        "Techno / House",
        "Melodic EDM / Trance",
        "DnB / Dubstep / Trap",
        "Synthwave / Ambient",
        "Pop / R&B / Vocal",
        "Hip-Hop / 808 / Drill",
        "Rock / Indie / Live",
        "Cinematic / Orchestral"
    }, 1);
    genreBox.onChange = [this]() {
        if (genreBox.getSelectedItemIndex() >= 0)
            audioProcessor.applyGenrePresetDefaults(genreBox.getSelectedItemIndex());
    };
    addAndMakeVisible(genreBox);
    genreAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "genre", genreBox);

    modeBox.addItemList({ "AI Auto", "AI Lock", "Manual" }, 1);
    addAndMakeVisible(modeBox);
    modeAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "mode", modeBox);

    trackPriorityBox.addItemList({ "Pri: Auto", "Pri: Hero (Top)", "Pri: Normal", "Pri: Support" }, 1);
    addAndMakeVisible(trackPriorityBox);
    trackPriorityAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "trackPriority", trackPriorityBox);

    roleOverrideBox.addItemList({
        "Role: Auto (AI)",
        "Role: Sub / 808",
        "Role: Kick",
        "Role: Bass / Reese",
        "Role: Vocal / Lead",
        "Role: Snare / Clap",
        "Role: Pluck / Arp",
        "Role: Supersaw / Chords",
        "Role: Hi-Hat / Perc",
        "Role: Pad / FX / Riser",
        "Role: Piano / Keys",
        "Role: Guitar (Elec/Acou)",
        "Role: Strings / Brass",
        "Role: Drum Loop (Full)",
        "Role: Drum Bus",
        "Role: Bass Bus",
        "Role: Synth Bus",
        "Role: Vocal Bus",
        "Role: FX Bus",
        "Role: Master Bus (Conductor)",
        "Role: Acoustic Guitar",
        "Role: Bass Guitar / Live",
        "Role: Backing Vocals",
        "Role: Lead Synth / Solo",
        "Role: Percussion / Toms",
        "Role: Brass / Horns",
        "Role: Choir / Vocal Pad",
        "Role: Organ / Rhodes EP",
        "Role: Electric Guitar",
        "Role: Solo Strings",
        "Role: Toms / 808 Tom",
        "Role: Acid / 303 Bass",
        "Role: Cymbals / Crash",
        "Role: Flute / Woodwinds",
        "Role: Harp / Plucked",
        "Role: Foley / Ambience",
        "Role: Modular Sequence",
        "Role: Background Noise"
    }, 1);
    addAndMakeVisible(roleOverrideBox);
    roleOverrideBox.setTooltip("Auto uses the detected role and shows its confidence in the role badge. Override the role when the classification is wrong; low-confidence tracks are excluded from AutoMix until reviewed.");
    roleAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "roleOverride", roleOverrideBox);
    roleOverrideBox.onChange = [this]() {
        if (roleOverrideBox.consumeUserChange())
            audioProcessor.recordUserRoleCorrection(roleOverrideBox.getSelectedItemIndex());
    };

    monitorBox.addItemList({ "Studio", "Club PA", "Phone", "Car", "Earbuds" }, 1);
    addAndMakeVisible(monitorBox);
    monitorAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "monitorMode", monitorBox);

    studioFlavorBox.addItemList({ "Studio: Auto AI", "SSL 4000G", "Neve 1073", "Studer Tape", "Clean Modern" }, 1);
    addAndMakeVisible(studioFlavorBox);
    studioFlavorAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "studioFlavor", studioFlavorBox);

    studioVibeBox.addItemList({ "Vibe: Balanced", "Vibe: Festival", "Vibe: Radio Vox", "Vibe: Warm Analog", "Vibe: Wide Dreamy" }, 1);
    addChildComponent(studioVibeBox);
    studioVibeAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "studioVibe", studioVibeBox);

    mixIntentBox.addItemList({ "Goal: Balanced", "More Energy", "Warmer", "Cleaner", "Wider", "Radio-Ready" }, 1);
    mixIntentBox.setTooltip("Choose the overall AutoMix goal. Re-solve to generate a proposal with this intent.");
    addAndMakeVisible(mixIntentBox);
    mixIntentAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "mixIntent", mixIntentBox);

    proposalProfileBox.addItemList({ "Next: Conservative", "Next: Balanced", "Next: Creative" }, 1);
    proposalProfileBox.setTitle("Next AutoMix proposal profile");
    proposalProfileBox.setTooltip("Strength of the next whole-song proposal. Changing it does not alter a pending proposal.");
    addAndMakeVisible(proposalProfileBox);
    proposalProfileAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "autoMixProposalProfile", proposalProfileBox);
    verifyRenderButton.setTooltip("Analyze a completed audio render; this does not play or modify the file.");
    verifyRenderButton.onClick = [this]() { openRenderedAudioVerificationChooser(); };
    addAndMakeVisible(verifyRenderButton);

    savePresetButton.setButtonText("Menu");
    savePresetButton.onClick = [this]() { showPresetsAndMasterMenu(); };
    addAndMakeVisible(savePresetButton);

    loadPresetButton.setVisible(false);

    masterSummaryButton.setButtonText("AI Summary");
    masterSummaryButton.onClick = [this]() {
        setMasterSummaryPageVisible(!masterSummaryPage.isVisible());
    };
    addChildComponent(masterSummaryButton);

    loadRefButton.onClick = [this]() {
        if (cachedSnapshot.localRefAudioReady)
            audioProcessor.setListenReferenceMode(!audioProcessor.isListenReferenceMode());
        else
            openReferenceFileChooser();
    };
    addAndMakeVisible(loadRefButton);

    learn4BarsButton.onClick = [this]() { audioProcessor.toggleLearn4Bars(); };
    addAndMakeVisible(learn4BarsButton);

    masterMixAllButton.onClick = [this]() { startOrReviewMasterMix(); };
    masterMixAllButton.setTooltip("Start analysis, stop analysis to prepare a proposal, or review the pending proposal.");
    addAndMakeVisible(masterMixAllButton);

    scopeToggle.setToggleState(true, juce::dontSendNotification);
    addAndMakeVisible(scopeToggle);

    radar.onTrackSelected = [this](uint64_t id) {
        inspectedTrackId = id;
        repaint();
    };

    abButton.onClick = [this]() { audioProcessor.cycleMixSlot(); };
    abButton.setTooltip("Cycle saved mix slots. This is separate from Pre/Post AutoMix audition.");
    addAndMakeVisible(abButton);

    viewModeButton.onClick = [this]() {
        easyViewMode = !easyViewMode;
        viewModeButton.setButtonText(easyViewMode ? "Pro View" : "Easy View");
        if (masterSummaryPage.isVisible())
            setMasterSummaryPageVisible(false);
        else
        {
            resized();
            repaint();
        }
    };
    addAndMakeVisible(viewModeButton);

    auto setupTabBtn = [this](juce::TextButton& btn, int idx) {
        btn.setClickingTogglesState(false);
        btn.onClick = [this, idx]() { setActiveProTab(idx); };
        addAndMakeVisible(btn);
    };
    setupTabBtn(tabSpatialBtn, 0);
    setupTabBtn(tabToneBtn, 1);
    setupTabBtn(tabDynamicsBtn, 2);
    setupTabBtn(tabSpaceStemsBtn, 3);
    setupTabBtn(tabSummaryBtn, 4);
    tabSpatialBtn.setButtonText("01  Stage");
    tabToneBtn.setButtonText("02  Tone");
    tabDynamicsBtn.setButtonText("03  Dynamics");
    tabSpaceStemsBtn.setButtonText("04  Space");
    tabSummaryBtn.setButtonText("05  Master");
    tabSpatialBtn.setToggleState(true, juce::dontSendNotification);

    standaloneLoadBtn.onClick = [this]() { openStandaloneSongChooser(); };
    addChildComponent(standaloneLoadBtn);
    standalonePlayBtn.onClick = [this]() { audioProcessor.setStandalonePlaying(!cachedSnapshot.standalonePlaying); };
    addChildComponent(standalonePlayBtn);
    standaloneLoopBtn.setToggleState(true, juce::dontSendNotification);
    standaloneLoopBtn.onClick = [this]() { audioProcessor.setStandaloneLooping(standaloneLoopBtn.getToggleState()); };
    addChildComponent(standaloneLoopBtn);
    standaloneSeekSlider.setSliderStyle(juce::Slider::LinearHorizontal);
    standaloneSeekSlider.setRange(0.0, 1.0, 0.001);
    standaloneSeekSlider.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
    standaloneSeekSlider.onValueChange = [this]() {
        audioProcessor.seekStandaloneNormalized(standaloneSeekSlider.getValue());
    };
    standaloneSeekSlider.setTitle("Standalone playback position");
    standaloneSeekSlider.setDescription("Seek through the loaded audio.");
    standaloneSeekSlider.setWantsKeyboardFocus(true);
    addChildComponent(standaloneSeekSlider);
    standaloneRecBtn.onClick = [this]() { toggleStandaloneRecordWav(); };
    addChildComponent(standaloneRecBtn);

    deltaButton.onClick = [this]() {
        audioProcessor.setDeltaListenMode(deltaButton.getToggleState());
    };
    addAndMakeVisible(deltaButton);

    verifyRenderQuickBtn.onClick = [this]() { openRenderedAudioVerificationChooser(); };
    verifyRenderQuickBtn.setTooltip("Analyze a completed WAV/FLAC/MP3 bounce for LUFS, true peak, and mono compatibility.");
    addAndMakeVisible(verifyRenderQuickBtn);

    compareRenderQuickBtn.onClick = [this]() { openRenderedAudioComparisonChooser(false); };
    compareRenderQuickBtn.setTooltip("Compare Before vs After renders with loudness-matched deltas and exportable matched WAVs.");
    addAndMakeVisible(compareRenderQuickBtn);

    revertProposalQuickBtn.onClick = [this]() { confirmProposalHistory(false); };
    revertProposalQuickBtn.setTooltip("Undo the last applied whole-song track proposal across linked instances.");
    revertProposalQuickBtn.setColour(juce::TextButton::textColourOffId, kWarnAmber);
    addChildComponent(revertProposalQuickBtn);

    aiPromptQuickBtn.onClick = [this]() {
        juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
        auto* aw = new juce::AlertWindow("AI Mix Prompt",
            "Describe the mix adjustment (e.g. \"make the vocal cut through the drop\", \"tighten the 808 mud\", \"wider synths, warmer master\"):",
            juce::MessageBoxIconType::NoIcon);
        const auto history = audioProcessor.getRecentNaturalLanguagePrompts();
        if (!history.empty())
        {
            juce::StringArray items;
            items.add("Recent prompts...");
            for (const auto& h : history)
                items.add(h);
            aw->addComboBox("history", items, "Quick history:");
            if (auto* cb = aw->getComboBoxComponent("history"))
            {
                cb->onChange = [aw, cb]() {
                    const int idx = cb->getSelectedItemIndex();
                    if (idx > 0)
                        if (auto* ed = aw->getTextEditor("prompt"))
                            ed->setText(cb->getText(), false);
                };
            }
        }
        aw->addTextEditor("prompt", "", "Mix instruction:");
        aw->addButton("Apply", 1, juce::KeyPress(juce::KeyPress::returnKey));
        if (audioProcessor.canUndoLastNaturalLanguagePrompt())
            aw->addButton("Undo Last", 2);
        aw->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));
        aw->enterModalState(true, juce::ModalCallbackFunction::create([safeThis, aw](int res) {
            std::unique_ptr<juce::AlertWindow> cleanup(aw);
            if (safeThis == nullptr || res == 0)
                return;
            if (res == 2)
            {
                const bool undone = safeThis->audioProcessor.undoLastNaturalLanguagePrompt();
                juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::InfoIcon,
                    "AI Mix Prompt", undone ? "Reverted the last AI Mix Prompt adjustments."
                                              : "Nothing to undo.");
                return;
            }
            const auto text = aw->getTextEditorContents("prompt").trim();
            const auto parsed = safeThis->audioProcessor.applyNaturalLanguageMixPrompt(text);
            juce::String msg;
            if (!parsed.matchedAny)
                msg = "No matching mix directives found for: \"" + text + "\".";
            else
                for (const auto& r : parsed.reasons)
                    msg << "- " << juce::String::fromUTF8(r.c_str()) << "\n";
            juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::InfoIcon,
                "AI Mix Prompt", msg.isEmpty() ? juce::String("Applied mix prompt adjustments.") : msg);
        }), true);
    };
    aiPromptQuickBtn.setTooltip("Steer mix intent, unmasking, width, and warmth with a plain-English instruction.");
    addAndMakeVisible(aiPromptQuickBtn);

    refineMasterQuickBtn.onClick = [this]() {
        const auto plan = audioProcessor.getLiveMasterRefinePlan();
        if (!plan.needed)
        {
            juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::InfoIcon,
                "Refine Master Mix", "Master output is within target loudness, true-peak, and tonal balance bounds.");
            return;
        }
        juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
        juce::String msg = "Recommended closed-loop refinements:\n";
        for (const auto& r : plan.reasons)
            msg << "- " << juce::String::fromUTF8(r.c_str()) << "\n";
        juce::AlertWindow::showOkCancelBox(juce::MessageBoxIconType::QuestionIcon,
            "Refine Master Mix", msg + "\nApply these refinements to the active master?",
            "Apply Refinement", "Cancel", nullptr,
            juce::ModalCallbackFunction::create([safeThis, plan](int res) {
                if (res == 1 && safeThis != nullptr)
                    safeThis->audioProcessor.applyLiveMasterRefinePlan(plan);
            }));
    };
    refineMasterQuickBtn.setTooltip("Check live master telemetry and apply 1-click closed-loop refinements.");
    refineMasterQuickBtn.setColour(juce::TextButton::textColourOffId, kWarnAmber);
    addChildComponent(refineMasterQuickBtn);

    autoMixAbButton.onClick = [this]() {
        audioProcessor.toggleAutoMixAB();
    };
    autoMixAbButton.setTooltip("Switch between pre- and post-AutoMix. Pre gain matching is estimated from proposed track gains, not measured output loudness.");
    autoMixAbButton.setTitle("Active AutoMix comparison state");
    addChildComponent(autoMixAbButton);
    autoMixPreferenceButton.onClick = [this]() {
        if (audioProcessor.recordCurrentAutoMixPreference())
        {
            const bool showingPre = cachedSnapshot.autoMixAbShowingPre;
            ratedAutoMixAbState = blindAutoMixAb
                ? (showingPre == blindAutoMixPreIsA ? 2 : 3)
                : (showingPre ? 1 : 0);
        }
    };
    addChildComponent(autoMixPreferenceButton);

    remoteMixerButton.onClick = [this]() { openRemoteMixerOverlay(); };
    addAndMakeVisible(remoteMixerButton);

    buyHereButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF1E3A5F));
    buyHereButton.setColour(juce::TextButton::textColourOffId, kWarnAmber);
    buyHereButton.onClick = []() { openBuyHereLink(); };
    addChildComponent(buyHereButton);
    buyHereButton.setVisible(cachedSnapshot.demoModeActive);

    donateButton.onClick = [this]() { openDonationLink(); };
    addAndMakeVisible(donateButton);

    addAndMakeVisible(bypassButton);
    bypassButton.setTooltip("Toggle AI bypass for this instance.");
    bypassAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "aiBypass", bypassButton);

    addAndMakeVisible(monoCheckButton);
    monoCheckAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "monoCheck", monoCheckButton);

    reoptimizeButton.onClick = [this]() { audioProcessor.triggerMixReoptimize(); };
    addAndMakeVisible(reoptimizeButton);

    undoMixButton.onClick = [this]() {
        if (audioProcessor.canUndoMix())
            confirmLinkedUndo(false);
        else if (audioProcessor.canRedoMix())
            confirmLinkedUndo(true);
    };
    undoMixButton.setTooltip("Undo or redo each linked instance's own latest saved action. Later edits can be overwritten; this is not a transaction.");
    addAndMakeVisible(undoMixButton);

    mixMasterModeBtn.onClick = [this]() {
        if (auto* p = audioProcessor.getAPVTS().getParameter("mixHeadroom"))
        {
            const bool cur = audioProcessor.getAPVTS().getRawParameterValue("mixHeadroom")->load() > 0.5f;
            p->beginChangeGesture();
            p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
            p->endChangeGesture();
        }
    };
    addAndMakeVisible(mixMasterModeBtn);

    lufsTargetBox.addItemList({ "Club -7 LUFS", "SC -11 LUFS", "Stream -14 LUFS" }, 1);
    lufsTargetBox.addItem("Web Video -16 LUFS", static_cast<int>(aiautopan::LoudnessTarget::OnlineVideo) + 1);
    lufsTargetBox.addItem("Broadcast -23 LUFS", static_cast<int>(aiautopan::LoudnessTarget::Broadcast) + 1);
    lufsTargetBox.addItem("Vinyl -9 LUFS", static_cast<int>(aiautopan::LoudnessTarget::VinylMaster) + 1);
    lufsTargetBox.setTooltip("Delivery targets: Club (-7), SoundCloud (-11), Streaming (-14), Web Video (-16), Broadcast EBU R128 (-23), Vinyl Master (-9 LUFS, mono <120Hz).");
    addAndMakeVisible(lufsTargetBox);
    lufsTargetAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "lufsTarget", lufsTargetBox);

    limiterCharBox.addItemList({ "Lim: Punch", "Lim: Transp", "Lim: Club" }, 1);
    addAndMakeVisible(limiterCharBox);
    limiterCharAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "limiterChar", limiterCharBox);

    autoFixButton.onClick = [this]() {
        audioProcessor.applyMixDoctorAutoFix();
        autoFixFlashTicks = 32; // ~1.3s visual confirmation
        autoFixButton.setButtonText("Fixed!");
    };
    addAndMakeVisible(autoFixButton);

    addAndMakeVisible(radar);

    // Row 1 knobs
    setupKnob(spreadSlider, spreadLabel, "SPREAD", "%");
    setupKnob(centerAnchorSlider, centerAnchorLabel, "CLUB LOCK", "%");
    setupKnob(motionDepthSlider, motionDepthLabel, "AI MOTION", "%");
    setupKnob(depthSlider, depthLabel, "3D DEPTH", "%");
    setupKnob(widthSlider, widthLabel, "M/S WIDTH", "%");
    motionDepthSlider.setTooltip("Pan motion is active only in AI Auto mode when Motion Sync is set to a beat division other than Off.");
    motionSyncBox.setTooltip("Off disables AI pan motion; choose a beat division to enable the motion amount control.");
    depthSlider.setTooltip("Role-aware front-to-back depth. Kick, sub, and master roles stay near the front; pads and effects can be placed farther back.");
    widthSlider.setTooltip("Role-aware mid/side width. Mono source material has no side signal to widen.");
    setupKnob(deHarshSlider, deHarshLabel, "DE-HARSH", "%");
    setupKnob(deEssSlider, deEssLabel, "DE-ESS", "%");
    setupKnob(delaySlider, delayLabel, "AI DELAY", "%");
    bassMonoFreqSlider.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
    bassMonoFreqSlider.setTitle("Bass mono frequency");
    bassMonoFreqSlider.setWantsKeyboardFocus(true);
    bassMonoFreqSlider.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 72, 20);
    bassMonoFreqSlider.setTextValueSuffix(" Hz");
    addAndMakeVisible(bassMonoFreqSlider);

    motionSyncBox.addItemList({ "Off", "1/4", "1/2", "1 Bar", "2 Bars", "4 Bars" }, 1);
    addAndMakeVisible(motionSyncBox);
    addAndMakeVisible(phaseGuardToggle);
    addAndMakeVisible(bassMonoToggle);

    // Row 2 knobs
    setupKnob(unmaskSlider, unmaskLabel, "UNMASK EQ", "%");
    addAndMakeVisible(midSideUnmaskToggle);
    setupKnob(sidechainSlider, sidechainLabel, "SIDECHAIN", "%");
    mixStyleBox.addItemList({ "Style: Clean", "Style: Analog" }, 1);
    addAndMakeVisible(mixStyleBox);
    setupKnob(vocalForwardSlider, vocalForwardLabel, "VOCAL FWD", " dB");
    setupKnob(lowEndWeightSlider, lowEndWeightLabel, "LOW WEIGHT", " dB");
    setupKnob(sectionLevelStrengthSlider, sectionLevelStrengthLabel, "SECTION EVEN", "%");
    setupKnob(sectionLevelToleranceSlider, sectionLevelToleranceLabel, "SECTION TOL", " dB");
    setupKnob(transientSlider, transientLabel, "AI PUNCH", "%");
    setupKnob(saturationSlider, saturationLabel, "AI WARMTH", "%");
    setupKnob(airLiftSlider, airLiftLabel, "AIR LIFT", "%");
    setupKnob(aiEqSlider, aiEqLabel, "AI EQ", "%");
    setupKnob(aiCompSlider, aiCompLabel, "AI COMP", "%");
    setupKnob(studioCleanerSlider, studioCleanerLabel, "FLOOR GATE", "%");
    setupKnob(mudVacuumSlider, mudVacuumLabel, "MUD VAC", "%");
    setupKnob(parallelPunchSlider, parallelPunchLabel, "NY PUNCH", "%");
    setupKnob(reverbSlider, reverbLabel, "DUCK VERB", "%");
    setupKnob(tightenSlider, tightenLabel, "TIGHTEN", "%");
    addAndMakeVisible(autoGainToggle);
    addAndMakeVisible(phaseAlignToggle);
    addAndMakeVisible(autoHpfToggle);
    addAndMakeVisible(vocalRiderToggle);
    addAndMakeVisible(contrastSpaceToggle);
    addAndMakeVisible(secMorphToggle);
    addAndMakeVisible(linPhaseChToggle);
    addAndMakeVisible(lookaheadDynToggle);
    stemRemixToggle.onClick = [this]() {
        if (!easyViewMode && stemRemixToggle.getToggleState())
            setActiveProTab(3);
        else
        {
            resized();
            repaint();
        }
    };
    addAndMakeVisible(stemRemixToggle);
    stemSoloBox.addItemList({ "Solo: All 10", "Sub <80Hz", "Upper Bass", "Kick", "Snare",
                              "Vocals", "Guitar/Keys", "Synths", "Choir", "Hi-Hats", "Air >10k" }, 1);
    stemSoloBox.setSelectedId(audioProcessor.getStemSoloMode() + 1, juce::dontSendNotification);
    stemSoloBox.onChange = [this]() {
        const int idx = std::max(0, stemSoloBox.getSelectedId() - 1);
        audioProcessor.setStemSoloMode(idx);
    };
    addAndMakeVisible(stemSoloBox);
    setupKnob(stemBassSlider, stemBassLabel, "STEM BASS", " dB");
    setupKnob(stemDrumsSlider, stemDrumsLabel, "STEM DRUMS", " dB");
    setupKnob(stemVocalsSlider, stemVocalsLabel, "STEM VOX", " dB");
    setupKnob(stemSynthsSlider, stemSynthsLabel, "STEM SYNTH", " dB");
    setupKnob(mixSlider, mixLabel, "MIX", "%");

    // Attachments
    spreadAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "spread", spreadSlider);
    centerAnchorAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "centerAnchor", centerAnchorSlider);
    motionDepthAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "motionDepth", motionDepthSlider);
    motionSyncAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "motionSync", motionSyncBox);
    depthAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "depthAmount", depthSlider);
    widthAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "widthAmount", widthSlider);
    phaseGuardAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "phaseGuard", phaseGuardToggle);
    deHarshAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "deHarshAmount", deHarshSlider);
    deEssAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "deEssAmount", deEssSlider);
    delayAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "delayAmount", delaySlider);
    bassMonoFreqAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "bassMonoFreq", bassMonoFreqSlider);
    bassMonoToggleAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "bassMonoEnabled", bassMonoToggle);

    unmaskAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "unmaskAmount", unmaskSlider);
    midSideUnmaskAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "midSideUnmask", midSideUnmaskToggle);
    sidechainAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "sidechainAmount", sidechainSlider);
    mixStyleAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        audioProcessor.getAPVTS(), "mixStyle", mixStyleBox);
    vocalForwardAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "vocalForwardDb", vocalForwardSlider);
    lowEndWeightAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "lowEndWeightDb", lowEndWeightSlider);
    sectionLevelStrengthAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "sectionLevelStrength", sectionLevelStrengthSlider);
    sectionLevelToleranceAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "sectionLevelTolerance", sectionLevelToleranceSlider);
    transientAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "transientAmount", transientSlider);
    saturationAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "saturationAmount", saturationSlider);
    airLiftAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "airLift", airLiftSlider);
    aiEqAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "aiEqAmount", aiEqSlider);
    aiCompAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "aiCompAmount", aiCompSlider);
    studioCleanerAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "studioCleaner", studioCleanerSlider);
    mudVacuumAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "mudVacuum", mudVacuumSlider);
    parallelPunchAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "parallelPunch", parallelPunchSlider);
    reverbAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "reverbAmount", reverbSlider);
    tightenAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "tightenAmount", tightenSlider);
    autoGainAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "autoGainEnabled", autoGainToggle);
    phaseAlignAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "phaseAlign", phaseAlignToggle);
    autoHpfAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "autoHpfEnabled", autoHpfToggle);
    vocalRiderAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "vocalRider", vocalRiderToggle);
    contrastSpaceAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "contrastSpace", contrastSpaceToggle);
    secMorphAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "sectionSceneMorph", secMorphToggle);
    linPhaseChAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "linearPhaseChannel", linPhaseChToggle);
    lookaheadDynAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "lookaheadDynamics", lookaheadDynToggle);
    stemRemixAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        audioProcessor.getAPVTS(), "stemRemix", stemRemixToggle);
    stemBassAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "stemBassTrim", stemBassSlider);
    stemDrumsAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "stemDrumsTrim", stemDrumsSlider);
    stemVocalsAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "stemVocalsTrim", stemVocalsSlider);
    stemSynthsAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "stemSynthsTrim", stemSynthsSlider);
    mixAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        audioProcessor.getAPVTS(), "mix", mixSlider);

    cachedSnapshot = audioProcessor.getUIStateSnapshot();
    masterSummaryButton.setVisible(cachedSnapshot.masterBusMode);
    trackNameEditor.setText(cachedSnapshot.trackName, juce::dontSendNotification);

    addChildComponent(presetBrowserOverlay);
    addChildComponent(batchProgressOverlay);
    addChildComponent(mixReviewOverlay);
    addChildComponent(remoteMixerOverlay);
    addChildComponent(masterSummaryPage);
    addChildComponent(demoExpiredOverlay);
    addChildComponent(licenseOverlay);
    demoExpiredOverlay.setVisible(cachedSnapshot.demoExpired);
    replaceMutedTextColour(*this, previousMuted);

    startTimerHz(25);
}

AIAutoPanAudioProcessorEditor::~AIAutoPanAudioProcessorEditor()
{
    stopTimer();
    juce::PopupMenu::dismissAllActiveMenus();
    audioProcessor.stopPendingMasterPreview();
    audioProcessor.stopCodecAudition();
    renderVerificationCancelFlag->store(true, std::memory_order_relaxed);
    if (renderVerificationPool != nullptr)
        renderVerificationPool->removeAllJobs(true, -1);
    setLookAndFeel(nullptr);
}

void AIAutoPanAudioProcessorEditor::setupKnob(juce::Slider& slider,
                                              juce::Label& label,
                                              const juce::String& title,
                                              const juce::String& suffix)
{
    slider.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
    slider.setTitle(title);
    slider.setWantsKeyboardFocus(true);
    slider.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 72, 20);
    slider.setTextValueSuffix(suffix);
    addAndMakeVisible(slider);

    label.setText(title, juce::dontSendNotification);
    label.setFont(juce::FontOptions(10.5f, juce::Font::bold));
    label.setColour(juce::Label::textColourId, kTextMuted);
    label.setJustificationType(juce::Justification::centred);
    addAndMakeVisible(label);
}

void AIAutoPanAudioProcessorEditor::setActiveProTab(int tabIndex)
{
    if (tabIndex == 4 && cachedSnapshot.masterBusMode)
    {
        setMasterSummaryPageVisible(true);
        return;
    }
    if (masterSummaryPage.isVisible())
        setMasterSummaryPageVisible(false);
    activeProTab = std::clamp(tabIndex, 0, 3);
    tabSpatialBtn.setToggleState(activeProTab == 0, juce::dontSendNotification);
    tabToneBtn.setToggleState(activeProTab == 1, juce::dontSendNotification);
    tabDynamicsBtn.setToggleState(activeProTab == 2, juce::dontSendNotification);
    tabSpaceStemsBtn.setToggleState(activeProTab == 3, juce::dontSendNotification);
    tabSummaryBtn.setToggleState(false, juce::dontSendNotification);
    resized();
    repaint();
}

void AIAutoPanAudioProcessorEditor::setMasterSummaryPageVisible(bool show)
{
    const bool want = show && cachedSnapshot.masterBusMode;
    if (want)
    {
        if (presetBrowserOverlay.isVisible())
            presetBrowserOverlay.setVisible(false);
        if (remoteMixerOverlay.isVisible())
            remoteMixerOverlay.setVisible(false);
    }
    masterSummaryPage.setVisible(want);
    if (want)
    {
        masterSummaryPage.refresh();
        masterSummaryPage.toFront(true);
    }
    masterSummaryButton.setButtonText(want ? "< Mix View" : "AI Summary");
    masterSummaryButton.setToggleState(want, juce::dontSendNotification);
    tabSpatialBtn.setToggleState(!want && activeProTab == 0, juce::dontSendNotification);
    tabToneBtn.setToggleState(!want && activeProTab == 1, juce::dontSendNotification);
    tabDynamicsBtn.setToggleState(!want && activeProTab == 2, juce::dontSendNotification);
    tabSpaceStemsBtn.setToggleState(!want && activeProTab == 3, juce::dontSendNotification);
    tabSummaryBtn.setToggleState(want, juce::dontSendNotification);
    resized();
    repaint();
}

void AIAutoPanAudioProcessorEditor::openReferenceFileChooser()
{
    fileChooser = std::make_unique<juce::FileChooser>(
        "Select Reference Track (.wav, .mp3, .flac, .aiff)",
        juce::File::getSpecialLocation(juce::File::userMusicDirectory),
        "*.wav;*.mp3;*.flac;*.aiff;*.aif");

    auto chooserFlags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        const auto file = fc.getResult();
        if (file.existsAsFile())
            safeThis->audioProcessor.loadReferenceTrack(file);
    });
}

void AIAutoPanAudioProcessorEditor::openSavePresetChooser()
{
    fileChooser = std::make_unique<juce::FileChooser>(
        "Save Smartass VST Preset (.aiautopan)",
        juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("MyMix.aiautopan"),
        "*.aiautopan");

    auto chooserFlags = juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        auto file = fc.getResult();
        if (file != juce::File{})
        {
            if (!file.hasFileExtension(".aiautopan"))
                file = file.withFileExtension(".aiautopan");
            safeThis->audioProcessor.savePresetToFile(file);
        }
    });
}

void AIAutoPanAudioProcessorEditor::openLoadPresetChooser()
{
    fileChooser = std::make_unique<juce::FileChooser>(
        "Load Smartass VST Preset (.aiautopan)",
        juce::File::getSpecialLocation(juce::File::userDocumentsDirectory),
        "*.aiautopan");

    auto chooserFlags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        const auto file = fc.getResult();
        if (file.existsAsFile())
            safeThis->audioProcessor.loadPresetFromFile(file);
    });
}

void AIAutoPanAudioProcessorEditor::openSaveGlobalMixChooser()
{
    fileChooser = std::make_unique<juce::FileChooser>(
        "Save Global Multi-Track Mix (.aiautopanmix)",
        juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("FullMix.aiautopanmix"),
        "*.aiautopanmix");

    auto chooserFlags = juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        auto file = fc.getResult();
        if (file != juce::File{})
        {
            if (!file.hasFileExtension(".aiautopanmix"))
                file = file.withFileExtension(".aiautopanmix");
            safeThis->audioProcessor.saveGlobalMixSnapshot(file);
        }
    });
}

void AIAutoPanAudioProcessorEditor::openLoadGlobalMixChooser()
{
    fileChooser = std::make_unique<juce::FileChooser>(
        "Recall Global Multi-Track Mix (.aiautopanmix)",
        juce::File::getSpecialLocation(juce::File::userDocumentsDirectory),
        "*.aiautopanmix");

    auto chooserFlags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        const auto file = fc.getResult();
        if (file.existsAsFile())
            safeThis->audioProcessor.loadGlobalMixSnapshot(file);
    });
}

void AIAutoPanAudioProcessorEditor::openDonationLink()
{
    static constexpr const char* kDonateUrl = "https://www.revolut.me/grouvya";
    const juce::URL url(kDonateUrl);
    if (url.getScheme() == "https" && url.getDomain().equalsIgnoreCase("www.revolut.me"))
        url.launchInDefaultBrowser();
}

void AIAutoPanAudioProcessorEditor::openBuyHereLink()
{
    static constexpr const char* kBuyUrl = "https://grouvya.site/#apps";
    const juce::URL url(kBuyUrl);
    if (url.getScheme() == "https" && url.getDomain().equalsIgnoreCase("grouvya.site"))
        url.launchInDefaultBrowser();
}

float AIAutoPanAudioProcessorEditor::loadSavedUiScaleFactor()
{
    const auto cfg = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
        .getChildFile("Grouvya")
        .getChildFile("SmartassVST")
        .getChildFile("ui_scale.cfg");
    if (cfg.existsAsFile())
    {
        const float val = cfg.loadFileAsString().trim().getFloatValue();
        if (val >= 0.80f && val <= 1.60f)
            return val;
    }
    return 1.0f;
}

void AIAutoPanAudioProcessorEditor::applyUiScaleFactor(float newScale, bool persist)
{
    currentUiScale = std::clamp(newScale, 0.85f, 1.50f);
    setScaleFactor(currentUiScale);
    if (persist)
    {
        const auto cfg = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
            .getChildFile("Grouvya")
            .getChildFile("SmartassVST")
            .getChildFile("ui_scale.cfg");
        const auto dir = cfg.getParentDirectory();
        if (!dir.exists())
            dir.createDirectory();
        cfg.replaceWithText(juce::String(currentUiScale, 2));
    }
}

bool AIAutoPanAudioProcessorEditor::loadSavedCoachGeorgian()
{
    const auto cfg = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
        .getChildFile("Grouvya")
        .getChildFile("SmartassVST")
        .getChildFile("ui_lang.cfg");
    return cfg.existsAsFile() && cfg.loadFileAsString().trim().equalsIgnoreCase("ka");
}

void AIAutoPanAudioProcessorEditor::setCoachGeorgian(bool useGeorgian)
{
    coachGeorgian = useGeorgian;
    const auto cfg = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
        .getChildFile("Grouvya")
        .getChildFile("SmartassVST")
        .getChildFile("ui_lang.cfg");
    const auto dir = cfg.getParentDirectory();
    if (!dir.exists())
        dir.createDirectory();
    cfg.replaceWithText(useGeorgian ? "ka" : "en");
    repaint();
}

bool AIAutoPanAudioProcessorEditor::keyPressed(const juce::KeyPress& key)
{
    const auto mods = key.getModifiers();
    if (mods.isCommandDown())
    {
        const auto kc = std::tolower(static_cast<unsigned char>(key.getKeyCode()));
        if (kc == 'z')
        {
            confirmLinkedUndo(mods.isShiftDown());
            return true;
        }
        if (kc == 'y')
        {
            confirmLinkedUndo(true);
            return true;
        }
        if (kc == 'd')
        {
            audioProcessor.setDeltaListenMode(!audioProcessor.isDeltaListenMode());
            return true;
        }
        if (kc == 'm')
        {
            if (auto* p = audioProcessor.getAPVTS().getParameter("monoCheck"))
            {
                const bool cur = audioProcessor.getAPVTS().getRawParameterValue("monoCheck")->load() > 0.5f;
                p->beginChangeGesture();
                p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                p->endChangeGesture();
            }
            return true;
        }
        if (kc == 'l' && cachedSnapshot.localRefAudioReady)
        {
            audioProcessor.setListenReferenceMode(!audioProcessor.isListenReferenceMode());
            return true;
        }
        if (kc == 'p')
        {
            openPresetBrowserOverlay();
            return true;
        }
        if (kc == 'f')
        {
            openActionSearch();
            return true;
        }
        if (kc == 'b')
        {
            audioProcessor.toggleAutoMixAB();
            return true;
        }
        if (kc >= '1' && kc <= '4')
        {
            const int slotIdx = kc - '1';
            if (audioProcessor.getMixSnapshotSlotPopulated(slotIdx))
                audioProcessor.recallMixSnapshotSlot(slotIdx);
            return true;
        }
    }
    if (key == juce::KeyPress::escapeKey)
    {
        if (mixReviewOverlay.isVisible())
        {
            mixReviewOverlay.setVisible(false);
            return true;
        }
        if (presetBrowserOverlay.isVisible())
        {
            presetBrowserOverlay.setVisible(false);
            return true;
        }
        if (remoteMixerOverlay.isVisible())
        {
            remoteMixerOverlay.setVisible(false);
            return true;
        }
        if (masterSummaryPage.isVisible())
        {
            setMasterSummaryPageVisible(false);
            return true;
        }
    }

    // Single-key mixing shortcuts (only when no text editor or modal overlay is active)
    if (!mods.isAnyModifierKeyDown()
        && dynamic_cast<juce::TextEditor*>(juce::Component::getCurrentlyFocusedComponent()) == nullptr
        && !mixReviewOverlay.isVisible() && !presetBrowserOverlay.isVisible()
        && !remoteMixerOverlay.isVisible() && !licenseOverlay.isVisible())
    {
        if (key == juce::KeyPress::spaceKey && cachedSnapshot.standaloneFileLoaded)
        {
            standalonePlayBtn.triggerClick();
            return true;
        }
        const auto ch = std::tolower(static_cast<unsigned char>(key.getTextCharacter()));
        if (ch == 'b')
        {
            if (auto* p = audioProcessor.getAPVTS().getParameter("bypass"))
            {
                const bool cur = audioProcessor.getAPVTS().getRawParameterValue("bypass")->load() > 0.5f;
                p->beginChangeGesture();
                p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                p->endChangeGesture();
            }
            return true;
        }
        if (ch == 'm')
        {
            if (auto* p = audioProcessor.getAPVTS().getParameter("monoCheck"))
            {
                const bool cur = audioProcessor.getAPVTS().getRawParameterValue("monoCheck")->load() > 0.5f;
                p->beginChangeGesture();
                p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                p->endChangeGesture();
            }
            return true;
        }
        if (!easyViewMode && ch >= '1' && ch <= '4')
        {
            setMasterSummaryPageVisible(false);
            activeProTab = static_cast<int>(ch - '1');
            resized();
            repaint();
            return true;
        }
        if (!easyViewMode && ch == '5' && cachedSnapshot.masterBusMode)
        {
            setMasterSummaryPageVisible(!masterSummaryPage.isVisible());
            return true;
        }
    }
    return false;
}

void AIAutoPanAudioProcessorEditor::openPresetBrowserOverlay()
{
    presetBrowserOverlay.refreshList();
    presetBrowserOverlay.setBounds(getLocalBounds());
    presetBrowserOverlay.setVisible(true);
    presetBrowserOverlay.toFront(true);
    presetBrowserOverlay.searchBox.grabKeyboardFocus();
}

void AIAutoPanAudioProcessorEditor::openBatchStemRenderChooser()
{
    fileChooser = std::make_unique<juce::FileChooser>(
        "Select WAV / FLAC / AIFF / MP3 Stems (or Rough Mix) to Offline AI Mix & Master",
        juce::File::getSpecialLocation(juce::File::userMusicDirectory),
        "*.wav;*.flac;*.aiff;*.aif;*.mp3");

    auto chooserFlags = juce::FileBrowserComponent::openMode
                      | juce::FileBrowserComponent::canSelectFiles
                      | juce::FileBrowserComponent::canSelectMultipleItems;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        std::vector<juce::File> chosen;
        for (const auto& f : fc.getResults())
            if (f.existsAsFile())
                chosen.push_back(f);
        if (!chosen.empty())
            safeThis->runBatchStemRenderWithSaveDialog(std::move(chosen));
    });
}

void AIAutoPanAudioProcessorEditor::openStandaloneSongChooser()
{
    fileChooser = std::make_unique<juce::FileChooser>(
        "Open Song / Mix for Built-In Standalone Transport (WAV / FLAC / MP3 / AIFF)",
        juce::File::getSpecialLocation(juce::File::userMusicDirectory),
        "*.wav;*.flac;*.mp3;*.aiff;*.aif");

    auto chooserFlags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        const auto file = fc.getResult();
        if (file != juce::File())
        {
            if (safeThis->audioProcessor.loadStandaloneAudioFile(file))
            {
                safeThis->standaloneBarForced = true;
                safeThis->resized();
            }
            else
            {
                juce::AlertWindow::showMessageBoxAsync(
                    juce::MessageBoxIconType::WarningIcon,
                    "Could Not Open Audio",
                    "Could not load \"" + file.getFileName()
                        + "\". Choose a mono or stereo file that is supported, undamaged, and at least 512 samples long.");
            }
        }
    });
}

void AIAutoPanAudioProcessorEditor::openMixReportSaveDialog()
{
    const auto defaultFile = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                                 .getChildFile("Smartass_Mix_Engineering_Report.md");
    fileChooser = std::make_unique<juce::FileChooser>(
        "Save Mix Engineering Report",
        defaultFile,
        "*.md");
    const auto chooserFlags = juce::FileBrowserComponent::saveMode
                            | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        auto reportFile = fc.getResult();
        if (reportFile == juce::File{})
            return;
        if (!reportFile.hasFileExtension(".md"))
            reportFile = reportFile.withFileExtension(".md");
        if (!safeThis->audioProcessor.exportMixReportToFile(reportFile))
        {
            juce::AlertWindow::showMessageBoxAsync(
                juce::MessageBoxIconType::WarningIcon,
                "Report Export Failed",
                "Could not write the mix report to:\n" + reportFile.getFullPathName());
            return;
        }
        juce::AlertWindow::showMessageBoxAsync(
            juce::MessageBoxIconType::InfoIcon,
            "Report Exported",
            "Mix Engineering Report saved to:\n" + reportFile.getFullPathName());
    });
}

void AIAutoPanAudioProcessorEditor::openCodecAuditionChooser()
{
    if (renderVerificationInProgress || audioProcessor.getCodecAuditionMode() != 0)
    {
        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
            "Codec Preview Unavailable", "Stop the codec preview and wait for any audio analysis to finish first.");
        return;
    }
    fileChooser = std::make_unique<juce::FileChooser>(
        "Select a completed mono or stereo render for codec preview",
        juce::File::getSpecialLocation(juce::File::userMusicDirectory),
        "*.wav;*.aiff;*.aif;*.flac;*.mp3;*.ogg");
    const auto chooserFlags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& chooser) {
        if (safeThis == nullptr)
            return;
        const auto file = chooser.getResult();
        if (!file.existsAsFile())
            return;
        if (safeThis->renderVerificationInProgress || safeThis->audioProcessor.getCodecAuditionMode() != 0)
        {
            juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                "Codec Preview Unavailable", "Stop the codec preview and wait for any audio analysis to finish first.");
            return;
        }
        const auto cancel = safeThis->renderVerificationCancelFlag;
        cancel->store(false, std::memory_order_relaxed);
        safeThis->renderVerificationInProgress = true;
        if (safeThis->renderVerificationPool == nullptr)
            safeThis->renderVerificationPool = std::make_unique<juce::ThreadPool>(1);
        const double hostRate = safeThis->audioProcessor.getSampleRate();
        safeThis->renderVerificationPool->addJob([safeThis, cancel, file, hostRate]() {
            auto result = aiautopan::prepareCodecAudition(file, cancel.get(), hostRate);
            if (cancel->load(std::memory_order_relaxed))
                return;
            juce::MessageManager::callAsync([safeThis, result = std::move(result)]() mutable {
                if (safeThis == nullptr)
                    return;
                safeThis->renderVerificationInProgress = false;
                if (!result.data)
                {
                    if (!result.cancelled)
                        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                                                              "Codec Preview Failed", result.error);
                    return;
                }
                const auto message = "Prepared \"" + result.data->fileName + "\""
                    + (result.data->truncated ? " (first 30 seconds)" : "")
                    + (result.data->resampled ? " [resampled to " + juce::String(static_cast<int>(std::llround(result.data->sampleRate))) + " Hz]." : ".")
                    + "\nUse Codec Preview > Original or Vorbis to listen.";
                if (!safeThis->audioProcessor.installCodecAudition(std::move(result.data)))
                {
                    juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                        "Codec Preview Unavailable", "Stop the previous preview and let it fade out before loading another.");
                    return;
                }
                juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::InfoIcon, "Codec Preview Ready", message);
            });
        });
    });
}

void AIAutoPanAudioProcessorEditor::startCodecAudition(int mode)
{
    auto start = [safeThis = juce::Component::SafePointer<AIAutoPanAudioProcessorEditor>(this), mode]() {
        if (safeThis != nullptr && !safeThis->audioProcessor.setCodecAuditionMode(mode))
            juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                "Codec Preview Unavailable",
                "Use the master instance at the file's sample rate with reference audition, master preview, AI bypass and offline rendering off.");
    };
    if (audioProcessor.getCodecAuditionMode() != 0)
    {
        start();
        return;
    }
    const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
        juce::MessageBoxIconType::WarningIcon, "Replace Live Output?",
        "This loops the selected render instead of live plugin output and can be captured in real-time recordings. "
        "Start at a safe monitor level. Use Stop Codec Preview to return to the mix. "
        "Offline rendering disables the preview. The host must process audio to hear it.",
        "Start Preview", "Cancel", this);
    juce::AlertWindow::showAsync(options, [start](int selection) { if (selection == 1) start(); });
}

void AIAutoPanAudioProcessorEditor::openRenderedAudioVerificationChooser()
{
    if (renderVerificationInProgress)
    {
        juce::AlertWindow::showMessageBoxAsync(
            juce::MessageBoxIconType::InfoIcon,
            "Render Verification",
            "A render is already being analyzed.");
        return;
    }

    fileChooser = std::make_unique<juce::FileChooser>(
        "Select the completed render to verify (WAV / AIFF / FLAC / MP3)",
        juce::File::getSpecialLocation(juce::File::userMusicDirectory),
        "*.wav;*.aiff;*.aif;*.flac;*.mp3");
    const auto chooserFlags = juce::FileBrowserComponent::openMode
                            | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        const auto file = fc.getResult();
        if (!file.existsAsFile())
            return;

        const auto snapshot = safeThis->audioProcessor.getUIStateSnapshot();
        const int targetIndex = std::clamp(
            static_cast<int>(safeThis->audioProcessor.getAPVTS().getRawParameterValue("lufsTarget")->load()),
            0, static_cast<int>(aiautopan::LoudnessTarget::Count) - 1);
        const float targetLufs = aiautopan::getLoudnessTargetLufs(
            static_cast<aiautopan::LoudnessTarget>(targetIndex));
        const bool hasPeakCeiling = true;
        const float peakCeilingDbTp = snapshot.autoMasterEnabled && snapshot.autoMasterProfile.valid
            ? snapshot.autoMasterProfile.limiterCeilingDb
            : aiautopan::getLoudnessTargetTruePeakDbTp(
                static_cast<aiautopan::LoudnessTarget>(targetIndex));
        const auto cancelFlag = safeThis->renderVerificationCancelFlag;
        cancelFlag->store(false, std::memory_order_relaxed);
        safeThis->renderVerificationInProgress = true;
        if (safeThis->renderVerificationPool == nullptr)
            safeThis->renderVerificationPool = std::make_unique<juce::ThreadPool>(1);

        safeThis->renderVerificationPool->addJob([safeThis, cancelFlag, file, targetLufs,
                                        hasPeakCeiling, peakCeilingDbTp]() {
            auto result = aiautopan::RenderVerificationAnalyzer::analyzeFile(
                file, targetLufs, hasPeakCeiling, peakCeilingDbTp, cancelFlag.get());
            if (cancelFlag->load(std::memory_order_relaxed))
                return;

            juce::MessageManager::callAsync([safeThis, result = std::move(result)]() mutable {
                if (safeThis == nullptr)
                    return;
                safeThis->renderVerificationInProgress = false;
                safeThis->showRenderedAudioVerificationResult(result);
            });
        });
    });
}

void AIAutoPanAudioProcessorEditor::showRenderedAudioVerificationResult(
    const aiautopan::RenderVerificationResult& result)
{
    if (!result.valid)
    {
        juce::AlertWindow::showMessageBoxAsync(
            juce::MessageBoxIconType::WarningIcon,
            "Render Verification Failed",
            result.errorMessage.isNotEmpty() ? result.errorMessage : "The selected file could not be analyzed.");
        return;
    }

    const auto options = juce::MessageBoxOptions()
        .withIconType(juce::MessageBoxIconType::InfoIcon)
        .withTitle("Completed Render Verification")
        .withMessage(result.createSummary())
        .withButton("Save Report...")
        .withButton("Close")
        .withAssociatedComponent(this);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    juce::AlertWindow::showAsync(options, [safeThis, result](int selection) {
        if (safeThis != nullptr && selection == 1)
            safeThis->openRenderedAudioVerificationReportSaveDialog(result);
    });
}

void AIAutoPanAudioProcessorEditor::openRenderedAudioComparisonChooser(bool selectedPassages)
{
    if (renderVerificationInProgress)
    {
        juce::AlertWindow::showMessageBoxAsync(
            juce::MessageBoxIconType::InfoIcon,
            "Render Comparison",
            "A render analysis is already in progress.");
        return;
    }

    const auto audioExtensions = "*.wav;*.aiff;*.aif;*.flac;*.mp3";
    fileChooser = std::make_unique<juce::FileChooser>(
        "Select the BEFORE render (WAV / AIFF / FLAC / MP3)",
        juce::File::getSpecialLocation(juce::File::userMusicDirectory),
        audioExtensions);
    const auto chooserFlags = juce::FileBrowserComponent::openMode
                            | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis, chooserFlags, audioExtensions, selectedPassages](const juce::FileChooser& beforeChooser) {
        if (safeThis == nullptr)
            return;
        const auto beforeFile = beforeChooser.getResult();
        if (!beforeFile.existsAsFile())
            return;

        juce::MessageManager::callAsync([safeThis, beforeFile, chooserFlags, audioExtensions, selectedPassages]() {
            if (safeThis == nullptr)
                return;
            safeThis->fileChooser = std::make_unique<juce::FileChooser>(
                "Select the AFTER render (WAV / AIFF / FLAC / MP3)",
                beforeFile.getParentDirectory(),
                audioExtensions);
            safeThis->fileChooser->launchAsync(chooserFlags, [safeThis, beforeFile, selectedPassages](const juce::FileChooser& afterChooser) {
                if (safeThis == nullptr)
                    return;
                const auto afterFile = afterChooser.getResult();
                if (!afterFile.existsAsFile())
                    return;

                if (!selectedPassages)
                {
                    safeThis->startRenderedAudioComparison(beforeFile, afterFile, false, 0.0, 0.0, 0.0);
                    return;
                }
                safeThis->comparisonRangeWindow = std::make_unique<juce::AlertWindow>(
                    "Compare Selected Passages",
                    "Enter start positions and a shared duration in seconds. Choose comparable music; "
                    "the plugin cannot verify that the passages match. Find Match searches within 30 seconds "
                    "of the approximate after start and accepts durations from 3 to 60 seconds.",
                    juce::MessageBoxIconType::NoIcon);
                safeThis->comparisonRangeWindow->addTextEditor("before", "0", "Before start (seconds)");
                safeThis->comparisonRangeWindow->addTextEditor("after", "0", "After start (seconds)");
                safeThis->comparisonRangeWindow->addTextEditor("duration", "10", "Duration (seconds)");
                safeThis->comparisonRangeWindow->addButton("Analyze", 1);
                safeThis->comparisonRangeWindow->addButton("Find Match...", 2);
                safeThis->comparisonRangeWindow->addButton("Cancel", 0);
                safeThis->comparisonRangeWindow->enterModalState(true, juce::ModalCallbackFunction::create(
                    [safeThis, beforeFile, afterFile](int selection) {
                        if (safeThis == nullptr || safeThis->comparisonRangeWindow == nullptr)
                            return;
                        float beforeStart = 0.0f, afterStart = 0.0f, duration = 0.0f;
                        const bool valid = parseFiniteNumber(safeThis->comparisonRangeWindow->getTextEditorContents("before"), beforeStart)
                            && parseFiniteNumber(safeThis->comparisonRangeWindow->getTextEditorContents("after"), afterStart)
                            && parseFiniteNumber(safeThis->comparisonRangeWindow->getTextEditorContents("duration"), duration)
                            && beforeStart >= 0.0f && afterStart >= 0.0f && duration >= 3.0f;
                        juce::MessageManager::callAsync([safeThis, beforeFile, afterFile, selection, valid,
                                                         beforeStart, afterStart, duration]() {
                            if (safeThis == nullptr)
                                return;
                            safeThis->comparisonRangeWindow.reset();
                            if (selection != 1 && selection != 2)
                                return;
                            if (!valid)
                            {
                                juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                                    "Invalid Passage", "Enter finite nonnegative start positions and a duration of at least 3 seconds.");
                                return;
                            }
                            if (selection == 2)
                                safeThis->findRenderedAudioPassage(beforeFile, afterFile, beforeStart, afterStart, duration);
                            else
                                safeThis->startRenderedAudioComparison(beforeFile, afterFile, true,
                                                                      beforeStart, afterStart, duration);
                        });
                    }), false);
            });
        });
    });
}

void AIAutoPanAudioProcessorEditor::findRenderedAudioPassage(
    juce::File beforeFile, juce::File afterFile, double beforeStart, double afterStart, double duration)
{
    if (renderVerificationInProgress)
    {
        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
            "Passage Matching", "A render analysis or export is already in progress.");
        return;
    }
    const auto cancelFlag = renderVerificationCancelFlag;
    cancelFlag->store(false, std::memory_order_relaxed);
    renderVerificationInProgress = true;
    if (renderVerificationPool == nullptr)
        renderVerificationPool = std::make_unique<juce::ThreadPool>(1);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    renderVerificationPool->addJob([safeThis, cancelFlag, beforeFile, afterFile, beforeStart, afterStart, duration]() {
        const auto match = aiautopan::findMatchingPassage(
            beforeFile, afterFile, beforeStart, afterStart, duration, cancelFlag.get());
        juce::MessageManager::callAsync([safeThis, beforeFile, afterFile, beforeStart, duration, match]() {
            if (safeThis == nullptr)
                return;
            safeThis->renderVerificationInProgress = false;
            if (!match.valid)
            {
                if (!match.cancelled)
                    juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                        "Passage Matching", match.error);
                return;
            }
            const auto options = juce::MessageBoxOptions()
                .withIconType(juce::MessageBoxIconType::InfoIcon)
                .withTitle("Suggested Passage")
                .withMessage("Suggested after start: " + juce::String(match.afterStartSeconds, 1)
                    + " seconds (0.1-second resolution).\n"
                    + (match.ambiguous ? "Other positions look similarly plausible. " : "")
                    + "This is an approximate level-pattern match, not proof of musical correspondence. "
                      "Check the passages by listening before relying on the comparison.")
                .withButton("Analyze Suggestion")
                .withButton("Cancel")
                .withAssociatedComponent(safeThis.getComponent());
            juce::AlertWindow::showAsync(options, [safeThis, beforeFile, afterFile, beforeStart, duration, match](int selection) {
                if (safeThis != nullptr && selection == 1)
                    safeThis->startRenderedAudioComparison(beforeFile, afterFile, true,
                                                          beforeStart, match.afterStartSeconds, duration);
            });
        });
    });
}

void AIAutoPanAudioProcessorEditor::startRenderedAudioComparison(
    juce::File beforeFile, juce::File afterFile, bool selectedPassages,
    double beforeStart, double afterStart, double duration)
{
    if (renderVerificationInProgress)
    {
        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
            "Render Comparison", "A render analysis or export is already in progress.");
        return;
    }
    const auto snapshot = audioProcessor.getUIStateSnapshot();
    const int targetIndex = std::clamp(
        static_cast<int>(audioProcessor.getAPVTS().getRawParameterValue("lufsTarget")->load()),
        0, static_cast<int>(aiautopan::LoudnessTarget::Count) - 1);
    const float targetLufs = aiautopan::getLoudnessTargetLufs(static_cast<aiautopan::LoudnessTarget>(targetIndex));
    const float peakCeilingDbTp = snapshot.autoMasterEnabled && snapshot.autoMasterProfile.valid
        ? snapshot.autoMasterProfile.limiterCeilingDb
        : aiautopan::getLoudnessTargetTruePeakDbTp(static_cast<aiautopan::LoudnessTarget>(targetIndex));
    const auto cancelFlag = renderVerificationCancelFlag;
    cancelFlag->store(false, std::memory_order_relaxed);
    renderVerificationInProgress = true;
    if (renderVerificationPool == nullptr)
        renderVerificationPool = std::make_unique<juce::ThreadPool>(1);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    renderVerificationPool->addJob(
        [safeThis, cancelFlag, beforeFile, afterFile, targetLufs, peakCeilingDbTp,
         selectedPassages, beforeStart, afterStart, duration]() {
            const aiautopan::RenderAnalysisRange beforeRange { beforeStart, duration };
            const aiautopan::RenderAnalysisRange afterRange { afterStart, duration };
            auto before = aiautopan::RenderVerificationAnalyzer::analyzeFile(
                beforeFile, targetLufs, true, peakCeilingDbTp, cancelFlag.get(),
                selectedPassages ? &beforeRange : nullptr);
            if (cancelFlag->load(std::memory_order_relaxed))
                return;
            auto after = aiautopan::RenderVerificationAnalyzer::analyzeFile(
                afterFile, targetLufs, true, peakCeilingDbTp, cancelFlag.get(),
                selectedPassages ? &afterRange : nullptr);
            if (cancelFlag->load(std::memory_order_relaxed))
                return;
            juce::MessageManager::callAsync(
                [safeThis, beforeFile, afterFile, before = std::move(before), after = std::move(after)]() mutable {
                    if (safeThis == nullptr)
                        return;
                    safeThis->renderVerificationInProgress = false;
                    safeThis->showRenderedAudioComparisonResult(std::move(before), std::move(after), beforeFile, afterFile);
                });
        });
}

void AIAutoPanAudioProcessorEditor::showRenderedAudioComparisonResult(
    aiautopan::RenderVerificationResult before,
    aiautopan::RenderVerificationResult after,
    juce::File beforeFile, juce::File afterFile)
{
    if (!before.valid || !after.valid)
    {
        juce::AlertWindow::showMessageBoxAsync(
            juce::MessageBoxIconType::WarningIcon,
            "Render Comparison Failed",
            "Before render: " + (before.valid ? "analyzed successfully" : before.errorMessage)
                + "\nAfter render: " + (after.valid ? "analyzed successfully" : after.errorMessage));
        return;
    }

    const auto options = juce::MessageBoxOptions()
        .withIconType(juce::MessageBoxIconType::InfoIcon)
        .withTitle("Before / After Render Comparison")
        .withMessage(aiautopan::RenderVerificationAnalyzer::createComparisonSummary(before, after))
        .withButton("Save Comparison Report...")
        .withButton("Export Matched WAVs...")
        .withButton("Close")
        .withAssociatedComponent(this);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    juce::AlertWindow::showAsync(
        options, [safeThis, beforeFile, afterFile, before = std::move(before), after = std::move(after)](int selection) mutable {
            if (safeThis != nullptr && selection == 1)
                safeThis->openRenderedAudioComparisonReportSaveDialog(
                    std::move(before), std::move(after));
            else if (safeThis != nullptr && selection == 2)
                safeThis->openMatchedRenderExportChooser(
                    std::move(before), std::move(after), beforeFile, afterFile);
        });
}

void AIAutoPanAudioProcessorEditor::openMatchedRenderExportChooser(
    aiautopan::RenderVerificationResult before, aiautopan::RenderVerificationResult after,
    juce::File beforeFile, juce::File afterFile)
{
    if (renderVerificationInProgress)
    {
        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
            "Matched Render Export", "A render analysis or export is already in progress.");
        return;
    }
    fileChooser = std::make_unique<juce::FileChooser>(
        "Choose a folder for new matched WAV copies", beforeFile.getParentDirectory());
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
        [safeThis, before = std::move(before), after = std::move(after), beforeFile, afterFile]
        (const juce::FileChooser& chooser) mutable {
            if (safeThis == nullptr)
                return;
            const auto directory = chooser.getResult();
            if (directory == juce::File())
                return;
            if (!directory.isDirectory())
            {
                juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                    "Matched Render Export", "The selected output folder is unavailable.");
                return;
            }
            if (safeThis->renderVerificationInProgress)
            {
                juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                    "Matched Render Export", "A render analysis or export is already in progress.");
                return;
            }
            const auto cancelFlag = safeThis->renderVerificationCancelFlag;
            cancelFlag->store(false, std::memory_order_relaxed);
            safeThis->renderVerificationInProgress = true;
            if (safeThis->renderVerificationPool == nullptr)
                safeThis->renderVerificationPool = std::make_unique<juce::ThreadPool>(1);
            safeThis->renderVerificationPool->addJob(
                [safeThis, cancelFlag, before, after, beforeFile, afterFile, directory]() {
                    const auto result = aiautopan::exportMatchedRenders(
                        beforeFile, afterFile, before, after, directory, cancelFlag.get());
                    juce::MessageManager::callAsync([safeThis, result]() {
                        if (safeThis == nullptr)
                            return;
                        safeThis->renderVerificationInProgress = false;
                        const auto message = result.success
                            ? "New 32-bit float WAV copies were saved in:\n" + result.directory.getFullPathName()
                                + "\n\nBefore gain: " + juce::String(result.beforeGainDb, 2)
                                + " dB; after gain: " + juce::String(result.afterGainDb, 2)
                                + " dB. Remeasured after-minus-before: "
                                + juce::String(result.measuredDifferenceLu, 2)
                                + " LU. Check matching passages and monitor at a safe level."
                                + (std::abs(result.measuredDifferenceLu) > 0.2f
                                    ? "\nThe outputs are not closely matched; gating may have changed. Check them before listening." : "")
                            : result.error + (result.directory != juce::File()
                                ? "\nOutput folder: " + result.directory.getFullPathName() : "");
                        juce::AlertWindow::showMessageBoxAsync(
                            result.success ? juce::MessageBoxIconType::InfoIcon : juce::MessageBoxIconType::WarningIcon,
                            "Matched Render Export", message);
                    });
                });
        });
}

void AIAutoPanAudioProcessorEditor::openRenderedAudioComparisonReportSaveDialog(
    aiautopan::RenderVerificationResult before,
    aiautopan::RenderVerificationResult after)
{
    comparisonNotesWindow = std::make_unique<juce::AlertWindow>(
        "Listening Notes", "Add optional notes for this comparison. Leave blank if you have not listened.",
        juce::MessageBoxIconType::NoIcon);
    comparisonNotesWindow->addTextEditor("notes", {}, "Notes");
    comparisonNotesWindow->addButton("Continue", 1);
    comparisonNotesWindow->addButton("Cancel", 0);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    comparisonNotesWindow->enterModalState(
        true, juce::ModalCallbackFunction::create(
            [safeThis, before = std::move(before), after = std::move(after)](int selection) mutable {
                if (safeThis == nullptr || safeThis->comparisonNotesWindow == nullptr)
                    return;
                const auto notes = safeThis->comparisonNotesWindow->getTextEditorContents("notes").trim();
                juce::MessageManager::callAsync(
                    [safeThis, selection, notes, before = std::move(before), after = std::move(after)]() mutable {
                        if (safeThis == nullptr)
                            return;
                        safeThis->comparisonNotesWindow.reset();
                        if (selection == 1)
                            safeThis->saveRenderedAudioComparisonReport(
                                std::move(before), std::move(after), notes);
                    });
            }), false);
}

void AIAutoPanAudioProcessorEditor::saveRenderedAudioComparisonReport(
    aiautopan::RenderVerificationResult before,
    aiautopan::RenderVerificationResult after,
    juce::String notes)
{
    const auto defaultFile = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                                 .getChildFile("Smartass_Render_Comparison.md");
    fileChooser = std::make_unique<juce::FileChooser>(
        "Save Before / After Render Comparison",
        defaultFile,
        "*.md");
    const auto chooserFlags = juce::FileBrowserComponent::saveMode
                            | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(
        chooserFlags, [safeThis, before = std::move(before), after = std::move(after), notes = std::move(notes)](
                          const juce::FileChooser& fc) {
            if (safeThis == nullptr)
                return;
            auto reportFile = fc.getResult();
            if (reportFile == juce::File{})
                return;
            if (!reportFile.hasFileExtension(".md"))
                reportFile = reportFile.withFileExtension(".md");
            auto report = aiautopan::RenderVerificationAnalyzer::createComparisonMarkdownReport(before, after);
            report << "\n## Listening notes\n\n"
                   << (notes.isNotEmpty() ? notes : "No listening notes provided.") << "\n";
            if (!reportFile.replaceWithText(report))
            {
                juce::AlertWindow::showMessageBoxAsync(
                    juce::MessageBoxIconType::WarningIcon,
                    "Comparison Report Export Failed",
                    "Could not write the comparison report to:\n" + reportFile.getFullPathName());
                return;
            }
            juce::AlertWindow::showMessageBoxAsync(
                juce::MessageBoxIconType::InfoIcon,
                "Comparison Report Exported",
                "Before / After Render Comparison saved to:\n" + reportFile.getFullPathName());
        });
}

void AIAutoPanAudioProcessorEditor::openRenderedAudioVerificationReportSaveDialog(
    aiautopan::RenderVerificationResult result)
{
    const auto defaultFile = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                                 .getChildFile("Smartass_Render_Verification.md");
    fileChooser = std::make_unique<juce::FileChooser>(
        "Save Render Verification Report",
        defaultFile,
        "*.md");
    const auto chooserFlags = juce::FileBrowserComponent::saveMode
                            | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis, result = std::move(result)](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        auto reportFile = fc.getResult();
        if (reportFile == juce::File{})
            return;
        if (!reportFile.hasFileExtension(".md"))
            reportFile = reportFile.withFileExtension(".md");
        if (!reportFile.replaceWithText(result.createMarkdownReport()))
        {
            juce::AlertWindow::showMessageBoxAsync(
                juce::MessageBoxIconType::WarningIcon,
                "Report Export Failed",
                "Could not write the render verification report to:\n" + reportFile.getFullPathName());
            return;
        }
        juce::AlertWindow::showMessageBoxAsync(
            juce::MessageBoxIconType::InfoIcon,
            "Report Exported",
            "Render verification report saved to:\n" + reportFile.getFullPathName());
    });
}

void AIAutoPanAudioProcessorEditor::confirmLinkedUndo(bool redo)
{
    if (linkedUndoConfirmationOpen)
        return;
    linkedUndoConfirmationOpen = true;
    const auto action = redo ? juce::String("Redo") : juce::String("Undo");
    const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
        juce::MessageBoxIconType::WarningIcon, action + " Linked Snapshots?",
        "Each linked instance restores its own latest snapshot, which may not belong to the same mix. "
        "This can overwrite later changes or automation. Check Last Linked Undo/Redo Delivery afterward; "
        "a response does not prove that snapshots belong to the same mix. "
        "Save a project backup before continuing.",
        action + " Linked Snapshots", "Cancel", this);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    juce::AlertWindow::showAsync(options, [safeThis, redo](int result) {
        if (safeThis == nullptr)
            return;
        safeThis->linkedUndoConfirmationOpen = false;
        if (result != 1)
            return;
        const bool sent = redo ? safeThis->audioProcessor.redoLastMixAction()
                               : safeThis->audioProcessor.undoLastMixAction();
        if (!sent)
            juce::AlertWindow::showMessageBoxAsync(
                juce::MessageBoxIconType::WarningIcon, "Linked Undo/Redo Not Sent",
                "The linked command could not be sent. This instance's local snapshot was not restored. "
                "Check linked-track synchronization before retrying.");
    });
}

void AIAutoPanAudioProcessorEditor::confirmProposalHistory(bool redo)
{
    if (linkedUndoConfirmationOpen)
        return;
    linkedUndoConfirmationOpen = true;
    const auto action = redo ? juce::String("Redo") : juce::String("Undo");
    const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
        juce::MessageBoxIconType::WarningIcon, action + " Last Track Proposal?",
        "Only accepting tracks with a matching guarded snapshot can restore it. Tracks respond independently; "
        "this is not an atomic rollback and automation or edits can race with the restore. "
        "Save a backup and inspect Proposal Undo/Redo Delivery afterward.",
        action, "Cancel", this);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    juce::AlertWindow::showAsync(options, [safeThis, redo](int result) {
        if (safeThis == nullptr)
            return;
        safeThis->linkedUndoConfirmationOpen = false;
        if (result != 1)
            return;
        if (!safeThis->audioProcessor.sendProposalHistory(redo))
            juce::AlertWindow::showMessageBoxAsync(
                juce::MessageBoxIconType::WarningIcon, "Proposal Undo/Redo Not Sent",
                "The last proposal may have been superseded, delivery or a previous history action may still "
                "be unconfirmed, or no eligible matching snapshots remain. Nothing was sent.");
    });
}

void AIAutoPanAudioProcessorEditor::confirmStopWaitingForProposalHistory()
{
    if (linkedUndoConfirmationOpen)
        return;
    linkedUndoConfirmationOpen = true;
    const auto epoch = audioProcessor.getLastProposalHistoryEpoch();
    const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
        juce::MessageBoxIconType::WarningIcon, "Stop Waiting for Proposal Undo/Redo?",
        "Unconfirmed tracks will be excluded from subsequent history actions for this proposal. Their outcomes remain unknown: "
        "a restore already in progress may still finish after you stop waiting. This does not undo or cancel it. "
        "Save a backup and inspect every affected track before continuing.",
        "Stop Waiting", "Cancel", this);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    juce::AlertWindow::showAsync(options, [safeThis, epoch](int result) {
        if (safeThis == nullptr)
            return;
        safeThis->linkedUndoConfirmationOpen = false;
        if (result != 1)
            return;
        if (!safeThis->audioProcessor.stopWaitingForProposalHistory(epoch))
            juce::AlertWindow::showMessageBoxAsync(
                juce::MessageBoxIconType::WarningIcon, "Nothing Changed",
                "There are no pending replies for this command, the command was superseded, or synchronization failed.");
    });
}

void AIAutoPanAudioProcessorEditor::confirmStopWaitingForMixDelivery()
{
    if (linkedUndoConfirmationOpen)
        return;
    const auto epoch = audioProcessor.getLastMixDeliveryEpoch();
    if (epoch == 0)
    {
        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
            "Nothing to Stop", "No track proposal has been sent from this instance.");
        return;
    }
    linkedUndoConfirmationOpen = true;
    const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
        juce::MessageBoxIconType::WarningIcon, "Stop Waiting for Track Delivery?",
        "Unanswered tracks will be marked unconfirmed and excluded from proposal Undo/Redo. "
        "An undelivered command will not be sent again, but a track may already have received it and may still apply it. "
        "Its outcome is unknown. Save a backup and inspect each affected track before continuing.",
        "Stop Waiting", "Cancel", this);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    juce::AlertWindow::showAsync(options, [safeThis, epoch](int result) {
        if (safeThis == nullptr)
            return;
        safeThis->linkedUndoConfirmationOpen = false;
        if (result == 1 && !safeThis->audioProcessor.stopWaitingForMixDelivery(epoch))
            juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                "Nothing Changed", "There are no pending replies for this proposal, it was superseded, or synchronization failed.");
    });
}

void AIAutoPanAudioProcessorEditor::editSectionTimeline(const juce::String& initialText, bool useInitialText)
{
    if (sectionTimelineWindow != nullptr)
        return;
    auto timeline = audioProcessor.getSectionTimeline();
    if (timeline.count == 0)
        timeline = audioProcessor.getDetectedSectionTimeline();
    juce::String rows;
    for (uint32_t i = 0; i < timeline.count; ++i)
    {
        const auto& section = timeline.sections[i];
        rows << juce::String(section.startPpq, 3) << ", " << juce::String(section.endPpq, 3)
             << ", " << (section.scene == 0 ? "Drop" : section.scene == 1 ? "Breakdown" : "Buildup");
        if (std::abs(section.lufsOffsetDb) > 0.05f)
            rows << ", " << juce::String(section.lufsOffsetDb, 1);
        rows << "\n";
    }
    if (useInitialText)
        rows = initialText;
    const auto interrupted = audioProcessor.wasSectionTimelineCaptureInterrupted();
    const auto invalidState = audioProcessor.hasInvalidSectionTimelineState();
    sectionTimelineWindow = std::make_unique<juce::AlertWindow>(
        "Edit Section Timeline",
        "After analyzing on the master, detected boundaries can be edited below. Enter one section per line: "
        "start beat, end beat, Drop/Breakdown/Buildup. Beats are DAW PPQ "
        "(quarter notes, starting at 0); ranges must be ordered and not overlap. "
        "Sync affects all linked instances. Manual Scene Selection overrides the timeline, and "
        "Section Scene Morph must be enabled. Missing transport position or gaps use automatic detection. "
        "Timeline scenes update at audio-block boundaries when a render snapshot and host position are available; "
        "they are not sample-accurate. Offline rendering freezes the latest prepared snapshot. "
        "Sync and check every linked track before rendering; use DAW automation if a snapshot or host position is unavailable."
        + juce::String(interrupted ? "\nDetection stopped at a seek, long gap, or section limit; the list is partial." : "")
        + juce::String(invalidState ? "\nA saved or received timeline was invalid and has been disabled." : "")
        + juce::String(audioProcessor.hasInvalidSectionTrimState()
            ? "\nInvalid saved section trims were reset or limited; review the section settings before rendering." : "")
        + juce::String(timeline.enabled && !audioProcessor.isSectionRenderReady()
            ? "\nThis instance has no prepared render snapshot yet; allow analysis to update before rendering." : ""),
        juce::MessageBoxIconType::WarningIcon);
    sectionTimelineWindow->addTextEditor("sections", rows, "Start beat, end beat, scene");
    if (auto* editor = sectionTimelineWindow->getTextEditor("sections"))
    {
        editor->setMultiLine(true);
        editor->setReturnKeyStartsNewLine(true);
        editor->setSize(420, 180);
    }
    sectionTimelineWindow->addComboBox("template",
        juce::StringArray { "Templates & JSON...", "EDM 16/16/32 Drop", "Pop Verse-Chorus", "Export Timeline JSON...", "Import Timeline JSON..." },
        "Quick presets / JSON:");
    if (auto* cb = sectionTimelineWindow->getComboBoxComponent("template"))
    {
        juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeCbThis(this);
        cb->onChange = [safeCbThis, cb]() {
            if (safeCbThis == nullptr || safeCbThis->sectionTimelineWindow == nullptr)
                return;
            const int idx = cb->getSelectedItemIndex();
            cb->setSelectedItemIndex(0, juce::dontSendNotification);
            auto* ed = safeCbThis->sectionTimelineWindow->getTextEditor("sections");
            if (ed == nullptr)
                return;
            if (idx == 1)
            {
                ed->setText("0, 64, Breakdown, -1.5\n64, 128, Buildup, -0.5\n128, 256, Drop, 1.0\n256, 320, Breakdown, -1.5\n", false);
            }
            else if (idx == 2)
            {
                ed->setText("0, 32, Breakdown, -1.0\n32, 64, Buildup, 0.0\n64, 128, Drop, 0.5\n128, 160, Breakdown, -1.0\n160, 224, Drop, 0.8\n", false);
            }
            else if (idx == 3)
            {
                const auto text = ed->getText();
                safeCbThis->fileChooser = std::make_unique<juce::FileChooser>(
                    "Export Section Timeline JSON",
                    juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("section_timeline.json"),
                    "*.json");
                safeCbThis->fileChooser->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles,
                    [text](const juce::FileChooser& fc) {
                        auto f = fc.getResult();
                        if (f == juce::File{})
                            return;
                        if (!f.hasFileExtension(".json"))
                            f = f.withFileExtension(".json");
                        auto* obj = new juce::DynamicObject();
                        obj->setProperty("schemaVersion", 1);
                        obj->setProperty("sectionsText", text);
                        f.replaceWithText(juce::JSON::toString(juce::var(obj), true));
                    });
            }
            else if (idx == 4)
            {
                safeCbThis->fileChooser = std::make_unique<juce::FileChooser>(
                    "Import Section Timeline JSON",
                    juce::File::getSpecialLocation(juce::File::userDocumentsDirectory),
                    "*.json");
                safeCbThis->fileChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                    [safeCbThis](const juce::FileChooser& fc) {
                        if (safeCbThis == nullptr || safeCbThis->sectionTimelineWindow == nullptr)
                            return;
                        const auto f = fc.getResult();
                        if (!f.existsAsFile())
                            return;
                        const auto parsed = juce::JSON::parse(f.loadFileAsString());
                        if (auto* obj = parsed.getDynamicObject())
                        {
                            const auto txt = obj->getProperty("sectionsText").toString();
                            if (txt.isNotEmpty())
                                if (auto* targetEd = safeCbThis->sectionTimelineWindow->getTextEditor("sections"))
                                    targetEd->setText(txt, false);
                        }
                    });
            }
        };
    }
    sectionTimelineWindow->addButton("Sync Timeline", 1);
    sectionTimelineWindow->addButton("Disable Timeline", 2);
    sectionTimelineWindow->addButton("Cancel", 0);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    sectionTimelineWindow->enterModalState(true, juce::ModalCallbackFunction::create([safeThis](int selection) {
        if (safeThis == nullptr || safeThis->sectionTimelineWindow == nullptr)
            return;
        const auto text = safeThis->sectionTimelineWindow->getTextEditorContents("sections");
        juce::MessageManager::callAsync([safeThis, selection, text]() {
            if (safeThis == nullptr)
                return;
            safeThis->sectionTimelineWindow.reset();
            if (selection != 1 && selection != 2)
                return;
            aiautopan::SectionTimeline proposed;
            if (selection == 1)
            {
                juce::StringArray lines;
                lines.addLines(text);
                bool valid = true;
                for (auto line : lines)
                {
                    if (line.trim().isEmpty())
                        continue;
                    juce::StringArray fields;
                    fields.addTokens(line, ",", "");
                    float start = 0.0f, end = 0.0f, lufsOffset = 0.0f;
                    if ((fields.size() != 3 && fields.size() != 4) || proposed.count >= aiautopan::kMaxTimelineSections
                        || !parseFiniteNumber(fields[0], start) || !parseFiniteNumber(fields[1], end)
                        || (fields.size() == 4 && !parseFiniteNumber(fields[3], lufsOffset)))
                    {
                        valid = false;
                        break;
                    }
                    const auto name = fields[2].trim().toLowerCase();
                    const int scene = name == "drop" ? 0 : name == "breakdown" ? 1 : name == "buildup" ? 2 : -1;
                    proposed.sections[proposed.count++] = { start, end, scene, std::clamp(lufsOffset, -6.0f, 3.0f) };
                }
                proposed.enabled = true;
                if (!valid || !aiautopan::isValidSectionTimeline(proposed))
                {
                    const auto options = juce::MessageBoxOptions()
                        .withIconType(juce::MessageBoxIconType::WarningIcon)
                        .withTitle("Invalid Section Timeline")
                        .withMessage("Enter 1 to 64 ordered, non-overlapping ranges with finite nonnegative beat "
                                     "positions and a valid scene. Nothing was changed.")
                        .withButton("Edit Again")
                        .withButton("Cancel")
                        .withAssociatedComponent(safeThis.getComponent());
                    juce::AlertWindow::showAsync(options, [safeThis, text](int selected) {
                        if (safeThis != nullptr && selected == 1)
                            safeThis->editSectionTimeline(text, true);
                    });
                    return;
                }
            }
            if (!safeThis->audioProcessor.publishSectionTimeline(proposed))
            {
                const auto options = juce::MessageBoxOptions()
                    .withIconType(juce::MessageBoxIconType::WarningIcon)
                    .withTitle("Section Timeline Not Sent")
                    .withMessage("The timeline could not be synchronized. Nothing was changed locally; "
                                 "check linked-track synchronization and retry.")
                    .withButton("Edit Again")
                    .withButton("Cancel")
                    .withAssociatedComponent(safeThis.getComponent());
                juce::AlertWindow::showAsync(options, [safeThis, text](int selected) {
                    if (safeThis != nullptr && selected == 1)
                        safeThis->editSectionTimeline(text, true);
                });
            }
            else
                juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::InfoIcon,
                    "Section Timeline Sent", "The timeline command was sent. Linked instances update asynchronously; "
                    "delivery is not confirmed. Verify their settings before relying on it.");
        });
    }), false);
}

void AIAutoPanAudioProcessorEditor::startOrReviewMasterMix()
{
    if (audioProcessor.getUIStateSnapshot().isMasterListening)
    {
        audioProcessor.toggleMasterListenAndMix();
        return;
    }
    if (audioProcessor.hasPendingWholeSongReview())
    {
        showPendingWholeSongReviewDialog();
        return;
    }
    audioProcessor.toggleMasterListenAndMix();
}

void AIAutoPanAudioProcessorEditor::showPendingWholeSongReviewDialog()
{
    if (!audioProcessor.hasPendingWholeSongReview())
        return;

    mixReviewOverlay.refresh();
    mixReviewOverlay.setBounds(getLocalBounds());
    mixReviewOverlay.setVisible(true);
    mixReviewOverlay.toFront(true);
    mixReviewOverlay.focusTrackList();
}

void AIAutoPanAudioProcessorEditor::toggleStandaloneRecordWav()
{
    if (cachedSnapshot.standaloneRecording)
    {
        audioProcessor.stopStandaloneRecordWav();
        return;
    }

    const auto defaultRec = juce::File::getSpecialLocation(juce::File::userMusicDirectory)
                                .getChildFile("Smartass_Processed_Capture.wav");
    fileChooser = std::make_unique<juce::FileChooser>(
        "Record Processed Stereo Output to 24-Bit WAV",
        defaultRec,
        "*.wav");
    auto chooserFlags = juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles;
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr)
            return;
        auto outWav = fc.getResult();
        if (outWav == juce::File{})
            return;
        if (!outWav.hasFileExtension(".wav"))
            outWav = outWav.withFileExtension(".wav");
        const auto start = [safeThis, outWav](bool replaceExisting) {
            if (safeThis != nullptr && !safeThis->audioProcessor.startStandaloneRecordWav(outWav, replaceExisting))
                juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                    "Could Not Start Recording",
                    "Choose a writable output WAV that is not the currently loaded source.");
        };
        if (!outWav.exists())
            start(false);
        else
        {
            const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
                juce::MessageBoxIconType::WarningIcon, "Replace Existing Recording?",
                "Replace \"" + outWav.getFileName() + "\"? Its existing contents will be lost.",
                "Replace", "Cancel", safeThis.getComponent());
            juce::AlertWindow::showAsync(options, [start](int selection) {
                if (selection == 1)
                    start(true);
            });
        }
    });
}

void AIAutoPanAudioProcessorEditor::runBatchStemRenderWithSaveDialog(std::vector<juce::File> stemFiles)
{
    if (stemFiles.empty())
        return;

    const auto savedPrefs = audioProcessor.getBatchExportPrefs();
    aiautopan::ui::BatchStemInspectorDialog::InitialOptions initOpts;
    initOpts.formatId = savedPrefs.formatId;
    initOpts.exportStems = savedPrefs.exportStems;
    initOpts.exportVariants = savedPrefs.exportVariants;
    initOpts.tailPadding = savedPrefs.tailPadding;
    initOpts.codecPreview = savedPrefs.codecPreview;
    initOpts.exportJson = savedPrefs.exportJson;

    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    auto* inspector = new aiautopan::ui::BatchStemInspectorDialog(
        stemFiles,
        [safeThis](aiautopan::ui::BatchStemInspectorDialog::LaunchConfig cfg) {
            if (safeThis == nullptr || cfg.selectedStems.empty())
                return;

            auto prefsToSave = safeThis->audioProcessor.getBatchExportPrefs();
            prefsToSave.formatId = static_cast<int>(cfg.format) + 1;
            prefsToSave.exportStems = cfg.exportIndividualStems;
            prefsToSave.exportVariants = cfg.exportMixVariants;
            prefsToSave.tailPadding = cfg.exportTailSeconds > 0.5f;
            prefsToSave.codecPreview = cfg.auditionCodecPreview;
            prefsToSave.exportJson = cfg.exportJsonReport;
            safeThis->audioProcessor.setBatchExportPrefs(prefsToSave);

            aiautopan::BatchRenderOptions opts;
            opts.genre = static_cast<aiautopan::GenreProfile>(std::clamp(
                static_cast<int>(safeThis->audioProcessor.getAPVTS().getRawParameterValue("genre")->load()),
                0, static_cast<int>(aiautopan::GenreProfile::Count) - 1));
            opts.loudnessTarget = static_cast<aiautopan::LoudnessTarget>(std::clamp(
                static_cast<int>(safeThis->audioProcessor.getAPVTS().getRawParameterValue("lufsTarget")->load()),
                0, static_cast<int>(aiautopan::LoudnessTarget::Count) - 1));
            opts.linearPhaseMaster = safeThis->audioProcessor.getAPVTS().getRawParameterValue("linearPhaseMaster")->load() > 0.5f;
            opts.refMatchPercent = safeThis->audioProcessor.getAPVTS().getRawParameterValue("refMatchAmount")->load() * 0.01f;
            opts.closedLoopPasses = 1;
            opts.format = cfg.format;
            opts.exportIndividualStems = cfg.exportIndividualStems;
            opts.exportMixVariants = cfg.exportMixVariants;
            opts.exportJsonReport = cfg.exportJsonReport;
            opts.exportTailSeconds = cfg.exportTailSeconds;
            opts.normalizeExactLufs = true;
            opts.tpdfDither = true;
            if (!cfg.neuralStemModelPath.empty())
            {
                safeThis->audioProcessor.setCustomNeuralStemModelPath(juce::String(cfg.neuralStemModelPath));
                opts.neuralStemModelPath = cfg.neuralStemModelPath;
            }
            else
            {
                const auto exeDir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
                const auto modelFile = exeDir.getChildFile("Models").getChildFile("htdemucs_4stems.onnx");
                if (modelFile.existsAsFile())
                    opts.neuralStemModelPath = modelFile.getFullPathName().toStdString();
            }

            const juce::String ext = (opts.format == aiautopan::BatchOutputFormat::Flac24) ? ".flac" : ".wav";
            const auto savedOutDir = juce::File(safeThis->audioProcessor.getBatchExportPrefs().lastOutputDir);
            const auto baseOutDir = savedOutDir.isDirectory() ? savedOutDir : cfg.selectedStems.front().getParentDirectory();
            const auto defaultOut = baseOutDir.getChildFile("Smartass_AI_Master" + ext);
            safeThis->fileChooser = std::make_unique<juce::FileChooser>(
                "Save Offline AI Mix & Master (" + ext.toUpperCase() + ")",
                defaultOut,
                "*" + ext);

            auto chooserFlags = juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles;
            const bool wantCodecPreview = cfg.auditionCodecPreview;
            safeThis->fileChooser->launchAsync(chooserFlags, [safeThis, sList = std::move(cfg.selectedStems), opts, ext, wantCodecPreview](const juce::FileChooser& fc) {
                if (safeThis == nullptr)
                    return;
                auto outFile = fc.getResult();
                if (outFile == juce::File{})
                    return;
                if (!outFile.hasFileExtension(ext))
                    outFile = outFile.withFileExtension(ext);

                auto dirPrefs = safeThis->audioProcessor.getBatchExportPrefs();
                dirPrefs.lastOutputDir = outFile.getParentDirectory().getFullPathName();
                safeThis->audioProcessor.setBatchExportPrefs(dirPrefs);

                safeThis->pendingBatchCodecAuditionFile = wantCodecPreview ? outFile : juce::File();
                safeThis->audioProcessor.startBatchStemRenderAsync(sList, outFile, opts);
                safeThis->batchProgressOverlay.setBounds(safeThis->getLocalBounds());
                safeThis->batchProgressOverlay.setVisible(true);
                safeThis->batchProgressOverlay.toFront(true);
            });
        },
        audioProcessor.getCustomNeuralStemModelPath().toStdString(),
        initOpts);

    juce::DialogWindow::LaunchOptions lo;
    lo.dialogTitle = "Smartass VST - Offline Batch Stem Inspector";
    lo.dialogBackgroundColour = juce::Colour(0xFF0F172A);
    lo.content.setOwned(inspector);
    lo.componentToCentreAround = this;
    lo.escapeKeyTriggersCloseButton = true;
    lo.useNativeTitleBar = true;
    lo.resizable = true;
    lo.launchAsync();
}

void AIAutoPanAudioProcessorEditor::mouseDown(const juce::MouseEvent& e)
{
    draggingEqBand = -1;
    const auto pt = e.position;
    if (!standaloneKeyTempoRect.isEmpty() && standaloneKeyTempoRect.toFloat().expanded(2.0f).contains(pt))
    {
        juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
        auto* aw = new juce::AlertWindow("Song Key & Tempo Pin",
            "Pin a manual BPM and musical key root, or reset to automatic detection.",
            juce::MessageBoxIconType::NoIcon);
        const float curBpm = audioProcessor.getPinnedBpm();
        aw->addTextEditor("bpm", curBpm >= 40.0f ? juce::String(curBpm, 1) : "120", "BPM (40-240, or 0 for Auto):");
        juce::StringArray keyChoices { "Auto", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
        aw->addComboBox("key", keyChoices, "Musical Key Root:");
        if (auto* cb = aw->getComboBoxComponent("key"))
            cb->setSelectedItemIndex(std::clamp(audioProcessor.getPinnedKeyRoot() + 1, 0, 12), juce::dontSendNotification);
        aw->addButton("Pin Override", 1, juce::KeyPress(juce::KeyPress::returnKey));
        aw->addButton("Reset Auto", 2);
        aw->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));
        aw->enterModalState(true, juce::ModalCallbackFunction::create([safeThis, aw](int res) {
            std::unique_ptr<juce::AlertWindow> cleanup(aw);
            if (safeThis == nullptr || res == 0)
                return;
            if (res == 2)
            {
                safeThis->audioProcessor.setKeyTempoOverride(false, 0.0f, -1);
                return;
            }
            const float bpm = aw->getTextEditorContents("bpm").getFloatValue();
            int keyRoot = -1;
            if (auto* cb = aw->getComboBoxComponent("key"))
                keyRoot = cb->getSelectedItemIndex() - 1;
            safeThis->audioProcessor.setKeyTempoOverride(true, bpm, keyRoot);
        }), true);
        return;
    }

    if (lastSpecRect.isEmpty())
        return;
    if (lastSpecRect.expanded(8.0f).contains(pt))
    {
        const float midY = lastSpecRect.getCentreY();
        int bestBand = -1;
        float bestDist = 14.0f;
        for (int k = 0; k < 6; ++k)
        {
            const float fx = lastSpecRect.getX() + 10.0f + (lastSpecRect.getWidth() - 20.0f) * (static_cast<float>(k) / 5.0f);
            const float db = std::clamp(cachedSnapshot.aiEq6Db[static_cast<size_t>(k)], -6.0f, 6.0f);
            const float fy = midY - (db / 6.0f) * (lastSpecRect.getHeight() * 0.42f);
            const float dist = std::hypot(pt.x - fx, pt.y - fy);
            if (dist < bestDist)
            {
                bestDist = dist;
                bestBand = k;
            }
        }
        if (bestBand >= 0)
        {
            draggingEqBand = bestBand;
            dragStartMouseY = pt.y;
            dragStartOffsetDb = audioProcessor.getUserEq6OffsetDb(bestBand);
        }
        else if (e.mods.isRightButtonDown() || e.mods.isShiftDown() || pt.y <= lastSpecRect.getY() + 20.0f)
        {
            const int band24 = aiautopan::ui::band24IndexForX(lastSpecRect, pt.x);
            if (band24 >= 0)
            {
                const bool excluded = audioProcessor.toggleSurgicalBandExclusion(band24);
                const float hz = aiautopan::kBand24CenterHz[static_cast<size_t>(band24)];
                activeHoverCoachLine = juce::String(excluded ? "Pinned Surgical Band (Protected): "
                                                             : "Unpinned Surgical Band: ")
                                     + juce::String(static_cast<int>(std::round(hz))) + " Hz";
                repaint();
            }
        }
    }
}

void AIAutoPanAudioProcessorEditor::mouseDrag(const juce::MouseEvent& e)
{
    if (draggingEqBand >= 0 && lastSpecRect.getHeight() > 10.0f)
    {
        const float dy = dragStartMouseY - e.position.y;
        const float deltaDb = (dy / (lastSpecRect.getHeight() * 0.42f)) * 6.0f;
        const float nextOff = std::clamp(dragStartOffsetDb + deltaDb, -6.0f, 6.0f);
        audioProcessor.setUserEq6OffsetDb(draggingEqBand, nextOff);
        static constexpr const char* kBandHz[6] = { "65 Hz", "160 Hz", "400 Hz", "1.2 kHz", "3.5 kHz", "9.5 kHz" };
        activeHoverCoachLine = juce::String("Manual Pocket EQ Trim @ ") + kBandHz[draggingEqBand] + ": "
                             + (nextOff >= 0.0f ? "+" : "") + juce::String(nextOff, 1)
                             + " dB (Double-click spectrum to reset to pure AI)";
        repaint();
    }
}

void AIAutoPanAudioProcessorEditor::mouseUp(const juce::MouseEvent&)
{
    draggingEqBand = -1;
}

void AIAutoPanAudioProcessorEditor::mouseDoubleClick(const juce::MouseEvent& e)
{
    if (!lastSpecRect.isEmpty() && lastSpecRect.expanded(6.0f).contains(e.position))
    {
        audioProcessor.resetUserEq6Offsets();
        activeHoverCoachLine = "Reset all 6 Pocket EQ bands back to 0.0 dB pure AI curve";
        repaint();
    }
}

juce::String AIAutoPanAudioProcessorEditor::buildHoverCoachText(const juce::Component* hovered) const
{
    if (hovered == nullptr)
        return {};

    auto match = [hovered](const juce::Component& c) noexcept {
        return hovered == &c || c.isParentOf(hovered);
    };
    auto tr = [this](const char* en, const char* kaUtf8) -> juce::String {
        return coachGeorgian ? juce::String::fromUTF8(kaUtf8) : juce::String(en);
    };

    if (match(masterMixAllButton))
        return tr("Step 1: Analyze the song. Review the staged proposal, apply selected tracks, then use Pre/Post AutoMix A/B.",
                  "ნაბიჯი 1: გააანალიზეთ სიმღერა. გადახედეთ შეთავაზებას, გამოიყენეთ არჩეული ტრეკები და შეადარეთ Pre/Post AutoMix A/B.");
    if (match(mixIntentBox))
        return tr("Mix Goal: Sets the character of the next AutoMix proposal. Re-solve to preview the change.",
                  "მიქსის მიზანი: განსაზღვრავს შემდეგი AutoMix შეთავაზების ხასიათს. ცვლილების სანახავად ხელახლა გაუშვით ოპტიმიზაცია.");
    if (match(proposalProfileBox))
        return "Proposal profile affects the next whole-song solve, not a proposal already staged for review.";
    if (match(verifyRenderButton))
        return renderVerificationInProgress
            ? "A render analysis is already running."
            : "Verify a completed render for measured loudness, peak and other technical checks.";
    if (match(deltaButton))
        return tr("Delta Listen [Ctrl+D]: Solos the exact mud, harshness & surgical unmasking cuts AI is removing",
                  "Delta Listen [Ctrl+D]: გაგონებთ ზუსტად იმ სიხშირეებსა და ხარვეზებს, რომლებსაც AI აშორებს");
    if (match(autoMixAbButton))
        return "Mix A/B: Switch the active pre/post state. Pre gain matching is estimated from proposed track gains, not measured output loudness; confirm levels by ear or with a meter.";
    if (match(autoMixPreferenceButton))
        return blindAutoMixAb
            ? "Record your preference for the active A/B version. Level matching is estimated from proposed gains, not measured output loudness. The identity mapping is randomized and hidden; ratings stay in this project and no audio is uploaded."
            : "Record your preference for the active Pre/Post AutoMix version. Level matching is estimated from proposed gains, not measured output loudness. Stored in this project; no audio is uploaded.";
    if (match(masterSummaryButton) || match(tabSummaryBtn))
        return tr("Master Bus AI Summary: Dedicated page showing every linked plugin's live state, sound redactions & applied processing",
                  "მასტერ-ბასის AI შეჯამება: ყველა დაკავშირებული პლაგინის მდგომარეობა, ხმის კორექცია და გამოყენებული ეფექტები");
    if (match(remoteMixerButton))
        return tr("Remote Mixer: Control Role, Priority, Pan & Gain for every linked DAW track in one window",
                  "Remote Mixer: მართეთ ყველა დაკავშირებული DAW ტრეკის როლი, პანორამა და ხმა ერთი ფანჯრიდან");
    if (match(loadRefButton))
        return tr("Reference A/B [Ctrl+L]: Load a pro song or audition it loudness-matched against your live mix",
                  "Reference A/B [Ctrl+L]: ჩატვირთეთ რეფერენს ტრეკი და შეადარეთ თქვენს მიქსს თანაბარ ხმაზე");
    if (match(undoMixButton))
        return "Linked Undo/Redo [Ctrl+Z / Ctrl+Y]: Each instance restores its own latest snapshot; later edits can be overwritten and delivery is not confirmed.";
    if (match(autoFixButton))
        return tr("Fix My Mix: Instant self-healing pass for phase issues, mud, harsh resonances & masking",
                  "Fix My Mix: მყისიერად ასწორებს ფაზის, სიხშირული გადაფარვისა და რეზონანსების პრობლემებს");
    if (match(unmaskSlider))
        return tr("AI Unmask EQ: 24-band (1/3-octave) surgical dynamic unmasking for Hero vocals & kick",
                  "AI Unmask EQ: 24-ზოლიანი დინამიკური სიხშირული გასუფთავება ვოკალისა და ქიქის გამოსაკვეთად")
               + " (" + juce::String(unmaskSlider.getValue(), 0) + "%)";
    if (match(spreadSlider))
        return tr("Stereo Spread: Multi-track anti-masking L/R soundstage separation",
                  "Stereo Spread: მრავალტრეკიანი სტერეო განლაგების სიგანე")
               + " (" + juce::String(spreadSlider.getValue(), 0) + "%)";
    if (match(sidechainSlider))
        return tr("24-Band Spectral AI Sidechain: 1/3-octave priority dynamic unmasking across all stems (zero routing)",
                  "24-ზოლიანი AI საიდჩეინი: 1/3-ოქტავური დინამიკური სიხშირული გამოთავისუფლება ტრეკებს შორის")
               + " (" + juce::String(sidechainSlider.getValue(), 0) + "%)";
    if (match(monitorBox))
        return tr("Translation Monitor: Preview Studio/Club/Phone/Car/Earbuds post-limiter (auto-bypassed offline!)",
                  "მონიტორინგის რეჟიმი: შეამოწმეთ ჟღერადობა ტელეფონსა და კლუბში (ექსპორტისას ითიშება)")
               + "";
    if (match(deHarshSlider))
        return tr("AI De-Harsh: Dynamic parabolic resonance tamer (200 Hz - 6.5 kHz)",
                  "AI De-Harsh: უხეში რეზონანსების დინამიკური დამრბილებელი")
               + " (" + juce::String(deHarshSlider.getValue(), 0) + "%)";
    if (match(mixStyleBox))
        return tr("Mix Style: Clean Transparent (zero-color precision) vs Analog Console (Neve/SSL/Studer glue)",
                  "მიქსის სტილი: სუფთა ციფრული სიზუსტე ან ანალოგური კონსოლის სითბო")
               + " (" + mixStyleBox.getText() + ")";
    if (match(vocalForwardSlider))
        return tr("Vocal Forwardness: Global AI AutoMix lead/vocal balance trim (-4 to +4 dB)",
                  "ვოკალის სიახლოვე: AI AutoMix-ის ვოკალის/ლიდის გლობალური ბალანსი (-4..+4 dB)")
               + " (" + juce::String(vocalForwardSlider.getValue(), 1) + " dB)";
    if (match(lowEndWeightSlider))
        return tr("Low-End Weight: Global AI AutoMix sub & kick foundation balance (-4 to +4 dB)",
                  "დაბალი სიხშირის სიმძლავრე: ქიქის და საბ-ბასის გლობალური ბალანსი (-4..+4 dB)")
               + " (" + juce::String(lowEndWeightSlider.getValue(), 1) + " dB)";
    if (match(sectionLevelStrengthSlider))
        return tr("Section Evening: how firmly AutoMix evens out measured loudness swings between Drop / Breakdown / Buildup (100% = default, 0% = off)",
                  "სექციების გათანაბრება: რამდენად მკაცრად არეგულირებს AutoMix სექციებს შორის ხმის სიძლიერის სხვაობას (100% = ნაგულისხმევი, 0% = გამორთული)")
               + " (" + juce::String(sectionLevelStrengthSlider.getValue(), 0) + "%)";
    if (match(sectionLevelToleranceSlider))
        return tr("Section Tolerance: loudness swings smaller than this are left natural, so quiet breakdowns stay quiet (0-6 dB)",
                  "სექციის ტოლერანტობა: ამაზე მცირე სიძლიერის სხვაობა უცვლელი რჩება, რომ ჩუმი ნაწილები ჩუმად დარჩეს (0-6 dB)")
               + " (" + juce::String(sectionLevelToleranceSlider.getValue(), 1) + " dB)";
    if (match(linPhaseChToggle))
        return tr("65-Tap Custom Linear-Phase Channel FIR EQ (zero phase-shift curve)",
                  "65-ტაპიანი ხაზოვან-ფაზური არხის FIR ეკვალაიზერი (ფაზის დამახინჯების გარეშე)");
    if (match(lookaheadDynToggle))
        return tr("3 ms Zero-Overshoot Lookahead Dynamics for clean punchy compression",
                  "3 მწმ წინმსწრები დინამიკა (Lookahead) რბილი და ზუსტი კომპრესიისთვის");
    if (match(secMorphToggle))
        return tr("Per-Section AI Scene Morphing: Automatic Drop / Breakdown / Buildup trim automation",
                  "სექციების ავტო-მორფინგი: Drop, Breakdown და Buildup ავტომატური ბალანსი");
    if (match(stemRemixToggle) || match(stemSoloBox))
        return tr("10-Stem AI Rescue: Real-time LR4 + 3-band HPR stem separator & re-balancer for mixed audio",
                  "10-Stem AI Rescue: რეალურ დროში 10 სტემად დაშლა და ბალანსის აღდგენა");
    if (match(mixSlider))
        return tr("Parallel Mix: All-pass phase-coherent Dry/Wet blend (0% phase cancellation)",
                  "Parallel Mix: ფაზურად გასწორებული Dry/Wet შერევა ფაზური დანაკარგის გარეშე")
               + " (" + juce::String(mixSlider.getValue(), 0) + "%)";
    if (match(radar))
        return tr("3D Soundstage Radar: Drag your track dot to pan manually, or click another track to inspect clashes",
                  "3D Soundstage Radar: გადაადგილეთ წერტილი პანორამისთვის ან დააწკაპუნეთ სხვა ტრეკს კონფლიქტის სანახავად");

    return {};
}

void AIAutoPanAudioProcessorEditor::showLicenseActivationDialog()
{
    licenseOverlay.statusLabel.setText("Paste your offline Ed25519 license key (SMRT1-...):", juce::dontSendNotification);
    licenseOverlay.statusLabel.setColour(juce::Label::textColourId, kTextPrimary);
    licenseOverlay.setBounds(getLocalBounds());
    licenseOverlay.setVisible(true);
    licenseOverlay.toFront(true);
    licenseOverlay.keyInput.grabKeyboardFocus();
}

void AIAutoPanAudioProcessorEditor::openRemoteMixerOverlay()
{
    remoteMixerOverlay.refreshTracks(cachedSnapshot.allTracks, cachedSnapshot.selfId);
    remoteMixerOverlay.setBounds(getLocalBounds());
    remoteMixerOverlay.setVisible(true);
    remoteMixerOverlay.toFront(true);
}

void AIAutoPanAudioProcessorEditor::showStudioScorecardDialog()
{
    const auto& sc = cachedSnapshot.scorecard;
    auto line = [](const char* label, bool ok) -> juce::String {
        return juce::String(ok ? "[PASS]  " : "[FIX]   ") + label + "\n";
    };
    juce::String msg;
    msg << "Overall Studio Release Grade:  " << sc.grade << "  (" << sc.passedCount << " / 6 Passed)\n"
        << "Mix Health Score:  " << cachedSnapshot.mixHealthScore << "%\n\n"
        << line("-6 dB Mixing Headroom Safe", sc.headroomSafe)
        << line("Vocal & Lead Clarity (Unmasked)", sc.vocalClarity)
        << line("Phone / Club Mono Compatibility", sc.monoSafe)
        << line("Tight, Mud-Free Low End", sc.bassTight)
        << line("Balanced Left / Right Stereo Image", sc.stereoBalanced)
        << line("Studio Dynamic Punch & Control", sc.dynamicPunch)
        << "\nStreaming Loudness Penalty:\n"
        << "  Spotify / YouTube (-14 LUFS):  " << juce::String(cachedSnapshot.spotifyPenaltyDb, 1) << " dB\n"
        << "  Apple Music (-16 LUFS):        " << juce::String(cachedSnapshot.applePenaltyDb, 1) << " dB\n";

    auto opts = juce::MessageBoxOptions::makeOptionsOkCancel(
        juce::MessageBoxIconType::InfoIcon,
        juce::String::fromUTF8("Smartass VST \xE2\x80\x94 Studio Release Scorecard"),
        msg,
        sc.passedCount < 6 ? "Fix All Below A+" : "Awesome!",
        "Close",
        this);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    juce::AlertWindow::showAsync(opts, [safeThis, needFix = (sc.passedCount < 6)](int res) {
        if (safeThis == nullptr)
            return;
        if (res == 1 && needFix)
            safeThis->audioProcessor.applyMixDoctorAutoFix();
    });
}

void AIAutoPanAudioProcessorEditor::showQuickStartGuideDialog()
{
    const int nTracks = static_cast<int>(cachedSnapshot.allTracks.size());
    juce::String msg;
    msg << "Get a Studio-Quality Mix in 3 Easy Steps (Zero Mixing Knowledge):\n\n"
        << "1. LINK YOUR TRACKS  (Currently linked: " << nTracks << " track" << (nTracks == 1 ? "" : "s") << ")\n"
        << "   Drop Smartass VST on your main tracks AND on your Master Bus.\n"
        << "   On the Master Bus, set Role to 'Master Bus (Conductor)'.\n\n"
        << "2. PICK YOUR TARGET SOUND\n"
        << "   Choose an Iconic Sound (Menu -> Iconic Sound Profiles) or a Studio Vibe\n"
        << "   (Festival, Radio Vox, Warm Analog, Wide Dreamy) — or drag & drop a reference song.\n\n"
        << "3. PRESS PLAY & CLICK 'AI Mix All'\n"
        << "   Let your whole song play while Smartass VST listens, then hit Stop to review.\n"
        << "   Review the track and master proposals, then choose Apply Mix to commit them.\n";

    auto opts = juce::MessageBoxOptions::makeOptionsOkCancel(
        juce::MessageBoxIconType::InfoIcon,
        juce::String::fromUTF8("Smartass VST \xE2\x80\x94 Quick-Start 3-Step Mix Guide"),
        msg,
        "Start AI Mix All Now",
        "Close",
        this);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    juce::AlertWindow::showAsync(opts, [safeThis](int res) {
        if (safeThis == nullptr)
            return;
        if (res == 1)
            safeThis->startOrReviewMasterMix();
    });
}

void AIAutoPanAudioProcessorEditor::showMasterMixOverviewDialog()
{
    juce::String msg;
    msg << "Linked Tracks: " << static_cast<int>(cachedSnapshot.allTracks.size())
        << "   |   Clip Watchdog: " << (cachedSnapshot.clippingTrackName.isEmpty()
            ? "ALL TRACKS CLEAN"
            : ("HOT INPUT TRIMMED (" + cachedSnapshot.clippingTrackName + ")"))
        << "   |   Low End: " << (cachedSnapshot.lowEndStatus.isEmpty() ? juce::String("n/a (link Kick + Bass)") : cachedSnapshot.lowEndStatus)
        << "   |   AI Mix: " << (cachedSnapshot.mixFrozen ? "FROZEN & LOCKED" : "LIVE")
        << "\n\n";

    for (const auto& t : cachedSnapshot.allTracks)
    {
        const auto& rp = aiautopan::getRoleProfile(t.role);
        const juce::String priTag = (t.userPriority == 1) ? "[HERO] " : (t.userPriority == 3 ? "[SUPP] " : "");
        const juce::String panStr = (t.role == aiautopan::InstrumentRole::MasterBus) ? "MSTR" : formatPanText(t.currentPan);
        const juce::String gainStr = (t.autoGainDb >= 0.0f ? "+" : "") + juce::String(t.autoGainDb, 1) + " dB";
        msg << "• " << priTag << juce::String(t.trackName).substring(0, 16)
            << "  (" << rp.shortName << ")   |   Pan: " << panStr
            << "   |   Gain: " << gainStr
            << "   |   " << juce::String(t.shortTermLufs, 1) << " LUFS\n";
    }

    auto opts = juce::MessageBoxOptions::makeOptionsOkCancel(
        juce::MessageBoxIconType::InfoIcon,
        juce::String::fromUTF8("Smartass VST \xE2\x80\x94 All-Tracks Master Mix Overview"),
        msg,
        "Run AI Mix All",
        "Close",
        this);
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    juce::AlertWindow::showAsync(opts, [safeThis](int res) {
        if (safeThis == nullptr)
            return;
        if (res == 1)
            safeThis->startOrReviewMasterMix();
    });
}

void AIAutoPanAudioProcessorEditor::showProblemSpotsDialog()
{
    const auto spots = audioProcessor.getProblemSpots();
    juce::String msg;
    if (spots.empty())
    {
        msg << "No problems logged yet.\n\nPress play in your DAW and let the song run - Smartass will stamp any issue it hears with the bar number where it happens.";
    }
    else
    {
        msg << "Possible issues during playback (bar numbers assume 4/4; use PPQ in other meters):\n\n";
        int shown = 0;
        for (const auto& s : spots)
        {
            if (++shown > 24)
            {
                msg << "... and " << static_cast<int>(spots.size()) - 24 << " more\n";
                break;
            }
            msg << "Bar " << s.bar << " (PPQ " << juce::String(s.ppq, 2) << ", "
                << aiautopan::getMixSectionName(s.section) << "):  " << s.issue << "\n";
        }
        msg << "\nChoose a fix scope below (Whole Mix or a specific Section) and click 'Apply Fix'.";
    }

    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    auto* aw = new juce::AlertWindow("Smartass VST - AI Problem-Spot Finder", msg, juce::MessageBoxIconType::InfoIcon);
    aw->addComboBox("scope",
        juce::StringArray { "Whole Mix (Mix Doctor)", "Drop Section", "Breakdown Section", "Buildup Section" },
        "Auto-Fix Scope:");
    aw->addButton("Apply Fix", 1, juce::KeyPress(juce::KeyPress::returnKey));
    aw->addButton("Clear List", 2);
    aw->addButton("Close", 0, juce::KeyPress(juce::KeyPress::escapeKey));
    aw->enterModalState(true, juce::ModalCallbackFunction::create([safeThis, aw](int res) {
        std::unique_ptr<juce::AlertWindow> cleanup(aw);
        if (safeThis == nullptr)
            return;
        if (res == 1)
        {
            int scopeIdx = 0;
            if (auto* cb = aw->getComboBoxComponent("scope"))
                scopeIdx = cb->getSelectedItemIndex();
            if (scopeIdx == 1)
                safeThis->audioProcessor.applyProblemSpotSectionRefinement(aiautopan::MixSection::Drop);
            else if (scopeIdx == 2)
                safeThis->audioProcessor.applyProblemSpotSectionRefinement(aiautopan::MixSection::Breakdown);
            else if (scopeIdx == 3)
                safeThis->audioProcessor.applyProblemSpotSectionRefinement(aiautopan::MixSection::Buildup);
            else
                safeThis->audioProcessor.applyMixDoctorAutoFix();
        }
        else if (res == 2)
        {
            safeThis->audioProcessor.clearProblemSpots();
        }
    }), true);
}

void AIAutoPanAudioProcessorEditor::openActionSearch()
{
    if (actionSearchWindow != nullptr)
        return;
    actionSearchWindow = std::make_unique<juce::AlertWindow>(
        "Search Actions", "Search menu actions by name or category.",
        juce::MessageBoxIconType::NoIcon);
    actionSearchWindow->addTextEditor("query", {}, "Search");
    actionSearchWindow->addButton("Search", 1, juce::KeyPress(juce::KeyPress::returnKey));
    actionSearchWindow->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));
    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
    actionSearchWindow->enterModalState(true, juce::ModalCallbackFunction::create([safeThis](int result) {
        if (safeThis == nullptr || safeThis->actionSearchWindow == nullptr)
            return;
        const auto query = safeThis->actionSearchWindow->getTextEditorContents("query").trim();
        juce::MessageManager::callAsync([safeThis, result, query] {
            if (safeThis == nullptr)
                return;
            safeThis->actionSearchWindow.reset();
            if (result == 1)
                safeThis->showPresetsAndMasterMenu(query);
        });
    }), false);
}

void AIAutoPanAudioProcessorEditor::showPresetsAndMasterMenu(const juce::String& search)
{
    juce::PopupMenu menu;
    juce::PopupMenu advancedMenu;
    juce::PopupMenu referenceMenu;
    if (cachedSnapshot.demoModeActive)
    {
        menu.addItem(99, "Buy Full Version Here (grouvya.site/#apps)");
        menu.addItem(98, "Activate Full License Key (SMRT1-...)");
        menu.addSeparator();
    }
    menu.addSectionHeader("Quick actions");
    menu.addItem(285, "Search Actions... [Ctrl+F]");
    menu.addItem(94, "Preset Browser - Search & Favorites [Ctrl+P]");
    menu.addItem(95, "All-Tracks Remote Mixer (Control Every Linked Track)");
    menu.addItem(140, "Batch Offline AI Mix & Master Stems (WAV/FLAC + Individual Stems)...");
    menu.addItem(150, "Standalone Audio Player & WAV Recorder Bar", true, standaloneBarForced || cachedSnapshot.standaloneTransportVisible);
    menu.addItem(96, "Undo Last AI Mix / Auto-Fix [Ctrl+Z]", cachedSnapshot.canUndo);
    menu.addItem(287, "Block Master Directives & Synced AutoMix A/B on This Track",
                 !cachedSnapshot.masterBusMode, audioProcessor.blocksIncomingMasterDirectives());
    {
        juce::PopupMenu limitsMenu;
        const int preset = audioProcessor.getDirectiveTargetLimitPreset();
        limitsMenu.addItem(289, "Off", true, preset == 0);
        limitsMenu.addItem(290, "Moderate: gain +/-6 dB, pan +/-75%, EQ +/-6 dB, ratio max 4:1",
                           true, preset == 1);
        limitsMenu.addItem(291, "Conservative: gain +/-3 dB, pan +/-50%, EQ +/-3 dB, ratio max 2:1",
                           true, preset == 2);
        menu.addSubMenu("Limits for Future Master Targets (not output limits)",
                        limitsMenu, !cachedSnapshot.masterBusMode);
    }
    {
        juce::PopupMenu exclusionsMenu;
        const auto exclusions = audioProcessor.getDirectiveTargetExclusions();
        exclusionsMenu.addItem(292, "Gain targets", true, (exclusions & aiautopan::excludeDirectiveGain) != 0);
        exclusionsMenu.addItem(293, "Pan targets", true, (exclusions & aiautopan::excludeDirectivePan) != 0);
        exclusionsMenu.addItem(294, "EQ targets", true, (exclusions & aiautopan::excludeDirectiveEq) != 0);
        exclusionsMenu.addItem(295, "Compressor targets", true, (exclusions & aiautopan::excludeDirectiveCompressor) != 0);
        menu.addSubMenu("Exclude Future Master Targets (not a sound freeze)",
                        exclusionsMenu, !cachedSnapshot.masterBusMode);
    }
    {
        juce::PopupMenu guardMenu;
        const int preset = audioProcessor.getSamplePeakGuardPreset();
        guardMenu.addItem(296, "Off", true, preset == 0);
        guardMenu.addItem(297, "-1 dBFS sample peak", true, preset == 1);
        guardMenu.addItem(298, "-3 dBFS sample peak", true, preset == 2);
        guardMenu.addItem(299, "-6 dBFS sample peak", true, preset == 3);
        if (audioProcessor.hasSamplePeakGuardInvalidOutput())
            guardMenu.addItem(2900, "Invalid output samples were muted - clear warning");
        menu.addSubMenu("Local Output Sample-Peak Guard (not true peak)", guardMenu);
    }
    {
        juce::PopupMenu limiterMenu;
        const int preset = audioProcessor.getTruePeakLimiterPreset();
        limiterMenu.addItem(2906, "Off", true, preset == 0);
        limiterMenu.addItem(2907, "-1 dBTP (4x estimate)", true, preset == 1);
        limiterMenu.addItem(2908, "-3 dBTP (4x estimate)", true, preset == 2);
        limiterMenu.addItem(2909, "-6 dBTP (4x estimate)", true, preset == 3);
        menu.addSubMenu("Local 4x True-Peak Limiter (conservative)", limiterMenu);
    }
    {
        juce::PopupMenu pinMenu;
        const auto pins = audioProcessor.getLiveTargetPins();
        pinMenu.addItem(2902, "Gain target", true, (pins & aiautopan::pinGain) != 0);
        pinMenu.addItem(2903, "Pan target (motion disabled)", true, (pins & aiautopan::pinPan) != 0);
        pinMenu.addItem(2904, "Six-band AI EQ targets", true, (pins & aiautopan::pinEq) != 0);
        pinMenu.addItem(2905, "AI compressor targets", true, (pins & aiautopan::pinCompressor) != 0);
        menu.addSubMenu("Pin Live DSP Targets (not a sound freeze)", pinMenu);
    }
    menu.addItem(283, "Undo Last Change on This Track Only", cachedSnapshot.canUndo);
    menu.addItem(97, "Redo Last AI Mix [Ctrl+Y]", cachedSnapshot.canRedo);
    menu.addItem(110, "Delta Listen - Hear What AI Changed [Ctrl+D]", true, cachedSnapshot.deltaListenActive);
    {
        juce::PopupMenu refBankMenu;
        for (int s = 0; s < 3; ++s)
        {
            const juce::String lbl = "Ref Slot " + juce::String(s + 1) + ": " + cachedSnapshot.refBankNames[static_cast<size_t>(s)];
            refBankMenu.addItem(141 + s, lbl, true, cachedSnapshot.activeRefBankSlot == s);
        }
        refBankMenu.addSeparator();
        refBankMenu.addItem(111, "Audition Active Reference (Loudness-Matched A/B) [Ctrl+L]", cachedSnapshot.localRefAudioReady, cachedSnapshot.listenRefActive);
        refBankMenu.addItem(144, "Auto-Loop Loudest 16s Chorus / Drop Section", true, cachedSnapshot.refChorusLoopOnly);
        refBankMenu.addItem(112, "Load Audio File into Active Reference Slot...");
        refBankMenu.addItem(113, "Clear Active Reference Slot", cachedSnapshot.refLoaded);
        refBankMenu.addItem(2916, "Compare Master Output to Reference...");
        refBankMenu.addItem(2920, "Compare Selected Audio Passages...", !renderVerificationInProgress);
        referenceMenu.addSubMenu("Reference Bank & Auto-Chorus Loop", refBankMenu);
    }
    const bool linPhaseOn = audioProcessor.getAPVTS().getRawParameterValue("linearPhaseMaster")->load() > 0.5f;
    advancedMenu.addItem(145, "Linear-Phase FIR Mastering Mode (65-Tap Zero Phase Smear)", true, linPhaseOn);
    const bool linChOn = audioProcessor.getAPVTS().getRawParameterValue("linearPhaseChannel")->load() > 0.5f;
    advancedMenu.addItem(157, "Linear-Phase 65-Tap Channel/Bus EQ (Zero Crossover Rotation)", true, linChOn);
    const bool laDynOn = audioProcessor.getAPVTS().getRawParameterValue("lookaheadDynamics")->load() > 0.5f;
    advancedMenu.addItem(158, "3ms Lookahead Channel Dynamics (Comp + Sidechain)", true, laDynOn);
    {
        const float curMatch = audioProcessor.getAPVTS().getRawParameterValue("refMatchAmount")->load();
        juce::PopupMenu refMatchMenu;
        refMatchMenu.addItem(151, "0% (Raw Manual Balance / Tonal Hint Only)", true, curMatch < 5.0f);
        refMatchMenu.addItem(152, "35% (Subtle Reference EQ Polish)", true, curMatch >= 5.0f && curMatch < 50.0f);
        refMatchMenu.addItem(153, "65% (Balanced 24-Band Reference Match)", true, curMatch >= 50.0f && curMatch < 85.0f);
        refMatchMenu.addItem(154, "100% (Full 24-Band Reference Spectral Match)", true, curMatch >= 85.0f);
        referenceMenu.addSubMenu("24-Band Reference Match EQ Strength (" + juce::String(static_cast<int>(std::round(curMatch))) + "%)", refMatchMenu);
    }
    menu.addSubMenu("Reference Tracks", referenceMenu);
    const bool cfOn = audioProcessor.getAPVTS().getRawParameterValue("headphoneCrossfeed")->load() > 0.5f;
    advancedMenu.addItem(155, "Headphone Crossfeed & Virtual Monitors (Auto-Bypassed on Bounce)", true, cfOn);
    const bool secMorphOn = audioProcessor.getAPVTS().getRawParameterValue("sectionSceneMorph")->load() > 0.5f;
    advancedMenu.addItem(156, "Section-Aware Scene Morphing (Drop/Break/Build Trims)", true, secMorphOn);
    {
        const int selection = std::clamp(static_cast<int>(
            audioProcessor.getAPVTS().getRawParameterValue("sectionSceneSelection")->load()), 0, 3);
        juce::PopupMenu sceneMenu;
        sceneMenu.addItem(2921, "Auto-detected", true, selection == 0);
        sceneMenu.addItem(2922, "Drop", true, selection == 1);
        sceneMenu.addItem(2923, "Breakdown", true, selection == 2);
        sceneMenu.addItem(2924, "Buildup", true, selection == 3);
        advancedMenu.addSubMenu("Section Scene Selection (this instance)", sceneMenu);
    }
    advancedMenu.addItem(2918, "Economy Background Analysis (slower updates with editor closed)",
                         true, cachedSnapshot.economyAnalysis);
    advancedMenu.addItem(146, "Reset Manual Spectrum EQ Node Trims (0.0 dB Pure AI)");
    advancedMenu.addItem(114, "Write AI Moves to DAW Automation Lanes", true, cachedSnapshot.recordAiToHostActive);
    advancedMenu.addItem(115, "Reset Integrated LUFS-I & True-Peak Hold");
    {
        juce::PopupMenu factoryMenu;
        factoryMenu.addItem(120, "1. Club Techno Masterpiece");
        factoryMenu.addItem(121, "2. Billboard Pop Lead Vocal");
        factoryMenu.addItem(122, "3. Hard 808 Trap & Drill");
        factoryMenu.addItem(123, "4. Lush Melodic Trance & EDM");
        factoryMenu.addItem(124, "5. Live Indie Rock Band");
        factoryMenu.addItem(125, "6. Epic Cinematic & Orchestral Score");
        factoryMenu.addItem(126, "7. Podcast / Dialogue Studio Clarity");
        factoryMenu.addItem(127, "8. Transparent 10-Stem AI Rescue");
        menu.addSubMenu("Factory Mix & Genre Scenario Presets", factoryMenu);
    }
    {
        juce::PopupMenu scaleMenu;
        scaleMenu.addItem(101, "85% (Compact Laptop)", true, std::abs(currentUiScale - 0.85f) < 0.03f);
        scaleMenu.addItem(102, "100% (Studio Default)", true, std::abs(currentUiScale - 1.00f) < 0.03f);
        scaleMenu.addItem(103, "115% (Large)", true, std::abs(currentUiScale - 1.15f) < 0.03f);
        scaleMenu.addItem(104, "130% (QHD / 2K)", true, std::abs(currentUiScale - 1.30f) < 0.03f);
        scaleMenu.addItem(105, "150% (4K Ultra HiDPI)", true, std::abs(currentUiScale - 1.50f) < 0.03f);
        menu.addSubMenu("UI Size & HiDPI Zoom (85% - 150%)", scaleMenu);
    }
    {
        juce::PopupMenu langMenu;
        langMenu.addItem(130, "English (EN)", true, !coachGeorgian);
        langMenu.addItem(131, juce::String::fromUTF8("ქართული (KA - Georgian)"), true, coachGeorgian);
        menu.addSubMenu("Hover Coach Language (EN / KA)", langMenu);
    }
    menu.addSeparator();
    menu.addSectionHeader("Mix Workflow & Reports");
    menu.addItem(30, "Quick-Start 3-Step Mix Guide");
    menu.addItem(50, "All-Tracks Mix Overview (Master Table)");
    menu.addItem(74, "Step 2: Review Mix Proposal ("
                     + juce::String(cachedSnapshot.pendingMixReviewTrackCount) + ")...",
                 cachedSnapshot.hasPendingMixReview);
    menu.addItem(286, "Reanalyze a Played Passage...", !cachedSnapshot.isMasterListening);
    menu.addItem(288, "Analyze DAW Loop...", !cachedSnapshot.isMasterListening);
    menu.addItem(2901, "Extend Previous Analysis with Played Passage...",
                 audioProcessor.canExtendPlayedAnalysis());
    menu.addItem(75, "Discard Pending Mix Preview", cachedSnapshot.hasPendingMixReview);
    const auto pendingTrackChoices = audioProcessor.getPendingWholeSongTrackChoices();
    if (!pendingTrackChoices.empty())
    {
        juce::PopupMenu pendingTrackMenu;
        for (size_t i = 0; i < pendingTrackChoices.size(); ++i)
        {
            const auto& choice = pendingTrackChoices[i];
            pendingTrackMenu.addItem(3000 + static_cast<int>(i),
                                    choice.displayName + (choice.blocksMasterDirectives ? " (blocked)" : ""),
                                    !choice.blocksMasterDirectives, choice.included);
        }
        menu.addSubMenu("Pending Track Proposals (checked = apply)", pendingTrackMenu);
    }
    menu.addItem(76, "Export Mix Engineering Report...");
    menu.addItem(2915, "Last Linked-Track Delivery...");
    menu.addItem(2937, "Stop Waiting for Track Delivery...");
    menu.addItem(2925, "Last Linked Undo/Redo Delivery...");
    menu.addItem(2929, "Undo Last Track Proposal...");
    menu.addItem(2930, "Redo Last Track Proposal...");
    menu.addItem(2931, "Proposal Undo/Redo Delivery...");
    menu.addItem(2932, "Stop Waiting for Proposal Undo/Redo...");
    menu.addItem(2926, "Undo Last Applied Mix Directive (This Track)...");
    menu.addItem(2928, "Redo Last Undone Mix Directive (This Track)...");
    menu.addItem(2927, "Edit and Sync Section Timeline...", !cachedSnapshot.isMasterListening);
    menu.addItem(2917, "Session Diagnostics...");
    menu.addItem(2941, "Export Diagnostic Report...");
    menu.addItem(2942, "Check for Updates (GitHub Releases)...");
    {
        juce::PopupMenu nlMenu;
        nlMenu.addItem(2943, "Custom AI Mix Prompt...");
        nlMenu.addSeparator();
        nlMenu.addItem(2945, "Cut Vocal in Drop");
        nlMenu.addItem(2946, "Tighten 808 Mud");
        nlMenu.addItem(2947, "Wider Synths in Chorus");
        nlMenu.addItem(2948, "Warmer Analog Master");
        menu.addSubMenu("AI Mix Prompt (Natural Language)", nlMenu);
    }
    menu.addItem(2944, "Refine Master Mix (Closed-Loop)...", cachedSnapshot.masterBusMode);
    menu.addItem(138,
                 renderVerificationInProgress ? "Analyzing Completed Render..." : "Verify Completed Render...",
                 !renderVerificationInProgress);
    menu.addItem(139,
                 renderVerificationInProgress ? "Comparing Renders..." : "Compare Before/After Renders...",
                 !renderVerificationInProgress);
    menu.addItem(2919, "Compare Selected Audio Passages...", !renderVerificationInProgress);
    {
        juce::PopupMenu codec;
        const int mode = audioProcessor.getCodecAuditionMode();
        const bool ready = audioProcessor.hasCodecAudition();
        codec.addItem(2933, "Prepare Codec Preview...", !renderVerificationInProgress && mode == 0);
        codec.addItem(2934, "Original", ready, mode == 1);
        codec.addItem(2935, "Vorbis (nominal 128 kbps)", ready, mode == 2);
        codec.addItem(2938, "Codec Artifacts Delta (Orig - Encoded)", ready, mode == 3);
        codec.addItem(2936, "Stop Codec Preview", mode != 0);
        menu.addSubMenu("Codec Preview", codec);
    }
    menu.addItem(198, blindAutoMixAb ? "Disable Blind Pre/Post A/B" : "Enable Blind Pre/Post A/B",
                 cachedSnapshot.autoMixAbAvailable, blindAutoMixAb);
    {
        juce::PopupMenu liveMatch;
        const auto captureState = audioProcessor.getLiveAbCaptureState();
        const bool available = cachedSnapshot.masterBusMode && cachedSnapshot.autoMixAbAvailable;
        float preLufs = 0.0f, postLufs = 0.0f;
        const bool hasPre = audioProcessor.getLiveAbMeasurement(true, preLufs);
        const bool hasPost = audioProcessor.getLiveAbMeasurement(false, postLufs);
        if (blindAutoMixAb)
            liveMatch.addSectionHeader(juce::String(static_cast<int>(hasPre) + static_cast<int>(hasPost))
                                       + " of 2 measurements captured");
        else
        {
            liveMatch.addSectionHeader("Pre: " + (hasPre ? juce::String(preLufs, 1) + " LUFS" : juce::String("not measured")));
            liveMatch.addSectionHeader("Post: " + (hasPost ? juce::String(postLufs, 1) + " LUFS" : juce::String("not measured")));
        }
        if (hasPre && hasPost && std::abs(preLufs - postLufs) > 12.0f)
            liveMatch.addSectionHeader("Difference exceeds 12 dB; remeasure");
        const auto passage = audioProcessor.getLiveAbPassageComparison();
        if (passage == aiautopan::LiveAbLoudness::PassageComparison::Different)
            liveMatch.addSectionHeader("Warning: playback ranges differ; remeasure");
        else if (passage == aiautopan::LiveAbLoudness::PassageComparison::Discontinuous)
            liveMatch.addSectionHeader("Warning: playback jumped; compare passages manually");
        else if (passage == aiautopan::LiveAbLoudness::PassageComparison::Unavailable)
            liveMatch.addSectionHeader("Playback ranges unavailable; compare passages manually");
        else if (passage == aiautopan::LiveAbLoudness::PassageComparison::Similar)
            liveMatch.addSectionHeader("Playback ranges similar; audio may still differ");
        if (audioProcessor.getLiveAbSettingsComparison() == aiautopan::LiveAbLoudness::SettingsComparison::Changed)
            liveMatch.addSectionHeader("Warning: master settings changed; remeasure");
        liveMatch.addItem(2910, "Measure Current A/B Side...", available && captureState == aiautopan::LiveAbLoudness::State::Idle);
        liveMatch.addItem(2911, "Finish Measurement", captureState == aiautopan::LiveAbLoudness::State::Capturing);
        liveMatch.addItem(2912, "Cancel Measurement",
                          captureState == aiautopan::LiveAbLoudness::State::Starting
                          || captureState == aiautopan::LiveAbLoudness::State::Capturing);
        if (captureState == aiautopan::LiveAbLoudness::State::Starting)
            liveMatch.addSectionHeader("Waiting for audio...");
        else if (captureState == aiautopan::LiveAbLoudness::State::Capturing)
            liveMatch.addSectionHeader("Measuring: play the matching passage");
        else if (captureState == aiautopan::LiveAbLoudness::State::Finishing)
            liveMatch.addSectionHeader("Finishing: waiting for audio...");
        liveMatch.addItem(2913, "Use Measured A/B Monitor Matching",
                          available && (audioProcessor.isLiveAbMatchingEnabled() || audioProcessor.canEnableLiveAbMatching()),
                          audioProcessor.isLiveAbMatchingEnabled());
        liveMatch.addItem(2914, "Clear Measurements", hasPre || hasPost);
        menu.addSubMenu("Measured Live A/B (Master)", liveMatch);
    }
    {
        if (cachedSnapshot.autoMixHasCachedSong)
            menu.addItem(59, "Re-Solve Whole Song Instantly (Apply Style & Taste Macros)");
        const int curStyle = static_cast<int>(audioProcessor.getAPVTS().getRawParameterValue("mixStyle")->load());
        juce::PopupMenu styleMenu;
        styleMenu.addItem(60, "Clean Transparent (Phase-Clean Digital Precision)", true, curStyle == 0);
        styleMenu.addItem(61, "Analog Console (SSL / Neve / Studer Glue)", true, curStyle == 1);
        menu.addSubMenu("Mix Architecture Style (All Tracks)", styleMenu);
        const int curIntent = std::clamp(
            static_cast<int>(audioProcessor.getAPVTS().getRawParameterValue("mixIntent")->load()), 0, 5);
        juce::PopupMenu intentMenu;
        for (int intent = 0; intent <= 5; ++intent)
            intentMenu.addItem(160 + intent, aiautopan::getMixIntentName(intent), true, curIntent == intent);
        menu.addSubMenu("Mix Intent (All Linked Tracks)", intentMenu);
        const int proposalProfile = std::clamp(
            static_cast<int>(audioProcessor.getAPVTS().getRawParameterValue("autoMixProposalProfile")->load()), 0, 2);
        juce::PopupMenu proposalProfileMenu;
        proposalProfileMenu.addItem(280, "Conservative", true, proposalProfile == 0);
        proposalProfileMenu.addItem(281, "Balanced", true, proposalProfile == 1);
        proposalProfileMenu.addItem(282, "Creative", true, proposalProfile == 2);
        menu.addSubMenu("Next Whole-Song Proposal Profile", proposalProfileMenu);
        const int curVibe = std::clamp(
            static_cast<int>(audioProcessor.getAPVTS().getRawParameterValue("studioVibe")->load()), 0, 4);
        juce::PopupMenu vibeMenu;
        static constexpr std::array<const char*, 5> vibeNames {
            "Balanced", "Festival", "Radio Vox", "Warm Analog", "Wide Dreamy"
        };
        for (int vibe = 0; vibe < static_cast<int>(vibeNames.size()); ++vibe)
            vibeMenu.addItem(190 + vibe, vibeNames[static_cast<size_t>(vibe)], true, curVibe == vibe);
        menu.addSubMenu("Studio Vibe", vibeMenu);
        juce::PopupMenu appearanceMenu;
        juce::PopupMenu glassMenu;
        glassMenu.addItem(170, "Aero Glass", true, gGlassStyle == 0);
        glassMenu.addItem(171, "Acrylic-style", true, gGlassStyle == 1);
        glassMenu.addItem(172, "Solid", true, gGlassStyle == 2);
        appearanceMenu.addSubMenu("Surface Style", glassMenu);
        juce::PopupMenu opacityMenu;
        opacityMenu.addItem(173, "45% - Airy", true, gGlassOpacityPercent == 45);
        opacityMenu.addItem(174, "62% - Balanced", true, gGlassOpacityPercent == 62);
        opacityMenu.addItem(175, "80% - Focused", true, gGlassOpacityPercent == 80);
        opacityMenu.addItem(176, "100% - Dense", true, gGlassOpacityPercent == 100);
        appearanceMenu.addSubMenu("Glass Opacity (Aero/Acrylic)", opacityMenu);
        juce::PopupMenu accentMenu;
        for (size_t i = 0; i < kAccentNames.size(); ++i)
            accentMenu.addItem(180 + static_cast<int>(i), kAccentNames[i], true,
                               gAccentIndex == static_cast<int>(i));
        appearanceMenu.addSubMenu("Accent Color", accentMenu);
        appearanceMenu.addItem(186, "High-Contrast Cards and Text", true, gHighContrast);
        menu.addSubMenu("Appearance", appearanceMenu);
        menu.addItem(166,
                     cachedSnapshot.isLearning4Bars ? "Stop 4-Bar Mix Learning" : "Learn Mix for 4 Bars");
        menu.addItem(167, "Re-Optimize Current Track");
        const bool finOn = audioProcessor.getAPVTS().getRawParameterValue("loudFinisher")->load() > 0.5f;
        menu.addItem(66, "Master Loudness Finisher & Peak Safety", true, finOn);
        menu.addItem(67, "AI Problem-Spot Finder (" + juce::String(cachedSnapshot.problemSpotCount) + " issues logged)");
        menu.addItem(68, "Auto-EQ All Tracks for Mix Placement");
        const bool autoEqPlaceOn = audioProcessor.getAPVTS().getRawParameterValue("autoEqPlacement")->load() > 0.5f;
        menu.addItem(69, "Intelligent Auto-EQ Placement (Live)", true, autoEqPlaceOn);
        menu.addItem(70, "Auto-Level All Track Gains (No Overlap)");
        const bool antiOvGainOn = audioProcessor.getAPVTS().getRawParameterValue("antiOverlapGain")->load() > 0.5f;
        menu.addItem(71, "Live Anti-Overlap Auto-Gain Leveling", true, antiOvGainOn);
        const bool staticLockOn = audioProcessor.getAPVTS().getRawParameterValue("staticMixLocked")->load() > 0.5f;
        menu.addItem(72, "Static Manual Mix Lock (Disable Live AutoMix)", true, staticLockOn);
        const bool autoWidthOn = audioProcessor.getAPVTS().getRawParameterValue("autoWidthFit")->load() > 0.5f;
        menu.addItem(73, "Auto Widen & Shorten Stereo to Fit Mix", true, autoWidthOn);
        const bool lpOnlyOn = audioProcessor.getAPVTS().getRawParameterValue("levelPanOnly")->load() > 0.5f;
        menu.addItem(77, "Level & Pan Only (Preserve Pre-Mixed Stem)", true, lpOnlyOn);
        menu.addItem(78, "Reset All Tracks to Pro Clean Defaults");
        const bool releaseMasterOn = audioProcessor.getAPVTS().getRawParameterValue("mixHeadroom")->load() <= 0.5f;
        menu.addItem(79, "Release Master Mode (-1.0 dBTP Full Loudness)", true, releaseMasterOn);
        if (audioProcessor.isStandaloneAppWrapper())
        {
            juce::PopupMenu stemSoloMenu;
            const int curSolo = audioProcessor.getStemSoloMode();
            stemSoloMenu.addItem(80, "All 10 Stems (Normal)", true, curSolo == 0);
            stemSoloMenu.addItem(81, "Solo Sub-Bass (<80 Hz)", true, curSolo == 1);
            stemSoloMenu.addItem(82, "Solo Upper Bass (80-180 Hz)", true, curSolo == 2);
            stemSoloMenu.addItem(83, "Solo Kick / Low Drums", true, curSolo == 3);
            stemSoloMenu.addItem(84, "Solo Snare / Mid Drums", true, curSolo == 4);
            stemSoloMenu.addItem(85, "Solo Vocals Stem", true, curSolo == 5);
            stemSoloMenu.addItem(86, "Solo Guitar / Keys", true, curSolo == 6);
            stemSoloMenu.addItem(87, "Solo Synths / Leads", true, curSolo == 7);
            stemSoloMenu.addItem(88, "Solo Strings / Choir", true, curSolo == 8);
            stemSoloMenu.addItem(89, "Solo Hi-Hats (6.5-10 kHz)", true, curSolo == 9);
            stemSoloMenu.addItem(90, "Solo Air / Cymbals (>10 kHz)", true, curSolo == 10);
            menu.addSubMenu("10-Stem Rescue Solo Audition", stemSoloMenu);
        }
    }
    menu.addItem(25, "View Studio Release Scorecard (Grade: " + juce::String(cachedSnapshot.scorecard.grade) + ")");
    menu.addSeparator();

    juce::PopupMenu roomMenu;
    roomMenu.addItem(51, "Tight Studio Booth (Dry & Intimate)", true, cachedSnapshot.studioRoomIdx == 0);
    roomMenu.addItem(52, "Warm Live Room (Balanced Studio)", true, cachedSnapshot.studioRoomIdx == 1);
    roomMenu.addItem(53, "Wide Concert Hall (Lush & Epic)", true, cachedSnapshot.studioRoomIdx == 2);
    menu.addSubMenu("Unified Studio Room (All Tracks)", roomMenu);

    juce::PopupMenu iconicMenu;
    iconicMenu.addItem(40, "Billboard Pop (Crisp Vocal & Tight Sub)");
    iconicMenu.addItem(41, "Afterlife Techno (Deep Sub & Wide Space)");
    iconicMenu.addItem(42, "808 Trap / Hip-Hop (Heavy 808 & Punchy Vox)");
    iconicMenu.addItem(43, "80s Synthwave (Studer Tape & Lush Width)");
    iconicMenu.addItem(44, "Warm Lo-Fi / Indie (Cozy Analog Glue)");
    menu.addSubMenu("Iconic Sound Target Profiles", iconicMenu);
    juce::PopupMenu slotsMenu;
    slotsMenu.addItem(45, "Mix Version 1", true, cachedSnapshot.activeMixSlot == 0);
    slotsMenu.addItem(46, "Mix Version 2", true, cachedSnapshot.activeMixSlot == 1);
    slotsMenu.addItem(47, "Mix Version 3", true, cachedSnapshot.activeMixSlot == 2);
    menu.addSubMenu("Mix Version Slots (Compare 3 Mixes)", slotsMenu);
    menu.addSeparator();
    juce::PopupMenu recallMenu;
    recallMenu.addItem(1, "Save Channel Preset (.aiautopan)");
    recallMenu.addItem(2, "Load Channel Preset (.aiautopan)");
    recallMenu.addSeparator();
    recallMenu.addItem(3, "Save Full Mix Snapshot (.aiautopanmix)");
    recallMenu.addItem(4, "Recall Full Mix Across All Tracks (.aiautopanmix)");
    recallMenu.addItem(5, "Recall Last Auto-Saved AI Mix");
    menu.addSubMenu("Presets & Mix Recall", recallMenu);
    juce::PopupMenu masteringMenu;
    masteringMenu.addItem(9, "AI Mix Director: Analyze Whole Track, Review & Apply");
    masteringMenu.addItem(10, "Master: Club WAV (-7 LUFS / -0.8 dBTP)");
    masteringMenu.addItem(11, "Master: Spotify & Apple (-14 LUFS / -1.0 dBTP)");
    masteringMenu.addItem(12, "Master: TikTok & YouTube (-11 LUFS / -1.0 dBTP)");
    menu.addSubMenu("Release Master Assistant", masteringMenu);
    menu.addSeparator();
    juce::PopupMenu assistantMenu;
    const bool voxCleanOn = audioProcessor.getAPVTS().getRawParameterValue("vocalClean")->load() > 0.5f;
    const bool inGuardOn  = audioProcessor.getAPVTS().getRawParameterValue("inputGuard")->load() > 0.5f;
    const bool clashFixOn = audioProcessor.getAPVTS().getRawParameterValue("noteClashFix")->load() > 0.5f;
    const bool autoDocOn  = audioProcessor.getAPVTS().getRawParameterValue("autoMixDoctor")->load() > 0.5f;
    const bool headroomOn = audioProcessor.getAPVTS().getRawParameterValue("mixHeadroom")->load() > 0.5f;
    const bool spotOn     = audioProcessor.getAPVTS().getRawParameterValue("spotlightRider")->load() > 0.5f;
    const bool deBoomOn   = audioProcessor.getAPVTS().getRawParameterValue("proximityDeBoom")->load() > 0.5f;
    const bool mstrMsOn   = audioProcessor.getAPVTS().getRawParameterValue("masterMsEq")->load() > 0.5f;
    const bool voxStackOn = audioProcessor.getAPVTS().getRawParameterValue("vocalAutoStack")->load() > 0.5f;
    const bool subScOn    = audioProcessor.getAPVTS().getRawParameterValue("subOnlySidechain")->load() > 0.5f;
    const bool intimOn    = audioProcessor.getAPVTS().getRawParameterValue("intimacyCurve")->load() > 0.5f;
    const bool staticOn   = audioProcessor.getAPVTS().getRawParameterValue("staticStageLock")->load() > 0.5f;
    const bool freezeOn   = audioProcessor.getAPVTS().getRawParameterValue("freezeMix")->load() > 0.5f;
    const bool lowLockOn  = audioProcessor.getAPVTS().getRawParameterValue("lowEndLock")->load() > 0.5f;
    const bool dynMixOn   = audioProcessor.getAPVTS().getRawParameterValue("autoMixDynamic")->load() > 0.5f;
    assistantMenu.addItem(15, "Vocal De-Plosive & Breath Tamer", true, voxCleanOn);
    assistantMenu.addItem(17, "Input Sweet-Spot Auto-Trim & De-Clipper", true, inGuardOn);
    assistantMenu.addItem(18, "Auto-Fix Notes Clash (Harmonic Snap & Notch)", true, clashFixOn);
    assistantMenu.addItem(19, "Auto Mix Doctor (Self-Healing Mix)", true, autoDocOn);
    assistantMenu.addItem(21, "-6 dB Mix Headroom Guard (Mastering Safe)", true, headroomOn);
    assistantMenu.addItem(22, "Spotlight Fader Rider (Smart Mix Automation)", true, spotOn);
    assistantMenu.addItem(26, "Dynamic 100-250 Hz Proximity De-Boomer", true, deBoomOn);
    assistantMenu.addItem(28, "Master Mid/Side 3D Finishing EQ", true, mstrMsOn);
    assistantMenu.addItem(31, "Multi-Vocal Auto-Stacker (Lead vs Backing)", true, voxStackOn);
    assistantMenu.addItem(32, "Sub-Only <140 Hz Smart Kick Sidechain", true, subScOn);
    assistantMenu.addItem(34, "Intro / Breakdown Intimacy Curve", true, intimOn);
    juce::PopupMenu autoMixModeMenu;
    const int curAutoMixMode = freezeOn ? 2 : (staticOn ? 1 : 0);
    autoMixModeMenu.addItem(284, "Adaptive (Section-Active Dynamic AutoMix)", true, curAutoMixMode == 0);
    autoMixModeMenu.addItem(35, "Static Lock (Lock Stage Pan + Mix)", true, curAutoMixMode == 1);
    autoMixModeMenu.addItem(37, "Freeze & Lock AI Mix (Rock-Solid Snapshot)", true, curAutoMixMode == 2);
    assistantMenu.addSubMenu("AutoMix Mode", autoMixModeMenu);
    assistantMenu.addItem(39, "Low-End Lock (Kick <-> Sub/Bass Balance)", true, lowLockOn);
    {
        const auto learnedCount = audioProcessor.getLearnedRoleCorrectionCount();
        assistantMenu.addSeparator();
        assistantMenu.addItem(2940, "Forget Learned Role Corrections (" + juce::String(static_cast<int>(learnedCount)) + " saved)",
                              learnedCount > 0);
        assistantMenu.addItem(2943, "Forget Personal Mix Taste Profile",
                              audioProcessor.hasPersonalMixTaste());
    }
    advancedMenu.addSubMenu("Studio Assistants", assistantMenu);
    {
        juce::PopupMenu smartToolsMenu;
        smartToolsMenu.addItem(2955, "Morph Reference Bank A <-> B (25% B)");
        smartToolsMenu.addItem(2950, "Morph Reference Bank A <-> B (50% Blend)");
        smartToolsMenu.addItem(2956, "Morph Reference Bank A <-> B (75% B)");
        smartToolsMenu.addSeparator();
        smartToolsMenu.addItem(2951, "Apply EDM Club Masking Template");
        smartToolsMenu.addItem(2952, "Apply Hip-Hop Vocal + 808 Masking Template");
        smartToolsMenu.addItem(2953, "Apply Live Band Masking Template");
        smartToolsMenu.addItem(2954, "Refine Sections from Problem Spots");
        smartToolsMenu.addSeparator();
        smartToolsMenu.addItem(2957, "AI Prompt Follow-Up: Less Aggressive");
        smartToolsMenu.addItem(2958, "AI Prompt Follow-Up: Stronger");
        smartToolsMenu.addItem(2959, "AI Prompt Follow-Up: Undo Last Turn");
        smartToolsMenu.addSeparator();
        for (int s = 0; s < 4; ++s)
        {
            const juce::String lbl = juce::String::charToString(static_cast<juce::juce_wchar>('A' + s));
            const bool populated = audioProcessor.getMixSnapshotSlotPopulated(s);
            const auto customLbl = audioProcessor.getMixSnapshotSlotLabel(s);
            const auto diffTxt = populated ? audioProcessor.getMixSnapshotDiffSummary(s) : juce::String();
            const juce::String slotDesc = customLbl.isNotEmpty() ? (lbl + " (" + customLbl + ")") : lbl;
            smartToolsMenu.addItem(2960 + s, "Save Mix Snapshot " + lbl);
            smartToolsMenu.addItem(2964 + s,
                                   "Recall Snapshot " + slotDesc + (diffTxt.isNotEmpty() ? (" [" + diffTxt + "]") : ""),
                                   populated,
                                   audioProcessor.getActiveMixSnapshotSlot() == s);
            smartToolsMenu.addItem(2970 + s, "Rename Snapshot " + lbl + "...", populated);
        }
        smartToolsMenu.addSeparator();
        smartToolsMenu.addItem(2974, "Protect Vocal Presence (2.5-4 kHz) Bands");
        smartToolsMenu.addItem(2975, "Clear All Surgical Band Pins");
        advancedMenu.addSubMenu("Smart Mix Tools (Templates / Morph / Snapshots)", smartToolsMenu);
        advancedMenu.addItem(2968, "Custom AI Models (ONNX)...");
    }
    menu.addSubMenu("Advanced Processing", advancedMenu);
    menu.addSeparator();
    if (cachedSnapshot.demoModeActive)
        menu.addItem(99, "Buy Full Version Here (grouvya.site/#apps)");
    menu.addItem(20, "Support Grouvya! (Donate via Revolut.Me)");

    if (search.isNotEmpty())
        menu = makeActionSearchResults(menu, search, 285);

    juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> menuSafeThis(this);
    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&savePresetButton),
                       [this, menuSafeThis, voxCleanOn, inGuardOn, clashFixOn, autoDocOn, headroomOn, spotOn, deBoomOn, mstrMsOn, voxStackOn, subScOn, intimOn, staticOn, freezeOn, lowLockOn, dynMixOn, pendingTrackChoices](int chosen) {
                           if (menuSafeThis == nullptr || chosen == 0)
                               return;
                           switch (chosen)
                           {
                               case 2929: confirmProposalHistory(false); return;
                               case 2930: confirmProposalHistory(true); return;
                               case 2931:
                                   juce::AlertWindow::showMessageBoxAsync(
                                       juce::MessageBoxIconType::InfoIcon, "Proposal Undo/Redo Delivery",
                                       audioProcessor.getLastProposalHistoryDeliveryReport());
                                   return;
                               case 2932: confirmStopWaitingForProposalHistory(); return;
                               case 2933: openCodecAuditionChooser(); return;
                               case 2934: startCodecAudition(1); return;
                               case 2935: startCodecAudition(2); return;
                               case 2938: startCodecAudition(3); return;
                               case 2936: audioProcessor.stopCodecAudition(); return;
                               case 2937: confirmStopWaitingForMixDelivery(); return;
                               case 2950: case 2955: case 2956:
                               {
                                   const float blend = (chosen == 2955) ? 0.25f : ((chosen == 2956) ? 0.75f : 0.50f);
                                   if (!audioProcessor.morphReferenceBankAB(blend))
                                       juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                                           "Reference Morph Unavailable",
                                           "Load valid reference tracks into Bank Slots A and B first.");
                                   return;
                               }
                               case 2957: audioProcessor.applyNaturalLanguageMixPrompt("less aggressive"); return;
                               case 2958: audioProcessor.applyNaturalLanguageMixPrompt("more"); return;
                               case 2959: audioProcessor.applyNaturalLanguageMixPrompt("undo"); return;
                               case 2951: audioProcessor.applyMaskingTemplatePreset(aiautopan::MaskingTemplatePreset::EDMClub); return;
                               case 2952: audioProcessor.applyMaskingTemplatePreset(aiautopan::MaskingTemplatePreset::HipHopVocal808); return;
                               case 2953: audioProcessor.applyMaskingTemplatePreset(aiautopan::MaskingTemplatePreset::LiveBand); return;
                               case 2954: audioProcessor.applyProblemSpotSectionRefinement(aiautopan::MixSection::Drop); return;
                               case 2960: case 2961: case 2962: case 2963:
                                   audioProcessor.saveMixSnapshotSlot(chosen - 2960);
                                   return;
                               case 2964: case 2965: case 2966: case 2967:
                                   audioProcessor.recallMixSnapshotSlot(chosen - 2964);
                                   return;
                               case 2970: case 2971: case 2972: case 2973:
                               {
                                   const int sIdx = chosen - 2970;
                                   juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                                   auto* aw = new juce::AlertWindow("Rename Mix Snapshot " + juce::String::charToString(static_cast<juce::juce_wchar>('A' + sIdx)),
                                       "Enter a label for this snapshot slot:", juce::MessageBoxIconType::NoIcon);
                                   aw->addTextEditor("label", audioProcessor.getMixSnapshotSlotLabel(sIdx), "Slot label:");
                                   aw->addButton("Save", 1, juce::KeyPress(juce::KeyPress::returnKey));
                                   aw->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));
                                   aw->enterModalState(true, juce::ModalCallbackFunction::create([safeThis, aw, sIdx](int res) {
                                       std::unique_ptr<juce::AlertWindow> cleanup(aw);
                                       if (res == 1 && safeThis != nullptr)
                                           safeThis->audioProcessor.renameMixSnapshotSlot(sIdx, aw->getTextEditorContents("label"));
                                   }), true);
                                   return;
                               }
                               case 2974:
                                   audioProcessor.protectVocalPresenceBands24();
                                   return;
                               case 2975:
                                   audioProcessor.clearSurgicalBandExclusions();
                                   return;
                               case 2968:
                               {
                                   juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                                   auto* aw = new juce::AlertWindow("Custom AI Models (ONNX)",
                                       "Optionally choose custom .onnx files for Role Classifier or Mix Regressor (leave blank for bundled defaults):",
                                       juce::MessageBoxIconType::NoIcon);
                                   aw->addTextEditor("role", audioProcessor.getCustomRoleClassifierModelPath(), "Role Classifier (.onnx):");
                                   aw->addTextEditor("reg", audioProcessor.getCustomMixRegressorModelPath(), "Mix Regressor (.onnx):");
                                   aw->addButton("Apply", 1, juce::KeyPress(juce::KeyPress::returnKey));
                                   aw->addButton("Reset Defaults", 2);
                                   aw->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));
                                   aw->enterModalState(true, juce::ModalCallbackFunction::create([safeThis, aw](int res) {
                                       std::unique_ptr<juce::AlertWindow> cleanup(aw);
                                       if (safeThis == nullptr || res == 0)
                                           return;
                                       if (res == 2)
                                       {
                                           safeThis->audioProcessor.setCustomOnnxModels({}, {});
                                           return;
                                       }
                                       const auto roleP = aw->getTextEditorContents("role").trim();
                                       const auto regP = aw->getTextEditorContents("reg").trim();
                                       if (!safeThis->audioProcessor.setCustomOnnxModels(roleP, regP))
                                           juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                                               "Custom AI Models", "One or more selected .onnx files could not be loaded.");
                                   }), true);
                                   return;
                               }
                               case 2940:
                               {
                                   const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
                                       juce::MessageBoxIconType::QuestionIcon, "Forget Learned Role Corrections",
                                       "Smartass remembers the roles you correct by hand and uses them to classify similar sounds. "
                                       "This removes everything it has learned on this computer.",
                                       "Forget", "Cancel", this);
                                   juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                                   juce::AlertWindow::showAsync(options, [safeThis](int result) {
                                       if (safeThis != nullptr && result == 1)
                                           safeThis->audioProcessor.resetLearnedRoleCorrections();
                                   });
                                   return;
                               }
                               case 2943:
                               {
                                   const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
                                       juce::MessageBoxIconType::QuestionIcon, "Forget Personal Mix Taste Profile",
                                       "Clears all locally saved per-genre vocal, bass, brightness, and width taste nudges on this computer.",
                                       "Forget", "Cancel", this);
                                   juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                                   juce::AlertWindow::showAsync(options, [safeThis](int result) {
                                       if (safeThis != nullptr && result == 1)
                                           safeThis->audioProcessor.resetPersonalMixTaste();
                                   });
                                   return;
                               }
                               default: break;
                           }
                           auto toggleP = [this](const char* id, bool cur) {
                               if (auto* p = audioProcessor.getAPVTS().getParameter(id))
                               {
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                   p->endChangeGesture();
                               }
                           };
                           auto saveAppearance = [this]() {
                               if (!saveAppearanceSettings())
                                   juce::AlertWindow::showMessageBoxAsync(
                                       juce::MessageBoxIconType::WarningIcon,
                                       "Appearance Save Failed",
                                       "Could not save appearance settings to the Smartass VST settings folder.");
                           };
                           auto setAutoMixMode = [this](int mode) {
                               auto setBoolP = [this](const char* id, bool val) {
                                   if (auto* p = audioProcessor.getAPVTS().getParameter(id))
                                   {
                                       p->beginChangeGesture();
                                       p->setValueNotifyingHost(val ? 1.0f : 0.0f);
                                       p->endChangeGesture();
                                   }
                               };
                               setBoolP("autoMixDynamic", mode == 0);
                               setBoolP("staticStageLock", mode == 1);
                               setBoolP("staticMixLocked", mode == 1);
                               setBoolP("freezeMix", mode == 2);
                           };
                           if (chosen >= 2943 && chosen <= 2948)
                           {
                               switch (chosen)
                               {
                                   case 2943:
                                   {
                                       juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                                       auto* aw = new juce::AlertWindow("AI Mix Prompt",
                                           "Describe the mix adjustment (e.g. \"make the vocal cut through the drop\", \"tighten the 808 mud\", \"wider synths, warmer master\"):",
                                           juce::MessageBoxIconType::NoIcon);
                                       aw->addTextEditor("prompt", "", "Mix instruction:");
                                       aw->addButton("Apply", 1, juce::KeyPress(juce::KeyPress::returnKey));
                                       aw->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));
                                       aw->enterModalState(true, juce::ModalCallbackFunction::create([safeThis, aw](int res) {
                                           std::unique_ptr<juce::AlertWindow> cleanup(aw);
                                           if (res != 1 || safeThis == nullptr)
                                               return;
                                           const auto text = aw->getTextEditorContents("prompt").trim();
                                           const auto parsed = safeThis->audioProcessor.applyNaturalLanguageMixPrompt(text);
                                           juce::String msg;
                                           if (!parsed.matchedAny)
                                               msg = "No matching mix directives found for: \"" + text + "\".";
                                           else
                                           {
                                               for (const auto& r : parsed.reasons)
                                                   msg << "- " << juce::String::fromUTF8(r.c_str()) << "\n";
                                           }
                                           juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::InfoIcon,
                                               "AI Mix Prompt", msg.isEmpty() ? juce::String("Applied mix prompt adjustments.") : msg);
                                       }), true);
                                       break;
                                   }
                                   case 2944:
                                   {
                                       const auto plan = audioProcessor.getLiveMasterRefinePlan();
                                       if (!plan.needed)
                                       {
                                           juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::InfoIcon,
                                               "Refine Master Mix", "Master output is within target loudness, true-peak, and tonal balance bounds.");
                                       }
                                       else
                                       {
                                           juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                                           juce::String msg = "Recommended closed-loop refinements:\n";
                                           for (const auto& r : plan.reasons)
                                               msg << "- " << juce::String::fromUTF8(r.c_str()) << "\n";
                                           juce::AlertWindow::showOkCancelBox(juce::MessageBoxIconType::QuestionIcon,
                                               "Refine Master Mix", msg + "\nApply these refinements to the active master?",
                                               "Apply Refinement", "Cancel", nullptr,
                                               juce::ModalCallbackFunction::create([safeThis, plan](int res) {
                                                   if (res == 1 && safeThis != nullptr)
                                                       safeThis->audioProcessor.applyLiveMasterRefinePlan(plan);
                                               }));
                                       }
                                       break;
                                   }
                                   default:
                                   {
                                       static constexpr const char* kQuickPrompts[] = {
                                           "make the vocal cut through the drop",
                                           "tighten the 808 mud",
                                           "wider synths in the chorus",
                                           "warmer analog master, less harshness"
                                       };
                                       audioProcessor.applyNaturalLanguageMixPrompt(kQuickPrompts[chosen - 2945]);
                                       break;
                                   }
                               }
                               return;
                           }
                           if (chosen == 285) openActionSearch();
                           else if (chosen == 287)
                               audioProcessor.setBlockIncomingMasterDirectives(
                                   !audioProcessor.blocksIncomingMasterDirectives());
                           else if (chosen >= 289 && chosen <= 291)
                               audioProcessor.setDirectiveTargetLimitPreset(chosen - 289);
                           else if (chosen >= 292 && chosen <= 295)
                               audioProcessor.setDirectiveTargetExclusions(static_cast<uint8_t>(
                                   audioProcessor.getDirectiveTargetExclusions() ^ (1u << (chosen - 292))));
                           else if (chosen >= 296 && chosen <= 299)
                               audioProcessor.setSamplePeakGuardPreset(chosen - 296);
                           else if (chosen == 2900)
                               audioProcessor.clearSamplePeakGuardInvalidOutput();
                           else if (chosen >= 2906 && chosen <= 2909)
                               audioProcessor.setTruePeakLimiterPreset(chosen - 2906);
                           else if (chosen == 2910)
                           {
                               const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
                                   juce::MessageBoxIconType::InfoIcon, "Measure Current A/B Side",
                                   "Matching is disabled during capture. Wait for linked tracks to settle, then play at least three seconds "
                                   "of the same passage on each A/B side and choose Finish Measurement while audio is playing. "
                                   "At least three seconds must be active in 100 ms windows above -65 dBFS RMS. "
                                   "Changing sides, reference audition, bypass, or offline processing interrupts capture. "
                                   "Host playback ranges are compared when available, but the plugin cannot confirm that linked tracks "
                                   "switched or that the audio itself matches.",
                                   "Start Measurement", "Cancel", this);
                               juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                               juce::AlertWindow::showAsync(options, [safeThis](int result) {
                                   if (safeThis != nullptr && result == 1 && !safeThis->audioProcessor.beginLiveAbCapture())
                                       juce::AlertWindow::showMessageBoxAsync(
                                           juce::MessageBoxIconType::WarningIcon, "Measurement Unavailable",
                                           "Use the master instance with an applied AutoMix A/B comparison.");
                               });
                           }
                           else if (chosen == 2911)
                               audioProcessor.finishLiveAbCapture();
                           else if (chosen == 2912)
                               audioProcessor.cancelLiveAbCapture();
                           else if (chosen == 2913)
                           {
                               if (audioProcessor.isLiveAbMatchingEnabled())
                                   audioProcessor.setLiveAbMatchingEnabled(false);
                               else
                               {
                                   const auto passage = audioProcessor.getLiveAbPassageComparison();
                                   const juce::String passageWarning =
                                       passage == aiautopan::LiveAbLoudness::PassageComparison::Different
                                           ? "\n\nWarning: the captured playback ranges differ."
                                       : passage == aiautopan::LiveAbLoudness::PassageComparison::Discontinuous
                                           ? "\n\nWarning: playback jumped during a measurement."
                                       : passage == aiautopan::LiveAbLoudness::PassageComparison::Unavailable
                                           ? "\n\nPlayback ranges were unavailable; compare the passages manually."
                                           : "";
                                   const juce::String settingsWarning =
                                       audioProcessor.getLiveAbSettingsComparison()
                                           == aiautopan::LiveAbLoudness::SettingsComparison::Changed
                                       ? "\n\nWarning: master settings changed during or after capture."
                                       : "";
                                   const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
                                       juce::MessageBoxIconType::WarningIcon, "Enable Measured Monitor Matching",
                                       juce::String("The louder captured side is attenuated at this master instance. Matching affects its live output "
                                       "and real-time recordings; turn it off before bouncing. It is bypassed only when the host reports "
                                       "an offline render. Capture the same passage and remeasure after mix or automation changes. "
                                       "Limiters may react differently, so the resulting levels can still differ.")
                                           + passageWarning + settingsWarning,
                                       "Enable", "Cancel", this);
                                   juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                                   juce::AlertWindow::showAsync(options, [safeThis](int result) {
                                       if (safeThis != nullptr && result == 1
                                           && !safeThis->audioProcessor.setLiveAbMatchingEnabled(true))
                                           juce::AlertWindow::showMessageBoxAsync(
                                               juce::MessageBoxIconType::WarningIcon, "Matching Unavailable",
                                               "Capture both sides with valid audio and a measured difference no greater than 12 dB.");
                                   });
                               }
                           }
                           else if (chosen == 2914)
                               audioProcessor.clearLiveAbMeasurements();
                           else if (chosen >= 2902 && chosen <= 2905)
                           {
                               const auto pin = static_cast<uint8_t>(1u << (chosen - 2902));
                               const bool enabled = (audioProcessor.getLiveTargetPins() & pin) == 0;
                               if (!audioProcessor.setLiveTargetPin(pin, enabled))
                                   juce::AlertWindow::showMessageBoxAsync(
                                       juce::MessageBoxIconType::WarningIcon, "Cannot Pin Target",
                                       "The current target is not a valid value. Play audio and try again.");
                           }
                           else if (chosen == 1) openSavePresetChooser();
                           else if (chosen == 2) openLoadPresetChooser();
                           else if (chosen == 3) openSaveGlobalMixChooser();
                           else if (chosen == 4) openLoadGlobalMixChooser();
                           else if (chosen == 5) audioProcessor.recallLastAutoSavedMix();
                           else if (chosen == 9) startOrReviewMasterMix();
                           else if (chosen == 10) audioProcessor.applyReleaseMasterPreset(0);
                           else if (chosen == 11) audioProcessor.applyReleaseMasterPreset(1);
                           else if (chosen == 12) audioProcessor.applyReleaseMasterPreset(2);
                           else if (chosen == 15) toggleP("vocalClean", voxCleanOn);
                           else if (chosen == 17) toggleP("inputGuard", inGuardOn);
                           else if (chosen == 18) toggleP("noteClashFix", clashFixOn);
                           else if (chosen == 19) toggleP("autoMixDoctor", autoDocOn);
                           else if (chosen == 21) toggleP("mixHeadroom", headroomOn);
                           else if (chosen == 22) toggleP("spotlightRider", spotOn);
                           else if (chosen == 26) toggleP("proximityDeBoom", deBoomOn);
                           else if (chosen == 28) toggleP("masterMsEq", mstrMsOn);
                           else if (chosen == 31) toggleP("vocalAutoStack", voxStackOn);
                           else if (chosen == 32) toggleP("subOnlySidechain", subScOn);
                           else if (chosen == 34) toggleP("intimacyCurve", intimOn);
                           else if (chosen == 35) setAutoMixMode(1);
                           else if (chosen == 37) setAutoMixMode(2);
                           else if (chosen == 39) toggleP("lowEndLock", lowLockOn);
                           else if (chosen == 284) setAutoMixMode(0);
                           else if (chosen == 25) showStudioScorecardDialog();
                           else if (chosen == 30) showQuickStartGuideDialog();
                           else if (chosen == 50) showMasterMixOverviewDialog();
                           else if (chosen == 59)
                           {
                               audioProcessor.reSolveCachedWholeSongAutoMix();
                               showPendingWholeSongReviewDialog();
                           }
                           else if (chosen == 74) showPendingWholeSongReviewDialog();
                           else if (chosen == 286)
                           {
                               const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
                                   juce::MessageBoxIconType::InfoIcon,
                                   "Reanalyze a Played Passage",
                                   "Position or select the passage in your DAW, then start playback after analysis begins. "
                                   "Stop playback or press Stop & Review when finished. This creates a fresh analysis "
                                   "of what is played; it does not detect selection boundaries or merge with prior analysis. "
                                   "Finishing replaces any pending preview.",
                                   "Start Analysis", "Cancel", this);
                               juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                               juce::AlertWindow::showAsync(options, [safeThis](int result) {
                                   if (safeThis != nullptr && result == 1
                                       && !safeThis->audioProcessor.getUIStateSnapshot().isMasterListening)
                                       safeThis->audioProcessor.toggleMasterListenAndMix();
                               });
                           }
                           else if (chosen == 288)
                           {
                               const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
                                   juce::MessageBoxIconType::InfoIcon, "Analyze DAW Loop",
                                   "Enable a DAW loop of at least two seconds and start playback. "
                                   "Analysis waits for the next loop boundary, then captures one complete cycle. "
                                   "Changing the loop, seeking, or stopping early cancels analysis and keeps the existing preview. "
                                   "The DAW must report loop points and musical position; telemetry boundaries are approximate.",
                                   "Start Analysis", "Cancel", this);
                               juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                               juce::AlertWindow::showAsync(options, [safeThis](int result) {
                                   if (safeThis != nullptr && result == 1
                                       && !safeThis->audioProcessor.beginHostLoopAnalysis())
                                       juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                                           "DAW Loop Unavailable",
                                           "The host has not reported an enabled loop of at least two seconds. "
                                           "Enable the loop and start playback before trying again.");
                               });
                           }
                           else if (chosen == 2901)
                           {
                               const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
                                   juce::MessageBoxIconType::InfoIcon, "Extend Previous Analysis",
                                   "Play another passage, then stop or press Stop & Review. "
                                   "Measurements are added to the previous analysis in this session. "
                                   "Replayed passages count again, and earlier measurements remain even if tracks change. "
                                   "This does not detect the DAW edit selection. Finishing replaces the pending preview.",
                                   "Start Analysis", "Cancel", this);
                               juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                               juce::AlertWindow::showAsync(options, [safeThis](int result) {
                                   if (safeThis != nullptr && result == 1
                                       && !safeThis->audioProcessor.beginExtendPlayedAnalysis())
                                       juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                                           "Previous Analysis Unavailable",
                                           "Complete an analysis in this session before extending it.");
                               });
                           }
                           else if (chosen == 75) audioProcessor.discardPendingWholeSongMix();
                           else if (chosen >= 280 && chosen <= 282)
                           {
                               if (auto* p = audioProcessor.getAPVTS().getParameter("autoMixProposalProfile"))
                               {
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(chosen - 280)));
                                   p->endChangeGesture();
                               }
                           }
                           else if (chosen >= 3000
                                    && static_cast<size_t>(chosen - 3000) < pendingTrackChoices.size())
                           {
                               const auto& choice = pendingTrackChoices[static_cast<size_t>(chosen - 3000)];
                               if (!audioProcessor.setPendingWholeSongTrackIncluded(
                                       choice.reviewRevision, choice.targetInstanceId, !choice.included))
                                   juce::AlertWindow::showMessageBoxAsync(
                                       juce::MessageBoxIconType::WarningIcon,
                                       "Proposal Changed",
                                       "The review changed or the track blocks master directives. Reopen the review and check the track.");
                           }
                           else if (chosen == 76) openMixReportSaveDialog();
                           else if (chosen == 2915)
                               juce::AlertWindow::showMessageBoxAsync(
                                   juce::MessageBoxIconType::InfoIcon, "Last Linked-Track Delivery",
                                   audioProcessor.getLastMixDeliveryReport());
                           else if (chosen == 2925)
                               juce::AlertWindow::showMessageBoxAsync(
                                   juce::MessageBoxIconType::InfoIcon, "Last Linked Undo/Redo Delivery",
                                   audioProcessor.getLastHistoryDeliveryReport());
                           else if (chosen == 2916)
                               juce::AlertWindow::showMessageBoxAsync(
                                   juce::MessageBoxIconType::InfoIcon, "Reference Comparison",
                                   AIAutoPanAudioProcessor::formatReferenceComparison(audioProcessor.getUIStateSnapshot()));
                           else if (chosen == 2917)
                           {
                               juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeDiagThis(this);
                               const auto opts = juce::MessageBoxOptions::makeOptionsYesNoCancel(
                                   juce::MessageBoxIconType::InfoIcon, "Session Diagnostics",
                                   audioProcessor.getSessionDiagnostics(),
                                   "Save Report (.txt)...", "Copy to Clipboard", "Close", this);
                               juce::AlertWindow::showAsync(opts, [safeDiagThis](int res) {
                                   if (res == 0 || safeDiagThis == nullptr)
                                       return;
                                   const auto reportText = aiautopan::ui::buildDiagnosticBundleText(
                                       safeDiagThis->audioProcessor.getName(),
#ifdef JucePlugin_VersionString
                                       juce::String(JucePlugin_VersionString),
#else
                                       juce::String("1.0.0.17"),
#endif
                                       safeDiagThis->audioProcessor.wrapperType,
                                       safeDiagThis->audioProcessor.getSampleRate(),
                                       safeDiagThis->audioProcessor.getBlockSize(),
                                       safeDiagThis->audioProcessor.getSessionDiagnostics(),
                                       safeDiagThis->audioProcessor.getPeerVersionMismatchWarning());
                                   if (res == 2)
                                   {
                                       juce::SystemClipboard::copyTextToClipboard(reportText);
                                       juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::InfoIcon,
                                           "Session Diagnostics", "Diagnostic report copied to clipboard.");
                                       return;
                                   }
                                   const auto defaultFile = juce::File::getSpecialLocation(juce::File::userDesktopDirectory)
                                       .getChildFile("SmartassVST_Diagnostics.txt");
                                   safeDiagThis->fileChooser = std::make_unique<juce::FileChooser>(
                                       "Export Smartass VST Diagnostic Report", defaultFile, "*.txt");
                                   safeDiagThis->fileChooser->launchAsync(
                                       juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                                       [reportText](const juce::FileChooser& chooser) {
                                           const auto target = chooser.getResult();
                                           if (target != juce::File())
                                               target.replaceWithText(reportText);
                                       });
                               });
                           }
                           else if (chosen == 2941)
                           {
                               const auto reportText = aiautopan::ui::buildDiagnosticBundleText(
                                   audioProcessor.getName(),
#ifdef JucePlugin_VersionString
                                   juce::String(JucePlugin_VersionString),
#else
                                   juce::String("1.0.0.14"),
#endif
                                   audioProcessor.wrapperType,
                                   audioProcessor.getSampleRate(),
                                   audioProcessor.getBlockSize(),
                                   audioProcessor.getSessionDiagnostics(),
                                   audioProcessor.getPeerVersionMismatchWarning());
                               const auto defaultFile = juce::File::getSpecialLocation(juce::File::userDesktopDirectory)
                                   .getChildFile("SmartassVST_Diagnostics.txt");
                               fileChooser = std::make_unique<juce::FileChooser>(
                                   "Export Smartass VST Diagnostic Report", defaultFile, "*.txt");
                               fileChooser->launchAsync(
                                   juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                                   [reportText](const juce::FileChooser& chooser) {
                                       const auto target = chooser.getResult();
                                       if (target == juce::File())
                                           return;
                                       if (target.replaceWithText(reportText))
                                           juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::InfoIcon,
                                               "Diagnostic Report Saved", "Saved diagnostic report to:\n" + target.getFullPathName());
                                       else
                                           juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                                               "Save Failed", "Could not write diagnostic report to:\n" + target.getFullPathName());
                                   });
                           }
                           else if (chosen == 2942)
                               aiautopan::ui::launchReleasesUpdateCheck();
                           else if (chosen == 2918)
                               toggleP("economyAnalysis", cachedSnapshot.economyAnalysis);
                           else if (chosen == 138) openRenderedAudioVerificationChooser();
                           else if (chosen == 139) openRenderedAudioComparisonChooser();
                           else if (chosen == 2919 || chosen == 2920) openRenderedAudioComparisonChooser(true);
                           else if (chosen >= 2921 && chosen <= 2924)
                           {
                               if (auto* p = audioProcessor.getAPVTS().getParameter("sectionSceneSelection"))
                               {
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(chosen - 2921)));
                                   p->endChangeGesture();
                               }
                           }
                           else if (chosen == 198)
                           {
                               blindAutoMixAb = !blindAutoMixAb;
                               blindAutoMixPreIsA = juce::Random::getSystemRandom().nextBool();
                               ratedAutoMixAbState = -1;
                               audioProcessor.setBlindAutoMixAbMode(blindAutoMixAb);
                           }
                           else if (chosen == 166) audioProcessor.toggleLearn4Bars();
                           else if (chosen == 167) audioProcessor.triggerMixReoptimize();
                           else if (chosen >= 190 && chosen <= 194)
                           {
                               if (auto* p = audioProcessor.getAPVTS().getParameter("studioVibe"))
                               {
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(chosen - 190)));
                                   p->endChangeGesture();
                               }
                           }
                           else if (chosen >= 170 && chosen <= 172)
                           {
                               gGlassStyle = chosen - 170;
                               saveAppearance();
                               repaint();
                           }
                           else if (chosen >= 173 && chosen <= 176)
                           {
                               static constexpr std::array<int, 4> opacities { 45, 62, 80, 100 };
                               gGlassOpacityPercent = opacities[static_cast<size_t>(chosen - 173)];
                               saveAppearance();
                               repaint();
                           }
                           else if (chosen >= 180 && chosen <= 185)
                           {
                               gAccentIndex = chosen - 180;
                               kAccentCyan = kAccentPalette[static_cast<size_t>(gAccentIndex)];
                               studioLnf.setColour(juce::ComboBox::arrowColourId, kAccentCyan);
                               studioLnf.setColour(juce::ToggleButton::tickColourId, kAccentCyan);
                               saveAppearance();
                               repaint();
                           }
                           else if (chosen == 186)
                           {
                               const auto previousMuted = kTextMuted;
                               gHighContrast = !gHighContrast;
                               updateContrastPalette();
                               replaceMutedTextColour(*this, previousMuted);
                               studioLnf.setColour(juce::ComboBox::outlineColourId, kPanelBorder);
                               studioLnf.setColour(juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
                               saveAppearance();
                               repaint();
                           }
                           else if (chosen >= 160 && chosen <= 165)
                           {
                               if (auto* p = audioProcessor.getAPVTS().getParameter("mixIntent"))
                               {
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(chosen - 160)));
                                   p->endChangeGesture();
                               }
                           }
                            else if (chosen >= 60 && chosen <= 61)
                            {
                                if (auto* p = audioProcessor.getAPVTS().getParameter("mixStyle"))
                                {
                                    p->beginChangeGesture();
                                    p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(chosen - 60)));
                                    p->endChangeGesture();
                                }
                            }
                            else if (chosen == 66)
                            {
                                if (auto* p = audioProcessor.getAPVTS().getParameter("loudFinisher"))
                                {
                                    const bool cur = audioProcessor.getAPVTS().getRawParameterValue("loudFinisher")->load() > 0.5f;
                                    p->beginChangeGesture();
                                    p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                    p->endChangeGesture();
                                }
                            }
                            else if (chosen == 67) showProblemSpotsDialog();
                            else if (chosen == 68) audioProcessor.autoEqAllTracksForPlacement();
                            else if (chosen == 69)
                            {
                                if (auto* p = audioProcessor.getAPVTS().getParameter("autoEqPlacement"))
                                {
                                    const bool cur = audioProcessor.getAPVTS().getRawParameterValue("autoEqPlacement")->load() > 0.5f;
                                    p->beginChangeGesture();
                                    p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                    p->endChangeGesture();
                                }
                            }
                            else if (chosen == 70) audioProcessor.autoLevelAllTrackGains();
                            else if (chosen == 71)
                            {
                                if (auto* p = audioProcessor.getAPVTS().getParameter("antiOverlapGain"))
                                {
                                    const bool cur = audioProcessor.getAPVTS().getRawParameterValue("antiOverlapGain")->load() > 0.5f;
                                    p->beginChangeGesture();
                                    p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                    p->endChangeGesture();
                                }
                            }
                            else if (chosen == 72)
                            {
                                if (auto* p = audioProcessor.getAPVTS().getParameter("staticMixLocked"))
                                {
                                    const bool cur = audioProcessor.getAPVTS().getRawParameterValue("staticMixLocked")->load() > 0.5f;
                                    p->beginChangeGesture();
                                    p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                    p->endChangeGesture();
                                    if (cur) // Unlocking -> return to AI AutoMix
                                    {
                                        if (auto* m = audioProcessor.getAPVTS().getParameter("mode"))
                                        {
                                            m->beginChangeGesture();
                                            m->setValueNotifyingHost(0.0f);
                                            m->endChangeGesture();
                                        }
                                    }
                                }
                            }
                            else if (chosen == 73)
                            {
                                if (auto* p = audioProcessor.getAPVTS().getParameter("autoWidthFit"))
                                {
                                    const bool cur = audioProcessor.getAPVTS().getRawParameterValue("autoWidthFit")->load() > 0.5f;
                                    p->beginChangeGesture();
                                    p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                    p->endChangeGesture();
                                }
                            }
                            else if (chosen == 77)
                            {
                                if (auto* p = audioProcessor.getAPVTS().getParameter("levelPanOnly"))
                                {
                                    const bool cur = audioProcessor.getAPVTS().getRawParameterValue("levelPanOnly")->load() > 0.5f;
                                    p->beginChangeGesture();
                                    p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                    p->endChangeGesture();
                                }
                            }
                            else if (chosen == 78) audioProcessor.proCleanResetAllTracks();
                            else if (chosen == 79)
                            {
                                if (auto* p = audioProcessor.getAPVTS().getParameter("mixHeadroom"))
                                {
                                    const bool cur = audioProcessor.getAPVTS().getRawParameterValue("mixHeadroom")->load() > 0.5f;
                                    p->beginChangeGesture();
                                    p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                    p->endChangeGesture();
                                }
                            }
                            else if (chosen >= 80 && chosen <= 90) audioProcessor.setStemSoloMode(chosen - 80);
                           else if (chosen >= 51 && chosen <= 53)
                           {
                               if (auto* p = audioProcessor.getAPVTS().getParameter("studioRoom"))
                               {
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(chosen - 51)));
                                   p->endChangeGesture();
                               }
                           }
                           else if (chosen >= 40 && chosen <= 44) audioProcessor.applyIconicSoundProfile(chosen - 40);
                           else if (chosen >= 45 && chosen <= 47) audioProcessor.selectMixSlot(chosen - 45);
                           else if (chosen == 20) openDonationLink();
                           else if (chosen == 99) openBuyHereLink();
                           else if (chosen == 98) showLicenseActivationDialog();
                           else if (chosen == 95) openRemoteMixerOverlay();
                           else if (chosen == 96) confirmLinkedUndo(false);
                           else if (chosen == 283) audioProcessor.undoLastLocalMixAction();
                           else if (chosen == 2926)
                           {
                               const auto result = audioProcessor.undoLastReceivedProposal();
                               const auto message = result == AIAutoPanAudioProcessor::ProposalUndoResult::Restored
                                   ? "The latest applied directive's previous snapshot was restored on this track only. "
                                     "Host automation or subsequent changes may still alter the result."
                                   : result == AIAutoPanAudioProcessor::ProposalUndoResult::Changed
                                   ? "The snapshot is no longer the latest local undo entry, or this track's state "
                                     "has changed since the proposal. Nothing was restored. Normal live analysis can "
                                     "also change the state; use DAW history or a backup if needed."
                                   : "No applied directive snapshot is available in this session. Nothing was restored.";
                               juce::AlertWindow::showMessageBoxAsync(
                                   result == AIAutoPanAudioProcessor::ProposalUndoResult::Restored
                                       ? juce::MessageBoxIconType::InfoIcon : juce::MessageBoxIconType::WarningIcon,
                                   "Undo Applied Directive", message);
                           }
                           else if (chosen == 2928)
                           {
                               const auto result = audioProcessor.redoLastReceivedProposal();
                               const auto message = result == AIAutoPanAudioProcessor::ProposalUndoResult::Restored
                                   ? "The latest guarded directive redo snapshot was restored on this track only. "
                                     "Host automation or subsequent changes may still alter the result."
                                   : result == AIAutoPanAudioProcessor::ProposalUndoResult::Changed
                                   ? "The directive snapshot is no longer the latest local redo entry, or this track's "
                                     "state has changed since the undo. Nothing was restored."
                                   : "No guarded directive redo snapshot is available in this session. Nothing was restored.";
                               juce::AlertWindow::showMessageBoxAsync(
                                   result == AIAutoPanAudioProcessor::ProposalUndoResult::Restored
                                       ? juce::MessageBoxIconType::InfoIcon : juce::MessageBoxIconType::WarningIcon,
                                   "Redo Applied Directive", message);
                           }
                           else if (chosen == 2927) editSectionTimeline();
                           else if (chosen == 97) confirmLinkedUndo(true);
                           else if (chosen == 101) applyUiScaleFactor(0.85f, true);
                           else if (chosen == 102) applyUiScaleFactor(1.00f, true);
                           else if (chosen == 103) applyUiScaleFactor(1.15f, true);
                           else if (chosen == 104) applyUiScaleFactor(1.30f, true);
                           else if (chosen == 105) applyUiScaleFactor(1.50f, true);
                           else if (chosen == 110) audioProcessor.setDeltaListenMode(!audioProcessor.isDeltaListenMode());
                           else if (chosen == 111) audioProcessor.setListenReferenceMode(!audioProcessor.isListenReferenceMode());
                           else if (chosen == 112) openReferenceFileChooser();
                           else if (chosen == 113) audioProcessor.clearReferenceTrack();
                           else if (chosen == 114) audioProcessor.setRecordAiAutomationToHost(!audioProcessor.isRecordingAiAutomationToHost());
                           else if (chosen == 115) audioProcessor.resetLoudnessMeters();
                           else if (chosen >= 120 && chosen <= 127) audioProcessor.applyFactoryScenarioPreset(chosen - 120);
                           else if (chosen == 130) setCoachGeorgian(false);
                           else if (chosen == 131) setCoachGeorgian(true);
                           else if (chosen == 94) openPresetBrowserOverlay();
                           else if (chosen == 140) openBatchStemRenderChooser();
                           else if (chosen >= 141 && chosen <= 143) audioProcessor.selectReferenceBankSlot(chosen - 141);
                           else if (chosen == 144) audioProcessor.setReferenceChorusLoopOnly(!audioProcessor.isReferenceChorusLoopOnly());
                           else if (chosen == 145)
                           {
                               if (auto* p = audioProcessor.getAPVTS().getParameter("linearPhaseMaster"))
                               {
                                   const bool cur = audioProcessor.getAPVTS().getRawParameterValue("linearPhaseMaster")->load() > 0.5f;
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                   p->endChangeGesture();
                               }
                           }
                           else if (chosen == 146) audioProcessor.resetUserEq6Offsets();
                           else if (chosen == 150) { standaloneBarForced = !standaloneBarForced; resized(); repaint(); }
                           else if (chosen >= 151 && chosen <= 154)
                           {
                               static constexpr float kMatchVals[4] = { 0.0f, 35.0f, 65.0f, 100.0f };
                               if (auto* p = audioProcessor.getAPVTS().getParameter("refMatchAmount"))
                               {
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(p->convertTo0to1(kMatchVals[chosen - 151]));
                                   p->endChangeGesture();
                               }
                           }
                           else if (chosen == 155)
                           {
                               if (auto* p = audioProcessor.getAPVTS().getParameter("headphoneCrossfeed"))
                               {
                                   const bool cur = audioProcessor.getAPVTS().getRawParameterValue("headphoneCrossfeed")->load() > 0.5f;
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                   p->endChangeGesture();
                               }
                           }
                           else if (chosen == 156)
                           {
                               if (auto* p = audioProcessor.getAPVTS().getParameter("sectionSceneMorph"))
                               {
                                   const bool cur = audioProcessor.getAPVTS().getRawParameterValue("sectionSceneMorph")->load() > 0.5f;
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                   p->endChangeGesture();
                               }
                           }
                           else if (chosen == 157)
                           {
                               if (auto* p = audioProcessor.getAPVTS().getParameter("linearPhaseChannel"))
                               {
                                   const bool cur = audioProcessor.getAPVTS().getRawParameterValue("linearPhaseChannel")->load() > 0.5f;
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                   p->endChangeGesture();
                               }
                           }
                           else if (chosen == 158)
                           {
                               if (auto* p = audioProcessor.getAPVTS().getParameter("lookaheadDynamics"))
                               {
                                   const bool cur = audioProcessor.getAPVTS().getRawParameterValue("lookaheadDynamics")->load() > 0.5f;
                                   p->beginChangeGesture();
                                   p->setValueNotifyingHost(cur ? 0.0f : 1.0f);
                                   p->endChangeGesture();
                               }
                           }
                       });
}

bool AIAutoPanAudioProcessorEditor::isInterestedInFileDrag(const juce::StringArray& files)
{
    for (const auto& f : files)
    {
        const juce::File jf(f);
        if (jf.isDirectory() ||
            f.endsWithIgnoreCase(".wav") || f.endsWithIgnoreCase(".mp3") ||
            f.endsWithIgnoreCase(".flac") || f.endsWithIgnoreCase(".aiff") ||
            f.endsWithIgnoreCase(".aif"))
            return true;
    }
    return false;
}

void AIAutoPanAudioProcessorEditor::filesDropped(const juce::StringArray& files, int, int)
{
    std::vector<juce::File> audioFiles;
    auto isSupportedAudio = [](const juce::File& f) {
        return f.existsAsFile() &&
               (f.hasFileExtension(".wav") || f.hasFileExtension(".flac") ||
                f.hasFileExtension(".aiff") || f.hasFileExtension(".aif") ||
                f.hasFileExtension(".mp3"));
    };

    for (const auto& path : files)
    {
        const juce::File jf(path);
        if (jf.isDirectory())
        {
            for (const auto& child : jf.findChildFiles(juce::File::findFiles, false, "*.wav;*.flac;*.aiff;*.aif;*.mp3"))
                audioFiles.push_back(child);
        }
        else if (isSupportedAudio(jf))
        {
            audioFiles.push_back(jf);
        }
    }

    if (audioFiles.size() >= 2)
    {
        // v44.0: Dropping 2+ stems or a stem folder triggers Offline Batch Multi-Stem 24-Bit AI Mix & Master!
        runBatchStemRenderWithSaveDialog(std::move(audioFiles));
    }
    else if (audioFiles.size() == 1)
    {
        audioProcessor.loadReferenceTrack(audioFiles[0]);
    }
}

void AIAutoPanAudioProcessorEditor::timerCallback()
{
    cachedSnapshot = audioProcessor.getUIStateSnapshot();
    if (mixReviewOverlay.isVisible())
    {
        mixReviewOverlay.updatePreviewButton();
        mixReviewOverlay.updateAnalysisNotice(cachedSnapshot);
    }
    if (cachedSnapshot.loopAnalysisFailed && !loopAnalysisFailureReported)
        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
            "Loop Analysis Cancelled",
            "The loop changed, playback stopped or jumped, or no active audio was observed. "
            "The previous preview was kept.");
    loopAnalysisFailureReported = cachedSnapshot.loopAnalysisFailed;
    if (cachedSnapshot.standaloneRecordingInterrupted && !standaloneInterruptReported)
        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
            "Recording Interrupted",
            cachedSnapshot.standaloneRecordingWriteFailed
                ? "The WAV could not be written or finalized successfully. The file may be incomplete or unusable."
                : cachedSnapshot.standaloneRecordingRateChanged
                ? "Recording stopped because the audio-device sample rate changed. The partial WAV was retained."
                : "Recording stopped because the source or recording writer could not keep up. The WAV contains only the audio recorded before the interruption.");
    standaloneInterruptReported = cachedSnapshot.standaloneRecordingInterrupted;
    if (cachedSnapshot.standaloneReadError && !standaloneReadErrorReported)
        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
            "Standalone Read Error", "Playback stopped because the audio file could not be read.");
    standaloneReadErrorReported = cachedSnapshot.standaloneReadError;
    const bool invalidOutput = audioProcessor.hasSamplePeakGuardInvalidOutput();
    if (invalidOutput && !samplePeakGuardInvalidReported)
        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
            "Invalid Output Muted",
            "An output guard muted one or more non-finite output samples. "
            "Check the source and processing chain. The warning can be cleared in the guard menu.");
    samplePeakGuardInvalidReported = invalidOutput;
    const auto captureError = audioProcessor.takeLiveAbCaptureError();
    if (captureError != aiautopan::LiveAbLoudness::Error::None)
        juce::AlertWindow::showMessageBoxAsync(
            juce::MessageBoxIconType::WarningIcon, "A/B Measurement Not Saved",
            captureError == aiautopan::LiveAbLoudness::Error::Interrupted
                ? "The A/B side, master mode, reference audition, bypass, or render mode changed, or non-finite audio was detected."
                : "Play at least three seconds above -65 dBFS RMS in 100 ms windows, then finish while playback continues.");
    const bool invalidPins = audioProcessor.hasInvalidLivePinState();
    if (invalidPins && !invalidLivePinStateReported)
        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
            "Some Target Pins Were Not Restored",
            "The saved target values were missing or invalid. Check the target-pin menu before continuing.");
    invalidLivePinStateReported = invalidPins;
    const int contextMode = static_cast<int>(audioProcessor.getAPVTS().getRawParameterValue("mode")->load());
    const int contextRole = static_cast<int>(cachedSnapshot.effectiveRole);
    const int contextMotionSync = static_cast<int>(audioProcessor.getAPVTS().getRawParameterValue("motionSync")->load());
    if (contextMode != lastContextMode || contextRole != lastContextRole
        || contextMotionSync != lastContextMotionSync)
    {
        lastContextMode = contextMode;
        lastContextRole = contextRole;
        lastContextMotionSync = contextMotionSync;
        resized();
    }

    const bool sumBtnShouldShow = cachedSnapshot.masterBusMode;
    if (masterSummaryButton.isVisible() != sumBtnShouldShow)
    {
        masterSummaryButton.setVisible(sumBtnShouldShow);
        if (!sumBtnShouldShow && masterSummaryPage.isVisible())
            setMasterSummaryPageVisible(false);
        resized();
    }
    if (masterSummaryPage.isVisible())
    {
        masterSummaryButton.setButtonText("< Mix View");
        masterSummaryButton.setToggleState(true, juce::dontSendNotification);
        masterSummaryPage.refresh();
    }
    else
    {
        masterSummaryButton.setButtonText("AI Summary");
        masterSummaryButton.setToggleState(false, juce::dontSendNotification);
    }
    if (!trackNameEditor.isBeingEdited() && trackNameEditor.getText() != cachedSnapshot.trackName)
        trackNameEditor.setText(cachedSnapshot.trackName, juce::dontSendNotification);

    if (cachedSnapshot.listenRefActive)
        loadRefButton.setButtonText("PLAY REF");
    else if (cachedSnapshot.localRefAudioReady)
        loadRefButton.setButtonText("Ref: A/B");
    else
        loadRefButton.setButtonText(cachedSnapshot.refLoaded ? "Ref: ON" : "Load Ref");
    deltaButton.setToggleState(cachedSnapshot.deltaListenActive, juce::dontSendNotification);

    const auto* hoveredComp = juce::Desktop::getInstance().getMainMouseSource().getComponentUnderMouse();
    activeHoverCoachLine = buildHoverCoachText(hoveredComp);
    abButton.setButtonText("Mix " + juce::String(cachedSnapshot.activeMixSlot + 1));
    mixMasterModeBtn.setButtonText(cachedSnapshot.mixHeadroomEnabled ? "MIX -6dB" : "MASTER LOUD");
    const int curSoloId = audioProcessor.getStemSoloMode() + 1;
    if (stemSoloBox.getSelectedId() != curSoloId)
        stemSoloBox.setSelectedId(curSoloId, juce::dontSendNotification);
    mixMasterModeBtn.setToggleState(!cachedSnapshot.mixHeadroomEnabled, juce::dontSendNotification);

    if (cachedSnapshot.isLearning4Bars)
        learn4BarsButton.setButtonText("Learn " + juce::String(static_cast<int>(std::round(cachedSnapshot.learnProgress01 * 100.0f))) + "%");
    else if (cachedSnapshot.hasLearnedLock)
        learn4BarsButton.setButtonText("Locked 4B");
    else
        learn4BarsButton.setButtonText("Learn 4B");

    if (cachedSnapshot.isMasterListening)
    {
        const int totSec = static_cast<int>(std::floor(cachedSnapshot.masterListenSeconds));
        const juce::String tStr = juce::String(totSec / 60) + ":" + juce::String(totSec % 60).paddedLeft('0', 2);
        masterMixAllButton.setButtonText("Stop & Review " + tStr);
    }
    else if (cachedSnapshot.hasPendingMixReview)
        masterMixAllButton.setButtonText("Review Mix");
    else
        masterMixAllButton.setButtonText(cachedSnapshot.masterBusMode ? "Analyze & Master" : "Analyze Mix");

    if (autoMixAbButton.isVisible() != cachedSnapshot.autoMixAbAvailable)
    {
        autoMixAbButton.setVisible(cachedSnapshot.autoMixAbAvailable);
        revertProposalQuickBtn.setVisible(cachedSnapshot.autoMixAbAvailable);
        autoMixPreferenceButton.setVisible(cachedSnapshot.autoMixAbAvailable);
        resized();
    }
    if (cachedSnapshot.autoMixAbAvailable)
    {
        const bool showingPre = cachedSnapshot.autoMixAbShowingPre;
        const bool showingA = showingPre == blindAutoMixPreIsA;
        const int showingState = blindAutoMixAb
            ? (showingA ? 2 : 3)
            : (showingPre ? 1 : 0);
        const auto captureState = audioProcessor.getLiveAbCaptureState();
        const bool measuring = captureState != aiautopan::LiveAbLoudness::State::Idle;
        const bool measuredMatching = audioProcessor.isLiveAbMatchingEnabled();
        autoMixAbButton.setButtonText(measuring ? "MEASURE" : (blindAutoMixAb
            ? (showingA ? (measuredMatching ? "A MATCH" : "A ACTIVE")
                        : (measuredMatching ? "B MATCH" : "B ACTIVE"))
            : (showingPre ? (measuredMatching ? "PRE MATCH" : "PRE ACTIVE")
                          : (measuredMatching ? "POST MATCH" : "POST ACTIVE"))));
        autoMixAbButton.setTooltip(measuredMatching
            ? "Measured monitor matching is enabled on the master output. It affects real-time recordings; turn it off before bouncing."
            : "Switch between pre- and post-AutoMix. The default pre gain match is estimated, not measured output loudness.");
        autoMixAbButton.setColour(juce::TextButton::buttonColourId,
            blindAutoMixAb
                ? (showingA ? juce::Colour(0xFF0E7490) : juce::Colour(0xFF78350F))
                : (showingPre ? juce::Colour(0xFF78350F) : juce::Colour(0xFF0E7490)));
        autoMixPreferenceButton.setButtonText(ratedAutoMixAbState == showingState
            ? "Saved"
            : (blindAutoMixAb
                ? (showingA ? "Prefer A" : "Prefer B")
                : (showingPre ? "Prefer Pre" : "Prefer Post")));
    }

    if (autoFixFlashTicks > 0)
    {
        if (--autoFixFlashTicks == 0)
            autoFixButton.setButtonText("Fix My Mix");
    }
    else if (cachedSnapshot.autoDoctorJustHealed)
    {
        autoFixButton.setButtonText("Auto-Healed!");
    }
    else
    {
        autoFixButton.setButtonText("Fix My Mix");
    }

    radar.setScopeSnapshot(audioProcessor.getLatestScopeSnapshot(), scopeToggle.getToggleState());
    radar.updateSnapshot(cachedSnapshot);

    undoMixButton.setButtonText((!cachedSnapshot.canUndo && cachedSnapshot.canRedo) ? "Redo" : "Undo");
    undoMixButton.setEnabled(cachedSnapshot.canUndo || cachedSnapshot.canRedo);
    undoMixButton.setTooltip(cachedSnapshot.canUndo
        ? "Undo each linked instance's latest snapshot. Later edits can be overwritten. Ctrl+Z."
        : (cachedSnapshot.canRedo ? "Redo each linked instance's latest snapshot. Later edits can be overwritten. Ctrl+Y."
                                  : "No AI mix action is available to undo or redo yet."));
    verifyRenderButton.setEnabled(!renderVerificationInProgress);
    verifyRenderButton.setTooltip(renderVerificationInProgress
        ? "A render analysis is already running."
        : "Analyze a completed audio render; this does not play or modify the file.");
    remoteMixerButton.setButtonText("Mixer (" + juce::String(static_cast<int>(cachedSnapshot.allTracks.size())) + ")");

    if (remoteMixerOverlay.isVisible())
        remoteMixerOverlay.refreshTracks(cachedSnapshot.allTracks, cachedSnapshot.selfId);

    if (buyHereButton.isVisible() != cachedSnapshot.demoModeActive)
    {
        buyHereButton.setVisible(cachedSnapshot.demoModeActive);
        resized();
    }

    if (demoExpiredOverlay.isVisible() != cachedSnapshot.demoExpired)
    {
        demoExpiredOverlay.setVisible(cachedSnapshot.demoExpired);
        if (cachedSnapshot.demoExpired)
        {
            demoExpiredOverlay.setBounds(getLocalBounds());
            demoExpiredOverlay.toFront(false);
            if (licenseOverlay.isVisible())
                licenseOverlay.toFront(true);
        }
    }

    // v45.0: Standalone Transport Bar + Background Batch Render Progress Sync
    const bool showStBar = standaloneBarForced || cachedSnapshot.standaloneTransportVisible;
    if (standaloneLoadBtn.isVisible() != showStBar)
        resized();

    standalonePlayBtn.setButtonText(cachedSnapshot.standalonePlaying ? "Pause" : "Play");
    standalonePlayBtn.setEnabled(cachedSnapshot.standaloneFileLoaded);
    standaloneLoopBtn.setToggleState(cachedSnapshot.standaloneLooping, juce::dontSendNotification);
    if (!standaloneSeekSlider.isMouseButtonDown())
        standaloneSeekSlider.setValue(cachedSnapshot.standalonePosition01, juce::dontSendNotification);
    standaloneSeekSlider.setEnabled(cachedSnapshot.standaloneFileLoaded);
    standaloneRecBtn.setButtonText(cachedSnapshot.standaloneRecording ? "Stop Rec" : "Rec WAV");
    standaloneRecBtn.setColour(juce::TextButton::textColourOffId,
                               cachedSnapshot.standaloneRecording ? kAccentRose : kTextPrimary);

    if (cachedSnapshot.batchRenderActive && !batchProgressOverlay.isVisible())
    {
        batchProgressOverlay.setBounds(getLocalBounds());
        batchProgressOverlay.setVisible(true);
        batchProgressOverlay.toFront(true);
    }
    if (batchProgressOverlay.isVisible())
        batchProgressOverlay.repaint();

    if (cachedSnapshot.batchRenderCompleted)
    {
        audioProcessor.acknowledgeBatchRenderDone();
        batchProgressOverlay.setVisible(false);
        const auto res = cachedSnapshot.lastBatchResult;
        juce::String summary;
        if (res.cancelled)
        {
            summary = "Offline Batch Render cancelled by user.";
        }
        else if (res.success)
        {
            summary << "Offline AI Mix & Master Completed!\n\n"
                    << "Stems Mixed : " << res.renderedStemCount
                    << (res.neuralSeparationUsed ? " [Neural 4-Stem]" : "")
                    << (res.exportedStemFilesCount > 0 ? (" (+" + juce::String(res.exportedStemFilesCount) + " individual stems exported)") : "") << "\n"
                    << "Master LUFS : " << juce::String(res.masterIntegratedLufs, 1) << " LUFS-I"
                    << "   |   LRA: " << juce::String(res.masterLoudnessRangeLu, 1) << " LU"
                    << "   |   True-Peak: " << juce::String(res.masterMaxTruePeakDbTp, 2) << " dBTP"
                    << "\n\nMeasured from the exported master. True-peak and loudness targets are not guaranteed.";

            if (pendingBatchCodecAuditionFile.existsAsFile())
            {
                const auto auditionFile = pendingBatchCodecAuditionFile;
                pendingBatchCodecAuditionFile = juce::File();
                const auto cancel = renderVerificationCancelFlag;
                cancel->store(false, std::memory_order_relaxed);
                if (renderVerificationPool == nullptr)
                    renderVerificationPool = std::make_unique<juce::ThreadPool>(1);
                const double hostRate = audioProcessor.getSampleRate();
                juce::Component::SafePointer<AIAutoPanAudioProcessorEditor> safeThis(this);
                renderVerificationPool->addJob([safeThis, cancel, auditionFile, hostRate]() {
                    auto codecRes = aiautopan::prepareCodecAudition(auditionFile, cancel.get(), hostRate);
                    if (cancel->load(std::memory_order_relaxed))
                        return;
                    juce::MessageManager::callAsync([safeThis, codecRes = std::move(codecRes)]() mutable {
                        if (safeThis == nullptr || !codecRes.data)
                            return;
                        if (safeThis->audioProcessor.installCodecAudition(std::move(codecRes.data)))
                            safeThis->startCodecAudition(2);
                    });
                });
            }
        }
        else
        {
            pendingBatchCodecAuditionFile = juce::File();
            summary = res.summaryReport.empty()
                ? "Offline Batch Render could not read one or more selected audio files or write output."
                : juce::String(res.summaryReport);
        }
        juce::AlertWindow::showMessageBoxAsync(
            res.success ? juce::MessageBoxIconType::InfoIcon : juce::MessageBoxIconType::WarningIcon,
            "Smartass VST - Offline Batch Multi-Stem AI Renderer",
            summary);
    }

    repaint();
}

void AIAutoPanAudioProcessorEditor::paint(juce::Graphics& g)
{
    juce::ColourGradient backdrop(kBgDark, 0.0f, 0.0f,
                                  juce::Colour(0xFF10151A), 0.0f,
                                  static_cast<float>(getHeight()), false);
    g.setGradientFill(backdrop);
    g.fillAll();

    // 2-Row Spacious Studio Header (80px tall)
    auto header = getLocalBounds().removeFromTop(80);
    juce::ColourGradient headerFill(juce::Colour(0xFF171D23), 0.0f, 0.0f,
                                    juce::Colour(0xFF11161B), static_cast<float>(getWidth()), 80.0f, false);
    g.setGradientFill(headerFill);
    g.fillRect(header);
    g.setColour(kAccentCyan.withAlpha(0.80f));
    g.fillRoundedRectangle(8.0f, 10.0f, 3.0f, 56.0f, 1.5f);
    g.setColour(kAccentCyan.withAlpha(0.10f));
    g.fillRect(12.0f, 0.0f, 154.0f, 80.0f);
    g.setColour(kPanelBorder.withAlpha(0.55f));
    g.drawLine(12.0f, 41.0f, static_cast<float>(getWidth()) - 12.0f, 41.0f, 1.0f);
    g.setColour(kPanelBorder);
    g.drawLine(0.0f, 80.0f, static_cast<float>(getWidth()), 80.0f, 1.2f);

    if (brandIcon.isValid())
        g.drawImageWithin(brandIcon, 12, 8, 26, 26, juce::RectanglePlacement::centred);

    if (!standaloneKeyTempoRect.isEmpty() && cachedSnapshot.keyTempoSummary.isNotEmpty())
    {
        g.setColour(juce::Colour(0xFF0A0F1A));
        g.fillRoundedRectangle(standaloneKeyTempoRect.toFloat(), 4.0f);
        g.setColour(cachedSnapshot.keyTempoPinned ? kWarnAmber : kPanelBorder);
        g.drawRoundedRectangle(standaloneKeyTempoRect.toFloat(), 4.0f, 1.0f);
        g.setColour(cachedSnapshot.keyTempoPinned ? kWarnAmber : kAccentCyan);
        g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
        g.drawText(cachedSnapshot.keyTempoSummary, standaloneKeyTempoRect, juce::Justification::centred);
    }

    g.setColour(kAccentCyan);
    g.setFont(juce::FontOptions(cachedSnapshot.demoModeActive ? 14.5f : 15.5f, juce::Font::bold));
    g.drawText(cachedSnapshot.demoModeActive ? "SMARTASS DEMO" : "SMARTASS VST",
               43, 8, 142, 26, juce::Justification::centredLeft);

    if (cachedSnapshot.demoModeActive)
    {
        const bool exp = cachedSnapshot.demoExpired;
        const juce::Colour badgeCol = exp ? kAccentRose : kWarnAmber;
        const juce::String demoTxt = exp
            ? "14-DAY DEMO EXPIRED"
            : ("DEMO  •  " + juce::String(cachedSnapshot.demoDaysRemaining)
               + (cachedSnapshot.demoDaysRemaining == 1 ? " DAY LEFT" : " DAYS LEFT"));
        auto pill = juce::Rectangle<float>(14.0f, 48.0f, 156.0f, 20.0f);
        g.setColour(badgeCol.withAlpha(0.18f));
        g.fillRoundedRectangle(pill, 4.5f);
        g.setColour(badgeCol);
        g.drawRoundedRectangle(pill, 4.5f, 1.1f);
        g.setFont(juce::FontOptions(10.0f, juce::Font::bold));
        g.drawText(demoTxt, pill, juce::Justification::centred);
    }
    else
    {
        g.setColour(cachedSnapshot.stemRescueActive ? kAccentViolet : kTextMuted);
        g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
        g.drawText(cachedSnapshot.stemRescueActive ? "10-STEM AI RESCUE" : (easyViewMode ? "EASY MIX VIEW" : "AI MIX DIRECTOR"),
                   14, 48, 165, 20, juce::Justification::centredLeft);
    }

    // Right side AI Telemetry + Mix Doctor Panel (exact match with resized())
    const bool showStBar = standaloneBarForced || cachedSnapshot.standaloneTransportVisible;
    const int stBarH = showStBar ? 28 : 0;
    const int deckH = easyViewMode ? 156 : 228;
    constexpr int footerH = 28;
    auto content = getLocalBounds();
    content.removeFromTop(80);
    content.removeFromBottom(footerH + stBarH);
    content = content.reduced(12);
    content.removeFromBottom(deckH + 10);
    const int navWidth = easyViewMode ? 0 : (getWidth() < 1145 ? 128 : 148);
    if (navWidth > 0)
    {
        const auto navCard = content.removeFromLeft(navWidth).toFloat();
        drawGlassCard(g, navCard, 12.0f);
        g.setColour(kPanelBorder);
        g.drawRoundedRectangle(navCard.reduced(0.5f), 12.0f, 1.0f);

        auto navHeader = navCard.reduced(12.0f).removeFromTop(44.0f);
        g.setColour(kTextMuted);
        g.setFont(juce::FontOptions(9.5f, juce::Font::bold));
        g.drawText("WORKSPACE", navHeader.removeFromTop(16.0f), juce::Justification::centredLeft);
        const juce::String currentSection = masterSummaryPage.isVisible()
            ? "Master summary"
            : (activeProTab == 0 ? "Stereo stage"
               : activeProTab == 1 ? "Tone & EQ"
               : activeProTab == 2 ? "Dynamics"
                                   : "Space & stems");
        g.setColour(kTextPrimary);
        g.setFont(juce::FontOptions(12.0f, juce::Font::bold));
        g.drawText(currentSection, navHeader, juce::Justification::centredLeft, true);

        auto navItems = navCard.reduced(8.0f, 0.0f);
        navItems.removeFromTop(62.0f);
        const bool showSummaryTab = cachedSnapshot.masterBusMode;
        const int activeIndex = masterSummaryPage.isVisible() ? 4 : activeProTab;
        const int itemCount = showSummaryTab ? 5 : 4;
        const int itemHeight = 42;
        const int itemGap = 6;
        for (int i = 0; i < itemCount; ++i)
        {
            auto item = navItems.removeFromTop(itemHeight);
            if (i == activeIndex)
            {
                juce::ColourGradient navGrad(kAccentCyan.withAlpha(0.20f), static_cast<float>(item.getX()), static_cast<float>(item.getY()),
                                             kAccentViolet.withAlpha(0.08f), static_cast<float>(item.getRight()), static_cast<float>(item.getBottom()), false);
                g.setGradientFill(navGrad);
                g.fillRoundedRectangle(item.toFloat(), 7.0f);
                g.setColour(kAccentCyan.withAlpha(0.45f));
                g.drawRoundedRectangle(item.toFloat().reduced(0.5f), 7.0f, 1.0f);
                g.setColour(kAccentCyan.withAlpha(0.28f));
                g.fillRoundedRectangle(static_cast<float>(item.getX()) - 1.0f, static_cast<float>(item.getY() + 6), 5.0f,
                                       static_cast<float>(item.getHeight() - 12), 2.5f);
                g.setColour(kAccentCyan);
                g.fillRoundedRectangle(static_cast<float>(item.getX()), static_cast<float>(item.getY() + 8), 3.0f,
                                       static_cast<float>(item.getHeight() - 16), 1.5f);
            }
            if (i + 1 < itemCount)
                navItems.removeFromTop(itemGap);
        }
    }
    if (navWidth > 0)
        content.removeFromLeft(12);
    auto rightPanel = content.removeFromRight(320).toFloat();
    content.removeFromRight(12);
    auto workflow = content.removeFromTop(30);
    workflow.removeFromLeft(126);
    workflow.removeFromRight(106);
    const std::array<juce::String, 3> workflowSteps {
        cachedSnapshot.isMasterListening ? "1 ANALYZE  ACTIVE" : "1 ANALYZE",
        cachedSnapshot.hasPendingMixReview ? "2 REVIEW  READY" : "2 REVIEW",
        "3 APPLY IN REVIEW"
    };
    for (size_t i = 0; i < workflowSteps.size(); ++i)
    {
        auto step = workflow.removeFromLeft(workflow.getWidth() / static_cast<int>(workflowSteps.size() - i));
        const bool active = (i == 0 && cachedSnapshot.isMasterListening)
                         || (i == 1 && cachedSnapshot.hasPendingMixReview);
        g.setColour(active ? kAccentCyan : kTextPrimary);
        g.setFont(juce::FontOptions(10.0f, juce::Font::bold));
        g.drawText(workflowSteps[i], step.reduced(2, 0), juce::Justification::centred, true);
    }

    drawGlassCard(g, rightPanel, 10.0f);
    g.setColour(kPanelBorder);
    g.drawRoundedRectangle(rightPanel.reduced(0.5f), 10.0f, 1.0f);

    auto inner = rightPanel.reduced(12.0f);

    // 1. AI Role Badge + Phase Guard Pill
    const auto& roleProf = aiautopan::getRoleProfile(cachedSnapshot.effectiveRole);
    const juce::Colour roleCol(roleProf.argbColor);

    auto roleHeader = inner.removeFromTop(16.0f);
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
    g.drawText(juce::String::fromUTF8("ROLE  \xe2\x80\xa2  ") + aiautopan::getStudioFlavorName(cachedSnapshot.resolvedStudioFlavor),
               roleHeader.removeFromLeft(195.0f), juce::Justification::centredLeft, true);

    g.setColour(cachedSnapshot.phaseGuardActive ? kWarnAmber : kAccentGreen);
    g.drawText(cachedSnapshot.phaseGuardActive ? "PHASE GUARD!" : "PHASE SAFE",
               roleHeader, juce::Justification::centredRight);

    auto badgeRect = inner.removeFromTop(28.0f);
    g.setColour(roleCol.withAlpha(0.20f));
    g.fillRoundedRectangle(badgeRect, 6.0f);
    g.setColour(roleCol);
    g.drawRoundedRectangle(badgeRect, 6.0f, 1.3f);
    g.setFont(juce::FontOptions(13.5f, juce::Font::bold));
    const int confPct = static_cast<int>(std::round(cachedSnapshot.effectiveRoleConfidence * 100.0f));
    const bool roleNeedsReview = cachedSnapshot.features.isActive
                              && !cachedSnapshot.effectiveRoleManuallySet
                              && cachedSnapshot.effectiveRoleConfidence < 0.50f;
    const juce::String roleScore = cachedSnapshot.effectiveRoleManuallySet
        ? "  (MANUAL)"
        : ("  AI score " + juce::String(confPct) + "%" + (roleNeedsReview ? " - CHECK ROLE" : ""));
    const juce::String roleText = juce::String(roleProf.name) + (cachedSnapshot.features.isActive
                                   ? roleScore
                                   : "  (Idle)");
    if (roleNeedsReview)
        g.setColour(kWarnAmber);
    g.drawText(roleText, badgeRect, juce::Justification::centred);

    inner.removeFromTop(6.0f);

    // 2. 8-Band Spectrum + Unmasking EQ Carve + Conflict Inspector Overlay + Ref Curve
    const aiautopan::MixTrackSnapshot* inspectedTrack = nullptr;
    if (inspectedTrackId != 0)
    {
        for (const auto& t : cachedSnapshot.allTracks)
            if (t.instanceId == inspectedTrackId)
                inspectedTrack = &t;
    }

    g.setColour(inspectedTrack != nullptr ? kWarnAmber : kTextMuted);
    g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
    const juce::String specTitle = (inspectedTrack != nullptr)
        ? ("VS " + juce::String(inspectedTrack->trackName).toUpperCase().substring(0, 14) + " (CONFLICT)")
        : (cachedSnapshot.refLoaded ? "SPECTRUM + FILTER + REF" : "SPECTRUM + FILTER SETTINGS");
    g.drawText(specTitle, inner.removeFromTop(16.0f), juce::Justification::centredLeft);

    auto specRect = inner.removeFromTop(56.0f);
    lastSpecRect = specRect;
    g.setColour(juce::Colour(0xFF0A0F1A));
    g.fillRoundedRectangle(specRect, 5.0f);

    const float barGap = 4.0f;
    const float barW = (specRect.getWidth() - barGap * 9.0f) / 8.0f;
    for (int b = 0; b < aiautopan::kNumFreqBands; ++b)
    {
        const float energy = std::clamp(cachedSnapshot.features.bandEnergies[static_cast<size_t>(b)] * 2.6f, 0.04f, 1.0f);
        const float h = energy * (specRect.getHeight() - 8.0f);
        const float bx = specRect.getX() + barGap + static_cast<float>(b) * (barW + barGap);
        const float by = specRect.getBottom() - 4.0f - h;
        g.setColour(roleCol.interpolatedWith(kAccentCyan, static_cast<float>(b) / 7.0f));
        g.fillRoundedRectangle(bx, by, barW, h, 2.0f);

        if (inspectedTrack != nullptr)
        {
            const float otherE = std::clamp(inspectedTrack->bandEnergies[static_cast<size_t>(b)] * 2.6f, 0.04f, 1.0f);
            const float otherH = otherE * (specRect.getHeight() - 8.0f);
            const float otherY = specRect.getBottom() - 4.0f - otherH;
            g.setColour(kWarnAmber.withAlpha(0.85f));
            g.drawRoundedRectangle(bx, otherY, barW, otherH, 2.0f, 1.4f);

            const float clashH = std::min(h, otherH);
            if (clashH > 12.0f)
            {
                g.setColour(kWarnAmber.withAlpha(0.28f));
                g.fillRoundedRectangle(bx, specRect.getBottom() - 4.0f - clashH, barW, clashH, 2.0f);
            }
        }

        const float dipDb = cachedSnapshot.unmaskBandGainsDb[static_cast<size_t>(b)];
        if (dipDb < -0.15f)
        {
            const float dipH = std::clamp(-dipDb / 6.0f, 0.0f, 1.0f) * (specRect.getHeight() * 0.55f);
            g.setColour(kAccentRose.withAlpha(0.75f));
            g.fillRoundedRectangle(bx, specRect.getY() + 3.0f, barW, dipH, 2.0f);
        }

        if (cachedSnapshot.refLoaded)
        {
            const float refE = std::clamp(cachedSnapshot.refBands[static_cast<size_t>(b)] * 2.6f, 0.04f, 1.0f);
            const float refY = specRect.getBottom() - 4.0f - refE * (specRect.getHeight() - 8.0f);
            g.setColour(kWarnAmber);
            g.drawLine(bx, refY, bx + barW, refY, 2.0f);
        }
    }

    // v12.0 Live 6-Band Intelligent AI Pocket EQ Curve Overlay (green boosts / rose cuts)
    {
        const float midY = specRect.getCentreY();
        g.setColour(kPanelBorder.withAlpha(0.45f));
        g.drawHorizontalLine(static_cast<int>(midY), specRect.getX() + 4.0f, specRect.getRight() - 4.0f);

        juce::Path eqPath;
        for (int k = 0; k < 6; ++k)
        {
            const float fx = specRect.getX() + 10.0f + (specRect.getWidth() - 20.0f) * (static_cast<float>(k) / 5.0f);
            const float db = std::clamp(cachedSnapshot.aiEq6Db[static_cast<size_t>(k)], -6.0f, 6.0f);
            const float fy = midY - (db / 6.0f) * (specRect.getHeight() * 0.42f);
            if (k == 0)
                eqPath.startNewSubPath(fx, fy);
            else
                eqPath.lineTo(fx, fy);

            const bool userTouched = std::abs(cachedSnapshot.userEq6OffsetsDb[static_cast<size_t>(k)]) > 0.08f;
            g.setColour(db >= 0.0f ? kAccentGreen : kAccentRose);
            g.fillEllipse(fx - 3.2f, fy - 3.2f, 6.4f, 6.4f);
            if (userTouched || draggingEqBand == k)
            {
                g.setColour(kWarnAmber);
                g.drawEllipse(fx - 5.2f, fy - 5.2f, 10.4f, 10.4f, 1.4f);
            }
        }
        juce::Path eqFill(eqPath);
        eqFill.lineTo(specRect.getRight() - 10.0f, specRect.getBottom() - 4.0f);
        eqFill.lineTo(specRect.getX() + 10.0f, specRect.getBottom() - 4.0f);
        eqFill.closeSubPath();
        juce::ColourGradient eqGrad(kAccentCyan.withAlpha(0.14f), specRect.getCentreX(), specRect.getY() + 6.0f,
                                    juce::Colours::transparentBlack, specRect.getCentreX(), specRect.getBottom() - 4.0f, false);
        g.setGradientFill(eqGrad);
        g.fillPath(eqFill);
        g.setColour(kAccentGreen.withAlpha(0.88f));
        g.strokePath(eqPath, juce::PathStrokeType(1.9f));

        // Modular Before/After 8-band spectrum contour + 24-band surgical dynamic unmasking GR heatmap
        aiautopan::ui::drawBeforeAfterSpectrumTrace(
            g, specRect, cachedSnapshot.features.bandEnergies,
            cachedSnapshot.unmaskBandGainsDb, kAccentCyan);
        aiautopan::ui::drawSurgicalMaskingHeatmap(
            g, specRect, cachedSnapshot.unmask24Db,
            cachedSnapshot.masterBusMode, kAccentRose, kWarnAmber);
        aiautopan::ui::drawSurgicalBandPins(
            g, specRect, audioProcessor.getSurgicalBandExclusions(), kWarnAmber);
        aiautopan::ui::drawPairwiseSidechainBankOverlay(
            g, specRect, cachedSnapshot.pairwiseScCenterHz,
            cachedSnapshot.pairwiseScQ, cachedSnapshot.pairwiseScGrDb, kAccentCyan);
    }

    inner.removeFromTop(6.0f);

    // 3. Sidechain / AI Comp GR + De-Harsh Telemetry
    auto scRow = inner.removeFromTop(16.0f);
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
    const juce::String grLabel = cachedSnapshot.masterBusMode ? "GLUE " : "SC ";
    g.drawText(grLabel + juce::String(cachedSnapshot.sidechainGrDb, 1)
               + " | C " + juce::String(cachedSnapshot.aiCompGrDb, 1)
               + " | R " + juce::String(static_cast<int>(std::round(cachedSnapshot.grooveScReleaseMs))) + "ms",
               scRow.removeFromLeft(205.0f), juce::Justification::centredLeft);
    g.setColour(kAccentCyan);
    g.drawText("HARSH: " + juce::String(cachedSnapshot.resonanceDipDb, 1) + " dB",
               scRow, juce::Justification::centredRight);

    auto grBar = inner.removeFromTop(9.0f);
    g.setColour(juce::Colour(0xFF0A0F1A));
    g.fillRoundedRectangle(grBar, 3.0f);
    const float grFrac = std::clamp(-cachedSnapshot.sidechainGrDb / 12.0f, 0.0f, 1.0f);
    const float compFrac = std::clamp(-cachedSnapshot.aiCompGrDb / 12.0f, 0.0f, 1.0f);
    if (grFrac > 0.01f)
    {
        g.setColour(kAccentViolet);
        g.fillRoundedRectangle(grBar.getX() + 1.0f, grBar.getY() + 1.5f,
                               grFrac * (grBar.getWidth() - 2.0f), grBar.getHeight() * 0.45f, 1.5f);
    }
    if (compFrac > 0.01f)
    {
        g.setColour(kAccentCyan);
        g.fillRoundedRectangle(grBar.getX() + 1.0f, grBar.getCentreY() + 0.5f,
                               compFrac * (grBar.getWidth() - 2.0f), grBar.getHeight() * 0.45f, 1.5f);
    }

    inner.removeFromTop(4.0f);

    // 3b. Pitch/Note + LUFS/PLR
    auto metaRow = inner.removeFromTop(17.0f);
    g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
    g.setColour(kAccentCyan);
    const juce::String noteStr = (cachedSnapshot.midiNote >= 0)
        ? (juce::String(aiautopan::midiNoteToName(cachedSnapshot.midiNote)) + " (" + juce::String(static_cast<int>(std::round(cachedSnapshot.fundamentalHz))) + "Hz)")
        : "--";
    g.drawText("KEY: " + noteStr, metaRow.removeFromLeft(130.0f), juce::Justification::centredLeft);
    g.setColour(kTextPrimary);
    const juce::String tpInfo = (cachedSnapshot.maxTruePeakDbTp > -80.0f)
        ? (" | " + juce::String(cachedSnapshot.maxTruePeakDbTp, 1) + " dBTP")
        : (" | est. " + juce::String(cachedSnapshot.spotifyPenaltyDb, 1) + " dB");
    const float shownLufs = (cachedSnapshot.integratedLufs > -65.0f)
        ? cachedSnapshot.integratedLufs
        : cachedSnapshot.shortTermLufs;
    g.drawText(juce::String(shownLufs, 1) + (cachedSnapshot.integratedLufs > -65.0f ? " LUFS-I" : " LUFS-S") + tpInfo,
               metaRow, juce::Justification::centredRight, true);

    inner.removeFromTop(4.0f);
    inner.removeFromTop(24.0f); // Space for LUFS Target + Limiter Char dropdowns
    inner.removeFromTop(6.0f);

    // 4. AI Mix Doctor Live Diagnostics Card + Mix Health Score Pill
    auto docHeader = inner.removeFromTop(22.0f);
    g.setColour(kAccentCyan);
    g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
    g.drawText(cachedSnapshot.autoDoctorEnabled ? "DOCTOR (AUTO)" : "MIX DOCTOR",
               docHeader.removeFromLeft(102.0f), juce::Justification::centredLeft);

    const int health = cachedSnapshot.mixHealthScore;
    const juce::Colour healthCol = (health >= 80) ? kAccentGreen : (health >= 55 ? kWarnAmber : kAccentRose);
    auto healthPill = docHeader.removeFromLeft(96.0f).reduced(2.0f, 1.0f);
    g.setColour(healthCol.withAlpha(0.20f));
    g.fillRoundedRectangle(healthPill, 5.0f);
    g.setColour(healthCol);
    g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
    g.drawText(juce::String(cachedSnapshot.scorecard.grade) + "  •  " + juce::String(health) + "%", healthPill, juce::Justification::centred);

    inner.removeFromTop(4.0f);

    auto docBox = inner.removeFromTop(58.0f);
    g.setColour(juce::Colour(0xFF0A0F1A));
    g.fillRoundedRectangle(docBox, 6.0f);
    g.setColour(kPanelBorder);
    g.drawRoundedRectangle(docBox, 6.0f, 1.0f);

    auto docInner = docBox.reduced(7.0f, 4.0f);
    g.setFont(juce::FontOptions(11.0f));
    const size_t alertCount = std::min<size_t>(2, cachedSnapshot.mixDoctorAlerts.size());
    const float rowH = alertCount <= 1 ? docInner.getHeight() : (docInner.getHeight() * 0.5f);
    for (size_t i = 0; i < alertCount; ++i)
    {
        const juce::String alert(cachedSnapshot.mixDoctorAlerts[i]);
        const bool healthy = alert.containsIgnoreCase("healthy") || alert.startsWithIgnoreCase("OK:");
        g.setColour(healthy ? kAccentGreen : kWarnAmber);
        g.drawFittedText((healthy ? "• " : "! ") + alert,
                         docInner.removeFromTop(rowH).toNearestInt(),
                         juce::Justification::centredLeft, 2, 0.90f);
    }

    inner.removeFromTop(6.0f);

    // 5. Real-Time 4-Stem Rescue Telemetry (when 4-Stem AI ON) OR Stem Group Energy Strip
    auto stemRow = inner.removeFromTop(32.0f);
    if (cachedSnapshot.stemRescueActive)
    {
        static constexpr const char* kRescueLabels[4] = { "BASS", "DRUM", "VOX", "SYN" };
        const float cellW = stemRow.getWidth() / 4.0f;
        g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
        for (int s = 0; s < 4; ++s)
        {
            auto cell = stemRow.withX(stemRow.getX() + static_cast<float>(s) * cellW).withWidth(cellW - 4.0f);
            const float gDb = cachedSnapshot.stemTelemetry.aiAutoGainsDb[static_cast<size_t>(s)];
            const juce::String sign = (gDb >= 0.0f) ? "+" : "";
            g.setColour(kAccentViolet.brighter(0.25f));
            g.drawText(juce::String(kRescueLabels[s]) + " " + sign + juce::String(gDb, 1),
                       cell.removeFromTop(16.0f), juce::Justification::centred);
            g.setColour(juce::Colour(0xFF0A0F1A));
            g.fillRoundedRectangle(cell, 3.0f);
            const float lvl = std::clamp(cachedSnapshot.stemTelemetry.stemLevels[static_cast<size_t>(s)], 0.0f, 1.0f);
            if (lvl > 0.02f)
            {
                g.setColour(kAccentCyan.interpolatedWith(kAccentViolet, static_cast<float>(s) * 0.30f));
                g.fillRoundedRectangle(cell.getX() + 1.0f, cell.getY() + 1.0f,
                                       lvl * (cell.getWidth() - 2.0f), cell.getHeight() - 2.0f, 2.5f);
            }
        }
    }
    else
    {
        static constexpr const char* kStemLabels[5] = { "DRM", "BAS", "SYN", "VOX", "FX" };
        const float stemW = stemRow.getWidth() / 5.0f;
        g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
        for (int s = 0; s < 5; ++s)
        {
            auto cell = stemRow.withX(stemRow.getX() + static_cast<float>(s) * stemW).withWidth(stemW - 4.0f);
            g.setColour(kTextMuted);
            g.drawText(kStemLabels[s], cell.removeFromTop(15.0f), juce::Justification::centred);
            g.setColour(juce::Colour(0xFF0A0F1A));
            g.fillRoundedRectangle(cell, 3.0f);
            const float lvl = std::clamp(cachedSnapshot.stemGroupLevels[static_cast<size_t>(s)], 0.0f, 1.0f);
            float& peakHold = stemGroupPeaks[static_cast<size_t>(s)];
            peakHold = std::max(lvl, peakHold * 0.94f);
            const auto barCol = kAccentCyan.interpolatedWith(kAccentViolet, static_cast<float>(s) * 0.22f);
            constexpr int kSegments = 6;
            const float segGap = 1.5f;
            const float segW = (cell.getWidth() - 2.0f - segGap * (kSegments - 1)) / static_cast<float>(kSegments);
            const int litCount = static_cast<int>(std::ceil(lvl * static_cast<float>(kSegments)));
            for (int seg = 0; seg < kSegments; ++seg)
            {
                const float sx = cell.getX() + 1.0f + static_cast<float>(seg) * (segW + segGap);
                const bool lit = (lvl > 0.02f && seg < litCount);
                g.setColour(lit ? barCol.withAlpha(seg == litCount - 1 ? 1.0f : 0.82f)
                                : juce::Colour(0xFF171E28));
                g.fillRoundedRectangle(sx, cell.getY() + 1.5f, segW, cell.getHeight() - 3.0f, 1.5f);
            }
            if (peakHold > 0.04f)
            {
                const float px = cell.getX() + 1.0f + peakHold * (cell.getWidth() - 3.0f);
                g.setColour(juce::Colours::white.withAlpha(0.75f));
                g.drawLine(px, cell.getY() + 1.5f, px, cell.getBottom() - 1.5f, 1.3f);
            }
        }
    }
    inner.removeFromTop(6.0f);

    auto linkHeader = inner.removeFromTop(16.0f);
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
    g.drawText("LINKED (" + juce::String(static_cast<int>(cachedSnapshot.allTracks.size())) + ")",
               linkHeader.removeFromLeft(88.0f), juce::Justification::centredLeft);

    const bool allClean = cachedSnapshot.clippingTrackName.isEmpty();
    g.setColour(cachedSnapshot.stemRescueActive ? kAccentViolet.brighter(0.2f) : (allClean ? kAccentGreen : kWarnAmber));
    const juce::String rightHeaderTxt = cachedSnapshot.stemRescueActive
        ? ("NOISE FLR " + juce::String(cachedSnapshot.stemTelemetry.adaptiveNoiseFloorDb, 0) + "dB")
        : (allClean ? "ALL TRACKS CLEAN" : ("HOT: " + cachedSnapshot.clippingTrackName.substring(0, 12)));
    g.drawText(rightHeaderTxt,
               linkHeader, juce::Justification::centredRight, true);

    g.setFont(juce::FontOptions(11.0f));
    int shown = 0;
    for (const auto& t : cachedSnapshot.allTracks)
    {
        if (inner.getHeight() < 17.0f || shown >= 5)
            break;
        auto row = inner.removeFromTop(18.0f);
        const auto& rp = aiautopan::getRoleProfile(t.role);
        const bool isSelf = (t.instanceId == cachedSnapshot.selfId);

        g.setColour(juce::Colour(rp.argbColor));
        g.fillEllipse(row.getX(), row.getCentreY() - 3.5f, 7.0f, 7.0f);

        const juce::String star = (t.userPriority == 1) ? "* " : "";
        const juce::String tag = (!t.isActive) ? ""
                               : (t.rmsDb > -4.5f ? " [HOT]"
                               : (t.resonanceSeverity > 0.45f ? " [HARSH]"
                               : ((t.bandEnergies[2] > 0.28f && t.role != aiautopan::InstrumentRole::Kick && t.role != aiautopan::InstrumentRole::Sub808) ? " [MUD]" : "")));
        g.setColour(isSelf ? kTextPrimary : kTextMuted);
        g.drawText(star + juce::String(t.trackName).substring(0, 12) + tag,
                   row.withTrimmedLeft(12.0f).withTrimmedRight(92.0f),
                   juce::Justification::centredLeft, true);

        const juce::String gTxt = (t.role == aiautopan::InstrumentRole::MasterBus)
            ? ""
            : ((t.autoGainDb >= 0.0f ? "+" : "") + juce::String(t.autoGainDb, 1) + "dB");
        g.setColour(kTextMuted);
        g.drawText(gTxt, row.removeFromRight(48.0f), juce::Justification::centredRight);

        g.setColour(kAccentCyan);
        g.drawText(t.role == aiautopan::InstrumentRole::MasterBus ? "MSTR" : formatPanText(t.currentPan),
                   row.removeFromRight(42.0f),
                   juce::Justification::centredRight);
        ++shown;
    }

    // Bottom Control Deck backdrop
    auto deckHost = getLocalBounds();
    auto footerBar = deckHost.removeFromBottom(footerH);
    if (showStBar)
    {
        auto stRect = deckHost.removeFromBottom(28);
        g.setColour(juce::Colour(0xFF0A1220));
        g.fillRect(stRect);
        g.setColour(kPanelBorder);
        g.drawLine(0.0f, static_cast<float>(stRect.getY()), static_cast<float>(getWidth()), static_cast<float>(stRect.getY()), 1.0f);
        g.setColour(cachedSnapshot.standaloneFileLoaded ? kAccentCyan : kTextMuted);
        g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
        const juce::String stName = cachedSnapshot.standaloneReadError
            ? "READ ERROR"
            : cachedSnapshot.standaloneBuffering ? "BUFFERING..."
            : cachedSnapshot.standaloneFileLoaded
            ? (cachedSnapshot.standaloneFileName.substring(0, 24) + " (" + juce::String(cachedSnapshot.standaloneDurationSec, 1) + "s)")
            : "STANDALONE TRANSPORT: Open a song to audition in real time";
        g.drawText(stName, stRect.withTrimmedLeft(318).withTrimmedRight(100), juce::Justification::centredRight, true);
    }
    auto bottomPanel = deckHost.reduced(12).removeFromBottom(deckH).toFloat();
    drawGlassCard(g, bottomPanel, 10.0f);
    g.setColour(kPanelBorder);
    g.drawRoundedRectangle(bottomPanel.reduced(0.5f), 10.0f, 1.0f);

    if (!easyViewMode)
    {
        const float divY = bottomPanel.getY() + 94.0f;
        g.setColour(kPanelBorder.withAlpha(0.65f));
        g.drawLine(bottomPanel.getX() + 12.0f, divY, bottomPanel.getRight() - 12.0f, divY, 1.0f);

        auto deckHeader = bottomPanel.reduced(16.0f, 8.0f).removeFromTop(18.0f);
        const juce::String deckTitle = activeProTab == 0 ? "STEREO STAGE"
            : activeProTab == 1 ? "TONE & EQ"
            : activeProTab == 2 ? "DYNAMICS"
                                : "SPACE & STEMS";
        g.setColour(kTextPrimary);
        g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
        g.drawText(deckTitle, deckHeader.removeFromLeft(180.0f), juce::Justification::centredLeft);
        g.setColour(kTextMuted);
        g.setFont(juce::FontOptions(9.5f));
        g.drawText("PROCESSING CONTROLS", deckHeader, juce::Justification::centredRight);
    }

    // Grouvya! Branding Footer Strip
    g.setColour(juce::Colour(0xFF0D1322));
    g.fillRect(footerBar);
    g.setColour(kPanelBorder);
    g.drawLine(0.0f, static_cast<float>(footerBar.getY()), static_cast<float>(getWidth()), static_cast<float>(footerBar.getY()), 1.0f);
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(11.5f, juce::Font::bold));
    g.drawText(coachGeorgian
                   ? juce::String::fromUTF8("შექმნილია <3-ით Grouvya!-ს მიერ!")
                   : "created with <3 by Grouvya!",
               footerBar.reduced(14, 0), juce::Justification::centredLeft);

    // v18.0 / v43.0 Bilingual Hover Coach & Live AI Activity Narrator (centered cleanly in Footer Strip)
    const juce::String footerNarrator = activeHoverCoachLine.isNotEmpty()
        ? activeHoverCoachLine
        : cachedSnapshot.liveActivityLine;
    if (footerNarrator.isNotEmpty())
    {
        const int abExtraR = autoMixAbButton.isVisible() ? 184 : 0;
        auto midFooter = footerBar.withTrimmedLeft(coachGeorgian ? 238 : 205)
                                  .withTrimmedRight((cachedSnapshot.demoModeActive ? 465 : 355) + abExtraR);
        g.setColour(activeHoverCoachLine.isNotEmpty() ? kWarnAmber : kAccentCyan);
        g.setFont(juce::FontOptions(11.5f, juce::Font::bold));
        g.drawText(footerNarrator, midFooter, juce::Justification::centred, true);
    }
}

void AIAutoPanAudioProcessorEditor::resized()
{
    auto area = getLocalBounds();
    const bool compactHeader = getWidth() < 1235;
    const int headerGap = compactHeader ? 3 : 4;

    // 2-Row Spacious Studio Header (80px tall)
    auto headerArea = area.removeFromTop(80);
    auto rowTop = headerArea.removeFromTop(41).reduced(12, 6);
    auto rowBot = headerArea.reduced(12, 5);

    // Header Row 1: Brand (165px) | Track Name | Genre | Role | Priority | Mode   ---   Easy/Pro | Mix 1/2/3 | Mono | Raw/AI
    rowTop.removeFromLeft(166);
    trackNameEditor.setBounds(rowTop.removeFromLeft(compactHeader ? 88 : 112));
    rowTop.removeFromLeft(headerGap);
    genreBox.setBounds(rowTop.removeFromLeft(compactHeader ? 112 : 138));
    rowTop.removeFromLeft(headerGap);
    roleOverrideBox.setBounds(rowTop.removeFromLeft(compactHeader ? 132 : 162));
    rowTop.removeFromLeft(headerGap);
    trackPriorityBox.setBounds(rowTop.removeFromLeft(compactHeader ? 92 : 110));
    rowTop.removeFromLeft(headerGap);
    modeBox.setBounds(rowTop.removeFromLeft(compactHeader ? 70 : 84));

    bypassButton.setBounds(rowTop.removeFromRight(compactHeader ? 66 : 76));
    rowTop.removeFromRight(headerGap);
    monoCheckButton.setBounds(rowTop.removeFromRight(compactHeader ? 64 : 72));
    rowTop.removeFromRight(headerGap);
    abButton.setBounds(rowTop.removeFromRight(compactHeader ? 64 : 72));
    rowTop.removeFromRight(headerGap);
    viewModeButton.setBounds(rowTop.removeFromRight(compactHeader ? 78 : 88));

    // Header Row 2: Subtitle (165px) | Monitor | Console | Mix Goal | AI Mix All | Learn 4B | Load Ref | Re-Opt | Undo --- MIX | Scope | Report | Menu
    rowBot.removeFromLeft(166);
    monitorBox.setBounds(rowBot.removeFromLeft(compactHeader ? 76 : 84));
    rowBot.removeFromLeft(headerGap);
    studioFlavorBox.setBounds(rowBot.removeFromLeft(compactHeader ? 98 : 116));
    rowBot.removeFromLeft(headerGap);
    mixIntentBox.setBounds(rowBot.removeFromLeft(compactHeader ? 98 : 116));
    rowBot.removeFromLeft(headerGap);
    masterMixAllButton.setBounds(rowBot.removeFromLeft(compactHeader ? 95 : 110));
    if (compactHeader)
    {
        learn4BarsButton.setVisible(false);
        loadRefButton.setVisible(false);
        reoptimizeButton.setVisible(false);
        learn4BarsButton.setBounds({});
        loadRefButton.setBounds({});
        reoptimizeButton.setBounds({});
        rowBot.removeFromLeft(headerGap);
        undoMixButton.setVisible(true);
        undoMixButton.setBounds(rowBot.removeFromLeft(52));
    }
    else
    {
        rowBot.removeFromLeft(headerGap);
        learn4BarsButton.setVisible(true);
        learn4BarsButton.setBounds(rowBot.removeFromLeft(76));
        rowBot.removeFromLeft(headerGap);
        loadRefButton.setVisible(true);
        loadRefButton.setBounds(rowBot.removeFromLeft(72));
        rowBot.removeFromLeft(headerGap);
        reoptimizeButton.setVisible(true);
        reoptimizeButton.setBounds(rowBot.removeFromLeft(60));
        rowBot.removeFromLeft(headerGap);
        undoMixButton.setVisible(true);
        undoMixButton.setBounds(rowBot.removeFromLeft(56));
    }

    savePresetButton.setBounds(rowBot.removeFromRight(compactHeader ? 60 : 68));
    rowBot.removeFromRight(headerGap);
    if (cachedSnapshot.masterBusMode)
    {
        masterSummaryButton.setBounds(rowBot.removeFromRight(compactHeader ? 72 : 82));
        rowBot.removeFromRight(headerGap);
    }
    scopeToggle.setBounds(rowBot.removeFromRight(compactHeader ? 60 : 68));
    rowBot.removeFromRight(headerGap);
    mixMasterModeBtn.setBounds(rowBot.removeFromRight(compactHeader ? 84 : 94));

    // Footer bar (28px tall) -> left quick-actions (Verify / Compare / Revert) + right-aligned Delta + Remote Mixer + Buy Here + Donate
    auto footerArea = area.removeFromBottom(28).reduced(14, 3);
    verifyRenderQuickBtn.setVisible(footerArea.getWidth() >= 620);
    compareRenderQuickBtn.setVisible(footerArea.getWidth() >= 700);
    if (verifyRenderQuickBtn.isVisible())
    {
        verifyRenderQuickBtn.setBounds(footerArea.removeFromLeft(58));
        footerArea.removeFromLeft(6);
    }
    if (compareRenderQuickBtn.isVisible())
    {
        compareRenderQuickBtn.setBounds(footerArea.removeFromLeft(68));
        footerArea.removeFromLeft(6);
    }
    if (revertProposalQuickBtn.isVisible() && footerArea.getWidth() >= 540)
    {
        revertProposalQuickBtn.setBounds(footerArea.removeFromLeft(58));
        footerArea.removeFromLeft(6);
    }
    aiPromptQuickBtn.setVisible(footerArea.getWidth() >= 480);
    if (aiPromptQuickBtn.isVisible())
    {
        aiPromptQuickBtn.setBounds(footerArea.removeFromLeft(74));
        footerArea.removeFromLeft(6);
    }
    refineMasterQuickBtn.setVisible(cachedSnapshot.masterBusMode && footerArea.getWidth() >= 440);
    if (refineMasterQuickBtn.isVisible())
    {
        refineMasterQuickBtn.setBounds(footerArea.removeFromLeft(62));
        footerArea.removeFromLeft(6);
    }
    donateButton.setBounds(footerArea.removeFromRight(158));
    if (cachedSnapshot.demoModeActive)
    {
        footerArea.removeFromRight(6);
        buyHereButton.setBounds(footerArea.removeFromRight(98));
    }
    footerArea.removeFromRight(6);
    remoteMixerButton.setBounds(footerArea.removeFromRight(94));
    if (autoMixAbButton.isVisible())
    {
        footerArea.removeFromRight(6);
        autoMixAbButton.setBounds(footerArea.removeFromRight(88));
        footerArea.removeFromRight(6);
        autoMixPreferenceButton.setBounds(footerArea.removeFromRight(88));
    }
    footerArea.removeFromRight(6);
    deltaButton.setBounds(footerArea.removeFromRight(66));

    const bool showStBar = standaloneBarForced || cachedSnapshot.standaloneTransportVisible;
    standaloneLoadBtn.setVisible(showStBar);
    standalonePlayBtn.setVisible(showStBar);
    standaloneLoopBtn.setVisible(showStBar);
    standaloneSeekSlider.setVisible(showStBar);
    standaloneRecBtn.setVisible(showStBar);
    standaloneKeyTempoRect = {};
    if (showStBar)
    {
        auto stBar = area.removeFromBottom(28).reduced(14, 3);
        standaloneLoadBtn.setBounds(stBar.removeFromLeft(88));
        stBar.removeFromLeft(6);
        standalonePlayBtn.setBounds(stBar.removeFromLeft(64));
        stBar.removeFromLeft(6);
        standaloneLoopBtn.setBounds(stBar.removeFromLeft(60));
        stBar.removeFromLeft(6);
        standaloneSeekSlider.setBounds(stBar.removeFromLeft(220));
        stBar.removeFromRight(6);
        standaloneRecBtn.setBounds(stBar.removeFromRight(84));
        stBar.removeFromRight(6);
        if (stBar.getWidth() >= 110)
            standaloneKeyTempoRect = stBar.removeFromRight(126);
        if (cachedSnapshot.keyTempoSummary.isNotEmpty())
            standaloneSeekSlider.setTooltip("Song Key & Tempo: " + cachedSnapshot.keyTempoSummary);
    }

    // Main workspace, section rail, and bottom control deck
    const int deckH = easyViewMode ? 156 : 228;
    auto body = area.reduced(12);
    auto bottom = body.removeFromBottom(deckH).reduced(10, 8);
    body.removeFromBottom(10);

    const int navWidth = easyViewMode ? 0 : (getWidth() < 1145 ? 128 : 148);
    auto navArea = navWidth > 0 ? body.removeFromLeft(navWidth) : juce::Rectangle<int>();
    if (navWidth > 0)
        body.removeFromLeft(12);

    auto rightPanelArea = body.removeFromRight(320);
    body.removeFromRight(12);
    auto workflow = body.removeFromTop(30);
    proposalProfileBox.setBounds(workflow.removeFromLeft(122).reduced(0, 3));
    verifyRenderButton.setBounds(workflow.removeFromRight(102).reduced(0, 3));
    radar.setBounds(body);

    // Right Telemetry Panel interactive widgets (exact Y-match with paint())
    {
        auto rp = rightPanelArea.reduced(12);
        rp.removeFromTop(16 + 28 + 6 + 16 + 56 + 6 + 16 + 9 + 4 + 17 + 4);
        auto lufsRow = rp.removeFromTop(24);
        lufsTargetBox.setBounds(lufsRow.removeFromLeft(146));
        lufsRow.removeFromLeft(6);
        limiterCharBox.setBounds(lufsRow);
        rp.removeFromTop(6);
        autoFixButton.setBounds(rp.removeFromTop(22).removeFromRight(92));
    }

    // Hide all deck controls first, then reveal only the active mode / tab cleanly
    for (auto* c : std::initializer_list<juce::Component*> {
             &tabSpatialBtn, &tabToneBtn, &tabDynamicsBtn, &tabSpaceStemsBtn, &tabSummaryBtn,
             &spreadSlider, &spreadLabel, &centerAnchorSlider, &centerAnchorLabel,
             &motionDepthSlider, &motionDepthLabel, &motionSyncBox,
             &depthSlider, &depthLabel, &widthSlider, &widthLabel, &phaseGuardToggle,
             &deHarshSlider, &deHarshLabel, &deEssSlider, &deEssLabel,
             &mudVacuumSlider, &mudVacuumLabel, &delaySlider, &delayLabel,
             &bassMonoToggle, &bassMonoFreqSlider,
             &vocalForwardSlider, &vocalForwardLabel, &lowEndWeightSlider, &lowEndWeightLabel, &mixStyleBox,
             &sectionLevelStrengthSlider, &sectionLevelStrengthLabel, &sectionLevelToleranceSlider, &sectionLevelToleranceLabel,
             &aiEqSlider, &aiEqLabel, &aiCompSlider, &aiCompLabel,
             &studioCleanerSlider, &studioCleanerLabel,
             &unmaskSlider, &unmaskLabel, &midSideUnmaskToggle,
             &sidechainSlider, &sidechainLabel,
             &transientSlider, &transientLabel,
             &parallelPunchSlider, &parallelPunchLabel, &saturationSlider, &saturationLabel,
             &airLiftSlider, &airLiftLabel,
             &reverbSlider, &reverbLabel, &tightenSlider, &tightenLabel,
             &stemBassSlider, &stemBassLabel, &stemDrumsSlider, &stemDrumsLabel,
             &stemVocalsSlider, &stemVocalsLabel, &stemSynthsSlider, &stemSynthsLabel,
             &autoGainToggle, &phaseAlignToggle, &autoHpfToggle,
             &vocalRiderToggle, &contrastSpaceToggle, &secMorphToggle,
             &linPhaseChToggle, &lookaheadDynToggle,
             &stemRemixToggle, &stemSoloBox, &mixSlider, &mixLabel })
    {
        c->setVisible(false);
    }

    const bool isStandalone = audioProcessor.isStandaloneAppWrapper();
    const bool stemOn = isStandalone && stemRemixToggle.getToggleState();
    const int contextMode = static_cast<int>(audioProcessor.getAPVTS().getRawParameterValue("mode")->load());
    const int contextMotionSync = static_cast<int>(audioProcessor.getAPVTS().getRawParameterValue("motionSync")->load());
    const auto& roleProfile = aiautopan::getRoleProfile(cachedSnapshot.effectiveRole);
    const bool showPanSettings = contextMode == static_cast<int>(AIAutoPanAudioProcessor::OperatingMode::AIAuto)
                              || cachedSnapshot.masterBusMode;
    const bool showMotionSync = contextMode != static_cast<int>(AIAutoPanAudioProcessor::OperatingMode::Manual)
                             && roleProfile.motionScale > 0.001f;
    const bool showMotionAmount = showMotionSync && contextMotionSync > 0;
    const bool showDepthSettings = cachedSnapshot.masterBusMode || roleProfile.targetDepth > 0.0f;

    if (easyViewMode)
    {
        const bool showStemDeck = stemOn;

        if (showStemDeck)
        {
            const int colW = bottom.getWidth() / 6;
            auto placeEasy = [&](int idx, juce::Slider& s, juce::Label& l) {
                auto col = bottom.withX(bottom.getX() + idx * colW).withWidth(colW);
                l.setVisible(true);
                s.setVisible(true);
                l.setBounds(col.removeFromTop(20));
                s.setBounds(col.reduced(10, 2));
            };

            // 4-Stem Rescue Mixer Deck: BASS | DRUMS | VOCALS | SYNTHS | VOCAL FWD (+4-Stem) | MIX
            placeEasy(0, stemBassSlider, stemBassLabel);
            placeEasy(1, stemDrumsSlider, stemDrumsLabel);
            placeEasy(2, stemVocalsSlider, stemVocalsLabel);
            placeEasy(3, stemSynthsSlider, stemSynthsLabel);
            {
                auto col = bottom.withX(bottom.getX() + 4 * colW).withWidth(colW);
                vocalForwardLabel.setVisible(true);
                vocalForwardSlider.setVisible(true);
                stemRemixToggle.setVisible(true);
                stemSoloBox.setVisible(true);
                vocalForwardLabel.setBounds(col.removeFromTop(20));
                stemRemixToggle.setBounds(col.removeFromBottom(22).reduced(18, 0));
                stemSoloBox.setBounds(col.removeFromBottom(22).reduced(14, 0));
                vocalForwardSlider.setBounds(col.reduced(10, 2));
            }
            placeEasy(5, mixSlider, mixLabel);
        }
        else
        {
            const int macroCount = (showPanSettings ? 1 : 0) + 1 + 1
                                 + (showDepthSettings ? 1 : 0) + 1 + 1;
            const int colW = bottom.getWidth() / macroCount;
            int column = 0;
            auto placeEasy = [&](juce::Slider& s, juce::Label& l) {
                auto col = bottom.withX(bottom.getX() + column++ * colW).withWidth(colW);
                l.setVisible(true);
                s.setVisible(true);
                l.setBounds(col.removeFromTop(20));
                s.setBounds(col.reduced(10, 2));
            };

            if (showPanSettings)
                placeEasy(spreadSlider, spreadLabel);
            {
                auto col = bottom.withX(bottom.getX() + column++ * colW).withWidth(colW);
                vocalForwardLabel.setVisible(true);
                vocalForwardSlider.setVisible(true);
                mixStyleBox.setVisible(true);
                vocalForwardLabel.setBounds(col.removeFromTop(20));
                mixStyleBox.setBounds(col.removeFromBottom(24).reduced(14, 0));
                vocalForwardSlider.setBounds(col.reduced(10, 2));
            }
            placeEasy(sidechainSlider, sidechainLabel);
            if (showDepthSettings)
                placeEasy(depthSlider, depthLabel);
            {
                auto col = bottom.withX(bottom.getX() + column++ * colW).withWidth(colW);
                bassMonoToggle.setVisible(true);
                bassMonoFreqSlider.setVisible(true);
                bassMonoToggle.setBounds(col.removeFromTop(24).reduced(18, 0));
                bassMonoFreqSlider.setBounds(col.reduced(10, 2));
            }
            placeEasy(mixSlider, mixLabel);
        }
    }
    else
    {
    // The persistent section rail drives this full-width control workspace.
    if (navWidth > 0)
    {
        auto navItems = navArea.reduced(8, 0);
        navItems.removeFromTop(62);
        const bool showSummaryTab = cachedSnapshot.masterBusMode;
        const int itemCount = showSummaryTab ? 5 : 4;
        constexpr int itemHeight = 42;
        constexpr int itemGap = 6;
        const std::array<juce::TextButton*, 5> navButtons = {
            &tabSpatialBtn, &tabToneBtn, &tabDynamicsBtn, &tabSpaceStemsBtn, &tabSummaryBtn
        };
        tabSummaryBtn.setVisible(showSummaryTab);
        for (int i = 0; i < itemCount; ++i)
        {
            auto* button = navButtons[static_cast<size_t>(i)];
            button->setVisible(true);
            button->setBounds(navItems.removeFromTop(itemHeight));
            navItems.removeFromTop(itemGap);
        }
    }

    bottom.removeFromTop(18);
    bottom.removeFromTop(3);
    auto optionRow = bottom.removeFromTop(24);
    if (isStandalone)
    {
        stemRemixToggle.setVisible(true);
        stemRemixToggle.setBounds(optionRow.removeFromRight(104));
        optionRow.removeFromRight(6);
        stemSoloBox.setVisible(true);
        stemSoloBox.setBounds(optionRow.removeFromRight(126));
        optionRow.removeFromRight(6);
        mixStyleBox.setVisible(true);
        mixStyleBox.setBounds(optionRow.removeFromRight(126));
    }
    else
    {
        lookaheadDynToggle.setVisible(true);
        lookaheadDynToggle.setBounds(optionRow.removeFromRight(104));
        optionRow.removeFromRight(6);
        linPhaseChToggle.setVisible(true);
        linPhaseChToggle.setBounds(optionRow.removeFromRight(100));
        optionRow.removeFromRight(6);
        mixStyleBox.setVisible(true);
        mixStyleBox.setBounds(optionRow.removeFromRight(138));
    }

    bottom.removeFromTop(5);

    // Dedicated AI smart-switch strip
    auto switchRow = bottom.removeFromTop(26);
    std::array<juce::ToggleButton*, 6> smartToggles = {
        &autoGainToggle, &phaseAlignToggle, &autoHpfToggle,
        &vocalRiderToggle, &contrastSpaceToggle, &secMorphToggle
    };
    const int swW = switchRow.getWidth() / 6;
    for (int i = 0; i < 6; ++i)
    {
        smartToggles[static_cast<size_t>(i)]->setVisible(true);
        smartToggles[static_cast<size_t>(i)]->setBounds(
            switchRow.withX(switchRow.getX() + i * swW).withWidth(swW).reduced(3, 0));
    }

    bottom.removeFromTop(10);

    if (activeProTab == 0)
    {
        // Tab 1: Spatial, 3D & Taste Stage; inactive controls are omitted and columns reflow.
        const int columnCount = (showPanSettings ? 2 : 0) + (showMotionSync ? 1 : 0)
                              + (showDepthSettings ? 1 : 0) + 1 + 1 + 2;
        const int colW = bottom.getWidth() / columnCount;
        int column = 0;
        auto nextColumn = [&]() {
            return bottom.withX(bottom.getX() + column++ * colW).withWidth(colW);
        };
        auto placeSpat = [&](juce::Slider& s, juce::Label& l) {
            auto col = nextColumn();
            l.setVisible(true);
            s.setVisible(true);
            l.setBounds(col.removeFromTop(20));
            s.setBounds(col.reduced(6, 2));
        };
        if (showPanSettings)
        {
            placeSpat(spreadSlider, spreadLabel);
            placeSpat(centerAnchorSlider, centerAnchorLabel);
        }
        if (showMotionSync)
        {
            auto col = nextColumn();
            motionDepthLabel.setVisible(true);
            motionDepthSlider.setVisible(showMotionAmount);
            motionSyncBox.setVisible(true);
            if (showMotionAmount)
            {
                motionDepthLabel.setText("AI MOTION", juce::dontSendNotification);
                motionDepthLabel.setBounds(col.removeFromTop(20));
                motionSyncBox.setBounds(col.removeFromBottom(24).reduced(10, 0));
                motionDepthSlider.setBounds(col.reduced(6, 2));
            }
            else
            {
                motionDepthLabel.setText("MOTION SYNC", juce::dontSendNotification);
                motionDepthLabel.setBounds(col.removeFromTop(20));
                motionSyncBox.setBounds(col.withHeight(26).withY(col.getCentreY() - 13).reduced(10, 0));
            }
        }
        if (showDepthSettings)
            placeSpat(depthSlider, depthLabel);
        {
            auto col = nextColumn();
            widthLabel.setVisible(true);
            widthSlider.setVisible(true);
            phaseGuardToggle.setVisible(true);
            widthLabel.setBounds(col.removeFromTop(20));
            phaseGuardToggle.setBounds(col.removeFromBottom(24).reduced(10, 0));
            widthSlider.setBounds(col.reduced(6, 2));
        }
        {
            auto col = nextColumn();
            bassMonoToggle.setVisible(true);
            bassMonoFreqSlider.setVisible(true);
            bassMonoToggle.setBounds(col.removeFromTop(24).reduced(10, 0));
            bassMonoFreqSlider.setBounds(col.reduced(6, 2));
        }
        placeSpat(vocalForwardSlider, vocalForwardLabel);
        placeSpat(mixSlider, mixLabel);
    }
    else if (activeProTab == 1)
    {
        // Tab 2: Tone & EQ (8 spacious columns)
        const int colW8 = bottom.getWidth() / 8;
        auto placeTone = [&](int idx, juce::Slider& s, juce::Label& l) {
            auto col = bottom.withX(bottom.getX() + idx * colW8).withWidth(colW8);
            l.setVisible(true);
            s.setVisible(true);
            l.setBounds(col.removeFromTop(20));
            s.setBounds(col.reduced(6, 2));
        };
        placeTone(0, aiEqSlider, aiEqLabel);
        {
            auto col = bottom.withX(bottom.getX() + 1 * colW8).withWidth(colW8);
            unmaskLabel.setVisible(true);
            unmaskSlider.setVisible(true);
            midSideUnmaskToggle.setVisible(true);
            unmaskLabel.setBounds(col.removeFromTop(20));
            midSideUnmaskToggle.setBounds(col.removeFromBottom(24).reduced(10, 0));
            unmaskSlider.setBounds(col.reduced(6, 2));
        }
        placeTone(2, deHarshSlider, deHarshLabel);
        placeTone(3, deEssSlider, deEssLabel);
        placeTone(4, mudVacuumSlider, mudVacuumLabel);
        placeTone(5, lowEndWeightSlider, lowEndWeightLabel);
        placeTone(6, airLiftSlider, airLiftLabel);
        placeTone(7, saturationSlider, saturationLabel);
    }
    else if (activeProTab == 2)
    {
        // Tab 3: Dynamics (8 columns; the last two control how evenly sections are levelled)
        const int colW6 = bottom.getWidth() / 8;
        auto placeDyn = [&](int idx, juce::Slider& s, juce::Label& l) {
            auto col = bottom.withX(bottom.getX() + idx * colW6).withWidth(colW6);
            l.setVisible(true);
            s.setVisible(true);
            l.setBounds(col.removeFromTop(20));
            s.setBounds(col.reduced(6, 2));
        };
        placeDyn(0, aiCompSlider, aiCompLabel);
        placeDyn(1, sidechainSlider, sidechainLabel);
        placeDyn(2, transientSlider, transientLabel);
        placeDyn(3, parallelPunchSlider, parallelPunchLabel);
        placeDyn(4, tightenSlider, tightenLabel);
        placeDyn(5, mixSlider, mixLabel);
        placeDyn(6, sectionLevelStrengthSlider, sectionLevelStrengthLabel);
        placeDyn(7, sectionLevelToleranceSlider, sectionLevelToleranceLabel);
    }
    else
    {
        // Tab 4: Space, Cleanup & Taste (Standalone also shows 4-Stem Rescue)
        if (isStandalone)
        {
            const int colW8 = bottom.getWidth() / 8;
            auto placeSpace = [&](int idx, juce::Slider& s, juce::Label& l) {
                auto col = bottom.withX(bottom.getX() + idx * colW8).withWidth(colW8);
                l.setVisible(true);
                s.setVisible(true);
                l.setBounds(col.removeFromTop(20));
                s.setBounds(col.reduced(6, 2));
            };
            placeSpace(0, studioCleanerSlider, studioCleanerLabel);
            placeSpace(1, delaySlider, delayLabel);
            placeSpace(2, reverbSlider, reverbLabel);
            placeSpace(3, vocalForwardSlider, vocalForwardLabel);
            placeSpace(4, stemBassSlider, stemBassLabel);
            placeSpace(5, stemDrumsSlider, stemDrumsLabel);
            placeSpace(6, stemVocalsSlider, stemVocalsLabel);
            placeSpace(7, stemSynthsSlider, stemSynthsLabel);
        }
        else
        {
            const int colW6 = bottom.getWidth() / 6;
            auto placeSpace = [&](int idx, juce::Slider& s, juce::Label& l) {
                auto col = bottom.withX(bottom.getX() + idx * colW6).withWidth(colW6);
                l.setVisible(true);
                s.setVisible(true);
                l.setBounds(col.removeFromTop(20));
                s.setBounds(col.reduced(10, 2));
            };
            placeSpace(0, studioCleanerSlider, studioCleanerLabel);
            placeSpace(1, delaySlider, delayLabel);
            placeSpace(2, reverbSlider, reverbLabel);
            placeSpace(3, vocalForwardSlider, vocalForwardLabel);
            placeSpace(4, lowEndWeightSlider, lowEndWeightLabel);
            placeSpace(5, mixSlider, mixLabel);
        }
    }
    }

    if (masterSummaryPage.isVisible())
    {
        auto sumBounds = getLocalBounds();
        sumBounds.removeFromTop(116);
        sumBounds.removeFromBottom(28 + (showStBar ? 28 : 0));
        masterSummaryPage.setBounds(sumBounds.reduced(12, 8));
        masterSummaryPage.toFront(false);
    }
    if (presetBrowserOverlay.isVisible())
    {
        presetBrowserOverlay.setBounds(getLocalBounds());
        presetBrowserOverlay.toFront(false);
    }
    if (batchProgressOverlay.isVisible())
    {
        batchProgressOverlay.setBounds(getLocalBounds());
        batchProgressOverlay.toFront(false);
    }
    if (remoteMixerOverlay.isVisible())
    {
        remoteMixerOverlay.setBounds(getLocalBounds());
        remoteMixerOverlay.toFront(false);
    }
    if (demoExpiredOverlay.isVisible())
    {
        demoExpiredOverlay.setBounds(getLocalBounds());
        demoExpiredOverlay.toFront(false);
    }
    if (licenseOverlay.isVisible())
    {
        licenseOverlay.setBounds(getLocalBounds());
        licenseOverlay.toFront(false);
    }
    if (mixReviewOverlay.isVisible())
    {
        mixReviewOverlay.setBounds(getLocalBounds());
        mixReviewOverlay.toFront(false);
    }
}

