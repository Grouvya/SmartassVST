#include "../PluginEditor.h"
#include "EditorTheme.h"
#include "LoudnessTimelineGraph.h"
#include <algorithm>
#include <cmath>

using namespace aiautopan::ui::theme;

AIAutoPanAudioProcessorEditor::DemoExpiredOverlay::DemoExpiredOverlay(AIAutoPanAudioProcessorEditor& owner)
    : editor(owner)
{
    buyButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF1E3A5F));
    buyButton.setColour(juce::TextButton::textColourOffId, kWarnAmber);
    buyButton.onClick = []() { AIAutoPanAudioProcessorEditor::openBuyHereLink(); };
    addAndMakeVisible(buyButton);

    activateKeyButton.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF14382A));
    activateKeyButton.setColour(juce::TextButton::textColourOffId, kAccentGreen);
    activateKeyButton.onClick = [this]() { editor.showLicenseActivationDialog(); };
    addAndMakeVisible(activateKeyButton);
}

void AIAutoPanAudioProcessorEditor::DemoExpiredOverlay::resized()
{
    auto card = getLocalBounds().withSizeKeepingCentre(540, 265);
    auto btnRow = card.reduced(28, 22).removeFromBottom(38);
    buyButton.setBounds(btnRow.removeFromLeft(232));
    btnRow.removeFromLeft(16);
    activateKeyButton.setBounds(btnRow);
}

void AIAutoPanAudioProcessorEditor::DemoExpiredOverlay::paint(juce::Graphics& g)
{
    g.fillAll(kBgDark.withAlpha(0.94f));

    auto card = getLocalBounds().toFloat().withSizeKeepingCentre(540.0f, 265.0f);
    g.setColour(juce::Colour(0xFF11192C));
    g.fillRoundedRectangle(card, 14.0f);
    g.setColour(kAccentRose);
    g.drawRoundedRectangle(card.reduced(1.0f), 14.0f, 2.0f);

    auto inner = card.reduced(28.0f, 22.0f);
    g.setColour(kAccentRose);
    g.setFont(juce::FontOptions(24.0f, juce::Font::bold));
    g.drawText("14-DAY DEMO EXPIRED", inner.removeFromTop(34.0f), juce::Justification::centred);

    inner.removeFromTop(10.0f);
    g.setColour(kTextPrimary);
    g.setFont(juce::FontOptions(15.0f));
    g.drawFittedText("Your 14-day trial of Smartass VST Demo has ended.\nAudio processing is completely disabled.",
                     inner.removeFromTop(50.0f).toNearestInt(), juce::Justification::centred, 3);

    inner.removeFromTop(8.0f);
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(13.0f, juce::Font::bold));
    g.drawText("Buy or paste your license key from https://grouvya.site/#apps",
               inner.removeFromTop(24.0f), juce::Justification::centred);
}

// ============================================================================
// Offline Ed25519 License Key Activation Modal Overlay
// ============================================================================
AIAutoPanAudioProcessorEditor::LicenseActivationOverlay::LicenseActivationOverlay(AIAutoPanAudioProcessorEditor& owner)
    : editor(owner)
{
    keyInput.setMultiLine(false);
    keyInput.setTextToShowWhenEmpty("SMRT1-...", kTextMuted);
    keyInput.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xFF0A0F1A));
    keyInput.setColour(juce::TextEditor::textColourId, kAccentCyan);
    keyInput.setColour(juce::TextEditor::outlineColourId, kPanelBorder);
    keyInput.onReturnKey = [this]() { activateBtn.triggerClick(); };
    addAndMakeVisible(keyInput);

    statusLabel.setText("Paste your offline Ed25519 license key (SMRT1-...):", juce::dontSendNotification);
    statusLabel.setColour(juce::Label::textColourId, kTextPrimary);
    statusLabel.setJustificationType(juce::Justification::centred);
    addAndMakeVisible(statusLabel);

    pasteBtn.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF163A56));
    pasteBtn.setColour(juce::TextButton::textColourOffId, kAccentCyan);
    pasteBtn.onClick = [this]() {
        const auto clip = juce::SystemClipboard::getTextFromClipboard();
        if (clip.isNotEmpty())
        {
            keyInput.setText(clip, juce::dontSendNotification);
            keyInput.grabKeyboardFocus();
        }
    };
    addAndMakeVisible(pasteBtn);

    activateBtn.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF14382A));
    activateBtn.setColour(juce::TextButton::textColourOffId, kAccentGreen);
    activateBtn.onClick = [this]() {
        if (editor.audioProcessor.activateDemoLicenseKey(keyInput.getText()))
        {
            setVisible(false);
            editor.demoExpiredOverlay.setVisible(false);
            editor.cachedSnapshot = editor.audioProcessor.getUIStateSnapshot();
            editor.buyHereButton.setVisible(false);
            editor.resized();
            editor.repaint();
        }
        else
        {
            statusLabel.setText("Invalid license key! Use Paste or verify SMRT1-... key.", juce::dontSendNotification);
            statusLabel.setColour(juce::Label::textColourId, kAccentRose);
        }
    };
    addAndMakeVisible(activateBtn);

    buyBtn.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF1E3A5F));
    buyBtn.setColour(juce::TextButton::textColourOffId, kWarnAmber);
    buyBtn.onClick = []() { AIAutoPanAudioProcessorEditor::openBuyHereLink(); };
    addAndMakeVisible(buyBtn);

    closeBtn.onClick = [this]() { setVisible(false); };
    addAndMakeVisible(closeBtn);
}

void AIAutoPanAudioProcessorEditor::LicenseActivationOverlay::paint(juce::Graphics& g)
{
    g.fillAll(kBgDark.withAlpha(0.90f));
    auto card = getLocalBounds().toFloat().withSizeKeepingCentre(580.0f, 250.0f);
    g.setColour(juce::Colour(0xFF11192C));
    g.fillRoundedRectangle(card, 14.0f);
    g.setColour(kAccentCyan);
    g.drawRoundedRectangle(card.reduced(1.0f), 14.0f, 1.6f);

    auto titleRect = card.reduced(24.0f, 18.0f).removeFromTop(30.0f);
    g.setColour(kAccentCyan);
    g.setFont(juce::FontOptions(20.0f, juce::Font::bold));
    g.drawText("ACTIVATE SMARTASS VST FULL LICENSE", titleRect, juce::Justification::centred);
}

void AIAutoPanAudioProcessorEditor::LicenseActivationOverlay::resized()
{
    auto card = getLocalBounds().withSizeKeepingCentre(580, 250).reduced(28, 22);
    card.removeFromTop(42);
    statusLabel.setBounds(card.removeFromTop(26));
    card.removeFromTop(10);
    auto inputRow = card.removeFromTop(36);
    pasteBtn.setBounds(inputRow.removeFromRight(84));
    inputRow.removeFromRight(8);
    keyInput.setBounds(inputRow);
    card.removeFromTop(22);
    auto btnRow = card.removeFromTop(36);
    activateBtn.setBounds(btnRow.removeFromLeft(180));
    btnRow.removeFromLeft(12);
    buyBtn.setBounds(btnRow.removeFromLeft(200));
    btnRow.removeFromLeft(12);
    closeBtn.setBounds(btnRow);
}

// ============================================================================
// All-Tracks Remote Mixer Overlay (Control Every Linked DAW Channel in One Window)
// ============================================================================
AIAutoPanAudioProcessorEditor::RemoteMixerOverlay::RemoteMixerOverlay(AIAutoPanAudioProcessorEditor& owner)
    : editor(owner)
{
    juce::StringArray roleNames;
    roleNames.add("Role: Auto (AI)");
    for (int r = 0; r < static_cast<int>(aiautopan::InstrumentRole::Count); ++r)
        roleNames.add(juce::String("Role: ") + aiautopan::getRoleProfile(static_cast<aiautopan::InstrumentRole>(r)).name);

    for (int i = 0; i < kMaxRows; ++i)
    {
        auto& row = rows[static_cast<size_t>(i)];
        row.nameLabel.setFont(juce::FontOptions(12.5f, juce::Font::bold));
        row.nameLabel.setColour(juce::Label::textColourId, kTextPrimary);
        addChildComponent(row.nameLabel);

        row.roleBox.addItemList(roleNames, 1);
        row.roleBox.onChange = [this, i]() {
            if (updatingFromSnapshot) return;
            const auto& r = rows[static_cast<size_t>(i)];
            if (r.instanceId == 0) return;
            aiautopan::RemoteTrackCommand cmd;
            cmd.targetInstanceId = r.instanceId;
            cmd.roleOverride = std::max(0, r.roleBox.getSelectedItemIndex());
            editor.audioProcessor.sendRemoteTrackCommand(cmd);
        };
        addChildComponent(row.roleBox);

        row.priorityBox.addItemList({ "Pri: Auto", "Pri: Hero", "Pri: Normal", "Pri: Support" }, 1);
        row.priorityBox.onChange = [this, i]() {
            if (updatingFromSnapshot) return;
            const auto& r = rows[static_cast<size_t>(i)];
            if (r.instanceId == 0) return;
            aiautopan::RemoteTrackCommand cmd;
            cmd.targetInstanceId = r.instanceId;
            cmd.userPriority = std::max(0, r.priorityBox.getSelectedItemIndex());
            editor.audioProcessor.sendRemoteTrackCommand(cmd);
        };
        addChildComponent(row.priorityBox);

        row.panSlider.setSliderStyle(juce::Slider::LinearHorizontal);
        row.panSlider.setRange(-100.0, 100.0, 1.0);
        row.panSlider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 52, 22);
        row.panSlider.setTextValueSuffix("%");
        row.panSlider.onValueChange = [this, i]() {
            if (updatingFromSnapshot) return;
            const auto& r = rows[static_cast<size_t>(i)];
            if (r.instanceId == 0) return;
            aiautopan::RemoteTrackCommand cmd;
            cmd.targetInstanceId = r.instanceId;
            cmd.setPan = 1;
            cmd.pan = static_cast<float>(r.panSlider.getValue() * 0.01);
            editor.audioProcessor.sendRemoteTrackCommand(cmd);
        };
        addChildComponent(row.panSlider);

        row.gainSlider.setSliderStyle(juce::Slider::LinearHorizontal);
        row.gainSlider.setRange(-12.0, 12.0, 0.1);
        row.gainSlider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 58, 22);
        row.gainSlider.setTextValueSuffix(" dB");
        row.gainSlider.onValueChange = [this, i]() {
            if (updatingFromSnapshot) return;
            const auto& r = rows[static_cast<size_t>(i)];
            if (r.instanceId == 0) return;
            aiautopan::RemoteTrackCommand cmd;
            cmd.targetInstanceId = r.instanceId;
            cmd.setGain = 1;
            cmd.gainTrimDb = static_cast<float>(r.gainSlider.getValue());
            editor.audioProcessor.sendRemoteTrackCommand(cmd);
        };
        addChildComponent(row.gainSlider);

        row.activeToggle.setToggleState(true, juce::dontSendNotification);
        row.activeToggle.onClick = [this, i]() {
            if (updatingFromSnapshot) return;
            const auto& r = rows[static_cast<size_t>(i)];
            if (r.instanceId == 0) return;
            aiautopan::RemoteTrackCommand cmd;
            cmd.targetInstanceId = r.instanceId;
            cmd.bypassed = r.activeToggle.getToggleState() ? 0 : 1;
            editor.audioProcessor.sendRemoteTrackCommand(cmd);
        };
        addChildComponent(row.activeToggle);

        row.soloBtn.setClickingTogglesState(true);
        row.soloBtn.onClick = [this, i]() {
            if (updatingFromSnapshot) return;
            const auto& r = rows[static_cast<size_t>(i)];
            if (r.instanceId == 0) return;
            aiautopan::RemoteTrackCommand cmd;
            cmd.targetInstanceId = r.instanceId;
            cmd.solo = r.soloBtn.getToggleState() ? 1 : 0;
            editor.audioProcessor.sendRemoteTrackCommand(cmd);
        };
        addChildComponent(row.soloBtn);

        row.muteBtn.setClickingTogglesState(true);
        row.muteBtn.onClick = [this, i]() {
            if (updatingFromSnapshot) return;
            const auto& r = rows[static_cast<size_t>(i)];
            if (r.instanceId == 0) return;
            aiautopan::RemoteTrackCommand cmd;
            cmd.targetInstanceId = r.instanceId;
            cmd.mute = r.muteBtn.getToggleState() ? 1 : 0;
            editor.audioProcessor.sendRemoteTrackCommand(cmd);
        };
        addChildComponent(row.muteBtn);
    }

    soloClashBtn.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF3E2A12));
    soloClashBtn.setColour(juce::TextButton::textColourOffId, kWarnAmber);
    soloClashBtn.onClick = [this]() { editor.audioProcessor.soloTopClashingPair(); };
    addAndMakeVisible(soloClashBtn);

    clearSmBtn.onClick = [this]() { editor.audioProcessor.clearAllSolosAndMutes(); };
    addAndMakeVisible(clearSmBtn);

    prevPageBtn.onClick = [this]() {
        pageOffset = std::max(0, pageOffset - kMaxRows);
        refreshTracks(editor.cachedSnapshot.allTracks, editor.cachedSnapshot.selfId);
    };
    addAndMakeVisible(prevPageBtn);

    nextPageBtn.onClick = [this]() {
        if (pageOffset + kMaxRows < totalTrackCount)
            pageOffset += kMaxRows;
        refreshTracks(editor.cachedSnapshot.allTracks, editor.cachedSnapshot.selfId);
    };
    addAndMakeVisible(nextPageBtn);

    aiMixAllBtn.onClick = [this]() { editor.startOrReviewMasterMix(); };
    addAndMakeVisible(aiMixAllBtn);

    undoBtn.onClick = [this]() { editor.confirmLinkedUndo(false); };
    addAndMakeVisible(undoBtn);

    redoBtn.onClick = [this]() { editor.confirmLinkedUndo(true); };
    addAndMakeVisible(redoBtn);

    closeBtn.onClick = [this]() { setVisible(false); };
    addAndMakeVisible(closeBtn);

    const std::array<std::pair<const char*, aiautopan::StemGroup>, 4> kGroupMacros {{
        { "Drums",  aiautopan::StemGroup::Drums  },
        { "Bass",   aiautopan::StemGroup::Bass   },
        { "Synths", aiautopan::StemGroup::Synths },
        { "Vocals", aiautopan::StemGroup::Vocals }
    }};
    for (size_t gIdx = 0; gIdx < kGroupMacros.size(); ++gIdx)
    {
        const auto group = kGroupMacros[gIdx].second;
        const juce::String name(kGroupMacros[gIdx].first);
        groupDownBtns[gIdx].setButtonText(name + " -1dB");
        groupDownBtns[gIdx].setTooltip("Nudge all linked " + name + " tracks down by 1 dB.");
        groupDownBtns[gIdx].onClick = [this, group]() { nudgeStemGroupGain(group, -1.0f); };
        addAndMakeVisible(groupDownBtns[gIdx]);

        groupUpBtns[gIdx].setButtonText(name + " +1dB");
        groupUpBtns[gIdx].setTooltip("Nudge all linked " + name + " tracks up by 1 dB.");
        groupUpBtns[gIdx].onClick = [this, group]() { nudgeStemGroupGain(group, +1.0f); };
        addAndMakeVisible(groupUpBtns[gIdx]);
    }
}

void AIAutoPanAudioProcessorEditor::RemoteMixerOverlay::nudgeStemGroupGain(aiautopan::StemGroup group, float deltaDb)
{
    for (const auto& t : editor.cachedSnapshot.allTracks)
    {
        if (t.instanceId == 0 || t.role == aiautopan::InstrumentRole::MasterBus)
            continue;
        if (aiautopan::getRoleProfile(t.role).stemGroup != group)
            continue;
        aiautopan::RemoteTrackCommand cmd;
        cmd.targetInstanceId = t.instanceId;
        cmd.setGain = 1;
        cmd.gainTrimDb = std::clamp(t.autoGainDb + deltaDb, -12.0f, 12.0f);
        editor.audioProcessor.sendRemoteTrackCommand(cmd);
    }
}

void AIAutoPanAudioProcessorEditor::RemoteMixerOverlay::refreshTracks(
    const std::vector<aiautopan::MixTrackSnapshot>& tracks,
    uint64_t selfId)
{
    updatingFromSnapshot = true;
    totalTrackCount = static_cast<int>(tracks.size());
    if (pageOffset >= totalTrackCount)
        pageOffset = 0;

    visibleRowCount = std::clamp(totalTrackCount - pageOffset, 0, kMaxRows);
    for (int i = 0; i < kMaxRows; ++i)
    {
        auto& row = rows[static_cast<size_t>(i)];
        const bool show = (i < visibleRowCount);
        row.nameLabel.setVisible(show);
        row.roleBox.setVisible(show);
        row.priorityBox.setVisible(show);
        row.panSlider.setVisible(show);
        row.gainSlider.setVisible(show);
        row.soloBtn.setVisible(show);
        row.muteBtn.setVisible(show);
        row.activeToggle.setVisible(show);
        if (!show)
        {
            row.instanceId = 0;
            continue;
        }

        const auto& t = tracks[static_cast<size_t>(pageOffset + i)];
        row.instanceId = t.instanceId;
        const juce::String prefix = (t.instanceId == selfId) ? "* " : "  ";
        const juce::String lufsTxt = (t.shortTermLufs > -55.0f)
            ? ("  (" + juce::String(t.shortTermLufs, 1) + " LUFS)")
            : "  (Idle)";
        row.nameLabel.setText(prefix + juce::String(t.trackName).substring(0, 15) + lufsTxt, juce::dontSendNotification);
        row.nameLabel.setColour(juce::Label::textColourId, (t.instanceId == selfId) ? kAccentCyan : kTextPrimary);

        if (!row.roleBox.isPopupActive())
            row.roleBox.setSelectedItemIndex(static_cast<int>(t.role) + 1, juce::dontSendNotification);
        if (!row.priorityBox.isPopupActive())
            row.priorityBox.setSelectedItemIndex(std::clamp(t.userPriority, 0, 3), juce::dontSendNotification);
        if (!row.panSlider.isMouseButtonDown())
            row.panSlider.setValue(static_cast<double>(t.currentPan) * 100.0, juce::dontSendNotification);
        if (!row.gainSlider.isMouseButtonDown())
            row.gainSlider.setValue(static_cast<double>(t.autoGainDb), juce::dontSendNotification);
        row.soloBtn.setToggleState(t.soloActive, juce::dontSendNotification);
        row.soloBtn.setColour(juce::TextButton::buttonColourId, t.soloActive ? juce::Colour(0xFF78350F) : juce::Colour(0xFF1E293B));
        row.muteBtn.setToggleState(t.muteActive, juce::dontSendNotification);
        row.muteBtn.setColour(juce::TextButton::buttonColourId, t.muteActive ? juce::Colour(0xFF7F1D1D) : juce::Colour(0xFF1E293B));
    }

    prevPageBtn.setEnabled(pageOffset > 0);
    nextPageBtn.setEnabled(pageOffset + kMaxRows < totalTrackCount);
    undoBtn.setEnabled(editor.cachedSnapshot.canUndo);
    redoBtn.setEnabled(editor.cachedSnapshot.canRedo);
    aiMixAllBtn.setButtonText(editor.cachedSnapshot.hasPendingMixReview
        ? "Review Mix"
        : (editor.cachedSnapshot.isMasterListening
        ? "Stop & Review"
        : (editor.cachedSnapshot.autoMixDynamicMode ? "Dyn Mix All" : "AI Mix All")));
    updatingFromSnapshot = false;
    resized();
    repaint();
}

void AIAutoPanAudioProcessorEditor::RemoteMixerOverlay::paint(juce::Graphics& g)
{
    g.fillAll(kBgDark.withAlpha(0.92f));
    auto card = getLocalBounds().reduced(36, 34).toFloat();
    g.setColour(juce::Colour(0xFF0F172A));
    g.fillRoundedRectangle(card, 12.0f);
    g.setColour(kPanelBorder);
    g.drawRoundedRectangle(card.reduced(0.5f), 12.0f, 1.4f);

    auto inner = card.reduced(22.0f, 16.0f);
    auto hdr = inner.removeFromTop(30.0f);
    const int totalPages = std::max(1, (totalTrackCount + kMaxRows - 1) / kMaxRows);
    const int curPage = (pageOffset / kMaxRows) + 1;
    const juce::String pageTxt = (totalPages > 1)
        ? ("  -  Pg " + juce::String(curPage) + "/" + juce::String(totalPages))
        : "";
    const float titleW = std::max(180.0f, hdr.getWidth() - 674.0f);
    g.setColour(kAccentCyan);
    g.setFont(juce::FontOptions(17.0f, juce::Font::bold));
    g.drawText("REMOTE MIXER  (" + juce::String(totalTrackCount) + " TRACKS" + pageTxt + ")",
               hdr.removeFromLeft(titleW), juce::Justification::centredLeft, true);

    inner.removeFromTop(8.0f);
    auto colHdr = inner.removeFromTop(20.0f);
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
    g.drawText("TRACK & LIVE LUFS", colHdr.removeFromLeft(210.0f), juce::Justification::centredLeft);
    colHdr.removeFromLeft(8.0f);
    g.drawText("INSTRUMENT ROLE", colHdr.removeFromLeft(185.0f), juce::Justification::centredLeft);
    colHdr.removeFromLeft(8.0f);
    g.drawText("PRIORITY", colHdr.removeFromLeft(112.0f), juce::Justification::centredLeft);
    colHdr.removeFromLeft(10.0f);
    g.drawText("STEREO PAN (L / R)", colHdr.removeFromLeft(200.0f), juce::Justification::centred);
    colHdr.removeFromLeft(8.0f);
    g.drawText("GAIN TRIM (dB)", colHdr.removeFromLeft(200.0f), juce::Justification::centred);
    colHdr.removeFromLeft(8.0f);
    g.drawText("S / M / AI", colHdr, juce::Justification::centredLeft);
}

void AIAutoPanAudioProcessorEditor::RemoteMixerOverlay::resized()
{
    auto card = getLocalBounds().reduced(36, 34).reduced(22, 16);
    auto topBar = card.removeFromTop(30);
    closeBtn.setBounds(topBar.removeFromRight(100));
    topBar.removeFromRight(6);
    redoBtn.setBounds(topBar.removeFromRight(58));
    topBar.removeFromRight(4);
    undoBtn.setBounds(topBar.removeFromRight(58));
    topBar.removeFromRight(6);
    aiMixAllBtn.setBounds(topBar.removeFromRight(98));
    topBar.removeFromRight(6);
    clearSmBtn.setBounds(topBar.removeFromRight(76));
    topBar.removeFromRight(6);
    soloClashBtn.setBounds(topBar.removeFromRight(112));
    topBar.removeFromRight(8);
    nextPageBtn.setBounds(topBar.removeFromRight(62));
    topBar.removeFromRight(4);
    prevPageBtn.setBounds(topBar.removeFromRight(62));

    auto macroBar = card.removeFromBottom(28);
    card.removeFromBottom(6);
    const int macroW = std::max(72, (macroBar.getWidth() - 42) / 8);
    for (size_t gIdx = 0; gIdx < 4; ++gIdx)
    {
        groupDownBtns[gIdx].setBounds(macroBar.removeFromLeft(macroW));
        macroBar.removeFromLeft(4);
        groupUpBtns[gIdx].setBounds(macroBar.removeFromLeft(macroW));
        macroBar.removeFromLeft(8);
    }

    card.removeFromTop(8 + 20 + 6);
    const int rowGap = 6;
    const int rowH = (visibleRowCount > 0)
        ? std::clamp((card.getHeight() - rowGap * (visibleRowCount - 1)) / visibleRowCount, 24, 36)
        : 36;
    for (int i = 0; i < visibleRowCount; ++i)
    {
        auto rArea = card.removeFromTop(rowH);
        card.removeFromTop(rowGap);
        auto& row = rows[static_cast<size_t>(i)];
        row.nameLabel.setBounds(rArea.removeFromLeft(210));
        rArea.removeFromLeft(8);
        row.roleBox.setBounds(rArea.removeFromLeft(185).reduced(0, 3));
        rArea.removeFromLeft(8);
        row.priorityBox.setBounds(rArea.removeFromLeft(112).reduced(0, 3));
        rArea.removeFromLeft(10);
        row.panSlider.setBounds(rArea.removeFromLeft(200));
        rArea.removeFromLeft(8);
        row.gainSlider.setBounds(rArea.removeFromLeft(200));
        rArea.removeFromLeft(8);
        row.soloBtn.setBounds(rArea.removeFromLeft(28).reduced(0, 3));
        rArea.removeFromLeft(4);
        row.muteBtn.setBounds(rArea.removeFromLeft(28).reduced(0, 3));
        rArea.removeFromLeft(6);
        row.activeToggle.setBounds(rArea.removeFromLeft(50));
    }
}

// ============================================================================
// v44.0 Searchable In-App Preset Browser Overlay with Favorites
// ============================================================================
namespace
{
juce::File getSmartassFavoritesFile()
{
    return juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
        .getChildFile("Grouvya")
        .getChildFile("SmartassVST")
        .getChildFile("favorites.cfg");
}
} // namespace

AIAutoPanAudioProcessorEditor::PresetBrowserOverlay::PresetBrowserOverlay(AIAutoPanAudioProcessorEditor& owner)
    : editor(owner)
{
    searchBox.setMultiLine(false);
    searchBox.setTextToShowWhenEmpty("Search presets by name, genre, or scenario...", kTextMuted);
    searchBox.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xFF0A0F1A));
    searchBox.setColour(juce::TextEditor::textColourId, kAccentCyan);
    searchBox.setColour(juce::TextEditor::outlineColourId, kPanelBorder);
    searchBox.onTextChange = [this]() {
        pageOffset = 0;
        refreshList();
    };
    searchBox.onEscapeKey = [this]() { setVisible(false); };
    addAndMakeVisible(searchBox);

    for (int c = 0; c < static_cast<int>(catButtons.size()); ++c)
    {
        auto& btn = catButtons[static_cast<size_t>(c)];
        btn.onClick = [this, c]() {
            activeCategory = c;
            pageOffset = 0;
            refreshList();
        };
        addAndMakeVisible(btn);
    }

    for (int i = 0; i < kRowsPerPage; ++i)
    {
        auto& row = rows[static_cast<size_t>(i)];
        row.favBtn.onClick = [this, i]() {
            const int idx = rows[static_cast<size_t>(i)].entryIdx;
            if (idx < 0 || idx >= static_cast<int>(allEntries.size()))
                return;
            const auto& id = allEntries[static_cast<size_t>(idx)].id;
            if (favoriteIds.contains(id))
                favoriteIds.removeString(id);
            else
                favoriteIds.addIfNotAlreadyThere(id);
            saveFavorites();
            refreshList();
        };
        addChildComponent(row.favBtn);

        row.titleLabel.setFont(juce::FontOptions(13.5f, juce::Font::bold));
        row.titleLabel.setColour(juce::Label::textColourId, kTextPrimary);
        addChildComponent(row.titleLabel);

        row.catLabel.setFont(juce::FontOptions(11.5f, juce::Font::bold));
        row.catLabel.setColour(juce::Label::textColourId, kAccentCyan);
        row.catLabel.setJustificationType(juce::Justification::centredLeft);
        addChildComponent(row.catLabel);

        row.loadBtn.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF14382A));
        row.loadBtn.setColour(juce::TextButton::textColourOffId, kAccentGreen);
        row.loadBtn.onClick = [this, i]() {
            const int idx = rows[static_cast<size_t>(i)].entryIdx;
            if (idx < 0 || idx >= static_cast<int>(allEntries.size()))
                return;
            const auto& entry = allEntries[static_cast<size_t>(idx)];
            if (entry.factoryIdx >= 100)
                editor.audioProcessor.applyIconicSoundProfile(entry.factoryIdx - 100);
            else if (entry.factoryIdx >= 0)
                editor.audioProcessor.applyFactoryScenarioPreset(entry.factoryIdx);
            else if (entry.userFile.existsAsFile())
                editor.audioProcessor.loadPresetFromFile(entry.userFile);
            setVisible(false);
        };
        addChildComponent(row.loadBtn);
    }

    prevBtn.onClick = [this]() {
        pageOffset = std::max(0, pageOffset - kRowsPerPage);
        refreshList();
    };
    addAndMakeVisible(prevBtn);

    nextBtn.onClick = [this]() {
        if (pageOffset + kRowsPerPage < static_cast<int>(filteredIndices.size()))
        {
            pageOffset += kRowsPerPage;
            refreshList();
        }
    };
    addAndMakeVisible(nextBtn);

    saveNewBtn.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF163A56));
    saveNewBtn.setColour(juce::TextButton::textColourOffId, kAccentCyan);
    saveNewBtn.onClick = [this]() {
        setVisible(false);
        editor.openSavePresetChooser();
    };
    addAndMakeVisible(saveNewBtn);

    closeBtn.onClick = [this]() { setVisible(false); };
    addAndMakeVisible(closeBtn);

    loadFavorites();
}

void AIAutoPanAudioProcessorEditor::PresetBrowserOverlay::loadFavorites()
{
    favoriteIds.clear();
    const auto f = getSmartassFavoritesFile();
    if (!f.existsAsFile())
        return;

    juce::StringArray lines;
    f.readLines(lines);
    for (const auto& l : lines)
    {
        const auto trimmed = l.trim();
        if (trimmed.isNotEmpty())
            favoriteIds.addIfNotAlreadyThere(trimmed);
    }
}

void AIAutoPanAudioProcessorEditor::PresetBrowserOverlay::saveFavorites() const
{
    const auto f = getSmartassFavoritesFile();
    f.getParentDirectory().createDirectory();
    f.replaceWithText(favoriteIds.joinIntoString("\n"));
}

void AIAutoPanAudioProcessorEditor::PresetBrowserOverlay::refreshList()
{
    loadFavorites();
    allEntries.clear();

    struct BuiltinDef { const char* id; const char* name; const char* cat; int factoryIdx; };
    static constexpr BuiltinDef kBuiltins[] = {
        { "factory_0", "Club Techno Masterpiece",                        "Electronic",    0 },
        { "factory_1", "Billboard Pop Lead Vocal",                       "Pop / Hip-Hop", 1 },
        { "factory_2", "Hard 808 Trap & Drill",                          "Pop / Hip-Hop", 2 },
        { "factory_3", "Lush Melodic Trance & EDM",                      "Electronic",    3 },
        { "factory_4", "Live Indie Rock Band",                           "Live / Score",  4 },
        { "factory_5", "Epic Cinematic & Orchestral Score",              "Live / Score",  5 },
        { "factory_6", "Podcast / Dialogue Studio Clarity",              "Live / Score",  6 },
        { "factory_7", "Transparent 10-Stem AI Rescue",                  "Electronic",    7 },
        { "iconic_0",  "Iconic: Billboard Pop (Crisp Vocal & Tight Sub)","Pop / Hip-Hop", 100 },
        { "iconic_1",  "Iconic: Afterlife Techno (Deep Sub & Wide Space)","Electronic",   101 },
        { "iconic_2",  "Iconic: 808 Trap / Hip-Hop (Heavy 808 & Vox)",   "Pop / Hip-Hop", 102 },
        { "iconic_3",  "Iconic: 80s Synthwave (Studer Tape & Width)",    "Electronic",    103 },
        { "iconic_4",  "Iconic: Warm Lo-Fi / Indie (Cozy Analog Glue)",  "Live / Score",  104 }
    };

    for (const auto& b : kBuiltins)
    {
        PresetEntry e;
        e.id = b.id;
        e.name = b.name;
        e.category = b.cat;
        e.factoryIdx = b.factoryIdx;
        e.favorite = favoriteIds.contains(e.id);
        allEntries.push_back(std::move(e));
    }

    const auto docsDir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory);
    const std::array<juce::File, 2> scanDirs {
        docsDir.getChildFile("SmartassVST Presets"),
        docsDir
    };
    juce::StringArray seenPaths;
    for (const auto& dir : scanDirs)
    {
        if (!dir.isDirectory())
            continue;
        for (const auto& f : dir.findChildFiles(juce::File::findFiles, false, "*.aiautopan"))
        {
            const auto full = f.getFullPathName();
            if (seenPaths.contains(full))
                continue;
            seenPaths.add(full);

            PresetEntry e;
            e.id = "user_" + full;
            e.name = f.getFileNameWithoutExtension();
            e.category = "User Saved";
            e.factoryIdx = -1;
            e.userFile = f;
            e.favorite = favoriteIds.contains(e.id);
            allEntries.push_back(std::move(e));
        }
    }

    for (int c = 0; c < static_cast<int>(catButtons.size()); ++c)
    {
        const bool sel = (c == activeCategory);
        catButtons[static_cast<size_t>(c)].setColour(
            juce::TextButton::buttonColourId,
            sel ? juce::Colour(0xFF163A56) : juce::Colour(0xFF111827));
        catButtons[static_cast<size_t>(c)].setColour(
            juce::TextButton::textColourOffId,
            sel ? kAccentCyan : kTextPrimary);
    }

    const auto query = searchBox.getText().trim().toLowerCase();
    filteredIndices.clear();
    for (int i = 0; i < static_cast<int>(allEntries.size()); ++i)
    {
        const auto& e = allEntries[static_cast<size_t>(i)];
        bool catMatch = true;
        if (activeCategory == 1)      catMatch = e.favorite;
        else if (activeCategory == 2) catMatch = (e.category == "Electronic");
        else if (activeCategory == 3) catMatch = (e.category == "Pop / Hip-Hop");
        else if (activeCategory == 4) catMatch = (e.category == "Live / Score");
        else if (activeCategory == 5) catMatch = (e.category == "User Saved");

        if (!catMatch)
            continue;

        if (query.isNotEmpty() &&
            !e.name.toLowerCase().contains(query) &&
            !e.category.toLowerCase().contains(query))
            continue;

        filteredIndices.push_back(i);
    }

    if (pageOffset >= static_cast<int>(filteredIndices.size()))
        pageOffset = 0;

    const auto starOn  = juce::String::fromUTF8("\xe2\x98\x85");
    const auto starOff = juce::String::fromUTF8("\xe2\x98\x86");

    for (int r = 0; r < kRowsPerPage; ++r)
    {
        auto& row = rows[static_cast<size_t>(r)];
        const int fPos = pageOffset + r;
        const bool show = (fPos < static_cast<int>(filteredIndices.size()));
        row.favBtn.setVisible(show);
        row.titleLabel.setVisible(show);
        row.catLabel.setVisible(show);
        row.loadBtn.setVisible(show);

        if (!show)
        {
            row.entryIdx = -1;
            continue;
        }

        const int idx = filteredIndices[static_cast<size_t>(fPos)];
        row.entryIdx = idx;
        const auto& e = allEntries[static_cast<size_t>(idx)];
        row.favBtn.setButtonText(e.favorite ? starOn : starOff);
        row.favBtn.setColour(juce::TextButton::textColourOffId, e.favorite ? kWarnAmber : kTextMuted);
        row.titleLabel.setText(e.name, juce::dontSendNotification);
        row.catLabel.setText(e.category, juce::dontSendNotification);
    }

    prevBtn.setEnabled(pageOffset > 0);
    nextBtn.setEnabled(pageOffset + kRowsPerPage < static_cast<int>(filteredIndices.size()));
    resized();
    repaint();
}

void AIAutoPanAudioProcessorEditor::PresetBrowserOverlay::paint(juce::Graphics& g)
{
    g.fillAll(kBgDark.withAlpha(0.92f));
    auto card = getLocalBounds().withSizeKeepingCentre(780, 510).toFloat();
    g.setColour(juce::Colour(0xFF0F172A));
    g.fillRoundedRectangle(card, 12.0f);
    g.setColour(kPanelBorder);
    g.drawRoundedRectangle(card.reduced(0.5f), 12.0f, 1.5f);

    auto inner = card.reduced(22.0f, 16.0f);
    auto hdr = inner.removeFromTop(30.0f);
    g.setColour(kAccentCyan);
    g.setFont(juce::FontOptions(18.0f, juce::Font::bold));
    g.drawText("SMARTASS PRESET BROWSER  (" + juce::String(filteredIndices.size()) + " PRESETS)",
               hdr.removeFromLeft(430.0f), juce::Justification::centredLeft);

    if (filteredIndices.empty())
    {
        g.setColour(kTextMuted);
        g.setFont(juce::FontOptions(14.0f));
        g.drawText("No presets match the current filter or search query.",
                   card.withSizeKeepingCentre(500.0f, 40.0f), juce::Justification::centred);
    }
}

void AIAutoPanAudioProcessorEditor::PresetBrowserOverlay::resized()
{
    auto card = getLocalBounds().withSizeKeepingCentre(780, 510).reduced(22, 16);
    auto topBar = card.removeFromTop(30);
    closeBtn.setBounds(topBar.removeFromRight(84));
    topBar.removeFromRight(8);
    saveNewBtn.setBounds(topBar.removeFromRight(124));
    topBar.removeFromRight(8);
    nextBtn.setBounds(topBar.removeFromRight(68));
    topBar.removeFromRight(6);
    prevBtn.setBounds(topBar.removeFromRight(68));

    card.removeFromTop(10);
    searchBox.setBounds(card.removeFromTop(32));
    card.removeFromTop(10);

    auto catBar = card.removeFromTop(28);
    const int catW = (catBar.getWidth() - 5 * 6) / 6;
    for (int c = 0; c < static_cast<int>(catButtons.size()); ++c)
    {
        catButtons[static_cast<size_t>(c)].setBounds(catBar.removeFromLeft(catW));
        catBar.removeFromLeft(6);
    }

    card.removeFromTop(12);
    for (int r = 0; r < kRowsPerPage; ++r)
    {
        auto rArea = card.removeFromTop(36);
        card.removeFromTop(6);
        auto& row = rows[static_cast<size_t>(r)];
        row.favBtn.setBounds(rArea.removeFromLeft(36).reduced(0, 2));
        rArea.removeFromLeft(10);
        row.loadBtn.setBounds(rArea.removeFromRight(78).reduced(0, 2));
        rArea.removeFromLeft(4);
        row.catLabel.setBounds(rArea.removeFromRight(130));
        rArea.removeFromRight(8);
        row.titleLabel.setBounds(rArea);
    }
}

// ============================================================================
// v45.0 Background Offline Multi-Stem Batch Render Progress & Cancel Overlay
// ============================================================================
AIAutoPanAudioProcessorEditor::BatchProgressOverlay::BatchProgressOverlay(AIAutoPanAudioProcessorEditor& owner)
    : editor(owner)
{
    cancelBtn.setColour(juce::TextButton::buttonColourId, juce::Colour(0xFF4C1D24));
    cancelBtn.setColour(juce::TextButton::textColourOffId, kAccentRose);
    cancelBtn.onClick = [this]() {
        editor.audioProcessor.cancelBatchStemRender();
        setVisible(false);
    };
    addAndMakeVisible(cancelBtn);
}

void AIAutoPanAudioProcessorEditor::BatchProgressOverlay::paint(juce::Graphics& g)
{
    g.fillAll(kBgDark.withAlpha(0.88f));
    auto card = getLocalBounds().toFloat().withSizeKeepingCentre(500.0f, 195.0f);
    g.setColour(juce::Colour(0xFF0F172A));
    g.fillRoundedRectangle(card, 12.0f);
    g.setColour(kAccentCyan);
    g.drawRoundedRectangle(card.reduced(0.5f), 12.0f, 1.5f);

    auto inner = card.reduced(26.0f, 20.0f);
    g.setColour(kAccentCyan);
    g.setFont(juce::FontOptions(17.5f, juce::Font::bold));
    g.drawText("OFFLINE MULTI-STEM AI MIX & MASTER...", inner.removeFromTop(28.0f), juce::Justification::centred);

    inner.removeFromTop(12.0f);
    const float p = std::clamp(editor.cachedSnapshot.batchRenderProgress01, 0.0f, 1.0f);
    g.setColour(kTextPrimary);
    g.setFont(juce::FontOptions(13.0f, juce::Font::bold));
    g.drawText("Rendering Linear-Phase + Closed-Loop LUFS Master ("
               + juce::String(static_cast<int>(std::round(p * 100.0f))) + "%)",
               inner.removeFromTop(22.0f), juce::Justification::centred);

    inner.removeFromTop(8.0f);
    auto bar = inner.removeFromTop(14.0f);
    g.setColour(juce::Colour(0xFF0A0F1A));
    g.fillRoundedRectangle(bar, 6.0f);
    g.setColour(kAccentGreen);
    if (p > 0.01f)
        g.fillRoundedRectangle(bar.withWidth(std::max(10.0f, bar.getWidth() * p)), 6.0f);
}

void AIAutoPanAudioProcessorEditor::BatchProgressOverlay::resized()
{
    auto card = getLocalBounds().withSizeKeepingCentre(500, 195).reduced(26, 20);
    cancelBtn.setBounds(card.removeFromBottom(32).withSizeKeepingCentre(150, 32));
}

AIAutoPanAudioProcessorEditor::MixReviewOverlay::MixReviewOverlay(
    AIAutoPanAudioProcessorEditor& owner)
    : editor(owner),
      trackList("Pending track proposals", this)
{
    trackList.setColour(juce::ListBox::backgroundColourId, juce::Colour(0xFF0B1220));
    trackList.setColour(juce::ListBox::outlineColourId, kPanelBorder);
    trackList.setRowHeight(66);
    trackList.setMultipleSelectionEnabled(false);
    trackList.setTitle("Track proposals");
    trackList.setTooltip("Select a track with the arrow keys. Press Enter or click a row to include or exclude it.");
    addAndMakeVisible(trackList);

    summaryLabel.setText("After applying, check Last Linked-Track Delivery for each track's response.",
                         juce::dontSendNotification);
    summaryLabel.setColour(juce::Label::textColourId, kTextMuted);
    summaryLabel.setFont(juce::FontOptions(13.0f));
    summaryLabel.setJustificationType(juce::Justification::centredLeft);
    addAndMakeVisible(summaryLabel);

    selectionLabel.setColour(juce::Label::textColourId, kAccentCyan);
    selectionLabel.setFont(juce::FontOptions(12.0f, juce::Font::bold));
    selectionLabel.setJustificationType(juce::Justification::centredLeft);
    addAndMakeVisible(selectionLabel);

    reviewProfileBox.addItem("Conservative", 1);
    reviewProfileBox.addItem("Balanced", 2);
    reviewProfileBox.addItem("Creative", 3);
    reviewProfileBox.setTextWhenNothingSelected("All tracks...");
    reviewProfileBox.setTitle("All tracks proposal profile");
    reviewProfileBox.setTooltip("Set the profile for every staged track, replacing individual track profiles. This does not audition audio or change the master proposal.");
    reviewProfileBox.onChange = [this]() {
        if (!choices.empty() && !editor.audioProcessor.setPendingWholeSongProposalProfile(
                choices.front().reviewRevision, reviewProfileBox.getSelectedId() - 1))
            juce::AlertWindow::showMessageBoxAsync(
                juce::MessageBoxIconType::WarningIcon,
                "Could Not Change Profile",
                "The proposal changed or this profile did not pass the safety check. Refresh the review and try again.");
        refresh();
    };
    addAndMakeVisible(reviewProfileBox);

    extendAnalysisButton.setTooltip("Play another passage and add it to this session's previous analysis.");
    extendAnalysisButton.onClick = [this]() {
        const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
            juce::MessageBoxIconType::InfoIcon, "Extend Previous Analysis",
            "Play the additional passage in the DAW, then stop analysis to review the updated proposal. "
            "Repeated passages count again, earlier measurements remain, and the DAW edit selection is not detected. "
            "Finishing with new audio replaces this pending proposal.",
            "Start Analysis", "Cancel", this);
        juce::Component::SafePointer<MixReviewOverlay> safeThis(this);
        juce::AlertWindow::showAsync(options, [safeThis](int result) {
            if (safeThis == nullptr || result != 1)
                return;
            if (safeThis->editor.audioProcessor.beginExtendPlayedAnalysis())
                safeThis->setVisible(false);
            else
                juce::AlertWindow::showMessageBoxAsync(
                    juce::MessageBoxIconType::WarningIcon, "Previous Analysis Unavailable",
                    "Complete an analysis in this session before extending it.");
        });
    };
    addAndMakeVisible(extendAnalysisButton);
    editSectionButton.setTooltip("Edit the selected track's section targets before applying. Changes do not audition audio.");
    editSectionButton.onClick = [this]() {
        const int row = trackList.getSelectedRow();
        if (row < 0 || row >= static_cast<int>(choices.size()) || !choices[static_cast<size_t>(row)].hasEditableSections)
            return;
        juce::PopupMenu menu;
        menu.addItem(1, "Drop");
        menu.addItem(2, "Breakdown");
        menu.addItem(3, "Buildup");
        const auto choice = choices[static_cast<size_t>(row)];
        juce::Component::SafePointer<MixReviewOverlay> safeThis(this);
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&editSectionButton),
            [safeThis, choice](int selection) {
                if (safeThis != nullptr && selection >= 1 && selection <= 3 && safeThis->isVisible())
                    safeThis->openSectionEditor(choice, selection - 1);
            });
    };
    addAndMakeVisible(editSectionButton);

    trackProfileButton.setTooltip("Set the selected track's proposal profile. This adjusts selected targets, not a complete blend with its current settings.");
    trackProfileButton.onClick = [this]() {
        const int row = trackList.getSelectedRow();
        if (row < 0 || row >= static_cast<int>(choices.size()))
            return;
        const auto choice = choices[static_cast<size_t>(row)];
        juce::PopupMenu menu;
        menu.addItem(1, "Conservative", true, choice.proposalProfile == 0);
        menu.addItem(2, "Balanced", true, choice.proposalProfile == 1);
        menu.addItem(3, "Creative", true, choice.proposalProfile == 2);
        juce::Component::SafePointer<MixReviewOverlay> safeThis(this);
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&trackProfileButton),
            [safeThis, choice](int selected) {
                if (safeThis == nullptr || !safeThis->isVisible() || selected < 1 || selected > 3)
                    return;
                if (!safeThis->editor.audioProcessor.setPendingWholeSongTrackProposalProfile(
                        choice.reviewRevision, choice.targetInstanceId, selected - 1))
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::MessageBoxIconType::WarningIcon, "Track Profile Not Changed",
                        "The proposal changed or this profile did not pass the safety check. Refresh the review and try again.");
                safeThis->refresh();
            });
    };
    addAndMakeVisible(trackProfileButton);

    trackStrengthButton.setTooltip("Set the selected track's continuous proposal strength. 0% makes no change; 100% uses the staged targets.");
    trackStrengthButton.onClick = [this]() {
        const int row = trackList.getSelectedRow();
        if (row < 0 || row >= static_cast<int>(choices.size()))
            return;
        const auto choice = choices[static_cast<size_t>(row)];
        juce::PopupMenu menu;
        const std::array<int, 5> strengths { 0, 25, 50, 75, 100 };
        for (size_t i = 0; i < strengths.size(); ++i)
            menu.addItem(static_cast<int>(i + 1),
                         juce::String(strengths[i]) + "%",
                         true, choice.proposalStrengthPct == strengths[i]);
        juce::Component::SafePointer<MixReviewOverlay> safeThis(this);
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&trackStrengthButton),
            [safeThis, choice, strengths](int selected) {
                if (safeThis == nullptr || !safeThis->isVisible()
                    || selected < 1 || selected > static_cast<int>(strengths.size()))
                    return;
                if (!safeThis->editor.audioProcessor.setPendingWholeSongTrackProposalStrength(
                        choice.reviewRevision, choice.targetInstanceId, strengths[static_cast<size_t>(selected - 1)]))
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::MessageBoxIconType::WarningIcon, "Track Strength Not Changed",
                        "The proposal changed or this strength did not pass the safety check.");
                safeThis->refresh();
            });
    };
    addAndMakeVisible(trackStrengthButton);

    maskingRulesButton.setTooltip(
        "Create directed track-to-track masking priorities with a frequency range and a hard maximum cut. "
        "Changes are saved for the next Auto Mix solve; the staged proposal is not silently rewritten.");
    maskingRulesButton.onClick = [this]() { openMaskingRulesEditor(); };
    addAndMakeVisible(maskingRulesButton);

    previewMasterButton.setTooltip("Preview only the staged master processing. Linked-track proposals are not auditioned.");
    previewMasterButton.onClick = [this]() {
        if (editor.audioProcessor.isPendingMasterPreviewActive())
        {
            editor.audioProcessor.stopPendingMasterPreview();
            updatePreviewButton();
            return;
        }
        const auto options = juce::MessageBoxOptions::makeOptionsOkCancel(
            juce::MessageBoxIconType::WarningIcon, "Master-only Preview",
            "This previews the staged master profile only; linked-track proposals are not auditioned. "
            "It changes live output and real-time recordings. Do not bounce while previewing. "
            "It uses the current master DSP, so filter and dynamics tails may persist briefly after stopping. "
            "Host parameters and project state are not changed. Enable Auto Master before starting.",
            "Preview Master", "Cancel", this);
        juce::Component::SafePointer<MixReviewOverlay> safeThis(this);
        juce::AlertWindow::showAsync(options, [safeThis](int result) {
            if (safeThis == nullptr || result != 1 || !safeThis->isVisible())
                return;
            if (!safeThis->editor.audioProcessor.beginPendingMasterPreview())
                juce::AlertWindow::showMessageBoxAsync(
                    juce::MessageBoxIconType::WarningIcon, "Master Preview Unavailable",
                    "A valid pending master proposal, master mode, enabled Auto Master, and live processing are required. "
                    "Disable AI bypass, reference listening, and blind master A/B before previewing.");
            safeThis->updatePreviewButton();
        });
    };
    addAndMakeVisible(previewMasterButton);

    auditionFullButton.setTooltip("Temporarily audition the staged linked-track + master proposal live. Reverts automatically when stopped or closed.");
    auditionFullButton.onClick = [this]() {
        if (editor.audioProcessor.isFullProposalAuditionActive())
        {
            editor.audioProcessor.stopFullProposalAudition();
            updatePreviewButton();
            return;
        }
        if (!editor.audioProcessor.beginFullProposalAudition())
            juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon,
                "Full Audition Unavailable",
                "Include at least one linked track or enable Auto Master before auditioning.");
        updatePreviewButton();
    };
    addAndMakeVisible(auditionFullButton);

    rationaleText.setMultiLine(true);
    rationaleText.setReadOnly(true);
    rationaleText.setScrollbarsShown(true);
    rationaleText.setTitle("Selected proposal explanation");
    rationaleText.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xFF101827));
    rationaleText.setColour(juce::TextEditor::textColourId, kTextPrimary);
    rationaleText.setColour(juce::TextEditor::outlineColourId, kPanelBorder);
    rationaleText.setFont(juce::FontOptions(12.0f));
    addAndMakeVisible(rationaleText);

    reportText.setMultiLine(true);
    reportText.setReadOnly(true);
    reportText.setScrollbarsShown(true);
    reportText.setTitle("Complete AutoMix proposal details");
    reportText.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xFF101827));
    reportText.setColour(juce::TextEditor::textColourId, kTextPrimary);
    reportText.setFont(juce::FontOptions(13.0f));
    addChildComponent(reportText);
    detailsButton.setTooltip("Show the full proposal, including any pending master settings and explanations.");
    detailsButton.onClick = [this]() {
        showFullReport = !showFullReport;
        trackList.setVisible(!showFullReport);
        rationaleText.setVisible(!showFullReport);
        reportText.setVisible(showFullReport);
        const bool compact = std::min(940, std::max(300, getWidth() - 32)) < 650;
        detailsButton.setButtonText(showFullReport ? (compact ? "Tracks" : "Track List")
                                                 : (compact ? "Details" : "Full Details"));
        if (showFullReport)
        {
            reportText.setText(editor.audioProcessor.getPendingWholeSongReviewText(true), false);
            reportText.setCaretPosition(0);
            reportText.grabKeyboardFocus();
        }
        else
            trackList.grabKeyboardFocus();
    };
    addAndMakeVisible(detailsButton);

    auto styleButton = [](juce::TextButton& button, juce::Colour background, juce::Colour text) {
        button.setColour(juce::TextButton::buttonColourId, background);
        button.setColour(juce::TextButton::textColourOffId, text);
        button.setColour(juce::TextButton::textColourOnId, text);
    };
    styleButton(applyButton, juce::Colour(0xFF065F46), kTextPrimary);
    styleButton(discardButton, juce::Colour(0xFF4C1D2B), juce::Colour(0xFFFFB4C0));
    styleButton(keepEditingButton, juce::Colour(0xFF1E293B), kTextPrimary);
    applyButton.onClick = [this]() {
        if (!editor.audioProcessor.canApplyPendingWholeSongMix())
        {
            refresh();
            return;
        }
        editor.audioProcessor.applyPendingWholeSongMix();
        if (editor.audioProcessor.hasPendingWholeSongReview())
        {
            juce::AlertWindow::showMessageBoxAsync(
                juce::MessageBoxIconType::WarningIcon, "Mix Not Sent",
                "The pending proposal could not be sent. It remains available for review; check the linked-track status and try again.");
            refresh();
            return;
        }
        setVisible(false);
    };
    discardButton.onClick = [this]() {
        editor.audioProcessor.discardPendingWholeSongMix();
        setVisible(false);
    };
    keepEditingButton.onClick = [this]() { setVisible(false); };
    addAndMakeVisible(applyButton);
    addAndMakeVisible(discardButton);
    addAndMakeVisible(keepEditingButton);
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::refresh()
{
    choices = editor.audioProcessor.getPendingWholeSongTrackChoices();
    updateAnalysisNotice(editor.audioProcessor.getUIStateSnapshot());
    const auto selectedCount = std::count_if(choices.begin(), choices.end(),
        [](const auto& choice) { return choice.included; });
    const bool hasMaster = editor.audioProcessor.hasPendingAutoMasterProposal();
    updatePreviewButton();
    extendAnalysisButton.setEnabled(editor.audioProcessor.canExtendPlayedAnalysis());
    reviewProfileBox.setEnabled(!choices.empty());
    const int defaultProfile = editor.audioProcessor.getPendingWholeSongProposalProfile();
    const bool mixedProfiles = std::any_of(choices.begin(), choices.end(),
        [defaultProfile](const auto& choice) { return choice.proposalProfile != defaultProfile; });
    reviewProfileBox.setSelectedId(mixedProfiles ? 0 : defaultProfile + 1, juce::dontSendNotification);
    selectionLabel.setText(
        juce::String(static_cast<int>(selectedCount)) + " of "
            + juce::String(static_cast<int>(choices.size())) + " tracks selected"
            + (hasMaster ? "  |  Master proposal will also apply" : ""),
        juce::dontSendNotification);
    const bool canApply = editor.audioProcessor.canApplyPendingWholeSongMix();
    applyButton.setEnabled(canApply);
    applyButton.setButtonText(std::min(940, std::max(300, getWidth() - 32)) < 650
        ? "Apply" : (hasMaster ? "Apply + Master" : "Apply Selected"));
    applyButton.setTooltip(canApply
        ? "Send selected track proposals and apply any pending master proposal. Check Last Linked-Track Delivery afterward."
        : "Select a track before applying; no master proposal is available.");
    trackList.updateContent();
    selectedRowsChanged(trackList.getSelectedRow());
    trackList.repaint();
    repaint();
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::updateAnalysisNotice(
    const AIAutoPanAudioProcessor::UIStateSnapshot& snapshot)
{
    const auto text = !snapshot.analysisChangeCheckAvailable
        ? "Analysis change check unavailable. Review diagnostics before applying."
        : snapshot.analysisChangesDetected
            ? "Observed settings changed since analysis. Consider reanalyzing."
            : "After applying, check Last Linked-Track Delivery for each track's response.";
    summaryLabel.setText(text, juce::dontSendNotification);
    summaryLabel.setColour(juce::Label::textColourId,
                           !snapshot.analysisChangeCheckAvailable || snapshot.analysisChangesDetected
                               ? kWarnAmber : kTextMuted);
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::updatePreviewButton()
{
    const bool active = editor.audioProcessor.isPendingMasterPreviewActive();
    const bool fullActive = editor.audioProcessor.isFullProposalAuditionActive();
    const bool compact = std::min(940, std::max(300, getWidth() - 32)) < 650;
    previewMasterButton.setButtonText(active ? (compact ? "Stop Mstr" : "Stop Master")
                                             : (compact ? "Mstr..." : "Preview Master..."));
    previewMasterButton.setEnabled(active || editor.audioProcessor.hasPendingAutoMasterProposal());
    auditionFullButton.setButtonText(fullActive ? (compact ? "Stop Mix" : "Stop Audition")
                                                : (compact ? "Audition" : "Audition Mix"));
    auditionFullButton.setColour(juce::TextButton::buttonColourId,
                                 fullActive ? juce::Colour(0xFF78350F) : juce::Colour(0xFF1E3A5F));
    auditionFullButton.setEnabled(fullActive || editor.audioProcessor.canApplyPendingWholeSongMix());
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::visibilityChanged()
{
    if (!isVisible())
    {
        editor.audioProcessor.stopFullProposalAudition();
        editor.audioProcessor.stopPendingMasterPreview();
    }
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::focusTrackList()
{
    showFullReport = false;
    trackList.setVisible(true);
    rationaleText.setVisible(true);
    reportText.setVisible(false);
    detailsButton.setButtonText(std::min(940, std::max(300, getWidth() - 32)) < 650 ? "Details" : "Full Details");
    if (!choices.empty())
        trackList.selectRow(0);
    trackList.grabKeyboardFocus();
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::openMaskingRulesEditor()
{
    if (maskingRulesEditor != nullptr)
        return;
    if (choices.size() < 2)
    {
        juce::AlertWindow::showMessageBoxAsync(
            juce::MessageBoxIconType::InfoIcon, "Track Masking Rules",
            "Analyze at least two active linked tracks before creating a track-to-track rule.");
        return;
    }

    const auto availableChoices = choices;
    const auto existingRules = editor.audioProcessor.getTrackMaskingRules();
    juce::StringArray trackItems;
    for (const auto& choice : availableChoices)
        trackItems.add(choice.displayName + " [" + juce::String(static_cast<int64_t>(choice.targetInstanceId)) + "]");

    juce::StringArray removeItems;
    for (const auto& rule : existingRules)
        removeItems.add(juce::String(rule.priorityTrackName) + " > "
            + juce::String(rule.yieldingTrackName) + " (max "
            + juce::String(rule.maxCutDb, 1) + " dB)");

    maskingRulesEditor = std::make_unique<juce::AlertWindow>(
        "Track-to-Track Masking Rules",
        "The priority track makes room in the yielding track only when both overlap in the analyzed audio. "
        "The cut is limited to the selected frequency range and maximum dB. "
        "Rules persist with the project and apply on the next Auto Mix solve; this staged proposal stays unchanged.",
        juce::MessageBoxIconType::NoIcon);
    maskingRulesEditor->addComboBox("priority", trackItems, "Priority track (keep clear)");
    maskingRulesEditor->addComboBox("yielding", trackItems, "Yielding track (cut)");
    maskingRulesEditor->addTextEditor("maxCut", "3.0", "Maximum cut (dB, 0.5 to 6)");
    maskingRulesEditor->addTextEditor("minHz", "1000", "Lowest affected band center (Hz)");
    maskingRulesEditor->addTextEditor("maxHz", "8000", "Highest affected band center (Hz)");
    maskingRulesEditor->addComboBox("remove", removeItems, "Existing rule to remove");
    if (auto* removeBox = maskingRulesEditor->getComboBoxComponent("remove"))
        removeBox->setSelectedId(0, juce::dontSendNotification);
    maskingRulesEditor->addButton("Save / Update", 1);
    maskingRulesEditor->addButton("Remove Rule", 2);
    maskingRulesEditor->addButton("EDM Template", 10);
    maskingRulesEditor->addButton("Hip-Hop Template", 11);
    maskingRulesEditor->addButton("Live Band Template", 12);
    maskingRulesEditor->addButton("Cancel", 0);

    juce::Component::SafePointer<MixReviewOverlay> safeThis(this);
    maskingRulesEditor->enterModalState(true, juce::ModalCallbackFunction::create(
        [safeThis, availableChoices](int result) {
            if (safeThis == nullptr || safeThis->maskingRulesEditor == nullptr)
                return;
            const auto* priorityBox = safeThis->maskingRulesEditor->getComboBoxComponent("priority");
            const auto* yieldingBox = safeThis->maskingRulesEditor->getComboBoxComponent("yielding");
            const auto* removeBox = safeThis->maskingRulesEditor->getComboBoxComponent("remove");
            const int priorityIndex = priorityBox != nullptr ? priorityBox->getSelectedItemIndex() : -1;
            const int yieldingIndex = yieldingBox != nullptr ? yieldingBox->getSelectedItemIndex() : -1;
            const int removeIndex = removeBox != nullptr ? removeBox->getSelectedItemIndex() : -1;
            const juce::String maxCut = safeThis->maskingRulesEditor->getTextEditorContents("maxCut");
            const juce::String minHz = safeThis->maskingRulesEditor->getTextEditorContents("minHz");
            const juce::String maxHz = safeThis->maskingRulesEditor->getTextEditorContents("maxHz");

            juce::MessageManager::callAsync(
                [safeThis, availableChoices, result, priorityIndex, yieldingIndex,
                 removeIndex, maxCut, minHz, maxHz]() {
                    if (safeThis == nullptr)
                        return;
                    safeThis->maskingRulesEditor.reset();
                    if (result == 0 || !safeThis->isVisible())
                        return;
                    if (result >= 10 && result <= 12)
                    {
                        const auto preset = (result == 10) ? aiautopan::MaskingTemplatePreset::EDMClub
                            : ((result == 11) ? aiautopan::MaskingTemplatePreset::HipHopVocal808
                                              : aiautopan::MaskingTemplatePreset::LiveBand);
                        safeThis->editor.audioProcessor.applyMaskingTemplatePreset(preset);
                        safeThis->refresh();
                        return;
                    }
                    if (result == 2)
                    {
                        if (removeIndex < 0
                            || !safeThis->editor.audioProcessor.removeTrackMaskingRule(
                                static_cast<size_t>(removeIndex)))
                            juce::AlertWindow::showMessageBoxAsync(
                                juce::MessageBoxIconType::WarningIcon, "Rule Not Removed",
                                "Select an existing rule, then try again.");
                        safeThis->refresh();
                        return;
                    }

                    float maxCutDb = 0.0f, minFrequencyHz = 0.0f, maxFrequencyHz = 0.0f;
                    if (result != 1 || priorityIndex < 0 || yieldingIndex < 0
                        || priorityIndex >= static_cast<int>(availableChoices.size())
                        || yieldingIndex >= static_cast<int>(availableChoices.size())
                        || priorityIndex == yieldingIndex
                        || !parseFiniteNumber(maxCut, maxCutDb)
                        || !parseFiniteNumber(minHz, minFrequencyHz)
                        || !parseFiniteNumber(maxHz, maxFrequencyHz))
                    {
                        juce::AlertWindow::showMessageBoxAsync(
                            juce::MessageBoxIconType::WarningIcon, "Rule Not Saved",
                            "Choose two different tracks and enter valid cut and frequency limits.");
                        return;
                    }

                    const auto& priority = availableChoices[static_cast<size_t>(priorityIndex)];
                    const auto& yielding = availableChoices[static_cast<size_t>(yieldingIndex)];
                    aiautopan::TrackMaskingRule rule;
                    rule.priorityTrackId = priority.targetInstanceId;
                    rule.yieldingTrackId = yielding.targetInstanceId;
                    rule.priorityTrackName = priority.displayName.toStdString();
                    rule.yieldingTrackName = yielding.displayName.toStdString();
                    rule.maxCutDb = maxCutDb;
                    rule.minFrequencyHz = minFrequencyHz;
                    rule.maxFrequencyHz = maxFrequencyHz;
                    if (!safeThis->editor.audioProcessor.setTrackMaskingRule(rule))
                    {
                        juce::AlertWindow::showMessageBoxAsync(
                            juce::MessageBoxIconType::WarningIcon, "Rule Not Saved",
                            "The rule is invalid or the project already has the maximum of 16 masking rules.");
                        return;
                    }
                    safeThis->refresh();
                });
        }));
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::paint(juce::Graphics& g)
{
    g.fillAll(kBgDark.withAlpha(0.90f));
    const auto card = getLocalBounds().toFloat().withSizeKeepingCentre(
        static_cast<float>(std::min(940, std::max(300, getWidth() - 32))),
        static_cast<float>(std::min(700, std::max(300, getHeight() - 32))));
    drawGlassCard(g, card, 16.0f);

    auto header = card.reduced(26.0f, 18.0f).removeFromTop(34.0f);
    g.setColour(kAccentCyan);
    g.setFont(juce::FontOptions(19.0f, juce::Font::bold));
    g.drawText("REVIEW AND APPLY  /  AI MIX", header, juce::Justification::centredLeft);

}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::resized()
{
    const int cardWidth = std::min(940, std::max(300, getWidth() - 32));
    const int cardHeight = std::min(700, std::max(300, getHeight() - 32));
    auto card = getLocalBounds().withSizeKeepingCentre(cardWidth, cardHeight).reduced(26, 18);
    card.removeFromTop(77);
    auto selectionRow = card.removeFromTop(22);
    reviewProfileBox.setBounds(selectionRow.removeFromRight(std::min(180, selectionRow.getWidth() / 2)));
    card.removeFromTop(4);
    auto actionRow = card.removeFromTop(28);
    const int actionWidth = actionRow.getWidth() / 7;
    extendAnalysisButton.setButtonText(cardHeight < 430 || cardWidth < 650 ? "Extend..." : "Extend Analysis...");
    editSectionButton.setButtonText(cardWidth < 650 ? "Sections..." : "Edit Sections...");
    trackProfileButton.setButtonText(cardWidth < 650 ? "Profile..." : "Track Profile...");
    trackStrengthButton.setButtonText(cardWidth < 650 ? "Strength..." : "Track Strength...");
    maskingRulesButton.setButtonText(cardWidth < 650 ? "Masks..." : "Masking Rules...");
    updatePreviewButton();
    auditionFullButton.setBounds(actionRow.removeFromLeft(actionWidth));
    previewMasterButton.setBounds(actionRow.removeFromLeft(actionWidth));
    editSectionButton.setBounds(actionRow.removeFromLeft(actionWidth));
    trackProfileButton.setBounds(actionRow.removeFromLeft(actionWidth));
    trackStrengthButton.setBounds(actionRow.removeFromLeft(actionWidth));
    maskingRulesButton.setBounds(actionRow.removeFromLeft(actionWidth));
    extendAnalysisButton.setBounds(actionRow);
    selectionLabel.setBounds(selectionRow);
    card.removeFromTop(8);
    auto footer = card.removeFromBottom(42);
    if (cardWidth < 650)
    {
        const int gap = 4;
        const int buttonWidth = std::max(0, (footer.getWidth() - gap * 3) / 4);
        detailsButton.setBounds(footer.removeFromLeft(buttonWidth));
        footer.removeFromLeft(gap);
        keepEditingButton.setBounds(footer.removeFromLeft(buttonWidth));
        footer.removeFromLeft(gap);
        discardButton.setBounds(footer.removeFromLeft(buttonWidth));
        footer.removeFromLeft(gap);
        applyButton.setBounds(footer);
        detailsButton.setButtonText(showFullReport ? "Tracks" : "Details");
        keepEditingButton.setButtonText("Later");
        discardButton.setButtonText("Discard");
        applyButton.setButtonText("Apply");
    }
    else
    {
        detailsButton.setBounds(footer.removeFromLeft(120));
        applyButton.setBounds(footer.removeFromRight(160));
        footer.removeFromRight(10);
        discardButton.setBounds(footer.removeFromRight(145));
        footer.removeFromRight(10);
        keepEditingButton.setBounds(footer.removeFromRight(140));
        detailsButton.setButtonText(showFullReport ? "Track List" : "Full Details");
        keepEditingButton.setButtonText("Keep Editing");
        discardButton.setButtonText("Discard Preview");
        applyButton.setButtonText(editor.audioProcessor.hasPendingAutoMasterProposal() ? "Apply + Master" : "Apply Selected");
    }
    reportText.setBounds(card);
    rationaleText.setBounds(card.removeFromBottom(std::min(150, std::max(76, card.getHeight() / 2))));
    card.removeFromBottom(8);
    trackList.setBounds(card);
    summaryLabel.setBounds(getLocalBounds().withSizeKeepingCentre(cardWidth, cardHeight)
                               .reduced(26, 18).withY(
                                   getLocalBounds().withSizeKeepingCentre(cardWidth, cardHeight).getY() + 52)
                               .withHeight(20));
}

int AIAutoPanAudioProcessorEditor::MixReviewOverlay::getNumRows()
{
    return static_cast<int>(choices.size());
}

juce::String AIAutoPanAudioProcessorEditor::MixReviewOverlay::getNameForRow(int rowNumber)
{
    if (rowNumber < 0 || rowNumber >= static_cast<int>(choices.size()))
        return {};
    const auto& choice = choices[static_cast<size_t>(rowNumber)];
    static constexpr std::array<const char*, 3> profileNames { "Conservative", "Balanced", "Creative" };
    return choice.displayName + (choice.included ? ", included" : ", excluded")
        + (choice.blocksMasterDirectives ? ", blocks master directives" : "")
        + (choice.limitsDirectiveTargets ? ", limits incoming targets" : "")
        + (choice.excludesDirectiveTargets ? ", excludes incoming targets" : "")
        + (choice.pinsLiveTargets ? ", pins live targets" : "")
        + ", profile " + profileNames[static_cast<size_t>(std::clamp(choice.proposalProfile, 0, 2))]
        + ", strength " + juce::String(choice.proposalStrengthPct) + " percent"
        + ", role " + choice.roleName + ", role score "
        + juce::String(static_cast<int>(std::round(choice.roleConfidence * 100.0f))) + " percent";
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::paintListBoxItem(
    int rowNumber, juce::Graphics& g, int width, int height, bool rowIsSelected)
{
    if (rowNumber < 0 || rowNumber >= static_cast<int>(choices.size()))
        return;

    const auto& choice = choices[static_cast<size_t>(rowNumber)];
    auto row = juce::Rectangle<float>(0.0f, 0.0f, static_cast<float>(width),
                                      static_cast<float>(height)).reduced(5.0f, 3.0f);
    g.setColour(choice.included ? juce::Colour(0xFF152237) : juce::Colour(0xFF101827));
    g.fillRoundedRectangle(row, 7.0f);
    if (rowIsSelected)
    {
        g.setColour(kAccentCyan);
        g.drawRoundedRectangle(row.reduced(0.5f), 7.0f, 1.5f);
    }

    auto checkbox = row.withSizeKeepingCentre(18.0f, 18.0f).withX(row.getX() + 10.0f);
    g.setColour(choice.included ? kAccentCyan : kPanelBorder);
    g.drawRoundedRectangle(checkbox, 3.0f, 1.5f);
    if (choice.included)
    {
        juce::Path check;
        check.startNewSubPath(checkbox.getX() + 4.0f, checkbox.getCentreY());
        check.lineTo(checkbox.getX() + 8.0f, checkbox.getBottom() - 4.0f);
        check.lineTo(checkbox.getRight() - 3.0f, checkbox.getY() + 4.0f);
        g.strokePath(check, juce::PathStrokeType(2.0f));
    }

    auto textArea = row.withTrimmedLeft(42.0f).withTrimmedRight(10.0f);
    g.setColour(kTextPrimary);
    g.setFont(juce::FontOptions(13.0f, juce::Font::bold));
    g.drawText((choice.blocksMasterDirectives ? "[BLOCKED] " : (choice.included ? "[INCLUDE] " : "[EXCLUDE] ")) + choice.displayName,
               textArea.removeFromTop(23.0f),
               juce::Justification::centredLeft, true);

    const auto confidencePercent = static_cast<int>(std::round(choice.roleConfidence * 100.0f));
    auto details = choice.roleName + "  |  role score " + juce::String(confidencePercent) + "%"
        + (confidencePercent < 50 ? " (check)" : "");
    const auto live = std::find_if(editor.cachedSnapshot.allTracks.begin(),
                                   editor.cachedSnapshot.allTracks.end(),
        [&choice](const aiautopan::MixTrackSnapshot& track) {
            return track.instanceId == choice.targetInstanceId;
        });
    details += "  |  Live AI gain ";
    details += live != editor.cachedSnapshot.allTracks.end()
        ? juce::String(live->autoGainDb, 1) + " dB, pan " + formatPanText(live->currentPan)
        : "unavailable";
    details += "  |  Proposed gain " + juce::String(choice.gainDb, 1)
        + " dB, pan " + formatPanText(choice.pan)
        + "  |  Strength " + juce::String(choice.proposalStrengthPct) + "%";
    g.setColour(kTextPrimary);
    g.setFont(juce::FontOptions(11.5f));
    g.drawFittedText(details, textArea.toNearestInt(), juce::Justification::centredLeft, 2, 1.0f);
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::listBoxItemClicked(
    int row, const juce::MouseEvent&)
{
    toggleTrack(row);
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::returnKeyPressed(int row)
{
    toggleTrack(row);
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::selectedRowsChanged(int row)
{
    trackProfileButton.setEnabled(row >= 0 && row < static_cast<int>(choices.size()));
    trackStrengthButton.setEnabled(row >= 0 && row < static_cast<int>(choices.size()));
    editSectionButton.setEnabled(row >= 0 && row < static_cast<int>(choices.size())
        && choices[static_cast<size_t>(row)].hasEditableSections);
    if (row < 0 || row >= static_cast<int>(choices.size()))
    {
        rationaleText.setText("Select a track to see the proposal explanation.", false);
        return;
    }
    const auto& choice = choices[static_cast<size_t>(row)];
    rationaleText.setText(choice.displayName + (choice.included ? " [INCLUDE]\n" : " [EXCLUDE]\n")
        + choice.evidenceSummary + "\n" + choice.analysisCoverage + choice.parameterChanges
        + choice.profileComparison + "Why: " + choice.rationale
        + ".\nRole score is a heuristic, not a probability. Live values are snapshots; proposed values are targets, not rendered results.\n\n"
        + editor.audioProcessor.getUIStateSnapshot().analysisFreshness,
        false);
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::openSectionEditor(
    const AIAutoPanAudioProcessor::PendingMixTrackChoice& choice, int section)
{
    if (sectionEditor != nullptr || section < 0 || section >= 3 || !choice.hasEditableSections)
        return;
    static constexpr std::array<const char*, 3> names { "Drop", "Breakdown", "Buildup" };
    const auto& values = choice.sections[static_cast<size_t>(section)];
    sectionEditor = std::make_unique<juce::AlertWindow>(
        choice.displayName + " - " + names[static_cast<size_t>(section)],
        "Edit relative section targets. Track protections and later automation can change the result. "
        "Leave transition blank to keep the track's current setting.",
        juce::MessageBoxIconType::NoIcon);
    sectionEditor->addTextEditor("gain", juce::String(values.gainDb, 2), "Gain trim (dB, -4 to 4)");
    sectionEditor->addTextEditor("depth", juce::String(values.depth * 100.0f, 1), "Depth trim (%, -50 to 50)");
    sectionEditor->addTextEditor("width", juce::String(values.width * 100.0f, 1), "Width trim (%, -50 to 50)");
    sectionEditor->addTextEditor("comp", juce::String(values.compThresholdDb, 2), "Compressor threshold trim (dB, -6 to 6)");
    sectionEditor->addTextEditor("tail", juce::String(values.tailScale * 100.0f, 1), "Tail scale (%, 50 to 140)");
    juce::String eq;
    for (const auto value : values.eqDb)
        eq << (eq.isEmpty() ? "" : ", ") << juce::String(value, 2);
    sectionEditor->addTextEditor("eq", eq, "Six EQ trims in dB, low to high (-6 to 6; comma-separated)");
    sectionEditor->addTextEditor("time", choice.sectionTransitionMs >= 0.0f
        ? juce::String(choice.sectionTransitionMs, 0) : juce::String(),
        "Transition time constant in ms (50 to 3000; all sections)");
    sectionEditor->addButton("Save", 1);
    sectionEditor->addButton("Cancel", 0);
    juce::Component::SafePointer<MixReviewOverlay> safeThis(this);
    sectionEditor->enterModalState(true, juce::ModalCallbackFunction::create(
        [safeThis, choice, section](int result) {
            if (safeThis == nullptr || safeThis->sectionEditor == nullptr)
                return;
            juce::StringArray fields;
            for (const auto* key : { "gain", "depth", "width", "comp", "tail", "eq", "time" })
                fields.add(safeThis->sectionEditor->getTextEditorContents(key));
            juce::MessageManager::callAsync([safeThis, choice, section, result, fields]() {
                if (safeThis == nullptr)
                    return;
                safeThis->sectionEditor.reset();
                if (result != 1 || !safeThis->isVisible())
                    return;
                AIAutoPanAudioProcessor::PendingSectionSettings settings;
                float depth = 0.0f, width = 0.0f, tail = 0.0f, transition = -1.0f;
                auto eqFields = juce::StringArray::fromTokens(fields[5], ",", "");
                bool valid = parseFiniteNumber(fields[0], settings.gainDb)
                    && parseFiniteNumber(fields[1], depth)
                    && parseFiniteNumber(fields[2], width)
                    && parseFiniteNumber(fields[3], settings.compThresholdDb)
                    && parseFiniteNumber(fields[4], tail)
                    && (fields[6].trim().isEmpty() || parseFiniteNumber(fields[6], transition))
                    && eqFields.size() == 6;
                for (int band = 0; valid && band < 6; ++band)
                    valid = parseFiniteNumber(eqFields[band], settings.eqDb[static_cast<size_t>(band)]);
                settings.depth = depth * 0.01f;
                settings.width = width * 0.01f;
                settings.tailScale = tail * 0.01f;
                if (!valid || !safeThis->editor.audioProcessor.setPendingSectionSettings(
                        choice.reviewRevision, choice.targetInstanceId, section, settings, transition))
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::MessageBoxIconType::WarningIcon, "Section Edit Not Saved",
                        "Check the field ranges and peak headroom, or refresh the review if the proposal changed.");
                safeThis->refresh();
            });
        }), false);
}

void AIAutoPanAudioProcessorEditor::MixReviewOverlay::toggleTrack(int row)
{
    if (row < 0 || row >= static_cast<int>(choices.size()))
        return;

    auto& choice = choices[static_cast<size_t>(row)];
    const bool included = !choice.included;
    if (!editor.audioProcessor.setPendingWholeSongTrackIncluded(
            choice.reviewRevision, choice.targetInstanceId, included))
    {
        refresh();
        return;
    }

    choice.included = included;
    refresh();
}

// ============================================================================
// v47.2 Master Bus Live AI Mix Summary Page (States, Redactions, Applied FX)
// ============================================================================
AIAutoPanAudioProcessorEditor::MasterSummaryPage::MasterSummaryPage(AIAutoPanAudioProcessorEditor& owner)
    : editor(owner)
{
    setOpaque(true);

    auto styleBtn = [](juce::TextButton& b, juce::Colour bg, juce::Colour fg) {
        b.setColour(juce::TextButton::buttonColourId, bg);
        b.setColour(juce::TextButton::textColourOffId, fg);
    };
    styleBtn(filterAllBtn, juce::Colour(0xFF1E293B), kTextPrimary);
    styleBtn(filterActiveBtn, juce::Colour(0xFF1E293B), kTextMuted);
    styleBtn(filterIssuesBtn, juce::Colour(0xFF1E293B), kTextMuted);
    styleBtn(prevPageBtn, juce::Colour(0xFF1E293B), kTextPrimary);
    styleBtn(nextPageBtn, juce::Colour(0xFF1E293B), kTextPrimary);
    styleBtn(backToMixBtn, juce::Colour(0xFF0E7490), kTextPrimary);

    filterAllBtn.onClick = [this]() {
        filterMode = 0;
        pageOffset = 0;
        refresh();
    };
    filterActiveBtn.onClick = [this]() {
        filterMode = 1;
        pageOffset = 0;
        refresh();
    };
    filterIssuesBtn.onClick = [this]() {
        filterMode = 2;
        pageOffset = 0;
        refresh();
    };
    prevPageBtn.onClick = [this]() {
        pageOffset = std::max(0, pageOffset - kCardsPerPage);
        refresh();
    };
    nextPageBtn.onClick = [this]() {
        if (pageOffset + kCardsPerPage < static_cast<int>(filteredTracks.size()))
            pageOffset += kCardsPerPage;
        refresh();
    };
    reSolveMixBtn.onClick = [this]() {
        editor.audioProcessor.reSolveCachedWholeSongAutoMix();
        editor.showPendingWholeSongReviewDialog();
        refresh();
    };
    styleBtn(fixAllIssuesBtn, juce::Colour(0xFF065F46), kTextPrimary);
    fixAllIssuesBtn.onClick = [this]() {
        editor.audioProcessor.applyMixDoctorAutoFix();
        editor.audioProcessor.reSolveCachedWholeSongAutoMix();
        refresh();
    };
    backToMixBtn.onClick = [this]() {
        editor.setMasterSummaryPageVisible(false);
    };

    addAndMakeVisible(filterAllBtn);
    addAndMakeVisible(filterActiveBtn);
    addAndMakeVisible(filterIssuesBtn);
    addAndMakeVisible(prevPageBtn);
    addAndMakeVisible(nextPageBtn);
    addAndMakeVisible(reSolveMixBtn);
    addAndMakeVisible(fixAllIssuesBtn);
    addAndMakeVisible(backToMixBtn);

    autoMasterAmtSlider.setSliderStyle(juce::Slider::LinearHorizontal);
    autoMasterAmtSlider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 38, 16);
    autoMasterAmtSlider.setTextValueSuffix("%");
    addAndMakeVisible(autoMasterAmtSlider);
    autoMasterAmtAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        editor.audioProcessor.getAPVTS(), "autoMasterAmount", autoMasterAmtSlider);

    masterCharacterBox.addItemList({ "Master: Balanced", "Master: Transparent", "Master: Punch" }, 1);
    masterCharacterBox.setTooltip("Choose the AutoMaster character, then review the regenerated proposal. Transparent reduces tonal/dynamic moves; Punch favors transient retention. Analyze the full mix first if this control is unavailable.");
    addAndMakeVisible(masterCharacterBox);
    masterCharacterAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        editor.audioProcessor.getAPVTS(), "autoMasterCharacter", masterCharacterBox);
    masterCharacterBox.onChange = [this]() {
        if (editor.audioProcessor.reSolveCachedWholeSongAutoMix())
            editor.showPendingWholeSongReviewDialog();
    };

    addAndMakeVisible(autoMasterMatchBtn);
    autoMasterMatchAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        editor.audioProcessor.getAPVTS(), "autoMasterMatchBypass", autoMasterMatchBtn);

    styleBtn(autoMasterResetBtn, juce::Colour(0xFF7F1D1D), kTextPrimary);
    autoMasterResetBtn.onClick = [this]() {
        editor.audioProcessor.resetAutoMasterProfile();
        refresh();
    };
    addAndMakeVisible(autoMasterResetBtn);

    styleBtn(blindAutoMasterABBtn, juce::Colour(0xFF0E7490), kTextPrimary);
    blindAutoMasterABBtn.setTooltip("Blindly compare the active AutoMaster candidate with its loudness-matched bypass. Candidate identity is randomized and votes are saved by genre and mix intent.");
    blindAutoMasterABBtn.onClick = [this]() {
        if (editor.audioProcessor.isBlindAutoMasterAB())
        {
            editor.audioProcessor.endBlindAutoMasterAB();
            ratedMasterABSide = -1;
        }
        else if (!editor.audioProcessor.beginBlindAutoMasterAB())
        {
            juce::AlertWindow::showMessageBoxAsync(
                juce::MessageBoxIconType::WarningIcon,
                "AutoMaster A/B Unavailable",
                "Analyze the full mix and apply the current AutoMaster character first. The profile must be safe and the AutoMaster amount must be above 0%.");
        }
        refresh();
    };
    addAndMakeVisible(blindAutoMasterABBtn);

    styleBtn(auditionAutoMasterABBtn, juce::Colour(0xFF1E293B), kTextPrimary);
    auditionAutoMasterABBtn.onClick = [this]() {
        if (editor.audioProcessor.toggleBlindAutoMasterAB())
            ratedMasterABSide = -1;
        refresh();
    };
    addChildComponent(auditionAutoMasterABBtn);

    styleBtn(preferAutoMasterABBtn, juce::Colour(0xFF065F46), kTextPrimary);
    preferAutoMasterABBtn.onClick = [this]() {
        const bool showingA = editor.audioProcessor.isBlindAutoMasterShowingA();
        if (editor.audioProcessor.recordBlindAutoMasterPreference())
            ratedMasterABSide = showingA ? 0 : 1;
        refresh();
    };
    addChildComponent(preferAutoMasterABBtn);
}

void AIAutoPanAudioProcessorEditor::MasterSummaryPage::mouseDown(const juce::MouseEvent& e)
{
    const auto pt = e.position;
    for (const auto& hit : rowActionHits)
    {
        if (hit.soloR.contains(pt))
        {
            aiautopan::RemoteTrackCommand cmd {};
            cmd.targetInstanceId = hit.id;
            cmd.solo = hit.solo ? 0 : 1;
            editor.audioProcessor.sendRemoteTrackCommand(cmd);
            return;
        }
        if (hit.muteR.contains(pt))
        {
            aiautopan::RemoteTrackCommand cmd {};
            cmd.targetInstanceId = hit.id;
            cmd.mute = hit.mute ? 0 : 1;
            editor.audioProcessor.sendRemoteTrackCommand(cmd);
            return;
        }
        if (hit.prioR.contains(pt))
        {
            aiautopan::RemoteTrackCommand cmd {};
            cmd.targetInstanceId = hit.id;
            cmd.userPriority = (hit.userPriority + 1) % 4;
            editor.audioProcessor.sendRemoteTrackCommand(cmd);
            return;
        }
    }
}

void AIAutoPanAudioProcessorEditor::MasterSummaryPage::mouseWheelMove(const juce::MouseEvent&, const juce::MouseWheelDetails& wheel)
{
    if (wheel.deltaY < -0.05f && pageOffset + kCardsPerPage < static_cast<int>(filteredTracks.size()))
    {
        pageOffset += kCardsPerPage;
        refresh();
    }
    else if (wheel.deltaY > 0.05f && pageOffset > 0)
    {
        pageOffset = std::max(0, pageOffset - kCardsPerPage);
        refresh();
    }
}

void AIAutoPanAudioProcessorEditor::MasterSummaryPage::refresh()
{
    // The displayed rows may change before the next paint; don't use their old hit targets.
    rowActionHits.clear();
    auto& audioProcessorRef = editor.audioProcessor;
    const bool blindAbActive = audioProcessorRef.isBlindAutoMasterAB();
    const bool showingA = blindAbActive && audioProcessorRef.isBlindAutoMasterShowingA();
    blindAutoMasterABBtn.setButtonText(blindAbActive ? "End Blind" : "Blind A/B");
    auditionAutoMasterABBtn.setButtonText(showingA ? "Switch to B" : "Switch to A");
    preferAutoMasterABBtn.setButtonText(ratedMasterABSide == 0 ? "Saved A"
        : (ratedMasterABSide == 1 ? "Saved B" : (showingA ? "Prefer A" : "Prefer B")));
    auditionAutoMasterABBtn.setVisible(blindAbActive);
    preferAutoMasterABBtn.setVisible(blindAbActive);
    blindAutoMasterABBtn.setEnabled(blindAbActive
        || (editor.cachedSnapshot.autoMasterProfile.valid
            && editor.cachedSnapshot.autoMasterAmountPct > 0.5f));
    masterCharacterBox.setVisible(!blindAbActive);
    autoMasterAmtSlider.setEnabled(!blindAbActive);
    autoMasterMatchBtn.setEnabled(!blindAbActive);
    autoMasterMatchBtn.setVisible(!blindAbActive);
    autoMasterResetBtn.setEnabled(!blindAbActive);
    masterCharacterBox.setEnabled(editor.cachedSnapshot.autoMixHasCachedSong && !blindAbActive);
    filteredTracks.clear();
    const auto& src = editor.cachedSnapshot.allTracks;
    filteredTracks.reserve(src.size());

    auto hasTrackIssue = [](const aiautopan::MixTrackSnapshot& t) noexcept {
        return (t.stereoCorrelation < 0.08f) || (std::min(t.band3Corr[0], t.band3Corr[1]) < 0.08f)
            || (t.phaseGuardActive) || (t.resonanceSeverity > 0.40f) || (t.rmsDb > -4.5f)
            || (t.inputTrimDb < -1.5f);
    };

    // Place Master Bus / self instance first, then deterministic peer sort so pages never jump on slot reuse
    for (const auto& t : src)
    {
        if (filterMode == 1 && !t.isActive && t.instanceId != editor.cachedSnapshot.selfId)
            continue;
        if (filterMode == 2 && !hasTrackIssue(t))
            continue;
        if (t.role == aiautopan::InstrumentRole::MasterBus || t.instanceId == editor.cachedSnapshot.selfId)
            filteredTracks.push_back(t);
    }
    const size_t headCount = filteredTracks.size();
    for (const auto& t : src)
    {
        if (filterMode == 1 && !t.isActive)
            continue;
        if (filterMode == 2 && !hasTrackIssue(t))
            continue;
        if (t.role != aiautopan::InstrumentRole::MasterBus && t.instanceId != editor.cachedSnapshot.selfId)
            filteredTracks.push_back(t);
    }
    if (filteredTracks.size() > headCount)
    {
        auto priKey = [](int p) noexcept {
            return (p == 1) ? 0 : (p == 3 ? 2 : 1); // Hero -> Auto/Normal -> Support
        };
        std::sort(filteredTracks.begin() + static_cast<std::ptrdiff_t>(headCount), filteredTracks.end(),
                  [&](const aiautopan::MixTrackSnapshot& a, const aiautopan::MixTrackSnapshot& b) {
                      if (a.isActive != b.isActive) return a.isActive > b.isActive;
                      const int pa = priKey(a.userPriority), pb = priKey(b.userPriority);
                      if (pa != pb) return pa < pb;
                      if (a.trackName != b.trackName) return a.trackName < b.trackName;
                      return a.instanceId < b.instanceId;
                  });
    }

    const int total = static_cast<int>(filteredTracks.size());
    if (pageOffset >= total)
        pageOffset = std::max(0, ((std::max(1, total) - 1) / kCardsPerPage) * kCardsPerPage);

    const bool canPrev = (pageOffset > 0);
    const bool canNext = (pageOffset + kCardsPerPage < total);
    if (prevPageBtn.isEnabled() != canPrev)
        prevPageBtn.setEnabled(canPrev);
    if (nextPageBtn.isEnabled() != canNext)
        nextPageBtn.setEnabled(canNext);

    const int filterState = filterMode;
    if (lastFilterButtonState != filterState)
    {
        lastFilterButtonState = filterState;
        filterAllBtn.setColour(juce::TextButton::buttonColourId, filterMode == 0 ? juce::Colour(0xFF0E7490) : juce::Colour(0xFF1E293B));
        filterActiveBtn.setColour(juce::TextButton::buttonColourId, filterMode == 1 ? juce::Colour(0xFF0E7490) : juce::Colour(0xFF1E293B));
        filterIssuesBtn.setColour(juce::TextButton::buttonColourId, filterMode == 2 ? kAccentRose.darker(0.35f) : juce::Colour(0xFF1E293B));
    }
    repaint();
}

void AIAutoPanAudioProcessorEditor::MasterSummaryPage::paint(juce::Graphics& g)
{
    rowActionHits.clear();
    g.fillAll(kBgDark);

    auto area = getLocalBounds().toFloat();
    g.setColour(kPanelBg);
    g.fillRoundedRectangle(area, 10.0f);
    g.setColour(kPanelBorder);
    g.drawRoundedRectangle(area.reduced(0.5f), 10.0f, 1.2f);

    const auto& snap = editor.cachedSnapshot;
    const auto& apvts = editor.audioProcessor.getAPVTS();
    const int genreIdx = static_cast<int>(apvts.getRawParameterValue("genre")->load());
    const auto& genreCfg = aiautopan::getGenreSettings(static_cast<aiautopan::GenreProfile>(genreIdx));
    const int lufsIdx = static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load());
    const int limIdx = static_cast<int>(apvts.getRawParameterValue("limiterChar")->load());
    const bool cleanStyle = (static_cast<int>(apvts.getRawParameterValue("mixStyle")->load()) == 0);
    static constexpr const char* kLufsTargets[6] = {
        "Club PA (-7 LUFS)", "SoundCloud (-11 LUFS)", "Streaming (-14 LUFS)", "Web Video (-16 LUFS)",
        "Broadcast (-23 LUFS)", "Vinyl Master (-9 LUFS)"
    };
    static_assert(std::size(kLufsTargets) == static_cast<size_t>(aiautopan::LoudnessTarget::Count));
    static constexpr const char* kLimNames[3] = { "Punch ISP", "Transparent Lookahead", "Club Soft-Clip ADAA" };
    static constexpr const char* kRoomNames[4] = { "Tight Booth", "Warm Plate", "Concert Hall", "Shimmer Wide" };

    int activeCount = 0;
    int bypassedCount = 0;
    for (const auto& t : snap.allTracks)
    {
        if (t.isActive) ++activeCount;
        if (t.aiBypassed) ++bypassedCount;
    }

    auto inner = area.reduced(14.0f, 10.0f);

    // Top Summary Header Strip
    auto topBar = inner.removeFromTop(86.0f);
    g.setColour(juce::Colour(0xFF0A111F));
    g.fillRoundedRectangle(topBar, 8.0f);
    g.setColour(kAccentCyan.withAlpha(0.35f));
    g.drawRoundedRectangle(topBar.reduced(0.5f), 8.0f, 1.0f);

    auto topTxt = topBar.reduced(12.0f, 7.0f);
    auto titleRow = topTxt.removeFromTop(26.0f);
    titleRow.removeFromRight(420.0f);
    g.setColour(kAccentCyan);
    g.setFont(juce::FontOptions(15.5f, juce::Font::bold));
    g.drawText(juce::String::fromUTF8("MASTER BUS  \xE2\x80\xA2  LIVE AI MIX & MASTER ARCHITECTURE SUMMARY"),
               titleRow, juce::Justification::centredLeft);

    topTxt.removeFromTop(3.0f);
    g.setColour(kTextPrimary);
    g.setFont(juce::FontOptions(11.5f));
    const juce::String kBullet = juce::String::fromUTF8("  \xE2\x80\xA2  ");
    const juce::String globalLine1 =
        "Channels: " + juce::String(static_cast<int>(snap.allTracks.size()))
        + " (" + juce::String(activeCount) + " Active"
        + (bypassedCount > 0 ? (", " + juce::String(bypassedCount) + " Bypassed") : "") + ")"
        + "   |   Mode: " + (snap.mixFrozen ? juce::String("FROZEN LOCK")
                            : (snap.autoMixDynamicMode ? juce::String("DYNAMIC AUTOMIX") : juce::String("LIVE AI")))
        + (editor.blindAutoMixAb ? juce::String(" [BLIND A/B]")
           : (snap.autoMixAbShowingPre ? juce::String(" [PRE-AB]") : juce::String()))
        + "   |   " + juce::String(genreCfg.name)
        + "   |   " + juce::String(kLufsTargets[std::clamp(
            lufsIdx, 0, static_cast<int>(aiautopan::LoudnessTarget::Count) - 1)])
        + "   |   Headroom: " + (snap.mixHeadroomEnabled ? juce::String("-6 dB Safe") : juce::String("Release -1 dBTP"));
    g.drawText(globalLine1, topTxt.removeFromTop(17.0f), juce::Justification::centredLeft, true);

    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(11.0f));
    const auto selectedLoudnessTarget = static_cast<aiautopan::LoudnessTarget>(std::clamp(
        lufsIdx, 0, static_cast<int>(aiautopan::LoudnessTarget::Count) - 1));
    const float tgtLufsVal = aiautopan::getLoudnessTargetLufs(selectedLoudnessTarget);
    const juce::String lufsBadge = (snap.integratedLufs > -55.0f)
        ? (std::abs(snap.integratedLufs - tgtLufsVal) <= 1.2f ? " [ON TARGET]"
            : (snap.integratedLufs < tgtLufsVal - 1.2f ? " [QUIET]" : " [LOUD]"))
        : "";
    const juce::String qcBadge =
        ((snap.loudnessRangeLu > 0.1f && snap.loudnessRangeLu < 3.5f) ? juce::String(" [OVER-SQUASHED LRA]") : juce::String())
        + ((snap.maxShortTermLufs > tgtLufsVal + 2.5f) ? juce::String(" [DROP TOO HOT]") : juce::String());
    const juce::String globalLine2 =
        "Master Output: " + juce::String(snap.integratedLufs, 1) + " LUFS-I" + lufsBadge + qcBadge + kBullet
        + "LRA " + juce::String(snap.loudnessRangeLu, 1) + " LU" + kBullet
        + "Peak " + juce::String(snap.maxTruePeakDbTp, 2) + " dBTP"
        + "   |   Style: " + juce::String(cleanStyle ? "Clean Transparent" : "Analog Console")
        + " + " + juce::String(snap.linearPhaseMasterActive ? "Linear-Phase 65-Tap FIR" : "Zero-Delay IIR")
        + " + " + juce::String(kLimNames[std::clamp(limIdx, 0, 2)])
        + " (" + juce::String(snap.masterLatencySamples) + " smp PDC)"
        + "   |   Room: " + juce::String(kRoomNames[std::clamp(snap.studioRoomIdx, 0, 3)])
        + "   |   Health: " + juce::String(snap.scorecard.grade) + " (" + juce::String(snap.mixHealthScore) + "%)";
    g.drawText(globalLine2, topTxt.removeFromTop(16.0f), juce::Justification::centredLeft, true);

    if (snap.autoMasterProfile.valid)
    {
        const auto& am = snap.autoMasterProfile;
        const bool blindAutoMasterAB = editor.audioProcessor.isBlindAutoMasterAB();
        g.setColour(blindAutoMasterAB ? kTextMuted : (snap.autoMasterEnabled ? kAccentGreen : kTextMuted));
        g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
        static constexpr const char* kTonalVerdicts[5] = { "BALANCED", "SUB-HEAVY", "BOX/MUD", "DARK", "BRIGHT" };
        static constexpr const char* kMasterCharacters[3] = { "BALANCED", "TRANSPARENT", "PUNCH" };
        const int masterCharacterIdx = std::clamp(am.character, 0, 2);
        const juce::String amLine = blindAutoMasterAB
            ? "BLIND AUTOMASTER A/B - randomized candidate vs loudness-matched bypass. Use the A/B controls to audition and rate."
            :
            juce::String(snap.autoMasterEnabled ? ("AI AUTO MIX & MASTER (" + juce::String(static_cast<int>(std::round(snap.autoMasterAmountPct))) + "%): ") : "AI AUTO MIX & MASTER (BYPASSED): ")
            + "[" + juce::String(kMasterCharacters[masterCharacterIdx]) + " / "
            + juce::String(kTonalVerdicts[std::clamp(am.tonalVerdictCode, 0, 4)]) + "]  "
            + "EQ [Sub " + juce::String(am.subTiltDb, 1) + " | Mud@" + juce::String(static_cast<int>(std::round(am.mudFreqHz))) + " " + juce::String(am.mudCutDb, 1)
            + " | Pres@" + juce::String(static_cast<int>(std::round(am.presenceFreqHz))) + " " + juce::String(am.presenceDb, 1)
            + " | Air " + juce::String(am.airShelfDb, 1) + " dB]"
            + "   MB [L " + juce::String(am.mbLowRatio, 1) + ":1 (" + juce::String(snap.masterMbGrDb[0], 1) + ")"
            + " | M " + juce::String(am.mbMidRatio, 1) + ":1 (" + juce::String(snap.masterMbGrDb[1], 1) + ")"
            + " | H " + juce::String(am.mbHighRatio, 1) + ":1 (" + juce::String(snap.masterMbGrDb[2], 1) + ")]"
            + "   LIM [+" + juce::String(am.limiterDriveDb, 1) + "dB @ " + juce::String(am.limiterCeilingDb, 1)
            + " dBTP, GR " + juce::String(snap.masterLimiterGrDb, 1) + "dB, HPF " + juce::String(static_cast<int>(std::round(am.subRumbleHpfHz))) + "Hz]"
            + (am.inputTrimDb < -0.05f ? ("  Trim " + juce::String(am.inputTrimDb, 1) + "dB") : juce::String())
            + (std::abs(am.lrBalanceDb) > 0.05f ? ("  Bal " + juce::String(am.lrBalanceDb, 1) + "dB") : juce::String())
            + (am.hotInputClipRisk ? juce::String("  [HOT INPUT]") : juce::String())
            + (am.subPhaseRisk ? juce::String("  [SUB PHASE]") : juce::String());
        auto amRect = topTxt.removeFromTop(18.0f);
        amRect.removeFromRight(290.0f);
        // Real-time LUFS & GR timeline graph beside the Mini Master EQ curve (when width permits)
        if (amRect.getWidth() >= 260.0f)
        {
            float secOffsetDb = 0.0f;
            const auto tl = editor.audioProcessor.getSectionTimeline();
            if (tl.enabled && snap.sectionTimelineScene > 0)
            {
                const int activeScene = snap.sectionTimelineScene - 1;
                for (uint32_t si = 0; si < tl.count && si < aiautopan::kMaxTimelineSections; ++si)
                {
                    if (tl.sections[si].scene == activeScene)
                    {
                        secOffsetDb = tl.sections[si].lufsOffsetDb;
                        break;
                    }
                }
            }
            auto lufsTimelineR = amRect.removeFromRight(92.0f).reduced(2.0f, 1.0f);
            aiautopan::ui::drawLoudnessTimelineGraph(
                g, lufsTimelineR, snap.lufsHistory, snap.grHistory, tgtLufsVal,
                kAccentCyan, kAccentRose, kWarnAmber, kPanelBorder, secOffsetDb);
        }
        // v78.0: Compact 4-node Mini Master EQ Curve on right edge of amRect
        auto eqCurveR = amRect.removeFromRight(68.0f).reduced(4.0f, 2.0f);
        g.setColour(juce::Colour(0xFF0F172A));
        g.fillRoundedRectangle(eqCurveR, 3.0f);
        g.setColour(kPanelBorder);
        g.drawRoundedRectangle(eqCurveR, 3.0f, 0.8f);
        const float midY = eqCurveR.getCentreY();
        g.setColour(kTextMuted.withAlpha(0.35f));
        g.drawHorizontalLine(static_cast<int>(std::round(midY)), eqCurveR.getX() + 2.0f, eqCurveR.getRight() - 2.0f);
        juce::Path eqPath;
        const float ptsY[4] = {
            midY - std::clamp(am.subTiltDb, -3.5f, 3.5f) * (eqCurveR.getHeight() * 0.11f),
            midY - std::clamp(am.mudCutDb, -3.5f, 3.5f) * (eqCurveR.getHeight() * 0.11f),
            midY - std::clamp(am.presenceDb, -3.5f, 3.5f) * (eqCurveR.getHeight() * 0.11f),
            midY - std::clamp(am.airShelfDb, -3.5f, 3.5f) * (eqCurveR.getHeight() * 0.11f)
        };
        for (int i = 0; i < 4; ++i)
        {
            const float px = eqCurveR.getX() + 5.0f + static_cast<float>(i) * ((eqCurveR.getWidth() - 10.0f) / 3.0f);
            if (i == 0) eqPath.startNewSubPath(px, ptsY[i]);
            else        eqPath.lineTo(px, ptsY[i]);
        }
        g.setColour(snap.autoMasterEnabled ? kAccentCyan : kTextMuted);
        g.strokePath(eqPath, juce::PathStrokeType(1.4f));
        amRect.removeFromRight(4.0f);
        g.setColour(snap.autoMasterEnabled ? kAccentGreen : kTextMuted);
        g.drawText(amLine, amRect, juce::Justification::centredLeft, true);
    }

    inner.removeFromTop(8.0f);

    // 3-Column Header Labels
    auto colHdr = inner.removeFromTop(18.0f);
    const float wState = colHdr.getWidth() * 0.25f;
    const float wRedact = colHdr.getWidth() * 0.37f;
    auto h1 = colHdr.removeFromLeft(wState);
    auto h2 = colHdr.removeFromLeft(wRedact);
    auto h3 = colHdr;
    g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
    g.setColour(kTextPrimary);
    g.drawText("PLUGIN STATE & METERING", h1.reduced(8.0f, 0.0f), juce::Justification::centredLeft);
    g.setColour(kWarnAmber);
    g.drawText("HOW IT REDACTS SOUND (CUTS, CARVES & GR)", h2.reduced(8.0f, 0.0f), juce::Justification::centredLeft);
    g.setColour(kAccentGreen);
    g.drawText("WHAT IT APPLIES (STAGE, EQ, CHARACTER & FX)", h3.reduced(8.0f, 0.0f), juce::Justification::centredLeft);

    inner.removeFromTop(4.0f);

    const int total = static_cast<int>(filteredTracks.size());
    if (total == 0)
    {
        g.setColour(kTextMuted);
        g.setFont(juce::FontOptions(14.0f));
        g.drawText("No linked Smartass VST instances match the current filter. Play audio or switch to 'All Channels'.",
                   inner, juce::Justification::centred);
        return;
    }

    const int endIdx = std::min(total, pageOffset + kCardsPerPage);
    const float rowGap = 6.0f;
    const float cardH = std::min(102.0f, (inner.getHeight() - 18.0f - rowGap * (kCardsPerPage - 1)) / static_cast<float>(kCardsPerPage));

    auto appendPart = [](juce::String& s, const juce::String& part) {
        if (part.isEmpty()) return;
        if (s.isNotEmpty()) s << "  •  ";
        s << part;
    };
    auto fmtSignedDb = [](float db) -> juce::String {
        return (db >= 0.0f ? "+" : "") + juce::String(db, 1) + "dB";
    };

    for (int idx = pageOffset; idx < endIdx; ++idx)
    {
        const auto& t = filteredTracks[static_cast<size_t>(idx)];
        auto card = inner.removeFromTop(cardH);
        inner.removeFromTop(rowGap);

        const bool isSelf = (t.instanceId == snap.selfId);
        const bool isMaster = (t.role == aiautopan::InstrumentRole::MasterBus);
        const auto& rp = aiautopan::getRoleProfile(t.role);
        const juce::Colour roleCol(rp.argbColor);

        g.setColour(juce::Colour(isSelf ? 0xFF131D30 : 0xFF0C1423));
        g.fillRoundedRectangle(card, 7.0f);
        g.setColour(isSelf ? kAccentCyan.withAlpha(0.55f) : kPanelBorder);
        g.drawRoundedRectangle(card.reduced(0.5f), 7.0f, 1.0f);

        // Role Color Accent Bar
        g.setColour(roleCol);
        g.fillRoundedRectangle(card.getX() + 1.0f, card.getY() + 6.0f, 4.0f, card.getHeight() - 12.0f, 2.0f);

        auto rowInner = card.reduced(10.0f, 6.0f);
        rowInner.removeFromLeft(4.0f);
        auto cState = rowInner.removeFromLeft(wState - 14.0f);
        auto cRedact = rowInner.removeFromLeft(wRedact);
        auto cApply = rowInner;

        // Vertical column dividers
        g.setColour(kPanelBorder.withAlpha(0.45f));
        g.drawLine(cRedact.getX(), card.getY() + 6.0f, cRedact.getX(), card.getBottom() - 6.0f, 1.0f);
        g.drawLine(cApply.getX(), card.getY() + 6.0f, cApply.getX(), card.getBottom() - 6.0f, 1.0f);

        // --- Column 1: STATE ---
        {
            auto sBox = cState.reduced(6.0f, 2.0f);
            auto topRow = sBox.removeFromTop(18.0f);
            if (!isMaster)
            {
                auto muteR = topRow.removeFromRight(22.0f).reduced(1.0f, 1.0f);
                auto soloR = topRow.removeFromRight(22.0f).reduced(1.0f, 1.0f);
                auto prioR = topRow.removeFromRight(40.0f).reduced(1.0f, 1.0f);
                rowActionHits.push_back({ soloR, muteR, prioR, t.instanceId, t.soloActive, t.muteActive, t.userPriority });

                const char* prioLbl = (t.userPriority == 1) ? "HERO" : (t.userPriority == 2 ? "NORM" : (t.userPriority == 3 ? "SUPP" : "AUTO"));
                const juce::Colour prioCol = (t.userPriority == 1) ? kAccentCyan : (t.userPriority == 3 ? kTextMuted : juce::Colour(0xFF1E293B));
                g.setColour(prioCol);
                g.fillRoundedRectangle(prioR, 3.0f);
                g.setColour((t.userPriority == 1) ? juce::Colours::black : kTextPrimary);
                g.setFont(juce::FontOptions(9.0f, juce::Font::bold));
                g.drawText(prioLbl, prioR, juce::Justification::centred);

                g.setColour(t.soloActive ? kWarnAmber : juce::Colour(0xFF1E293B));
                g.fillRoundedRectangle(soloR, 3.0f);
                g.setColour(t.soloActive ? juce::Colours::black : kTextMuted);
                g.setFont(juce::FontOptions(10.0f, juce::Font::bold));
                g.drawText("S", soloR, juce::Justification::centred);

                g.setColour(t.muteActive ? kAccentRose : juce::Colour(0xFF1E293B));
                g.fillRoundedRectangle(muteR, 3.0f);
                g.setColour(t.muteActive ? juce::Colours::white : kTextMuted);
                g.drawText("M", muteR, juce::Justification::centred);
            }
            const juce::String smTag = (t.levelPanOnly && !isMaster) ? " [L+P]" : "";
            g.setColour(kTextPrimary);
            g.setFont(juce::FontOptions(12.5f, juce::Font::bold));
            g.drawText(juce::String(t.trackName).substring(0, 15) + (isSelf ? " (YOU)" : "") + smTag,
                       topRow, juce::Justification::centredLeft, true);

            const juce::String modeTxt = t.aiBypassed ? "RAW BYPASS"
                                       : ((t.levelPanOnly && !isMaster) ? "LEVEL & PAN"
                                       : (snap.mixFrozen && !isMaster ? "FROZEN LOCK"
                                       : (t.operatingMode == 2 ? "MANUAL" : (t.operatingMode == 1 ? "AI LOCK" : "AI AUTO"))));
            g.setColour(t.aiBypassed ? kAccentRose : (t.isActive ? kAccentCyan : kTextMuted));
            g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
            g.drawText(juce::String(rp.shortName) + "  •  " + modeTxt + "  •  " + (t.isActive ? "ACTIVE" : "IDLE")
                       + "  •  Mix " + juce::String(static_cast<int>(std::round(t.mixPct))) + "%",
                       sBox.removeFromTop(17.0f), juce::Justification::centredLeft, true);

            const juce::String pitchTxt = (t.midiNote >= 0)
                ? ("  |  " + juce::String(aiautopan::midiNoteToName(t.midiNote)) + " (" + juce::String(static_cast<int>(std::round(t.fundamentalHz))) + "Hz)")
                : "";
            const juce::String corrTxt = "  |  3B:"
                + juce::String(t.band3Corr[0], 1) + "/"
                + juce::String(t.band3Corr[1], 1) + "/"
                + juce::String(t.band3Corr[2], 1);
            g.setColour(kTextMuted);
            g.setFont(juce::FontOptions(10.5f));
            g.drawText("LUFS " + juce::String(t.shortTermLufs, 1)
                       + "  |  RMS " + juce::String(t.rmsDb, 1) + "dB"
                       + "  |  PLR " + juce::String(t.dynamicRangePlr, 1) + pitchTxt + corrTxt,
                       sBox, juce::Justification::centredLeft, true);
        }

        // --- Column 2: HOW IT REDACTS SOUND ---
        {
            auto rBox = cRedact.reduced(8.0f, 2.0f);
            if (t.aiBypassed)
            {
                g.setColour(kAccentRose);
                g.setFont(juce::FontOptions(11.5f, juce::Font::bold));
                g.drawFittedText("Bypassed - zero filters, cuts, or dynamics applied to signal.",
                                 rBox.toNearestInt(), juce::Justification::topLeft, 2, 0.85f);
            }
            else if (t.levelPanOnly && !isMaster)
            {
                g.setColour(kTextMuted);
                g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
                g.drawFittedText("Level & Pan Only - filters, EQ, dynamics & FX bypassed.",
                                 rBox.toNearestInt(), juce::Justification::topLeft, 2, 0.85f);
            }
            else
            {
                juce::String cutLine1;
                if (t.hpfHz >= 20.0f)
                    appendPart(cutLine1, "Auto-HPF " + juce::String(static_cast<int>(std::round(t.hpfHz))) + "Hz");
                if (t.buildupHpfHz >= 30.0f)
                    appendPart(cutLine1, "Buildup HPF " + juce::String(static_cast<int>(std::round(t.buildupHpfHz))) + "Hz");
                if (t.surgicalDipDb <= -0.15f && t.surgicalDipHz >= 30.0f)
                    appendPart(cutLine1, "Surgical " + juce::String(t.surgicalDipDb, 1) + "dB @ " + juce::String(static_cast<int>(std::round(t.surgicalDipHz))) + "Hz");
                if (t.unmaskMaxCutDb <= -0.15f && t.unmaskMaxCutHz >= 30.0f)
                    appendPart(cutLine1, "Unmask " + juce::String(t.unmaskMaxCutDb, 1) + "dB @ " + juce::String(static_cast<int>(std::round(t.unmaskMaxCutHz))) + "Hz");
                if (t.noteClashNotchDb <= -0.15f && t.noteClashHz >= 30.0f)
                    appendPart(cutLine1, "Clash " + juce::String(t.noteClashNotchDb, 1) + "dB @ " + juce::String(static_cast<int>(std::round(t.noteClashHz))) + "Hz");
                if (t.mudDipDb <= -0.15f)
                    appendPart(cutLine1, "Mud " + juce::String(t.mudDipDb, 1) + "dB");
                if (isMaster && t.masterMidCutDb <= -0.10f)
                    appendPart(cutLine1, "Mid-Cut " + juce::String(t.masterMidCutDb, 1) + "dB @ 250Hz");
                if (t.deHarshDb <= -0.15f)
                    appendPart(cutLine1, "DeHarsh " + juce::String(t.deHarshDb, 1) + "dB @ " + juce::String(static_cast<int>(std::round(t.resonanceFreqHz))) + "Hz");
                if (t.inputTrimDb <= -0.15f)
                    appendPart(cutLine1, "HotTrim " + juce::String(t.inputTrimDb, 1) + "dB");

                juce::String cutLine2;
                if (t.sidechainGrDb <= -0.15f)
                    appendPart(cutLine2, juce::String(isMaster ? "Master Glue " : (t.subOnlySc ? "Sub-SC " : "24B Spec-SC ")) + juce::String(t.sidechainGrDb, 1) + "dB");
                if ((t.channelFeaturesMask & 4u) != 0)
                    appendPart(cutLine2, "Ext-SC 24B");
                if (t.compGrDb <= -0.15f)
                    appendPart(cutLine2, "Comp GR " + juce::String(t.compGrDb, 1) + "dB");
                if (t.deEssPct >= 3.0f)
                    appendPart(cutLine2, "De-Ess " + juce::String(static_cast<int>(std::round(t.deEssPct))) + "%");
                if (t.cleanerPct >= 2.0f)
                    appendPart(cutLine2, "Floor Gate " + juce::String(static_cast<int>(std::round(t.cleanerPct))) + "%");
                if (t.bassMonoEnabled)
                    appendPart(cutLine2, "BassMono <" + juce::String(static_cast<int>(std::round(t.bassMonoHz))) + "Hz");
                if (t.phaseInverted || t.phaseDelayMs > 0.05f)
                    appendPart(cutLine2, (t.phaseInverted ? juce::String::fromUTF8("180\xC2\xB0 ") : juce::String()) + "+" + juce::String(t.phaseDelayMs, 2) + "ms");
                else if (t.phaseGuardActive)
                    appendPart(cutLine2, "Phase Guard");

                if (cutLine1.isEmpty() && cutLine2.isEmpty())
                    cutLine1 = "Clean pass-through (no spectral or dynamic redactions active)";

                g.setColour(cutLine1.isEmpty() ? kTextMuted : kWarnAmber);
                g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
                g.drawFittedText(cutLine1.isNotEmpty() ? cutLine1 : cutLine2,
                                 rBox.removeFromTop(cutLine1.isNotEmpty() && cutLine2.isNotEmpty() ? 38.0f : 56.0f).toNearestInt(),
                                 juce::Justification::topLeft, 2, 0.85f);

                if (cutLine1.isNotEmpty() && cutLine2.isNotEmpty())
                {
                    g.setColour(kTextMuted);
                    g.setFont(juce::FontOptions(11.0f));
                    g.drawFittedText(cutLine2, rBox.toNearestInt(), juce::Justification::topLeft, 2, 0.85f);
                }
            }
        }

        // --- Column 3: WHAT IT APPLIES ---
        {
            auto aBox = cApply.reduced(8.0f, 2.0f);
            if (t.aiBypassed)
            {
                g.setColour(kTextMuted);
                g.setFont(juce::FontOptions(11.0f));
                g.drawFittedText("Gain/Loudness-matched dry pass-through"
                                 + juce::String(isMaster ? " (constant PDC aligned)." : "."),
                                 aBox.toNearestInt(), juce::Justification::topLeft, 2, 0.85f);
            }
            else if (t.levelPanOnly && !isMaster)
            {
                juce::String lpLine;
                appendPart(lpLine, "Pan " + formatPanText(t.currentPan));
                if (std::abs(t.autoGainDb) >= 0.1f)
                    appendPart(lpLine, "Gain " + fmtSignedDb(t.autoGainDb));
                appendPart(lpLine, "Mix " + juce::String(static_cast<int>(std::round(t.mixPct))) + "%");
                g.setColour(kAccentCyan);
                g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
                g.drawFittedText(lpLine, aBox.toNearestInt(), juce::Justification::topLeft, 2, 0.85f);
            }
            else
            {
                juce::String applyLine1;
                appendPart(applyLine1, isMaster ? juce::String("Center Master") : ("Pan " + formatPanText(t.currentPan)));
                appendPart(applyLine1, "Width " + juce::String(static_cast<int>(std::round(t.currentWidth * 100.0f))) + "%");
                if (!isMaster && t.currentDepth >= 0.02f)
                    appendPart(applyLine1, "Depth " + juce::String(static_cast<int>(std::round(t.currentDepth * 100.0f))) + "%");
                if (std::abs(t.autoGainDb) >= 0.1f)
                    appendPart(applyLine1, "Gain " + fmtSignedDb(t.autoGainDb));
                if (isMaster && std::abs(t.masterMakeupDb) >= 0.15f)
                    appendPart(applyLine1, "LUFS-Trim " + fmtSignedDb(t.masterMakeupDb));
                if (std::abs(t.vocalRiderDb) >= 0.15f)
                    appendPart(applyLine1, "VoxRide " + fmtSignedDb(t.vocalRiderDb));
                appendPart(applyLine1, aiautopan::getStudioFlavorName(static_cast<aiautopan::StudioConsoleFlavor>(t.consoleFlavor)));

                juce::String applyLine2;
                static constexpr const char* kEqFreqTags[6] = { "65", "160", "400", "1.2k", "3.5k", "9.5k" };
                juce::String eqStr;
                for (size_t k = 0; k < 6; ++k)
                {
                    if (std::abs(t.eq6Db[k]) >= 0.15f)
                    {
                        if (eqStr.isNotEmpty()) eqStr << " ";
                        eqStr << kEqFreqTags[k] << ":" << fmtSignedDb(t.eq6Db[k]);
                    }
                }
                if (eqStr.isNotEmpty())
                    appendPart(applyLine2, "EQ6 [" + eqStr + "]");
                if (t.airLiftDb >= 0.15f)
                    appendPart(applyLine2, "Air +" + juce::String(t.airLiftDb, 1) + "dB");
                if (isMaster && t.masterSideAirDb >= 0.10f)
                    appendPart(applyLine2, "Side-Air +" + juce::String(t.masterSideAirDb, 1) + "dB");
                if (t.subBoostPct >= 2.0f)
                    appendPart(applyLine2, "SubBoost " + juce::String(static_cast<int>(std::round(t.subBoostPct))) + "%");
                if (std::abs(t.punchPct) >= 2.0f)
                    appendPart(applyLine2, "Punch " + juce::String(t.punchPct >= 0.0f ? "+" : "") + juce::String(static_cast<int>(std::round(t.punchPct))) + "%");

                juce::String applyLine3;
                if (t.satPct >= 2.0f)
                    appendPart(applyLine3, "Sat " + juce::String(static_cast<int>(std::round(t.satPct))) + "%");
                if (t.reverbPct >= 1.5f)
                    appendPart(applyLine3, "FDN Verb " + juce::String(static_cast<int>(std::round(t.reverbPct))) + "%");
                if (t.delayPct >= 1.5f)
                    appendPart(applyLine3, "Delay " + juce::String(static_cast<int>(std::round(t.delayPct))) + "%");
                if (t.doublerPct >= 1.5f)
                    appendPart(applyLine3, "Doubler " + juce::String(static_cast<int>(std::round(t.doublerPct))) + "%");
                if (!isMaster && (t.channelFeaturesMask & 1u) != 0)
                    appendPart(applyLine3, "Lin-Phase 65-Tap EQ");
                if (!isMaster && (t.channelFeaturesMask & 2u) != 0)
                    appendPart(applyLine3, "3ms Lookahead");
                if (isMaster)
                    appendPart(applyLine3, snap.linearPhaseMasterActive
                        ? juce::String("3-Band Lin-Glue + 2x/4x ISP Limiter" + juce::String(snap.overSquashGuardActive ? " (Anti-Squash Guard)" : ""))
                        : juce::String("2x/4x ISP Limiter" + juce::String(snap.overSquashGuardActive ? " (Anti-Squash Guard)" : "")));

                g.setColour(kAccentCyan);
                g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
                g.drawText(applyLine1, aBox.removeFromTop(17.0f), juce::Justification::centredLeft, true);

                if (applyLine2.isNotEmpty())
                {
                    g.setColour(kAccentGreen);
                    g.setFont(juce::FontOptions(10.5f));
                    g.drawFittedText(applyLine2,
                                     aBox.removeFromTop(applyLine3.isNotEmpty() ? 29.0f : 48.0f).toNearestInt(),
                                     juce::Justification::topLeft, 2, 0.85f);
                }
                if (applyLine3.isNotEmpty())
                {
                    g.setColour(kTextMuted);
                    g.setFont(juce::FontOptions(10.5f));
                    g.drawFittedText(applyLine3, aBox.toNearestInt(), juce::Justification::topLeft, 2, 0.85f);
                }
            }
        }
    }

    // Bottom Page Status Legend
    const int totalPages = std::max(1, (total + kCardsPerPage - 1) / kCardsPerPage);
    const int curPage = (pageOffset / kCardsPerPage) + 1;
    g.setColour(kTextMuted);
    g.setFont(juce::FontOptions(10.5f, juce::Font::bold));
    g.drawText("Showing " + juce::String(pageOffset + 1) + "-" + juce::String(endIdx) + " of " + juce::String(total)
               + " linked plugins   (Page " + juce::String(curPage) + "/" + juce::String(totalPages) + "  •  Mouse wheel or Prev/Next to scroll)",
               inner.removeFromBottom(16.0f), juce::Justification::centredRight);
}

void AIAutoPanAudioProcessorEditor::MasterSummaryPage::resized()
{
    rowActionHits.clear();
    auto topBar = getLocalBounds().reduced(14, 10).removeFromTop(86).reduced(12, 7);
    auto topCtrl = topBar.removeFromTop(26);
    auto rightCluster = topCtrl.removeFromRight(592);
    backToMixBtn.setBounds(rightCluster.removeFromRight(80));
    rightCluster.removeFromRight(5);
    fixAllIssuesBtn.setBounds(rightCluster.removeFromRight(72));
    rightCluster.removeFromRight(5);
    reSolveMixBtn.setBounds(rightCluster.removeFromRight(68));
    rightCluster.removeFromRight(6);
    nextPageBtn.setBounds(rightCluster.removeFromRight(56));
    rightCluster.removeFromRight(4);
    prevPageBtn.setBounds(rightCluster.removeFromRight(56));
    rightCluster.removeFromRight(8);
    filterIssuesBtn.setBounds(rightCluster.removeFromRight(64));
    rightCluster.removeFromRight(4);
    filterActiveBtn.setBounds(rightCluster.removeFromRight(64));
    rightCluster.removeFromRight(4);
    filterAllBtn.setBounds(rightCluster.removeFromRight(54));

    auto botRow = topBar.removeFromBottom(20);
    auto amRight = botRow.removeFromRight(686);
    autoMasterResetBtn.setBounds(amRight.removeFromRight(74));
    amRight.removeFromRight(6);
    autoMasterMatchBtn.setBounds(amRight.removeFromRight(92));
    amRight.removeFromRight(6);
    autoMasterAmtSlider.setBounds(amRight.removeFromRight(116));
    amRight.removeFromRight(6);
    masterCharacterBox.setBounds(amRight.removeFromLeft(124));
    amRight.removeFromLeft(6);
    blindAutoMasterABBtn.setBounds(amRight.removeFromLeft(80));
    amRight.removeFromLeft(6);
    auditionAutoMasterABBtn.setBounds(amRight.removeFromLeft(82));
    amRight.removeFromLeft(6);
    preferAutoMasterABBtn.setBounds(amRight.removeFromLeft(82));
}
