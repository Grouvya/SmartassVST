#pragma once

#include <juce_gui_extra/juce_gui_extra.h>
#include "PluginProcessor.h"
#include "AI/RenderVerification.h"
#include <memory>

class StudioLookAndFeel : public juce::LookAndFeel_V4
{
public:
    StudioLookAndFeel();

    void drawRotarySlider(juce::Graphics& g,
                          int x, int y, int width, int height,
                          float sliderPosProportional,
                          float rotaryStartAngle,
                          float rotaryEndAngle,
                          juce::Slider& slider) override;

    void drawButtonBackground(juce::Graphics& g,
                              juce::Button& button,
                              const juce::Colour& backgroundColour,
                              bool shouldDrawButtonAsHighlighted,
                              bool shouldDrawButtonAsDown) override;

    void drawToggleButton(juce::Graphics& g,
                          juce::ToggleButton& button,
                          bool shouldDrawButtonAsHighlighted,
                          bool shouldDrawButtonAsDown) override;

    juce::Font getTextButtonFont(juce::TextButton&, int buttonHeight) override;
    juce::Font getComboBoxFont(juce::ComboBox&) override;

    void drawComboBox(juce::Graphics& g, int width, int height, bool isButtonDown,
                      int buttonX, int buttonY, int buttonW, int buttonH,
                      juce::ComboBox& box) override;

    void drawPopupMenuItem(juce::Graphics& g, const juce::Rectangle<int>& area,
                           bool isSeparator, bool isActive, bool isHighlighted,
                           bool isTicked, bool hasSubMenu,
                           const juce::String& text, const juce::String& shortcutKeyText,
                           const juce::Drawable* icon, const juce::Colour* textColour) override;
};

// A combo box that can tell a person's choice (menu pick, arrow keys, wheel) from a value pushed in by
// a parameter attachment, preset load, undo or AutoMix; all of those raise the same onChange.
class UserGestureComboBox : public juce::ComboBox
{
public:
    ~UserGestureComboBox() override
    {
        if (popupShown)
            juce::PopupMenu::dismissAllActiveMenus();
    }

    // Same popup as the stock combo box, but a pick is marked as the user's before the change is sent.
    void showPopup() override
    {
        if (popupShown)
            return;

        auto menu = *getRootMenu();
        const int selectedId = getSelectedId();
        for (juce::PopupMenu::MenuItemIterator iterator(menu, true); iterator.next();)
        {
            auto& item = iterator.getItem();
            if (item.itemID != 0)
                item.isTicked = (item.itemID == selectedId);
        }
        if (menu.getNumItems() == 0)
            menu.addItem(1, "No choices", false, false);

        auto& lf = getLookAndFeel();
        juce::Label sizing; // The stock popup sizes its rows from the inner text label, which V4 insets by 1 px.
        sizing.setBounds(1, 1, getWidth() - 30, getHeight() - 2);
        menu.setLookAndFeel(&lf);
        popupShown = true;
        menu.showMenuAsync(lf.getOptionsForComboBoxPopupMenu(*this, sizing),
                           [safe = juce::Component::SafePointer<UserGestureComboBox>(this)](int result) {
                               if (safe == nullptr)
                                   return;
                               safe->popupShown = false;
                               safe->hidePopup();
                               if (result != 0)
                                   safe->setSelectionByUser([&] { safe->setSelectedId(result); });
                           });
    }

    bool keyPressed(const juce::KeyPress& key) override
    {
        bool handled = false;
        setSelectionByUser([&] { handled = juce::ComboBox::keyPressed(key); });
        return handled;
    }

    void mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override
    {
        setSelectionByUser([&] { juce::ComboBox::mouseWheelMove(e, wheel); });
    }

    // Call from onChange. True once per user-made change; false for anything pushed in from outside.
    bool consumeUserChange() noexcept
    {
        const bool user = userChangePending;
        userChangePending = false;
        return user;
    }

private:
    // The combo box sends its change asynchronously, so remember that this one was ours.
    template <typename Change>
    void setSelectionByUser(Change&& change)
    {
        const int before = getSelectedId();
        change();
        if (getSelectedId() != before)
            userChangePending = true;
    }

    bool userChangePending = false;
    bool popupShown = false;
};

class StereoRadarComponent : public juce::Component
{
public:
    explicit StereoRadarComponent(AIAutoPanAudioProcessor& proc);

    void updateSnapshot(const AIAutoPanAudioProcessor::UIStateSnapshot& snap);
    void setScopeSnapshot(const aiautopan::SpectralAnalyzer::ScopeSnapshot& sc, bool show) noexcept
    {
        scopeSnapshot = sc;
        showVectorscope = show;
    }
    void setInspectedTrackId(uint64_t id) noexcept { inspectedTrackId = id; }
    uint64_t getInspectedTrackId() const noexcept { return inspectedTrackId; }
    std::function<void(uint64_t)> onTrackSelected;
    void paint(juce::Graphics& g) override;
    void mouseDown(const juce::MouseEvent& e) override;
    void mouseDrag(const juce::MouseEvent& e) override;
    void mouseUp(const juce::MouseEvent& e) override;
    void mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

    void setActiveProTab(int tabIndex);

private:
    float panFromPoint(juce::Point<float> pt) const noexcept;
    float depthFromPoint(juce::Point<float> pt) const noexcept;
    juce::Point<float> trackToRadarPoint(float pan, float depth, float centroidNorm) const noexcept;

    AIAutoPanAudioProcessor& processor;
    AIAutoPanAudioProcessor::UIStateSnapshot snapshot;
    aiautopan::SpectralAnalyzer::ScopeSnapshot scopeSnapshot {};
    bool showVectorscope = true;
    uint64_t inspectedTrackId = 0;
    uint64_t draggingTrackId = 0;
    bool draggingManualPan = false;
    juce::String cachedPeerMismatchWarning;
    juce::uint32 lastPeerMismatchCheckMs = 0;
};

class AIAutoPanAudioProcessorEditor : public juce::AudioProcessorEditor,
                                      public juce::FileDragAndDropTarget,
                                      private juce::Timer
{
public:
    explicit AIAutoPanAudioProcessorEditor(AIAutoPanAudioProcessor& p);
    ~AIAutoPanAudioProcessorEditor() override;

    void paint(juce::Graphics& g) override;
    void resized() override;
    bool keyPressed(const juce::KeyPress& key) override;
    void mouseDown(const juce::MouseEvent& e) override;
    void mouseDrag(const juce::MouseEvent& e) override;
    void mouseUp(const juce::MouseEvent& e) override;
    void mouseDoubleClick(const juce::MouseEvent& e) override;

    bool isInterestedInFileDrag(const juce::StringArray& files) override;
    void filesDropped(const juce::StringArray& files, int x, int y) override;

    void setActiveProTab(int tabIndex);

private:
#if defined(AIAUTOPAN_TEST_ACCESS)
    friend struct AIAutoPanTestAccess;
#endif
    void timerCallback() override;
    void setupKnob(juce::Slider& slider, juce::Label& label, const juce::String& title, const juce::String& suffix);
    void openReferenceFileChooser();
    void openSavePresetChooser();
    void openLoadPresetChooser();
    void openSaveGlobalMixChooser();
    void openLoadGlobalMixChooser();
    void setMasterSummaryPageVisible(bool show);
    void showPresetsAndMasterMenu(const juce::String& search = {});
    void openActionSearch();
    void showStudioScorecardDialog();
    void showQuickStartGuideDialog();
    void showMasterMixOverviewDialog();
    void showProblemSpotsDialog();
    void showLicenseActivationDialog();
    void openRemoteMixerOverlay();
    void openPresetBrowserOverlay();
    void openBatchStemRenderChooser();
    void runBatchStemRenderWithSaveDialog(std::vector<juce::File> stemFiles);
    void openStandaloneSongChooser();
    void openMixReportSaveDialog();
    void openRenderedAudioVerificationChooser();
    void openCodecAuditionChooser();
    void startCodecAudition(int mode);
    void showRenderedAudioVerificationResult(const aiautopan::RenderVerificationResult& result);
    void openRenderedAudioVerificationReportSaveDialog(aiautopan::RenderVerificationResult result);
    void openRenderedAudioComparisonChooser(bool selectedPassages = false);
    void findRenderedAudioPassage(juce::File beforeFile, juce::File afterFile,
                                  double beforeStart, double afterStart, double duration);
    void startRenderedAudioComparison(juce::File beforeFile, juce::File afterFile,
                                      bool selectedPassages, double beforeStart,
                                      double afterStart, double duration);
    void showRenderedAudioComparisonResult(aiautopan::RenderVerificationResult before,
                                           aiautopan::RenderVerificationResult after,
                                           juce::File beforeFile, juce::File afterFile);
    void openMatchedRenderExportChooser(aiautopan::RenderVerificationResult before,
                                        aiautopan::RenderVerificationResult after,
                                        juce::File beforeFile, juce::File afterFile);
    void openRenderedAudioComparisonReportSaveDialog(aiautopan::RenderVerificationResult before,
                                                      aiautopan::RenderVerificationResult after);
    void saveRenderedAudioComparisonReport(aiautopan::RenderVerificationResult before,
                                           aiautopan::RenderVerificationResult after,
                                           juce::String notes);
    void startOrReviewMasterMix();
    void confirmLinkedUndo(bool redo);
    void confirmProposalHistory(bool redo);
    void confirmStopWaitingForProposalHistory();
    void confirmStopWaitingForMixDelivery();
    void editSectionTimeline(const juce::String& initialText = {}, bool useInitialText = false);
    bool linkedUndoConfirmationOpen = false;
    void showPendingWholeSongReviewDialog();
    void toggleStandaloneRecordWav();
    void applyUiScaleFactor(float newScale, bool persist);
    static float loadSavedUiScaleFactor();
    static bool loadSavedCoachGeorgian();
    void setCoachGeorgian(bool useGeorgian);
    juce::String buildHoverCoachText(const juce::Component* hovered) const;
    void openDonationLink();
    static void openBuyHereLink();

    AIAutoPanAudioProcessor& audioProcessor;
    StudioLookAndFeel studioLnf;
    juce::TooltipWindow tooltipWindow { this, 700 };
    std::unique_ptr<juce::FileChooser> fileChooser;
    juce::File pendingBatchCodecAuditionFile;
    juce::Rectangle<int> standaloneKeyTempoRect;
    std::unique_ptr<juce::AlertWindow> comparisonNotesWindow;
    std::unique_ptr<juce::AlertWindow> comparisonRangeWindow;
    std::unique_ptr<juce::AlertWindow> sectionTimelineWindow;
    std::unique_ptr<juce::AlertWindow> actionSearchWindow;
    std::unique_ptr<juce::ThreadPool> renderVerificationPool;
    std::shared_ptr<std::atomic<bool>> renderVerificationCancelFlag = std::make_shared<std::atomic<bool>>(false);
    bool renderVerificationInProgress = false;

    // Header controls
    juce::Label trackNameEditor;
    juce::ComboBox genreBox;
    juce::ComboBox modeBox;
    juce::ComboBox trackPriorityBox;
    UserGestureComboBox roleOverrideBox;
    juce::ComboBox monitorBox;
    juce::ComboBox studioFlavorBox;
    juce::ComboBox studioVibeBox;
    juce::ComboBox mixIntentBox;
    juce::ComboBox proposalProfileBox;
    juce::TextButton verifyRenderButton { "4 Verify..." };
    juce::TextButton savePresetButton { "Menu" };
    juce::TextButton loadPresetButton { "Load" };
    juce::TextButton masterSummaryButton { "Mix Summary" };
    juce::TextButton loadRefButton { "Load Ref" };
    juce::TextButton learn4BarsButton { "Learn 4B" };
    juce::TextButton masterMixAllButton { "Analyze Mix" };
    juce::TextButton abButton { "A/B" };
    juce::TextButton viewModeButton { "Easy View" };
    juce::ToggleButton scopeToggle { "Scope" };
    juce::ToggleButton bypassButton { "Raw/AI" };
    juce::ToggleButton monoCheckButton { "Mono" };
    juce::TextButton reoptimizeButton { "Re-Opt" };
    juce::TextButton undoMixButton { "Undo" };
    juce::TextButton mixMasterModeBtn { "MIX -6dB" };

    // Pro Deck Category Tabs (keeps every knob spacious & readable!)
    juce::TextButton tabSpatialBtn { "1. Spatial & 3D" };
    juce::TextButton tabToneBtn { "2. Tone & EQ" };
    juce::TextButton tabDynamicsBtn { "3. Dynamics" };
    juce::TextButton tabSpaceStemsBtn { "4. Space & 10-Stem" };
    juce::TextButton tabSummaryBtn { "5. AI Summary" };
    int activeProTab = 0;
    juce::Image brandIcon;

    // Footer Standalone Transport, Delta Listen, Remote Mixer, Demo purchase & donation buttons
    juce::TextButton standaloneLoadBtn { "Load Song" };
    juce::TextButton standalonePlayBtn { "Play" };
    juce::ToggleButton standaloneLoopBtn { "Loop" };
    juce::Slider standaloneSeekSlider;
    juce::TextButton standaloneRecBtn { "Rec WAV" };
    bool standaloneBarForced = false;
    bool standaloneInterruptReported = false;
    bool standaloneReadErrorReported = false;
    bool loopAnalysisFailureReported = false;
    bool samplePeakGuardInvalidReported = false;
    bool invalidLivePinStateReported = false;
    juce::ToggleButton deltaButton { "Delta" };
    juce::TextButton verifyRenderQuickBtn { "Verify" };
    juce::TextButton compareRenderQuickBtn { "Compare" };
    juce::TextButton revertProposalQuickBtn { "Revert" };
    juce::TextButton aiPromptQuickBtn { "AI Prompt" };
    juce::TextButton refineMasterQuickBtn { "Refine" };
    juce::TextButton autoMixAbButton { "Post AutoMix" };
    juce::TextButton autoMixPreferenceButton { "Prefer Post" };
    int ratedAutoMixAbState = -1;
    bool blindAutoMixAb = false;
    bool blindAutoMixPreIsA = false;
    juce::TextButton remoteMixerButton { "Remote Mixer" };
    juce::TextButton buyHereButton { "Buy Here" };
    juce::TextButton donateButton { "Donate (Revolut.Me)" };

    // Right-panel controls
    juce::ComboBox lufsTargetBox;
    juce::ComboBox limiterCharBox;
    juce::TextButton autoFixButton { "Fix My Mix" };
    mutable std::array<float, 5> stemGroupPeaks {};

    // Center interactive 3D soundstage radar
    StereoRadarComponent radar;

    // Row 1 (Spatial & Tone): Spread, Club Lock, AI Motion (+Sync), 3D Depth, M/S Width (+PhaseGuard), De-Harsh, Bass Mono (+Toggle)
    juce::Slider spreadSlider;
    juce::Slider centerAnchorSlider;
    juce::Slider motionDepthSlider;
    juce::ComboBox motionSyncBox;
    juce::Slider depthSlider;
    juce::Slider widthSlider;
    juce::ToggleButton phaseGuardToggle { "Phase Guard" };
    juce::Slider deHarshSlider;
    juce::Slider deEssSlider;
    juce::Slider delaySlider;
    juce::Slider bassMonoFreqSlider;
    juce::ToggleButton bassMonoToggle { "Bass Mono" };

    // Row 2 (AI Mixing Suite): Unmask EQ (+M/S), AI Sidechain, Taste Macros (Vocal Fwd / Low Weight), Punch, Warmth, Duck Verb, Tighten, Smart Toggles, Mix
    juce::Slider unmaskSlider;
    juce::ToggleButton midSideUnmaskToggle { "M/S Carve" };
    juce::Slider sidechainSlider;
    juce::ComboBox mixStyleBox;
    juce::Slider vocalForwardSlider;
    juce::Slider lowEndWeightSlider;
    juce::Slider sectionLevelStrengthSlider;
    juce::Slider sectionLevelToleranceSlider;
    juce::Slider transientSlider;
    juce::Slider saturationSlider;
    juce::Slider airLiftSlider;
    juce::Slider aiEqSlider;
    juce::Slider aiCompSlider;
    juce::Slider studioCleanerSlider;
    juce::Slider mudVacuumSlider;
    juce::Slider parallelPunchSlider;
    juce::Slider reverbSlider;
    juce::Slider tightenSlider;
    juce::ToggleButton autoGainToggle { "Auto-Gain" };
    juce::ToggleButton phaseAlignToggle { "Sub Phase" };
    juce::ToggleButton autoHpfToggle { "Auto-HPF" };
    juce::ToggleButton vocalRiderToggle { "Vox Ride" };
    juce::ToggleButton contrastSpaceToggle { "Opp Space" };
    juce::ToggleButton secMorphToggle { "Sec Morph" };
    juce::ToggleButton linPhaseChToggle { "Lin-Ph Ch" };
    juce::ToggleButton lookaheadDynToggle { "Lookahead" };
    juce::ToggleButton stemRemixToggle { "10-Stem AI" };
    juce::ComboBox stemSoloBox;
    juce::Slider stemBassSlider;
    juce::Slider stemDrumsSlider;
    juce::Slider stemVocalsSlider;
    juce::Slider stemSynthsSlider;
    juce::Label stemBassLabel;
    juce::Label stemDrumsLabel;
    juce::Label stemVocalsLabel;
    juce::Label stemSynthsLabel;
    juce::Slider mixSlider;

    juce::Label spreadLabel;
    juce::Label centerAnchorLabel;
    juce::Label motionDepthLabel;
    juce::Label depthLabel;
    juce::Label widthLabel;
    juce::Label deHarshLabel;
    juce::Label deEssLabel;
    juce::Label delayLabel;
    juce::Label unmaskLabel;
    juce::Label sidechainLabel;
    juce::Label vocalForwardLabel;
    juce::Label lowEndWeightLabel;
    juce::Label sectionLevelStrengthLabel;
    juce::Label sectionLevelToleranceLabel;
    juce::Label transientLabel;
    juce::Label saturationLabel;
    juce::Label airLiftLabel;
    juce::Label aiEqLabel;
    juce::Label aiCompLabel;
    juce::Label studioCleanerLabel;
    juce::Label mudVacuumLabel;
    juce::Label parallelPunchLabel;
    juce::Label reverbLabel;
    juce::Label tightenLabel;
    juce::Label mixLabel;

    // APVTS attachments
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> genreAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> modeAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> trackPriorityAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> roleAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> monitorAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> studioFlavorAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> studioVibeAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> mixIntentAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> proposalProfileAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> lufsTargetAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> limiterCharAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> bypassAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> monoCheckAttachment;

    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> spreadAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> centerAnchorAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> motionDepthAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> motionSyncAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> depthAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> widthAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> phaseGuardAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> deHarshAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> deEssAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> delayAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> bassMonoFreqAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> bassMonoToggleAttachment;

    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> unmaskAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> midSideUnmaskAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> sidechainAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> mixStyleAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> vocalForwardAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> lowEndWeightAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> sectionLevelStrengthAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> sectionLevelToleranceAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> transientAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> saturationAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> airLiftAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> aiEqAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> aiCompAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> studioCleanerAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> mudVacuumAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> parallelPunchAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> reverbAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> tightenAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> autoGainAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> phaseAlignAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> autoHpfAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> vocalRiderAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> contrastSpaceAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> secMorphAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> linPhaseChAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> lookaheadDynAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> stemRemixAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> stemBassAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> stemDrumsAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> stemVocalsAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> stemSynthsAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> mixAttachment;

    AIAutoPanAudioProcessor::UIStateSnapshot cachedSnapshot;
    int autoFixFlashTicks = 0;
    int lastContextMode = -1;
    int lastContextRole = -1;
    int lastContextMotionSync = -1;
    uint64_t inspectedTrackId = 0;
    bool easyViewMode = false;
    float currentUiScale = 1.0f;
    bool coachGeorgian = false;
    juce::String activeHoverCoachLine;
    mutable juce::Rectangle<float> lastSpecRect {};
    int draggingEqBand = -1;
    float dragStartMouseY = 0.0f;
    float dragStartOffsetDb = 0.0f;

    struct PresetBrowserOverlay : public juce::Component
    {
        explicit PresetBrowserOverlay(AIAutoPanAudioProcessorEditor& owner);
        void refreshList();
        void paint(juce::Graphics& g) override;
        void resized() override;

        struct PresetEntry
        {
            juce::String id;
            juce::String name;
            juce::String category;
            int factoryIdx = -1;
            juce::File userFile;
            bool favorite = false;
        };

        static constexpr int kRowsPerPage = 8;
        struct RowWidgets
        {
            int entryIdx = -1;
            juce::TextButton favBtn { juce::String::fromUTF8("\xe2\x98\x86") };
            juce::Label titleLabel;
            juce::Label catLabel;
            juce::TextButton loadBtn { "Load" };
        };

        void loadFavorites();
        void saveFavorites() const;

        AIAutoPanAudioProcessorEditor& editor;
        juce::TextEditor searchBox;
        std::array<juce::TextButton, 6> catButtons {
            juce::TextButton("All"),
            juce::TextButton("Favorites"),
            juce::TextButton("Electronic"),
            juce::TextButton("Pop / Hip-Hop"),
            juce::TextButton("Live / Score"),
            juce::TextButton("User Saved")
        };
        int activeCategory = 0;
        int pageOffset = 0;
        juce::StringArray favoriteIds;
        std::vector<PresetEntry> allEntries;
        std::vector<int> filteredIndices;
        std::array<RowWidgets, kRowsPerPage> rows;
        juce::TextButton prevBtn { "< Prev" };
        juce::TextButton nextBtn { "Next >" };
        juce::TextButton saveNewBtn { "+ Save Current" };
        juce::TextButton closeBtn { "Close" };
    };
    PresetBrowserOverlay presetBrowserOverlay;

    struct BatchProgressOverlay : public juce::Component
    {
        explicit BatchProgressOverlay(AIAutoPanAudioProcessorEditor& owner);
        void paint(juce::Graphics& g) override;
        void resized() override;
        AIAutoPanAudioProcessorEditor& editor;
        juce::TextButton cancelBtn { "Cancel Render" };
    };
    BatchProgressOverlay batchProgressOverlay;

    struct MixReviewOverlay : public juce::Component, private juce::ListBoxModel
    {
        explicit MixReviewOverlay(AIAutoPanAudioProcessorEditor& owner);
        void refresh();
        void focusTrackList();
        void updatePreviewButton();
        void updateAnalysisNotice(const AIAutoPanAudioProcessor::UIStateSnapshot& snapshot);
        void paint(juce::Graphics& g) override;
        void resized() override;
        void visibilityChanged() override;
        void openMaskingRulesEditor();

    private:
#if defined(AIAUTOPAN_TEST_ACCESS)
        friend struct AIAutoPanTestAccess;
#endif
        int getNumRows() override;
        juce::String getNameForRow(int rowNumber) override;
        void paintListBoxItem(int rowNumber, juce::Graphics& g, int width, int height,
                              bool rowIsSelected) override;
        void listBoxItemClicked(int row, const juce::MouseEvent&) override;
        void returnKeyPressed(int row) override;
        void selectedRowsChanged(int row) override;
        void toggleTrack(int row);
        void openSectionEditor(const AIAutoPanAudioProcessor::PendingMixTrackChoice& choice, int section);

        AIAutoPanAudioProcessorEditor& editor;
        juce::ListBox trackList;
        std::vector<AIAutoPanAudioProcessor::PendingMixTrackChoice> choices;
        juce::Label summaryLabel;
        juce::Label selectionLabel;
        juce::ComboBox reviewProfileBox;
        juce::TextEditor rationaleText;
        juce::TextEditor reportText;
        juce::TextButton detailsButton { "Full Details" };
        juce::TextButton applyButton { "Apply Selected" };
        juce::TextButton discardButton { "Discard Preview" };
        juce::TextButton keepEditingButton { "Keep Editing" };
        juce::TextButton extendAnalysisButton { "Extend Analysis..." };
        juce::TextButton previewMasterButton { "Preview Master..." };
        juce::TextButton auditionFullButton { "Audition Mix" };
        juce::TextButton editSectionButton { "Edit Sections..." };
        juce::TextButton trackProfileButton { "Track Profile..." };
        juce::TextButton trackStrengthButton { "Strength..." };
        juce::TextButton maskingRulesButton { "Masking Rules..." };
        std::unique_ptr<juce::AlertWindow> sectionEditor;
        std::unique_ptr<juce::AlertWindow> maskingRulesEditor;
        bool showFullReport = false;
    };
    MixReviewOverlay mixReviewOverlay;

    struct LicenseActivationOverlay : public juce::Component
    {
        explicit LicenseActivationOverlay(AIAutoPanAudioProcessorEditor& owner);
        void paint(juce::Graphics& g) override;
        void resized() override;
        AIAutoPanAudioProcessorEditor& editor;
        juce::TextEditor keyInput;
        juce::Label statusLabel;
        juce::TextButton pasteBtn { "Paste" };
        juce::TextButton activateBtn { "Activate License" };
        juce::TextButton buyBtn { "Buy Key (grouvya.site)" };
        juce::TextButton closeBtn { "Cancel" };
    };
    LicenseActivationOverlay licenseOverlay;

    struct RemoteMixerOverlay : public juce::Component
    {
        explicit RemoteMixerOverlay(AIAutoPanAudioProcessorEditor& owner);
        void refreshTracks(const std::vector<aiautopan::MixTrackSnapshot>& tracks, uint64_t selfId);
        void paint(juce::Graphics& g) override;
        void resized() override;

        static constexpr int kMaxRows = 10;
        struct TrackRow
        {
            uint64_t instanceId = 0;
            juce::Label nameLabel;
            juce::ComboBox roleBox;
            juce::ComboBox priorityBox;
            juce::Slider panSlider;
            juce::Slider gainSlider;
            juce::TextButton soloBtn { "S" };
            juce::TextButton muteBtn { "M" };
            juce::ToggleButton activeToggle { "AI" };
        };
        AIAutoPanAudioProcessorEditor& editor;
        std::array<TrackRow, kMaxRows> rows;
        int visibleRowCount = 0;
        int pageOffset = 0;
        int totalTrackCount = 0;
        bool updatingFromSnapshot = false;
        juce::TextButton prevPageBtn { "< Prev" };
        juce::TextButton nextPageBtn { "Next >" };
        juce::TextButton soloClashBtn { "Solo Top Clash" };
        juce::TextButton clearSmBtn { "Clear S/M" };
        juce::TextButton aiMixAllBtn { "AI Mix All" };
        juce::TextButton undoBtn { "Undo" };
        juce::TextButton redoBtn { "Redo" };
        juce::TextButton closeBtn { "Close Mixer" };
        std::array<juce::TextButton, 4> groupDownBtns;
        std::array<juce::TextButton, 4> groupUpBtns;
        void nudgeStemGroupGain(aiautopan::StemGroup group, float deltaDb);
    };
    RemoteMixerOverlay remoteMixerOverlay;

    struct MasterSummaryPage : public juce::Component
    {
        explicit MasterSummaryPage(AIAutoPanAudioProcessorEditor& owner);
        void refresh();
        void paint(juce::Graphics& g) override;
        void resized() override;
        void mouseDown(const juce::MouseEvent& e) override;
        void mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

        struct RowActionHit { juce::Rectangle<float> soloR, muteR, prioR; uint64_t id = 0; bool solo = false, mute = false; int userPriority = 0; };
        mutable std::vector<RowActionHit> rowActionHits;

        static constexpr int kCardsPerPage = 5;
        AIAutoPanAudioProcessorEditor& editor;
        int pageOffset = 0;
        int filterMode = 0; // 0=All, 1=Active Only, 2=Issues Only
        int lastFilterButtonState = -1;
        std::vector<aiautopan::MixTrackSnapshot> filteredTracks;
        juce::TextButton filterAllBtn { "All" };
        juce::TextButton filterActiveBtn { "Active" };
        juce::TextButton filterIssuesBtn { "Issues" };
        juce::TextButton prevPageBtn { "< Prev" };
        juce::TextButton nextPageBtn { "Next >" };
        juce::TextButton reSolveMixBtn { "Re-Solve" };
        juce::TextButton fixAllIssuesBtn { "Fix Issues" };
        juce::TextButton backToMixBtn { "Back to Mix" };
        juce::ComboBox masterCharacterBox;
        juce::Slider autoMasterAmtSlider;
        juce::ToggleButton autoMasterMatchBtn { "Eq-Loud A/B" };
        juce::TextButton autoMasterResetBtn { "Reset Mstr" };
        juce::TextButton blindAutoMasterABBtn { "Blind A/B" };
        juce::TextButton auditionAutoMasterABBtn { "Audition A" };
        juce::TextButton preferAutoMasterABBtn { "Prefer A" };
        int ratedMasterABSide = -1;
        std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> masterCharacterAttachment;
        std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> autoMasterAmtAttachment;
        std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> autoMasterMatchAttachment;
    };
    MasterSummaryPage masterSummaryPage;

    struct DemoExpiredOverlay : public juce::Component
    {
        explicit DemoExpiredOverlay(AIAutoPanAudioProcessorEditor& owner);
        void paint(juce::Graphics& g) override;
        void resized() override;
        AIAutoPanAudioProcessorEditor& editor;
        juce::TextButton buyButton { "Buy Here  (grouvya.site)" };
        juce::TextButton activateKeyButton { "Activate License Key..." };
    };
    DemoExpiredOverlay demoExpiredOverlay;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(AIAutoPanAudioProcessorEditor)
};
