#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include "AI/AudioFeatures.h"
#include "AI/CodecAudition.h"
#include "AI/PersonalMixTaste.h"
#include "AI/DirectiveTargetLimits.h"
#include "AI/DemoTrialManager.h"
#include "AI/InstrumentClassifier.h"
#include "AI/LoopAnalysisGate.h"
#include "AI/MixBusIPC.h"
#include "AI/MixSnapshotBank.h"
#include "AI/MultiTrackPanSolver.h"
#include "AI/MusicalKeyConsensus.h"
#include "AI/NaturalLanguageMixParser.h"
#include "AI/OfflineBatchStemRenderer.h"
#include "AI/OnnxMixRegressor.h"
#include "AI/OnnxRoleClassifier.h"
#include "AI/ReferenceAnalyzer.h"
#include "DSP/AutoPanProcessor.h"
#include "DSP/BypassDelay.h"
#include "DSP/LiveTargetPins.h"
#include "DSP/LiveAbLoudness.h"
#include "DSP/MasterPreviewLifecycle.h"
#include "DSP/SamplePeakGuard.h"
#include "DSP/TruePeakLimiter.h"
#include "DSP/SpectralAnalyzer.h"
#include "DSP/StandaloneSourceExchange.h"
#include "DSP/StandaloneStreamingSource.h"

#include <array>
#include <memory>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class AIAutoPanAudioProcessor : public juce::AudioProcessor,
                                private juce::Timer,
                                private juce::AudioProcessorValueTreeState::Listener,
                                private juce::AsyncUpdater
{
public:
    enum class OperatingMode : int
    {
        AIAuto = 0,
        AILock = 1,
        Manual = 2
    };

    struct UIStateSnapshot
    {
        uint64_t selfId = 0;
        juce::String trackName;
        aiautopan::AudioFeatures features;
        aiautopan::ClassificationResult classification;
        aiautopan::InstrumentRole effectiveRole = aiautopan::InstrumentRole::PluckArp;
        float effectiveRoleConfidence = 0.0f;
        bool effectiveRoleManuallySet = false;
        aiautopan::MixSection detectedSection = aiautopan::MixSection::Idle;
        int sectionSceneSelection = 0;
        int sectionTimelineScene = 0;
        float currentPan = 0.0f;
        float targetPan = 0.0f;
        float currentWidth = 1.0f;
        float currentDepth = 0.0f;
        float autoGainDb = 0.0f;
        float sidechainGrDb = 0.0f;
        float resonanceDipDb = 0.0f;
        float shortTermLufs = -70.0f;
        float integratedLufs = -70.0f;
        float loudnessRangeLu = 0.0f;
        float truePeakDbTp = -90.0f;
        float maxTruePeakDbTp = -90.0f;
        float dynamicRangePlr = 12.0f;
        float fundamentalHz = 0.0f;
        int midiNote = -1;
        bool phaseInvertActive = false;
        float phaseDelayMs = 0.0f;
        bool aiBypassActive = false;
        bool activeSlotIsB = false;
        int activeMixSlot = 0;       // v19.0: Multi-Version Mix Slot (0=Mix 1, 1=Mix 2, 2=Mix 3)
        float spotifyPenaltyDb = 0.0f; // v19.0: Live Streaming Loudness Penalty (<= 0 dB)
        float applePenaltyDb = 0.0f;
        bool midOnlyUnmaskActive = false;
        int mixHealthScore = 100;
        bool autoDoctorEnabled = true;
        bool autoDoctorJustHealed = false;
        bool mixHeadroomEnabled = true;
        aiautopan::SolverOutput::StudioScorecard scorecard {};
        juce::String liveActivityLine;
        juce::String keyTempoSummary;
        bool keyTempoPinned = false;
        float keyConfidence01 = 0.0f;
        std::array<float, 4> pairwiseScCenterHz {};
        std::array<float, 4> pairwiseScQ {};
        std::array<float, 4> pairwiseScGrDb {};
        float grooveScReleaseMs = 90.0f;
        float grooveVerbPreDelayMs = 18.0f;
        float arrangementDensity01 = 0.0f;
        int arrangementActiveMidCount = 0;
        float arrangementWidthScale = 1.0f;
        float arrangementHpfLiftHz = 0.0f;
        juce::String clippingTrackName;
        juce::String lowEndStatus;       // v23.0: KICK BURIED / CLUB-LOCKED LOW END / SUB TOO THIN
        int problemSpotCount = 0;        // v24.0: number of bar-stamped issues logged
        bool mixFrozen = false;          // v23.0: Freeze & Lock AI Mix active
        int studioRoomIdx = 1;
        int monitorModeIdx = 0;
        float autoHpfHz = 0.0f;
        bool isLearning4Bars = false;
        bool hasLearnedLock = false;
        float learnProgress01 = 0.0f;
        bool isMasterListening = false;
        bool loopAnalysisWaiting = false;
        bool loopAnalysisFailed = false;
        bool hasPendingMixReview = false;
        int pendingMixReviewTrackCount = 0;
        bool offlineRenderMetering = false;
        float masterListenSeconds = 0.0f;
        int masterListenBars = 0;
        int masterDirectedTrackCount = 0;
        bool receivedMasterDirective = false;
        bool stemRescueActive = false;
        aiautopan::StemRemixTelemetry stemTelemetry {};
        std::array<float, 6> aiEq6Db {};
        float aiCompGrDb = 0.0f;
        aiautopan::StudioConsoleFlavor resolvedStudioFlavor = aiautopan::StudioConsoleFlavor::AutoAI;
        float airLiftDb = 0.0f;
        float vocalRiderDb = 0.0f;
        std::array<float, 5> stemGroupLevels {};
        bool phaseGuardActive = false;
        bool masterBusMode = false;
        bool masterLinked = false;
        bool refLoaded = false;
        juce::String refName;
        // v50.0 / v51.0: Dynamic vs Static AutoMix mode + Pre/Post AutoMix Loudness-Matched A/B + Cached Song Re-Solve
        bool autoMixDynamicMode = false;
        bool autoMixAbAvailable = false;
        bool autoMixAbShowingPre = false;
        bool autoMixHasCachedSong = false;
        std::array<float, aiautopan::kNumFreqBands> unmaskBandGainsDb {};
        std::array<float, aiautopan::kNumBands24> unmask24Db {};
        std::array<float, aiautopan::kNumFreqBands> refBands {};
        aiautopan::AudioFeatures referenceComparisonOutput {};
        float referenceWidth = 0.0f;
        float referenceLufsEstimate = -70.0f;
        float lastBlockBudgetPercent = -1.0f;
        bool lastBlockWasBypassed = false;
        bool lastBlockWasOffline = false;
        bool economyAnalysis = false;
        juce::String analysisFreshness;
        bool analysisChangeCheckAvailable = false;
        bool analysisChangesDetected = false;
        float mixLRBalance = 0.0f;
        float maskingScore = 0.0f;
        double hostBpm = 128.0;
        bool monoCheckActive = false;
        int masterLatencySamples = 0;
        std::vector<aiautopan::MixTrackSnapshot> allTracks;
        std::vector<std::string> mixDoctorAlerts;
        bool demoModeActive = false;
        bool demoExpired = false;
        bool unlockedByLicense = false;
        int demoDaysRemaining = 14;
        bool canUndo = false;
        bool canRedo = false;
        bool deltaListenActive = false;
        bool listenRefActive = false;
        int codecAuditionMode = 0;
        bool localRefAudioReady = false;
        bool refChorusLoopOnly = true;
        int activeRefBankSlot = 0;
        std::array<bool, 3> refBankSlotLoaded { false, false, false };
        std::array<juce::String, 3> refBankNames {};
        std::array<float, 6> userEq6OffsetsDb {};
        bool linearPhaseMasterActive = false;
        bool overSquashGuardActive = false;
        bool externalSidechainActive = false;
        bool recordAiToHostActive = false;
        // v45.0 telemetry
        bool headphoneCrossfeedActive = false;
        bool sectionSceneMorphActive = false;
        float refMatchPercent = 65.0f;
        bool localSoloActive = false;
        bool localMuteActive = false;
        bool standaloneTransportVisible = false;
        bool standaloneFileLoaded = false;
        bool standalonePlaying = false;
        bool standaloneLooping = true;
        bool standaloneRecording = false;
        bool standaloneBuffering = false;
        bool standaloneReadError = false;
        bool standaloneRecordingInterrupted = false;
        bool standaloneRecordingWriteFailed = false;
        bool standaloneRecordingRateChanged = false;
        float standalonePosition01 = 0.0f;
        float standaloneDurationSec = 0.0f;
        juce::String standaloneFileName;
        bool batchRenderActive = false;
        bool batchRenderCompleted = false;
        float batchRenderProgress01 = 0.0f;
        aiautopan::BatchRenderResult lastBatchResult {};
        static constexpr int kHistoryPoints = 64;
        std::array<float, kHistoryPoints> lufsHistory {};
        std::array<float, kHistoryPoints> grHistory {};
        // v71.0/v74.0: AI Automatic Master telemetry
        bool autoMasterEnabled = true;
        float autoMasterAmountPct = 100.0f;
        bool autoMasterMatchBypass = false;
        float masterLimiterGrDb = 0.0f;
        float maxShortTermLufs = -70.0f;
        std::array<float, 3> masterMbGrDb {};
        aiautopan::AutoMasterProfile autoMasterProfile {};
    };

    struct PendingSectionSettings
    {
        float gainDb = 0.0f;
        float depth = 0.0f;
        float width = 0.0f;
        float compThresholdDb = 0.0f;
        float tailScale = 1.0f;
        std::array<float, 6> eqDb {};
    };

    struct PendingMixTrackChoice
    {
        uint64_t targetInstanceId = 0;
        uint64_t reviewRevision = 0;
        juce::String displayName;
        juce::String roleName;
        juce::String rationale;
        juce::String parameterChanges;
        juce::String analysisCoverage;
        juce::String evidenceSummary;
        juce::String profileComparison;
        float roleConfidence = 0.0f;
        int proposalProfile = 1;
        int proposalStrengthPct = 100;
        float gainDb = 0.0f;
        float pan = 0.0f;
        bool included = true;
        bool blocksMasterDirectives = false;
        bool limitsDirectiveTargets = false;
        bool excludesDirectiveTargets = false;
        bool pinsLiveTargets = false;
        bool hasEditableSections = false;
        std::array<PendingSectionSettings, 3> sections {};
        float sectionTransitionMs = -1.0f;
    };

    struct AutoMasterPreferenceCounts
    {
        uint64_t candidatePreferred = 0;
        uint64_t matchedBypassPreferred = 0;
    };

    AIAutoPanAudioProcessor();
    ~AIAutoPanAudioProcessor() override;

    aiautopan::MixCorrectionPlan getLiveMasterRefinePlan() const;
    bool applyLiveMasterRefinePlan(const aiautopan::MixCorrectionPlan& plan);
    aiautopan::ParsedMixDirective applyNaturalLanguageMixPrompt(const juce::String& prompt);
    bool canUndoLastNaturalLanguagePrompt() const noexcept;
    bool undoLastNaturalLanguagePrompt();
    std::vector<juce::String> getRecentNaturalLanguagePrompts() const;
    void setKeyTempoOverride(bool pinned, float bpm, int keyRoot);
    bool isKeyTempoPinned() const noexcept { return keyTempoPinned.load(std::memory_order_relaxed); }
    float getPinnedBpm() const noexcept { return pinnedBpm.load(std::memory_order_relaxed); }
    int getPinnedKeyRoot() const noexcept { return pinnedKeyRoot.load(std::memory_order_relaxed); }
    struct BatchExportPrefs
    {
        juce::String lastOutputDir;
        int formatId = 1;
        bool exportStems = false;
        bool exportVariants = false;
        bool tailPadding = false;
        bool codecPreview = false;
        bool exportJson = false;
    };
    void setBatchExportPrefs(const BatchExportPrefs& prefs);
    BatchExportPrefs getBatchExportPrefs() const;
    void setCustomNeuralStemModelPath(const juce::String& path);
    juce::String getCustomNeuralStemModelPath() const;
    bool setCustomOnnxModels(const juce::String& roleClassifierPath, const juce::String& mixRegressorPath);
    juce::String getCustomRoleClassifierModelPath() const;
    juce::String getCustomMixRegressorModelPath() const;
    int applyMaskingTemplatePreset(aiautopan::MaskingTemplatePreset preset);
    bool morphReferenceBankAB(float blendB01);
    bool saveMixSnapshotSlot(int slotIdx);
    bool recallMixSnapshotSlot(int slotIdx);
    bool getMixSnapshotSlotPopulated(int slotIdx) const noexcept;
    int getActiveMixSnapshotSlot() const noexcept { return mixSnapshotBank.getActiveSlot(); }
    juce::String getMixSnapshotSlotLabel(int slotIdx) const;
    bool renameMixSnapshotSlot(int slotIdx, const juce::String& newLabel);
    juce::String getMixSnapshotDiffSummary(int slotIdx) const;
    bool toggleSurgicalBandExclusion(int bandIdx);
    void clearSurgicalBandExclusions();
    void protectVocalPresenceBands24();
    std::array<bool, aiautopan::kNumBands24> getSurgicalBandExclusions() const noexcept;
    aiautopan::SectionProblemSpotRefinement applyProblemSpotSectionRefinement(aiautopan::MixSection section);

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;

    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    void processBlockBypassed(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

#if defined(SMARTASS_DEMO_VERSION) && SMARTASS_DEMO_VERSION
    const juce::String getName() const override { return "Smartass VST Demo"; }
#else
    const juce::String getName() const override { return "Smartass VST"; }
#endif
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.15; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    void updateTrackProperties(const TrackProperties& properties) override;

    juce::AudioProcessorValueTreeState& getAPVTS() noexcept { return apvts; }
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

    // Thread-safe UI actions
    UIStateSnapshot getUIStateSnapshot() const;
    static juce::String formatReferenceComparison(const UIStateSnapshot& snapshot);
    static juce::String describeAnalysisChanges(const std::vector<aiautopan::MixTrackSnapshot>& baseline,
                                               const std::vector<aiautopan::MixTrackSnapshot>& current,
                                               bool* changesDetected = nullptr);
    static juce::String formatMixSafetyCues(const std::vector<aiautopan::MixTrackSnapshot>& tracks);
    juce::String getSessionDiagnostics() const;
    juce::String getPeerVersionMismatchWarning() const;
    static uint32_t analysisSyncInterval(int linkedCount, bool economy) noexcept
    {
        const uint32_t standard = linkedCount >= 60 ? 3u : (linkedCount > 24 ? 2u : 1u);
        return economy ? std::max(standard, 2u) : standard;
    }
    void setCustomTrackName(const juce::String& name);
    void triggerMixReoptimize();
    void setManualPanFromRadar(float pan);
    void applyGenrePresetDefaults(int genreIndex);
    bool loadReferenceTrack(const juce::File& file);
    bool installCodecAudition(std::shared_ptr<const aiautopan::CodecAuditionData> data);
    bool setCodecAuditionMode(int mode) noexcept;
    void stopCodecAudition() noexcept { codecAuditionMode.store(0, std::memory_order_relaxed); }
    int getCodecAuditionMode() const noexcept { return codecAuditionMode.load(std::memory_order_relaxed); }
    bool hasCodecAudition() const noexcept { return codecAuditionSource.hasSource(); }
    void clearReferenceTrack();
    void applyMixDoctorAutoFix();
    void autoEqAllTracksForPlacement(); // v25.2: 1-Click Intelligent Mix-Placement Auto-EQ across all tracks
    void autoLevelAllTrackGains();      // v25.3: 1-Click Anti-Overlap Auto-Gain Leveling across all tracks
    void proCleanResetAllTracks();      // v30.0: 1-Click Reset All Tracks to Pro Clean Defaults
    void setStemSoloMode(int soloIdx) noexcept { atomicStemSoloIdx.store(std::clamp(soloIdx, 0, 10), std::memory_order_relaxed); }
    int getStemSoloMode() const noexcept { return atomicStemSoloIdx.load(std::memory_order_relaxed); }

    // v24.0 AI Problem-Spot Finder (bar-stamped issues found while the transport plays)
    struct ProblemSpot
    {
        int bar = 0;
        juce::String issue;
        double ppq = 0.0;
        aiautopan::MixSection section = aiautopan::MixSection::Idle;
    };
    std::vector<ProblemSpot> getProblemSpots() const;
    void clearProblemSpots();
    void toggleABSlot();
    void copyCurrentToOtherABSlot();
    void selectMixSlot(int slotIdx);
    void cycleMixSlot();
    bool savePresetToFile(const juce::File& file);
    bool loadPresetFromFile(const juce::File& file);
    bool saveGlobalMixSnapshot(const juce::File& file);
    bool loadGlobalMixSnapshot(const juce::File& file);
    bool recallLastAutoSavedMix();
    void applyReleaseMasterPreset(int presetIdx);
    void applyIconicSoundProfile(int profileIdx);
    void toggleLearn4Bars();
    void toggleMasterListenAndMix();
    bool beginHostLoopAnalysis();
    void resetAutoMasterProfile(); // v73.0: Clear learned Auto-Master profile
    void toggleAutoMixAB(); // v50.0: Loudness-Matched Pre- vs Post-AutoMix A/B Audition across all channels
    bool reSolveCachedWholeSongAutoMix(); // v51.0: Instant zero-playback re-solve from cached whole-song telemetry
    bool recordCurrentAutoMixPreference();
    void setBlindAutoMixAbMode(bool enabled) noexcept { atomicBlindAutoMixAb.store(enabled, std::memory_order_relaxed); }
    bool isBlindAutoMixAbMode() const noexcept { return atomicBlindAutoMixAb.load(std::memory_order_relaxed); }
    bool beginBlindAutoMasterAB();
    void endBlindAutoMasterAB();
    bool toggleBlindAutoMasterAB();
    bool recordBlindAutoMasterPreference();
    bool isBlindAutoMasterAB() const noexcept { return atomicBlindAutoMasterAB.load(std::memory_order_relaxed); }
    bool isBlindAutoMasterCandidateShowing() const noexcept { return atomicBlindAutoMasterCandidateShowing.load(std::memory_order_relaxed); }
    bool isBlindAutoMasterShowingA() const noexcept
    {
        return atomicBlindAutoMasterCandidateShowing.load(std::memory_order_relaxed)
            == blindAutoMasterCandidateIsA;
    }
    AutoMasterPreferenceCounts getAutoMasterPreferenceCounts(int genre, int mixIntent, int character) const;
    aiautopan::SpectralAnalyzer::ScopeSnapshot getLatestScopeSnapshot() const noexcept { return analyzer.getLatestScope(); }
    bool exportMixReportToFile(const juce::File& file) const;
    bool hasPendingWholeSongReview() const;
    bool canApplyPendingWholeSongMix() const;
    bool hasPendingAutoMasterProposal() const;
    bool beginPendingMasterPreview();
    void stopPendingMasterPreview() noexcept;
    bool isPendingMasterPreviewActive() const noexcept;
    bool beginFullProposalAudition();
    void stopFullProposalAudition();
    bool isFullProposalAuditionActive() const noexcept { return fullProposalAuditionActive.load(std::memory_order_acquire); }
    juce::String getPendingWholeSongReviewText(bool includeAllTracks = false) const;
    juce::String getLastMixDeliveryReport() const;
    uint32_t getLastMixDeliveryEpoch() const;
    bool stopWaitingForMixDelivery(uint32_t expectedEpoch);
    juce::String getLastHistoryDeliveryReport() const;
    juce::String getLastProposalHistoryDeliveryReport() const;
    std::vector<PendingMixTrackChoice> getPendingWholeSongTrackChoices() const;
    bool setPendingWholeSongTrackIncluded(uint64_t reviewRevision, uint64_t targetInstanceId, bool included);
    bool setPendingSectionSettings(uint64_t reviewRevision, uint64_t targetInstanceId, int section,
                                   const PendingSectionSettings& settings, float transitionMs);
    int getPendingWholeSongProposalProfile() const;
    bool setPendingWholeSongProposalProfile(uint64_t reviewRevision, int profile);
    bool setPendingWholeSongTrackProposalProfile(uint64_t reviewRevision, uint64_t targetInstanceId, int profile);
    bool setPendingWholeSongTrackProposalStrength(uint64_t reviewRevision, uint64_t targetInstanceId, int strengthPct);
    std::vector<aiautopan::TrackMaskingRule> getTrackMaskingRules() const;
    bool setTrackMaskingRule(const aiautopan::TrackMaskingRule& rule);
    bool removeTrackMaskingRule(size_t index);
    bool canExtendPlayedAnalysis() const noexcept { return rawAnalysisAvailable && !masterListeningActive; }
    bool beginExtendPlayedAnalysis();
    void applyPendingWholeSongMix();
    void discardPendingWholeSongMix() noexcept;
    bool blocksIncomingMasterDirectives() const noexcept { return blockIncomingMasterDirectives.load(std::memory_order_relaxed); }
    void setBlockIncomingMasterDirectives(bool block);
    int getDirectiveTargetLimitPreset() const noexcept { return directiveTargetLimitPreset.load(std::memory_order_relaxed); }
    void setDirectiveTargetLimitPreset(int preset);
    uint8_t getDirectiveTargetExclusions() const noexcept { return directiveTargetExclusions.load(std::memory_order_relaxed); }
    void setDirectiveTargetExclusions(uint8_t exclusions);
    uint8_t getLiveTargetPins() const noexcept { return liveTargetPins.getMask(); }
    bool setLiveTargetPin(uint8_t pin, bool enabled);
    bool hasInvalidLivePinState() const noexcept { return invalidLivePinState.load(std::memory_order_relaxed); }
    int getSamplePeakGuardPreset() const noexcept { return samplePeakGuardPreset.load(std::memory_order_relaxed); }
    void setSamplePeakGuardPreset(int preset);
    bool hasSamplePeakGuardInvalidOutput() const noexcept { return samplePeakGuardInvalidOutput.load(std::memory_order_relaxed); }
    void clearSamplePeakGuardInvalidOutput() noexcept { samplePeakGuardInvalidOutput.store(false, std::memory_order_relaxed); }
    int getTruePeakLimiterPreset() const noexcept { return truePeakLimiterPreset.load(std::memory_order_relaxed); }
    void setTruePeakLimiterPreset(int preset);
    aiautopan::LiveAbLoudness::State getLiveAbCaptureState() const noexcept { return liveAbLoudness.getState(); }
    aiautopan::LiveAbLoudness::Error takeLiveAbCaptureError() noexcept { return liveAbLoudness.takeError(); }
    bool getLiveAbMeasurement(bool pre, float& lufs) const noexcept { return liveAbLoudness.getMeasurement(pre, lufs); }
    aiautopan::LiveAbLoudness::PassageComparison getLiveAbPassageComparison() const noexcept
    {
        return liveAbLoudness.comparePassages();
    }
    aiautopan::LiveAbLoudness::SettingsComparison getLiveAbSettingsComparison() const noexcept
    {
        return liveAbLoudness.compareSettings();
    }
    bool canEnableLiveAbMatching() const noexcept { return liveAbLoudness.canEnable(); }
    bool isLiveAbMatchingEnabled() const noexcept { return liveAbLoudness.isEnabled(); }
    bool setLiveAbMatchingEnabled(bool enabled) noexcept { return liveAbLoudness.setEnabled(enabled); }
    bool beginLiveAbCapture() noexcept;
    bool finishLiveAbCapture() noexcept { return liveAbLoudness.finish(); }
    void cancelLiveAbCapture() noexcept { liveAbLoudness.cancel(); }
    void clearLiveAbMeasurements() noexcept { liveAbLoudness.clear(); }
    bool blocksSyncedAutoMixAb() const noexcept
    {
        return blocksIncomingMasterDirectives() || getDirectiveTargetExclusions() != 0 || getLiveTargetPins() != 0;
    }

    // v42.0: Offline Ed25519 License Key Activation, Remote Multi-Track Mixer, and Global Multi-Track Undo/Redo
    bool activateDemoLicenseKey(const juce::String& keyText);
    void sendRemoteTrackCommand(const aiautopan::RemoteTrackCommand& cmd);
    bool undoLastMixAction();
    bool sendProposalHistory(bool redo);
    uint32_t getLastProposalHistoryEpoch() const noexcept { return lastProposalHistoryReportEpoch.load(std::memory_order_relaxed); }
    bool stopWaitingForProposalHistory(uint32_t expectedEpoch);
    void undoLastLocalMixAction();
    enum class ProposalUndoResult { Restored, NoProposal, Changed };
    ProposalUndoResult undoLastReceivedProposal(uint32_t expectedEpoch = 0);
    ProposalUndoResult redoLastReceivedProposal(uint32_t expectedEpoch = 0);
    bool redoLastMixAction();
    bool canUndoMix() const;
    bool canRedoMix() const;
    aiautopan::SectionTimeline getSectionTimeline() const;
    aiautopan::SectionTimeline getDetectedSectionTimeline() const;
    bool wasSectionTimelineCaptureInterrupted() const;
    bool hasInvalidSectionTimelineState() const noexcept { return invalidSectionTimelineState.load(std::memory_order_relaxed); }
    bool hasInvalidSectionTrimState() const noexcept { return invalidSectionTrimState.load(std::memory_order_relaxed); }
    bool isSectionRenderReady() const noexcept { return sectionRenderReady.load(std::memory_order_acquire); }
    bool publishSectionTimeline(const aiautopan::SectionTimeline& timeline);
    juce::String getSectionTimelineDeliveryReport() const;
    uint64_t getSelfInstanceId() const noexcept { return instanceId; }

    // v43.0: Delta Listen, Loudness-Matched Reference A/B Player, Loudness Reset, Host Automation Writer & Factory Presets
    void setDeltaListenMode(bool enabled) noexcept { atomicDeltaListen.store(enabled, std::memory_order_relaxed); }
    bool isDeltaListenMode() const noexcept { return atomicDeltaListen.load(std::memory_order_relaxed); }
    void setListenReferenceMode(bool enabled) noexcept { atomicListenRef.store(enabled, std::memory_order_relaxed); }
    bool isListenReferenceMode() const noexcept { return atomicListenRef.load(std::memory_order_relaxed); }
    void resetLoudnessMeters() noexcept;
    void setRecordAiAutomationToHost(bool enabled) noexcept { atomicRecordAiToHost.store(enabled, std::memory_order_relaxed); }
    bool isRecordingAiAutomationToHost() const noexcept { return atomicRecordAiToHost.load(std::memory_order_relaxed); }
    void applyFactoryScenarioPreset(int scenarioIdx);

    // v44.0: 3-Slot Reference Bank + Chorus Loop, Draggable 6-Band EQ Offsets, Linear-Phase Toggle & Offline Batch Stem Render
    bool loadReferenceTrackIntoSlot(const juce::File& file, int slotIdx);
    void selectReferenceBankSlot(int slotIdx);
    int getActiveReferenceBankSlot() const noexcept { return currentRefBankSlot.load(std::memory_order_relaxed); }
    void setReferenceChorusLoopOnly(bool loopChorus) noexcept { atomicRefChorusLoopOnly.store(loopChorus, std::memory_order_relaxed); }
    bool isReferenceChorusLoopOnly() const noexcept { return atomicRefChorusLoopOnly.load(std::memory_order_relaxed); }
    void setUserEq6OffsetDb(int bandIdx, float offsetDb);
    float getUserEq6OffsetDb(int bandIdx) const noexcept;
    void resetUserEq6Offsets();
    aiautopan::BatchRenderResult renderOfflineStemsBatch(const std::vector<juce::File>& stemFiles, const juce::File& outWavFile);

    // Learned role corrections: a role the user picks by hand is remembered (locally) together with the
    // sound it was chosen for. Index 0 is "Auto" and is ignored; index N means role N-1.
    void recordUserRoleCorrection(int roleOverrideIndex);
    void resetLearnedRoleCorrections();
    size_t getLearnedRoleCorrectionCount() const;
    std::shared_ptr<const aiautopan::RoleCorrectionStore> snapshotLearnedRoleCorrections() const;
    void resetPersonalMixTaste();
    bool hasPersonalMixTaste() const;
    // v45.0: Standalone Transport Player + Real-Time Processed WAV Recorder
    bool isStandaloneAppWrapper() const noexcept { return wrapperType == wrapperType_Standalone; }
    bool loadStandaloneAudioFile(const juce::File& file, bool* truncated = nullptr);
    void setStandalonePlaying(bool playing) noexcept;
    void setStandaloneLooping(bool looping) noexcept { atomicStandaloneLooping.store(looping, std::memory_order_relaxed); }
    void seekStandaloneNormalized(double pos01) noexcept;
    bool startStandaloneRecordWav(const juce::File& outWavFile, bool replaceExisting = false);
    void stopStandaloneRecordWav();

    // v45.0: Background Multi-Threaded Batch Stem Render + Progress/Cancel + Formats + Individual Stem Export
    void startBatchStemRenderAsync(std::vector<juce::File> stemFiles,
                                   const juce::File& outFile,
                                   const aiautopan::BatchRenderOptions& opts);
    void cancelBatchStemRender() noexcept { batchCancelFlag.store(true, std::memory_order_relaxed); }
    void acknowledgeBatchRenderDone() noexcept;

    // v45.0: Full 2D Radar Control + Per-Track Solo/Mute + Solo Top Clashing Pair + Section Morphing
    void setManualPanAndDepthFromRadar(float pan, float depth);
    void adjustLocalWidthFromRadar(float deltaWidth);
    void setLocalSoloMute(bool solo, bool mute) noexcept;
    void soloTopClashingPair();
    void clearAllSolosAndMutes();

private:
#if defined(AIAUTOPAN_TEST_ACCESS)
    friend struct AIAutoPanTestAccess;
#endif
    void timerCallback() override;
    bool finishStandaloneRecordingStart(double sampleRate);
    void publishStandaloneBuffering(bool buffering, uint64_t expectedPlayingState) noexcept;
    void parameterChanged(const juce::String& parameterID, float newValue) override;
    void handleAsyncUpdate() override;
    static uint64_t generateInstanceId() noexcept;
    static float beatsForMotionSyncIndex(int idx) noexcept;

    juce::AudioProcessorValueTreeState apvts;

    aiautopan::SpectralAnalyzer analyzer;
    aiautopan::SpectralAnalyzer extScAnalyzer;
    aiautopan::AutoPanProcessor panProcessor;
    aiautopan::BypassDelay bypassDelay;
    aiautopan::LiveTargetPins liveTargetPins;
    std::atomic<bool> invalidLivePinState { false };
    aiautopan::LiveTargets readLiveTargets() const noexcept;
    aiautopan::SamplePeakGuard samplePeakGuard;
    aiautopan::TruePeakLimiter truePeakLimiter;
    aiautopan::LiveAbLoudness liveAbLoudness;
    std::atomic<bool> atomicAutoMixAbShowingPre { false };
    std::atomic<int> samplePeakGuardPreset { 0 };
    std::atomic<int> truePeakLimiterPreset { 0 };
    std::atomic<bool> samplePeakGuardInvalidOutput { false };
    void applyOutputGuards(juce::AudioBuffer<float>& output, int limiterPreset) noexcept;
    void updateOutputLatency(int limiterPreset);

    aiautopan::InstrumentClassifier classifier;
    aiautopan::OnnxRoleClassifier onnxRoleClassifier;
    aiautopan::OnnxMixRegressor onnxMixRegressor;
    mutable std::mutex roleCorrectionMutex;
    aiautopan::RoleCorrectionStore roleCorrections;
    std::array<float, aiautopan::RoleCorrectionStore::kFeatureDim> lastRoleFeatures {};
    bool hasLastRoleFeatures = false;
    std::array<uint8_t, 64> temporalLowActiveHistory {};
    std::array<float, 64> temporalPulseHistory {};
    size_t temporalRoleHistoryIndex = 0;
    size_t temporalRoleHistoryFrames = 0;
    std::array<aiautopan::TemporalSectionFrame, 8> temporalSectionHistory {};
    size_t temporalSectionHistoryIndex = 0;
    size_t temporalSectionHistoryCount = 0;
    aiautopan::MixSection lastTemporalSection = aiautopan::MixSection::Idle;
    static juce::File getLearnedRoleCorrectionFile();
    void loadLearnedRoleCorrections();
    void saveLearnedRoleCorrections() const;
    mutable aiautopan::MixBusIPC mixBus;

    // v25.0 / v51.1 Instant simultaneous global-function sync across all linked instances
    struct ScopedGlobalSuppress
    {
        AIAutoPanAudioProcessor& proc;
        bool resyncBaseline;
        ScopedGlobalSuppress(AIAutoPanAudioProcessor& p, bool resyncOnExit = true) noexcept
            : proc(p), resyncBaseline(resyncOnExit)
        {
            proc.suppressGlobalBroadcastDepth.fetch_add(1, std::memory_order_acq_rel);
        }
        ~ScopedGlobalSuppress() noexcept
        {
            const int prev = proc.suppressGlobalBroadcastDepth.fetch_sub(1, std::memory_order_acq_rel);
            if (prev == 1 && resyncBaseline)
                proc.refreshGlobalBaselineFromApvts();
        }
        ScopedGlobalSuppress(const ScopedGlobalSuppress&) = delete;
        ScopedGlobalSuppress& operator=(const ScopedGlobalSuppress&) = delete;
    };

    static const char* const* getGlobalSyncParamIds(int& outCount) noexcept;
    void initGlobalSyncBindings();
    void refreshGlobalBaselineFromApvts() noexcept;
    bool syncGlobalParams();
    void notifySiblingInstancesGlobalUpdate() noexcept;

    int gsCount = 0;
    bool gsFirstCall = true;
    std::atomic<bool> gsResync { false };
    std::atomic<int> suppressGlobalBroadcastDepth { 0 };
    std::array<juce::RangedAudioParameter*, aiautopan::kMaxGlobalParams> gsParams {};
    std::array<std::atomic<float>*, aiautopan::kMaxGlobalParams> gsRaw {};
    std::array<float, aiautopan::kMaxGlobalParams> gsLastLocal {};
    std::array<float, aiautopan::kMaxGlobalParams> gsApplyVal {};
    std::array<uint32_t, aiautopan::kMaxGlobalParams> gsSeen {};
    aiautopan::MultiTrackPanSolver solver;
    aiautopan::SpectralAnalyzer masterOutputAnalyzer;
    bool lastOutputMeterMasterMode = false;
    std::atomic<bool> atomicOfflineRenderMetering { false };
    std::atomic<float> atomicLastBlockBudgetPercent { -1.0f };
    std::atomic<bool> atomicLastBlockWasBypassed { false };
    std::atomic<bool> atomicLastBlockWasOffline { false };

    uint64_t instanceId = 0;
    uint32_t lastSeenEpoch = 0;
    uint32_t lastSeenAutoFixEpoch = 0;
    uint32_t lastSeenMixRecallEpoch = 0;
    uint32_t lastSeenDirectiveEpoch = 0;
    uint32_t lastSeenSectionTimelineEpoch = 0;
    uint32_t pendingSectionTimelineReceiptEpoch = 0;
    aiautopan::SectionTimelineReceipt pendingSectionTimelineReceipt = aiautopan::SectionTimelineReceipt::Pending;
    std::atomic<uint32_t> lastSectionTimelineSentEpoch { 0 };
    mutable std::mutex sectionTimelineMutex;
    aiautopan::SectionTimeline sectionTimeline {};
    aiautopan::SectionTimelineCapture sectionTimelineCapture {};
    std::atomic<bool> invalidSectionTimelineState { false };
    std::atomic<bool> invalidSectionTrimState { false };
    uint32_t lastSeenUndoEpoch = 0;
    uint32_t lastSeenProposalHistoryEpoch = 0;
    uint32_t lastSeenRedoEpoch = 0;
    uint32_t lastSeenRemoteCmdSeq = 0;
    std::atomic<bool> reoptimizeRequested { false };
    std::atomic<bool> autoFixBroadcastRequested { false };

    void applyLocalAutoFix();
    aiautopan::DirectiveReceipt applyMasterDirective(const aiautopan::SharedTrackDirective& d,
                                                      juce::ValueTree* undoSnapshot = nullptr);
    void registerProposalUndoGuard(uint32_t directiveEpoch, const juce::ValueTree& directiveSnapshot);
    void applyRemoteTrackCommand(const aiautopan::RemoteTrackCommand& cmd);
    juce::ValueTree pushLocalUndoSnapshot(unsigned int coalesceKey = 0);
    juce::ValueTree captureLocalUndoState();
    void restoreLocalUndoState(juce::ValueTree state);
    void clearProposalUndoGuard();
    aiautopan::DirectiveReceipt applyMasterDirectiveWithUndoGuard(
        const aiautopan::SharedTrackDirective& incoming, uint32_t directiveEpoch);
    bool performLocalUndo();
    bool performLocalRedo();
    void acknowledgeHistory(uint32_t epoch, aiautopan::HistoryReceipt result);
    void finalizeMasterListenAndMix(const aiautopan::SolverSettings& settings);
    bool publishWholeSongDirectives(std::vector<aiautopan::MixTrackSnapshot> songSummary,
                                    const aiautopan::SolverSettings& settings,
                                    bool deferForReview = false);
    bool applyWholeSongDirectives(std::vector<aiautopan::SharedTrackDirective>& directives,
                                  const std::vector<aiautopan::MixTrackSnapshot>& songSummary,
                                  bool saveToDisk = true);
    void recordWholeSongProposalFeedback(int mixIntent, uint64_t accepted, uint64_t rejected,
                                         uint32_t reviewedRoleGroupMask);
    static constexpr size_t kProposalFeedbackCellCount =
        6 * static_cast<size_t>(aiautopan::ProposalRoleGroup::Count)
          * static_cast<size_t>(aiautopan::ProposalChangeCategory::Count);
    struct ProposalFeedbackCell
    {
        uint64_t accepted = 0;
        uint64_t rejected = 0;
        uint64_t completedReviews = 0;
    };
    void recordFeatureProposalFeedback(int mixIntent,
                                       const std::array<uint64_t, kProposalFeedbackCellCount>& accepted,
                                       const std::array<uint64_t, kProposalFeedbackCellCount>& rejected);
    void appendSolvedMixStateToTree(juce::ValueTree& state) const;
    void restoreSolvedMixStateFromTree(const juce::ValueTree& tree);
    // Project-level preferences for future solves; restored only on project load, never by undo, A/B, slots or presets.
    void restoreMixPreferenceStoresFromTree(const juce::ValueTree& tree);
    void autoSaveLastMixToDisk(const std::vector<aiautopan::SharedTrackDirective>& directives);

    // Lock-free atomics bridged between timer thread and audio thread
    std::atomic<float> atomicTargetPan { 0.0f };
    std::atomic<float> atomicCurrentPan { 0.0f };
    std::atomic<float> atomicTargetWidth { 1.0f };
    std::atomic<float> atomicTargetDepth { 0.0f };
    std::atomic<float> atomicAutoGainDb { 0.0f };
    std::atomic<float> atomicKickDuckStrength { 0.0f };
    std::atomic<float> atomicLeadDuckStrength { 0.0f };
    std::atomic<float> atomicSidechainGrDb { 0.0f };
    std::atomic<float> atomicResFreqHz { 3000.0f };
    std::atomic<float> atomicResDipDb { 0.0f };
    std::atomic<float> atomicTransientDrive { 0.0f };
    std::atomic<float> atomicSatDrive { 0.0f };
    std::atomic<int>   atomicSatStyle { 1 };
    std::atomic<float> atomicDelayMix { 0.0f };
    std::atomic<float> atomicTighten { 0.0f };
    std::atomic<bool>  atomicMidOnlyUnmask { false };
    std::atomic<float> atomicDeEss { 0.0f };
    std::atomic<float> atomicDeEssFreqHz { 6500.0f };
    std::array<std::atomic<float>, aiautopan::AutoPanProcessor::kMaxPairwiseScRules> atomicPairwiseScCenterHz { 1000.0f, 1000.0f, 1000.0f, 1000.0f };
    std::array<std::atomic<float>, aiautopan::AutoPanProcessor::kMaxPairwiseScRules> atomicPairwiseScQ { 1.2f, 1.2f, 1.2f, 1.2f };
    std::array<std::atomic<float>, aiautopan::AutoPanProcessor::kMaxPairwiseScRules> atomicPairwiseScGrDb { 0.0f, 0.0f, 0.0f, 0.0f };
    std::atomic<int> atomicDetectedSection { 0 };
    std::atomic<float> atomicOtt { 0.0f };
    std::atomic<float> atomicHallVerbMix { 0.0f };
    std::atomic<float> atomicAutoHpfHz { 0.0f };
    std::atomic<float> atomicWidthLow { 0.25f };
    std::atomic<float> atomicWidthMid { 1.0f };
    std::atomic<float> atomicWidthHigh { 1.2f };
    std::atomic<float> atomicSubBoost { 0.0f };
    std::atomic<float> atomicAirLiftDb { 0.0f };
    std::atomic<float> atomicVocalRiderDb { 0.0f };
    std::atomic<float> atomicPumpDepth { 0.0f };
    std::atomic<float> atomicMudDipDb { 0.0f };
    std::atomic<float> atomicParallelCrush { 0.0f };
    std::atomic<float> atomicDoublerMix { 0.0f };
    std::atomic<float> atomicContrastPan { 0.0f };
    std::atomic<float> atomicBuildupHpfHz { 0.0f };
    std::array<std::atomic<float>, 4> atomicStemGainsDb {};
    std::atomic<bool>  atomicPhaseInvert { false };
    std::atomic<bool>  atomicPhaseGuardActive { false };
    std::atomic<float> atomicPhaseDelayMs { 0.0f };
    std::atomic<float> atomicCustomScReleaseMs { 0.0f };
    std::atomic<bool>  atomicLinkedMultiTrack { false };
    std::atomic<float> atomicMasterMakeupDb { 0.0f };
    std::atomic<float> atomicRoleMotionScale { 0.5f };
    std::atomic<int>   atomicEffectiveRole { static_cast<int>(aiautopan::InstrumentRole::PluckArp) };
    std::atomic<bool>  atomicMasterBusMode { false };
    std::atomic<bool>  atomicHostIsPlaying { false };
    std::atomic<double> atomicHostBpm { 128.0 };
    std::array<std::atomic<float>, 4> atomicUnmaskEq4Db {};
    std::array<std::atomic<float>, 3> atomicSurgicalFreqHz {};
    std::array<std::atomic<float>, 3> atomicSurgicalDipDb {};
    std::array<std::atomic<float>, aiautopan::kNumBands24> atomicUnmask24Db {};
    std::array<std::atomic<float>, aiautopan::kNumBands24> atomicAppliedUnmask24Db {};
    std::array<std::atomic<float>, aiautopan::kNumBands24> atomicMasking24Db {};
    std::array<std::atomic<float>, aiautopan::kNumBands24> atomicPairwiseSidechain24 {};
    std::atomic<bool> atomicSeparatedMasking24 { false };
    std::array<std::atomic<float>, 6> atomicAiEq6Db {};
    std::array<std::atomic<float>, 6> atomicUserEq6OffsetDb {};
    std::atomic<float> atomicCrossTrackDeBleed { 0.0f };
    std::atomic<bool> atomicExtSidechainActive { false };
    std::atomic<float> atomicAiCompThreshDb { -16.0f };
    std::atomic<float> atomicAiCompRatio { 2.5f };
    std::atomic<float> atomicAiCompAttackMs { 12.0f };
    std::atomic<float> atomicAiCompReleaseMs { 80.0f };
    std::atomic<float> atomicAiCompMakeupDb { 0.0f };
    std::atomic<float> atomicAiCompMix { 0.0f };
    std::atomic<float> atomicAiCompGrDb { 0.0f };
    std::atomic<int>   atomicStudioFlavor { 0 };
    std::atomic<float> atomicStudioPultecBoostDb { 0.0f };
    std::atomic<float> atomicStudioPultecDipDb { 0.0f };
    std::atomic<float> atomicStudioMaagAirDb { 0.0f };
    std::atomic<float> atomicStudioConsoleDrive { 0.0f };
    std::atomic<float> atomicStudioTapeGlue { 0.0f };
    std::atomic<float> atomicCleanerAmt { 0.0f };
    std::atomic<bool>  atomicVocalDePlosive { false };
    std::atomic<float> atomicMasterGlueLowHz { 120.0f };
    std::atomic<float> atomicInputAutoTrimDb { 0.0f };
    std::atomic<float> atomicNoteClashHz { 0.0f };
    std::atomic<float> atomicNoteClashNotchDb { 0.0f };
    std::atomic<int>   atomicNoteClashSemis { 0 };
    std::atomic<float> atomicHumDetectHz { 0.0f };
    std::atomic<float> atomicHumNotchDb { 0.0f };
    std::atomic<float> atomicRoomModeHz { 0.0f };
    std::atomic<float> atomicRoomModeDipDb { 0.0f };
    std::atomic<float> atomicTransientBrightDb { 0.0f };
    std::atomic<float> atomicTonalBodyTiltDb { 0.0f };
    std::atomic<float> atomicSpotlightDb { 0.0f };
    std::atomic<float> atomicProximityDeBoom { 0.0f };
    std::atomic<float> atomicVocalFundHz { 0.0f };
    std::atomic<float> atomicMasterMidCutDb { 0.0f };
    std::atomic<float> atomicMasterSideAirDb { 0.0f };
    std::atomic<bool>  atomicSubOnlySidechain { false };
    std::atomic<float> atomicSubScHz { 120.0f };
    std::atomic<float> atomicScCrestScale { 1.0f };
    std::atomic<int>   atomicStudioRoom { 1 };

    mutable std::mutex uiMutex;
    juce::String trackName;
    UIStateSnapshot latestUIState;
    juce::ValueTree abSlotA;
    juce::ValueTree abSlotB;
    bool currentSlotIsB = false;
    std::array<juce::ValueTree, 3> mixSlots {};
    int activeMixSlot = 0;

    // Learn 4 Bars state (timer thread)
    bool learningActive = false;
    bool learnedLocked = false;
    int learnTicksRemaining = 0;
    int learnTotalTicks = 1;
    int learnSamplesCount = 0;
    aiautopan::AudioFeatures learnAccum {};
    aiautopan::AudioFeatures learnedFeatures {};

    // v10.1 Full-Song Whole-Track Master Mix Director state
    struct TrackSongAccumulator
    {
        aiautopan::MixTrackSnapshot accum = aiautopan::makeWholeSongAccumulatorSnapshot();
        std::array<int, static_cast<size_t>(aiautopan::InstrumentRole::Count)> roleVotes {};
        std::array<double, static_cast<size_t>(aiautopan::InstrumentRole::Count)> roleConfidenceSums {};
        int activeFrames = 0;
        float peakRmsLinear = 0.0f;         // Loudest active loudness (undiluted by silent intro/verses)
        float dropRmsSum = 0.0f;            // Loudness specifically during DROP sections
        int dropFrames = 0;
        float worstCorrelation = 1.0f;      // Worst-case stereo phase correlation across the whole song
        float maxResonanceSeverity = 0.0f;  // Worst-case resonance spike across the whole song
        float maxResonanceFreqHz = 3000.0f;
        float fallbackHeldPeakDbTp = -90.0f;
        bool capturedAnalysisPeak = false;
        // v50.0 Section-aware Mix Breakdown / Drop / Buildup tracking
        std::array<int, 3> sectionFrames {};
        std::array<float, 3> sectionRmsSum {};
        std::array<float, 3> sectionDepthSum {};
        std::array<std::array<float, aiautopan::kNumBands24>, 3> sectionBands24Sum {};
    };
    static constexpr int kAnalysisTimerRateHz = 25;
    std::atomic<int> atomicStemSoloIdx { 0 };
    bool masterListeningActive = false;
    uint32_t masterAnalysisPeakEpoch = 0;
    uint32_t lastSeenAnalysisPeakEpoch = 0;
    bool rawAnalysisAvailable = false;
    bool extendingPlayedAnalysis = false;
    int64_t extensionBaselineFrames = 0;
    int64_t analysisFrameCount() const noexcept;
    int masterListenElapsedTicks = 0;
    int masterListenActiveAudioTicks = 0;
    int masterListenSilenceTicks = 0;
    bool masterSawTransportPlaying = false;
    std::unique_ptr<aiautopan::LoopAnalysisGate> loopAnalysis;
    bool loopAnalysisWaiting = false;
    bool loopPeakCaptureStarted = false;
    bool loopAnalysisFailed = false;
    double loopAnalysisStart = 0.0;
    double loopAnalysisEnd = 0.0;
    std::atomic<uint64_t> hostLoopRevision { 0 };
    std::atomic<bool> hostLoopValid { false };
    std::atomic<double> hostLoopStart { 0.0 };
    std::atomic<double> hostLoopEnd { 0.0 };
    bool lastHostLoopValid = false;
    double lastHostLoopStart = 0.0;
    double lastHostLoopEnd = 0.0;
    bool readHostLoop(double& start, double& end, bool* snapshotAvailable = nullptr) const noexcept;
    int masterLastDirectedCount = 0;
    mutable std::mutex mixDeliveryMutex;
    uint32_t lastMixDeliveryEpoch = 0;
    std::vector<std::pair<uint64_t, juce::String>> lastMixDeliveryTracks;
    uint32_t pendingDirectiveReceiptEpoch = 0;
    aiautopan::DirectiveReceipt pendingDirectiveReceipt = aiautopan::DirectiveReceipt::Pending;
    uint32_t pendingHistoryReceiptEpoch = 0;
    aiautopan::HistoryReceipt pendingHistoryReceipt = aiautopan::HistoryReceipt::Pending;
    std::atomic<uint32_t> lastHistoryReportEpoch { 0 };
    uint32_t pendingProposalHistoryReceiptEpoch = 0;
    aiautopan::ProposalHistoryReceipt pendingProposalHistoryReceipt = aiautopan::ProposalHistoryReceipt::Pending;
    std::atomic<uint32_t> lastProposalHistoryReportEpoch { 0 };
    std::atomic<bool> fullProposalAuditionActive { false };
    mutable std::mutex personalMixTasteMutex;
    aiautopan::PersonalMixTasteStore personalMixTaste;
    std::vector<TrackSongAccumulator> songTrackAccums;
    std::vector<std::pair<uint64_t, std::string>> observedAnalysisTracks;
    std::vector<int> songCoOccFrames; // v50.0: kMaxMixTracks x kMaxMixTracks concurrent frame matrix
    std::vector<std::array<float, aiautopan::kNumBands24>> songConcurrentBandOverlap;
    TrackSongAccumulator masterSongAccum; // v71.0: Whole-master bus audio accumulator
    aiautopan::MixTrackSnapshot cachedMasterSummary {}; // v76.0: Cached master telemetry for instant Re-Solve
    int cachedMasterFrames = 0;
    double cachedMasterDurationSeconds = 0.0;
    int lastAutoReSolveLufsIdx = -1;
    int lastAutoReSolveGenreIdx = -1;
    float masterLrDriftSumDb = 0.0f;
    int masterLrDriftFrames = 0;
    aiautopan::AutoMasterProfile activeAutoMasterProfile {};
    bool activeAutoMasterContextValid = false;
    int activeAutoMasterGenre = 0;
    int activeAutoMasterIntent = 0;
    int activeAutoMasterLufsTarget = 0;
    std::atomic<bool> atomicAutoMasterActive { false };
    std::atomic<bool> atomicAutoMasterMatchBypass { false };
    std::atomic<float> atomicAmInputTrimDb { 0.0f }, atomicAmLrBalDb { 0.0f }, atomicAmSubDb { 0.0f }, atomicAmSubHz { 55.0f }, atomicAmMudDb { 0.0f }, atomicAmMudHz { 260.0f }, atomicAmPresDb { 0.0f }, atomicAmPresHz { 2800.0f }, atomicAmAirDb { 0.0f }, atomicAmMsWidth { 1.0f }, atomicAmBassMonoHz { 110.0f }, atomicAmSubHpfHz { 26.0f }, atomicAmSideCutHz { 0.0f }, atomicAmTapeWarmth { 0.0f };
    std::atomic<float> atomicAmLowTh { 0.42f }, atomicAmLowRatio { 1.8f }, atomicAmMidTh { 0.46f }, atomicAmMidRatio { 1.6f }, atomicAmHiTh { 0.38f }, atomicAmHiRatio { 1.5f };
    std::atomic<float> atomicAmLowMkDb { 0.0f }, atomicAmMidMkDb { 0.0f }, atomicAmHiMkDb { 0.0f };
    std::atomic<float> atomicAmLimDriveDb { 0.0f }, atomicAmLimCeilDb { -1.0f }, atomicAmLimRelMs { 40.0f }, atomicAmLimKneeRatio { 0.84f };
    std::atomic<float> atomicAmNasalDb { 0.0f }, atomicAmNasalHz { 900.0f }, atomicAmBiteDb { 0.0f }, atomicAmBiteHz { 5200.0f };
    std::atomic<int> atomicAmSectionIdx { -1 };
    std::atomic<float> atomicAmLufsServoDb { 0.0f };
    std::atomic<float> atomicPreviewLufsServoDb { 0.0f };
    std::atomic<uint64_t> atomicPreviewServoEpoch { 0 };
    std::atomic<float> atomicLeadPocketCenterHz { 1800.0f };
    float closedLoopLufsServoDb = 0.0f;
    float previewLufsServoDb = 0.0f;
    uint64_t timerPreviewEpoch = 0;
    float maxShortTermLufsVal = -70.0f;
    void pushAutoMasterProfileToAtomics(const aiautopan::AutoMasterProfile& prof) noexcept;

    // Received Master-assigned whole-song gain, 6-band EQ, 24-band Pocket, HPF, Phase & Channel Compressor
    bool hasMasterDirectedGain = false;
    std::atomic<bool> blockIncomingMasterDirectives { false };
    std::atomic<int> directiveTargetLimitPreset { 0 };
    std::atomic<uint8_t> directiveTargetExclusions { 0 };
    float masterDirectedGainDb = 0.0f;
    bool hasMasterDirectedEqComp = false;
    bool hasMasterDirectedEqOnly = false;
    bool hasMasterDirectedCompOnly = false;
    bool hasMasterDirectedUnmask24 = false;
    std::array<float, aiautopan::kNumBands24> masterDirectedUnmask24Db {};
    std::array<float, aiautopan::kNumBands24> masterDirectedMasking24Db {};
    bool hasMasterSeparatedMasking24 = false;
    bool hasMasterDirectedHpf = false;
    float masterDirectedHpfHz = 0.0f;
    bool hasMasterDirectedPhase = false;
    bool masterDirectedPhaseInvert = false;
    float masterDirectedPhaseDelayMs = 0.0f;
    bool epochBaselineCaptured = false;
    std::array<float, 6> masterDirectedEq6Db {};
    float masterDirectedCompThreshDb = -16.0f;
    float masterDirectedCompRatio = 2.6f;
    float masterDirectedCompAttackMs = 12.0f;
    float masterDirectedCompReleaseMs = 80.0f;
    float masterDirectedCompMakeupDb = 0.0f;
    float masterDirectedCompMix = 0.55f;

    // v50.0 / v51.0: Pre- vs Post-AutoMix Loudness-Matched A/B + Cached Song Telemetry
    bool hasAutoMixAbSnapshots = false;
    bool autoMixAbShowingPre = false;
    uint32_t lastSeenAutoMixAbEpoch = 0;
    float autoMixAbPreMatchGainDb = 0.0f;
    juce::ValueTree autoMixPreTree;
    juce::ValueTree autoMixPostTree;
    std::vector<aiautopan::MixTrackSnapshot> cachedSongSummary;
    std::vector<aiautopan::MixTrackSnapshot> cachedAnalysisBaseline;
    bool cachedAnalysisBaselineAvailable = false;
    std::vector<float> cachedSongCoOccMatrix;
    std::vector<std::array<float, aiautopan::kNumBands24>> cachedSongConcurrentBandOverlap;
    std::vector<aiautopan::SolverSettings::SectionSongStats> cachedSongSectionStats;
    std::vector<std::string> cachedUnobservedTrackNames;
    mutable std::mutex trackMaskingRulesMutex;
    std::vector<aiautopan::TrackMaskingRule> trackMaskingRules;
    struct DurableTrackProposalEdit
    {
        uint64_t targetInstanceId = 0;
        std::string trackName;
        int profile = -1;
        int strengthPct = -1;
        int included = -1;
        std::array<bool, 3> hasSectionSettings {};
        std::array<PendingSectionSettings, 3> sectionSettings {};
        bool hasSectionTransition = false;
        float sectionTransitionMs = -1.0f;
    };
    mutable std::mutex durableTrackProposalEditsMutex;
    std::vector<DurableTrackProposalEdit> durableTrackProposalEdits;
    bool pendingWholeSongReviewAvailable = false;
    int pendingWholeSongMixIntent = 0;
    int pendingWholeSongProposalProfile = 1;
    uint64_t pendingWholeSongReviewRevision = 0;
    std::unordered_set<uint64_t> pendingExcludedTrackIds;
    std::unordered_map<uint64_t, std::array<bool, 3>> pendingSectionOverrides;
    std::unordered_map<uint64_t, int> pendingTrackProposalProfiles;
    std::unordered_map<uint64_t, int> pendingTrackProposalStrengths;
    mutable std::mutex pendingReviewMutex;
    std::vector<aiautopan::SharedTrackDirective> pendingWholeSongDirectives;
    std::vector<aiautopan::SharedTrackDirective> pendingWholeSongBaseDirectives;
    std::vector<aiautopan::MixTrackSnapshot> pendingWholeSongSummary;
    std::vector<aiautopan::SolverSettings::SectionSongStats> pendingWholeSongSectionStats;
    std::vector<std::string> pendingUnobservedTrackNames;
    bool preparePendingTrackProfile(aiautopan::SharedTrackDirective& option,
                                    const aiautopan::MixTrackSnapshot& track, int profile) const;
    void updateDurableTrackProposalEdit(const aiautopan::MixTrackSnapshot& track,
                                        int profile, int strengthPct, int included,
                                        int section, const PendingSectionSettings* sectionSettings,
                                        float sectionTransitionMs);
    mutable std::mutex proposalFeedbackMutex;
    std::array<uint64_t, 6> proposalFeedbackAccepted {};
    std::array<uint64_t, 6> proposalFeedbackRejected {};
    std::array<uint64_t, 6> proposalFeedbackReviews {};
    std::array<uint32_t, 6> proposalFeedbackRoleMask {};
    std::array<ProposalFeedbackCell, kProposalFeedbackCellCount> proposalFeatureFeedback {};
    std::array<uint64_t, 6> autoMixPreferencePre {};
    std::array<uint64_t, 6> autoMixPreferencePost {};
    std::atomic<bool> atomicBlindAutoMixAb { false };
    static constexpr size_t kAutoMasterPreferenceCount =
        static_cast<size_t>(aiautopan::GenreProfile::Count) * 6u * 3u;
    std::array<uint64_t, kAutoMasterPreferenceCount> autoMasterCharacterWins {};
    std::array<uint64_t, kAutoMasterPreferenceCount> autoMasterCharacterLosses {};
    std::atomic<bool> atomicBlindAutoMasterAB { false };
    std::atomic<bool> atomicBlindAutoMasterCandidateShowing { true };
    int blindAutoMasterGenre = 0;
    int blindAutoMasterIntent = 0;
    int blindAutoMasterCharacter = 0;
    int blindAutoMasterLufsTarget = 0;
    bool blindAutoMasterCandidateIsA = false;
    std::atomic<bool> wholeSongProposalSafetyError { false };
    aiautopan::AutoMasterProfile pendingAutoMasterProfile {};
    bool hasPendingAutoMasterProfile = false;
    int pendingAutoMasterGenre = 0;
    int pendingAutoMasterIntent = 0;
    int pendingAutoMasterLufsTarget = 0;
    aiautopan::SolverSettings buildMasterAutoMixSolverSettings(const aiautopan::MasterConductorState* mc = nullptr) const;

    // v14.2 Auto Mix Doctor (Self-Healing Mix) debounce & cooldown counters (25 Hz timer thread)
    int autoDoctorIssueTicks = 0;
    int autoDoctorCooldownTicks = 0;
    std::atomic<double> atomicHostPpq { 0.0 };
    std::atomic<bool>   atomicHasPpq { false };
    mutable std::mutex spotMutex;
    std::vector<ProblemSpot> problemSpots;
    aiautopan::NaturalLanguageMixSession nlMixSession;
    mutable std::mutex nlPromptHistoryMutex;
    std::vector<juce::String> recentNlPrompts;
    struct NlPromptUndoState
    {
        bool valid = false;
        int mixIntent = 0;
        float unmask = 0.0f;
        float deHarsh = 0.0f;
        float saturation = 0.0f;
        float width = 0.0f;
        float vocalForward = 0.0f;
        float lowEndWeight = 0.0f;
        int studioFlavor = 0;
    };
    NlPromptUndoState lastNlPromptUndo {};
    std::atomic<bool> keyTempoPinned { false };
    std::atomic<float> pinnedBpm { 0.0f };
    std::atomic<int> pinnedKeyRoot { -1 };
    mutable std::mutex customOnnxMutex;
    juce::String customNeuralStemModelPath;
    juce::String customRoleClassifierModelPath;
    juce::String customMixRegressorModelPath;
    BatchExportPrefs batchExportPrefs {};
    aiautopan::MixSnapshotBank mixSnapshotBank;
    std::array<bool, aiautopan::kNumBands24> surgicalExcludedBands {};
    std::atomic<float> atomicRefMorphB01 { 0.0f };
    aiautopan::SolverOutput frozenSolverOut;   // v23.0 Freeze & Lock AI Mix snapshot
    bool frozenSolverValid = false;
    int freezeWarmupTicks = 0;
    int briefPauseHoldTicks = 0;
    std::array<float, aiautopan::kNumBands24> lastActiveUnmask24 {};
    float lastActiveGainDb = 0.0f;
    int autoDoctorHealedFlashTicks = 0;

    std::atomic<bool> atomicDemoExpired { false };
    std::atomic<int> atomicDemoDaysRemaining { 14 };
    bool demoModeActive = false;
    bool demoUnlockedByLicense = false;
    int demoCheckTickCounter = 0;
    int lastReportedLatencySamples = 0;
    std::atomic<int> atomicLatencySamples { 0 };

    mutable std::mutex undoMutex;
    std::vector<juce::ValueTree> undoStack;
    std::vector<juce::ValueTree> redoStack;
    juce::ValueTree guardedProposalUndoState;
    juce::ValueTree guardedProposalPostState;
    juce::ValueTree guardedProposalRedoState;
    juce::ValueTree guardedProposalPreState;
    uint32_t guardedProposalEpoch = 0;
    int64_t lastUndoSnapshotMs = 0;
    unsigned int lastUndoCoalesceKey = 0;

    // v43.0 state: Delta Listen, Lock-Free Reference A/B Player, Post-DSP True-Peak, History & Host Automation Writer
    std::atomic<bool> atomicDeltaListen { false };
    std::atomic<bool> atomicListenRef { false };
    std::atomic<bool> atomicRecordAiToHost { false };
    std::array<std::shared_ptr<const aiautopan::ReferenceAudioData>, 2> refAudioSlots {};
    std::array<std::shared_ptr<const aiautopan::ReferenceAudioData>, 3> refBankSlots {};
    std::vector<std::shared_ptr<const aiautopan::ReferenceAudioData>> retiredRefBuffers;
    std::atomic<int> activeRefSlot { -1 };
    std::atomic<int> currentRefBankSlot { 0 };
    std::atomic<bool> atomicRefChorusLoopOnly { true };
    std::atomic<float> atomicRefMatchGainLin { 1.0f };
    double currentHostSampleRate = 44100.0;
    double freeRunRefSamplePos = 0.0;
    float refCrossfadeGain = 0.0f;
    std::array<float, 12> outTpHistL {};
    std::array<float, 12> outTpHistR {};
    std::atomic<bool> atomicResetOutTp { false };
    std::atomic<float> atomicOutTruePeakLin { 0.0f };
    std::atomic<float> atomicOutMaxTruePeakLin { 0.0f };
    std::array<float, UIStateSnapshot::kHistoryPoints> lufsHistoryRing {};
    std::array<float, UIStateSnapshot::kHistoryPoints> grHistoryRing {};
    int historyTickDiv = 0;
    bool aiHostGestureActive = false;
    float lastRecordedHostPan = 0.0f;
    float lastRecordedHostGainDb = 0.0f;

    // v45.0 state: Standalone Transport Player + Threaded WAV Recorder, Background Batch Worker, Kick Sub-Waveform, Solo/Mute & Section Scene Morph
    aiautopan::StandaloneSourceExchange<aiautopan::StandaloneStreamingSource> standaloneSource;
    aiautopan::StandaloneSourceExchange<aiautopan::CodecAuditionData> codecAuditionSource;
    std::atomic<int> codecAuditionMode { 0 };
    std::atomic<double> codecAuditionHostRate { 44100.0 };
    std::atomic<bool> codecAuditionAbort { false };
    std::atomic<bool> codecAuditionFading { false };
    uint64_t codecAuditionGeneration = 0;
    double codecAuditionPosition = 0.0;
    float codecAuditionFade = 0.0f;
    float codecAuditionEncodedMix = 0.0f;
    bool codecAuditionGuardDirty = false;
    struct MasterPreviewSource
    {
        aiautopan::AutoMasterProfile profile;
        uint64_t epoch = 0;
    };
    aiautopan::StandaloneSourceExchange<MasterPreviewSource> masterPreviewSource;
    aiautopan::MasterPreviewLifecycle masterPreviewLifecycle;
    std::atomic<uint64_t> standalonePlaybackState { 0 };
    std::atomic<bool> atomicStandaloneLooping { true };
    double standaloneReadSamplePos = 0.0;
    uint64_t standaloneAudioGeneration = 0;
    std::atomic<double> standalonePositionSnapshot { 0.0 };
    std::atomic<double> atomicSeekStandalonePos01 { -1.0 };
    std::atomic<bool> standaloneBuffering { false };
    std::atomic<bool> standaloneReadError { false };
    std::atomic<bool> standaloneRecordingInterrupted { false };
    std::atomic<bool> standaloneRecordingWriteFailed { false };
    std::atomic<bool> standaloneRecordingRateChanged { false };
    std::atomic<bool> standaloneRecorderNeedsClose { false };
    std::atomic<double> standaloneHostSampleRate { 44100.0 };
    std::atomic<double> standaloneRecordingSampleRate { 0.0 };
    std::atomic_flag standaloneRecorderTransition = ATOMIC_FLAG_INIT;

    juce::TimeSliceThread wavRecorderThread { "SmartassWAVRecorder" };
    juce::SpinLock wavWriterLock;
    std::unique_ptr<juce::AudioFormatWriter::ThreadedWriter> threadedWavWriter;
    std::atomic<bool> atomicStandaloneRecording { false };

    struct BatchRenderWorker : public juce::Thread
    {
        explicit BatchRenderWorker(AIAutoPanAudioProcessor& owner) : juce::Thread("SmartassBatchRender"), proc(owner) {}
        void run() override;
        AIAutoPanAudioProcessor& proc;
        std::vector<juce::File> files;
        juce::File outFile;
        aiautopan::BatchRenderOptions options;
#if defined(AIAUTOPAN_TEST_ACCESS)
        bool simulateAllocationFailure = false;
#endif
    };
    std::unique_ptr<BatchRenderWorker> batchWorker;
    std::atomic<float> batchProgress01 { 0.0f };
    std::atomic<bool> batchCancelFlag { false };
    std::atomic<bool> batchActive { false };
    std::atomic<bool> batchFinishedFlag { false };
    mutable std::mutex batchMutex;
    aiautopan::BatchRenderResult lastBatchRenderResult {};

    float kickSubLpState = 0.0f;
    int kickWaveDecim = 0;
    int kickWaveWrite = 0;
    std::array<float, 64> localKickWaveRing {};
    std::array<std::atomic<float>, 64> atomicLocalKickWave {};

    std::atomic<bool> atomicLocalSolo { false };
    std::atomic<bool> atomicLocalMute { false };
    std::atomic<bool> atomicAudibleBySoloMute { true };
    float soloMuteGainSmoothed = 1.0f;

    using SectionTrimSlot = aiautopan::SectionTrim;
    struct SectionRenderSnapshot
    {
        aiautopan::SectionTimeline timeline;
        std::array<SectionTrimSlot, 3> slots {};
        aiautopan::SectionTargetBase base;
        int fallbackScene = 0;
    };
    bool publishSectionRenderSnapshot(std::shared_ptr<const SectionRenderSnapshot> snapshot, uint64_t expectedRevision,
                                      uint64_t expectedControlRevision);
    void refreshSectionRenderTrims();
    mutable std::mutex sectionTrimMutex;
    std::array<SectionTrimSlot, 3> sectionTrimSlots {}; // 0=Drop, 1=Breakdown, 2=Buildup
    int activeSectionSlotIdx = 0;
    int sectionCandidateIdx = 0;
    int sectionHoldTicks = 0;
    SectionTrimSlot morphedSectionTrim {};
    bool sectionMorphWasEnabled = false;
    bool sectionMorphFadingOut = false;
    mutable std::mutex sectionRenderPublishMutex;
    std::mutex sectionRestoreMutex;
    std::atomic<uint64_t> sectionRestoreRevision { 0 };
    std::atomic<uint64_t> sectionControlRevision { 0 };
    std::atomic<bool> sectionRenderReady { false };
    std::shared_ptr<const SectionRenderSnapshot> currentSectionRenderSnapshot;
    aiautopan::StandaloneSourceExchange<SectionRenderSnapshot> sectionRenderSource;
    std::optional<SectionRenderSnapshot> offlineSectionRenderSnapshot;
    SectionTrimSlot audioSectionTrim {};
    bool audioSectionActive = false;
    bool audioSectionWasOffline = false;
    bool audioSectionHasExpectedSamples = false;
    uint64_t audioSectionRestoreRevision = 0;
    int64_t audioSectionExpectedSamples = 0;
    double audioSectionExpectedPpq = 0.0;
    double audioSectionPreviousPpq = 0.0;

    // v49.0: High-track-count IPC/solver cadence scaling (preserves 25 Hz timing while keeping 100-track sessions fast)
    uint32_t highTrackSyncTickDiv = 0;
    int lastKnownLinkedCount = 0;
    std::vector<aiautopan::MixTrackSnapshot> cachedAllTracks;
    aiautopan::MasterConductorState cachedMasterState {};
    aiautopan::SolverOutput cachedSolverOut {};
    bool hasCachedSolveState = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(AIAutoPanAudioProcessor)
};
