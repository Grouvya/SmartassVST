#include <juce_gui_extra/juce_gui_extra.h>
#include "../Source/PluginProcessor.h"
#include "../Source/PluginEditor.h"
#include "../Source/DSP/LiveAbLoudness.h"
#include "../Source/ActionMenuSearch.h"
#include "../Source/AI/MatchedRenderExport.h"
#include <filesystem>
#include <iostream>
#include <thread>
#if defined(_WIN32)
  #if defined(_MSC_VER)
    // This test executable keeps many processor fixtures on its main stack.
    #pragma comment(linker, "/STACK:8388608")
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#endif

struct AIAutoPanTestAccess
{
    static void applyDirective(AIAutoPanAudioProcessor& processor, const aiautopan::SharedTrackDirective& directive)
    {
        processor.applyMasterDirective(directive);
    }
    static aiautopan::DirectiveReceipt applyDirectiveReceipt(
        AIAutoPanAudioProcessor& processor, const aiautopan::SharedTrackDirective& directive)
    {
        return processor.applyMasterDirective(directive);
    }
    static bool stage(AIAutoPanAudioProcessor& processor, const aiautopan::MixTrackSnapshot& track,
                      const aiautopan::SolverSettings& settings)
    {
        return processor.publishWholeSongDirectives({ track }, settings, true);
    }
    static bool stageTracks(AIAutoPanAudioProcessor& processor,
                            const std::vector<aiautopan::MixTrackSnapshot>& tracks)
    {
        return processor.publishWholeSongDirectives(tracks, {}, true);
    }
    static uint64_t instanceId(const AIAutoPanAudioProcessor& processor) { return processor.instanceId; }
    static void tick(AIAutoPanAudioProcessor& processor) { processor.timerCallback(); }
    static bool sendStaged(AIAutoPanAudioProcessor& processor)
    {
        auto directives = processor.pendingWholeSongDirectives;
        return processor.applyWholeSongDirectives(directives, processor.pendingWholeSongSummary, false);
    }
    static bool supersede(AIAutoPanAudioProcessor& processor, uint64_t target)
    {
        aiautopan::SharedTrackDirective directive;
        directive.targetInstanceId = target;
        directive.valid = 1;
        return processor.mixBus.publishPerTrackDirectives({ directive });
    }
    static void saveUndo(AIAutoPanAudioProcessor& processor) { processor.pushLocalUndoSnapshot(); }
    static void remoteCommand(AIAutoPanAudioProcessor& processor, const aiautopan::RemoteTrackCommand& command)
    {
        processor.applyRemoteTrackCommand(command);
    }
    static void keepUndoCoalescingWindowOpen(AIAutoPanAudioProcessor& processor)
    {
        processor.lastUndoSnapshotMs = static_cast<int64_t>(juce::Time::getMillisecondCounterHiRes());
    }
    static void redoLocal(AIAutoPanAudioProcessor& processor) { processor.performLocalRedo(); }
    static bool localSolo(const AIAutoPanAudioProcessor& processor) { return processor.atomicLocalSolo.load(); }
    static bool localMute(const AIAutoPanAudioProcessor& processor) { return processor.atomicLocalMute.load(); }
    static void setStagedTargets(AIAutoPanAudioProcessor& processor)
    {
        processor.pendingWholeSongDirectives[0].assignedGainDb = 9.0f;
        processor.pendingWholeSongDirectives[0].assignedPan = 0.9f;
        processor.pendingWholeSongDirectives[0].assignedCompRatio = 8.0f;
        processor.pendingWholeSongDirectives[0].assignedEq6Db[0] = 9.0f;
    }
    static void setStagedSections(AIAutoPanAudioProcessor& processor)
    {
        auto& directive = processor.pendingWholeSongDirectives[0];
        directive.staticMixLock = 0;
        directive.hasSectionAutomation = 1;
        directive.sectionGainTrimDb[0] = 1.5f;
        directive.sectionEq6TrimDb[0][0] = -1.0f;
        processor.pendingWholeSongBaseDirectives[0].staticMixLock = 0;
        processor.pendingWholeSongBaseDirectives[0].hasSectionAutomation = 1;
    }
    static void setStagedPeak(AIAutoPanAudioProcessor& processor, float peak, float gain)
    {
        processor.pendingWholeSongSummary[0].maxTruePeakDbTp = peak;
        processor.pendingWholeSongDirectives[0].assignedGainDb = gain;
    }
    static void setLoop(AIAutoPanAudioProcessor& processor, double start, double end, bool valid)
    {
        processor.hostLoopRevision.fetch_add(1);
        processor.hostLoopStart.store(start);
        processor.hostLoopEnd.store(end);
        processor.hostLoopValid.store(valid);
        processor.hostLoopRevision.fetch_add(1);
        processor.atomicHostBpm.store(120.0);
    }
    static bool listening(const AIAutoPanAudioProcessor& processor) { return processor.masterListeningActive; }
    static float directedGain(const AIAutoPanAudioProcessor& processor) { return processor.masterDirectedGainDb; }
    static float directedPan(const AIAutoPanAudioProcessor& processor) { return processor.atomicTargetPan.load(); }
    static float directedEq(const AIAutoPanAudioProcessor& processor) { return processor.masterDirectedEq6Db[0]; }
    static float directedComp(const AIAutoPanAudioProcessor& processor) { return processor.masterDirectedCompRatio; }
    static float sectionGain(const AIAutoPanAudioProcessor& processor) { return processor.sectionTrimSlots[0].gainTrimDb; }
    static float sectionEq(const AIAutoPanAudioProcessor& processor) { return processor.sectionTrimSlots[0].eq6Db[0]; }
    static float sectionComp(const AIAutoPanAudioProcessor& processor) { return processor.sectionTrimSlots[0].compThreshTrimDb; }
    static void setSectionTransitionFixture(AIAutoPanAudioProcessor& processor)
    {
        processor.atomicUserEq6OffsetDb[0].store(2.0f);
        for (auto& slot : processor.sectionTrimSlots)
        {
            slot.eq6Db[0] = -2.0f;
            slot.gainTrimDb = 2.0f;
            slot.compThreshTrimDb = -2.0f;
            slot.tailScale = 0.6f;
        }
    }
    static float morphedSectionEq(const AIAutoPanAudioProcessor& processor) { return processor.morphedSectionTrim.eq6Db[0]; }
    static float morphedSectionGain(const AIAutoPanAudioProcessor& processor) { return processor.morphedSectionTrim.gainTrimDb; }
    static bool sectionFadingOut(const AIAutoPanAudioProcessor& processor) { return processor.sectionMorphFadingOut; }
    static bool submitSectionEditor(AIAutoPanAudioProcessorEditor& editor,
                                    const AIAutoPanAudioProcessor::PendingMixTrackChoice& choice)
    {
        auto& overlay = editor.mixReviewOverlay;
        overlay.setBounds(0, 0, 600, 600);
        overlay.setVisible(true);
        overlay.refresh();
        if (overlay.previewMasterButton.getBounds().intersects(overlay.editSectionButton.getBounds())
            || overlay.editSectionButton.getBounds().intersects(overlay.trackProfileButton.getBounds())
            || overlay.trackProfileButton.getBounds().intersects(overlay.trackStrengthButton.getBounds())
            || overlay.trackStrengthButton.getBounds().intersects(overlay.extendAnalysisButton.getBounds()))
            return false;
        overlay.openSectionEditor(choice, 0);
        if (!overlay.sectionEditor)
            return false;
        auto* gain = overlay.sectionEditor->getTextEditor("gain");
        auto* time = overlay.sectionEditor->getTextEditor("time");
        if (gain == nullptr || time == nullptr)
            return false;
        gain->setText("1.25");
        time->setText("900");
        overlay.sectionEditor->exitModalState(1);
        return true;
    }
    static void setDiagnosticsFixture(AIAutoPanAudioProcessor& processor)
    {
        std::lock_guard<std::mutex> lock(processor.uiMutex);
        auto& snapshot = processor.latestUIState;
        snapshot.masterBusMode = true;
        snapshot.autoMixHasCachedSong = true;
        snapshot.analysisFreshness = "Observed snapshots only; routing and other changes may not be detected.";
        aiautopan::MixTrackSnapshot track;
        track.trackName = "Protected track";
        track.channelFeaturesMask = aiautopan::kTrackBlocksMasterDirectives;
        track.liveTargetPins = aiautopan::pinGain;
        snapshot.allTracks = { track };
    }
    static bool hasDirectedEq(const AIAutoPanAudioProcessor& processor)
    {
        return processor.hasMasterDirectedEqComp || processor.hasMasterDirectedEqOnly;
    }
    static bool hasDirectedComp(const AIAutoPanAudioProcessor& processor)
    {
        return processor.hasMasterDirectedEqComp || processor.hasMasterDirectedCompOnly;
    }
    static void setFrozenValid(AIAutoPanAudioProcessor& processor) { processor.frozenSolverValid = true; }
    static bool frozenValid(const AIAutoPanAudioProcessor& processor) { return processor.frozenSolverValid; }
    static void enableMasterAb(AIAutoPanAudioProcessor& processor)
    {
        processor.atomicMasterBusMode.store(true);
        processor.hasAutoMixAbSnapshots = true;
        processor.atomicAutoMixAbShowingPre.store(true);
    }
    static void switchLiveAbSide(AIAutoPanAudioProcessor& processor)
    {
        processor.atomicAutoMixAbShowingPre.store(false);
    }
    static void setLiveAbSide(AIAutoPanAudioProcessor& processor, bool pre)
    {
        processor.atomicAutoMixAbShowingPre.store(pre);
    }
    static void stageMasterPreview(AIAutoPanAudioProcessor& processor, float inputTrim)
    {
        processor.atomicMasterBusMode.store(true);
        processor.pendingWholeSongReviewAvailable = true;
        processor.hasPendingAutoMasterProfile = true;
        processor.pendingAutoMasterProfile.valid = true;
        processor.pendingAutoMasterProfile.inputTrimDb = inputTrim;
    }
    static float masterInputTrim(const AIAutoPanAudioProcessor& processor)
    {
        return processor.panProcessor.testMasterInputTrim();
    }
    static bool masterActive(const AIAutoPanAudioProcessor& processor)
    {
        return processor.panProcessor.testMasterActive();
    }
    static float masterMix(const AIAutoPanAudioProcessor& processor)
    {
        return processor.panProcessor.testMasterMix();
    }
    static void setPreviewServo(AIAutoPanAudioProcessor& processor, float preview, float normal)
    {
        processor.atomicAmLufsServoDb.store(normal);
        processor.atomicPreviewLufsServoDb.store(preview);
        processor.atomicPreviewServoEpoch.store(processor.masterPreviewLifecycle.activeEpoch());
    }
    static float masterServo(const AIAutoPanAudioProcessor& processor)
    {
        return processor.panProcessor.testMasterServo();
    }
    static void setLiveTargets(AIAutoPanAudioProcessor& processor, float gain, float pan, float eq, float ratio)
    {
        processor.getAPVTS().getParameter("mode")->setValueNotifyingHost(1.0f);
        auto* p = processor.getAPVTS().getParameter("manualPan");
        p->setValueNotifyingHost(p->convertTo0to1(pan));
        processor.atomicAutoGainDb.store(gain);
        processor.atomicAiEq6Db[0].store(eq);
        processor.atomicAiCompRatio.store(ratio);
    }
    static bool dspTargetsMatch(const AIAutoPanAudioProcessor& processor, float gain, float pan, float eq, float ratio)
    {
        return std::abs(processor.panProcessor.testGainTarget() - std::pow(10.0f, gain / 20.0f)) < 0.0001f
            && std::abs(processor.panProcessor.testPanTarget() - pan) < 0.001f
            && std::abs(processor.panProcessor.testEqBand(0) - eq) < 0.15f
            && std::abs(processor.panProcessor.testCompRatio() - ratio) < 0.001f;
    }
    static void addAnalysisFrames(AIAutoPanAudioProcessor& processor, int count, int section)
    {
        if (processor.songTrackAccums.empty())
        {
            AIAutoPanAudioProcessor::TrackSongAccumulator track;
            track.accum.instanceId = 42;
            track.accum.trackName = "Test track";
            processor.songTrackAccums.push_back(track);
        }
        auto& track = processor.songTrackAccums.front();
        track.activeFrames += count;
        track.accum.rmsLinear += 0.1f * count;
        track.peakRmsLinear = 0.1f;
        track.accum.centroidNorm += 0.4f * count;
        track.accum.flatness += 0.2f * count;
        track.accum.transientRatio += 0.2f * count;
        track.accum.stereoCorrelation += 0.8f * count;
        track.accum.shortTermLufs += -20.0f * count;
        for (auto& band : track.accum.bandEnergies) band += 0.125f * count;
        for (auto& band : track.accum.bands24) band += 0.2f * count;
        const auto role = static_cast<size_t>(aiautopan::InstrumentRole::VocalLead);
        track.roleVotes[role] += count;
        track.roleConfidenceSums[role] += 0.9 * count;
        track.sectionFrames[static_cast<size_t>(section)] += count;
        track.sectionRmsSum[static_cast<size_t>(section)] += 0.1f * count;
        for (auto& band : track.sectionBands24Sum[static_cast<size_t>(section)])
            band += 0.2f * count;
    }
};

int main(int argc, char* argv[])
{
    juce::ScopedJuceInitialiser_GUI guiInit;

    if (argc > 1 && juce::String(argv[1]) == "--verify-live-target-pins")
    {
        auto original = std::make_unique<AIAutoPanAudioProcessor>();
        original->prepareToPlay(48000.0, 256);
        AIAutoPanTestAccess::setLiveTargets(*original, -4.0f, 0.6f, 1.5f, 3.0f);
        for (auto pin : { aiautopan::pinGain, aiautopan::pinPan, aiautopan::pinEq, aiautopan::pinCompressor })
            if (!original->setLiveTargetPin(pin, true))
                return 1;
        if (!original->blocksSyncedAutoMixAb())
            return 1;
        juce::MemoryBlock state;
        original->getStateInformation(state);
        auto invalidXml = juce::AudioProcessor::getXmlFromBinary(state.getData(), static_cast<int>(state.getSize()));
        if (!invalidXml)
            return 1;
        invalidXml->setAttribute("pinnedGainDb", "--5");
        juce::MemoryBlock invalidState;
        juce::AudioProcessor::copyXmlToBinary(*invalidXml, invalidState);
        auto invalid = std::make_unique<AIAutoPanAudioProcessor>();
        invalid->setStateInformation(invalidState.getData(), static_cast<int>(invalidState.getSize()));
        if (!invalid->hasInvalidLivePinState()
            || (invalid->getLiveTargetPins() & aiautopan::pinGain) != 0
            || (invalid->getLiveTargetPins() & aiautopan::pinPan) == 0)
            return 1;
        invalidXml->setAttribute("liveTargetPins", "3garbage");
        juce::AudioProcessor::copyXmlToBinary(*invalidXml, invalidState);
        invalid->setStateInformation(invalidState.getData(), static_cast<int>(invalidState.getSize()));
        if (!invalid->hasInvalidLivePinState() || invalid->getLiveTargetPins() != 0)
            return 1;
        auto restored = std::make_unique<AIAutoPanAudioProcessor>();
        restored->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
        restored->prepareToPlay(48000.0, 256);
        if (restored->hasInvalidLivePinState() || restored->getLiveTargetPins() != aiautopan::allLiveTargetPins)
            return 1;
        AIAutoPanTestAccess::setLiveTargets(*restored, 4.0f, -0.6f, -2.0f, 5.0f);
        juce::AudioBuffer<float> buffer(2, 256);
        juce::MidiBuffer midi;
        for (int block = 0; block < 100; ++block)
        {
            buffer.clear();
            restored->processBlock(buffer, midi);
        }
        if (!AIAutoPanTestAccess::dspTargetsMatch(*restored, -4.0f, 0.6f, 1.5f, 3.0f))
            return 1;
        for (auto pin : { aiautopan::pinGain, aiautopan::pinPan, aiautopan::pinEq, aiautopan::pinCompressor })
            if (!restored->setLiveTargetPin(pin, false))
                return 1;
        for (int block = 0; block < 100; ++block)
        {
            buffer.clear();
            restored->processBlock(buffer, midi);
        }
        if (restored->blocksSyncedAutoMixAb()
            || !AIAutoPanTestAccess::dspTargetsMatch(*restored, 4.0f, -0.6f, -2.0f, 5.0f))
            return 1;
        aiautopan::MixTrackSnapshot track;
        track.instanceId = 42;
        track.trackName = "Pinned track";
        track.role = aiautopan::InstrumentRole::VocalLead;
        track.roleConfidence = 0.9f;
        track.isActive = true;
        track.rmsLinear = 0.1f;
        track.rmsDb = -20.0f;
        track.bandEnergies.fill(0.125f);
        track.bands24.fill(0.2f);
        track.channelFeaturesMask = aiautopan::kTrackPinsLiveTargets;
        if (!AIAutoPanTestAccess::stage(*restored, track, {}))
            return 1;
        const auto choices = restored->getPendingWholeSongTrackChoices();
        if (choices.size() != 1 || !choices[0].pinsLiveTargets
            || !choices[0].evidenceSummary.contains("Evidence unavailable")
            || !restored->getPendingWholeSongReviewText(true).contains("LIVE TARGET PINS ACTIVE"))
            return 1;
        return 0;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-master-preview")
    {
        aiautopan::MasterPreviewLifecycle lifecycle;
        const auto staleCandidate = lifecycle.prepareStart();
        lifecycle.beginRestore();
        if (lifecycle.canStart())
            return 1;
        lifecycle.endRestore();
        if (lifecycle.commit(staleCandidate) || lifecycle.isActive())
            return 1;
        const auto candidateDuringRestore = lifecycle.prepareStart();
        lifecycle.beginRestore();
        if (lifecycle.commit(candidateDuringRestore) || lifecycle.isActive())
            return 1;
        lifecycle.endRestore();
        const auto freshCandidate = lifecycle.prepareStart();
        if (!lifecycle.commit(freshCandidate) || !lifecycle.isActive())
            return 1;
        lifecycle.beginRestore();
        if (lifecycle.isActive())
            return 1;
        lifecycle.endRestore();
        if (lifecycle.isActive())
            return 1;

        auto processor = std::make_unique<AIAutoPanAudioProcessor>();
        processor->prepareToPlay(48000.0, 256);
        if (processor->beginPendingMasterPreview())
            return 1;
        AIAutoPanTestAccess::stageMasterPreview(*processor, -3.0f);
        auto* enabled = processor->getAPVTS().getParameter("autoMasterEnabled");
        enabled->setValueNotifyingHost(0.0f);
        if (processor->beginPendingMasterPreview())
            return 1;
        enabled->setValueNotifyingHost(1.0f);
        auto* bypass = processor->getAPVTS().getParameter("aiBypass");
        bypass->setValueNotifyingHost(1.0f);
        if (processor->beginPendingMasterPreview())
            return 1;
        bypass->setValueNotifyingHost(0.0f);
        auto* amount = processor->getAPVTS().getParameter("autoMasterAmount");
        amount->setValueNotifyingHost(amount->convertTo0to1(100.0f));
        juce::AudioBuffer<float> audio(2, 256);
        juce::MidiBuffer midi;
        auto processTone = [&]() {
            for (int i = 0; i < audio.getNumSamples(); ++i)
                audio.setSample(0, i, 0.1f * std::sin(i * juce::MathConstants<float>::twoPi / 32.0f));
            audio.copyFrom(1, 0, audio, 0, 0, audio.getNumSamples());
            processor->processBlock(audio, midi);
            return audio.getRMSLevel(0, 0, audio.getNumSamples());
        };
        float baseline = 0.0f;
        for (int i = 0; i < 128; ++i)
            baseline = processTone();
        juce::MemoryBlock before, during;
        processor->getStateInformation(before);
        if (!processor->beginPendingMasterPreview() || !processor->isPendingMasterPreviewActive())
            return 1;
        processor->getStateInformation(during);
        if (before != during)
            return 1;
        AIAutoPanTestAccess::setPreviewServo(*processor, 1.0f, -1.0f);
        audio.clear();
        processor->processBlock(audio, midi);
        if (!AIAutoPanTestAccess::masterActive(*processor)
            || std::abs(AIAutoPanTestAccess::masterInputTrim(*processor) - std::pow(10.0f, -3.0f / 20.0f)) > 1.0e-5f
            || std::abs(AIAutoPanTestAccess::masterServo(*processor) - std::pow(10.0f, 1.0f / 20.0f)) > 1.0e-5f)
            return 1;
        for (int i = 0; i < 8; ++i)
        {
            audio.clear();
            processor->processBlock(audio, midi);
        }
        if (AIAutoPanTestAccess::masterMix(*processor) < 0.99f)
            return 1;
        float preview = 0.0f;
        for (int i = 0; i < 128; ++i)
            preview = processTone();
        if (!(baseline > 0.001f) || std::abs(preview - baseline) < baseline * 0.01f)
            return 1;
        processor->stopPendingMasterPreview();
        processor->processBlock(audio, midi);
        if (AIAutoPanTestAccess::masterActive(*processor) || processor->isPendingMasterPreviewActive()
            || std::abs(AIAutoPanTestAccess::masterServo(*processor) - std::pow(10.0f, -1.0f / 20.0f)) > 1.0e-5f)
            return 1;
        if (!processor->beginPendingMasterPreview())
            return 1;
        processor->processBlock(audio, midi);
        if (std::abs(AIAutoPanTestAccess::masterServo(*processor) - 1.0f) > 1.0e-5f)
            return 1;
        bypass->setValueNotifyingHost(1.0f);
        processor->processBlock(audio, midi);
        if (processor->isPendingMasterPreviewActive())
            return 1;
        bypass->setValueNotifyingHost(0.0f);
        if (!processor->beginPendingMasterPreview())
            return 1;
        processor->processBlockBypassed(audio, midi);
        if (processor->isPendingMasterPreviewActive() || !processor->beginPendingMasterPreview())
            return 1;
        processor->setNonRealtime(true);
        processor->processBlock(audio, midi);
        if (processor->isPendingMasterPreviewActive() || AIAutoPanTestAccess::masterActive(*processor))
            return 1;
        processor->setNonRealtime(false);
        if (!processor->beginPendingMasterPreview())
            return 1;
        processor->setStateInformation(before.getData(), static_cast<int>(before.getSize()));
        if (processor->isPendingMasterPreviewActive() || !processor->beginPendingMasterPreview())
            return 1;
        processor->discardPendingWholeSongMix();
        return processor->isPendingMasterPreviewActive() || processor->beginPendingMasterPreview() ? 1 : 0;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-live-ab-loudness")
    {
        aiautopan::LiveAbLoudness match;
        match.prepare(48000.0);
        auto capture = [&](bool pre, float amplitude, int64_t start = 0, bool hasPosition = false,
                           int jumpBlock = -1, int settingsChangeBlock = -1, bool observeSettings = true) {
            if (!match.start(pre))
                return false;
            for (int block = 0; block < 400; ++block)
            {
                float left[480], right[480];
                for (int i = 0; i < 480; ++i)
                    left[i] = right[i] = amplitude * std::sin((block * 480 + i) * 0.1f);
                if (observeSettings)
                    match.observeSettings(pre, static_cast<uint64_t>(pre ? 11 : 22)
                                          + (settingsChangeBlock >= 0 && block >= settingsChangeBlock ? 1 : 0));
                match.beforeGuards(left, right, 480, pre, true);
                const int64_t position = start + static_cast<int64_t>(block) * 480
                    + (jumpBlock >= 0 && block >= jumpBlock ? 48000 : 0);
                match.afterGuards(left, right, 480, position, hasPosition);
            }
            if (!match.finish())
                return false;
            float left[1] {}, right[1] {};
            match.beforeGuards(left, right, 1, pre, true);
            return match.takeError() == aiautopan::LiveAbLoudness::Error::None;
        };
        using Passage = aiautopan::LiveAbLoudness::PassageComparison;
        using Settings = aiautopan::LiveAbLoudness::SettingsComparison;
        if (match.comparePassages() != Passage::NotMeasured
            || !capture(true, 0.1f, 96000, true) || !capture(false, 0.2f, 96000, true)
            || match.comparePassages() != Passage::Similar
            || match.compareSettings() != Settings::NoChangeObserved)
            return 1;
        match.observeSettings(false, 23);
        if (match.compareSettings() != Settings::Changed
            || !capture(false, 0.2f, 96000, true, -1, 200)
            || match.compareSettings() != Settings::Changed
            || !capture(false, 0.2f, 96000, true, -1, -1, false)
            || match.compareSettings() != Settings::Unavailable
            || !capture(true, 0.1f, std::numeric_limits<int64_t>::min() + 100, true)
            || !capture(false, 0.2f, std::numeric_limits<int64_t>::max() - 192100, true)
            || match.comparePassages() != Passage::Different
            || !capture(false, 0.2f, 192000, true) || match.comparePassages() != Passage::Different
            || !capture(false, 0.2f, 96000, true, 200) || match.comparePassages() != Passage::Discontinuous
            || !capture(false, 0.2f) || match.comparePassages() != Passage::Unavailable)
            return 1;
        float pre = 0.0f, post = 0.0f;
        if (!match.getMeasurement(true, pre) || !match.getMeasurement(false, post)
            || std::abs((post - pre) - 6.0206f) > 0.1f || !match.setEnabled(true))
            return 1;
        float left[480], right[480];
        for (int block = 0; block < 100; ++block)
        {
            std::fill(std::begin(left), std::end(left), 1.0f);
            std::fill(std::begin(right), std::end(right), 1.0f);
            match.beforeGuards(left, right, 480, false, true);
        }
        if (std::abs(left[479] - 0.5f) > 0.01f)
            return 1;
        left[0] = right[0] = 1.0f;
        match.beforeGuards(left, right, 1, false, false);
        if (left[0] != 1.0f || !match.start(true))
            return 1;
        left[0] = right[0] = 1.0f;
        match.beforeGuards(left, right, 1, false, true);
        if (match.takeError() != aiautopan::LiveAbLoudness::Error::Interrupted)
            return 1;
        match.clear();
        if (match.getMeasurement(false, post) || match.setEnabled(true) || !match.start(true))
            return 1;
        std::fill(std::begin(left), std::end(left), 0.0f);
        std::fill(std::begin(right), std::end(right), 0.0f);
        for (int block = 0; block < 400; ++block)
        {
            match.beforeGuards(left, right, 480, true, true);
            match.afterGuards(left, right, 480);
        }
        if (!match.finish())
            return 1;
        match.beforeGuards(left, right, 1, true, true);
        if (match.takeError() != aiautopan::LiveAbLoudness::Error::InsufficientAudio)
            return 1;
        if (!match.start(true))
            return 1;
        for (int block = 0; block < 400; ++block)
        {
            for (int i = 0; i < 480; ++i)
                left[i] = right[i] = block < 100 ? 0.1f * std::sin((block * 480 + i) * 0.1f) : 0.0f;
            match.beforeGuards(left, right, 480, true, true);
            match.afterGuards(left, right, 480);
        }
        if (!match.finish())
            return 1;
        match.beforeGuards(left, right, 1, true, true);
        if (match.takeError() != aiautopan::LiveAbLoudness::Error::InsufficientAudio)
            return 1;
        if (!capture(true, 0.02f) || !capture(false, 0.2f)
            || match.canEnable() || match.setEnabled(true))
            return 1;
        match.prepare(44100.0);
        if (match.getMeasurement(true, pre) || match.isEnabled() || !match.start(true))
            return 1;
        left[0] = right[0] = 0.1f;
        match.beforeGuards(left, right, 1, true, true);
        left[0] = std::numeric_limits<float>::quiet_NaN();
        match.afterGuards(left, right, 1);
        if (match.takeError() != aiautopan::LiveAbLoudness::Error::Interrupted || !match.start(true))
            return 1;
        left[0] = right[0] = 0.1f;
        match.beforeGuards(left, right, 1, true, false);
        if (match.takeError() != aiautopan::LiveAbLoudness::Error::Interrupted)
            return 1;
        auto processor = std::make_unique<AIAutoPanAudioProcessor>();
        processor->prepareToPlay(48000.0, 256);
        if (processor->beginLiveAbCapture())
            return 1;
        AIAutoPanTestAccess::enableMasterAb(*processor);
        if (!processor->beginLiveAbCapture())
            return 1;
        juce::AudioBuffer<float> audio(2, 256);
        juce::MidiBuffer midi;
        audio.clear();
        processor->processBlock(audio, midi);
        if (processor->getLiveAbCaptureState() != aiautopan::LiveAbLoudness::State::Capturing)
            return 1;
        AIAutoPanTestAccess::switchLiveAbSide(*processor);
        audio.clear();
        processor->processBlock(audio, midi);
        if (processor->takeLiveAbCaptureError() != aiautopan::LiveAbLoudness::Error::Interrupted
            || !processor->beginLiveAbCapture())
            return 1;
        processor->processBlockBypassed(audio, midi);
        if (processor->takeLiveAbCaptureError() != aiautopan::LiveAbLoudness::Error::Interrupted
            || !processor->beginLiveAbCapture())
            return 1;
        processor->setNonRealtime(true);
        processor->processBlock(audio, midi);
        if (processor->takeLiveAbCaptureError() != aiautopan::LiveAbLoudness::Error::Interrupted)
            return 1;
        processor->setNonRealtime(false);
        struct TestPlayHead final : juce::AudioPlayHead
        {
            juce::Optional<PositionInfo> getPosition() const override { return position; }
            PositionInfo position;
        } playHead;
        playHead.position.setIsPlaying(true);
        processor->setPlayHead(&playHead);
        auto captureProcessor = [&](bool side, int64_t start) {
            AIAutoPanTestAccess::setLiveAbSide(*processor, side);
            if (!processor->beginLiveAbCapture())
                return false;
            for (int block = 0; block < 640; ++block)
            {
                playHead.position.setTimeInSamples(start + static_cast<int64_t>(block) * 256);
                for (int i = 0; i < 256; ++i)
                    audio.setSample(0, i, 0.1f * std::sin((block * 256 + i) * 0.1f));
                audio.copyFrom(1, 0, audio, 0, 0, 256);
                processor->processBlock(audio, midi);
            }
            if (!processor->finishLiveAbCapture())
                return false;
            playHead.position.setTimeInSamples(start + 640 * 256);
            processor->processBlock(audio, midi);
            return processor->takeLiveAbCaptureError() == aiautopan::LiveAbLoudness::Error::None;
        };
        if (!captureProcessor(true, 0) || !captureProcessor(false, 480000)
            || processor->getLiveAbPassageComparison() != Passage::Different
            || processor->getLiveAbSettingsComparison() != Settings::NoChangeObserved)
            return 1;
        auto* manualPan = processor->getAPVTS().getParameter("manualPan");
        manualPan->setValueNotifyingHost(manualPan->convertTo0to1(0.5f));
        playHead.position.setTimeInSamples(480000 + 641 * 256);
        processor->processBlock(audio, midi);
        processor->setPlayHead(nullptr);
        return processor->getLiveAbSettingsComparison() == Settings::Changed ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-true-peak-limiter")
    {
        constexpr float ceilings[] { 1.0f, 0.89125094f, 0.70794576f, 0.50118721f };
        for (int preset = 1; preset <= 3; ++preset)
        {
            aiautopan::TruePeakLimiter limiter;
            limiter.reset();
            float quietL[64], quietR[64];
            for (int i = 0; i < 64; ++i)
                quietL[i] = quietR[i] = 0.1f * std::sin(i * 0.1f);
            limiter.process(quietL, quietR, 64, preset);
            for (int i = aiautopan::TruePeakLimiter::latencySamples; i < 64; ++i)
                if (std::abs(quietL[i] - 0.1f * std::sin((i - aiautopan::TruePeakLimiter::latencySamples) * 0.1f)) > 1.0e-6f)
                    return 1;
            limiter.reset();
            std::array<float, 12> historyL {}, historyR {};
            uint32_t random = 0x12345678u;
            for (int block = 0; block < 100; ++block)
            {
                constexpr int count = 37;
                float left[count], right[count];
                for (int i = 0; i < count; ++i)
                {
                    random = random * 1664525u + 1013904223u;
                    const float noise = static_cast<float>(static_cast<int>(random >> 16) - 32768) / 16384.0f;
                    left[i] = block % 2 == 0 ? 1.8f * std::sin((block * count + i) * 2.8f) : noise;
                    right[i] = -0.5f * left[i];
                }
                if (limiter.process(left, right, count, preset))
                    return 1;
                for (int i = 0; i < count; ++i)
                {
                    std::rotate(historyL.begin(), historyL.begin() + 1, historyL.end());
                    std::rotate(historyR.begin(), historyR.begin() + 1, historyR.end());
                    historyL.back() = left[i];
                    historyR.back() = right[i];
                    if (std::abs(right[i] + 0.5f * left[i]) > 1.0e-6f
                        || aiautopan::SpectralAnalyzer::ituTruePeak4x(historyL) > ceilings[preset] + 1.0e-5f
                        || aiautopan::SpectralAnalyzer::ituTruePeak4x(historyR) > ceilings[preset] + 1.0e-5f)
                        return 1;
                }
            }
            float left[] { std::numeric_limits<float>::quiet_NaN() };
            float right[] { std::numeric_limits<float>::infinity() };
            if (!limiter.process(left, right, 1, preset))
                return 1;
        }

        auto processor = std::make_unique<AIAutoPanAudioProcessor>();
        processor->prepareToPlay(48000.0, 256);
        juce::AudioBuffer<float> audio(2, 256);
        juce::MidiBuffer midi;
        audio.clear();
        processor->processBlock(audio, midi);
        const int baseLatency = processor->getLatencySamples();
        processor->setTruePeakLimiterPreset(2);
        audio.clear();
        processor->processBlock(audio, midi);
        if (processor->getLatencySamples() != baseLatency + aiautopan::TruePeakLimiter::latencySamples)
            return 1;
        juce::MemoryBlock state;
        processor->getStateInformation(state);
        auto restored = std::make_unique<AIAutoPanAudioProcessor>();
        restored->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
        if (restored->getTruePeakLimiterPreset() != 2)
            return 1;
        restored->prepareToPlay(48000.0, 256);
        audio.clear();
        restored->processBlock(audio, midi);
        const int latency = restored->getLatencySamples();
        audio.clear();
        audio.setSample(0, 0, 0.5f);
        audio.setSample(1, 0, 0.25f);
        restored->processBlockBypassed(audio, midi);
        if (latency >= audio.getNumSamples() || audio.getSample(0, latency) <= 0.0f
            || std::abs(audio.getSample(0, latency - 1)) > 1.0e-7f)
            return 1;
        processor->setTruePeakLimiterPreset(0);
        audio.clear();
        processor->processBlock(audio, midi);
        return processor->getLatencySamples() == baseLatency ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-bypass-latency")
    {
        auto processor = std::make_unique<AIAutoPanAudioProcessor>();
        processor->prepareToPlay(48000.0, 256);
        juce::MidiBuffer midi;
        juce::AudioBuffer<float> input(2, 32);
        input.clear();
        input.setSample(0, 31, 0.5f);
        input.setSample(1, 31, -0.25f);
        processor->processBlock(input, midi);
        const int latency = processor->getLatencySamples();
        if (latency <= 0 || latency >= 256)
            return 1;
        juce::AudioBuffer<float> bypassed(2, 256);
        bypassed.clear();
        processor->processBlockBypassed(bypassed, midi);
        for (int i = 0; i < bypassed.getNumSamples(); ++i)
        {
            const float expectedL = i == latency - 1 ? 0.5f : 0.0f;
            const float expectedR = i == latency - 1 ? -0.25f : 0.0f;
            if (bypassed.getSample(0, i) != expectedL || bypassed.getSample(1, i) != expectedR)
                return 1;
        }
        return 0;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-extend-analysis")
    {
        auto processor = std::make_unique<AIAutoPanAudioProcessor>();
        if (processor->canExtendPlayedAnalysis() || processor->beginExtendPlayedAnalysis())
            return 1;
        processor->toggleMasterListenAndMix();
        AIAutoPanTestAccess::addAnalysisFrames(*processor, 50, 0);
        processor->toggleMasterListenAndMix();
        auto before = processor->getPendingWholeSongTrackChoices();
        if (!processor->canExtendPlayedAnalysis() || before.size() != 1
            || !before[0].analysisCoverage.contains("Drop: 2.0 s")
            || !before[0].analysisCoverage.contains("Evidence is limited"))
            return 1;
        if (!processor->beginExtendPlayedAnalysis() || processor->canExtendPlayedAnalysis())
            return 1;
        processor->toggleMasterListenAndMix();
        auto unchanged = processor->getPendingWholeSongTrackChoices();
        if (unchanged.size() != 1 || unchanged[0].reviewRevision != before[0].reviewRevision)
            return 1;
        if (!processor->beginExtendPlayedAnalysis())
            return 1;
        AIAutoPanTestAccess::addAnalysisFrames(*processor, 50, 1);
        processor->toggleMasterListenAndMix();
        auto extended = processor->getPendingWholeSongTrackChoices();
        if (extended.size() != 1 || extended[0].reviewRevision == before[0].reviewRevision
            || !extended[0].analysisCoverage.contains("Drop: 2.0 s (sufficient)")
            || !extended[0].analysisCoverage.contains("Breakdown: 2.0 s (sufficient)")
            || extended[0].analysisCoverage.contains("Evidence is limited"))
            return 1;
        processor->toggleMasterListenAndMix();
        return processor->canExtendPlayedAnalysis() ? 1 : 0;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-sample-peak-guard")
    {
        auto fail = [](const char* reason) { std::cerr << reason << '\n'; return 1; };
        aiautopan::SamplePeakGuard guard;
        guard.prepare(48000.0);
        float left[] { 2.0f, 0.1f, std::numeric_limits<float>::quiet_NaN() };
        float right[] { -1.0f, -0.05f, std::numeric_limits<float>::infinity() };
        if (!guard.process(left, right, 3, 2)
            || std::abs(left[0]) > 0.707946f || std::abs(right[0]) > 0.707946f
            || std::abs(right[0] + left[0] * 0.5f) > 0.00001f
            || left[2] != 0.0f || right[2] != 0.0f)
            return fail("Sample guard linked attenuation or invalid-value handling failed");
        float dryLeft[] { 2.0f }, dryRight[] { -2.0f };
        guard.process(dryLeft, dryRight, 1, 0);
        if (dryLeft[0] != 2.0f || dryRight[0] != -2.0f)
            return fail("Disabled sample guard changed audio");
        guard.process(dryLeft, dryRight, 1, 1);
        if (std::abs(dryLeft[0] - 0.89125094f) > 0.000001f
            || std::abs(dryRight[0] + 0.89125094f) > 0.000001f)
            return fail("Sample guard -1 dBFS ceiling failed");

        auto original = std::make_unique<AIAutoPanAudioProcessor>();
        original->setSamplePeakGuardPreset(3);
        juce::MemoryBlock state;
        original->getStateInformation(state);
        auto restored = std::make_unique<AIAutoPanAudioProcessor>();
        restored->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
        restored->prepareToPlay(48000.0, 256);
        if (restored->getSamplePeakGuardPreset() != 3)
            return fail("Sample guard preset did not restore");
        juce::AudioBuffer<float> buffer(2, 256);
        juce::MidiBuffer midi;
        for (int i = 0; i < buffer.getNumSamples(); ++i)
        {
            buffer.setSample(0, i, 2.0f);
            buffer.setSample(1, i, -1.0f);
        }
        buffer.setSample(0, 17, std::numeric_limits<float>::quiet_NaN());
        restored->processBlockBypassed(buffer, midi);
        if (buffer.getMagnitude(0, 0, buffer.getNumSamples()) > 0.501188f
            || buffer.getMagnitude(1, 0, buffer.getNumSamples()) > 0.501188f
            || !restored->hasSamplePeakGuardInvalidOutput())
        {
            std::cerr << "Bypassed peaks: " << buffer.getMagnitude(0, 0, buffer.getNumSamples()) << ", "
                      << buffer.getMagnitude(1, 0, buffer.getNumSamples()) << "; invalid flag: "
                      << restored->hasSamplePeakGuardInvalidOutput() << '\n';
            return fail("Bypassed sample guard or warning failed");
        }
        restored->clearSamplePeakGuardInvalidOutput();
        if (restored->hasSamplePeakGuardInvalidOutput())
            return fail("Sample guard warning did not clear");
        bool audible = false;
        for (int block = 0; block < 40; ++block)
        {
            for (int i = 0; i < buffer.getNumSamples(); ++i)
            {
                buffer.setSample(0, i, 3.0f * std::sin(static_cast<float>(block * 256 + i) * 0.1f));
                buffer.setSample(1, i, 2.0f * std::cos(static_cast<float>(block * 256 + i) * 0.1f));
            }
            restored->processBlock(buffer, midi);
            const float peak = std::max(buffer.getMagnitude(0, 0, buffer.getNumSamples()),
                                        buffer.getMagnitude(1, 0, buffer.getNumSamples()));
            if (!std::isfinite(peak) || peak > 0.501188f)
                return fail("Processed output exceeded sample peak ceiling");
            audible = audible || peak > 0.001f;
        }
        return audible ? 0 : fail("Processed output was not audible");
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-directive-block")
    {
        auto original = std::make_unique<AIAutoPanAudioProcessor>();
        auto* bypass = original->getAPVTS().getParameter("aiBypass");
        if (bypass == nullptr)
            return 1;
        bypass->setValueNotifyingHost(1.0f);
        aiautopan::SharedTrackDirective directive;
        directive.gainOnly = 1;
        directive.assignedGainDb = -3.0f;
        original->setBlockIncomingMasterDirectives(true);
        AIAutoPanTestAccess::applyDirective(*original, directive);
        if (original->getAPVTS().getRawParameterValue("aiBypass")->load() < 0.5f)
            return 1;
        directive.gainOnly = 0;
        directive.eqOnly = 1;
        AIAutoPanTestAccess::applyDirective(*original, directive);
        directive.eqOnly = 0;
        AIAutoPanTestAccess::applyDirective(*original, directive);
        if (original->getAPVTS().getRawParameterValue("aiBypass")->load() < 0.5f)
            return 1;
        juce::MemoryBlock state;
        original->getStateInformation(state);
        auto restored = std::make_unique<AIAutoPanAudioProcessor>();
        restored->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
        if (!restored->blocksIncomingMasterDirectives())
            return 1;
        restored->setBlockIncomingMasterDirectives(false);
        directive.gainOnly = 1;
        AIAutoPanTestAccess::applyDirective(*restored, directive);
        return restored->getAPVTS().getRawParameterValue("aiBypass")->load() < 0.5f ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-target-limits")
    {
        auto original = std::make_unique<AIAutoPanAudioProcessor>();
        original->setDirectiveTargetLimitPreset(2);
        aiautopan::SharedTrackDirective directive;
        directive.gainOnly = 1;
        directive.assignedGainDb = 9.0f;
        AIAutoPanTestAccess::applyDirective(*original, directive);
        if (AIAutoPanTestAccess::directedGain(*original) != 3.0f)
            return 1;
        juce::MemoryBlock state;
        original->getStateInformation(state);
        auto restored = std::make_unique<AIAutoPanAudioProcessor>();
        restored->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
        directive.assignedGainDb = -9.0f;
        AIAutoPanTestAccess::applyDirective(*restored, directive);
        if (restored->getDirectiveTargetLimitPreset() != 2 || AIAutoPanTestAccess::directedGain(*restored) != -3.0f)
            return 1;
        restored->setDirectiveTargetLimitPreset(0);
        AIAutoPanTestAccess::applyDirective(*restored, directive);
        if (AIAutoPanTestAccess::directedGain(*restored) != -9.0f)
            return 1;
        aiautopan::MixTrackSnapshot track;
        track.instanceId = 42;
        track.trackName = "Test track";
        track.role = aiautopan::InstrumentRole::VocalLead;
        track.roleConfidence = 0.9f;
        track.isActive = true;
        track.rmsLinear = 0.1f;
        track.rmsDb = -20.0f;
        track.bandEnergies.fill(0.125f);
        track.bands24.fill(0.2f);
        track.channelFeaturesMask = aiautopan::kTrackLimitsDirectiveTargets;
        track.directiveLimitPreset = 2;
        if (!AIAutoPanTestAccess::stage(*restored, track, {}))
            return 1;
        AIAutoPanTestAccess::setStagedTargets(*restored);
        const auto choices = restored->getPendingWholeSongTrackChoices();
        if (!(choices.size() == 1 && choices[0].limitsDirectiveTargets
            && choices[0].rationale.contains("applied targets may differ")
            && choices[0].parameterChanges.contains("Gain: 3.0 dB")
            && choices[0].parameterChanges.contains("Pan: 50")
            && choices[0].parameterChanges.contains("6-band EQ (dB): 3.0")
            && choices[0].parameterChanges.contains("Compressor ratio: 2.00:1")
            && restored->getPendingWholeSongReviewText(true).contains("TARGET LIMITS ACTIVE")))
            return 1;
        track.directiveExclusions = aiautopan::excludeDirectiveGain;
        track.liveTargetPins = aiautopan::pinPan;
        track.channelFeaturesMask |= aiautopan::kTrackExcludesDirectiveTargets | aiautopan::kTrackPinsLiveTargets;
        if (!AIAutoPanTestAccess::stage(*restored, track, {}))
            return 1;
        const auto protectedChoices = restored->getPendingWholeSongTrackChoices();
        return protectedChoices.size() == 1
            && protectedChoices[0].parameterChanges.contains("Gain: excluded; previous target retained")
            && protectedChoices[0].parameterChanges.contains("Pan: live DSP target pinned; value unavailable") ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-target-exclusions")
    {
        aiautopan::SharedTrackDirective initial;
        initial.staticMixLock = 1;
        initial.hasSectionAutomation = 1;
        initial.assignedGainDb = 2.0f;
        initial.assignedPan = 0.2f;
        initial.assignedEq6Db[0] = 1.0f;
        initial.assignedCompRatio = 3.0f;
        initial.sectionGainTrimDb[0] = 1.0f;
        initial.sectionEq6TrimDb[0][0] = 1.0f;
        initial.sectionCompThreshTrimDb[0] = 1.0f;
        auto changed = initial;
        changed.assignedGainDb = -4.0f;
        changed.assignedPan = -0.3f;
        changed.assignedEq6Db[0] = -2.0f;
        changed.assignedCompRatio = 5.0f;
        changed.sectionGainTrimDb[0] = -2.0f;
        changed.sectionEq6TrimDb[0][0] = -2.0f;
        changed.sectionCompThreshTrimDb[0] = -2.0f;
        for (const auto mask : { aiautopan::excludeDirectiveGain, aiautopan::excludeDirectivePan,
                                 aiautopan::excludeDirectiveEq, aiautopan::excludeDirectiveCompressor })
        {
            auto processor = std::make_unique<AIAutoPanAudioProcessor>();
            AIAutoPanTestAccess::applyDirective(*processor, initial);
            processor->setDirectiveTargetExclusions(mask);
            if (!processor->blocksSyncedAutoMixAb())
                return 1;
            AIAutoPanTestAccess::applyDirective(*processor, changed);
            const auto eq = [](float a, float b) { return std::abs(a - b) < 1.0e-5f; };
            if (!eq(AIAutoPanTestAccess::directedGain(*processor), mask == aiautopan::excludeDirectiveGain ? 2.0f : -4.0f)
                || !eq(AIAutoPanTestAccess::directedPan(*processor), mask == aiautopan::excludeDirectivePan ? 0.2f : -0.3f)
                || !eq(AIAutoPanTestAccess::directedEq(*processor), mask == aiautopan::excludeDirectiveEq ? 1.0f : -2.0f)
                || !eq(AIAutoPanTestAccess::directedComp(*processor), mask == aiautopan::excludeDirectiveCompressor ? 3.0f : 5.0f)
                || !eq(AIAutoPanTestAccess::sectionGain(*processor), mask == aiautopan::excludeDirectiveGain ? 1.0f : -2.0f)
                || !eq(AIAutoPanTestAccess::sectionEq(*processor), mask == aiautopan::excludeDirectiveEq ? 1.0f : -2.0f)
                || !eq(AIAutoPanTestAccess::sectionComp(*processor), mask == aiautopan::excludeDirectiveCompressor ? 1.0f : -2.0f))
                return 1;
            juce::MemoryBlock state;
            processor->getStateInformation(state);
            auto restored = std::make_unique<AIAutoPanAudioProcessor>();
            restored->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
            if (restored->getDirectiveTargetExclusions() != mask || !restored->blocksSyncedAutoMixAb()
                || !eq(AIAutoPanTestAccess::sectionGain(*restored), mask == aiautopan::excludeDirectiveGain ? 1.0f : -2.0f)
                || !eq(AIAutoPanTestAccess::sectionEq(*restored), mask == aiautopan::excludeDirectiveEq ? 1.0f : -2.0f)
                || !eq(AIAutoPanTestAccess::sectionComp(*restored), mask == aiautopan::excludeDirectiveCompressor ? 1.0f : -2.0f))
                return 1;
        }
        auto eqExcluded = std::make_unique<AIAutoPanAudioProcessor>();
        eqExcluded->setDirectiveTargetExclusions(aiautopan::excludeDirectiveEq);
        AIAutoPanTestAccess::applyDirective(*eqExcluded, changed);
        if (AIAutoPanTestAccess::hasDirectedEq(*eqExcluded) || !AIAutoPanTestAccess::hasDirectedComp(*eqExcluded))
            return 1;
        juce::MemoryBlock saved;
        eqExcluded->getStateInformation(saved);
        auto restored = std::make_unique<AIAutoPanAudioProcessor>();
        restored->setStateInformation(saved.getData(), static_cast<int>(saved.getSize()));
        if (AIAutoPanTestAccess::hasDirectedEq(*restored) || !AIAutoPanTestAccess::hasDirectedComp(*restored))
            return 1;
        auto eqOnly = changed;
        eqOnly.eqOnly = 1;
        AIAutoPanTestAccess::applyDirective(*restored, eqOnly);
        if (AIAutoPanTestAccess::hasDirectedEq(*restored))
            return 1;
        auto compExcluded = std::make_unique<AIAutoPanAudioProcessor>();
        compExcluded->setDirectiveTargetExclusions(aiautopan::excludeDirectiveCompressor);
        AIAutoPanTestAccess::applyDirective(*compExcluded, changed);
        if (!AIAutoPanTestAccess::hasDirectedEq(*compExcluded) || AIAutoPanTestAccess::hasDirectedComp(*compExcluded))
            return 1;
        auto protectedGain = std::make_unique<AIAutoPanAudioProcessor>();
        AIAutoPanTestAccess::applyDirective(*protectedGain, initial);
        protectedGain->setDirectiveTargetExclusions(aiautopan::excludeDirectiveGain);
        AIAutoPanTestAccess::setFrozenValid(*protectedGain);
        auto gainOnly = changed;
        gainOnly.gainOnly = 1;
        AIAutoPanTestAccess::applyDirective(*protectedGain, gainOnly);
        if (AIAutoPanTestAccess::directedGain(*protectedGain) != 2.0f
            || !AIAutoPanTestAccess::frozenValid(*protectedGain))
            return 1;
        auto reset = changed;
        reset.eqOnly = 2;
        AIAutoPanTestAccess::applyDirective(*protectedGain, reset);
        if (!AIAutoPanTestAccess::hasDirectedEq(*protectedGain)
            || !AIAutoPanTestAccess::frozenValid(*protectedGain))
            return 1;
        aiautopan::MixTrackSnapshot track;
        track.instanceId = 42;
        track.trackName = "Test track";
        track.role = aiautopan::InstrumentRole::VocalLead;
        track.roleConfidence = 0.9f;
        track.isActive = true;
        track.rmsLinear = 0.1f;
        track.rmsDb = -20.0f;
        track.bandEnergies.fill(0.125f);
        track.bands24.fill(0.2f);
        track.channelFeaturesMask = aiautopan::kTrackExcludesDirectiveTargets;
        if (!AIAutoPanTestAccess::stage(*protectedGain, track, {}))
            return 1;
        const auto choices = protectedGain->getPendingWholeSongTrackChoices();
        if (choices.size() != 1 || !choices[0].excludesDirectiveTargets
            || !protectedGain->getPendingWholeSongReviewText(true).contains("TARGET EXCLUSIONS ACTIVE"))
            return 1;
        return 0;
    }

    if (argc > 1 && (juce::String(argv[1]) == "--verify-linked-undo-cancel"
                     || juce::String(argv[1]) == "--verify-linked-undo-confirm"))
    {
        const bool confirm = juce::String(argv[1]) == "--verify-linked-undo-confirm";
        juce::LookAndFeel::getDefaultLookAndFeel().setUsingNativeAlertWindows(false);
        auto processor = std::make_unique<AIAutoPanAudioProcessor>();
        AIAutoPanTestAccess::saveUndo(*processor);
        auto* pan = processor->getAPVTS().getParameter("manualPan");
        pan->setValueNotifyingHost(pan->convertTo0to1(0.5f));
        auto editor = std::make_unique<AIAutoPanAudioProcessorEditor>(*processor);
        const juce::KeyPress undoKey('z', juce::ModifierKeys::ctrlModifier, 0);
        if (!editor->keyPressed(undoKey) || !editor->keyPressed(undoKey))
        {
            std::cerr << "Undo shortcut not handled\n";
            return 1;
        }
        auto* manager = juce::ModalComponentManager::getInstance();
        if (std::abs(processor->getAPVTS().getRawParameterValue("manualPan")->load() - 0.5f) > 0.001f)
        {
            std::cerr << "Undo ran before confirmation\n";
            return 1;
        }
        bool observedSingleModal = false;
        juce::MessageManager::callAsync([manager, confirm, &observedSingleModal] {
            observedSingleModal = manager->getNumModalComponents() == 1;
            if (auto* modal = manager->getModalComponent(0))
                modal->exitModalState(confirm ? 1 : 0);
            juce::MessageManager::callAsync([] { juce::MessageManager::getInstance()->stopDispatchLoop(); });
        });
        juce::MessageManager::getInstance()->runDispatchLoop();
        const float actual = processor->getAPVTS().getRawParameterValue("manualPan")->load();
        if (!observedSingleModal)
            std::cerr << "Expected one linked undo confirmation\n";
        if (std::abs(actual - (confirm ? 0.0f : 0.5f)) >= 0.001f)
            std::cerr << "Unexpected pan after confirmation: " << actual << '\n';
        return observedSingleModal && std::abs(actual - (confirm ? 0.0f : 0.5f)) < 0.001f ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-delivery-receipts")
    {
        auto sender = std::make_unique<AIAutoPanAudioProcessor>();
        auto receiver = std::make_unique<AIAutoPanAudioProcessor>();
        sender->prepareToPlay(48000.0, 256);
        receiver->prepareToPlay(48000.0, 256);
        AIAutoPanTestAccess::tick(*receiver);
        aiautopan::MixTrackSnapshot track;
        track.instanceId = AIAutoPanTestAccess::instanceId(*receiver);
        track.trackName = "Receipt track";
        track.role = aiautopan::InstrumentRole::VocalLead;
        track.roleConfidence = 0.9f;
        track.isActive = true;
        track.rmsLinear = 0.1f;
        track.rmsDb = -20.0f;
        track.bandEnergies.fill(0.125f);
        track.bands24.fill(0.2f);
        if (!AIAutoPanTestAccess::stage(*sender, track, {})
            || !AIAutoPanTestAccess::sendStaged(*sender)
            || !sender->getLastMixDeliveryReport().contains("waiting for track"))
            return 1;
        AIAutoPanTestAccess::tick(*receiver);
        if (!sender->getLastMixDeliveryReport().contains("Receipt track: accepted"))
            return 1;
        receiver->setDirectiveTargetExclusions(aiautopan::excludeDirectiveGain);
        if (!AIAutoPanTestAccess::sendStaged(*sender))
            return 1;
        AIAutoPanTestAccess::tick(*receiver);
        if (!sender->getLastMixDeliveryReport().contains("accepted with track protections"))
            return 1;
        receiver->setBlockIncomingMasterDirectives(true);
        if (!AIAutoPanTestAccess::sendStaged(*sender))
            return 1;
        AIAutoPanTestAccess::tick(*receiver);
        if (!sender->getLastMixDeliveryReport().contains("Receipt track: blocked by track"))
            return 1;
        track.instanceId = 0x7f184dc699ULL;
        if (!AIAutoPanTestAccess::stage(*sender, track, {}) || !AIAutoPanTestAccess::sendStaged(*sender)
            || !sender->getLastMixDeliveryReport().contains("track not currently detected; unconfirmed")
            || !AIAutoPanTestAccess::supersede(*receiver, track.instanceId)
            || !sender->getLastMixDeliveryReport().contains("superseded"))
            return 1;
        return 0;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-proposal-lock-failure")
    {
#if defined(_WIN32)
        AIAutoPanAudioProcessor processor;
        aiautopan::MixTrackSnapshot track;
        track.instanceId = 42;
        track.trackName = "Test track";
        track.role = aiautopan::InstrumentRole::VocalLead;
        track.roleConfidence = 0.9f;
        track.isActive = true;
        track.rmsLinear = 0.1f;
        track.rmsDb = -20.0f;
        track.bandEnergies.fill(0.125f);
        track.bands24.fill(0.2f);
        if (!AIAutoPanTestAccess::stage(processor, track, {}) || !processor.canApplyPendingWholeSongMix())
            return 1;
        const auto before = processor.getPendingWholeSongTrackChoices();
        const auto mutexName = "Local\\AIAutoPanVST_MixBus_Mutex_v37_PID_"
            + std::to_string(GetCurrentProcessId());
        HANDLE mutex = OpenMutexA(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE, mutexName.c_str());
        if (mutex == nullptr)
            return 1;
        if (WaitForSingleObject(mutex, 1000) != WAIT_OBJECT_0)
        {
            CloseHandle(mutex);
            return 1;
        }
        std::thread blocked([&] { processor.applyPendingWholeSongMix(); });
        blocked.join();
        ReleaseMutex(mutex);
        CloseHandle(mutex);
        const auto after = processor.getPendingWholeSongTrackChoices();
        return processor.hasPendingWholeSongReview() && processor.canApplyPendingWholeSongMix()
            && before.size() == 1 && after.size() == 1
            && before[0].reviewRevision == after[0].reviewRevision ? 0 : 1;
#else
        return 0;
#endif
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-section-ui")
    {
        auto processor = std::make_unique<AIAutoPanAudioProcessor>();
        aiautopan::MixTrackSnapshot track;
        track.instanceId = 42;
        track.trackName = "Test track";
        track.role = aiautopan::InstrumentRole::VocalLead;
        track.roleConfidence = 0.9f;
        track.isActive = true;
        track.rmsLinear = 0.1f;
        track.rmsDb = -20.0f;
        track.bandEnergies.fill(0.125f);
        track.bands24.fill(0.2f);
        if (!AIAutoPanTestAccess::stage(*processor, track, {}))
            return 1;
        AIAutoPanTestAccess::setStagedSections(*processor);
        const auto choices = processor->getPendingWholeSongTrackChoices();
        auto editor = std::make_unique<AIAutoPanAudioProcessorEditor>(*processor);
        if (choices.size() != 1 || !AIAutoPanTestAccess::submitSectionEditor(*editor, choices[0]))
            return 1;
#if defined(_WIN32)
        const auto deadline = GetTickCount64() + 1000;
        while (GetTickCount64() < deadline)
        {
            MSG msg {};
            while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE))
            {
                TranslateMessage(&msg);
                DispatchMessageA(&msg);
            }
            const auto updated = processor->getPendingWholeSongTrackChoices();
            if (updated.size() == 1 && std::abs(updated[0].sections[0].gainDb - 1.25f) < 0.001f
                && std::abs(updated[0].sectionTransitionMs - 900.0f) < 0.001f)
                return 0;
            Sleep(10);
        }
#endif
        return 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-section-delivery")
    {
        auto master = std::make_unique<AIAutoPanAudioProcessor>();
        auto receiver = std::make_unique<AIAutoPanAudioProcessor>();
        master->prepareToPlay(48000.0, 256);
        receiver->prepareToPlay(48000.0, 256);
        AIAutoPanTestAccess::tick(*receiver);
        aiautopan::MixTrackSnapshot track;
        track.instanceId = AIAutoPanTestAccess::instanceId(*receiver);
        track.trackName = "Section track";
        track.role = aiautopan::InstrumentRole::VocalLead;
        track.roleConfidence = 0.9f;
        track.isActive = true;
        track.rmsLinear = 0.1f;
        track.rmsDb = -20.0f;
        track.bandEnergies.fill(0.125f);
        track.bands24.fill(0.2f);
        if (!AIAutoPanTestAccess::stage(*master, track, {}))
            return 1;
        AIAutoPanTestAccess::setStagedSections(*master);
        const auto choices = master->getPendingWholeSongTrackChoices();
        if (choices.size() != 1)
            return 1;
        auto settings = choices[0].sections[0];
        settings.gainDb = 1.25f;
        settings.eqDb[0] = -2.0f;
        if (!master->setPendingSectionSettings(choices[0].reviewRevision, track.instanceId, 0, settings, 900.0f)
            || !AIAutoPanTestAccess::sendStaged(*master))
            return 1;
        AIAutoPanTestAccess::tick(*receiver);
        return std::abs(AIAutoPanTestAccess::sectionGain(*receiver) - 1.25f) < 0.001f
            && std::abs(AIAutoPanTestAccess::sectionEq(*receiver) + 2.0f) < 0.001f
            && std::abs(receiver->getAPVTS().getRawParameterValue("sectionTransitionMs")->load() - 900.0f) < 0.1f
            && master->getLastMixDeliveryReport().contains("accepted") ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-reference-diagnostics")
    {
        AIAutoPanAudioProcessor::UIStateSnapshot snapshot;
        if (!AIAutoPanAudioProcessor::formatReferenceComparison(snapshot).contains("master-bus"))
            return 1;
        snapshot.masterBusMode = true;
        if (!AIAutoPanAudioProcessor::formatReferenceComparison(snapshot).contains("Load a reference"))
            return 1;
        snapshot.refLoaded = true;
        snapshot.refName = "Reference";
        snapshot.listenRefActive = true;
        if (!AIAutoPanAudioProcessor::formatReferenceComparison(snapshot).contains("Stop reference"))
            return 1;
        snapshot.listenRefActive = false;
        snapshot.features.isActive = true;
        snapshot.referenceComparisonOutput.isActive = true;
        snapshot.referenceComparisonOutput.shortTermLufs = -12.0f;
        snapshot.referenceComparisonOutput.stereoCorrelation = 0.5f;
        snapshot.referenceComparisonOutput.bandEnergies.fill(0.125f);
        snapshot.refBands.fill(0.125f);
        snapshot.referenceWidth = 0.25f;
        snapshot.referenceLufsEstimate = -10.0f;
        const auto comparison = AIAutoPanAudioProcessor::formatReferenceComparison(snapshot);
        if (!comparison.contains("20-80 Hz: 0.0 dB")
            || !comparison.contains("live 50%")
            || !comparison.contains("reference average 25%")
            || !comparison.contains("reference estimate: -10.0 LUFS")
            || !comparison.contains("different passages"))
            return 1;
        auto processor = std::make_unique<AIAutoPanAudioProcessor>();
        AIAutoPanTestAccess::setDiagnosticsFixture(*processor);
        const auto diagnostics = processor->getSessionDiagnostics();
        if (!(diagnostics.contains("Protected track")
            && diagnostics.contains("blocks directives")
            && diagnostics.contains("pins live targets")
            && diagnostics.contains("other changes may not be detected")
            && diagnostics.contains("Last linked-track delivery")))
            return 1;
        aiautopan::MixTrackSnapshot oldTrack;
        oldTrack.instanceId = 123;
        oldTrack.trackName = "Lead";
        auto currentTrack = oldTrack;
        if (!AIAutoPanAudioProcessor::describeAnalysisChanges({ oldTrack }, { currentTrack })
                 .contains("No changes detected"))
            return 1;
        currentTrack.aiBypassed = true;
        if (!AIAutoPanAudioProcessor::describeAnalysisChanges({ oldTrack }, { currentTrack })
                 .contains("Lead: bypass")
            || !AIAutoPanAudioProcessor::describeAnalysisChanges({ oldTrack }, {})
                    .contains("no longer observed")
            || !AIAutoPanAudioProcessor::describeAnalysisChanges({}, { currentTrack })
                    .contains("newly observed"))
            return 1;
        if (AIAutoPanAudioProcessor::analysisSyncInterval(1, false) != 1
            || AIAutoPanAudioProcessor::analysisSyncInterval(1, true) != 2
            || AIAutoPanAudioProcessor::analysisSyncInterval(60, true) != 3)
            return 1;
        processor->prepareToPlay(48000.0, 256);
        juce::AudioBuffer<float> block(2, 256);
        block.clear();
        juce::MidiBuffer midi;
        processor->processBlock(block, midi);
        AIAutoPanTestAccess::tick(*processor);
        const auto measured = processor->getSessionDiagnostics();
        return measured.contains("last audio callback")
            && measured.contains("not system CPU usage") ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-section-transition")
    {
        AIAutoPanAudioProcessor processor;
        auto* parameter = processor.getAPVTS().getParameter("sectionSceneMorph");
        if (parameter == nullptr)
            return 1;
        AIAutoPanTestAccess::setSectionTransitionFixture(processor);
        parameter->setValueNotifyingHost(0.0f);
        AIAutoPanTestAccess::tick(processor);
        if (std::abs(AIAutoPanTestAccess::morphedSectionEq(processor) - 2.0f) > 0.001f)
            return 1;
        parameter->setValueNotifyingHost(1.0f);
        AIAutoPanTestAccess::tick(processor);
        const auto firstEq = AIAutoPanTestAccess::morphedSectionEq(processor);
        if (firstEq >= 2.0f || firstEq <= -2.0f)
            return 1;
        for (int i = 0; i < 80; ++i)
            AIAutoPanTestAccess::tick(processor);
        const auto gainBefore = AIAutoPanTestAccess::morphedSectionGain(processor);
        parameter->setValueNotifyingHost(0.0f);
        AIAutoPanTestAccess::tick(processor);
        const auto gainAfter = AIAutoPanTestAccess::morphedSectionGain(processor);
        if (!AIAutoPanTestAccess::sectionFadingOut(processor)
            || gainAfter <= 0.0f || gainAfter >= gainBefore
            || AIAutoPanTestAccess::morphedSectionEq(processor) >= 2.0f)
            return 1;
        for (int i = 0; i < 100; ++i)
            AIAutoPanTestAccess::tick(processor);
        if (AIAutoPanTestAccess::sectionFadingOut(processor)
            || std::abs(AIAutoPanTestAccess::morphedSectionEq(processor) - 2.0f) >= 0.001f
            || std::abs(AIAutoPanTestAccess::morphedSectionGain(processor)) >= 0.001f)
            return 1;
        auto* transition = processor.getAPVTS().getParameter("sectionTransitionMs");
        if (transition == nullptr)
            return 1;
        transition->setValueNotifyingHost(transition->convertTo0to1(1000.0f));
        parameter->setValueNotifyingHost(1.0f);
        AIAutoPanTestAccess::tick(processor);
        const auto slowMove = 2.0f - AIAutoPanTestAccess::morphedSectionEq(processor);
        if (slowMove <= 0.0f || slowMove >= (2.0f - firstEq))
            return 1;
        aiautopan::SharedTrackDirective directive;
        directive.hasSectionAutomation = 1;
        directive.sectionTransitionMs = 800.0f;
        if (AIAutoPanTestAccess::applyDirectiveReceipt(processor, directive) == aiautopan::DirectiveReceipt::Rejected
            || std::abs(processor.getAPVTS().getRawParameterValue("sectionTransitionMs")->load() - 800.0f) > 0.1f)
            return 1;
        directive.sectionTransitionMs = std::numeric_limits<float>::quiet_NaN();
        return AIAutoPanTestAccess::applyDirectiveReceipt(processor, directive) == aiautopan::DirectiveReceipt::Rejected
            ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-undo-coalescing")
    {
        auto processor = std::make_unique<AIAutoPanAudioProcessor>();
        auto setPan = [&](float value) {
            auto* parameter = processor->getAPVTS().getParameter("manualPan");
            parameter->setValueNotifyingHost(parameter->convertTo0to1(value));
        };
        auto panIs = [&](float value) {
            return std::abs(processor->getAPVTS().getRawParameterValue("manualPan")->load() - value) < 0.01f;
        };
        setPan(-0.2f);
        AIAutoPanTestAccess::saveUndo(*processor);
        setPan(0.1f);
        AIAutoPanTestAccess::saveUndo(*processor);
        setPan(0.7f);
        processor->undoLastLocalMixAction();
        if (!panIs(0.1f))
            return 1;
        processor->undoLastLocalMixAction();
        if (!panIs(-0.2f))
            return 1;

        aiautopan::RemoteTrackCommand pan;
        pan.setPan = 1;
        pan.pan = 0.2f;
        AIAutoPanTestAccess::remoteCommand(*processor, pan);
        pan.pan = 0.4f;
        AIAutoPanTestAccess::keepUndoCoalescingWindowOpen(*processor);
        AIAutoPanTestAccess::remoteCommand(*processor, pan);
        aiautopan::RemoteTrackCommand width;
        width.setWidth = 1;
        width.width = 0.75f;
        AIAutoPanTestAccess::remoteCommand(*processor, width);
        processor->undoLastLocalMixAction();
        if (!panIs(0.4f))
            return 1;
        processor->undoLastLocalMixAction();
        if (!panIs(-0.2f))
            return 1;
        pan.pan = -0.5f;
        AIAutoPanTestAccess::remoteCommand(*processor, pan);
        processor->undoLastLocalMixAction();
        if (!panIs(-0.2f))
            return 1;
        aiautopan::RemoteTrackCommand soloMute;
        soloMute.solo = 1;
        soloMute.mute = 1;
        AIAutoPanTestAccess::remoteCommand(*processor, soloMute);
        if (!AIAutoPanTestAccess::localSolo(*processor) || !AIAutoPanTestAccess::localMute(*processor))
            return 1;
        processor->undoLastLocalMixAction();
        if (AIAutoPanTestAccess::localSolo(*processor) || AIAutoPanTestAccess::localMute(*processor))
            return 1;
        AIAutoPanTestAccess::redoLocal(*processor);
        return AIAutoPanTestAccess::localSolo(*processor) && AIAutoPanTestAccess::localMute(*processor) ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-track-profiles")
    {
        auto processor = std::make_unique<AIAutoPanAudioProcessor>();
        aiautopan::MixTrackSnapshot first;
        first.instanceId = 42;
        first.trackName = "First";
        first.role = aiautopan::InstrumentRole::VocalLead;
        first.roleConfidence = 0.9f;
        first.isActive = true;
        first.rmsLinear = 0.1f;
        first.rmsDb = -20.0f;
        first.bandEnergies.fill(0.125f);
        first.bands24.fill(0.2f);
        auto second = first;
        second.instanceId = 43;
        second.trackName = "Second";
        if (!AIAutoPanTestAccess::stageTracks(*processor, { first, second }))
            return 1;
        AIAutoPanTestAccess::setStagedSections(*processor);
        auto choices = processor->getPendingWholeSongTrackChoices();
        if (choices.size() != 2 || !choices[0].hasEditableSections)
            return 1;
        auto section = choices[0].sections[0];
        section.gainDb = 1.25f;
        if (!processor->setPendingSectionSettings(choices[0].reviewRevision, first.instanceId, 0, section, 900.0f))
            return 1;
        choices = processor->getPendingWholeSongTrackChoices();
        const auto revision = choices[0].reviewRevision;
        const auto secondGain = choices[1].gainDb;
        const int secondProfile = choices[1].proposalProfile;
        if (!processor->setPendingWholeSongTrackProposalProfile(revision, first.instanceId, 0)
            || processor->setPendingWholeSongTrackProposalProfile(revision, second.instanceId, 2))
            return 1;
        choices = processor->getPendingWholeSongTrackChoices();
        if (!processor->setPendingWholeSongTrackProposalStrength(
                choices[0].reviewRevision, first.instanceId, 25))
            return 1;
        choices = processor->getPendingWholeSongTrackChoices();
        if (choices[0].proposalProfile != 0 || choices[1].proposalProfile != secondProfile
            || std::abs(choices[1].gainDb - secondGain) > 0.0001f
            || choices[0].proposalStrengthPct != 25
            || std::abs(choices[0].sections[0].gainDb - 1.25f) > 0.001f
            || std::abs(choices[0].sectionTransitionMs - 900.0f) > 0.001f
            || !processor->getPendingWholeSongReviewText(true).contains("[profile: Conservative]")
            || processor->setPendingWholeSongTrackProposalProfile(choices[0].reviewRevision, 999, 2)
            || processor->setPendingWholeSongTrackProposalProfile(choices[0].reviewRevision, first.instanceId, 3)
            || processor->setPendingWholeSongTrackProposalStrength(choices[0].reviewRevision, first.instanceId, 101))
            return 1;
        if (!processor->setPendingWholeSongProposalProfile(choices[0].reviewRevision, 2))
            return 1;
        choices = processor->getPendingWholeSongTrackChoices();
        if (choices[0].proposalProfile != 2 || choices[1].proposalProfile != 2
            || std::abs(choices[0].sections[0].gainDb - 1.25f) >= 0.001f)
            return 1;
        auto receiver1 = std::make_unique<AIAutoPanAudioProcessor>();
        auto receiver2 = std::make_unique<AIAutoPanAudioProcessor>();
        receiver1->prepareToPlay(48000.0, 256);
        receiver2->prepareToPlay(48000.0, 256);
        AIAutoPanTestAccess::tick(*receiver1);
        AIAutoPanTestAccess::tick(*receiver2);
        first.instanceId = AIAutoPanTestAccess::instanceId(*receiver1);
        second.instanceId = AIAutoPanTestAccess::instanceId(*receiver2);
        if (!AIAutoPanTestAccess::stageTracks(*processor, { first, second }))
            return 1;
        choices = processor->getPendingWholeSongTrackChoices();
        if (choices.size() != 2
            || !processor->setPendingWholeSongTrackProposalProfile(choices[0].reviewRevision, first.instanceId, 0))
            return 1;
        choices = processor->getPendingWholeSongTrackChoices();
        if (!processor->setPendingWholeSongTrackProposalStrength(
                choices[0].reviewRevision, first.instanceId, 0))
            return 1;
        choices = processor->getPendingWholeSongTrackChoices();
        const auto firstChoice = std::find_if(choices.begin(), choices.end(), [&](const auto& choice) {
            return choice.targetInstanceId == first.instanceId;
        });
        const auto secondChoice = std::find_if(choices.begin(), choices.end(), [&](const auto& choice) {
            return choice.targetInstanceId == second.instanceId;
        });
        if (firstChoice == choices.end() || secondChoice == choices.end()
            || !AIAutoPanTestAccess::sendStaged(*processor))
            return 1;
        const float target25Base = firstChoice->gainDb;
        const float targetSecond = secondChoice->gainDb;
        AIAutoPanTestAccess::tick(*receiver1);
        AIAutoPanTestAccess::tick(*receiver2);
        if (std::abs(AIAutoPanTestAccess::directedGain(*receiver1)) >= 0.001f)
            return 1;
        choices = processor->getPendingWholeSongTrackChoices();
        if (!processor->setPendingWholeSongTrackProposalStrength(
                choices[0].reviewRevision, first.instanceId, 25)
            || !AIAutoPanTestAccess::sendStaged(*processor))
            return 1;
        AIAutoPanTestAccess::tick(*receiver1);
        AIAutoPanTestAccess::tick(*receiver2);
        const float expected25 = target25Base * 0.25f;
        return std::abs(AIAutoPanTestAccess::directedGain(*receiver1) - expected25) < 0.001f
            && std::abs(AIAutoPanTestAccess::directedGain(*receiver2) - targetSecond) < 0.001f ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-proposal-review")
    {
        AIAutoPanAudioProcessor processor;
        aiautopan::MixTrackSnapshot track;
        track.instanceId = 42;
        track.trackName = "Test track";
        track.role = aiautopan::InstrumentRole::VocalLead;
        track.roleConfidence = 0.9f;
        track.isActive = true;
        track.rmsLinear = 0.1f;
        track.rmsDb = -20.0f;
        track.bandEnergies.fill(0.125f);
        track.bands24.fill(0.2f);
        track.channelFeaturesMask = aiautopan::kTrackBlocksMasterDirectives;
        aiautopan::SolverSettings settings;
        settings.sectionStats.resize(1);
        settings.sectionStats[0].activeFrames = 100;
        settings.sectionStats[0].sectionFrames[0] = 50;
        settings.sectionStats[0].activeFrac[0] = 0.5f;
        if (!AIAutoPanTestAccess::stage(processor, track, settings))
            return 1;
        AIAutoPanTestAccess::setStagedSections(processor);
        const auto choices = processor.getPendingWholeSongTrackChoices();
        if (choices.size() != 1 || choices[0].included || !choices[0].blocksMasterDirectives
            || !choices[0].evidenceSummary.contains("Stronger evidence")
            || !choices[0].analysisCoverage.contains("Drop: 2.0 s (sufficient)")
            || !choices[0].analysisCoverage.contains("Breakdown: 0.0 s (not observed)")
            || !choices[0].profileComparison.contains("Conservative")
            || !choices[0].profileComparison.contains("Balanced")
            || !choices[0].profileComparison.contains("Creative")
            || !choices[0].parameterChanges.contains("Drop: gain 1.5 dB")
            || !choices[0].parameterChanges.contains("EQ offsets (65, 160, 400, 1200, 3500, 9500 Hz): -1.0")
            || processor.setPendingWholeSongTrackIncluded(choices[0].reviewRevision, track.instanceId, true))
            return 1;
        const auto initialGain = choices[0].gainDb;
        if (!processor.setPendingWholeSongProposalProfile(choices[0].reviewRevision, 0)
            || processor.getPendingWholeSongProposalProfile() != 0
            || processor.setPendingWholeSongProposalProfile(choices[0].reviewRevision, 2))
            return 1;
        const auto changed = processor.getPendingWholeSongTrackChoices();
        if (changed.size() != 1 || changed[0].included || !changed[0].blocksMasterDirectives
            || !processor.setPendingWholeSongProposalProfile(changed[0].reviewRevision, 1))
            return 1;
        const auto restored = processor.getPendingWholeSongTrackChoices();
        if (restored.size() != 1 || std::abs(restored[0].gainDb - initialGain) > 0.0001f)
            return 1;
        AIAutoPanTestAccess::setStagedSections(processor);
        const auto editable = processor.getPendingWholeSongTrackChoices();
        if (editable.size() != 1 || !editable[0].hasEditableSections)
            return 1;
        auto section = editable[0].sections[0];
        section.gainDb = 1.25f;
        section.eqDb[0] = -2.0f;
        if (!processor.setPendingSectionSettings(editable[0].reviewRevision, track.instanceId, 0, section, 900.0f)
            || processor.setPendingSectionSettings(editable[0].reviewRevision, track.instanceId, 0, section, 900.0f))
            return 1;
        auto edited = processor.getPendingWholeSongTrackChoices();
        if (edited.size() != 1 || std::abs(edited[0].sections[0].gainDb - 1.25f) > 0.001f
            || std::abs(edited[0].sectionTransitionMs - 900.0f) > 0.001f)
            return 1;
        section.gainDb = 99.0f;
        if (processor.setPendingSectionSettings(edited[0].reviewRevision, track.instanceId, 0, section, 900.0f)
            || processor.setPendingSectionSettings(edited[0].reviewRevision, track.instanceId, 3, section, 900.0f)
            || !processor.setPendingWholeSongProposalProfile(edited[0].reviewRevision, 0))
            return 1;
        edited = processor.getPendingWholeSongTrackChoices();
        if (edited.size() != 1 || std::abs(edited[0].sections[0].gainDb - 1.25f) > 0.001f
            || std::abs(edited[0].sections[0].eqDb[0] + 2.0f) > 0.001f
            || std::abs(edited[0].sectionTransitionMs - 900.0f) > 0.001f)
            return 1;
        AIAutoPanTestAccess::setStagedPeak(processor, -1.0f, 0.0f);
        section = edited[0].sections[0];
        section.gainDb = 4.0f;
        section.eqDb[0] = 6.0f;
        if (processor.setPendingSectionSettings(edited[0].reviewRevision, track.instanceId, 0, section, 900.0f))
            return 1;
        const auto afterRejected = processor.getPendingWholeSongTrackChoices();
        if (afterRejected.size() != 1 || afterRejected[0].reviewRevision != edited[0].reviewRevision
            || std::abs(afterRejected[0].sections[0].gainDb - 1.25f) > 0.001f)
            return 1;
        AIAutoPanTestAccess::setStagedPeak(processor, 0.0f, -10.5f);
        if (processor.setPendingSectionSettings(edited[0].reviewRevision, track.instanceId, 0, section, 900.0f))
            return 1;
        return 0;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-host-roundtrip")
    {
        auto source = std::make_unique<AIAutoPanAudioProcessor>();
        auto setParameter = [&source](const char* id, float value) {
            if (auto* parameter = source->getAPVTS().getParameter(id))
            {
                parameter->beginChangeGesture();
                parameter->setValueNotifyingHost(parameter->convertTo0to1(value));
                parameter->endChangeGesture();
                return true;
            }
            return false;
        };
        if (!setParameter("mode", 2.0f) || !setParameter("manualPan", 0.35f)
            || !setParameter("lookaheadDynamics", 1.0f) || !setParameter("economyAnalysis", 1.0f))
            return 1;
        source->prepareToPlay(48000.0, 256);
        juce::AudioBuffer<float> block(2, 256);
        block.clear();
        juce::MidiBuffer midi;
        source->processBlock(block, midi);
        const int expectedLatency = source->getLatencySamples();
        juce::MemoryBlock state;
        source->getStateInformation(state);
        auto restored = std::make_unique<AIAutoPanAudioProcessor>();
        restored->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
        restored->prepareToPlay(48000.0, 256);
        restored->processBlock(block, midi);
        const auto* pan = restored->getAPVTS().getRawParameterValue("manualPan");
        const auto* mode = restored->getAPVTS().getRawParameterValue("mode");
        const auto* lookahead = restored->getAPVTS().getRawParameterValue("lookaheadDynamics");
        const auto* economy = restored->getAPVTS().getRawParameterValue("economyAnalysis");
        return pan != nullptr && mode != nullptr && lookahead != nullptr && economy != nullptr
            && std::abs(pan->load() - 0.35f) < 0.01f
            && std::abs(mode->load() - 2.0f) < 0.01f
            && lookahead->load() > 0.5f
            && economy->load() > 0.5f
            && expectedLatency > 0 && restored->getLatencySamples() == expectedLatency ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-host-loop")
    {
        AIAutoPanAudioProcessor processor;
        aiautopan::MixTrackSnapshot track;
        track.instanceId = 42;
        track.trackName = "Test track";
        track.role = aiautopan::InstrumentRole::VocalLead;
        track.roleConfidence = 0.9f;
        track.isActive = true;
        track.rmsLinear = 0.1f;
        track.rmsDb = -20.0f;
        track.bandEnergies.fill(0.125f);
        track.bands24.fill(0.2f);
        if (!AIAutoPanTestAccess::stage(processor, track, {}))
            return 1;
        AIAutoPanTestAccess::setLoop(processor, 0.0, 3.0, true);
        if (processor.beginHostLoopAnalysis() || !processor.hasPendingWholeSongReview())
            return 1;
        AIAutoPanTestAccess::setLoop(processor, 0.0, 4.0, true);
        if (!processor.beginHostLoopAnalysis() || !AIAutoPanTestAccess::listening(processor))
            return 1;
        processor.toggleMasterListenAndMix();
        return !AIAutoPanTestAccess::listening(processor) && processor.hasPendingWholeSongReview() ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-matched-render")
    {
        const auto directory = juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getChildFile("Smartass matched-test " + juce::Uuid().toString());
        if (directory.exists() || directory.createDirectory().failed())
            return 1;
        const auto run = [&directory]() {
            const auto beforeFile = directory.getChildFile("original-before.wav");
            const auto afterFile = directory.getChildFile("original-after.wav");
            const auto silentFile = directory.getChildFile("silence.wav");
            const auto writeTone = [](const juce::File& file, float amplitude, unsigned channels) {
                juce::WavAudioFormat format;
                auto stream = file.createOutputStream();
                if (!stream)
                    return false;
                auto writer = std::unique_ptr<juce::AudioFormatWriter>(
                    format.createWriterFor(stream.get(), 8000.0, channels, 32, {}, 0));
                if (!writer)
                    return false;
                stream.release();
                juce::AudioBuffer<float> audio(static_cast<int>(channels), 32000);
                for (int i = 0; i < audio.getNumSamples(); ++i)
                {
                    const float value = amplitude * std::sin(juce::MathConstants<float>::twoPi * 440.0f
                                                             * static_cast<float>(i) / 8000.0f);
                    for (int channel = 0; channel < audio.getNumChannels(); ++channel)
                        audio.setSample(channel, i, value);
                }
                return writer->writeFromAudioSampleBuffer(audio, 0, audio.getNumSamples());
            };
            if (!writeTone(beforeFile, 0.1f, 1) || !writeTone(afterFile, 0.2f, 2)
                || !writeTone(silentFile, 0.0f, 1))
                return false;
            const auto before = aiautopan::RenderVerificationAnalyzer::analyzeFile(beforeFile, -14.0f, false, 0.0f);
            const auto after = aiautopan::RenderVerificationAnalyzer::analyzeFile(afterFile, -14.0f, false, 0.0f);
            const auto silence = aiautopan::RenderVerificationAnalyzer::analyzeFile(silentFile, -14.0f, false, 0.0f);
            juce::MemoryBlock beforeBytes, afterBytes, beforeBytesAfter, afterBytesAfter;
            if (!beforeFile.loadFileAsData(beforeBytes) || !afterFile.loadFileAsData(afterBytes))
                return false;
            const auto result = aiautopan::exportMatchedRenders(beforeFile, afterFile, before, after, directory);
            juce::AudioFormatManager formats;
            formats.registerBasicFormats();
            std::unique_ptr<juce::AudioFormatReader> beforeOut(formats.createReaderFor(result.beforeFile));
            std::unique_ptr<juce::AudioFormatReader> afterOut(formats.createReaderFor(result.afterFile));
            auto invalid = before;
            invalid.nonFiniteSampleCount = 1;
            std::atomic<bool> cancelled { true };
            const auto silentResult = aiautopan::exportMatchedRenders(silentFile, afterFile, silence, after, directory);
            const auto invalidResult = aiautopan::exportMatchedRenders(beforeFile, afterFile, invalid, after, directory);
            const auto cancelledResult = aiautopan::exportMatchedRenders(beforeFile, afterFile, before, after, directory, &cancelled);
            return result.success && result.beforeGainDb == 0.0f && result.afterGainDb < -8.9f
                && result.afterGainDb > -9.2f && std::abs(result.measuredDifferenceLu) < 0.1f
                && result.beforeFile.existsAsFile() && result.afterFile.existsAsFile()
                && beforeOut != nullptr && afterOut != nullptr
                && beforeOut->usesFloatingPointData && afterOut->usesFloatingPointData
                && beforeOut->bitsPerSample == 32 && afterOut->bitsPerSample == 32
                && beforeOut->numChannels == 1 && afterOut->numChannels == 2
                && beforeOut->lengthInSamples == 32000 && afterOut->lengthInSamples == 32000
                && beforeFile.loadFileAsData(beforeBytesAfter) && beforeBytes == beforeBytesAfter
                && afterFile.loadFileAsData(afterBytesAfter) && afterBytes == afterBytesAfter
                && !silentResult.success && silentResult.error.isNotEmpty()
                && !invalidResult.success && invalidResult.error.isNotEmpty()
                && !cancelledResult.success && cancelledResult.error.isNotEmpty();
        };
        const bool passed = run();
        const bool cleaned = directory.deleteRecursively();
        return passed && cleaned ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-standalone-stream")
    {
        const auto directory = juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getChildFile("Smartass stream-test " + juce::Uuid().toString());
        if (directory.exists() || directory.createDirectory().failed())
            return 1;
        const auto run = [&directory]() {
            const auto file = directory.getChildFile("long-mono.wav");
            constexpr int64_t length = 601 * 8000;
            const auto sampleAt = [](int64_t sample) {
                if (sample == 0) return 0.5f;
                if (sample == length - 1) return -0.5f;
                return 0.2f + static_cast<float>((sample / 32768) % 7) * 0.02f;
            };
            {
                juce::WavAudioFormat format;
                auto stream = file.createOutputStream();
                if (!stream)
                    return false;
                auto writer = std::unique_ptr<juce::AudioFormatWriter>(
                    format.createWriterFor(stream.get(), 8000.0, 1, 32, {}, 0));
                if (!writer)
                    return false;
                stream.release();
                juce::AudioBuffer<float> data(1, 8192);
                for (int64_t start = 0; start < length; start += data.getNumSamples())
                {
                    const int count = static_cast<int>(std::min<int64_t>(data.getNumSamples(), length - start));
                    for (int i = 0; i < count; ++i)
                    {
                        const auto position = start + i;
                        data.setSample(0, i, sampleAt(position));
                    }
                    if (!writer->writeFromAudioSampleBuffer(data, 0, count))
                        return false;
                }
            }
            auto source = aiautopan::StandaloneStreamingSource::open(file);
            if (!source || source->getLength() != length || source->getSampleRate() != 8000.0)
                return false;
            float left[2] {}, right[2] {};
            double position = 0.0;
            const auto initial = source->render(left, right, 2, 1.0, false, position);
            if (initial.underrun || initial.readError || !initial.playing
                || left[0] != 0.5f || right[0] != 0.5f || left[1] != sampleAt(1) || position != 2.0)
                return false;
            position = 32767.5;
            const auto boundary = source->render(left, right, 2, 1.0, false, position);
            if (boundary.underrun || boundary.readError || !boundary.playing
                || std::abs(left[0] - 0.21f) > 1e-6f
                || std::abs(left[1] - sampleAt(32768)) > 1e-6f || position != 32769.5)
                return false;

            const auto waitFor = [&](double requested, bool loop, float expected, double step = 1.0) {
                for (int tries = 0; tries < 1000; ++tries)
                {
                    double cursor = requested;
                    const auto outcome = source->render(left, right, 1, step, loop, cursor);
                    if (outcome.readError)
                        return false;
                    if (!outcome.underrun)
                        return std::abs(left[0] - expected) < 1e-6f
                            && std::abs(right[0] - expected) < 1e-6f;
                    if (cursor != requested || left[0] != 0.0f || right[0] != 0.0f)
                        return false;
                    juce::Thread::sleep(5);
                }
                return false;
            };
            if (!waitFor(600.5 * 8000.0, false, sampleAt(600LL * 8000 + 4000))
                || !waitFor(static_cast<double>(length) - 0.5, true, 0.0f))
                return false;
            for (int page = 5; page < 25; ++page)
                if (!waitFor(static_cast<double>(page * 32768 + 7), false, sampleAt(page * 32768 + 7)))
                    return false;
            if (!waitFor(static_cast<double>(length - 1), false, -0.5f))
                return false;
            position = static_cast<double>(length) - 1.0;
            const auto end = source->render(left, right, 2, 1.0, false, position);
            if (end.underrun || end.readError || end.playing || position != static_cast<double>(length)
                || left[0] != -0.5f || left[1] != 0.0f)
                return false;
            bool truncated = true;
            AIAutoPanAudioProcessor processor;
            if (!processor.loadStandaloneAudioFile(file, &truncated) || truncated
                || processor.startStandaloneRecordWav(file, true) || !file.existsAsFile())
                return false;
            const auto alias = directory.getChildFile("source-hardlink.wav");
            std::error_code error;
#if JUCE_WINDOWS
            std::filesystem::create_hard_link(
                std::filesystem::path(file.getFullPathName().toWideCharPointer()),
                std::filesystem::path(alias.getFullPathName().toWideCharPointer()), error);
#else
            std::filesystem::create_hard_link(
                std::filesystem::path(file.getFullPathName().toRawUTF8()),
                std::filesystem::path(alias.getFullPathName().toRawUTF8()), error);
#endif
            if (!error && (processor.startStandaloneRecordWav(alias, true) || !alias.existsAsFile()))
                return false;
            juce::WavAudioFormat verifyFormat;
            std::unique_ptr<juce::AudioFormatReader> verified(verifyFormat.createReaderFor(file.createInputStream().release(), true));
            return verified != nullptr && verified->lengthInSamples == length;
        };
        const bool passed = run();
        const bool cleaned = directory.deleteRecursively();
        return passed && cleaned ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-action-search")
    {
        juce::PopupMenu nested, disabled, source;
        nested.addItem(12, "Toggle Match", true, true);
        nested.addItem(13, "Unavailable Match", false);
        disabled.addItem(14, "Hidden Match");
        source.addSubMenu("Reference", nested);
        source.addSubMenu("Disabled", disabled, false);
        source.addItem(285, "Search Actions");
        auto results = makeActionSearchResults(source, "mAtCh", 285);
        bool ticked = false, disabledLeaf = false, disabledParent = false, searchAgain = false;
        juce::PopupMenu::MenuItemIterator iterator(results);
        while (iterator.next())
        {
            const auto& item = iterator.getItem();
            if (item.itemID == 12)
                ticked = item.isEnabled && item.isTicked && item.text == "Reference / Toggle Match";
            else if (item.itemID == 13)
                disabledLeaf = !item.isEnabled;
            else if (item.itemID == 14)
                disabledParent = !item.isEnabled;
            else if (item.itemID == 285)
                searchAgain = true;
        }
        auto categoryResults = makeActionSearchResults(source, "reference", 285);
        juce::PopupMenu::MenuItemIterator categories(categoryResults);
        bool categoryMatch = false;
        while (categories.next())
            categoryMatch |= categories.getItem().itemID == 12;
        auto noResults = makeActionSearchResults(source, "not found", 285);
        juce::PopupMenu::MenuItemIterator missing(noResults);
        bool noMatch = false;
        while (missing.next())
            noMatch |= missing.getItem().itemID == -1 && !missing.getItem().isEnabled;
        return ticked && disabledLeaf && disabledParent && searchAgain && categoryMatch && noMatch ? 0 : 1;
    }

    if (argc > 1 && juce::String(argv[1]) == "--verify-truncation")
    {
        constexpr int sampleRate = 8000;
        constexpr int limit = sampleRate * 600;
        const auto temporary = juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getNonexistentChildFile("smartass-truncation-test", ".wav");
        bool success = true;
        for (const int samples : { limit - 1, limit, limit + 1 })
        {
            {
                juce::WavAudioFormat format;
                auto stream = temporary.createOutputStream();
                if (stream == nullptr)
                    return 1;
                std::unique_ptr<juce::AudioFormatWriter> writer(
                    format.createWriterFor(stream.get(), sampleRate, 1, 16, {}, 0));
                if (writer == nullptr)
                    return 1;
                stream.release();
                juce::AudioBuffer<float> block(1, 8000);
                block.clear();
                for (int position = 0; position < samples; position += block.getNumSamples())
                    if (!writer->writeFromAudioSampleBuffer(
                            block, 0, std::min(block.getNumSamples(), samples - position)))
                        success = false;
            }
            const auto audio = aiautopan::ReferenceAnalyzer::loadAudioForAudition(temporary, -14.0f);
            success = success && audio && audio->valid
                && audio->truncated == (samples > limit)
                && audio->stereoBuffer.getNumSamples() == std::min(samples, limit);
            if (!temporary.deleteFile())
                success = false;
        }
        return success ? 0 : 1;
    }

    juce::File outDir(argc > 1 ? argv[1] : ".");
    outDir.createDirectory();

    AIAutoPanAudioProcessor proc;
    proc.prepareToPlay(44100.0, 512);

    proc.setCustomTrackName("Supersaw Lead");
    // Feed ~1.2s of rich harmonic stereo audio so LUFS, Key, Spectrum, and 3D Radar are alive
    juce::AudioBuffer<float> buf(2, 512);
    for (int blk = 0; blk < 100; ++blk)
    {
        for (int i = 0; i < 512; ++i)
        {
            const float t = static_cast<float>(blk * 512 + i) / 44100.0f;
            const float lSig = 0.28f * std::sin(2.0f * 3.14159265f * 220.0f * t)
                             + 0.16f * std::sin(2.0f * 3.14159265f * 440.0f * t)
                             + 0.12f * std::sin(2.0f * 3.14159265f * 1320.0f * t)
                             + 0.09f * std::sin(2.0f * 3.14159265f * 3200.0f * t);
            const float rSig = 0.24f * std::sin(2.0f * 3.14159265f * 220.0f * t + 0.40f)
                             + 0.15f * std::sin(2.0f * 3.14159265f * 440.0f * t + 0.25f)
                             + 0.14f * std::sin(2.0f * 3.14159265f * 2400.0f * t)
                             + 0.08f * std::sin(2.0f * 3.14159265f * 4800.0f * t);
            buf.setSample(0, i, lSig);
            buf.setSample(1, i, rSig);
        }
        juce::MidiBuffer midi;
        proc.processBlock(buf, midi);
    }

    // Emulate active linked multi-track session in MixBusIPC so meters, Mix Doctor, and Linked count populate
    aiautopan::MixBusIPC liveIpc;
    {
        uint32_t ep = 0, af = 0;
        aiautopan::MasterConductorState mc {};
        auto addLivePeer = [&](uint64_t id, const char* name, aiautopan::InstrumentRole r, int pri,
                               float pan, float rmsDb, float fundHz, int midiN) {
            aiautopan::MixTrackSnapshot p;
            p.instanceId = id;
            p.trackName = name;
            p.role = r;
            p.userPriority = pri;
            p.isActive = 1;
            p.rmsDb = rmsDb;
            p.rmsLinear = std::pow(10.0f, rmsDb / 20.0f);
            p.shortTermLufs = rmsDb + 1.5f;
            p.integratedLufs = rmsDb + 1.2f;
            p.dynamicRangePlr = 8.8f;
            p.fundamentalHz = fundHz;
            p.midiNote = midiN;
            p.currentPan = pan;
            p.targetPan = pan;
            p.currentWidth = 1.0f;
            p.bandEnergies = { r == aiautopan::InstrumentRole::Kick ? 0.45f : 0.08f,
                               r == aiautopan::InstrumentRole::Sub808 ? 0.42f : 0.12f,
                               0.18f, 0.22f, 0.24f, 0.18f, 0.12f, 0.08f };
            (void) liveIpc.syncAndSnapshot(p, false, false, ep, af, mc);
        };
        addLivePeer(7701, "Kick Punch",  aiautopan::InstrumentRole::Kick,           1,  0.0f, -10.5f,  55.0f, 33);
        addLivePeer(7702, "Sub 808",     aiautopan::InstrumentRole::Sub808,         1,  0.0f, -12.0f,  55.0f, 33);
        addLivePeer(7703, "Lead Vocal",  aiautopan::InstrumentRole::VocalLead,      1,  0.0f, -13.5f, 220.0f, 57);
        addLivePeer(7704, "Pad Lush",    aiautopan::InstrumentRole::PadFXRiser,     3, -0.62f,-18.0f, 330.0f, 64);
        addLivePeer(7705, "Master Bus",  aiautopan::InstrumentRole::MasterBus,      0,  0.0f, -11.0f,  55.0f, -1);
        liveIpc.publishSidechainEnvelope(true, true, 0.65f);
    }

    std::unique_ptr<juce::AudioProcessorEditor> ed(proc.createEditor());
    auto* editor = dynamic_cast<AIAutoPanAudioProcessorEditor*>(ed.get());
    if (editor == nullptr)
        return 1;

    editor->setVisible(true);
    editor->setBounds(0, 0, editor->getWidth(), editor->getHeight());

    auto pumpUiMs = [](int ms) {
#if defined(_WIN32)
        const ULONGLONG endTick = GetTickCount64() + static_cast<ULONGLONG>(ms);
        while (GetTickCount64() < endTick)
        {
            MSG msg {};
            while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE))
            {
                TranslateMessage(&msg);
                DispatchMessageA(&msg);
            }
            Sleep(10);
        }
#endif
    };

    // Pump timer + UI updates while feeding audio blocks so live meters & solver state render
    for (int p = 0; p < 4; ++p)
    {
        juce::MidiBuffer midi;
        proc.processBlock(buf, midi);
        pumpUiMs(55);
    }

    auto saveShot = [&](const juce::String& name) {
        pumpUiMs(50);
        auto img = editor->createComponentSnapshot(editor->getLocalBounds());
        juce::File f = outDir.getChildFile(name);
        f.deleteFile();
        juce::FileOutputStream fos(f);
        if (fos.openedOk())
        {
            juce::PNGImageFormat png;
            png.writeImageToStream(img, fos);
        }
    };

    // Shot 1: Pro Studio View (Spatial & 3D)
    saveShot("SmartassVST_1_ProStudioView.png");

    // Shot 2: Tone & EQ Tab
    editor->setActiveProTab(1);
    saveShot("SmartassVST_2_ToneEQView.png");

    // Shot 3: Dynamics Tab
    editor->setActiveProTab(2);
    saveShot("SmartassVST_3_DynamicsView.png");

    // Shot 4: Space & 4-Stem Tab
    editor->setActiveProTab(3);
    saveShot("SmartassVST_4_Space4StemView.png");

    for (uint64_t id : { 7701ull, 7702ull, 7703ull, 7704ull, 7705ull })
        liveIpc.unregisterInstance(id);

    // Optional verification flag: render Master Bus + linked track peers in AI Summary Page (Easy & Pro entry)
    if (argc > 2 && juce::String(argv[2]) == "--verify-master-summary")
    {
        if (auto* pRole = proc.getAPVTS().getParameter("roleOverride"))
        {
            const float roleVal = static_cast<float>(1 + static_cast<int>(aiautopan::InstrumentRole::MasterBus));
            pRole->setValueNotifyingHost(pRole->convertTo0to1(roleVal));
        }
        proc.setCustomTrackName("Master Bus");

        auto pumpMs = [](int ms) {
#if defined(_WIN32)
            const ULONGLONG endTick = GetTickCount64() + static_cast<ULONGLONG>(ms);
            while (GetTickCount64() < endTick)
            {
                MSG msg {};
                while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE))
                {
                    TranslateMessage(&msg);
                    DispatchMessageA(&msg);
                }
                Sleep(10);
            }
#endif
        };

        // Let timerCallback() promote atomicMasterBusMode before running Master processBlock()
        pumpMs(60);
        for (int b = 0; b < 4; ++b)
        {
            juce::MidiBuffer midi;
            proc.processBlock(buf, midi);
        }

        aiautopan::MixBusIPC ipc;
        uint32_t ep = 0, af = 0;
        aiautopan::MasterConductorState mc {};

        auto pushPeer = [&](uint64_t id, const char* name, aiautopan::InstrumentRole r, int pri,
                            float pan, float width, float gainDb, float hpf, float scDb, float compDb,
                            float mudDb, float eqMid, float eqHigh, float ott, float verb,
                            bool bypass = false, bool lpOnly = false, bool phaseGuard = false) {
            aiautopan::MixTrackSnapshot peer;
            peer.instanceId = id;
            peer.trackName = name;
            peer.role = r;
            peer.userPriority = pri;
            peer.isActive = true;
            peer.shortTermLufs = -14.2f;
            peer.rmsDb = -16.8f;
            peer.dynamicRangePlr = 9.4f;
            peer.midiNote = 57;
            peer.fundamentalHz = 220.0f;
            peer.currentPan = pan;
            peer.currentWidth = width;
            peer.autoGainDb = gainDb;
            peer.mixPct = 100.0f;
            peer.hpfHz = hpf;
            peer.sidechainGrDb = scDb;
            peer.compGrDb = compDb;
            peer.mudDipDb = mudDb;
            peer.surgicalDipDb = -2.8f;
            peer.surgicalDipHz = 1800.0f;
            peer.deHarshDb = -1.6f;
            peer.resonanceFreqHz = 3600.0f;
            peer.eq6Db = { 0.0f, -0.8f, mudDb, eqMid, eqHigh, 1.2f };
            peer.ottPct = ott;
            peer.satPct = 18.0f;
            peer.reverbPct = verb;
            peer.aiBypassed = bypass;
            peer.levelPanOnly = lpOnly;
            peer.phaseGuardActive = phaseGuard;
            peer.bassMonoEnabled = !bypass && !lpOnly;
            peer.channelFeaturesMask = (!bypass && !lpOnly)
                ? static_cast<uint8_t>((id == 8801 || id == 8802 ? 2u : 0u) | (id == 8803 ? 7u : 0u))
                : 0u;
            (void) ipc.syncAndSnapshot(peer, false, false, ep, af, mc);
        };

        pushPeer(8801, "Kick Punch", aiautopan::InstrumentRole::Kick, 1, 0.0f, 0.90f, 1.2f, 28.0f, 0.0f, -2.5f, 0.0f, 0.8f, 1.0f, 10.0f, 0.0f);
        pushPeer(8802, "Lead Vocal", aiautopan::InstrumentRole::VocalLead, 1, 0.0f, 1.05f, 2.4f, 95.0f, 0.0f, -3.2f, -1.5f, 2.2f, 2.5f, 28.0f, 14.0f, false, false, false);
        pushPeer(8803, "Supersaw Wide", aiautopan::InstrumentRole::SupersawChords, 2, 0.58f, 0.72f, -2.8f, 125.0f, -3.4f, -1.8f, -2.6f, -1.9f, -1.1f, 8.0f, 6.0f, false, false, true);
        pushPeer(8804, "Perc Stem LP", aiautopan::InstrumentRole::Percussion, 3, -0.45f, 1.0f, -1.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, true, false);
        pushPeer(8805, "FX Swell Byp", aiautopan::InstrumentRole::PadFXRiser, 3, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, true, false, false);

        pumpMs(140);
        editor->setActiveProTab(4);
        pumpMs(80);
        saveShot("MasterSummary_Verification.png");

        for (uint64_t id = 8801; id <= 8805; ++id)
            ipc.unregisterInstance(id);
    }

    if (argc > 2 && juce::String(argv[2]) == "--stress-test")
    {
        auto pumpUi = [](int ms) {
#if defined(_WIN32)
            const ULONGLONG endTick = GetTickCount64() + static_cast<ULONGLONG>(ms);
            while (GetTickCount64() < endTick)
            {
                MSG msg {};
                while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE))
                {
                    TranslateMessage(&msg);
                    DispatchMessageA(&msg);
                }
                Sleep(5);
            }
#endif
        };

        // Spawn 6 real VST3 processors: Kick, Vocal, Saw, Perc (Mono 1->2), Bus (4-in AuxSC->2), Master Bus
        std::array<std::unique_ptr<AIAutoPanAudioProcessor>, 6> procs;
        for (size_t i = 0; i < 6; ++i)
            procs[i] = std::make_unique<AIAutoPanAudioProcessor>();

        const char* names[6] = { "Kick", "Lead Vocal", "Supersaw", "Perc Mono", "Pad AuxSC", "Master Bus" };
        for (size_t i = 0; i < 6; ++i)
            procs[i]->setCustomTrackName(names[i]);

        if (auto* pMasterRole = procs[5]->getAPVTS().getParameter("roleOverride"))
            pMasterRole->setValueNotifyingHost(pMasterRole->convertTo0to1(static_cast<float>(1 + static_cast<int>(aiautopan::InstrumentRole::MasterBus))));

        // Configure Mono 1-in -> 2-out layout on procs[3] and 4-in (Stereo + Stereo AuxSC) -> 2-out on procs[4]
        {
            juce::AudioProcessor::BusesLayout monoLay;
            monoLay.inputBuses = { juce::AudioChannelSet::mono(), juce::AudioChannelSet::disabled() };
            monoLay.outputBuses = { juce::AudioChannelSet::stereo() };
            if (procs[3]->isBusesLayoutSupported(monoLay))
                procs[3]->setBusesLayout(monoLay);

            juce::AudioProcessor::BusesLayout scLay;
            scLay.inputBuses = { juce::AudioChannelSet::stereo(), juce::AudioChannelSet::stereo() };
            scLay.outputBuses = { juce::AudioChannelSet::stereo() };
            if (procs[4]->isBusesLayoutSupported(scLay))
                procs[4]->setBusesLayout(scLay);
        }

        // Open real Editor UI windows on Master Bus and Supersaw
        std::unique_ptr<juce::AudioProcessorEditor> edMaster(procs[5]->createEditor());
        std::unique_ptr<juce::AudioProcessorEditor> edSaw(procs[2]->createEditor());
        auto* masterEditor = dynamic_cast<AIAutoPanAudioProcessorEditor*>(edMaster.get());
        auto* sawEditor = dynamic_cast<AIAutoPanAudioProcessorEditor*>(edSaw.get());
        if (masterEditor == nullptr || sawEditor == nullptr)
        {
            std::cerr << "FAIL: Could not create Stress Test Editors!\n";
            return 1;
        }
        masterEditor->setVisible(true);
        sawEditor->setVisible(true);

        // Immediately verify zero-lag PDC updates on live parameter toggles!
        auto setBoolP = [](AIAutoPanAudioProcessor& p, const char* id, bool val) {
            if (auto* param = p.getAPVTS().getParameter(id))
                param->setValueNotifyingHost(val ? 1.0f : 0.0f);
        };
        procs[2]->prepareToPlay(44100.0, 512);
        {
            juce::AudioBuffer<float> tmpB(2, 512);
            tmpB.clear();
            juce::MidiBuffer m;
            setBoolP(*procs[2], "lookaheadDynamics", true);
            setBoolP(*procs[2], "linearPhaseChannel", false);
            setBoolP(*procs[2], "levelPanOnly", false);
            procs[2]->processBlock(tmpB, m);
            const int latLa = procs[2]->getLatencySamples();

            setBoolP(*procs[2], "linearPhaseChannel", true);
            procs[2]->processBlock(tmpB, m);
            const int latLaLin = procs[2]->getLatencySamples();

            setBoolP(*procs[2], "levelPanOnly", true);
            procs[2]->processBlock(tmpB, m);
            const int latLp = procs[2]->getLatencySamples();

            if (!(latLa >= 100 && latLaLin == latLa + 32 && latLp == 0))
            {
                std::cerr << "FAIL: Instant first-block PDC failed: LA=" << latLa << " Lin=" << latLaLin << " LP=" << latLp << "\n";
                return 1;
            }
            setBoolP(*procs[2], "levelPanOnly", false);
        }

        // Multi-rate, irregular-block + NaN AuxSC poison + UI chaos loop
        static constexpr double kRates[3] = { 44100.0, 192000.0, 48000.0 };
        static constexpr int kBlks[5] = { 1, 64, 512, 1024, 4096 };
        bool allAudioFinite = true;
        int totalBlocks = 0;

        for (int rIdx = 0; rIdx < 3; ++rIdx)
        {
            const double sr = kRates[rIdx];
            for (size_t i = 0; i < 6; ++i)
                procs[i]->prepareToPlay(sr, 512);

            for (int blk = 0; blk < 30; ++blk)
            {
                const int nSamp = kBlks[blk % 5];
                juce::MidiBuffer midi;
                for (size_t i = 0; i < 6; ++i)
                {
                    const int nCh = (i == 4) ? 4 : 2;
                    juce::AudioBuffer<float> io(nCh, nSamp);
                    for (int s = 0; s < nSamp; ++s)
                    {
                        const float f = 90.0f + 180.0f * static_cast<float>(i);
                        const float v = ((blk == 5 && s % 13 == 0) ? 5.0f : 0.25f)
                                      * std::sin(2.0f * 3.14159265f * f * static_cast<float>(s) / static_cast<float>(sr));
                        io.setSample(0, s, v);
                        io.setSample(1, s, (i == 3) ? 0.0f : v * 0.8f); // i==3 tests mono->stereo path
                        if (nCh == 4)
                        {
                            io.setSample(2, s, (blk == 2 && s % 5 == 0) ? std::numeric_limits<float>::quiet_NaN() : 0.3f * v);
                            io.setSample(3, s, (blk == 2 && s % 7 == 0) ? std::numeric_limits<float>::infinity() : 0.3f * v);
                        }
                    }
                    procs[i]->processBlock(io, midi);
                    ++totalBlocks;
                    for (int ch = 0; ch < 2; ++ch)
                        for (int s = 0; s < nSamp; ++s)
                            if (!std::isfinite(io.getSample(ch, s)))
                                allAudioFinite = false;
                }

                if (blk % 10 == 0)
                {
                    setBoolP(*procs[5], "linearPhaseMaster", (blk % 20 == 0));
                    pumpUi(45);
                }
            }
        }

        // Populate 94 virtual peer tracks alongside the 6 live plugins (= 100 linked tracks!) to stress-test full 100-channel UI & IPC
        aiautopan::MixBusIPC stressBus;
        uint32_t sEp = 0, sAf = 0;
        aiautopan::MasterConductorState sMc {};
        for (int p = 0; p < 94; ++p)
        {
            aiautopan::MixTrackSnapshot peer;
            peer.instanceId = 95001ull + static_cast<uint64_t>(p);
            peer.trackName = "LiveStem_" + std::to_string(p + 1);
            peer.role = static_cast<aiautopan::InstrumentRole>(p % 10);
            peer.userPriority = (p % 3) + 1;
            peer.isActive = true;
            peer.shortTermLufs = -16.5f;
            peer.rmsDb = -18.5f;
            peer.currentPan = std::clamp(-0.85f + 1.7f * (static_cast<float>(p % 9) / 8.0f), -1.0f, 1.0f);
            peer.currentWidth = 1.0f;
            peer.bandEnergies = { 0.1f, 0.2f, 0.25f, 0.3f, 0.28f, 0.2f, 0.12f, 0.08f };
            (void) stressBus.syncAndSnapshot(peer, false, false, sEp, sAf, sMc);
        }
        pumpUi(90);

        // UI & State serialization stress on live Master Bus Editor (min/max resizes + 100-track MasterSummaryPage)
        masterEditor->setBounds(0, 0, 1054, 686);
        pumpUi(30);
        masterEditor->setActiveProTab(4); // Open Master Summary Page (20 pages @ 5 cards/page)
        pumpUi(50);
        masterEditor->setBounds(0, 0, 1860, 1212);
        pumpUi(30);
        masterEditor->setBounds(0, 0, 1240, 808);
        pumpUi(30);
        masterEditor->setActiveProTab(2); // Return to Mix View
        pumpUi(30);

        // Exercise v50.0 Dynamic AutoMix + Master Listen + Finalize + Pre/Post AutoMix A/B on live Master Bus instance
        setBoolP(*procs[5], "autoMixDynamic", true);
        procs[5]->toggleMasterListenAndMix();
        pumpUi(90);
        procs[5]->toggleMasterListenAndMix();
        pumpUi(60);
        procs[5]->toggleAutoMixAB();
        pumpUi(40);
        procs[5]->toggleAutoMixAB();
        pumpUi(40);
        setBoolP(*procs[5], "autoMixDynamic", false);

        for (int p = 0; p < 94; ++p)
            stressBus.unregisterInstance(95001ull + static_cast<uint64_t>(p));
        pumpUi(40);

        // v51.1: Verify enabling, disabling & changing global functions updates ALL 6 instances immediately (<10 ms)
        auto setFloatP = [](AIAutoPanAudioProcessor& p, const char* id, float plainVal) {
            if (auto* param = p.getAPVTS().getParameter(id))
            {
                param->beginChangeGesture();
                param->setValueNotifyingHost(param->convertTo0to1(plainVal));
                param->endChangeGesture();
            }
        };
        setBoolP(*procs[0], "linearPhaseChannel", true);
        setBoolP(*procs[0], "lookaheadDynamics", false);
        setBoolP(*procs[0], "staticMixLocked", true);
        setBoolP(*procs[0], "autoWidthFit", true);
        setBoolP(*procs[0], "monoCheck", true);
        setFloatP(*procs[0], "mixStyle", 1.0f);
        setFloatP(*procs[0], "vocalForwardDb", 2.5f);
        pumpUi(10);

        bool allSyncedOn = true;
        for (size_t i = 0; i < 6; ++i)
        {
            const bool lpCh = procs[i]->getAPVTS().getRawParameterValue("linearPhaseChannel")->load() > 0.5f;
            const bool laDy = procs[i]->getAPVTS().getRawParameterValue("lookaheadDynamics")->load() > 0.5f;
            const bool sLck = procs[i]->getAPVTS().getRawParameterValue("staticMixLocked")->load() > 0.5f;
            const bool awf  = procs[i]->getAPVTS().getRawParameterValue("autoWidthFit")->load() > 0.5f;
            const bool mono = procs[i]->getAPVTS().getRawParameterValue("monoCheck")->load() > 0.5f;
            const int  st   = static_cast<int>(procs[i]->getAPVTS().getRawParameterValue("mixStyle")->load());
            const float vfw = procs[i]->getAPVTS().getRawParameterValue("vocalForwardDb")->load();
            if (!lpCh || laDy || !sLck || !awf || !mono || st != 1 || std::abs(vfw - 2.5f) > 0.05f)
                allSyncedOn = false;
        }

        // Now toggle off / change from a DIFFERENT instance (procs[3], closed editor) and verify all disable simultaneously!
        setBoolP(*procs[3], "linearPhaseChannel", false);
        setBoolP(*procs[3], "lookaheadDynamics", true);
        setBoolP(*procs[3], "staticMixLocked", false);
        setBoolP(*procs[3], "autoWidthFit", false);
        setBoolP(*procs[3], "monoCheck", false);
        setFloatP(*procs[3], "mixStyle", 0.0f);
        setFloatP(*procs[3], "vocalForwardDb", -1.5f);
        pumpUi(10);

        bool allSyncedOff = true;
        for (size_t i = 0; i < 6; ++i)
        {
            const bool lpCh = procs[i]->getAPVTS().getRawParameterValue("linearPhaseChannel")->load() > 0.5f;
            const bool laDy = procs[i]->getAPVTS().getRawParameterValue("lookaheadDynamics")->load() > 0.5f;
            const bool sLck = procs[i]->getAPVTS().getRawParameterValue("staticMixLocked")->load() > 0.5f;
            const bool awf  = procs[i]->getAPVTS().getRawParameterValue("autoWidthFit")->load() > 0.5f;
            const bool mono = procs[i]->getAPVTS().getRawParameterValue("monoCheck")->load() > 0.5f;
            const int  st   = static_cast<int>(procs[i]->getAPVTS().getRawParameterValue("mixStyle")->load());
            const float vfw = procs[i]->getAPVTS().getRawParameterValue("vocalForwardDb")->load();
            if (lpCh || !laDy || sLck || awf || mono || st != 0 || std::abs(vfw - (-1.5f)) > 0.05f)
                allSyncedOff = false;
        }
        setFloatP(*procs[0], "vocalForwardDb", 0.0f);
        pumpUi(10);

        if (!allSyncedOn || !allSyncedOff)
        {
            std::cerr << "FAIL: Simultaneous global function sync across all 6 instances failed (on="
                      << (allSyncedOn ? 1 : 0) << ", off=" << (allSyncedOff ? 1 : 0) << ")!\n";
            return 1;
        }

        juce::MemoryBlock stateBlob;
        procs[5]->getStateInformation(stateBlob);
        procs[5]->setStateInformation(stateBlob.getData(), static_cast<int>(stateBlob.getSize()));
        const char corruptXml[] = "NOT_VALID_XML<<<";
        procs[5]->setStateInformation(corruptXml, sizeof(corruptXml));

        for (size_t i = 0; i < 6; ++i)
            procs[i]->releaseResources();

        edMaster.reset();
        edSaw.reset();
        for (size_t i = 0; i < 6; ++i)
            procs[i].reset();

        std::cout << "FULL PLUGIN STRESS TEST -> 6 Live Instances (" << totalBlocks << " blocks) | Finite="
                  << (allAudioFinite ? "YES" : "NO") << " | StateBytes=" << stateBlob.getSize() << "\n";
        if (!allAudioFinite || stateBlob.getSize() < 100)
        {
            std::cerr << "FAIL: Full Plugin Stress Test detected NaN/Inf or invalid state!\n";
            return 1;
        }
    }

    return 0;
}
