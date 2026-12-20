#include "AI/MultiTrackPanSolver.h"
#include "AI/LoudnessGuidance.h"
#include "AI/DynamicMasking.h"
#include "AI/AnalysisCoverage.h"
#include "AI/DirectiveTargetLimits.h"
#include "AI/LoopAnalysisGate.h"
#include "DSP/CompressorMeter.h"
#include "DSP/StandaloneTransport.h"
#include "DSP/StandaloneSourceExchange.h"
#include "DSP/LiveTargetPins.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <thread>

using namespace aiautopan;

int main()
{
    const auto require = [](bool condition, const char* message) {
        if (!condition)
            std::cerr << "FAIL: " << message << '\n';
        return condition;
    };

    if (!require(classifySectionCoverage(100, 0) == SectionCoverage::NotObserved
                 && classifySectionCoverage(100, 49) == SectionCoverage::Limited
                 && classifySectionCoverage(100, 50) == SectionCoverage::Sufficient
                 && classifySectionCoverage(2000, 50) == SectionCoverage::Limited,
                 "coverage must follow the solver's two-second and five-percent section thresholds"))
        return 1;

    if (!require(assessProposalEvidence(0, 0.9f) == ProposalEvidence::Unavailable
                 && assessProposalEvidence(100, std::numeric_limits<float>::quiet_NaN()) == ProposalEvidence::Unavailable
                 && assessProposalEvidence(74, 0.9f) == ProposalEvidence::Limited
                 && assessProposalEvidence(100, 0.49f) == ProposalEvidence::Limited
                 && assessProposalEvidence(75, 0.5f) == ProposalEvidence::Moderate
                 && assessProposalEvidence(75, 0.8f) == ProposalEvidence::Stronger,
                 "proposal evidence must distinguish missing, limited and stronger heuristic inputs"))
        return 1;

    {
        LiveTargetPins pins;
        LiveTargets first, second;
        first.gainDb = -3.0f;
        first.eq.fill(-2.0f);
        second.gainDb = 3.0f;
        second.eq.fill(2.0f);
        constexpr auto enabled = static_cast<uint8_t>(pinGain | pinEq);
        pins.restore(enabled, first);
        pins.applyForAudio({});
        std::atomic<bool> done { false };
        std::thread writer([&] {
            for (int i = 0; i < 20000; ++i)
                pins.restore(enabled, (i & 1) != 0 ? first : second);
            done.store(true, std::memory_order_release);
        });
        bool consistent = true;
        do
        {
            const auto snapshot = pins.snapshot();
            const auto audio = pins.applyForAudio({});
            const float expected = snapshot.targets.gainDb < 0.0f ? -2.0f : 2.0f;
            consistent = consistent && snapshot.mask == enabled
                && (snapshot.targets.gainDb == -3.0f || snapshot.targets.gainDb == 3.0f);
            for (float value : snapshot.targets.eq)
                consistent = consistent && value == expected;
            const float audioExpected = audio.targets.gainDb < 0.0f ? -2.0f : 2.0f;
            consistent = consistent && audio.mask == enabled
                && (audio.targets.gainDb == -3.0f || audio.targets.gainDb == 3.0f);
            for (float value : audio.targets.eq)
                consistent = consistent && value == audioExpected;
        }
        while (!done.load(std::memory_order_acquire));
        writer.join();
        if (!require(consistent, "pin state snapshots must not mix concurrent restores"))
            return 1;
        const auto applied = pins.applyForAudio({});
        if (!require(applied.mask == enabled && applied.targets.gainDb == -3.0f
                     && applied.targets.eq[0] == -2.0f,
                     "audio snapshot must converge to the latest completed restore"))
            return 1;
        const auto otherMask = static_cast<uint8_t>(pinPan | pinCompressor);
        second.pan = 0.8f;
        second.compressor = { -20.0f, 4.0f, 15.0f, 90.0f, 2.0f, 0.5f };
        done.store(false);
        std::thread maskWriter([&] {
            for (int i = 0; i < 20000; ++i)
                pins.restore((i & 1) != 0 ? enabled : otherMask, (i & 1) != 0 ? first : second);
            done.store(true, std::memory_order_release);
        });
        consistent = true;
        do
        {
            const auto audio = pins.applyForAudio({});
            if (audio.mask == enabled)
                consistent = consistent && audio.targets.gainDb == -3.0f && audio.targets.eq[0] == -2.0f;
            else if (audio.mask == otherMask)
                consistent = consistent && audio.targets.pan == 0.8f && audio.targets.compressor == second.compressor;
            else
                consistent = false;
        }
        while (!done.load(std::memory_order_acquire));
        maskWriter.join();
        if (!require(consistent, "audio pin masks and values must come from the same completed restore"))
            return 1;
        second.eq[2] = std::numeric_limits<float>::quiet_NaN();
        if (!require(pins.restore(enabled, second) == pinGain
                     && pins.snapshot().mask == pinGain,
                     "invalid restored pin groups must be omitted without discarding valid groups"))
            return 1;
    }

    {
        SharedTrackDirective proposal;
        proposal.assignedGainDb = 9.0f;
        proposal.assignedPan = -0.9f;
        proposal.assignedCompRatio = 8.0f;
        proposal.assignedEq6Db[0] = 9.0f;
        proposal.assignedEq6Db[1] = -9.0f;
        proposal.assignedUnmask24Db[0] = -9.0f;
        proposal.assignedMasking24Db[1] = 9.0f;
        proposal.hasSectionAutomation = 1;
        proposal.sectionGainTrimDb[0] = 4.0f;
        proposal.sectionEq6TrimDb[0][0] = 4.0f;
        proposal.sectionEq6TrimDb[0][1] = -4.0f;
        const auto unrestricted = limitDirectiveTargets(proposal, 0);
        const auto moderate = limitDirectiveTargets(proposal, 1);
        const auto conservative = limitDirectiveTargets(proposal, 2);
        if (!require(unrestricted && unrestricted->assignedGainDb == 9.0f
                     && moderate && moderate->assignedGainDb == 6.0f && moderate->assignedPan == -0.75f
                     && moderate->assignedEq6Db[0] == 6.0f && moderate->assignedUnmask24Db[0] == -6.0f
                     && moderate->assignedCompRatio == 4.0f && moderate->sectionGainTrimDb[0] == 0.0f
                     && moderate->sectionEq6TrimDb[0][0] == 0.0f && moderate->sectionEq6TrimDb[0][1] == 0.0f
                     && conservative && conservative->assignedGainDb == 3.0f
                     && conservative->assignedPan == -0.5f && conservative->assignedCompRatio == 2.0f,
                     "incoming target limits must bound proposed targets and section adjustments"))
            return 1;
        proposal.assignedGainDb = -9.0f;
        proposal.gainOnly = 1;
        if (!require(limitDirectiveTargets(proposal, 2)->assignedGainDb == -3.0f,
                     "gain-only directives must respect the target limit"))
            return 1;
        proposal.gainOnly = 0;
        proposal.eqOnly = 1;
        if (!require(limitDirectiveTargets(proposal, 2)->assignedEq6Db[0] == 3.0f,
                     "EQ-only directives must respect the target limit"))
            return 1;
        proposal.assignedEq6Db[0] = std::numeric_limits<float>::quiet_NaN();
        if (!require(!limitDirectiveTargets(proposal, 2), "non-finite limited targets must be rejected"))
            return 1;
    }

    {
        LoopAnalysisGate gate(0.0, 4.0);
        using State = LoopAnalysisGate::State;
        if (!require(gate.update(false, false, 0.0, true, 0.0, 4.0, 0.25) == State::Waiting,
                     "loop analysis must wait for playback"))
            return 1;
        for (int tick = 0; tick < 40; ++tick)
            if (!require(gate.update(true, true, tick * 0.1, true, 0.0, 4.0, 0.25) == State::Waiting,
                         "loop analysis must wait for a boundary before collecting"))
                return 1;
        if (!require(gate.update(true, true, 0.0, true, 0.0, 4.0, 0.25) == State::Collecting,
                     "loop analysis must begin at the first wrap"))
            return 1;
        for (int tick = 1; tick < 40; ++tick)
            if (!require(gate.update(true, true, tick * 0.1, true, 0.0, 4.0, 0.25) == State::Collecting,
                         "loop analysis must collect the whole cycle"))
                return 1;
        if (!require(gate.update(true, true, 0.0, true, 0.0, 4.0, 0.25) == State::Complete,
                     "loop analysis must finish only after a full cycle"))
            return 1;
        LoopAnalysisGate seek(0.0, 4.0), changed(0.0, 4.0), stopped(0.0, 4.0);
        seek.update(true, true, 1.0, true, 0.0, 4.0, 0.25);
        stopped.update(true, true, 1.0, true, 0.0, 4.0, 0.25);
        if (!require(seek.update(true, true, 2.0, true, 0.0, 4.0, 0.25) == State::Aborted
                     && changed.update(true, true, 1.0, true, 0.0, 5.0, 0.25) == State::Aborted
                     && stopped.update(false, false, 0.0, true, 0.0, 4.0, 0.25) == State::Aborted,
                     "loop analysis must cancel on seeks, loop changes or transport stop"))
            return 1;
    }

    {
        StandaloneSourceExchange<int> exchange;
        auto first = std::make_shared<const int>(1);
        std::weak_ptr<const int> firstLifetime = first;
        exchange.publish(first);
        first.reset();
        std::atomic<bool> acquired { false }, release { false }, readSucceeded { false };
        std::thread audioThread([&] {
            const auto reading = exchange.readAudio();
            acquired.store(true);
            while (!release.load())
                std::this_thread::yield();
            readSucceeded.store(*reading.get()->source == 1);
        });
        while (!acquired.load())
            std::this_thread::yield();
        exchange.publish(std::make_shared<const int>(2));
        exchange.publish(std::make_shared<const int>(3));
        const bool retained = !firstLifetime.expired();
        release.store(true);
        audioThread.join();
        if (!require(retained && readSucceeded.load() && *exchange.currentOnMessageThread()->source == 3,
                     "loading another song must not destroy a source still used by the audio thread"))
            return 1;
        exchange.publish(std::make_shared<const int>(4));
        if (!require(firstLifetime.expired(),
                     "retired songs must be released after the audio thread stops using them"))
            return 1;
    }

    {
        const float left[] { 1.0f, 2.0f, 3.0f };
        const float right[] { -1.0f, -2.0f, -3.0f };
        float outputLeft[5] {}, outputRight[5] {};
        double position = 0.0;
        const bool stillPlaying = renderStandaloneTransport(left, right, 3, outputLeft, outputRight,
                                                             5, 1.0, false, position);
        if (!require(!stillPlaying && position == 3.0
                     && outputLeft[0] == 1.0f && outputLeft[1] == 2.0f
                     && outputLeft[2] == 3.0f && outputLeft[3] == 0.0f && outputLeft[4] == 0.0f
                     && outputRight[2] == -3.0f && outputRight[3] == 0.0f,
                     "standalone playback must play the final sample and silence the rest"))
            return 1;

        position = 0.0;
        const bool firstBlock = renderStandaloneTransport(left, right, 3, outputLeft, outputRight,
                                                           2, 1.0, false, position);
        const bool lastBlock = renderStandaloneTransport(left, right, 3, outputLeft + 2, outputRight + 2,
                                                          1, 1.0, false, position);
        if (!require(firstBlock && !lastBlock && position == 3.0 && outputLeft[2] == 3.0f,
                     "standalone playback must stop at an exact block boundary after the final sample"))
            return 1;

        position = 2.5;
        const bool looping = renderStandaloneTransport(left, right, 3, outputLeft, outputRight,
                                                        2, 1.25, true, position);
        if (!require(looping && std::abs(outputLeft[0] - 2.0f) < 1e-6f
                     && std::abs(outputLeft[1] - 1.75f) < 1e-6f
                     && std::abs(outputRight[0] + 2.0f) < 1e-6f
                     && std::abs(position - 2.0) < 1e-9,
                     "standalone loops must interpolate across the seam and retain fractional position"))
            return 1;

        position = 2.5;
        const bool firstLoopBlock = renderStandaloneTransport(left, right, 3, outputLeft, outputRight,
                                                               1, 1.25, true, position);
        const bool secondLoopBlock = renderStandaloneTransport(left, right, 3, outputLeft + 1, outputRight + 1,
                                                                1, 1.25, true, position);
        if (!require(firstLoopBlock && secondLoopBlock && std::abs(outputLeft[0] - 2.0f) < 1e-6f
                     && std::abs(outputLeft[1] - 1.75f) < 1e-6f && std::abs(position - 2.0) < 1e-9,
                     "loop output must be independent of audio block boundaries"))
            return 1;

        position = 0.0;
        const bool wrapped = renderStandaloneTransport(left, right, 3, outputLeft, outputRight,
                                                        2, 4.25, true, position);
        if (!require(wrapped && outputLeft[0] == 1.0f && std::abs(outputLeft[1] - 2.25f) < 1e-6f
                     && std::abs(position - 2.5) < 1e-9,
                     "standalone loops must preserve overshoot even when the step exceeds the source length"))
            return 1;
    }

    const auto emptySong = makeWholeSongAccumulatorSnapshot();
    if (!require(std::abs(compressorMixedReductionDb(-6.0f, 0.0f)) < 1e-5f
                 && std::abs(compressorMixedReductionDb(-6.0f, 1.0f) + 6.0f) < 1e-5f
                 && std::abs(compressorMixedReductionDb(-6.0f, 0.5f) + 2.488f) < 0.01f
                 && compressorMixedReductionDb(2.0f, 1.0f) == 0.0f,
                 "compression meter must reflect wet/dry attenuation before makeup"))
        return 1;
    if (!require(emptySong.shortTermLufs == 0.0f && emptySong.dynamicRangePlr == 0.0f
                 && emptySong.centroidNorm == 0.0f && emptySong.flatness == 0.0f
                 && emptySong.transientRatio == 0.0f && emptySong.stereoCorrelation == 0.0f
                 && emptySong.band3Corr[0] == 0.0f && emptySong.maxTruePeakDbTp == -90.0f,
                 "whole-song averages must start from zero while held peak remains unavailable"))
        return 1;

    MixTrackSnapshot lead;
    lead.instanceId = 901;
    lead.role = InstrumentRole::VocalLead;
    lead.roleConfidence = 1.0f;
    lead.rmsLinear = 0.1f;
    lead.rmsDb = -20.0f;
    lead.isActive = true;
    lead.userPriority = 1;
    lead.bandEnergies.fill(0.125f);
    lead.bands24.fill(0.2f);
    auto backing = lead;
    backing.instanceId = 902;
    backing.role = InstrumentRole::PadFXRiser;
    backing.userPriority = 3;
    backing.currentPan = 0.2f;

    MultiTrackPanSolver solver;
    SolverSettings settings;
    settings.dynamicAutoMixMode = true;
    settings.sectionStats.resize(2);
    for (auto& stats : settings.sectionStats)
    {
        stats.activeFrames = 100;
        stats.sectionFrames[1] = 50;
        stats.activeFrac[1] = 0.5f;
    }

    const auto normal = solver.computeMasterMixDirectives({ lead, backing }, settings);
    settings.sectionStats[1].rmsRatio[1] = 2.0f;
    const auto louderSection = solver.computeMasterMixDirectives({ lead, backing }, settings);
    settings.sectionStats[1].sectionFrames[1] = 49;
    const auto shortSection = solver.computeMasterMixDirectives({ lead, backing }, settings);
    if (!require(normal.size() == 2 && louderSection.size() == 2 && shortSection.size() == 2,
                 "expected two whole-song directives"))
        return 1;
    const bool hasActualMask = std::any_of(std::begin(normal[1].assignedMasking24Db),
                                           std::end(normal[1].assignedMasking24Db),
                                           [](float value) { return value < -0.01f; });
    if (!require(normal[1].hasSeparatedMasking24 != 0 && hasActualMask
                 && isSafeAutoMixDirective(normal[1])
                 && std::abs(combineDynamicMaskingDb(-3.0f, -2.0f, 0.0f) + 1.0f) < 1e-5f
                 && std::abs(combineDynamicMaskingDb(-3.0f, -2.0f, 0.5f) + 2.0f) < 1e-5f
                 && std::abs(combineDynamicMaskingDb(-3.0f, -2.0f, 1.0f) + 3.0f) < 1e-5f
                 && std::abs(combineDynamicMaskingDb(-3.0f, -2.0f, 2.0f) + 3.0f) < 1e-5f,
                 "masking cuts must follow activity while independent tonal cuts remain"))
        return 1;
    if (!require(std::abs(combineDynamicMaskingDb(-1.0f, -2.0f, 0.0f) - 1.0f) < 1e-5f,
                 "independent tonal boosts must remain when masking stops"))
        return 1;
    SharedTrackDirective boostDirective;
    boostDirective.assignedGainDb = 2.0f;
    boostDirective.hasSeparatedMasking24 = 1;
    boostDirective.assignedUnmask24Db[10] = -1.0f;
    boostDirective.assignedMasking24Db[10] = -2.0f;
    auto invalidMaskDirective = boostDirective;
    invalidMaskDirective.assignedMasking24Db[10] = 0.1f;
    if (!require(!isSafeAutoMixDirective(invalidMaskDirective),
                 "masking component must not contain boosts"))
        return 1;
    auto peakTrack = backing;
    peakTrack.maxTruePeakDbTp = -2.0f;
    limitAutoMixGainForPeak(boostDirective, peakTrack);
    if (!require(std::abs(boostDirective.assignedGainDb) < 1e-5f,
                 "peak budget must account for tonal boosts when masking is inactive"))
        return 1;
    SharedTrackDirective profileProposal;
    profileProposal.assignedGainDb = -4.0f;
    profileProposal.assignedPan = 0.6f;
    profileProposal.assignedEq6Db[2] = -3.0f;
    profileProposal.assignedUnmask24Db[10] = -2.0f;
    profileProposal.assignedMasking24Db[10] = -2.0f;
    profileProposal.hasSeparatedMasking24 = 1;
    auto conservative = profileProposal;
    auto balanced = profileProposal;
    auto creative = profileProposal;
    applyAutoMixProposalProfile(conservative, backing, 0);
    applyAutoMixProposalProfile(balanced, backing, 1);
    applyAutoMixProposalProfile(creative, backing, 2);
    if (!require(std::abs(conservative.assignedGainDb) < std::abs(balanced.assignedGainDb)
                 && std::abs(creative.assignedGainDb) > std::abs(balanced.assignedGainDb)
                 && balanced.assignedPan == profileProposal.assignedPan
                 && std::abs(conservative.assignedPan - backing.currentPan)
                      < std::abs(balanced.assignedPan - backing.currentPan)
                 && std::abs(creative.assignedPan - backing.currentPan)
                      > std::abs(balanced.assignedPan - backing.currentPan)
                 && conservative.assignedMasking24Db[10] == conservative.assignedUnmask24Db[10]
                 && creative.assignedMasking24Db[10] == creative.assignedUnmask24Db[10]
                 && conservative.assignedCompRatio < balanced.assignedCompRatio
                 && creative.assignedCompRatio > balanced.assignedCompRatio
                 && isSafeAutoMixDirective(conservative)
                 && isSafeAutoMixDirective(creative),
                 "proposal profiles must scale moves around the existing pan and preserve safety"))
        return 1;
    if (!require(louderSection[1].sectionGainTrimDb[1] < normal[1].sectionGainTrimDb[1]
                 && std::abs(shortSection[1].sectionGainTrimDb[1] - normal[1].sectionGainTrimDb[1]) < 0.001f,
                 "section compensation requires 50 frames and reduces a louder section"))
        return 1;

    settings.dynamicAutoMixMode = false;
    settings.sectionStats[1].sectionFrames[1] = 50;
    const auto staticLoud = solver.computeMasterMixDirectives({ lead, backing }, settings);
    settings.sectionStats[1].rmsRatio[1] = 1.0f;
    const auto staticNormal = solver.computeMasterMixDirectives({ lead, backing }, settings);
    if (!require(staticLoud[1].staticMixLock != 0
                 && std::abs(staticLoud[1].sectionGainTrimDb[1] - staticNormal[1].sectionGainTrimDb[1]) < 0.001f,
                 "measured section compensation must not change static mode"))
        return 1;

    auto automatic = backing;
    automatic.instanceId = 903;
    automatic.userPriority = 0;
    std::vector<MixTrackSnapshot> summaries { lead, backing, automatic };
    auto liveLead = lead;
    liveLead.isActive = false;
    liveLead.userPriority = 1;
    refreshWholeSongPriorities(summaries, { liveLead });
    const auto priorityProposals = solver.computeMasterMixDirectives(summaries, SolverSettings {});
    if (!require(priorityProposals.size() == 3 && priorityProposals[0].assignedPriority == 1
                 && priorityProposals[1].assignedPriority == 3
                 && priorityProposals[2].assignedPriority >= 1 && priorityProposals[2].assignedPriority <= 3,
                 "explicit priorities must survive whole-song solving"))
        return 1;

    const float consistentRole = getWholeSongRoleConfidence(90.0, 100);
    const float disputedRole = getWholeSongRoleConfidence(45.0, 100);
    if (!require(std::abs(consistentRole - 0.9f) < 1e-5f
                 && std::abs(disputedRole - 0.45f) < 1e-5f
                 && getWholeSongRoleConfidence(0.0, 0) == 0.0f
                 && getWholeSongRoleConfidence(std::numeric_limits<double>::quiet_NaN(), 10) == 0.0f,
                 "whole-song role confidence must reflect detection consistency and missing evidence"))
        return 1;

    auto lowConfidence = backing;
    lowConfidence.roleConfidence = disputedRole;
    const auto confident = solver.computeMasterMixDirectives({ lead, backing }, settings);
    const auto uncertain = solver.computeMasterMixDirectives({ lead, lowConfidence }, settings);
    if (!require(std::abs(uncertain[1].assignedGainDb) <= std::abs(confident[1].assignedGainDb) + 1e-5f
                 && std::abs(uncertain[1].assignedPan - backing.currentPan)
                      <= std::abs(confident[1].assignedPan - backing.currentPan) + 1e-5f,
                 "low role confidence must not increase gain or pan moves"))
        return 1;
    if (!require(uncertain[1].assignedCompMix < confident[1].assignedCompMix
                 && uncertain[1].assignedCompMakeupDb <= confident[1].assignedCompMakeupDb
                 && uncertain[1].saturationAmount < confident[1].saturationAmount
                 && uncertain[1].airLift < confident[1].airLift
                 && uncertain[1].assignedHpfHz <= confident[1].assignedHpfHz,
                 "limited evidence must moderate compression, saturation, air and high-pass proposals"))
        return 1;

    SolverSettings colorSettings;
    colorSettings.mixAnalogConsoleMode = true;
    auto dense = backing;
    dense.dynamicRangePlr = 4.0f;
    dense.bandEnergies[5] = 0.35f;
    auto open = dense;
    open.dynamicRangePlr = 12.0f;
    open.bandEnergies[5] = 0.10f;
    const auto denseProposal = solver.computeMasterMixDirectives({ dense }, colorSettings);
    const auto openProposal = solver.computeMasterMixDirectives({ open }, colorSettings);
    if (!require(denseProposal.size() == 1 && openProposal.size() == 1
                 && denseProposal[0].saturationAmount < openProposal[0].saturationAmount
                 && denseProposal[0].airLift < openProposal[0].airLift,
                 "dense or presence-heavy sources need less proposed harmonic and air processing"))
        return 1;

    auto compressed = backing;
    compressed.dynamicRangePlr = 4.0f;
    compressed.transientRatio = 0.5f;
    auto dynamic = compressed;
    dynamic.dynamicRangePlr = 12.0f;
    colorSettings.aiCompAmount = 0.75f;
    const auto compressedComp = solver.solve({ compressed }, compressed.instanceId, colorSettings);
    const auto dynamicComp = solver.solve({ dynamic }, dynamic.instanceId, colorSettings);
    auto missingPlr = compressed;
    missingPlr.dynamicRangePlr = 0.0f;
    const auto missingPlrComp = solver.solve({ missingPlr }, missingPlr.instanceId, colorSettings);
    if (!require(compressedComp.overSquashGuardTriggered
                 && !missingPlrComp.overSquashGuardTriggered
                 && compressedComp.aiCompRatio < dynamicComp.aiCompRatio
                 && compressedComp.aiCompMakeupDb < dynamicComp.aiCompMakeupDb
                 && compressedComp.aiCompMix < dynamicComp.aiCompMix
                 && compressedComp.aiCompAttackMs >= 18.0f
                 && compressedComp.aiCompReleaseMs >= 70.0f,
                 "dense transient sources must receive gentler compression"))
        return 1;

    const auto pressure = estimateLoudnessPeakPressure(-20.0f, -14.0f, -2.0f, -1.0f);
    const auto thresholdPressure = estimateLoudnessPeakPressure(-18.0f, -14.0f, -2.0f, -1.0f);
    const auto noPressure = estimateLoudnessPeakPressure(-10.0f, -14.0f, -1.0f, -1.0f);
    const auto missingLoudness = estimateLoudnessPeakPressure(-70.0f, -14.0f, -2.0f, -1.0f);
    const auto invalidPeak = estimateLoudnessPeakPressure(
        -20.0f, -14.0f, std::numeric_limits<float>::quiet_NaN(), -1.0f);
    if (!require(pressure && std::abs(*pressure - 5.0f) < 1e-5f
                 && thresholdPressure && std::abs(*thresholdPressure - 3.0f) < 1e-5f
                 && noPressure && *noPressure == 0.0f && !missingLoudness && !invalidPeak,
                 "loudness peak pressure must report overshoot only with valid measurements"))
        return 1;

    auto master = lead;
    master.role = InstrumentRole::MasterBus;
    master.rmsDb = -18.0f;
    master.rmsLinear = 0.125f;
    master.shortTermLufs = -22.0f;
    master.dynamicRangePlr = 12.0f;
    master.maxTruePeakDbTp = -12.0f;
    const auto headroomProfile = solver.computeAutoMasterProfile(master, colorSettings, 100);
    master.maxTruePeakDbTp = -1.0f;
    const auto peakProfile = solver.computeAutoMasterProfile(master, colorSettings, 100);
    master.maxTruePeakDbTp = -90.0f;
    const auto missingPeakProfile = solver.computeAutoMasterProfile(master, colorSettings, 100);
    if (!require(headroomProfile.limiterDriveDb > peakProfile.limiterDriveDb
                 && peakProfile.limiterDriveDb >= 0.0f
                 && peakProfile.limiterDriveDb - 1.0f - peakProfile.limiterCeilingDb <= 2.00001f
                 && std::abs(headroomProfile.limiterDriveDb - missingPeakProfile.limiterDriveDb) < 1e-5f
                 && headroomProfile.limiterCeilingDb == peakProfile.limiterCeilingDb,
                 "master limiter drive must respect held-peak budget without changing its ceiling"))
    {
        std::cerr << "headroom=" << headroomProfile.limiterDriveDb << " peak=" << peakProfile.limiterDriveDb
                  << " missing=" << missingPeakProfile.limiterDriveDb << " ceilings="
                  << headroomProfile.limiterCeilingDb << ',' << peakProfile.limiterCeilingDb << '\n';
        return 1;
    }
    master.shortTermLufs = -4.0f;
    const auto negativeDriveMissing = solver.computeAutoMasterProfile(master, colorSettings, 100);
    master.maxTruePeakDbTp = -1.0f;
    const auto negativeDrivePeak = solver.computeAutoMasterProfile(master, colorSettings, 100);
    if (!require(negativeDriveMissing.limiterDriveDb < 0.0f
                 && negativeDriveMissing.limiterDriveDb == negativeDrivePeak.limiterDriveDb,
                 "peak budget must not interfere with negative limiter drive"))
        return 1;

    SharedTrackDirective directive;
    directive.assignedGainDb = 5.0f;
    directive.assignedEq6Db[0] = 2.0f;
    lead.maxTruePeakDbTp = -2.0f;
    limitAutoMixGainForPeak(directive, lead);
    if (!require(directive.assignedGainDb <= -1.0f, "held peak and EQ boost must limit proposed gain"))
        return 1;
    directive.assignedGainDb = 5.0f;
    directive.staticMixLock = 0;
    directive.hasSectionAutomation = 1;
    directive.sectionGainTrimDb[0] = 1.0f;
    limitAutoMixGainForPeak(directive, lead);
    if (!require(directive.assignedGainDb <= -2.0f, "adaptive section gain must be included in the peak estimate"))
        return 1;
    directive.assignedGainDb = 5.0f;
    directive.assignedCompMakeupDb = 1.0f;
    directive.sectionEq6TrimDb[0][2] = 0.5f;
    limitAutoMixGainForPeak(directive, lead);
    if (!require(directive.assignedGainDb <= -3.5f,
                 "compressor makeup and section EQ boosts must be included in the peak estimate"))
        return 1;
    directive.assignedGainDb = 5.0f;
    lead.maxTruePeakDbTp = std::numeric_limits<float>::quiet_NaN();
    limitAutoMixGainForPeak(directive, lead);
    if (!require(directive.assignedGainDb == 5.0f, "missing peak must not invent a measurement"))
        return 1;

    settings.coOccurrenceMatrix = { 1, 1, 1, 1 };
    settings.concurrentBandOverlap.resize(4);
    const auto noOverlap = solver.solve({ lead, backing }, backing.instanceId, settings);
    settings.concurrentBandOverlap[1].fill(0.2f);
    settings.concurrentBandOverlap[2].fill(0.2f);
    const auto overlap = solver.solve({ lead, backing }, backing.instanceId, settings);
    if (!require(overlap.unmask24Db[18] < noOverlap.unmask24Db[18],
                 "simultaneous spectral overlap must influence surgical unmasking"))
        return 1;

    MixBusIPC bus;
    MixBusIPC receiver;
    uint32_t epoch = 0, autoFixEpoch = 0;
    MasterConductorState masterState;
    lead.instanceId = 0x7f184dc631ULL;
    lead.maxTruePeakDbTp = -3.25f;
    lead.directiveLimitPreset = 2;
    lead.directiveExclusions = excludeDirectiveGain;
    lead.liveTargetPins = pinPan;
    bus.syncAndSnapshot(lead, false, false, epoch, autoFixEpoch, masterState);
    auto other = backing;
    other.instanceId = 0x7f184dc632ULL;
    const auto snapshots = receiver.syncAndSnapshot(other, false, false, epoch, autoFixEpoch, masterState);
    bus.unregisterInstance(lead.instanceId);
    receiver.unregisterInstance(other.instanceId);
    const auto found = std::find_if(snapshots.begin(), snapshots.end(), [&](const auto& snapshot) {
        return snapshot.instanceId == lead.instanceId;
    });
    if (!require(found != snapshots.end() && std::abs(found->maxTruePeakDbTp + 3.25f) < 1e-5f
                 && found->directiveLimitPreset == 2 && found->directiveExclusions == excludeDirectiveGain
                 && found->liveTargetPins == pinPan,
                 "IPC must preserve held true peak and track protection details"))
        return 1;

    {
        MixTrackSnapshot target;
        target.instanceId = 0x7f184dc633ULL;
        uint32_t targetEpoch = 0, targetAutoFix = 0, publishedEpoch = 0;
        MasterConductorState targetState;
        bool success = false;
        receiver.syncAndSnapshot(target, false, false, targetEpoch, targetAutoFix, targetState, &success);
        SharedTrackDirective proposed;
        proposed.targetInstanceId = target.instanceId;
        proposed.valid = 1;
        DirectiveDeliverySnapshot delivery;
        if (!require(success && bus.publishPerTrackDirectives({ proposed }, true, &publishedEpoch)
                     && bus.snapshotDirectiveDelivery(delivery) && delivery.epoch == publishedEpoch
                     && delivery.receipts.size() == 1
                     && delivery.receipts[0].result == DirectiveReceipt::Pending,
                     "new delivery receipts must start pending"))
            return 1;
        if (!require(receiver.acknowledgeDirective(publishedEpoch, target.instanceId,
                                                  DirectiveReceipt::AcceptedWithProtections)
                     && bus.snapshotDirectiveDelivery(delivery)
                     && delivery.receipts[0].result == DirectiveReceipt::AcceptedWithProtections,
                     "track acknowledgment must reach the sender"))
            return 1;
        uint32_t newerEpoch = 0;
        if (!require(bus.publishPerTrackDirectives({ proposed }, false, &newerEpoch)
                     && newerEpoch != publishedEpoch
                     && receiver.acknowledgeDirective(publishedEpoch, target.instanceId, DirectiveReceipt::Blocked)
                     && bus.snapshotDirectiveDelivery(delivery)
                     && delivery.epoch == newerEpoch && delivery.receipts[0].result == DirectiveReceipt::Pending,
                     "a stale acknowledgment must not alter a newer proposal"))
            return 1;
        receiver.unregisterInstance(target.instanceId);
    }

#if defined(_WIN32)
    {
        const uint32_t scope = static_cast<uint32_t>(GetCurrentProcessId()) | 0x80000000u;
        MixBusIPC contended(scope);
        MixTrackSnapshot track;
        track.instanceId = 91234;
        uint32_t initialEpoch = 0, initialAutoFixEpoch = 0;
        MasterConductorState initialState;
        bool initialSuccess = false;
        contended.syncAndSnapshot(track, false, false, initialEpoch, initialAutoFixEpoch,
                                  initialState, &initialSuccess);
        const auto mutexName = "Local\\AIAutoPanVST_MixBus_Mutex_v37_PID_" + std::to_string(scope);
        HANDLE mutex = OpenMutexA(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE, mutexName.c_str());
        if (!require(initialSuccess && mutex != nullptr, "IPC contention fixture must initialize"))
            return 1;
        const auto waitResult = WaitForSingleObject(mutex, 1000);
        if (!require(waitResult == WAIT_OBJECT_0, "test must acquire the shared mutex"))
        {
            CloseHandle(mutex);
            return 1;
        }
        bool published = true, syncSucceeded = true;
        std::thread blocked([&] {
            SharedTrackDirective pending;
            pending.targetInstanceId = track.instanceId;
            pending.valid = 1;
            published = contended.publishPerTrackDirectives({ pending }, true);
            uint32_t currentEpoch = initialEpoch, currentAutoFix = initialAutoFixEpoch;
            MasterConductorState state;
            contended.syncAndSnapshot(track, true, true, currentEpoch, currentAutoFix, state, &syncSucceeded);
        });
        blocked.join();
        ReleaseMutex(mutex);
        CloseHandle(mutex);
        uint32_t finalEpoch = 0, finalAutoFixEpoch = 0;
        MasterConductorState finalState;
        bool finalSuccess = false;
        contended.syncAndSnapshot(track, false, false, finalEpoch, finalAutoFixEpoch, finalState, &finalSuccess);
        if (!require(!published && !syncSucceeded && contended.hasLockIssue()
                     && finalSuccess && finalEpoch == initialEpoch
                     && finalAutoFixEpoch == initialAutoFixEpoch
                     && finalState.directiveEpoch == initialState.directiveEpoch
                     && finalState.autoMixAbEpoch == initialState.autoMixAbEpoch,
                     "a timed-out IPC lock must not mutate shared state or report success"))
            return 1;
        SharedTrackDirective retry;
        retry.targetInstanceId = track.instanceId;
        retry.valid = 1;
        retry.hasSectionAutomation = 1;
        retry.sectionTransitionMs = 900.0f;
        if (!require(contended.publishPerTrackDirectives({ retry }, true),
                     "a timed-out publication must be retryable"))
            return 1;
        contended.syncAndSnapshot(track, false, false, finalEpoch, finalAutoFixEpoch, finalState, &finalSuccess);
        if (!require(finalSuccess && finalState.myDirective.valid != 0
                     && finalState.myDirective.sectionTransitionMs == 900.0f
                     && finalState.directiveEpoch == initialState.directiveEpoch + 1
                     && finalState.autoMixAbEpoch == initialState.autoMixAbEpoch + 1,
                     "retry must publish the directive and A/B reset together"))
            return 1;
        contended.unregisterInstance(track.instanceId);
    }
    {
        const uint32_t scope = static_cast<uint32_t>(GetCurrentProcessId()) | 0x40000000u;
        MixBusIPC first(scope), second(scope);
        const auto mutexName = "Local\\AIAutoPanVST_MixBus_Mutex_v37_PID_" + std::to_string(scope);
        HANDLE mutex = OpenMutexA(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE, mutexName.c_str());
        if (!require(mutex != nullptr, "abandoned-mutex fixture must initialize"))
            return 1;
        DWORD waitResult = WAIT_FAILED;
        std::thread abandon([&] { waitResult = WaitForSingleObject(mutex, 1000); });
        abandon.join();
        CloseHandle(mutex);
        if (!require(waitResult == WAIT_OBJECT_0, "test thread must acquire the shared mutex"))
            return 1;
        SharedTrackDirective pending;
        pending.targetInstanceId = 91235;
        pending.valid = 1;
        const bool firstPublished = first.publishPerTrackDirectives({ pending });
        const bool secondPublished = second.publishPerTrackDirectives({ pending });
        MixBusIPC later(scope);
        const bool laterPublished = later.publishPerTrackDirectives({ pending });
        if (!require(!firstPublished && !secondPublished && !laterPublished
                     && first.hasLockIssue() && second.hasLockIssue() && later.hasLockIssue(),
                     "an abandoned mutex must disable shared-bus writes for all live instances"))
            return 1;
    }
#endif

    std::cout << "AutoMix telemetry checks passed\n";
    return 0;
}
