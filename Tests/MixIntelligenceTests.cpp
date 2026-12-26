#include "AI/ArrangementDensitySolver.h"
#include "AI/AudioFeatures.h"
#include "AI/BatchReportJson.h"
#include "AI/BroadbandPhaseAlignment.h"
#include "AI/ClosedLoopMixCorrection.h"
#include "AI/CodecAudition.h"
#include "AI/DrumTransientGuard.h"
#include "AI/DynamicMasking.h"
#include "AI/GrooveTimingSolver.h"
#include "AI/InstrumentClassifier.h"
#include "AI/LoudnessGuidance.h"
#include "AI/MixDecisionExplainer.h"
#include "AI/MixSnapshotBank.h"
#include "AI/MultiTrackPanSolver.h"
#include "AI/MusicalKeyConsensus.h"
#include "AI/NaturalLanguageMixParser.h"
#include "AI/OnnxMixRegressor.h"
#include "AI/OnnxStemSeparator.h"
#include "AI/PersonalMixTaste.h"
#include "AI/ReferenceAnalyzer.h"
#include "AI/RoleLearning.h"
#include "AI/RenderVerification.h"
#include "AI/SectionAutomation.h"
#include "AI/OfflineBatchStemRenderer.h"
#include "DSP/AutoPanProcessor.h"
#include "DSP/BypassDelay.h"
#include "DSP/StandaloneTransport.h"
#include "UI/HeatmapGrOverlay.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace aiautopan;

namespace aiautopan
{
struct OfflineBatchStemRendererTestAccess
{
    static MixTrackSnapshot analyze(const juce::AudioBuffer<float>& audio,
                                    const std::string& name, uint64_t id,
                                    double sr, SpectralAnalyzer& a, InstrumentClassifier& c)
    {
        return OfflineBatchStemRenderer::analyzeStem(audio, name, id, false, sr, a, c);
    }

    static float peakLimitedGain(const SharedTrackDirective& d, const MixTrackSnapshot& s)
    {
        SolverOutput dummy;
        dummy.recommendedGainDb = d.assignedGainDb;
        return OfflineBatchStemRenderer::peakLimitedStemGain(dummy, d, s);
    }
};
} // namespace aiautopan

namespace
{
int failures = 0;

void require(bool condition, const char* what)
{
    if (!condition)
    {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

RoleCorrectionStore::FeatureVector gridVector(int i)
{
    RoleCorrectionStore::FeatureVector v {};
    v[0] = static_cast<float>(i % 10) / 10.0f;
    v[1] = static_cast<float>((i / 10) % 10) / 10.0f;
    v[2] = static_cast<float>((i / 100) % 10) / 10.0f;
    return v;
}

AudioFeatures featuresFromVector(const std::array<float, InstrumentClassifier::kInputDim>& x)
{
    AudioFeatures f;
    for (size_t i = 0; i < f.bandEnergies.size() && i < 8; ++i)
        f.bandEnergies[i] = x[i];
    f.centroidNorm = x[8];
    f.flatness = x[9];
    f.transientRatio = x[10];
    f.stereoCorrelation = 1.0f - x[11];
    f.rmsDb = -18.0f;
    f.rmsLinear = 0.126f;
    f.isActive = true;
    return f;
}

void testRoleCorrectionStore()
{
    RoleCorrectionStore store;
    require(store.empty(), "new store is empty");

    auto bad = gridVector(1);
    bad[3] = std::nanf("");
    require(!store.add(bad, 1), "non-finite features rejected");
    require(!store.add(gridVector(1), -1), "negative role rejected");
    require(!store.add(gridVector(1), RoleCorrectionStore::kLearnableRoles), "role beyond classifier outputs rejected");
    require(store.empty(), "rejected samples leave the store empty");

    auto big = gridVector(2);
    big[4] = 7.0f;
    big[5] = -3.0f;
    require(store.add(big, 2), "out-of-range values are accepted but clamped");
    require(store.getSamples().front().features[4] == 1.0f && store.getSamples().front().features[5] == 0.0f,
            "features are clamped to 0..1");

    store.clear();
    require(store.add(gridVector(5), 3) && store.add(gridVector(5), 4), "repeat correction accepted");
    require(store.size() == 1 && store.getSamples().front().role == 4, "repeat correction replaces the earlier role");

    store.clear();
    for (int i = 0; i < 60; ++i)
        store.add(gridVector(i), 0);
    require(store.countForRole(0) == RoleCorrectionStore::kMaxPerRole, "per-role sample cap enforced");

    store.clear();
    for (int i = 0; i < 400; ++i)
        store.add(gridVector(i), i % RoleCorrectionStore::kLearnableRoles);
    require(store.size() <= RoleCorrectionStore::kMaxSamples, "total sample cap enforced");

    RoleCorrectionStore source;
    for (int i = 0; i < 30; ++i)
        source.add(gridVector(i * 7), i % 5);
    const auto text = source.serialize();
    const auto copy = RoleCorrectionStore::parse(text);
    bool same = copy.size() == source.size();
    for (size_t i = 0; same && i < copy.size(); ++i)
    {
        same = copy.getSamples()[i].role == source.getSamples()[i].role;
        for (size_t k = 0; same && k < copy.getSamples()[i].features.size(); ++k)
            same = std::abs(copy.getSamples()[i].features[k] - source.getSamples()[i].features[k]) < 1.0e-4f;
    }
    require(same, "serialize/parse round trip preserves samples");

    const auto skipped = RoleCorrectionStore::parse(
        "SmartassRoleCorrections v1\n"
        "oops\n"
        "99 0 0 0 0 0 0 0 0 0 0 0 0\n"
        "1 nan 0 0 0 0 0 0 0 0 0 0 0\n"
        "1 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5\n"
        "2 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.1 0.2 0.3\n");
    require(skipped.size() == 1 && skipped.getSamples().front().role == 2, "bad lines are skipped, good lines kept");

    std::mt19937 random(0xC0FFEEu);
    for (int round = 0; round < 64; ++round)
    {
        std::string blob(random() % 512u, '\0');
        for (auto& ch : blob)
            ch = static_cast<char>(random() & 0xFFu);
        const auto parsed = RoleCorrectionStore::parse(blob);
        require(parsed.size() <= RoleCorrectionStore::kMaxSamples, "random bytes never overflow the store");
    }

    std::string flood = "SmartassRoleCorrections v1\n";
    for (int i = 0; i < 2000; ++i)
        flood += std::to_string(i % 13) + " " + std::to_string((i % 97) / 100.0) + " 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1\n";
    require(RoleCorrectionStore::parse(flood).size() <= RoleCorrectionStore::kMaxSamples, "oversized file is capped");
}

void testClassifier()
{
    InstrumentClassifier classifier;

    AudioFeatures silent;
    const auto none = classifier.classify(silent);
    require(none.confidence == 0.0f && none.isAmbiguous(), "inactive input is ambiguous with zero confidence");

    const auto widthOne = InstrumentClassifier::extractFeatureVector(featuresFromVector({}));
    require(widthOne[11] == 0.0f, "fully correlated stereo has zero width");
    AudioFeatures anti;
    anti.stereoCorrelation = -0.5f;
    require(InstrumentClassifier::extractFeatureVector(anti)[11] == 1.0f, "anti-phase stereo clamps to full width");

    std::mt19937 random(0xBEEFu);
    std::uniform_real_distribution<float> jitter(-0.015f, 0.015f);
    int correct = 0, total = 0;
    for (int c = 0; c < InstrumentClassifier::kNumClasses; ++c)
    {
        for (int trial = 0; trial < 40; ++trial)
        {
            auto x = InstrumentClassifier::prototypeFor(c);
            for (auto& v : x)
                v = std::clamp(v + jitter(random), 0.0f, 1.0f);
            const auto result = classifier.classify(featuresFromVector(x));
            require(result.margin >= 0.0f && result.margin <= result.confidence + 1.0e-4f, "margin stays within confidence");
            correct += static_cast<int>(result.role) == c ? 1 : 0;
            ++total;
        }
    }
    const float accuracy = static_cast<float>(correct) / static_cast<float>(total);
    std::cout << "Classifier prototype accuracy under +/-0.015 jitter: " << accuracy << "\n";
    require(accuracy >= 0.80f, "classifier keeps recognising its own prototypes under small perturbation");

    // A sound halfway between two prototypes is a toss-up; the user's corrections must settle it.
    std::array<float, InstrumentClassifier::kInputDim> midpoint {};
    for (size_t i = 0; i < midpoint.size(); ++i)
        midpoint[i] = 0.5f * (InstrumentClassifier::prototypeFor(1)[i] + InstrumentClassifier::prototypeFor(0)[i]);
    const auto midFeatures = featuresFromVector(midpoint);
    const auto before = classifier.classify(midFeatures);
    const TemporalRoleEvidence kickEvidence { 1.0f, 0.0f, 1.0f };
    const TemporalRoleEvidence subEvidence { 0.0f, 1.0f, 1.0f };
    const auto kickBiased = classifier.classify(midFeatures, {}, &kickEvidence);
    const auto subBiased = classifier.classify(midFeatures, {}, &subEvidence);
    require(kickBiased.probabilities[static_cast<size_t>(InstrumentRole::Kick)]
                > kickBiased.probabilities[static_cast<size_t>(InstrumentRole::Sub808)]
            && subBiased.probabilities[static_cast<size_t>(InstrumentRole::Sub808)]
                > subBiased.probabilities[static_cast<size_t>(InstrumentRole::Kick)],
            "temporal onset and sustain evidence distinguish kick from sub/808");
    {
        const auto reese = featuresFromVector(InstrumentClassifier::prototypeFor(static_cast<int>(InstrumentRole::BassReese)));
        const auto plain = classifier.classify(reese);
        const auto sustained = classifier.classify(reese, {}, &subEvidence);
        const auto pairMass = [](const ClassificationResult& r) {
            return r.probabilities[static_cast<size_t>(InstrumentRole::Kick)]
                 + r.probabilities[static_cast<size_t>(InstrumentRole::Sub808)];
        };
        require(sustained.role == InstrumentRole::BassReese && std::abs(pairMass(sustained) - pairMass(plain)) < 1.0e-4f,
                "sustained-envelope evidence only moves probability between kick and sub/808");
        const auto pulsed = makeTemporalRoleEvidence(4.5f, 40);
        const auto held = makeTemporalRoleEvidence(1.1f, 40);
        const auto sparse = makeTemporalRoleEvidence(4.5f, 2);
        require(pulsed.kickPulseStrength > 0.95f && held.sustainedLowRatio > 0.95f && sparse.confidence == 0.0f,
                "pulse ratios map to kick or sustained evidence only with enough low-band frames");
    }
    int runnerUp = -1;
    for (int c = 0; c < InstrumentClassifier::kNumClasses; ++c)
        if (c != static_cast<int>(before.role)
            && (runnerUp < 0 || before.probabilities[static_cast<size_t>(c)] > before.probabilities[static_cast<size_t>(runnerUp)]))
            runnerUp = c;

    RoleCorrectionStore learned;
    std::mt19937 noise(7u);
    std::uniform_real_distribution<float> wobble(-0.03f, 0.03f);
    for (int i = 0; i < 4; ++i)
    {
        auto x = InstrumentClassifier::extractFeatureVector(midFeatures);
        for (auto& v : x)
            v = std::clamp(v + wobble(noise), 0.0f, 1.0f);
        learned.add(x, runnerUp);
    }
    classifier.setLearnedCorrections(&learned);
    const auto after = classifier.classify(midFeatures);
    require(after.probabilities[static_cast<size_t>(runnerUp)] > before.probabilities[static_cast<size_t>(runnerUp)],
            "learned correction raises the corrected role's probability");
    require(static_cast<int>(after.role) == runnerUp, "learned correction decides a toss-up in the user's favour");

    auto farAway = InstrumentClassifier::prototypeFor(7);
    const auto farBefore = InstrumentClassifier::prototypeFor(7);
    const auto farRole = [&](const RoleCorrectionStore* store) {
        classifier.setLearnedCorrections(store);
        return static_cast<int>(classifier.classify(featuresFromVector(farAway)).role);
    };
    require(farRole(&learned) == farRole(nullptr) && farAway == farBefore,
            "corrections for one kind of sound do not change an unrelated one");
    classifier.setLearnedCorrections(nullptr);
}

RenderVerificationResult cleanRender()
{
    RenderVerificationResult r;
    r.valid = true;
    r.integratedLufs = -14.0f;
    r.targetLufs = -14.0f;
    r.maxTruePeakDbTp = -1.5f;
    r.hasPeakCeiling = true;
    r.peakCeilingDbTp = -1.0f;
    r.monoFoldAvailable = true;
    r.monoFoldLossDb = -0.5f;
    r.lowBandMonoFoldAvailable = true;
    r.lowBandMonoFoldDb = -0.2f;
    r.upperMidMonoFoldAvailable = true;
    r.upperMidMonoFoldDb = -0.4f;
    return r;
}

void testClosedLoopPlanning()
{
    const auto peakSafe = planPeakFirstGain(-20.0f, -10.0f, -14.0f, -1.0f, true);
    require(peakSafe.valid && std::abs(peakSafe.gainDb - 6.0f) < 1.0e-4f
                && !peakSafe.peakConstrained && peakSafe.loudnessShortfallLu == 0.0f,
            "peak-first normalization reaches the loudness target when true-peak headroom permits");
    const auto peakLimited = planPeakFirstGain(-20.0f, -6.0f, -14.0f, -1.0f, true);
    require(peakLimited.valid && std::abs(peakLimited.gainDb - 4.8f) < 1.0e-3f
                && peakLimited.peakConstrained && std::abs(peakLimited.loudnessShortfallLu - 1.2f) < 1.0e-3f,
            "peak-first normalization reports the shortfall instead of forcing excess loudness");
    const auto ceilingRepair = planPeakFirstGain(-14.0f, -0.5f, -14.0f, -1.0f, false);
    require(ceilingRepair.valid && std::abs(ceilingRepair.gainDb + 0.7f) < 1.0e-3f,
            "peak-first export attenuates an over-ceiling render even when loudness normalization is disabled");
    require(!planPeakFirstGain(std::nanf(""), -6.0f, -14.0f, -1.0f, true).valid,
            "invalid peak-first measurements are rejected");

    const auto clean = cleanRender();
    require(!planMixCorrection(clean).needed, "a clean render needs no correction");
    require(mixVerificationPenalty(clean) == 0.0f, "a clean render has no penalty");
    require(mixVerificationPenalty(RenderVerificationResult {}) >= 1000.0f, "an invalid render is maximally penalised");
    require(!planMixCorrection(RenderVerificationResult {}).needed, "an invalid render is not planned against");

    auto phasey = clean;
    phasey.monoFoldLossDb = -7.0f;
    const auto widthPlan = planMixCorrection(phasey);
    require(widthPlan.needed && widthPlan.widthScale < 1.0f && widthPlan.spreadScale < 1.0f && !widthPlan.reasons.empty(),
            "poor mono compatibility narrows width and spread");
    require(mixVerificationPenalty(phasey) > mixVerificationPenalty(clean), "poor mono compatibility is penalised");

    auto boomy = clean;
    boomy.lowBandMonoFoldDb = -9.0f;
    const auto bassPlan = planMixCorrection(boomy);
    require(bassPlan.bassMonoMinHz >= 150.0f && bassPlan.bassMonoMinHz <= MixCorrectionPlan::kMaxBassMonoHz,
            "wide low end raises the mono-bass crossover within limits");

    auto hot = clean;
    hot.maxTruePeakDbTp = 0.8f;
    const auto peakPlan = planMixCorrection(hot);
    require(peakPlan.peakCeilingTrimDb < 0.0f && peakPlan.peakCeilingTrimDb >= MixCorrectionPlan::kMinPeakTrimDb,
            "true-peak overshoot lowers the ceiling within limits");

    auto clipped = clean;
    clipped.clippedSampleCount = 12;
    require(planMixCorrection(clipped).needed && mixVerificationPenalty(clipped) > 0.0f, "clipping is planned against and penalised");

    auto offTarget = clean;
    offTarget.integratedLufs = -17.5f;
    require(mixVerificationPenalty(offTarget) > 2.0f, "loudness beyond a 1 LU window is penalised");

    MixCorrectionPlan accumulated;
    for (int i = 0; i < 40; ++i)
        accumulated.merge(planMixCorrection(phasey));
    for (int i = 0; i < 40; ++i)
        accumulated.merge(planMixCorrection(hot));
    require(accumulated.widthScale >= MixCorrectionPlan::kMinWidthScale
                && accumulated.spreadScale >= MixCorrectionPlan::kMinSpreadScale
                && accumulated.peakCeilingTrimDb >= MixCorrectionPlan::kMinPeakTrimDb,
            "repeated passes can never push a correction past its limit");
}

MixTrackSnapshot makeTrack(uint64_t id, const char* name, InstrumentRole role, float rmsDb)
{
    MixTrackSnapshot t;
    t.instanceId = id;
    t.trackName = name;
    t.role = role;
    t.roleConfidence = 0.9f;
    t.isActive = true;
    t.rmsDb = rmsDb;
    t.rmsLinear = std::pow(10.0f, rmsDb / 20.0f);
    return t;
}

void testExplainer()
{
    auto vocal = makeTrack(1, "Lead Vocal", InstrumentRole::VocalLead, -16.0f);
    auto synth = makeTrack(2, "Chords", InstrumentRole::SupersawChords, -10.0f);
    vocal.bands24.fill(0.01f);
    synth.bands24.fill(0.01f);
    vocal.bands24[19] = synth.bands24[19] = 0.4f;

    SharedTrackDirective dv;
    dv.valid = 1;
    dv.targetInstanceId = 1;
    dv.assignedRole = static_cast<int>(InstrumentRole::VocalLead);
    dv.assignedGainDb = 2.5f;
    SharedTrackDirective ds;
    ds.valid = 1;
    ds.targetInstanceId = 2;
    ds.assignedRole = static_cast<int>(InstrumentRole::SupersawChords);
    ds.assignedPan = -0.6f;
    ds.assignedGainDb = -3.0f;
    ds.assignedUnmask24Db[19] = -3.2f;
    ds.assignedEq6Db[3] = -2.0f;
    ds.assignedHpfHz = 120.0f;

    SharedTrackDirective skipped = ds;
    skipped.targetInstanceId = 3;
    skipped.eqOnly = 1;
    SharedTrackDirective unknown = ds;
    unknown.targetInstanceId = 99;

    const auto explained = explainMixDecisions({ vocal, synth }, { dv, ds, skipped, unknown });
    require(explained.size() == 2, "only valid directives for known tracks are explained");
    if (explained.size() != 2)
        return;

    const auto join = [](const TrackDecisionExplanation& e) {
        std::string all;
        for (const auto& r : e.reasons)
            all += r + "\n";
        return all;
    };
    const auto vocalText = join(explained[0]);
    const auto synthText = join(explained[1]);
    require(vocalText.find("Role: Vocal / Lead") != std::string::npos && vocalText.find("90%") != std::string::npos,
            "role and confidence are stated");
    require(vocalText.find("centred because bass and lead") != std::string::npos, "lead stays centred for a stated reason");
    require(synthText.find("left") != std::string::npos && synthText.find("Lead Vocal") != std::string::npos,
            "panning names the track it separates from");
    require(synthText.find("Cut:") != std::string::npos && synthText.find("leave room for Lead Vocal") != std::string::npos,
            "surgical cut is attributed to the track that owns the band");
    require(synthText.find("Tone:") != std::string::npos && synthText.find("High-pass:") != std::string::npos,
            "EQ and high-pass moves are explained");
    require(explained[1].trackName == "Chords" && explained[1].instanceId == 2, "explanations carry the track identity");
}

void testSectionAutomation()
{
    for (const float ratio : { 0.25f, 0.5f, 0.8f, 1.0f, 1.3f, 2.0f, 3.0f })
    {
        const float legacy = std::clamp(-5.0f * std::log10(ratio), -1.2f, 1.2f);
        require(std::abs(sectionLevelCompensationDb(ratio, 1.0f, 0.0f) - legacy) < 1.0e-5f,
                "default strength and tolerance reproduce the original level rule");
    }
    require(sectionLevelCompensationDb(0.5f, 0.0f, 0.0f) == 0.0f, "strength 0 turns level evening off");
    require(sectionLevelCompensationDb(0.7f, 1.0f, 6.0f) == 0.0f, "swings inside the tolerance window are left alone");
    require(sectionLevelCompensationDb(0.5f, 1.0f, 3.0f) > 0.0f
                && sectionLevelCompensationDb(0.5f, 1.0f, 3.0f) < sectionLevelCompensationDb(0.5f, 1.0f, 0.0f),
            "tolerance shrinks the correction but keeps its direction");
    require(sectionLevelCompensationDb(0.5f, 1.5f, 0.0f) > sectionLevelCompensationDb(0.5f, 1.0f, 0.0f),
            "higher strength corrects harder");
    require(std::abs(sectionLevelCompensationDb(0.01f, 1.5f, 0.0f)) <= 1.8f + 1.0e-5f, "correction stays bounded");
    require(sectionLevelCompensationDb(std::nanf(""), 1.0f, 0.0f) == 0.0f, "non-finite ratio is ignored");

    SectionSongStats stats;
    stats.rmsRatio[1] = 0.5f;
    stats.activeFrac[1] = 0.4f;
    stats.sectionFrames[1] = 200;
    SectionAutomationContext ctx;
    ctx.dynamicAutoMixMode = true;
    std::array<float, kNumBands24> bands {};

    SharedTrackDirective evened;
    applySectionAutomation(evened, ctx, &stats, bands);
    ctx.levelStrength = 0.0f;
    SharedTrackDirective untouched;
    applySectionAutomation(untouched, ctx, &stats, bands);
    SharedTrackDirective noTelemetry;
    applySectionAutomation(noTelemetry, ctx, nullptr, bands);
    require(evened.sectionGainTrimDb[1] > untouched.sectionGainTrimDb[1], "section evening lifts a quiet breakdown");
    require(untouched.sectionGainTrimDb[1] == noTelemetry.sectionGainTrimDb[1], "strength 0 equals having no telemetry");
    require(evened.hasSectionAutomation == 1 && noTelemetry.hasSectionAutomation == 1, "section automation is flagged");
    for (int sec = 0; sec < 3; ++sec)
        require(std::abs(evened.sectionGainTrimDb[sec]) <= 2.0f, "section gain trims stay within +/-2 dB");
}

void testGroupAwareMasking()
{
    require(intraGroupMaskingScale(InstrumentRole::PluckArp, InstrumentRole::SupersawChords) < 1.0f,
            "layers of one stem family have their masking cuts eased");
    require(intraGroupMaskingScale(InstrumentRole::PluckArp, InstrumentRole::VocalLead) == 1.0f,
            "different stem families keep full masking cuts");
    require(intraGroupMaskingScale(InstrumentRole::Kick, InstrumentRole::SnareClap) == 1.0f, "kick overlap is always resolved");
    require(intraGroupMaskingScale(InstrumentRole::BassReese, InstrumentRole::Sub808) == 1.0f, "bass overlap is always resolved");
    require(intraGroupMaskingScale(InstrumentRole::VocalLead, InstrumentRole::BackingVocals) == 1.0f,
            "lead clearance over backing parts is never eased");
    require(intraGroupMaskingScale(InstrumentRole::PluckArp, InstrumentRole::SynthBus) == 1.0f, "group buses are exempt");
    require(intraGroupMaskingScale(InstrumentRole::PluckArp, InstrumentRole::SupersawChords, 9.0f) >= 0.5f,
            "relief is capped");

    auto arp = makeTrack(11, "Arp", InstrumentRole::PluckArp, -14.0f);
    auto pad = makeTrack(12, "Chords", InstrumentRole::SupersawChords, -14.0f);
    for (auto* t : { &arp, &pad })
    {
        t->bands24.fill(0.01f);
        t->bands24[17] = 0.16f;
        t->bands24[18] = 0.16f;
        t->userPriority = 2;
    }
    pad.userPriority = 3;

    SolverSettings eased;
    eased.unmaskAmount = 0.6f;
    eased.groupAwareMasking = true;
    SolverSettings full = eased;
    full.groupAwareMasking = false;

    MultiTrackPanSolver solver;
    const auto withRelief = solver.solve({ arp, pad }, pad.instanceId, eased);
    const auto withoutRelief = solver.solve({ arp, pad }, pad.instanceId, full);
    float easedDepth = 0.0f, fullDepth = 0.0f;
    for (int b = 0; b < kNumBands24; ++b)
    {
        easedDepth += withRelief.unmask24Db[static_cast<size_t>(b)];
        fullDepth += withoutRelief.unmask24Db[static_cast<size_t>(b)];
    }
    std::cout << "Same-family masking cut depth, eased " << easedDepth << " dB vs full " << fullDepth << " dB\n";
    require(fullDepth < -0.2f, "the layered pair does produce masking cuts to compare");
    require(easedDepth > fullDepth, "same-family layers are carved less than rival families");
}

void testTrackMaskingRules()
{
    auto lead = makeTrack(12, "Priority Guitar", InstrumentRole::ElectricGuitar, -14.0f);
    auto guitar = makeTrack(11, "Guitar", InstrumentRole::ElectricGuitar, -14.0f);
    lead.bandEnergies.fill(0.6f);
    guitar.bandEnergies.fill(0.6f);
    lead.bands24.fill(0.6f);
    guitar.bands24.fill(0.6f);
    lead.userPriority = guitar.userPriority = 2;

    SolverSettings settings;
    settings.unmaskAmount = 1.0f;
    settings.trackMaskingRules.push_back({
        lead.instanceId, guitar.instanceId, lead.trackName, guitar.trackName, 2.0f, 1000.0f, 4000.0f
    });

    MultiTrackPanSolver solver;
    const auto withoutRule = solver.solve({ lead, guitar }, guitar.instanceId, SolverSettings{});
    const auto withRule = solver.solve({ lead, guitar }, guitar.instanceId, settings);
    const auto hasCut = [](const SolverOutput& output) {
        return std::any_of(output.unmask24Db.begin(), output.unmask24Db.end(),
                           [](float value) { return value < -0.1f; });
    };
    require(!hasCut(withoutRule), "an unrelated same-priority track is not cut without a pair rule");
    require(hasCut(withRule), "a configured priority track creates a targeted masking cut");

    bool inRangeCut = false;
    bool outOfRangeCut = false;
    for (size_t band = 0; band < withRule.unmask24Db.size(); ++band)
    {
        const float cut = withRule.unmask24Db[band];
        if (cut < -0.1f)
        {
            inRangeCut = inRangeCut || (kBand24CenterHz[band] >= 1000.0f && kBand24CenterHz[band] <= 4000.0f);
            outOfRangeCut = outOfRangeCut || kBand24CenterHz[band] < 1000.0f || kBand24CenterHz[band] > 4000.0f;
            require(cut >= -2.0f, "a pair rule never exceeds its configured maximum cut");
        }
    }
    require(inRangeCut, "the rule acts inside its configured frequency range");
    require(!outOfRangeCut, "the rule leaves bands outside its configured frequency range unchanged");

    auto inactiveLead = lead;
    inactiveLead.isActive = false;
    require(!hasCut(solver.solve({ inactiveLead, guitar }, guitar.instanceId, settings)),
            "an inactive priority track does not trigger its pair rule");

    auto nonOverlapping = settings;
    nonOverlapping.coOccurrenceMatrix = { 1.0f, 0.0f, 0.0f, 1.0f };
    require(!hasCut(solver.solve({ lead, guitar }, guitar.instanceId, nonOverlapping)),
            "a pair rule does not cut when the tracks have no concurrent active windows");

    auto noRules = settings;
    noRules.trackMaskingRules.clear();
    require(hasCut(solver.solve({ lead, guitar }, lead.instanceId, noRules)),
            "without a rule the default tie-break carves the track the rule will keep clear");
    require(!hasCut(solver.solve({ lead, guitar }, lead.instanceId, settings)),
            "a rule's priority track is not carved by its yielding track, whatever the default priority");

    TrackMaskingRule invalid = settings.trackMaskingRules.front();
    invalid.maxCutDb = std::numeric_limits<float>::quiet_NaN();
    require(!isValidTrackMaskingRule(invalid), "non-finite pair-rule cut limits are rejected");
}

void testPsychoacousticKeyGrooveAndTaste()
{
    // 1. Asymmetric psychoacoustic upward spread of masking
    std::array<float, kNumBands24> masker {};
    masker[8] = 1.0f; // ~250 Hz low-mid mud band
    const auto spread = applyUpwardMaskingSpread(masker);
    require(spread[9] > spread[7] * 2.0f && spread[10] > 0.10f,
            "upward masking spread is stronger above a low-mid masker than below it");

    // 2. Song-wide consensus key & harmonic protection
    std::vector<MixTrackSnapshot> keyTracks;
    auto makeTone = [](uint64_t id, InstrumentRole role, int midi) {
        MixTrackSnapshot t;
        t.instanceId = id;
        t.isActive = true;
        t.role = role;
        t.roleConfidence = 0.9f;
        t.rmsDb = -14.0f;
        t.midiNote = midi;
        return t;
    };
    keyTracks.push_back(makeTone(1, InstrumentRole::Sub808, 45));      // A2 (pc = 9)
    keyTracks.push_back(makeTone(2, InstrumentRole::PianoKeys, 57));   // A3 (pc = 9)
    keyTracks.push_back(makeTone(3, InstrumentRole::Guitar, 64));      // E4 (fifth of A)
    const auto consensus = estimateSongKeyConsensus(keyTracks);
    require(consensus.valid && consensus.rootPitchClass == 9,
            "song-wide consensus key detects A across bass, keys, and guitar");
    require(isHarmonicProtectedHz(440.0f, consensus) && isHarmonicProtectedHz(659.25f, consensus),
            "tonic (A4=440Hz) and fifth (E5=659.25Hz) are harmonically protected");
    require(!isHarmonicProtectedHz(466.16f, consensus),
            "non-harmonic clash (Bb4=466.16Hz) is not protected");

    // 3. Groove-locked timing solver
    const auto fastGroove = computeGrooveTimingPlan(174.0f, 0.85f);
    const auto slowGroove = computeGrooveTimingPlan(85.0f, 0.25f);
    require(fastGroove.sidechainReleaseMs < slowGroove.sidechainReleaseMs
                && fastGroove.reverbDecayScale < slowGroove.reverbDecayScale,
            "fast DnB tempo tightens sidechain release and reverb decay relative to slow tempo");

    // 4. Personal mix-taste store round-trip & bounds
    PersonalMixTasteStore taste;
    taste.recordPreference(GenreProfile::TechnoHouse, 1.0f, 1.5f, -0.5f, 1.08f);
    require(taste.getNudge(GenreProfile::TechnoHouse).observationCount == 0,
            "single observation does not activate taste nudge prematurely");
    taste.recordPreference(GenreProfile::TechnoHouse, 1.0f, 1.5f, -0.5f, 1.08f);
    const auto nudge = taste.getNudge(GenreProfile::TechnoHouse);
    require(nudge.observationCount == 2 && nudge.bassWeightDb > 0.0f && nudge.bassWeightDb <= 1.5f
                && nudge.widthScale >= 0.90f && nudge.widthScale <= 1.10f,
            "personal taste store produces bounded per-genre nudges after >=2 observations");
    const auto tmpTaste = juce::File::createTempFile(".txt");
    require(taste.saveToFile(tmpTaste), "personal taste store saves cleanly");
    PersonalMixTasteStore reloaded;
    require(reloaded.loadFromFile(tmpTaste)
                && std::abs(reloaded.getNudge(GenreProfile::TechnoHouse).bassWeightDb - nudge.bassWeightDb) < 0.01f,
            "personal taste store reloads saved preferences accurately");
    tmpTaste.deleteFile();

    // 5. Arrangement density choreography
    std::vector<MixTrackSnapshot> sparseTracks = {
        makeTone(1, InstrumentRole::VocalLead, 60),
        makeTone(2, InstrumentRole::PianoKeys, 60)
    };
    std::vector<MixTrackSnapshot> denseTracks = sparseTracks;
    denseTracks.push_back(makeTone(3, InstrumentRole::Guitar, 60));
    denseTracks.push_back(makeTone(4, InstrumentRole::SupersawChords, 60));
    denseTracks.push_back(makeTone(5, InstrumentRole::PluckArp, 60));
    denseTracks.push_back(makeTone(6, InstrumentRole::PadFXRiser, 60));
    const auto sparsePlan = computeArrangementDensityPlan(sparseTracks);
    const auto densePlan = computeArrangementDensityPlan(denseTracks);
    require(densePlan.secondaryWidthScale < sparsePlan.secondaryWidthScale
                && densePlan.reverbTightenScale < sparsePlan.reverbTightenScale,
            "dense arrangements narrow secondary width and tighten reverb tails vs sparse passages");

    // 6. Drum transient-preserving guard
    auto buriedSnare = makeTone(10, InstrumentRole::SnareClap, -1);
    buriedSnare.rmsDb = -18.0f;
    auto loudSynth = makeTone(11, InstrumentRole::SupersawChords, 60);
    loudSynth.rmsDb = -10.0f;
    const auto drumProt = computeDrumTransientProtection(std::vector<MixTrackSnapshot>{ buriedSnare, loudSynth }, buriedSnare);
    require(drumProt.buried && drumProt.transientPunchBoost > 0.05f && drumProt.minCompAttackMs >= 16.0f,
            "buried snare triggers transient punch boost and slower compressor attack");
}

void testAiMixingUpgrades()
{
    // 1. Extended 18-D classifier features
    AudioFeatures feat;
    feat.isActive = true;
    feat.spectralTiltDb = 6.0f;
    feat.dynamicRangePlr = 16.0f;
    feat.fundamentalHz = 256.0f;
    feat.band3Corr = { 0.98f, 0.70f, 0.40f };
    feat.resonanceSeverity = 0.65f;
    const auto ext = InstrumentClassifier::extractExtendedFeatureVector(feat);
    for (float v : ext)
        require(std::isfinite(v) && v >= 0.0f && v <= 1.0f, "extended 18-D feature vector stays normalized in [0, 1]");
    require(ext[12] > 0.5f && ext[13] > 0.5f && ext[16] > 0.4f && ext[17] > 0.5f,
            "extended features encode tilt, PLR, high-band width, and resonance");

    // 2. Closed-loop tonal and drum-peak-culprit feedback
    RenderVerificationResult v;
    v.valid = true;
    v.spectralBalanceAvailable = true;
    v.upperMidBalanceAvailable = true;
    v.lowBandShareDb = -0.8f;      // Heavy low-end
    v.upperMidBandShareDb = -3.8f; // Aggressive 2-6 kHz
    v.hasPeakCeiling = true;
    v.peakCeilingDbTp = -1.0f;
    v.maxTruePeakDbTp = -1.1f;
    v.targetLufs = -11.0f;
    v.integratedLufs = -14.0f;     // Peak-constrained loudness shortfall
    const auto corrPlan = planMixCorrection(v);
    require(corrPlan.needed && corrPlan.lowMudTrimDb < 0.0f && corrPlan.upperMidTrimDb < 0.0f
                && corrPlan.drumPeakTrimDb < 0.0f,
            "closed-loop planner derives low-mud, upper-mid, and drum-peak-culprit trims");

    // 3. Chunked overlap-add Hann stitching reconstructs constant unity signal
    juce::AudioBuffer<float> dst(2, 1000);
    dst.clear();
    juce::AudioBuffer<float> chunk(2, 400);
    for (int ch = 0; ch < 2; ++ch)
        for (int i = 0; i < 400; ++i)
            chunk.setSample(ch, i, 1.0f);
    constexpr int overlap = 100;
    constexpr int hop = 400 - overlap;
    for (int start = 0, idx = 0; start < 1000; start += hop, ++idx)
    {
        const int validLen = std::min(400, 1000 - start);
        const bool isFirst = (start == 0);
        const bool isLast = (start + 400 >= 1000);
        OnnxStemSeparator::overlapAddChunk(dst, chunk, start, validLen, overlap, isFirst, isLast);
        if (isLast)
            break;
    }
    float maxErr = 0.0f;
    for (int i = 0; i < 1000; ++i)
        maxErr = std::max(maxErr, std::abs(dst.getSample(0, i) - 1.0f));
    require(maxErr < 1.0e-4f, "chunked OLA stitching reconstructs unity gain across overlap boundaries");

    // 4. Dynamic sidechain masking recovers when masker is silent
    const float silentMasker = computeDynamicSidechainMaskDb(-4.0f, 0.0f, 1.0f, 1.0f);
    const float activeMasker = computeDynamicSidechainMaskDb(-4.0f, 1.0f, 1.0f, 1.0f);
    require(activeMasker < silentMasker && std::abs(silentMasker) < 1.0f,
            "dynamic sidechain masking releases cut when priority masker is silent");

    // 5. Section-aware reference profile selection
    ReferenceProfile ref;
    ref.bands24.fill(0.04f);
    ref.breakdownBands24.fill(0.02f);
    ref.breakdownBands24[12] = 0.25f;
    ref.hasBreakdownProfile = true;
    require(ref.getBands24ForSection(MixSection::Breakdown)[12] > 0.20f
                && ref.getBands24ForSection(MixSection::Drop)[12] < 0.05f,
            "section-aware reference returns breakdown curve for breakdowns and drop curve for drops");

    // 6. Per-role taste memory round-trip
    PersonalMixTasteStore roleTaste;
    roleTaste.recordRoleOverride(GenreProfile::MelodicEDM, InstrumentRole::VocalLead, 1.2f, 1.08f, 0.6f);
    roleTaste.recordRoleOverride(GenreProfile::MelodicEDM, InstrumentRole::VocalLead, 1.2f, 1.08f, 0.6f);
    const auto rn = roleTaste.getRoleNudge(GenreProfile::MelodicEDM, InstrumentRole::VocalLead);
    require(rn.observationCount == 2 && rn.gainDb > 0.2f && rn.widthScale > 1.0f,
            "per-role taste store records and returns bounded role nudges");
    const auto tmpFile = juce::File::createTempFile(".txt");
    require(roleTaste.saveToFile(tmpFile), "per-role taste store saves cleanly");
    PersonalMixTasteStore reloadedRoleTaste;
    require(reloadedRoleTaste.loadFromFile(tmpFile)
                && std::abs(reloadedRoleTaste.getRoleNudge(GenreProfile::MelodicEDM, InstrumentRole::VocalLead).gainDb - rn.gainDb) < 0.01f,
            "per-role taste store reloads saved role nudges accurately");
    tmpFile.deleteFile();

    // 7. Joint coordinate-descent solver benchmark on multi-track arrangement
    auto k = makeTrack(101, "Kick", InstrumentRole::Kick, -10.0f);
    auto b = makeTrack(102, "Sub", InstrumentRole::Sub808, -11.0f);
    auto s1 = makeTrack(103, "Supersaw 1", InstrumentRole::SupersawChords, -12.0f);
    auto s2 = makeTrack(104, "Pluck", InstrumentRole::PluckArp, -12.0f);
    auto s3 = makeTrack(105, "Pad", InstrumentRole::PadFXRiser, -14.0f);
    s1.currentPan = 0.0f;
    s2.currentPan = 0.02f;
    s3.currentPan = -0.01f;
    SolverSettings benchSettings;
    benchSettings.spread = 1.0f;
    MultiTrackPanSolver benchSolver;
    const auto benchDirs = benchSolver.computeMasterMixDirectives({ k, b, s1, s2, s3 }, benchSettings);
    require(benchDirs.size() == 5, "joint solver returns directives for all 5 tracks");
    for (const auto& d : benchDirs)
        require(std::isfinite(d.assignedPan) && std::isfinite(d.assignedGainDb)
                    && std::abs(d.assignedPan) <= 1.0f && std::abs(d.assignedGainDb) <= 10.5f,
                "joint coordinate-descent directives remain finite and bounded");

    // 8. Live Master-Bus Refine Pass planner
    std::array<float, kNumBands24> heavyBands24 {};
    heavyBands24.fill(0.02f);
    heavyBands24[3] = 0.35f; // Heavy sub/low-end
    const auto liveRefine = planLiveRefineFromMasterObservations(
        -15.0f, -1.05f, -11.0f, -1.0f, 0.05f, -0.25f, 0.80f, heavyBands24);
    require(liveRefine.needed && liveRefine.lowMudTrimDb < 0.0f && liveRefine.drumPeakTrimDb < 0.0f
                && liveRefine.bassMonoMinHz >= 150.0f,
            "live master refine planner derives mud, drum-peak, and bass-mono corrections");

    // 9. Broadband phase & delay alignment (layered drums/guitars/vocals)
    constexpr double kSr = 48000.0;
    constexpr int kLen = 2048;
    constexpr int kDelaySamples = 96; // 2.0 ms
    std::vector<float> refSig(kLen, 0.0f);
    std::vector<float> tgtSig(kLen, 0.0f);
    for (int i = 0; i < kLen; ++i)
        refSig[static_cast<size_t>(i)] = std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(i) / static_cast<float>(kSr))
                                       + 0.4f * std::sin(2.0f * 3.14159265f * 1350.0f * static_cast<float>(i) / static_cast<float>(kSr));
    for (int i = kDelaySamples; i < kLen; ++i)
        tgtSig[static_cast<size_t>(i - kDelaySamples)] = -refSig[static_cast<size_t>(i)]; // Inverted polarity + 2 ms offset
    const auto phaseRes = computeBroadbandPhaseAndDelayAlignment(refSig.data(), tgtSig.data(), kLen, kSr, 5.0f);
    require(phaseRes.valid && phaseRes.invertPolarity && std::abs(phaseRes.delayMs - 2.0f) < 0.15f
                && phaseRes.afterCorrelation > 0.90f,
            "broadband phase aligner recovers 2 ms delay and inverted polarity");

    // 10. Natural-language mix directive parser
    const auto nlVocal = parseNaturalLanguageMixPrompt("make the vocal cut through the drop and widen synths");
    require(nlVocal.matchedAny && nlVocal.targetSection == MixSection::Drop
                && nlVocal.hasFocusRole && nlVocal.focusRole == InstrumentRole::VocalLead
                && nlVocal.vocalForwardDeltaDb > 1.0f && nlVocal.widthDelta > 0.1f,
            "NL mix parser extracts drop section, vocal focus, forward boost, and stereo width");
    const auto nlMud = parseNaturalLanguageMixPrompt("tighten the 808 mud, warmer analog master");
    require(nlMud.matchedAny && nlMud.lowEndWeightDeltaDb < 0.0f && nlMud.deHarshDelta > 0.1f && nlMud.analogConsoleHint,
            "NL mix parser extracts mud tightening and analog warmth");

    // 11. Role-level taste nudge + breakdown reference integration in solver
    SolverSettings tasteSettings;
    tasteSettings.tasteRoleNudges[static_cast<size_t>(InstrumentRole::SupersawChords)] = { 1.4f, 1.12f, 0.8f, 3 };
    tasteSettings.hasReferenceTarget = true;
    tasteSettings.hasBreakdownReference = true;
    tasteSettings.refBands24.fill(0.04f);
    tasteSettings.refBreakdownBands24.fill(0.04f);
    tasteSettings.refBreakdownBands24[10] = 0.01f; // Breakdown has less 250 Hz than drop
    const auto tasteDirs = benchSolver.computeMasterMixDirectives({ k, b, s1 }, tasteSettings);
    const auto baseDirs = benchSolver.computeMasterMixDirectives({ k, b, s1 }, benchSettings);
    require(tasteDirs.size() == 3 && baseDirs.size() == 3
                && tasteDirs[2].assignedGainDb > baseDirs[2].assignedGainDb + 0.5f
                && tasteDirs[2].sectionEq6TrimDb[1][1] < baseDirs[2].sectionEq6TrimDb[1][1],
            "solver applies role-level taste gain nudge and breakdown reference section EQ trim");

    // 12. Pairwise dynamic sidechain for TrackMaskingRule
    TrackMaskingRule pairRule;
    pairRule.priorityTrackId = 1;
    pairRule.yieldingTrackId = 2;
    pairRule.priorityTrackName = "Vocal";
    pairRule.yieldingTrackName = "Chords";
    pairRule.maxCutDb = 3.0f;
    pairRule.minFrequencyHz = 800.0f;
    pairRule.maxFrequencyHz = 4500.0f;
    const float pairSilent = computePairwiseDynamicSidechainGainDb(pairRule, -40.0f, -28.0f, 2.5f);
    const float pairActive = computePairwiseDynamicSidechainGainDb(pairRule, -16.0f, -28.0f, 2.5f);
    require(pairSilent == 0.0f && pairActive < -1.0f && pairActive >= -pairRule.maxCutDb,
            "pairwise dynamic sidechain ducks proportionally up to rule.maxCutDb");

    // 13. OnnxMixRegressor delta clamping & NaN safety
    const auto regClamped = OnnxMixRegressor::clampPredictedDeltas(
        { 12.0f, -2.0f, std::nanf(""), 5.0f, -5.0f, 1.0f, -1.0f, 0.5f });
    require(regClamped.valid && regClamped.gainDeltaDb == 4.0f && regClamped.panDelta == -0.35f
                && regClamped.eq6DeltaDb[0] == 0.0f && regClamped.eq6DeltaDb[1] == 3.5f
                && regClamped.eq6DeltaDb[2] == -3.5f,
            "mix regressor clamps out-of-range and NaN predictions safely");

    // 14. Per-band crest-factor reference dynamics in computeAutoMasterProfile
    MixTrackSnapshot masterSnap = makeTrack(999, "Master", InstrumentRole::MasterBus, -13.0f);
    SolverSettings dynRefSettings;
    dynRefSettings.hasReferenceTarget = true;
    dynRefSettings.refBands24.fill(0.04f);
    dynRefSettings.refBand3Plr = { 4.5f, 7.5f, 4.5f }; // Dense/compressed low & high bands
    const auto denseMaster = MultiTrackPanSolver::computeAutoMasterProfile(masterSnap, dynRefSettings);
    dynRefSettings.refBand3Plr = { 12.5f, 7.5f, 12.5f }; // Punchy/open low & high bands
    const auto openMaster = MultiTrackPanSolver::computeAutoMasterProfile(masterSnap, dynRefSettings);
    require(denseMaster.mbLowRatio > openMaster.mbLowRatio && denseMaster.mbHighRatio > openMaster.mbHighRatio,
            "per-band reference PLR steers low/high multiband compressor ratios");

    // 15. Temporal section classifier (Drop / Breakdown / Buildup)
    std::array<TemporalSectionFrame, 6> dropFrames {};
    for (auto& f : dropFrames) { f.rmsDb = -10.0f; f.lowBandShare = 0.48f; f.highBandShare = 0.22f; f.transientDensity = 0.72f; }
    std::array<TemporalSectionFrame, 6> brkFrames {};
    for (auto& f : brkFrames) { f.rmsDb = -20.0f; f.lowBandShare = 0.08f; f.highBandShare = 0.25f; f.transientDensity = 0.15f; }
    std::array<TemporalSectionFrame, 6> bldFrames {};
    for (int i = 0; i < 6; ++i)
    {
        bldFrames[static_cast<size_t>(i)].rmsDb = -20.0f + 1.5f * static_cast<float>(i);
        bldFrames[static_cast<size_t>(i)].lowBandShare = 0.10f;
        bldFrames[static_cast<size_t>(i)].highBandShare = 0.25f + 0.06f * static_cast<float>(i);
        bldFrames[static_cast<size_t>(i)].transientDensity = 0.40f;
    }
    require(classifySectionWithTemporalContext(dropFrames.data(), 6, -13.0f) == MixSection::Drop,
            "temporal section classifier detects Drop");
    require(classifySectionWithTemporalContext(brkFrames.data(), 6, -13.0f) == MixSection::Breakdown,
            "temporal section classifier detects Breakdown");
    require(classifySectionWithTemporalContext(bldFrames.data(), 6, -13.0f) == MixSection::Buildup,
            "temporal section classifier detects Buildup");

    // 16. Quiet-instrument audibility floor & hot-instrument trim (prevents loud/quiet extremes)
    auto loudKick = makeTrack(201, "Kick", InstrumentRole::Kick, -12.0f);
    auto hotLead = makeTrack(202, "Hot Lead", InstrumentRole::PluckArp, -3.0f);
    auto quietChords = makeTrack(203, "Quiet Chords", InstrumentRole::SupersawChords, -35.0f);
    const auto audibleDirs = benchSolver.computeMasterMixDirectives({ loudKick, hotLead, quietChords }, benchSettings);
    require(audibleDirs.size() == 3
                && audibleDirs[1].assignedGainDb < -10.5f
                && audibleDirs[2].assignedGainDb > 4.0f,
            "solver tames hot tracks below -10.5 dB and lifts quiet supporting instruments");

    // 17. Name-assisted disambiguation for subby kicks and mono synths
    AudioFeatures subbyKickFeat;
    subbyKickFeat.isActive = true;
    subbyKickFeat.rmsDb = -12.0f;
    subbyKickFeat.bandEnergies = { 0.65f, 0.25f, 0.05f, 0.03f, 0.01f, 0.01f, 0.00f, 0.00f };
    subbyKickFeat.centroidNorm = 0.12f;
    subbyKickFeat.transientRatio = 0.35f;
    subbyKickFeat.stereoCorrelation = 1.0f;
    InstrumentClassifier nameCls;
    require(nameCls.classify(subbyKickFeat, "kick").role == InstrumentRole::Kick,
            "explicit 'kick' track with sub energy classifies as Kick rather than Sub808");

    AudioFeatures monoSynthFeat;
    monoSynthFeat.isActive = true;
    monoSynthFeat.rmsDb = -14.0f;
    monoSynthFeat.bandEnergies = { 0.01f, 0.05f, 0.20f, 0.30f, 0.26f, 0.12f, 0.04f, 0.02f };
    monoSynthFeat.centroidNorm = 0.50f;
    monoSynthFeat.transientRatio = 0.25f;
    monoSynthFeat.stereoCorrelation = 1.0f;
    require(nameCls.classify(monoSynthFeat, "synth").role == InstrumentRole::SupersawChords,
            "explicit 'synth' track with mono mid energy classifies as SupersawChords rather than VocalLead");

    // 18. Master bus ClubPA makeup drive and finisher ceiling
    {
        AutoPanProcessor masterA, masterB;
        masterA.prepare(44100.0, 512);
        masterB.prepare(44100.0, 512);
        for (auto* m : { &masterA, &masterB })
        {
            m->setMasterBusMode(true);
            m->setOfflineRenderMode(true);
            m->setV24Finisher(true, 0); // ClubPA (-7 LUFS, -0.85 dB finisher ceiling)
            m->setMix(1.0f);
        }
        masterA.setMasterMakeupDb(0.0f);
        masterB.setMasterMakeupDb(8.0f);

        juce::AudioBuffer<float> bufA(2, 512), bufB(2, 512);
        float rmsA = 0.0f, rmsB = 0.0f, peakB = 0.0f;
        for (int blk = 0; blk < 16; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 44100.0f;
                const float s = 0.28f * std::sin(2.0f * 3.14159265f * 110.0f * t);
                bufA.setSample(0, i, s); bufA.setSample(1, i, s);
                bufB.setSample(0, i, s); bufB.setSample(1, i, s);
            }
            masterA.process(bufA);
            masterB.process(bufB);
            if (blk >= 8)
            {
                rmsA += bufA.getRMSLevel(0, 0, 512);
                rmsB += bufB.getRMSLevel(0, 0, 512);
                peakB = std::max(peakB, bufB.getMagnitude(0, 0, 512));
            }
        }
        require(rmsB > rmsA * 1.4f && peakB <= std::pow(10.0f, -0.78f / 20.0f),
                "master bus ClubPA +8 dB makeup drive boosts RMS without exceeding -0.80 dB ceiling");
    }

    // 19. Backing vocal disambiguation and wide stereo bed pan cap
    require(nameCls.classify(monoSynthFeat, "backing_vocal").role == InstrumentRole::BackingVocals,
            "backing_vocal track name classifies as BackingVocals rather than VocalLead");
    require(nameCls.classify(monoSynthFeat, "choir_pad").role == InstrumentRole::ChoirEnsemble,
            "choir_pad track name classifies as ChoirEnsemble");
    {
        MixTrackSnapshot wideSaw;
        wideSaw.instanceId = 50;
        wideSaw.role = InstrumentRole::SupersawChords;
        wideSaw.isActive = true;
        wideSaw.stereoCorrelation = 0.35f;
        const float cappedPan = MultiTrackPanSolver::effectiveMaxPanForTrack(wideSaw, 1.0f);
        require(cappedPan <= 0.40f && cappedPan >= 0.18f,
                "wide stereo SupersawChords pan is capped to preserve stereo image balance");
    }

    // 20. Single SnareClap stays tightly anchored near center (<= 8%)
    {
        MixTrackSnapshot kick, snare, keys;
        kick.instanceId = 1; kick.role = InstrumentRole::Kick; kick.isActive = true; kick.rmsDb = -12.0f;
        snare.instanceId = 2; snare.role = InstrumentRole::SnareClap; snare.isActive = true; snare.rmsDb = -14.0f;
        snare.bandEnergies = { 0.02f, 0.08f, 0.22f, 0.28f, 0.22f, 0.12f, 0.04f, 0.02f };
        keys.instanceId = 3; keys.role = InstrumentRole::PianoKeys; keys.isActive = true; keys.rmsDb = -14.0f;
        keys.bandEnergies = snare.bandEnergies;
        MultiTrackPanSolver snareSolver;
        SolverSettings sCfg;
        const auto sol = snareSolver.solve({ kick, snare, keys }, 2, sCfg);
        require(std::abs(sol.recommendedPan) <= 0.085f,
                "single SnareClap track stays tightly anchored near center");
    }

    // 21. FX riser and LeadSynth disambiguation
    require(nameCls.classify(monoSynthFeat, "fx_riser").role == InstrumentRole::PadFXRiser,
            "fx_riser classifies as PadFXRiser rather than VocalLead");
    require(nameCls.classify(monoSynthFeat, "lead_synth").role == InstrumentRole::LeadSynth,
            "lead_synth classifies as LeadSynth rather than VocalLead");

    // 22. Orchestral/acoustic role disambiguation
    require(nameCls.classify(monoSynthFeat, "flute_woodwinds").role == InstrumentRole::FluteWoodwinds,
            "flute_woodwinds classifies as FluteWoodwinds rather than VocalLead");
    require(nameCls.classify(monoSynthFeat, "harp_plucked").role == InstrumentRole::HarpPlucked,
            "harp_plucked classifies as HarpPlucked");

    // 23. NaturalLanguageMixParser negative gain & bass balance intents
    {
        const auto quietSynth = parseNaturalLanguageMixPrompt("turn down the synth, too much bass");
        require(quietSynth.matchedAny && quietSynth.hasFocusRole
                    && quietSynth.focusRole == InstrumentRole::SupersawChords
                    && quietSynth.focusGainDeltaDb < -1.0f
                    && quietSynth.lowEndWeightDeltaDb < -0.5f,
                "prompt parser handles negative focus gain and bass reduction");
    }

    // 24. Sparse vocal stem uses active-passage loudness rather than whole-file silence-diluted LUFS
    {
        constexpr double sr = 44100.0;
        constexpr int nSamples = 44100 * 4;
        juce::AudioBuffer<float> sparseVox(2, nSamples);
        sparseVox.clear();
        // Active only in the last 0.8s (20% duty cycle) at -12 dBFS peak
        for (int i = 44100 * 3; i < nSamples; ++i)
        {
            const float s = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / static_cast<float>(sr));
            sparseVox.setSample(0, i, s);
            sparseVox.setSample(1, i, s);
        }
        SpectralAnalyzer analyzer;
        InstrumentClassifier cls;
        const auto snap = OfflineBatchStemRendererTestAccess::analyze(
            sparseVox, "lead_vocal", 99ULL, sr, analyzer, cls);
        require(snap.shortTermLufs > -22.0f && snap.rmsDb > -18.0f,
                "sparse vocal stem measures active-passage loudness without over-boosting silence");
    }

    // 25. BroadbandPhaseAlignment finds exact correlation peak rather than stopping early on slope
    {
        constexpr double sr = 44100.0;
        constexpr int nSamples = 1024;
        constexpr int trueDelaySamples = 20;
        std::vector<float> ref(nSamples, 0.0f), tgt(nSamples, 0.0f);
        for (int i = 0; i < nSamples; ++i)
        {
            const float x = std::sin(2.0f * 3.14159265f * 420.0f * static_cast<float>(i) / static_cast<float>(sr));
            ref[static_cast<size_t>(i)] = x;
            if (i >= trueDelaySamples)
                tgt[static_cast<size_t>(i - trueDelaySamples)] = x;
        }
        const auto align = computeBroadbandPhaseAndDelayAlignment(ref.data(), tgt.data(), nSamples, sr, 5.0f);
        const float expectedMs = static_cast<float>(trueDelaySamples * 1000.0 / sr);
        require(align.valid && std::abs(align.delayMs - expectedMs) < 0.03f && align.afterCorrelation > 0.98f,
                "broadband phase alignment finds exact sample-accurate delay peak");
    }

    // 26. Quiet high-crest-factor instrument is lifted cleanly without peak-limit starvation
    {
        MixTrackSnapshot kick, quietGtr;
        kick.instanceId = 1; kick.role = InstrumentRole::Kick; kick.isActive = true;
        kick.rmsDb = -10.0f; kick.shortTermLufs = -10.0f; kick.maxTruePeakDbTp = -2.0f;
        quietGtr.instanceId = 2; quietGtr.role = InstrumentRole::Guitar; quietGtr.isActive = true;
        quietGtr.rmsDb = -26.0f; quietGtr.shortTermLufs = -26.0f; quietGtr.maxTruePeakDbTp = -5.0f;
        quietGtr.dynamicRangePlr = 15.0f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.allowFloatStemHeadroom = true;
        auto dirs = s.computeMasterMixDirectives({ kick, quietGtr }, cfg);
        require(dirs.size() == 2, "quiet high-crest guitar directive generated");
        const float stemGain = OfflineBatchStemRendererTestAccess::peakLimitedGain(dirs[1], quietGtr);
        require(stemGain > 4.5f,
                "quiet high-crest guitar is boosted > +4.5 dB instead of starved by peak guard");
    }

    // 27. Temporal section classifier transitions Breakdown -> Drop for offline & live automation
    {
        std::array<TemporalSectionFrame, 8> brkFrames {}, dropFrames {};
        for (auto& f : brkFrames)
        {
            f.rmsDb = -24.0f; f.lowBandShare = 0.08f; f.highBandShare = 0.35f; f.transientDensity = 0.15f;
        }
        for (auto& f : dropFrames)
        {
            f.rmsDb = -10.0f; f.lowBandShare = 0.50f; f.highBandShare = 0.25f; f.transientDensity = 0.75f;
        }
        const auto s1 = classifySectionWithTemporalContext(brkFrames.data(), 8, -16.0f, MixSection::Idle);
        const auto s2 = classifySectionWithTemporalContext(dropFrames.data(), 8, -16.0f, s1);
        require(s1 == MixSection::Breakdown && s2 == MixSection::Drop,
                "temporal section classifier distinguishes Breakdown and Drop transitions");
    }

    // 28. MixContext feature builder aggregates active tracks cleanly for live/batch MixRegressor
    {
        MixTrackSnapshot t1, t2;
        t1.instanceId = 1; t1.isActive = true; t1.role = InstrumentRole::Kick;
        t1.bandEnergies = { 0.6f, 0.3f, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        t2.instanceId = 2; t2.isActive = true; t2.role = InstrumentRole::VocalLead;
        t2.bandEnergies = { 0.0f, 0.1f, 0.2f, 0.3f, 0.3f, 0.1f, 0.0f, 0.0f };
        const auto ctx = MultiTrackPanSolver::buildMixContextFeatures({ t1, t2 });
        require(std::abs(ctx.bandEnergies[0] - 0.3f) < 0.01f && std::abs(ctx.bandEnergies[3] - 0.15f) < 0.01f,
                "buildMixContextFeatures averages spectral bands across active tracks");
    }

    // 29. Key-aware fundamental protection prevents over-cutting a track's 1/3-octave root band
    {
        MixTrackSnapshot lead, gtr;
        lead.instanceId = 1; lead.isActive = true; lead.role = InstrumentRole::VocalLead; lead.rmsDb = -10.0f;
        gtr.instanceId = 2; gtr.isActive = true; gtr.role = InstrumentRole::Guitar; gtr.rmsDb = -14.0f;
        gtr.fundamentalHz = 200.0f; // matches kBand24CenterHz[6] = 200 Hz
        lead.bands24.fill(0.08f);
        gtr.bands24.fill(0.08f);
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto sol = s.solve({ lead, gtr }, 2, cfg);
        require(sol.unmask24Db[6] >= -1.55f,
                "key-aware fundamental protection prevents >1.5 dB cut at track's root 1/3-octave band");
    }

    // 30. Master profile reference width steering and monoLossRisk sideLowCutHz guard
    {
        MixTrackSnapshot m;
        m.instanceId = 1; m.isActive = true; m.role = InstrumentRole::MasterBus;
        m.rmsDb = -12.0f; m.rmsLinear = 0.25f;
        m.stereoCorrelation = 0.05f;
        m.band3Corr = { 0.95f, 0.10f, 0.05f };
        SolverSettings cfg;
        const auto pRisk = MultiTrackPanSolver::computeAutoMasterProfile(m, cfg, 100, 4.0);
        require(pRisk.monoLossRisk && pRisk.sideLowCutHz >= 140.0f && pRisk.midSideWidth <= 0.88f,
                "monoLossRisk preserves >=140 Hz side low-cut even when low band is mono");

        m.stereoCorrelation = 0.80f;
        m.band3Corr = { 0.95f, 0.80f, 0.75f };
        const auto pNoRef = MultiTrackPanSolver::computeAutoMasterProfile(m, cfg, 100, 4.0);
        cfg.hasReferenceTarget = true;
        cfg.refMatchAmount = 1.0f;
        cfg.refStereoWidth = 1.0f;
        const auto pWideRef = MultiTrackPanSolver::computeAutoMasterProfile(m, cfg, 100, 4.0);
        require(pWideRef.midSideWidth > pNoRef.midSideWidth,
                "reference target stereo width steers master M/S width");
    }

    // 31. Dense arrangement lifts secondary HPF to clear low-end mud when Kick/Bass are active
    {
        MixTrackSnapshot kick, pad, vox, gtr, keys, arp;
        kick.instanceId = 1; kick.isActive = true; kick.role = InstrumentRole::Kick; kick.rmsDb = -10.0f;
        pad.instanceId = 2; pad.isActive = true; pad.role = InstrumentRole::PadFXRiser; pad.rmsDb = -16.0f;
        vox.instanceId = 3; vox.isActive = true; vox.role = InstrumentRole::VocalLead; vox.rmsDb = -12.0f;
        gtr.instanceId = 4; gtr.isActive = true; gtr.role = InstrumentRole::Guitar; gtr.rmsDb = -15.0f;
        keys.instanceId = 5; keys.isActive = true; keys.role = InstrumentRole::PianoKeys; keys.rmsDb = -15.0f;
        arp.instanceId = 6; arp.isActive = true; arp.role = InstrumentRole::PluckArp; arp.rmsDb = -15.0f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto sparseSol = s.solve({ kick, pad }, 2, cfg);
        const auto denseSol = s.solve({ kick, pad, vox, gtr, keys, arp }, 2, cfg);
        require(denseSol.recommendedHpfHz > sparseSol.recommendedHpfHz + 12.0f,
                "dense arrangement lifts secondary Pad HPF vs sparse arrangement");
    }

    // 32. Vocal-pocket wet-FX ducking tightens competing mid-range reverb when Lead Vocal is active
    {
        MixTrackSnapshot vox, gtr;
        vox.instanceId = 1; vox.isActive = true; vox.role = InstrumentRole::VocalLead; vox.rmsDb = -12.0f;
        gtr.instanceId = 2; gtr.isActive = true; gtr.role = InstrumentRole::Guitar; gtr.rmsDb = -15.0f;
        gtr.bandEnergies = { 0.01f, 0.05f, 0.14f, 0.28f, 0.24f, 0.18f, 0.07f, 0.03f };
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.reverbAmount = 0.6f;
        const auto noVoxSol = s.solve({ gtr }, 2, cfg);
        const auto withVoxSol = s.solve({ vox, gtr }, 2, cfg);
        require(withVoxSol.recommendedReverbMix < noVoxSol.recommendedReverbMix * 0.85f,
                "guitar reverb tightens when active Lead Vocal shares 1-4 kHz pocket");
    }

    // 33. Spectral L/R symmetry balancing separates competing bright tracks across Left and Right
    {
        MixTrackSnapshot kick, hat1, hat2, piano;
        kick.instanceId = 1; kick.isActive = true; kick.role = InstrumentRole::Kick; kick.rmsDb = -10.0f;
        hat1.instanceId = 2; hat1.isActive = true; hat1.role = InstrumentRole::HiHatPerc; hat1.rmsDb = -15.0f;
        hat1.bandEnergies = { 0.0f, 0.0f, 0.02f, 0.04f, 0.08f, 0.24f, 0.34f, 0.28f };
        hat2.instanceId = 3; hat2.isActive = true; hat2.role = InstrumentRole::PluckArp; hat2.rmsDb = -15.0f;
        hat2.bandEnergies = { 0.0f, 0.02f, 0.08f, 0.14f, 0.16f, 0.24f, 0.22f, 0.14f };
        piano.instanceId = 4; piano.isActive = true; piano.role = InstrumentRole::PianoKeys; piano.rmsDb = -14.0f;
        piano.bandEnergies = { 0.02f, 0.14f, 0.28f, 0.28f, 0.18f, 0.06f, 0.03f, 0.01f };
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto dirs = s.computeMasterMixDirectives({ kick, hat1, hat2, piano }, cfg);
        require(dirs.size() == 4 && (dirs[1].assignedPan * dirs[2].assignedPan <= 0.05f),
                "spectral L/R symmetry places bright HiHat and Arp on opposite sides");
    }

    // 34. Stem-separated reference balance & multi-harmonic key-locked EQ
    {
        ReferenceProfile rp;
        juce::AudioBuffer<float> drums(2, 512), bass(2, 512), vox(2, 512), other(2, 512);
        drums.clear(); bass.clear(); vox.clear(); other.clear();
        for (int i = 0; i < 512; ++i)
        {
            drums.setSample(0, i, 0.4f); drums.setSample(1, i, 0.4f);
            bass.setSample(0, i, 0.2f);  bass.setSample(1, i, 0.2f);
            vox.setSample(0, i, 0.5f);   vox.setSample(1, i, 0.5f);
            other.setSample(0, i, 0.1f); other.setSample(1, i, 0.1f);
        }
        ReferenceAnalyzer::populateStemBalance(rp, drums, bass, vox, other);
        require(rp.hasStemBalance && rp.refVocalVsInstrDb > -3.0f && rp.refBassVsDrumsDb < -4.0f,
                "ReferenceAnalyzer::populateStemBalance extracts vocal/instr and bass/drums ratios");

        MixTrackSnapshot lead, gtr;
        lead.instanceId = 1; lead.isActive = true; lead.role = InstrumentRole::VocalLead;
        lead.rmsDb = -10.0f; lead.fundamentalHz = 250.0f;
        lead.bands24.fill(0.04f);
        gtr.instanceId = 2; gtr.isActive = true; gtr.role = InstrumentRole::Guitar;
        gtr.rmsDb = -14.0f; gtr.fundamentalHz = 125.0f;
        gtr.bands24.fill(0.04f);
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto sol = s.solve({ lead, gtr }, 2, cfg);
        // 2 * 250 Hz = 500 Hz -> kBand24CenterHz[13] = 501 Hz
        require(sol.unmask24Db[13] < -0.15f,
                "multi-harmonic dynamic EQ carves 2*f0 overtone of higher-priority vocal");
    }

    // 35. PersonalMixTasteStore CSV feedback logger
    {
        std::array<float, 36> f {};
        std::array<float, 8> t {};
        f.fill(0.25f);
        t.fill(0.5f);
        const auto tmpCsv = juce::File::createTempFile(".csv");
        require(PersonalMixTasteStore::appendTrainingFeedbackCsv(f, t, tmpCsv)
                    && tmpCsv.loadFileAsString().contains("0.25000,")
                    && tmpCsv.loadFileAsString().contains("0.50000"),
                "PersonalMixTasteStore logs 36+8 training feedback rows as CSV");
        tmpCsv.deleteFile();
    }

    // 36. MixDoctorFixAction, dry low-end delay, and BPM-adaptive transient shaping
    {
        MixTrackSnapshot kick, snare, pad;
        kick.instanceId = 1; kick.isActive = true; kick.role = InstrumentRole::Kick; kick.rmsDb = -10.0f;
        snare.instanceId = 2; snare.isActive = true; snare.role = InstrumentRole::SnareClap;
        snare.rmsDb = -12.0f; snare.dynamicRangePlr = 14.0f;
        pad.instanceId = 3; pad.isActive = true; pad.role = InstrumentRole::PadFXRiser;
        pad.rmsDb = -14.0f; pad.stereoCorrelation = -0.2f; pad.resonanceSeverity = 0.7f; pad.resonanceFreqHz = 3600.0f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.phaseGuardEnabled = false;
        cfg.deHarshAmount = 0.2f;
        cfg.delayAmount = 0.8f;
        cfg.tightenAmount = 0.6f;
        cfg.bpm = 174.0;
        const auto kickSol = s.solve({ kick, snare, pad }, 1, cfg);
        require(kickSol.recommendedDelayMix == 0.0f && !kickSol.mixDoctorFixes.empty(),
                "kick stays 100% dry on delay and MixDoctor emits actionable fix objects");

        cfg.bpm = 95.0;
        const auto slowSnareSol = s.solve({ kick, snare, pad }, 2, cfg);
        cfg.bpm = 174.0;
        const auto fastSnareSol = s.solve({ kick, snare, pad }, 2, cfg);
        require(fastSnareSol.recommendedTighten > slowSnareSol.recommendedTighten,
                "BPM-adaptive transient/tail shaper tightens fast DnB drums more than slow acoustic drums");
    }

    // 37. Hum (50 Hz) + boxy room-mode (316 Hz) detection and Transient/Tonal split
    {
        MixTrackSnapshot vox;
        vox.instanceId = 1; vox.isActive = true; vox.role = InstrumentRole::VocalLead;
        vox.rmsDb = -16.0f;
        vox.bands24.fill(0.02f);
        vox.bands24[3] = 0.14f;  // 50 Hz mains hum spike
        vox.bands24[11] = 0.18f; // 316 Hz boxy room mode
        MixTrackSnapshot snare;
        snare.instanceId = 2; snare.isActive = true; snare.role = InstrumentRole::SnareClap;
        snare.rmsDb = -14.0f; snare.spectralTiltDb = -4.5f; snare.transientRatio = 0.20f;
        snare.bands24.fill(0.03f);
        snare.bands24[10] = 0.16f;

        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.studioCleanerAmount = 0.8f;
        const auto voxSol = s.solve({ vox, snare }, 1, cfg);
        const auto snareSol = s.solve({ vox, snare }, 2, cfg);
        require(std::abs(voxSol.humDetectHz - 50.0f) < 0.1f && voxSol.humNotchDepthDb < -1.5f
                    && std::abs(voxSol.roomModeHz - 316.0f) < 1.0f && voxSol.roomModeDipDb < -0.8f,
                "50 Hz mains hum and 316 Hz boxy room mode are detected with surgical notch depths");
        require(snareSol.transientBrightDb > 0.5f && snareSol.tonalBodyTiltDb < -0.2f,
                "transient/tonal split brightens dull snare attack while tightening sustain");
    }

    // 38. Reference Room-Space Matcher + M/S Spectral Unmasking + L/R Balance Guard
    {
        MixTrackSnapshot vox, pad;
        vox.instanceId = 1; vox.isActive = true; vox.role = InstrumentRole::VocalLead;
        vox.rmsDb = -12.0f; vox.bands24.fill(0.04f); vox.bands24[16] = 0.20f; vox.bandEnergies[4] = 0.45f;
        pad.instanceId = 2; pad.isActive = true; pad.role = InstrumentRole::SupersawChords;
        pad.rmsDb = -13.0f; pad.stereoCorrelation = 0.45f;
        pad.bands24.fill(0.04f); pad.bands24[16] = 0.22f; pad.bandEnergies[4] = 0.45f;

        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.reverbAmount = 0.6f;
        cfg.midSideUnmaskEnabled = true;
        cfg.refMatchAmount = 0.8f;
        cfg.hasRefRoomProfile = true;
        cfg.refReverbDecayMs = 1500.0f;
        cfg.refReverbWetHint = 0.28f;
        const auto padSol = s.solve({ vox, pad }, 2, cfg);
        require(padSol.recommendedReverbDecayScale > 1.05f && padSol.recommendedReverbMix > 0.05f,
                "reference room matcher scales reverb decay and wet mix toward reference space");
        require(padSol.midOnlyUnmaskActive && padSol.sideUnmask24Db[16] >= 0.0f,
                "M/S unmasking preserves Side channel when Mid is carved for lead vocal");
    }

    // 39. Micro-Timing Pocket Alignment & Section-Aware Vocal Doubler
    {
        const auto bassPocket = computePocketAlignment(124.0f, static_cast<int>(InstrumentRole::BassReese), 0.78f, 0.20f);
        const auto snarePocket = computePocketAlignment(96.0f, static_cast<int>(InstrumentRole::SnareClap), 0.60f, 0.30f);
        require(bassPocket.pocketOffsetMs > 0.5f && !bassPocket.isLayback
                    && snarePocket.pocketOffsetMs > 1.5f && snarePocket.isLayback,
                "pocket alignment locks soft bass behind kick and gives mid-tempo snare groove layback");

        MixTrackSnapshot vox;
        vox.instanceId = 1; vox.isActive = true; vox.role = InstrumentRole::VocalLead;
        vox.rmsDb = -11.0f; vox.stereoCorrelation = 0.96f;
        vox.bandEnergies = { 0.22f, 0.22f, 0.20f, 0.20f, 0.10f, 0.06f, 0.0f, 0.0f };
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.doublerAmount = 0.7f;
        cfg.vocalCleanEnabled = true;
        const auto voxSol = s.solve({ vox }, 1, cfg);
        require(voxSol.doublerConsonantDuck > 0.4f && voxSol.doublerMix > 0.05f,
                "vocal doubler enables consonant ducking for crisp lead diction");
    }

    // 40. Adaptive Clipper/Limiter + Pairwise Masking Matrix
    {
        MixTrackSnapshot m;
        m.instanceId = 1; m.isActive = true; m.role = InstrumentRole::MasterBus;
        m.rmsDb = -11.0f; m.dynamicRangePlr = 12.0f; m.transientRatio = 0.65f;
        m.bandEnergies = { 0.22f, 0.20f, 0.18f, 0.16f, 0.12f, 0.08f, 0.04f, 0.0f };
        m.bands24.fill(0.04f);
        SolverSettings cfg;
        cfg.masterCharacter = 2; // Punch
        cfg.loudnessTarget = LoudnessTarget::ClubPA;
        const auto masterProf = MultiTrackPanSolver::computeAutoMasterProfile(m, cfg);
        require(masterProf.valid && masterProf.adaptiveClipperDrive > 0.15f,
                "adaptive clipper/limiter optimizer engages controlled soft-clipper on high-crest club masters");

        MixTrackSnapshot gtr, keys;
        gtr.instanceId = 2; gtr.isActive = true; gtr.role = InstrumentRole::ElectricGuitar;
        gtr.trackName = "Guitar"; gtr.rmsDb = -14.0f; gtr.bands24.fill(0.02f); gtr.bands24[14] = 0.28f;
        keys.instanceId = 3; keys.isActive = true; keys.role = InstrumentRole::PianoKeys;
        keys.trackName = "Keys"; keys.rmsDb = -14.0f; keys.bands24.fill(0.02f); keys.bands24[14] = 0.26f;
        MultiTrackPanSolver s;
        const auto clashSol = s.solve({ gtr, keys }, 2, cfg);
        require(!clashSol.pairwiseClashes.empty()
                    && std::abs(clashSol.pairwiseClashes[0].peakFreqHz - kBand24CenterHz[14]) < 1.0f,
                "pairwise masking matrix identifies top clashing pair and exact peak frequency");
    }

    // 41. Multi-Clause Natural Language Mix Assistant & Streaming Normalization Audit
    {
        const auto nlp = parseMultiClauseMixPrompt("punchier snare, wider synth, and warmer master");
        require(nlp.matchedAny && nlp.clauses.size() >= 2 && !nlp.diffSummary.empty()
                    && nlp.deHarshDelta > 0.1f && nlp.analogConsoleHint,
                "multi-clause NLP parser extracts multiple role directives and diff summary");

        const auto audit = auditStreamingTargets(-7.5f, -0.3f, 6.5f);
        require(audit.spotify.normalizationGainDb < -6.0f && audit.appleSoundCheck.normalizationGainDb < -8.0f
                    && audit.anyClipRisk,
                "streaming normalization audit computes platform gain-down and AAC codec clip risk");
    }

    // 42. Interactive A/B Taste Calibration for OnnxMixRegressor
    {
        PersonalMixTasteStore store;
        const auto tmpTaste = juce::File::createTempFile(".txt");
        const auto tmpCsv = juce::File::createTempFile(".csv");
        std::array<float, 36> feats {};
        std::array<float, 8> targets {};
        feats.fill(0.2f);
        targets.fill(0.4f);
        const bool ok = store.recordAbCalibrationChoice(GenreProfile::TechnoHouse, true, feats, targets, tmpTaste, tmpCsv);
        require(ok && tmpTaste.existsAsFile() && tmpCsv.loadFileAsString().contains("0.20000,"),
                "interactive A/B taste calibration saves taste profile and appends CSV training row");
        tmpTaste.deleteFile();
        tmpCsv.deleteFile();
    }

    // 43. In-Key Harmonic Exciter, Virtual Bus Grouping, and Dynamic Hook-Expansion Choreography
    {
        MixTrackSnapshot kick, bass, pad;
        kick.instanceId = 1; kick.isActive = true; kick.role = InstrumentRole::Kick; kick.rmsDb = -10.0f; kick.rmsLinear = 0.316f;
        kick.bandEnergies = { 0.45f, 0.30f, 0.15f, 0.10f, 0.0f, 0.0f, 0.0f, 0.0f };
        bass.instanceId = 2; bass.isActive = true; bass.role = InstrumentRole::Sub808; bass.rmsDb = -11.0f; bass.rmsLinear = 0.28f;
        bass.fundamentalHz = 55.0f; bass.midiNote = 33; // A1
        pad.instanceId = 3; pad.isActive = true; pad.role = InstrumentRole::PadFXRiser; pad.rmsDb = -16.0f; pad.rmsLinear = 0.158f;
        pad.stereoCorrelation = 0.45f;
        pad.fundamentalHz = 220.0f; pad.midiNote = 57; // A3
        pad.bandEnergies = { 0.05f, 0.15f, 0.30f, 0.30f, 0.15f, 0.05f, 0.0f, 0.0f };

        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.subEnhanceAmount = 0.6f;
        const auto bassSol = s.solve({ kick, bass, pad }, 2, cfg);
        const auto dropPadSol = s.solve({ kick, bass, pad }, 3, cfg);
        MixTrackSnapshot brkPad = pad;
        brkPad.rmsDb = -24.0f;
        brkPad.rmsLinear = 0.063f;
        brkPad.bandEnergies = { 0.01f, 0.03f, 0.26f, 0.35f, 0.25f, 0.10f, 0.0f, 0.0f };
        const auto brkPadSol = s.solve({ brkPad }, 3, cfg);
        require(std::abs(bassSol.inKeyHarmonicFocusHz - 55.0f) < 0.5f && bassSol.virtualBusGroup == 2,
                "in-key harmonic exciter tunes to track fundamental and assigns virtual BassBus");
        require(dropPadSol.hookWidthChoreographyScale > 1.05f && brkPadSol.hookWidthChoreographyScale < 0.90f,
                "dynamic hook choreography narrows breakdown/verse and snaps Drop stereo width open");
    }

    // 44. Backing-Vocal Formant Guard, One-Click MixDoctorFixAction Directives & Solo Clash
    {
        MixTrackSnapshot lead, bvox1, bvox2;
        lead.instanceId = 1; lead.isActive = true; lead.role = InstrumentRole::VocalLead; lead.rmsDb = -11.0f;
        bvox1.instanceId = 2; bvox1.isActive = true; bvox1.role = InstrumentRole::BackingVocals; bvox1.rmsDb = -15.0f;
        bvox2.instanceId = 3; bvox2.isActive = true; bvox2.role = InstrumentRole::BackingVocals; bvox2.rmsDb = -15.0f;

        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.vocalAutoStackEnabled = true;
        const auto bv1Sol = s.solve({ lead, bvox1, bvox2 }, 2, cfg);
        const auto bv2Sol = s.solve({ lead, bvox1, bvox2 }, 3, cfg);
        require(bv1Sol.isBackingVocalAutoStacked && bv1Sol.backingFormantGuardDb < -2.0f
                    && (bv1Sol.backingSpreadPan * bv2Sol.backingSpreadPan) < 0.0f,
                "backing vocal formant guard carves lead overlap and spreads harmonies opposite L/R");

        MixDoctorFixAction fix { "Stereo clash", "Pad", 3ULL, 1, 1.0f };
        const auto dirs = MultiTrackPanSolver::buildDirectivesFromMixDoctorFixes({ lead, bvox1, bvox2 }, { fix });
        const auto soloIds = MultiTrackPanSolver::getSoloClashInstanceIds({ "A", "B", 2ULL, 3ULL, 1000.0f, 0.8f });
        require(dirs.size() == 1 && dirs[0].assignedPhaseInvert == 1 && soloIds[0] == 2ULL && soloIds[1] == 3ULL,
                "MixDoctorFixAction builds executable directives and Solo Clash returns clashing pair IDs");
    }

    // 45. Onset Tempo Tracker & ISO 226 Equal-Loudness / Fatigue Guard
    {
        constexpr double sr = 44100.0;
        constexpr int totalSamples = 44100 * 4;
        std::vector<float> pulse(static_cast<size_t>(totalSamples), 0.0f);
        const int beatSamples = static_cast<int>(sr * 0.5); // 120 BPM
        for (int b = 0; b * beatSamples + 400 < totalSamples; ++b)
        {
            const int start = b * beatSamples;
            for (int i = 0; i < 400; ++i)
                pulse[static_cast<size_t>(start + i)] = 0.8f * std::exp(-static_cast<float>(i) / 120.0f);
        }
        const auto tempo = estimateAudioTempoFromOnsets(pulse.data(), totalSamples, sr);
        require(tempo.valid && std::abs(tempo.estimatedBpm - 120.0f) < 4.0f,
                "onset autocorrelation tempo tracker estimates 120 BPM within tolerance");

        const auto iso = computeIso226FatigueAndContour(-9.0f, 0.42f, -22.0f);
        require(iso.fatigueScore01 > 0.5f && iso.presenceCompDb < -0.5f
                    && iso.lowEndContourDb > 1.0f && iso.highAirContourDb > 0.5f,
                "ISO 226 fatigue guard tames harsh 2-5kHz and contours bass/air at quiet listening levels");
    }

    // 46. Reference Mix Recipe Diff & CSV Dataset Curation
    {
        ReferenceProfile ref;
        ref.valid = true;
        ref.hasStemBalance = true;
        ref.refVocalVsInstrDb = 2.0f;
        ref.refBassVsDrumsDb = -1.0f;
        ref.band3Width = { 0.1f, 0.65f, 0.7f };
        ref.estimatedPlr = 9.0f;
        ref.hasRoomProfile = true;
        ref.refReverbDecayMs = 1200.0f;
        const auto recipe = buildReferenceMixRecipeDiff(ref, -0.5f, -1.0f, 0.40f, 6.5f, 700.0f);
        require(recipe.size() >= 4, "reference Mix Recipe Diff emits stem, width, punch, and room guidance");

        const auto tmpCsv = juce::File::createTempFile(".csv");
        juce::String validRow;
        for (int i = 0; i < 44; ++i)
            validRow << "0.25" << (i + 1 < 44 ? "," : "\n");
        tmpCsv.replaceWithText("bad,row\n" + validRow + "999.0," + validRow);
        const int kept = PersonalMixTasteStore::curateTrainingFeedbackCsv(tmpCsv, 50);
        require(kept == 1, "CSV dataset curation filters malformed and outlier rows");
        tmpCsv.deleteFile();
    }

    // 47. Stem Boundary Cleaner & Polyphonic Low-Interval Mud Solver
    {
        juce::AudioBuffer<float> buf(2, 4410);
        for (int i = 0; i < 4410; ++i)
        {
            buf.setSample(0, i, 0.5f + 0.1f); // 0.5 + 0.1 DC offset
            buf.setSample(1, i, 0.5f + 0.1f);
        }
        OfflineBatchStemRenderer::cleanStemBoundaries(buf, 44100.0);
        require(std::abs(buf.getSample(0, 0)) < 0.01f && std::abs(buf.getSample(0, 4409)) < 0.01f,
                "stem boundary cleaner removes DC offset and applies click-free micro fades");

        MixTrackSnapshot piano, pad;
        piano.instanceId = 1; piano.isActive = true; piano.role = InstrumentRole::PianoKeys; piano.rmsDb = -12.0f;
        piano.bands24.fill(0.02f); piano.bands24[9] = 0.12f; piano.bands24[10] = 0.12f;
        pad.instanceId = 2; pad.isActive = true; pad.role = InstrumentRole::PadFXRiser; pad.rmsDb = -13.0f;
        pad.bands24.fill(0.02f); pad.bands24[9] = 0.12f; pad.bands24[10] = 0.12f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto padSol = s.solve({ piano, pad }, 2, cfg);
        require(padSol.lowIntervalMudDipDb < -0.5f,
                "polyphonic low-interval mud solver carves stacked 158-316 Hz chord mud");
    }

    // 48. Loudness-Compensated Parallel Makeup & 24-Band Masking Overlay Summary
    {
        MixTrackSnapshot kick, gtr;
        kick.instanceId = 1; kick.isActive = true; kick.role = InstrumentRole::Kick;
        kick.trackName = "Kick"; kick.rmsDb = -10.0f; kick.dynamicRangePlr = 12.0f;
        kick.bands24.fill(0.02f); kick.bands24[12] = 0.25f;
        gtr.instanceId = 2; gtr.isActive = true; gtr.role = InstrumentRole::ElectricGuitar;
        gtr.trackName = "Guitar"; gtr.rmsDb = -13.0f; gtr.bands24.fill(0.02f); gtr.bands24[12] = 0.25f;

        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.parallelPunchAmount = 0.8f;
        const auto kickSol = s.solve({ kick, gtr }, 1, cfg);
        require(kickSol.parallelCrushMix > 0.05f && kickSol.parallelMakeupTrimDb < -0.1f,
                "loudness-compensated parallel NY crush applies negative makeup trim");

        const auto overlay = MultiTrackPanSolver::buildMaskingOverlaySummary({ kick, gtr }, kickSol);
        require(!overlay.topMaskerName.empty() && overlay.peakCarveHz > 20.0f,
                "24-band masking overlay summary identifies top clashing pair and peak carve Hz");
    }

    // 49. AI De-Clipper Peak Reconstruction & Drum-Layer Complementary Split
    {
        std::array<float, 16> clipBuf { 0.2f, 0.5f, 0.85f, 0.999f, 0.999f, 0.999f, 0.999f, 0.999f, 0.85f, 0.5f, 0.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        const int repaired = AutoPanProcessor::reconstructClippedPeaks(clipBuf.data(), static_cast<int>(clipBuf.size()));
        require(repaired == 1 && clipBuf[5] > 1.0f,
                "AI de-clipper detects flat-topped clip run and reconstructs parabolic crest");

        MixTrackSnapshot kick, loop;
        kick.instanceId = 1; kick.isActive = true; kick.role = InstrumentRole::Kick; kick.rmsDb = -10.0f;
        loop.instanceId = 2; loop.isActive = true; loop.role = InstrumentRole::DrumLoop; loop.rmsDb = -13.0f;
        loop.bandEnergies[0] = 0.20f; loop.bandEnergies[1] = 0.15f;
        const auto split = computeDrumLayerSplit(std::vector<MixTrackSnapshot>{ kick, loop }, loop);
        require(split.hasLayerConflict && split.highPassHz >= 120.0f && split.punchPolarityCheck,
                "drum-layer split high-passes DrumLoop above Kick sub thump and flags punch phase check");
    }

    // 50. Musical Macro Automation, End-of-Phrase Delay Throw & Split-Band Bass Crossover
    {
        const auto dropMacro = computeMusicalMacroGainDb(MixSection::Drop, 0.4f, false);
        const auto brkMacro = computeMusicalMacroGainDb(MixSection::Breakdown, 0.6f, false);
        const auto outroMacro = computeMusicalMacroGainDb(MixSection::Breakdown, 0.98f, true);
        require(dropMacro.gainDb > 0.4f && brkMacro.gainDb < -0.5f && outroMacro.fadeScale01 < 0.25f,
                "musical macro automation applies Drop swell, Breakdown pullback, and outro fade");

        MixTrackSnapshot vox, sub;
        vox.instanceId = 1; vox.isActive = true; vox.role = InstrumentRole::VocalLead; vox.rmsDb = -11.0f;
        sub.instanceId = 2; sub.isActive = true; sub.role = InstrumentRole::Sub808; sub.rmsDb = -12.0f;
        sub.bands24.fill(0.02f); sub.bands24[3] = 0.35f; // Sub-heavy, thin 100-158 Hz upper-bass
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.delayAmount = 0.5f;
        const auto voxSol = s.solve({ vox, sub }, 1, cfg);
        const auto subSol = s.solve({ vox, sub }, 2, cfg);
        require(voxSol.throwDelayMix > 0.2f && subSol.bassSubCrossoverHz < 120.0f && subSol.upperBassGrowlDrive > 0.1f,
                "end-of-phrase delay throw and split-band bass crossover/growl activate appropriately");
    }

    // 51. Band-Resolved >4kHz L/R Symmetry Bias & Duplicate-Stem Detector
    {
        MixTrackSnapshot hatR, syn1, syn2;
        hatR.instanceId = 1; hatR.isActive = true; hatR.role = InstrumentRole::HiHatPerc;
        hatR.rmsDb = -14.0f; hatR.rmsLinear = 0.2f; hatR.currentPan = 0.85f;
        hatR.bandEnergies = { 0.0f, 0.0f, 0.0f, 0.0f, 0.1f, 0.45f, 0.45f, 0.0f };
        syn1.instanceId = 2; syn1.isActive = true; syn1.role = InstrumentRole::PluckArp;
        syn1.trackName = "Pluck_A"; syn1.rmsDb = -12.0f; syn1.rmsLinear = 0.25f;
        syn1.bands24.fill(0.04f); syn1.bands24[15] = 0.30f;
        syn2 = syn1;
        syn2.instanceId = 3; syn2.trackName = "Pluck_B"; syn2.rmsDb = -12.2f;

        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto sol = s.solve({ hatR, syn1, syn2 }, 2, cfg);
        require(sol.highBandLRSymmetryBias < -0.05f && !sol.duplicateStems.empty(),
                "high-band L/R symmetry bias detects right-heavy brightness and flags duplicate stems");
    }

    // 52. Reference-Free Genre Target Curve Scorer
    {
        MixTrackSnapshot thinLead;
        thinLead.instanceId = 1; thinLead.isActive = true; thinLead.role = InstrumentRole::VocalLead;
        thinLead.rmsDb = -12.0f;
        thinLead.bandEnergies = { 0.02f, 0.03f, 0.15f, 0.35f, 0.30f, 0.10f, 0.03f, 0.02f };
        const auto fit = MultiTrackPanSolver::scoreMixAgainstGenre({ thinLead }, GenreProfile::TechnoHouse);
        require(fit.score0to100 < 90 && !fit.recommendations.empty(),
                "reference-free genre scorer flags sub-deficient Techno mix with actionable advice");
    }

    // 53. Pitch-Tracked Sub-Bass Note Leveler & Coupled De-Box/Air See-Saw Tilt
    {
        MixTrackSnapshot subHi, subLo, boxyGtr;
        subHi.instanceId = 1; subHi.isActive = true; subHi.role = InstrumentRole::Sub808;
        subHi.rmsDb = -10.0f; subHi.fundamentalHz = 78.0f;
        subLo = subHi; subLo.instanceId = 2; subLo.fundamentalHz = 38.0f;
        boxyGtr.instanceId = 3; boxyGtr.isActive = true; boxyGtr.role = InstrumentRole::AcousticGuitar;
        boxyGtr.rmsDb = -13.0f;
        boxyGtr.bands24.fill(0.02f);
        boxyGtr.bands24[11] = 0.14f; boxyGtr.bands24[12] = 0.14f; boxyGtr.bands24[13] = 0.10f; // Boxy 400 Hz
        boxyGtr.bands24[22] = 0.01f; boxyGtr.bands24[23] = 0.01f; // Dull air

        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto hiSol = s.solve({ subHi }, 1, cfg);
        const auto loSol = s.solve({ subLo }, 2, cfg);
        const auto gtrSol = s.solve({ boxyGtr }, 3, cfg);
        require(hiSol.subNoteLevelTrimDb < -0.4f && loSol.subNoteLevelTrimDb > 0.3f,
                "pitch-tracked sub note leveler tames 78 Hz boom and supports 38 Hz fundamental");
        require(gtrSol.deBoxAirTiltDb > 0.4f,
                "coupled de-box/air tilt detects 400 Hz boxiness paired with dull >6.6 kHz");
    }

    // 54. Multi-Stage Master Tube/Tape Saturation & Mid-Range Density Budget Auto-Demotion
    {
        MixTrackSnapshot m;
        m.instanceId = 1; m.isActive = true; m.role = InstrumentRole::MasterBus;
        m.rmsDb = -11.0f; m.dynamicRangePlr = 12.5f; m.transientRatio = 0.65f;
        m.bandEnergies = { 0.10f, 0.12f, 0.20f, 0.18f, 0.14f, 0.12f, 0.10f, 0.04f };
        m.bands24.fill(0.04f);
        SolverSettings cfg;
        const auto mp = MultiTrackPanSolver::computeAutoMasterProfile(m, cfg);
        require(mp.tubeEvenWarmth > 0.03f && mp.tapeOddRounding > 0.05f,
                "master saturation profiler computes both tube even warmth and tape odd rounding");

        std::vector<MixTrackSnapshot> dense(7);
        for (int i = 0; i < 7; ++i)
        {
            dense[static_cast<size_t>(i)].instanceId = static_cast<uint64_t>(i + 1);
            dense[static_cast<size_t>(i)].isActive = true;
            dense[static_cast<size_t>(i)].role = (i == 6) ? InstrumentRole::PadFXRiser : InstrumentRole::Guitar;
            dense[static_cast<size_t>(i)].rmsDb = -14.0f;
            dense[static_cast<size_t>(i)].bandEnergies = { 0.05f, 0.05f, 0.20f, 0.30f, 0.25f, 0.10f, 0.05f, 0.0f };
        }
        const auto budget = computeMidDensityBudget(dense, dense[6]);
        require(budget.overBudget && budget.demoteGainDb < -0.5f && budget.raiseHpfHz > 10.0f,
                "mid-range density budget auto-demotes filler pads above 85% occupancy");
    }

    // 55. Nearfield Monitor Virtualizer & A/B/C Mix Snapshot Vault
    {
        AutoPanProcessor proc;
        proc.setNearfieldMonitorVirtualizer(true, 0.7f);
        require(proc.isNearfieldMonitorVirtualizerEnabled() && proc.isHeadphoneCrossfeedEnabled(),
                "nearfield monitor virtualizer enables calibrated headphone crossfeed");

        MixSnapshotVault vault;
        vault.saveSnapshot({ "Warm Analog", 0.4f, 0.9f, -0.5f, 0.95f, 0.0f });
        vault.saveSnapshot({ "Radio Vocal", 1.5f, -0.2f, 0.8f, 1.05f, 0.0f });
        const auto* a = vault.getSnapshot("Warm Analog");
        const auto* b = vault.getSnapshot("Radio Vocal");
        require(vault.count() == 2 && a != nullptr && b != nullptr && !MixSnapshotVault::diffSnapshots(*a, *b).empty(),
                "mix snapshot vault stores A/B/C states and generates diff summary");
    }

    // 56. Melodic Call-and-Response Choreography & Pre-Flight Stem-Pack Validator
    {
        MixTrackSnapshot soloGtr, restKeys;
        soloGtr.instanceId = 1; soloGtr.isActive = true; soloGtr.role = InstrumentRole::ElectricGuitar; soloGtr.rmsDb = -10.0f;
        restKeys.instanceId = 2; restKeys.isActive = true; restKeys.role = InstrumentRole::PianoKeys; restKeys.rmsDb = -16.0f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto gtrSol = s.solve({ soloGtr, restKeys }, 1, cfg);
        const auto keySol = s.solve({ soloGtr, restKeys }, 2, cfg);
        require(gtrSol.melodicCallResponseBias > 0.5f && keySol.melodicCallResponseBias < -0.5f,
                "melodic call-and-response choreography pushes active soloist forward and tucks responder");

        const auto preflight = validateStemPackPreflight(
            { "Kick.wav", "DeadPad.wav", "WideSynth.wav" },
            { -12.0f, -85.0f, -11.0f },
            { 0.70f, 0.0f, 0.65f },
            { -0.2f, 0.0f, -4.5f });
        require(preflight.hasSilentStem && preflight.hasSumClipRisk && preflight.hasMonoPhaseRisk,
                "stem-pack preflight validator catches silent stems, sum clip risk, and >3 dB mono loss");
    }

    // 57. Kick-vs-808 Collision Detangler & Multi-System Mix Translation Score
    {
        MixTrackSnapshot kick, sub;
        kick.instanceId = 1; kick.isActive = true; kick.role = InstrumentRole::Kick;
        kick.rmsDb = -10.0f; kick.fundamentalHz = 55.0f;
        sub.instanceId = 2; sub.isActive = true; sub.role = InstrumentRole::Sub808;
        sub.rmsDb = -11.0f; sub.fundamentalHz = 57.0f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto kickSol = s.solve({ kick, sub }, 1, cfg);
        const auto subSol = s.solve({ kick, sub }, 2, cfg);
        require(kickSol.kickPunchShiftHz >= 10.0f && subSol.kick808CarveDb < -2.0f,
                "Kick-vs-808 detangler shifts Kick punch upward and carves 808 at collision Hz");

        const auto tr = computeMixTranslationReport(-11.0f, 0.35f, 0.04f, -3.5f, 0.15f);
        require(tr.phoneScore < 70 && tr.clubScore < 75 && !tr.warnings.empty(),
                "multi-system translation score flags Phone sub-loss and Club mono-fold risks");
    }

    // 58. Smart FX-Return Ducking & Loudness-Matched Blind A/B/X Verifier
    {
        MixTrackSnapshot vox, pad;
        vox.instanceId = 1; vox.isActive = true; vox.role = InstrumentRole::VocalLead; vox.rmsDb = -11.0f;
        pad.instanceId = 2; pad.isActive = true; pad.role = InstrumentRole::PadFXRiser; pad.rmsDb = -15.0f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.reverbAmount = 0.6f;
        const auto padSol = s.solve({ vox, pad }, 2, cfg);
        require(padSol.fxReturnMonoBelowHz >= 280.0f && padSol.fxReturnTransientDuckDb < -1.5f,
                "smart FX-return sets 300 Hz mono floor and transient ducking");

        PersonalMixTasteStore store;
        const auto abx = BlindAbxSession::startSession(42u, -10.0f, -14.0f);
        const bool prefMixed = abx.submitChoice(true, store, GenreProfile::TechnoHouse);
        require(std::abs(abx.loudnessMatchTrimDb - (-4.0f)) < 0.1f && prefMixed,
                "blind A/B/X verifier matches LUFS within 0.1 dB and logs preference");
    }

    // 59. 1-Click Genre-Switch Preview & Vocal Breath/Room-Tone Continuity Filler
    {
        const auto delta = MultiTrackPanSolver::previewGenreSwitch({}, GenreProfile::TechnoHouse, GenreProfile::PopRnBVocal);
        require(delta.vocalForwardDeltaDb > 1.0f && !delta.summary.empty(),
                "genre-switch preview computes vocal/sub deltas without mutating session");

        std::array<float, 64> voxGap {};
        const int filled = AutoPanProcessor::fillVocalSilenceContinuity(voxGap.data(), static_cast<int>(voxGap.size()));
        require(filled == 64 && std::abs(voxGap[10]) > 0.0f && std::abs(voxGap[10]) < 0.005f,
                "vocal continuity filler replaces dead silence gaps with subtle room tone");
    }

    // 60. Genre-Adaptive Limiter Lookahead & AI Stem Auto-Renamer
    {
        MixTrackSnapshot m;
        m.instanceId = 1; m.isActive = true; m.role = InstrumentRole::MasterBus;
        m.rmsDb = -11.0f; m.dynamicRangePlr = 11.0f; m.transientRatio = 0.65f;
        m.bandEnergies = { 0.25f, 0.20f, 0.15f, 0.15f, 0.12f, 0.08f, 0.05f, 0.0f };
        m.bands24.fill(0.04f);
        SolverSettings edmCfg, rockCfg;
        edmCfg.genre = GenreProfile::TechnoHouse;
        rockCfg.genre = GenreProfile::RockIndieLive;
        const auto edmProf = MultiTrackPanSolver::computeAutoMasterProfile(m, edmCfg);
        const auto rockProf = MultiTrackPanSolver::computeAutoMasterProfile(m, rockCfg);
        require(edmProf.limiterLookaheadMs < rockProf.limiterLookaheadMs,
                "limiter lookahead uses faster window for Techno transients than Rock");

        const auto renamed = normalizeStemExportName(3, InstrumentRole::VocalLead, "Audio 14_bip_v2");
        const auto meta = buildBatchMetadataLine(renamed, InstrumentRole::VocalLead, 128.0, -14.0f);
        require(renamed == "03_VocalLead" && meta.find("BPM=128") != std::string::npos,
                "stem auto-renamer formats role-tagged name and metadata line");
    }

    // 61. Continuous All-Pass Sub Phase Optimizer & Note-Subdivision Reverb Sync
    {
        constexpr double sr = 44100.0;
        constexpr int n = 2048;
        std::vector<float> ref(n), tgt(n);
        for (int i = 0; i < n; ++i)
        {
            const float ph = 2.0f * 3.14159265f * 65.0f * static_cast<float>(i) / static_cast<float>(sr);
            ref[static_cast<size_t>(i)] = std::sin(ph);
            tgt[static_cast<size_t>(i)] = std::sin(ph - 1.2f);
        }
        const auto ap = findOptimalSubAllPassPhaseDeg(ref.data(), tgt.data(), n, sr, 65.0f);
        require(ap.valid && ap.afterCorrelation > ap.beforeCorrelation + 0.05f,
                "all-pass sub phase optimizer improves correlation across 0-360 deg sweep");

        const auto sync = computeMusicalReverbSync(120.0f);
        require(std::abs(sync.decayQuarterMs - 500.0f) < 0.1f && std::abs(sync.preDelay1_64Ms - 31.25f) < 0.1f,
                "musical reverb sync quantizes pre-delay and decay to BPM note subdivisions");
    }

    // 62. Section-Contrast Dynamic EQ & Sibilance-Aware Vocal Air Exciter
    {
        const auto brkEq = computeSectionContrastEq(MixSection::Breakdown);
        const auto drpEq = computeSectionContrastEq(MixSection::Drop);
        require(brkEq.subShelfDb < -0.5f && drpEq.airShelfDb > 0.3f,
                "section-contrast dynamic EQ pulls back Breakdown and blooms Drop");

        MixTrackSnapshot essVox, smoothVox;
        essVox.instanceId = 1; essVox.isActive = true; essVox.role = InstrumentRole::VocalLead; essVox.rmsDb = -12.0f;
        essVox.bands24.fill(0.03f); essVox.bands24[22] = 0.32f;
        smoothVox = essVox; smoothVox.instanceId = 2; smoothVox.bands24[22] = 0.04f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        require(s.solve({ essVox }, 1, cfg).vocalSibilanceAwareAirScale < 0.85f
                    && s.solve({ smoothVox }, 2, cfg).vocalSibilanceAwareAirScale > 1.10f,
                "sibilance-aware air exciter ducks during 6.7 kHz sibilance and lifts clean vowels");
    }

    // 63. Genre-Adaptive Bass-Mono Slope & Pre-Fader -18 dBFS Gain-Staging Calibrator
    {
        MixTrackSnapshot sub;
        sub.instanceId = 1; sub.isActive = true; sub.role = InstrumentRole::Sub808;
        sub.rmsDb = -6.0f; sub.band3Corr = { 0.40f, 0.8f, 0.9f };
        MultiTrackPanSolver s;
        SolverSettings rockCfg, clubCfg;
        rockCfg.genre = GenreProfile::RockIndieLive;
        clubCfg.genre = GenreProfile::TechnoHouse;
        const auto rockSol = s.solve({ sub }, 1, rockCfg);
        const auto clubSol = s.solve({ sub }, 1, clubCfg);
        require(rockSol.bassMonoSlopeDbOct == 12 && clubSol.bassMonoSlopeDbOct == 48
                    && std::abs(clubSol.preFaderCalibTrimDb - (-12.0f)) < 0.1f,
                "genre bass-mono slope picks 12/48 dB/oct and pre-fader calibrator trims -6 dBFS toward -18 dBFS");
    }

    // 64. Dual-Band Tracking De-Harsher & Mix Health Bottleneck Root-Cause Analyzer
    {
        MixTrackSnapshot gtr;
        gtr.instanceId = 1; gtr.isActive = true; gtr.role = InstrumentRole::ElectricGuitar;
        gtr.rmsDb = -12.0f; gtr.resonanceFreqHz = 2000.0f;
        gtr.bands24.fill(0.03f); gtr.bands24[21] = 0.24f; // 3981 Hz secondary spike
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.deHarshAmount = 0.7f;
        const auto gtrSol = s.solve({ gtr }, 1, cfg);
        require(std::abs(gtrSol.secondaryHarshFreqHz - kBand24CenterHz[21]) < 1.0f && gtrSol.secondaryHarshDipDb < -0.4f,
                "dual-band de-harsher detects secondary 3981 Hz resonance spike");

        SolverOutput mockSol;
        mockSol.kick808CollisionHz = 55.0f;
        const auto bn = analyzeMixBottleneck(mockSol);
        require(bn.projectedHealthGainPts > 10 && bn.topBottleneck.find("55") != std::string::npos,
                "bottleneck root-cause analyzer identifies Kick/808 collision and projected health gain");
    }

    // 65. Drum Bus Parallel Glue Blender & Mono-Safe Widener Mode Selector
    {
        MixTrackSnapshot kick, padLowCorr, padSafe;
        kick.instanceId = 1; kick.isActive = true; kick.role = InstrumentRole::Kick;
        kick.rmsDb = -10.0f; kick.dynamicRangePlr = 13.0f;
        padLowCorr.instanceId = 2; padLowCorr.isActive = true; padLowCorr.role = InstrumentRole::PadFXRiser;
        padLowCorr.rmsDb = -14.0f; padLowCorr.stereoCorrelation = 0.35f;
        padSafe = padLowCorr; padSafe.instanceId = 3; padSafe.stereoCorrelation = 0.85f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.bpm = 124.0;
        require(s.solve({ kick }, 1, cfg).drumBusGlueBlend > 0.08f,
                "drum bus parallel glue blender scales with crest factor and BPM");
        require(s.solve({ padLowCorr }, 2, cfg).widenerMode == 2
                    && s.solve({ padSafe }, 3, cfg).widenerMode == 1,
                "mono-safe widener selects M/S Air Lift for low-correlation pads and Micro-Pitch for mono-safe pads");
    }

    // 66. Bass-to-Vocal Mid Clarity Guard, Master Slope Tilt & Codec Ceiling
    {
        MixTrackSnapshot vox, reese;
        vox.instanceId = 1; vox.isActive = true; vox.role = InstrumentRole::VocalLead; vox.rmsDb = -11.0f;
        reese.instanceId = 2; reese.isActive = true; reese.role = InstrumentRole::BassReese; reese.rmsDb = -12.0f;
        reese.bands24.fill(0.02f);
        reese.bands24[15] = 0.08f; reese.bands24[16] = 0.08f; reese.bands24[17] = 0.06f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        require(s.solve({ vox, reese }, 2, cfg).bassVocalMidCarveDb < -0.5f,
                "bass-to-vocal clarity guard carves 700Hz-2kHz Reese harmonics when VocalLead is active");

        MixTrackSnapshot m;
        m.instanceId = 1; m.isActive = true; m.role = InstrumentRole::MasterBus;
        m.rmsDb = -11.0f; m.dynamicRangePlr = 12.0f; m.transientRatio = 0.6f;
        m.bandEnergies = { 0.30f, 0.25f, 0.15f, 0.12f, 0.10f, 0.05f, 0.02f, 0.01f };
        m.bands24.fill(0.04f);
        const auto mp = MultiTrackPanSolver::computeAutoMasterProfile(m, cfg);
        require(mp.masterSlopeTiltDb > 0.2f && mp.codecSafeCeilingDb <= mp.limiterCeilingDb,
                "master slope auto-tilt brightens dark masters and codec predictor lowers ceiling");
    }

    // 67. Zero-Crossing Bar Loop Trimmer & 1-Click Stem-Family Solo Plan
    {
        constexpr double sr = 44100.0;
        constexpr int len = 44100 * 4; // 4s = 2 bars at 120 BPM
        std::vector<float> sine(static_cast<size_t>(len), 0.0f);
        for (int i = 0; i < len; ++i)
            sine[static_cast<size_t>(i)] = std::sin(2.0f * 3.14159265f * 100.0f * static_cast<float>(i) / static_cast<float>(sr));
        const auto loop = OfflineBatchStemRenderer::findZeroCrossingBarLoop(sine.data(), len, sr, 120.0f);
        require(loop.valid && loop.alignedBars == 2 && std::abs(sine[static_cast<size_t>(loop.startSample)]) < 0.05f,
                "bar loop trimmer aligns to 2 bars at 120 BPM on zero crossings");

        MixTrackSnapshot k, b, v;
        k.instanceId = 10; k.isActive = true; k.role = InstrumentRole::Kick;
        b.instanceId = 20; b.isActive = true; b.role = InstrumentRole::Sub808;
        v.instanceId = 30; v.isActive = true; v.role = InstrumentRole::VocalLead;
        const auto mask = MultiTrackPanSolver::buildStemGroupSoloPlan({ k, b, v }, StemGroup::Drums);
        require(mask.soloInstanceIds.size() == 1 && mask.soloInstanceIds[0] == 10ULL && mask.muteInstanceIds.size() == 2,
                "stem-family solo plan isolates Drums and mutes non-Drum stems");
    }

    // 68. Session Mix-Progression & Before/After Delta Tracker
    {
        const MixSessionSnapshot before { 62, 0.55f, 0.45f };
        const MixSessionSnapshot after { 94, 0.18f, 0.88f };
        const auto rep = buildSessionProgressReport(before, after);
        require(rep.size() >= 3 && rep[0].find("+32 pts") != std::string::npos,
                "session mix-progression tracker reports health, masking, and correlation deltas");
    }

    // 69. Low-End Attack/Tail Sculptor & Drum Width Envelope
    {
        MixTrackSnapshot sub, hats;
        sub.instanceId = 1; sub.isActive = true; sub.role = InstrumentRole::Sub808;
        sub.rmsDb = -10.0f; sub.transientRatio = 0.15f; sub.dynamicRangePlr = 5.5f;
        hats.instanceId = 2; hats.isActive = true; hats.role = InstrumentRole::HiHatPerc;
        hats.rmsDb = -14.0f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto subSol = s.solve({ sub, hats }, 1, cfg);
        const auto hatSol = s.solve({ sub, hats }, 2, cfg);
        require(subSol.lowEndAttackPunchDb > 0.3f && subSol.lowEndTailTightenScale < 0.95f,
                "low-end sculptor boosts soft sub attack and tightens boomy tail");
        require(hatSol.drumTransientWidthScale < 0.95f && hatSol.drumTailWidthScale > 1.05f,
                "drum width envelope focuses transient hits and blooms cymbal tails");
    }

    // 70. Backing-Vocal Detune/Delay Calibrator & Reference 3-Band Crest Targeter
    {
        MixTrackSnapshot lead, bvox;
        lead.instanceId = 1; lead.isActive = true; lead.role = InstrumentRole::VocalLead; lead.rmsDb = -11.0f;
        bvox.instanceId = 2; bvox.isActive = true; bvox.role = InstrumentRole::BackingVocals; bvox.rmsDb = -15.0f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.vocalAutoStackEnabled = true;
        const auto bvSol = s.solve({ lead, bvox }, 2, cfg);
        require(bvSol.backingDetuneCents > 5.0f && bvSol.backingSpreadDelayMs >= 8.0f,
                "backing vocal calibrator sets lush micro-detune and L/R spread delay");

        MixTrackSnapshot m;
        m.instanceId = 1; m.isActive = true; m.role = InstrumentRole::MasterBus;
        m.rmsDb = -11.0f; m.dynamicRangePlr = 11.0f;
        m.bandEnergies = { 0.2f, 0.2f, 0.15f, 0.15f, 0.15f, 0.1f, 0.05f, 0.0f };
        m.bands24.fill(0.04f);
        cfg.hasReferenceTarget = true; cfg.refPlr = 8.0f; cfg.refBand3Plr = { 6.0f, 8.0f, 10.0f };
        const auto mp = MultiTrackPanSolver::computeAutoMasterProfile(m, cfg);
        require(mp.refMatchedBand3Ratios[0] > 1.2f && mp.refMatchedBand3Ratios[2] > 1.1f,
                "reference 3-band crest targeter populates Low/Mid/High compression ratios");
    }

    // 71. Anti-Pump Dynamic Unmasking Hysteresis & Context-Aware Loudness Target Advisor
    {
        std::array<float, kNumBands24> prev {}, tgt {};
        tgt[12] = -4.0f;
        const auto att = smoothUnmask24Hysteresis(prev, tgt, 0.50f, 0.10f);
        std::array<float, kNumBands24> zero {};
        const auto rel = smoothUnmask24Hysteresis(att, zero, 0.50f, 0.10f);
        require(att[12] < -1.5f && rel[12] < -1.5f && rel[12] > att[12],
                "unmask hysteresis engages fast on attack and recovers smoothly on release");

        const auto rockAdv = adviseLoudnessTarget(15.0f, 6, 110.0f);
        const auto clubAdv = adviseLoudnessTarget(7.5f, 0, 130.0f);
        require(rockAdv.recommendedTargetIndex == 1 && clubAdv.recommendedTargetIndex == 0,
                "loudness target advisor picks -14 LUFS for dynamic rock and -7 LUFS for dense club");
    }

    // 72. Mono-Compatibility Side-Trim Repair & Pre-Export Loudness Shortfall Predictor
    {
        MixTrackSnapshot wideSynth;
        wideSynth.instanceId = 1; wideSynth.isActive = true; wideSynth.role = InstrumentRole::PadFXRiser;
        wideSynth.rmsDb = -13.0f; wideSynth.stereoCorrelation = -0.10f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto sol = s.solve({ wideSynth }, 1, cfg);
        require(sol.monoRepairSideTrimDb < -1.0f,
                "mono-compatibility repair trims Side channel on phase-risk stereo synth");

        const auto fc = forecastPreExportLoudness(-18.0f, -1.5f, -7.0f, -1.0f);
        require(fc.valid && fc.warnHighShortfall && fc.shortfallLu > 5.0f,
                "pre-export loudness simulator warns on high peak-constrained shortfall");
    }

    // 73. Analog Console Crosstalk & Per-Instance Dispersion
    {
        float l = 1.0f, r = 0.0f;
        AutoPanProcessor::applyConsoleCrosstalk(l, r, 0.01f);
        require(l > 0.98f && r > 0.005f, "analog console crosstalk bleeds subtle L/R transformer signal");

        MixTrackSnapshot t1, t2;
        t1.instanceId = 101; t1.isActive = true; t1.role = InstrumentRole::Guitar; t1.rmsDb = -14.0f;
        t2 = t1; t2.instanceId = 202;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.mixAnalogConsoleMode = true;
        const auto s1 = s.solve({ t1, t2 }, 101, cfg);
        const auto s2 = s.solve({ t1, t2 }, 202, cfg);
        require(s1.consoleCrosstalkDb < -30.0f && s1.consoleChannelToleranceDb != s2.consoleChannelToleranceDb,
                "analog console modeler assigns crosstalk and unique per-instance dispersion");
    }

    // 74. Syllable-Rate Vocal Reverb Adapter & Missing-Fundamental Sub-Bass Translator
    {
        MixTrackSnapshot vox, sub;
        vox.instanceId = 1; vox.isActive = true; vox.role = InstrumentRole::VocalLead;
        vox.rmsDb = -11.0f; vox.transientRatio = 0.65f;
        sub.instanceId = 2; sub.isActive = true; sub.role = InstrumentRole::Sub808;
        sub.rmsDb = -12.0f; sub.fundamentalHz = 40.0f;
        sub.bands24.fill(0.02f); sub.bands24[2] = 0.35f; // Deep 40 Hz with weak 100-126 Hz overtones
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto voxSol = s.solve({ vox, sub }, 1, cfg);
        const auto subSol = s.solve({ vox, sub }, 2, cfg);
        require(voxSol.vocalVerbPreDelayBoostMs > 10.0f && voxSol.vocalVerbHighDampDb < -1.5f,
                "syllable-rate vocal reverb adapter adds pre-delay and HF damping on rapid phrases");
        require(subSol.missingFundSubHarmonicDrive > 0.15f,
                "missing-fundamental sub translator engages on <55 Hz 808s lacking upper overtones");
    }

    // 75. Drum-Bus Per-Hit Crest Clipper & Low-Confidence Role Guard
    {
        const auto clip = computeDrumCrestClipPlan(14.0f, 0.80f);
        require(clip.shouldClip && clip.reclaimedHeadroomDb > 0.8f && clip.clipCeilingLinear < 0.80f,
                "drum-bus crest clipper shaves spiky transients to reclaim master headroom");

        MixTrackSnapshot kick, hybrid;
        kick.instanceId = 1; kick.isActive = true; kick.role = InstrumentRole::Kick; kick.rmsDb = -10.0f; kick.rmsLinear = 0.316f; kick.roleConfidence = 0.95f;
        hybrid.instanceId = 2; hybrid.isActive = true; hybrid.role = InstrumentRole::DrumLoop;
        hybrid.trackName = "Hybrid_Loop"; hybrid.rmsDb = -14.0f; hybrid.rmsLinear = 0.20f; hybrid.roleConfidence = 0.40f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto sol = s.solve({ kick, hybrid }, 2, cfg);
        require(!sol.lowConfidenceRoles.empty() && sol.lowConfidenceRoles[0].altRole == InstrumentRole::Percussion,
                "low-confidence role guard surfaces alternative role candidate");
    }

    // 76. Buildup Stereo Collapse, Unity-Fader Stem Headroom & EQ Complexity Budget
    {
        require(computeBuildupWidthCollapseScale(MixSection::Buildup, 1.0f) < 0.82f
                    && computeBuildupWidthCollapseScale(MixSection::Drop, 0.5f) == 1.0f,
                "buildup stereo collapse narrows across buildup and snaps back on Drop");

        std::vector<juce::AudioBuffer<float>> stems(2);
        stems[0].setSize(2, 256); stems[1].setSize(2, 256);
        stems[0].clear(); stems[1].clear();
        for (int i = 0; i < 256; ++i)
        {
            stems[0].setSample(0, i, 0.90f); stems[0].setSample(1, i, 0.90f);
            stems[1].setSample(0, i, 0.45f); stems[1].setSample(1, i, 0.45f);
        }
        const float scale = OfflineBatchStemRenderer::equalizeStemPackHeadroom(stems, 0.501187f);
        require(scale < 0.6f && std::abs(stems[0].getMagnitude(0, 0, 256) - 0.501187f) < 0.002f,
                "unity-fader stem headroom equalizer scales stem pack uniformly to -6 dBFS");

        MixTrackSnapshot busy;
        busy.instanceId = 1; busy.isActive = true; busy.role = InstrumentRole::SupersawChords;
        busy.rmsDb = -10.0f; busy.spectralTiltDb = -6.0f;
        busy.bands24.fill(0.05f);
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.aiEqAmount = 1.0f; cfg.studioFinishAmount = 1.0f; cfg.mixAnalogConsoleMode = true;
        const auto sol = s.solve({ busy }, 1, cfg);
        require(sol.eqComplexityTotalDb > 0.0f && sol.eqBudgetScaleApplied <= 1.0f,
                "EQ complexity budget tracks cumulative EQ excursion");
    }

    // 77. Clean Sub-Sine Generator (35-60 Hz) & Live Mid-Only Vocal Ducking
    {
        MixTrackSnapshot thinKick, vox, saw;
        thinKick.instanceId = 1; thinKick.isActive = true; thinKick.role = InstrumentRole::Kick;
        thinKick.rmsDb = -10.0f; thinKick.fundamentalHz = 50.0f;
        thinKick.bands24.fill(0.02f); thinKick.bands24[1] = 0.01f; thinKick.bands24[2] = 0.02f;
        vox.instanceId = 2; vox.isActive = true; vox.role = InstrumentRole::VocalLead;
        vox.rmsDb = -10.0f; vox.rmsLinear = 0.316f; vox.bandEnergies = { 0.05f, 0.1f, 0.2f, 0.3f, 0.25f, 0.1f, 0.0f, 0.0f };
        saw.instanceId = 3; saw.isActive = true; saw.role = InstrumentRole::SupersawChords;
        saw.rmsDb = -12.0f; saw.rmsLinear = 0.25f; saw.stereoCorrelation = 0.40f;
        saw.bandEnergies = { 0.05f, 0.1f, 0.2f, 0.3f, 0.25f, 0.1f, 0.0f, 0.0f };

        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.midSideUnmaskEnabled = true;
        const auto kickSol = s.solve({ thinKick, vox, saw }, 1, cfg);
        const auto sawSol = s.solve({ thinKick, vox, saw }, 3, cfg);
        require(std::abs(kickSol.cleanSubSineFreqHz - 50.0f) < 0.5f && kickSol.cleanSubSineMix > 0.05f,
                "clean sub-sine generator reinforces thin <60 Hz kicks");
        require(sawSol.midOnlyUnmaskActive && sawSol.liveMidOnlyVocalDuckDb < -1.0f,
                "live Mid-only vocal ducking carves Mid channel without collapsing Sides");
    }

    // 78. Transient-Aware De-Esser & Reverb Character Auto-Selector
    {
        float fastEnv = 0.01f, slowEnv = 0.01f;
        const float steadyGain = AutoPanProcessor::computeTransientDeEssGain(0.01f, fastEnv, slowEnv, 0.8f);
        float burstGain = 1.0f;
        for (int i = 0; i < 6; ++i)
            burstGain = AutoPanProcessor::computeTransientDeEssGain(0.45f, fastEnv, slowEnv, 0.8f);
        require(steadyGain > 0.95f && burstGain < 0.85f,
                "transient-aware de-esser preserves steady air while ducking sibilant bursts");

        MixTrackSnapshot vox, pad, kick;
        vox.instanceId = 1; vox.isActive = true; vox.role = InstrumentRole::VocalLead; vox.rmsDb = -11.0f;
        pad.instanceId = 2; pad.isActive = true; pad.role = InstrumentRole::PadFXRiser; pad.rmsDb = -14.0f;
        kick.instanceId = 3; kick.isActive = true; kick.role = InstrumentRole::Kick; kick.rmsDb = -10.0f;
        MultiTrackPanSolver s;
        SolverSettings popCfg, hipCfg;
        popCfg.genre = GenreProfile::PopRnBVocal;
        hipCfg.genre = GenreProfile::HipHop808Drill;
        require(s.solve({ vox, pad, kick }, 1, popCfg).resolvedReverbCharacter == 0
                    && s.solve({ vox, pad, kick }, 2, popCfg).resolvedReverbCharacter == 1
                    && s.solve({ vox, pad, kick }, 3, popCfg).resolvedReverbCharacter == 2
                    && s.solve({ vox, pad, kick }, 1, hipCfg).resolvedReverbCharacter == 3,
                "reverb character selector picks Plate/Hall/Room/TightSlap by role & genre");
    }

    // 79. Dynamic Master <110 Hz Low-Mono Tightener & Continuous Mix-Intent Morphing
    {
        MixTrackSnapshot m;
        m.instanceId = 1; m.isActive = true; m.role = InstrumentRole::MasterBus;
        m.rmsDb = -11.0f; m.dynamicRangePlr = 10.0f; m.band3Corr = { 0.25f, 0.8f, 0.9f };
        m.bandEnergies = { 0.25f, 0.2f, 0.15f, 0.15f, 0.12f, 0.08f, 0.05f, 0.0f };
        m.bands24.fill(0.04f);
        SolverSettings cfg;
        const auto mp = MultiTrackPanSolver::computeAutoMasterProfile(m, cfg);
        require(mp.masterDynamicLowMonoCutDb < -2.0f,
                "dynamic master <110 Hz tightener attenuates low-band Side spread");

        const auto morph = MultiTrackPanSolver::interpolateMixIntents(2, 5, 0.5f); // Warmer <-> RadioReady
        require(morph.punchDelta > 0.05f && morph.warmthDelta > 0.1f && morph.widthDelta > 0.04f,
                "mix-intent morphing smoothly interpolates between Warmer and RadioReady");
    }

    // 80. Bit-Depth Dither Advisor & Unified Pre-Release Mastering Gate
    {
        const auto dither16 = adviseExportDither(16, 11.0f, -48.0f);
        require(dither16.useNoiseShaping && dither16.warnQuietTailTruncation,
                "dither advisor flags 16-bit tail truncation risk on quiet stems");

        const auto badGate = evaluatePreReleaseGate(-10.0f, -0.2f, -4.0f, 68, true);
        const auto okGate = evaluatePreReleaseGate(-14.0f, -1.0f, -0.5f, 92, false);
        require(!badGate.readyForRelease && badGate.blockers.size() >= 4 && okGate.readyForRelease,
                "pre-release mastering gate blocks unsafe masters and passes clean releases");
    }

    // 81. Kick-to-Snare Impact Balance Guard & Vocal-Air vs Hi-Hat Yielding
    {
        MixTrackSnapshot kick, snare, vox, hats;
        kick.instanceId = 1; kick.isActive = true; kick.role = InstrumentRole::Kick; kick.rmsDb = -8.0f;
        snare.instanceId = 2; snare.isActive = true; snare.role = InstrumentRole::SnareClap; snare.rmsDb = -14.5f;
        const auto balKick = computeKickSnareImpactBalance(std::vector<MixTrackSnapshot>{ kick, snare }, kick);
        const auto balSnare = computeKickSnareImpactBalance(std::vector<MixTrackSnapshot>{ kick, snare }, snare);
        require(balKick.imbalanced && balKick.trimDb < -0.5f && balSnare.trimDb > 0.5f,
                "Kick-to-Snare impact balance guard trims overpowering kick and lifts buried snare");

        vox.instanceId = 3; vox.isActive = true; vox.role = InstrumentRole::VocalLead; vox.rmsDb = -10.0f;
        vox.bands24.fill(0.03f); vox.bands24[23] = 0.12f;
        hats.instanceId = 4; hats.isActive = true; hats.role = InstrumentRole::HiHatPerc; hats.rmsDb = -12.0f;
        hats.bands24.fill(0.02f); hats.bands24[23] = 0.22f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        require(s.solve({ vox, hats }, 4, cfg).hiHatVocalAirYieldDb < -0.8f,
                "hi-hat yields >9 kHz air when VocalLead air is active");
    }

    // 82. Abbey-Road Wet Reverb Bandpass & Band-Selective Comb-Filter Width Guard
    {
        MixTrackSnapshot p1, p2;
        p1.instanceId = 1; p1.isActive = true; p1.role = InstrumentRole::PadFXRiser;
        p1.rmsDb = -12.0f; p1.stereoCorrelation = 0.10f; p1.band3Corr = { 0.8f, 0.08f, 0.9f };
        p1.bands24.fill(0.02f); p1.bands24[15] = 0.25f;
        p2 = p1; p2.instanceId = 2; p2.role = InstrumentRole::Guitar;
        std::vector<MixTrackSnapshot> dense(8, p2);
        for (int i = 0; i < 8; ++i) dense[static_cast<size_t>(i)].instanceId = static_cast<uint64_t>(i + 1);

        MultiTrackPanSolver s;
        SolverSettings cfg;
        const auto sparseSol = s.solve({ p1, p2 }, 1, cfg);
        const auto denseSol = s.solve(dense, 1, cfg);
        require(denseSol.wetReverbHpfHz > sparseSol.wetReverbHpfHz && denseSol.wetReverbLpfHz < sparseSol.wetReverbLpfHz,
                "Abbey-Road reverb bandpass tightens wet bandwidth as mix density grows");
        require(std::abs(sparseSol.combGuardBandHz - kBand24CenterHz[15]) < 1.0f && sparseSol.combGuardWidthScale < 0.85f,
                "comb-filter width guard detects offending band and narrows width");
    }

    // 83. Perceived-Loudness Locked Comp Makeup & Reference Section Energy Arc Matcher
    {
        MixTrackSnapshot lead;
        lead.instanceId = 1; lead.isActive = true; lead.role = InstrumentRole::VocalLead;
        lead.rmsDb = -9.0f; lead.dynamicRangePlr = 12.0f;
        MultiTrackPanSolver s;
        SolverSettings cfg;
        cfg.aiCompAmount = 0.8f;
        cfg.hasReferenceTarget = true;
        cfg.refSectionLiftDb = 3.9f;
        const auto sol = s.solve({ lead }, 1, cfg);
        require(sol.loudnessLockedCompMakeupDb > 0.2f && std::abs(sol.sectionEnergyArcMatchScale - 1.3f) < 0.05f,
                "perceived-loudness comp makeup and reference section energy arc scale compute cleanly");
    }

    // 84. L/R Harmonic Saturation Symmetry & Undoable AI Mix History Stack
    {
        float dL = 0.4f, dR = 0.4f;
        AutoPanProcessor::balanceStereoSaturationSymmetry(dL, dR, 0.8f, 0.2f);
        require(dL < 0.4f && dR > 0.4f,
                "stereo saturation symmetry balances L/R drive on panned signals");

        MixHistoryStack hist;
        hist.pushState("Initial", { "Initial", 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
        hist.pushState("After Fix", { "After Fix", 1.2f, 0.5f, 0.3f, 1.05f, 0.0f });
        MixSnapshotEntry prev;
        const bool undone = hist.undo(prev);
        require(undone && hist.count() == 1 && prev.name == "Initial",
                "undoable AI mix history stack restores prior state");
    }

    // 85. Regression: Bypassed AutoPanProcessor leaves clipped dry signal unmutated
    {
        AutoPanProcessor proc;
        proc.prepare(44100.0, 512);
        proc.setV14ZeroKnowledgeStudio(0.0f, false, 0.0f, true);
        proc.setLoudnessMatchedBypass(true);
        juce::AudioBuffer<float> warmup(2, 2048);
        for (int i = 0; i < 2048; ++i)
        {
            warmup.setSample(0, i, 0.05f);
            warmup.setSample(1, i, 0.05f);
        }
        proc.process(warmup);
        juce::AudioBuffer<float> buf(2, 512);
        buf.clear();
        for (int i = 10; i < 16; ++i)
        {
            buf.setSample(0, i, 0.999f);
            buf.setSample(1, i, 0.999f);
        }
        proc.process(buf);
        const float mag = buf.getMagnitude(0, 0, 512);
        if (!(mag > 0.1f && mag <= 1.001f))
            std::cerr << "  [debug] check 85 mag=" << mag << "\n";
        require(mag > 0.1f && mag <= 1.001f,
                "bypassed AutoPanProcessor does not mutate dry signal with de-clipper");
    }

    // 86. Regression: Bypassed AutoPanProcessor does not apply mono-check or crossfeed to dry signal
    {
        AutoPanProcessor proc;
        proc.prepare(44100.0, 512);
        proc.setHeadphoneCrossfeed(true, 0.85f);
        proc.setMonoCheck(true);
        proc.setLoudnessMatchedBypass(true);
        juce::AudioBuffer<float> warmup(2, 2048);
        warmup.clear();
        for (int i = 0; i < 2048; ++i)
            warmup.setSample(0, i, 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f));
        proc.process(warmup);
        juce::AudioBuffer<float> buf(2, 512);
        buf.clear();
        for (int i = 0; i < 512; ++i)
            buf.setSample(0, i, 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f));
        proc.process(buf);
        const float magL = buf.getMagnitude(0, 0, 512);
        const float magR = buf.getMagnitude(1, 0, 512);
        require(magL > 0.05f && magR < 1.0e-5f,
                "bypassed AutoPanProcessor does not leak L into silent R via mono-check or crossfeed");
    }

    // 87. Regression: BypassDelay safely ignores unprepared or out-of-range delay calls
    {
        BypassDelay bd;
        std::array<float, 8> l { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f };
        std::array<float, 8> r { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f };
        bd.process(l.data(), r.data(), 8, 4, true); // unprepared: must not divide by zero
        bd.prepare(4);
        bd.process(l.data(), r.data(), 8, 999, true); // oversized delay: must clamp safely
        bd.process(l.data(), r.data(), 8, -5, true);  // negative delay: must clamp safely
        require(std::isfinite(l[7]) && std::isfinite(r[7]),
                "BypassDelay handles unprepared and out-of-range delays without crashing");
    }

    // 88. Regression: renderStandaloneTransport handles empty source or negative/NaN position safely
    {
        std::array<float, 4> src { 0.2f, 0.4f, 0.6f, 0.8f };
        std::array<float, 4> outL { 1.0f, 1.0f, 1.0f, 1.0f };
        std::array<float, 4> outR { 1.0f, 1.0f, 1.0f, 1.0f };
        double pos = -5.0;
        const bool emptyOk = renderStandaloneTransport(src.data(), src.data(), 0, outL.data(), outR.data(), 4, 1.0, true, pos);
        pos = -2.0;
        const bool negOk = renderStandaloneTransport(src.data(), src.data(), 4, outL.data(), outR.data(), 4, 1.0, true, pos);
        require(!emptyOk && negOk && std::isfinite(outL[0]) && std::isfinite(outR[3]),
                "renderStandaloneTransport handles empty source and negative position safely");
    }

    // 89. Regression: AutoPanProcessor setters sanitize NaN/Inf inputs
    {
        AutoPanProcessor proc;
        proc.prepare(44100.0, 256);
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        const float infVal = std::numeric_limits<float>::infinity();
        proc.setTargetPan(nanVal, nanVal, true);
        proc.setBassMono(true, nanVal);
        proc.setWidthAndDepth(infVal, nanVal, true);
        proc.setAutoGainDb(nanVal, true);
        proc.setMix(nanVal);
        proc.setMasterMakeupDb(infVal);
        proc.setMotion(nanVal, static_cast<double>(infVal), nanVal, static_cast<double>(nanVal), true, static_cast<double>(infVal));
        proc.setResonanceTamer(nanVal, infVal);
        proc.setTransientAndSaturation(nanVal, infVal, 0);
        juce::AudioBuffer<float> buf(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float s = 0.2f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            buf.setSample(0, i, s);
            buf.setSample(1, i, s);
        }
        proc.process(buf);
        bool allFinite = true;
        for (int i = 0; i < 256; ++i)
            if (!std::isfinite(buf.getSample(0, i)) || !std::isfinite(buf.getSample(1, i)))
                allFinite = false;
        require(allFinite, "AutoPanProcessor output remains finite when setters receive NaN/Inf");
    }

    // 90. Regression: Master AutoMaster & phase-delay setters sanitize NaN/Inf inputs
    {
        AutoPanProcessor proc;
        proc.prepare(44100.0, 256);
        proc.setMasterBusMode(true);
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        const float infVal = std::numeric_limits<float>::infinity();
        proc.setAutoMasterProfile(true, nanVal, infVal, nanVal, infVal, nanVal, infVal,
                                  nanVal, infVal, nanVal, infVal, nanVal, infVal, nanVal,
                                  infVal, true, nanVal, infVal, nanVal, infVal, nanVal, infVal,
                                  nanVal, infVal, nanVal, infVal, nanVal, infVal, nanVal);
        proc.setAutoMasterExtendedEq(nanVal, infVal, nanVal, infVal);
        proc.setAutoMasterDynamic(0, nanVal);
        proc.setPhaseAlignment(false, nanVal);
        proc.setDuckingDelayAndTighten(nanVal, infVal);
        std::array<float, kNumBands24> bands24 {};
        bands24.fill(nanVal);
        proc.setSpectralSidechainTargets24(bands24, infVal);
        juce::AudioBuffer<float> buf(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float s = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            buf.setSample(0, i, s);
            buf.setSample(1, i, s);
        }
        proc.process(buf);
        bool allFinite = true;
        for (int i = 0; i < 256; ++i)
            if (!std::isfinite(buf.getSample(0, i)) || !std::isfinite(buf.getSample(1, i)))
                allFinite = false;
        require(allFinite, "AutoPanProcessor master mode remains finite when AutoMaster setters receive NaN/Inf");
    }

    // 91. Regression: Surgical 24-band and 4-band unmask EQ setters sanitize NaN/Inf inputs
    {
        AutoPanProcessor proc;
        proc.prepare(44100.0, 256);
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        const float infVal = std::numeric_limits<float>::infinity();
        std::array<float, kNumBands24> dips24 {};
        dips24.fill(nanVal);
        std::array<float, kNumBands24> mask24 {};
        mask24.fill(infVal);
        proc.setSurgicalUnmaskFull24(dips24, mask24, true);
        proc.setSurgicalUnmask24({ nanVal, infVal, nanVal }, { infVal, nanVal, infVal });
        proc.setUnmaskEq({ nanVal, infVal, nanVal, infVal });
        juce::AudioBuffer<float> buf(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float s = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            buf.setSample(0, i, s);
            buf.setSample(1, i, s);
        }
        proc.process(buf);
        bool allFinite = true;
        for (int i = 0; i < 256; ++i)
            if (!std::isfinite(buf.getSample(0, i)) || !std::isfinite(buf.getSample(1, i)))
                allFinite = false;
        require(allFinite, "AutoPanProcessor remains finite when surgical unmask EQ setters receive NaN/Inf");
    }

    // 92. Regression: v12-v14 setters sanitize NaN/Inf inputs
    {
        AutoPanProcessor proc;
        proc.prepare(44100.0, 256);
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        const float infVal = std::numeric_limits<float>::infinity();
        proc.setV12AiEqAndComp({ nanVal, infVal, nanVal, infVal, nanVal, infVal },
                               nanVal, infVal, nanVal, infVal, nanVal, infVal);
        proc.setV13StudioShaper(StudioConsoleFlavor::AutoAI, nanVal, infVal, nanVal, infVal, nanVal);
        proc.setV14ZeroKnowledgeStudio(nanVal, true, infVal, false);
        proc.setV14NoteClashFix(nanVal, infVal);
        proc.setHumAndRoomCleanup(nanVal, infVal, nanVal, infVal);
        proc.setTransientTonalSplit(nanVal, infVal);
        juce::AudioBuffer<float> buf(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float s = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            buf.setSample(0, i, s);
            buf.setSample(1, i, s);
        }
        proc.process(buf);
        bool allFinite = true;
        for (int i = 0; i < 256; ++i)
            if (!std::isfinite(buf.getSample(0, i)) || !std::isfinite(buf.getSample(1, i)))
                allFinite = false;
        require(allFinite, "AutoPanProcessor remains finite when v12-v14 setters receive NaN/Inf");
    }

    // 93. Regression: v5-v16 setters sanitize NaN/Inf inputs
    {
        AutoPanProcessor proc;
        proc.prepare(44100.0, 256);
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        const float infVal = std::numeric_limits<float>::infinity();
        proc.setV5Engines(false, nanVal, infVal, -1);
        proc.setV6Engines(nanVal, infVal, nanVal, infVal, 0);
        proc.setV7Engines(nanVal);
        proc.setV8Engines(nanVal, infVal);
        proc.setV9Engines(nanVal, true, GenreProfile::TechnoHouse, infVal, true, { nanVal, infVal, nanVal, infVal });
        proc.setSidechainReleaseMs(nanVal);
        proc.setSidechainCrestScale(infVal);
        proc.setV15StudioSuite(nanVal, infVal);
        proc.setV16UltimateStudio(nanVal, infVal);
        juce::AudioBuffer<float> buf(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float s = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            buf.setSample(0, i, s);
            buf.setSample(1, i, s);
        }
        proc.process(buf);
        bool allFinite = true;
        for (int i = 0; i < 256; ++i)
            if (!std::isfinite(buf.getSample(0, i)) || !std::isfinite(buf.getSample(1, i)))
                allFinite = false;
        require(allFinite, "AutoPanProcessor remains finite when v5-v16 setters receive NaN/Inf");
    }

    // 94. Regression: Sidechain, de-bleed, and crossfeed setters sanitize NaN/Inf inputs
    {
        AutoPanProcessor proc;
        proc.prepare(44100.0, 256);
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        const float infVal = std::numeric_limits<float>::infinity();
        proc.setSubSidechainCrossoverHz(nanVal);
        proc.setCrossTrackDeBleed(infVal);
        proc.setHeadphoneCrossfeed(true, nanVal);
        proc.setNearfieldMonitorVirtualizer(true, infVal);
        proc.setSidechainTarget(nanVal, infVal, nanVal, infVal);
        proc.setSnarePocketEnv(nanVal, infVal);
        juce::AudioBuffer<float> buf(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float s = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            buf.setSample(0, i, s);
            buf.setSample(1, i, s);
        }
        proc.process(buf);
        bool allFinite = true;
        for (int i = 0; i < 256; ++i)
            if (!std::isfinite(buf.getSample(0, i)) || !std::isfinite(buf.getSample(1, i)))
                allFinite = false;
        require(allFinite, "AutoPanProcessor remains finite when sidechain/monitoring setters receive NaN/Inf");
    }

    // 95. Regression: BroadbandPhaseAlignment sanitizes NaN/Inf sample rates, parameters, and samples
    {
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        const float infVal = std::numeric_limits<float>::infinity();
        std::array<float, 256> ref {};
        std::array<float, 256> tgt {};
        for (size_t i = 0; i < ref.size(); ++i)
        {
            ref[i] = 0.3f * std::sin(0.05f * static_cast<float>(i));
            tgt[i] = (i == 10) ? nanVal : ((i == 20) ? infVal : ref[i]);
        }
        const auto badSr = computeBroadbandPhaseAndDelayAlignment(ref.data(), tgt.data(), 256, static_cast<double>(infVal), nanVal);
        const auto okSr = computeBroadbandPhaseAndDelayAlignment(ref.data(), tgt.data(), 256, 44100.0, nanVal);
        const auto ap = findOptimalSubAllPassPhaseDeg(ref.data(), tgt.data(), 256, 44100.0, nanVal);
        require(!badSr.valid && okSr.valid && std::isfinite(okSr.delayMs) && std::isfinite(okSr.afterCorrelation)
                    && ap.valid && std::isfinite(ap.allPassFreqHz) && std::isfinite(ap.afterCorrelation),
                "BroadbandPhaseAlignment handles NaN/Inf inputs safely");
    }

    // 96. Regression: GrooveTimingSolver & MusicalKeyConsensus sanitize NaN/Inf inputs
    {
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        const float infVal = std::numeric_limits<float>::infinity();
        std::vector<float> mono(44100, 0.0f);
        for (size_t i = 0; i < mono.size(); ++i)
            mono[i] = (i % 22050 < 200) ? 0.5f : 0.0f;
        mono[100] = nanVal;
        mono[200] = infVal;
        const auto tempo = estimateAudioTempoFromOnsets(mono.data(), static_cast<int>(mono.size()), 44100.0);
        require(std::isfinite(tempo.estimatedBpm) && std::isfinite(tempo.confidence),
                "estimateAudioTempoFromOnsets remains finite with NaN/Inf samples");

        std::array<MixTrackSnapshot, 3> keyTracks {};
        keyTracks[0].isActive = true;
        keyTracks[0].role = InstrumentRole::Sub808;
        keyTracks[0].midiNote = 36;
        keyTracks[0].rmsDb = nanVal;
        keyTracks[0].roleConfidence = nanVal;
        keyTracks[1].isActive = true;
        keyTracks[1].role = InstrumentRole::PianoKeys;
        keyTracks[1].midiNote = 60;
        keyTracks[1].rmsDb = -12.0f;
        keyTracks[1].roleConfidence = nanVal;
        keyTracks[2].isActive = true;
        keyTracks[2].role = InstrumentRole::Sub808;
        keyTracks[2].midiNote = 36;
        keyTracks[2].rmsDb = -10.0f;
        keyTracks[2].roleConfidence = nanVal;
        const auto key = estimateSongKeyConsensus(keyTracks);
        require(std::isfinite(key.confidence) && key.valid && key.rootPitchClass == 0,
                "estimateSongKeyConsensus ignores NaN rmsDb and sanitizes NaN roleConfidence");
    }

    // 97. Regression: ArrangementDensitySolver & DrumTransientGuard ignore NaN/Inf telemetry
    {
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        const float infVal = std::numeric_limits<float>::infinity();
        std::array<MixTrackSnapshot, 2> tracks {};
        tracks[0].instanceId = 1;
        tracks[0].isActive = true;
        tracks[0].role = InstrumentRole::Kick;
        tracks[0].rmsDb = nanVal;
        tracks[1].instanceId = 2;
        tracks[1].isActive = true;
        tracks[1].role = InstrumentRole::PadFXRiser;
        tracks[1].rmsDb = -14.0f;
        tracks[1].bandEnergies = { 0.1f, 0.1f, nanVal, infVal, 0.2f, 0.1f, 0.1f, 0.1f };

        const auto density = computeArrangementDensityPlan(tracks);
        const auto budget = computeMidDensityBudget(tracks, tracks[1]);
        const auto transient = computeDrumTransientProtection(tracks, tracks[0]);
        const auto ksBal = computeKickSnareImpactBalance(tracks, tracks[0]);
        require(std::isfinite(density.density01) && std::isfinite(budget.occupancyPct)
                    && std::isfinite(budget.demoteGainDb) && !transient.buried && !ksBal.imbalanced,
                "ArrangementDensitySolver & DrumTransientGuard handle NaN/Inf telemetry safely");
    }

    // 98. Conversational multi-turn natural-language mix refinement
    {
        NaturalLanguageMixSession session;
        const auto t1 = session.applyTurn("make the vocal cut through the drop");
        const auto t2 = session.applyTurn("less aggressive");
        const auto t3 = session.applyTurn("undo");
        require(t1.matchedAny && t1.targetSection == MixSection::Drop && t1.vocalForwardDeltaDb > 0.0f
                    && t2.matchedAny && t2.vocalForwardDeltaDb < t1.vocalForwardDeltaDb
                    && t3.matchedAny && session.getTurnCount() == 1,
                "NaturalLanguageMixSession supports multi-turn scaling and undo");
    }

    // 99. Masking template rule generation across linked tracks
    {
        std::array<MixTrackSnapshot, 3> tracks {};
        tracks[0].instanceId = 10; tracks[0].trackName = "Kick"; tracks[0].role = InstrumentRole::Kick;
        tracks[1].instanceId = 20; tracks[1].trackName = "808 Sub"; tracks[1].role = InstrumentRole::Sub808;
        tracks[2].instanceId = 30; tracks[2].trackName = "Lead Vox"; tracks[2].role = InstrumentRole::VocalLead;
        std::array<MixTrackSnapshot, 4> bandTracks { tracks[0], tracks[1], tracks[2], MixTrackSnapshot{} };
        bandTracks[3].instanceId = 40; bandTracks[3].trackName = "Supersaw"; bandTracks[3].role = InstrumentRole::SupersawChords;

        const auto rules = generateMaskingTemplateRules(MaskingTemplatePreset::EDMClub, bandTracks);
        require(rules.size() == 2 && isValidTrackMaskingRule(rules[0]) && isValidTrackMaskingRule(rules[1]),
                "generateMaskingTemplateRules creates valid Kick->Sub and Vocal->Synth masking rules");
    }

    // 100. Multi-reference profile morphing
    {
        ReferenceProfile a, b;
        a.valid = true; a.fileName = "RefA"; a.estimatedLufs = -8.0f; a.avgStereoWidth = 0.4f;
        a.bandEnergies.fill(0.2f); a.bands24.fill(0.2f);
        b.valid = true; b.fileName = "RefB"; b.estimatedLufs = -14.0f; b.avgStereoWidth = 0.8f;
        b.bandEnergies.fill(0.6f); b.bands24.fill(0.6f);
        const auto morphed = ReferenceProfile::blendProfiles(a, b, 0.5f);
        require(morphed.valid && std::abs(morphed.estimatedLufs - (-11.0f)) < 0.01f
                    && std::abs(morphed.avgStereoWidth - 0.6f) < 0.01f
                    && std::abs(morphed.bands24[0] - 0.4f) < 0.01f,
                "ReferenceAnalyzer::blendProfiles morphs LUFS, width, and 24-band targets accurately");
    }

    // 101. Problem-spot to section-aware refinement
    {
        struct SpotEntry { MixSection section; std::string issue; };
        std::vector<SpotEntry> spots {
            { MixSection::Drop, "Harsh 3.5kHz on Supersaw" },
            { MixSection::Drop, "Low mud buildup 250Hz" },
            { MixSection::Drop, "Stereo Phase cancellation" },
            { MixSection::Breakdown, "Harsh vocal" }
        };
        const auto dropRef = refineSectionTargetsFromProblemSpots(MixSection::Drop, spots);
        require(dropRef.extraMudDipDb < -0.5f && dropRef.extraDeHarshDb < -0.5f && dropRef.widthCapScale < 1.0f,
                "refineSectionTargetsFromProblemSpots converts Drop issues into section refinements");
    }

    // 102. 4-slot A/B/C/D MixSnapshotBank
    {
        MixSnapshotBank bank;
        std::vector<SharedTrackDirective> dirA(1), dirB(2);
        require(bank.saveSlot(0, "Club", dirA) && bank.saveSlot(1, "Stream", dirB)
                    && bank.hasSlot(0) && bank.hasSlot(1) && !bank.hasSlot(2),
                "MixSnapshotBank stores slots A and B independently");
        const auto* recalled = bank.recallSlot(0);
        require(recalled != nullptr && recalled->directives.size() == 1 && bank.getActiveSlot() == 0,
                "MixSnapshotBank recalls slot A accurately");
    }

    // 103. Heatmap 24-band hit-test and SongKey/Tempo formatting
    {
        const juce::Rectangle<float> rect(10.0f, 10.0f, 240.0f, 80.0f);
        const int lowBand = aiautopan::ui::band24IndexForX(rect, 16.0f);
        const int hiBand = aiautopan::ui::band24IndexForX(rect, 244.0f);
        const int outside = aiautopan::ui::band24IndexForX(rect, 2.0f);
        SongKeyConsensus key;
        key.valid = true;
        key.rootPitchClass = 9; // A
        const auto summary = formatSongKeyAndTempoSummary(key, 128.2f);
        require(lowBand == 0 && hiBand == kNumBands24 - 1 && outside == -1
                    && summary == "Key: A | BPM: 128",
                "band24IndexForX and formatSongKeyAndTempoSummary return exact values");
    }

    // 104. Neural batch stem separation fallback on missing model
    {
        juce::AudioBuffer<float> stereo(2, 512);
        stereo.clear();
        const auto stems = trySeparateNeuralStemsForBatch(stereo, 44100.0, "nonexistent_model.onnx");
        require(!stems.valid, "trySeparateNeuralStemsForBatch falls back safely when ONNX model is missing");
    }

    // 105. Surgical 24-band exclusion protects pinned bands from AI unmasking
    {
        AutoPanProcessor proc;
        proc.prepare(44100.0, 256);
        proc.toggleSurgicalExcludedBand24(14);
        std::array<float, kNumBands24> dips {};
        dips.fill(-4.0f);
        for (int i = 0; i < 40; ++i)
            proc.setSurgicalUnmaskFull24(dips);
        const auto& applied = proc.getFullBand24FilterDb();
        require(std::abs(applied[14]) < 0.01f && applied[15] < -0.5f,
                "toggleSurgicalExcludedBand24 prevents carving band 14 while carving adjacent band 15");
    }

    // 106. Band-limited pairwise sidechain attenuates target frequency and sanitizes NaN/Inf
    {
        auto runTone = [](float freqHz, float cutDb) -> float {
            AutoPanProcessor proc;
            proc.prepare(44100.0, 256);
            for (int b = 0; b < 120; ++b)
                proc.setBandLimitedPairwiseSidechain(1000.0f, 1.8f, cutDb);
            juce::AudioBuffer<float> buf(2, 256);
            for (int i = 0; i < 256; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * freqHz * static_cast<float>(i) / 44100.0f);
                buf.setSample(0, i, s);
                buf.setSample(1, i, s);
            }
            proc.process(buf);
            return buf.getRMSLevel(0, 64, 192);
        };
        const float rms1kFlat = runTone(1000.0f, 0.0f);
        const float rms1kDuck = runTone(1000.0f, -5.0f);
        const float rms200Flat = runTone(200.0f, 0.0f);
        const float rms200Duck = runTone(200.0f, -5.0f);
        require(rms1kDuck < rms1kFlat * 0.72f && std::abs(rms200Duck - rms200Flat) < 0.02f,
                "setBandLimitedPairwiseSidechain ducks 1 kHz selectively while leaving 200 Hz intact");
    }

    // 107. Per-section LUFS offset scales AutoMaster drive and sanitizes NaN/Inf
    {
        auto runMaster = [](float secLufsOffset) -> float {
            AutoPanProcessor proc;
            proc.prepare(44100.0, 512);
            proc.setMasterBusMode(true);
            proc.setAutoMasterProfile(true, 0.0f, 0.0f, 0.0f, 55.0f, 0.0f, 260.0f, 0.0f, 3200.0f, 0.0f,
                                      1.0f, 120.0f, 24.0f, 0.0f, 0.0f, false,
                                      0.5f, 1.5f, 0.5f, 1.5f, 0.5f, 1.5f, 0.0f, 0.0f, 0.0f,
                                      0.0f, -1.0f, 40.0f, 0.84f);
            proc.setAutoMasterDynamic(0, 0.0f, secLufsOffset);
            juce::AudioBuffer<float> buf(2, 512);
            for (int b = 0; b < 24; ++b)
            {
                for (int i = 0; i < 512; ++i)
                {
                    const float s = 0.15f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
                    buf.setSample(0, i, s);
                    buf.setSample(1, i, s);
                }
                proc.process(buf);
            }
            return buf.getRMSLevel(0, 128, 384);
        };
        const float rmsNominal = runMaster(0.0f);
        const float rmsVerse = runMaster(-3.0f);
        const float rmsNan = runMaster(std::numeric_limits<float>::quiet_NaN());
        require(std::isfinite(rmsNan) && rmsVerse < rmsNominal * 0.78f,
                "setAutoMasterDynamic applies section LUFS offset and sanitizes NaN");
    }

    // 108. 4-rule band-limited pairwise sidechain bank ducks two independent bands simultaneously
    {
        auto runBankTone = [](float freqHz, float cutA, float cutB) -> float {
            AutoPanProcessor proc;
            proc.prepare(44100.0, 1024);
            for (int b = 0; b < 120; ++b)
                proc.setBandLimitedPairwiseSidechainBank(
                    { 250.0f, 2800.0f, 1000.0f, 1000.0f },
                    { 2.0f, 2.0f, 1.2f, 1.2f },
                    { cutA, cutB, 0.0f, 0.0f });
            juce::AudioBuffer<float> buf(2, 1024);
            for (int i = 0; i < 1024; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * freqHz * static_cast<float>(i) / 44100.0f);
                buf.setSample(0, i, s);
                buf.setSample(1, i, s);
            }
            proc.process(buf);
            return buf.getRMSLevel(0, 256, 768);
        };
        const float rms250Flat = runBankTone(250.0f, 0.0f, 0.0f);
        const float rms250Duck = runBankTone(250.0f, -5.0f, -5.0f);
        const float rms2800Flat = runBankTone(2800.0f, 0.0f, 0.0f);
        const float rms2800Duck = runBankTone(2800.0f, -5.0f, -5.0f);
        const float rms700Flat = runBankTone(700.0f, 0.0f, 0.0f);
        const float rms700Duck = runBankTone(700.0f, -5.0f, -5.0f);
        const bool ok108 = rms250Duck < rms250Flat * 0.76f
                        && rms2800Duck < rms2800Flat * 0.76f
                        && std::abs(rms700Duck - rms700Flat) < 0.02f;
        require(ok108,
                "setBandLimitedPairwiseSidechainBank ducks 250 Hz and 2.8 kHz simultaneously without touching 700 Hz");
    }

    // 109. MixSnapshotBank slot inspection, NaturalLanguageMixSession turn, and Key/BPM summary formatting
    {
        MixSnapshotBank bank;
        SharedTrackDirective d;
        d.targetInstanceId = 42ULL;
        d.assignedGainDb = -1.5f;
        bank.saveSlot(0, "VerseRef", { d });
        const auto* slot0 = bank.getSlot(0);
        require(bank.hasSlot(0) && slot0 != nullptr && slot0->label == "VerseRef"
                    && slot0->directives.size() == 1 && slot0->directives[0].targetInstanceId == 42ULL
                    && bank.getSlot(99) == nullptr,
                "MixSnapshotBank::getSlot returns saved directives and nullptr out-of-range");

        NaturalLanguageMixSession nlSession;
        const auto parsed = nlSession.applyTurn("make the vocal cut through and wider synths");
        require(parsed.matchedAny && parsed.vocalForwardDeltaDb > 0.0f && parsed.widthDelta > 0.0f,
                "NaturalLanguageMixSession parses multi-clause vocal and width mix prompts");

        SongKeyConsensus kc;
        kc.valid = true;
        kc.rootPitchClass = 9; // A
        kc.confidence = 0.88f;
        const auto summary = formatSongKeyAndTempoSummary(kc, 128.0f);
        require(summary == "Key: A | BPM: 128",
                "formatSongKeyAndTempoSummary formats key root and rounded BPM");
    }

    // 110. BatchRenderOptions::exportJsonReport & MixSnapshotBank rename/overwrite
    {
        BatchRenderOptions opt;
        opt.exportJsonReport = true;
        MixSnapshotBank bank;
        SharedTrackDirective d;
        d.targetInstanceId = 7ULL;
        d.assignedGainDb = -2.0f;
        bank.saveSlot(1, "Init", { d });
        bank.saveSlot(1, "ClubMaster", { d });
        const auto* slot1 = bank.getSlot(1);
        require(opt.exportJsonReport && slot1 != nullptr && slot1->label == "ClubMaster" && bank.getActiveSlot() == 1,
                "BatchRenderOptions::exportJsonReport and MixSnapshotBank slot rename/overwrite work");
    }

    // 111. GrooveTimingPlan bounds & surgical vocal-presence 24-band exclusion
    {
        const auto slow = computeGrooveTimingPlan(85.0f, 0.25f);
        const auto fast = computeGrooveTimingPlan(172.0f, 0.85f);
        require(slow.sidechainReleaseMs > fast.sidechainReleaseMs
                    && fast.sidechainReleaseMs >= 45.0f && slow.sidechainReleaseMs <= 180.0f
                    && fast.reverbPreDelayMs >= 8.0f && slow.reverbPreDelayMs <= 45.0f,
                "computeGrooveTimingPlan scales sidechain release and reverb pre-delay with BPM and transient ratio");

        std::array<bool, kNumBands24> voxProtect {};
        int protectedCount = 0;
        for (size_t b = 0; b < kNumBands24; ++b)
        {
            if (kBand24CenterHz[b] >= 2400.0f && kBand24CenterHz[b] <= 4100.0f)
            {
                voxProtect[b] = true;
                ++protectedCount;
            }
        }
        require(protectedCount >= 2, "vocal presence range 2.4-4.1 kHz covers at least two 1/3-octave bands");
    }

    // 112. ArrangementDensityPlan sparse vs dense choreography
    {
        MixTrackSnapshot kick, lead, pad1, pad2, pad3, pad4;
        kick.isActive = true; kick.role = InstrumentRole::Kick; kick.rmsDb = -10.0f;
        lead.isActive = true; lead.role = InstrumentRole::VocalLead; lead.rmsDb = -12.0f;
        pad1.isActive = true; pad1.role = InstrumentRole::PadFXRiser; pad1.rmsDb = -16.0f;
        pad2 = pad1; pad3 = pad1; pad4 = pad1;
        const auto sparse = computeArrangementDensityPlan(std::vector<MixTrackSnapshot>{ kick, lead });
        const auto dense = computeArrangementDensityPlan(std::vector<MixTrackSnapshot>{ kick, lead, pad1, pad2, pad3, pad4 });
        require(sparse.activeMidTrackCount == 1 && sparse.secondaryWidthScale > 1.0f
                    && dense.activeMidTrackCount == 5 && dense.secondaryWidthScale < 1.0f
                    && dense.secondaryHpfLiftHz > 15.0f,
                "computeArrangementDensityPlan narrows width and lifts HPF on dense mixes vs sparse mixes");
    }
}
} // namespace

int main()
{
    testRoleCorrectionStore();
    testClassifier();
    testClosedLoopPlanning();
    testExplainer();
    testSectionAutomation();
    testGroupAwareMasking();
    testTrackMaskingRules();
    testPsychoacousticKeyGrooveAndTaste();
    testAiMixingUpgrades();

    if (failures != 0)
    {
        std::cerr << failures << " mix-intelligence check(s) failed.\n";
        return 1;
    }
    std::cout << "Mix intelligence tests passed.\n";
    return 0;
}
