#include "AI/AudioFeatures.h"
#include "AI/ClosedLoopMixCorrection.h"
#include "AI/InstrumentClassifier.h"
#include "AI/MixDecisionExplainer.h"
#include "AI/MultiTrackPanSolver.h"
#include "AI/RoleLearning.h"
#include "AI/SectionAutomation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace aiautopan;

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
} // namespace

int main()
{
    testRoleCorrectionStore();
    testClassifier();
    testClosedLoopPlanning();
    testExplainer();
    testSectionAutomation();
    testGroupAwareMasking();

    if (failures != 0)
    {
        std::cerr << failures << " mix-intelligence check(s) failed.\n";
        return 1;
    }
    std::cout << "Mix intelligence tests passed.\n";
    return 0;
}
