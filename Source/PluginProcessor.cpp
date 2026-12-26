#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "AI/AnalysisCoverage.h"
#include "DSP/StandaloneTransport.h"
#include "DSP/CheckedRecordingWriter.h"
#include "AI/DirectiveTargetLimits.h"
#include "AI/BatchReportJson.h"
#include <filesystem>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iterator>
#include <limits>

namespace
{
std::atomic<uint64_t> gInstanceCounter { 1 };
std::mutex gInstanceRegistryMutex;
std::vector<AIAutoPanAudioProcessor*> gLiveInstances;

juce::ValueTree makeProposalUndoGuardState(juce::ValueTree state)
{
    // These are continuously recomputed solver outputs, not the user's persistent controls.
    for (const auto* key : { "lockedTargetPan", "savedTargetWidth", "savedTargetDepth",
                              "savedAutoGainDb", "savedAutoHpfHz", "savedAiCompThresh",
                              "savedAiCompRatio", "savedAiCompAttack", "savedAiCompRelease",
                              "savedAiCompMakeup", "savedAiCompMix" })
        state.removeProperty(key, nullptr);
    for (int i = 0; i < 4; ++i)
        state.removeProperty("savedUnmaskEq4_" + juce::String(i), nullptr);
    for (int i = 0; i < 6; ++i)
        state.removeProperty("savedAiEq6_" + juce::String(i), nullptr);
    return state;
}

class BlockBudgetMeter
{
public:
    BlockBudgetMeter(std::atomic<float>& destination, int samples, double sampleRate) noexcept
        : result(destination), blockSamples(samples), rate(sampleRate), start(std::chrono::steady_clock::now()) {}
    ~BlockBudgetMeter()
    {
        if (blockSamples > 0 && rate > 0.0)
        {
            const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            result.store(static_cast<float>(100.0 * elapsed * rate / blockSamples), std::memory_order_relaxed);
        }
    }
private:
    std::atomic<float>& result;
    int blockSamples;
    double rate;
    std::chrono::steady_clock::time_point start;
};
static_assert(std::atomic<float>::is_always_lock_free, "Audio budget metering requires lock-free float atomics");

juce::String describeProposalEvidence(int activeFrames, float roleScore)
{
    switch (aiautopan::assessProposalEvidence(activeFrames, roleScore))
    {
        case aiautopan::ProposalEvidence::Limited:
            return "Limited evidence: under 3 s of active audio or role score below 50%.";
        case aiautopan::ProposalEvidence::Moderate:
            return "Moderate evidence: at least 3 s of active audio; role score is 50%-79%.";
        case aiautopan::ProposalEvidence::Stronger:
            return "Stronger evidence: at least 3 s of active audio; role score is at least 80%.";
        case aiautopan::ProposalEvidence::Unavailable:
            return "Evidence unavailable: active-duration or role data is missing or invalid.";
    }
    return {};
}

juce::String describeSectionCoverage(const aiautopan::SolverSettings::SectionSongStats& stats)
{
    static constexpr std::array<const char*, 3> names { "Drop", "Breakdown", "Buildup" };
    juce::String text = "Active audio: " + juce::String(stats.activeFrames / 25.0f, 1) + " s"
        + (stats.activeFrames < 75 ? " (limited)" : "") + "\n";
    for (size_t section = 0; section < names.size(); ++section)
    {
        const auto coverage = aiautopan::classifySectionCoverage(stats.activeFrames, stats.sectionFrames[section]);
        const char* status = coverage == aiautopan::SectionCoverage::NotObserved ? "not observed"
                           : coverage == aiautopan::SectionCoverage::Limited ? "limited" : "sufficient";
        text << names[section] << ": " << juce::String(stats.sectionFrames[section] / 25.0f, 1)
             << " s (" << status << ")" << (section + 1 == names.size() ? "" : "; ");
    }
    text << "\nSection labels are detected estimates; a silent or absent section may be intentional.\n";
    size_t quietest = names.size(), loudest = names.size();
    for (size_t section = 0; section < names.size(); ++section)
    {
        if (aiautopan::classifySectionCoverage(stats.activeFrames, stats.sectionFrames[section])
                != aiautopan::SectionCoverage::Sufficient
            || !std::isfinite(stats.rmsRatio[section]) || stats.rmsRatio[section] <= 0.0f)
            continue;
        if (quietest == names.size() || stats.rmsRatio[section] < stats.rmsRatio[quietest])
            quietest = section;
        if (loudest == names.size() || stats.rmsRatio[section] > stats.rmsRatio[loudest])
            loudest = section;
    }
    if (quietest != names.size() && loudest != quietest
        && stats.rmsRatio[loudest] >= 2.0f * stats.rmsRatio[quietest])
        text << "Arrangement cue: active audio in detected " << names[quietest]
             << " averaged at least 6 dB quieter than " << names[loudest]
             << ". Listen to both and extend analysis over the quieter passage if needed. "
                "This is a level comparison, not proof of an arrangement change; silence is excluded.\n";
    if (stats.activeFrames < 75)
        text << "Evidence is limited: play more active audio, then extend the previous analysis before deciding.\n";
    else if (std::any_of(std::begin(stats.sectionFrames), std::end(stats.sectionFrames),
                         [&stats](int frames) {
                             return aiautopan::classifySectionCoverage(stats.activeFrames, frames)
                                 == aiautopan::SectionCoverage::Limited;
                         }))
    {
        text << "Consider extending analysis with passages detected as: ";
        bool first = true;
        for (size_t section = 0; section < names.size(); ++section)
            if (aiautopan::classifySectionCoverage(stats.activeFrames, stats.sectionFrames[section])
                == aiautopan::SectionCoverage::Limited)
            {
                if (!first)
                    text << ", ";
                text << names[section];
                first = false;
            }
        text << ". Quiet or absent passages may be intentional; listen before deciding.\n";
    }
    return text;
}

juce::String describeTrackProposal(const aiautopan::SharedTrackDirective& directive,
                                   const aiautopan::MixTrackSnapshot* track)
{
    juce::StringArray reasons;
    if (track == nullptr || track->roleConfidence < 0.50f)
        reasons.add("Check the uncertain role before applying");
    if (track != nullptr && track->maxTruePeakDbTp > -70.0f)
        reasons.add("Gain budget uses held input peak; verify the render");
    if (std::abs(directive.assignedGainDb) >= 0.5f)
        reasons.add("Gain considers priority, level and overlap");
    if (std::abs(directive.assignedPan) >= 0.08f)
        reasons.add("Pan considers role and spectral overlap");
    if (std::any_of(std::begin(directive.assignedEq6Db), std::end(directive.assignedEq6Db),
                    [](float value) { return std::abs(value) >= 0.5f; }))
        reasons.add("EQ considers spectral balance and masking");
    if (directive.assignedHpfHz >= 50.0f)
        reasons.add("High-pass reduces low-frequency content");
    if (directive.assignedCompMix > 0.05f && directive.assignedCompRatio > 1.1f)
        reasons.add("Compression considers role and dynamics");
    if (track != nullptr && track->dynamicRangePlr > 0.5f && track->dynamicRangePlr < 6.0f)
        reasons.add("Low peak-to-loudness ratio moderates compression");
    if (reasons.isEmpty())
        reasons.add("No substantial gain, pan, EQ or dynamics move proposed");
    return reasons.joinIntoString("; ");
}

size_t getAutoMasterPreferenceIndex(int genre, int mixIntent, int character) noexcept
{
    const auto genreIndex = static_cast<size_t>(std::clamp(
        genre, 0, static_cast<int>(aiautopan::GenreProfile::Count) - 1));
    const auto intentIndex = static_cast<size_t>(std::clamp(mixIntent, 0, 5));
    const auto characterIndex = static_cast<size_t>(std::clamp(character, 0, 2));
    return (genreIndex * 6u + intentIndex) * 3u + characterIndex;
}

uint8_t getProposalChangeMask(const aiautopan::SharedTrackDirective& directive) noexcept
{
    using aiautopan::ProposalChangeCategory;
    uint8_t mask = 0;
    const auto set = [&mask](ProposalChangeCategory category) {
        mask |= static_cast<uint8_t>(1u << static_cast<unsigned>(category));
    };

    bool hasToneMove = directive.assignedHpfHz >= 45.0f
        || std::abs(directive.deHarshAmount - 45.0f) >= 6.0f
        || std::abs(directive.deEssAmount - 45.0f) >= 6.0f
        || std::abs(directive.airLift - 35.0f) >= 6.0f
        || std::abs(directive.mudVacuum - 45.0f) >= 6.0f
        || std::abs(directive.aiEqAmount - 65.0f) >= 8.0f
        || std::abs(directive.studioFinish - 70.0f) >= 8.0f;
    bool hasDynamicsMove = std::abs(directive.assignedCompRatio - 2.6f) >= 0.5f
        || std::abs(directive.assignedCompMix - 0.55f) >= 0.10f
        || std::abs(directive.assignedCompThreshDb + 16.0f) >= 0.5f
        || std::abs(directive.assignedCompMakeupDb) >= 0.5f
        || std::abs(directive.assignedCompAttackMs - 12.0f) >= 2.0f
        || std::abs(directive.assignedCompReleaseMs - 80.0f) >= 8.0f
        || directive.transientAmount >= 42.0f || directive.saturationAmount >= 31.0f
        || directive.parallelPunch >= 36.0f || std::abs(directive.ottAmount - 25.0f) >= 6.0f;
    bool hasSpaceMove = std::abs(directive.delayAmount - 20.0f) >= 6.0f
        || std::abs(directive.reverbAmount - 20.0f) >= 6.0f
        || std::abs(directive.doublerAmount - 25.0f) >= 6.0f
        || std::abs(directive.tightenAmount - 30.0f) >= 6.0f;

    if (std::abs(directive.assignedGainDb) >= 0.5f)
        set(ProposalChangeCategory::Gain);

    bool hasStereoMove = std::abs(directive.assignedPan) >= 0.08f
        || std::abs(directive.widthAmount - 50.0f) >= 5.0f
        || std::abs(directive.depthAmount - 40.0f) >= 5.0f
        || std::abs(directive.assignedPhaseDelayMs) >= 0.20f
        || directive.assignedPhaseInvert != 0;
    for (int section = 0; section < 3; ++section)
    {
        const auto i = static_cast<size_t>(section);
        hasToneMove = hasToneMove || std::abs(directive.sectionEq6TrimDb[i][0]) >= 0.5f
            || std::abs(directive.sectionEq6TrimDb[i][1]) >= 0.5f
            || std::abs(directive.sectionEq6TrimDb[i][2]) >= 0.5f
            || std::abs(directive.sectionEq6TrimDb[i][3]) >= 0.5f
            || std::abs(directive.sectionEq6TrimDb[i][4]) >= 0.5f
            || std::abs(directive.sectionEq6TrimDb[i][5]) >= 0.5f;
        hasStereoMove = hasStereoMove || std::abs(directive.sectionWidthTrim[i]) >= 0.05f
            || std::abs(directive.sectionDepthTrim[i]) >= 0.05f;
        hasDynamicsMove = hasDynamicsMove || std::abs(directive.sectionCompThreshTrimDb[i]) >= 0.5f;
        hasSpaceMove = hasSpaceMove || std::abs(directive.sectionTailScale[i] - 1.0f) >= 0.05f;
        if (std::abs(directive.sectionGainTrimDb[i]) >= 0.5f)
            set(ProposalChangeCategory::Gain);
    }

    for (float db : directive.assignedEq6Db)
        hasToneMove = hasToneMove || std::abs(db) >= 0.5f;
    for (float db : directive.assignedUnmask24Db)
        hasToneMove = hasToneMove || std::abs(db) >= 0.5f;
    if (std::abs(directive.unmaskAmount - 55.0f) >= 8.0f)
        hasToneMove = true;

    if (hasStereoMove)
        set(ProposalChangeCategory::Stereo);
    if (hasToneMove)
        set(ProposalChangeCategory::Tone);
    if (hasDynamicsMove)
        set(ProposalChangeCategory::Dynamics);
    if (hasSpaceMove)
        set(ProposalChangeCategory::Space);
    return mask;
}

size_t getProposalFeedbackCellIndex(int mixIntent,
                                    aiautopan::ProposalRoleGroup roleGroup,
                                    aiautopan::ProposalChangeCategory category) noexcept
{
    constexpr size_t roleCount = static_cast<size_t>(aiautopan::ProposalRoleGroup::Count);
    constexpr size_t categoryCount = static_cast<size_t>(aiautopan::ProposalChangeCategory::Count);
    const auto intent = static_cast<size_t>(std::clamp(mixIntent, 0, 5));
    return (intent * roleCount + static_cast<size_t>(roleGroup)) * categoryCount
         + static_cast<size_t>(category);
}

float estimateWeightedGainShiftDb(
    const std::vector<aiautopan::SharedTrackDirective>& directives,
    const std::vector<aiautopan::MixTrackSnapshot>& tracks,
    const std::unordered_set<uint64_t>* excludedTrackIds = nullptr) noexcept
{
    double beforePower = 0.0;
    double afterPower = 0.0;
    for (const auto& directive : directives)
    {
        if (excludedTrackIds != nullptr && excludedTrackIds->contains(directive.targetInstanceId))
            continue;
        const auto track = std::find_if(
            tracks.begin(), tracks.end(),
            [&directive](const aiautopan::MixTrackSnapshot& candidate) {
                return candidate.instanceId == directive.targetInstanceId
                    && candidate.isActive && candidate.rmsDb > -52.0f;
            });
        if (track == tracks.end())
            continue;

        const double inputPower = static_cast<double>(track->rmsLinear) * track->rmsLinear;
        const double gain = std::pow(10.0, static_cast<double>(directive.assignedGainDb) / 20.0);
        beforePower += inputPower;
        afterPower += inputPower * gain * gain;
    }

    return beforePower > 1e-12 && afterPower > 1e-12
        ? std::clamp(static_cast<float>(10.0 * std::log10(afterPower / beforePower)), -9.0f, 9.0f)
        : 0.0f;
}

void applyProposalCategoryScale(aiautopan::SharedTrackDirective& directive,
                                aiautopan::ProposalChangeCategory category,
                                float scale) noexcept
{
    using aiautopan::ProposalChangeCategory;
    switch (category)
    {
        case ProposalChangeCategory::Gain:
            directive.assignedGainDb *= scale;
            for (float& trim : directive.sectionGainTrimDb)
                trim *= scale;
            break;
        case ProposalChangeCategory::Stereo:
            directive.assignedPan = std::clamp(directive.assignedPan * scale, -1.0f, 1.0f);
            directive.widthAmount = std::clamp(50.0f + (directive.widthAmount - 50.0f) * scale, 0.0f, 100.0f);
            directive.depthAmount = std::clamp(40.0f + (directive.depthAmount - 40.0f) * scale, 0.0f, 100.0f);
            directive.assignedPhaseDelayMs *= scale;
            for (int section = 0; section < 3; ++section)
            {
                const auto i = static_cast<size_t>(section);
                directive.sectionWidthTrim[i] *= scale;
                directive.sectionDepthTrim[i] *= scale;
            }
            break;
        case ProposalChangeCategory::Tone:
            for (float& db : directive.assignedEq6Db)
                db *= scale;
            for (float& db : directive.assignedUnmask24Db)
                db *= scale;
            for (float& db : directive.assignedMasking24Db)
                db *= scale;
            for (auto& section : directive.sectionEq6TrimDb)
                for (float& db : section)
                    db *= scale;
            if (directive.assignedHpfHz >= 45.0f)
                directive.assignedHpfHz = std::clamp(20.0f + (directive.assignedHpfHz - 20.0f) * scale, 20.0f, 300.0f);
            directive.unmaskAmount = std::clamp(55.0f + (directive.unmaskAmount - 55.0f) * scale, 0.0f, 100.0f);
            directive.deHarshAmount = std::clamp(45.0f + (directive.deHarshAmount - 45.0f) * scale, 0.0f, 100.0f);
            directive.deEssAmount = std::clamp(45.0f + (directive.deEssAmount - 45.0f) * scale, 0.0f, 100.0f);
            directive.airLift = std::clamp(35.0f + (directive.airLift - 35.0f) * scale, 0.0f, 100.0f);
            directive.mudVacuum = std::clamp(45.0f + (directive.mudVacuum - 45.0f) * scale, 0.0f, 100.0f);
            directive.aiEqAmount = std::clamp(65.0f + (directive.aiEqAmount - 65.0f) * scale, 0.0f, 100.0f);
            directive.studioFinish = std::clamp(70.0f + (directive.studioFinish - 70.0f) * scale, 0.0f, 100.0f);
            break;
        case ProposalChangeCategory::Dynamics:
            directive.transientAmount = std::clamp(35.0f + (directive.transientAmount - 35.0f) * scale, 0.0f, 100.0f);
            directive.saturationAmount = std::clamp(25.0f + (directive.saturationAmount - 25.0f) * scale, 0.0f, 100.0f);
            directive.parallelPunch = std::clamp(30.0f + (directive.parallelPunch - 30.0f) * scale, 0.0f, 100.0f);
            directive.ottAmount = std::clamp(25.0f + (directive.ottAmount - 25.0f) * scale, 0.0f, 100.0f);
            directive.aiCompAmount = std::clamp(55.0f + (directive.aiCompAmount - 55.0f) * scale, 0.0f, 100.0f);
            directive.assignedCompThreshDb = std::clamp(-16.0f + (directive.assignedCompThreshDb + 16.0f) * scale, -36.0f, 0.0f);
            directive.assignedCompRatio = std::clamp(2.6f + (directive.assignedCompRatio - 2.6f) * scale, 1.0f, 10.0f);
            directive.assignedCompAttackMs = std::clamp(12.0f + (directive.assignedCompAttackMs - 12.0f) * scale, 0.1f, 100.0f);
            directive.assignedCompReleaseMs = std::clamp(80.0f + (directive.assignedCompReleaseMs - 80.0f) * scale, 5.0f, 500.0f);
            directive.assignedCompMakeupDb *= scale;
            directive.assignedCompMix = std::clamp(0.55f + (directive.assignedCompMix - 0.55f) * scale, 0.0f, 1.0f);
            for (float& trim : directive.sectionCompThreshTrimDb)
                trim *= scale;
            break;
        case ProposalChangeCategory::Space:
            directive.delayAmount = std::clamp(20.0f + (directive.delayAmount - 20.0f) * scale, 0.0f, 100.0f);
            directive.reverbAmount = std::clamp(20.0f + (directive.reverbAmount - 20.0f) * scale, 0.0f, 100.0f);
            directive.doublerAmount = std::clamp(25.0f + (directive.doublerAmount - 25.0f) * scale, 0.0f, 100.0f);
            directive.tightenAmount = std::clamp(30.0f + (directive.tightenAmount - 30.0f) * scale, 0.0f, 100.0f);
            for (float& tailScale : directive.sectionTailScale)
                tailScale = std::clamp(1.0f + (tailScale - 1.0f) * scale, 0.0f, 2.0f);
            break;
        case ProposalChangeCategory::Count:
            break;
    }
}

void migrateLegacyMixStyleInTree(juce::ValueTree& tree)
{
    bool hasMixStyle = false;
    bool hasLegacyProClean = false;
    bool legacyProCleanOn = true;
    for (int i = 0; i < tree.getNumChildren(); ++i)
    {
        auto c = tree.getChild(i);
        if (!c.hasType("PARAM"))
            continue;
        const auto id = c.getProperty("id").toString();
        if (id == "mixStyle")
            hasMixStyle = true;
        else if (id == "proCleanMix")
        {
            hasLegacyProClean = true;
            legacyProCleanOn = static_cast<float>(c.getProperty("value", 1.0f)) > 0.5f;
        }
    }
    if (!hasMixStyle && hasLegacyProClean && !legacyProCleanOn)
    {
        juce::ValueTree styleNode("PARAM");
        styleNode.setProperty("id", "mixStyle", nullptr);
        styleNode.setProperty("value", 1.0f, nullptr);
        tree.addChild(styleNode, -1, nullptr);
    }
}
}

AIAutoPanAudioProcessor::AIAutoPanAudioProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withInput("Sidechain", juce::AudioChannelSet::stereo(), false)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, "PARAMETERS", createParameterLayout()),
      instanceId(generateInstanceId())
{
    for (auto& eq : atomicUnmaskEq4Db)
        eq.store(0.0f, std::memory_order_relaxed);
    for (auto& ueq : atomicUserEq6OffsetDb)
        ueq.store(0.0f, std::memory_order_relaxed);
    for (size_t i = 0; i < 3; ++i)
    {
        atomicSurgicalFreqHz[i].store(1000.0f, std::memory_order_relaxed);
        atomicSurgicalDipDb[i].store(0.0f, std::memory_order_relaxed);
    }
    for (auto& sg : atomicStemGainsDb)
        sg.store(0.0f, std::memory_order_relaxed);

    const auto idx = static_cast<int>(instanceId % 100);
    trackName = "Synth " + juce::String(idx);
    latestUIState.selfId = instanceId;
    latestUIState.trackName = trackName;

    const auto demoStatus = aiautopan::DemoTrialManager::checkAndUpdate();
    demoModeActive = demoStatus.demoModeActive;
    demoUnlockedByLicense = demoStatus.unlockedByLicense;
    atomicDemoExpired.store(demoStatus.expired, std::memory_order_relaxed);
    atomicDemoDaysRemaining.store(demoStatus.daysRemaining, std::memory_order_relaxed);
    latestUIState.demoModeActive = demoStatus.demoModeActive;
    latestUIState.demoExpired = demoStatus.expired;
    latestUIState.unlockedByLicense = demoStatus.unlockedByLicense;
    latestUIState.demoDaysRemaining = demoStatus.daysRemaining;
    lufsHistoryRing.fill(-70.0f);
    grHistoryRing.fill(0.0f);
    latestUIState.lufsHistory = lufsHistoryRing;
    latestUIState.grHistory = grHistoryRing;

    for (auto& kw : atomicLocalKickWave)
        kw.store(0.0f, std::memory_order_relaxed);

    loadLearnedRoleCorrections();
    {
        const std::lock_guard<std::mutex> tasteLock(personalMixTasteMutex);
        personalMixTaste.loadFromFile();
    }
    classifier.setLearnedCorrections(&roleCorrections);

    initGlobalSyncBindings();
    syncGlobalParams(); // Establish baseline sequence numbers at t=0 so instant remote updates work immediately
    int gCnt = 0;
    const char* const* gIds = getGlobalSyncParamIds(gCnt);
    for (int i = 0; i < gCnt; ++i)
        apvts.addParameterListener(gIds[i], this);
    {
        std::lock_guard<std::mutex> regLk(gInstanceRegistryMutex);
        gLiveInstances.push_back(this);
    }
    startTimerHz(kAnalysisTimerRateHz);
}

AIAutoPanAudioProcessor::~AIAutoPanAudioProcessor()
{
    {
        std::lock_guard<std::mutex> regLk(gInstanceRegistryMutex);
        gLiveInstances.erase(std::remove(gLiveInstances.begin(), gLiveInstances.end(), this), gLiveInstances.end());
    }
    cancelPendingUpdate();
    int gCnt = 0;
    const char* const* gIds = getGlobalSyncParamIds(gCnt);
    for (int i = 0; i < gCnt; ++i)
        apvts.removeParameterListener(gIds[i], this);
    stopTimer();
    stopStandaloneRecordWav();
    if (batchWorker != nullptr)
    {
        batchCancelFlag.store(true, std::memory_order_relaxed);
        batchWorker->waitForThreadToExit(-1);
        batchWorker.reset();
    }
    wavRecorderThread.signalThreadShouldExit();
    wavRecorderThread.notify();
    wavRecorderThread.waitForThreadToExit(-1);
    mixBus.unregisterInstance(instanceId);
}

juce::File AIAutoPanAudioProcessor::getLearnedRoleCorrectionFile()
{
    return juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
        .getChildFile("SmartassVST")
        .getChildFile("LearnedRoleCorrections.txt");
}

void AIAutoPanAudioProcessor::loadLearnedRoleCorrections()
{
   #if ! defined(AIAUTOPAN_TEST_ACCESS)
    constexpr juce::int64 kMaxFileBytes = 256 * 1024;
    const auto file = getLearnedRoleCorrectionFile();
    if (!file.existsAsFile() || file.getSize() <= 0 || file.getSize() > kMaxFileBytes)
        return;
    const auto text = file.loadFileAsString().toStdString();
    std::lock_guard<std::mutex> lock(roleCorrectionMutex);
    roleCorrections = aiautopan::RoleCorrectionStore::parse(text);
    const auto onnxFile = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
        .getChildFile("SmartassVST").getChildFile("Models").getChildFile("role_classifier.onnx");
    if (onnxFile.existsAsFile())
        onnxRoleClassifier.loadModel(onnxFile.getFullPathName().toStdString());
    const auto regFile = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
        .getChildFile("SmartassVST").getChildFile("Models").getChildFile("mix_regressor.onnx");
    if (regFile.existsAsFile())
        onnxMixRegressor.loadModel(regFile.getFullPathName().toStdString());
   #endif
}

void AIAutoPanAudioProcessor::saveLearnedRoleCorrections() const
{
   #if ! defined(AIAUTOPAN_TEST_ACCESS)
    const auto file = getLearnedRoleCorrectionFile();
    if (roleCorrections.empty())
    {
        file.deleteFile();
        return;
    }
    file.getParentDirectory().createDirectory();
    file.replaceWithText(juce::String::fromUTF8(roleCorrections.serialize().c_str()));
   #endif
}

void AIAutoPanAudioProcessor::recordUserRoleCorrection(int roleOverrideIndex)
{
    if (roleOverrideIndex < 1)
        return;

    std::lock_guard<std::mutex> lock(roleCorrectionMutex);
    if (!hasLastRoleFeatures)
        return;

   #if ! defined(AIAUTOPAN_TEST_ACCESS)
    // Another instance may have taught the plugin something since this one started.
    {
        constexpr juce::int64 kMaxFileBytes = 256 * 1024;
        const auto file = getLearnedRoleCorrectionFile();
        if (file.existsAsFile() && file.getSize() > 0 && file.getSize() <= kMaxFileBytes)
            roleCorrections = aiautopan::RoleCorrectionStore::parse(file.loadFileAsString().toStdString());
    }
   #endif

    if (roleCorrections.add(lastRoleFeatures, roleOverrideIndex - 1))
        saveLearnedRoleCorrections();
}

void AIAutoPanAudioProcessor::resetLearnedRoleCorrections()
{
    std::lock_guard<std::mutex> lock(roleCorrectionMutex);
    roleCorrections.clear();
    saveLearnedRoleCorrections();
}

size_t AIAutoPanAudioProcessor::getLearnedRoleCorrectionCount() const
{
    std::lock_guard<std::mutex> lock(roleCorrectionMutex);
    return roleCorrections.size();
}

void AIAutoPanAudioProcessor::resetPersonalMixTaste()
{
    const std::lock_guard<std::mutex> lock(personalMixTasteMutex);
    personalMixTaste.clear();
    personalMixTaste.saveToFile();
}

bool AIAutoPanAudioProcessor::hasPersonalMixTaste() const
{
    const std::lock_guard<std::mutex> lock(personalMixTasteMutex);
    for (int g = 0; g < aiautopan::PersonalMixTasteStore::kGenreCount; ++g)
        if (personalMixTaste.getNudge(static_cast<aiautopan::GenreProfile>(g)).observationCount > 0)
            return true;
    return false;
}

std::shared_ptr<const aiautopan::RoleCorrectionStore> AIAutoPanAudioProcessor::snapshotLearnedRoleCorrections() const
{
    std::lock_guard<std::mutex> lock(roleCorrectionMutex);
    return std::make_shared<const aiautopan::RoleCorrectionStore>(roleCorrections);
}
uint64_t AIAutoPanAudioProcessor::generateInstanceId() noexcept
{
    const auto now = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    const auto seq = gInstanceCounter.fetch_add(1, std::memory_order_relaxed);
    return (now << 12) ^ (seq * 0x9E3779B97F4A7C15ULL);
}

float AIAutoPanAudioProcessor::beatsForMotionSyncIndex(int idx) noexcept
{
    switch (idx)
    {
        case 1: return 1.0f;  // 1/4 Note
        case 2: return 2.0f;  // 1/2 Note
        case 3: return 4.0f;  // 1 Bar
        case 4: return 8.0f;  // 2 Bars
        case 5: return 16.0f; // 4 Bars
        default: return 0.0f; // Off
    }
}

juce::AudioProcessorValueTreeState::ParameterLayout AIAutoPanAudioProcessor::createParameterLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("genre", 1),
        "Genre Profile",
        juce::StringArray {
            "Techno / House",
            "Melodic EDM / Trance",
            "DnB / Dubstep / Trap",
            "Synthwave / Ambient",
            "Pop / R&B / Vocal",
            "Hip-Hop / 808 / Drill",
            "Rock / Indie / Live",
            "Cinematic / Orchestral"
        },
        0));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("mode", 1),
        "AI Mode",
        juce::StringArray { "AI Auto", "AI Lock", "Manual" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("roleOverride", 1),
        "Instrument Role",
        juce::StringArray {
            "Auto (AI)",
            "Sub / 808",
            "Kick",
            "Bass / Reese",
            "Vocal / Lead",
            "Snare / Clap",
            "Pluck / Arp",
            "Supersaw / Chords",
            "Hi-Hat / Perc",
            "Pad / FX / Riser",
            "Piano / Keys",
            "Guitar (Elec/Acou)",
            "Strings / Brass",
            "Drum Loop (Full)",
            "Drum Bus",
            "Bass Bus",
            "Synth Bus",
            "Vocal Bus",
            "FX Bus",
            "Master Bus (Conductor)",
            "Acoustic Guitar",
            "Bass Guitar / Live",
            "Backing Vocals",
            "Lead Synth / Solo",
            "Percussion / Toms",
            "Brass / Horns",
            "Choir / Vocal Pad",
            "Organ / Rhodes EP",
            "Electric Guitar",
            "Solo Strings",
            "Toms / 808 Tom",
            "Acid / 303 Bass",
            "Cymbals / Crash",
            "Flute / Woodwinds",
            "Harp / Plucked",
            "Foley / Ambience",
            "Modular Sequence",
            "Background Noise / Texture"
        },
        0));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("spread", 1),
        "Stereo Spread",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        85.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("centerAnchor", 1),
        "Club Center Lock",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        82.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("smoothingMs", 1),
        "AI Smoothing",
        juce::NormalisableRange<float>(40.0f, 2000.0f, 1.0f, 0.45f),
        280.0f,
        juce::AudioParameterFloatAttributes().withLabel("ms")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("motionDepth", 1),
        "AI Motion Depth",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("motionSync", 1),
        "Motion Sync",
        juce::StringArray { "Off", "1/4", "1/2", "1 Bar", "2 Bars", "4 Bars" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("unmaskAmount", 1),
        "AI Unmask EQ",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        55.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("sidechainAmount", 1),
        "AI Sidechain",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        40.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("widthAmount", 1),
        "AI M/S Width",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        50.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("phaseGuard", 1),
        "Club Phase Guard",
        true));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("depthAmount", 1),
        "AI 3D Depth",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("deHarshAmount", 1),
        "AI De-Harsh",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        45.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("transientAmount", 1),
        "AI Punch",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        35.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("saturationAmount", 1),
        "AI Warmth",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("delayAmount", 1),
        "AI Duck Delay",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("tightenAmount", 1),
        "AI Tail Tighten",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        30.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("deEssAmount", 1),
        "AI De-Esser",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        45.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("aiEqAmount", 1),
        "AI Pocket EQ",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        65.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("aiCompAmount", 1),
        "AI Channel Comp",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        55.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("mixStyle", 1),
        "Mix Style",
        juce::StringArray { "Clean Transparent", "Analog Console" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("vocalForwardDb", 1),
        "Vocal Forward",
        juce::NormalisableRange<float>(-4.0f, 4.0f, 0.1f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("dB")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("lowEndWeightDb", 1),
        "Low-End Weight",
        juce::NormalisableRange<float>(-4.0f, 4.0f, 0.1f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("dB")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("sectionLevelStrength", 1),
        "Section Level Evening",
        juce::NormalisableRange<float>(0.0f, 150.0f, 1.0f),
        100.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("sectionLevelTolerance", 1),
        "Section Level Tolerance",
        juce::NormalisableRange<float>(0.0f, 6.0f, 0.1f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("dB")));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("studioFlavor", 1),
        "Studio Console",
        juce::StringArray { "Studio: Auto AI", "SSL 4000G", "Neve 1073", "Studer Tape", "Clean Modern" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("studioVibe", 1),
        "Studio Vibe",
        juce::StringArray { "Vibe: Balanced", "Vibe: Festival", "Vibe: Radio Vox", "Vibe: Warm Analog", "Vibe: Wide Dreamy" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("mixIntent", 1),
        "Mix Intent",
        juce::StringArray { "Balanced", "More Energy", "Warmer", "Cleaner", "Wider", "Radio-Ready" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("autoMixProposalProfile", 1),
        "AutoMix Proposal Profile",
        juce::StringArray { "Conservative", "Balanced", "Creative" },
        1));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("autoMasterCharacter", 1),
        "AutoMaster Character",
        juce::StringArray { "Balanced", "Transparent", "Punch" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("studioCleaner", 1),
        "Floor Gate (-50dB)",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("vocalClean", 1),
        "Vocal De-Plosive & Breath",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("inputGuard", 1),
        "Input Auto-Trim & De-Clip",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("noteClashFix", 1),
        "Auto-Fix Notes Clash",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("autoMixDoctor", 1),
        "Auto Mix Doctor",
        false));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("mixHeadroom", 1),
        "-6 dB Mix Headroom",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("spotlightRider", 1),
        "Spotlight Fader Rider",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("proximityDeBoom", 1),
        "Vocal Proximity De-Boomer",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("masterMsEq", 1),
        "Master M/S Finishing EQ",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("vocalAutoStack", 1),
        "Multi-Vocal Auto-Stacker",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("subOnlySidechain", 1),
        "Sub-Only <140Hz Sidechain",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("intimacyCurve", 1),
        "Breakdown Intimacy Curve",
        true));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("trackPriority", 1),
        "Mix Priority",
        juce::StringArray { "Pri: Auto", "Pri: Hero (Top)", "Pri: Normal", "Pri: Support" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("loudFinisher", 1),
        "Loudness Finisher & Peak Safety",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("autoEqPlacement", 1),
        "Auto-EQ Mix Placement",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("antiOverlapGain", 1),
        "Anti-Overlap Auto-Gain Leveling",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("levelPanOnly", 1),
        "Level & Pan Only (Preserve Stem)",
        false));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("autoWidthFit", 1),
        "Auto Widen & Shorten Stereo",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("staticMixLocked", 1),
        "Static Mix Lock (Disable Live AutoMix)",
        false));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("freezeMix", 1),
        "Freeze & Lock AI Mix",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("lowEndLock", 1),
        "Low-End Lock (Kick/Bass)",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("staticStageLock", 1),
        "Static Studio Stage",
        false));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("studioRoom", 1),
        "Unified Studio Room",
        juce::StringArray { "Tight Studio Booth", "Warm Live Room", "Wide Concert Hall" },
        1));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("reverbAmount", 1),
        "AI Duck Reverb",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("midSideUnmask", 1),
        "M/S Carve",
        true));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("monitorMode", 1),
        "Translation Monitor",
        juce::StringArray { "Studio", "Club PA", "Phone", "Car", "Earbuds" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("lufsTarget", 1),
        "LUFS Target",
        juce::StringArray { "Club -7 LUFS", "SC -11 LUFS", "Stream -14 LUFS", "Web Video -16 LUFS", "Broadcast -23 LUFS", "Vinyl -9 LUFS" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("phaseAlign", 1),
        "Sub Phase Align",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("aiBypass", 1),
        "Matched Bypass",
        false));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("sectionDynamics", 1),
        "Drop / Break AI",
        false));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("autoGainEnabled", 1),
        "AI Auto-Gain",
        true)); // v6.0: ON by default!

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("autoHpfEnabled", 1),
        "AI Auto-HPF",
        true));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("limiterChar", 1),
        "Master Limiter",
        juce::StringArray { "Lim: Punch", "Lim: Transp", "Lim: Club" },
        0));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("autoMasterEnabled", 1),
        "AI Auto Mix & Master",
        true));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("autoMasterAmount", 1),
        "AI Auto Mix & Master Amount",
        juce::NormalisableRange<float>(0.0f, 150.0f, 1.0f),
        100.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("autoMasterMatchBypass", 1),
        "AI Auto Mix & Master Eq-Loud Match",
        false));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("airLift", 1),
        "AI Air Lifter",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        35.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("vocalRider", 1),
        "AI Vocal Rider",
        true));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("mudVacuum", 1),
        "AI Mud Vacuum",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        45.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("parallelPunch", 1),
        "AI NY Punch",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("clipGuard", 1),
        "Clip Guard",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("contrastSpace", 1),
        "Contrast Space",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("stemRemix", 1),
        "4-Stem Rescue (Standalone)",
        false));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("stemBassTrim", 1),
        "Stem Bass Trim",
        juce::NormalisableRange<float>(-6.0f, 6.0f, 0.1f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("dB")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("stemDrumsTrim", 1),
        "Stem Drums Trim",
        juce::NormalisableRange<float>(-6.0f, 6.0f, 0.1f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("dB")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("stemVocalsTrim", 1),
        "Stem Vocals Trim",
        juce::NormalisableRange<float>(-6.0f, 6.0f, 0.1f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("dB")));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("stemSynthsTrim", 1),
        "Stem Synths Trim",
        juce::NormalisableRange<float>(-6.0f, 6.0f, 0.1f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("dB")));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("bassMonoEnabled", 1),
        "Bass Mono",
        true));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("bassMonoFreq", 1),
        "Bass Mono Freq",
        juce::NormalisableRange<float>(40.0f, 300.0f, 1.0f, 0.5f),
        140.0f,
        juce::AudioParameterFloatAttributes().withLabel("Hz")));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("monoCheck", 1),
        "Club Mono Check",
        false));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("manualPan", 1),
        "Manual Pan",
        juce::NormalisableRange<float>(-1.0f, 1.0f, 0.01f),
        0.0f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("mix", 1),
        "Mix",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.5f),
        100.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    // v43.0: Host-visible output automation lanes written when "Record AI to DAW" is enabled
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("aiRecordedPan", 1),
        "AI Recorded Pan",
        juce::NormalisableRange<float>(-1.0f, 1.0f, 0.005f),
        0.0f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("aiRecordedGainDb", 1),
        "AI Recorded Gain",
        juce::NormalisableRange<float>(-12.0f, 12.0f, 0.05f),
        0.0f,
        juce::AudioParameterFloatAttributes().withLabel("dB")));

    // v44.0/v46.0: True 65-Tap Symmetric Linear-Phase FIR Mastering Mode (ON by default on Master Bus)
    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("linearPhaseMaster", 1),
        "Linear-Phase FIR Master",
        true));

    // v48.0: Optional 65-Tap Linear-Phase Channel EQ / Bus Mode & 3ms Lookahead Channel Dynamics
    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("linearPhaseChannel", 1),
        "Linear-Phase Channel EQ",
        false));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("lookaheadDynamics", 1),
        "3ms Lookahead Dynamics",
        true));

    // v45.0: Continuous 24-Band Reference Match %, Headphone Crossfeed, Section-Aware Scene Morphing
    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("refMatchAmount", 1),
        "Reference Match %",
        juce::NormalisableRange<float>(0.0f, 100.0f, 1.0f),
        65.0f,
        juce::AudioParameterFloatAttributes().withLabel("%")));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("headphoneCrossfeed", 1),
        "Headphone Crossfeed",
        false));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("sectionSceneMorph", 1),
        "Section Scene Morph",
        false));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("autoMixDynamic", 1),
        "Dynamic AI AutoMix",
        false));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID("economyAnalysis", 1),
        "Economy Background Analysis",
        false));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID("sectionTransitionMs", 1),
        "Section Transition Time",
        juce::NormalisableRange<float>(50.0f, 3000.0f, 1.0f),
        265.0f,
        juce::AudioParameterFloatAttributes().withLabel("ms")));

    params.push_back(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID("sectionSceneSelection", 1),
        "Section Scene Selection",
        juce::StringArray { "Auto", "Drop", "Breakdown", "Buildup" },
        0));

    return { params.begin(), params.end() };
}

void AIAutoPanAudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    offlineSectionRenderSnapshot.reset();
    audioSectionActive = false;
    audioSectionWasOffline = false;
    audioSectionHasExpectedSamples = false;
    audioSectionRestoreRevision = sectionRestoreRevision.load(std::memory_order_acquire);
    stopPendingMasterPreview();
    stopCodecAudition();
    codecAuditionAbort.store(false, std::memory_order_relaxed);
    codecAuditionFade = 0.0f;
    codecAuditionFading.store(false, std::memory_order_relaxed);
    codecAuditionGuardDirty = false;
    currentHostSampleRate = (std::isfinite(sampleRate) && sampleRate >= 8000.0) ? sampleRate : 44100.0;
    standaloneHostSampleRate.store(currentHostSampleRate);
    if (!standaloneRecorderTransition.test_and_set(std::memory_order_acquire))
    {
        if (atomicStandaloneRecording.load()
            && standaloneRecordingSampleRate.load() != currentHostSampleRate
            && atomicStandaloneRecording.exchange(false))
        {
            standaloneRecordingRateChanged.store(true, std::memory_order_release);
            standaloneRecordingInterrupted.store(true, std::memory_order_release);
            standaloneRecorderNeedsClose.store(true, std::memory_order_release);
        }
        standaloneRecorderTransition.clear(std::memory_order_release);
    }
    codecAuditionHostRate.store(currentHostSampleRate, std::memory_order_relaxed);
    atomicLastBlockBudgetPercent.store(-1.0f, std::memory_order_relaxed);
    samplePeakGuard.prepare(currentHostSampleRate);
    truePeakLimiter.reset();
    liveAbLoudness.prepare(currentHostSampleRate);
    outTpHistL.fill(0.0f);
    outTpHistR.fill(0.0f);
    refCrossfadeGain = 0.0f;
    analyzer.reset(sampleRate);
    masterOutputAnalyzer.reset(sampleRate);
    extScAnalyzer.reset(sampleRate);
    const bool offlineRender = isNonRealtime();
    atomicOfflineRenderMetering.store(offlineRender, std::memory_order_relaxed);
    panProcessor.setOfflineRenderMode(offlineRender);
    panProcessor.prepare(sampleRate, samplesPerBlock);
    bypassDelay.prepare(panProcessor.getMaximumLatencySamples());
    lastReportedLatencySamples = panProcessor.getLatencySamples()
        + (getTruePeakLimiterPreset() != 0 ? aiautopan::TruePeakLimiter::latencySamples : 0);
    atomicLatencySamples.store(lastReportedLatencySamples, std::memory_order_relaxed);
    setLatencySamples(lastReportedLatencySamples);
}

void AIAutoPanAudioProcessor::releaseResources()
{
    extScAnalyzer.reset(currentHostSampleRate);
    panProcessor.reset();
}

bool AIAutoPanAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    if (layouts.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
        return false;

    const auto& inSet = layouts.getMainInputChannelSet();
    if (inSet != juce::AudioChannelSet::stereo() && inSet != juce::AudioChannelSet::mono())
        return false;

    // v44.0: Optional VST3 Auxiliary External Sidechain Input Bus (Disabled, Mono, or Stereo)
    if (layouts.inputBuses.size() > 1)
    {
        const auto& scSet = layouts.getChannelSet(true, 1);
        if (!scSet.isDisabled() && scSet != juce::AudioChannelSet::stereo() && scSet != juce::AudioChannelSet::mono())
            return false;
    }
    return true;
}

void AIAutoPanAudioProcessor::processBlockBypassed(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi)
{
    if (buffer.getNumSamples() <= 0)
        return;
    BlockBudgetMeter budget(atomicLastBlockBudgetPercent, buffer.getNumSamples(), currentHostSampleRate);
    atomicLastBlockWasBypassed.store(true, std::memory_order_relaxed);
    atomicLastBlockWasOffline.store(isNonRealtime(), std::memory_order_relaxed);
    juce::ignoreUnused(midi);
    stopPendingMasterPreview();
    stopCodecAudition();
    codecAuditionAbort.store(true, std::memory_order_relaxed);
    if (codecAuditionGuardDirty)
    {
        truePeakLimiter.reset();
        samplePeakGuard.prepare(currentHostSampleRate);
        codecAuditionGuardDirty = false;
    }
    atomicAiCompGrDb.store(0.0f, std::memory_order_relaxed);
    for (auto& value : atomicAppliedUnmask24Db)
        value.store(0.0f, std::memory_order_relaxed);
    if (atomicDemoExpired.load(std::memory_order_relaxed))
    {
        buffer.clear();
        return;
    }
    auto output = getBusBuffer(buffer, false, 0);
    const int limiterPreset = getTruePeakLimiterPreset();
    updateOutputLatency(limiterPreset);
    if (getMainBusNumInputChannels() == 1 && output.getNumChannels() >= 2)
        output.copyFrom(1, 0, output, 0, 0, output.getNumSamples());
    if (output.getNumChannels() >= 2)
    {
        bypassDelay.process(output.getWritePointer(0), output.getWritePointer(1),
                            output.getNumSamples(), panProcessor.getLatencySamples(), true);
        liveAbLoudness.beforeGuards(output.getWritePointer(0), output.getWritePointer(1),
                                    output.getNumSamples(), atomicAutoMixAbShowingPre.load(std::memory_order_relaxed), false);
    }
    applyOutputGuards(output, limiterPreset);
}

void AIAutoPanAudioProcessor::applyOutputGuards(juce::AudioBuffer<float>& output, int limiterPreset) noexcept
{
    if (output.getNumChannels() < 2)
        return;
    auto* left = output.getWritePointer(0);
    auto* right = output.getWritePointer(1);
    const bool sampleInvalid = samplePeakGuard.process(left, right, output.getNumSamples(), getSamplePeakGuardPreset());
    const bool truePeakInvalid = truePeakLimiter.process(left, right, output.getNumSamples(), limiterPreset);
    if (sampleInvalid || truePeakInvalid)
        samplePeakGuardInvalidOutput.store(true, std::memory_order_relaxed);
}

void AIAutoPanAudioProcessor::updateOutputLatency(int limiterPreset)
{
    const int latency = panProcessor.getLatencySamples()
        + (limiterPreset != 0 ? aiautopan::TruePeakLimiter::latencySamples : 0);
    if (latency != lastReportedLatencySamples)
    {
        lastReportedLatencySamples = latency;
        atomicLatencySamples.store(latency, std::memory_order_relaxed);
        setLatencySamples(latency);
    }
}

void AIAutoPanAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    BlockBudgetMeter budget(atomicLastBlockBudgetPercent, buffer.getNumSamples(), currentHostSampleRate);
    atomicLastBlockWasBypassed.store(false, std::memory_order_relaxed);
    atomicLastBlockWasOffline.store(isNonRealtime(), std::memory_order_relaxed);
    juce::ScopedNoDenormals noDenormals;

    if (atomicDemoExpired.load(std::memory_order_relaxed))
    {
        buffer.clear();
        return;
    }

    const auto mainInChannels = getChannelCountOfBus(true, 0);
    const auto totalNumOutputChannels = getTotalNumOutputChannels();
    const auto numSamples = buffer.getNumSamples();
    const int limiterPreset = getTruePeakLimiterPreset();
    bool standaloneFilterWarmupBlock = false;
    if (numSamples <= 0)
        return;

    // v44.0/v48.0: Measure Native VST3 External Sidechain Input Bus (Bus 1) + 24-Band Spectral Profile BEFORE mono->stereo copy!
    float extScPeak = 0.0f;
    if (getBusCount(true) > 1 && getBus(true, 1) != nullptr && getBus(true, 1)->isEnabled())
    {
        auto scBusBuf = getBusBuffer(buffer, true, 1);
        for (int ch = 0; ch < scBusBuf.getNumChannels(); ++ch)
            extScPeak = std::max(extScPeak, scBusBuf.getMagnitude(ch, 0, numSamples));
        if (!std::isfinite(extScPeak))
            extScPeak = 0.0f;
        if (scBusBuf.getNumChannels() >= 1)
        {
            const float* scL = scBusBuf.getReadPointer(0);
            const float* scR = (scBusBuf.getNumChannels() >= 2) ? scBusBuf.getReadPointer(1) : scL;
            extScAnalyzer.pushBlock(scL, scR, numSamples);
        }
    }
    atomicExtSidechainActive.store(extScPeak > 0.0025f, std::memory_order_relaxed);

    if (mainInChannels == 0 && totalNumOutputChannels >= 2)
    {
        buffer.clear(0, 0, numSamples);
        buffer.clear(1, 0, numSamples);
    }
    else if (mainInChannels == 1 && totalNumOutputChannels >= 2)
    {
        buffer.copyFrom(1, 0, buffer, 0, 0, numSamples);
    }

    // Built-in standalone transport reads from a bounded background cache.
    {
        const auto read = standaloneSource.readAudio();
        const auto* snapshot = read.get();
        const auto* stData = snapshot != nullptr ? snapshot->source.get() : nullptr;
        const double pendingSeek = atomicSeekStandalonePos01.exchange(-1.0, std::memory_order_relaxed);
        if (stData != nullptr)
        {
            if (standaloneAudioGeneration != snapshot->generation)
            {
                standaloneAudioGeneration = snapshot->generation;
                standaloneReadSamplePos = 0.0;
            }
            const auto stLen = stData->getLength();
            if (pendingSeek >= 0.0)
                standaloneReadSamplePos = std::clamp(pendingSeek, 0.0, 0.9999) * static_cast<double>(std::max<int64_t>(1, stLen - 1));

            const auto playingState = (snapshot->generation << 1) | uint64_t { 1 };
            if (standalonePlaybackState.load(std::memory_order_seq_cst) == playingState
                && stLen > 1 && totalNumOutputChannels >= 2)
            {
                const bool loopSt = atomicStandaloneLooping.load(std::memory_order_relaxed);
                const double ratio = stData->getSampleRate() / std::max(8000.0, currentHostSampleRate);
                float* dL = buffer.getWritePointer(0);
                float* dR = buffer.getWritePointer(1);
                const auto result = stData->render(dL, dR, numSamples, ratio, loopSt, standaloneReadSamplePos);
                publishStandaloneBuffering(result.underrun, playingState);
                standaloneFilterWarmupBlock = result.filterBuffering;
                if (result.readError)
                    standaloneReadError.store(true, std::memory_order_relaxed);
                if ((result.readError || (result.underrun && !result.filterBuffering))
                    && atomicStandaloneRecording.exchange(false, std::memory_order_acq_rel))
                {
                    standaloneRecordingInterrupted.store(true, std::memory_order_release);
                    standaloneRecorderNeedsClose.store(true, std::memory_order_release);
                }
                if (!result.playing || result.readError)
                {
                    auto expected = playingState;
                    standalonePlaybackState.compare_exchange_strong(expected, playingState & ~uint64_t { 1 },
                                                                    std::memory_order_relaxed);
                }
            }
            if (stLen > 0)
                standalonePositionSnapshot.store(standaloneReadSamplePos / static_cast<double>(stLen),
                                                 std::memory_order_relaxed);
        }
    }

    if (buffer.getNumChannels() >= 2)
        bypassDelay.process(buffer.getWritePointer(0), buffer.getWritePointer(1), numSamples, 0, false);

    double bpm = 128.0;
    bool hasHostBpm = false;
    bool hasPpq = false;
    bool isPlaying = false;
    double ppq = 0.0;
    int64_t hostTimeInSamples = -1;
    bool hasHostTimeInSamples = false;
    bool hasHostLoop = false;
    double hostCycleStart = 0.0, hostCycleEnd = 0.0;
    if (auto* ph = getPlayHead())
    {
        if (auto pos = ph->getPosition())
        {
            if (auto hostBpm = pos->getBpm(); hostBpm && std::isfinite(*hostBpm) && *hostBpm > 0.0)
            {
                bpm = *hostBpm;
                hasHostBpm = true;
            }
            if (const auto loop = pos->getLoopPoints())
            {
                hostCycleStart = loop->ppqStart;
                hostCycleEnd = loop->ppqEnd;
                hasHostLoop = pos->getIsLooping() && std::isfinite(hostCycleStart)
                           && std::isfinite(hostCycleEnd) && hostCycleEnd > hostCycleStart;
            }
            isPlaying = pos->getIsPlaying();
            if (isPlaying)
            {
                if (auto hostPpq = pos->getPpqPosition(); hostPpq && std::isfinite(*hostPpq))
                {
                    hasPpq = true;
                    ppq = *hostPpq;
                }
                if (auto hostSamp = pos->getTimeInSamples())
                {
                    hostTimeInSamples = *hostSamp;
                    hasHostTimeInSamples = true;
                }
            }
        }
    }
    atomicHostBpm.store(bpm, std::memory_order_relaxed);
    atomicHostIsPlaying.store(isPlaying, std::memory_order_relaxed);
    atomicHasPpq.store(hasPpq, std::memory_order_relaxed);
    atomicHostPpq.store(ppq, std::memory_order_relaxed);
    if (!hasHostLoop)
        hostCycleStart = hostCycleEnd = 0.0;
    if (hasHostLoop != lastHostLoopValid || hostCycleStart != lastHostLoopStart || hostCycleEnd != lastHostLoopEnd)
    {
        hostLoopRevision.fetch_add(1);
        hostLoopStart.store(hostCycleStart);
        hostLoopEnd.store(hostCycleEnd);
        hostLoopValid.store(hasHostLoop);
        hostLoopRevision.fetch_add(1);
        lastHostLoopValid = hasHostLoop;
        lastHostLoopStart = hostCycleStart;
        lastHostLoopEnd = hostCycleEnd;
    }

    if (buffer.getNumChannels() >= 2)
    {
        const float* inL = buffer.getReadPointer(0);
        const float* inR = buffer.getReadPointer(1);

        analyzer.pushBlock(inL, inR, numSamples);

        const auto curRole = static_cast<aiautopan::InstrumentRole>(atomicEffectiveRole.load(std::memory_order_relaxed));
        const int priChoiceAudio = static_cast<int>(apvts.getRawParameterValue("trackPriority")->load(std::memory_order_relaxed));
        const int32_t selfPriAudio = static_cast<int32_t>(aiautopan::getRoleProfile(curRole).priority
                                   + (priChoiceAudio == 1 ? 4 : (priChoiceAudio == 3 ? -3 : 0)));
        const bool isKick = (curRole == aiautopan::InstrumentRole::Kick);
        const bool isLead = (curRole == aiautopan::InstrumentRole::VocalLead);
        const bool isSnare = (curRole == aiautopan::InstrumentRole::SnareClap ||
                              curRole == aiautopan::InstrumentRole::Percussion);
        const bool isSubOrBass = (curRole == aiautopan::InstrumentRole::Sub808 ||
                                  curRole == aiautopan::InstrumentRole::BassReese ||
                                  curRole == aiautopan::InstrumentRole::BassBus ||
                                  curRole == aiautopan::InstrumentRole::ElectricBass ||
                                  curRole == aiautopan::InstrumentRole::SubBassSynth);
        float blockPeak = 0.0f;
        for (int i = 0; i < numSamples; ++i)
            blockPeak = std::max(blockPeak, std::max(std::abs(inL[i]), std::abs(inR[i])));

        if (isKick || isLead)
            mixBus.publishSidechainEnvelope(isKick, isLead, blockPeak);
        if (isSnare || isSubOrBass)
            mixBus.publishSnareBassEnvelope(isSnare, isSubOrBass, blockPeak);

        if (curRole != aiautopan::InstrumentRole::MasterBus && blockPeak > 0.002f)
        {
            std::array<float, aiautopan::kNumBands24> liveWeights24 {}, liveBandEnv24 {};
            analyzer.getLiveBand24Weights(liveWeights24);
            for (size_t b = 0; b < static_cast<size_t>(aiautopan::kNumBands24); ++b)
                liveBandEnv24[b] = std::clamp(blockPeak * liveWeights24[b] * 2.2f, 0.0f, 1.5f);
            mixBus.publishSpectralSidechain24(instanceId, selfPriAudio, liveBandEnv24);
        }

        // v45.0: Capture <140 Hz 4x-downsampled mono waveform snapshot for Cross-Track Kick <-> Bass Phase Correlation
        if (isKick || isSubOrBass)
        {
            const float lpCoeff = std::clamp(1.0f - std::exp(-2.0f * 3.14159265f * 140.0f / static_cast<float>(std::max(8000.0, currentHostSampleRate))), 0.001f, 0.5f);
            for (int i = 0; i < numSamples; ++i)
            {
                const float mono = 0.5f * (inL[i] + inR[i]);
                kickSubLpState += lpCoeff * (mono - kickSubLpState);
                if ((++kickWaveDecim & 3) == 0)
                {
                    localKickWaveRing[static_cast<size_t>(kickWaveWrite)] = kickSubLpState;
                    kickWaveWrite = (kickWaveWrite + 1) & 63;
                }
            }
            for (int k = 0; k < 64; ++k)
                atomicLocalKickWave[static_cast<size_t>(k)].store(
                    localKickWaveRing[static_cast<size_t>((kickWaveWrite + k) & 63)], std::memory_order_relaxed);
        }

        float kickEnv = 0.0f, leadEnv = 0.0f;
        mixBus.readSidechainEnvelopes(kickEnv, leadEnv);
        float snareEnv = 0.0f, bassEnv = 0.0f;
        mixBus.readSnareBassEnvelopes(snareEnv, bassEnv);
        if (!isKick && !isSnare && !isLead && !isSubOrBass && snareEnv > 0.02f)
            leadEnv = std::max(leadEnv, snareEnv * 0.45f);
        std::array<float, aiautopan::kNumBands24> specMaskBands24 {};
        mixBus.readSpectralSidechain24(instanceId, selfPriAudio, specMaskBands24);
        for (size_t b = 0; b < static_cast<size_t>(aiautopan::kNumBands24); ++b)
            specMaskBands24[b] = std::max(specMaskBands24[b], atomicPairwiseSidechain24[b].load(std::memory_order_relaxed));
        if (extScPeak > 0.0025f)
        {
            kickEnv = std::max(kickEnv, extScPeak);
            leadEnv = std::max(leadEnv, extScPeak * 0.85f);
            std::array<float, aiautopan::kNumBands24> extW24 {};
            extScAnalyzer.getLiveBand24Weights(extW24);
            for (size_t b = 0; b < static_cast<size_t>(aiautopan::kNumBands24); ++b)
                specMaskBands24[b] = std::max(specMaskBands24[b], std::clamp(extScPeak * extW24[b] * 2.2f, 0.0f, 1.5f));
        }

        const int modeIdx = static_cast<int>(apvts.getRawParameterValue("mode")->load(std::memory_order_relaxed));
        const int genreIdx = static_cast<int>(apvts.getRawParameterValue("genre")->load(std::memory_order_relaxed));
        const float smoothingMs = apvts.getRawParameterValue("smoothingMs")->load(std::memory_order_relaxed);
        const float motionDepthParam = apvts.getRawParameterValue("motionDepth")->load(std::memory_order_relaxed) * 0.01f;
        const int motionSyncIdx = static_cast<int>(apvts.getRawParameterValue("motionSync")->load(std::memory_order_relaxed));
        const bool bassMono = apvts.getRawParameterValue("bassMonoEnabled")->load(std::memory_order_relaxed) > 0.5f;
        const float bassMonoFreq = apvts.getRawParameterValue("bassMonoFreq")->load(std::memory_order_relaxed);
        const bool monoCheck = apvts.getRawParameterValue("monoCheck")->load(std::memory_order_relaxed) > 0.5f;
        const bool aiBypass = apvts.getRawParameterValue("aiBypass")->load(std::memory_order_relaxed) > 0.5f;
        const int monitorMode = static_cast<int>(apvts.getRawParameterValue("monitorMode")->load(std::memory_order_relaxed));
        int limChar = static_cast<int>(apvts.getRawParameterValue("limiterChar")->load(std::memory_order_relaxed));
        const bool stemRemix = apvts.getRawParameterValue("stemRemix")->load(std::memory_order_relaxed) > 0.5f;
        const float scAmtAudio = apvts.getRawParameterValue("sidechainAmount")->load(std::memory_order_relaxed) * 0.01f;
        const bool phaseGuardAudio = apvts.getRawParameterValue("phaseGuard")->load(std::memory_order_relaxed) > 0.5f;
        const bool analogStyleAudio = (static_cast<int>(apvts.getRawParameterValue("mixStyle")->load(std::memory_order_relaxed)) == 1);
        const std::array<float, 4> stemUserTrims = {
            apvts.getRawParameterValue("stemBassTrim")->load(std::memory_order_relaxed),
            apvts.getRawParameterValue("stemDrumsTrim")->load(std::memory_order_relaxed),
            apvts.getRawParameterValue("stemVocalsTrim")->load(std::memory_order_relaxed),
            apvts.getRawParameterValue("stemSynthsTrim")->load(std::memory_order_relaxed)
        };
        const float manualPan = apvts.getRawParameterValue("manualPan")->load(std::memory_order_relaxed);
        const float mix = apvts.getRawParameterValue("mix")->load(std::memory_order_relaxed) * 0.01f;

        const auto revisionBeforeRead = sectionRestoreRevision.load(std::memory_order_acquire);
        const auto sectionRead = sectionRenderSource.readAudio();
        const auto* publishedSection = sectionRead.get();
        const auto* sectionPlan = publishedSection != nullptr ? publishedSection->source.get() : nullptr;
        const bool offline = isNonRealtime();
        const auto restoreRevision = sectionRestoreRevision.load(std::memory_order_acquire);
        const bool stableRevision = revisionBeforeRead == restoreRevision && (restoreRevision & 1u) == 0;
        const bool restored = stableRevision && restoreRevision != audioSectionRestoreRevision;
        if (offline && stableRevision && (!audioSectionWasOffline || restored))
        {
            if (sectionPlan != nullptr)
                offlineSectionRenderSnapshot = *sectionPlan;
            else
                offlineSectionRenderSnapshot.reset();
            audioSectionActive = false;
            audioSectionWasOffline = true;
        }
        else if (!offline && audioSectionWasOffline)
        {
            offlineSectionRenderSnapshot.reset();
            audioSectionActive = false;
            audioSectionWasOffline = false;
        }
        if (restored)
        {
            audioSectionRestoreRevision = restoreRevision;
            audioSectionActive = false;
        }
        if (offline)
            sectionPlan = offlineSectionRenderSnapshot ? &*offlineSectionRenderSnapshot : nullptr;
        std::optional<aiautopan::SectionTargets> audioSectionTargets;
        const bool sectionEnabled = apvts.getRawParameterValue("sectionSceneMorph")->load(std::memory_order_relaxed) > 0.5f;
        if (sectionPlan != nullptr && sectionPlan->timeline.enabled && isPlaying && hasPpq
            && std::isfinite(bpm) && bpm > 0.0 && std::isfinite(currentHostSampleRate) && currentHostSampleRate > 0.0)
        {
            const int selection = std::clamp(
                static_cast<int>(apvts.getRawParameterValue("sectionSceneSelection")->load(std::memory_order_relaxed)), 0, 3);
            int scene = selection > 0 ? selection - 1 : aiautopan::sectionTimelineSceneAt(sectionPlan->timeline, ppq);
            if (scene < 0)
                scene = sectionPlan->fallbackScene;
            SectionTrimSlot neutral;
            neutral.eq6Db = sectionPlan->base.userEq;
            const auto& desired = sectionEnabled
                ? sectionPlan->slots[static_cast<size_t>(std::clamp(scene, 0, 2))] : neutral;
            const bool discontinuity = !audioSectionActive
                || (hasHostTimeInSamples && audioSectionHasExpectedSamples
                    && hostTimeInSamples != audioSectionExpectedSamples)
                || (hasHostBpm && std::abs(ppq - audioSectionExpectedPpq) > 0.001)
                || (!hasHostBpm && ppq < audioSectionPreviousPpq);
            float remaining = 0.0f;
            if (discontinuity)
                audioSectionTrim = desired;
            else
            {
                const float transition = apvts.getRawParameterValue("sectionTransitionMs")->load(std::memory_order_relaxed);
                const float alpha = static_cast<float>(-std::expm1(
                    -1000.0 * static_cast<double>(numSamples) / (currentHostSampleRate * std::max(50.0f, transition))));
                remaining = aiautopan::advanceSectionTrim(audioSectionTrim, desired, alpha);
            }
            audioSectionActive = true;
            audioSectionHasExpectedSamples = hasHostTimeInSamples;
            audioSectionExpectedSamples = hostTimeInSamples + numSamples;
            audioSectionExpectedPpq = ppq + static_cast<double>(numSamples) * bpm / (60.0 * currentHostSampleRate);
            audioSectionPreviousPpq = ppq;
            audioSectionTargets = aiautopan::calculateSectionTargets(sectionPlan->base, audioSectionTrim,
                                                                    sectionEnabled || remaining > 0.0001f);
        }
        else
            audioSectionActive = false;

        const float targetPan = (modeIdx == static_cast<int>(OperatingMode::Manual))
            ? manualPan
            : atomicTargetPan.load(std::memory_order_relaxed);

        const auto& genreCfg = aiautopan::getGenreSettings(static_cast<aiautopan::GenreProfile>(genreIdx));
        const float beatsPerCycle = beatsForMotionSyncIndex(motionSyncIdx);
        const float roleMotionScale = atomicRoleMotionScale.load(std::memory_order_relaxed);
        const float effectiveMotion = (beatsPerCycle > 0.0f && modeIdx != static_cast<int>(OperatingMode::Manual))
            ? (motionDepthParam * roleMotionScale * genreCfg.motionBias * 0.45f)
            : 0.0f;

        const double phaseOffset = static_cast<double>(instanceId % 8) * 0.7853981633974483;

        std::array<float, 4> eq4 {};
        for (size_t b = 0; b < 4; ++b)
            eq4[b] = atomicUnmaskEq4Db[b].load(std::memory_order_relaxed);
        std::array<float, 3> surgFreqs {};
        std::array<float, 3> surgDips {};
        for (size_t sIdx = 0; sIdx < 3; ++sIdx)
        {
            surgFreqs[sIdx] = atomicSurgicalFreqHz[sIdx].load(std::memory_order_relaxed);
            surgDips[sIdx]  = atomicSurgicalDipDb[sIdx].load(std::memory_order_relaxed);
        }

        panProcessor.setOfflineRenderMode(isNonRealtime());
        panProcessor.setMasterBusMode(atomicMasterBusMode.load(std::memory_order_relaxed));
        panProcessor.setInLinkedMultiTrackMix(atomicLinkedMultiTrack.load(std::memory_order_relaxed));
        panProcessor.setSidechainReleaseMs(atomicCustomScReleaseMs.load(std::memory_order_relaxed));
        panProcessor.setSidechainCrestScale(atomicScCrestScale.load(std::memory_order_relaxed));
        panProcessor.setLinearPhaseMasteringMode(apvts.getRawParameterValue("linearPhaseMaster")->load(std::memory_order_relaxed) > 0.5f);
        panProcessor.setV48LinearPhaseChannel(apvts.getRawParameterValue("linearPhaseChannel")->load(std::memory_order_relaxed) > 0.5f);
        panProcessor.setV48LookaheadDynamics(apvts.getRawParameterValue("lookaheadDynamics")->load(std::memory_order_relaxed) > 0.5f);
        panProcessor.setCrossTrackDeBleed(atomicCrossTrackDeBleed.load(std::memory_order_relaxed));
        panProcessor.setMasterMakeupDb(atomicMasterMakeupDb.load(std::memory_order_relaxed));
        bool previewApplied = false;
        uint64_t appliedPreviewEpoch = 0;
        if (isPendingMasterPreviewActive())
        {
            if (isNonRealtime() || !atomicMasterBusMode.load(std::memory_order_relaxed)
                || atomicListenRef.load(std::memory_order_relaxed) || refCrossfadeGain > 0.0005f
                || aiBypass || isBlindAutoMasterAB() || !masterPreviewLifecycle.canStart()
                || apvts.getRawParameterValue("autoMasterEnabled")->load(std::memory_order_relaxed) <= 0.5f)
                stopPendingMasterPreview();
            else
            {
                const auto previewRead = masterPreviewSource.readAudio();
                const auto* snapshot = previewRead.get();
                if (snapshot != nullptr && snapshot->source != nullptr
                    && snapshot->source->epoch == masterPreviewLifecycle.currentEpoch()
                    && isPendingMasterPreviewActive())
                {
                    const auto& p = snapshot->source->profile;
                    const float amt = std::clamp(
                        apvts.getRawParameterValue("autoMasterAmount")->load(std::memory_order_relaxed) * 0.01f,
                        0.0f, 1.5f);
                    panProcessor.setAutoMasterProfile(
                        amt > 0.005f, p.inputTrimDb * amt, p.lrBalanceDb * amt,
                        p.subTiltDb * amt, p.subShelfFreqHz, p.mudCutDb * amt, p.mudFreqHz,
                        p.presenceDb * amt, p.presenceFreqHz, p.airShelfDb * amt,
                        1.0f + (p.midSideWidth - 1.0f) * amt, p.bassMonoHz, p.subRumbleHpfHz,
                        p.sideLowCutHz * (amt > 0.1f ? 1.0f : 0.0f), p.analogTapeWarmth * amt,
                        atomicAutoMasterMatchBypass.load(std::memory_order_relaxed),
                        p.mbLowThresh, 1.0f + (p.mbLowRatio - 1.0f) * amt,
                        p.mbMidThresh, 1.0f + (p.mbMidRatio - 1.0f) * amt,
                        p.mbHighThresh, 1.0f + (p.mbHighRatio - 1.0f) * amt,
                        p.mbLowMakeupDb * amt, p.mbMidMakeupDb * amt, p.mbHighMakeupDb * amt,
                        p.limiterDriveDb * amt, p.limiterCeilingDb, p.limiterReleaseMs, p.limKneeRatio);
                    panProcessor.setAutoMasterExtendedEq(
                        p.nasalCutDb * amt, p.nasalFreqHz, p.harshBiteDb * amt, p.biteFreqHz);
                    limChar = p.limiterCharIdx;
                    previewApplied = true;
                    appliedPreviewEpoch = snapshot->source->epoch;
                }
            }
        }
        if (!previewApplied)
        {
            panProcessor.setAutoMasterProfile(
                atomicAutoMasterActive.load(std::memory_order_relaxed),
                atomicAmInputTrimDb.load(std::memory_order_relaxed),
                atomicAmLrBalDb.load(std::memory_order_relaxed),
                atomicAmSubDb.load(std::memory_order_relaxed),
                atomicAmSubHz.load(std::memory_order_relaxed),
                atomicAmMudDb.load(std::memory_order_relaxed),
                atomicAmMudHz.load(std::memory_order_relaxed),
                atomicAmPresDb.load(std::memory_order_relaxed),
                atomicAmPresHz.load(std::memory_order_relaxed),
                atomicAmAirDb.load(std::memory_order_relaxed),
                atomicAmMsWidth.load(std::memory_order_relaxed),
                atomicAmBassMonoHz.load(std::memory_order_relaxed),
                atomicAmSubHpfHz.load(std::memory_order_relaxed),
                atomicAmSideCutHz.load(std::memory_order_relaxed),
                atomicAmTapeWarmth.load(std::memory_order_relaxed),
                atomicAutoMasterMatchBypass.load(std::memory_order_relaxed),
                atomicAmLowTh.load(std::memory_order_relaxed),
                atomicAmLowRatio.load(std::memory_order_relaxed),
                atomicAmMidTh.load(std::memory_order_relaxed),
                atomicAmMidRatio.load(std::memory_order_relaxed),
                atomicAmHiTh.load(std::memory_order_relaxed),
                atomicAmHiRatio.load(std::memory_order_relaxed),
                atomicAmLowMkDb.load(std::memory_order_relaxed),
                atomicAmMidMkDb.load(std::memory_order_relaxed),
                atomicAmHiMkDb.load(std::memory_order_relaxed),
                atomicAmLimDriveDb.load(std::memory_order_relaxed),
                atomicAmLimCeilDb.load(std::memory_order_relaxed),
                atomicAmLimRelMs.load(std::memory_order_relaxed),
                atomicAmLimKneeRatio.load(std::memory_order_relaxed));
            panProcessor.setAutoMasterExtendedEq(
                atomicAmNasalDb.load(std::memory_order_relaxed),
                atomicAmNasalHz.load(std::memory_order_relaxed),
                atomicAmBiteDb.load(std::memory_order_relaxed),
                atomicAmBiteHz.load(std::memory_order_relaxed));
        }
        float servoDb = atomicAmLufsServoDb.load(std::memory_order_relaxed);
        if (previewApplied)
        {
            const auto epochBefore = atomicPreviewServoEpoch.load(std::memory_order_acquire);
            const float previewServo = atomicPreviewLufsServoDb.load(std::memory_order_relaxed);
            const auto epochAfter = atomicPreviewServoEpoch.load(std::memory_order_acquire);
            servoDb = epochBefore == appliedPreviewEpoch && epochAfter == epochBefore ? previewServo : 0.0f;
        }
        float sectionLufsOffsetDb = 0.0f;
        if (hasPpq)
        {
            const auto tl = getSectionTimeline();
            if (tl.enabled)
            {
                for (uint32_t s = 0; s < tl.count; ++s)
                {
                    if (ppq >= tl.sections[s].startPpq && ppq < tl.sections[s].endPpq)
                    {
                        sectionLufsOffsetDb = tl.sections[s].lufsOffsetDb;
                        break;
                    }
                }
            }
        }
        panProcessor.setAutoMasterDynamic(atomicAmSectionIdx.load(std::memory_order_relaxed), servoDb, sectionLufsOffsetDb);
        panProcessor.setLeadPocketCenterHz(atomicLeadPocketCenterHz.load(std::memory_order_relaxed));
        panProcessor.setMasterGlueLowHz(atomicMasterGlueLowHz.load(std::memory_order_relaxed));
        panProcessor.setPhaseAlignment(atomicPhaseInvert.load(std::memory_order_relaxed),
                                       atomicPhaseDelayMs.load(std::memory_order_relaxed));
        panProcessor.setDuckingDelayAndTighten(audioSectionTargets ? audioSectionTargets->delayMix
                                                                  : atomicDelayMix.load(std::memory_order_relaxed),
                                               atomicTighten.load(std::memory_order_relaxed));
        panProcessor.setV59VocalPreDelayFloor(isLead);
        panProcessor.setV54RoleDeEssFreqHz(atomicDeEssFreqHz.load(std::memory_order_relaxed));
        panProcessor.setV5Engines(atomicMidOnlyUnmask.load(std::memory_order_relaxed),
                                  atomicDeEss.load(std::memory_order_relaxed),
                                  audioSectionTargets ? audioSectionTargets->reverbMix
                                                      : atomicHallVerbMix.load(std::memory_order_relaxed),
                                  monitorMode);
        panProcessor.setBlockNumSamples(numSamples);
        panProcessor.setV6Engines(atomicAutoHpfHz.load(std::memory_order_relaxed),
                                  atomicWidthLow.load(std::memory_order_relaxed),
                                  atomicWidthMid.load(std::memory_order_relaxed),
                                  atomicWidthHigh.load(std::memory_order_relaxed),
                                  limChar);
        panProcessor.setV7Engines(atomicAirLiftDb.load(std::memory_order_relaxed));
        panProcessor.setV8Engines(atomicMudDipDb.load(std::memory_order_relaxed),
                                  atomicParallelCrush.load(std::memory_order_relaxed));
        panProcessor.setV9Engines(atomicContrastPan.load(std::memory_order_relaxed),
                                  stemRemix,
                                  static_cast<aiautopan::GenreProfile>(genreIdx),
                                  analogStyleAudio ? 0.65f : 0.85f,
                                  phaseGuardAudio,
                                  stemUserTrims);
        panProcessor.setStemSoloMode(atomicStemSoloIdx.load(std::memory_order_relaxed));
        std::array<float, 6> eq6 {};
        for (size_t k = 0; k < 6; ++k)
            eq6[k] = audioSectionTargets ? audioSectionTargets->eq[k] : atomicAiEq6Db[k].load(std::memory_order_relaxed);
        aiautopan::LiveTargets liveTargets;
        liveTargets.pan = targetPan;
        liveTargets.gainDb = audioSectionTargets ? audioSectionTargets->gainDb : atomicAutoGainDb.load(std::memory_order_relaxed);
        liveTargets.eq = eq6;
        liveTargets.compressor = {
            audioSectionTargets ? audioSectionTargets->compressorThreshold : atomicAiCompThreshDb.load(std::memory_order_relaxed),
            atomicAiCompRatio.load(std::memory_order_relaxed),
            atomicAiCompAttackMs.load(std::memory_order_relaxed),
            atomicAiCompReleaseMs.load(std::memory_order_relaxed),
            atomicAiCompMakeupDb.load(std::memory_order_relaxed),
            atomicAiCompMix.load(std::memory_order_relaxed)
        };
        const auto pinnedTargets = liveTargetPins.applyForAudio(liveTargets);
        const auto& appliedTargets = pinnedTargets.targets;
        panProcessor.setV12AiEqAndComp(appliedTargets.eq,
                                       appliedTargets.compressor[0], appliedTargets.compressor[1],
                                       appliedTargets.compressor[2], appliedTargets.compressor[3],
                                       appliedTargets.compressor[4], appliedTargets.compressor[5]);
        panProcessor.setV13StudioShaper(
            static_cast<aiautopan::StudioConsoleFlavor>(atomicStudioFlavor.load(std::memory_order_relaxed)),
            atomicStudioPultecBoostDb.load(std::memory_order_relaxed),
            atomicStudioPultecDipDb.load(std::memory_order_relaxed),
            atomicStudioMaagAirDb.load(std::memory_order_relaxed),
            atomicStudioConsoleDrive.load(std::memory_order_relaxed),
            atomicStudioTapeGlue.load(std::memory_order_relaxed));
        const bool inputGuardAudio = apvts.getRawParameterValue("inputGuard")->load() > 0.5f;
        panProcessor.setV14ZeroKnowledgeStudio(
            atomicCleanerAmt.load(std::memory_order_relaxed),
            atomicVocalDePlosive.load(std::memory_order_relaxed),
            atomicInputAutoTrimDb.load(std::memory_order_relaxed),
            inputGuardAudio);
        panProcessor.setV14NoteClashFix(
            atomicNoteClashHz.load(std::memory_order_relaxed),
            atomicNoteClashNotchDb.load(std::memory_order_relaxed));
        panProcessor.setHumAndRoomCleanup(
            atomicHumDetectHz.load(std::memory_order_relaxed),
            atomicHumNotchDb.load(std::memory_order_relaxed),
            atomicRoomModeHz.load(std::memory_order_relaxed),
            atomicRoomModeDipDb.load(std::memory_order_relaxed));
        const bool mixHeadroomAudio = apvts.getRawParameterValue("mixHeadroom")->load() > 0.5f;
        panProcessor.setV14MixHeadroom(mixHeadroomAudio);
        panProcessor.setV15StudioSuite(
            atomicSpotlightDb.load(std::memory_order_relaxed),
            atomicProximityDeBoom.load(std::memory_order_relaxed));
        panProcessor.setV16UltimateStudio(
            atomicMasterMidCutDb.load(std::memory_order_relaxed),
            atomicMasterSideAirDb.load(std::memory_order_relaxed));
        panProcessor.setVocalFundamentalHz(
            isLead ? 0.0f : atomicVocalFundHz.load(std::memory_order_relaxed));
        panProcessor.setSubOnlySidechain(
            atomicSubOnlySidechain.load(std::memory_order_relaxed));
        panProcessor.setSubSidechainCrossoverHz(
            atomicSubScHz.load(std::memory_order_relaxed));
        panProcessor.setV22UnifiedStudioRoom(atomicStudioRoom.load(std::memory_order_relaxed));
        panProcessor.setV23FreezeStable(apvts.getRawParameterValue("freezeMix")->load() > 0.5f);
        panProcessor.setV24Finisher(apvts.getRawParameterValue("loudFinisher")->load() > 0.5f,
                                    static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load()));
        panProcessor.setV27ProCleanMix(!analogStyleAudio);
        panProcessor.setV29LevelPanOnly(apvts.getRawParameterValue("levelPanOnly")->load() > 0.5f);
        panProcessor.setHeadphoneCrossfeed(apvts.getRawParameterValue("headphoneCrossfeed")->load() > 0.5f, 0.52f);
        panProcessor.setDeltaListenMode(atomicDeltaListen.load(std::memory_order_relaxed));
        panProcessor.setLoudnessMatchedBypass(aiBypass);
        panProcessor.setUnmaskEq(eq4);
        panProcessor.setSurgicalUnmask24(surgFreqs, surgDips);
        std::array<float, aiautopan::kNumBands24> unmask24Dips {}, masking24Dips {};
        for (size_t b = 0; b < static_cast<size_t>(aiautopan::kNumBands24); ++b)
        {
            unmask24Dips[b] = atomicUnmask24Db[b].load(std::memory_order_relaxed);
            masking24Dips[b] = atomicMasking24Db[b].load(std::memory_order_relaxed);
        }
        panProcessor.setSpectralSidechainTargets24(specMaskBands24, scAmtAudio);
        panProcessor.setSurgicalUnmaskFull24(unmask24Dips, masking24Dips,
                                             atomicSeparatedMasking24.load(std::memory_order_relaxed));
        {
            std::array<float, aiautopan::AutoPanProcessor::kMaxPairwiseScRules> pairHz {}, pairQ {}, pairGr {};
            for (size_t k = 0; k < aiautopan::AutoPanProcessor::kMaxPairwiseScRules; ++k)
            {
                pairHz[k] = atomicPairwiseScCenterHz[k].load(std::memory_order_relaxed);
                pairQ[k] = atomicPairwiseScQ[k].load(std::memory_order_relaxed);
                pairGr[k] = atomicPairwiseScGrDb[k].load(std::memory_order_relaxed);
            }
            panProcessor.setBandLimitedPairwiseSidechainBank(pairHz, pairQ, pairGr);
        }
        panProcessor.setResonanceTamer(atomicResFreqHz.load(std::memory_order_relaxed),
                                       atomicResDipDb.load(std::memory_order_relaxed));
        panProcessor.setTransientAndSaturation(atomicTransientDrive.load(std::memory_order_relaxed),
                                               atomicSatDrive.load(std::memory_order_relaxed),
                                               atomicSatStyle.load(std::memory_order_relaxed));
        panProcessor.setTransientTonalSplit(atomicTransientBrightDb.load(std::memory_order_relaxed),
                                            atomicTonalBodyTiltDb.load(std::memory_order_relaxed));
        panProcessor.setSidechainTarget(kickEnv,
                                        isKick ? 0.0f : atomicKickDuckStrength.load(std::memory_order_relaxed),
                                        leadEnv,
                                        isLead ? 0.0f : atomicLeadDuckStrength.load(std::memory_order_relaxed));
        const auto audioRole = static_cast<aiautopan::InstrumentRole>(atomicEffectiveRole.load(std::memory_order_relaxed));
        const bool snareDuckEligible = (audioRole != aiautopan::InstrumentRole::MasterBus) && !isKick && !isLead &&
            audioRole != aiautopan::InstrumentRole::SnareClap &&
            audioRole != aiautopan::InstrumentRole::HiHatPerc &&
            audioRole != aiautopan::InstrumentRole::DrumLoop &&
            audioRole != aiautopan::InstrumentRole::Sub808;
        panProcessor.setSnarePocketEnv(snareEnv, snareDuckEligible ? scAmtAudio * 0.75f : 0.0f);
        panProcessor.setWidthAndDepth(audioSectionTargets ? audioSectionTargets->width : atomicTargetWidth.load(std::memory_order_relaxed),
                                      audioSectionTargets ? audioSectionTargets->depth : atomicTargetDepth.load(std::memory_order_relaxed));
        panProcessor.setAutoGainDb(appliedTargets.gainDb);
        const bool isBrkSec = (atomicDetectedSection.load(std::memory_order_relaxed) == static_cast<int>(aiautopan::MixSection::Breakdown));
        float effPanSmoothMs = isBrkSec ? std::max(smoothingMs, 180.0f) : smoothingMs;
        if (audioRole == aiautopan::InstrumentRole::PadFXRiser ||
            audioRole == aiautopan::InstrumentRole::StringsBrass ||
            audioRole == aiautopan::InstrumentRole::BackingVocals)
        {
            effPanSmoothMs = std::max(effPanSmoothMs, 210.0f);
        }
        else if (!isBrkSec && (audioRole == aiautopan::InstrumentRole::HiHatPerc || audioRole == aiautopan::InstrumentRole::PluckArp))
        {
            effPanSmoothMs = std::min(effPanSmoothMs, 85.0f);
        }
        panProcessor.setTargetPan(appliedTargets.pan, effPanSmoothMs);
        panProcessor.setBassMono(bassMono, bassMonoFreq);
        panProcessor.setMotion((pinnedTargets.mask & aiautopan::pinPan) != 0 ? 0.0f : effectiveMotion,
                               bpm, std::max(0.25f, beatsPerCycle), phaseOffset, hasPpq, ppq);
        panProcessor.setMonoCheck(monoCheck);
        panProcessor.setMix(mix);
        updateOutputLatency(limiterPreset);
        auto mainStereoOut = getBusBuffer(buffer, false, 0);
        panProcessor.process(mainStereoOut);
        const bool meterBypassed = aiBypass
            || (curRole != aiautopan::InstrumentRole::MasterBus
                && apvts.getRawParameterValue("levelPanOnly")->load(std::memory_order_relaxed) > 0.5f);
        atomicAiCompGrDb.store(meterBypassed ? 0.0f : panProcessor.getLastAiCompGrDb(),
                               std::memory_order_relaxed);
        const auto& applied24 = panProcessor.getFullBand24FilterDb();
        for (size_t band = 0; band < applied24.size(); ++band)
            atomicAppliedUnmask24Db[band].store(meterBypassed ? 0.0f : applied24[band],
                                                std::memory_order_relaxed);
        atomicSidechainGrDb.store(panProcessor.getSidechainGrDb(), std::memory_order_relaxed);

        // v45.0: Click-free Per-Track Remote Solo / Mute attenuation
        {
            const float targetGain = atomicAudibleBySoloMute.load(std::memory_order_relaxed) ? 1.0f : 0.0f;
            if (targetGain < 0.5f || soloMuteGainSmoothed < 0.999f)
            {
                const float smCoeff = std::clamp(1.0f - std::exp(-1.0f / (0.010f * static_cast<float>(std::max(8000.0, currentHostSampleRate)))), 0.0005f, 0.25f);
                float* oL = mainStereoOut.getWritePointer(0);
                float* oR = mainStereoOut.getWritePointer(1);
                for (int i = 0; i < numSamples; ++i)
                {
                    soloMuteGainSmoothed += smCoeff * (targetGain - soloMuteGainSmoothed);
                    oL[i] *= soloMuteGainSmoothed;
                    oR[i] *= soloMuteGainSmoothed;
                }
            }
        }

        atomicCurrentPan.store(panProcessor.getCurrentPan(), std::memory_order_relaxed);
        atomicSidechainGrDb.store(panProcessor.getSidechainGrDb(), std::memory_order_relaxed);

        // v43.0 / v44.0: Lock-Free Loudness-Matched Reference A/B Player (+ Auto Chorus/Drop Loop)
        const int refSlot = activeRefSlot.load(std::memory_order_acquire);
        const auto* refAudio = (refSlot >= 0) ? refAudioSlots[static_cast<size_t>(refSlot)].get() : nullptr;
        const bool wantRefListen = atomicListenRef.load(std::memory_order_relaxed) && (refAudio != nullptr) && refAudio->valid;
        if (wantRefListen || refCrossfadeGain > 0.0005f)
        {
            float* outL = mainStereoOut.getWritePointer(0);
            float* outR = mainStereoOut.getWritePointer(1);
            const float fadeStep = 1.0f / std::max(32.0f, static_cast<float>(currentHostSampleRate * 0.020));
            const float refGain = atomicRefMatchGainLin.load(std::memory_order_relaxed);
            const int refLen = (refAudio != nullptr && refAudio->valid) ? refAudio->stereoBuffer.getNumSamples() : 0;
            const bool loopChorus = atomicRefChorusLoopOnly.load(std::memory_order_relaxed);
            const int loopStart = (loopChorus && refAudio != nullptr && refAudio->chorusLoopEndSample > refAudio->chorusLoopStartSample + 256)
                ? refAudio->chorusLoopStartSample : 0;
            const int loopEnd = (loopChorus && refAudio != nullptr && refAudio->chorusLoopEndSample > loopStart + 256)
                ? std::min(refLen, refAudio->chorusLoopEndSample) : refLen;
            const int loopSpan = std::max(1, loopEnd - loopStart);

            const double rateRatio = (refAudio != nullptr && refAudio->valid) ? (refAudio->sampleRate / currentHostSampleRate) : 1.0;
            if (hostTimeInSamples >= 0 && loopSpan > 1)
                freeRunRefSamplePos = static_cast<double>(loopStart) + std::fmod(static_cast<double>(hostTimeInSamples) * rateRatio, static_cast<double>(loopSpan));

            const float* rBufL = (refLen > 1) ? refAudio->stereoBuffer.getReadPointer(0) : nullptr;
            const float* rBufR = (refLen > 1) ? refAudio->stereoBuffer.getReadPointer(1) : nullptr;
            for (int i = 0; i < numSamples; ++i)
            {
                refCrossfadeGain = wantRefListen
                    ? std::min(1.0f, refCrossfadeGain + fadeStep)
                    : std::max(0.0f, refCrossfadeGain - fadeStep);
                float rl = 0.0f, rr = 0.0f;
                if (refLen > 1 && rBufL != nullptr && rBufR != nullptr)
                {
                    if (freeRunRefSamplePos < static_cast<double>(loopStart) || freeRunRefSamplePos >= static_cast<double>(loopEnd))
                        freeRunRefSamplePos = static_cast<double>(loopStart);
                    const int i0 = std::clamp(static_cast<int>(freeRunRefSamplePos), 0, refLen - 1);
                    const int i1 = (i0 + 1 < loopEnd) ? (i0 + 1) : loopStart;
                    const float frac = static_cast<float>(freeRunRefSamplePos - std::floor(freeRunRefSamplePos));
                    rl = (rBufL[i0] + frac * (rBufL[i1] - rBufL[i0])) * refGain;
                    rr = (rBufR[i0] + frac * (rBufR[i1] - rBufR[i0])) * refGain;
                    freeRunRefSamplePos += rateRatio;
                    if (freeRunRefSamplePos >= static_cast<double>(loopEnd))
                        freeRunRefSamplePos = static_cast<double>(loopStart) + std::fmod(freeRunRefSamplePos - static_cast<double>(loopStart), static_cast<double>(loopSpan));
                }
                outL[i] += refCrossfadeGain * (rl - outL[i]);
                outR[i] += refCrossfadeGain * (rr - outR[i]);
            }
        }

        bool codecMixedThisBlock = false;
        if (codecAuditionAbort.exchange(false, std::memory_order_relaxed) || isNonRealtime())
        {
            stopCodecAudition();
            codecAuditionFade = 0.0f;
            codecAuditionFading.store(false, std::memory_order_release);
            if (codecAuditionGuardDirty)
            {
                truePeakLimiter.reset();
                samplePeakGuard.prepare(currentHostSampleRate);
            }
        }
        else
        {
            auto mode = codecAuditionMode.load(std::memory_order_acquire);
            if (mode != 0 && (!atomicMasterBusMode.load(std::memory_order_relaxed)
                              || wantRefListen || refCrossfadeGain > 0.0005f
                              || aiBypass || isPendingMasterPreviewActive()))
            {
                stopCodecAudition();
                mode = 0;
            }
            if (mode != 0 || codecAuditionFade > 0.0f)
            {
                const auto read = codecAuditionSource.readAudio();
                const auto* snapshot = read.get();
                const auto* source = snapshot != nullptr ? snapshot->source.get() : nullptr;
                if (source == nullptr || std::abs(source->sampleRate - currentHostSampleRate) > 0.5)
                {
                    stopCodecAudition();
                    codecAuditionFade = 0.0f;
                }
                else
                {
                    if (snapshot->generation != codecAuditionGeneration)
                    {
                        codecAuditionGeneration = snapshot->generation;
                        codecAuditionPosition = 0.0;
                        codecAuditionEncodedMix = mode == 2 ? 1.0f : 0.0f;
                        if (mode == 0)
                            codecAuditionFade = 0.0f;
                    }
                    auto* left = mainStereoOut.getWritePointer(0);
                    auto* right = mainStereoOut.getWritePointer(1);
                    const int length = source->original.getNumSamples();
                    const int seam = std::max(1, std::min(length / 2, static_cast<int>(currentHostSampleRate * 0.005)));
                    const float step = 1.0f / std::max(32.0f, static_cast<float>(currentHostSampleRate * 0.020));
                    for (int i = 0; i < numSamples; ++i)
                    {
                        codecAuditionFade = mode != 0 ? std::min(1.0f, codecAuditionFade + step)
                                                      : std::max(0.0f, codecAuditionFade - step);
                        codecMixedThisBlock = codecMixedThisBlock || codecAuditionFade > 0.0f;
                        codecAuditionEncodedMix = mode == 2 ? std::min(1.0f, codecAuditionEncodedMix + step)
                                                            : (mode == 1 ? std::max(0.0f, codecAuditionEncodedMix - step)
                                                                         : codecAuditionEncodedMix);
                        const int pos = static_cast<int>(codecAuditionPosition);
                        const float envelope = std::min(1.0f, std::min(static_cast<float>(pos) / seam,
                                                                      static_cast<float>(length - 1 - pos) / seam));
                        for (int channel = 0; channel < 2; ++channel)
                        {
                            const float original = source->original.getSample(channel, pos);
                            const float encoded = source->encoded.getSample(channel, pos);
                            const float preview = (mode == 3)
                                ? ((original - encoded) * envelope)
                                : ((original + codecAuditionEncodedMix * (encoded - original)) * envelope);
                            auto& output = channel == 0 ? left[i] : right[i];
                            output += codecAuditionFade * (preview - output);
                        }
                        codecAuditionGuardDirty = codecMixedThisBlock;
                        codecAuditionPosition += 1.0;
                        if (codecAuditionPosition >= length)
                            codecAuditionPosition = 0.0;
                    }
                }
                codecAuditionFading.store(codecAuditionFade > 0.0f, std::memory_order_release);
            }
        }
        const bool codecAuditionAudible = codecAuditionFade > 0.0f;
        const bool liveAbEligible = atomicMasterBusMode.load(std::memory_order_relaxed)
                                 && !isNonRealtime() && !wantRefListen && refCrossfadeGain <= 0.0005f
                                 && !codecAuditionAudible;
        if (liveAbEligible && liveAbLoudness.needsSettingsObservation())
        {
            uint64_t fingerprint = 14695981039346656037ull;
            for (const auto* parameter : getParameters())
            {
                const float value = parameter->getValue();
                uint32_t bits = 0;
                std::memcpy(&bits, &value, sizeof(bits));
                fingerprint = (fingerprint ^ bits) * 1099511628211ull;
            }
            liveAbLoudness.observeSettings(atomicAutoMixAbShowingPre.load(std::memory_order_relaxed), fingerprint);
        }
        liveAbLoudness.beforeGuards(mainStereoOut.getWritePointer(0), mainStereoOut.getWritePointer(1),
                                    numSamples, atomicAutoMixAbShowingPre.load(std::memory_order_relaxed), liveAbEligible);
        applyOutputGuards(mainStereoOut, limiterPreset);
        if (liveAbEligible)
            liveAbLoudness.afterGuards(mainStereoOut.getReadPointer(0), mainStereoOut.getReadPointer(1),
                                       numSamples, hostTimeInSamples, hasHostTimeInSamples);

        // v43.0: Post-DSP Official ITU-R BS.1770-4 12-tap 4-phase Output True-Peak (dBTP) Metering
        {
            if (atomicMasterBusMode.load(std::memory_order_relaxed)
                && !wantRefListen && refCrossfadeGain <= 0.0005f && !codecAuditionAudible)
                masterOutputAnalyzer.pushBlock(
                    mainStereoOut.getReadPointer(0),
                    mainStereoOut.getReadPointer(1),
                    numSamples);

            if (atomicResetOutTp.exchange(false, std::memory_order_relaxed))
            {
                outTpHistL.fill(0.0f);
                outTpHistR.fill(0.0f);
                atomicOutMaxTruePeakLin.store(0.0f, std::memory_order_relaxed);
            }
            const float* postL = mainStereoOut.getReadPointer(0);
            const float* postR = mainStereoOut.getReadPointer(1);
            float blkTp = 0.0f;
            for (int i = 0; i < numSamples; ++i)
            {
                for (size_t k = 0; k < 11; ++k)
                {
                    outTpHistL[k] = outTpHistL[k + 1];
                    outTpHistR[k] = outTpHistR[k + 1];
                }
                outTpHistL[11] = postL[i];
                outTpHistR[11] = postR[i];
                blkTp = std::max(blkTp, std::max(aiautopan::SpectralAnalyzer::ituTruePeak4x(outTpHistL),
                                                 aiautopan::SpectralAnalyzer::ituTruePeak4x(outTpHistR)));
            }
            atomicOutTruePeakLin.store(blkTp, std::memory_order_relaxed);
            float curMax = atomicOutMaxTruePeakLin.load(std::memory_order_relaxed);
            if (blkTp > curMax)
                atomicOutMaxTruePeakLin.store(blkTp, std::memory_order_relaxed);
        }

        // v45.0: Real-Time Lock-Free Processed WAV Recorder (Standalone)
        if (atomicStandaloneRecording.load(std::memory_order_relaxed) && !standaloneFilterWarmupBlock)
        {
            const juce::SpinLock::ScopedTryLockType tryLock(wavWriterLock);
            const bool wrote = !standaloneRecordingWriteFailed.load(std::memory_order_acquire)
                && tryLock.isLocked() && threadedWavWriter != nullptr
                && threadedWavWriter->write(mainStereoOut.getArrayOfReadPointers(), numSamples);
            if (!wrote && atomicStandaloneRecording.exchange(false, std::memory_order_acq_rel))
            {
                standaloneRecordingInterrupted.store(true, std::memory_order_release);
                standaloneRecorderNeedsClose.store(true, std::memory_order_release);
            }
        }
    }
}

const char* const* AIAutoPanAudioProcessor::getGlobalSyncParamIds(int& outCount) noexcept
{
    // Mix-wide conductor, engine architecture, protection, and monitoring switches/macros synchronized across all instances.
    static constexpr const char* kGlobalIds[] = {
        "genre", "spread", "unmaskAmount", "sidechainAmount", "phaseGuard",
        "studioVibe", "vocalClean", "inputGuard", "noteClashFix", "autoMixDoctor", "mixHeadroom",
        "spotlightRider", "proximityDeBoom", "masterMsEq",
        "vocalAutoStack", "subOnlySidechain", "intimacyCurve", "loudFinisher",
        "freezeMix", "lowEndLock", "autoEqPlacement", "antiOverlapGain", "autoWidthFit",
        "mixStyle", "mixIntent", "vocalForwardDb", "lowEndWeightDb", "sectionLevelStrength", "sectionLevelTolerance",
        "staticStageLock", "staticMixLocked", "studioRoom",
        "midSideUnmask", "monitorMode", "lufsTarget", "phaseAlign", "aiBypass", "monoCheck",
        "autoGainEnabled", "autoHpfEnabled", "limiterChar", "contrastSpace",
        "refMatchAmount", "sectionSceneMorph", "autoMixDynamic",
        "linearPhaseChannel", "lookaheadDynamics", "linearPhaseMaster", "headphoneCrossfeed"
    };
    outCount = static_cast<int>(sizeof(kGlobalIds) / sizeof(kGlobalIds[0]));
    return kGlobalIds;
}

void AIAutoPanAudioProcessor::initGlobalSyncBindings()
{
    if (gsCount > 0)
        return;
    int rawCount = 0;
    const char* const* ids = getGlobalSyncParamIds(rawCount);
    for (int i = 0; i < rawCount; ++i)
    {
        auto* p = apvts.getParameter(ids[i]);
        auto* raw = apvts.getRawParameterValue(ids[i]);
        if (p != nullptr && raw != nullptr && gsCount < aiautopan::kMaxGlobalParams)
        {
            const auto idx = static_cast<size_t>(gsCount);
            gsParams[idx] = p;
            gsRaw[idx] = raw;
            gsLastLocal[idx] = raw->load();
            ++gsCount;
        }
    }
}

void AIAutoPanAudioProcessor::refreshGlobalBaselineFromApvts() noexcept
{
    for (int i = 0; i < gsCount; ++i)
    {
        const auto idx = static_cast<size_t>(i);
        if (gsRaw[idx] != nullptr)
            gsLastLocal[idx] = gsRaw[idx]->load();
    }
    gsResync.store(false, std::memory_order_relaxed);
}

void AIAutoPanAudioProcessor::notifySiblingInstancesGlobalUpdate() noexcept
{
    std::lock_guard<std::mutex> regLk(gInstanceRegistryMutex);
    for (auto* inst : gLiveInstances)
        if (inst != nullptr && inst != this)
            inst->triggerAsyncUpdate();
}

void AIAutoPanAudioProcessor::parameterChanged(const juce::String&, float)
{
    if (suppressGlobalBroadcastDepth.load(std::memory_order_acquire) > 0)
        return;

    if (juce::MessageManager::existsAndIsCurrentThread())
    {
        if (syncGlobalParams())
            notifySiblingInstancesGlobalUpdate();
    }
    else
    {
        // Non-message threads (DAW sample-accurate automation) never lock shared memory; wake message loop lock-free.
        triggerAsyncUpdate();
    }
}

void AIAutoPanAudioProcessor::handleAsyncUpdate()
{
    if (syncGlobalParams())
        notifySiblingInstancesGlobalUpdate();
}

bool AIAutoPanAudioProcessor::syncGlobalParams()
{
    if (gsCount == 0)
        initGlobalSyncBindings();
    if (gsCount == 0)
        return false;

    std::array<float, aiautopan::kMaxGlobalParams> cur {};
    for (int i = 0; i < gsCount; ++i)
        cur[static_cast<size_t>(i)] = gsRaw[static_cast<size_t>(i)]->load();

    const bool needsResync = gsResync.exchange(false);
    if (needsResync && !gsFirstCall)
        for (int i = 0; i < gsCount; ++i)
            gsLastLocal[static_cast<size_t>(i)] = cur[static_cast<size_t>(i)]; // local/per-track changes: don't publish

    std::array<bool, aiautopan::kMaxGlobalParams> applyFlag {};
    bool publishedAny = false;
    if (!mixBus.exchangeGlobalParams(gsCount, cur.data(), gsLastLocal.data(), gsSeen.data(),
                                     gsApplyVal.data(), applyFlag.data(), gsFirstCall, &publishedAny))
    {
        if (needsResync)
            gsResync.store(true);
        return false;
    }
    gsFirstCall = false;

    ScopedGlobalSuppress suppress(*this, false);
    for (int i = 0; i < gsCount; ++i)
    {
        const auto idx = static_cast<size_t>(i);
        if (!applyFlag[idx])
            continue;
        auto* p = gsParams[idx];
        p->beginChangeGesture();
        p->setValueNotifyingHost(p->convertTo0to1(gsApplyVal[idx]));
        p->endChangeGesture();
        gsLastLocal[idx] = gsRaw[idx]->load(); // record snapped value so it is never echoed back
    }
    return publishedAny;
}

void AIAutoPanAudioProcessor::timerCallback()
{
    const uint64_t sectionRevision = sectionRestoreRevision.load(std::memory_order_acquire);
    const uint64_t sectionControlVersion = sectionControlRevision.load(std::memory_order_acquire);
    if (standaloneRecordingWriteFailed.load(std::memory_order_acquire)
        && atomicStandaloneRecording.exchange(false, std::memory_order_acq_rel))
    {
        standaloneRecordingInterrupted.store(true, std::memory_order_release);
        standaloneRecorderNeedsClose.store(true, std::memory_order_release);
    }
    if (standaloneRecorderNeedsClose.exchange(false, std::memory_order_acq_rel))
        stopStandaloneRecordWav();
    if (demoModeActive && (++demoCheckTickCounter >= 125))
    {
        demoCheckTickCounter = 0;
        const auto demoStatus = aiautopan::DemoTrialManager::checkAndUpdate();
        demoModeActive = demoStatus.demoModeActive;
        demoUnlockedByLicense = demoStatus.unlockedByLicense;
        atomicDemoExpired.store(demoStatus.expired, std::memory_order_relaxed);
        atomicDemoDaysRemaining.store(demoStatus.daysRemaining, std::memory_order_relaxed);
    }

    if (atomicDemoExpired.load(std::memory_order_relaxed))
    {
        mixBus.unregisterInstance(instanceId);
        std::lock_guard<std::mutex> lock(uiMutex);
        latestUIState.demoModeActive = true;
        latestUIState.demoExpired = true;
        latestUIState.demoDaysRemaining = 0;
        latestUIState.liveActivityLine = "14-DAY DEMO EXPIRED - AUDIO PROCESSING DISABLED";
        return;
    }

    if (syncGlobalParams())
        notifySiblingInstancesGlobalUpdate();

    const bool hasOpenEditor = (getActiveEditor() != nullptr);
    const bool urgentIpcSync = hasOpenEditor || learningActive || masterListeningActive
                            || atomicRecordAiToHost.load(std::memory_order_relaxed)
                            || reoptimizeRequested.load(std::memory_order_relaxed)
                            || autoFixBroadcastRequested.load(std::memory_order_relaxed)
                            || !hasCachedSolveState
                            || gsResync.load(std::memory_order_relaxed)
                            || atomicMasterBusMode.load(std::memory_order_relaxed);
    const uint32_t syncDiv = analysisSyncInterval(lastKnownLinkedCount,
        apvts.getRawParameterValue("economyAnalysis")->load(std::memory_order_relaxed) > 0.5f);
    bool runFullSyncThisTick = urgentIpcSync || ((++highTrackSyncTickDiv % syncDiv) == 0u);
    auto features = analyzer.getLatestFeatures();

    // v6.0: AI "Learn 4 Bars" full-loop spectral fingerprint averaging & lock
    if (learningActive)
    {
        if (features.isActive)
        {
            for (int b = 0; b < aiautopan::kNumFreqBands; ++b)
                learnAccum.bandEnergies[static_cast<size_t>(b)] += features.bandEnergies[static_cast<size_t>(b)];
            learnAccum.centroidNorm += features.centroidNorm;
            learnAccum.flatness += features.flatness;
            learnAccum.transientRatio += features.transientRatio;
            learnAccum.stereoCorrelation += features.stereoCorrelation;
            learnAccum.rmsLinear += features.rmsLinear;
            if (features.midiNote >= 0)
            {
                learnAccum.fundamentalHz = features.fundamentalHz;
                learnAccum.midiNote = features.midiNote;
            }
            ++learnSamplesCount;
        }
        if (--learnTicksRemaining <= 0)
        {
            learningActive = false;
            if (learnSamplesCount > 0)
            {
                const float inv = 1.0f / static_cast<float>(learnSamplesCount);
                learnedFeatures = features;
                for (int b = 0; b < aiautopan::kNumFreqBands; ++b)
                    learnedFeatures.bandEnergies[static_cast<size_t>(b)] = learnAccum.bandEnergies[static_cast<size_t>(b)] * inv;
                learnedFeatures.centroidNorm = learnAccum.centroidNorm * inv;
                learnedFeatures.flatness = learnAccum.flatness * inv;
                learnedFeatures.transientRatio = learnAccum.transientRatio * inv;
                learnedFeatures.stereoCorrelation = learnAccum.stereoCorrelation * inv;
                learnedFeatures.rmsLinear = learnAccum.rmsLinear * inv;
                learnedFeatures.rmsDb = 20.0f * std::log10(std::max(learnedFeatures.rmsLinear, 1e-6f));
                if (learnAccum.midiNote >= 0)
                {
                    learnedFeatures.fundamentalHz = learnAccum.fundamentalHz;
                    learnedFeatures.midiNote = learnAccum.midiNote;
                }
                learnedFeatures.isActive = true;
                learnedLocked = true;
                triggerMixReoptimize();
            }
        }
    }
    else if (learnedLocked)
    {
        // Keep live RMS/LUFS/resonance fresh while locking the learned 4-bar spectral & role fingerprint
        auto locked = learnedFeatures;
        locked.rmsLinear = features.rmsLinear;
        locked.rmsDb = features.rmsDb;
        locked.shortTermLufs = features.shortTermLufs;
        locked.maxTruePeakDbTp = features.maxTruePeakDbTp;
        locked.dynamicRangePlr = features.dynamicRangePlr;
        locked.spectralTiltDb = features.spectralTiltDb;
        locked.resonanceFreqHz = features.resonanceFreqHz;
        locked.resonanceSeverity = features.resonanceSeverity;
        locked.isActive = true;
        features = locked;
    }

    juce::String currentName;
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        currentName = trackName;
    }
    const std::string currentNameUtf8 = currentName.toStdString();
    const size_t temporalSlot = temporalRoleHistoryIndex;
    const float lowBandShare = features.bandEnergies[0] + features.bandEnergies[1];
    const bool lowActive = features.isActive && features.rmsDb > -65.0f && lowBandShare >= 0.35f;
    temporalLowActiveHistory[temporalSlot] = lowActive ? 1 : 0;
    temporalPulseHistory[temporalSlot] = lowActive ? features.lowPulseRatio : 0.0f;
    temporalRoleHistoryIndex = (temporalSlot + 1) % temporalLowActiveHistory.size();
    temporalRoleHistoryFrames = std::min(temporalRoleHistoryFrames + 1, temporalLowActiveHistory.size());
    int temporalPulseFrames = 0;
    float temporalPulseSum = 0.0f;
    for (size_t frame = 0; frame < temporalRoleHistoryFrames; ++frame)
    {
        if (temporalLowActiveHistory[frame] != 0 && temporalPulseHistory[frame] > 0.0f)
        {
            ++temporalPulseFrames;
            temporalPulseSum += temporalPulseHistory[frame];
        }
    }
    const auto temporalEvidence = aiautopan::makeTemporalRoleEvidence(
        temporalPulseFrames > 0 ? temporalPulseSum / static_cast<float>(temporalPulseFrames) : 0.0f,
        temporalPulseFrames);
    aiautopan::ClassificationResult classification;
    {
        std::lock_guard<std::mutex> roleLock(roleCorrectionMutex);
        classification = classifier.classify(features, currentNameUtf8, &temporalEvidence);
        onnxRoleClassifier.blendWithHeuristic(features, classification, 0.65f, currentNameUtf8);
        if (features.isActive && features.rmsDb > -50.0f)
        {
            lastRoleFeatures = aiautopan::InstrumentClassifier::extractFeatureVector(features);
            hasLastRoleFeatures = true;
        }
    }

    int genreIdx = static_cast<int>(apvts.getRawParameterValue("genre")->load());
    const int roleOverrideIdx = static_cast<int>(apvts.getRawParameterValue("roleOverride")->load());
    const int modeIdx = static_cast<int>(apvts.getRawParameterValue("mode")->load());
    float spread = apvts.getRawParameterValue("spread")->load() * 0.01f;
    const float centerAnchor = apvts.getRawParameterValue("centerAnchor")->load() * 0.01f;
    float unmaskAmount = apvts.getRawParameterValue("unmaskAmount")->load() * 0.01f;
    float sidechainAmount = apvts.getRawParameterValue("sidechainAmount")->load() * 0.01f;
    const float widthAmount = apvts.getRawParameterValue("widthAmount")->load() * 0.01f;
    const bool phaseGuard = apvts.getRawParameterValue("phaseGuard")->load() > 0.5f;
    const float depthAmount = apvts.getRawParameterValue("depthAmount")->load() * 0.01f;
    const float deHarshAmount = apvts.getRawParameterValue("deHarshAmount")->load() * 0.01f;
    const float transientAmount = apvts.getRawParameterValue("transientAmount")->load() * 0.01f;
    const float saturationAmount = apvts.getRawParameterValue("saturationAmount")->load() * 0.01f;
    const float delayAmount = apvts.getRawParameterValue("delayAmount")->load() * 0.01f;
    const float tightenAmount = apvts.getRawParameterValue("tightenAmount")->load() * 0.01f;
    const float deEssAmount = apvts.getRawParameterValue("deEssAmount")->load() * 0.01f;
    const float reverbAmount = apvts.getRawParameterValue("reverbAmount")->load() * 0.01f;
    const bool midSideUnmask = apvts.getRawParameterValue("midSideUnmask")->load() > 0.5f;
    const bool autoHpfEnabled = apvts.getRawParameterValue("autoHpfEnabled")->load() > 0.5f;
    const float airLift = apvts.getRawParameterValue("airLift")->load() * 0.01f;
    const bool vocalRider = apvts.getRawParameterValue("vocalRider")->load() > 0.5f;
    const float mudVacuum = apvts.getRawParameterValue("mudVacuum")->load() * 0.01f;
    const float parallelPunch = apvts.getRawParameterValue("parallelPunch")->load() * 0.01f;
    const bool clipGuard = true;
    const bool contrastSpace = apvts.getRawParameterValue("contrastSpace")->load() > 0.5f;
    const bool stemRemix = apvts.getRawParameterValue("stemRemix")->load() > 0.5f;
    const float aiEqAmount = apvts.getRawParameterValue("aiEqAmount")->load() * 0.01f;
    const float aiCompAmount = apvts.getRawParameterValue("aiCompAmount")->load() * 0.01f;
    const bool analogStyleUi = (static_cast<int>(apvts.getRawParameterValue("mixStyle")->load()) == 1);
    const int studioFlavorIdx = static_cast<int>(apvts.getRawParameterValue("studioFlavor")->load());
    int studioVibeIdx = static_cast<int>(apvts.getRawParameterValue("studioVibe")->load());
    const int mixIntentIdx = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("mixIntent")->load()), 0, 5);
    const float studioCleaner = apvts.getRawParameterValue("studioCleaner")->load() * 0.01f;
    const bool vocalClean = apvts.getRawParameterValue("vocalClean")->load() > 0.5f;
    const bool inputGuard = apvts.getRawParameterValue("inputGuard")->load() > 0.5f;
    const bool noteClashFix = apvts.getRawParameterValue("noteClashFix")->load() > 0.5f;
    const bool autoMixDoctor = apvts.getRawParameterValue("autoMixDoctor")->load() > 0.5f;
    const bool mixHeadroom = apvts.getRawParameterValue("mixHeadroom")->load() > 0.5f;
    const bool spotlightRider = apvts.getRawParameterValue("spotlightRider")->load() > 0.5f;
    const bool proximityDeBoom = apvts.getRawParameterValue("proximityDeBoom")->load() > 0.5f;
    const bool masterMsEq = apvts.getRawParameterValue("masterMsEq")->load() > 0.5f;
    const bool vocalAutoStack = apvts.getRawParameterValue("vocalAutoStack")->load() > 0.5f;
    const bool subOnlySidechain = apvts.getRawParameterValue("subOnlySidechain")->load() > 0.5f;
    const bool intimacyCurve = apvts.getRawParameterValue("intimacyCurve")->load() > 0.5f;
    const int trackPriorityIdx = static_cast<int>(apvts.getRawParameterValue("trackPriority")->load());
    const bool staticStageLock = apvts.getRawParameterValue("staticStageLock")->load() > 0.5f;
    const bool freezeMix = apvts.getRawParameterValue("freezeMix")->load() > 0.5f;
    const bool staticMixLocked = apvts.getRawParameterValue("staticMixLocked")->load() > 0.5f;
    const bool lowEndLock = apvts.getRawParameterValue("lowEndLock")->load() > 0.5f;
    int studioRoomIdx = static_cast<int>(apvts.getRawParameterValue("studioRoom")->load());
    const int monitorMode = static_cast<int>(apvts.getRawParameterValue("monitorMode")->load());
    const int lufsTargetIdx = static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load());
    const bool phaseAlign = apvts.getRawParameterValue("phaseAlign")->load() > 0.5f;
    const bool aiBypass = apvts.getRawParameterValue("aiBypass")->load() > 0.5f;
    const bool sectionDynamics = false;
    const bool autoGainEnabled = apvts.getRawParameterValue("autoGainEnabled")->load() > 0.5f;
    const float manualPan = apvts.getRawParameterValue("manualPan")->load();
    const bool monoCheck = apvts.getRawParameterValue("monoCheck")->load() > 0.5f;

    aiautopan::InstrumentRole effectiveRole = classification.role;
    float effectiveConf = classification.confidence;
    if (roleOverrideIdx > 0 && roleOverrideIdx <= static_cast<int>(aiautopan::InstrumentRole::Count))
    {
        effectiveRole = static_cast<aiautopan::InstrumentRole>(roleOverrideIdx - 1);
        effectiveConf = 1.0f;
    }

    const bool isMaster = (effectiveRole == aiautopan::InstrumentRole::MasterBus);
    if (isMaster != lastOutputMeterMasterMode)
    {
        lastOutputMeterMasterMode = isMaster;
        if (isMaster)
        {
            masterOutputAnalyzer.resetIntegratedAndTruePeak();
            atomicResetOutTp.store(true, std::memory_order_relaxed);
        }
    }
    atomicMasterBusMode.store(isMaster, std::memory_order_relaxed);
    if (isMaster && !runFullSyncThisTick)
        runFullSyncThisTick = true;

    if (isMaster)
        mixBus.publishMasterConductor(genreIdx, spread, unmaskAmount, sidechainAmount, studioVibeIdx, studioRoomIdx);

    const auto& roleProf = aiautopan::getRoleProfile(effectiveRole);
    atomicRoleMotionScale.store(roleProf.motionScale, std::memory_order_relaxed);
    atomicEffectiveRole.store(static_cast<int>(effectiveRole), std::memory_order_relaxed);

    const bool isLocked = (modeIdx == static_cast<int>(OperatingMode::AILock) ||
                           modeIdx == static_cast<int>(OperatingMode::Manual));
    const bool isManualMode = (modeIdx == static_cast<int>(OperatingMode::Manual));

    const float curPan = atomicCurrentPan.load(std::memory_order_relaxed);
    const float prevTarget = atomicTargetPan.load(std::memory_order_relaxed);

    aiautopan::MixTrackSnapshot selfSnap;
    selfSnap.instanceId = instanceId;
    selfSnap.trackName = currentNameUtf8;
    selfSnap.bandEnergies = features.bandEnergies;
    selfSnap.bands24 = features.bands24;
    selfSnap.rmsLinear = features.rmsLinear;
    selfSnap.rmsDb = features.rmsDb;
    selfSnap.centroidNorm = features.centroidNorm;
    selfSnap.flatness = features.flatness;
    selfSnap.transientRatio = features.transientRatio;
    selfSnap.stereoCorrelation = features.stereoCorrelation;
    selfSnap.band3Corr = features.band3Corr;
    selfSnap.resonanceFreqHz = features.resonanceFreqHz;
    selfSnap.resonanceSeverity = features.resonanceSeverity;
    selfSnap.fundamentalHz = features.fundamentalHz;
    selfSnap.midiNote = features.midiNote;
    selfSnap.lowBandPhaseSign = features.lowBandPhaseSign;
    selfSnap.shortTermLufs = features.shortTermLufs;
    selfSnap.integratedLufs = features.integratedLufs;
    selfSnap.loudnessRangeLu = features.loudnessRangeLu;
    selfSnap.maxTruePeakDbTp = features.maxTruePeakDbTp;
    selfSnap.analysisPeakDbTp = analyzer.getAnalysisPeakDb(selfSnap.analysisPeakEpoch);
    selfSnap.dynamicRangePlr = features.dynamicRangePlr;
    selfSnap.spectralTiltDb = features.spectralTiltDb;
    selfSnap.role = effectiveRole;
    selfSnap.roleConfidence = effectiveConf;
    const bool lpOnly = (apvts.getRawParameterValue("levelPanOnly")->load() > 0.5f) && !isMaster;
    selfSnap.currentPan = aiBypass ? 0.0f : ((modeIdx == static_cast<int>(OperatingMode::Manual)) ? manualPan : curPan);
    selfSnap.targetPan = aiBypass ? 0.0f : ((modeIdx == static_cast<int>(OperatingMode::Manual)) ? manualPan : prevTarget);
    const bool skipProcessing = aiBypass || lpOnly;
    selfSnap.currentDepth = skipProcessing ? 0.0f : atomicTargetDepth.load(std::memory_order_relaxed);
    selfSnap.currentWidth = skipProcessing ? 1.0f : atomicTargetWidth.load(std::memory_order_relaxed);
    selfSnap.autoGainDb = aiBypass ? 0.0f : atomicAutoGainDb.load(std::memory_order_relaxed);
    selfSnap.isActive = features.isActive;
    selfSnap.isLocked = isLocked;
    selfSnap.phaseGuardActive = skipProcessing ? false : atomicPhaseGuardActive.load(std::memory_order_relaxed);
    selfSnap.userPriority = trackPriorityIdx;
    selfSnap.soloActive = atomicLocalSolo.load(std::memory_order_relaxed);
    selfSnap.muteActive = atomicLocalMute.load(std::memory_order_relaxed);
    for (int k = 0; k < 64; ++k)
        selfSnap.kickSubWaveform[static_cast<size_t>(k)] = atomicLocalKickWave[static_cast<size_t>(k)].load(std::memory_order_relaxed);
    selfSnap.kickWaveSampleRate = static_cast<float>(std::max(8000.0, currentHostSampleRate) * 0.25);
    selfSnap.aiBypassed = aiBypass;
    selfSnap.operatingMode = modeIdx;
    selfSnap.consoleFlavor = atomicStudioFlavor.load(std::memory_order_relaxed);
    selfSnap.bassMonoEnabled = !skipProcessing && (apvts.getRawParameterValue("bassMonoEnabled")->load() > 0.5f);
    selfSnap.subOnlySc = (!isMaster) && !skipProcessing && atomicSubOnlySidechain.load(std::memory_order_relaxed);
    selfSnap.phaseInverted = (!isMaster) && !skipProcessing && atomicPhaseInvert.load(std::memory_order_relaxed);
    selfSnap.mixPct = (isMaster && !analogStyleUi) ? 100.0f : apvts.getRawParameterValue("mix")->load();
    selfSnap.levelPanOnly = lpOnly;
    if (!skipProcessing)
    {
        selfSnap.hpfHz = atomicAutoHpfHz.load(std::memory_order_relaxed);
        selfSnap.buildupHpfHz = atomicBuildupHpfHz.load(std::memory_order_relaxed);
        selfSnap.bassMonoHz = apvts.getRawParameterValue("bassMonoFreq")->load();
        selfSnap.phaseDelayMs = isMaster ? 0.0f : atomicPhaseDelayMs.load(std::memory_order_relaxed);
        selfSnap.sidechainGrDb = atomicSidechainGrDb.load(std::memory_order_relaxed);
        selfSnap.compGrDb = atomicAiCompGrDb.load(std::memory_order_relaxed);
        {
            float bestDip = 0.0f;
            float bestHz = 0.0f;
            for (size_t sIdx = 0; sIdx < static_cast<size_t>(aiautopan::kNumBands24); ++sIdx)
            {
                const float d = atomicAppliedUnmask24Db[sIdx].load(std::memory_order_relaxed);
                if (d < bestDip)
                {
                    bestDip = d;
                    bestHz = aiautopan::kBand24CenterHz[sIdx];
                }
            }
            selfSnap.surgicalDipDb = bestDip;
            selfSnap.surgicalDipHz = bestHz;
        }
        {
            static constexpr std::array<float, 4> kUnmask4Freqs = { 120.0f, 360.0f, 1800.0f, 4500.0f };
            float bestU4 = 0.0f;
            float bestU4Hz = 0.0f;
            for (size_t u = 0; u < 4; ++u)
            {
                const float d = atomicUnmaskEq4Db[u].load(std::memory_order_relaxed);
                if (d < bestU4)
                {
                    bestU4 = d;
                    bestU4Hz = kUnmask4Freqs[u];
                }
            }
            selfSnap.unmaskMaxCutDb = bestU4;
            selfSnap.unmaskMaxCutHz = bestU4Hz;
        }
        selfSnap.mudDipDb = atomicMudDipDb.load(std::memory_order_relaxed);
        selfSnap.inputTrimDb = atomicInputAutoTrimDb.load(std::memory_order_relaxed);
        selfSnap.deHarshDb = atomicResDipDb.load(std::memory_order_relaxed);
        selfSnap.deEssPct = atomicDeEss.load(std::memory_order_relaxed) * 100.0f;
        for (size_t k = 0; k < 6; ++k)
            selfSnap.eq6Db[k] = atomicAiEq6Db[k].load(std::memory_order_relaxed);
        selfSnap.airLiftDb = atomicAirLiftDb.load(std::memory_order_relaxed);
        selfSnap.ottPct = atomicOtt.load(std::memory_order_relaxed) * 100.0f;
        selfSnap.satPct = atomicSatDrive.load(std::memory_order_relaxed) * 100.0f;
        selfSnap.reverbPct = isMaster ? 0.0f : (atomicHallVerbMix.load(std::memory_order_relaxed) * 100.0f);
        selfSnap.delayPct = isMaster ? 0.0f : (atomicDelayMix.load(std::memory_order_relaxed) * 100.0f);
        selfSnap.doublerPct = isMaster ? 0.0f : (atomicDoublerMix.load(std::memory_order_relaxed) * 100.0f);
        selfSnap.vocalRiderDb = atomicVocalRiderDb.load(std::memory_order_relaxed);
        selfSnap.subBoostPct = atomicSubBoost.load(std::memory_order_relaxed) * 100.0f;
        selfSnap.punchPct = atomicTransientDrive.load(std::memory_order_relaxed) * 100.0f;
        selfSnap.cleanerPct = atomicCleanerAmt.load(std::memory_order_relaxed) * 100.0f;
        selfSnap.noteClashNotchDb = atomicNoteClashNotchDb.load(std::memory_order_relaxed);
        selfSnap.noteClashHz = atomicNoteClashHz.load(std::memory_order_relaxed);
        selfSnap.masterMidCutDb = isMaster ? atomicMasterMidCutDb.load(std::memory_order_relaxed) : 0.0f;
        selfSnap.masterSideAirDb = isMaster ? atomicMasterSideAirDb.load(std::memory_order_relaxed) : 0.0f;
        selfSnap.masterMakeupDb = isMaster ? std::clamp(atomicMasterMakeupDb.load(std::memory_order_relaxed), -5.0f, 5.5f) : 0.0f;
        const bool chLinOn = (!isMaster) && (apvts.getRawParameterValue("linearPhaseChannel")->load() > 0.5f);
        const bool chLaOn = (!isMaster) && (apvts.getRawParameterValue("lookaheadDynamics")->load() > 0.5f);
        const bool extScOn = atomicExtSidechainActive.load(std::memory_order_relaxed);
        selfSnap.channelFeaturesMask = static_cast<uint8_t>((chLinOn ? 1u : 0u) | (chLaOn ? 2u : 0u) | (extScOn ? 4u : 0u));
    }
    if (blocksIncomingMasterDirectives())
        selfSnap.channelFeaturesMask |= aiautopan::kTrackBlocksMasterDirectives;
    if (getDirectiveTargetLimitPreset() != 0)
        selfSnap.channelFeaturesMask |= aiautopan::kTrackLimitsDirectiveTargets;
    if (getDirectiveTargetExclusions() != 0)
        selfSnap.channelFeaturesMask |= aiautopan::kTrackExcludesDirectiveTargets;
    if (getLiveTargetPins() != 0)
        selfSnap.channelFeaturesMask |= aiautopan::kTrackPinsLiveTargets;
    if (roleOverrideIdx > 0 && roleOverrideIdx <= static_cast<int>(aiautopan::InstrumentRole::Count))
        selfSnap.channelFeaturesMask |= aiautopan::kTrackManualRole;
    selfSnap.directiveLimitPreset = static_cast<uint8_t>(getDirectiveTargetLimitPreset());
    selfSnap.directiveExclusions = getDirectiveTargetExclusions();
    selfSnap.liveTargetPins = getLiveTargetPins();

    std::vector<aiautopan::MixTrackSnapshot> allTracks;
    aiautopan::MasterConductorState masterState;
    bool reqReopt = false;
    bool reqAutoFix = false;
    bool epochTriggered = false;

    if (runFullSyncThisTick)
    {
        reqReopt = reoptimizeRequested.exchange(false, std::memory_order_acq_rel);
        reqAutoFix = autoFixBroadcastRequested.exchange(false, std::memory_order_acq_rel);
        uint32_t busEpoch = lastSeenEpoch;
        uint32_t busAutoFixEpoch = lastSeenAutoFixEpoch;
        bool syncSucceeded = false;
        allTracks = mixBus.syncAndSnapshot(selfSnap, reqReopt, reqAutoFix, busEpoch, busAutoFixEpoch,
                                          masterState, &syncSucceeded);
        if (!syncSucceeded)
        {
            if (reqReopt)
                reoptimizeRequested.store(true, std::memory_order_release);
            if (reqAutoFix)
                autoFixBroadcastRequested.store(true, std::memory_order_release);
            allTracks = cachedAllTracks;
            masterState = cachedMasterState;
        }
        else
        {
        epochTriggered = (busEpoch != lastSeenEpoch);
        lastSeenEpoch = busEpoch;
        lastKnownLinkedCount = static_cast<int>(allTracks.size());
        cachedAllTracks = allTracks;
        cachedMasterState = masterState;
        if (masterState.analysisPeakEpoch != 0
            && masterState.analysisPeakEpoch != lastSeenAnalysisPeakEpoch)
        {
            lastSeenAnalysisPeakEpoch = masterState.analysisPeakEpoch;
            analyzer.startAnalysisPeakCapture(lastSeenAnalysisPeakEpoch);
        }
        if (masterState.sectionTimelineEpoch != 0
            && masterState.sectionTimelineEpoch != lastSeenSectionTimelineEpoch)
        {
            const bool validTimeline = aiautopan::isValidSectionTimeline(masterState.sectionTimeline);
            {
                std::lock_guard<std::mutex> lk(sectionTimelineMutex);
                sectionTimeline = validTimeline ? masterState.sectionTimeline : aiautopan::SectionTimeline {};
                lastSeenSectionTimelineEpoch = masterState.sectionTimelineEpoch;
            }
            {
                const std::lock_guard<std::mutex> lock(sectionRenderPublishMutex);
                sectionControlRevision.fetch_add(1, std::memory_order_release);
                sectionRenderSource.publish({});
                currentSectionRenderSnapshot.reset();
                sectionRenderReady.store(false, std::memory_order_release);
            }
            pendingSectionTimelineReceiptEpoch = masterState.sectionTimelineEpoch;
            pendingSectionTimelineReceipt = !validTimeline ? aiautopan::SectionTimelineReceipt::Invalid
                : masterState.sectionTimeline.enabled ? aiautopan::SectionTimelineReceipt::Prepared
                                                      : aiautopan::SectionTimelineReceipt::Disabled;
            invalidSectionTimelineState.store(!validTimeline, std::memory_order_relaxed);
            updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
        }

        if (!epochBaselineCaptured)
        {
            epochBaselineCaptured = true;
            lastSeenAutoFixEpoch = busAutoFixEpoch;
            lastSeenMixRecallEpoch = masterState.mixRecallEpoch;
            lastSeenDirectiveEpoch = masterState.directiveEpoch;
            lastSeenUndoEpoch = masterState.undoEpoch;
            lastSeenRedoEpoch = masterState.redoEpoch;
            lastSeenProposalHistoryEpoch = masterState.proposalHistoryEpoch;
            lastSeenAutoMixAbEpoch = masterState.autoMixAbEpoch;
            lastSeenRemoteCmdSeq = masterState.myRemoteCmd.commandSeq;
        }

        if (pendingHistoryReceiptEpoch != 0
            && mixBus.acknowledgeHistory(pendingHistoryReceiptEpoch, instanceId, pendingHistoryReceipt))
            pendingHistoryReceiptEpoch = 0;
        if (pendingProposalHistoryReceiptEpoch != 0
            && mixBus.acknowledgeProposalHistory(pendingProposalHistoryReceiptEpoch, instanceId,
                                                  pendingProposalHistoryReceipt))
            pendingProposalHistoryReceiptEpoch = 0;

        if (masterState.proposalHistoryEpoch != lastSeenProposalHistoryEpoch)
        {
            lastSeenProposalHistoryEpoch = masterState.proposalHistoryEpoch;
            if (masterState.proposalHistoryTargeted)
            {
                const auto result = masterState.directiveEpoch != masterState.proposalHistoryDirectiveEpoch
                    ? ProposalUndoResult::NoProposal
                    : (masterState.proposalHistoryRedo
                        ? redoLastReceivedProposal(masterState.proposalHistoryDirectiveEpoch)
                        : undoLastReceivedProposal(masterState.proposalHistoryDirectiveEpoch));
                pendingProposalHistoryReceipt = result == ProposalUndoResult::Restored
                    ? aiautopan::ProposalHistoryReceipt::Restored
                    : result == ProposalUndoResult::Changed ? aiautopan::ProposalHistoryReceipt::Changed
                                                             : aiautopan::ProposalHistoryReceipt::NoProposal;
                pendingProposalHistoryReceiptEpoch = masterState.proposalHistoryEpoch;
                if (mixBus.acknowledgeProposalHistory(pendingProposalHistoryReceiptEpoch, instanceId,
                                                      pendingProposalHistoryReceipt))
                    pendingProposalHistoryReceiptEpoch = 0;
            }
        }

        if (masterState.undoEpoch != lastSeenUndoEpoch)
        {
            lastSeenUndoEpoch = masterState.undoEpoch;
            if (masterState.historyTargeted && !masterState.historyRedo)
                acknowledgeHistory(masterState.historyEpoch, performLocalUndo()
                    ? aiautopan::HistoryReceipt::Restored : aiautopan::HistoryReceipt::NoSnapshot);
        }
        if (masterState.redoEpoch != lastSeenRedoEpoch)
        {
            lastSeenRedoEpoch = masterState.redoEpoch;
            if (masterState.historyTargeted && masterState.historyRedo)
                acknowledgeHistory(masterState.historyEpoch, performLocalRedo()
                    ? aiautopan::HistoryReceipt::Restored : aiautopan::HistoryReceipt::NoSnapshot);
        }

        // v50.0: Synchronized Pre- vs Post-AutoMix Loudness-Matched A/B Audition across all linked tracks
        if (masterState.autoMixAbEpoch != lastSeenAutoMixAbEpoch)
        {
            lastSeenAutoMixAbEpoch = masterState.autoMixAbEpoch;
            if ((isMaster || !blocksSyncedAutoMixAb())
                && hasAutoMixAbSnapshots && autoMixAbShowingPre != masterState.autoMixAbShowPre)
            {
                autoMixAbShowingPre = masterState.autoMixAbShowPre;
                atomicAutoMixAbShowingPre.store(autoMixAbShowingPre, std::memory_order_relaxed);
                const auto& targetTree = autoMixAbShowingPre ? autoMixPreTree : autoMixPostTree;
                if (targetTree.isValid())
                {
                    ScopedGlobalSuppress suppress(*this, true);
                    gsResync.store(true);
                    apvts.replaceState(targetTree.createCopy());
                    restoreSolvedMixStateFromTree(targetTree);
                    gsResync.store(true);
                    triggerMixReoptimize();
                }
            }
            else if (isMaster)
            {
                autoMixAbShowingPre = masterState.autoMixAbShowPre;
                atomicAutoMixAbShowingPre.store(autoMixAbShowingPre, std::memory_order_relaxed);
            }
        }

        // v42.0: Remote Per-Track Mixer command targeted at THIS channel
        if (masterState.myRemoteCmd.valid != 0 &&
            masterState.myRemoteCmd.targetInstanceId == instanceId &&
            masterState.myRemoteCmd.commandSeq != lastSeenRemoteCmdSeq)
        {
            lastSeenRemoteCmdSeq = masterState.myRemoteCmd.commandSeq;
            applyRemoteTrackCommand(masterState.myRemoteCmd);
        }

        // If another linked DAW channel clicked Auto-Fix, apply Auto-Fix locally too (unless track is Manual-locked!)
        if (busAutoFixEpoch != lastSeenAutoFixEpoch && !reqAutoFix)
        {
            lastSeenAutoFixEpoch = busAutoFixEpoch;
            if (!isManualMode)
                applyLocalAutoFix();
        }

        // v9.0: If a Global Full-Mix Snapshot was recalled on another instance, sync global mix parameters (unless Manual-locked!)
        if (masterState.mixRecallEpoch != lastSeenMixRecallEpoch)
        {
            lastSeenMixRecallEpoch = masterState.mixRecallEpoch;
            if (!isManualMode)
            {
                ScopedGlobalSuppress suppress(*this, true);
                auto syncP = [&](const char* id, float val) {
                    if (auto* p = apvts.getParameter(id))
                        p->setValueNotifyingHost(p->convertTo0to1(val));
                };
                syncP("genre", static_cast<float>(masterState.globalGenre));
                syncP("spread", masterState.globalSpread * 100.0f);
                syncP("unmaskAmount", masterState.globalUnmask * 100.0f);
                syncP("sidechainAmount", masterState.globalSidechain * 100.0f);
                syncP("depthAmount", masterState.recallDepth);
                syncP("widthAmount", masterState.recallWidth);
                syncP("deHarshAmount", masterState.recallDeHarsh);
            }
        }

        if (pendingDirectiveReceiptEpoch != 0
            && mixBus.acknowledgeDirective(pendingDirectiveReceiptEpoch, instanceId, pendingDirectiveReceipt))
            pendingDirectiveReceiptEpoch = 0;

        if (masterState.directiveEpoch != lastSeenDirectiveEpoch)
        {
            lastSeenDirectiveEpoch = masterState.directiveEpoch;
            if (masterState.myDirective.valid != 0 && masterState.myDirective.targetInstanceId == instanceId)
            {
                pendingDirectiveReceipt = isMaster ? aiautopan::DirectiveReceipt::Blocked
                    : applyMasterDirectiveWithUndoGuard(masterState.myDirective, masterState.directiveEpoch);
                pendingDirectiveReceiptEpoch = masterState.directiveEpoch;
                if (mixBus.acknowledgeDirective(pendingDirectiveReceiptEpoch, instanceId, pendingDirectiveReceipt))
                    pendingDirectiveReceiptEpoch = 0;
            }
        }
        }
    }
    else
    {
        allTracks = cachedAllTracks;
        masterState = cachedMasterState;
    }

    // If a Master Bus Conductor is active, non-master channels inherit its global Genre, Vibe & Mix scaling (unless Manual-locked!)
    if (!isMaster && !isManualMode && masterState.masterActive)
    {
        genreIdx = masterState.globalGenre;
        if (masterState.globalStudioVibe > 0)
            studioVibeIdx = masterState.globalStudioVibe;
        studioRoomIdx = masterState.globalStudioRoom;
        spread = 0.5f * (spread + masterState.globalSpread);
        unmaskAmount = 0.5f * (unmaskAmount + masterState.globalUnmask);
        sidechainAmount = 0.5f * (sidechainAmount + masterState.globalSidechain);
    }

    aiautopan::SolverSettings solverSettings;
    solverSettings.genre = static_cast<aiautopan::GenreProfile>(genreIdx);
    solverSettings.spread = spread;
    solverSettings.centerAnchor = centerAnchor;
    solverSettings.unmaskAmount = unmaskAmount;
    solverSettings.widthAmount = widthAmount;
    solverSettings.depthAmount = depthAmount;
    solverSettings.sidechainAmount = sidechainAmount;
    solverSettings.autoGainAmount = autoGainEnabled ? 0.85f : 0.0f;
    solverSettings.deHarshAmount = deHarshAmount;
    solverSettings.transientAmount = transientAmount;
    solverSettings.saturationAmount = saturationAmount;
    solverSettings.delayAmount = delayAmount;
    solverSettings.tightenAmount = tightenAmount;
    solverSettings.deEssAmount = deEssAmount;
    solverSettings.ottAmount = 0.0f;
    solverSettings.reverbAmount = reverbAmount;
    solverSettings.midSideUnmaskEnabled = midSideUnmask;
    solverSettings.autoHpfEnabled = autoHpfEnabled;
    solverSettings.subEnhanceAmount = 0.0f;
    solverSettings.airLiftAmount = airLift;
    solverSettings.vocalRiderEnabled = vocalRider;
    solverSettings.groovePumpMode = aiautopan::GroovePumpMode::Off;
    solverSettings.aiPolishMacro = analogStyleUi ? 0.85f : 0.80f;
    solverSettings.mudVacuumAmount = mudVacuum;
    solverSettings.parallelPunchAmount = parallelPunch;
    solverSettings.doublerAmount = 0.0f;
    solverSettings.clipGuardEnabled = clipGuard;
    solverSettings.contrastSpaceEnabled = contrastSpace;
    solverSettings.buildupFilterEnabled = false;
    solverSettings.stemRemixEnabled = stemRemix && !atomicLinkedMultiTrack.load(std::memory_order_relaxed);
    solverSettings.aiEqAmount = aiEqAmount;
    solverSettings.aiCompAmount = aiCompAmount;
    solverSettings.studioFinishAmount = analogStyleUi ? 0.65f : 0.25f;
    solverSettings.studioFlavor = static_cast<aiautopan::StudioConsoleFlavor>(studioFlavorIdx);
    solverSettings.studioVibe = static_cast<aiautopan::StudioVibe>(studioVibeIdx);
    solverSettings.studioCleanerAmount = studioCleaner;
    solverSettings.vocalCleanEnabled = vocalClean;
    solverSettings.inputGuardEnabled = inputGuard;
    solverSettings.noteClashFixEnabled = noteClashFix;
    solverSettings.mixHeadroomEnabled = mixHeadroom;
    solverSettings.spotlightRiderEnabled = spotlightRider;
    solverSettings.callResponseEnabled = false;
    solverSettings.mixAnalogConsoleMode = analogStyleUi;
    solverSettings.bpm = std::clamp(atomicHostBpm.load(std::memory_order_relaxed), 60.0, 200.0);
    solverSettings.proCleanMixEnabled = !analogStyleUi;
    solverSettings.vocalForwardDb = apvts.getRawParameterValue("vocalForwardDb")->load();
    solverSettings.lowEndWeightDb = apvts.getRawParameterValue("lowEndWeightDb")->load();
    solverSettings.sectionLevelStrength = std::clamp(apvts.getRawParameterValue("sectionLevelStrength")->load() * 0.01f, 0.0f, 1.5f);
    solverSettings.sectionLevelToleranceDb = std::clamp(apvts.getRawParameterValue("sectionLevelTolerance")->load(), 0.0f, 6.0f);
    solverSettings.proximityDeBoomEnabled = proximityDeBoom;
    solverSettings.masterMsEqEnabled = masterMsEq;
    solverSettings.deadAirMuterEnabled = false;
    solverSettings.vocalAutoStackEnabled = vocalAutoStack;
    solverSettings.subOnlySidechainEnabled = subOnlySidechain;
    solverSettings.haasPhaseFixEnabled = false;
    solverSettings.intimacyCurveEnabled = intimacyCurve;
    solverSettings.staticStageLockEnabled = staticStageLock;
    solverSettings.lowEndLockEnabled = lowEndLock;
    solverSettings.autoEqPlacementEnabled = apvts.getRawParameterValue("autoEqPlacement")->load() > 0.5f;
    solverSettings.antiOverlapGainEnabled = apvts.getRawParameterValue("antiOverlapGain")->load() > 0.5f;
    solverSettings.autoWidthFitEnabled = apvts.getRawParameterValue("autoWidthFit")->load() > 0.5f;
    solverSettings.psychoSpaceEnabled = false;
    solverSettings.mixIntent = mixIntentIdx;
    solverSettings.masterCharacter = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("autoMasterCharacter")->load()), 0, 2);
    solverSettings.naturalUnmaskEnabled = true;
    solverSettings.loudnessTarget = static_cast<aiautopan::LoudnessTarget>(lufsTargetIdx);
    solverSettings.phaseAlignEnabled = phaseAlign;
    solverSettings.sectionDynamicsEnabled = sectionDynamics;
    solverSettings.phaseGuardEnabled = phaseGuard;
    solverSettings.forceReoptimize = reqReopt || epochTriggered;
    solverSettings.hasReferenceTarget = masterState.refLoaded;
    solverSettings.refBands = masterState.refBands;
    solverSettings.refBands24 = masterState.refBands24;
    solverSettings.refMatchAmount = apvts.getRawParameterValue("refMatchAmount")->load() * 0.01f;
    solverSettings.refStereoWidth = masterState.refStereoWidth;
    solverSettings.refLufs = masterState.refLufs;
    solverSettings.refPlr = masterState.refPlr;

    aiautopan::SolverOutput solverOut;
    if (runFullSyncThisTick)
    {
        solverOut = solver.solve(allTracks, instanceId, solverSettings);
        cachedSolverOut = solverOut;
        hasCachedSolveState = true;
    }
    else
    {
        solverOut = cachedSolverOut;
    }
    atomicLinkedMultiTrack.store((!isMaster && allTracks.size() > 1), std::memory_order_relaxed);

    // v45.0: Check cross-track Solo / Mute state across all linked instances
    {
        bool anySolo = atomicLocalSolo.load(std::memory_order_relaxed);
        for (const auto& t : allTracks)
        {
            if (t.soloActive)
            {
                anySolo = true;
                break;
            }
        }
        const bool selfSolo = atomicLocalSolo.load(std::memory_order_relaxed);
        const bool selfMute = atomicLocalMute.load(std::memory_order_relaxed);
        const bool audible = (!selfMute) && (isMaster || !anySolo || selfSolo);
        atomicAudibleBySoloMute.store(audible, std::memory_order_relaxed);
    }

    // v45.0 / v61.0: Section-Aware Scene Morphing with ~480ms transition hysteresis (0=Drop, 1=Breakdown, 2=Buildup)
    if (features.isActive && features.rmsDb > -60.0f)
    {
        aiautopan::TemporalSectionFrame sf;
        sf.rmsDb = features.rmsDb;
        sf.lowBandShare = features.bandEnergies[0] + features.bandEnergies[1];
        sf.highBandShare = features.bandEnergies[5] + features.bandEnergies[6] + features.bandEnergies[7];
        sf.transientDensity = features.transientRatio;
        temporalSectionHistory[temporalSectionHistoryIndex] = sf;
        temporalSectionHistoryIndex = (temporalSectionHistoryIndex + 1) % temporalSectionHistory.size();
        temporalSectionHistoryCount = std::min(temporalSectionHistoryCount + 1, temporalSectionHistory.size());
        if (temporalSectionHistoryCount >= 4)
        {
            const float avgRefDb = (cachedMasterSummary.rmsDb > -60.0f) ? cachedMasterSummary.rmsDb : -14.0f;
            lastTemporalSection = aiautopan::classifySectionWithTemporalContext(
                temporalSectionHistory.data(),
                static_cast<int>(temporalSectionHistoryCount),
                avgRefDb,
                lastTemporalSection);
            if (solverOut.detectedSection == aiautopan::MixSection::Idle)
                solverOut.detectedSection = lastTemporalSection;
        }
    }
    const bool sectionMorphOn = apvts.getRawParameterValue("sectionSceneMorph")->load() > 0.5f;
    const float sectionTransitionMs = apvts.getRawParameterValue("sectionTransitionMs")->load(std::memory_order_relaxed);
    const float sectionSmoothing = 1.0f - std::exp(-1000.0f / (kAnalysisTimerRateHz * sectionTransitionMs));
    const int sceneSelection = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("sectionSceneSelection")->load(std::memory_order_relaxed)), 0, 3);
    const int rawSectionIdx = (solverOut.detectedSection == aiautopan::MixSection::Breakdown) ? 1
                            : (solverOut.detectedSection == aiautopan::MixSection::Buildup)   ? 2 : 0;
    int timelineScene = -1;
    if (atomicHostIsPlaying.load(std::memory_order_relaxed) && atomicHasPpq.load(std::memory_order_relaxed))
    {
        std::lock_guard<std::mutex> lk(sectionTimelineMutex);
        timelineScene = aiautopan::sectionTimelineSceneAt(sectionTimeline,
            atomicHostPpq.load(std::memory_order_relaxed));
    }
    SectionTrimSlot sectionTrimForTick;
    bool sectionEffectsActive = false;
    {
        const std::lock_guard<std::mutex> sectionLock(sectionTrimMutex);
        if (sceneSelection != 0 || timelineScene >= 0)
        {
            activeSectionSlotIdx = sceneSelection != 0 ? sceneSelection - 1 : timelineScene;
            sectionCandidateIdx = activeSectionSlotIdx;
            sectionHoldTicks = 0;
        }
        else if (rawSectionIdx != activeSectionSlotIdx)
        {
            if (rawSectionIdx == sectionCandidateIdx)
            {
                if (++sectionHoldTicks >= 12)
                {
                    activeSectionSlotIdx = rawSectionIdx;
                    sectionHoldTicks = 0;
                }
            }
            else
            {
                sectionCandidateIdx = rawSectionIdx;
                sectionHoldTicks = 1;
            }
        }
        else
        {
            sectionCandidateIdx = activeSectionSlotIdx;
            sectionHoldTicks = 0;
        }
        if (sectionMorphOn)
        {
            sectionMorphFadingOut = false;
            const auto& tgt = sectionTrimSlots[static_cast<size_t>(activeSectionSlotIdx)];
            aiautopan::advanceSectionTrim(morphedSectionTrim, tgt, sectionSmoothing);
        }
        else if (sectionMorphWasEnabled || sectionMorphFadingOut)
        {
            sectionMorphFadingOut = true;
            SectionTrimSlot neutral;
            for (size_t k = 0; k < 6; ++k)
                neutral.eq6Db[k] = atomicUserEq6OffsetDb[k].load(std::memory_order_relaxed);
            const float remaining = aiautopan::advanceSectionTrim(morphedSectionTrim, neutral, sectionSmoothing);
            sectionMorphFadingOut = remaining > 0.0001f;
        }
        else
        {
            for (size_t k = 0; k < 6; ++k)
                morphedSectionTrim.eq6Db[k] = atomicUserEq6OffsetDb[k].load(std::memory_order_relaxed);
            morphedSectionTrim.gainTrimDb = 0.0f;
            morphedSectionTrim.depthTrim = 0.0f;
            morphedSectionTrim.widthTrim = 0.0f;
            morphedSectionTrim.panTrim = 0.0f;
            morphedSectionTrim.compThreshTrimDb = 0.0f;
            morphedSectionTrim.tailScale = 1.0f;
        }
        sectionMorphWasEnabled = sectionMorphOn;
        sectionEffectsActive = sectionMorphOn || sectionMorphFadingOut;
        sectionTrimForTick = morphedSectionTrim;
    }

    // v70.0: Hold unmask24Db & recommendedGainDb across short phrasing rests (<1.5s) in Adaptive mode
    if (features.isActive)
    {
        briefPauseHoldTicks = 0;
        lastActiveUnmask24 = solverOut.unmask24Db;
        lastActiveGainDb = solverOut.recommendedGainDb;
    }
    else if (!isMaster && !freezeMix && ++briefPauseHoldTicks <= 38)
    {
        solverOut.unmask24Db = lastActiveUnmask24;
        solverOut.recommendedGainDb = lastActiveGainDb;
    }

    // v23.0/v60.0 Freeze & Lock AI Mix: wait for active audio warm-up (~1.5s) or AI Mix All directive before latching
    if (freezeMix)
    {
        if (!frozenSolverValid)
        {
            if (features.isActive)
                ++freezeWarmupTicks;
            if (freezeWarmupTicks >= 38 || hasMasterDirectedGain || hasMasterDirectedEqComp || hasMasterDirectedCompOnly)
            {
                frozenSolverOut = solverOut;
                frozenSolverValid = true;
            }
        }
        else
        {
            solverOut = frozenSolverOut;
        }
    }
    else
    {
        frozenSolverValid = false;
        freezeWarmupTicks = 0;
    }

    // v14.2 / v51.0 Auto Mix Doctor: suppressed automatically when a whole-song AI Mix Director mix is active!
    if (autoDoctorCooldownTicks > 0)
        --autoDoctorCooldownTicks;
    if (autoDoctorHealedFlashTicks > 0)
        --autoDoctorHealedFlashTicks;

    const bool autoMixActiveOnChannel = (hasMasterDirectedGain || hasMasterDirectedEqComp
                                         || hasMasterDirectedCompOnly || hasAutoMixAbSnapshots);
    const bool canAutoHeal = autoMixDoctor && !autoMixActiveOnChannel && !freezeMix && !aiBypass
                           && (modeIdx == static_cast<int>(OperatingMode::AIAuto)) && features.isActive;
    if (canAutoHeal && autoDoctorCooldownTicks == 0 && solverOut.mixHealthScore < 78)
    {
        if (++autoDoctorIssueTicks >= 30) // ~1.2s sustained issue -> auto-heal!
        {
            autoDoctorIssueTicks = 0;
            autoDoctorCooldownTicks = 150;     // 6.0s cooldown so it never loops or fights manual tweaks
            autoDoctorHealedFlashTicks = 45;   // ~1.8s visual "Auto-Healed!" confirmation
            applyMixDoctorAutoFix();
        }
    }
    else
    {
        autoDoctorIssueTicks = 0;
    }

    // v10.1: Full-Song Whole-Track Master Bus Listening (unlimited duration, active-only stats, auto-finish on stop/end!)
    // v24.0 AI Problem-Spot Finder: stamp issues with the bar they occur on while the transport plays
    if (atomicHostIsPlaying.load(std::memory_order_relaxed) && atomicHasPpq.load(std::memory_order_relaxed) && features.isActive)
    {
        const double ppq = atomicHostPpq.load(std::memory_order_relaxed);
        const double barIndex = std::clamp(ppq / 4.0, 0.0,
            static_cast<double>(std::numeric_limits<int>::max() - 1));
        const int bar = static_cast<int>(barIndex) + 1;
        juce::StringArray found;
        if (solverOut.clippingTrackName.size() > 0)
            found.add(juce::String(solverOut.clippingTrackName) + " is too hot (near clipping)");
        if (solverOut.lowEndStatus == "KICK BURIED")
            found.add("Kick is buried under the bass");
        else if (solverOut.lowEndStatus == "SUB TOO THIN")
            found.add("Sub/bass is too thin next to the kick");
        if (solverOut.maskingScore > 0.45f)
            found.add(currentName + " is masked by other tracks");
        if (solverOut.mixHealthScore < 70)
            found.add("Overall mix health low (" + juce::String(solverOut.mixHealthScore) + "%)");

        std::lock_guard<std::mutex> lk(spotMutex);
        for (const auto& issue : found)
        {
            bool dup = false;
            for (size_t k = problemSpots.size(); k-- > 0 && k + 12 >= problemSpots.size();)
                if (problemSpots[k].bar == bar && problemSpots[k].issue == issue) { dup = true; break; }
            if (!dup && problemSpots.size() < 64)
                problemSpots.push_back({ bar, issue, ppq, solverOut.detectedSection });
        }
    }

    // v10.1: Full-Song Whole-Track Master Bus Listening (unlimited duration, active-only stats, auto-finish on stop/end!)
    if (masterListeningActive)
    {
        ++masterListenElapsedTicks;
        const bool hostPlaying = atomicHostIsPlaying.load(std::memory_order_relaxed);
        if (hostPlaying)
            masterSawTransportPlaying = true;

        bool collect = true;
        if (loopAnalysis != nullptr)
        {
            double currentStart = 0.0, currentEnd = 0.0;
            bool snapshotAvailable = false;
            const bool validLoop = readHostLoop(currentStart, currentEnd, &snapshotAvailable);
            const double bpm = atomicHostBpm.load(std::memory_order_relaxed);
            const double maxAdvance = std::min((loopAnalysisEnd - loopAnalysisStart) * 0.25,
                                               std::max(0.01, bpm * 0.25 / 60.0));
            const auto state = snapshotAvailable
                ? loopAnalysis->update(hostPlaying, atomicHasPpq.load(std::memory_order_relaxed),
                    atomicHostPpq.load(std::memory_order_relaxed), validLoop, currentStart, currentEnd, maxAdvance)
                : aiautopan::LoopAnalysisGate::State::Waiting;
            if (state == aiautopan::LoopAnalysisGate::State::Collecting && !loopPeakCaptureStarted)
            {
                loopPeakCaptureStarted = true;
                masterAnalysisPeakEpoch = mixBus.beginAnalysisPeakCapture();
                if (masterAnalysisPeakEpoch != 0)
                {
                    lastSeenAnalysisPeakEpoch = masterAnalysisPeakEpoch;
                    analyzer.startAnalysisPeakCapture(masterAnalysisPeakEpoch);
                }
            }
            loopAnalysisWaiting = state == aiautopan::LoopAnalysisGate::State::Waiting;
            collect = state == aiautopan::LoopAnalysisGate::State::Collecting;
            if (state == aiautopan::LoopAnalysisGate::State::Complete)
            {
                loopAnalysis.reset();
                if (masterListenActiveAudioTicks > 0)
                    finalizeMasterListenAndMix(buildMasterAutoMixSolverSettings(&masterState));
                else
                {
                    masterListeningActive = false;
                    loopAnalysisFailed = true;
                }
            }
            else if (state == aiautopan::LoopAnalysisGate::State::Aborted)
            {
                loopAnalysis.reset();
                masterListeningActive = false;
                loopAnalysisFailed = true;
            }
        }

        if (collect && masterListeningActive)
        {
            bool anyTrackActiveNow = false;
            const bool isDropNow = (solverOut.detectedSection == aiautopan::MixSection::Drop);
            const int curSecIdx = isDropNow ? 0
                                : (solverOut.detectedSection == aiautopan::MixSection::Breakdown ? 1
                                   : (solverOut.detectedSection == aiautopan::MixSection::Buildup ? 2 : -1));
            if (isMaster && hostPlaying && atomicHasPpq.load(std::memory_order_relaxed) && curSecIdx >= 0)
            {
                const double ppq = atomicHostPpq.load(std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(sectionTimelineMutex);
                sectionTimelineCapture.add(ppq, curSecIdx);
            }
            std::vector<size_t> activeAccIndices;
            activeAccIndices.reserve(allTracks.size());
            std::vector<const aiautopan::MixTrackSnapshot*> activeSnapshots;
            activeSnapshots.reserve(allTracks.size());

            // v71.0: Accumulate whole-master bus audio directly so AI Auto-Master works both with linked tracks AND standalone!
            if (isMaster && selfSnap.isActive && selfSnap.rmsDb > -65.0f)
            {
                anyTrackActiveNow = true;
                for (int b = 0; b < aiautopan::kNumFreqBands; ++b)
                    masterSongAccum.accum.bandEnergies[static_cast<size_t>(b)] += selfSnap.bandEnergies[static_cast<size_t>(b)];
                for (int b = 0; b < aiautopan::kNumBands24; ++b)
                    masterSongAccum.accum.bands24[static_cast<size_t>(b)] += selfSnap.bands24[static_cast<size_t>(b)];
                masterSongAccum.accum.rmsLinear += selfSnap.rmsLinear;
                masterSongAccum.peakRmsLinear = std::max(masterSongAccum.peakRmsLinear, selfSnap.rmsLinear);
                if (isDropNow)
                {
                    masterSongAccum.dropRmsSum += selfSnap.rmsLinear;
                    masterSongAccum.dropFrames += 1;
                }
                masterSongAccum.accum.centroidNorm += selfSnap.centroidNorm;
                masterSongAccum.accum.flatness += selfSnap.flatness;
                masterSongAccum.accum.transientRatio += selfSnap.transientRatio;
                masterSongAccum.accum.stereoCorrelation += selfSnap.stereoCorrelation;
                for (size_t band = 0; band < selfSnap.band3Corr.size(); ++band)
                    masterSongAccum.accum.band3Corr[band] += selfSnap.band3Corr[band];
                masterSongAccum.worstCorrelation = std::min(masterSongAccum.worstCorrelation, selfSnap.stereoCorrelation);
                masterSongAccum.accum.dynamicRangePlr += selfSnap.dynamicRangePlr;
                masterSongAccum.accum.spectralTiltDb += selfSnap.spectralTiltDb;
                masterSongAccum.accum.shortTermLufs += selfSnap.shortTermLufs;
                masterSongAccum.fallbackHeldPeakDbTp = std::max(masterSongAccum.fallbackHeldPeakDbTp,
                                                               selfSnap.maxTruePeakDbTp);
                if (masterAnalysisPeakEpoch != 0 && selfSnap.analysisPeakEpoch == masterAnalysisPeakEpoch
                    && selfSnap.analysisPeakDbTp > -70.0f)
                {
                    masterSongAccum.accum.maxTruePeakDbTp = std::max(masterSongAccum.accum.maxTruePeakDbTp,
                                                                    selfSnap.analysisPeakDbTp);
                    masterSongAccum.capturedAnalysisPeak = true;
                }
                masterSongAccum.activeFrames += 1;
                const float instLrDb = panProcessor.getMasterLrDriftDb();
                if (std::isfinite(instLrDb))
                {
                    masterLrDriftSumDb += std::clamp(instLrDb, -6.0f, 6.0f);
                    ++masterLrDriftFrames;
                }
            }

            for (const auto& t : allTracks)
            {
                if (t.role == aiautopan::InstrumentRole::MasterBus || t.instanceId == 0)
                    continue;

                auto observed = std::find_if(observedAnalysisTracks.begin(), observedAnalysisTracks.end(),
                    [&t](const auto& item) { return item.first == t.instanceId; });
                if (observed == observedAnalysisTracks.end()
                    && observedAnalysisTracks.size() < static_cast<size_t>(aiautopan::kMaxMixTracks))
                    observedAnalysisTracks.emplace_back(t.instanceId, t.trackName);
                else if (observed != observedAnalysisTracks.end() && !t.trackName.empty())
                    observed->second = t.trackName;

                size_t accIdx = songTrackAccums.size();
                for (size_t ai = 0; ai < songTrackAccums.size(); ++ai)
                {
                    if (songTrackAccums[ai].accum.instanceId == t.instanceId)
                    {
                        accIdx = ai;
                        break;
                    }
                }
                const auto updateAnalysisPeak = [&](TrackSongAccumulator& acc) {
                    acc.fallbackHeldPeakDbTp = std::max(acc.fallbackHeldPeakDbTp, t.maxTruePeakDbTp);
                    if (masterAnalysisPeakEpoch != 0 && t.analysisPeakEpoch == masterAnalysisPeakEpoch
                        && t.analysisPeakDbTp > -70.0f)
                    {
                        acc.accum.maxTruePeakDbTp = std::max(acc.accum.maxTruePeakDbTp, t.analysisPeakDbTp);
                        acc.capturedAnalysisPeak = true;
                    }
                };
                if (accIdx < songTrackAccums.size())
                    updateAnalysisPeak(songTrackAccums[accIdx]);
                if (!t.isActive || t.rmsDb <= -65.0f)
                {
                    if (accIdx < songTrackAccums.size())
                        songTrackAccums[accIdx].accum.userPriority = t.userPriority;
                    continue;
                }

                anyTrackActiveNow = true;
                if (accIdx == songTrackAccums.size())
                {
                    if (songTrackAccums.size() >= static_cast<size_t>(aiautopan::kMaxMixTracks))
                        continue;
                    TrackSongAccumulator fresh;
                    fresh.accum.instanceId = t.instanceId;
                    fresh.accum.trackName = t.trackName;
                    songTrackAccums.push_back(fresh);
                    updateAnalysisPeak(songTrackAccums.back());
                }
                TrackSongAccumulator* acc = &songTrackAccums[accIdx];
                acc->accum.userPriority = t.userPriority;
                acc->accum.currentPan = t.currentPan;
                acc->accum.channelFeaturesMask = t.channelFeaturesMask;
                acc->accum.directiveLimitPreset = t.directiveLimitPreset;
                acc->accum.directiveExclusions = t.directiveExclusions;
                acc->accum.liveTargetPins = t.liveTargetPins;
                activeAccIndices.push_back(accIdx);
                activeSnapshots.push_back(&t);

                // Accumulate ONLY while this track is actually playing (never diluted by silent verses/intros!)
                for (int b = 0; b < aiautopan::kNumFreqBands; ++b)
                    acc->accum.bandEnergies[static_cast<size_t>(b)] += t.bandEnergies[static_cast<size_t>(b)];
                for (int b = 0; b < aiautopan::kNumBands24; ++b)
                    acc->accum.bands24[static_cast<size_t>(b)] += t.bands24[static_cast<size_t>(b)];
                acc->accum.rmsLinear += t.rmsLinear;
                acc->peakRmsLinear = std::max(acc->peakRmsLinear, t.rmsLinear);
                if (isDropNow)
                {
                    acc->dropRmsSum += t.rmsLinear;
                    acc->dropFrames += 1;
                }
                if (curSecIdx >= 0)
                {
                    acc->sectionFrames[static_cast<size_t>(curSecIdx)] += 1;
                    acc->sectionRmsSum[static_cast<size_t>(curSecIdx)] += t.rmsLinear;
                    acc->sectionDepthSum[static_cast<size_t>(curSecIdx)] += t.currentDepth;
                    for (int b = 0; b < aiautopan::kNumBands24; ++b)
                        acc->sectionBands24Sum[static_cast<size_t>(curSecIdx)][static_cast<size_t>(b)] += t.bands24[static_cast<size_t>(b)];
                }
                acc->accum.centroidNorm += t.centroidNorm;
                acc->accum.flatness += t.flatness;
                acc->accum.transientRatio += t.transientRatio;
                acc->accum.stereoCorrelation += t.stereoCorrelation;
                for (size_t band = 0; band < t.band3Corr.size(); ++band)
                    acc->accum.band3Corr[band] += t.band3Corr[band];
                acc->worstCorrelation = std::min(acc->worstCorrelation, t.stereoCorrelation);
                if (t.resonanceSeverity > acc->maxResonanceSeverity)
                {
                    acc->maxResonanceSeverity = t.resonanceSeverity;
                    acc->maxResonanceFreqHz = t.resonanceFreqHz;
                }
                acc->accum.dynamicRangePlr += t.dynamicRangePlr;
                acc->accum.spectralTiltDb += t.spectralTiltDb;
                acc->accum.shortTermLufs += t.shortTermLufs;
                if (std::isfinite(t.integratedLufs) && t.integratedLufs > -70.0f && t.integratedLufs <= 6.0f)
                    acc->accum.integratedLufs = t.integratedLufs;
                if (t.midiNote >= 0)
                {
                    acc->accum.midiNote = t.midiNote;
                    acc->accum.fundamentalHz = t.fundamentalHz;
                }
                const int rIdx = static_cast<int>(t.role);
                if (rIdx >= 0 && rIdx < static_cast<int>(aiautopan::InstrumentRole::Count))
                {
                    acc->roleVotes[static_cast<size_t>(rIdx)] += 1;
                    if (std::isfinite(t.roleConfidence))
                        acc->roleConfidenceSums[static_cast<size_t>(rIdx)] += std::clamp(t.roleConfidence, 0.0f, 1.0f);
                }
                acc->activeFrames += 1;
            }

            // v50.0: Record simultaneous active pairs for Co-Occurrence Matrix
            if (songCoOccFrames.size() >= static_cast<size_t>(aiautopan::kMaxMixTracks * aiautopan::kMaxMixTracks))
            {
                for (size_t a : activeAccIndices)
                {
                    for (size_t b : activeAccIndices)
                        songCoOccFrames[a * static_cast<size_t>(aiautopan::kMaxMixTracks) + b] += 1;
                }
                if (songConcurrentBandOverlap.size() == static_cast<size_t>(aiautopan::kMaxMixTracks * aiautopan::kMaxMixTracks))
                {
                    constexpr size_t stride = static_cast<size_t>(aiautopan::kMaxMixTracks);
                    for (size_t a = 0; a < activeAccIndices.size(); ++a)
                        for (size_t b = a + 1; b < activeAccIndices.size(); ++b)
                        {
                            auto& overlap = songConcurrentBandOverlap[activeAccIndices[a] * stride + activeAccIndices[b]];
                            auto& reverse = songConcurrentBandOverlap[activeAccIndices[b] * stride + activeAccIndices[a]];
                            for (size_t band = 0; band < overlap.size(); ++band)
                            {
                                const float value = std::sqrt(std::max(0.0f,
                                    activeSnapshots[a]->bands24[band] * activeSnapshots[b]->bands24[band]));
                                overlap[band] += value;
                                reverse[band] += value;
                            }
                        }
                }
            }

            if (anyTrackActiveNow)
            {
                ++masterListenActiveAudioTicks;
                masterListenSilenceTicks = 0;
            }
            else if (masterListenActiveAudioTicks > 75) // At least 3 seconds of music heard
            {
                ++masterListenSilenceTicks;
            }

            // Auto-finalize when: (1) DAW transport stops after playing >= 3s, OR (2) song ends into 2.5s of silence!
            const bool transportStoppedAfterPlay = (masterSawTransportPlaying && !hostPlaying && masterListenActiveAudioTicks > 75);
            const bool songEndedIntoSilence = (masterListenSilenceTicks >= 62); // ~2.5s @ 25Hz
            if (loopAnalysis == nullptr && (transportStoppedAfterPlay || songEndedIntoSilence))
                finalizeMasterListenAndMix(buildMasterAutoMixSolverSettings(&masterState));
        }
    }

    float newTargetPan = prevTarget;
    if (modeIdx == static_cast<int>(OperatingMode::AIAuto))
    {
        newTargetPan = solverOut.recommendedPan;
        atomicTargetPan.store(newTargetPan, std::memory_order_relaxed);
    }
    else if (modeIdx == static_cast<int>(OperatingMode::Manual))
    {
        newTargetPan = manualPan;
        atomicTargetPan.store(newTargetPan, std::memory_order_relaxed);
    }

    for (size_t b = 0; b < 4; ++b)
        atomicUnmaskEq4Db[b].store(staticMixLocked ? 0.0f : solverOut.unmaskEq4Db[b], std::memory_order_relaxed);

    for (size_t sIdx = 0; sIdx < 3; ++sIdx)
    {
        atomicSurgicalFreqHz[sIdx].store(solverOut.surgicalUnmaskFreqHz[sIdx], std::memory_order_relaxed);
        atomicSurgicalDipDb[sIdx].store(solverOut.surgicalUnmaskDipDb[sIdx], std::memory_order_relaxed);
    }
    const bool useDirectedUnmask = (staticMixLocked || isLocked) && hasMasterDirectedUnmask24 && !isMaster;
    for (size_t b = 0; b < static_cast<size_t>(aiautopan::kNumBands24); ++b)
    {
        const float u24 = useDirectedUnmask
            ? masterDirectedUnmask24Db[b]
            : solverOut.unmask24Db[b];
        atomicUnmask24Db[b].store(u24, std::memory_order_relaxed);
        atomicMasking24Db[b].store(useDirectedUnmask ? masterDirectedMasking24Db[b] : u24,
                                   std::memory_order_relaxed);
    }
    atomicSeparatedMasking24.store(!useDirectedUnmask || hasMasterSeparatedMasking24,
                                   std::memory_order_relaxed);
    // Per-pair TrackMaskingRule real-time sidechain envelope projection (lock-free read in processBlock)
    {
        std::array<float, aiautopan::kNumBands24> pairBoost24 {};
        std::array<float, aiautopan::AutoPanProcessor::kMaxPairwiseScRules> pairBankHz { 1000.0f, 1000.0f, 1000.0f, 1000.0f };
        std::array<float, aiautopan::AutoPanProcessor::kMaxPairwiseScRules> pairBankQ { 1.2f, 1.2f, 1.2f, 1.2f };
        std::array<float, aiautopan::AutoPanProcessor::kMaxPairwiseScRules> pairBankGrDb {};
        size_t pairBankCount = 0;
        std::vector<aiautopan::TrackMaskingRule> rulesCopy;
        {
            const std::lock_guard<std::mutex> rulesLock(trackMaskingRulesMutex);
            rulesCopy = trackMaskingRules;
        }
        for (const auto& rule : rulesCopy)
        {
            if (rule.yieldingTrackId != instanceId || !aiautopan::isValidTrackMaskingRule(rule))
                continue;
            for (const auto& pri : allTracks)
            {
                if (pri.instanceId != rule.priorityTrackId || !pri.isActive)
                    continue;
                double bandShare = 0.0;
                for (size_t b24 = 0; b24 < static_cast<size_t>(aiautopan::kNumBands24); ++b24)
                {
                    const float fc = aiautopan::kBand24CenterHz[b24];
                    if (fc >= rule.minFrequencyHz && fc <= rule.maxFrequencyHz)
                        bandShare += pri.bands24[b24];
                }
                const float priBandDb = pri.rmsDb + 10.0f * std::log10(std::max(1.0e-4f, static_cast<float>(bandShare)));
                const float grDb = aiautopan::computePairwiseDynamicSidechainGainDb(rule, priBandDb);
                if (grDb < -0.05f)
                {
                    if (pairBankCount < aiautopan::AutoPanProcessor::kMaxPairwiseScRules)
                    {
                        pairBankGrDb[pairBankCount] = grDb;
                        pairBankHz[pairBankCount] = std::sqrt(std::max(20.0f, rule.minFrequencyHz) * std::max(25.0f, rule.maxFrequencyHz));
                        const float octaves = std::max(0.35f, std::log2(std::max(1.1f, rule.maxFrequencyHz / std::max(20.0f, rule.minFrequencyHz))));
                        pairBankQ[pairBankCount] = std::clamp(1.414f / octaves, 0.45f, 4.0f);
                        ++pairBankCount;
                    }
                    const float boost = std::clamp(-grDb / 4.0f, 0.0f, 1.5f);
                    for (size_t b24 = 0; b24 < static_cast<size_t>(aiautopan::kNumBands24); ++b24)
                    {
                        const float fc = aiautopan::kBand24CenterHz[b24];
                        if (fc >= rule.minFrequencyHz && fc <= rule.maxFrequencyHz)
                            pairBoost24[b24] = std::max(pairBoost24[b24], boost);
                    }
                }
                break;
            }
        }
        for (size_t k = 0; k < aiautopan::AutoPanProcessor::kMaxPairwiseScRules; ++k)
        {
            atomicPairwiseScCenterHz[k].store(pairBankHz[k], std::memory_order_relaxed);
            atomicPairwiseScQ[k].store(pairBankQ[k], std::memory_order_relaxed);
            atomicPairwiseScGrDb[k].store(pairBankGrDb[k], std::memory_order_relaxed);
        }
        for (size_t b24 = 0; b24 < static_cast<size_t>(aiautopan::kNumBands24); ++b24)
            atomicPairwiseSidechain24[b24].store(pairBoost24[b24], std::memory_order_relaxed);
    }
    atomicResFreqHz.store(solverOut.resonanceFreqHz, std::memory_order_relaxed);
    atomicResDipDb.store(solverOut.resonanceDipDb, std::memory_order_relaxed);
    atomicTransientDrive.store(solverOut.transientDrive, std::memory_order_relaxed);
    atomicSatDrive.store(solverOut.saturationDrive, std::memory_order_relaxed);
    atomicSatStyle.store(solverOut.saturationStyle, std::memory_order_relaxed);
    aiautopan::SectionTargetBase sectionBase;
    sectionBase.delayMix = solverOut.recommendedDelayMix;
    sectionBase.reverbMix = solverOut.recommendedReverbMix;
    sectionBase.width = solverOut.recommendedWidth;
    sectionBase.depth = solverOut.recommendedDepth;
    sectionBase.vocalRiderDb = solverOut.vocalRiderTrimDb;
    sectionBase.master = isMaster;
    sectionBase.showPreMix = autoMixAbShowingPre && hasAutoMixAbSnapshots;
    sectionBase.preMatchGainDb = autoMixAbPreMatchGainDb;
    atomicTighten.store(solverOut.recommendedTighten, std::memory_order_relaxed);
    atomicMidOnlyUnmask.store(solverOut.midOnlyUnmaskActive, std::memory_order_relaxed);
    atomicDeEss.store(solverOut.recommendedDeEss, std::memory_order_relaxed);
    atomicDeEssFreqHz.store(solverOut.deEssCenterHz, std::memory_order_relaxed);
    atomicDetectedSection.store(static_cast<int>(solverOut.detectedSection), std::memory_order_relaxed);
    atomicOtt.store(solverOut.recommendedOtt, std::memory_order_relaxed);
    const float effHpfHz = ((staticMixLocked || isLocked) && hasMasterDirectedHpf && autoHpfEnabled && !isMaster)
        ? masterDirectedHpfHz
        : solverOut.recommendedHpfHz;
    atomicAutoHpfHz.store(effHpfHz, std::memory_order_relaxed);
    atomicWidthLow.store(solverOut.widthLow, std::memory_order_relaxed);
    atomicWidthMid.store(solverOut.widthMid, std::memory_order_relaxed);
    atomicWidthHigh.store(solverOut.widthHigh, std::memory_order_relaxed);
    atomicSubBoost.store(solverOut.recommendedSubBoost, std::memory_order_relaxed);
    atomicAirLiftDb.store(solverOut.recommendedAirLiftDb, std::memory_order_relaxed);
    atomicVocalRiderDb.store(solverOut.vocalRiderTrimDb, std::memory_order_relaxed);
    atomicPumpDepth.store(solverOut.effectivePumpDepth, std::memory_order_relaxed);
    atomicMudDipDb.store(solverOut.mudVacuumDipDb, std::memory_order_relaxed);
    atomicParallelCrush.store(solverOut.parallelCrushMix, std::memory_order_relaxed);
    atomicDoublerMix.store(solverOut.doublerMix, std::memory_order_relaxed);
    atomicContrastPan.store(solverOut.contrastSpacePan, std::memory_order_relaxed);
    atomicBuildupHpfHz.store(solverOut.buildupHpfTargetHz, std::memory_order_relaxed);
    for (size_t s = 0; s < 4; ++s)
        atomicStemGainsDb[s].store(solverOut.stemRemixGainsDb[s], std::memory_order_relaxed);
    for (size_t k = 0; k < 6; ++k)
    {
        const float effEq = ((hasMasterDirectedEqComp || hasMasterDirectedEqOnly) && !isMaster)
            ? ((staticMixLocked || isLocked) ? masterDirectedEq6Db[k] : (0.75f * masterDirectedEq6Db[k] + 0.25f * solverOut.aiEq6Db[k]))
            : solverOut.aiEq6Db[k];
        sectionBase.eq[k] = effEq;
        sectionBase.userEq[k] = atomicUserEq6OffsetDb[k].load(std::memory_order_relaxed);
    }
    atomicCrossTrackDeBleed.store(solverOut.crossTrackDeBleedAmount, std::memory_order_relaxed);
    const bool useMasterComp = ((hasMasterDirectedEqComp || hasMasterDirectedCompOnly) && !isMaster);
    sectionBase.compressorThreshold = useMasterComp ? masterDirectedCompThreshDb : solverOut.aiCompThresholdDb;
    atomicAiCompRatio.store(useMasterComp ? masterDirectedCompRatio : solverOut.aiCompRatio, std::memory_order_relaxed);
    atomicAiCompAttackMs.store(useMasterComp ? masterDirectedCompAttackMs : solverOut.aiCompAttackMs, std::memory_order_relaxed);
    atomicAiCompReleaseMs.store(useMasterComp ? masterDirectedCompReleaseMs : solverOut.aiCompReleaseMs, std::memory_order_relaxed);
    atomicAiCompMakeupDb.store(useMasterComp ? masterDirectedCompMakeupDb : solverOut.aiCompMakeupDb, std::memory_order_relaxed);
    atomicAiCompMix.store(useMasterComp ? masterDirectedCompMix : solverOut.aiCompMix, std::memory_order_relaxed);
    atomicStudioFlavor.store(static_cast<int>(solverOut.resolvedStudioFlavor), std::memory_order_relaxed);
    atomicStudioPultecBoostDb.store(solverOut.studioPultecBoostDb, std::memory_order_relaxed);
    atomicStudioPultecDipDb.store(solverOut.studioPultecDipDb, std::memory_order_relaxed);
    atomicStudioMaagAirDb.store(solverOut.studioMaagAirDb, std::memory_order_relaxed);
    atomicStudioConsoleDrive.store(solverOut.studioConsoleDrive, std::memory_order_relaxed);
    atomicStudioTapeGlue.store(solverOut.studioTapeGlue, std::memory_order_relaxed);
    atomicCleanerAmt.store(solverOut.effectiveCleanerAmount, std::memory_order_relaxed);
    atomicVocalDePlosive.store(solverOut.vocalDePlosiveActive, std::memory_order_relaxed);
    atomicInputAutoTrimDb.store(solverOut.inputAutoTrimDb, std::memory_order_relaxed);
    atomicNoteClashHz.store(solverOut.noteClashNotchHz, std::memory_order_relaxed);
    atomicNoteClashNotchDb.store(solverOut.noteClashNotchDb, std::memory_order_relaxed);
    atomicNoteClashSemis.store(solverOut.noteClashPitchSemitones, std::memory_order_relaxed);
    atomicHumDetectHz.store(solverOut.humDetectHz, std::memory_order_relaxed);
    atomicHumNotchDb.store(solverOut.humNotchDepthDb, std::memory_order_relaxed);
    atomicRoomModeHz.store(solverOut.roomModeHz, std::memory_order_relaxed);
    atomicRoomModeDipDb.store(solverOut.roomModeDipDb, std::memory_order_relaxed);
    atomicTransientBrightDb.store(solverOut.transientBrightDb, std::memory_order_relaxed);
    atomicTonalBodyTiltDb.store(solverOut.tonalBodyTiltDb, std::memory_order_relaxed);
    atomicSpotlightDb.store(solverOut.spotlightTrimDb, std::memory_order_relaxed);
    atomicProximityDeBoom.store(solverOut.proximityDeBoomAmount, std::memory_order_relaxed);
    atomicVocalFundHz.store(features.fundamentalHz, std::memory_order_relaxed);
    atomicMasterMidCutDb.store(solverOut.masterMidMudCutDb, std::memory_order_relaxed);
    atomicMasterSideAirDb.store(solverOut.masterSideAirBoostDb, std::memory_order_relaxed);
    atomicSubOnlySidechain.store(solverOut.subOnlySidechainActive, std::memory_order_relaxed);
    atomicStudioRoom.store(studioRoomIdx, std::memory_order_relaxed);
    const bool useLockedPhase = ((staticMixLocked || isLocked) && hasMasterDirectedPhase && phaseAlign && !isMaster);
    atomicPhaseInvert.store(useLockedPhase ? masterDirectedPhaseInvert : solverOut.recommendPolarityInvert, std::memory_order_relaxed);
    atomicPhaseDelayMs.store(useLockedPhase ? masterDirectedPhaseDelayMs
                                            : std::clamp(solverOut.recommendedPhaseDelayMs + solverOut.recommendedPocketDelayMs, 0.0f, 8.0f),
                             std::memory_order_relaxed);
    atomicMasterMakeupDb.store(solverOut.masterMakeupDb, std::memory_order_relaxed);
    sectionBase.gainDb = (autoGainEnabled && hasMasterDirectedGain && !isMaster)
        ? (staticMixLocked ? masterDirectedGainDb : (0.65f * masterDirectedGainDb + 0.35f * solverOut.recommendedGainDb))
        : solverOut.recommendedGainDb;
    const auto sectionTargets = aiautopan::calculateSectionTargets(sectionBase, sectionTrimForTick, sectionEffectsActive);
    const auto renderTimeline = getSectionTimeline();
    bool sectionSnapshotUpdated = false;
    if (renderTimeline.enabled)
    {
        auto snapshot = std::make_shared<SectionRenderSnapshot>();
        snapshot->base = sectionBase;
        snapshot->timeline = renderTimeline;
        snapshot->fallbackScene = rawSectionIdx;
        {
            const std::lock_guard<std::mutex> sectionLock(sectionTrimMutex);
            snapshot->slots = sectionTrimSlots;
        }
        sectionSnapshotUpdated = publishSectionRenderSnapshot(std::move(snapshot), sectionRevision, sectionControlVersion);
    }
    else
    {
        const std::lock_guard<std::mutex> lock(sectionRenderPublishMutex);
        if ((sectionRevision & 1u) == 0
            && sectionRestoreRevision.load(std::memory_order_relaxed) == sectionRevision
            && sectionControlRevision.load(std::memory_order_relaxed) == sectionControlVersion)
        {
            if (currentSectionRenderSnapshot)
                sectionRenderSource.publish({});
            currentSectionRenderSnapshot.reset();
            sectionRenderReady.store(false, std::memory_order_release);
            sectionSnapshotUpdated = true;
        }
    }
    if (sectionSnapshotUpdated && pendingSectionTimelineReceiptEpoch != 0
        && mixBus.acknowledgeSectionTimeline(pendingSectionTimelineReceiptEpoch, instanceId,
                                             pendingSectionTimelineReceipt))
        pendingSectionTimelineReceiptEpoch = 0;
    for (size_t k = 0; k < sectionTargets.eq.size(); ++k)
        atomicAiEq6Db[k].store(sectionTargets.eq[k], std::memory_order_relaxed);
    atomicAiCompThreshDb.store(sectionTargets.compressorThreshold, std::memory_order_relaxed);
    atomicTargetWidth.store(sectionTargets.width, std::memory_order_relaxed);
    atomicTargetDepth.store(sectionTargets.depth, std::memory_order_relaxed);
    atomicDelayMix.store(sectionTargets.delayMix, std::memory_order_relaxed);
    atomicHallVerbMix.store(sectionTargets.reverbMix, std::memory_order_relaxed);
    const float effectiveAutoGainDb = sectionTargets.gainDb;
    atomicAutoGainDb.store(effectiveAutoGainDb, std::memory_order_relaxed);
    atomicKickDuckStrength.store(solverOut.kickDuckStrength, std::memory_order_relaxed);
    atomicLeadDuckStrength.store(solverOut.leadDuckStrength, std::memory_order_relaxed);
    float kickFundScHz = 120.0f;
    float leadFundHz = 0.0f;
    float kickCrestScale = 1.0f;
    for (const auto& s : allTracks)
    {
        if (s.isActive && s.role == aiautopan::InstrumentRole::Kick)
        {
            if (s.fundamentalHz > 30.0f && kickFundScHz == 120.0f)
                kickFundScHz = std::clamp(s.fundamentalHz * 2.0f, 85.0f, 140.0f);
            if (s.dynamicRangePlr > 2.0f && kickCrestScale == 1.0f)
                kickCrestScale = std::clamp(1.15f - (s.dynamicRangePlr - 5.5f) * 0.085f, 0.60f, 1.15f);
        }
        if (s.isActive && s.role == aiautopan::InstrumentRole::VocalLead && s.fundamentalHz > 70.0f && leadFundHz == 0.0f)
            leadFundHz = s.fundamentalHz;
    }
    atomicSubScHz.store(kickFundScHz, std::memory_order_relaxed);
    atomicScCrestScale.store(kickCrestScale, std::memory_order_relaxed);
    const float glueLowHz = (kickFundScHz < 96.0f || genreIdx == static_cast<int>(aiautopan::GenreProfile::HipHop808Drill) ||
                             genreIdx == static_cast<int>(aiautopan::GenreProfile::DnBDubstepTrap))
        ? 95.0f
        : ((genreIdx == static_cast<int>(aiautopan::GenreProfile::TechnoHouse)) ? 130.0f : 120.0f);
    atomicMasterGlueLowHz.store(glueLowHz, std::memory_order_relaxed);
    atomicVocalFundHz.store(leadFundHz, std::memory_order_relaxed);
    atomicPhaseGuardActive.store(solverOut.phaseGuardTriggered, std::memory_order_relaxed);

    // v43.0: Update loudness-matching gain for In-Plugin Reference A/B Player
    {
        const int rSlot = activeRefSlot.load(std::memory_order_relaxed);
        const auto* rData = (rSlot >= 0) ? refAudioSlots[static_cast<size_t>(rSlot)].get() : nullptr;
        if (rData != nullptr && rData->valid && !atomicListenRef.load(std::memory_order_relaxed))
        {
            const float mixLufs = (features.integratedLufs > -48.0f) ? features.integratedLufs : features.shortTermLufs;
            if (mixLufs > -48.0f)
            {
                const float diffDb = std::clamp(mixLufs - rData->referenceLufs, -18.0f, 12.0f);
                atomicRefMatchGainLin.store(std::pow(10.0f, diffDb / 20.0f), std::memory_order_relaxed);
            }
        }
    }

    // v43.0: Write live AI Pan & Gain moves to DAW Host Automation lanes when enabled & playing
    {
        const bool recHost = atomicRecordAiToHost.load(std::memory_order_relaxed)
                          && atomicHostIsPlaying.load(std::memory_order_relaxed);
        auto* pPanOut  = apvts.getParameter("aiRecordedPan");
        auto* pGainOut = apvts.getParameter("aiRecordedGainDb");
        if (recHost && pPanOut != nullptr && pGainOut != nullptr)
        {
            if (!aiHostGestureActive)
            {
                pPanOut->beginChangeGesture();
                pGainOut->beginChangeGesture();
                aiHostGestureActive = true;
            }
            const float outGainVal = std::clamp(effectiveAutoGainDb + solverOut.spotlightTrimDb, -12.0f, 12.0f);
            if (std::abs(curPan - lastRecordedHostPan) > 0.004f)
            {
                lastRecordedHostPan = curPan;
                pPanOut->setValueNotifyingHost(pPanOut->convertTo0to1(curPan));
            }
            if (std::abs(outGainVal - lastRecordedHostGainDb) > 0.03f)
            {
                lastRecordedHostGainDb = outGainVal;
                pGainOut->setValueNotifyingHost(pGainOut->convertTo0to1(outGainVal));
            }
        }
        else if (aiHostGestureActive)
        {
            if (pPanOut != nullptr)  pPanOut->endChangeGesture();
            if (pGainOut != nullptr) pGainOut->endChangeGesture();
            aiHostGestureActive = false;
        }
    }

    // v43.0: Append scrolling 30-second Loudness (LUFS) & Gain-Reduction history (~2 Hz sampling)
    if (++historyTickDiv >= 12)
    {
        historyTickDiv = 0;
        for (size_t h = 0; h + 1 < UIStateSnapshot::kHistoryPoints; ++h)
        {
            lufsHistoryRing[h] = lufsHistoryRing[h + 1];
            grHistoryRing[h]   = grHistoryRing[h + 1];
        }
        lufsHistoryRing.back() = std::clamp(features.shortTermLufs, -60.0f, 0.0f);
        const float totGr = atomicSidechainGrDb.load(std::memory_order_relaxed)
                          + atomicAiCompGrDb.load(std::memory_order_relaxed);
        grHistoryRing.back() = std::clamp(totGr, -18.0f, 0.0f);
    }

    const float outTpLin = atomicOutTruePeakLin.load(std::memory_order_relaxed);
    const float outMaxTpLin = atomicOutMaxTruePeakLin.load(std::memory_order_relaxed);
    const float outTpDb = (outTpLin > 1e-6f) ? (20.0f * std::log10(outTpLin)) : -90.0f;
    const float outMaxTpDb = (outMaxTpLin > 1e-6f) ? (20.0f * std::log10(outMaxTpLin)) : -90.0f;

    {
        std::lock_guard<std::mutex> lock(uiMutex);
        latestUIState.selfId = instanceId;
        latestUIState.trackName = currentName;
        latestUIState.features = features;
        latestUIState.classification = classification;
        latestUIState.effectiveRole = effectiveRole;
        latestUIState.effectiveRoleConfidence = effectiveConf;
        latestUIState.effectiveRoleManuallySet = roleOverrideIdx > 0;
        latestUIState.detectedSection = solverOut.detectedSection;
        latestUIState.sectionSceneSelection = sceneSelection;
        latestUIState.sectionTimelineScene = sceneSelection == 0 && timelineScene >= 0 ? timelineScene + 1 : 0;
        latestUIState.currentPan = curPan;
        latestUIState.targetPan = newTargetPan;
        latestUIState.currentWidth = solverOut.recommendedWidth;
        latestUIState.currentDepth = solverOut.recommendedDepth;
        latestUIState.autoGainDb = solverOut.recommendedGainDb;
        latestUIState.sidechainGrDb = atomicSidechainGrDb.load(std::memory_order_relaxed);
        {
            const auto groove = aiautopan::computeGrooveTimingPlan(
                static_cast<float>(atomicHostBpm.load(std::memory_order_relaxed)), features.transientRatio);
            latestUIState.grooveScReleaseMs = groove.sidechainReleaseMs;
            latestUIState.grooveVerbPreDelayMs = groove.reverbPreDelayMs;
            const auto densityPlan = aiautopan::computeArrangementDensityPlan(allTracks);
            latestUIState.arrangementDensity01 = densityPlan.density01;
            latestUIState.arrangementActiveMidCount = densityPlan.activeMidTrackCount;
            latestUIState.arrangementWidthScale = densityPlan.secondaryWidthScale;
            latestUIState.arrangementHpfLiftHz = densityPlan.secondaryHpfLiftHz;
        }
        for (size_t k = 0; k < aiautopan::AutoPanProcessor::kMaxPairwiseScRules; ++k)
        {
            latestUIState.pairwiseScCenterHz[k] = atomicPairwiseScCenterHz[k].load(std::memory_order_relaxed);
            latestUIState.pairwiseScQ[k] = atomicPairwiseScQ[k].load(std::memory_order_relaxed);
            latestUIState.pairwiseScGrDb[k] = atomicPairwiseScGrDb[k].load(std::memory_order_relaxed);
        }
        latestUIState.resonanceDipDb = solverOut.resonanceDipDb;
        const auto masterOutputFeatures = isMaster ? masterOutputAnalyzer.getLatestFeatures() : aiautopan::AudioFeatures{};
        latestUIState.referenceComparisonOutput = masterOutputFeatures;
        latestUIState.lastBlockBudgetPercent = atomicLastBlockBudgetPercent.load(std::memory_order_relaxed);
        latestUIState.lastBlockWasBypassed = atomicLastBlockWasBypassed.load(std::memory_order_relaxed);
        latestUIState.lastBlockWasOffline = atomicLastBlockWasOffline.load(std::memory_order_relaxed);
        latestUIState.economyAnalysis = apvts.getRawParameterValue("economyAnalysis")->load(std::memory_order_relaxed) > 0.5f;
        const float outputShortTermLufs = isMaster ? masterOutputFeatures.shortTermLufs : features.shortTermLufs;
        latestUIState.shortTermLufs = outputShortTermLufs;
        if (isMaster && outputShortTermLufs > -55.0f)
            maxShortTermLufsVal = std::max(maxShortTermLufsVal, outputShortTermLufs);
        latestUIState.maxShortTermLufs = maxShortTermLufsVal;
        latestUIState.integratedLufs = isMaster ? masterOutputFeatures.integratedLufs : features.integratedLufs;
        latestUIState.loudnessRangeLu = isMaster ? masterOutputFeatures.loudnessRangeLu : features.loudnessRangeLu;
        latestUIState.truePeakDbTp = outTpDb;
        latestUIState.maxTruePeakDbTp = outMaxTpDb;
        latestUIState.dynamicRangePlr = features.dynamicRangePlr;
        latestUIState.fundamentalHz = features.fundamentalHz;
        latestUIState.midiNote = features.midiNote;
        latestUIState.phaseInvertActive = solverOut.recommendPolarityInvert;
        latestUIState.phaseDelayMs = solverOut.recommendedPhaseDelayMs;
        latestUIState.aiBypassActive = aiBypass;
        latestUIState.activeSlotIsB = currentSlotIsB;
        latestUIState.activeMixSlot = activeMixSlot;
        latestUIState.spotifyPenaltyDb = (features.shortTermLufs > -45.0f) ? std::min(0.0f, -14.0f - features.shortTermLufs) : 0.0f;
        latestUIState.applePenaltyDb   = (features.shortTermLufs > -45.0f) ? std::min(0.0f, -16.0f - features.shortTermLufs) : 0.0f;
        latestUIState.midOnlyUnmaskActive = solverOut.midOnlyUnmaskActive;
        latestUIState.mixHealthScore = solverOut.mixHealthScore;
        latestUIState.autoDoctorEnabled = autoMixDoctor;
        latestUIState.autoDoctorJustHealed = (autoDoctorHealedFlashTicks > 0);
        {
            const auto keyCons = aiautopan::estimateSongKeyConsensus(allTracks);
            const bool pinned = keyTempoPinned.load(std::memory_order_relaxed);
            latestUIState.keyTempoPinned = pinned;
            latestUIState.keyConfidence01 = keyCons.confidence;
            if (pinned)
            {
                aiautopan::SongKeyConsensus overrideCons = keyCons;
                const int pinRoot = pinnedKeyRoot.load(std::memory_order_relaxed);
                if (pinRoot >= 0 && pinRoot < 12)
                {
                    overrideCons.valid = true;
                    overrideCons.rootPitchClass = pinRoot;
                }
                const float pinBpm = pinnedBpm.load(std::memory_order_relaxed);
                const float effBpm = (pinBpm >= 40.0f && pinBpm <= 240.0f)
                    ? pinBpm
                    : static_cast<float>(atomicHostBpm.load(std::memory_order_relaxed));
                latestUIState.keyTempoSummary = juce::String(aiautopan::formatSongKeyAndTempoSummary(overrideCons, effBpm)) + " [PIN]";
            }
            else
            {
                latestUIState.keyTempoSummary = juce::String(aiautopan::formatSongKeyAndTempoSummary(
                    keyCons, static_cast<float>(atomicHostBpm.load(std::memory_order_relaxed))));
            }
        }
        latestUIState.mixHeadroomEnabled = mixHeadroom;
        latestUIState.scorecard = solverOut.scorecard;
        latestUIState.liveActivityLine = mixBus.hasLockIssue()
            ? "Linked-track sync encountered a lock error; verify changes and restart the host if needed."
            : loopAnalysis != nullptr
            ? (loopAnalysisWaiting ? "Waiting for the DAW loop boundary..." : "Analyzing one DAW loop cycle...")
            : wholeSongProposalSafetyError.load(std::memory_order_relaxed)
            ? "Mix or Master proposal blocked by safety checks; analyze again or review the source data."
            : isMaster && liveAbLoudness.compareSettings() == aiautopan::LiveAbLoudness::SettingsComparison::Changed
            ? "Measured A/B: master settings changed; remeasure before matching."
            : isMaster && liveAbLoudness.comparePassages() == aiautopan::LiveAbLoudness::PassageComparison::Different
            ? "Measured A/B: playback ranges differ; remeasure the same passage."
            : isMaster && liveAbLoudness.comparePassages() == aiautopan::LiveAbLoudness::PassageComparison::Discontinuous
            ? "Measured A/B: playback jumped during capture; compare passages manually."
            : juce::String(solverOut.liveActivityLine);
        latestUIState.clippingTrackName = juce::String(solverOut.clippingTrackName);
        latestUIState.lowEndStatus = juce::String(solverOut.lowEndStatus);
        {
            std::lock_guard<std::mutex> lk(spotMutex);
            latestUIState.problemSpotCount = static_cast<int>(problemSpots.size());
        }
        latestUIState.mixFrozen = freezeMix;
        latestUIState.studioRoomIdx = studioRoomIdx;
        latestUIState.monitorModeIdx = monitorMode;
        latestUIState.autoHpfHz = solverOut.recommendedHpfHz;
        latestUIState.isLearning4Bars = learningActive;
        latestUIState.hasLearnedLock = learnedLocked;
        latestUIState.learnProgress01 = learningActive
            ? std::clamp(1.0f - static_cast<float>(learnTicksRemaining) / static_cast<float>(std::max(1, learnTotalTicks)), 0.0f, 1.0f)
            : (learnedLocked ? 1.0f : 0.0f);
        latestUIState.isMasterListening = masterListeningActive;
        latestUIState.loopAnalysisWaiting = loopAnalysisWaiting;
        latestUIState.loopAnalysisFailed = loopAnalysisFailed;
        {
            std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
            latestUIState.hasPendingMixReview = pendingWholeSongReviewAvailable;
            latestUIState.pendingMixReviewTrackCount = static_cast<int>(pendingWholeSongDirectives.size());
        }
        latestUIState.offlineRenderMetering = atomicOfflineRenderMetering.load(std::memory_order_relaxed);
        const float listenSec = static_cast<float>(masterListenElapsedTicks) / 25.0f;
        const double curBpm = std::clamp(atomicHostBpm.load(std::memory_order_relaxed), 60.0, 200.0);
        latestUIState.masterListenSeconds = masterListeningActive ? listenSec : 0.0f;
        latestUIState.masterListenBars = masterListeningActive
            ? static_cast<int>(std::floor((static_cast<double>(listenSec) * curBpm) / 240.0))
            : 0;
        latestUIState.masterDirectedTrackCount = masterLastDirectedCount;
        latestUIState.receivedMasterDirective = hasMasterDirectedGain;
        latestUIState.stemRescueActive = stemRemix && !atomicLinkedMultiTrack.load(std::memory_order_relaxed);
        latestUIState.stemTelemetry = panProcessor.getStemTelemetry();
        for (size_t k = 0; k < 6; ++k)
            latestUIState.aiEq6Db[k] = atomicAiEq6Db[k].load(std::memory_order_relaxed);
        latestUIState.aiCompGrDb = atomicAiCompGrDb.load(std::memory_order_relaxed);
        latestUIState.resolvedStudioFlavor = solverOut.resolvedStudioFlavor;
        latestUIState.stemGroupLevels = solverOut.stemGroupLevels;
        latestUIState.airLiftDb = solverOut.recommendedAirLiftDb;
        latestUIState.vocalRiderDb = solverOut.vocalRiderTrimDb;
        latestUIState.phaseGuardActive = solverOut.phaseGuardTriggered;
        latestUIState.masterBusMode = isMaster;
        latestUIState.masterLinked = masterState.masterActive && !isMaster;
        latestUIState.refLoaded = masterState.refLoaded;
        latestUIState.refName = juce::String(masterState.refName);
        latestUIState.autoMixDynamicMode = (apvts.getRawParameterValue("autoMixDynamic")->load() > 0.5f);
        latestUIState.autoMixAbAvailable = hasAutoMixAbSnapshots || (isMaster && masterLastDirectedCount > 0);
        latestUIState.autoMixAbShowingPre = autoMixAbShowingPre;
        latestUIState.autoMixHasCachedSong = !cachedSongSummary.empty() || (cachedMasterFrames > 0);
        if (isBlindAutoMasterAB()
            && (!isMaster
                || std::clamp(static_cast<int>(apvts.getRawParameterValue("genre")->load()), 0,
                              static_cast<int>(aiautopan::GenreProfile::Count) - 1) != blindAutoMasterGenre
                || std::clamp(static_cast<int>(apvts.getRawParameterValue("mixIntent")->load()), 0, 5) != blindAutoMasterIntent
                || std::clamp(static_cast<int>(apvts.getRawParameterValue("autoMasterCharacter")->load()), 0, 2) != blindAutoMasterCharacter
                || static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load()) != blindAutoMasterLufsTarget
                || !activeAutoMasterContextValid
                || activeAutoMasterGenre != blindAutoMasterGenre
                || activeAutoMasterIntent != blindAutoMasterIntent
                || activeAutoMasterLufsTarget != blindAutoMasterLufsTarget
                || activeAutoMasterProfile.character != blindAutoMasterCharacter
                || !activeAutoMasterProfile.valid))
            endBlindAutoMasterAB();
        const int curLufsIdx = static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load());
        if (isMaster && cachedMasterFrames > 0)
        {
            if (lastAutoReSolveLufsIdx >= 0 && (lastAutoReSolveLufsIdx != curLufsIdx || lastAutoReSolveGenreIdx != genreIdx))
                reSolveCachedWholeSongAutoMix();
            lastAutoReSolveLufsIdx = curLufsIdx;
            lastAutoReSolveGenreIdx = genreIdx;
        }
        else
        {
            lastAutoReSolveLufsIdx = curLufsIdx;
            lastAutoReSolveGenreIdx = genreIdx;
        }
        const bool blindAutoMasterAB = isBlindAutoMasterAB();
        const bool autoMasterOn = blindAutoMasterAB
            ? atomicBlindAutoMasterCandidateShowing.load(std::memory_order_relaxed)
            : (apvts.getRawParameterValue("autoMasterEnabled")->load() > 0.5f);
        const float autoMasterAmtPct = apvts.getRawParameterValue("autoMasterAmount")->load();
        const bool autoMasterMatch = blindAutoMasterAB
            || (apvts.getRawParameterValue("autoMasterMatchBypass")->load() > 0.5f);
        if (isMaster && activeAutoMasterProfile.valid)
        {
            if (!aiautopan::isSafeAutoMasterProfile(activeAutoMasterProfile))
            {
                wholeSongProposalSafetyError.store(true, std::memory_order_relaxed);
                activeAutoMasterProfile.valid = false;
            }
            pushAutoMasterProfileToAtomics(activeAutoMasterProfile);
        }
        atomicAutoMasterActive.store(isMaster && activeAutoMasterProfile.valid && autoMasterOn && autoMasterAmtPct > 0.5f, std::memory_order_relaxed);
        atomicAutoMasterMatchBypass.store(isMaster && activeAutoMasterProfile.valid && !autoMasterOn && autoMasterMatch, std::memory_order_relaxed);

        // v84.0: Macro-Dynamic Section Mastering + Closed-Loop LUFS-I Servo (±1.8 dB)
        const int secIdx = (solverOut.detectedSection == aiautopan::MixSection::Drop) ? 0
                         : (solverOut.detectedSection == aiautopan::MixSection::Breakdown ? 1
                         : (solverOut.detectedSection == aiautopan::MixSection::Buildup ? 2 : -1));
        atomicAmSectionIdx.store(isMaster ? secIdx : -1, std::memory_order_relaxed);
        if (isMaster && activeAutoMasterProfile.valid && autoMasterOn && features.integratedLufs > -55.0f)
        {
            const auto target = static_cast<aiautopan::LoudnessTarget>(
                std::clamp(curLufsIdx, 0, static_cast<int>(aiautopan::LoudnessTarget::Count) - 1));
            const float tgtL = aiautopan::getLoudnessTargetLufs(target);
            const float errL = std::clamp(tgtL - features.integratedLufs, -1.8f, 1.8f);
            closedLoopLufsServoDb = std::clamp(closedLoopLufsServoDb + 0.03f * (errL - closedLoopLufsServoDb), -1.8f, 1.8f);
        }
        else
        {
            closedLoopLufsServoDb = 0.0f;
        }
        atomicAmLufsServoDb.store(closedLoopLufsServoDb, std::memory_order_relaxed);
        const uint64_t previewEpoch = isPendingMasterPreviewActive()
            ? masterPreviewLifecycle.activeEpoch() : 0;
        if (previewEpoch != timerPreviewEpoch)
        {
            previewLufsServoDb = 0.0f;
            timerPreviewEpoch = previewEpoch;
        }
        if (previewEpoch != 0 && isMaster && autoMasterOn && features.integratedLufs > -55.0f)
        {
            const auto target = static_cast<aiautopan::LoudnessTarget>(
                std::clamp(curLufsIdx, 0, static_cast<int>(aiautopan::LoudnessTarget::Count) - 1));
            const float errL = std::clamp(aiautopan::getLoudnessTargetLufs(target)
                                          - features.integratedLufs, -1.8f, 1.8f);
            previewLufsServoDb = std::clamp(previewLufsServoDb + 0.03f * (errL - previewLufsServoDb), -1.8f, 1.8f);
        }
        else
            previewLufsServoDb = 0.0f;
        atomicPreviewServoEpoch.store(0, std::memory_order_release);
        atomicPreviewLufsServoDb.store(previewLufsServoDb, std::memory_order_relaxed);
        atomicPreviewServoEpoch.store(previewEpoch, std::memory_order_release);

        // v84.0: Track VocalLead's top harmonic bin in 400..4000 Hz for dynamic spectral vocal-pocket tracking
        float voxPeakHz = 1800.0f;
        float voxPeakVal = 0.04f;
        for (const auto& t : allTracks)
        {
            if (t.isActive && t.role == aiautopan::InstrumentRole::VocalLead)
            {
                for (int b = 12; b <= 21; ++b)
                {
                    if (t.bands24[static_cast<size_t>(b)] > voxPeakVal)
                    {
                        voxPeakVal = t.bands24[static_cast<size_t>(b)];
                        voxPeakHz = aiautopan::kBand24CenterHz[static_cast<size_t>(b)];
                    }
                }
                break;
            }
        }
        atomicLeadPocketCenterHz.store(voxPeakHz, std::memory_order_relaxed);
        latestUIState.autoMasterEnabled = autoMasterOn;
        latestUIState.autoMasterAmountPct = autoMasterAmtPct;
        latestUIState.autoMasterMatchBypass = autoMasterMatch;
        latestUIState.masterLimiterGrDb = isMaster ? panProcessor.getMasterLimiterGrDb() : 0.0f;
        for (int b = 0; b < 3; ++b)
            latestUIState.masterMbGrDb[static_cast<size_t>(b)] = isMaster ? panProcessor.getMasterMbGrDb(b) : 0.0f;
        latestUIState.autoMasterProfile = activeAutoMasterProfile;
        latestUIState.demoModeActive = demoModeActive;
        latestUIState.demoExpired = atomicDemoExpired.load(std::memory_order_relaxed);
        latestUIState.unlockedByLicense = demoUnlockedByLicense;
        latestUIState.demoDaysRemaining = atomicDemoDaysRemaining.load(std::memory_order_relaxed);
        for (size_t band = 0; band < latestUIState.unmask24Db.size(); ++band)
            latestUIState.unmask24Db[band] = skipProcessing ? 0.0f
                : atomicAppliedUnmask24Db[band].load(std::memory_order_relaxed);
        latestUIState.canUndo = canUndoMix();
        latestUIState.canRedo = canRedoMix();
        latestUIState.deltaListenActive = atomicDeltaListen.load(std::memory_order_relaxed);
        latestUIState.listenRefActive = atomicListenRef.load(std::memory_order_relaxed);
        latestUIState.codecAuditionMode = codecAuditionMode.load(std::memory_order_relaxed);
        latestUIState.localRefAudioReady = (activeRefSlot.load(std::memory_order_relaxed) >= 0);
        latestUIState.refChorusLoopOnly = atomicRefChorusLoopOnly.load(std::memory_order_relaxed);
        latestUIState.activeRefBankSlot = currentRefBankSlot.load(std::memory_order_relaxed);
        for (size_t s = 0; s < 3; ++s)
        {
            latestUIState.refBankSlotLoaded[s] = (refBankSlots[s] != nullptr && refBankSlots[s]->valid);
            latestUIState.refBankNames[s] = latestUIState.refBankSlotLoaded[s]
                ? juce::String(refBankSlots[s]->profile.fileName)
                : juce::String("(Empty)");
        }
        for (size_t k = 0; k < 6; ++k)
            latestUIState.userEq6OffsetsDb[k] = sectionEffectsActive
                ? sectionTrimForTick.eq6Db[k]
                : atomicUserEq6OffsetDb[k].load(std::memory_order_relaxed);
        latestUIState.linearPhaseMasterActive = apvts.getRawParameterValue("linearPhaseMaster")->load() > 0.5f;
        latestUIState.overSquashGuardActive = solverOut.overSquashGuardTriggered;
        latestUIState.externalSidechainActive = atomicExtSidechainActive.load(std::memory_order_relaxed);
        latestUIState.recordAiToHostActive = atomicRecordAiToHost.load(std::memory_order_relaxed);
        latestUIState.headphoneCrossfeedActive = apvts.getRawParameterValue("headphoneCrossfeed")->load() > 0.5f;
        latestUIState.sectionSceneMorphActive = sectionMorphOn;
        latestUIState.refMatchPercent = apvts.getRawParameterValue("refMatchAmount")->load();
        latestUIState.localSoloActive = atomicLocalSolo.load(std::memory_order_relaxed);
        latestUIState.localMuteActive = atomicLocalMute.load(std::memory_order_relaxed);
        latestUIState.standaloneTransportVisible = isStandaloneAppWrapper() || standaloneSource.hasSource();
        {
            const auto* stSnapshot = standaloneSource.currentOnMessageThread();
            const auto* stD = stSnapshot != nullptr ? stSnapshot->source.get() : nullptr;
            latestUIState.standaloneFileLoaded = (stD != nullptr);
            latestUIState.standalonePlaying = (standalonePlaybackState.load(std::memory_order_relaxed) & 1u) != 0;
            latestUIState.standaloneLooping = atomicStandaloneLooping.load(std::memory_order_relaxed);
            latestUIState.standaloneRecording = atomicStandaloneRecording.load(std::memory_order_relaxed);
            latestUIState.standaloneBuffering = standaloneBuffering.load(std::memory_order_relaxed);
            latestUIState.standaloneReadError = standaloneReadError.load(std::memory_order_relaxed);
            latestUIState.standaloneRecordingInterrupted = standaloneRecordingInterrupted.load(std::memory_order_acquire);
            latestUIState.standaloneRecordingWriteFailed = standaloneRecordingWriteFailed.load(std::memory_order_acquire);
            latestUIState.standaloneRecordingRateChanged = standaloneRecordingRateChanged.load(std::memory_order_acquire);
            if (stD != nullptr && stD->getLength() > 1)
            {
                const auto tot = stD->getLength();
                latestUIState.standalonePosition01 = std::clamp(static_cast<float>(standalonePositionSnapshot.load(std::memory_order_relaxed)), 0.0f, 1.0f);
                latestUIState.standaloneDurationSec = static_cast<float>(static_cast<double>(tot) / std::max(8000.0, stD->getSampleRate()));
                latestUIState.standaloneFileName = stD->getFileName();
            }
            else
            {
                latestUIState.standalonePosition01 = 0.0f;
                latestUIState.standaloneDurationSec = 0.0f;
                latestUIState.standaloneFileName = {};
            }
        }
        latestUIState.batchRenderActive = batchActive.load(std::memory_order_relaxed);
        latestUIState.batchRenderCompleted = batchFinishedFlag.load(std::memory_order_relaxed);
        latestUIState.batchRenderProgress01 = batchProgress01.load(std::memory_order_relaxed);
        if (latestUIState.batchRenderCompleted)
        {
            std::lock_guard<std::mutex> lkB(batchMutex);
            latestUIState.lastBatchResult = lastBatchRenderResult;
        }
        latestUIState.lufsHistory = lufsHistoryRing;
        latestUIState.grHistory = grHistoryRing;
        latestUIState.unmaskBandGainsDb = solverOut.unmaskBandGainsDb;
        latestUIState.refBands = masterState.refBands;
        latestUIState.referenceWidth = masterState.refStereoWidth;
        latestUIState.referenceLufsEstimate = masterState.refLufs;
        latestUIState.mixLRBalance = solverOut.mixLRBalance;
        latestUIState.maskingScore = solverOut.maskingScore;
        latestUIState.analysisChangeCheckAvailable = !mixBus.hasLockIssue() && cachedAnalysisBaselineAvailable;
        latestUIState.analysisChangesDetected = false;
        latestUIState.analysisFreshness = mixBus.hasLockIssue()
            ? "Analysis change check unavailable: linked-track synchronization failed."
            : cachedAnalysisBaselineAvailable
                ? describeAnalysisChanges(cachedAnalysisBaseline, allTracks, &latestUIState.analysisChangesDetected)
                : "No linked-track baseline is available for this analysis.";
        latestUIState.hostBpm = atomicHostBpm.load(std::memory_order_relaxed);
        latestUIState.monoCheckActive = monoCheck;
        latestUIState.masterLatencySamples = atomicLatencySamples.load(std::memory_order_relaxed);
        latestUIState.allTracks = std::move(allTracks);
        latestUIState.mixDoctorAlerts = solverOut.mixDoctorAlerts;
    }
}

void AIAutoPanAudioProcessor::applyGenrePresetDefaults(int genreIndex)
{
    const auto& g = aiautopan::getGenreSettings(static_cast<aiautopan::GenreProfile>(genreIndex));
    if (auto* p = apvts.getParameter("bassMonoFreq"))
        p->setValueNotifyingHost(p->convertTo0to1(g.defaultBassMonoHz));
}

bool AIAutoPanAudioProcessor::loadReferenceTrack(const juce::File& file)
{
    return loadReferenceTrackIntoSlot(file, currentRefBankSlot.load(std::memory_order_relaxed));
}

bool AIAutoPanAudioProcessor::installCodecAudition(std::shared_ptr<const aiautopan::CodecAuditionData> data)
{
    if (!data || !std::isfinite(data->sampleRate) || data->sampleRate < 8000.0 || data->sampleRate > 192000.0
        || data->original.getNumChannels() != 2 || data->encoded.getNumChannels() != 2
        || data->original.getNumSamples() < 2
        || data->original.getNumSamples() > static_cast<int>(data->sampleRate * 30.0)
        || data->encoded.getNumSamples() != data->original.getNumSamples()
        || getCodecAuditionMode() != 0 || codecAuditionFading.load(std::memory_order_acquire))
        return false;
    codecAuditionSource.publish(std::move(data));
    return true;
}

bool AIAutoPanAudioProcessor::setCodecAuditionMode(int mode) noexcept
{
    if (mode == 0)
    {
        stopCodecAudition();
        return true;
    }
    const auto* snapshot = codecAuditionSource.currentOnMessageThread();
    if ((mode < 1 || mode > 3) || snapshot == nullptr || snapshot->source == nullptr
        || std::abs(snapshot->source->sampleRate - codecAuditionHostRate.load(std::memory_order_relaxed)) > 0.5
        || !atomicMasterBusMode.load(std::memory_order_relaxed) || isNonRealtime()
        || atomicListenRef.load(std::memory_order_relaxed) || isPendingMasterPreviewActive()
        || apvts.getRawParameterValue("aiBypass")->load(std::memory_order_relaxed) > 0.5f)
        return false;
    codecAuditionMode.store(mode, std::memory_order_release);
    return true;
}

bool AIAutoPanAudioProcessor::loadReferenceTrackIntoSlot(const juce::File& file, int slotIdx)
{
    const int bankIdx = std::clamp(slotIdx, 0, 2);
    const auto ref = aiautopan::ReferenceAnalyzer::analyzeFile(file);
    if (!ref.valid)
        return false;

    auto loadedAudio = aiautopan::ReferenceAnalyzer::loadAudioForAudition(file, ref.estimatedLufs);
    if (loadedAudio && loadedAudio->valid)
    {
        loadedAudio->profile = ref;
        if (refBankSlots[static_cast<size_t>(bankIdx)])
            retiredRefBuffers.push_back(std::move(refBankSlots[static_cast<size_t>(bankIdx)]));
        refBankSlots[static_cast<size_t>(bankIdx)] = loadedAudio;
    }

    selectReferenceBankSlot(bankIdx);
    return true;
}

void AIAutoPanAudioProcessor::selectReferenceBankSlot(int slotIdx)
{
    const int bankIdx = std::clamp(slotIdx, 0, 2);
    currentRefBankSlot.store(bankIdx, std::memory_order_relaxed);
    const auto& bankPtr = refBankSlots[static_cast<size_t>(bankIdx)];
    if (!bankPtr || !bankPtr->valid)
        return;

    const int curSlot = activeRefSlot.load(std::memory_order_relaxed);
    const int nextSlot = (curSlot == 0) ? 1 : 0;
    if (refAudioSlots[static_cast<size_t>(nextSlot)])
        retiredRefBuffers.push_back(std::move(refAudioSlots[static_cast<size_t>(nextSlot)]));
    refAudioSlots[static_cast<size_t>(nextSlot)] = bankPtr;
    activeRefSlot.store(nextSlot, std::memory_order_release);
    freeRunRefSamplePos = static_cast<double>(bankPtr->chorusLoopStartSample);

    retiredRefBuffers.erase(
        std::remove_if(retiredRefBuffers.begin(), retiredRefBuffers.end(),
                       [](const auto& p) { return !p || p.use_count() <= 1; }),
        retiredRefBuffers.end());

    const auto& prof = bankPtr->profile;
    mixBus.publishReferenceTarget(prof.fileName, prof.bandEnergies, prof.avgStereoWidth, true,
                                  prof.estimatedLufs, prof.estimatedPlr, prof.bands24);
}

void AIAutoPanAudioProcessor::clearReferenceTrack()
{
    const int bankIdx = std::clamp(currentRefBankSlot.load(std::memory_order_relaxed), 0, 2);
    if (refBankSlots[static_cast<size_t>(bankIdx)])
        retiredRefBuffers.push_back(std::move(refBankSlots[static_cast<size_t>(bankIdx)]));
    atomicListenRef.store(false, std::memory_order_relaxed);
    activeRefSlot.store(-1, std::memory_order_release);
    std::array<float, aiautopan::kNumFreqBands> empty {};
    std::array<float, aiautopan::kNumBands24> empty24 {};
    mixBus.publishReferenceTarget("", empty, 0.5f, false, -9.5f, 7.5f, empty24);
}

void AIAutoPanAudioProcessor::applyLocalAutoFix()
{
    ScopedGlobalSuppress suppress(*this, true);
    pushLocalUndoSnapshot();
    auto setParam = [&](const char* id, float plainVal) {
        if (auto* p = apvts.getParameter(id))
        {
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(plainVal));
            p->endChangeGesture();
        }
    };

    // Inspect current diagnostics to tailor fixes smartly
    bool hasResonance = false;
    bool hasHighMasking = false;
    bool hasLRSkew = false;
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        hasLRSkew = (std::abs(latestUIState.mixLRBalance) > 0.25f);
        hasHighMasking = (latestUIState.maskingScore > 0.40f);
        for (const auto& t : latestUIState.allTracks)
            if (t.isActive && t.resonanceSeverity > 0.40f)
                hasResonance = true;
    }

    // 1. Ensure AI engine is actually active (not bypassed, muted wet, or stuck in Manual/Lock)
    setParam("aiBypass", 0.0f);
    setParam("mode", static_cast<float>(OperatingMode::AIAuto));
    const float curMix = apvts.getRawParameterValue("mix")->load();
    if (curMix < 50.0f)
        setParam("mix", 100.0f);

    // 2. Enable all safety & club-compatibility guards
    setParam("phaseGuard", 1.0f);
    setParam("phaseAlign", 1.0f);
    setParam("midSideUnmask", 1.0f);
    setParam("autoHpfEnabled", 1.0f);
    setParam("bassMonoEnabled", 1.0f);
    setParam("vocalClean", 1.0f);
    setParam("inputGuard", 1.0f);
    setParam("noteClashFix", 1.0f);
    setParam("mixStyle", 0.0f);
    setParam("mixHeadroom", 1.0f);
    setParam("monoCheck", 0.0f);
    setParam("monitorMode", 0.0f); // Reset monitor to Studio Flat so mix isn't skewed!

    // 3. Dynamically raise Unmasking, De-Harsh, Sidechain, and Spread based on live issues
    const float curUnmask = apvts.getRawParameterValue("unmaskAmount")->load();
    setParam("unmaskAmount", hasHighMasking ? std::max(curUnmask, 78.0f) : std::max(curUnmask, 65.0f));

    const float curDeHarsh = apvts.getRawParameterValue("deHarshAmount")->load();
    setParam("deHarshAmount", hasResonance ? std::max(curDeHarsh, 75.0f) : std::max(curDeHarsh, 58.0f));

    const float curSc = apvts.getRawParameterValue("sidechainAmount")->load();
    setParam("sidechainAmount", std::max(curSc, 48.0f));

    const float curAiEq = apvts.getRawParameterValue("aiEqAmount")->load();
    setParam("aiEqAmount", hasHighMasking ? std::max(curAiEq, 80.0f) : std::max(curAiEq, 68.0f));

    const float curAiComp = apvts.getRawParameterValue("aiCompAmount")->load();
    setParam("aiCompAmount", std::max(curAiComp, 58.0f));

    // v32.9: Tame excessive FX wash / coloration and clear 310 Hz mud when masking is high
    if (hasHighMasking)
    {
        const float curMud = apvts.getRawParameterValue("mudVacuum")->load();
        setParam("mudVacuum", std::max(curMud, 52.0f));
    }
    if (apvts.getRawParameterValue("reverbAmount")->load() > 25.0f)
        setParam("reverbAmount", 25.0f);
    if (apvts.getRawParameterValue("delayAmount")->load() > 25.0f)
        setParam("delayAmount", 25.0f);
    if (apvts.getRawParameterValue("saturationAmount")->load() > 25.0f)
        setParam("saturationAmount", 25.0f);

    if (hasLRSkew || hasHighMasking)
    {
        const float curSpread = apvts.getRawParameterValue("spread")->load();
        setParam("spread", std::max(curSpread, 88.0f));
    }
}

std::vector<AIAutoPanAudioProcessor::ProblemSpot> AIAutoPanAudioProcessor::getProblemSpots() const
{
    std::vector<ProblemSpot> spots;
    {
        std::lock_guard<std::mutex> lk(spotMutex);
        spots = problemSpots;
    }
    std::stable_sort(spots.begin(), spots.end(),
                     [](const ProblemSpot& a, const ProblemSpot& b) { return a.ppq < b.ppq; });
    return spots;
}

void AIAutoPanAudioProcessor::clearProblemSpots()
{
    std::lock_guard<std::mutex> lk(spotMutex);
    problemSpots.clear();
}

void AIAutoPanAudioProcessor::applyMixDoctorAutoFix()
{
    gsResync.store(true);
    applyLocalAutoFix();
    autoFixBroadcastRequested.store(true, std::memory_order_release);
    triggerMixReoptimize();
}

void AIAutoPanAudioProcessor::toggleABSlot()
{
    ScopedGlobalSuppress suppress(*this, true);
    gsResync.store(true);
    if (!currentSlotIsB)
    {
        abSlotA = apvts.copyState();
        currentSlotIsB = true;
        if (abSlotB.isValid())
            apvts.replaceState(abSlotB.createCopy());
    }
    else
    {
        abSlotB = apvts.copyState();
        currentSlotIsB = false;
        if (abSlotA.isValid())
            apvts.replaceState(abSlotA.createCopy());
    }
}

void AIAutoPanAudioProcessor::copyCurrentToOtherABSlot()
{
    if (!currentSlotIsB)
        abSlotB = apvts.copyState();
    else
        abSlotA = apvts.copyState();
}

void AIAutoPanAudioProcessor::selectMixSlot(int slotIdx)
{
    ScopedGlobalSuppress suppress(*this, true);
    gsResync.store(true);
    const int target = std::clamp(slotIdx, 0, 2);
    if (target == activeMixSlot)
        return;

    // Save current full mix state into outgoing slot before switching
    auto curState = apvts.copyState();
    appendSolvedMixStateToTree(curState);
    mixSlots[static_cast<size_t>(activeMixSlot)] = curState;

    activeMixSlot = target;
    currentSlotIsB = (activeMixSlot == 1);

    if (mixSlots[static_cast<size_t>(activeMixSlot)].isValid())
    {
        auto restored = mixSlots[static_cast<size_t>(activeMixSlot)].createCopy();
        apvts.replaceState(restored);
        restoreSolvedMixStateFromTree(restored);
    }
    triggerMixReoptimize();
}

void AIAutoPanAudioProcessor::cycleMixSlot()
{
    selectMixSlot((activeMixSlot + 1) % 3);
}

bool AIAutoPanAudioProcessor::savePresetToFile(const juce::File& file)
{
    auto state = apvts.copyState();
    appendSolvedMixStateToTree(state);
    if (auto xml = state.createXml())
        return xml->writeTo(file);
    return false;
}

bool AIAutoPanAudioProcessor::loadPresetFromFile(const juce::File& file)
{
    if (!file.existsAsFile())
        return false;
    if (auto xml = juce::XmlDocument::parse(file))
    {
        if (xml->hasTagName(apvts.state.getType()))
        {
            clearProposalUndoGuard();
            ScopedGlobalSuppress suppress(*this, true);
            auto tree = juce::ValueTree::fromXml(*xml);
            migrateLegacyMixStyleInTree(tree);
            apvts.replaceState(tree);
            restoreSolvedMixStateFromTree(tree);
            gsResync.store(true); // loading a per-track preset must not overwrite other instances
            return true;
        }
    }
    return false;
}

bool AIAutoPanAudioProcessor::saveGlobalMixSnapshot(const juce::File& file)
{
    juce::ValueTree mixTree("AIAutoPanGlobalMix");
    mixTree.setProperty("genre", static_cast<int>(apvts.getRawParameterValue("genre")->load()), nullptr);
    mixTree.setProperty("spread", apvts.getRawParameterValue("spread")->load(), nullptr);
    mixTree.setProperty("unmaskAmount", apvts.getRawParameterValue("unmaskAmount")->load(), nullptr);
    mixTree.setProperty("sidechainAmount", apvts.getRawParameterValue("sidechainAmount")->load(), nullptr);
    mixTree.setProperty("mixStyle", static_cast<int>(apvts.getRawParameterValue("mixStyle")->load()), nullptr);
    mixTree.setProperty("mixIntent", static_cast<int>(apvts.getRawParameterValue("mixIntent")->load()), nullptr);
    mixTree.setProperty("vocalForwardDb", apvts.getRawParameterValue("vocalForwardDb")->load(), nullptr);
    mixTree.setProperty("lowEndWeightDb", apvts.getRawParameterValue("lowEndWeightDb")->load(), nullptr);
    mixTree.setProperty("depthAmount", apvts.getRawParameterValue("depthAmount")->load(), nullptr);
    mixTree.setProperty("widthAmount", apvts.getRawParameterValue("widthAmount")->load(), nullptr);
    mixTree.setProperty("deHarshAmount", apvts.getRawParameterValue("deHarshAmount")->load(), nullptr);
    mixTree.setProperty("aiEqAmount", apvts.getRawParameterValue("aiEqAmount")->load(), nullptr);
    mixTree.setProperty("aiCompAmount", apvts.getRawParameterValue("aiCompAmount")->load(), nullptr);
    if (auto xml = mixTree.createXml())
        return xml->writeTo(file);
    return false;
}

bool AIAutoPanAudioProcessor::loadGlobalMixSnapshot(const juce::File& file)
{
    if (!file.existsAsFile())
        return false;
    if (auto xml = juce::XmlDocument::parse(file))
    {
        if (xml->hasTagName("AIAutoPanGlobalMix"))
        {
            auto t = juce::ValueTree::fromXml(*xml);
            const int g = static_cast<int>(t.getProperty("genre", 0));
            const float sp = static_cast<float>(t.getProperty("spread", 85.0f));
            const float un = static_cast<float>(t.getProperty("unmaskAmount", 55.0f));
            const float sc = static_cast<float>(t.getProperty("sidechainAmount", 40.0f));
            const int intent = std::clamp(static_cast<int>(t.getProperty("mixIntent", 0)), 0, 5);
            const float po = static_cast<float>(t.getProperty("aiPolish", 75.0f));
            const float dp = static_cast<float>(t.getProperty("depthAmount", 40.0f));
            const float wd = static_cast<float>(t.getProperty("widthAmount", 50.0f));
            const float dh = static_cast<float>(t.getProperty("deHarshAmount", 45.0f));
            const float ot = static_cast<float>(t.getProperty("ottAmount", 25.0f));

            mixBus.broadcastGlobalMixRecall(g, sp * 0.01f, un * 0.01f, sc * 0.01f, po, dp, wd, dh, ot);
            if (auto* intentParam = apvts.getParameter("mixIntent"))
                intentParam->setValueNotifyingHost(intentParam->convertTo0to1(static_cast<float>(intent)));

            // Also recall saved per-track AI Mix Director directives if present!
            std::vector<aiautopan::SharedTrackDirective> savedDirs;
            for (int c = 0; c < t.getNumChildren(); ++c)
            {
                auto child = t.getChild(c);
                if (child.hasType("TrackDirective"))
                {
                    aiautopan::SharedTrackDirective d;
                    d.valid = 1;
                    d.targetInstanceId = static_cast<uint64_t>(static_cast<int64_t>(child.getProperty("instanceId", 0)));
                    d.assignedRole = static_cast<int32_t>(child.getProperty("role", 0));
                    d.assignedPan = static_cast<float>(child.getProperty("pan", 0.0f));
                    d.assignedGainDb = static_cast<float>(child.getProperty("gainDb", 0.0f));
                    d.spread = static_cast<float>(child.getProperty("spread", 85.0f));
                    d.unmaskAmount = static_cast<float>(child.getProperty("unmask", 55.0f));
                    d.sidechainAmount = static_cast<float>(child.getProperty("sidechain", 40.0f));
                    d.deHarshAmount = static_cast<float>(child.getProperty("deHarsh", 45.0f));
                    d.deEssAmount = static_cast<float>(child.getProperty("deEss", 45.0f));
                    d.ottAmount = static_cast<float>(child.getProperty("ott", 25.0f));
                    d.transientAmount = static_cast<float>(child.getProperty("transient", 35.0f));
                    d.saturationAmount = static_cast<float>(child.getProperty("saturation", 25.0f));
                    d.subEnhance = static_cast<float>(child.getProperty("subEnhance", 35.0f));
                    d.airLift = static_cast<float>(child.getProperty("airLift", 35.0f));
                    d.depthAmount = static_cast<float>(child.getProperty("depth", 40.0f));
                    d.widthAmount = static_cast<float>(child.getProperty("width", 50.0f));
                    d.delayAmount = static_cast<float>(child.getProperty("delay", 20.0f));
                    d.reverbAmount = static_cast<float>(child.getProperty("reverb", 20.0f));
                    d.tightenAmount = static_cast<float>(child.getProperty("tighten", 30.0f));
                    d.mudVacuum = static_cast<float>(child.getProperty("mudVacuum", 45.0f));
                    d.parallelPunch = static_cast<float>(child.getProperty("parallelPunch", 30.0f));
                    d.doublerAmount = static_cast<float>(child.getProperty("doubler", 25.0f));
                    d.bassMonoFreq = static_cast<float>(child.getProperty("bassMonoFreq", 140.0f));
                    d.aiPolish = static_cast<float>(child.getProperty("aiPolish", 75.0f));
                    d.aiEqAmount = static_cast<float>(child.getProperty("aiEq", 65.0f));
                    d.aiCompAmount = static_cast<float>(child.getProperty("aiComp", 55.0f));
                    for (int k = 0; k < 6; ++k)
                        d.assignedEq6Db[k] = static_cast<float>(child.getProperty("eq6_" + juce::String(k), 0.0f));
                    d.assignedCompThreshDb = static_cast<float>(child.getProperty("compThresh", -16.0f));
                    d.assignedCompRatio = static_cast<float>(child.getProperty("compRatio", 2.6f));
                    d.assignedCompAttackMs = static_cast<float>(child.getProperty("compAtk", 12.0f));
                    d.assignedCompReleaseMs = static_cast<float>(child.getProperty("compRel", 80.0f));
                    d.assignedCompMakeupDb = static_cast<float>(child.getProperty("compMakeup", 0.0f));
                    d.assignedCompMix = static_cast<float>(child.getProperty("compMix", 0.55f));
                    d.phaseGuard = static_cast<uint8_t>(static_cast<int>(child.getProperty("phaseGuard", 1)));
                    d.autoHpf = static_cast<uint8_t>(static_cast<int>(child.getProperty("autoHpf", 1)));
                    d.autoGain = static_cast<uint8_t>(static_cast<int>(child.getProperty("autoGain", 1)));
                    d.contrastSpace = static_cast<uint8_t>(static_cast<int>(child.getProperty("contrastSpace", 1)));
                    d.vocalRider = static_cast<uint8_t>(static_cast<int>(child.getProperty("vocalRider", 1)));
                    d.mixStyleMode = static_cast<uint8_t>(static_cast<int>(child.getProperty("mixStyleMode", 0)));
                    d.hasSeparatedMasking24 = static_cast<uint8_t>(
                        static_cast<int>(child.getProperty("separatedMasking24", 0)));
                    for (int b24 = 0; b24 < aiautopan::kNumBands24; ++b24)
                    {
                        d.assignedUnmask24Db[b24] = static_cast<float>(child.getProperty("u24_" + juce::String(b24), 0.0f));
                        d.assignedMasking24Db[b24] = static_cast<float>(child.getProperty("m24_" + juce::String(b24), 0.0f));
                    }
                    d.assignedHpfHz = static_cast<float>(child.getProperty("hpfHz", 0.0f));
                    d.assignedPhaseDelayMs = static_cast<float>(child.getProperty("phaseDelayMs", 0.0f));
                    d.assignedPhaseInvert = static_cast<uint8_t>(static_cast<int>(child.getProperty("phaseInv", 0)));
                    savedDirs.push_back(d);
                }
            }
            if (!savedDirs.empty() && !mixBus.publishPerTrackDirectives(savedDirs))
                return false;

            return true;
        }
    }
    return false;
}

bool AIAutoPanAudioProcessor::recallLastAutoSavedMix()
{
    const auto docs = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory);
    const auto smartFile = docs.getChildFile("SmartassVST").getChildFile("AutoSavedMixes").getChildFile("LastAutoMix.aiautopanmix");
    if (smartFile.existsAsFile())
        return loadGlobalMixSnapshot(smartFile);
    const auto legacyFile = docs.getChildFile("AIAutoPan").getChildFile("AutoSavedMixes").getChildFile("LastAutoMix.aiautopanmix");
    return loadGlobalMixSnapshot(legacyFile);
}

void AIAutoPanAudioProcessor::autoSaveLastMixToDisk(const std::vector<aiautopan::SharedTrackDirective>& directives)
{
    auto dir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                   .getChildFile("SmartassVST")
                   .getChildFile("AutoSavedMixes");
    dir.createDirectory();

    juce::ValueTree mixTree("AIAutoPanGlobalMix");
    mixTree.setProperty("savedAt", juce::Time::getCurrentTime().toISO8601(true), nullptr);
    mixTree.setProperty("genre", static_cast<int>(apvts.getRawParameterValue("genre")->load()), nullptr);
    mixTree.setProperty("spread", apvts.getRawParameterValue("spread")->load(), nullptr);
    mixTree.setProperty("unmaskAmount", apvts.getRawParameterValue("unmaskAmount")->load(), nullptr);
    mixTree.setProperty("sidechainAmount", apvts.getRawParameterValue("sidechainAmount")->load(), nullptr);
    mixTree.setProperty("mixStyle", static_cast<int>(apvts.getRawParameterValue("mixStyle")->load()), nullptr);
    mixTree.setProperty("mixIntent", static_cast<int>(apvts.getRawParameterValue("mixIntent")->load()), nullptr);
    mixTree.setProperty("vocalForwardDb", apvts.getRawParameterValue("vocalForwardDb")->load(), nullptr);
    mixTree.setProperty("lowEndWeightDb", apvts.getRawParameterValue("lowEndWeightDb")->load(), nullptr);
    mixTree.setProperty("depthAmount", apvts.getRawParameterValue("depthAmount")->load(), nullptr);
    mixTree.setProperty("widthAmount", apvts.getRawParameterValue("widthAmount")->load(), nullptr);
    mixTree.setProperty("deHarshAmount", apvts.getRawParameterValue("deHarshAmount")->load(), nullptr);
    mixTree.setProperty("aiEqAmount", apvts.getRawParameterValue("aiEqAmount")->load(), nullptr);
    mixTree.setProperty("aiCompAmount", apvts.getRawParameterValue("aiCompAmount")->load(), nullptr);

    for (const auto& d : directives)
    {
        juce::ValueTree child("TrackDirective");
        child.setProperty("instanceId", static_cast<int64_t>(d.targetInstanceId), nullptr);
        child.setProperty("role", static_cast<int>(d.assignedRole), nullptr);
        child.setProperty("pan", d.assignedPan, nullptr);
        child.setProperty("gainDb", d.assignedGainDb, nullptr);
        child.setProperty("spread", d.spread, nullptr);
        child.setProperty("unmask", d.unmaskAmount, nullptr);
        child.setProperty("sidechain", d.sidechainAmount, nullptr);
        child.setProperty("deHarsh", d.deHarshAmount, nullptr);
        child.setProperty("deEss", d.deEssAmount, nullptr);
        child.setProperty("ott", d.ottAmount, nullptr);
        child.setProperty("transient", d.transientAmount, nullptr);
        child.setProperty("saturation", d.saturationAmount, nullptr);
        child.setProperty("subEnhance", d.subEnhance, nullptr);
        child.setProperty("airLift", d.airLift, nullptr);
        child.setProperty("depth", d.depthAmount, nullptr);
        child.setProperty("width", d.widthAmount, nullptr);
        child.setProperty("delay", d.delayAmount, nullptr);
        child.setProperty("reverb", d.reverbAmount, nullptr);
        child.setProperty("tighten", d.tightenAmount, nullptr);
        child.setProperty("mudVacuum", d.mudVacuum, nullptr);
        child.setProperty("parallelPunch", d.parallelPunch, nullptr);
        child.setProperty("doubler", d.doublerAmount, nullptr);
        child.setProperty("bassMonoFreq", d.bassMonoFreq, nullptr);
        child.setProperty("aiPolish", d.aiPolish, nullptr);
        child.setProperty("aiEq", d.aiEqAmount, nullptr);
        child.setProperty("aiComp", d.aiCompAmount, nullptr);
        for (int k = 0; k < 6; ++k)
            child.setProperty("eq6_" + juce::String(k), d.assignedEq6Db[k], nullptr);
        child.setProperty("compThresh", d.assignedCompThreshDb, nullptr);
        child.setProperty("compRatio", d.assignedCompRatio, nullptr);
        child.setProperty("compAtk", d.assignedCompAttackMs, nullptr);
        child.setProperty("compRel", d.assignedCompReleaseMs, nullptr);
        child.setProperty("compMakeup", d.assignedCompMakeupDb, nullptr);
        child.setProperty("compMix", d.assignedCompMix, nullptr);
        child.setProperty("phaseGuard", static_cast<int>(d.phaseGuard), nullptr);
        child.setProperty("autoHpf", static_cast<int>(d.autoHpf), nullptr);
        child.setProperty("autoGain", static_cast<int>(d.autoGain), nullptr);
        child.setProperty("contrastSpace", static_cast<int>(d.contrastSpace), nullptr);
        child.setProperty("vocalRider", static_cast<int>(d.vocalRider), nullptr);
        child.setProperty("mixStyleMode", static_cast<int>(d.mixStyleMode), nullptr);
        child.setProperty("separatedMasking24", static_cast<int>(d.hasSeparatedMasking24), nullptr);
        for (int b24 = 0; b24 < aiautopan::kNumBands24; ++b24)
        {
            child.setProperty("u24_" + juce::String(b24), d.assignedUnmask24Db[b24], nullptr);
            child.setProperty("m24_" + juce::String(b24), d.assignedMasking24Db[b24], nullptr);
        }
        child.setProperty("hpfHz", d.assignedHpfHz, nullptr);
        child.setProperty("phaseDelayMs", d.assignedPhaseDelayMs, nullptr);
        child.setProperty("phaseInv", static_cast<int>(d.assignedPhaseInvert), nullptr);
        mixTree.addChild(child, -1, nullptr);
    }

    if (auto xml = mixTree.createXml())
    {
        xml->writeTo(dir.getChildFile("LastAutoMix.aiautopanmix"));
        const auto stamp = juce::Time::getCurrentTime().formatted("%Y-%m-%d_%H-%M-%S");
        xml->writeTo(dir.getChildFile("AutoMix_" + stamp + ".aiautopanmix"));
    }
}

void AIAutoPanAudioProcessor::applyReleaseMasterPreset(int presetIdx)
{
    auto setP = [&](const char* id, float val) {
        if (auto* p = apvts.getParameter(id))
        {
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(val));
            p->endChangeGesture();
        }
    };

    // 0: Club WAV (-7 LUFS / Club Clip), 1: Spotify (-14 LUFS / Transp), 2: TikTok (-11 LUFS / Punch)
    setP("roleOverride", static_cast<float>(aiautopan::InstrumentRole::MasterBus) + 1.0f);
    setP("mixHeadroom", 0.0f); // Final Release Master export uses full target LUFS loudness!
    setP("linearPhaseMaster", 1.0f);
    setP("phaseGuard", 1.0f);
    setP("autoHpfEnabled", 1.0f);
    setP("bassMonoEnabled", 1.0f);
    setP("monoCheck", 0.0f);
    setP("monitorMode", 0.0f);

    if (presetIdx == 0) // Club WAV
    {
        setP("lufsTarget", 0.0f);
        setP("limiterChar", 2.0f);
        setP("bassMonoFreq", 150.0f);
        setP("mixStyle", 1.0f);
        setP("unmaskAmount", 65.0f);
    }
    else if (presetIdx == 1) // Spotify / Apple
    {
        setP("lufsTarget", 2.0f);
        setP("limiterChar", 1.0f);
        setP("bassMonoFreq", 125.0f);
        setP("mixStyle", 0.0f);
        setP("unmaskAmount", 55.0f);
    }
    else // TikTok / YouTube
    {
        setP("lufsTarget", 1.0f);
        setP("limiterChar", 0.0f);
        setP("bassMonoFreq", 140.0f);
        setP("mixStyle", 0.0f);
        setP("unmaskAmount", 65.0f);
    }
}

void AIAutoPanAudioProcessor::applyIconicSoundProfile(int profileIdx)
{
    auto setP = [&](const char* id, float val) {
        if (auto* p = apvts.getParameter(id))
        {
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(val));
            p->endChangeGesture();
        }
    };

    // 0: Billboard Pop, 1: Afterlife Techno, 2: 808 Trap/Hip-Hop, 3: 80s Synthwave, 4: Warm Lo-Fi/Indie
    setP("aiBypass", 0.0f);
    const bool lockStatic = apvts.getRawParameterValue("staticStageLock")->load() > 0.5f;
    setP("mode", static_cast<float>(lockStatic ? OperatingMode::AILock : OperatingMode::AIAuto));
    setP("mix", 100.0f);
    setP("aiEqAmount", 72.0f);
    setP("aiCompAmount", 62.0f);

    if (profileIdx == 0) // Billboard Pop
    {
        setP("genre", 4.0f);        // Pop/R&B
        setP("mixStyle", 0.0f);     // Clean Transparent
        setP("studioVibe", 2.0f);   // Radio Vocal
        setP("studioFlavor", 2.0f); // Neve 1073
        setP("airLift", 62.0f);
        setP("vocalForwardDb", 1.5f);
    }
    else if (profileIdx == 1) // Afterlife Techno
    {
        setP("genre", 0.0f);        // Techno/House
        setP("mixStyle", 1.0f);     // Analog Console
        setP("studioVibe", 1.0f);   // Festival Punch
        setP("studioFlavor", 1.0f); // SSL 4000G
        setP("lowEndWeightDb", 1.2f);
        setP("reverbAmount", 32.0f);
        setP("widthAmount", 68.0f);
    }
    else if (profileIdx == 2) // 808 Trap / Hip-Hop
    {
        setP("genre", 5.0f);        // Hip-Hop/808
        setP("mixStyle", 1.0f);
        setP("studioVibe", 1.0f);   // Festival Punch
        setP("studioFlavor", 2.0f); // Neve 1073
        setP("lowEndWeightDb", 1.8f);
        setP("transientAmount", 58.0f);
        setP("reverbAmount", 14.0f);
    }
    else if (profileIdx == 3) // 80s Synthwave
    {
        setP("genre", 3.0f);        // Synthwave
        setP("mixStyle", 1.0f);     // Analog Console
        setP("studioVibe", 3.0f);   // Warm Analog
        setP("studioFlavor", 3.0f); // Studer Tape
        setP("saturationAmount", 42.0f);
        setP("reverbAmount", 36.0f);
    }
    else // Warm Lo-Fi / Indie
    {
        setP("genre", 6.0f);        // Rock/Indie
        setP("mixStyle", 1.0f);     // Analog Console
        setP("studioVibe", 3.0f);   // Warm Analog
        setP("studioFlavor", 3.0f); // Studer Tape
        setP("saturationAmount", 45.0f);
        setP("airLift", 12.0f);
        setP("aiCompAmount", 45.0f);
    }
    triggerMixReoptimize();
}

void AIAutoPanAudioProcessor::toggleLearn4Bars()
{
    if (learningActive || learnedLocked)
    {
        learningActive = false;
        learnedLocked = false;
        return;
    }

    const double bpm = std::clamp(atomicHostBpm.load(std::memory_order_relaxed), 60.0, 200.0);
    const double fourBarsSec = (16.0 * 60.0) / bpm; // 4 bars = 16 beats
    learnTotalTicks = std::clamp(static_cast<int>(std::round(fourBarsSec * 25.0)), 50, 400);
    learnTicksRemaining = learnTotalTicks;
    learnSamplesCount = 0;
    learnAccum = aiautopan::AudioFeatures{};
    learnAccum.bandEnergies.fill(0.0f);
    learningActive = true;
    learnedLocked = false;
}

aiautopan::SolverSettings AIAutoPanAudioProcessor::buildMasterAutoMixSolverSettings(const aiautopan::MasterConductorState* mc) const
{
    aiautopan::SolverSettings s;
    {
        const std::lock_guard<std::mutex> rulesLock(trackMaskingRulesMutex);
        s.trackMaskingRules = trackMaskingRules;
    }
    s.genre = static_cast<aiautopan::GenreProfile>(static_cast<int>(apvts.getRawParameterValue("genre")->load()));
    s.spread = apvts.getRawParameterValue("spread")->load() * 0.01f;
    s.centerAnchor = apvts.getRawParameterValue("centerAnchor")->load() * 0.01f;
    s.unmaskAmount = apvts.getRawParameterValue("unmaskAmount")->load() * 0.01f;
    s.sidechainAmount = apvts.getRawParameterValue("sidechainAmount")->load() * 0.01f;
    const bool analogMode = (static_cast<int>(apvts.getRawParameterValue("mixStyle")->load()) == 1);
    s.mixAnalogConsoleMode = analogMode;
    s.mixIntent = std::clamp(static_cast<int>(apvts.getRawParameterValue("mixIntent")->load()), 0, 5);
    s.masterCharacter = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("autoMasterCharacter")->load()), 0, 2);
    s.proCleanMixEnabled = !analogMode;
    s.aiPolishMacro = analogMode ? 0.85f : 0.80f;
    s.studioFinishAmount = analogMode ? 0.65f : 0.25f;
    s.vocalForwardDb = apvts.getRawParameterValue("vocalForwardDb")->load();
    s.lowEndWeightDb = apvts.getRawParameterValue("lowEndWeightDb")->load();
    s.sectionLevelStrength = std::clamp(apvts.getRawParameterValue("sectionLevelStrength")->load() * 0.01f, 0.0f, 1.5f);
    s.sectionLevelToleranceDb = std::clamp(apvts.getRawParameterValue("sectionLevelTolerance")->load(), 0.0f, 6.0f);
    s.mixHeadroomEnabled = apvts.getRawParameterValue("mixHeadroom")->load() > 0.5f;
    s.naturalUnmaskEnabled = true;
    s.lowEndLockEnabled = apvts.getRawParameterValue("lowEndLock")->load() > 0.5f;
    s.autoEqPlacementEnabled = apvts.getRawParameterValue("autoEqPlacement")->load() > 0.5f;
    s.antiOverlapGainEnabled = apvts.getRawParameterValue("antiOverlapGain")->load() > 0.5f;
    s.autoWidthFitEnabled = apvts.getRawParameterValue("autoWidthFit")->load() > 0.5f;
    s.psychoSpaceEnabled = false;
    s.staticStageLockEnabled = apvts.getRawParameterValue("staticStageLock")->load() > 0.5f;
    s.phaseAlignEnabled = apvts.getRawParameterValue("phaseAlign")->load() > 0.5f;
    s.phaseGuardEnabled = apvts.getRawParameterValue("phaseGuard")->load() > 0.5f;
    s.noteClashFixEnabled = apvts.getRawParameterValue("noteClashFix")->load() > 0.5f;
    s.spotlightRiderEnabled = apvts.getRawParameterValue("spotlightRider")->load() > 0.5f;
    s.callResponseEnabled = false;
    s.haasPhaseFixEnabled = false;
    s.buildupFilterEnabled = false;
    s.loudnessTarget = static_cast<aiautopan::LoudnessTarget>(static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load()));
    s.dynamicAutoMixMode = apvts.getRawParameterValue("autoMixDynamic")->load() > 0.5f;
    s.intimacyCurveEnabled = apvts.getRawParameterValue("intimacyCurve")->load() > 0.5f;

    const aiautopan::MasterConductorState* refSrc = (mc != nullptr) ? mc : &cachedMasterState;
    s.hasReferenceTarget = refSrc->refLoaded;
    s.refBands = refSrc->refBands;
    s.refBands24 = refSrc->refBands24;
    s.refMatchAmount = apvts.getRawParameterValue("refMatchAmount")->load() * 0.01f;
    s.refStereoWidth = refSrc->refStereoWidth;
    s.refLufs = refSrc->refLufs;
    s.refPlr = refSrc->refPlr;
    {
        const std::lock_guard<std::mutex> tasteLock(personalMixTasteMutex);
        const auto nudge = personalMixTaste.getNudge(s.genre);
        s.tasteVocalBalanceDb = nudge.vocalBalanceDb;
        s.tasteBassWeightDb = nudge.bassWeightDb;
        s.tasteBrightnessDb = nudge.brightnessDb;
        s.tasteWidthScale = nudge.widthScale;
        for (int r = 0; r < static_cast<int>(aiautopan::InstrumentRole::Count); ++r)
            s.tasteRoleNudges[static_cast<size_t>(r)] = personalMixTaste.getRoleNudge(s.genre, static_cast<aiautopan::InstrumentRole>(r));
        s.mixRegressor = &onnxMixRegressor;
    }
    return s;
}

void AIAutoPanAudioProcessor::toggleMasterListenAndMix()
{
    if (masterListeningActive)
    {
        if (loopAnalysis != nullptr)
        {
            loopAnalysis.reset();
            loopAnalysisWaiting = false;
            loopAnalysisFailed = true;
            masterListeningActive = false;
            return;
        }
        // Clicking again while listening immediately finalizes and applies the full-song mix!
        finalizeMasterListenAndMix(buildMasterAutoMixSolverSettings(&cachedMasterState));
        return;
    }

    // Start unlimited whole-track listening (runs until DAW stops, song ends into silence, or user clicks Apply)
    masterListenElapsedTicks = 0;
    masterListenActiveAudioTicks = 0;
    masterListenSilenceTicks = 0;
    masterSawTransportPlaying = false;
    loopAnalysis.reset();
    loopAnalysisWaiting = false;
    loopAnalysisFailed = false;
    rawAnalysisAvailable = false;
    extendingPlayedAnalysis = false;
    songTrackAccums.clear();
    observedAnalysisTracks.clear();
    songCoOccFrames.assign(static_cast<size_t>(aiautopan::kMaxMixTracks * aiautopan::kMaxMixTracks), 0);
    songConcurrentBandOverlap.assign(
        static_cast<size_t>(aiautopan::kMaxMixTracks * aiautopan::kMaxMixTracks), {});
    masterSongAccum = TrackSongAccumulator{};
    masterAnalysisPeakEpoch = mixBus.beginAnalysisPeakCapture();
    if (masterAnalysisPeakEpoch != 0)
    {
        lastSeenAnalysisPeakEpoch = masterAnalysisPeakEpoch;
        analyzer.startAnalysisPeakCapture(masterAnalysisPeakEpoch);
    }
    masterLrDriftSumDb = 0.0f;
    masterLrDriftFrames = 0;
    {
        std::lock_guard<std::mutex> lk(sectionTimelineMutex);
        sectionTimelineCapture = {};
    }
    masterListeningActive = true;
}

int64_t AIAutoPanAudioProcessor::analysisFrameCount() const noexcept
{
    int64_t total = masterSongAccum.activeFrames;
    for (const auto& track : songTrackAccums)
        total += track.activeFrames;
    return total;
}

bool AIAutoPanAudioProcessor::beginExtendPlayedAnalysis()
{
    if (!canExtendPlayedAnalysis())
        return false;
    extensionBaselineFrames = analysisFrameCount();
    extendingPlayedAnalysis = true;
    masterListenElapsedTicks = 0;
    masterListenActiveAudioTicks = 0;
    masterListenSilenceTicks = 0;
    masterSawTransportPlaying = false;
    loopAnalysis.reset();
    loopAnalysisWaiting = false;
    loopAnalysisFailed = false;
    for (auto& track : songTrackAccums)
    {
        track.capturedAnalysisPeak = false;
        track.fallbackHeldPeakDbTp = -90.0f;
    }
    masterSongAccum.capturedAnalysisPeak = false;
    masterSongAccum.fallbackHeldPeakDbTp = -90.0f;
    masterAnalysisPeakEpoch = mixBus.beginAnalysisPeakCapture();
    if (masterAnalysisPeakEpoch != 0)
    {
        lastSeenAnalysisPeakEpoch = masterAnalysisPeakEpoch;
        analyzer.startAnalysisPeakCapture(masterAnalysisPeakEpoch);
    }
    masterListeningActive = true;
    return true;
}

bool AIAutoPanAudioProcessor::readHostLoop(double& start, double& end, bool* snapshotAvailable) const noexcept
{
    if (snapshotAvailable != nullptr)
        *snapshotAvailable = false;
    for (int attempt = 0; attempt < 3; ++attempt)
    {
        const auto first = hostLoopRevision.load();
        if ((first & 1u) != 0)
            continue;
        const bool valid = hostLoopValid.load();
        const double candidateStart = hostLoopStart.load();
        const double candidateEnd = hostLoopEnd.load();
        const auto last = hostLoopRevision.load();
        if (first == last)
        {
            if (snapshotAvailable != nullptr)
                *snapshotAvailable = true;
            start = candidateStart;
            end = candidateEnd;
            return valid;
        }
    }
    return false;
}

bool AIAutoPanAudioProcessor::beginHostLoopAnalysis()
{
    double start = 0.0, end = 0.0;
    const double bpm = atomicHostBpm.load(std::memory_order_relaxed);
    if (masterListeningActive || !readHostLoop(start, end)
        || !std::isfinite(bpm) || bpm <= 0.0 || (end - start) * 60.0 / bpm < 2.0)
        return false;
    toggleMasterListenAndMix();
    loopAnalysisStart = start;
    loopAnalysisEnd = end;
    loopAnalysis = std::make_unique<aiautopan::LoopAnalysisGate>(start, end);
    loopAnalysisWaiting = true;
    loopPeakCaptureStarted = false;
    return true;
}

void AIAutoPanAudioProcessor::pushAutoMasterProfileToAtomics(const aiautopan::AutoMasterProfile& prof) noexcept
{
    if (!aiautopan::isSafeAutoMasterProfile(prof))
    {
        wholeSongProposalSafetyError.store(true, std::memory_order_relaxed);
        atomicAutoMasterActive.store(false, std::memory_order_relaxed);
        return;
    }

    const float amt = std::clamp(apvts.getRawParameterValue("autoMasterAmount")->load() * 0.01f, 0.0f, 1.5f);
    atomicAmInputTrimDb.store(prof.inputTrimDb * amt, std::memory_order_relaxed);
    atomicAmLrBalDb.store(prof.lrBalanceDb * amt, std::memory_order_relaxed);
    atomicAmSubDb.store(prof.subTiltDb * amt, std::memory_order_relaxed);
    atomicAmSubHz.store(prof.subShelfFreqHz, std::memory_order_relaxed);
    atomicAmMudDb.store(prof.mudCutDb * amt, std::memory_order_relaxed);
    atomicAmMudHz.store(prof.mudFreqHz, std::memory_order_relaxed);
    atomicAmPresDb.store(prof.presenceDb * amt, std::memory_order_relaxed);
    atomicAmPresHz.store(prof.presenceFreqHz, std::memory_order_relaxed);
    atomicAmAirDb.store(prof.airShelfDb * amt, std::memory_order_relaxed);
    atomicAmMsWidth.store(1.0f + (prof.midSideWidth - 1.0f) * amt, std::memory_order_relaxed);
    atomicAmBassMonoHz.store(prof.bassMonoHz, std::memory_order_relaxed);
    atomicAmSubHpfHz.store(prof.subRumbleHpfHz, std::memory_order_relaxed);
    atomicAmSideCutHz.store(prof.sideLowCutHz * (amt > 0.1f ? 1.0f : 0.0f), std::memory_order_relaxed);
    atomicAmTapeWarmth.store(prof.analogTapeWarmth * amt, std::memory_order_relaxed);
    atomicAmLowTh.store(prof.mbLowThresh, std::memory_order_relaxed);
    atomicAmLowRatio.store(1.0f + (prof.mbLowRatio - 1.0f) * amt, std::memory_order_relaxed);
    atomicAmMidTh.store(prof.mbMidThresh, std::memory_order_relaxed);
    atomicAmMidRatio.store(1.0f + (prof.mbMidRatio - 1.0f) * amt, std::memory_order_relaxed);
    atomicAmHiTh.store(prof.mbHighThresh, std::memory_order_relaxed);
    atomicAmHiRatio.store(1.0f + (prof.mbHighRatio - 1.0f) * amt, std::memory_order_relaxed);
    atomicAmLowMkDb.store(prof.mbLowMakeupDb * amt, std::memory_order_relaxed);
    atomicAmMidMkDb.store(prof.mbMidMakeupDb * amt, std::memory_order_relaxed);
    atomicAmHiMkDb.store(prof.mbHighMakeupDb * amt, std::memory_order_relaxed);
    atomicAmLimDriveDb.store(prof.limiterDriveDb * amt, std::memory_order_relaxed);
    atomicAmLimCeilDb.store(prof.limiterCeilingDb, std::memory_order_relaxed);
    atomicAmLimRelMs.store(prof.limiterReleaseMs, std::memory_order_relaxed);
    atomicAmLimKneeRatio.store(prof.limKneeRatio, std::memory_order_relaxed);
    atomicAmNasalDb.store(prof.nasalCutDb * amt, std::memory_order_relaxed);
    atomicAmNasalHz.store(prof.nasalFreqHz, std::memory_order_relaxed);
    atomicAmBiteDb.store(prof.harshBiteDb * amt, std::memory_order_relaxed);
    atomicAmBiteHz.store(prof.biteFreqHz, std::memory_order_relaxed);
    const bool autoMasterOn = isBlindAutoMasterAB()
        ? atomicBlindAutoMasterCandidateShowing.load(std::memory_order_relaxed)
        : (apvts.getRawParameterValue("autoMasterEnabled")->load() > 0.5f);
    atomicAutoMasterActive.store(prof.valid && autoMasterOn && amt > 0.005f, std::memory_order_relaxed);
}

void AIAutoPanAudioProcessor::resetAutoMasterProfile()
{
    rawAnalysisAvailable = false;
    endBlindAutoMasterAB();
    activeAutoMasterProfile = aiautopan::AutoMasterProfile{};
    activeAutoMasterContextValid = false;
    cachedMasterSummary = aiautopan::MixTrackSnapshot{};
    cachedMasterFrames = 0;
    cachedMasterDurationSeconds = 0.0;
    masterSongAccum = TrackSongAccumulator{};
    atomicOutMaxTruePeakLin.store(0.0f, std::memory_order_relaxed);
    maxShortTermLufsVal = -70.0f;
    panProcessor.resetMasterMeters();
    pushAutoMasterProfileToAtomics(activeAutoMasterProfile);
}

bool AIAutoPanAudioProcessor::publishWholeSongDirectives(std::vector<aiautopan::MixTrackSnapshot> songSummary,
                                                           const aiautopan::SolverSettings& solveCfg,
                                                           bool deferForReview)
{
    if (songSummary.empty())
        return false;

    auto proposalSettings = solveCfg;
    const auto feedbackIndex = static_cast<size_t>(std::clamp(solveCfg.mixIntent, 0, 5));
    {
        const std::lock_guard<std::mutex> feedbackLock(proposalFeedbackMutex);
        const float reviewScale = aiautopan::getProposalFeedbackScale(
            proposalFeedbackAccepted[feedbackIndex],
            proposalFeedbackRejected[feedbackIndex],
            proposalFeedbackReviews[feedbackIndex],
            8,
            proposalFeedbackRoleMask[feedbackIndex],
            3);
        const float preferenceScale = aiautopan::getAutoMixPreferenceScale(
            autoMixPreferencePost[feedbackIndex], autoMixPreferencePre[feedbackIndex]);
        proposalSettings.proposalStrengthScale = std::clamp(reviewScale * preferenceScale, 0.90f, 1.10f);
    }

    auto directives = solver.computeMasterMixDirectives(songSummary, proposalSettings);
    if (directives.empty())
        return false;

    for (auto& directive : directives)
    {
        const auto track = std::find_if(
            songSummary.begin(), songSummary.end(),
            [&directive](const aiautopan::MixTrackSnapshot& candidate) {
                return candidate.instanceId == directive.targetInstanceId;
            });
        if (track == songSummary.end() || track->roleConfidence < 0.50f)
            continue;

        const uint8_t changeMask = getProposalChangeMask(directive);
        if (changeMask == 0 || (changeMask & static_cast<uint8_t>(changeMask - 1)) != 0)
            continue;
        const auto category = static_cast<aiautopan::ProposalChangeCategory>(
            std::countr_zero(static_cast<unsigned>(changeMask)));
        const auto roleGroup = aiautopan::getProposalRoleGroup(track->role);
        ProposalFeedbackCell feedback;
        {
            const std::lock_guard<std::mutex> feedbackLock(proposalFeedbackMutex);
            feedback = proposalFeatureFeedback[getProposalFeedbackCellIndex(
                solveCfg.mixIntent, roleGroup, category)];
        }
        const float featureScale = aiautopan::getProposalFeedbackScale(
            feedback.accepted, feedback.rejected, feedback.completedReviews, 5);
        applyProposalCategoryScale(directive, category, featureScale);
    }

    const int proposalProfile = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("autoMixProposalProfile")->load()), 0, 2);
    const auto baseDirectives = directives;
    std::vector<DurableTrackProposalEdit> savedTrackEdits;
    {
        const std::lock_guard<std::mutex> editsLock(durableTrackProposalEditsMutex);
        savedTrackEdits = durableTrackProposalEdits;
    }
    std::unordered_map<uint64_t, DurableTrackProposalEdit> appliedTrackEdits;
    for (auto& directive : directives)
    {
        const auto track = std::find_if(songSummary.begin(), songSummary.end(),
            [&directive](const aiautopan::MixTrackSnapshot& candidate) {
                return candidate.instanceId == directive.targetInstanceId;
            });
        if (track != songSummary.end())
        {
            const auto savedEdit = std::find_if(savedTrackEdits.begin(), savedTrackEdits.end(),
                [&songSummary, &track](const auto& candidate) {
                    if (candidate.targetInstanceId != 0
                        && candidate.targetInstanceId == track->instanceId)
                        return true;
                    if (candidate.trackName.empty() || candidate.trackName != track->trackName)
                        return false;
                    return std::count_if(songSummary.begin(), songSummary.end(),
                        [&candidate](const auto& other) {
                            return other.trackName == candidate.trackName;
                        }) == 1;
                });
            const DurableTrackProposalEdit* edit = savedEdit != savedTrackEdits.end()
                ? &*savedEdit : nullptr;
            appliedTrackEdits[directive.targetInstanceId] = edit != nullptr
                ? *edit : DurableTrackProposalEdit{};
            const int trackProfile = edit != nullptr && edit->profile >= 0
                ? edit->profile : proposalProfile;
            aiautopan::applyAutoMixProposalProfile(directive, *track, trackProfile);
            if (edit != nullptr)
            {
                if (edit->strengthPct >= 0)
                    directive.proposalStrengthPct = static_cast<float>(edit->strengthPct);
                if (edit->hasSectionTransition && directive.hasSectionAutomation != 0)
                    directive.sectionTransitionMs = edit->sectionTransitionMs;
                if (directive.hasSectionAutomation != 0)
                {
                    for (size_t section = 0; section < edit->hasSectionSettings.size(); ++section)
                    {
                        if (!edit->hasSectionSettings[section])
                            continue;
                        const auto& sectionEdit = edit->sectionSettings[section];
                        directive.sectionGainTrimDb[section] = sectionEdit.gainDb;
                        directive.sectionDepthTrim[section] = sectionEdit.depth;
                        directive.sectionWidthTrim[section] = sectionEdit.width;
                        directive.sectionCompThreshTrimDb[section] = sectionEdit.compThresholdDb;
                        directive.sectionTailScale[section] = sectionEdit.tailScale;
                        std::copy(sectionEdit.eqDb.begin(), sectionEdit.eqDb.end(),
                                  directive.sectionEq6TrimDb[section]);
                    }
                }
            }
            aiautopan::limitAutoMixGainForPeak(directive, *track);
        }
    }

    if (!aiautopan::isSafeAutoMixProposal(directives, songSummary))
    {
        wholeSongProposalSafetyError.store(true, std::memory_order_relaxed);
        return false;
    }
    wholeSongProposalSafetyError.store(false, std::memory_order_relaxed);

    if (deferForReview)
    {
        std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
        stopPendingMasterPreview();
        pendingWholeSongDirectives = std::move(directives);
        pendingWholeSongBaseDirectives = baseDirectives;
        pendingWholeSongSummary = std::move(songSummary);
        pendingWholeSongSectionStats = solveCfg.sectionStats;
        pendingUnobservedTrackNames = cachedUnobservedTrackNames;
        pendingExcludedTrackIds.clear();
        pendingSectionOverrides.clear();
        pendingTrackProposalProfiles.clear();
        pendingTrackProposalStrengths.clear();
        for (const auto& directive : pendingWholeSongDirectives)
        {
            const auto track = std::find_if(
                pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
                [&directive](const aiautopan::MixTrackSnapshot& candidate) {
                    return candidate.instanceId == directive.targetInstanceId;
                });
            if (track == pendingWholeSongSummary.end() || track->roleConfidence < 0.50f
                || (track->channelFeaturesMask & aiautopan::kTrackBlocksMasterDirectives) != 0)
                pendingExcludedTrackIds.insert(directive.targetInstanceId);

            const auto savedEdit = appliedTrackEdits.find(directive.targetInstanceId);
            if (savedEdit != appliedTrackEdits.end())
            {
                const auto& edit = savedEdit->second;
                if (edit.included == 0)
                    pendingExcludedTrackIds.insert(directive.targetInstanceId);
                else if (edit.included == 1 && track != pendingWholeSongSummary.end()
                         && (track->channelFeaturesMask & aiautopan::kTrackBlocksMasterDirectives) == 0)
                    pendingExcludedTrackIds.erase(directive.targetInstanceId);
                if (edit.profile >= 0 && edit.profile != proposalProfile)
                    pendingTrackProposalProfiles[directive.targetInstanceId] = edit.profile;
                if (edit.strengthPct >= 0 && edit.strengthPct != 100)
                    pendingTrackProposalStrengths[directive.targetInstanceId] = edit.strengthPct;
                if (std::any_of(edit.hasSectionSettings.begin(), edit.hasSectionSettings.end(),
                                [](bool value) { return value; }))
                    pendingSectionOverrides[directive.targetInstanceId] = edit.hasSectionSettings;
            }
        }
        if (++pendingWholeSongReviewRevision == 0)
            ++pendingWholeSongReviewRevision;
        pendingWholeSongMixIntent = std::clamp(solveCfg.mixIntent, 0, 5);
        pendingWholeSongProposalProfile = proposalProfile;
        pendingWholeSongReviewAvailable = true;
        return true;
    }

    return applyWholeSongDirectives(directives, songSummary);
}

bool AIAutoPanAudioProcessor::applyWholeSongDirectives(
    std::vector<aiautopan::SharedTrackDirective>& directives,
    const std::vector<aiautopan::MixTrackSnapshot>& songSummary,
    bool saveToDisk)
{
    if (directives.empty() || songSummary.empty())
        return false;
    if (!aiautopan::isSafeAutoMixProposal(directives, songSummary))
    {
        wholeSongProposalSafetyError.store(true, std::memory_order_relaxed);
        return false;
    }
    wholeSongProposalSafetyError.store(false, std::memory_order_relaxed);

    const float weightedGainShiftDb = estimateWeightedGainShiftDb(directives, songSummary);
    for (auto& d : directives)
        d.preAbMatchGainDb = weightedGainShiftDb;

    std::vector<std::pair<uint64_t, juce::String>> deliveryTracks;
    deliveryTracks.reserve(directives.size());
    for (const auto& directive : directives)
    {
        const auto track = std::find_if(songSummary.begin(), songSummary.end(), [&directive](const auto& candidate) {
            return candidate.instanceId == directive.targetInstanceId;
        });
        deliveryTracks.emplace_back(directive.targetInstanceId,
            track != songSummary.end() ? juce::String(track->trackName) : juce::String("Unknown track"));
    }
    uint32_t deliveryEpoch = 0;
    if (!mixBus.publishPerTrackDirectives(directives, true, &deliveryEpoch))
        return false;
    {
        const std::lock_guard<std::mutex> deliveryLock(mixDeliveryMutex);
        lastMixDeliveryEpoch = deliveryEpoch;
        lastMixDeliveryTracks = std::move(deliveryTracks);
    }
    hasAutoMixAbSnapshots = true;
    autoMixAbShowingPre = false;
    atomicAutoMixAbShowingPre.store(false, std::memory_order_relaxed);
    liveAbLoudness.clear();
    masterLastDirectedCount = static_cast<int>(directives.size());
    if (saveToDisk)
        autoSaveLastMixToDisk(directives);
    return true;
}

bool AIAutoPanAudioProcessor::hasPendingWholeSongReview() const
{
    std::unique_lock<std::mutex> pendingLock(pendingReviewMutex);
    return pendingWholeSongReviewAvailable;
}

aiautopan::SectionTimeline AIAutoPanAudioProcessor::getSectionTimeline() const
{
    std::lock_guard<std::mutex> lk(sectionTimelineMutex);
    return sectionTimeline;
}

bool AIAutoPanAudioProcessor::publishSectionRenderSnapshot(std::shared_ptr<const SectionRenderSnapshot> snapshot,
                                                            uint64_t expectedRevision, uint64_t expectedControlRevision)
{
    const std::lock_guard<std::mutex> lock(sectionRenderPublishMutex);
    if ((expectedRevision & 1u) != 0
        || sectionRestoreRevision.load(std::memory_order_relaxed) != expectedRevision
        || sectionControlRevision.load(std::memory_order_relaxed) != expectedControlRevision)
        return false;
    sectionRenderSource.publish(snapshot);
    sectionRenderReady.store(snapshot != nullptr, std::memory_order_release);
    currentSectionRenderSnapshot = std::move(snapshot);
    return true;
}

void AIAutoPanAudioProcessor::refreshSectionRenderTrims()
{
    const std::lock_guard<std::mutex> sectionLock(sectionTrimMutex);
    const std::lock_guard<std::mutex> lock(sectionRenderPublishMutex);
    sectionControlRevision.fetch_add(1, std::memory_order_release);
    if ((sectionRestoreRevision.load(std::memory_order_relaxed) & 1u) == 0 && currentSectionRenderSnapshot)
    {
        auto copy = std::make_shared<SectionRenderSnapshot>(*currentSectionRenderSnapshot);
        copy->slots = sectionTrimSlots;
        for (size_t i = 0; i < copy->base.userEq.size(); ++i)
            copy->base.userEq[i] = atomicUserEq6OffsetDb[i].load(std::memory_order_relaxed);
        sectionRenderSource.publish(copy);
        currentSectionRenderSnapshot = std::move(copy);
    }
}

aiautopan::SectionTimeline AIAutoPanAudioProcessor::getDetectedSectionTimeline() const
{
    std::lock_guard<std::mutex> lk(sectionTimelineMutex);
    return sectionTimelineCapture.snapshot();
}

bool AIAutoPanAudioProcessor::wasSectionTimelineCaptureInterrupted() const
{
    std::lock_guard<std::mutex> lk(sectionTimelineMutex);
    return sectionTimelineCapture.interrupted;
}

bool AIAutoPanAudioProcessor::publishSectionTimeline(const aiautopan::SectionTimeline& timeline)
{
    uint32_t epoch = 0;
    if (!aiautopan::isValidSectionTimeline(timeline) || !mixBus.publishSectionTimeline(timeline, &epoch))
        return false;
    lastSectionTimelineSentEpoch.store(epoch, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(sectionTimelineMutex);
        sectionTimeline = timeline;
    }
    {
        const std::lock_guard<std::mutex> lock(sectionRenderPublishMutex);
        sectionControlRevision.fetch_add(1, std::memory_order_release);
        if ((sectionRestoreRevision.load(std::memory_order_relaxed) & 1u) == 0)
        {
            std::shared_ptr<const SectionRenderSnapshot> updated;
            if (timeline.enabled && currentSectionRenderSnapshot)
            {
                auto copy = std::make_shared<SectionRenderSnapshot>(*currentSectionRenderSnapshot);
                copy->timeline = timeline;
                updated = std::move(copy);
            }
            sectionRenderSource.publish(updated);
            sectionRenderReady.store(updated != nullptr, std::memory_order_release);
            currentSectionRenderSnapshot = std::move(updated);
        }
    }
    invalidSectionTimelineState.store(false, std::memory_order_relaxed);
    updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
    return true;
}

juce::String AIAutoPanAudioProcessor::getSectionTimelineDeliveryReport() const
{
    const auto epoch = lastSectionTimelineSentEpoch.load(std::memory_order_acquire);
    if (epoch == 0)
        return "No timeline has been synced from this instance during this session.";
    aiautopan::SectionTimelineDeliverySnapshot snapshot;
    if (!mixBus.snapshotSectionTimelineDelivery(snapshot))
        return "Section timeline delivery is unavailable because linked synchronization failed.";
    if (snapshot.epoch != epoch)
        return "A newer timeline superseded this sync; delivery can no longer be confirmed.";
    juce::String report;
    if (snapshot.receipts.empty())
        report << "No linked instances were observed when this timeline was sent.\n";
    for (const auto& receipt : snapshot.receipts)
    {
        const bool present = std::find(snapshot.liveInstances.begin(), snapshot.liveInstances.end(),
                                       receipt.targetInstanceId) != snapshot.liveInstances.end();
        const char* status = receipt.result == aiautopan::SectionTimelineReceipt::Prepared ? "prepared"
                           : receipt.result == aiautopan::SectionTimelineReceipt::Disabled ? "disabled"
                           : receipt.result == aiautopan::SectionTimelineReceipt::Invalid ? "rejected invalid timeline"
                           : present ? "waiting" : "not currently detected; unconfirmed";
        const auto name = juce::String::fromUTF8(receipt.trackName,
            static_cast<int>(strnlen(receipt.trackName, sizeof(receipt.trackName))));
        report << "- " << (name.isNotEmpty() ? name : "Unnamed instance") << " (ID "
               << juce::String(receipt.targetInstanceId) << "): " << status << "\n";
    }
    report << "A response confirms preparation at that time, not current readiness, host transport, "
              "routing, or the audible bounce. Instances joining later are not included; inspect each track.";
    return report;
}

juce::String AIAutoPanAudioProcessor::formatReferenceComparison(const UIStateSnapshot& snapshot)
{
    if (!snapshot.masterBusMode)
        return "Open this comparison on the master-bus instance.";
    if (!snapshot.refLoaded)
        return "Load a reference track first.";
    if (snapshot.listenRefActive)
        return "Stop reference audition and play the mix to measure the master output.";
    const auto& output = snapshot.referenceComparisonOutput;
    if (!snapshot.features.isActive || !output.isActive)
        return "Play the mix through the master instance to collect a current output measurement.";

    juce::String report;
    report << "Reference: " << snapshot.refName << "\n\n"
           << "Last observed master output versus the reference's analyzed average. Output readings may be stale "
              "when playback stops. These are different passages and measurement windows, not a match score.\n\n";
    if (output.shortTermLufs > -55.0f)
        report << "Live short-term loudness: " << juce::String(output.shortTermLufs, 1)
               << " LUFS; reference estimate: " << juce::String(snapshot.referenceLufsEstimate, 1)
               << " LUFS (reference estimate is limited to -20 to -4.5 LUFS).\n";
    else
        report << "Live short-term loudness: not yet available.\n";
    const auto liveWidth = std::clamp(1.0f - std::max(0.0f, output.stereoCorrelation), 0.0f, 1.0f);
    report << "Correlation-based width: live " << juce::String(liveWidth * 100.0f, 0)
           << "%; reference average " << juce::String(snapshot.referenceWidth * 100.0f, 0) << "%.\n\n"
           << "Relative band energy (live minus reference, dB):\n";
    static constexpr std::array<const char*, 8> names {
        "20-80 Hz", "80-200 Hz", "200-500 Hz", "500 Hz-1.2 kHz",
        "1.2-3 kHz", "3-6 kHz", "6-12 kHz", "12-20 kHz"
    };
    float liveSum = 0.0f, refSum = 0.0f;
    for (size_t i = 0; i < names.size(); ++i)
    {
        liveSum += std::max(0.0f, output.bandEnergies[i]);
        refSum += std::max(0.0f, snapshot.refBands[i]);
    }
    if (liveSum <= 1.0e-8f || refSum <= 1.0e-8f)
        report << "Not enough spectral data.\n";
    else
        for (size_t i = 0; i < names.size(); ++i)
        {
            const float liveBand = std::max(1.0e-6f, output.bandEnergies[i] / liveSum);
            const float refBand = std::max(1.0e-6f, snapshot.refBands[i] / refSum);
            report << names[i] << ": " << juce::String(10.0f * std::log10(liveBand / refBand), 1) << " dB\n";
        }
    report << "\nSpectral values are approximate: live analysis uses the mid signal, while the reference "
              "averages both channels. Stereo content, silence and different passages can affect the comparison.\n\n"
              "For a more comparable loudness check, use Menu -> Compare Selected Audio Passages to select "
              "matching passages from the mix and reference files. Both use the same offline meter and a shared duration; "
              "you can export loudness-matched WAV copies. It cannot verify that the passages contain comparable music.";
    return report;
}

juce::String AIAutoPanAudioProcessor::getPeerVersionMismatchWarning() const
{
    const auto mismatch = mixBus.detectPeerVersionMismatch();
    if (!mismatch.found)
        return {};
    juce::String msg = "LINK MISMATCH: ";
    if (mismatch.oppositeEditionDetected)
        msg += "Full & Demo instances in same DAW cannot link";
    else
        msg += "Other instance uses protocol v" + juce::String(static_cast<int>(mismatch.detectedProtocolVersion))
             + " (this build: v" + juce::String(static_cast<int>(aiautopan::MixBusIPC::kVersion)) + ")";
    return msg;
}

juce::String AIAutoPanAudioProcessor::getSessionDiagnostics() const
{
    const auto snapshot = getUIStateSnapshot();
    juce::String report;
    report << "Last observed linked instances: " << static_cast<int>(snapshot.allTracks.size()) << ".\n"
           << "Instances not observed may be inactive, disconnected, or unavailable; this view cannot distinguish them.\n";
    if (snapshot.lastBlockBudgetPercent >= 0.0f)
        report << "\nThis instance's last audio callback: " << juce::String(snapshot.lastBlockBudgetPercent, 1)
               << "% of its block duration"
               << (snapshot.lastBlockWasBypassed ? " (host bypass)" : "")
               << (snapshot.lastBlockWasOffline ? " (offline)" : "")
               << ". This wall-clock estimate can include scheduling delays, is not system CPU usage, "
                  "and may be stale when audio is stopped.\n";
    else
        report << "\nAudio callback budget: no block measured yet.\n";
    report << "Economy background analysis: " << (snapshot.economyAnalysis ? "on" : "off")
           << ". On non-master instances, when the editor is closed and no urgent task is active, solver/link updates can run half as often; "
              "audio processing and latency settings are unchanged.\n";
    if (mixBus.hasLockIssue())
        report << "\nLinked-track synchronization encountered an error. Verify changes and restart the host if needed.\n";
    const auto peerMismatch = mixBus.detectPeerVersionMismatch();
    if (peerMismatch.found)
    {
        report << "\nWARNING: Incompatible Smartass VST instance detected in this host process";
        if (peerMismatch.oppositeEditionDetected)
            report << " (Full vs Demo edition mismatch)";
        if (peerMismatch.detectedProtocolVersion != aiautopan::MixBusIPC::kVersion)
            report << " (protocol v" << static_cast<int>(peerMismatch.detectedProtocolVersion)
                   << " vs this instance v" << static_cast<int>(aiautopan::MixBusIPC::kVersion) << ")";
        report << ". Instances on different versions or editions cannot link; update all tracks to the same build.\n";
    }
    if (!snapshot.masterBusMode && !snapshot.masterLinked)
        report << "\nNo master conductor was observed by this instance.\n";
    if (snapshot.autoMixHasCachedSong)
        report << "\n" << (snapshot.analysisFreshness.isNotEmpty()
                                  ? snapshot.analysisFreshness
                                  : juce::String("No linked-track baseline is available for this analysis.")) << "\n";
    report << "\n" << formatMixSafetyCues(snapshot.allTracks);
    for (const auto& track : snapshot.allTracks)
    {
        juce::StringArray observations;
        if (!track.isActive) observations.add("no active audio observed");
        if (track.aiBypassed) observations.add("AI bypassed");
        if (track.muteActive) observations.add("muted");
        if ((track.channelFeaturesMask & aiautopan::kTrackBlocksMasterDirectives) != 0) observations.add("blocks directives");
        if ((track.channelFeaturesMask & aiautopan::kTrackLimitsDirectiveTargets) != 0) observations.add("limits targets");
        if (track.directiveExclusions != 0) observations.add("excludes targets");
        if (track.liveTargetPins != 0) observations.add("pins live targets");
        if (!observations.isEmpty())
            report << "\n- " << (track.trackName.empty() ? juce::String("Unnamed track") : juce::String(track.trackName))
                   << ": " << observations.joinIntoString(", ");
    }
    report << "\n\nLast linked-track delivery:\n" << getLastMixDeliveryReport()
           << "\n\nLast section timeline sync:\n" << getSectionTimelineDeliveryReport();

    int populatedSnapshots = 0;
    for (size_t s = 0; s < aiautopan::MixSnapshotBank::kNumSlots; ++s)
        if (mixSnapshotBank.hasSlot(s))
            ++populatedSnapshots;
    report << "\n\nMixSnapshotBank: " << populatedSnapshots << "/" << static_cast<int>(aiautopan::MixSnapshotBank::kNumSlots)
           << " slots populated (active=" << (mixSnapshotBank.getActiveSlot() + 1) << ").";
    if (snapshot.keyTempoSummary.isNotEmpty())
        report << "\nSong Key/Tempo: " << snapshot.keyTempoSummary
               << " (confidence " << juce::String(static_cast<int>(std::round(snapshot.keyConfidence01 * 100.0f))) << "%).";
    juce::StringArray scRules;
    for (size_t k = 0; k < aiautopan::AutoPanProcessor::kMaxPairwiseScRules; ++k)
    {
        if (snapshot.pairwiseScCenterHz[k] > 25.0f && snapshot.pairwiseScGrDb[k] < -0.05f)
            scRules.add("SC" + juce::String(static_cast<int>(k + 1)) + " "
                        + juce::String(static_cast<int>(std::round(snapshot.pairwiseScCenterHz[k]))) + "Hz Q="
                        + juce::String(snapshot.pairwiseScQ[k], 1) + " GR="
                        + juce::String(snapshot.pairwiseScGrDb[k], 1) + "dB");
    }
    if (!scRules.isEmpty())
        report << "\nActive Pairwise Sidechain Bank: " << scRules.joinIntoString(" | ");
    report << "\nGroove Timing: SC Release=" << juce::String(snapshot.grooveScReleaseMs, 1)
           << " ms | Verb Pre-Delay=" << juce::String(snapshot.grooveVerbPreDelayMs, 1) << " ms.";
    {
        const auto roleP = getCustomRoleClassifierModelPath();
        const auto regP = getCustomMixRegressorModelPath();
        const auto stemP = getCustomNeuralStemModelPath();
        if (roleP.isNotEmpty() || regP.isNotEmpty() || stemP.isNotEmpty())
            report << "\nCustom ONNX Models: role=" << (roleP.isEmpty() ? juce::String("<bundled>") : roleP)
                   << " | regressor=" << (regP.isEmpty() ? juce::String("<bundled>") : regP)
                   << " | stem=" << (stemP.isEmpty() ? juce::String("<bundled>") : stemP);
    }
    return report;
}

juce::String AIAutoPanAudioProcessor::formatMixSafetyCues(const std::vector<aiautopan::MixTrackSnapshot>& tracks)
{
    juce::String report = "Mix safety cues (last observations, not a rendered mix):\n";
    int observed = 0;
    for (const auto& track : tracks)
    {
        juce::StringArray cues;
        if (std::isfinite(track.maxTruePeakDbTp) && track.maxTruePeakDbTp >= 0.0f)
            cues.add("held input peak at or above 0 dBTP; check gain staging");
        if (track.isActive && std::isfinite(track.stereoCorrelation) && track.stereoCorrelation < -0.2f)
            cues.add("negative stereo correlation; check mono compatibility");
        if (track.isActive && std::isfinite(track.compGrDb) && track.compGrDb <= -8.0f)
            cues.add("last compressor reduction at least 8 dB; listen for over-compression");
        if (!cues.isEmpty())
        {
            ++observed;
            report << "- " << (track.trackName.empty() ? juce::String("Unnamed track") : juce::String(track.trackName))
                   << ": " << cues.joinIntoString("; ") << ".\n";
        }
    }
    if (observed == 0)
        report << "No cues in available observations; missing or stale data is not a pass.\n";
    report << "Held peaks may predate analysis; correlation and compression are snapshots and do not measure "
              "the proposed output. Inspect settings and verify the completed render.\n";
    return report;
}

juce::String AIAutoPanAudioProcessor::describeAnalysisChanges(
    const std::vector<aiautopan::MixTrackSnapshot>& baseline,
    const std::vector<aiautopan::MixTrackSnapshot>& current,
    bool* changesDetected)
{
    juce::String changes;
    for (const auto& old : baseline)
    {
        const auto now = std::find_if(current.begin(), current.end(), [&old](const auto& track) {
            return track.instanceId == old.instanceId;
        });
        const auto name = old.trackName.empty() ? juce::String("Unnamed track") : juce::String(old.trackName);
        if (now == current.end())
        {
            changes << "\n- " << name << ": no longer observed";
            continue;
        }
        juce::StringArray reasons;
        if (old.trackName != now->trackName) reasons.add("name");
        if (old.role != now->role) reasons.add("observed role");
        if (old.userPriority != now->userPriority) reasons.add("priority");
        if (old.operatingMode != now->operatingMode || old.isLocked != now->isLocked) reasons.add("mode or lock");
        if (old.aiBypassed != now->aiBypassed) reasons.add("bypass");
        if (old.soloActive != now->soloActive || old.muteActive != now->muteActive) reasons.add("solo/mute");
        if (old.channelFeaturesMask != now->channelFeaturesMask
            || old.directiveLimitPreset != now->directiveLimitPreset
            || old.directiveExclusions != now->directiveExclusions
            || old.liveTargetPins != now->liveTargetPins) reasons.add("processing or protections");
        if (std::abs(old.mixPct - now->mixPct) > 0.01f) reasons.add("mix amount");
        if (std::abs(old.inputTrimDb - now->inputTrimDb) > 0.01f) reasons.add("input trim");
        if (old.phaseInverted != now->phaseInverted
            || old.phaseGuardActive != now->phaseGuardActive
            || std::abs(old.phaseDelayMs - now->phaseDelayMs) > 0.01f) reasons.add("phase settings");
        if (old.bassMonoEnabled != now->bassMonoEnabled
            || std::abs(old.bassMonoHz - now->bassMonoHz) > 0.1f) reasons.add("bass mono settings");
        if (old.consoleFlavor != now->consoleFlavor) reasons.add("console flavor");
        if (!reasons.isEmpty())
            changes << "\n- " << name << ": " << reasons.joinIntoString(", ");
    }
    for (const auto& now : current)
        if (std::none_of(baseline.begin(), baseline.end(), [&now](const auto& track) {
                return track.instanceId == now.instanceId;
            }))
            changes << "\n- " << (now.trackName.empty() ? juce::String("Unnamed track") : juce::String(now.trackName))
                    << ": newly observed";

    if (changesDetected != nullptr)
        *changesDetected = changes.isNotEmpty();
    juce::String result = changes.isEmpty()
        ? "No changes detected in the monitored linked-track settings."
        : "Linked-track observations changed since analysis:" + changes
            + "\nConsider reanalyzing before relying on the cached proposal.";
    result << "\nThis compares last-observed snapshots only. Missing tracks are not proof of disconnection; "
              "routing, audio edits, automation and other changes may not be detected.";
    return result;
}

juce::String AIAutoPanAudioProcessor::getLastMixDeliveryReport() const
{
    uint32_t epoch = 0;
    std::vector<std::pair<uint64_t, juce::String>> tracks;
    {
        const std::lock_guard<std::mutex> deliveryLock(mixDeliveryMutex);
        epoch = lastMixDeliveryEpoch;
        tracks = lastMixDeliveryTracks;
    }
    if (epoch == 0)
        return "No whole-song track proposal has been sent from this instance during this session.";

    aiautopan::DirectiveDeliverySnapshot snapshot;
    if (!mixBus.snapshotDirectiveDelivery(snapshot))
        return "Delivery status is unavailable because linked-track synchronization failed.";
    if (snapshot.epoch != epoch)
        return "The last proposal was superseded by a newer linked-track command; its delivery can no longer be confirmed.";

    juce::String report;
    for (const auto& track : tracks)
    {
        const auto receipt = std::find_if(snapshot.receipts.begin(), snapshot.receipts.end(), [&track](const auto& item) {
            return item.targetInstanceId == track.first;
        });
        const bool present = std::find(snapshot.liveInstances.begin(), snapshot.liveInstances.end(), track.first)
                             != snapshot.liveInstances.end();
        juce::String status;
        if (receipt == snapshot.receipts.end())
            status = "unknown";
        else
        {
            switch (receipt->result)
            {
                case aiautopan::DirectiveReceipt::Accepted: status = "accepted"; break;
                case aiautopan::DirectiveReceipt::AcceptedWithProtections: status = "accepted with track protections"; break;
                case aiautopan::DirectiveReceipt::Blocked: status = "blocked by track"; break;
                case aiautopan::DirectiveReceipt::Rejected: status = "rejected as invalid"; break;
                case aiautopan::DirectiveReceipt::Unconfirmed: status = "stopped waiting; outcome unknown"; break;
                case aiautopan::DirectiveReceipt::Pending:
                    status = present ? "waiting for track" : "track not currently detected; unconfirmed";
                    break;
            }
        }
        report << "- " << (track.second.isNotEmpty() ? track.second : juce::String("Unnamed track"))
               << ": " << status << "\n";
    }
    report << "\nAcceptance means the instance processed the directive, not that the host retained its parameters "
              "or that the intended result is audible. Automation, bypass, routing and later edits can change the result.";
    return report;
}

uint32_t AIAutoPanAudioProcessor::getLastMixDeliveryEpoch() const
{
    const std::lock_guard<std::mutex> lock(mixDeliveryMutex);
    return lastMixDeliveryEpoch;
}

bool AIAutoPanAudioProcessor::stopWaitingForMixDelivery(uint32_t expectedEpoch)
{
    if (expectedEpoch == 0 || getLastMixDeliveryEpoch() != expectedEpoch)
        return false;
    return mixBus.stopWaitingForDirectiveDelivery(expectedEpoch);
}

juce::String AIAutoPanAudioProcessor::getLastHistoryDeliveryReport() const
{
    const auto epoch = lastHistoryReportEpoch.load(std::memory_order_relaxed);
    if (epoch == 0)
        return "No linked Undo/Redo command has been sent from this instance during this session.";

    aiautopan::HistoryDeliverySnapshot snapshot;
    if (!mixBus.snapshotHistoryDelivery(snapshot))
        return "Linked Undo/Redo status is unavailable because synchronization failed.";
    if (snapshot.epoch != epoch)
        return "The last linked Undo/Redo command was superseded; its delivery can no longer be confirmed.";

    juce::String report = snapshot.redo ? "Latest linked Redo:\n" : "Latest linked Undo:\n";
    for (const auto& receipt : snapshot.receipts)
    {
        const bool present = std::find(snapshot.liveInstances.begin(), snapshot.liveInstances.end(),
                                       receipt.targetInstanceId) != snapshot.liveInstances.end();
        const juce::String name = receipt.trackName[0] != '\0'
            ? juce::String::fromUTF8(receipt.trackName) : "Unnamed instance";
        const char* status = receipt.result == aiautopan::HistoryReceipt::Restored ? "restored a local snapshot"
                           : receipt.result == aiautopan::HistoryReceipt::NoSnapshot ? "no local snapshot"
                           : present ? "waiting for response" : "not currently detected; unconfirmed";
        report << "- " << name << " (ID " << juce::String(receipt.targetInstanceId) << "): " << status << "\n";
    }
    report << "\nResponses do not prove that snapshots belong to the same mix or that the host retained the restored "
              "settings. Later edits and automation can be overwritten; this is not a transaction.";
    return report;
}

juce::String AIAutoPanAudioProcessor::getLastProposalHistoryDeliveryReport() const
{
    const auto epoch = lastProposalHistoryReportEpoch.load(std::memory_order_relaxed);
    if (epoch == 0)
        return "No proposal-specific Undo/Redo command has been sent from this instance.";
    aiautopan::ProposalHistoryDeliverySnapshot snapshot;
    if (!mixBus.snapshotProposalHistoryDelivery(snapshot))
        return "Proposal Undo/Redo status is unavailable because linked-track synchronization failed.";
    if (snapshot.epoch != epoch)
        return "The proposal Undo/Redo command was superseded; its delivery can no longer be confirmed.";

    std::vector<std::pair<uint64_t, juce::String>> tracks;
    {
        const std::lock_guard<std::mutex> deliveryLock(mixDeliveryMutex);
        if (lastMixDeliveryEpoch == snapshot.directiveEpoch)
            tracks = lastMixDeliveryTracks;
    }
    juce::String report = snapshot.redo ? "Latest proposal Redo:\n" : "Latest proposal Undo:\n";
    for (const auto& receipt : snapshot.receipts)
    {
        const auto track = std::find_if(tracks.begin(), tracks.end(), [&receipt](const auto& item) {
            return item.first == receipt.targetInstanceId;
        });
        const bool present = std::find(snapshot.liveInstances.begin(), snapshot.liveInstances.end(),
                                       receipt.targetInstanceId) != snapshot.liveInstances.end();
        const char* status = receipt.result == aiautopan::ProposalHistoryReceipt::Restored ? "restored guarded snapshot"
                           : receipt.result == aiautopan::ProposalHistoryReceipt::Changed ? "state changed; not restored"
                           : receipt.result == aiautopan::ProposalHistoryReceipt::NoProposal ? "matching snapshot unavailable"
                           : receipt.result == aiautopan::ProposalHistoryReceipt::Unconfirmed ? "stopped waiting; outcome unknown"
                           : present ? "waiting for response" : "not currently detected; unconfirmed";
        report << "- " << (track != tracks.end() && track->second.isNotEmpty() ? track->second : "Unnamed track")
               << " (ID " << juce::String(receipt.targetInstanceId) << "): " << status << "\n";
    }
    aiautopan::DirectiveDeliverySnapshot directiveDelivery;
    if (!mixBus.snapshotDirectiveDelivery(directiveDelivery))
        report << "\nOriginal proposal delivery details are temporarily unavailable.\n";
    else if (directiveDelivery.epoch != snapshot.directiveEpoch)
        report << "\nA newer proposal has superseded the original delivery details.\n";
    else
    {
        for (const auto& receipt : directiveDelivery.receipts)
        {
            if (std::any_of(snapshot.receipts.begin(), snapshot.receipts.end(), [&receipt](const auto& item) {
                    return item.targetInstanceId == receipt.targetInstanceId;
                }))
                continue;
            const auto track = std::find_if(tracks.begin(), tracks.end(), [&receipt](const auto& item) {
                return item.first == receipt.targetInstanceId;
            });
            const char* status = receipt.result == aiautopan::DirectiveReceipt::Blocked ? "proposal blocked; not targeted"
                               : receipt.result == aiautopan::DirectiveReceipt::Rejected ? "proposal rejected; not targeted"
                               : receipt.result == aiautopan::DirectiveReceipt::Unconfirmed ? "proposal delivery unconfirmed; not targeted"
                               : "previous restore not confirmed; not targeted";
            report << "- " << (track != tracks.end() && track->second.isNotEmpty() ? track->second : "Unnamed track")
                   << " (ID " << juce::String(receipt.targetInstanceId) << "): " << status << "\n";
        }
    }
    report << "\nOnly tracks that accepted the proposal are targeted. Restores are independent, not atomic; "
              "host automation or edits can race with or override them. Check each track and save a backup.";
    return report;
}

std::vector<aiautopan::TrackMaskingRule> AIAutoPanAudioProcessor::getTrackMaskingRules() const
{
    const std::lock_guard<std::mutex> rulesLock(trackMaskingRulesMutex);
    return trackMaskingRules;
}

bool AIAutoPanAudioProcessor::setTrackMaskingRule(const aiautopan::TrackMaskingRule& rule)
{
    if (!aiautopan::isValidTrackMaskingRule(rule))
        return false;

    {
        const std::lock_guard<std::mutex> rulesLock(trackMaskingRulesMutex);
        const auto existing = std::find_if(trackMaskingRules.begin(), trackMaskingRules.end(),
            [&rule](const auto& current) {
                return (current.priorityTrackId == rule.priorityTrackId
                        && current.yieldingTrackId == rule.yieldingTrackId)
                    || (current.priorityTrackName == rule.priorityTrackName
                        && current.yieldingTrackName == rule.yieldingTrackName);
            });
        if (existing != trackMaskingRules.end())
            *existing = rule;
        else
        {
            if (trackMaskingRules.size() >= 16)
                return false;
            trackMaskingRules.push_back(rule);
        }
    }

    updateHostDisplay();
    return true;
}

bool AIAutoPanAudioProcessor::removeTrackMaskingRule(size_t index)
{
    {
        const std::lock_guard<std::mutex> rulesLock(trackMaskingRulesMutex);
        if (index >= trackMaskingRules.size())
            return false;
        trackMaskingRules.erase(trackMaskingRules.begin() + static_cast<std::ptrdiff_t>(index));
    }

    updateHostDisplay();
    return true;
}

void AIAutoPanAudioProcessor::updateDurableTrackProposalEdit(
    const aiautopan::MixTrackSnapshot& track, int profile, int strengthPct, int included,
    int section, const PendingSectionSettings* sectionSettings, float sectionTransitionMs)
{
    const std::lock_guard<std::mutex> editsLock(durableTrackProposalEditsMutex);
    const bool trackNameIsUnique = !track.trackName.empty()
        && std::count_if(pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
            [&track](const auto& candidate) { return candidate.trackName == track.trackName; }) == 1;
    auto edit = std::find_if(durableTrackProposalEdits.begin(), durableTrackProposalEdits.end(),
        [&track, trackNameIsUnique](const auto& candidate) {
            return (candidate.targetInstanceId != 0 && candidate.targetInstanceId == track.instanceId)
                || (trackNameIsUnique && !candidate.trackName.empty()
                    && candidate.trackName == track.trackName);
        });
    if (edit == durableTrackProposalEdits.end())
    {
        if (durableTrackProposalEdits.size() >= static_cast<size_t>(aiautopan::kMaxMixTracks))
            return;
        durableTrackProposalEdits.emplace_back();
        edit = std::prev(durableTrackProposalEdits.end());
    }

    edit->targetInstanceId = track.instanceId;
    edit->trackName = track.trackName;
    if (profile != -2)
        edit->profile = profile;
    if (strengthPct != -2)
        edit->strengthPct = strengthPct;
    if (included != -1)
        edit->included = included;
    if (section >= 0 && section < 3 && sectionSettings != nullptr)
    {
        edit->hasSectionSettings[static_cast<size_t>(section)] = true;
        edit->sectionSettings[static_cast<size_t>(section)] = *sectionSettings;
    }
    if (sectionTransitionMs != -999.0f)
    {
        edit->hasSectionTransition = true;
        edit->sectionTransitionMs = sectionTransitionMs;
    }
}

bool AIAutoPanAudioProcessor::canApplyPendingWholeSongMix() const
{
    const std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
    if (!pendingWholeSongReviewAvailable)
        return false;

    const bool hasIncludedTracks = std::any_of(
        pendingWholeSongDirectives.begin(), pendingWholeSongDirectives.end(),
        [this](const auto& directive) {
            return !pendingExcludedTrackIds.contains(directive.targetInstanceId);
        });
    return hasIncludedTracks
        || (hasPendingAutoMasterProfile && aiautopan::isSafeAutoMasterProfile(pendingAutoMasterProfile)
            && pendingAutoMasterProfile.valid);
}

bool AIAutoPanAudioProcessor::hasPendingAutoMasterProposal() const
{
    const std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
    return pendingWholeSongReviewAvailable && hasPendingAutoMasterProfile
        && aiautopan::isSafeAutoMasterProfile(pendingAutoMasterProfile)
        && pendingAutoMasterProfile.valid;
}

bool AIAutoPanAudioProcessor::beginPendingMasterPreview()
{
    const std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
    const auto epoch = masterPreviewLifecycle.prepareStart();
    if (!pendingWholeSongReviewAvailable || !hasPendingAutoMasterProfile
        || !pendingAutoMasterProfile.valid || !aiautopan::isSafeAutoMasterProfile(pendingAutoMasterProfile)
        || !atomicMasterBusMode.load(std::memory_order_relaxed) || isNonRealtime()
        || !masterPreviewLifecycle.canStart()
        || atomicListenRef.load(std::memory_order_relaxed) || isBlindAutoMasterAB()
        || apvts.getRawParameterValue("aiBypass")->load(std::memory_order_relaxed) > 0.5f
        || apvts.getRawParameterValue("autoMasterEnabled")->load(std::memory_order_relaxed) <= 0.5f)
        return false;
    masterPreviewSource.publish(std::make_shared<MasterPreviewSource>(
        MasterPreviewSource { pendingAutoMasterProfile, epoch }));
    liveAbLoudness.clear();
    return masterPreviewLifecycle.commit(epoch);
}

void AIAutoPanAudioProcessor::stopPendingMasterPreview() noexcept
{
    masterPreviewLifecycle.stop();
}

bool AIAutoPanAudioProcessor::isPendingMasterPreviewActive() const noexcept
{
    return masterPreviewLifecycle.isActive();
}

bool AIAutoPanAudioProcessor::beginFullProposalAudition()
{
    if (isFullProposalAuditionActive())
        return true;
    std::vector<aiautopan::SharedTrackDirective> directives;
    std::vector<aiautopan::MixTrackSnapshot> summary;
    bool hasMaster = false;
    {
        const std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
        if (!pendingWholeSongReviewAvailable)
            return false;
        directives = pendingWholeSongDirectives;
        std::erase_if(directives, [this](const auto& directive) {
            return pendingExcludedTrackIds.contains(directive.targetInstanceId);
        });
        summary = pendingWholeSongSummary;
        hasMaster = hasPendingAutoMasterProfile && pendingAutoMasterProfile.valid;
    }
    if (directives.empty() && !hasMaster)
        return false;
    bool startedAny = false;
    if (!directives.empty())
        startedAny = applyWholeSongDirectives(directives, summary, false);
    if (hasMaster)
        startedAny = beginPendingMasterPreview() || startedAny;
    if (startedAny)
        fullProposalAuditionActive.store(true, std::memory_order_release);
    return startedAny;
}

void AIAutoPanAudioProcessor::stopFullProposalAudition()
{
    if (!fullProposalAuditionActive.exchange(false, std::memory_order_acq_rel))
        return;
    stopPendingMasterPreview();
    sendProposalHistory(false);
}

juce::String AIAutoPanAudioProcessor::getPendingWholeSongReviewText(bool includeAllTracks) const
{
    const auto uiSnapshot = getUIStateSnapshot();
    const auto freshness = uiSnapshot.analysisFreshness;
    const std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
    if (!pendingWholeSongReviewAvailable)
        return "There is no pending whole-song mix to review.";

    const auto includedCount = static_cast<int>(std::count_if(
        pendingWholeSongDirectives.begin(), pendingWholeSongDirectives.end(),
        [this](const auto& directive) {
            return !pendingExcludedTrackIds.contains(directive.targetInstanceId);
        }));
    juce::String text;
    text << "STEP 2 OF 3 - REVIEW\n"
         << "Choose which tracks to include in Menu > Pending Track Proposals. "
         << "Apply Selected sends the checked track changes asynchronously. Track protections can alter or block them; "
         << "check Menu > Last Linked-Track Delivery afterward. "
         << "Discard Preview removes the proposal; "
         << "Keep Editing leaves it staged.\n\n";
    if (freshness.isNotEmpty())
        text << freshness << "\n\n";
    text << formatMixSafetyCues(uiSnapshot.allTracks) << "\n";
    text << "Selected mix intent: " << aiautopan::getMixIntentName(pendingWholeSongMixIntent) << "\n\n";
    static constexpr const char* profileNames[] { "Conservative", "Balanced", "Creative" };
    text << "Default staged track profile: " << profileNames[std::clamp(pendingWholeSongProposalProfile, 0, 2)]
         << (pendingTrackProposalProfiles.empty() ? "" : " (some tracks use individual profiles)")
         << ". Profile changes affect selected targets, not a full blend with current settings.\n\n";
    if (hasPendingAutoMasterProfile && pendingAutoMasterProfile.valid)
    {
        static constexpr const char* masterCharacters[] { "Balanced", "Transparent", "Punch" };
        const int character = std::clamp(pendingAutoMasterProfile.character, 0, 2);
        text << "AutoMaster character: " << masterCharacters[character]
             << " (candidate is staged for review; it is not active until applied).\n\n";
    }
    const auto feedbackIndex = static_cast<size_t>(std::clamp(pendingWholeSongMixIntent, 0, 5));
    uint64_t acceptedFeedback = 0;
    uint64_t rejectedFeedback = 0;
    uint64_t completedFeedbackReviews = 0;
    uint32_t reviewedRoleGroupMask = 0;
    uint64_t preferredPre = 0;
    uint64_t preferredPost = 0;
    {
        const std::lock_guard<std::mutex> feedbackLock(proposalFeedbackMutex);
        acceptedFeedback = proposalFeedbackAccepted[feedbackIndex];
        rejectedFeedback = proposalFeedbackRejected[feedbackIndex];
        completedFeedbackReviews = proposalFeedbackReviews[feedbackIndex];
        reviewedRoleGroupMask = proposalFeedbackRoleMask[feedbackIndex];
        preferredPre = autoMixPreferencePre[feedbackIndex];
        preferredPost = autoMixPreferencePost[feedbackIndex];
    }
    const float feedbackScale = aiautopan::getProposalFeedbackScale(
        acceptedFeedback, rejectedFeedback, completedFeedbackReviews,
        8, reviewedRoleGroupMask, 3);
    text << "Local proposal feedback for this intent: "
    << juce::String(static_cast<int64_t>(acceptedFeedback)) << " accepted / "
    << juce::String(static_cast<int64_t>(rejectedFeedback)) << " rejected across "
    << juce::String(static_cast<int64_t>(completedFeedbackReviews)) << " applied reviews; "
    << (feedbackScale == 1.0f && (completedFeedbackReviews < 3
                                  || acceptedFeedback + rejectedFeedback < 8
                                  || std::popcount(reviewedRoleGroupMask) < 3)
            ? "personalization is not active yet (requires 3 reviews, 8 confident decisions, and 3 role groups)."
            : "proposal strength is " + juce::String(feedbackScale, 2) + "x.")
    << " Counts are stored in this plugin's project state; no audio or telemetry is uploaded.\n\n";
    const float preferenceScale = aiautopan::getAutoMixPreferenceScale(preferredPost, preferredPre);
    if (isBlindAutoMixAbMode())
    {
        text << "Blind A/B preferences for this intent: "
             << juce::String(static_cast<int64_t>(preferredPre + preferredPost))
             << " ratings; identity counts are hidden until Blind A/B is disabled. "
             << ((preferredPre + preferredPost) < 3
                     ? "The preference nudge starts after 3 explicit ratings."
                     : "Proposal strength nudge is " + juce::String(preferenceScale, 2) + "x (bounded to +/-5%).")
             << " Feature feedback is learned only for confident, single-category proposals, grouped by role and mix intent; mixed-category proposals are not attributed to one feature.\n\n";
    }
    else
    {
        text << "Pre/Post A/B preferences for this intent: "
             << juce::String(static_cast<int64_t>(preferredPre)) << " Pre / "
             << juce::String(static_cast<int64_t>(preferredPost)) << " Post ratings; "
             << ((preferredPre + preferredPost) < 3
                     ? "the preference nudge starts after 3 explicit ratings."
                     : "proposal strength nudge is " + juce::String(preferenceScale, 2) + "x (bounded to +/-5%).")
             << " Feature feedback is learned only for confident, single-category proposals, grouped by role and mix intent; mixed-category proposals are not attributed to one feature.\n\n";
    }
    const float estimatedGainShiftDb = estimateWeightedGainShiftDb(
        pendingWholeSongDirectives, pendingWholeSongSummary, &pendingExcludedTrackIds);
    text << "Estimated gain-only energy shift for selected tracks: "
         << (estimatedGainShiftDb >= 0.0f ? "+" : "")
         << juce::String(estimatedGainShiftDb, 2)
         << " dB. This estimate uses track RMS and proposed gain only; it is not a render measurement and excludes EQ, compression, and other DSP.\n\n";
    text << "Track proposals (" << includedCount << " of "
         << static_cast<int>(pendingWholeSongDirectives.size()) << " selected for apply):\n"
         << "Role confidence combines detection confidence with consistency over active audio; it is not a calibrated probability. "
         << "Evidence labels summarize duration and role confidence only, not the quality or certainty of the mix. "
         << "Tracks below 50% start excluded; explicitly include them only after checking the role. "
         << "Use Menu > Pending Track Proposals to change individual selections. "
         << "A track may disconnect or block directives after this snapshot; check delivery after applying. "
         << "Peak capture depends on linked synchronization and may miss audio at the beginning or end; "
         << "verify the finished output with a true-peak meter.\n";
    const auto maskingRules = getTrackMaskingRules();
    if (!maskingRules.empty())
    {
        text << "\nConfigured track-to-track masking rules (based on concurrent active analysis windows):\n";
        for (const auto& rule : maskingRules)
            text << "- " << juce::String(rule.priorityTrackName) << " has priority over "
                 << juce::String(rule.yieldingTrackName) << "; "
                 << juce::String(rule.minFrequencyHz, 0) << "–"
                 << juce::String(rule.maxFrequencyHz, 0) << " Hz, maximum "
                 << juce::String(rule.maxCutDb, 1) << " dB cut.\n";
        text << "Rules are stored in project state and affect a newly solved proposal; changing a rule does not rewrite this staged proposal.\n";
    }
    if (!pendingUnobservedTrackNames.empty())
    {
        text << "\nLinked tracks with no active audio observed during analysis (no proposal):\n";
        for (const auto& name : pendingUnobservedTrackNames)
            text << "- " << juce::String(name) << "\n";
        text << "These tracks may be intentionally silent; replay a relevant passage to analyze them.\n";
    }
    static constexpr std::array<float, 6> eqFrequencies = { 65.0f, 160.0f, 400.0f, 1200.0f, 3500.0f, 9500.0f };
    const int maxRows = includeAllTracks
        ? static_cast<int>(pendingWholeSongDirectives.size())
        : std::min(12, static_cast<int>(pendingWholeSongDirectives.size()));
    for (int i = 0; i < maxRows; ++i)
    {
        const auto& directive = pendingWholeSongDirectives[static_cast<size_t>(i)];
        const bool included = !pendingExcludedTrackIds.contains(directive.targetInstanceId);
        const auto track = std::find_if(pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
            [&directive](const aiautopan::MixTrackSnapshot& candidate) {
                return candidate.instanceId == directive.targetInstanceId;
            });
        const juce::String name = (track != pendingWholeSongSummary.end() && !track->trackName.empty())
            ? juce::String(track->trackName)
            : ("Track " + juce::String(i + 1));
        const auto role = static_cast<aiautopan::InstrumentRole>(directive.assignedRole);
        const auto& roleProfile = aiautopan::getRoleProfile(role);
        const float roleScore = (track != pendingWholeSongSummary.end())
            ? std::clamp(track->roleConfidence, 0.0f, 1.0f)
            : 0.0f;
        const juce::String priority = directive.assignedPriority == 1 ? "Hero"
                                    : directive.assignedPriority == 3 ? "Support"
                                    : "Normal";
        const auto trackProfile = pendingTrackProposalProfiles.find(directive.targetInstanceId);
        const int selectedProfile = trackProfile == pendingTrackProposalProfiles.end()
            ? pendingWholeSongProposalProfile : trackProfile->second;
        text << "\n- [" << (included ? "APPLY" : "KEEP CURRENT") << "] "
             << name << " — " << roleProfile.name
             << " (whole-song role score " << juce::String(roleScore * 100.0f, 0) << "%)"
             << " [profile: " << profileNames[std::clamp(selectedProfile, 0, 2)] << "]";
        if (roleScore < 0.50f)
            text << " [CHECK ROLE]";
        if (track != pendingWholeSongSummary.end()
            && (track->channelFeaturesMask & aiautopan::kTrackBlocksMasterDirectives) != 0)
            text << " [BLOCKS MASTER DIRECTIVES; unlock and re-solve to include]";
        if (track != pendingWholeSongSummary.end()
            && (track->channelFeaturesMask & aiautopan::kTrackLimitsDirectiveTargets) != 0)
            text << " [TARGET LIMITS ACTIVE; actual received targets may differ]";
        if (track != pendingWholeSongSummary.end()
            && (track->channelFeaturesMask & aiautopan::kTrackExcludesDirectiveTargets) != 0)
            text << " [TARGET EXCLUSIONS ACTIVE; some shown targets will not be applied]";
        if (track != pendingWholeSongSummary.end()
            && (track->channelFeaturesMask & aiautopan::kTrackPinsLiveTargets) != 0)
            text << " [LIVE TARGET PINS ACTIVE; applied DSP targets may differ; synced A/B skipped]";
        if (track != pendingWholeSongSummary.end())
        {
            text << "\n  Observed: RMS " << juce::String(track->rmsDb, 1)
                 << " dBFS; PLR " << juce::String(track->dynamicRangePlr, 1)
                 << " dB; transient ratio " << juce::String(track->transientRatio, 2)
                 << "; stereo correlation " << juce::String(track->stereoCorrelation, 2);
            if (track->resonanceSeverity > 0.05f)
                text << "; resonance candidate " << juce::String(track->resonanceFreqHz, 0)
                     << " Hz (severity " << juce::String(track->resonanceSeverity, 2) << ")";
            if (track->maxTruePeakDbTp > -70.0f)
                text << "; input true peak " << juce::String(track->maxTruePeakDbTp, 1)
                     << (track->analysisPeakFromFallback
                         ? " dBTP (held meter fallback may include audio before analysis)"
                         : " dBTP (captured after linked synchronization)");
            text << ".\n";
        }
        if (track != pendingWholeSongSummary.end())
        {
            const auto idx = static_cast<size_t>(std::distance(pendingWholeSongSummary.begin(), track));
            if (idx < pendingWholeSongSectionStats.size())
            {
                const auto& stats = pendingWholeSongSectionStats[idx];
                text << "  " << describeProposalEvidence(stats.activeFrames, roleScore) << "\n";
                text << "  " << describeSectionCoverage(stats);
                if (stats.activeFrames < 75 || roleScore < 0.80f)
                    text << "  Gain, pan, EQ, compression, saturation, air and filter moves are reduced for limited evidence.\n";
            }
        }
        text << "\n  Mix role: " << priority
             << "; gain " << (directive.assignedGainDb >= 0.0f ? "+" : "")
             << juce::String(directive.assignedGainDb, 1) << " dB; pan "
             << juce::String(std::abs(directive.assignedPan) * 100.0f, 0)
             << (std::abs(directive.assignedPan) < 0.04f ? "% center" : (directive.assignedPan < 0.0f ? "% L" : "% R"))
             << "; width " << juce::String(directive.widthAmount, 0) << "%\n";

        juce::StringArray eqMoves;
        for (size_t band = 0; band < eqFrequencies.size(); ++band)
        {
            const float gainDb = directive.assignedEq6Db[band];
            if (std::abs(gainDb) >= 0.5f)
            {
                eqMoves.add(juce::String(static_cast<int>(eqFrequencies[band])) + " Hz "
                            + (gainDb > 0.0f ? "+" : "") + juce::String(gainDb, 1) + " dB");
            }
        }
        if (eqMoves.isEmpty())
            text << "  EQ: no substantial 6-band move proposed\n";
        else
            text << "  EQ: " << eqMoves.joinIntoString(", ") << "\n";

        text << "  Compression: " << juce::String(directive.assignedCompRatio, 2) << ":1; threshold "
             << juce::String(directive.assignedCompThreshDb, 1) << " dB; attack "
             << juce::String(directive.assignedCompAttackMs, 1) << " ms; release "
             << juce::String(directive.assignedCompReleaseMs, 1) << " ms; mix "
             << juce::String(directive.assignedCompMix * 100.0f, 0) << "%.\n";

        text << "  Why: " << describeTrackProposal(
            directive, track != pendingWholeSongSummary.end() ? &*track : nullptr) << ".\n";

        juce::StringArray tradeoffs;
        if (std::abs(directive.assignedGainDb) >= 1.0f)
            tradeoffs.add("gain changes loudness and headroom; compare level-matched");
        if (!eqMoves.isEmpty())
            tradeoffs.add("EQ changes timbre and boosts consume headroom");
        if (std::abs(directive.assignedPan) >= 0.08f || std::abs(directive.widthAmount) >= 10.0f)
            tradeoffs.add("stereo placement can affect mono compatibility");
        if (directive.assignedCompMix > 0.05f && directive.assignedCompRatio > 1.1f)
            tradeoffs.add("compression can reduce transient punch");
        if (!tradeoffs.isEmpty())
            text << "  Listen for: " << tradeoffs.joinIntoString("; ") << ".\n";
    }
    if (!includeAllTracks && static_cast<int>(pendingWholeSongDirectives.size()) > maxRows)
        text << "\n... and " << static_cast<int>(pendingWholeSongDirectives.size()) - maxRows
             << " more tracks (full proposal list is included in the exported report).\n";

    if (hasPendingAutoMasterProfile && pendingAutoMasterProfile.valid
        && aiautopan::isSafeAutoMasterProfile(pendingAutoMasterProfile))
    {
        const auto& profile = pendingAutoMasterProfile;
        text << "\nMaster proposal:\n"
             << "- Analysis signal/coverage confidence: " << juce::String(profile.analysisConfidence * 100.0f, 0)
             << "% (" << juce::String(profile.analyzedSeconds, 1) << " active seconds, "
             << profile.analyzedFrames << " blocks; full-strength suggestions require 3 active seconds and adequate signal)\n"
             << "- Average analyzed short-term level: " << juce::String(profile.analyzedLufs, 1) << " LUFS-S; "
             << "peak target: " << juce::String(profile.limiterCeilingDb, 1) << " dBTP\n"
             << "- EQ: sub " << juce::String(profile.subTiltDb, 1) << " dB, mud "
             << juce::String(profile.mudCutDb, 1) << " dB, presence "
             << juce::String(profile.presenceDb, 1) << " dB, air "
             << juce::String(profile.airShelfDb, 1) << " dB\n"
             << "- Limiter drive: " << juce::String(profile.limiterDriveDb, 1)
             << " dB; input trim: " << juce::String(profile.inputTrimDb, 1)
             << " dB. Drive may be reduced using held input peak; output peak is not guaranteed.\n"
             << (profile.usedReferenceTarget
                    ? "- Reference guidance: " + juce::String(profile.referenceMatchAmount * 100.0f, 0)
                        + "% match; reference " + juce::String(profile.referenceLufs, 1)
                        + " LUFS. This guides tonal/target balance; it does not copy the reference master.\n"
                    : "")
             << (profile.analysisConfidence < 0.60f
                    ? "- Low signal/coverage confidence: corrective settings are softened; check level and analyze a longer passage before relying on them.\n"
                    : "")
             << "- This is a proposed setting, not a rendered LUFS-I or true-peak verification.\n";
    }
    return text;
}

std::vector<AIAutoPanAudioProcessor::PendingMixTrackChoice>
AIAutoPanAudioProcessor::getPendingWholeSongTrackChoices() const
{
    const std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
    std::vector<PendingMixTrackChoice> choices;
    if (!pendingWholeSongReviewAvailable)
        return choices;

    choices.reserve(pendingWholeSongDirectives.size());
    for (size_t i = 0; i < pendingWholeSongDirectives.size(); ++i)
    {
        const auto& directive = pendingWholeSongDirectives[i];
        const auto track = std::find_if(
            pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
            [&directive](const aiautopan::MixTrackSnapshot& candidate) {
                return candidate.instanceId == directive.targetInstanceId;
            });
        PendingMixTrackChoice choice;
        choice.targetInstanceId = directive.targetInstanceId;
        choice.reviewRevision = pendingWholeSongReviewRevision;
        const auto trackProfile = pendingTrackProposalProfiles.find(directive.targetInstanceId);
        choice.proposalProfile = trackProfile == pendingTrackProposalProfiles.end()
            ? pendingWholeSongProposalProfile : trackProfile->second;
        const auto trackStrength = pendingTrackProposalStrengths.find(directive.targetInstanceId);
        choice.proposalStrengthPct = trackStrength == pendingTrackProposalStrengths.end()
            ? 100 : trackStrength->second;
        choice.displayName = (track != pendingWholeSongSummary.end() && !track->trackName.empty())
            ? juce::String(track->trackName)
            : ("Track " + juce::String(static_cast<int>(i + 1)));
        choice.roleName = aiautopan::getRoleProfile(
            static_cast<aiautopan::InstrumentRole>(directive.assignedRole)).shortName;
        choice.roleConfidence = track != pendingWholeSongSummary.end()
            ? std::clamp(track->roleConfidence, 0.0f, 1.0f)
            : 0.0f;
        choice.rationale = describeTrackProposal(
            directive, track != pendingWholeSongSummary.end() ? &*track : nullptr);
        choice.blocksMasterDirectives = track != pendingWholeSongSummary.end()
            && (track->channelFeaturesMask & aiautopan::kTrackBlocksMasterDirectives) != 0;
        choice.limitsDirectiveTargets = track != pendingWholeSongSummary.end()
            && (track->channelFeaturesMask & aiautopan::kTrackLimitsDirectiveTargets) != 0;
        choice.excludesDirectiveTargets = track != pendingWholeSongSummary.end()
            && (track->channelFeaturesMask & aiautopan::kTrackExcludesDirectiveTargets) != 0;
        choice.pinsLiveTargets = track != pendingWholeSongSummary.end()
            && (track->channelFeaturesMask & aiautopan::kTrackPinsLiveTargets) != 0;
        if (choice.blocksMasterDirectives)
            choice.rationale = "Track blocks incoming master directives; unlock it and re-solve before including it. "
                + choice.rationale;
        if (choice.limitsDirectiveTargets)
            choice.rationale = "Track limits some incoming targets; the applied targets may differ from this preview. "
                + choice.rationale;
        if (choice.excludesDirectiveTargets)
            choice.rationale = "Track excludes some incoming target categories; shown targets may not be applied. "
                + choice.rationale;
        if (choice.pinsLiveTargets)
            choice.rationale = "Track pins live DSP targets; shown targets may not be heard and synchronized A/B is skipped. "
                + choice.rationale;
        if (track != pendingWholeSongSummary.end())
        {
            if (directive.assignedGainDb >= 10.45f)
                choice.rationale = "Gain is near the +10.5 dB AutoMix limit. If this track is still quiet, check its source level and peaks before adjusting input gain and reanalyzing. "
                    + choice.rationale;
            else if (std::isfinite(track->maxTruePeakDbTp) && track->maxTruePeakDbTp > -70.0f)
            {
                const float peakLimit = aiautopan::autoMixPeakGainLimit(directive, *track);
                if (peakLimit < -10.5f && directive.assignedGainDb <= -10.45f)
                    choice.rationale = "The estimated input peak exceeds the available gain reduction. Reduce the source level and reanalyze. "
                        + choice.rationale;
                else if (peakLimit >= -10.5f && peakLimit <= 10.5f
                         && std::abs(directive.assignedGainDb - peakLimit) <= 0.05f)
                    choice.rationale = "Gain is at or near the input-peak allowance. Check the held peak and processing before increasing the source level. "
                        + choice.rationale;
            }
            const auto idx = static_cast<size_t>(std::distance(pendingWholeSongSummary.begin(), track));
            if (idx < pendingWholeSongSectionStats.size())
            {
                choice.analysisCoverage = describeSectionCoverage(pendingWholeSongSectionStats[idx]);
                choice.evidenceSummary = describeProposalEvidence(
                    pendingWholeSongSectionStats[idx].activeFrames, track->roleConfidence);
            }
            if (i < pendingWholeSongBaseDirectives.size()
                && pendingWholeSongBaseDirectives[i].targetInstanceId == directive.targetInstanceId)
            {
                static constexpr std::array<const char*, 3> names { "Conservative", "Balanced", "Creative" };
                choice.profileComparison = "Profile target comparison (not audio audition):\n";
                for (int profile = 0; profile < static_cast<int>(names.size()); ++profile)
                {
                    auto option = pendingWholeSongBaseDirectives[i];
                    aiautopan::applyAutoMixProposalProfile(option, *track, profile);
                    aiautopan::limitAutoMixGainForPeak(option, *track);
                    choice.profileComparison << names[static_cast<size_t>(profile)]
                        << (profile == choice.proposalProfile ? " (selected profile): " : ": ");
                    if (aiautopan::isSafeAutoMixDirective(option))
                        choice.profileComparison << "gain " << juce::String(option.assignedGainDb, 1)
                            << " dB, pan " << juce::String(option.assignedPan * 100.0f, 0)
                            << ", comp " << juce::String(option.assignedCompRatio, 2) << ":1\n";
                    else
                        choice.profileComparison << "unavailable (safety check)\n";
                }
                choice.profileComparison << "Profile comparisons omit individual section edits; choose Track Profile to change this track.\n";
            }
        }
        if (choice.evidenceSummary.isEmpty())
            choice.evidenceSummary = describeProposalEvidence(0, -1.0f);
        if (track != pendingWholeSongSummary.end())
        {
            choice.parameterChanges << "Analysis snapshot -> proposed target\n"
                << "Pan: " << juce::String(track->currentPan * 100.0f, 0) << " -> "
                << juce::String(directive.assignedPan * 100.0f, 0) << " (L -100 / R +100)\n";
        }
        else
            choice.parameterChanges = "Current track snapshot unavailable.\n";
        choice.parameterChanges << "Gain target: " << juce::String(directive.assignedGainDb, 1) << " dB\n"
            << "6-band EQ targets (dB): ";
        for (size_t band = 0; band < std::size(directive.assignedEq6Db); ++band)
        {
            if (band != 0)
                choice.parameterChanges << ", ";
            choice.parameterChanges << juce::String(directive.assignedEq6Db[band], 1);
        }
        choice.parameterChanges << "\nPrevious gain and EQ settings are unavailable in the analysis snapshot.\n";
        choice.parameterChanges << "Compressor target: " << juce::String(directive.assignedCompRatio, 2)
            << ":1, " << juce::String(directive.assignedCompThreshDb, 1)
            << " dB threshold, " << juce::String(directive.assignedCompAttackMs, 1)
            << " ms attack, " << juce::String(directive.assignedCompReleaseMs, 1)
            << " ms release, " << juce::String(directive.assignedCompMix * 100.0f, 0)
            << "% mix. Previous compressor settings are unavailable.\n";
        if (directive.hasSectionAutomation != 0 && directive.staticMixLock == 0)
        {
            choice.hasEditableSections = true;
            choice.sectionTransitionMs = directive.sectionTransitionMs;
            static constexpr std::array<const char*, 3> sectionNames { "Drop", "Breakdown", "Buildup" };
            choice.parameterChanges << "\nSection adjustments (when scene morphing is enabled; relative to base targets):\n";
            for (size_t section = 0; section < sectionNames.size(); ++section)
            {
                auto& settings = choice.sections[section];
                settings.gainDb = directive.sectionGainTrimDb[section];
                settings.depth = directive.sectionDepthTrim[section];
                settings.width = directive.sectionWidthTrim[section];
                settings.compThresholdDb = directive.sectionCompThreshTrimDb[section];
                settings.tailScale = directive.sectionTailScale[section];
                std::copy(std::begin(directive.sectionEq6TrimDb[section]),
                          std::end(directive.sectionEq6TrimDb[section]), settings.eqDb.begin());
                choice.parameterChanges << sectionNames[section]
                    << ": gain " << juce::String(directive.sectionGainTrimDb[section], 1)
                    << " dB, depth " << juce::String(directive.sectionDepthTrim[section] * 100.0f, 0)
                    << "%, width " << juce::String(directive.sectionWidthTrim[section] * 100.0f, 0)
                    << "%, compressor threshold " << juce::String(directive.sectionCompThreshTrimDb[section], 1)
                    << " dB, tails " << juce::String(directive.sectionTailScale[section] * 100.0f, 0) << "%.\n";
                choice.parameterChanges << "  EQ offsets (65, 160, 400, 1200, 3500, 9500 Hz): ";
                for (size_t band = 0; band < 6; ++band)
                    choice.parameterChanges << (band == 0 ? "" : ", ")
                        << juce::String(directive.sectionEq6TrimDb[section][band], 1);
                choice.parameterChanges << " dB.\n";
            }
            choice.parameterChanges << "Transitions follow detected sections and are smoothed; track protections may alter these values.\n";
            choice.parameterChanges << (directive.sectionTransitionMs < 0.0f
                ? "Transition: retain the track's current setting.\n"
                : "Transition time constant: " + juce::String(directive.sectionTransitionMs, 0) + " ms.\n");
        }
        if (track != pendingWholeSongSummary.end())
        {
            choice.parameterChanges << "\nExpected targets using last observed track protections (may have changed):\n";
            if (choice.blocksMasterDirectives)
                choice.parameterChanges << "Track blocked incoming directives at the snapshot.\n";
            else if (const auto limited = aiautopan::limitDirectiveTargets(directive, track->directiveLimitPreset))
            {
                const auto describeCategory = [&](const char* label, uint8_t exclusion, uint8_t pin,
                                                  const juce::String& value) {
                    choice.parameterChanges << label << ": ";
                    if ((track->directiveExclusions & exclusion) != 0)
                        choice.parameterChanges << "excluded; previous target retained";
                    else if ((track->liveTargetPins & pin) != 0)
                        choice.parameterChanges << "live DSP target pinned; value unavailable";
                    else
                        choice.parameterChanges << value;
                    choice.parameterChanges << "\n";
                };
                describeCategory("Gain", aiautopan::excludeDirectiveGain, aiautopan::pinGain,
                                 juce::String(limited->assignedGainDb, 1) + " dB");
                describeCategory("Pan", aiautopan::excludeDirectivePan, aiautopan::pinPan,
                                 juce::String(limited->assignedPan * 100.0f, 0));
                juce::String eqValues;
                for (const auto value : limited->assignedEq6Db)
                    eqValues << (eqValues.isEmpty() ? "" : ", ") << juce::String(value, 1);
                describeCategory("6-band EQ (dB)", aiautopan::excludeDirectiveEq, aiautopan::pinEq, eqValues);
                describeCategory("Compressor ratio", aiautopan::excludeDirectiveCompressor, aiautopan::pinCompressor,
                                 juce::String(limited->assignedCompRatio, 2) + ":1");
                choice.parameterChanges << "Other mode, automation and bypass settings can still change the result.\n";
            }
            else
                choice.parameterChanges << "Unavailable: target limit validation failed.\n";
        }
        choice.gainDb = directive.assignedGainDb;
        choice.pan = directive.assignedPan;
        choice.included = !pendingExcludedTrackIds.contains(directive.targetInstanceId);
        choices.push_back(std::move(choice));
    }
    return choices;
}

bool AIAutoPanAudioProcessor::setPendingWholeSongTrackIncluded(
    uint64_t reviewRevision, uint64_t targetInstanceId, bool included)
{
    std::unique_lock<std::mutex> pendingLock(pendingReviewMutex);
    if (!pendingWholeSongReviewAvailable || reviewRevision != pendingWholeSongReviewRevision)
        return false;

    const auto track = std::find_if(
        pendingWholeSongDirectives.begin(), pendingWholeSongDirectives.end(),
        [targetInstanceId](const aiautopan::SharedTrackDirective& directive) {
            return directive.targetInstanceId == targetInstanceId;
        });
    if (track == pendingWholeSongDirectives.end())
        return false;
    if (included)
    {
        const auto summary = std::find_if(
            pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
            [targetInstanceId](const auto& candidate) { return candidate.instanceId == targetInstanceId; });
        if (summary != pendingWholeSongSummary.end()
            && (summary->channelFeaturesMask & aiautopan::kTrackBlocksMasterDirectives) != 0)
            return false;
        if (summary != pendingWholeSongSummary.end())
            updateDurableTrackProposalEdit(*summary, -2, -2, 1, -1, nullptr, -999.0f);
    }
    else
    {
        const auto summary = std::find_if(
            pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
            [targetInstanceId](const auto& candidate) { return candidate.instanceId == targetInstanceId; });
        if (summary != pendingWholeSongSummary.end())
            updateDurableTrackProposalEdit(*summary, -2, -2, 0, -1, nullptr, -999.0f);
    }

    stopPendingMasterPreview();
    if (included)
        pendingExcludedTrackIds.erase(targetInstanceId);
    else
        pendingExcludedTrackIds.insert(targetInstanceId);
    pendingLock.unlock();
    updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
    return true;
}

bool AIAutoPanAudioProcessor::setPendingSectionSettings(
    uint64_t reviewRevision, uint64_t targetInstanceId, int section,
    const PendingSectionSettings& settings, float transitionMs)
{
    const auto valid = [](float value, float low, float high) {
        return std::isfinite(value) && value >= low && value <= high;
    };
    if (section < 0 || section >= 3 || !valid(settings.gainDb, -4.0f, 4.0f)
        || !valid(settings.depth, -0.5f, 0.5f) || !valid(settings.width, -0.5f, 0.5f)
        || !valid(settings.compThresholdDb, -6.0f, 6.0f) || !valid(settings.tailScale, 0.5f, 1.4f)
        || !(transitionMs == -1.0f || valid(transitionMs, 50.0f, 3000.0f))
        || std::any_of(settings.eqDb.begin(), settings.eqDb.end(), [&](float value) {
            return !valid(value, -6.0f, 6.0f);
        }))
        return false;

    std::unique_lock<std::mutex> pendingLock(pendingReviewMutex);
    if (!pendingWholeSongReviewAvailable || reviewRevision != pendingWholeSongReviewRevision)
        return false;
    const auto directive = std::find_if(pendingWholeSongDirectives.begin(), pendingWholeSongDirectives.end(),
        [targetInstanceId](const auto& value) { return value.targetInstanceId == targetInstanceId; });
    const auto track = std::find_if(pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
        [targetInstanceId](const auto& value) { return value.instanceId == targetInstanceId; });
    if (directive == pendingWholeSongDirectives.end() || track == pendingWholeSongSummary.end()
        || directive->staticMixLock != 0 || directive->hasSectionAutomation == 0)
        return false;
    auto candidate = *directive;
    const auto index = static_cast<size_t>(section);
    candidate.sectionGainTrimDb[index] = settings.gainDb;
    candidate.sectionDepthTrim[index] = settings.depth;
    candidate.sectionWidthTrim[index] = settings.width;
    candidate.sectionCompThreshTrimDb[index] = settings.compThresholdDb;
    candidate.sectionTailScale[index] = settings.tailScale;
    std::copy(settings.eqDb.begin(), settings.eqDb.end(), candidate.sectionEq6TrimDb[index]);
    candidate.sectionTransitionMs = transitionMs;
    if (!aiautopan::isSafeAutoMixDirective(candidate)
        || (std::isfinite(track->maxTruePeakDbTp) && track->maxTruePeakDbTp > -70.0f
            && candidate.assignedGainDb > aiautopan::autoMixPeakGainLimit(candidate, *track) + 0.0001f))
        return false;
    stopPendingMasterPreview();
    *directive = candidate;
    pendingSectionOverrides[targetInstanceId][index] = true;
    updateDurableTrackProposalEdit(*track, -2, -2, -1, section, &settings, transitionMs);
    if (++pendingWholeSongReviewRevision == 0)
        ++pendingWholeSongReviewRevision;
    pendingLock.unlock();
    updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
    return true;
}

int AIAutoPanAudioProcessor::getPendingWholeSongProposalProfile() const
{
    const std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
    return pendingWholeSongReviewAvailable ? pendingWholeSongProposalProfile : -1;
}

bool AIAutoPanAudioProcessor::preparePendingTrackProfile(
    aiautopan::SharedTrackDirective& option, const aiautopan::MixTrackSnapshot& track, int profile) const
{
    aiautopan::applyAutoMixProposalProfile(option, track, profile);
    const auto edited = pendingSectionOverrides.find(option.targetInstanceId);
    const auto existing = std::find_if(pendingWholeSongDirectives.begin(), pendingWholeSongDirectives.end(),
        [&option](const auto& value) { return value.targetInstanceId == option.targetInstanceId; });
    if (edited != pendingSectionOverrides.end())
    {
        if (existing == pendingWholeSongDirectives.end())
            return false;
        option.sectionTransitionMs = existing->sectionTransitionMs;
        for (size_t section = 0; section < 3; ++section)
            if (edited->second[section])
            {
                option.sectionGainTrimDb[section] = existing->sectionGainTrimDb[section];
                option.sectionDepthTrim[section] = existing->sectionDepthTrim[section];
                option.sectionWidthTrim[section] = existing->sectionWidthTrim[section];
                option.sectionCompThreshTrimDb[section] = existing->sectionCompThreshTrimDb[section];
                option.sectionTailScale[section] = existing->sectionTailScale[section];
                std::copy(std::begin(existing->sectionEq6TrimDb[section]),
                          std::end(existing->sectionEq6TrimDb[section]), option.sectionEq6TrimDb[section]);
            }
    }
    aiautopan::limitAutoMixGainForPeak(option, track);
    return aiautopan::isSafeAutoMixDirective(option)
        && (edited == pendingSectionOverrides.end() || !std::isfinite(track.maxTruePeakDbTp)
            || track.maxTruePeakDbTp <= -70.0f
            || option.assignedGainDb <= aiautopan::autoMixPeakGainLimit(option, track) + 0.0001f);
}

bool AIAutoPanAudioProcessor::setPendingWholeSongProposalProfile(uint64_t reviewRevision, int profile)
{
    std::unique_lock<std::mutex> pendingLock(pendingReviewMutex);
    if (!pendingWholeSongReviewAvailable || reviewRevision != pendingWholeSongReviewRevision
        || profile < 0 || profile > 2 || pendingWholeSongBaseDirectives.empty())
        return false;
    auto options = pendingWholeSongBaseDirectives;
    for (auto& option : options)
    {
        const auto track = std::find_if(
            pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
            [&option](const auto& candidate) { return candidate.instanceId == option.targetInstanceId; });
        if (track == pendingWholeSongSummary.end() || !preparePendingTrackProfile(option, *track, profile))
            return false;
    }
    if (!aiautopan::isSafeAutoMixProposal(options, pendingWholeSongSummary))
        return false;
    stopPendingMasterPreview();
    for (auto& option : options)
    {
        const auto strength = pendingTrackProposalStrengths.find(option.targetInstanceId);
        option.proposalStrengthPct = strength == pendingTrackProposalStrengths.end()
            ? 100.0f : static_cast<float>(strength->second);
    }
    pendingWholeSongDirectives = std::move(options);
    pendingWholeSongProposalProfile = profile;
    pendingTrackProposalProfiles.clear();
    {
        // "All tracks" replaces individual profiles, so their saved per-track overrides must not return on re-solve.
        const std::lock_guard<std::mutex> editsLock(durableTrackProposalEditsMutex);
        for (auto& edit : durableTrackProposalEdits)
        {
            const bool staged = std::any_of(pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
                [this, &edit](const auto& track) {
                    if (edit.targetInstanceId != 0 && edit.targetInstanceId == track.instanceId)
                        return true;
                    return !edit.trackName.empty() && edit.trackName == track.trackName
                        && std::count_if(pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
                               [&track](const auto& other) { return other.trackName == track.trackName; }) == 1;
                });
            if (staged)
                edit.profile = -1;
        }
    }
    if (++pendingWholeSongReviewRevision == 0)
        ++pendingWholeSongReviewRevision;
    pendingLock.unlock();
    updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
    return true;
}

bool AIAutoPanAudioProcessor::setPendingWholeSongTrackProposalProfile(
    uint64_t reviewRevision, uint64_t targetInstanceId, int profile)
{
    std::unique_lock<std::mutex> pendingLock(pendingReviewMutex);
    if (!pendingWholeSongReviewAvailable || reviewRevision != pendingWholeSongReviewRevision
        || profile < 0 || profile > 2)
        return false;
    const auto base = std::find_if(pendingWholeSongBaseDirectives.begin(), pendingWholeSongBaseDirectives.end(),
        [targetInstanceId](const auto& value) { return value.targetInstanceId == targetInstanceId; });
    const auto current = std::find_if(pendingWholeSongDirectives.begin(), pendingWholeSongDirectives.end(),
        [targetInstanceId](const auto& value) { return value.targetInstanceId == targetInstanceId; });
    const auto track = std::find_if(pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
        [targetInstanceId](const auto& value) { return value.instanceId == targetInstanceId; });
    if (base == pendingWholeSongBaseDirectives.end() || current == pendingWholeSongDirectives.end()
        || track == pendingWholeSongSummary.end())
        return false;
    auto option = *base;
    if (!preparePendingTrackProfile(option, *track, profile))
        return false;
    const auto strength = pendingTrackProposalStrengths.find(targetInstanceId);
    option.proposalStrengthPct = strength == pendingTrackProposalStrengths.end()
        ? 100.0f : static_cast<float>(strength->second);
    auto proposals = pendingWholeSongDirectives;
    proposals[static_cast<size_t>(std::distance(pendingWholeSongDirectives.begin(), current))] = option;
    if (!aiautopan::isSafeAutoMixProposal(proposals, pendingWholeSongSummary))
        return false;
    stopPendingMasterPreview();
    *current = option;
    if (profile == pendingWholeSongProposalProfile)
        pendingTrackProposalProfiles.erase(targetInstanceId);
    else
        pendingTrackProposalProfiles[targetInstanceId] = profile;
    updateDurableTrackProposalEdit(
        *track, profile == pendingWholeSongProposalProfile ? -1 : profile,
        -2, -1, -1, nullptr, -999.0f);
    if (++pendingWholeSongReviewRevision == 0)
        ++pendingWholeSongReviewRevision;
    pendingLock.unlock();
    updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
    return true;
}

bool AIAutoPanAudioProcessor::setPendingWholeSongTrackProposalStrength(
    uint64_t reviewRevision, uint64_t targetInstanceId, int strengthPct)
{
    std::unique_lock<std::mutex> pendingLock(pendingReviewMutex);
    if (!pendingWholeSongReviewAvailable || reviewRevision != pendingWholeSongReviewRevision
        || strengthPct < 0 || strengthPct > 100)
        return false;
    const auto current = std::find_if(pendingWholeSongDirectives.begin(), pendingWholeSongDirectives.end(),
        [targetInstanceId](const auto& value) { return value.targetInstanceId == targetInstanceId; });
    if (current == pendingWholeSongDirectives.end())
        return false;
    current->proposalStrengthPct = static_cast<float>(strengthPct);
    if (!aiautopan::isSafeAutoMixDirective(*current))
        return false;
    auto proposals = pendingWholeSongDirectives;
    if (!aiautopan::isSafeAutoMixProposal(proposals, pendingWholeSongSummary))
        return false;
    stopPendingMasterPreview();
    if (strengthPct == 100)
        pendingTrackProposalStrengths.erase(targetInstanceId);
    else
        pendingTrackProposalStrengths[targetInstanceId] = strengthPct;
    const auto track = std::find_if(pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
        [targetInstanceId](const auto& value) { return value.instanceId == targetInstanceId; });
    if (track != pendingWholeSongSummary.end())
        updateDurableTrackProposalEdit(*track, -2, strengthPct == 100 ? -1 : strengthPct,
                                       -1, -1, nullptr, -999.0f);
    if (++pendingWholeSongReviewRevision == 0)
        ++pendingWholeSongReviewRevision;
    pendingLock.unlock();
    updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
    return true;
}

void AIAutoPanAudioProcessor::recordWholeSongProposalFeedback(
    int mixIntent, uint64_t accepted, uint64_t rejected, uint32_t reviewedRoleGroupMask)
{
    if (accepted == 0 && rejected == 0)
        return;

    constexpr uint64_t maxStoredDecisions = 1000000;
    const auto index = static_cast<size_t>(std::clamp(mixIntent, 0, 5));
    const std::lock_guard<std::mutex> feedbackLock(proposalFeedbackMutex);
    proposalFeedbackAccepted[index] = std::min(
        maxStoredDecisions, proposalFeedbackAccepted[index] + accepted);
    proposalFeedbackRejected[index] = std::min(
        maxStoredDecisions, proposalFeedbackRejected[index] + rejected);
    proposalFeedbackReviews[index] = std::min(
        maxStoredDecisions, proposalFeedbackReviews[index] + 1);
    proposalFeedbackRoleMask[index] |= reviewedRoleGroupMask;
}

void AIAutoPanAudioProcessor::recordFeatureProposalFeedback(
    int mixIntent,
    const std::array<uint64_t, kProposalFeedbackCellCount>& accepted,
    const std::array<uint64_t, kProposalFeedbackCellCount>& rejected)
{
    constexpr uint64_t maxStoredDecisions = 1000000;
    const auto intent = static_cast<size_t>(std::clamp(mixIntent, 0, 5));
    const std::lock_guard<std::mutex> feedbackLock(proposalFeedbackMutex);
    constexpr size_t roleCount = static_cast<size_t>(aiautopan::ProposalRoleGroup::Count);
    constexpr size_t categoryCount = static_cast<size_t>(aiautopan::ProposalChangeCategory::Count);
    for (size_t role = 0; role < roleCount; ++role)
    {
        for (size_t category = 0; category < categoryCount; ++category)
        {
            const size_t index = (intent * roleCount + role) * categoryCount + category;
            if (accepted[index] == 0 && rejected[index] == 0)
                continue;

            auto& cell = proposalFeatureFeedback[index];
            cell.accepted = std::min(maxStoredDecisions, cell.accepted + accepted[index]);
            cell.rejected = std::min(maxStoredDecisions, cell.rejected + rejected[index]);
            cell.completedReviews = std::min(maxStoredDecisions, cell.completedReviews + 1);
        }
    }
}

bool AIAutoPanAudioProcessor::recordCurrentAutoMixPreference()
{
    constexpr uint64_t maxStoredRatings = 1000000;
    const auto snapshot = getUIStateSnapshot();
    if (!snapshot.autoMixAbAvailable)
        return false;

    const int mixIntent = static_cast<int>(apvts.getRawParameterValue("mixIntent")->load());
    const auto index = static_cast<size_t>(std::clamp(mixIntent, 0, 5));
    const std::lock_guard<std::mutex> feedbackLock(proposalFeedbackMutex);
    auto& count = snapshot.autoMixAbShowingPre ? autoMixPreferencePre[index] : autoMixPreferencePost[index];
    count = std::min(maxStoredRatings, count + 1);
    return true;
}

bool AIAutoPanAudioProcessor::beginBlindAutoMasterAB()
{
    if (isBlindAutoMasterAB())
        return false;

    const int genre = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("genre")->load()), 0,
        static_cast<int>(aiautopan::GenreProfile::Count) - 1);
    const int mixIntent = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("mixIntent")->load()), 0, 5);
    const int character = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("autoMasterCharacter")->load()), 0, 2);
    const int lufsTarget = static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load());
    const float amount = apvts.getRawParameterValue("autoMasterAmount")->load();
    if (!activeAutoMasterContextValid
        || activeAutoMasterGenre != genre || activeAutoMasterIntent != mixIntent
        || activeAutoMasterLufsTarget != lufsTarget
        || !activeAutoMasterProfile.valid
        || activeAutoMasterProfile.character != character
        || !aiautopan::isSafeAutoMasterProfile(activeAutoMasterProfile)
        || amount <= 0.5f)
        return false;

    blindAutoMasterGenre = genre;
    blindAutoMasterIntent = mixIntent;
    blindAutoMasterCharacter = character;
    blindAutoMasterLufsTarget = lufsTarget;
    blindAutoMasterCandidateIsA = juce::Random::getSystemRandom().nextBool();
    const bool candidateShowing = juce::Random::getSystemRandom().nextBool();
    atomicBlindAutoMasterCandidateShowing.store(candidateShowing, std::memory_order_relaxed);
    atomicBlindAutoMasterAB.store(true, std::memory_order_relaxed);
    return true;
}

void AIAutoPanAudioProcessor::endBlindAutoMasterAB()
{
    atomicBlindAutoMasterAB.store(false, std::memory_order_relaxed);
}

bool AIAutoPanAudioProcessor::toggleBlindAutoMasterAB()
{
    if (!isBlindAutoMasterAB())
        return false;

    const int genre = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("genre")->load()), 0,
        static_cast<int>(aiautopan::GenreProfile::Count) - 1);
    const int mixIntent = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("mixIntent")->load()), 0, 5);
    const int character = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("autoMasterCharacter")->load()), 0, 2);
    const int lufsTarget = static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load());
    if (genre != blindAutoMasterGenre || mixIntent != blindAutoMasterIntent
        || character != blindAutoMasterCharacter || lufsTarget != blindAutoMasterLufsTarget
        || !activeAutoMasterContextValid
        || activeAutoMasterGenre != blindAutoMasterGenre
        || activeAutoMasterIntent != blindAutoMasterIntent
        || activeAutoMasterLufsTarget != blindAutoMasterLufsTarget
        || activeAutoMasterProfile.character != blindAutoMasterCharacter
        || !activeAutoMasterProfile.valid)
    {
        endBlindAutoMasterAB();
        return false;
    }

    const bool candidateShowing = !atomicBlindAutoMasterCandidateShowing.load(std::memory_order_relaxed);
    atomicBlindAutoMasterCandidateShowing.store(candidateShowing, std::memory_order_relaxed);
    return true;
}

bool AIAutoPanAudioProcessor::recordBlindAutoMasterPreference()
{
    constexpr uint64_t maxStoredRatings = 1000000;
    if (!isBlindAutoMasterAB())
        return false;

    const int genre = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("genre")->load()), 0,
        static_cast<int>(aiautopan::GenreProfile::Count) - 1);
    const int mixIntent = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("mixIntent")->load()), 0, 5);
    const int character = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("autoMasterCharacter")->load()), 0, 2);
    const int lufsTarget = static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load());
    if (genre != blindAutoMasterGenre || mixIntent != blindAutoMasterIntent
        || character != blindAutoMasterCharacter || lufsTarget != blindAutoMasterLufsTarget
        || !activeAutoMasterContextValid
        || activeAutoMasterGenre != blindAutoMasterGenre
        || activeAutoMasterIntent != blindAutoMasterIntent
        || activeAutoMasterLufsTarget != blindAutoMasterLufsTarget
        || activeAutoMasterProfile.character != blindAutoMasterCharacter)
    {
        endBlindAutoMasterAB();
        return false;
    }

    const auto index = getAutoMasterPreferenceIndex(genre, mixIntent, character);
    const std::lock_guard<std::mutex> feedbackLock(proposalFeedbackMutex);
    auto& count = atomicBlindAutoMasterCandidateShowing.load(std::memory_order_relaxed)
        ? autoMasterCharacterWins[index] : autoMasterCharacterLosses[index];
    count = std::min(maxStoredRatings, count + 1);
    return true;
}

AIAutoPanAudioProcessor::AutoMasterPreferenceCounts
AIAutoPanAudioProcessor::getAutoMasterPreferenceCounts(int genre, int mixIntent, int character) const
{
    const auto index = getAutoMasterPreferenceIndex(genre, mixIntent, character);
    const std::lock_guard<std::mutex> feedbackLock(proposalFeedbackMutex);
    return { autoMasterCharacterWins[index], autoMasterCharacterLosses[index] };
}

void AIAutoPanAudioProcessor::applyPendingWholeSongMix()
{
    fullProposalAuditionActive.store(false, std::memory_order_release);
    stopPendingMasterPreview();
    std::vector<aiautopan::SharedTrackDirective> directives;
    std::vector<aiautopan::MixTrackSnapshot> summary;
    aiautopan::AutoMasterProfile masterProfile;
    bool hasMasterProfile = false;
    int feedbackIntent = 0;
    uint64_t acceptedFeedback = 0;
    uint64_t rejectedFeedback = 0;
    uint32_t reviewedRoleGroupMask = 0;
    int masterProfileGenre = 0;
    int masterProfileIntent = 0;
    int masterProfileLufsTarget = 0;
    std::array<uint64_t, kProposalFeedbackCellCount> acceptedFeatureFeedback {};
    std::array<uint64_t, kProposalFeedbackCellCount> rejectedFeatureFeedback {};
    {
        std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
        if (!pendingWholeSongReviewAvailable)
            return;

        const bool hasIncludedTracks = std::any_of(
            pendingWholeSongDirectives.begin(), pendingWholeSongDirectives.end(),
            [this](const auto& directive) {
                return !pendingExcludedTrackIds.contains(directive.targetInstanceId);
            });
        const bool hasApplicableMasterProfile = hasPendingAutoMasterProfile
            && pendingAutoMasterProfile.valid
            && aiautopan::isSafeAutoMasterProfile(pendingAutoMasterProfile);
        if (!hasIncludedTracks && !hasApplicableMasterProfile)
            return;

        feedbackIntent = pendingWholeSongMixIntent;
        for (const auto& directive : pendingWholeSongDirectives)
        {
            const auto track = std::find_if(
                pendingWholeSongSummary.begin(), pendingWholeSongSummary.end(),
                [&directive](const aiautopan::MixTrackSnapshot& candidate) {
                    return candidate.instanceId == directive.targetInstanceId;
                });
            if (track == pendingWholeSongSummary.end() || track->roleConfidence < 0.50f
                || (track->channelFeaturesMask & aiautopan::kTrackBlocksMasterDirectives) != 0)
                continue;
            reviewedRoleGroupMask |= 1u << static_cast<unsigned>(aiautopan::getProposalRoleGroup(track->role));

            if (pendingExcludedTrackIds.contains(directive.targetInstanceId))
            {
                ++rejectedFeedback;
                const auto mask = getProposalChangeMask(directive);
                if (mask != 0 && (mask & static_cast<uint8_t>(mask - 1)) == 0)
                {
                    const auto category = static_cast<aiautopan::ProposalChangeCategory>(
                        std::countr_zero(static_cast<unsigned>(mask)));
                    const auto roleGroup = aiautopan::getProposalRoleGroup(track->role);
                    ++rejectedFeatureFeedback[getProposalFeedbackCellIndex(feedbackIntent, roleGroup, category)];
                }
            }
            else
            {
                ++acceptedFeedback;
                const auto mask = getProposalChangeMask(directive);
                if (mask != 0 && (mask & static_cast<uint8_t>(mask - 1)) == 0)
                {
                    const auto category = static_cast<aiautopan::ProposalChangeCategory>(
                        std::countr_zero(static_cast<unsigned>(mask)));
                    const auto roleGroup = aiautopan::getProposalRoleGroup(track->role);
                    ++acceptedFeatureFeedback[getProposalFeedbackCellIndex(feedbackIntent, roleGroup, category)];
                }
            }
        }

        directives = pendingWholeSongDirectives;
        std::erase_if(directives, [this](const auto& directive) {
            return pendingExcludedTrackIds.contains(directive.targetInstanceId);
        });
        summary = pendingWholeSongSummary;
        if (!directives.empty() && !applyWholeSongDirectives(directives, summary, false))
            return;
        pendingWholeSongDirectives.clear();
        pendingWholeSongBaseDirectives.clear();
        pendingWholeSongSummary.clear();
        masterProfile = pendingAutoMasterProfile;
        hasMasterProfile = hasApplicableMasterProfile;
        masterProfileGenre = pendingAutoMasterGenre;
        masterProfileIntent = pendingAutoMasterIntent;
        masterProfileLufsTarget = pendingAutoMasterLufsTarget;
        pendingWholeSongReviewAvailable = false;
        pendingExcludedTrackIds.clear();
        pendingSectionOverrides.clear();
        pendingTrackProposalProfiles.clear();
        pendingTrackProposalStrengths.clear();
        if (++pendingWholeSongReviewRevision == 0)
            ++pendingWholeSongReviewRevision;
        pendingAutoMasterProfile = aiautopan::AutoMasterProfile{};
        hasPendingAutoMasterProfile = false;
        pendingAutoMasterGenre = pendingAutoMasterIntent = pendingAutoMasterLufsTarget = 0;
        pendingWholeSongMixIntent = 0;
    }

    if (!directives.empty())
        autoSaveLastMixToDisk(directives);

    recordWholeSongProposalFeedback(feedbackIntent, acceptedFeedback, rejectedFeedback, reviewedRoleGroupMask);
    recordFeatureProposalFeedback(feedbackIntent, acceptedFeatureFeedback, rejectedFeatureFeedback);
    if (!directives.empty())
    {
        float voxSum = 0.0f, bassSum = 0.0f;
        int voxN = 0, bassN = 0;
        for (const auto& d : directives)
        {
            const auto grp = aiautopan::getRoleProfile(static_cast<aiautopan::InstrumentRole>(d.assignedRole)).stemGroup;
            if (grp == aiautopan::StemGroup::Vocals) { voxSum += d.assignedGainDb; ++voxN; }
            else if (grp == aiautopan::StemGroup::Bass) { bassSum += d.assignedGainDb; ++bassN; }
        }
        const auto curGenre = static_cast<aiautopan::GenreProfile>(std::clamp(
            static_cast<int>(apvts.getRawParameterValue("genre")->load()),
            0, static_cast<int>(aiautopan::GenreProfile::Count) - 1));
        const std::lock_guard<std::mutex> tasteLock(personalMixTasteMutex);
        personalMixTaste.recordPreference(
            curGenre,
            voxN > 0 ? std::clamp(voxSum / static_cast<float>(voxN) * 0.15f, -0.5f, 0.5f) : 0.0f,
            bassN > 0 ? std::clamp(bassSum / static_cast<float>(bassN) * 0.15f, -0.5f, 0.5f) : 0.0f,
            0.0f, 1.0f);
        for (const auto& d : directives)
        {
            const auto roleEnum = static_cast<aiautopan::InstrumentRole>(
                std::clamp(static_cast<int>(d.assignedRole), 0, static_cast<int>(aiautopan::InstrumentRole::Count) - 1));
            personalMixTaste.recordRoleOverride(
                curGenre, roleEnum,
                std::clamp(d.assignedGainDb * 0.15f, -0.5f, 0.5f),
                std::clamp(d.widthAmount / 50.0f, 0.85f, 1.15f),
                std::clamp(d.assignedEq6Db[5] * 0.15f, -0.5f, 0.5f));
        }
        personalMixTaste.saveToFile();
    }

    if (hasMasterProfile && masterProfile.valid)
    {
        liveAbLoudness.clear();
        activeAutoMasterProfile = masterProfile;
        activeAutoMasterGenre = masterProfileGenre;
        activeAutoMasterIntent = masterProfileIntent;
        activeAutoMasterLufsTarget = masterProfileLufsTarget;
        activeAutoMasterContextValid = true;
        if (!aiautopan::isSafeAutoMasterProfile(activeAutoMasterProfile))
        {
            wholeSongProposalSafetyError.store(true, std::memory_order_relaxed);
            activeAutoMasterProfile.valid = false;
        }
        pushAutoMasterProfileToAtomics(activeAutoMasterProfile);
        if (activeAutoMasterProfile.valid
            && apvts.getRawParameterValue("autoMasterEnabled")->load() > 0.5f)
        {
            if (auto* limP = apvts.getParameter("limiterChar"))
                limP->setValueNotifyingHost(
                    limP->convertTo0to1(static_cast<float>(activeAutoMasterProfile.limiterCharIdx)));
        }
    }
}

void AIAutoPanAudioProcessor::discardPendingWholeSongMix() noexcept
{
    if (fullProposalAuditionActive.exchange(false, std::memory_order_acq_rel))
        sendProposalHistory(false);
    stopPendingMasterPreview();
    const std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
    pendingWholeSongReviewAvailable = false;
    pendingExcludedTrackIds.clear();
    pendingSectionOverrides.clear();
    if (++pendingWholeSongReviewRevision == 0)
        ++pendingWholeSongReviewRevision;
    pendingWholeSongDirectives.clear();
    pendingWholeSongBaseDirectives.clear();
    pendingWholeSongSummary.clear();
    pendingWholeSongSectionStats.clear();
    pendingUnobservedTrackNames.clear();
    pendingAutoMasterProfile = aiautopan::AutoMasterProfile{};
    hasPendingAutoMasterProfile = false;
    pendingAutoMasterGenre = pendingAutoMasterIntent = pendingAutoMasterLufsTarget = 0;
    pendingWholeSongMixIntent = 0;
}

bool AIAutoPanAudioProcessor::reSolveCachedWholeSongAutoMix()
{
    wholeSongProposalSafetyError.store(false, std::memory_order_relaxed);
    aiautopan::SolverSettings solveCfg = buildMasterAutoMixSolverSettings(&cachedMasterState);
    bool solvedAny = false;
    constexpr bool deferForReview = true;

    if (!cachedSongSummary.empty())
    {
        auto songSummary = cachedSongSummary;
        aiautopan::refreshWholeSongPriorities(songSummary, cachedAllTracks);
        for (auto& cs : songSummary)
        {
            for (const auto& live : cachedAllTracks)
            {
                if (live.instanceId == cs.instanceId)
                {
                    if ((live.channelFeaturesMask & aiautopan::kTrackManualRole) != 0)
                    {
                        cs.role = live.role;
                        cs.roleConfidence = live.roleConfidence;
                    }
                    cs.channelFeaturesMask = live.channelFeaturesMask;
                    cs.directiveLimitPreset = live.directiveLimitPreset;
                    cs.directiveExclusions = live.directiveExclusions;
                    cs.liveTargetPins = live.liveTargetPins;
                    break;
                }
            }
        }

        if (cachedSongCoOccMatrix.size() == songSummary.size() * songSummary.size())
            solveCfg.coOccurrenceMatrix = cachedSongCoOccMatrix;
        if (cachedSongConcurrentBandOverlap.size() == songSummary.size() * songSummary.size())
            solveCfg.concurrentBandOverlap = cachedSongConcurrentBandOverlap;
        if (cachedSongSectionStats.size() == songSummary.size())
            solveCfg.sectionStats = cachedSongSectionStats;

        solvedAny = publishWholeSongDirectives(std::move(songSummary), solveCfg, deferForReview);
    }

    // v76.0/v77.0: Instant zero-playback Re-Solve of Auto Mix & Master EQ/MB/Limiter when Genre, LUFS Target, or Ref changes!
    if (cachedMasterSummary.isActive && cachedMasterFrames > 0)
    {
        for (const auto& cs : cachedSongSummary)
        {
            if (cs.isActive && (cs.role == aiautopan::InstrumentRole::Kick || cs.role == aiautopan::InstrumentRole::Sub808)
                && cs.fundamentalHz >= 40.0f && cs.fundamentalHz <= 75.0f)
            {
                cachedMasterSummary.fundamentalHz = cs.fundamentalHz;
                break;
            }
        }
        auto resolvedProfile = solver.computeAutoMasterProfile(
            cachedMasterSummary, solveCfg, cachedMasterFrames, cachedMasterDurationSeconds);
        if (!cachedSongSummary.empty() && resolvedProfile.limiterDriveDb > 0.0f)
            resolvedProfile.limiterDriveDb *= 0.75f;
        if (!aiautopan::isSafeAutoMasterProfile(resolvedProfile))
        {
            wholeSongProposalSafetyError.store(true, std::memory_order_relaxed);
            resolvedProfile.valid = false;
        }
        if (deferForReview)
        {
            std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
            stopPendingMasterPreview();
            pendingAutoMasterProfile = resolvedProfile;
            hasPendingAutoMasterProfile = resolvedProfile.valid;
            pendingAutoMasterGenre = static_cast<int>(solveCfg.genre);
            pendingAutoMasterIntent = std::clamp(solveCfg.mixIntent, 0, 5);
            pendingAutoMasterLufsTarget = static_cast<int>(solveCfg.loudnessTarget);
            pendingWholeSongReviewAvailable = pendingWholeSongReviewAvailable || resolvedProfile.valid;
            pendingUnobservedTrackNames = cachedUnobservedTrackNames;
        }
        else
        {
            activeAutoMasterProfile = resolvedProfile;
            activeAutoMasterGenre = static_cast<int>(solveCfg.genre);
            activeAutoMasterIntent = std::clamp(solveCfg.mixIntent, 0, 5);
            activeAutoMasterLufsTarget = static_cast<int>(solveCfg.loudnessTarget);
            activeAutoMasterContextValid = resolvedProfile.valid;
            pushAutoMasterProfileToAtomics(activeAutoMasterProfile);
            atomicOutMaxTruePeakLin.store(0.0f, std::memory_order_relaxed);
            maxShortTermLufsVal = -70.0f;
            panProcessor.resetMasterMeters();
            if (activeAutoMasterProfile.valid && apvts.getRawParameterValue("autoMasterEnabled")->load() > 0.5f)
            {
                if (auto* limP = apvts.getParameter("limiterChar"))
                    limP->setValueNotifyingHost(limP->convertTo0to1(static_cast<float>(activeAutoMasterProfile.limiterCharIdx)));
            }
        }
        solvedAny = true;
    }

    return solvedAny;
}

void AIAutoPanAudioProcessor::finalizeMasterListenAndMix(const aiautopan::SolverSettings& settings)
{
    wholeSongProposalSafetyError.store(false, std::memory_order_relaxed);
    masterListeningActive = false;
    if (extendingPlayedAnalysis && analysisFrameCount() == extensionBaselineFrames)
    {
        extendingPlayedAnalysis = false;
        return;
    }
    extendingPlayedAnalysis = false;
    rawAnalysisAvailable = analysisFrameCount() > 0;
    if (masterSongAccum.activeFrames == 0)
    {
        cachedMasterSummary = aiautopan::MixTrackSnapshot{};
        cachedMasterFrames = 0;
        cachedMasterDurationSeconds = 0.0;
    }
    discardPendingWholeSongMix();

    struct SortedSummaryEntry
    {
        aiautopan::MixTrackSnapshot snap;
        size_t accIdx = 0;
        aiautopan::SolverSettings::SectionSongStats secStats {};
    };
    std::vector<SortedSummaryEntry> entries;
    entries.reserve(songTrackAccums.size());
    cachedUnobservedTrackNames.clear();
    for (const auto& observed : observedAnalysisTracks)
    {
        const auto active = std::find_if(songTrackAccums.begin(), songTrackAccums.end(),
            [&observed](const auto& item) { return item.accum.instanceId == observed.first && item.activeFrames > 0; });
        if (active == songTrackAccums.end())
            cachedUnobservedTrackNames.push_back(observed.second.empty()
                ? "Unnamed track (" + std::to_string(observed.first) + ")" : observed.second);
    }

    for (size_t ai = 0; ai < songTrackAccums.size(); ++ai)
    {
        const auto& acc = songTrackAccums[ai];
        if (acc.activeFrames <= 0)
            continue;
        const float inv = 1.0f / static_cast<float>(acc.activeFrames);
        aiautopan::MixTrackSnapshot snap = acc.accum;
        snap.analysisPeakFromFallback = !acc.capturedAnalysisPeak;
        if (!acc.capturedAnalysisPeak)
            snap.maxTruePeakDbTp = std::max(snap.maxTruePeakDbTp, acc.fallbackHeldPeakDbTp);
        for (int b = 0; b < aiautopan::kNumFreqBands; ++b)
            snap.bandEnergies[static_cast<size_t>(b)] *= inv;
        for (int b = 0; b < aiautopan::kNumBands24; ++b)
            snap.bands24[static_cast<size_t>(b)] *= inv;

        // The accumulator contains active windows only; use their mean for track balance.
        const float avgActiveRms = acc.accum.rmsLinear * inv;
        snap.rmsLinear = avgActiveRms;
        snap.rmsDb = 20.0f * std::log10(std::max(snap.rmsLinear, 1e-6f));

        snap.centroidNorm *= inv;
        snap.flatness *= inv;
        snap.transientRatio *= inv;
        // Blend average & worst-case stereo correlation so Phase Guard catches Drop-2 phase issues!
        snap.stereoCorrelation = std::min(acc.accum.stereoCorrelation * inv, acc.worstCorrelation + 0.10f);
        for (auto& correlation : snap.band3Corr)
            correlation = std::clamp(correlation * inv, -1.0f, 1.0f);
        snap.shortTermLufs = std::clamp(acc.accum.shortTermLufs * inv, -70.0f, 0.0f);
        snap.resonanceSeverity = acc.maxResonanceSeverity;
        snap.resonanceFreqHz = acc.maxResonanceFreqHz;
        snap.dynamicRangePlr *= inv;
        snap.spectralTiltDb *= inv;
        snap.isActive = true;

        int bestRole = static_cast<int>(aiautopan::InstrumentRole::PluckArp);
        int bestVotes = -1;
        for (size_t r = 0; r < acc.roleVotes.size(); ++r)
        {
            if (acc.roleVotes[r] > bestVotes)
            {
                bestVotes = acc.roleVotes[r];
                bestRole = static_cast<int>(r);
            }
        }
        snap.role = static_cast<aiautopan::InstrumentRole>(bestRole);
        snap.roleConfidence = aiautopan::getWholeSongRoleConfidence(
            acc.roleConfidenceSums[static_cast<size_t>(bestRole)], acc.activeFrames);

        // v51.0/v52.0 Extract per-section (Drop / Breakdown / Buildup) telemetry & 24-band profiles accumulated while listening
        aiautopan::SolverSettings::SectionSongStats secStats;
        secStats.integratedLufs = snap.integratedLufs;
        secStats.activeFrames = acc.activeFrames;
        const float baseAvgRms = std::max(avgActiveRms, 1.0e-5f);
        for (size_t sec = 0; sec < 3; ++sec)
        {
            secStats.sectionFrames[sec] = acc.sectionFrames[sec];
            if (acc.sectionFrames[sec] > 0)
            {
                const float secInv = 1.0f / static_cast<float>(acc.sectionFrames[sec]);
                const float secMeanRms = acc.sectionRmsSum[sec] * secInv;
                secStats.rmsRatio[sec] = std::clamp(secMeanRms / baseAvgRms, 0.25f, 3.0f);
                secStats.activeFrac[sec] = std::clamp(static_cast<float>(acc.sectionFrames[sec]) * inv, 0.0f, 1.0f);
                for (int b = 0; b < aiautopan::kNumBands24; ++b)
                    secStats.sectionBands24[sec][b] = acc.sectionBands24Sum[sec][static_cast<size_t>(b)] * secInv;
            }
        }
        entries.push_back({ std::move(snap), ai, secStats });
    }

    if (!entries.empty())
    {
        std::sort(entries.begin(), entries.end(),
                  [](const SortedSummaryEntry& a, const SortedSummaryEntry& b) {
                      return a.snap.instanceId < b.snap.instanceId;
                  });

        const size_t M = entries.size();
        std::vector<aiautopan::MixTrackSnapshot> songSummary;
        std::vector<aiautopan::SolverSettings::SectionSongStats> secSummary;
        songSummary.reserve(M);
        secSummary.reserve(M);
        for (const auto& e : entries)
        {
            songSummary.push_back(e.snap);
            secSummary.push_back(e.secStats);
        }
        aiautopan::refreshWholeSongPriorities(songSummary, cachedAllTracks);
        for (auto& track : songSummary)
            for (const auto& live : cachedAllTracks)
                if (live.instanceId == track.instanceId)
                {
                    track.channelFeaturesMask = live.channelFeaturesMask;
                    track.directiveLimitPreset = live.directiveLimitPreset;
                    track.directiveExclusions = live.directiveExclusions;
                    track.liveTargetPins = live.liveTargetPins;
                    break;
                }

        aiautopan::SolverSettings solveCfg = settings;
        std::vector<float> coOcc(M * M, 1.0f);
        const bool hasConcurrentOverlap =
            songConcurrentBandOverlap.size() == static_cast<size_t>(aiautopan::kMaxMixTracks * aiautopan::kMaxMixTracks)
            && songCoOccFrames.size() >= static_cast<size_t>(aiautopan::kMaxMixTracks * aiautopan::kMaxMixTracks);
        std::vector<std::array<float, aiautopan::kNumBands24>> concurrentOverlap;
        if (hasConcurrentOverlap)
            concurrentOverlap.resize(M * M);
        if (songCoOccFrames.size() >= static_cast<size_t>(aiautopan::kMaxMixTracks * aiautopan::kMaxMixTracks))
        {
            constexpr size_t kStride = static_cast<size_t>(aiautopan::kMaxMixTracks);
            for (size_t i = 0; i < M; ++i)
            {
                const size_t ai = entries[i].accIdx;
                const int fA = std::max(1, songTrackAccums[ai].activeFrames);
                for (size_t j = i + 1; j < M; ++j)
                {
                    const size_t aj = entries[j].accIdx;
                    const int fB = std::max(1, songTrackAccums[aj].activeFrames);
                    const int both = songCoOccFrames[ai * kStride + aj];
                    const float coVal = std::clamp(static_cast<float>(both) / static_cast<float>(std::min(fA, fB)), 0.0f, 1.0f);
                    coOcc[i * M + j] = coVal;
                    coOcc[j * M + i] = coVal;
                    if (both > 0 && hasConcurrentOverlap)
                    {
                        const auto& sum = songConcurrentBandOverlap[ai * kStride + aj];
                        for (size_t band = 0; band < sum.size(); ++band)
                        {
                            const float mean = sum[band] / static_cast<float>(both);
                            concurrentOverlap[i * M + j][band] = mean;
                            concurrentOverlap[j * M + i][band] = mean;
                        }
                    }
                }
            }
        }
        solveCfg.coOccurrenceMatrix = coOcc;
        solveCfg.concurrentBandOverlap = concurrentOverlap;
        solveCfg.sectionStats = secSummary;

        // Cache captured whole-song telemetry on Master Bus for instant zero-playback Re-Solve!
        cachedSongSummary = songSummary;
        cachedAnalysisBaseline = cachedAllTracks;
        cachedAnalysisBaselineAvailable = !mixBus.hasLockIssue();
        cachedSongCoOccMatrix = std::move(coOcc);
        cachedSongConcurrentBandOverlap = std::move(concurrentOverlap);
        cachedSongSectionStats = std::move(secSummary);

        publishWholeSongDirectives(std::move(songSummary), solveCfg, true);
    }
    else
    {
        cachedSongSummary.clear();
        cachedAnalysisBaseline.clear();
        cachedAnalysisBaselineAvailable = false;
        cachedSongCoOccMatrix.clear();
        cachedSongConcurrentBandOverlap.clear();
        cachedSongSectionStats.clear();
    }

    // v71.0: AI Automatic Master (compute EQ + 3-Band MB Compression + Limiter from listened whole master!)
    if (masterSongAccum.activeFrames > 0)
    {
        const float inv = 1.0f / static_cast<float>(masterSongAccum.activeFrames);
        aiautopan::MixTrackSnapshot mSnap = masterSongAccum.accum;
        if (!masterSongAccum.capturedAnalysisPeak)
            mSnap.maxTruePeakDbTp = std::max(mSnap.maxTruePeakDbTp, masterSongAccum.fallbackHeldPeakDbTp);
        for (int b = 0; b < aiautopan::kNumFreqBands; ++b)
            mSnap.bandEnergies[static_cast<size_t>(b)] *= inv;
        for (int b = 0; b < aiautopan::kNumBands24; ++b)
            mSnap.bands24[static_cast<size_t>(b)] *= inv;

        const float avgActiveRms = masterSongAccum.accum.rmsLinear * inv;
        const float dropAvgRms = (masterSongAccum.dropFrames > 10)
            ? (masterSongAccum.dropRmsSum / static_cast<float>(masterSongAccum.dropFrames))
            : avgActiveRms;
        mSnap.rmsLinear = std::max(dropAvgRms, 0.70f * masterSongAccum.peakRmsLinear + 0.30f * avgActiveRms);
        mSnap.rmsDb = 20.0f * std::log10(std::max(mSnap.rmsLinear, 1e-6f));
        mSnap.centroidNorm *= inv;
        mSnap.flatness *= inv;
        mSnap.transientRatio *= inv;
        mSnap.stereoCorrelation = std::min(masterSongAccum.accum.stereoCorrelation * inv, masterSongAccum.worstCorrelation + 0.10f);
        for (auto& correlation : mSnap.band3Corr)
            correlation = std::clamp(correlation * inv, -1.0f, 1.0f);
        mSnap.shortTermLufs = std::clamp(masterSongAccum.accum.shortTermLufs * inv, -70.0f, 0.0f);
        mSnap.dynamicRangePlr *= inv;
        mSnap.spectralTiltDb *= inv;
        mSnap.role = aiautopan::InstrumentRole::MasterBus;
        mSnap.isActive = true;
        for (const auto& cs : cachedSongSummary)
        {
            if (cs.isActive && (cs.role == aiautopan::InstrumentRole::Kick || cs.role == aiautopan::InstrumentRole::Sub808)
                && cs.fundamentalHz >= 40.0f && cs.fundamentalHz <= 75.0f)
            {
                mSnap.fundamentalHz = cs.fundamentalHz;
                break;
            }
        }

        cachedMasterSummary = mSnap;
        cachedMasterFrames = masterSongAccum.activeFrames;
        cachedMasterDurationSeconds = static_cast<double>(masterSongAccum.activeFrames)
                                    / static_cast<double>(kAnalysisTimerRateHz);
        auto masterProfile = solver.computeAutoMasterProfile(
            mSnap, settings, masterSongAccum.activeFrames, cachedMasterDurationSeconds);
        if (!cachedSongSummary.empty() && masterProfile.limiterDriveDb > 0.0f)
            masterProfile.limiterDriveDb *= 0.75f;
        const float lrDrift = (masterLrDriftFrames > 0)
            ? (masterLrDriftSumDb / static_cast<float>(masterLrDriftFrames))
            : (latestUIState.mixLRBalance * 2.0f);
        if (std::abs(lrDrift) > 0.35f)
            masterProfile.lrBalanceDb = -std::clamp(lrDrift * 0.65f, -1.0f, 1.0f);
        if (!aiautopan::isSafeAutoMasterProfile(masterProfile))
        {
            wholeSongProposalSafetyError.store(true, std::memory_order_relaxed);
            masterProfile.valid = false;
        }
        {
            std::lock_guard<std::mutex> pendingLock(pendingReviewMutex);
            stopPendingMasterPreview();
            pendingAutoMasterProfile = masterProfile;
            hasPendingAutoMasterProfile = masterProfile.valid;
            pendingAutoMasterGenre = static_cast<int>(settings.genre);
            pendingAutoMasterIntent = std::clamp(settings.mixIntent, 0, 5);
            pendingAutoMasterLufsTarget = static_cast<int>(settings.loudnessTarget);
            pendingWholeSongReviewAvailable = pendingWholeSongReviewAvailable || hasPendingAutoMasterProfile;
            pendingUnobservedTrackNames = cachedUnobservedTrackNames;
        }
    }
}

void AIAutoPanAudioProcessor::toggleAutoMixAB()
{
    autoMixAbShowingPre = !autoMixAbShowingPre;
    atomicAutoMixAbShowingPre.store(autoMixAbShowingPre, std::memory_order_relaxed);
    if (hasAutoMixAbSnapshots)
    {
        const auto& targetTree = autoMixAbShowingPre ? autoMixPreTree : autoMixPostTree;
        if (targetTree.isValid())
        {
            gsResync.store(true);
            apvts.replaceState(targetTree.createCopy());
            restoreSolvedMixStateFromTree(targetTree);
            gsResync.store(true);
            triggerMixReoptimize();
        }
    }
    mixBus.publishAutoMixAB(autoMixAbShowingPre);
}

void AIAutoPanAudioProcessor::autoEqAllTracksForPlacement()
{
    std::vector<aiautopan::MixTrackSnapshot> tracks;
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        tracks = latestUIState.allTracks;
    }
    if (tracks.empty())
        return;

    aiautopan::SolverSettings s = buildMasterAutoMixSolverSettings(&cachedMasterState);
    s.aiEqAmount = std::max(0.75f, s.aiEqAmount);
    s.unmaskAmount = std::max(0.65f, s.unmaskAmount);
    s.autoEqPlacementEnabled = true;

    const auto directives = solver.computeAutoEqPlacementDirectives(tracks, s);
    if (!directives.empty() && mixBus.publishPerTrackDirectives(directives))
        masterLastDirectedCount = static_cast<int>(directives.size());
}

void AIAutoPanAudioProcessor::autoLevelAllTrackGains()
{
    std::vector<aiautopan::MixTrackSnapshot> tracks;
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        tracks = latestUIState.allTracks;
    }
    if (tracks.empty())
        return;

    aiautopan::SolverSettings s = buildMasterAutoMixSolverSettings(&cachedMasterState);
    s.autoGainAmount = 0.90f;
    s.antiOverlapGainEnabled = true;

    const auto directives = solver.computeAutoGainLevelDirectives(tracks, s);
    if (!directives.empty() && mixBus.publishPerTrackDirectives(directives))
        masterLastDirectedCount = static_cast<int>(directives.size());
}

void AIAutoPanAudioProcessor::proCleanResetAllTracks()
{
    pushLocalUndoSnapshot();
    auto setP = [&](const char* id, float val) {
        if (auto* p = apvts.getParameter(id))
        {
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(val));
            p->endChangeGesture();
        }
    };
    setP("mixStyle", 0.0f);
    setP("linearPhaseMaster", 1.0f);
    setP("saturationAmount", 0.0f);
    setP("parallelPunch", 0.0f);
    setP("reverbAmount", 0.0f);
    setP("delayAmount", 0.0f);
    setP("aiBypass", 0.0f);

    std::vector<aiautopan::MixTrackSnapshot> tracks;
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        tracks = latestUIState.allTracks;
    }
    const auto dirs = aiautopan::MultiTrackPanSolver::computeProCleanResetDirectives(tracks);
    if (!dirs.empty())
        mixBus.publishPerTrackDirectives(dirs);
}

void AIAutoPanAudioProcessor::setBlockIncomingMasterDirectives(bool block)
{
    if (blockIncomingMasterDirectives.exchange(block, std::memory_order_relaxed) != block)
        updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
}

void AIAutoPanAudioProcessor::setDirectiveTargetLimitPreset(int preset)
{
    preset = std::clamp(preset, 0, 2);
    if (directiveTargetLimitPreset.exchange(preset, std::memory_order_relaxed) != preset)
        updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
}

void AIAutoPanAudioProcessor::setDirectiveTargetExclusions(uint8_t exclusions)
{
    exclusions &= aiautopan::allDirectiveTargetExclusions;
    if (directiveTargetExclusions.exchange(exclusions, std::memory_order_relaxed) != exclusions)
        updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
}

void AIAutoPanAudioProcessor::setSamplePeakGuardPreset(int preset)
{
    preset = std::clamp(preset, 0, 3);
    if (samplePeakGuardPreset.exchange(preset, std::memory_order_relaxed) != preset)
    {
        liveAbLoudness.clear();
        updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
    }
}

void AIAutoPanAudioProcessor::setTruePeakLimiterPreset(int preset)
{
    preset = std::clamp(preset, 0, 3);
    if (truePeakLimiterPreset.exchange(preset, std::memory_order_relaxed) != preset)
    {
        liveAbLoudness.clear();
        updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
    }
}

bool AIAutoPanAudioProcessor::beginLiveAbCapture() noexcept
{
    if (!atomicMasterBusMode.load(std::memory_order_relaxed) || !hasAutoMixAbSnapshots
        || isPendingMasterPreviewActive())
        return false;
    return liveAbLoudness.start(atomicAutoMixAbShowingPre.load(std::memory_order_relaxed));
}

aiautopan::LiveTargets AIAutoPanAudioProcessor::readLiveTargets() const noexcept
{
    aiautopan::LiveTargets values;
    const int mode = static_cast<int>(apvts.getRawParameterValue("mode")->load(std::memory_order_relaxed));
    values.pan = mode == static_cast<int>(OperatingMode::Manual)
        ? apvts.getRawParameterValue("manualPan")->load(std::memory_order_relaxed)
        : atomicTargetPan.load(std::memory_order_relaxed);
    values.gainDb = atomicAutoGainDb.load(std::memory_order_relaxed);
    for (size_t i = 0; i < values.eq.size(); ++i)
        values.eq[i] = atomicAiEq6Db[i].load(std::memory_order_relaxed);
    values.compressor = {
        atomicAiCompThreshDb.load(std::memory_order_relaxed),
        atomicAiCompRatio.load(std::memory_order_relaxed),
        atomicAiCompAttackMs.load(std::memory_order_relaxed),
        atomicAiCompReleaseMs.load(std::memory_order_relaxed),
        atomicAiCompMakeupDb.load(std::memory_order_relaxed),
        atomicAiCompMix.load(std::memory_order_relaxed)
    };
    return values;
}

bool AIAutoPanAudioProcessor::setLiveTargetPin(uint8_t pin, bool enabled)
{
    if (!liveTargetPins.set(pin, enabled, readLiveTargets()))
        return false;
    updateHostDisplay(ChangeDetails{}.withNonParameterStateChanged(true));
    return true;
}

aiautopan::DirectiveReceipt AIAutoPanAudioProcessor::applyMasterDirectiveWithUndoGuard(
    const aiautopan::SharedTrackDirective& incoming, uint32_t directiveEpoch)
{
    juce::ValueTree directiveSnapshot;
    const auto receipt = applyMasterDirective(incoming, &directiveSnapshot);
    if (directiveEpoch == 0 || (receipt != aiautopan::DirectiveReceipt::Accepted
                                && receipt != aiautopan::DirectiveReceipt::AcceptedWithProtections))
        return receipt;
    registerProposalUndoGuard(directiveEpoch, directiveSnapshot);
    return receipt;
}

void AIAutoPanAudioProcessor::registerProposalUndoGuard(uint32_t directiveEpoch,
                                                         const juce::ValueTree& directiveSnapshot)
{
    auto postState = makeProposalUndoGuardState(captureLocalUndoState());
    std::lock_guard<std::mutex> lk(undoMutex);
    if (directiveSnapshot.isValid() && !undoStack.empty() && undoStack.back() == directiveSnapshot)
    {
        guardedProposalUndoState = directiveSnapshot;
        guardedProposalPostState = std::move(postState);
        guardedProposalRedoState = {};
        guardedProposalPreState = {};
        guardedProposalEpoch = directiveEpoch;
    }
    else
    {
        guardedProposalUndoState = {};
        guardedProposalPostState = {};
        guardedProposalRedoState = {};
        guardedProposalPreState = {};
        guardedProposalEpoch = 0;
    }
}

aiautopan::DirectiveReceipt AIAutoPanAudioProcessor::applyMasterDirective(const aiautopan::SharedTrackDirective& incoming,
                                                                          juce::ValueTree* undoSnapshot)
{
    if (blocksIncomingMasterDirectives())
        return aiautopan::DirectiveReceipt::Blocked;
    if (incoming.hasSectionAutomation != 0 && incoming.sectionTransitionMs != -1.0f
        && (!std::isfinite(incoming.sectionTransitionMs)
            || incoming.sectionTransitionMs < 50.0f || incoming.sectionTransitionMs > 3000.0f))
        return aiautopan::DirectiveReceipt::Rejected;
    const auto exclusions = getDirectiveTargetExclusions();
    const bool excludeGain = (exclusions & aiautopan::excludeDirectiveGain) != 0;
    const bool excludePan = (exclusions & aiautopan::excludeDirectivePan) != 0;
    const bool excludeEq = (exclusions & aiautopan::excludeDirectiveEq) != 0;
    const bool excludeComp = (exclusions & aiautopan::excludeDirectiveCompressor) != 0;
    if ((incoming.gainOnly != 0 && excludeGain)
        || (incoming.gainOnly == 0 && incoming.eqOnly != 0 && incoming.eqOnly != 2 && excludeEq)
        || (incoming.gainOnly == 0 && incoming.eqOnly == 2 && exclusions != 0))
        return aiautopan::DirectiveReceipt::Blocked;
    const auto limited = aiautopan::limitDirectiveTargets(incoming, getDirectiveTargetLimitPreset());
    if (!limited)
    {
        wholeSongProposalSafetyError.store(true, std::memory_order_relaxed);
        return aiautopan::DirectiveReceipt::Rejected;
    }
    const auto accepted = exclusions != 0 || getDirectiveTargetLimitPreset() != 0 || getLiveTargetPins() != 0
        ? aiautopan::DirectiveReceipt::AcceptedWithProtections
        : aiautopan::DirectiveReceipt::Accepted;
    auto d = *limited;
    const float strength = std::clamp(d.proposalStrengthPct, 0.0f, 100.0f) * 0.01f;
    if (strength <= 0.0001f)
        return accepted;
    if (strength < 0.9999f)
    {
        const auto lerp = [](float from, float to, float amount) {
            return from + (to - from) * amount;
        };
        const auto blendParam = [&](const char* id, float target) {
            if (auto* parameter = apvts.getParameter(id))
                return lerp(parameter->convertFrom0to1(parameter->getValue()), target, strength);
            return target;
        };
        d.assignedPan = lerp(atomicTargetPan.load(std::memory_order_relaxed), d.assignedPan, strength);
        d.assignedGainDb = lerp(atomicAutoGainDb.load(std::memory_order_relaxed), d.assignedGainDb, strength);
        d.spread = blendParam("spread", d.spread);
        d.unmaskAmount = blendParam("unmaskAmount", d.unmaskAmount);
        d.sidechainAmount = blendParam("sidechainAmount", d.sidechainAmount);
        d.deHarshAmount = blendParam("deHarshAmount", d.deHarshAmount);
        d.deEssAmount = blendParam("deEssAmount", d.deEssAmount);
        d.transientAmount = blendParam("transientAmount", d.transientAmount);
        d.saturationAmount = blendParam("saturationAmount", d.saturationAmount);
        d.airLift = blendParam("airLift", d.airLift);
        d.depthAmount = blendParam("depthAmount", d.depthAmount);
        d.widthAmount = blendParam("widthAmount", d.widthAmount);
        d.delayAmount = blendParam("delayAmount", d.delayAmount);
        d.reverbAmount = blendParam("reverbAmount", d.reverbAmount);
        d.tightenAmount = blendParam("tightenAmount", d.tightenAmount);
        d.mudVacuum = blendParam("mudVacuum", d.mudVacuum);
        d.parallelPunch = blendParam("parallelPunch", d.parallelPunch);
        d.doublerAmount = blendParam("doublerAmount", d.doublerAmount);
        d.assignedCompThreshDb = lerp(atomicAiCompThreshDb.load(std::memory_order_relaxed),
                                      d.assignedCompThreshDb, strength);
        d.assignedCompRatio = lerp(atomicAiCompRatio.load(std::memory_order_relaxed),
                                   d.assignedCompRatio, strength);
        d.assignedCompAttackMs = lerp(atomicAiCompAttackMs.load(std::memory_order_relaxed),
                                      d.assignedCompAttackMs, strength);
        d.assignedCompReleaseMs = lerp(atomicAiCompReleaseMs.load(std::memory_order_relaxed),
                                       d.assignedCompReleaseMs, strength);
        d.assignedCompMakeupDb = lerp(atomicAiCompMakeupDb.load(std::memory_order_relaxed),
                                      d.assignedCompMakeupDb, strength);
        d.assignedCompMix = lerp(atomicAiCompMix.load(std::memory_order_relaxed),
                                 d.assignedCompMix, strength);
        d.aiEqAmount = blendParam("aiEqAmount", d.aiEqAmount);
        d.aiCompAmount = blendParam("aiCompAmount", d.aiCompAmount);
        d.assignedHpfHz = lerp(atomicAutoHpfHz.load(std::memory_order_relaxed),
                               d.assignedHpfHz, strength);
        for (size_t k = 0; k < 6; ++k)
            d.assignedEq6Db[k] = lerp(atomicAiEq6Db[k].load(std::memory_order_relaxed),
                                      d.assignedEq6Db[k], strength);
        for (size_t band = 0; band < static_cast<size_t>(aiautopan::kNumBands24); ++band)
        {
            d.assignedUnmask24Db[band] = lerp(atomicUnmask24Db[band].load(std::memory_order_relaxed),
                                              d.assignedUnmask24Db[band], strength);
            d.assignedMasking24Db[band] = lerp(atomicMasking24Db[band].load(std::memory_order_relaxed),
                                               d.assignedMasking24Db[band], strength);
        }
        for (size_t section = 0; section < 3; ++section)
        {
            d.sectionGainTrimDb[section] *= strength;
            d.sectionDepthTrim[section] *= strength;
            d.sectionWidthTrim[section] *= strength;
            d.sectionCompThreshTrimDb[section] *= strength;
            d.sectionTailScale[section] = lerp(1.0f, d.sectionTailScale[section], strength);
            for (size_t k = 0; k < 6; ++k)
                d.sectionEq6TrimDb[section][k] *= strength;
        }
    }
    frozenSolverValid = false;
    freezeWarmupTicks = 0;
    ScopedGlobalSuppress suppress(*this, true);
    auto snapshot = pushLocalUndoSnapshot();
    if (undoSnapshot != nullptr)
        *undoSnapshot = std::move(snapshot);
    {
        const std::lock_guard<std::mutex> lock(sectionRenderPublishMutex);
        sectionControlRevision.fetch_add(1, std::memory_order_release);
        if (currentSectionRenderSnapshot)
            sectionRenderSource.publish({});
        currentSectionRenderSnapshot.reset();
        sectionRenderReady.store(false, std::memory_order_release);
    }
    gsResync.store(true); // Master-tailored per-track values must stay per-track
    auto setP = [&](const char* id, float val) {
        if (auto* p = apvts.getParameter(id))
        {
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(val));
            p->endChangeGesture();
        }
    };

    if (d.gainOnly != 0)
    {
        if (exclusions == 0)
            setP("aiBypass", 0.0f);
        setP("autoGainEnabled", 1.0f);
        setP("antiOverlapGain", 1.0f);
        masterDirectedGainDb = d.assignedGainDb;
        hasMasterDirectedGain = true;
        gsResync.store(true);
        return accepted;
    }

    if (d.eqOnly == 2)
    {
        hasMasterDirectedUnmask24 = false;
        hasMasterSeparatedMasking24 = false;
        hasMasterDirectedHpf = false;
        hasMasterDirectedPhase = false;
        setP("mixStyle", 0.0f);
        setP("linearPhaseMaster", 1.0f);
        setP("saturationAmount", 0.0f);
        setP("parallelPunch", 0.0f);
        setP("reverbAmount", 0.0f);
        setP("delayAmount", 0.0f);
        setP("aiBypass", 0.0f);
        gsResync.store(true);
        return accepted;
    }

    if (d.eqOnly != 0)
    {
        if (exclusions == 0)
            setP("aiBypass", 0.0f);
        setP("aiEqAmount", d.aiEqAmount);
        setP("unmaskAmount", d.unmaskAmount);
        setP("autoHpfEnabled", d.autoHpf ? 1.0f : 0.0f);
        setP("autoEqPlacement", 1.0f);
        for (size_t k = 0; k < 6; ++k)
        {
            masterDirectedEq6Db[k] = d.assignedEq6Db[k];
            atomicAiEq6Db[k].store(d.assignedEq6Db[k], std::memory_order_relaxed);
        }
        hasMasterDirectedEqOnly = true;
        gsResync.store(true);
        return accepted;
    }

    // Snapshot pre-AutoMix state before applying Master Mix Director changes (for Loudness-Matched Mix A/B!)
    if (!autoMixAbShowingPre || !autoMixPreTree.isValid())
    {
        autoMixPreTree = apvts.copyState();
        appendSolvedMixStateToTree(autoMixPreTree);
    }
    if (!excludeGain)
        autoMixAbPreMatchGainDb = d.preAbMatchGainDb;
    autoMixPreTree.setProperty("autoMixAbPreMatchGainDb", autoMixAbPreMatchGainDb, nullptr);
    autoMixAbShowingPre = false;
    atomicAutoMixAbShowingPre.store(false, std::memory_order_relaxed);

    if (exclusions == 0)
        setP("aiBypass", 0.0f);
    // v26.0 / v50.0: Static Mix Lock vs Dynamic AutoMix mode
    if (strength >= 0.9999f && d.staticMixLock != 0 && exclusions == 0)
    {
        setP("roleOverride", static_cast<float>(d.assignedRole + 1));
        if (d.assignedPriority >= 1 && d.assignedPriority <= 3)
            setP("trackPriority", static_cast<float>(d.assignedPriority));
        setP("manualPan", d.assignedPan);
        setP("mode", static_cast<float>(OperatingMode::Manual));
        setP("motionDepth", 0.0f);
        setP("spotlightRider", 0.0f);
        setP("autoMixDoctor", 0.0f);
        setP("staticMixLocked", 1.0f);
        setP("sectionSceneMorph", 0.0f);
    }
    else if (strength >= 0.9999f && exclusions == 0)
    {
        setP("roleOverride", static_cast<float>(d.assignedRole + 1));
        if (d.assignedPriority >= 1 && d.assignedPriority <= 3)
            setP("trackPriority", static_cast<float>(d.assignedPriority));
        const bool lockStatic = apvts.getRawParameterValue("staticStageLock")->load() > 0.5f;
        setP("mode", static_cast<float>(lockStatic ? OperatingMode::AILock : OperatingMode::AIAuto));
        setP("staticMixLocked", 0.0f);
        setP("spotlightRider", 1.0f);
        setP("sectionSceneMorph", d.hasSectionAutomation ? 1.0f : 0.0f);
    }
    if (exclusions == 0)
    {
        setP("mix", 100.0f);
        setP("mixStyle", static_cast<float>(d.mixStyleMode));
    }
    if (!excludePan)
        setP("spread", d.spread);
    if (!excludeEq)
        setP("unmaskAmount", d.unmaskAmount);
    if (!excludeComp)
        setP("sidechainAmount", d.sidechainAmount);
    if (!excludeEq)
    {
        setP("deHarshAmount", d.deHarshAmount);
        setP("deEssAmount", d.deEssAmount);
    }
    if (!excludeComp)
        setP("transientAmount", d.transientAmount);
    setP("saturationAmount", d.saturationAmount);
    if (!excludeEq)
        setP("airLift", d.airLift);
    setP("depthAmount", d.depthAmount);
    setP("widthAmount", d.widthAmount);
    setP("delayAmount", d.delayAmount);
    setP("reverbAmount", d.reverbAmount);
    setP("tightenAmount", d.tightenAmount);
    if (!excludeEq)
    {
        setP("mudVacuum", d.mudVacuum);
        setP("bassMonoFreq", d.bassMonoFreq);
        setP("aiEqAmount", d.aiEqAmount);
    }
    if (!excludeComp)
    {
        setP("parallelPunch", d.parallelPunch);
        setP("aiCompAmount", d.aiCompAmount);
    }
    setP("studioFlavor", static_cast<float>(d.studioFlavor));
    setP("phaseGuard", d.phaseGuard ? 1.0f : 0.0f);
    if (!excludeEq)
        setP("autoHpfEnabled", d.autoHpf ? 1.0f : 0.0f);
    if (!excludeGain)
    {
        setP("autoGainEnabled", d.autoGain ? 1.0f : 0.0f);
        setP("vocalRider", d.vocalRider ? 1.0f : 0.0f);
    }
    if (!excludePan)
        setP("contrastSpace", d.contrastSpace ? 1.0f : 0.0f);
    if (!excludeComp)
        atomicCustomScReleaseMs.store(d.sidechainReleaseMs, std::memory_order_relaxed);
    if (d.hasSectionAutomation != 0)
    {
        if (d.sectionTransitionMs >= 50.0f)
            setP("sectionTransitionMs", d.sectionTransitionMs);
        const std::lock_guard<std::mutex> sectionLock(sectionTrimMutex);
        for (size_t sec = 0; sec < 3; ++sec)
        {
            if (!excludeGain)
                sectionTrimSlots[sec].gainTrimDb = std::clamp(d.sectionGainTrimDb[sec], -4.0f, 4.0f);
            sectionTrimSlots[sec].depthTrim  = std::clamp(d.sectionDepthTrim[sec], -0.5f, 0.5f);
            sectionTrimSlots[sec].widthTrim  = std::clamp(d.sectionWidthTrim[sec], -0.5f, 0.5f);
            if (!excludeComp)
                sectionTrimSlots[sec].compThreshTrimDb = std::clamp(d.sectionCompThreshTrimDb[sec], -6.0f, 6.0f);
            sectionTrimSlots[sec].tailScale  = std::clamp(d.sectionTailScale[sec], 0.5f, 1.4f);
            for (size_t k = 0; k < 6; ++k)
                if (!excludeEq)
                    sectionTrimSlots[sec].eq6Db[k] = std::clamp(d.sectionEq6TrimDb[sec][k], -6.0f, 6.0f);
        }
    }
    if (d.hasSectionAutomation != 0)
        refreshSectionRenderTrims();

    if (!excludePan)
    {
        if (exclusions != 0 && static_cast<int>(apvts.getRawParameterValue("mode")->load())
                                   == static_cast<int>(OperatingMode::Manual))
            setP("manualPan", d.assignedPan);
        atomicTargetPan.store(d.assignedPan, std::memory_order_relaxed);
    }
    if (!excludeGain)
    {
        masterDirectedGainDb = d.assignedGainDb;
        hasMasterDirectedGain = true;
    }

    // v21.0 / v50.0: Lock Master-shaped exact 6-band AI EQ, 24-Band Surgical Pocket, HPF, Phase Align & Comp!
    if (!excludeEq)
    {
        for (size_t k = 0; k < 6; ++k)
        {
            masterDirectedEq6Db[k] = d.assignedEq6Db[k];
            atomicAiEq6Db[k].store(d.assignedEq6Db[k], std::memory_order_relaxed);
        }
        for (size_t b24 = 0; b24 < static_cast<size_t>(aiautopan::kNumBands24); ++b24)
        {
            masterDirectedUnmask24Db[b24] = d.assignedUnmask24Db[b24];
            masterDirectedMasking24Db[b24] = d.assignedMasking24Db[b24];
            atomicUnmask24Db[b24].store(d.assignedUnmask24Db[b24], std::memory_order_relaxed);
            atomicMasking24Db[b24].store(d.assignedMasking24Db[b24], std::memory_order_relaxed);
        }
        hasMasterDirectedUnmask24 = true;
        hasMasterSeparatedMasking24 = d.hasSeparatedMasking24 != 0;
        atomicSeparatedMasking24.store(hasMasterSeparatedMasking24, std::memory_order_relaxed);

        masterDirectedHpfHz = d.assignedHpfHz;
        hasMasterDirectedHpf = (d.assignedHpfHz > 15.0f);
        if (hasMasterDirectedHpf)
            atomicAutoHpfHz.store(masterDirectedHpfHz, std::memory_order_relaxed);
        if (excludeComp)
            hasMasterDirectedEqOnly = true;
    }

    masterDirectedPhaseInvert = (d.assignedPhaseInvert != 0);
    masterDirectedPhaseDelayMs = d.assignedPhaseDelayMs;
    hasMasterDirectedPhase = true;
    atomicPhaseInvert.store(masterDirectedPhaseInvert, std::memory_order_relaxed);
    atomicPhaseDelayMs.store(masterDirectedPhaseDelayMs, std::memory_order_relaxed);

    if (!excludeComp)
    {
        masterDirectedCompThreshDb = d.assignedCompThreshDb;
        masterDirectedCompRatio = d.assignedCompRatio;
        masterDirectedCompAttackMs = d.assignedCompAttackMs;
        masterDirectedCompReleaseMs = d.assignedCompReleaseMs;
        masterDirectedCompMakeupDb = d.assignedCompMakeupDb;
        masterDirectedCompMix = d.assignedCompMix;
        if (excludeEq)
            hasMasterDirectedCompOnly = true;
        else
            hasMasterDirectedEqComp = true;
    }

   #if ! defined(AIAUTOPAN_TEST_ACCESS)
    // Auto-save this individual channel's newly shaped mix state to disk immediately!
    auto chDir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                     .getChildFile("SmartassVST")
                     .getChildFile("AutoSavedChannels");
    chDir.createDirectory();
    juce::String safeName;
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        safeName = juce::File::createLegalFileName(trackName.isNotEmpty() ? trackName : ("Channel_" + juce::String(instanceId)));
    }
    savePresetToFile(chDir.getChildFile(safeName + ".aiautopan"));
   #endif

    autoMixPostTree = apvts.copyState();
    appendSolvedMixStateToTree(autoMixPostTree);
    hasAutoMixAbSnapshots = true;
    autoMixAbShowingPre = false;
    atomicAutoMixAbShowingPre.store(false, std::memory_order_relaxed);
    gsResync.store(true);
    return accepted;
}

bool AIAutoPanAudioProcessor::exportMixReportToFile(const juce::File& file) const
{
    const auto snap = getUIStateSnapshot();
    const bool reviewPending = hasPendingWholeSongReview();
    const int genreIdx = static_cast<int>(apvts.getRawParameterValue("genre")->load());
    const auto& genre = aiautopan::getGenreSettings(static_cast<aiautopan::GenreProfile>(genreIdx));
    const int lufsTargetIdx = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load()),
        0, static_cast<int>(aiautopan::LoudnessTarget::Count) - 1);
    const auto lufsTarget = static_cast<aiautopan::LoudnessTarget>(lufsTargetIdx);

    juce::String md;
    md << "# Smartass VST — Mix Engineering Report\n\n";
    md << "- **Date:** " << juce::Time::getCurrentTime().toString(true, true) << "\n";
    md << "- **Genre Profile:** " << genre.name << "\n";
    const int mixIntent = std::clamp(static_cast<int>(apvts.getRawParameterValue("mixIntent")->load()), 0, 5);
    md << "- **Mix intent:** " << aiautopan::getMixIntentName(mixIntent) << "\n";
    static constexpr const char* masterCharacters[] { "Balanced", "Transparent", "Punch" };
    const int masterCharacter = std::clamp(
        static_cast<int>(apvts.getRawParameterValue("autoMasterCharacter")->load()), 0, 2);
    md << "- **AutoMaster character selected:** " << masterCharacters[masterCharacter] << "\n";
    if (snap.autoMasterProfile.valid)
        md << "- **AutoMaster character in active profile:** "
           << masterCharacters[std::clamp(snap.autoMasterProfile.character, 0, 2)] << "\n";
    md << "\n## Blind AutoMaster Listening Preferences\n";
    bool hasMasterPreferenceVotes = false;
    for (int character = 0; character < 3; ++character)
    {
        const auto counts = getAutoMasterPreferenceCounts(genreIdx, mixIntent, character);
        if (counts.candidatePreferred == 0 && counts.matchedBypassPreferred == 0)
            continue;
        hasMasterPreferenceVotes = true;
        md << "- **" << masterCharacters[character] << ":** candidate preferred "
           << counts.candidatePreferred << " times; loudness-matched bypass preferred "
           << counts.matchedBypassPreferred << " times.\n";
    }
    if (!hasMasterPreferenceVotes)
        md << "- No blind AutoMaster preferences recorded for this genre and mix intent.\n";
    md << "- **Workflow status:** " << (reviewPending ? "Review pending; proposals not applied" : "No pending review") << "\n";
    md << "- **Loudness target:** " << juce::String(aiautopan::getLoudnessTargetLufs(lufsTarget), 1) << " LUFS\n";
    md << "- **Detected Arrangement Section:** " << aiautopan::getMixSectionName(snap.detectedSection) << "\n";
    md << "- **Mix Health Score:** " << snap.mixHealthScore << "%\n";
    md << "- **Mix L/R Energy Balance:** " << juce::String(snap.mixLRBalance * 100.0f, 1) << "%\n";
    md << "- **Residual Spectral Masking:** " << juce::String(snap.maskingScore * 100.0f, 1) << "%\n";
    md << "- **Host BPM:** " << juce::String(snap.hostBpm, 1) << "\n\n";
    const auto spots = getProblemSpots();
    md << "## Playback problem spots\n\n";
    if (spots.empty())
        md << "No spots were recorded. This does not establish that the mix has no problems.\n\n";
    else
    {
        md << "Positions are host quarter-note (PPQ) positions; displayed bar numbers assume 4/4. "
              "Find and listen to each passage in the DAW. These are heuristic observations, not verified defects.\n\n";
        for (const auto& spot : spots)
            md << "- Bar " << spot.bar << " (PPQ " << juce::String(spot.ppq, 2) << ", "
               << aiautopan::getMixSectionName(spot.section) << "): " << spot.issue << "\n";
        md << "\n";
    }
    md << "## Mastering Verification (Master Bus output meters)\n";
    md << "- **Meter source:** " << (snap.offlineRenderMetering
        ? "host offline-render processing"
        : "real-time playback") << "\n";
    if (!snap.masterBusMode)
    {
        md << "- **Status:** NOT VERIFIED — export from the Master Bus instance after playback.\n";
    }
    else if (snap.listenRefActive)
    {
        md << "- **Status:** NOT VERIFIED — reference audition is active; stop audition and play the program mix.\n";
    }
    else if (snap.integratedLufs <= -55.0f)
    {
        md << "- **Status:** NOT VERIFIED — reset meters, then play the complete program through the Master Bus.\n";
    }
    else
    {
        const float targetLufs = aiautopan::getLoudnessTargetLufs(lufsTarget);
        const float lufsDelta = snap.integratedLufs - targetLufs;
        const bool lufsWithinTarget = std::abs(lufsDelta) <= 1.0f;
        md << "- **Status:** " << (lufsWithinTarget ? "LUFS TARGET WITHIN 1.0 LU" : "LUFS TARGET NOT MET") << "\n";
        md << "- **Measured output:** " << juce::String(snap.integratedLufs, 1) << " LUFS-I; target "
           << juce::String(targetLufs, 1) << " LUFS-I; delta "
           << (lufsDelta >= 0.0f ? "+" : "") << juce::String(lufsDelta, 1) << " LU\n";
        md << "- **Loudness range:** " << juce::String(snap.loudnessRangeLu, 1) << " LU\n";
        md << "- **Maximum output true peak:** " << juce::String(snap.maxTruePeakDbTp, 2) << " dBTP\n";
        if (snap.autoMasterProfile.valid && snap.autoMasterEnabled)
        {
            md << "- **AutoMaster analysis signal/coverage confidence:** "
               << juce::String(snap.autoMasterProfile.analysisConfidence * 100.0f, 0) << "% ("
               << juce::String(snap.autoMasterProfile.analyzedSeconds, 1) << " active seconds, "
               << snap.autoMasterProfile.analyzedFrames << " blocks)\n";
            if (snap.autoMasterProfile.usedReferenceTarget)
                md << "- **Reference guidance:** "
                   << juce::String(snap.autoMasterProfile.referenceMatchAmount * 100.0f, 0) << "% match; "
                   << juce::String(snap.autoMasterProfile.referenceLufs, 1)
                   << " LUFS target contribution; used as guidance, not a copied master.\n";
            const float peakCeiling = snap.autoMasterProfile.limiterCeilingDb;
            const bool peakWithinCeiling = snap.maxTruePeakDbTp <= peakCeiling + 0.1f;
            md << "- **Configured limiter ceiling:** " << juce::String(peakCeiling, 1) << " dBTP; meter "
               << (peakWithinCeiling ? "within ceiling" : "exceeds ceiling") << "\n";
        }
        else
        {
            md << "- **Limiter ceiling check:** unavailable — no active Auto Master ceiling is configured.\n";
        }
        md << "- Meter checks cover output observed since the last reset. Ensure the complete song was processed; this does not independently re-open or certify the bounced file.\n";
    }
    if (reviewPending)
        md << "- The pending proposals are not active; these measurements describe the current output, not those proposals.\n";

    md << "## AI Mix Doctor Audit\n";
    for (const auto& alert : snap.mixDoctorAlerts)
        md << "- " << juce::String(alert) << "\n";

    if (reviewPending)
        md << "\n## Pending Mix Review\n\n" << getPendingWholeSongReviewText(true) << "\n";

    md << "\n## Last linked-track delivery\n\n" << getLastMixDeliveryReport() << "\n";

    md << "\n## Stem Group Energy\n";
    static constexpr const char* kNames[5] = { "Drums", "Bass", "Synths", "Vocals", "FX" };
    for (int i = 0; i < 5; ++i)
        md << "- **" << kNames[i] << ":** " << static_cast<int>(std::round(snap.stemGroupLevels[static_cast<size_t>(i)] * 100.0f)) << "%\n";

    md << "\n## Linked Mix Channels (" << static_cast<int>(snap.allTracks.size()) << ")\n\n";
    md << "| Channel | AI Role | AI Role Score | Key / Hz | Pan | Depth | Width | LUFS | PLR |\n";
    md << "|---|---|---:|---|---:|---:|---:|---:|---:|\n";
    for (const auto& t : snap.allTracks)
    {
        const auto& rp = aiautopan::getRoleProfile(t.role);
        const juce::String keyTxt = (t.midiNote >= 0)
            ? (juce::String(aiautopan::midiNoteToName(t.midiNote)) + " (" + juce::String(static_cast<int>(std::round(t.fundamentalHz))) + "Hz)")
            : "--";
        md << "| " << juce::String(t.trackName)
           << " | " << rp.name
           << " | " << juce::String(std::round(std::clamp(t.roleConfidence, 0.0f, 1.0f) * 100.0f), 0) << "%"
           << " | " << keyTxt
           << " | " << juce::String(t.currentPan * 100.0f, 0) << "%"
           << " | " << juce::String(t.currentDepth * 100.0f, 0) << "%"
           << " | " << juce::String(t.currentWidth * 100.0f, 0) << "%"
           << " | " << juce::String(t.shortTermLufs, 1)
           << " | " << juce::String(t.dynamicRangePlr, 1) << " |\n";
    }

    md << "\n---\n*created with <3 by Grouvya! — Support: https://www.revolut.me/grouvya*\n";
    return file.replaceWithText(md);
}

void AIAutoPanAudioProcessor::updateTrackProperties(const TrackProperties& properties)
{
    if (properties.name.has_value() && properties.name->isNotEmpty())
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        trackName = *properties.name;
    }
}

AIAutoPanAudioProcessor::UIStateSnapshot AIAutoPanAudioProcessor::getUIStateSnapshot() const
{
    std::lock_guard<std::mutex> lock(uiMutex);
    return latestUIState;
}

void AIAutoPanAudioProcessor::setCustomTrackName(const juce::String& name)
{
    const auto trimmed = name.trim().substring(0, 30);
    if (trimmed.isNotEmpty())
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        trackName = trimmed;
    }
}

void AIAutoPanAudioProcessor::triggerMixReoptimize()
{
    reoptimizeRequested.store(true, std::memory_order_release);
}

void AIAutoPanAudioProcessor::setManualPanFromRadar(float pan)
{
    const float clamped = std::clamp(pan, -1.0f, 1.0f);
    if (auto* p = apvts.getParameter("manualPan"))
        p->setValueNotifyingHost(p->convertTo0to1(clamped));
    if (auto* m = apvts.getParameter("mode"))
        m->setValueNotifyingHost(m->convertTo0to1(static_cast<float>(OperatingMode::Manual)));
    atomicTargetPan.store(clamped, std::memory_order_relaxed);
}

juce::AudioProcessorEditor* AIAutoPanAudioProcessor::createEditor()
{
    return new AIAutoPanAudioProcessorEditor(*this);
}

void AIAutoPanAudioProcessor::appendSolvedMixStateToTree(juce::ValueTree& state) const
{
    juce::ValueTree featureFeedbackNode("ProposalFeatureFeedback");
    {
        const std::lock_guard<std::mutex> feedbackLock(proposalFeedbackMutex);
        for (size_t i = 0; i < proposalFeedbackAccepted.size(); ++i)
        {
            const auto suffix = juce::String(static_cast<int>(i));
            state.setProperty("proposalFeedbackAccepted_" + suffix,
                              static_cast<int64_t>(proposalFeedbackAccepted[i]), nullptr);
            state.setProperty("proposalFeedbackRejected_" + suffix,
                              static_cast<int64_t>(proposalFeedbackRejected[i]), nullptr);
            state.setProperty("proposalFeedbackReviews_" + suffix,
                              static_cast<int64_t>(proposalFeedbackReviews[i]), nullptr);
            state.setProperty("proposalFeedbackRoleMask_" + suffix,
                              static_cast<int64_t>(proposalFeedbackRoleMask[i]), nullptr);
            state.setProperty("autoMixPreferencePre_" + suffix,
                              static_cast<int64_t>(autoMixPreferencePre[i]), nullptr);
            state.setProperty("autoMixPreferencePost_" + suffix,
                              static_cast<int64_t>(autoMixPreferencePost[i]), nullptr);
        }
        for (size_t i = 0; i < autoMasterCharacterWins.size(); ++i)
        {
            const auto suffix = juce::String(static_cast<int>(i));
            state.setProperty("autoMasterPreferenceWins_" + suffix,
                              static_cast<int64_t>(autoMasterCharacterWins[i]), nullptr);
            state.setProperty("autoMasterPreferenceLosses_" + suffix,
                              static_cast<int64_t>(autoMasterCharacterLosses[i]), nullptr);
        }
        for (size_t i = 0; i < proposalFeatureFeedback.size(); ++i)
        {
            const auto suffix = juce::String(static_cast<int>(i));
            const auto& cell = proposalFeatureFeedback[i];
            featureFeedbackNode.setProperty("accepted_" + suffix, static_cast<int64_t>(cell.accepted), nullptr);
            featureFeedbackNode.setProperty("rejected_" + suffix, static_cast<int64_t>(cell.rejected), nullptr);
            featureFeedbackNode.setProperty("reviews_" + suffix, static_cast<int64_t>(cell.completedReviews), nullptr);
        }
    }
    for (int child = state.getNumChildren() - 1; child >= 0; --child)
    {
        if (state.getChild(child).hasType("ProposalFeatureFeedback"))
            state.removeChild(child, nullptr);
    }
    state.addChild(featureFeedbackNode, -1, nullptr);

    juce::ValueTree maskingRulesNode("TrackMaskingRules");
    {
        const std::lock_guard<std::mutex> rulesLock(trackMaskingRulesMutex);
        for (const auto& rule : trackMaskingRules)
        {
            juce::ValueTree child("Rule");
            child.setProperty("priorityTrackId", static_cast<int64_t>(rule.priorityTrackId), nullptr);
            child.setProperty("yieldingTrackId", static_cast<int64_t>(rule.yieldingTrackId), nullptr);
            child.setProperty("priorityTrackName", juce::String(rule.priorityTrackName), nullptr);
            child.setProperty("yieldingTrackName", juce::String(rule.yieldingTrackName), nullptr);
            child.setProperty("maxCutDb", rule.maxCutDb, nullptr);
            child.setProperty("minFrequencyHz", rule.minFrequencyHz, nullptr);
            child.setProperty("maxFrequencyHz", rule.maxFrequencyHz, nullptr);
            maskingRulesNode.addChild(child, -1, nullptr);
        }
    }
    for (int child = state.getNumChildren() - 1; child >= 0; --child)
        if (state.getChild(child).hasType("TrackMaskingRules"))
            state.removeChild(child, nullptr);
    state.addChild(maskingRulesNode, -1, nullptr);

    juce::ValueTree trackEditsNode("DurableTrackProposalEdits");
    {
        const std::lock_guard<std::mutex> editsLock(durableTrackProposalEditsMutex);
        for (const auto& edit : durableTrackProposalEdits)
        {
            juce::ValueTree child("Edit");
            child.setProperty("targetInstanceId", static_cast<int64_t>(edit.targetInstanceId), nullptr);
            child.setProperty("trackName", juce::String(edit.trackName), nullptr);
            child.setProperty("profile", edit.profile, nullptr);
            child.setProperty("strengthPct", edit.strengthPct, nullptr);
            child.setProperty("included", edit.included, nullptr);
            child.setProperty("hasSectionTransition", edit.hasSectionTransition, nullptr);
            child.setProperty("sectionTransitionMs", edit.sectionTransitionMs, nullptr);
            for (size_t section = 0; section < edit.hasSectionSettings.size(); ++section)
            {
                if (!edit.hasSectionSettings[section])
                    continue;
                juce::ValueTree sectionNode("Section");
                sectionNode.setProperty("index", static_cast<int>(section), nullptr);
                const auto& settings = edit.sectionSettings[section];
                sectionNode.setProperty("gainDb", settings.gainDb, nullptr);
                sectionNode.setProperty("depth", settings.depth, nullptr);
                sectionNode.setProperty("width", settings.width, nullptr);
                sectionNode.setProperty("compThresholdDb", settings.compThresholdDb, nullptr);
                sectionNode.setProperty("tailScale", settings.tailScale, nullptr);
                for (size_t band = 0; band < settings.eqDb.size(); ++band)
                    sectionNode.setProperty("eq" + juce::String(static_cast<int>(band)),
                                            settings.eqDb[band], nullptr);
                child.addChild(sectionNode, -1, nullptr);
            }
            trackEditsNode.addChild(child, -1, nullptr);
        }
    }
    for (int child = state.getNumChildren() - 1; child >= 0; --child)
        if (state.getChild(child).hasType("DurableTrackProposalEdits"))
            state.removeChild(child, nullptr);
    state.addChild(trackEditsNode, -1, nullptr);

    {
        std::lock_guard<std::mutex> lock(uiMutex);
        state.setProperty("customTrackName", trackName, nullptr);
    }
    state.setProperty("lockedTargetPan", atomicTargetPan.load(std::memory_order_relaxed), nullptr);
    state.setProperty("hasMasterDirectedGain", hasMasterDirectedGain, nullptr);
    state.setProperty("masterDirectedGainDb", masterDirectedGainDb, nullptr);
    state.setProperty("hasMasterDirectedEqComp", hasMasterDirectedEqComp, nullptr);
    state.setProperty("hasMasterDirectedEqOnly", hasMasterDirectedEqOnly, nullptr);
    state.setProperty("hasMasterDirectedCompOnly", hasMasterDirectedCompOnly, nullptr);
    state.setProperty("hasMasterDirectedUnmask24", hasMasterDirectedUnmask24, nullptr);
    state.setProperty("hasMasterSeparatedMasking24", hasMasterSeparatedMasking24, nullptr);
    state.setProperty("hasMasterDirectedHpf", hasMasterDirectedHpf, nullptr);
    state.setProperty("masterDirectedHpfHz", masterDirectedHpfHz, nullptr);
    state.setProperty("hasMasterDirectedPhase", hasMasterDirectedPhase, nullptr);
    state.setProperty("masterDirectedPhaseInvert", masterDirectedPhaseInvert, nullptr);
    state.setProperty("masterDirectedPhaseDelayMs", masterDirectedPhaseDelayMs, nullptr);
    state.setProperty("autoMixAbPreMatchGainDb", autoMixAbPreMatchGainDb, nullptr);
    for (size_t b24 = 0; b24 < static_cast<size_t>(aiautopan::kNumBands24); ++b24)
    {
        state.setProperty("savedUnmask24_" + juce::String(b24), masterDirectedUnmask24Db[b24], nullptr);
        state.setProperty("savedMasking24_" + juce::String(b24), masterDirectedMasking24Db[b24], nullptr);
    }
    state.setProperty("savedTargetWidth", atomicTargetWidth.load(std::memory_order_relaxed), nullptr);
    state.setProperty("savedTargetDepth", atomicTargetDepth.load(std::memory_order_relaxed), nullptr);
    state.setProperty("savedAutoGainDb", atomicAutoGainDb.load(std::memory_order_relaxed), nullptr);
    state.setProperty("savedAutoHpfHz", atomicAutoHpfHz.load(std::memory_order_relaxed), nullptr);

    for (size_t b = 0; b < 4; ++b)
        state.setProperty("savedUnmaskEq4_" + juce::String(b), atomicUnmaskEq4Db[b].load(std::memory_order_relaxed), nullptr);
    for (size_t k = 0; k < 6; ++k)
        state.setProperty("savedAiEq6_" + juce::String(k), atomicAiEq6Db[k].load(std::memory_order_relaxed), nullptr);
    {
        const std::lock_guard<std::mutex> sectionLock(sectionTrimMutex);
        for (size_t k = 0; k < 6; ++k)
            state.setProperty("userEq6Off_" + juce::String(k), atomicUserEq6OffsetDb[k].load(std::memory_order_relaxed), nullptr);
        for (size_t sec = 0; sec < 3; ++sec)
        {
            for (size_t k = 0; k < 6; ++k)
                state.setProperty("secTrim_" + juce::String(sec) + "_eq_" + juce::String(k), sectionTrimSlots[sec].eq6Db[k], nullptr);
            state.setProperty("secTrim_" + juce::String(sec) + "_gain", sectionTrimSlots[sec].gainTrimDb, nullptr);
            state.setProperty("secTrim_" + juce::String(sec) + "_depth", sectionTrimSlots[sec].depthTrim, nullptr);
            state.setProperty("secTrim_" + juce::String(sec) + "_width", sectionTrimSlots[sec].widthTrim, nullptr);
            state.setProperty("secTrim_" + juce::String(sec) + "_pan", sectionTrimSlots[sec].panTrim, nullptr);
            state.setProperty("secTrim_" + juce::String(sec) + "_comp", sectionTrimSlots[sec].compThreshTrimDb, nullptr);
            state.setProperty("secTrim_" + juce::String(sec) + "_tail", sectionTrimSlots[sec].tailScale, nullptr);
        }
    }

    state.setProperty("savedAiCompThresh", atomicAiCompThreshDb.load(std::memory_order_relaxed), nullptr);
    state.setProperty("savedAiCompRatio", atomicAiCompRatio.load(std::memory_order_relaxed), nullptr);
    state.setProperty("savedAiCompAttack", atomicAiCompAttackMs.load(std::memory_order_relaxed), nullptr);
    state.setProperty("savedAiCompRelease", atomicAiCompReleaseMs.load(std::memory_order_relaxed), nullptr);
    state.setProperty("savedAiCompMakeup", atomicAiCompMakeupDb.load(std::memory_order_relaxed), nullptr);
    state.setProperty("savedAiCompMix", atomicAiCompMix.load(std::memory_order_relaxed), nullptr);

    state.setProperty("learnedLocked", learnedLocked, nullptr);
    if (learnedLocked)
    {
        for (int b = 0; b < aiautopan::kNumFreqBands; ++b)
            state.setProperty("learnedBand_" + juce::String(b), learnedFeatures.bandEnergies[static_cast<size_t>(b)], nullptr);
        state.setProperty("learnedCentroid", learnedFeatures.centroidNorm, nullptr);
        state.setProperty("learnedFlatness", learnedFeatures.flatness, nullptr);
        state.setProperty("learnedTransient", learnedFeatures.transientRatio, nullptr);
        state.setProperty("learnedCorr", learnedFeatures.stereoCorrelation, nullptr);
        state.setProperty("learnedRms", learnedFeatures.rmsLinear, nullptr);
        state.setProperty("learnedFundHz", learnedFeatures.fundamentalHz, nullptr);
        state.setProperty("learnedMidiNote", learnedFeatures.midiNote, nullptr);
    }

    state.setProperty("amValid", activeAutoMasterProfile.valid, nullptr);
    if (activeAutoMasterProfile.valid)
    {
        state.setProperty("amContextValid", activeAutoMasterContextValid, nullptr);
        state.setProperty("amGenre", activeAutoMasterGenre, nullptr);
        state.setProperty("amIntent", activeAutoMasterIntent, nullptr);
        state.setProperty("amLufsTarget", activeAutoMasterLufsTarget, nullptr);
        state.setProperty("amInputTrimDb", activeAutoMasterProfile.inputTrimDb, nullptr);
        state.setProperty("amLrBalDb", activeAutoMasterProfile.lrBalanceDb, nullptr);
        state.setProperty("amSubDb", activeAutoMasterProfile.subTiltDb, nullptr);
        state.setProperty("amSubHz", activeAutoMasterProfile.subShelfFreqHz, nullptr);
        state.setProperty("amMudDb", activeAutoMasterProfile.mudCutDb, nullptr);
        state.setProperty("amMudHz", activeAutoMasterProfile.mudFreqHz, nullptr);
        state.setProperty("amPresDb", activeAutoMasterProfile.presenceDb, nullptr);
        state.setProperty("amPresHz", activeAutoMasterProfile.presenceFreqHz, nullptr);
        state.setProperty("amAirDb", activeAutoMasterProfile.airShelfDb, nullptr);
        state.setProperty("amMsWidth", activeAutoMasterProfile.midSideWidth, nullptr);
        state.setProperty("amBassMonoHz", activeAutoMasterProfile.bassMonoHz, nullptr);
        state.setProperty("amSubHpfHz", activeAutoMasterProfile.subRumbleHpfHz, nullptr);
        state.setProperty("amSideCutHz", activeAutoMasterProfile.sideLowCutHz, nullptr);
        state.setProperty("amTapeWarmth", activeAutoMasterProfile.analogTapeWarmth, nullptr);
        state.setProperty("amLowTh", activeAutoMasterProfile.mbLowThresh, nullptr);
        state.setProperty("amLowRatio", activeAutoMasterProfile.mbLowRatio, nullptr);
        state.setProperty("amMidTh", activeAutoMasterProfile.mbMidThresh, nullptr);
        state.setProperty("amMidRatio", activeAutoMasterProfile.mbMidRatio, nullptr);
        state.setProperty("amHiTh", activeAutoMasterProfile.mbHighThresh, nullptr);
        state.setProperty("amHiRatio", activeAutoMasterProfile.mbHighRatio, nullptr);
        state.setProperty("amLowMkDb", activeAutoMasterProfile.mbLowMakeupDb, nullptr);
        state.setProperty("amMidMkDb", activeAutoMasterProfile.mbMidMakeupDb, nullptr);
        state.setProperty("amHiMkDb", activeAutoMasterProfile.mbHighMakeupDb, nullptr);
        state.setProperty("amLimDriveDb", activeAutoMasterProfile.limiterDriveDb, nullptr);
        state.setProperty("amLimCeilDb", activeAutoMasterProfile.limiterCeilingDb, nullptr);
        state.setProperty("amLimRelMs", activeAutoMasterProfile.limiterReleaseMs, nullptr);
        state.setProperty("amLimKnee", activeAutoMasterProfile.limKneeRatio, nullptr);
        state.setProperty("amNasalDb", activeAutoMasterProfile.nasalCutDb, nullptr);
        state.setProperty("amNasalHz", activeAutoMasterProfile.nasalFreqHz, nullptr);
        state.setProperty("amBiteDb", activeAutoMasterProfile.harshBiteDb, nullptr);
        state.setProperty("amBiteHz", activeAutoMasterProfile.biteFreqHz, nullptr);
        state.setProperty("amCharacter", activeAutoMasterProfile.character, nullptr);
        state.setProperty("amLimChar", activeAutoMasterProfile.limiterCharIdx, nullptr);
        state.setProperty("amLufs", activeAutoMasterProfile.analyzedLufs, nullptr);
        state.setProperty("amPlr", activeAutoMasterProfile.analyzedPlr, nullptr);
        state.setProperty("amFrames", activeAutoMasterProfile.analyzedFrames, nullptr);
        state.setProperty("amSubPhase", activeAutoMasterProfile.subPhaseRisk, nullptr);
        state.setProperty("amTonalCode", activeAutoMasterProfile.tonalVerdictCode, nullptr);
    }
}

void AIAutoPanAudioProcessor::restoreMixPreferenceStoresFromTree(const juce::ValueTree& tree)
{
    std::vector<aiautopan::TrackMaskingRule> restoredRules;
    const auto rulesNode = tree.getChildWithName("TrackMaskingRules");
    if (rulesNode.isValid())
    {
        for (int i = 0; i < rulesNode.getNumChildren() && restoredRules.size() < 16; ++i)
        {
            const auto child = rulesNode.getChild(i);
            if (!child.hasType("Rule"))
                continue;
            aiautopan::TrackMaskingRule rule;
            rule.priorityTrackId = static_cast<uint64_t>(
                static_cast<int64_t>(child.getProperty("priorityTrackId", 0)));
            rule.yieldingTrackId = static_cast<uint64_t>(
                static_cast<int64_t>(child.getProperty("yieldingTrackId", 0)));
            rule.priorityTrackName = child.getProperty("priorityTrackName").toString().toStdString();
            rule.yieldingTrackName = child.getProperty("yieldingTrackName").toString().toStdString();
            rule.maxCutDb = static_cast<float>(child.getProperty("maxCutDb", 3.0f));
            rule.minFrequencyHz = static_cast<float>(child.getProperty("minFrequencyHz", 25.0f));
            rule.maxFrequencyHz = static_cast<float>(child.getProperty("maxFrequencyHz", 16000.0f));
            if (aiautopan::isValidTrackMaskingRule(rule))
                restoredRules.push_back(std::move(rule));
        }
    }
    {
        const std::lock_guard<std::mutex> rulesLock(trackMaskingRulesMutex);
        trackMaskingRules = std::move(restoredRules);
    }

    std::vector<DurableTrackProposalEdit> restoredTrackEdits;
    const auto trackEditsNode = tree.getChildWithName("DurableTrackProposalEdits");
    if (trackEditsNode.isValid())
    {
        const auto validRange = [](float value, float low, float high) {
            return std::isfinite(value) && value >= low && value <= high;
        };
        for (int i = 0; i < trackEditsNode.getNumChildren()
             && restoredTrackEdits.size() < static_cast<size_t>(aiautopan::kMaxMixTracks); ++i)
        {
            const auto child = trackEditsNode.getChild(i);
            if (!child.hasType("Edit"))
                continue;
            DurableTrackProposalEdit edit;
            edit.targetInstanceId = static_cast<uint64_t>(
                static_cast<int64_t>(child.getProperty("targetInstanceId", 0)));
            edit.trackName = child.getProperty("trackName").toString().toStdString();
            edit.profile = static_cast<int>(child.getProperty("profile", -1));
            edit.strengthPct = static_cast<int>(child.getProperty("strengthPct", -1));
            edit.included = static_cast<int>(child.getProperty("included", -1));
            edit.hasSectionTransition = static_cast<bool>(child.getProperty("hasSectionTransition", false));
            edit.sectionTransitionMs = static_cast<float>(child.getProperty("sectionTransitionMs", -1.0f));
            if (edit.trackName.size() > 256 || (edit.targetInstanceId == 0 && edit.trackName.empty())
                || edit.profile < -1 || edit.profile > 2
                || edit.strengthPct < -1 || edit.strengthPct > 100
                || edit.included < -1 || edit.included > 1
                || (edit.hasSectionTransition
                    && !(edit.sectionTransitionMs == -1.0f
                         || validRange(edit.sectionTransitionMs, 50.0f, 3000.0f))))
                continue;

            for (int sectionIndex = 0; sectionIndex < child.getNumChildren(); ++sectionIndex)
            {
                const auto sectionNode = child.getChild(sectionIndex);
                if (!sectionNode.hasType("Section"))
                    continue;
                const int section = static_cast<int>(sectionNode.getProperty("index", -1));
                if (section < 0 || section >= static_cast<int>(edit.hasSectionSettings.size()))
                    continue;
                auto& settings = edit.sectionSettings[static_cast<size_t>(section)];
                settings.gainDb = static_cast<float>(sectionNode.getProperty("gainDb", 0.0f));
                settings.depth = static_cast<float>(sectionNode.getProperty("depth", 0.0f));
                settings.width = static_cast<float>(sectionNode.getProperty("width", 0.0f));
                settings.compThresholdDb = static_cast<float>(sectionNode.getProperty("compThresholdDb", 0.0f));
                settings.tailScale = static_cast<float>(sectionNode.getProperty("tailScale", 1.0f));
                bool valid = validRange(settings.gainDb, -4.0f, 4.0f)
                    && validRange(settings.depth, -0.5f, 0.5f)
                    && validRange(settings.width, -0.5f, 0.5f)
                    && validRange(settings.compThresholdDb, -6.0f, 6.0f)
                    && validRange(settings.tailScale, 0.5f, 1.4f);
                for (size_t band = 0; band < settings.eqDb.size(); ++band)
                {
                    settings.eqDb[band] = static_cast<float>(
                        sectionNode.getProperty("eq" + juce::String(static_cast<int>(band)), 0.0f));
                    valid = valid && validRange(settings.eqDb[band], -6.0f, 6.0f);
                }
                if (valid)
                    edit.hasSectionSettings[static_cast<size_t>(section)] = true;
            }
            if (std::none_of(restoredTrackEdits.begin(), restoredTrackEdits.end(),
                    [&edit](const auto& existing) {
                        return edit.targetInstanceId != 0
                            && existing.targetInstanceId == edit.targetInstanceId;
                    }))
                restoredTrackEdits.push_back(std::move(edit));
        }
    }
    {
        const std::lock_guard<std::mutex> editsLock(durableTrackProposalEditsMutex);
        durableTrackProposalEdits = std::move(restoredTrackEdits);
    }
}

void AIAutoPanAudioProcessor::restoreSolvedMixStateFromTree(const juce::ValueTree& tree)
{
    {
        constexpr int64_t maxStoredDecisions = 1000000;
        const std::lock_guard<std::mutex> feedbackLock(proposalFeedbackMutex);
        for (size_t i = 0; i < proposalFeedbackAccepted.size(); ++i)
        {
            const auto suffix = juce::String(static_cast<int>(i));
            proposalFeedbackAccepted[i] = static_cast<uint64_t>(std::clamp<int64_t>(
                static_cast<int64_t>(tree.getProperty("proposalFeedbackAccepted_" + suffix, 0)),
                0, maxStoredDecisions));
            proposalFeedbackRejected[i] = static_cast<uint64_t>(std::clamp<int64_t>(
                static_cast<int64_t>(tree.getProperty("proposalFeedbackRejected_" + suffix, 0)),
                0, maxStoredDecisions));
            proposalFeedbackReviews[i] = static_cast<uint64_t>(std::clamp<int64_t>(
                static_cast<int64_t>(tree.getProperty("proposalFeedbackReviews_" + suffix, 0)),
                0, maxStoredDecisions));
            proposalFeedbackRoleMask[i] = static_cast<uint32_t>(std::clamp<int64_t>(
                static_cast<int64_t>(tree.getProperty("proposalFeedbackRoleMask_" + suffix, 0)),
                0, (1 << static_cast<int>(aiautopan::ProposalRoleGroup::Count)) - 1));
            autoMixPreferencePre[i] = static_cast<uint64_t>(std::clamp<int64_t>(
                static_cast<int64_t>(tree.getProperty("autoMixPreferencePre_" + suffix, 0)),
                0, maxStoredDecisions));
            autoMixPreferencePost[i] = static_cast<uint64_t>(std::clamp<int64_t>(
                static_cast<int64_t>(tree.getProperty("autoMixPreferencePost_" + suffix, 0)),
                0, maxStoredDecisions));
        }
        for (size_t i = 0; i < autoMasterCharacterWins.size(); ++i)
        {
            const auto suffix = juce::String(static_cast<int>(i));
            autoMasterCharacterWins[i] = static_cast<uint64_t>(std::clamp<int64_t>(
                static_cast<int64_t>(tree.getProperty("autoMasterPreferenceWins_" + suffix, 0)),
                0, maxStoredDecisions));
            autoMasterCharacterLosses[i] = static_cast<uint64_t>(std::clamp<int64_t>(
                static_cast<int64_t>(tree.getProperty("autoMasterPreferenceLosses_" + suffix, 0)),
                0, maxStoredDecisions));
        }

        proposalFeatureFeedback.fill(ProposalFeedbackCell{});
        const auto featureNode = tree.getChildWithName("ProposalFeatureFeedback");
        if (featureNode.isValid())
        {
            for (size_t i = 0; i < proposalFeatureFeedback.size(); ++i)
            {
                const auto suffix = juce::String(static_cast<int>(i));
                auto& cell = proposalFeatureFeedback[i];
                cell.accepted = static_cast<uint64_t>(std::clamp<int64_t>(
                    static_cast<int64_t>(featureNode.getProperty("accepted_" + suffix, 0)),
                    0, maxStoredDecisions));
                cell.rejected = static_cast<uint64_t>(std::clamp<int64_t>(
                    static_cast<int64_t>(featureNode.getProperty("rejected_" + suffix, 0)),
                    0, maxStoredDecisions));
                cell.completedReviews = static_cast<uint64_t>(std::clamp<int64_t>(
                    static_cast<int64_t>(featureNode.getProperty("reviews_" + suffix, 0)),
                    0, maxStoredDecisions));
            }
        }
    }

    if (tree.hasProperty("customTrackName"))
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        trackName = tree.getProperty("customTrackName").toString();
    }
    if (tree.hasProperty("lockedTargetPan"))
        atomicTargetPan.store(static_cast<float>(tree.getProperty("lockedTargetPan")), std::memory_order_relaxed);
    if (tree.hasProperty("hasMasterDirectedGain"))
        hasMasterDirectedGain = static_cast<bool>(tree.getProperty("hasMasterDirectedGain"));
    if (tree.hasProperty("masterDirectedGainDb"))
        masterDirectedGainDb = static_cast<float>(tree.getProperty("masterDirectedGainDb"));
    if (tree.hasProperty("hasMasterDirectedEqComp"))
        hasMasterDirectedEqComp = static_cast<bool>(tree.getProperty("hasMasterDirectedEqComp"));
    if (tree.hasProperty("hasMasterDirectedEqOnly"))
        hasMasterDirectedEqOnly = static_cast<bool>(tree.getProperty("hasMasterDirectedEqOnly"));
    hasMasterDirectedCompOnly = static_cast<bool>(tree.getProperty("hasMasterDirectedCompOnly", false));
    if (tree.hasProperty("hasMasterDirectedUnmask24"))
        hasMasterDirectedUnmask24 = static_cast<bool>(tree.getProperty("hasMasterDirectedUnmask24"));
    activeAutoMasterContextValid = false;
    if (tree.hasProperty("amValid"))
    {
        activeAutoMasterProfile.valid = static_cast<bool>(tree.getProperty("amValid"));
        activeAutoMasterContextValid = tree.hasProperty("amContextValid")
            && static_cast<bool>(tree.getProperty("amContextValid"))
            && tree.hasProperty("amGenre") && tree.hasProperty("amIntent")
            && tree.hasProperty("amLufsTarget");
        if (activeAutoMasterProfile.valid)
        {
            if (activeAutoMasterContextValid)
            {
                activeAutoMasterGenre = std::clamp(
                    static_cast<int>(tree.getProperty("amGenre")), 0,
                    static_cast<int>(aiautopan::GenreProfile::Count) - 1);
                activeAutoMasterIntent = std::clamp(static_cast<int>(tree.getProperty("amIntent")), 0, 5);
                activeAutoMasterLufsTarget = std::clamp(
                    static_cast<int>(tree.getProperty("amLufsTarget")), 0,
                    static_cast<int>(aiautopan::LoudnessTarget::Count) - 1);
            }
            if (tree.hasProperty("amInputTrimDb")) activeAutoMasterProfile.inputTrimDb = static_cast<float>(tree.getProperty("amInputTrimDb"));
            if (tree.hasProperty("amLrBalDb"))     activeAutoMasterProfile.lrBalanceDb = static_cast<float>(tree.getProperty("amLrBalDb"));
            if (tree.hasProperty("amSubDb"))       activeAutoMasterProfile.subTiltDb = static_cast<float>(tree.getProperty("amSubDb"));
            if (tree.hasProperty("amSubHz"))       activeAutoMasterProfile.subShelfFreqHz = static_cast<float>(tree.getProperty("amSubHz"));
            if (tree.hasProperty("amMudDb"))      activeAutoMasterProfile.mudCutDb = static_cast<float>(tree.getProperty("amMudDb"));
            if (tree.hasProperty("amMudHz"))      activeAutoMasterProfile.mudFreqHz = static_cast<float>(tree.getProperty("amMudHz"));
            if (tree.hasProperty("amPresDb"))     activeAutoMasterProfile.presenceDb = static_cast<float>(tree.getProperty("amPresDb"));
            if (tree.hasProperty("amPresHz"))     activeAutoMasterProfile.presenceFreqHz = static_cast<float>(tree.getProperty("amPresHz"));
            if (tree.hasProperty("amAirDb"))      activeAutoMasterProfile.airShelfDb = static_cast<float>(tree.getProperty("amAirDb"));
            if (tree.hasProperty("amMsWidth"))    activeAutoMasterProfile.midSideWidth = static_cast<float>(tree.getProperty("amMsWidth"));
            if (tree.hasProperty("amBassMonoHz")) activeAutoMasterProfile.bassMonoHz = static_cast<float>(tree.getProperty("amBassMonoHz"));
            if (tree.hasProperty("amSubHpfHz"))   activeAutoMasterProfile.subRumbleHpfHz = static_cast<float>(tree.getProperty("amSubHpfHz"));
            if (tree.hasProperty("amSideCutHz"))  activeAutoMasterProfile.sideLowCutHz = static_cast<float>(tree.getProperty("amSideCutHz"));
            if (tree.hasProperty("amTapeWarmth")) activeAutoMasterProfile.analogTapeWarmth = static_cast<float>(tree.getProperty("amTapeWarmth"));
            if (tree.hasProperty("amLowTh"))      activeAutoMasterProfile.mbLowThresh = static_cast<float>(tree.getProperty("amLowTh"));
            if (tree.hasProperty("amLowRatio"))   activeAutoMasterProfile.mbLowRatio = static_cast<float>(tree.getProperty("amLowRatio"));
            if (tree.hasProperty("amMidTh"))      activeAutoMasterProfile.mbMidThresh = static_cast<float>(tree.getProperty("amMidTh"));
            if (tree.hasProperty("amMidRatio"))   activeAutoMasterProfile.mbMidRatio = static_cast<float>(tree.getProperty("amMidRatio"));
            if (tree.hasProperty("amHiTh"))       activeAutoMasterProfile.mbHighThresh = static_cast<float>(tree.getProperty("amHiTh"));
            if (tree.hasProperty("amHiRatio"))    activeAutoMasterProfile.mbHighRatio = static_cast<float>(tree.getProperty("amHiRatio"));
            if (tree.hasProperty("amLowMkDb"))    activeAutoMasterProfile.mbLowMakeupDb = static_cast<float>(tree.getProperty("amLowMkDb"));
            if (tree.hasProperty("amMidMkDb"))    activeAutoMasterProfile.mbMidMakeupDb = static_cast<float>(tree.getProperty("amMidMkDb"));
            if (tree.hasProperty("amHiMkDb"))     activeAutoMasterProfile.mbHighMakeupDb = static_cast<float>(tree.getProperty("amHiMkDb"));
            if (tree.hasProperty("amLimDriveDb")) activeAutoMasterProfile.limiterDriveDb = static_cast<float>(tree.getProperty("amLimDriveDb"));
            if (tree.hasProperty("amLimCeilDb"))  activeAutoMasterProfile.limiterCeilingDb = static_cast<float>(tree.getProperty("amLimCeilDb"));
            if (tree.hasProperty("amLimRelMs"))   activeAutoMasterProfile.limiterReleaseMs = static_cast<float>(tree.getProperty("amLimRelMs"));
            if (tree.hasProperty("amLimKnee"))    activeAutoMasterProfile.limKneeRatio = static_cast<float>(tree.getProperty("amLimKnee"));
            if (tree.hasProperty("amNasalDb"))    activeAutoMasterProfile.nasalCutDb = static_cast<float>(tree.getProperty("amNasalDb"));
            if (tree.hasProperty("amNasalHz"))    activeAutoMasterProfile.nasalFreqHz = static_cast<float>(tree.getProperty("amNasalHz"));
            if (tree.hasProperty("amBiteDb"))     activeAutoMasterProfile.harshBiteDb = static_cast<float>(tree.getProperty("amBiteDb"));
            if (tree.hasProperty("amBiteHz"))     activeAutoMasterProfile.biteFreqHz = static_cast<float>(tree.getProperty("amBiteHz"));
            if (tree.hasProperty("amCharacter"))  activeAutoMasterProfile.character = static_cast<int>(tree.getProperty("amCharacter"));
            if (tree.hasProperty("amLimChar"))    activeAutoMasterProfile.limiterCharIdx = static_cast<int>(tree.getProperty("amLimChar"));
            if (tree.hasProperty("amLufs"))       activeAutoMasterProfile.analyzedLufs = static_cast<float>(tree.getProperty("amLufs"));
            if (tree.hasProperty("amPlr"))        activeAutoMasterProfile.analyzedPlr = static_cast<float>(tree.getProperty("amPlr"));
            if (tree.hasProperty("amFrames"))     activeAutoMasterProfile.analyzedFrames = static_cast<int>(tree.getProperty("amFrames"));
            if (tree.hasProperty("amSubPhase"))   activeAutoMasterProfile.subPhaseRisk = static_cast<bool>(tree.getProperty("amSubPhase"));
            if (tree.hasProperty("amTonalCode"))  activeAutoMasterProfile.tonalVerdictCode = static_cast<int>(tree.getProperty("amTonalCode"));
        }
        if (!aiautopan::isSafeAutoMasterProfile(activeAutoMasterProfile))
        {
            wholeSongProposalSafetyError.store(true, std::memory_order_relaxed);
            activeAutoMasterProfile.valid = false;
        }
        pushAutoMasterProfileToAtomics(activeAutoMasterProfile);
    }
    hasMasterSeparatedMasking24 = static_cast<bool>(tree.getProperty("hasMasterSeparatedMasking24", false));
    for (size_t b24 = 0; b24 < static_cast<size_t>(aiautopan::kNumBands24); ++b24)
    {
        const auto k24 = "savedUnmask24_" + juce::String(b24);
        if (tree.hasProperty(k24))
        {
            masterDirectedUnmask24Db[b24] = static_cast<float>(tree.getProperty(k24));
            atomicUnmask24Db[b24].store(masterDirectedUnmask24Db[b24], std::memory_order_relaxed);
        }
        masterDirectedMasking24Db[b24] = static_cast<float>(
            tree.getProperty("savedMasking24_" + juce::String(b24), 0.0f));
        atomicMasking24Db[b24].store(masterDirectedMasking24Db[b24], std::memory_order_relaxed);
    }
    atomicSeparatedMasking24.store(hasMasterSeparatedMasking24, std::memory_order_relaxed);
    if (tree.hasProperty("hasMasterDirectedHpf"))
        hasMasterDirectedHpf = static_cast<bool>(tree.getProperty("hasMasterDirectedHpf"));
    if (tree.hasProperty("masterDirectedHpfHz"))
        masterDirectedHpfHz = static_cast<float>(tree.getProperty("masterDirectedHpfHz"));
    if (tree.hasProperty("hasMasterDirectedPhase"))
        hasMasterDirectedPhase = static_cast<bool>(tree.getProperty("hasMasterDirectedPhase"));
    if (tree.hasProperty("masterDirectedPhaseInvert"))
        masterDirectedPhaseInvert = static_cast<bool>(tree.getProperty("masterDirectedPhaseInvert"));
    if (tree.hasProperty("masterDirectedPhaseDelayMs"))
        masterDirectedPhaseDelayMs = static_cast<float>(tree.getProperty("masterDirectedPhaseDelayMs"));
    if (tree.hasProperty("autoMixAbPreMatchGainDb"))
        autoMixAbPreMatchGainDb = static_cast<float>(tree.getProperty("autoMixAbPreMatchGainDb"));
    if (tree.hasProperty("savedTargetWidth"))
        atomicTargetWidth.store(static_cast<float>(tree.getProperty("savedTargetWidth")), std::memory_order_relaxed);
    if (tree.hasProperty("savedTargetDepth"))
        atomicTargetDepth.store(static_cast<float>(tree.getProperty("savedTargetDepth")), std::memory_order_relaxed);
    if (tree.hasProperty("savedAutoGainDb"))
        atomicAutoGainDb.store(static_cast<float>(tree.getProperty("savedAutoGainDb")), std::memory_order_relaxed);
    if (tree.hasProperty("savedAutoHpfHz"))
        atomicAutoHpfHz.store(static_cast<float>(tree.getProperty("savedAutoHpfHz")), std::memory_order_relaxed);

    for (size_t b = 0; b < 4; ++b)
    {
        const auto key = "savedUnmaskEq4_" + juce::String(b);
        if (tree.hasProperty(key))
            atomicUnmaskEq4Db[b].store(static_cast<float>(tree.getProperty(key)), std::memory_order_relaxed);
    }
    for (size_t k = 0; k < 6; ++k)
    {
        const auto key = "savedAiEq6_" + juce::String(k);
        if (tree.hasProperty(key))
        {
            const float v = static_cast<float>(tree.getProperty(key));
            atomicAiEq6Db[k].store(v, std::memory_order_relaxed);
            masterDirectedEq6Db[k] = v;
        }
    }
    {
        const std::lock_guard<std::mutex> sectionLock(sectionTrimMutex);
        bool invalidTrim = false;
        const auto readTrim = [&tree, &invalidTrim](const juce::String& key, float previous,
                                                    float minimum, float maximum, float fallback) {
            if (!tree.hasProperty(key))
                return previous;
            const auto text = tree.getProperty(key).toString().trim().toStdString();
            float value = 0.0f;
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
            if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || !std::isfinite(value))
            {
                invalidTrim = true;
                return fallback;
            }
            if (value < minimum || value > maximum)
                invalidTrim = true;
            return std::clamp(value, minimum, maximum);
        };
        for (size_t k = 0; k < 6; ++k)
        {
            const auto uKey = "userEq6Off_" + juce::String(k);
            atomicUserEq6OffsetDb[k].store(readTrim(uKey, atomicUserEq6OffsetDb[k].load(std::memory_order_relaxed),
                                                    -6.0f, 6.0f, 0.0f), std::memory_order_relaxed);
        }
        for (size_t sec = 0; sec < 3; ++sec)
        {
            for (size_t k = 0; k < 6; ++k)
            {
                const auto sKey = "secTrim_" + juce::String(sec) + "_eq_" + juce::String(k);
                sectionTrimSlots[sec].eq6Db[k] = readTrim(sKey, sectionTrimSlots[sec].eq6Db[k], -6.0f, 6.0f, 0.0f);
            }
            const auto gKey = "secTrim_" + juce::String(sec) + "_gain";
            sectionTrimSlots[sec].gainTrimDb = readTrim(gKey, sectionTrimSlots[sec].gainTrimDb, -4.0f, 4.0f, 0.0f);
            const auto dKey = "secTrim_" + juce::String(sec) + "_depth";
            sectionTrimSlots[sec].depthTrim = readTrim(dKey, sectionTrimSlots[sec].depthTrim, -1.0f, 1.0f, 0.0f);
            const auto wKey = "secTrim_" + juce::String(sec) + "_width";
            sectionTrimSlots[sec].widthTrim = readTrim(wKey, sectionTrimSlots[sec].widthTrim, -1.0f, 1.0f, 0.0f);
            const auto pKey = "secTrim_" + juce::String(sec) + "_pan";
            sectionTrimSlots[sec].panTrim = readTrim(pKey, sectionTrimSlots[sec].panTrim, -1.0f, 1.0f, 0.0f);
            const auto cKey = "secTrim_" + juce::String(sec) + "_comp";
            const auto tKey = "secTrim_" + juce::String(sec) + "_tail";
            sectionTrimSlots[sec].compThreshTrimDb = readTrim(cKey, 0.0f, -6.0f, 6.0f, 0.0f);
            sectionTrimSlots[sec].tailScale = readTrim(tKey, 1.0f, 0.5f, 1.4f, 1.0f);
        }
        invalidSectionTrimState.store(invalidTrim, std::memory_order_relaxed);
    }
    refreshSectionRenderTrims();

    if (tree.hasProperty("savedAiCompThresh"))
    {
        masterDirectedCompThreshDb = static_cast<float>(tree.getProperty("savedAiCompThresh"));
        atomicAiCompThreshDb.store(masterDirectedCompThreshDb, std::memory_order_relaxed);
    }
    if (tree.hasProperty("savedAiCompRatio"))
    {
        masterDirectedCompRatio = static_cast<float>(tree.getProperty("savedAiCompRatio"));
        atomicAiCompRatio.store(masterDirectedCompRatio, std::memory_order_relaxed);
    }
    if (tree.hasProperty("savedAiCompAttack"))
    {
        masterDirectedCompAttackMs = static_cast<float>(tree.getProperty("savedAiCompAttack"));
        atomicAiCompAttackMs.store(masterDirectedCompAttackMs, std::memory_order_relaxed);
    }
    if (tree.hasProperty("savedAiCompRelease"))
    {
        masterDirectedCompReleaseMs = static_cast<float>(tree.getProperty("savedAiCompRelease"));
        atomicAiCompReleaseMs.store(masterDirectedCompReleaseMs, std::memory_order_relaxed);
    }
    if (tree.hasProperty("savedAiCompMakeup"))
    {
        masterDirectedCompMakeupDb = static_cast<float>(tree.getProperty("savedAiCompMakeup"));
        atomicAiCompMakeupDb.store(masterDirectedCompMakeupDb, std::memory_order_relaxed);
    }
    if (tree.hasProperty("savedAiCompMix"))
    {
        masterDirectedCompMix = static_cast<float>(tree.getProperty("savedAiCompMix"));
        atomicAiCompMix.store(masterDirectedCompMix, std::memory_order_relaxed);
    }

    learnedLocked = static_cast<bool>(tree.getProperty("learnedLocked", false));
    if (learnedLocked)
    {
        for (int b = 0; b < aiautopan::kNumFreqBands; ++b)
            learnedFeatures.bandEnergies[static_cast<size_t>(b)] = static_cast<float>(tree.getProperty("learnedBand_" + juce::String(b), 0.1f));
        learnedFeatures.centroidNorm = static_cast<float>(tree.getProperty("learnedCentroid", 0.5f));
        learnedFeatures.flatness = static_cast<float>(tree.getProperty("learnedFlatness", 0.2f));
        learnedFeatures.transientRatio = static_cast<float>(tree.getProperty("learnedTransient", 0.2f));
        learnedFeatures.stereoCorrelation = static_cast<float>(tree.getProperty("learnedCorr", 0.8f));
        learnedFeatures.rmsLinear = static_cast<float>(tree.getProperty("learnedRms", 0.15f));
        learnedFeatures.rmsDb = 20.0f * std::log10(std::max(learnedFeatures.rmsLinear, 1e-6f));
        learnedFeatures.fundamentalHz = static_cast<float>(tree.getProperty("learnedFundHz", 0.0f));
        learnedFeatures.midiNote = static_cast<int>(tree.getProperty("learnedMidiNote", -1));
        learnedFeatures.isActive = true;
    }
}

void AIAutoPanAudioProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();
    appendSolvedMixStateToTree(state);
    {
        const auto timeline = getSectionTimeline();
        juce::ValueTree timelineTree("SectionTimeline");
        timelineTree.setProperty("enabled", timeline.enabled, nullptr);
        for (uint32_t i = 0; i < timeline.count; ++i)
        {
            juce::ValueTree entry("Section");
            entry.setProperty("startPpq", timeline.sections[i].startPpq, nullptr);
            entry.setProperty("endPpq", timeline.sections[i].endPpq, nullptr);
            entry.setProperty("scene", timeline.sections[i].scene, nullptr);
            entry.setProperty("lufsOffsetDb", timeline.sections[i].lufsOffsetDb, nullptr);
            timelineTree.addChild(entry, -1, nullptr);
        }
        for (int i = state.getNumChildren() - 1; i >= 0; --i)
            if (state.getChild(i).hasType("SectionTimeline"))
                state.removeChild(i, nullptr);
        state.addChild(timelineTree, -1, nullptr);
    }
    {
        std::shared_ptr<const SectionRenderSnapshot> snapshot;
        {
            const std::lock_guard<std::mutex> lock(sectionRenderPublishMutex);
            snapshot = currentSectionRenderSnapshot;
        }
        for (int i = state.getNumChildren() - 1; i >= 0; --i)
            if (state.getChild(i).hasType("SectionRenderBase"))
                state.removeChild(i, nullptr);
        if (snapshot != nullptr)
        {
            juce::ValueTree baseTree("SectionRenderBase");
            const auto& base = snapshot->base;
            for (size_t i = 0; i < base.eq.size(); ++i)
            {
                baseTree.setProperty("eq" + juce::String(static_cast<int>(i)), base.eq[i], nullptr);
                baseTree.setProperty("userEq" + juce::String(static_cast<int>(i)), base.userEq[i], nullptr);
            }
            baseTree.setProperty("threshold", base.compressorThreshold, nullptr);
            baseTree.setProperty("width", base.width, nullptr);
            baseTree.setProperty("depth", base.depth, nullptr);
            baseTree.setProperty("gain", base.gainDb, nullptr);
            baseTree.setProperty("rider", base.vocalRiderDb, nullptr);
            baseTree.setProperty("delay", base.delayMix, nullptr);
            baseTree.setProperty("reverb", base.reverbMix, nullptr);
            baseTree.setProperty("preGain", base.preMatchGainDb, nullptr);
            baseTree.setProperty("master", base.master ? 1 : 0, nullptr);
            baseTree.setProperty("showPre", base.showPreMix ? 1 : 0, nullptr);
            baseTree.setProperty("fallback", snapshot->fallbackScene, nullptr);
            state.addChild(baseTree, -1, nullptr);
        }
    }
    state.setProperty("blockIncomingMasterDirectives", blocksIncomingMasterDirectives(), nullptr);
    state.setProperty("directiveTargetLimitPreset", getDirectiveTargetLimitPreset(), nullptr);
    state.setProperty("directiveTargetExclusions", static_cast<int>(getDirectiveTargetExclusions()), nullptr);
    state.setProperty("samplePeakGuardPreset", getSamplePeakGuardPreset(), nullptr);
    state.setProperty("truePeakLimiterPreset", getTruePeakLimiterPreset(), nullptr);
    {
        uint32_t exclMask = 0u;
        for (size_t b = 0; b < surgicalExcludedBands.size(); ++b)
            if (surgicalExcludedBands[b])
                exclMask |= (uint32_t { 1 } << static_cast<uint32_t>(b));
        state.setProperty("surgicalExcludedMask", static_cast<int>(exclMask), nullptr);
    }
    state.setProperty("refMorphB01", atomicRefMorphB01.load(std::memory_order_relaxed), nullptr);
    state.setProperty("keyTempoPinned", keyTempoPinned.load(std::memory_order_relaxed), nullptr);
    state.setProperty("pinnedBpm", pinnedBpm.load(std::memory_order_relaxed), nullptr);
    state.setProperty("pinnedKeyRoot", pinnedKeyRoot.load(std::memory_order_relaxed), nullptr);
    {
        const std::lock_guard<std::mutex> lock(customOnnxMutex);
        state.setProperty("customNeuralStemModelPath", customNeuralStemModelPath, nullptr);
        state.setProperty("customRoleClassifierModelPath", customRoleClassifierModelPath, nullptr);
        state.setProperty("customMixRegressorModelPath", customMixRegressorModelPath, nullptr);
        state.setProperty("batchOutDir", batchExportPrefs.lastOutputDir, nullptr);
        state.setProperty("batchFmtId", batchExportPrefs.formatId, nullptr);
        state.setProperty("batchStems", batchExportPrefs.exportStems, nullptr);
        state.setProperty("batchVars", batchExportPrefs.exportVariants, nullptr);
        state.setProperty("batchTail", batchExportPrefs.tailPadding, nullptr);
        state.setProperty("batchCodec", batchExportPrefs.codecPreview, nullptr);
        state.setProperty("batchJson", batchExportPrefs.exportJson, nullptr);
    }
    {
        for (int i = state.getNumChildren() - 1; i >= 0; --i)
            if (state.getChild(i).hasType("MixSnapshotBank"))
                state.removeChild(i, nullptr);
        juce::ValueTree snapTree("MixSnapshotBank");
        for (size_t s = 0; s < aiautopan::MixSnapshotBank::kNumSlots; ++s)
        {
            if (!mixSnapshotBank.hasSlot(s))
                continue;
            const auto* slotPtr = mixSnapshotBank.getSlot(s);
            if (slotPtr == nullptr)
                continue;
            juce::ValueTree slotTree("Slot");
            slotTree.setProperty("idx", static_cast<int>(s), nullptr);
            slotTree.setProperty("label", juce::String(slotPtr->label), nullptr);
            for (const auto& d : slotPtr->directives)
            {
                juce::ValueTree dTree("Dir");
                dTree.setProperty("id", static_cast<juce::int64>(d.targetInstanceId), nullptr);
                dTree.setProperty("pan", d.assignedPan, nullptr);
                dTree.setProperty("gain", d.assignedGainDb, nullptr);
                dTree.setProperty("width", d.widthAmount, nullptr);
                dTree.setProperty("depth", d.depthAmount, nullptr);
                dTree.setProperty("thresh", d.assignedCompThreshDb, nullptr);
                dTree.setProperty("ratio", d.assignedCompRatio, nullptr);
                for (int b = 0; b < 6; ++b)
                    dTree.setProperty("eq" + juce::String(b), d.assignedEq6Db[b], nullptr);
                slotTree.addChild(dTree, -1, nullptr);
            }
            snapTree.addChild(slotTree, -1, nullptr);
        }
        state.addChild(snapTree, -1, nullptr);
    }
    const auto pinSnapshot = liveTargetPins.snapshot();
    state.setProperty("liveTargetPins", static_cast<int>(pinSnapshot.mask), nullptr);
    const auto& pinned = pinSnapshot.targets;
    state.setProperty("pinnedGainDb", pinned.gainDb, nullptr);
    state.setProperty("pinnedPan", pinned.pan, nullptr);
    for (size_t i = 0; i < pinned.eq.size(); ++i)
    {
        state.setProperty("pinnedEq" + juce::String(static_cast<int>(i)), pinned.eq[i], nullptr);
        state.setProperty("pinnedComp" + juce::String(static_cast<int>(i)), pinned.compressor[i], nullptr);
    }

    if (auto xml = state.createXml())
        copyXmlToBinary(*xml, destData);
}

void AIAutoPanAudioProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    const std::lock_guard<std::mutex> restoreLock(sectionRestoreMutex);
    stopCodecAudition();
    codecAuditionAbort.store(true, std::memory_order_relaxed);
    struct PreviewRestoreGuard
    {
        aiautopan::MasterPreviewLifecycle& lifecycle;
        explicit PreviewRestoreGuard(aiautopan::MasterPreviewLifecycle& state) : lifecycle(state)
        {
            lifecycle.beginRestore();
        }
        ~PreviewRestoreGuard()
        {
            lifecycle.endRestore();
        }
    } previewRestoreGuard(masterPreviewLifecycle);
    ScopedGlobalSuppress suppress(*this, true);
    gsResync.store(true);
    if (auto xml = getXmlFromBinary(data, sizeInBytes))
    {
        if (xml->hasTagName(apvts.state.getType()))
        {
            struct SectionRestoreGuard
            {
                std::mutex& mutex;
                std::atomic<uint64_t>& revision;
                SectionRestoreGuard(std::mutex& m, std::atomic<uint64_t>& r) : mutex(m), revision(r)
                {
                    const std::lock_guard<std::mutex> lock(mutex);
                    revision.fetch_add(1, std::memory_order_release);
                }
                ~SectionRestoreGuard()
                {
                    const std::lock_guard<std::mutex> lock(mutex);
                    revision.fetch_add(1, std::memory_order_release);
                }
            } sectionRestoreGuard(sectionRenderPublishMutex, sectionRestoreRevision);
            clearProposalUndoGuard();
            liveAbLoudness.clear();
            auto tree = juce::ValueTree::fromXml(*xml);
            migrateLegacyMixStyleInTree(tree);
            {
                aiautopan::SectionTimeline restored;
                const auto timelineTree = tree.getChildWithName("SectionTimeline");
                if (timelineTree.isValid())
                {
                    const auto parseNumber = [](const juce::var& value, auto& out) {
                        const auto text = value.toString().trim().toStdString();
                        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), out);
                        return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
                    };
                    int enabled = 0;
                    const bool enabledValid = timelineTree.hasProperty("enabled")
                        && parseNumber(timelineTree.getProperty("enabled"), enabled)
                        && (enabled == 0 || enabled == 1);
                    restored.enabled = enabled == 1;
                    const int count = timelineTree.getNumChildren();
                    if (enabledValid && count <= static_cast<int>(aiautopan::kMaxTimelineSections))
                    {
                        restored.count = static_cast<uint32_t>(count);
                        for (int i = 0; i < count; ++i)
                        {
                            const auto entry = timelineTree.getChild(i);
                            if (!entry.hasType("Section") || !entry.hasProperty("startPpq")
                                || !entry.hasProperty("endPpq") || !entry.hasProperty("scene"))
                            {
                                restored.count = static_cast<uint32_t>(aiautopan::kMaxTimelineSections + 1);
                                break;
                            }
                            auto& section = restored.sections[static_cast<size_t>(i)];
                            if (!parseNumber(entry.getProperty("startPpq"), section.startPpq)
                                || !parseNumber(entry.getProperty("endPpq"), section.endPpq)
                                || !parseNumber(entry.getProperty("scene"), section.scene))
                            {
                                restored.count = static_cast<uint32_t>(aiautopan::kMaxTimelineSections + 1);
                                break;
                            }
                            if (entry.hasProperty("lufsOffsetDb"))
                            {
                                float off = 0.0f;
                                if (parseNumber(entry.getProperty("lufsOffsetDb"), off) && std::isfinite(off))
                                    section.lufsOffsetDb = std::clamp(off, -6.0f, 3.0f);
                            }
                        }
                    }
                    else
                        restored.count = static_cast<uint32_t>(aiautopan::kMaxTimelineSections + 1);
                }
                const bool validTimeline = aiautopan::isValidSectionTimeline(restored);
                invalidSectionTimelineState.store(!validTimeline, std::memory_order_relaxed);
                if (!validTimeline)
                    restored = {};
                std::lock_guard<std::mutex> lk(sectionTimelineMutex);
                sectionTimeline = restored;
            }
            blockIncomingMasterDirectives.store(
                static_cast<bool>(tree.getProperty("blockIncomingMasterDirectives", false)),
                std::memory_order_relaxed);
            directiveTargetLimitPreset.store(
                std::clamp(static_cast<int>(tree.getProperty("directiveTargetLimitPreset", 0)), 0, 2),
                std::memory_order_relaxed);
            directiveTargetExclusions.store(
                static_cast<uint8_t>(static_cast<int>(tree.getProperty("directiveTargetExclusions", 0))
                                     & aiautopan::allDirectiveTargetExclusions),
                std::memory_order_relaxed);
            samplePeakGuardPreset.store(
                std::clamp(static_cast<int>(tree.getProperty("samplePeakGuardPreset", 0)), 0, 3),
                std::memory_order_relaxed);
            truePeakLimiterPreset.store(
                std::clamp(static_cast<int>(tree.getProperty("truePeakLimiterPreset", 0)), 0, 3),
                std::memory_order_relaxed);
            {
                const uint32_t exclMask = static_cast<uint32_t>(static_cast<int>(tree.getProperty("surgicalExcludedMask", 0)));
                for (size_t b = 0; b < surgicalExcludedBands.size(); ++b)
                    surgicalExcludedBands[b] = (exclMask & (uint32_t { 1 } << static_cast<uint32_t>(b))) != 0u;
                panProcessor.setSurgicalExcludedBands24(surgicalExcludedBands);
            }
            if (tree.hasProperty("refMorphB01"))
            {
                const float morph = static_cast<float>(tree.getProperty("refMorphB01", 0.0));
                if (std::isfinite(morph))
                    atomicRefMorphB01.store(std::clamp(morph, 0.0f, 1.0f), std::memory_order_relaxed);
            }
            keyTempoPinned.store(static_cast<bool>(tree.getProperty("keyTempoPinned", false)), std::memory_order_relaxed);
            {
                const float pb = static_cast<float>(tree.getProperty("pinnedBpm", 0.0));
                pinnedBpm.store(std::isfinite(pb) ? std::clamp(pb, 0.0f, 240.0f) : 0.0f, std::memory_order_relaxed);
                const int pr = static_cast<int>(tree.getProperty("pinnedKeyRoot", -1));
                pinnedKeyRoot.store((pr >= -1 && pr < 12) ? pr : -1, std::memory_order_relaxed);
            }
            {
                const auto stemP = tree.getProperty("customNeuralStemModelPath", "").toString();
                const auto roleP = tree.getProperty("customRoleClassifierModelPath", "").toString();
                const auto regP = tree.getProperty("customMixRegressorModelPath", "").toString();
                setCustomNeuralStemModelPath(stemP);
                setCustomOnnxModels(roleP, regP);
                BatchExportPrefs prefs;
                prefs.lastOutputDir = tree.getProperty("batchOutDir", "").toString();
                prefs.formatId = std::clamp(static_cast<int>(tree.getProperty("batchFmtId", 1)), 1, 4);
                prefs.exportStems = static_cast<bool>(tree.getProperty("batchStems", false));
                prefs.exportVariants = static_cast<bool>(tree.getProperty("batchVars", false));
                prefs.tailPadding = static_cast<bool>(tree.getProperty("batchTail", false));
                prefs.codecPreview = static_cast<bool>(tree.getProperty("batchCodec", false));
                prefs.exportJson = static_cast<bool>(tree.getProperty("batchJson", false));
                setBatchExportPrefs(prefs);
            }
            {
                mixSnapshotBank.clear();
                const auto snapTree = tree.getChildWithName("MixSnapshotBank");
                if (snapTree.isValid())
                {
                    for (int i = 0; i < snapTree.getNumChildren(); ++i)
                    {
                        const auto slotTree = snapTree.getChild(i);
                        if (!slotTree.hasType("Slot"))
                            continue;
                        const int sIdx = static_cast<int>(slotTree.getProperty("idx", -1));
                        if (sIdx < 0 || sIdx >= static_cast<int>(aiautopan::MixSnapshotBank::kNumSlots))
                            continue;
                        std::vector<aiautopan::SharedTrackDirective> dirs;
                        for (int j = 0; j < slotTree.getNumChildren(); ++j)
                        {
                            const auto dTree = slotTree.getChild(j);
                            if (!dTree.hasType("Dir"))
                                continue;
                            aiautopan::SharedTrackDirective d;
                            d.targetInstanceId = static_cast<uint64_t>(static_cast<juce::int64>(dTree.getProperty("id", 0)));
                            d.assignedPan = static_cast<float>(dTree.getProperty("pan", 0.0));
                            d.assignedGainDb = static_cast<float>(dTree.getProperty("gain", 0.0));
                            d.widthAmount = static_cast<float>(dTree.getProperty("width", 50.0));
                            d.depthAmount = static_cast<float>(dTree.getProperty("depth", 40.0));
                            d.assignedCompThreshDb = static_cast<float>(dTree.getProperty("thresh", -16.0));
                            d.assignedCompRatio = static_cast<float>(dTree.getProperty("ratio", 2.6));
                            for (int b = 0; b < 6; ++b)
                                d.assignedEq6Db[b] = static_cast<float>(dTree.getProperty("eq" + juce::String(b), 0.0));
                            dirs.push_back(d);
                        }
                        mixSnapshotBank.saveSlot(static_cast<size_t>(sIdx),
                                                 slotTree.getProperty("label", "").toString().toStdString(),
                                                 std::move(dirs));
                    }
                }
            }
            invalidLivePinState.store(false, std::memory_order_relaxed);
            const auto flagsText = tree.getProperty("liveTargetPins", 0).toString().trim().toStdString();
            int storedPins = 0;
            const auto parsedFlags = std::from_chars(flagsText.data(), flagsText.data() + flagsText.size(), storedPins);
            bool validPinState = parsedFlags.ec == std::errc{} && parsedFlags.ptr == flagsText.data() + flagsText.size()
                              && storedPins >= 0 && storedPins <= aiautopan::allLiveTargetPins;
            const auto flags = validPinState ? static_cast<uint8_t>(storedPins) : uint8_t { 0 };
            aiautopan::LiveTargets pinned;
            auto readPin = [&tree](const juce::Identifier& key, float& value) {
                if (!tree.hasProperty(key))
                    return false;
                const auto text = tree.getProperty(key).toString().trim().toStdString();
                const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
                return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && std::isfinite(value);
            };
            const bool gainValid = (flags & aiautopan::pinGain) == 0 || readPin("pinnedGainDb", pinned.gainDb);
            const bool panValid = (flags & aiautopan::pinPan) == 0 || readPin("pinnedPan", pinned.pan);
            bool eqValid = true, compValid = true;
            for (size_t i = 0; i < pinned.eq.size(); ++i)
            {
                if ((flags & aiautopan::pinEq) != 0)
                    eqValid = readPin("pinnedEq" + juce::String(static_cast<int>(i)), pinned.eq[i]) && eqValid;
                if ((flags & aiautopan::pinCompressor) != 0)
                    compValid = readPin("pinnedComp" + juce::String(static_cast<int>(i)), pinned.compressor[i]) && compValid;
            }
            auto validFlags = flags;
            auto checkPin = [&](uint8_t pin, bool valuesValid) {
                if ((flags & pin) != 0 && !valuesValid)
                {
                    validFlags = static_cast<uint8_t>(validFlags & ~pin);
                    validPinState = false;
                }
            };
            checkPin(aiautopan::pinGain, gainValid);
            checkPin(aiautopan::pinPan, panValid);
            checkPin(aiautopan::pinEq, eqValid);
            checkPin(aiautopan::pinCompressor, compValid);
            if (liveTargetPins.restore(validFlags, pinned) != validFlags)
                validPinState = false;
            invalidLivePinState.store(!validPinState, std::memory_order_relaxed);
            apvts.replaceState(tree);
            restoreMixPreferenceStoresFromTree(tree);
            restoreSolvedMixStateFromTree(tree);
            std::shared_ptr<SectionRenderSnapshot> snapshot;
            const auto baseTree = tree.getChildWithName("SectionRenderBase");
            const auto timeline = getSectionTimeline();
            if (baseTree.isValid() && timeline.enabled)
            {
                auto candidate = std::make_shared<SectionRenderSnapshot>();
                candidate->timeline = timeline;
                {
                    const std::lock_guard<std::mutex> sectionLock(sectionTrimMutex);
                    candidate->slots = sectionTrimSlots;
                }
                const auto readNumber = [&baseTree](const juce::Identifier& key, auto& value) {
                    if (!baseTree.hasProperty(key))
                        return false;
                    const auto text = baseTree.getProperty(key).toString().trim().toStdString();
                    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
                    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size()
                        && std::isfinite(static_cast<double>(value));
                };
                auto& base = candidate->base;
                bool valid = true;
                for (size_t i = 0; i < base.eq.size(); ++i)
                {
                    valid = readNumber("eq" + juce::String(static_cast<int>(i)), base.eq[i]) && valid;
                    valid = readNumber("userEq" + juce::String(static_cast<int>(i)), base.userEq[i]) && valid;
                }
                valid = readNumber("threshold", base.compressorThreshold) && valid;
                valid = readNumber("width", base.width) && valid;
                valid = readNumber("depth", base.depth) && valid;
                valid = readNumber("gain", base.gainDb) && valid;
                valid = readNumber("rider", base.vocalRiderDb) && valid;
                valid = readNumber("delay", base.delayMix) && valid;
                valid = readNumber("reverb", base.reverbMix) && valid;
                valid = readNumber("preGain", base.preMatchGainDb) && valid;
                int master = 0, showPre = 0;
                valid = readNumber("master", master) && (master == 0 || master == 1) && valid;
                valid = readNumber("showPre", showPre) && (showPre == 0 || showPre == 1) && valid;
                valid = readNumber("fallback", candidate->fallbackScene)
                    && candidate->fallbackScene >= 0 && candidate->fallbackScene <= 2 && valid;
                base.master = master == 1;
                base.showPreMix = showPre == 1;
                if (valid)
                    snapshot = std::move(candidate);
            }
            {
                const std::lock_guard<std::mutex> lock(sectionRenderPublishMutex);
                sectionRenderSource.publish(snapshot);
                sectionRenderReady.store(snapshot != nullptr, std::memory_order_release);
                currentSectionRenderSnapshot = std::move(snapshot);
            }
        }
    }
    gsResync.store(true);
}

bool AIAutoPanAudioProcessor::activateDemoLicenseKey(const juce::String& keyText)
{
    if (!aiautopan::LicenseManager::activateAndPersistKey(keyText))
        return false;

    demoModeActive = false;
    demoUnlockedByLicense = true;
    atomicDemoExpired.store(false, std::memory_order_relaxed);
    atomicDemoDaysRemaining.store(aiautopan::DemoTrialManager::kTrialDays, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        latestUIState.demoModeActive = false;
        latestUIState.demoExpired = false;
        latestUIState.unlockedByLicense = true;
        latestUIState.demoDaysRemaining = aiautopan::DemoTrialManager::kTrialDays;
        latestUIState.liveActivityLine = "FULL LICENSE ACTIVATED - UNLIMITED AUDIO PROCESSING";
    }
    return true;
}

void AIAutoPanAudioProcessor::sendRemoteTrackCommand(const aiautopan::RemoteTrackCommand& cmd)
{
    if (cmd.targetInstanceId == 0)
        return;
    if (cmd.targetInstanceId == instanceId)
    {
        applyRemoteTrackCommand(cmd);
        return;
    }
    mixBus.publishRemoteTrackCommand(cmd);
}

void AIAutoPanAudioProcessor::applyRemoteTrackCommand(const aiautopan::RemoteTrackCommand& cmd)
{
    ScopedGlobalSuppress suppress(*this, true);
    const bool hasDiscreteChange = cmd.roleOverride >= 0 || cmd.userPriority >= 0 || cmd.bypassed >= 0
        || cmd.solo >= 0 || cmd.mute >= 0;
    const unsigned int continuousKey = (cmd.setPan != 0 ? 1u : 0u)
        | (cmd.setGain != 0 ? 2u : 0u) | (cmd.setDepth != 0 ? 4u : 0u) | (cmd.setWidth != 0 ? 8u : 0u);
    pushLocalUndoSnapshot(hasDiscreteChange ? 0u : continuousKey);
    gsResync.store(true);

    auto setP = [&](const char* id, float val) {
        if (auto* p = apvts.getParameter(id))
        {
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(val));
            p->endChangeGesture();
        }
    };

    if (cmd.roleOverride >= 0)
    {
        setP("roleOverride", static_cast<float>(cmd.roleOverride));
        recordUserRoleCorrection(cmd.roleOverride); // Only mixer-panel role picks produce this command.
    }
    if (cmd.userPriority >= 0)
        setP("trackPriority", static_cast<float>(std::clamp(cmd.userPriority, 0, 3)));
    if (cmd.bypassed >= 0)
        setP("aiBypass", cmd.bypassed != 0 ? 1.0f : 0.0f);

    if (cmd.setPan != 0)
    {
        const float clampedPan = std::clamp(cmd.pan, -1.0f, 1.0f);
        setP("mode", static_cast<float>(OperatingMode::Manual));
        setP("manualPan", clampedPan);
        atomicTargetPan.store(clampedPan, std::memory_order_relaxed);
    }

    if (cmd.setGain != 0)
    {
        const float clampedGain = std::clamp(cmd.gainTrimDb, -12.0f, 12.0f);
        setP("autoGainEnabled", 1.0f);
        setP("staticMixLocked", 1.0f);
        masterDirectedGainDb = clampedGain;
        hasMasterDirectedGain = true;
        atomicAutoGainDb.store(clampedGain, std::memory_order_relaxed);
    }

    if (cmd.setDepth != 0)
        setP("depthAmount", std::clamp(cmd.depth, 0.0f, 1.0f) * 100.0f);

    if (cmd.setWidth != 0)
        setP("widthAmount", std::clamp(cmd.width, 0.0f, 1.0f) * 100.0f);

    if (cmd.solo >= 0)
        atomicLocalSolo.store(cmd.solo != 0, std::memory_order_relaxed);

    if (cmd.mute >= 0)
        atomicLocalMute.store(cmd.mute != 0, std::memory_order_relaxed);

    triggerMixReoptimize();
}

juce::ValueTree AIAutoPanAudioProcessor::captureLocalUndoState()
{
    auto state = apvts.copyState();
    appendSolvedMixStateToTree(state);
    state.setProperty("undoLocalSolo", atomicLocalSolo.load(std::memory_order_relaxed), nullptr);
    state.setProperty("undoLocalMute", atomicLocalMute.load(std::memory_order_relaxed), nullptr);
    return state;
}

void AIAutoPanAudioProcessor::clearProposalUndoGuard()
{
    std::lock_guard<std::mutex> lk(undoMutex);
    guardedProposalUndoState = {};
    guardedProposalPostState = {};
    guardedProposalRedoState = {};
    guardedProposalPreState = {};
    guardedProposalEpoch = 0;
}

void AIAutoPanAudioProcessor::restoreLocalUndoState(juce::ValueTree state)
{
    const bool solo = static_cast<bool>(state.getProperty("undoLocalSolo", false));
    const bool mute = static_cast<bool>(state.getProperty("undoLocalMute", false));
    state.removeProperty("undoLocalSolo", nullptr);
    state.removeProperty("undoLocalMute", nullptr);
    ScopedGlobalSuppress suppress(*this, true);
    gsResync.store(true);
    apvts.replaceState(state);
    restoreSolvedMixStateFromTree(state);
    atomicLocalSolo.store(solo, std::memory_order_relaxed);
    atomicLocalMute.store(mute, std::memory_order_relaxed);
    gsResync.store(true);
    triggerMixReoptimize();
}

juce::ValueTree AIAutoPanAudioProcessor::pushLocalUndoSnapshot(unsigned int coalesceKey)
{
    const int64_t nowMs = static_cast<int64_t>(juce::Time::getMillisecondCounterHiRes());
    auto state = captureLocalUndoState();

    std::lock_guard<std::mutex> lk(undoMutex);
    if (coalesceKey != 0 && coalesceKey == lastUndoCoalesceKey
        && !undoStack.empty() && (nowMs - lastUndoSnapshotMs) < 350)
        return {};
    lastUndoSnapshotMs = nowMs;
    lastUndoCoalesceKey = coalesceKey;
    if (undoStack.size() >= 16)
        undoStack.erase(undoStack.begin());
    undoStack.push_back(std::move(state));
    redoStack.clear();
    return undoStack.back();
}

bool AIAutoPanAudioProcessor::performLocalUndo()
{
    juce::ValueTree prev;
    {
        std::lock_guard<std::mutex> lk(undoMutex);
        if (undoStack.empty())
            return false;
        auto cur = captureLocalUndoState();
        if (redoStack.size() >= 16)
            redoStack.erase(redoStack.begin());
        redoStack.push_back(std::move(cur));
        prev = std::move(undoStack.back());
        undoStack.pop_back();
        lastUndoCoalesceKey = 0;
    }

    restoreLocalUndoState(std::move(prev));
    return true;
}

bool AIAutoPanAudioProcessor::performLocalRedo()
{
    juce::ValueTree next;
    {
        std::lock_guard<std::mutex> lk(undoMutex);
        if (redoStack.empty())
            return false;
        auto cur = captureLocalUndoState();
        if (undoStack.size() >= 16)
            undoStack.erase(undoStack.begin());
        undoStack.push_back(std::move(cur));
        next = std::move(redoStack.back());
        redoStack.pop_back();
        lastUndoCoalesceKey = 0;
    }

    restoreLocalUndoState(std::move(next));
    return true;
}

void AIAutoPanAudioProcessor::acknowledgeHistory(uint32_t epoch, aiautopan::HistoryReceipt result)
{
    pendingHistoryReceiptEpoch = epoch;
    pendingHistoryReceipt = result;
    if (mixBus.acknowledgeHistory(epoch, instanceId, result))
        pendingHistoryReceiptEpoch = 0;
}

bool AIAutoPanAudioProcessor::undoLastMixAction()
{
    uint32_t sentEpoch = 0;
    uint32_t historyEpoch = 0;
    if (!mixBus.broadcastUndo(&sentEpoch, instanceId, &historyEpoch))
        return false;
    lastSeenUndoEpoch = sentEpoch;
    lastHistoryReportEpoch.store(historyEpoch, std::memory_order_relaxed);
    acknowledgeHistory(historyEpoch, performLocalUndo()
        ? aiautopan::HistoryReceipt::Restored : aiautopan::HistoryReceipt::NoSnapshot);
    return true;
}

bool AIAutoPanAudioProcessor::sendProposalHistory(bool redo)
{
    uint32_t directiveEpoch = 0;
    {
        const std::lock_guard<std::mutex> deliveryLock(mixDeliveryMutex);
        directiveEpoch = lastMixDeliveryEpoch;
    }
    uint32_t sentEpoch = 0;
    if (!mixBus.broadcastProposalHistory(directiveEpoch, redo, &sentEpoch))
        return false;
    lastProposalHistoryReportEpoch.store(sentEpoch, std::memory_order_relaxed);
    return true;
}

bool AIAutoPanAudioProcessor::stopWaitingForProposalHistory(uint32_t expectedEpoch)
{
    return expectedEpoch != 0 && lastProposalHistoryReportEpoch.load(std::memory_order_relaxed) == expectedEpoch
        && mixBus.stopWaitingForProposalHistory(expectedEpoch);
}

void AIAutoPanAudioProcessor::undoLastLocalMixAction()
{
    performLocalUndo();
}

AIAutoPanAudioProcessor::ProposalUndoResult AIAutoPanAudioProcessor::undoLastReceivedProposal(uint32_t expectedEpoch)
{
    juce::ValueTree previous;
    {
        std::lock_guard<std::mutex> lk(undoMutex);
        if (guardedProposalEpoch == 0 || (expectedEpoch != 0 && guardedProposalEpoch != expectedEpoch)
            || !guardedProposalUndoState.isValid()
            || !guardedProposalPostState.isValid())
            return ProposalUndoResult::NoProposal;
        if (undoStack.empty() || undoStack.back() != guardedProposalUndoState)
            return ProposalUndoResult::Changed;
        auto current = captureLocalUndoState();
        if (!makeProposalUndoGuardState(current.createCopy()).isEquivalentTo(guardedProposalPostState))
            return ProposalUndoResult::Changed;
        if (redoStack.size() >= 16)
            redoStack.erase(redoStack.begin());
        redoStack.push_back(std::move(current));
        previous = std::move(undoStack.back());
        undoStack.pop_back();
        guardedProposalRedoState = redoStack.back();
        guardedProposalPreState = makeProposalUndoGuardState(previous.createCopy());
        guardedProposalUndoState = {};
        lastUndoCoalesceKey = 0;
    }
    restoreLocalUndoState(std::move(previous));
    return ProposalUndoResult::Restored;
}

AIAutoPanAudioProcessor::ProposalUndoResult AIAutoPanAudioProcessor::redoLastReceivedProposal(uint32_t expectedEpoch)
{
    juce::ValueTree next;
    {
        std::lock_guard<std::mutex> lk(undoMutex);
        if (guardedProposalEpoch == 0 || (expectedEpoch != 0 && guardedProposalEpoch != expectedEpoch)
            || !guardedProposalRedoState.isValid()
            || !guardedProposalPreState.isValid() || !guardedProposalPostState.isValid())
            return ProposalUndoResult::NoProposal;
        if (redoStack.empty() || redoStack.back() != guardedProposalRedoState)
            return ProposalUndoResult::Changed;
        auto current = captureLocalUndoState();
        if (!makeProposalUndoGuardState(current.createCopy()).isEquivalentTo(guardedProposalPreState))
            return ProposalUndoResult::Changed;
        if (undoStack.size() >= 16)
            undoStack.erase(undoStack.begin());
        undoStack.push_back(std::move(current));
        next = std::move(redoStack.back());
        redoStack.pop_back();
        guardedProposalUndoState = undoStack.back();
        guardedProposalRedoState = {};
        guardedProposalPreState = {};
        lastUndoCoalesceKey = 0;
    }
    restoreLocalUndoState(std::move(next));
    return ProposalUndoResult::Restored;
}

bool AIAutoPanAudioProcessor::redoLastMixAction()
{
    uint32_t sentEpoch = 0;
    uint32_t historyEpoch = 0;
    if (!mixBus.broadcastRedo(&sentEpoch, instanceId, &historyEpoch))
        return false;
    lastSeenRedoEpoch = sentEpoch;
    lastHistoryReportEpoch.store(historyEpoch, std::memory_order_relaxed);
    acknowledgeHistory(historyEpoch, performLocalRedo()
        ? aiautopan::HistoryReceipt::Restored : aiautopan::HistoryReceipt::NoSnapshot);
    return true;
}

bool AIAutoPanAudioProcessor::canUndoMix() const
{
    std::lock_guard<std::mutex> lk(undoMutex);
    return !undoStack.empty();
}

bool AIAutoPanAudioProcessor::canRedoMix() const
{
    std::lock_guard<std::mutex> lk(undoMutex);
    return !redoStack.empty();
}

void AIAutoPanAudioProcessor::resetLoudnessMeters() noexcept
{
    analyzer.resetIntegratedAndTruePeak();
    masterOutputAnalyzer.resetIntegratedAndTruePeak();
    atomicResetOutTp.store(true, std::memory_order_relaxed);
    atomicOutTruePeakLin.store(0.0f, std::memory_order_relaxed);
    atomicOutMaxTruePeakLin.store(0.0f, std::memory_order_relaxed);
    lufsHistoryRing.fill(-70.0f);
    grHistoryRing.fill(0.0f);
}

void AIAutoPanAudioProcessor::applyFactoryScenarioPreset(int scenarioIdx)
{
    pushLocalUndoSnapshot();
    auto setP = [&](const char* id, float val) {
        if (auto* p = apvts.getParameter(id))
        {
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(val));
            p->endChangeGesture();
        }
    };

    switch (std::clamp(scenarioIdx, 0, 7))
    {
        case 0: // Club Techno Masterpiece
            setP("genre", 0.0f); setP("spread", 86.0f); setP("centerAnchor", 90.0f);
            setP("bassMonoFreq", 155.0f); setP("sidechainAmount", 68.0f); setP("studioFlavor", 1.0f);
            setP("studioVibe", 1.0f); setP("unmaskAmount", 72.0f); setP("mixStyle", 0.0f);
            break;
        case 1: // Billboard Pop Lead Vocal
            setP("genre", 4.0f); setP("spread", 84.0f); setP("unmaskAmount", 82.0f);
            setP("deEssAmount", 62.0f); setP("airLift", 58.0f); setP("vocalRider", 1.0f);
            setP("studioFlavor", 2.0f); setP("studioVibe", 2.0f); setP("mixStyle", 0.0f);
            setP("vocalForwardDb", 1.5f);
            break;
        case 2: // Hard 808 Trap & Drill
            setP("genre", 5.0f); setP("centerAnchor", 94.0f); setP("bassMonoFreq", 145.0f);
            setP("lowEndWeightDb", 1.5f); setP("transientAmount", 58.0f); setP("sidechainAmount", 74.0f);
            setP("subOnlySidechain", 1.0f); setP("studioFlavor", 1.0f); setP("mixStyle", 1.0f);
            break;
        case 3: // Lush Melodic Trance & EDM
            setP("genre", 1.0f); setP("spread", 94.0f); setP("widthAmount", 68.0f);
            setP("depthAmount", 55.0f); setP("reverbAmount", 32.0f); setP("delayAmount", 24.0f);
            setP("studioVibe", 4.0f); setP("phaseGuard", 1.0f);
            break;
        case 4: // Live Indie Rock Band
            setP("genre", 6.0f); setP("spread", 82.0f); setP("bassMonoFreq", 105.0f);
            setP("parallelPunch", 42.0f); setP("saturationAmount", 26.0f); setP("studioFlavor", 3.0f);
            setP("studioVibe", 3.0f); setP("sidechainAmount", 22.0f); setP("mixStyle", 1.0f);
            break;
        case 5: // Epic Cinematic & Orchestral Score
            setP("genre", 7.0f); setP("spread", 96.0f); setP("depthAmount", 68.0f);
            setP("studioRoom", 2.0f); setP("reverbAmount", 38.0f); setP("sidechainAmount", 12.0f);
            setP("studioFlavor", 4.0f); setP("mixStyle", 0.0f);
            break;
        case 6: // Podcast / Dialogue Studio Clarity
            setP("genre", 4.0f); setP("roleOverride", 4.0f); setP("studioCleaner", 72.0f);
            setP("vocalClean", 1.0f); setP("proximityDeBoom", 1.0f); setP("deEssAmount", 65.0f);
            setP("vocalRider", 1.0f); setP("reverbAmount", 0.0f); setP("delayAmount", 0.0f);
            break;
        case 7: // Transparent Clean Multi-Track Mix
            setP("mixStyle", 0.0f); setP("phaseGuard", 1.0f); setP("mudVacuum", 52.0f);
            setP("linearPhaseChannel", 1.0f); setP("lookaheadDynamics", 1.0f);
            break;
    }
    triggerMixReoptimize();
}

void AIAutoPanAudioProcessor::setUserEq6OffsetDb(int bandIdx, float offsetDb)
{
    if (bandIdx >= 0 && bandIdx < 6)
    {
        const float clamped = std::clamp(offsetDb, -6.0f, 6.0f);
        {
            const std::lock_guard<std::mutex> sectionLock(sectionTrimMutex);
            atomicUserEq6OffsetDb[static_cast<size_t>(bandIdx)].store(clamped, std::memory_order_relaxed);
            const bool morphOn = apvts.getRawParameterValue("sectionSceneMorph")->load() > 0.5f;
            if (morphOn)
            {
                const size_t sec = static_cast<size_t>(std::clamp(activeSectionSlotIdx, 0, 2));
                sectionTrimSlots[sec].eq6Db[static_cast<size_t>(bandIdx)] = clamped;
                morphedSectionTrim.eq6Db[static_cast<size_t>(bandIdx)] = clamped;
            }
        }
        refreshSectionRenderTrims();
    }
}

float AIAutoPanAudioProcessor::getUserEq6OffsetDb(int bandIdx) const noexcept
{
    if (bandIdx >= 0 && bandIdx < 6)
    {
        const bool morphOn = apvts.getRawParameterValue("sectionSceneMorph")->load() > 0.5f;
        if (morphOn)
        {
            const std::lock_guard<std::mutex> sectionLock(sectionTrimMutex);
            return morphedSectionTrim.eq6Db[static_cast<size_t>(bandIdx)];
        }
        return atomicUserEq6OffsetDb[static_cast<size_t>(bandIdx)].load(std::memory_order_relaxed);
    }
    return 0.0f;
}

void AIAutoPanAudioProcessor::resetUserEq6Offsets()
{
    {
        const std::lock_guard<std::mutex> sectionLock(sectionTrimMutex);
        for (auto& u : atomicUserEq6OffsetDb)
            u.store(0.0f, std::memory_order_relaxed);
        for (auto& s : sectionTrimSlots)
            s.eq6Db.fill(0.0f);
        morphedSectionTrim.eq6Db.fill(0.0f);
    }
    refreshSectionRenderTrims();
}

aiautopan::BatchRenderResult AIAutoPanAudioProcessor::renderOfflineStemsBatch(
    const std::vector<juce::File>& stemFiles,
    const juce::File& outWavFile)
{
    const int genreIdx = static_cast<int>(apvts.getRawParameterValue("genre")->load());
    const int lufsIdx = static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load());
    aiautopan::BatchRenderOptions opts;
    opts.genre = static_cast<aiautopan::GenreProfile>(std::clamp(genreIdx, 0, static_cast<int>(aiautopan::GenreProfile::Count) - 1));
    opts.loudnessTarget = static_cast<aiautopan::LoudnessTarget>(
        std::clamp(lufsIdx, 0, static_cast<int>(aiautopan::LoudnessTarget::Count) - 1));
    opts.linearPhaseMaster = apvts.getRawParameterValue("linearPhaseMaster")->load() > 0.5f;
    opts.refMatchPercent = apvts.getRawParameterValue("refMatchAmount")->load() * 0.01f;
    opts.closedLoopPasses = 1;
    opts.learnedRoles = snapshotLearnedRoleCorrections();
    return aiautopan::OfflineBatchStemRenderer::renderStemsBatch(stemFiles, outWavFile, opts);
}

// ============================================================================
// v45.0 Standalone Transport, Background Batch Render, 2D Radar, Solo/Mute & Clash Solo
// ============================================================================
bool AIAutoPanAudioProcessor::loadStandaloneAudioFile(const juce::File& file, bool* truncated)
{
    if (truncated != nullptr)
        *truncated = false;
    auto data = aiautopan::StandaloneStreamingSource::open(file);
    if (!data)
        return false;

    standalonePositionSnapshot.store(0.0, std::memory_order_relaxed);
    atomicSeekStandalonePos01.store(-1.0, std::memory_order_relaxed);
    standaloneBuffering.store(false, std::memory_order_relaxed);
    standaloneReadError.store(false, std::memory_order_relaxed);
    standaloneSource.publish(std::move(data));
    standalonePlaybackState.store((standaloneSource.currentOnMessageThread()->generation << 1) | uint64_t { 1 },
                                  std::memory_order_relaxed);
    return true;
}

void AIAutoPanAudioProcessor::setStandalonePlaying(bool playing) noexcept
{
    if (!standaloneSource.hasSource())
        return;
    if (playing)
    {
        standaloneBuffering.store(false, std::memory_order_seq_cst);
        standalonePlaybackState.fetch_or(uint64_t { 1 }, std::memory_order_seq_cst);
    }
    else
    {
        standalonePlaybackState.fetch_and(~uint64_t { 1 }, std::memory_order_seq_cst);
        standaloneBuffering.store(false, std::memory_order_seq_cst);
    }
}

void AIAutoPanAudioProcessor::publishStandaloneBuffering(bool buffering, uint64_t expectedPlayingState) noexcept
{
    standaloneBuffering.store(buffering, std::memory_order_seq_cst);
    if (standalonePlaybackState.load(std::memory_order_seq_cst) != expectedPlayingState)
        standaloneBuffering.store(false, std::memory_order_seq_cst);
}

void AIAutoPanAudioProcessor::seekStandaloneNormalized(double pos01) noexcept
{
    atomicSeekStandalonePos01.store(std::clamp(pos01, 0.0, 0.9999), std::memory_order_relaxed);
}

bool AIAutoPanAudioProcessor::startStandaloneRecordWav(const juce::File& outWavFile, bool replaceExisting)
{
    const auto* snapshot = standaloneSource.currentOnMessageThread();
    if (snapshot != nullptr && snapshot->source != nullptr && snapshot->source->getFile() == outWavFile)
        return false;
    if (outWavFile.exists())
    {
        if (!replaceExisting || !outWavFile.existsAsFile())
            return false;
        if (snapshot != nullptr && snapshot->source != nullptr)
        {
            std::error_code error;
#if JUCE_WINDOWS
            const auto source = std::filesystem::path(snapshot->source->getFile().getFullPathName().toWideCharPointer());
            const auto output = std::filesystem::path(outWavFile.getFullPathName().toWideCharPointer());
#else
            const auto source = std::filesystem::path(snapshot->source->getFile().getFullPathName().toRawUTF8());
            const auto output = std::filesystem::path(outWavFile.getFullPathName().toRawUTF8());
#endif
            if (std::filesystem::equivalent(source, output, error) || error)
                return false;
        }
    }
    atomicStandaloneRecording.store(false);
    if (standaloneRecorderTransition.test_and_set(std::memory_order_acquire))
    {
        stopStandaloneRecordWav();
        return false;
    }
    struct TransitionGuard
    {
        AIAutoPanAudioProcessor& processor;
        bool held = true;
        void release() noexcept
        {
            if (held)
            {
                held = false;
                processor.standaloneRecorderTransition.clear(std::memory_order_release);
                if (processor.atomicStandaloneRecording.load()
                    && processor.standaloneRecordingSampleRate.load() != processor.standaloneHostSampleRate.load()
                    && processor.atomicStandaloneRecording.exchange(false))
                {
                    processor.standaloneRecordingRateChanged.store(true, std::memory_order_release);
                    processor.standaloneRecordingInterrupted.store(true, std::memory_order_release);
                    processor.standaloneRecorderNeedsClose.store(true, std::memory_order_release);
                }
            }
        }
        ~TransitionGuard() { release(); }
    } transition { *this };

    stopStandaloneRecordWav();
    standaloneRecorderNeedsClose.store(false, std::memory_order_relaxed);
    standaloneRecordingInterrupted.store(false, std::memory_order_relaxed);
    standaloneRecordingWriteFailed.store(false, std::memory_order_relaxed);
    standaloneRecordingRateChanged.store(false, std::memory_order_relaxed);

    const auto parent = outWavFile.getParentDirectory();
    if (!parent.exists())
        parent.createDirectory();
    if (outWavFile.exists() && (!replaceExisting || !outWavFile.deleteFile()))
        return false;

    auto fos = std::make_unique<aiautopan::CheckedRecordingOutputStream>(
        outWavFile, standaloneRecordingWriteFailed);
    if (!fos->openedOk())
        return false;

    juce::WavAudioFormat wavFmt;
    const double sr = standaloneHostSampleRate.load();
    std::unique_ptr<juce::AudioFormatWriter> writer(wavFmt.createWriterFor(fos.get(), sr, 2, 24, {}, 0));
    if (writer == nullptr)
        return false;
    fos.release();
    if (standaloneRecordingWriteFailed.load(std::memory_order_acquire))
        return false;

    if (!wavRecorderThread.isThreadRunning() && !wavRecorderThread.startThread())
        return false;

    auto tw = std::make_unique<juce::AudioFormatWriter::ThreadedWriter>(
        new aiautopan::CheckedRecordingWriter(std::move(writer), standaloneRecordingWriteFailed),
        wavRecorderThread, 65536);

    {
        const juce::SpinLock::ScopedLockType sl(wavWriterLock);
        threadedWavWriter = std::move(tw);
    }
    standaloneRecordingSampleRate.store(sr);
    atomicStandaloneRecording.store(true);
    transition.release();
    return finishStandaloneRecordingStart(sr);
}

bool AIAutoPanAudioProcessor::finishStandaloneRecordingStart(double sampleRate)
{
    const bool rateChanged = standaloneHostSampleRate.load() != sampleRate;
    if (rateChanged || !atomicStandaloneRecording.load())
    {
        atomicStandaloneRecording.store(false);
        if (rateChanged)
        {
            standaloneRecordingRateChanged.store(true, std::memory_order_release);
            standaloneRecordingInterrupted.store(true, std::memory_order_release);
        }
        stopStandaloneRecordWav();
        return false;
    }
    return true;
}

void AIAutoPanAudioProcessor::stopStandaloneRecordWav()
{
    atomicStandaloneRecording.store(false, std::memory_order_release);
    std::unique_ptr<juce::AudioFormatWriter::ThreadedWriter> toDestroy;
    {
        const juce::SpinLock::ScopedLockType sl(wavWriterLock);
        toDestroy = std::move(threadedWavWriter);
    }
    toDestroy.reset();
    if (standaloneRecordingWriteFailed.load(std::memory_order_acquire))
        standaloneRecordingInterrupted.store(true, std::memory_order_release);
}

void AIAutoPanAudioProcessor::BatchRenderWorker::run()
{
    struct CompletionGuard
    {
        AIAutoPanAudioProcessor& processor;
        ~CompletionGuard()
        {
            processor.batchActive.store(false, std::memory_order_release);
            processor.batchFinishedFlag.store(true, std::memory_order_release);
        }
    } completion { proc };
    try
    {
#if defined(AIAUTOPAN_TEST_ACCESS)
        if (simulateAllocationFailure)
            throw std::bad_alloc();
#endif
        auto res = aiautopan::OfflineBatchStemRenderer::renderStemsBatch(
            files, outFile, options, &proc.batchProgress01, &proc.batchCancelFlag);
        if (res.success && options.exportJsonReport)
        {
            const auto jsonFile = outFile.getSiblingFile(outFile.getFileNameWithoutExtension() + "_qc.json");
            const auto jsonText = aiautopan::buildBatchReportJson(res, files, outFile, options);
            jsonFile.replaceWithText(jsonText);
        }
        std::lock_guard<std::mutex> lk(proc.batchMutex);
        proc.lastBatchRenderResult = std::move(res);
    }
    catch (const std::bad_alloc&)
    {
        std::lock_guard<std::mutex> lk(proc.batchMutex);
        proc.lastBatchRenderResult.summaryReport = "Not enough memory to render the selected stems.";
    }
}

void AIAutoPanAudioProcessor::startBatchStemRenderAsync(std::vector<juce::File> stemFiles,
                                                        const juce::File& outFile,
                                                        const aiautopan::BatchRenderOptions& opts)
{
    if (batchActive.load(std::memory_order_relaxed))
        return;
    if (batchWorker != nullptr)
    {
        batchCancelFlag.store(true, std::memory_order_relaxed);
        batchWorker->waitForThreadToExit(-1);
        batchWorker.reset();
    }

    batchProgress01.store(0.0f, std::memory_order_relaxed);
    batchCancelFlag.store(false, std::memory_order_relaxed);
    batchFinishedFlag.store(false, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(batchMutex);
        lastBatchRenderResult = {};
        lastBatchRenderResult.summaryReport = "Batch rendering failed because of a memory or unexpected internal error.";
    }
    try
    {
        batchWorker = std::make_unique<BatchRenderWorker>(*this);
        batchWorker->files = std::move(stemFiles);
        batchWorker->outFile = outFile;
        batchWorker->options = opts;
        if (batchWorker->options.learnedRoles == nullptr)
            batchWorker->options.learnedRoles = snapshotLearnedRoleCorrections();
        batchActive.store(true, std::memory_order_release);
        if (batchWorker->startThread())
            return;
        batchWorker.reset();
        std::lock_guard<std::mutex> lk(batchMutex);
        lastBatchRenderResult.summaryReport = "Could not start the batch rendering worker.";
    }
    catch (const std::bad_alloc&)
    {
        batchWorker.reset();
        std::lock_guard<std::mutex> lk(batchMutex);
        lastBatchRenderResult.summaryReport = "Not enough memory to start the batch rendering worker.";
    }
    batchActive.store(false, std::memory_order_release);
    batchFinishedFlag.store(true, std::memory_order_release);
}

void AIAutoPanAudioProcessor::acknowledgeBatchRenderDone() noexcept
{
    batchFinishedFlag.store(false, std::memory_order_relaxed);
}

void AIAutoPanAudioProcessor::setManualPanAndDepthFromRadar(float pan, float depth)
{
    setManualPanFromRadar(pan);
    const float clampedD = std::clamp(depth, 0.0f, 1.0f);
    if (auto* dp = apvts.getParameter("depthAmount"))
        dp->setValueNotifyingHost(dp->convertTo0to1(clampedD * 100.0f));
    atomicTargetDepth.store(clampedD, std::memory_order_relaxed);
}

void AIAutoPanAudioProcessor::adjustLocalWidthFromRadar(float deltaWidth)
{
    if (auto* wp = apvts.getParameter("widthAmount"))
    {
        const float cur = apvts.getRawParameterValue("widthAmount")->load();
        const float next = std::clamp(cur + deltaWidth * 100.0f, 0.0f, 100.0f);
        wp->beginChangeGesture();
        wp->setValueNotifyingHost(wp->convertTo0to1(next));
        wp->endChangeGesture();
    }
}

void AIAutoPanAudioProcessor::setLocalSoloMute(bool solo, bool mute) noexcept
{
    atomicLocalSolo.store(solo, std::memory_order_relaxed);
    atomicLocalMute.store(mute, std::memory_order_relaxed);
}

void AIAutoPanAudioProcessor::soloTopClashingPair()
{
    std::vector<aiautopan::MixTrackSnapshot> tracks;
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        tracks = latestUIState.allTracks;
    }
    if (tracks.size() < 2)
        return;

    uint64_t bestA = 0, bestB = 0;
    float bestScore = -1.0f;
    for (size_t i = 0; i < tracks.size(); ++i)
    {
        if (!tracks[i].isActive || tracks[i].role == aiautopan::InstrumentRole::MasterBus)
            continue;
        for (size_t j = i + 1; j < tracks.size(); ++j)
        {
            if (!tracks[j].isActive || tracks[j].role == aiautopan::InstrumentRole::MasterBus)
                continue;
            float ov = 0.0f;
            for (int b = 0; b < aiautopan::kNumBands24; ++b)
                ov += std::sqrt(std::max(0.0f, tracks[i].bands24[static_cast<size_t>(b)] * tracks[j].bands24[static_cast<size_t>(b)]));
            const float panWeight = 1.0f - 0.55f * std::min(1.0f, std::abs(tracks[i].currentPan - tracks[j].currentPan));
            const float score = ov * panWeight;
            if (score > bestScore)
            {
                bestScore = score;
                bestA = tracks[i].instanceId;
                bestB = tracks[j].instanceId;
            }
        }
    }

    if (bestA == 0 || bestB == 0)
        return;

    for (const auto& t : tracks)
    {
        const bool isTargetPair = (t.instanceId == bestA || t.instanceId == bestB);
        if (!isTargetPair && !t.soloActive && !t.muteActive)
            continue;

        aiautopan::RemoteTrackCommand cmd;
        cmd.targetInstanceId = t.instanceId;
        cmd.solo = isTargetPair ? 1 : 0;
        cmd.mute = 0;
        sendRemoteTrackCommand(cmd);
    }
}

void AIAutoPanAudioProcessor::clearAllSolosAndMutes()
{
    std::vector<aiautopan::MixTrackSnapshot> tracks;
    {
        std::lock_guard<std::mutex> lock(uiMutex);
        tracks = latestUIState.allTracks;
    }
    setLocalSoloMute(false, false);
    for (const auto& t : tracks)
    {
        if (!t.soloActive && !t.muteActive)
            continue;

        aiautopan::RemoteTrackCommand cmd;
        cmd.targetInstanceId = t.instanceId;
        cmd.solo = 0;
        cmd.mute = 0;
        sendRemoteTrackCommand(cmd);
    }
}

aiautopan::MixCorrectionPlan AIAutoPanAudioProcessor::getLiveMasterRefinePlan() const
{
    aiautopan::AudioFeatures feat;
    {
        const std::lock_guard<std::mutex> lock(uiMutex);
        feat = latestUIState.features;
    }
    const auto targetEnum = static_cast<aiautopan::LoudnessTarget>(
        static_cast<int>(apvts.getRawParameterValue("lufsTarget")->load()));
    const float targetLufs = aiautopan::getLoudnessTargetLufs(targetEnum);
    const float ceilingDbTp = aiautopan::getLoudnessTargetTruePeakDbTp(targetEnum);
    return aiautopan::planLiveRefineFromMasterObservations(
        feat.integratedLufs,
        feat.maxTruePeakDbTp,
        targetLufs,
        ceilingDbTp,
        feat.stereoCorrelation,
        feat.band3Corr[0],
        feat.band3Corr[2],
        feat.bands24);
}

bool AIAutoPanAudioProcessor::applyLiveMasterRefinePlan(const aiautopan::MixCorrectionPlan& plan)
{
    if (!plan.needed)
        return false;

    const auto setClamped = [this](const char* paramId, float targetVal) {
        if (auto* param = apvts.getParameter(paramId))
        {
            const auto range = apvts.getParameterRange(paramId);
            const float next = std::clamp(targetVal, range.start, range.end);
            param->beginChangeGesture();
            param->setValueNotifyingHost(param->convertTo0to1(next));
            param->endChangeGesture();
        }
    };

    if (plan.widthScale < 0.999f)
        if (auto* p = apvts.getRawParameterValue("widthAmount"))
            setClamped("widthAmount", p->load() * plan.widthScale);
    if (plan.bassMonoMinHz > 0.0f)
        if (auto* p = apvts.getRawParameterValue("bassMonoFreq"))
            setClamped("bassMonoFreq", std::max(p->load(), plan.bassMonoMinHz));
    if (plan.lowMudTrimDb < -0.05f)
        if (auto* p = apvts.getRawParameterValue("unmaskAmount"))
            setClamped("unmaskAmount", p->load() + (-plan.lowMudTrimDb) * 8.0f);
    if (plan.upperMidTrimDb < -0.05f)
        if (auto* p = apvts.getRawParameterValue("deHarshAmount"))
            setClamped("deHarshAmount", p->load() + (-plan.upperMidTrimDb) * 10.0f);

    return true;
}

aiautopan::ParsedMixDirective AIAutoPanAudioProcessor::applyNaturalLanguageMixPrompt(const juce::String& prompt)
{
    const auto parsed = nlMixSession.applyTurn(prompt.toStdString());
    if (!parsed.matchedAny)
        return parsed;

    {
        const std::lock_guard<std::mutex> lock(nlPromptHistoryMutex);
        auto readRaw = [this](const char* id) -> float {
            if (auto* v = apvts.getRawParameterValue(id))
                return v->load(std::memory_order_relaxed);
            return 0.0f;
        };
        lastNlPromptUndo.valid = true;
        lastNlPromptUndo.mixIntent = static_cast<int>(std::llround(readRaw("mixIntent")));
        lastNlPromptUndo.unmask = readRaw("unmaskAmount");
        lastNlPromptUndo.deHarsh = readRaw("deHarshAmount");
        lastNlPromptUndo.saturation = readRaw("saturationAmount");
        lastNlPromptUndo.width = readRaw("widthAmount");
        lastNlPromptUndo.vocalForward = readRaw("vocalForwardDb");
        lastNlPromptUndo.lowEndWeight = readRaw("lowEndWeightDb");
        lastNlPromptUndo.studioFlavor = static_cast<int>(std::llround(readRaw("studioFlavor")));

        const auto trimmed = prompt.trim();
        if (trimmed.isNotEmpty())
        {
            recentNlPrompts.erase(std::remove(recentNlPrompts.begin(), recentNlPrompts.end(), trimmed), recentNlPrompts.end());
            recentNlPrompts.insert(recentNlPrompts.begin(), trimmed);
            if (recentNlPrompts.size() > 5)
                recentNlPrompts.resize(5);
        }
    }

    const auto nudgeParam = [this](const char* paramId, float deltaPct) {
        if (auto* param = apvts.getParameter(paramId))
        {
            const float cur = param->convertFrom0to1(param->getValue());
            const auto range = apvts.getParameterRange(paramId);
            const float next = std::clamp(cur + deltaPct, range.start, range.end);
            param->beginChangeGesture();
            param->setValueNotifyingHost(param->convertTo0to1(next));
            param->endChangeGesture();
        }
    };

    if (parsed.mixIntentOverride >= 0)
    {
        if (auto* intentParam = apvts.getParameter("mixIntent"))
        {
            intentParam->beginChangeGesture();
            intentParam->setValueNotifyingHost(intentParam->convertTo0to1(static_cast<float>(parsed.mixIntentOverride)));
            intentParam->endChangeGesture();
        }
    }
    if (std::abs(parsed.unmaskDelta) > 1e-4f)
        nudgeParam("unmaskAmount", parsed.unmaskDelta * 100.0f);
    if (std::abs(parsed.deHarshDelta) > 1e-4f)
        nudgeParam("deHarshAmount", parsed.deHarshDelta * 100.0f);
    if (std::abs(parsed.saturationDelta) > 1e-4f)
        nudgeParam("saturationAmount", parsed.saturationDelta * 100.0f);
    if (std::abs(parsed.widthDelta) > 1e-4f)
        nudgeParam("widthAmount", parsed.widthDelta * 100.0f);
    if (std::abs(parsed.vocalForwardDeltaDb) > 1e-4f)
        nudgeParam("vocalForwardDb", parsed.vocalForwardDeltaDb);
    if (std::abs(parsed.lowEndWeightDeltaDb) > 1e-4f)
        nudgeParam("lowEndWeightDb", parsed.lowEndWeightDeltaDb);
    if (parsed.analogConsoleHint || parsed.cleanModernHint)
    {
        if (auto* flavorParam = apvts.getParameter("studioFlavor"))
        {
            const float targetFlavor = parsed.analogConsoleHint ? 2.0f : 4.0f; // Neve 1073 vs Clean Modern
            flavorParam->beginChangeGesture();
            flavorParam->setValueNotifyingHost(flavorParam->convertTo0to1(targetFlavor));
            flavorParam->endChangeGesture();
        }
    }
    if (parsed.hasFocusRole && (std::abs(parsed.focusGainDeltaDb) > 0.05f || std::abs(parsed.focusWidthDelta) > 0.02f))
    {
        const auto curGenre = static_cast<aiautopan::GenreProfile>(
            std::clamp(static_cast<int>(apvts.getRawParameterValue("genreProfile")->load()),
                       0, aiautopan::PersonalMixTasteStore::kGenreCount - 1));
        const float widthRatio = std::clamp(1.0f + parsed.focusWidthDelta, 0.70f, 1.30f);
        for (int pass = 0; pass < 2; ++pass)
            personalMixTaste.recordRoleOverride(curGenre, parsed.focusRole, parsed.focusGainDeltaDb, widthRatio, 0.0f);
    }

    return parsed;
}

int AIAutoPanAudioProcessor::applyMaskingTemplatePreset(aiautopan::MaskingTemplatePreset preset)
{
    std::vector<aiautopan::MixTrackSnapshot> tracks;
    {
        const std::lock_guard<std::mutex> lock(uiMutex);
        tracks = latestUIState.allTracks;
    }
    const auto rules = aiautopan::generateMaskingTemplateRules(preset, tracks);
    int added = 0;
    for (const auto& rule : rules)
    {
        if (setTrackMaskingRule(rule))
            ++added;
    }
    return added;
}

bool AIAutoPanAudioProcessor::morphReferenceBankAB(float blendB01)
{
    const auto& bankA = refBankSlots[0];
    const auto& bankB = refBankSlots[1];
    if (!bankA || !bankA->valid || !bankB || !bankB->valid)
        return false;
    const float t = std::isfinite(blendB01) ? std::clamp(blendB01, 0.0f, 1.0f) : 0.5f;
    atomicRefMorphB01.store(t, std::memory_order_relaxed);
    const auto morphed = aiautopan::ReferenceProfile::blendProfiles(bankA->profile, bankB->profile, t);
    if (!morphed.valid)
        return false;
    mixBus.publishReferenceTarget(morphed.fileName, morphed.bandEnergies, morphed.avgStereoWidth, true,
                                  morphed.estimatedLufs, morphed.estimatedPlr, morphed.bands24);
    return true;
}

bool AIAutoPanAudioProcessor::saveMixSnapshotSlot(int slotIdx)
{
    if (slotIdx < 0 || slotIdx >= static_cast<int>(aiautopan::MixSnapshotBank::kNumSlots))
        return false;
    std::vector<aiautopan::SharedTrackDirective> dirs;
    {
        const std::lock_guard<std::mutex> lock(uiMutex);
        dirs = pendingWholeSongDirectives;
    }
    if (dirs.empty())
        return false;
    return mixSnapshotBank.saveSlot(static_cast<size_t>(slotIdx), {}, std::move(dirs));
}

bool AIAutoPanAudioProcessor::recallMixSnapshotSlot(int slotIdx)
{
    if (slotIdx < 0 || slotIdx >= static_cast<int>(aiautopan::MixSnapshotBank::kNumSlots))
        return false;
    const auto* slot = mixSnapshotBank.recallSlot(static_cast<size_t>(slotIdx));
    if (slot == nullptr || slot->directives.empty())
        return false;
    return mixBus.publishPerTrackDirectives(slot->directives, false);
}

bool AIAutoPanAudioProcessor::getMixSnapshotSlotPopulated(int slotIdx) const noexcept
{
    return slotIdx >= 0 && mixSnapshotBank.hasSlot(static_cast<size_t>(slotIdx));
}

juce::String AIAutoPanAudioProcessor::getMixSnapshotSlotLabel(int slotIdx) const
{
    if (slotIdx < 0)
        return {};
    const auto* slot = mixSnapshotBank.getSlot(static_cast<size_t>(slotIdx));
    return slot != nullptr ? juce::String(slot->label) : juce::String();
}

bool AIAutoPanAudioProcessor::renameMixSnapshotSlot(int slotIdx, const juce::String& newLabel)
{
    if (slotIdx < 0)
        return false;
    const auto* slot = mixSnapshotBank.getSlot(static_cast<size_t>(slotIdx));
    if (slot == nullptr)
        return false;
    auto dirs = slot->directives;
    return mixSnapshotBank.saveSlot(static_cast<size_t>(slotIdx), newLabel.trim().toStdString(), std::move(dirs));
}

juce::String AIAutoPanAudioProcessor::getMixSnapshotDiffSummary(int slotIdx) const
{
    if (slotIdx < 0)
        return {};
    const auto* targetSlot = mixSnapshotBank.getSlot(static_cast<size_t>(slotIdx));
    if (targetSlot == nullptr || targetSlot->directives.empty())
        return {};
    const int activeIdx = mixSnapshotBank.getActiveSlot();
    const auto* activeSlot = (activeIdx >= 0 && activeIdx != slotIdx)
        ? mixSnapshotBank.getSlot(static_cast<size_t>(activeIdx))
        : nullptr;
    if (activeSlot == nullptr || activeSlot->directives.empty())
        return juce::String(static_cast<int>(targetSlot->directives.size())) + " trk";

    double sumGainDiff = 0.0;
    double sumWidthDiff = 0.0;
    int matched = 0;
    for (const auto& d : targetSlot->directives)
    {
        for (const auto& a : activeSlot->directives)
        {
            if (d.targetInstanceId == a.targetInstanceId)
            {
                sumGainDiff += (d.assignedGainDb - a.assignedGainDb);
                sumWidthDiff += (d.widthAmount - a.widthAmount);
                ++matched;
                break;
            }
        }
    }
    if (matched == 0)
        return juce::String(static_cast<int>(targetSlot->directives.size())) + " trk";
    const double avgGain = sumGainDiff / static_cast<double>(matched);
    const double avgWidth = sumWidthDiff / static_cast<double>(matched);
    return juce::String(matched) + " trk, "
         + (avgGain >= 0.0 ? "+" : "") + juce::String(avgGain, 1) + "dB, "
         + (avgWidth >= 0.0 ? "+" : "") + juce::String(avgWidth, 0) + "%W";
}

bool AIAutoPanAudioProcessor::toggleSurgicalBandExclusion(int bandIdx)
{
    if (bandIdx < 0 || bandIdx >= aiautopan::kNumBands24)
        return false;
    const size_t idx = static_cast<size_t>(bandIdx);
    surgicalExcludedBands[idx] = !surgicalExcludedBands[idx];
    panProcessor.setSurgicalExcludedBands24(surgicalExcludedBands);
    return surgicalExcludedBands[idx];
}

void AIAutoPanAudioProcessor::clearSurgicalBandExclusions()
{
    surgicalExcludedBands.fill(false);
    panProcessor.setSurgicalExcludedBands24(surgicalExcludedBands);
}

void AIAutoPanAudioProcessor::protectVocalPresenceBands24()
{
    for (size_t b = 0; b < aiautopan::kNumBands24; ++b)
    {
        const float hz = aiautopan::kBand24CenterHz[b];
        if (hz >= 2400.0f && hz <= 4100.0f)
            surgicalExcludedBands[b] = true;
    }
    panProcessor.setSurgicalExcludedBands24(surgicalExcludedBands);
}

std::array<bool, aiautopan::kNumBands24> AIAutoPanAudioProcessor::getSurgicalBandExclusions() const noexcept
{
    return surgicalExcludedBands;
}

aiautopan::SectionProblemSpotRefinement AIAutoPanAudioProcessor::applyProblemSpotSectionRefinement(aiautopan::MixSection section)
{
    const auto spots = getProblemSpots();
    const auto ref = aiautopan::refineSectionTargetsFromProblemSpots(section, spots);
    if (ref.extraDeHarshDb < -0.1f)
    {
        if (auto* p = apvts.getParameter("deHarshAmount"))
        {
            const float cur = p->convertFrom0to1(p->getValue());
            const float next = std::clamp(cur + (-ref.extraDeHarshDb) * 8.0f, 0.0f, 100.0f);
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(next));
            p->endChangeGesture();
        }
    }
    if (ref.widthCapScale < 0.99f)
    {
        if (auto* p = apvts.getParameter("widthAmount"))
        {
            const float cur = p->convertFrom0to1(p->getValue());
            const float next = std::clamp(cur * ref.widthCapScale, 0.0f, 200.0f);
            p->beginChangeGesture();
            p->setValueNotifyingHost(p->convertTo0to1(next));
            p->endChangeGesture();
        }
    }
    return ref;
}

bool AIAutoPanAudioProcessor::canUndoLastNaturalLanguagePrompt() const noexcept
{
    const std::lock_guard<std::mutex> lock(nlPromptHistoryMutex);
    return lastNlPromptUndo.valid;
}

bool AIAutoPanAudioProcessor::undoLastNaturalLanguagePrompt()
{
    NlPromptUndoState snap;
    {
        const std::lock_guard<std::mutex> lock(nlPromptHistoryMutex);
        if (!lastNlPromptUndo.valid)
            return false;
        snap = lastNlPromptUndo;
        lastNlPromptUndo.valid = false;
    }
    const auto restoreParam = [this](const char* paramId, float value) {
        if (auto* param = apvts.getParameter(paramId))
        {
            const auto range = apvts.getParameterRange(paramId);
            param->beginChangeGesture();
            param->setValueNotifyingHost(param->convertTo0to1(std::clamp(value, range.start, range.end)));
            param->endChangeGesture();
        }
    };
    restoreParam("mixIntent", static_cast<float>(snap.mixIntent));
    restoreParam("unmaskAmount", snap.unmask);
    restoreParam("deHarshAmount", snap.deHarsh);
    restoreParam("saturationAmount", snap.saturation);
    restoreParam("widthAmount", snap.width);
    restoreParam("vocalForwardDb", snap.vocalForward);
    restoreParam("lowEndWeightDb", snap.lowEndWeight);
    restoreParam("studioFlavor", static_cast<float>(snap.studioFlavor));
    return true;
}

std::vector<juce::String> AIAutoPanAudioProcessor::getRecentNaturalLanguagePrompts() const
{
    const std::lock_guard<std::mutex> lock(nlPromptHistoryMutex);
    return recentNlPrompts;
}

void AIAutoPanAudioProcessor::setKeyTempoOverride(bool pinned, float bpm, int keyRoot)
{
    keyTempoPinned.store(pinned, std::memory_order_relaxed);
    pinnedBpm.store(std::isfinite(bpm) ? std::clamp(bpm, 0.0f, 240.0f) : 0.0f, std::memory_order_relaxed);
    pinnedKeyRoot.store((keyRoot >= -1 && keyRoot < 12) ? keyRoot : -1, std::memory_order_relaxed);
}

void AIAutoPanAudioProcessor::setCustomNeuralStemModelPath(const juce::String& path)
{
    const std::lock_guard<std::mutex> lock(customOnnxMutex);
    customNeuralStemModelPath = path;
}

void AIAutoPanAudioProcessor::setBatchExportPrefs(const BatchExportPrefs& prefs)
{
    const std::lock_guard<std::mutex> lock(customOnnxMutex);
    batchExportPrefs = prefs;
}

AIAutoPanAudioProcessor::BatchExportPrefs AIAutoPanAudioProcessor::getBatchExportPrefs() const
{
    const std::lock_guard<std::mutex> lock(customOnnxMutex);
    return batchExportPrefs;
}

juce::String AIAutoPanAudioProcessor::getCustomNeuralStemModelPath() const
{
    const std::lock_guard<std::mutex> lock(customOnnxMutex);
    return customNeuralStemModelPath;
}

bool AIAutoPanAudioProcessor::setCustomOnnxModels(const juce::String& roleClassifierPath, const juce::String& mixRegressorPath)
{
    bool ok = true;
    {
        const std::lock_guard<std::mutex> lock(customOnnxMutex);
        customRoleClassifierModelPath = roleClassifierPath;
        customMixRegressorModelPath = mixRegressorPath;
    }
    if (roleClassifierPath.isNotEmpty())
    {
        const juce::File f(roleClassifierPath);
        if (f.existsAsFile())
            ok &= onnxRoleClassifier.loadModel(f.getFullPathName().toStdString());
        else
            ok = false;
    }
    if (mixRegressorPath.isNotEmpty())
    {
        const juce::File f(mixRegressorPath);
        if (f.existsAsFile())
            ok &= onnxMixRegressor.loadModel(f.getFullPathName().toStdString());
        else
            ok = false;
    }
    return ok;
}

juce::String AIAutoPanAudioProcessor::getCustomRoleClassifierModelPath() const
{
    const std::lock_guard<std::mutex> lock(customOnnxMutex);
    return customRoleClassifierModelPath;
}

juce::String AIAutoPanAudioProcessor::getCustomMixRegressorModelPath() const
{
    const std::lock_guard<std::mutex> lock(customOnnxMutex);
    return customMixRegressorModelPath;
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new AIAutoPanAudioProcessor();
}
