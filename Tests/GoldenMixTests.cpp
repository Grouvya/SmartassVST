#include "AI/BatchReportJson.h"
#include "AI/OfflineBatchStemRenderer.h"
#include "AI/RenderVerification.h"
#include "AI/RoleLearning.h"

#include <juce_audio_utils/juce_audio_utils.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <memory>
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

constexpr double kRate = 44100.0;
constexpr int kSeconds = 8;
constexpr double kPi = 3.14159265358979323846;

// Deterministic synthetic stems standing in for a small song: nothing here depends on the clock or a random seed from the OS.
juce::AudioBuffer<float> makeKick()
{
    const int n = static_cast<int>(kRate * kSeconds);
    juce::AudioBuffer<float> b(2, n);
    b.clear();
    const int beat = static_cast<int>(kRate * 0.5);
    for (int start = 0; start < n; start += beat)
    {
        for (int i = 0; i < beat && start + i < n; ++i)
        {
            const double t = i / kRate;
            const double freq = 48.0 + 90.0 * std::exp(-t * 38.0);
            const float v = static_cast<float>(0.8 * std::exp(-t * 9.0) * std::sin(2.0 * kPi * freq * t));
            b.setSample(0, start + i, v);
            b.setSample(1, start + i, v);
        }
    }
    return b;
}

juce::AudioBuffer<float> makeBass()
{
    const int n = static_cast<int>(kRate * kSeconds);
    juce::AudioBuffer<float> b(2, n);
    const double notes[] = { 55.0, 55.0, 65.4, 49.0 };
    for (int i = 0; i < n; ++i)
    {
        const double t = i / kRate;
        const double f = notes[static_cast<int>(t / 2.0) % 4];
        const double ph = 2.0 * kPi * f * t;
        const float v = static_cast<float>(0.45 * (std::sin(ph) + 0.35 * std::sin(2.0 * ph) + 0.15 * std::sin(3.0 * ph)));
        b.setSample(0, i, v);
        b.setSample(1, i, v);
    }
    return b;
}

juce::AudioBuffer<float> makeHats()
{
    const int n = static_cast<int>(kRate * kSeconds);
    juce::AudioBuffer<float> b(2, n);
    b.clear();
    std::mt19937 random(12345u);
    std::uniform_real_distribution<float> noise(-1.0f, 1.0f);
    const int step = static_cast<int>(kRate * 0.125);
    float prev = 0.0f;
    for (int start = 0; start < n; start += step)
    {
        for (int i = 0; i < step && start + i < n; ++i)
        {
            const float white = noise(random);
            const float high = white - prev; // crude high-pass keeps the energy up top
            prev = white;
            const float v = 0.25f * high * static_cast<float>(std::exp(-(i / kRate) * 60.0));
            b.setSample(0, start + i, v);
            b.setSample(1, start + i, v);
        }
    }
    return b;
}

juce::AudioBuffer<float> makeWidePad()
{
    const int n = static_cast<int>(kRate * kSeconds);
    juce::AudioBuffer<float> b(2, n);
    for (int i = 0; i < n; ++i)
    {
        const double t = i / kRate;
        const float l = static_cast<float>(0.12 * (std::sin(2.0 * kPi * 261.6 * t) + std::sin(2.0 * kPi * 329.6 * t + 0.4)
                                                    + std::sin(2.0 * kPi * 392.0 * t + 0.9)));
        const float r = static_cast<float>(0.12 * (std::sin(2.0 * kPi * 262.4 * t + 1.7) + std::sin(2.0 * kPi * 328.9 * t + 2.3)
                                                    + std::sin(2.0 * kPi * 392.9 * t + 0.2)));
        b.setSample(0, i, l);
        b.setSample(1, i, r);
    }
    return b;
}

juce::AudioBuffer<float> makeAntiPhaseSynth()
{
    const int n = static_cast<int>(kRate * kSeconds);
    juce::AudioBuffer<float> b(2, n);
    for (int i = 0; i < n; ++i)
    {
        const double t = i / kRate;
        const float v = static_cast<float>(0.3 * (std::sin(2.0 * kPi * 1200.0 * t) + 0.6 * std::sin(2.0 * kPi * 2400.0 * t)
                                                  + 0.4 * std::sin(2.0 * kPi * 3600.0 * t)));
        b.setSample(0, i, v);
        b.setSample(1, i, -v); // Cancels completely when the mix is folded to mono.
    }
    return b;
}

juce::AudioBuffer<float> makeVocal()
{
    const int n = static_cast<int>(kRate * kSeconds);
    juce::AudioBuffer<float> b(2, n);
    for (int i = 0; i < n; ++i)
    {
        const double t = static_cast<double>(i) / kRate;
        const float envelope = static_cast<float>(0.35 + 0.65 * std::pow(
            0.5 + 0.5 * std::sin(2.0 * kPi * 1.7 * t), 2.0));
        const float sample = envelope * 0.12f * (
            0.35f * std::sin(static_cast<float>(2.0 * kPi * 180.0 * t))
            + 0.28f * std::sin(static_cast<float>(2.0 * kPi * 720.0 * t))
            + 0.22f * std::sin(static_cast<float>(2.0 * kPi * 1440.0 * t))
            + 0.15f * std::sin(static_cast<float>(2.0 * kPi * 2880.0 * t)));
        b.setSample(0, i, sample);
        b.setSample(1, i, sample);
    }
    return b;
}

bool writeWav(const juce::File& file, const juce::AudioBuffer<float>& audio)
{
    juce::WavAudioFormat format;
    auto stream = file.createOutputStream();
    if (stream == nullptr)
        return false;
    std::unique_ptr<juce::AudioFormatWriter> writer(format.createWriterFor(stream.get(), kRate, 2, 24, {}, 0));
    if (writer == nullptr)
        return false;
    stream.release();
    return writer->writeFromAudioSampleBuffer(audio, 0, audio.getNumSamples());
}

int countFiles(const juce::File& dir)
{
    return dir.getNumberOfChildFiles(juce::File::findFiles);
}

// Analysis renders of the closed loop go to juce::File::createTempFile names; none may be left behind.
int countScratchRenders()
{
    const auto tmp = juce::File::getSpecialLocation(juce::File::tempDirectory);
    return tmp.getNumberOfChildFiles(juce::File::findFiles, "temp_*.wav")
         + tmp.getNumberOfChildFiles(juce::File::findFiles, "temp_*.flac");
}

const BatchStemSummary* findStem(const BatchRenderResult& r, const std::string& needle)
{
    for (const auto& s : r.stems)
        if (s.name.find(needle) != std::string::npos)
            return &s;
    return nullptr;
}
} // namespace

int main()
{
    const auto root = juce::File::getSpecialLocation(juce::File::tempDirectory)
                          .getNonexistentChildFile("smartass_golden_", {}, false);
    if (root.createDirectory().failed())
    {
        std::cerr << "FAIL: could not create a scratch directory\n";
        return 1;
    }

    const auto kick = root.getChildFile("kick.wav");
    const auto bass = root.getChildFile("bass.wav");
    const auto hats = root.getChildFile("hats.wav");
    const auto pad = root.getChildFile("pad.wav");
    const auto vocal = root.getChildFile("vocal.wav");
    const bool written = writeWav(kick, makeKick()) && writeWav(bass, makeBass())
                      && writeWav(hats, makeHats()) && writeWav(pad, makeWidePad())
                      && writeWav(vocal, makeVocal());
    require(written, "synthetic stems were written");
    {
        // The live classifier reads this analyzer feature; a pulsed kick and a held bass must separate clearly.
        const auto pulseRatioOf = [](const juce::AudioBuffer<float>& audio) {
            SpectralAnalyzer analyzer;
            analyzer.reset(kRate);
            constexpr int hostBlock = 256;
            for (int pos = 0; pos < audio.getNumSamples(); pos += hostBlock)
                analyzer.pushBlock(audio.getReadPointer(0, pos), audio.getReadPointer(1, pos),
                                   std::min(hostBlock, audio.getNumSamples() - pos));
            return analyzer.getLatestFeatures().lowPulseRatio;
        };
        const float kickPulse = pulseRatioOf(makeKick());
        const float bassPulse = pulseRatioOf(makeBass());
        std::cout << "Low-band pulse ratio: kick " << kickPulse << ", bass " << bassPulse << "\n";
        require(makeTemporalRoleEvidence(kickPulse, 40).kickPulseStrength > 0.8f
                    && makeTemporalRoleEvidence(bassPulse, 40).sustainedLowRatio > 0.8f,
                "the analyzer's low-band pulse ratio separates a pulsed kick from a held bass");
    }
    const std::vector<juce::File> stems { kick, bass, hats, pad };
    const int inputFileCount = countFiles(root);
    const int scratchBefore = countScratchRenders();

    BatchRenderOptions options;
    options.format = BatchOutputFormat::Wav24;
    options.loudnessTarget = LoudnessTarget::Streaming;
    const float targetLufs = getLoudnessTargetLufs(options.loudnessTarget);
    const float ceilingDbTp = getLoudnessTargetTruePeakDbTp(options.loudnessTarget);

    // Single pass: loudness, true peak and the mix decisions on known material.
    const auto direct = root.getChildFile("direct.wav");
    const auto first = OfflineBatchStemRenderer::renderStemsBatch(stems, direct, options);
    require(first.success, "direct render succeeds");
    if (first.success)
    {
        std::cout << "Golden direct render: " << first.masterIntegratedLufs << " LUFS, "
                  << first.masterMaxTruePeakDbTp << " dBTP, penalty " << first.finalPenalty << "\n";
        require(std::abs(first.masterIntegratedLufs - targetLufs) <= 1.0f, "master lands within 1 LU of the target");
        require(first.masterMaxTruePeakDbTp <= ceilingDbTp + 0.1f, "master respects the true-peak ceiling");
        require(first.stems.size() == stems.size(), "every stem has a summary");
        require(first.verification.valid && first.verification.getTechnicalChecksAvailable() >= 3,
                "the written master was independently measured");
        for (const auto& s : first.stems)
            std::cout << "  stem " << s.name << ": " << s.roleName << " (" << s.roleConfidence << "), pan " << s.pan
                      << ", gain " << s.gainDb << " dB\n";

        const auto* kickSummary = findStem(first, "kick");
        const auto* bassSummary = findStem(first, "bass");
        require(kickSummary != nullptr && bassSummary != nullptr, "stem summaries are named after their files");
        if (kickSummary != nullptr && bassSummary != nullptr)
        {
            require(std::abs(kickSummary->pan) < 0.08f && std::abs(bassSummary->pan) < 0.08f, "kick and bass stay centred");
            require(static_cast<InstrumentRole>(kickSummary->role) == InstrumentRole::Kick,
                    "temporal low-end evidence distinguishes the pulsed kick from sustained sub material");
            require(isBassFamilyRole(static_cast<InstrumentRole>(bassSummary->role)),
                    "the bass is recognised as part of the bass family");
            require(!kickSummary->reasons.empty() && kickSummary->reasons.front().rfind("Role:", 0) == 0,
                    "each stem explains its role first");
        }
    }

    // The mix must be reproducible: same input, same settings, same measurements.
    const auto again = root.getChildFile("again.wav");
    const auto second = OfflineBatchStemRenderer::renderStemsBatch(stems, again, options);
    require(second.success && std::abs(second.masterIntegratedLufs - first.masterIntegratedLufs) < 0.01f
                && std::abs(second.masterMaxTruePeakDbTp - first.masterMaxTruePeakDbTp) < 0.01f
                && second.stems.size() == first.stems.size(),
            "rendering twice gives the same measurements");
    for (size_t i = 0; i < std::min(first.stems.size(), second.stems.size()); ++i)
        require(first.stems[i].role == second.stems[i].role && std::abs(first.stems[i].pan - second.stems[i].pan) < 1.0e-4f
                    && std::abs(first.stems[i].gainDb - second.stems[i].gainDb) < 1.0e-4f,
                "mix decisions are deterministic");

    // Closed loop: never worse than the baseline it started from, and leaves nothing behind.
    BatchRenderOptions loop = options;
    loop.closedLoopPasses = 2;
    const auto looped = root.getChildFile("looped.wav");
    std::atomic<float> progress { 0.0f };
    const auto closed = OfflineBatchStemRenderer::renderStemsBatch(stems, looped, loop, &progress);
    require(closed.success && looped.existsAsFile(), "closed-loop render writes the master");
    if (closed.success)
    {
        std::cout << "Golden closed loop: " << closed.closedLoopRenders << " renders, penalty " << closed.baselinePenalty
                  << " -> " << closed.finalPenalty << "\n";
        require(closed.closedLoopRenders >= 1, "the closed loop reports how many renders it measured");
        require(closed.finalPenalty <= closed.baselinePenalty + 1.0e-4f, "the closed loop never keeps a worse render");
        require(std::abs(closed.masterIntegratedLufs - targetLufs) <= 1.0f, "the closed-loop master still hits the target");
        require(closed.summaryReport.find("Closed-loop check") != std::string::npos, "the summary reports the closed-loop outcome");
        require(progress.load() >= 0.999f, "progress reaches the end");
        const auto measured = RenderVerificationAnalyzer::analyzeFile(looped, targetLufs, true, ceilingDbTp);
        require(measured.valid && std::abs(measured.integratedLufs - closed.masterIntegratedLufs) < 0.01f,
                "the reported master is the file on disk");
    }

    // JSON report is valid and carries the facts a script needs.
    const auto json = buildBatchReportJson(closed, stems, looped, loop);
    const auto parsed = juce::JSON::parse(json);
    const auto* object = parsed.getDynamicObject();
    require(object != nullptr, "the JSON report parses");
    if (object != nullptr)
    {
        require(static_cast<int>(object->getProperty("schemaVersion")) == 1, "report declares its schema version");
        require(static_cast<bool>(object->getProperty("success")), "report carries success");
        require(object->getProperty("stems").getArray() != nullptr && object->getProperty("stems").getArray()->size() == 4,
                "report lists every stem");
        require(object->getProperty("loudness").getDynamicObject() != nullptr
                    && object->getProperty("loudness").getDynamicObject()->getProperty("integratedLufs").isDouble(),
                "report carries measured loudness");
        require(object->getProperty("closedLoop").getDynamicObject() != nullptr, "report carries the closed-loop outcome");
    }

    // Material that falls apart in mono forces the closed loop to act; it must act within its limits and keep the better render.
    const auto phasey = root.getChildFile("phasey.wav");
    require(writeWav(phasey, makeAntiPhaseSynth()), "anti-phase stem was written");
    const std::vector<juce::File> troubled { bass, hats, phasey };
    BatchRenderOptions once = options;
    BatchRenderOptions twice = options;
    twice.closedLoopPasses = 2;
    const auto troubledOnce = OfflineBatchStemRenderer::renderStemsBatch(troubled, root.getChildFile("troubled-once.wav"), once);
    const auto troubledLoop = OfflineBatchStemRenderer::renderStemsBatch(troubled, root.getChildFile("troubled-loop.wav"), twice);
    require(troubledOnce.success && troubledLoop.success, "troubled material renders");
    if (troubledOnce.success && troubledLoop.success)
    {
        std::cout << "Golden anti-phase: single pass mono fold " << troubledOnce.verification.monoFoldLossDb
                  << " dB (penalty " << troubledOnce.finalPenalty << "); closed loop " << troubledLoop.closedLoopRenders
                  << " renders, mono fold " << troubledLoop.verification.monoFoldLossDb << " dB, penalty "
                  << troubledLoop.baselinePenalty << " -> " << troubledLoop.finalPenalty << "\n";
        require(troubledLoop.baselinePenalty > 0.5f, "mono-incompatible material is measured as a problem");
        require(troubledLoop.closedLoopRenders >= 2 && troubledLoop.appliedCorrection.needed, "the closed loop re-rendered the troubled mix");
        require(troubledLoop.finalPenalty < troubledLoop.baselinePenalty - 0.2f, "the correction measurably improves the troubled mix");
        require(troubledLoop.verification.upperMidMonoFoldDb > troubledOnce.verification.upperMidMonoFoldDb, "the 2-6 kHz mono fold-down improved");
        require(troubledLoop.finalPenalty <= troubledLoop.baselinePenalty + 1.0e-4f, "the kept render is never worse than the baseline");
        require(troubledLoop.appliedCorrection.widthScale >= MixCorrectionPlan::kMinWidthScale
                    && troubledLoop.appliedCorrection.spreadScale >= MixCorrectionPlan::kMinSpreadScale,
                "applied corrections respect their limits");
        require(std::abs(troubledLoop.masterIntegratedLufs - targetLufs) <= 1.0f, "the corrected master still hits the loudness target");
    }

    // Learned corrections are accepted by the renderer and do not break a render.
    RoleCorrectionStore taught;
    taught.add({ 0.3f, 0.3f, 0.2f, 0.1f, 0.05f, 0.02f, 0.01f, 0.01f, 0.4f, 0.2f, 0.1f, 0.5f }, 11);
    BatchRenderOptions learnedOptions = options;
    learnedOptions.learnedRoles = std::make_shared<const RoleCorrectionStore>(taught);
    const auto learnedOut = root.getChildFile("learned.wav");
    require(OfflineBatchStemRenderer::renderStemsBatch(stems, learnedOut, learnedOptions).success,
            "a render using learned role corrections succeeds");

    // A closed-loop render must refuse to overwrite one of its inputs and leave it untouched.
    const auto kickSize = kick.getSize();
    juce::MemoryBlock kickBytes;
    kick.loadFileAsData(kickBytes);
    const auto aliased = OfflineBatchStemRenderer::renderStemsBatch(stems, kick, loop);
    juce::MemoryBlock kickAfter;
    kick.loadFileAsData(kickAfter);
    require(!aliased.success && kick.getSize() == kickSize && kickAfter == kickBytes,
            "an output that aliases an input is rejected and the input is untouched");

    // Closed loop with stem export: the chosen settings are rendered for real, so every stem file must exist.
    BatchRenderOptions exporting = loop;
    exporting.exportIndividualStems = true;
    const auto exportedMaster = root.getChildFile("exported.wav");
    const auto exportResult = OfflineBatchStemRenderer::renderStemsBatch(stems, exportedMaster, exporting);
    require(exportResult.success && exportedMaster.existsAsFile(), "closed-loop render with stem export writes the master");
    require(exportResult.exportedStemFilesCount == static_cast<int>(stems.size())
                && root.getChildFile("exported_AI_Stems").getNumberOfChildFiles(juce::File::findFiles, "*.wav") == static_cast<int>(stems.size()),
            "closed-loop render with stem export writes every stem");

    BatchRenderOptions variantOptions = options;
    variantOptions.exportMixVariants = true;
    const auto variantMaster = root.getChildFile("variants.wav");
    const auto variantResult = OfflineBatchStemRenderer::renderStemsBatch(
        { kick, bass, hats, pad, vocal }, variantMaster, variantOptions);
    require(variantResult.success && variantResult.alternateMixFiles.size() == 3,
            "alternate mixes render with one approved mix plan");
    if (variantResult.success)
        for (const auto& path : variantResult.alternateMixFiles)
            require(juce::File(path).existsAsFile(), "each alternate mix file is written");

    // New delivery targets (Broadcast -23 LUFS, Vinyl -9 LUFS) + tail padding regression checks.
    {
        BatchRenderOptions bcastOpts = options;
        bcastOpts.loudnessTarget = LoudnessTarget::Broadcast;
        bcastOpts.exportTailSeconds = 1.0f;
        const auto bcastFile = root.getChildFile("broadcast_tail.wav");
        const auto bcastRes = OfflineBatchStemRenderer::renderStemsBatch(stems, bcastFile, bcastOpts);
        require(bcastRes.success && bcastFile.existsAsFile(), "Broadcast -23 LUFS + 1s tail render succeeds");
        if (bcastRes.success)
        {
            require(bcastRes.masterMaxTruePeakDbTp <= -0.9f, "Broadcast master respects -1.0 dBTP ceiling");
            require(bcastRes.totalRenderedSamples > first.totalRenderedSamples + 40000,
                    "1s tail padding extends rendered master duration cleanly");
        }

        BatchRenderOptions vinylOpts = options;
        vinylOpts.loudnessTarget = LoudnessTarget::VinylMaster;
        vinylOpts.genre = GenreProfile::TechnoHouse;
        const auto vinylFile = root.getChildFile("vinyl_techno.wav");
        const auto vinylRes = OfflineBatchStemRenderer::renderStemsBatch(stems, vinylFile, vinylOpts);
        require(vinylRes.success && vinylFile.existsAsFile(), "Vinyl -9 LUFS Techno render succeeds");
        if (vinylRes.success)
            require(vinylRes.masterMaxTruePeakDbTp <= -0.9f, "Vinyl master respects -1.0 dBTP ceiling");
    }

    // A cancelled render reports so and leaves no half-written files.
    const auto cancelled = root.getChildFile("cancelled.wav");
    const int before = countFiles(root);
    std::atomic<bool> cancel { true };
    const auto cancelResult = OfflineBatchStemRenderer::renderStemsBatch(stems, cancelled, loop, nullptr, &cancel);
    require(!cancelResult.success && cancelResult.cancelled && !cancelled.exists(), "a cancelled closed-loop render stops cleanly");
    require(countFiles(root) == before, "a cancelled render leaves no stray files");

    // A failed closed-loop render leaves the temp directory as it found it.
    const auto missing = root.getChildFile("not-there.wav");
    const auto failed = OfflineBatchStemRenderer::renderStemsBatch({ missing }, root.getChildFile("failed.wav"), loop);
    require(!failed.success && !root.getChildFile("failed.wav").exists(), "unreadable input fails without writing a master");

    require(countScratchRenders() == scratchBefore, "the closed loop leaves no temporary renders behind");
    std::cout << "Golden mix files created: " << (countFiles(root) - inputFileCount) << "\n";
    root.deleteRecursively();

    if (failures != 0)
    {
        std::cerr << failures << " golden mix check(s) failed.\n";
        return 1;
    }
    std::cout << "Golden mix tests passed.\n";
    return 0;
}
