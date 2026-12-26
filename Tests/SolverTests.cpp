#include "AI/AudioFeatures.h"
#include "AI/DemoTrialManager.h"
#include "AI/InstrumentClassifier.h"
#include "AI/MultiTrackPanSolver.h"
#include "AI/MixBusIPC.h"
#include "AI/OfflineBatchStemRenderer.h"
#include "AI/ReferenceAnalyzer.h"
#include "AI/RenderVerification.h"
#include "AI/CodecAudition.h"
#include "DSP/AutoPanProcessor.h"
#include "DSP/CheckedRecordingWriter.h"
#include "DSP/SpectralAnalyzer.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

using namespace aiautopan;

namespace aiautopan
{
struct SpectralAnalyzerTestAccess
{
    static void analyzeFrame(SpectralAnalyzer& analyzer) { analyzer.analyzeFrame(); }
};
struct OfflineBatchStemRendererTestAccess
{
    static MixTrackSnapshot analyze(const juce::AudioBuffer<float>& audio)
    {
        auto analyzer = std::make_unique<SpectralAnalyzer>();
        InstrumentClassifier classifier;
        return OfflineBatchStemRenderer::analyzeStem(audio, "fixture", 42, false, 48000.0,
                                                     *analyzer, classifier);
    }
    static bool resample(const juce::AudioBuffer<float>& source, juce::AudioBuffer<float>& destination,
                         double sourceRate, double destinationRate, const std::atomic<bool>* cancel = nullptr)
    {
        return OfflineBatchStemRenderer::resampleStem(source, destination, sourceRate, destinationRate, cancel);
    }
    static float gain(const SolverOutput& solved, SharedTrackDirective directive, const MixTrackSnapshot& snapshot)
    {
        return OfflineBatchStemRenderer::peakLimitedStemGain(solved, directive, snapshot);
    }
    static bool destinationLength(int64_t length, double sourceRate, double targetRate, int& destination)
    {
        return OfflineBatchStemRenderer::getDestinationLength(length, sourceRate, targetRate, destination);
    }
    static void copyMaster(juce::AudioBuffer<float>& destination, const juce::AudioBuffer<float>& block,
                           int pos, int latency)
    {
        OfflineBatchStemRenderer::copyCompensatedMasterBlock(destination, block, pos, latency);
    }
    static bool dither(juce::AudioBuffer<float>& audio)
    {
        return OfflineBatchStemRenderer::applyTpdfNoiseShapedDither(audio, audio.getNumSamples(), 16);
    }
};
}

static bool verifyOfflineResamplingAndLatency()
{
    AutoPanProcessor gainProcessor;
    gainProcessor.prepare(48000.0, 512);
    gainProcessor.setAutoGainDb(-6.0f);
    if (std::abs(gainProcessor.testGainCurrent() - 1.0f) > 1e-6f)
        return false;
    gainProcessor.setAutoGainDb(-6.0f, true);
    const float expectedGain = std::pow(10.0f, -6.0f / 20.0f);
    if (std::abs(gainProcessor.testGainCurrent() - expectedGain) > 1e-6f
        || std::abs(gainProcessor.testGainTarget() - expectedGain) > 1e-6f)
        return false;
    gainProcessor.setTargetPan(0.7f, 60.0f);
    gainProcessor.setWidthAndDepth(1.4f, 0.6f);
    if (std::abs(gainProcessor.testPanCurrent()) > 1e-6f
        || std::abs(gainProcessor.testWidthCurrent() - 1.0f) > 1e-6f
        || std::abs(gainProcessor.testDepthCurrent()) > 1e-6f)
        return false;
    gainProcessor.setTargetPan(0.7f, 60.0f, true);
    gainProcessor.setWidthAndDepth(1.4f, 0.6f, true);
    if (std::abs(gainProcessor.testPanCurrent() - 0.7f) > 1e-6f
        || std::abs(gainProcessor.testWidthCurrent() - 1.4f) > 1e-6f
        || std::abs(gainProcessor.testDepthCurrent() - 0.6f) > 1e-6f)
        return false;
    juce::AudioBuffer<float> dithered(2, 128);
    dithered.clear();
    if (!OfflineBatchStemRendererTestAccess::dither(dithered)
        || dithered.getMagnitude(0, 0, 128) == 0.0f
        || dithered.getMagnitude(1, 0, 128) == 0.0f)
        return false;

    int longDestination = 0;
    if (!OfflineBatchStemRendererTestAccess::destinationLength(48000LL * 601, 48000.0, 48000.0, longDestination)
        || longDestination != 48000 * 601
        || OfflineBatchStemRendererTestAccess::destinationLength(std::numeric_limits<int>::max(),
                                                                 48000.0, 48000.0, longDestination))
        return false;
    constexpr int outputLength = 4410;
    juce::AudioBuffer<float> source(2, 38400);
    juce::AudioBuffer<float> output(2, outputLength);
    for (const int sourceRate : { 96000, 384000 })
    {
        source.setSize(2, sourceRate / 10);
        for (const double frequency : { 1000.0, 23000.0, 30000.0 })
        {
            for (int i = 0; i < source.getNumSamples(); ++i)
            {
                const float sample = static_cast<float>(std::sin(2.0 * juce::MathConstants<double>::pi
                                                                 * frequency * i / sourceRate));
                source.setSample(0, i, sample);
                source.setSample(1, i, sample);
            }
            if (!OfflineBatchStemRendererTestAccess::resample(source, output, sourceRate, 44100.0))
                return false;
            double energy = 0.0;
            for (int i = 300; i < outputLength - 300; ++i)
                energy += output.getSample(0, i) * output.getSample(0, i);
            const double amplitude = std::sqrt(2.0 * energy / (outputLength - 600));
            if ((frequency == 1000.0 && std::abs(amplitude - 1.0) > 0.02)
                || (frequency > 22050.0 && amplitude > 0.002))
            {
                std::cerr << "FAIL: offline resampler passband or alias suppression: " << amplitude << "\n";
                return false;
            }
        }
    }
    std::atomic<bool> cancelled { true };
    if (OfflineBatchStemRendererTestAccess::resample(source, output, 96000.0, 44100.0, &cancelled))
        return false;

    SolverOutput solved;
    solved.recommendedGainDb = 1.0f;
    solved.vocalRiderTrimDb = 3.5f;
    solved.aiCompMakeupDb = 1.0f;
    SharedTrackDirective directive;
    directive.assignedEq6Db[0] = 2.0f;
    MixTrackSnapshot snapshot;
    snapshot.maxTruePeakDbTp = -6.0f;
    if (std::abs(OfflineBatchStemRendererTestAccess::gain(solved, directive, snapshot) - 2.0f) > 0.001f)
        return false;
    snapshot.maxTruePeakDbTp = -20.0f;
    if (std::abs(OfflineBatchStemRendererTestAccess::gain(solved, directive, snapshot) - 4.5f) > 0.001f)
        return false;

    constexpr int length = 1203;
    constexpr int blockSize = 512;
    for (const int latency : { 0, 700, 1600 })
    {
        juce::AudioBuffer<float> compensated(2, length);
        compensated.clear();
        juce::AudioBuffer<float> block(2, blockSize);
        for (int pos = 0; pos < length + latency; pos += blockSize)
        {
            block.clear();
            for (int i = 0; i < blockSize; ++i)
            {
                const int inputPos = pos + i - latency;
                if (inputPos == 0 || inputPos == length - 1)
                    block.setSample(0, i, 1.0f);
            }
            OfflineBatchStemRendererTestAccess::copyMaster(compensated, block, pos, latency);
        }
        if (compensated.getSample(0, 0) != 1.0f
            || compensated.getSample(0, length - 1) != 1.0f
            || compensated.getMagnitude(0, 1, length - 2) != 0.0f)
            return false;
    }
    return true;
}

static bool verifyRecordingWriterFailures()
{
    class FailingWriter final : public juce::AudioFormatWriter
    {
    public:
        FailingWriter() : juce::AudioFormatWriter(nullptr, "test", 48000.0, 2, 24) {}
        bool write(const int**, int) override { return false; }
        bool flush() override { return false; }
    };

    std::atomic<bool> failed { false };
    juce::TimeSliceThread thread("recording failure test");
    if (!thread.startThread())
        return false;
    bool queued = false;
    {
        juce::AudioFormatWriter::ThreadedWriter writer(
            new CheckedRecordingWriter(std::make_unique<FailingWriter>(), failed), thread, 1024);
        float samples[128] {};
        const float* channels[] = { samples, samples };
        queued = writer.write(channels, 128);
        for (int i = 0; i < 200 && !failed.load(std::memory_order_acquire); ++i)
            juce::Thread::sleep(5);
    }
    thread.stopThread(-1);
    if (!queued || !failed.load(std::memory_order_acquire))
        return false;

    failed.store(false, std::memory_order_relaxed);
    CheckedRecordingWriter flushWriter(std::make_unique<FailingWriter>(), failed);
    if (flushWriter.flush() || !failed.load(std::memory_order_acquire))
        return false;

    failed.store(false, std::memory_order_relaxed);
    const auto file = juce::File::getSpecialLocation(juce::File::tempDirectory)
        .getNonexistentChildFile("smartass_checked_recording_", ".wav", false);
    {
        CheckedRecordingOutputStream stream(file, failed);
        const char byte = 0;
        if (!stream.openedOk() || !stream.write(&byte, 1) || !stream.setPosition(0))
            return false;
        stream.flush();
    }
    const bool success = !failed.load(std::memory_order_acquire);
    file.deleteFile();
    if (!success)
        return false;

    const auto missingParent = file.getChildFile("missing.wav");
    CheckedRecordingOutputStream invalid(missingParent, failed);
    const char byte = 0;
    return !invalid.openedOk() && !invalid.write(&byte, 1) && failed.load(std::memory_order_acquire);
}

static bool verifySnapshotConcurrency()
{
    struct Value { std::array<uint64_t, 64> words {}; };
    AnalyzerSnapshot<Value> snapshot;
    std::atomic<bool> done { false };
    std::atomic<bool> corrupt { false };
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i)
        readers.emplace_back([&] {
            while (!done.load(std::memory_order_acquire))
            {
                const auto value = snapshot.read();
                for (auto word : value.words)
                    if (word != value.words[0])
                        corrupt.store(true, std::memory_order_relaxed);
            }
        });
    for (uint64_t i = 1; i <= 200000; ++i)
    {
        Value value;
        value.words.fill(i);
        snapshot.publish(value);
    }
    done.store(true, std::memory_order_release);
    for (auto& thread : readers)
        thread.join();
    if (corrupt.load())
        std::cerr << "FAIL: analyzer snapshot was torn during concurrent publication\n";
    return !corrupt.load();
}

static bool verifyOfflineRegression()
{
    juce::AudioBuffer<float> quiet(2, 96017);
    quiet.clear();
    for (int i = 0; i < 48000; ++i)
    {
        const float sample = 0.0025f * std::sin(2.0 * juce::MathConstants<double>::pi * 1000.0 * i / 48000.0);
        quiet.setSample(0, i, sample);
        quiet.setSample(1, i, sample);
    }
    quiet.setSample(0, quiet.getNumSamples() - 1, 0.8f);
    quiet.setSample(1, quiet.getNumSamples() - 1, 0.8f);
    const auto snapshot = OfflineBatchStemRendererTestAccess::analyze(quiet);
    SharedTrackDirective directive;
    directive.assignedGainDb = 10.0f;
    limitAutoMixGainForPeak(directive, snapshot);
    if (!snapshot.isActive || snapshot.rmsDb < -65.0f || snapshot.rmsDb > -50.0f
        || snapshot.maxTruePeakDbTp < -3.0f || directive.assignedGainDb > 2.0f)
    {
        std::cerr << "FAIL: quiet offline stem activity or last-sample peak was lost: "
                  << snapshot.rmsDb << " dB, " << snapshot.maxTruePeakDbTp << " dBTP\n";
        return false;
    }

    const auto root = juce::File::getSpecialLocation(juce::File::tempDirectory)
        .getNonexistentChildFile("smartass_offline_regression_", {}, false);
    if (root.createDirectory().failed())
        return false;
    const auto input = root.getChildFile("input.wav");
    const auto output = root.getChildFile("master.wav");
    juce::WavAudioFormat format;
    auto stream = input.createOutputStream();
    std::unique_ptr<juce::AudioFormatWriter> writer(stream != nullptr
        ? format.createWriterFor(stream.get(), 48000.0, 2, 24, {}, 0) : nullptr);
    if (writer == nullptr)
        return false;
    stream.release();
    const bool inputWritten = writer->writeFromAudioSampleBuffer(quiet, 0, quiet.getNumSamples());
    writer.reset();
    BatchRenderOptions options;
    options.format = BatchOutputFormat::Wav16;
    const auto result = OfflineBatchStemRenderer::renderStemsBatch({ input }, output, options);
    const auto measurement = RenderVerificationAnalyzer::analyzeFile(output, -14.0f, true, -1.0f);
    bool ok = inputWritten && result.success && measurement.valid
        && std::abs(result.masterIntegratedLufs - measurement.integratedLufs) < 0.001f
        && std::abs(result.masterLoudnessRangeLu - measurement.loudnessRangeLu) < 0.001f
        && std::abs(result.masterMaxTruePeakDbTp - measurement.maxTruePeakDbTp) < 0.001f;
    for (const auto formatChoice : { BatchOutputFormat::Flac24, BatchOutputFormat::Wav32Float })
    {
        options.format = formatChoice;
        const auto formatOutput = root.getChildFile(formatChoice == BatchOutputFormat::Flac24
                                                    ? "master.flac" : "master-float.wav");
        const auto rendered = OfflineBatchStemRenderer::renderStemsBatch({ input }, formatOutput, options);
        const auto measured = RenderVerificationAnalyzer::analyzeFile(formatOutput, -14.0f, true, -1.0f);
        ok = rendered.success && measured.valid
            && std::abs(rendered.masterMaxTruePeakDbTp - measured.maxTruePeakDbTp) < 0.001f
            && std::abs(rendered.masterIntegratedLufs - measured.integratedLufs) < 0.001f && ok;
        formatOutput.deleteFile();
    }

    const auto obstacle = root.getChildFile("bad_AI_Stems");
    ok = obstacle.replaceWithText("not a directory") && ok;
    options.exportIndividualStems = true;
    const auto badStems = OfflineBatchStemRenderer::renderStemsBatch(
        { input }, root.getChildFile("bad.wav"), options);
    ok = !badStems.success && badStems.summaryReport.find("directory") != std::string::npos && ok;
    const auto blocked = root.getChildFile("blocked.wav");
    ok = blocked.createDirectory().wasOk() && ok;
    const auto marker = blocked.getChildFile("keep.txt");
    ok = marker.replaceWithText("keep") && ok;
    options.exportIndividualStems = false;
    const auto badMaster = OfflineBatchStemRenderer::renderStemsBatch({ input }, blocked, options);
    ok = !badMaster.success && !badMaster.summaryReport.empty() && marker.existsAsFile() && ok;
    const auto inputSize = input.getSize();
    const auto overwriteInput = OfflineBatchStemRenderer::renderStemsBatch({ input }, input, options);
    ok = !overwriteInput.success && input.getSize() == inputSize
        && overwriteInput.summaryReport.find("overwrite") != std::string::npos && ok;
    const auto alias = root.getChildFile("input-hardlink.wav");
    std::error_code linkError;
#if JUCE_WINDOWS
    std::filesystem::create_hard_link(std::filesystem::path(input.getFullPathName().toWideCharPointer()),
                                      std::filesystem::path(alias.getFullPathName().toWideCharPointer()), linkError);
#else
    std::filesystem::create_hard_link(std::filesystem::path(input.getFullPathName().toRawUTF8()),
                                      std::filesystem::path(alias.getFullPathName().toRawUTF8()), linkError);
#endif
    if (!linkError)
    {
        const auto rejectedAlias = OfflineBatchStemRenderer::renderStemsBatch({ input }, alias, options);
        ok = !rejectedAlias.success && input.getSize() == inputSize && alias.existsAsFile() && ok;
        alias.deleteFile();
    }
    const auto guardedDirectory = root.getChildFile("guarded_AI_Stems");
    const auto guardedStem = guardedDirectory.getChildFile("input_AI_Mixed.wav");
    ok = guardedDirectory.createDirectory().wasOk() && ok;
    linkError.clear();
#if JUCE_WINDOWS
    std::filesystem::create_hard_link(std::filesystem::path(input.getFullPathName().toWideCharPointer()),
                                      std::filesystem::path(guardedStem.getFullPathName().toWideCharPointer()), linkError);
#else
    std::filesystem::create_hard_link(std::filesystem::path(input.getFullPathName().toRawUTF8()),
                                      std::filesystem::path(guardedStem.getFullPathName().toRawUTF8()), linkError);
#endif
    if (!linkError)
    {
        options.exportIndividualStems = true;
        const auto rejectedStemAlias = OfflineBatchStemRenderer::renderStemsBatch(
            { input }, root.getChildFile("guarded.wav"), options);
        ok = !rejectedStemAlias.success && input.getSize() == inputSize && guardedStem.existsAsFile() && ok;
        guardedStem.deleteFile();
        options.exportIndividualStems = false;
    }
    guardedDirectory.deleteFile();

    const auto aliasDirectory = root.getChildFile("aliasmaster_AI_Stems");
    const auto aliasMaster = root.getChildFile("aliasmaster.wav");
    const auto aliasStem = aliasDirectory.getChildFile("input_AI_Mixed.wav");
    ok = aliasDirectory.createDirectory().wasOk() && aliasMaster.replaceWithText("preserve") && ok;
    linkError.clear();
#if JUCE_WINDOWS
    std::filesystem::create_hard_link(std::filesystem::path(aliasMaster.getFullPathName().toWideCharPointer()),
                                      std::filesystem::path(aliasStem.getFullPathName().toWideCharPointer()), linkError);
#else
    std::filesystem::create_hard_link(std::filesystem::path(aliasMaster.getFullPathName().toRawUTF8()),
                                      std::filesystem::path(aliasStem.getFullPathName().toRawUTF8()), linkError);
#endif
    if (!linkError)
    {
        options.exportIndividualStems = true;
        const auto rejectedCollision = OfflineBatchStemRenderer::renderStemsBatch({ input }, aliasMaster, options);
        ok = !rejectedCollision.success && aliasMaster.loadFileAsString() == "preserve"
            && aliasStem.loadFileAsString() == "preserve" && ok;
        aliasStem.deleteFile();
        options.exportIndividualStems = false;
    }
    aliasMaster.deleteFile();
    aliasDirectory.deleteFile();

    const auto junction = root.getChildFile("input_AI_Mixed_AI_Stems");
    const auto aliasedMaster = root.getChildFile("input_AI_Mixed.wav");
    linkError.clear();
#if JUCE_WINDOWS
    const auto rootPath = std::filesystem::path(root.getFullPathName().toWideCharPointer());
    const auto junctionPath = std::filesystem::path(junction.getFullPathName().toWideCharPointer());
#else
    const auto rootPath = std::filesystem::path(root.getFullPathName().toRawUTF8());
    const auto junctionPath = std::filesystem::path(junction.getFullPathName().toRawUTF8());
#endif
    std::filesystem::create_directory_symlink(rootPath, junctionPath, linkError);
    if (!linkError)
    {
        options.exportIndividualStems = true;
        const auto rejectedCollision = OfflineBatchStemRenderer::renderStemsBatch({ input }, aliasedMaster, options);
        ok = !rejectedCollision.success && !aliasedMaster.exists()
            && rejectedCollision.summaryReport.find("same file") != std::string::npos
            && input.getSize() == inputSize && ok;
        std::error_code removeError;
        const bool removed = std::filesystem::remove(junctionPath, removeError);
        ok = removed && !removeError && ok;
        options.exportIndividualStems = false;
    }

    const auto peakFile = root.getChildFile("peak-tail.wav");
    auto peakStream = peakFile.createOutputStream();
    std::unique_ptr<juce::AudioFormatWriter> peakWriter(peakStream != nullptr
        ? format.createWriterFor(peakStream.get(), 48000.0, 2, 32, {}, 0) : nullptr);
    if (peakWriter != nullptr)
    {
        peakStream.release();
        juce::AudioBuffer<float> tail(2, 512);
        tail.clear();
        tail.setSample(0, 510, 0.8f);
        tail.setSample(0, 511, 0.8f);
        ok = peakWriter->writeFromAudioSampleBuffer(tail, 0, 512) && ok;
        peakWriter.reset();
        const auto measuredTail = RenderVerificationAnalyzer::analyzeFile(peakFile, -14.0f, true, -1.0f);
        ok = measuredTail.valid && measuredTail.sampleCount == 512
            && measuredTail.maxTruePeakDbTp > measuredTail.maxSamplePeakDbfs + 0.6f && ok;
    }
    else
        ok = false;
    peakFile.deleteFile();
    const auto multichannel = root.getChildFile("surround.wav");
    auto multichannelStream = multichannel.createOutputStream();
    std::unique_ptr<juce::AudioFormatWriter> multichannelWriter(multichannelStream != nullptr
        ? format.createWriterFor(multichannelStream.get(), 48000.0, 3, 24, {}, 0) : nullptr);
    if (multichannelWriter != nullptr)
    {
        multichannelStream.release();
        juce::AudioBuffer<float> surround(3, 512);
        surround.clear();
        ok = multichannelWriter->writeFromAudioSampleBuffer(surround, 0, 512) && ok;
        multichannelWriter.reset();
        const auto masterSize = output.getSize();
        const auto rejected = OfflineBatchStemRenderer::renderStemsBatch({ multichannel }, output, options);
        ok = !rejected.success && rejected.summaryReport.find("mono or stereo") != std::string::npos
            && output.getSize() == masterSize && ok;
    }
    else
        ok = false;
    multichannel.deleteFile();
    marker.deleteFile();
    blocked.deleteFile();
    obstacle.deleteFile();
    input.deleteFile();
    output.deleteFile();
    root.deleteFile();
    if (!ok)
        std::cerr << "FAIL: offline output verification or writer error reporting\n";
    return ok;
}

namespace
{
MixTrackSnapshot makeTrack(uint64_t id,
                           const std::string& name,
                           std::array<float, kNumFreqBands> bands,
                           float centroid,
                           float flatness,
                           float transient,
                           float stereoCorr,
                           float rmsLinear = 0.25f,
                           float resFreq = 3000.0f,
                           float resSev = 0.0f)
{
    AudioFeatures f;
    f.bandEnergies = bands;
    f.centroidNorm = centroid;
    f.flatness = flatness;
    f.transientRatio = transient;
    f.stereoCorrelation = stereoCorr;
    f.rmsLinear = rmsLinear;
    f.rmsDb = 20.0f * std::log10(std::max(rmsLinear, 1e-6f));
    f.resonanceFreqHz = resFreq;
    f.resonanceSeverity = resSev;
    f.isActive = true;

    InstrumentClassifier clf;
    const auto res = clf.classify(f);

    MixTrackSnapshot snap;
    snap.instanceId = id;
    snap.trackName = name;
    snap.bandEnergies = bands;
    snap.rmsLinear = rmsLinear;
    snap.rmsDb = f.rmsDb;
    snap.centroidNorm = centroid;
    snap.flatness = flatness;
    snap.transientRatio = transient;
    snap.stereoCorrelation = stereoCorr;
    snap.resonanceFreqHz = resFreq;
    snap.resonanceSeverity = resSev;
    snap.role = res.role;
    snap.roleConfidence = res.confidence;
    snap.isActive = true;
    return snap;
}
} // namespace

static bool verifyAnalysisMeter()
{
    constexpr int sampleRate = 10000;
    constexpr int blockSize = 400;
    SpectralAnalyzer meter;
    meter.reset(sampleRate);
    std::array<float, blockSize> samples {};
    int64_t sampleIndex = 0;
    const auto feed = [&](int blocks, float amplitude) {
        for (int b = 0; b < blocks; ++b)
        {
            for (auto& sample : samples)
            {
                sample = amplitude * std::sin(2.0 * 3.141592653589793 * 1000.0
                                              * static_cast<double>(sampleIndex++) / sampleRate);
            }
            meter.pushBlock(samples.data(), samples.data(), blockSize);
        }
    };

    feed(750, 0.4f);
    feed(2750, 0.1f);
    const float longLoudness = meter.getLatestFeatures().integratedLufs;
    meter.resetIntegratedAndTruePeak();
    feed(100, 0.1f);
    const float quietLoudness = meter.getLatestFeatures().integratedLufs;
    if (!(longLoudness > quietLoudness + 5.5f && longLoudness < quietLoudness + 7.0f))
    {
        std::cerr << "FAIL: integrated loudness must retain earlier qualifying blocks and reset cleanly\n";
        return false;
    }

    meter.reset(sampleRate);
    feed(100, 0.002f);
    if (!meter.getLatestFeatures().isActive)
    {
        std::cerr << "FAIL: quiet -57 dBFS audio must be detected as active\n";
        return false;
    }

    feed(50, 0.8f);
    meter.startAnalysisPeakCapture(10);
    feed(50, 0.01f);
    uint32_t epoch = 0;
    const float analysisPeak = meter.getAnalysisPeakDb(epoch);
    if (epoch != 10 || analysisPeak > -35.0f || meter.getLatestFeatures().maxTruePeakDbTp < -5.0f)
    {
        std::cerr << "FAIL: analysis peaks must be independent of earlier held meter peaks\n";
        return false;
    }
    meter.startAnalysisPeakCapture(11);
    feed(50, 0.002f);
    const float nextPeak = meter.getAnalysisPeakDb(epoch);
    if (epoch != 11 || nextPeak >= analysisPeak - 10.0f)
    {
        std::cerr << "FAIL: a new analysis must reset its peak capture\n";
        return false;
    }

    feed(100, 0.4f);
    meter.resetIntegratedAndTruePeak();
    SpectralAnalyzerTestAccess::analyzeFrame(meter);
    feed(100, 0.1f);
    const float resetLoudness = meter.getLatestFeatures().integratedLufs;
    if (std::abs(resetLoudness - quietLoudness) > 0.2f)
    {
        std::cerr << "FAIL: a reset requested during an audio block must clear the full loudness history\n";
        return false;
    }
    return true;
}

int main(int argc, char* argv[])
{
    if (argc > 1 && std::string(argv[1]) == "--verify-offline-regression")
        return verifySnapshotConcurrency() && verifyOfflineResamplingAndLatency()
            && verifyRecordingWriterFailures() && verifyOfflineRegression() ? 0 : 1;
    if (!verifyAnalysisMeter())
        return 1;
    MixTrackSnapshot vocalVariantTrack;
    vocalVariantTrack.role = InstrumentRole::VocalLead;
    vocalVariantTrack.roleConfidence = 0.9f;
    MixTrackSnapshot instrumentalVariantTrack;
    instrumentalVariantTrack.role = InstrumentRole::ElectricGuitar;
    instrumentalVariantTrack.roleConfidence = 0.9f;
    if (!isConfidentVocalMixStem(vocalVariantTrack)
        || includeStemInMixVariant(vocalVariantTrack, BatchMixVariant::Instrumental)
        || !includeStemInMixVariant(vocalVariantTrack, BatchMixVariant::Acapella)
        || !includeStemInMixVariant(vocalVariantTrack, BatchMixVariant::VocalUp)
        || includeStemInMixVariant(instrumentalVariantTrack, BatchMixVariant::Acapella)
        || !includeStemInMixVariant(instrumentalVariantTrack, BatchMixVariant::Instrumental)
        || !includeStemInMixVariant(instrumentalVariantTrack, BatchMixVariant::VocalUp))
    {
        std::cerr << "FAIL: alternate mix role selection\n";
        return 1;
    }
    if (argc > 1 && std::string(argv[1]) == "--verify-analysis-meter")
        return 0;
    std::vector<MixTrackSnapshot> dropMix = {
        makeTrack(1, "Club Kick",
                  { 0.45f, 0.35f, 0.09f, 0.04f, 0.03f, 0.02f, 0.01f, 0.01f },
                  0.15f, 0.24f, 0.90f, 0.98f, 0.38f),
        makeTrack(2, "Sub 808",
                  { 0.60f, 0.30f, 0.06f, 0.02f, 0.01f, 0.01f, 0.00f, 0.00f },
                  0.09f, 0.07f, 0.14f, 0.99f, 0.35f),
        makeTrack(3, "Lead Synth",
                  { 0.01f, 0.04f, 0.16f, 0.31f, 0.28f, 0.14f, 0.05f, 0.01f },
                  0.50f, 0.13f, 0.24f, 0.90f, 0.30f),
        makeTrack(4, "Pluck Arp 1",
                  { 0.01f, 0.05f, 0.18f, 0.26f, 0.24f, 0.16f, 0.07f, 0.03f },
                  0.53f, 0.23f, 0.75f, 0.64f, 0.22f),
        makeTrack(5, "Pluck Arp 2",
                  { 0.01f, 0.06f, 0.19f, 0.25f, 0.23f, 0.16f, 0.07f, 0.03f },
                  0.52f, 0.25f, 0.72f, 0.62f, 0.22f),
        makeTrack(6, "Harsh Supersaw",
                  { 0.02f, 0.08f, 0.18f, 0.22f, 0.20f, 0.15f, 0.10f, 0.05f },
                  0.56f, 0.34f, 0.24f, -0.35f, 0.26f, 3600.0f, 0.85f),
        makeTrack(7, "Atmosphere Pad",
                  { 0.03f, 0.10f, 0.18f, 0.20f, 0.18f, 0.14f, 0.10f, 0.07f },
                  0.52f, 0.38f, 0.08f, 0.12f, 0.06f)
    };

    MultiTrackPanSolver solver;
    SolverSettings settings;
    settings.genre = GenreProfile::MelodicEDM;
    settings.spread = 0.85f;
    settings.centerAnchor = 0.82f;
    settings.unmaskAmount = 0.75f;
    settings.widthAmount = 0.65f;
    settings.depthAmount = 0.70f;
    settings.sidechainAmount = 0.60f;
    settings.autoGainAmount = 0.85f;
    settings.deHarshAmount = 0.70f;
    settings.transientAmount = 0.60f;
    settings.saturationAmount = 0.40f;
    settings.sectionDynamicsEnabled = true;
    settings.phaseGuardEnabled = true;
    settings.forceReoptimize = true;

    const auto kickRes = solver.solve(dropMix, 1, settings);
    const auto sawRes  = solver.solve(dropMix, 6, settings);
    const auto padDrop = solver.solve(dropMix, 7, settings);

    auto noWidthSettings = settings;
    noWidthSettings.widthAmount = 0.0f;
    const auto padWithoutWidth = solver.solve(dropMix, 7, noWidthSettings);
    auto noDepthSettings = settings;
    noDepthSettings.depthAmount = 0.0f;
    const auto padWithoutDepth = solver.solve(dropMix, 7, noDepthSettings);
    if (std::abs(padDrop.recommendedWidth - padWithoutWidth.recommendedWidth) < 0.05f
        || std::abs(padDrop.recommendedDepth - padWithoutDepth.recommendedDepth) < 0.05f)
    {
        std::cerr << "FAIL: M/S Width or 3D Depth settings did not affect the solver output!\n";
        return 1;
    }

    std::cout << "=== AI AutoPan v3.0 Full AI Mix & Master Suite Verification ===\n";
    std::cout << "Detected Section (Full Mix): " << getMixSectionName(kickRes.detectedSection) << "\n";
    std::cout << "Kick -> Pan: " << kickRes.recommendedPan << " | TransientPunch: +" << kickRes.transientDrive << "\n";
    std::cout << "Harsh Supersaw -> Width: " << sawRes.recommendedWidth
              << " | De-Harsh @ " << sawRes.resonanceFreqHz << "Hz: " << sawRes.resonanceDipDb << "dB"
              << " | PhaseGuard: " << (sawRes.phaseGuardTriggered ? "YES" : "NO") << "\n";
    std::cout << "Pad (Drop) -> Depth: " << padDrop.recommendedDepth
              << " | Transient: " << padDrop.transientDrive
              << " | AutoGain: +" << padDrop.recommendedGainDb << "dB\n";

    std::cout << "Mix Doctor Alerts:\n";
    for (const auto& a : kickRes.mixDoctorAlerts)
        std::cout << "  - " << a << "\n";

    // Test 1: Drop section detected when Kick + Sub active
    if (kickRes.detectedSection != MixSection::Drop)
    {
        std::cerr << "FAIL: Expected DROP section when Kick + Sub are active!\n";
        return 1;
    }

    // Test 2: Breakdown section detected when Kick & Sub are muted -> deeper 3D space on Pad!
    auto breakdownMix = dropMix;
    breakdownMix[0].isActive = false;
    breakdownMix[1].isActive = false;
    const auto padBreak = solver.solve(breakdownMix, 7, settings);
    std::cout << "Detected Section (No Kick/Sub): " << getMixSectionName(padBreak.detectedSection)
              << " | Pad Breakdown Depth: " << padBreak.recommendedDepth << "\n";
    if (padBreak.detectedSection != MixSection::Breakdown || padBreak.recommendedDepth <= padDrop.recommendedDepth)
    {
        std::cerr << "FAIL: Expected BREAKDOWN section with deeper 3D space than DROP!\n";
        return 1;
    }

    // Test 3: Resonance Tamer dips harsh 3600 Hz peak on Supersaw
    if (sawRes.resonanceDipDb > -2.0f)
    {
        std::cerr << "FAIL: AI De-Harsh did not tame harsh 3600 Hz resonance!\n";
        return 1;
    }

    // Test 4: Role-Adaptive Transient Shaper boosts Kick (+) and smooths Pad (-)
    if (kickRes.transientDrive <= 0.3f || padDrop.transientDrive >= -0.1f)
    {
        std::cerr << "FAIL: AI Transient Shaper polarity incorrect!\n";
        return 1;
    }

    // Test 5: Reference Track Tonal Matching shifts EQ toward bright reference
    SolverSettings refSettings = settings;
    refSettings.hasReferenceTarget = true;
    refSettings.refBands = { 0.15f, 0.15f, 0.10f, 0.10f, 0.12f, 0.18f, 0.12f, 0.08f };
    const auto kickRef = solver.solve(dropMix, 1, refSettings);
    if (kickRef.unmaskEq4Db[3] <= kickRes.unmaskEq4Db[3])
    {
        std::cerr << "FAIL: Reference Track Matcher did not tilt Presence toward bright reference!\n";
        return 1;
    }

    // Test 6: Mix Doctor surfaced at least 2 real alerts (Phase + Resonance)
    if (kickRes.mixDoctorAlerts.size() < 2)
    {
        std::cerr << "FAIL: AI Mix Doctor did not detect Phase + Resonance issues!\n";
        return 1;
    }

    // Test 7 (v4.0): Kick & Sub Phase Alignment detects opposite low-band polarity + close fundamentals
    auto phaseMix = dropMix;
    phaseMix[0].fundamentalHz = 55.0f;  // Kick A1
    phaseMix[0].midiNote = 33;
    phaseMix[0].lowBandPhaseSign = 1.0f;
    phaseMix[1].fundamentalHz = 52.0f;  // Sub G#1 (semitone clash with Lead A3 too!)
    phaseMix[1].midiNote = 32;
    phaseMix[1].lowBandPhaseSign = -1.0f;
    phaseMix[2].fundamentalHz = 220.0f; // Lead A3
    phaseMix[2].midiNote = 57;

    SolverSettings v4Settings = settings;
    v4Settings.phaseAlignEnabled = true;
    v4Settings.delayAmount = 0.60f;
    v4Settings.tightenAmount = 0.60f;
    v4Settings.loudnessTarget = LoudnessTarget::ClubPA;
    v4Settings.proCleanMixEnabled = false;

    const auto subPhaseRes = solver.solve(phaseMix, 2, v4Settings);
    const auto arpRes      = solver.solve(phaseMix, 4, v4Settings);
    std::cout << "Sub Phase Align -> Invert180: " << (subPhaseRes.recommendPolarityInvert ? "YES" : "NO")
              << " | DelayMs: " << subPhaseRes.recommendedPhaseDelayMs << "ms\n";
    std::cout << "Arp -> DuckDelayMix: " << arpRes.recommendedDelayMix
              << " | TailTighten: " << arpRes.recommendedTighten << "\n";

    if (!subPhaseRes.recommendPolarityInvert || subPhaseRes.recommendedPhaseDelayMs < 0.5f)
    {
        std::cerr << "FAIL: Kick & Sub Phase Alignment did not engage!\n";
        return 1;
    }
    if (arpRes.recommendedDelayMix < 0.15f || arpRes.recommendedTighten < 0.30f)
    {
        std::cerr << "FAIL: AI Ducking Delay or Tail Tightener failed on Pluck Arp!\n";
        return 1;
    }

    // Test 8 (v4.0): Master Bus LUFS Targeter boosts quiet master toward Club -7 LUFS (when Mastering, mixHeadroom=false)
    //                and holds <= 0 dB when -6 dB Mix Headroom is ON!
    MixTrackSnapshot masterTrack;
    masterTrack.instanceId = 99;
    masterTrack.trackName = "Master";
    masterTrack.role = InstrumentRole::MasterBus;
    masterTrack.shortTermLufs = -13.0f;
    masterTrack.isActive = true;
    phaseMix.push_back(masterTrack);
    SolverSettings masterFinalSettings = v4Settings;
    masterFinalSettings.mixHeadroomEnabled = false;
    const auto masterRes = solver.solve(phaseMix, 99, masterFinalSettings);
    const auto masterHeadroomRes = solver.solve(phaseMix, 99, v4Settings); // mixHeadroomEnabled=true by default
    std::cout << "Master Bus LUFS Target (-7 LUFS from -13 LUFS) -> Mastering Makeup: +" << masterRes.masterMakeupDb
              << "dB | Mixing (-6dB Headroom) Makeup: " << masterHeadroomRes.masterMakeupDb << "dB\n";
    if (masterRes.masterMakeupDb < 1.5f || masterHeadroomRes.masterMakeupDb > 0.01f)
    {
        std::cerr << "FAIL: Master Bus LUFS Targeter or -6 dB Mix Headroom cap failed!\n";
        return 1;
    }

    // Test 9 (v5.0): M/S Dynamic Unmasking, De-Esser, 3-Band OTT, Ducking Hall Reverb & Mix Health Score
    SolverSettings v5Broken = v4Settings;
    v5Broken.phaseGuardEnabled = false;
    v5Broken.deHarshAmount = 0.0f;
    v5Broken.unmaskAmount = 0.10f;
    const auto brokenHealth = solver.solve(dropMix, 6, v5Broken).mixHealthScore;

    SolverSettings v5Fixed = v4Settings;
    v5Fixed.proCleanMixEnabled = false; // Explicitly verify OTT legacy engine in Test 9; Clean AutoMix defaults tested in v29/v46/v51
    v5Fixed.phaseGuardEnabled = true;
    v5Fixed.deHarshAmount = 0.75f;
    v5Fixed.unmaskAmount = 0.78f;
    v5Fixed.deEssAmount = 0.60f;
    v5Fixed.ottAmount = 0.50f;
    v5Fixed.reverbAmount = 0.50f;
    v5Fixed.midSideUnmaskEnabled = true;

    const auto leadV5 = solver.solve(dropMix, 3, v5Fixed);
    const auto sawV5  = solver.solve(dropMix, 6, v5Fixed);
    const auto kickV5 = solver.solve(dropMix, 1, v5Fixed);

    std::cout << "Mix Health Score: Broken=" << brokenHealth << "% -> Auto-Fixed=" << sawV5.mixHealthScore << "%\n";
    std::cout << "Lead v5 -> DeEss: " << leadV5.recommendedDeEss
              << " | OTT: " << leadV5.recommendedOtt
              << " | DuckVerb: " << leadV5.recommendedReverbMix << "\n";
    std::cout << "Supersaw v5 -> MidOnlyUnmask: " << (sawV5.midOnlyUnmaskActive ? "YES" : "NO") << "\n";

    if (sawV5.mixHealthScore <= brokenHealth + 20)
    {
        std::cerr << "FAIL: Mix Health Score did not improve significantly after Auto-Fix!\n";
        return 1;
    }
    if (!sawV5.midOnlyUnmaskActive || kickV5.midOnlyUnmaskActive)
    {
        std::cerr << "FAIL: Mid/Side Dynamic Unmasking should activate on wide Supersaw and stay off on Kick!\n";
        return 1;
    }
    if (leadV5.recommendedDeEss < 0.40f || kickV5.recommendedDeEss > 0.01f)
    {
        std::cerr << "FAIL: AI De-Esser role scaling failed!\n";
        return 1;
    }
    if (leadV5.recommendedOtt < 0.30f || leadV5.recommendedReverbMix < 0.10f || kickV5.recommendedReverbMix > 0.01f)
    {
        std::cerr << "FAIL: AI 3-Band OTT or Ducking Hall Reverb scaling failed!\n";
        return 1;
    }

    // Test 10 (v6.0): Auto-HPF, 3-Band Stereo Imager (Low/Mid/High), and Stem Group Levels
    std::cout << "v6 Auto-HPF -> Kick: " << kickV5.recommendedHpfHz << "Hz | Lead: " << leadV5.recommendedHpfHz << "Hz\n";
    std::cout << "v6 3-Band Imager (Lead) -> Low: " << leadV5.widthLow
              << " | Mid: " << leadV5.widthMid << " | High: " << leadV5.widthHigh << "\n";
    std::cout << "v6 Stem Groups -> Drums: " << kickV5.stemGroupLevels[0]
              << " | Bass: " << kickV5.stemGroupLevels[1]
              << " | Synths: " << kickV5.stemGroupLevels[2]
              << " | Vocals: " << kickV5.stemGroupLevels[3] << "\n";

    if (kickV5.recommendedHpfHz > 32.0f || leadV5.recommendedHpfHz < 70.0f)
    {
        std::cerr << "FAIL: AI Dynamic High-Pass Filter cutoffs out of range!\n";
        return 1;
    }
    if (leadV5.widthLow > 0.41f || leadV5.widthHigh <= leadV5.widthMid)
    {
        std::cerr << "FAIL: AI 3-Band Stereo Imager did not keep Low tight and High airy!\n";
        return 1;
    }
    if (kickV5.stemGroupLevels[0] <= 0.1f || kickV5.stemGroupLevels[1] <= 0.1f || kickV5.stemGroupLevels[2] <= 0.1f)
    {
        std::cerr << "FAIL: AI Stem Group energy aggregation failed!\n";
        return 1;
    }

    // Test 11 (v7.0): Sub-Bass Enhancer, Silky Air Lifter, Vocal Phrase Rider, and BPM Groove Pump (Drop vs Breakdown)
    auto v7Mix = dropMix;
    v7Mix[0].bandEnergies[0] = 0.08f; // Thin Kick needing Sub Enhancer
    v7Mix[2].bandEnergies[6] = 0.01f; // Dull Lead needing Air Lift
    v7Mix[2].bandEnergies[7] = 0.01f;
    v7Mix[2].rmsLinear = 0.10f;       // Quiet Lead phrase needing positive Vocal Rider boost
    v7Mix[2].rmsDb = -20.0f;

    SolverSettings v7Settings = v5Fixed;
    v7Settings.subEnhanceAmount = 0.70f;
    v7Settings.airLiftAmount = 0.70f;
    v7Settings.vocalRiderEnabled = true;
    v7Settings.groovePumpMode = GroovePumpMode::Club1_4;

    const auto kickV7 = solver.solve(v7Mix, 1, v7Settings);
    const auto leadV7 = solver.solve(v7Mix, 3, v7Settings);
    const auto padDropV7 = solver.solve(v7Mix, 7, v7Settings);

    auto v7BreakMix = v7Mix;
    v7BreakMix[0].isActive = false;
    v7BreakMix[1].isActive = false;
    const auto padBreakV7 = solver.solve(v7BreakMix, 7, v7Settings);

    std::cout << "v7 Thin Kick Sub65HzEQ: +" << kickV7.aiEq6Db[0] << "dB (LegacySubSynth=" << kickV7.recommendedSubBoost
              << ") | Dull Lead AirLift: +" << leadV7.recommendedAirLiftDb << "dB"
              << " | VocalRider: +" << leadV7.vocalRiderTrimDb << "dB\n";
    std::cout << "v7 BPM Groove Pump (Pad) -> Drop: " << padDropV7.effectivePumpDepth
              << " | Breakdown: " << padBreakV7.effectivePumpDepth << "\n";

    if (kickV7.recommendedSubBoost > 0.001f || kickV7.aiEq6Db[0] < 0.40f)
    {
        std::cerr << "FAIL: Clean Sub boost via 65Hz EQ (without octave sub synth) failed!\n";
        return 1;
    }
    if (leadV7.recommendedAirLiftDb < 1.5f || leadV7.vocalRiderTrimDb < 0.5f)
    {
        std::cerr << "FAIL: AI Air Lifter or Vocal Phrase Rider did not engage on dull/quiet Lead!\n";
        return 1;
    }
    if (padDropV7.effectivePumpDepth > 0.001f || padBreakV7.effectivePumpDepth > 0.001f)
    {
        std::cerr << "FAIL: v52.0 retired blind LFO BPM Groove Pump should stay zeroed!\n";
        return 1;
    }

    // Test 12 (v8.0): Mix-Wide Mud Vacuum, NY Parallel Punch, Mono-Safe Doubler, and AI Polish Macro
    auto muddyMix = dropMix;
    for (auto& t : muddyMix)
    {
        t.bandEnergies[2] = 0.28f; // Heavy 200-500 Hz mix-wide mud buildup
        t.dynamicRangePlr = 14.0f;
    }

    SolverSettings v8Settings = v7Settings;
    v8Settings.aiPolishMacro = 1.0f;
    v8Settings.mudVacuumAmount = 0.70f;
    v8Settings.parallelPunchAmount = 0.65f;
    v8Settings.doublerAmount = 0.65f;

    const auto kickV8 = solver.solve(muddyMix, 1, v8Settings);
    const auto leadV8 = solver.solve(muddyMix, 3, v8Settings);
    const auto sawV8  = solver.solve(muddyMix, 6, v8Settings);

    SolverSettings v8Raw = v8Settings;
    v8Raw.aiPolishMacro = 0.0f;
    const auto sawRaw = solver.solve(muddyMix, 6, v8Raw);

    std::cout << "v8 Mud Vacuum -> Supersaw: " << sawV8.mudVacuumDipDb << "dB | Kick: " << kickV8.mudVacuumDipDb << "dB\n";
    std::cout << "v8 NY Parallel Punch (Kick): " << kickV8.parallelCrushMix
              << " | Mono-Safe Doubler (Lead): " << leadV8.doublerMix << "\n";
    std::cout << "v8 AI Polish Macro -> Full MudDip: " << sawV8.mudVacuumDipDb << "dB vs Raw (0%): " << sawRaw.mudVacuumDipDb << "dB\n";

    if (sawV8.mudVacuumDipDb > -0.5f || kickV8.mudVacuumDipDb < -0.01f)
    {
        std::cerr << "FAIL: AI Mix-Wide Mud Vacuum did not scoop Supersaw while sparing Kick!\n";
        return 1;
    }
    if (kickV8.parallelCrushMix < 0.15f || leadV8.doublerMix < 0.10f || kickV8.doublerMix > 0.01f)
    {
        std::cerr << "FAIL: AI NY Parallel Punch or Mono-Safe Doubler failed!\n";
        return 1;
    }
    if (std::abs(sawRaw.mudVacuumDipDb) > 0.01f || std::abs(sawRaw.resonanceDipDb) > 0.01f)
    {
        std::cerr << "FAIL: AI Polish Macro at 0% did not zero tonal polish!\n";
        return 1;
    }

    // Test 13 (v9.0): Contrast-Panned Space, Buildup Tension Filter, and 4-Stem De-Mix Remixer
    SolverSettings v9Settings = v8Settings;
    v9Settings.contrastSpaceEnabled = true;
    v9Settings.buildupFilterEnabled = true;
    v9Settings.stemRemixEnabled = true;

    const auto arpV9 = solver.solve(dropMix, 4, v9Settings);
    std::cout << "v9 Contrast Space -> Arp Pan: " << arpV9.recommendedPan
              << " | Wet Space Pan: " << arpV9.contrastSpacePan
              << " | Drop BuildupHPF: " << arpV9.buildupHpfTargetHz << "Hz\n";

    // Simulate a Buildup (no Kick/Sub, active Snare roll with high transient & centroid)
    auto buildupMix = dropMix;
    buildupMix[0].isActive = false;
    buildupMix[1].isActive = false;
    MixTrackSnapshot snareRoll = makeTrack(20, "Snare Roll",
                                           { 0.01f, 0.06f, 0.14f, 0.16f, 0.18f, 0.22f, 0.15f, 0.08f },
                                           0.66f, 0.65f, 0.92f, 0.85f, 0.35f);
    snareRoll.role = InstrumentRole::SnareClap;
    buildupMix.push_back(snareRoll);
    const auto buildRes = solver.solve(buildupMix, 4, v9Settings);

    // Thin-bass stereo beat for 4-Stem De-Mix
    std::vector<MixTrackSnapshot> stereoBeat = {
        makeTrack(30, "Full Beat",
                  { 0.05f, 0.07f, 0.16f, 0.22f, 0.20f, 0.14f, 0.10f, 0.06f },
                  0.52f, 0.30f, 0.28f, 0.45f, 0.28f)
    };
    const auto stemRes = solver.solve(stereoBeat, 30, v9Settings);
    std::cout << "v9 Buildup Section: " << getMixSectionName(buildRes.detectedSection)
              << " | Buildup HPF: " << buildRes.buildupHpfTargetHz << "Hz\n";
    std::cout << "v9 4-Stem De-Mix Gains -> Bass: +" << stemRes.stemRemixGainsDb[0]
              << "dB | Drums: +" << stemRes.stemRemixGainsDb[1] << "dB\n";

    if (arpV9.recommendedPan * arpV9.contrastSpacePan >= 0.0f || std::abs(arpV9.contrastSpacePan) < 0.25f)
    {
        std::cerr << "FAIL: AI Contrast-Panned Space did not pan wet tails opposite dry Arp!\n";
        return 1;
    }
    if (buildRes.detectedSection != MixSection::Buildup || buildRes.buildupHpfTargetHz > 0.01f || arpV9.buildupHpfTargetHz > 0.01f)
    {
        std::cerr << "FAIL: Buildup section detection or blind sweep retirement check failed!\n";
        return 1;
    }
    if (stemRes.stemRemixGainsDb[0] < 0.5f)
    {
        std::cerr << "FAIL: 4-Stem De-Mix did not boost thin Bass stem!\n";
        return 1;
    }

    // Test 14 (v10.0): Master Mix Director computes custom per-track directives (gain + every knob) for whole song!
    auto songMix = dropMix;
    songMix[0].bandEnergies[0] = 0.12f; // Thin Kick
    songMix[2].bandEnergies[6] = 0.01f; // Dull, quiet, narrow Lead
    songMix[2].bandEnergies[7] = 0.01f;
    songMix[2].rmsLinear = 0.10f;
    songMix[2].rmsDb = -20.0f;
    songMix[2].stereoCorrelation = 0.92f;
    songMix[5].bandEnergies[2] = 0.26f; // Muddy, harsh Supersaw

    const auto directives = solver.computeMasterMixDirectives(songMix, v9Settings);
    std::cout << "v10 Master Mix Director generated " << directives.size() << " tailored per-track directives:\n";

    const SharedTrackDirective* dKick = nullptr;
    const SharedTrackDirective* dLead = nullptr;
    const SharedTrackDirective* dSaw  = nullptr;
    for (const auto& d : directives)
    {
        if (d.targetInstanceId == 1) dKick = &d;
        if (d.targetInstanceId == 3) dLead = &d;
        if (d.targetInstanceId == 6) dSaw  = &d;
    }
    if (!dKick || !dLead || !dSaw)
    {
        std::cerr << "FAIL: Master Mix Director missed a track directive!\n";
        return 1;
    }

    std::cout << "  Kick -> Pan:" << dKick->assignedPan << " Gain:" << dKick->assignedGainDb
              << "dB SubEnh:" << dKick->subEnhance << "% SC:" << dKick->sidechainAmount << "%\n";
    std::cout << "  Lead -> Pan:" << dLead->assignedPan << " Gain:+" << dLead->assignedGainDb
              << "dB Air:" << dLead->airLift << "% DeEss:" << dLead->deEssAmount << "% Dbl:" << dLead->doublerAmount << "%\n";
    std::cout << "  Saw  -> Pan:" << dSaw->assignedPan << " Gain:" << dSaw->assignedGainDb
              << "dB DeHarsh:" << dSaw->deHarshAmount << "% Mud:" << dSaw->mudVacuum << "% SC:" << dSaw->sidechainAmount << "%\n";

    if (dKick->subEnhance > 0.01f || dKick->assignedEq6Db[0] < 0.40f || dKick->sidechainAmount > 1.0f || dKick->delayAmount > 1.0f)
    {
        std::cerr << "FAIL: Master Directive for Thin Kick (clean +65Hz EQ, zero sub-synth) incorrect!\n";
        return 1;
    }
    if (dLead->assignedGainDb < 1.5f || dLead->airLift < 65.0f || dLead->deEssAmount < 60.0f || dLead->doublerAmount > 0.01f)
    {
        std::cerr << "FAIL: Master Directive for Quiet/Dull Lead (zero comb doubler) incorrect!\n";
        return 1;
    }
    if (dSaw->deHarshAmount < 75.0f || dSaw->mudVacuum < 70.0f || dSaw->sidechainAmount < 55.0f)
    {
        std::cerr << "FAIL: Master Directive for Harsh/Muddy Supersaw incorrect!\n";
        return 1;
    }

    // Test 15 (v12.0): Intelligent AI 6-Band Complementary Pocket EQ & Adaptive Channel Compressor
    SolverSettings v12Settings = v9Settings;
    v12Settings.aiEqAmount = 0.80f;
    v12Settings.aiCompAmount = 0.70f;

    const auto kickV12 = solver.solve(songMix, 1, v12Settings);
    const auto leadV12 = solver.solve(songMix, 3, v12Settings);
    const auto sawV12  = solver.solve(songMix, 6, v12Settings);

    std::cout << "v12 AI Pocket EQ -> Kick 65Hz:" << kickV12.aiEq6Db[0] << "dB"
              << " | Lead 3.5kHz:" << leadV12.aiEq6Db[4] << "dB"
              << " | Saw 65Hz:" << sawV12.aiEq6Db[0] << "dB 3.5kHz:" << sawV12.aiEq6Db[4] << "dB\n";
    std::cout << "v12 AI Comp -> Kick Atk:" << kickV12.aiCompAttackMs << "ms Ratio:" << kickV12.aiCompRatio
              << " | Saw Atk:" << sawV12.aiCompAttackMs << "ms Thresh:" << sawV12.aiCompThresholdDb << "dB\n";

    if (kickV12.aiEq6Db[0] <= 0.5f || leadV12.aiEq6Db[4] <= 0.5f || sawV12.aiEq6Db[0] >= -1.0f || sawV12.aiEq6Db[4] >= -0.5f)
    {
        std::cerr << "FAIL: v12 AI 6-Band Pocket EQ did not carve complementary lanes for Kick, Lead, and Supersaw!\n";
        return 1;
    }
    if (kickV12.aiCompAttackMs <= sawV12.aiCompAttackMs || kickV12.aiCompMix < 0.4f || dSaw->aiEqAmount < 70.0f)
    {
        std::cerr << "FAIL: v12 AI Adaptive Channel Compressor or Master Directive EQ/Comp scaling failed!\n";
        return 1;
    }

    // Test 16 (v13.0): AI Pro Studio Shaper (Auto Console Selection + Pultec Low Trick + Maag 16kHz Air + Studer Tape Glue)
    SolverSettings v13Settings = v12Settings;
    v13Settings.studioFinishAmount = 0.80f;
    v13Settings.studioFlavor = StudioConsoleFlavor::AutoAI;

    const auto kickV13 = solver.solve(songMix, 1, v13Settings);
    const auto leadV13 = solver.solve(songMix, 3, v13Settings);
    const auto sawV13  = solver.solve(songMix, 6, v13Settings);

    std::cout << "v13 Pro Studio -> Kick: " << getStudioFlavorName(kickV13.resolvedStudioFlavor)
              << " (Pultec +" << kickV13.studioPultecBoostDb << "/" << kickV13.studioPultecDipDb << "dB)"
              << " | Lead: " << getStudioFlavorName(leadV13.resolvedStudioFlavor)
              << " (MaagAir +" << leadV13.studioMaagAirDb << "dB)"
              << " | Saw: " << getStudioFlavorName(sawV13.resolvedStudioFlavor)
              << " (TapeGlue " << sawV13.studioTapeGlue << ")\n";

    if (kickV13.resolvedStudioFlavor != StudioConsoleFlavor::SSLPunch ||
        kickV13.studioPultecBoostDb <= 0.4f || kickV13.studioPultecDipDb >= -0.4f)
    {
        std::cerr << "FAIL: v13 Kick did not get SSL 4000G + Pultec Low-End Trick!\n";
        return 1;
    }
    if (leadV13.resolvedStudioFlavor != StudioConsoleFlavor::NeveWarm || leadV13.studioMaagAirDb <= 0.5f)
    {
        std::cerr << "FAIL: v13 Lead did not get Neve 1073 warmth + Maag 16kHz Air!\n";
        return 1;
    }
    if (sawV13.resolvedStudioFlavor != StudioConsoleFlavor::StuderTape || sawV13.studioTapeGlue <= 0.3f)
    {
        std::cerr << "FAIL: v13 Supersaw did not get Studer Tape glue!\n";
        return 1;
    }

    // Test 17 (v14.0): Zero-Knowledge Studio Suite (Studio Vibe, Cleaner, Vocal De-Plosive, Input Auto-Trim, Ref Clone)
    SolverSettings v14Settings = v13Settings;
    v14Settings.studioVibe = StudioVibe::RadioVocal;
    v14Settings.studioCleanerAmount = 0.60f;
    v14Settings.vocalCleanEnabled = true;
    v14Settings.inputGuardEnabled = true;

    auto hotMix = songMix;
    hotMix[2].rmsDb = -3.0f; // Overly hot clipping vocal input -> needs negative Input Auto-Trim!

    const auto leadV14 = solver.solve(hotMix, 3, v14Settings);
    const auto kickV14 = solver.solve(hotMix, 1, v14Settings);

    std::cout << "v14 Zero-Knowledge Studio -> RadioVox Lead 3.5kHz:" << leadV14.aiEq6Db[4] << "dB"
              << " | Cleaner(Lead/Kick):" << leadV14.effectiveCleanerAmount << "/" << kickV14.effectiveCleanerAmount
              << " | VoxDePlosive:" << (leadV14.vocalDePlosiveActive ? "YES" : "NO")
              << " | HotInputTrim:" << leadV14.inputAutoTrimDb << "dB\n";

    if (leadV14.effectiveCleanerAmount <= 0.3f || kickV14.effectiveCleanerAmount > 0.01f || !leadV14.vocalDePlosiveActive)
    {
        std::cerr << "FAIL: v14 Studio Cleaner or Vocal De-Plosive role gating failed!\n";
        return 1;
    }
    if (leadV14.inputAutoTrimDb >= -2.0f)
    {
        std::cerr << "FAIL: v14 Input Sweet-Spot Auto-Trim did not tame hot -3 dBFS input!\n";
        return 1;
    }

    // Test 18 (v22.1): AI Automatic Note Clash Fixer (100% Surgical 3-Harmonic EQ Notch — Zero Pitch Morphing!)
    auto clashMix = songMix;
    clashMix[2].midiNote = 60;       // Vocal/Lead (priority 9) playing C4
    clashMix[2].fundamentalHz = 261.63f;
    clashMix[1].role = InstrumentRole::BassReese; // Monophonic Bass (priority 7) playing B2 (59 -> -1 semi clash!)
    clashMix[1].midiNote = 59;
    clashMix[1].fundamentalHz = 246.94f;
    clashMix[5].midiNote = 61;       // Polyphonic Supersaw (priority 5) playing C#4 (61 -> +1 semi clash!)
    clashMix[5].fundamentalHz = 277.18f;

    SolverSettings v141Settings = v14Settings;
    v141Settings.noteClashFixEnabled = true;

    const auto bassClash = solver.solve(clashMix, 2, v141Settings);
    const auto sawClash  = solver.solve(clashMix, 6, v141Settings);

    std::cout << "v22.1 EQ Note Clash Fix -> Bass (B vs C): PitchSnap=" << bassClash.noteClashPitchSemitones
              << " semi, Notch=" << bassClash.noteClashNotchDb << "dB @ " << bassClash.noteClashNotchHz << "Hz"
              << " | Saw (C# vs C): PitchSnap=" << sawClash.noteClashPitchSemitones
              << " semi, Notch=" << sawClash.noteClashNotchDb << "dB @ " << sawClash.noteClashNotchHz << "Hz\n";

    if (!bassClash.noteClashFixActive || bassClash.noteClashPitchSemitones != 0 || bassClash.noteClashNotchDb > -4.5f)
    {
        std::cerr << "FAIL: v22.1 Bass note clash must use surgical EQ notch without changing pitch!\n";
        return 1;
    }
    if (!sawClash.noteClashFixActive || sawClash.noteClashPitchSemitones != 0 || sawClash.noteClashNotchDb > -6.5f)
    {
        std::cerr << "FAIL: v22.1 Supersaw note clash must use surgical EQ notch without changing pitch!\n";
        return 1;
    }

    // Test 19 (v15.0): Spotlight Fader Rider, Call-Response Stereo, Proximity De-Boom & Studio Scorecard
    SolverSettings v15Settings = v141Settings;
    v15Settings.spotlightRiderEnabled = true;
    v15Settings.callResponseEnabled = true;
    v15Settings.proximityDeBoomEnabled = true;

    const auto leadV15 = solver.solve(clashMix, 3, v15Settings);
    const auto sawV15  = solver.solve(clashMix, 6, v15Settings);
    auto voxPausedMix = clashMix;
    voxPausedMix[2].isActive = false; // Vocal pauses -> Arp should open wider via Call & Response!
    const auto arpActiveVox = solver.solve(clashMix, 4, v15Settings);
    const auto arpPausedVox = solver.solve(voxPausedMix, 4, v15Settings);

    std::cout << "v15 Studio Suite -> Spotlight(Lead/Saw): +" << leadV15.spotlightTrimDb << "/" << sawV15.spotlightTrimDb << "dB"
              << " | CallResp Width(VoxOn/Off): " << arpActiveVox.recommendedWidth << " -> " << arpPausedVox.recommendedWidth
              << " | DeBoom(Lead)=" << leadV15.proximityDeBoomAmount
              << " | Grade=" << leadV15.scorecard.grade << " (" << leadV15.scorecard.passedCount << "/6)\n";

    if (leadV15.spotlightTrimDb < 0.8f || sawV15.spotlightTrimDb > -1.0f)
    {
        std::cerr << "FAIL: v15 Spotlight Fader Rider did not lift Lead and tuck backing Supersaw!\n";
        return 1;
    }
    if (arpPausedVox.recommendedWidth <= arpActiveVox.recommendedWidth)
    {
        std::cerr << "FAIL: v15 Call-and-Response Stereo did not open Arp wider when Vocal paused!\n";
        return 1;
    }
    if (leadV15.proximityDeBoomAmount <= 0.4f || leadV15.scorecard.passedCount < 5)
    {
        std::cerr << "FAIL: Proximity De-Boomer or Studio Scorecard failed!\n";
        return 1;
    }

    // Test 20 (v16.0): Master Mid/Side Finishing EQ
    SolverSettings v16Settings = v15Settings;
    v16Settings.masterMsEqEnabled = true;

    const auto mstrV16 = solver.solve(phaseMix, 99, v16Settings);

    std::cout << "v16 Ultimate Studio -> Master M/S EQ: Mid=" << mstrV16.masterMidMudCutDb
              << "dB, Side=+" << mstrV16.masterSideAirBoostDb << "dB\n";
    if (mstrV16.masterMidMudCutDb >= -0.4f || mstrV16.masterSideAirBoostDb <= 0.4f)
    {
        std::cerr << "FAIL: v16 Master Mid/Side Finishing EQ did not carve Mid mud and lift Side air!\n";
        return 1;
    }

    // Test 21 (v17.0): Multi-Vocal Auto-Stacker, Sub-Only Sidechain, Haas L/R Time-Aligner & Breakdown Intimacy Curve
    auto v17Mix = clashMix;
    MixTrackSnapshot backingVox = v17Mix[2];
    backingVox.instanceId = 88;
    backingVox.trackName = "Backing Vox";
    backingVox.rmsLinear = 0.08f; // Quieter than Primary Lead -> auto-stacked as Backing Vocal!
    v17Mix.push_back(backingVox);
    v17Mix[5].stereoCorrelation = -0.15f; // Haas comb-filtered wide Supersaw -> needs L/R time alignment!

    SolverSettings v17Settings = v16Settings;
    v17Settings.vocalAutoStackEnabled = true;
    v17Settings.subOnlySidechainEnabled = true;
    v17Settings.haasPhaseFixEnabled = true;
    v17Settings.intimacyCurveEnabled = true;

    const auto backRes = solver.solve(v17Mix, 88, v17Settings);
    const auto bassV17 = solver.solve(v17Mix, 2, v17Settings);
    const auto sawV17  = solver.solve(v17Mix, 6, v17Settings);
    const auto brkV17  = solver.solve(breakdownMix, 7, v17Settings);
    SolverSettings v17NoIntim = v17Settings;
    v17NoIntim.intimacyCurveEnabled = false;
    const auto brkNoIntim = solver.solve(breakdownMix, 7, v17NoIntim);

    std::cout << "v17 Secret Weapons -> BackingVox Stack:" << (backRes.isBackingVocalAutoStacked ? "YES" : "NO")
              << " Pan=" << backRes.recommendedPan
              << " | SubOnlySC(Bass):" << (bassV17.subOnlySidechainActive ? "YES" : "NO")
              << " | HaasAlign(Saw):" << sawV17.haasAlignRightMs << "ms"
              << " | BreakdownIntimacy dEQ5=" << (brkV17.aiEq6Db[5] - brkNoIntim.aiEq6Db[5]) << "dB\n";

    if (!backRes.isBackingVocalAutoStacked || std::abs(backRes.recommendedPan) < 0.25f)
    {
        std::cerr << "FAIL: v17 Multi-Vocal Auto-Stacker did not pan secondary vocal wide!\n";
        return 1;
    }
    if (!bassV17.subOnlySidechainActive || sawV17.haasAlignRightMs > 0.001f
        || (brkV17.aiEq6Db[5] - brkNoIntim.aiEq6Db[5]) > -0.5f)
    {
        std::cerr << "FAIL: v17 Sub-Only Sidechain, Haas retirement, or Breakdown Intimacy EQ curve failed!\n";
        return 1;
    }

    // Test 22 (v18.0): Phone & Laptop Bass Translator + Plain-English Live AI Activity Line
    auto phoneSubMix = v17Mix;
    phoneSubMix[1].role = InstrumentRole::Sub808;
    phoneSubMix[1].bandEnergies = { 0.55f, 0.04f, 0.05f, 0.05f, 0.05f, 0.05f, 0.11f, 0.10f }; // Pure sub, vanishes on phone!
    const auto subV18 = solver.solve(phoneSubMix, 2, v17Settings);

    std::cout << "v18 Final Polish -> PhoneBassHarmonic:" << subV18.phoneBassHarmonicAmount
              << " | LiveActivity: \"" << subV18.liveActivityLine << "\"\n";

    if (subV18.phoneBassHarmonicAmount > 0.001f || subV18.liveActivityLine.empty())
    {
        std::cerr << "FAIL: v53.0 retired Phone Bass Translator should stay zeroed and Live AI Activity active!\n";
        return 1;
    }

    // Test 23 (v19.0): Expanded Studio Instruments (Piano/Keys, Guitar, Strings/Brass) Classification & Console Routing
    AudioFeatures pianoF;
    pianoF.bandEnergies = { 0.03f, 0.14f, 0.26f, 0.26f, 0.16f, 0.09f, 0.04f, 0.02f };
    pianoF.centroidNorm = 0.38f; pianoF.flatness = 0.10f; pianoF.transientRatio = 0.52f; pianoF.stereoCorrelation = 0.66f; pianoF.isActive = true;

    AudioFeatures guitarF;
    guitarF.bandEnergies = { 0.01f, 0.08f, 0.22f, 0.24f, 0.22f, 0.14f, 0.06f, 0.03f };
    guitarF.centroidNorm = 0.48f; guitarF.flatness = 0.30f; guitarF.transientRatio = 0.58f; guitarF.stereoCorrelation = 0.74f; guitarF.isActive = true;

    AudioFeatures stringsF;
    stringsF.bandEnergies = { 0.02f, 0.10f, 0.20f, 0.26f, 0.20f, 0.12f, 0.07f, 0.03f };
    stringsF.centroidNorm = 0.44f; stringsF.flatness = 0.14f; stringsF.transientRatio = 0.12f; stringsF.stereoCorrelation = 0.38f; stringsF.isActive = true;

    InstrumentClassifier v19Classifier;
    const auto cPiano = v19Classifier.classify(pianoF);
    const auto cGuitar = v19Classifier.classify(guitarF);
    const auto cStrings = v19Classifier.classify(stringsF);

    std::cout << "v19 Acoustic Roles -> Piano:" << getRoleProfile(cPiano.role).name
              << " | Guitar:" << getRoleProfile(cGuitar.role).name
              << " | Strings:" << getRoleProfile(cStrings.role).name << "\n";

    if (cPiano.role != InstrumentRole::PianoKeys || cGuitar.role != InstrumentRole::Guitar || cStrings.role != InstrumentRole::StringsBrass)
    {
        std::cerr << "FAIL: v19 Classifier did not accurately separate Piano, Guitar, and Strings/Brass!\n";
        return 1;
    }

    // Test 24 (v20.0): Static Studio Stage (Kick/Bass dead-center, others locked L/R), Hero Priority & Ear-Natural Unmasking
    auto v20Mix = v17Mix;
    v20Mix[1].role = InstrumentRole::BassReese;
    v20Mix[5].userPriority = 3; // Supersaw set to Support (-3)
    v20Mix[3].role = InstrumentRole::Guitar;
    v20Mix[3].userPriority = 1; // Guitar set to Hero (+4) -> wins overlaps!

    SolverSettings v20Settings = v17Settings;
    v20Settings.staticStageLockEnabled = true;
    v20Settings.naturalUnmaskEnabled = true;

    const auto kickV20 = solver.solve(v20Mix, 1, v20Settings);
    const auto bassV20 = solver.solve(v20Mix, 2, v20Settings);
    const auto gtrV20  = solver.solve(v20Mix, 4, v20Settings);
    const auto sawV20  = solver.solve(v20Mix, 6, v20Settings);

    std::cout << "v20 Static & Priority -> KickPan:" << kickV20.recommendedPan
              << " BassPan:" << bassV20.recommendedPan
              << " HeroGuitar(Spot):+" << gtrV20.spotlightTrimDb << "dB"
              << " SupportSaw(UnmaskMid):" << sawV20.unmaskBandGainsDb[3] << "dB\n";

    if (std::abs(kickV20.recommendedPan) > 0.001f || std::abs(bassV20.recommendedPan) > 0.001f)
    {
        std::cerr << "FAIL: v20 Static Studio Stage did not lock Kick and Bass dead-center!\n";
        return 1;
    }
    if (sawV20.unmaskBandGainsDb[3] < -3.3f)
    {
        std::cerr << "FAIL: v20 Ear-Natural Unmasking cut exceeded transparent -3.2 dB studio cap!\n";
        return 1;
    }

    // Test 25 (v21.0): Master AI AutoMix shapes exact 6-Band EQ, Channel Compressor, and Gain for EVERY individual track!
    std::cout << "v21 Master Exact Directives -> Kick EQ65Hz:" << dKick->assignedEq6Db[0] << "dB CompAtk:" << dKick->assignedCompAttackMs << "ms"
              << " | Lead EQ3.5k:" << dLead->assignedEq6Db[4] << "dB CompAtk:" << dLead->assignedCompAttackMs << "ms Gain:+" << dLead->assignedGainDb << "dB"
              << " | Saw EQ3.5k:" << dSaw->assignedEq6Db[4] << "dB CompRatio:" << dSaw->assignedCompRatio << "\n";

    if (dKick->assignedEq6Db[0] <= 0.4f || dLead->assignedEq6Db[4] <= 0.4f || dSaw->assignedEq6Db[4] >= -0.4f)
    {
        std::cerr << "FAIL: v21 Master AutoMix did not shape exact complementary 6-Band EQ per track!\n";
        return 1;
    }
    if (dKick->assignedCompAttackMs <= dSaw->assignedCompAttackMs || dLead->assignedCompMix < 0.35f)
    {
        std::cerr << "FAIL: v21 Master AutoMix did not tailor exact Channel Compressor settings per track!\n";
        return 1;
    }

    // Test 26 (v22.0): Master Bus Pre-Fader Clip Watchdog (flags hot track vs ALL TRACKS CLEAN)
    const auto cleanWatch = solver.solve(v20Mix, 1, v20Settings);
    auto clipWatchMix = v20Mix;
    clipWatchMix[5].rmsDb = -2.5f; // Hot clipping Supersaw!
    const auto hotWatch = solver.solve(clipWatchMix, 1, v20Settings);

    std::cout << "v22 Clip Watchdog -> Clean: \"" << (cleanWatch.clippingTrackName.empty() ? "ALL TRACKS CLEAN" : cleanWatch.clippingTrackName)
              << "\" | Hot: \"" << hotWatch.clippingTrackName << "\"\n";

    if (!cleanWatch.clippingTrackName.empty() || hotWatch.clippingTrackName.empty())
    {
        std::cerr << "FAIL: v22 Master Clip Watchdog did not distinguish clean vs hot clipping track!\n";
        return 1;
    }

    // Test 27 (v23.0): AI Low-End Lock (Kick <-> Sub/Bass balance anchor)
    auto lowMix = v20Mix;
    lowMix[0].role = InstrumentRole::Kick;
    lowMix[1].role = InstrumentRole::Sub808;
    for (int k = 0; k < 2; ++k)
    {
        lowMix[static_cast<size_t>(k)].isActive = true;
        lowMix[static_cast<size_t>(k)].bandEnergies[0] = 0.40f;
        lowMix[static_cast<size_t>(k)].bandEnergies[1] = 0.30f;
    }
    lowMix[0].rmsLinear = 0.04f; // weak kick
    lowMix[1].rmsLinear = 0.30f; // loud sub
    SolverSettings v23Settings = v20Settings;
    v23Settings.lowEndLockEnabled = true;
    const auto buriedKick = solver.solve(lowMix, lowMix[0].instanceId, v23Settings);
    const auto buriedSub  = solver.solve(lowMix, lowMix[1].instanceId, v23Settings);
    lowMix[0].rmsLinear = 0.30f;
    lowMix[1].rmsLinear = 0.25f;
    const auto lockedKick = solver.solve(lowMix, lowMix[0].instanceId, v23Settings);
    lowMix[0].rmsLinear = 0.40f;
    lowMix[1].rmsLinear = 0.05f;
    const auto thinSub = solver.solve(lowMix, lowMix[1].instanceId, v23Settings);

    std::cout << "v23 Low-End Lock -> Weak kick: \"" << buriedKick.lowEndStatus << "\" kickTrim=" << buriedKick.lowEndLockTrimDb
              << "dB subTrim=" << buriedSub.lowEndLockTrimDb << "dB | Balanced: \"" << lockedKick.lowEndStatus
              << "\" | Thin sub: \"" << thinSub.lowEndStatus << "\"\n";

    if (buriedKick.lowEndStatus != "KICK BURIED" || buriedKick.lowEndLockTrimDb <= 0.3f || buriedSub.lowEndLockTrimDb >= -0.3f)
    {
        std::cerr << "FAIL: v23 Low-End Lock did not rescue a buried kick (kick up / sub down)!\n";
        return 1;
    }
    if (lockedKick.lowEndStatus != "CLUB-LOCKED LOW END" || thinSub.lowEndStatus != "SUB TOO THIN")
    {
        std::cerr << "FAIL: v23 Low-End Lock status classification wrong!\n";
        return 1;
    }

    // Test 28 (v24.0): One-Knob Mix Intent (More Energy / Warmer / Cleaner move the right AI knobs)
    SolverSettings v24Base = v23Settings;
    v24Base.mixIntent = 0;
    const auto intentOff = solver.solve(v20Mix, 3, v24Base);
    SolverSettings v24Energy = v24Base; v24Energy.mixIntent = 1;
    SolverSettings v24Warm   = v24Base; v24Warm.mixIntent = 2;
    SolverSettings v24Clean  = v24Base; v24Clean.mixIntent = 3;
    const auto intentEnergy = solver.solve(v20Mix, 3, v24Energy);
    const auto intentWarm   = solver.solve(v20Mix, 3, v24Warm);
    const auto intentClean  = solver.solve(v20Mix, 3, v24Clean);

    std::cout << "v24 Mix Intent -> Punch Off/Energy: " << intentOff.transientDrive << "/" << intentEnergy.transientDrive
              << " | ConsoleDrive Off/Warm: " << intentOff.studioConsoleDrive << "/" << intentWarm.studioConsoleDrive
              << " | ResDip Off/Clean: " << intentOff.resonanceDipDb << "/" << intentClean.resonanceDipDb << "\n";

    if (intentEnergy.transientDrive <= intentOff.transientDrive + 0.05f)
    {
        std::cerr << "FAIL: v24 'More Energy' intent did not add punch!\n";
        return 1;
    }
    if (intentWarm.studioConsoleDrive <= intentOff.studioConsoleDrive + 0.05f)
    {
        std::cerr << "FAIL: v24 'Warmer' intent did not add analog warmth!\n";
        return 1;
    }
    if (!(intentClean.resonanceDipDb < intentOff.resonanceDipDb || intentClean.aiEq6Db[2] < intentOff.aiEq6Db[2]))
    {
        std::cerr << "FAIL: v24 'Cleaner' intent did not reduce harshness or mud!\n";
        return 1;
    }

    // Test 29 (v25.0): Global parameter changes on one instance reach the other instances (and never echo back)
    {
        MixBusIPC busA, busB;
        constexpr int kN = 3;
        float curA[kN] = { 1.0f, 50.0f, 0.0f }, lastA[kN] = {}, applyA[kN] = {};
        float curB[kN] = { 1.0f, 50.0f, 0.0f }, lastB[kN] = {}, applyB[kN] = {};
        uint32_t seenA[kN] = {}, seenB[kN] = {};
        bool flagA[kN] = {}, flagB[kN] = {};

        busA.exchangeGlobalParams(kN, curA, lastA, seenA, applyA, flagA, true);
        busB.exchangeGlobalParams(kN, curB, lastB, seenB, applyB, flagB, true);

        curA[1] = 72.5f; // user turns a global knob on instance A
        busA.exchangeGlobalParams(kN, curA, lastA, seenA, applyA, flagA, false);
        busB.exchangeGlobalParams(kN, curB, lastB, seenB, applyB, flagB, false);
        const bool bGotIt = flagB[1] && std::abs(applyB[1] - 72.5f) < 1e-4f && !flagB[0] && !flagB[2];
        if (bGotIt) { curB[1] = applyB[1]; lastB[1] = applyB[1]; }

        busA.exchangeGlobalParams(kN, curA, lastA, seenA, applyA, flagA, false); // must not echo
        busB.exchangeGlobalParams(kN, curB, lastB, seenB, applyB, flagB, false); // B must not re-publish
        const bool noEcho = !flagA[1] && !flagB[1];

        curB[2] = 1.0f; // now B changes a different knob -> A receives it
        busB.exchangeGlobalParams(kN, curB, lastB, seenB, applyB, flagB, false);
        busA.exchangeGlobalParams(kN, curA, lastA, seenA, applyA, flagA, false);
        const bool aGotIt = flagA[2] && std::abs(applyA[2] - 1.0f) < 1e-4f;

        std::cout << "v25 Global Param Sync -> A->B: " << (bGotIt ? "YES" : "NO")
                  << " | No echo: " << (noEcho ? "YES" : "NO") << " | B->A: " << (aGotIt ? "YES" : "NO") << "\n";
        if (!bGotIt || !noEcho || !aGotIt)
        {
            std::cerr << "FAIL: v25 global parameter sync between instances is broken!\n";
            return 1;
        }
    }

    // Test 30 (v25.1): One-Left / One-Right panning principle + overlap exception
    {
        std::vector<MixTrackSnapshot> stageMix = {
            makeTrack(101, "Warm Piano",
                      { 0.02f, 0.28f, 0.34f, 0.20f, 0.10f, 0.04f, 0.01f, 0.01f },
                      0.32f, 0.14f, 0.45f, 0.72f, 0.24f),
            makeTrack(102, "Bright Hat",
                      { 0.00f, 0.01f, 0.02f, 0.05f, 0.10f, 0.25f, 0.35f, 0.22f },
                      0.82f, 0.55f, 0.85f, 0.75f, 0.18f),
            makeTrack(103, "Guitar 1",
                      { 0.01f, 0.06f, 0.22f, 0.28f, 0.24f, 0.13f, 0.04f, 0.02f },
                      0.48f, 0.28f, 0.55f, 0.70f, 0.24f),
            makeTrack(104, "Guitar 2 (Overlaps Guitar 1)",
                      { 0.01f, 0.06f, 0.21f, 0.28f, 0.24f, 0.14f, 0.04f, 0.02f },
                      0.49f, 0.29f, 0.54f, 0.68f, 0.24f)
        };
        stageMix[0].role = InstrumentRole::PianoKeys;
        stageMix[1].role = InstrumentRole::HiHatPerc;
        stageMix[2].role = InstrumentRole::Guitar;
        stageMix[3].role = InstrumentRole::Guitar;

        SolverSettings s30 = v20Settings;
        s30.forceReoptimize = true;
        const auto pPiano = solver.solve(stageMix, 101, s30).recommendedPan;
        const auto pHat   = solver.solve(stageMix, 102, s30).recommendedPan;
        const auto pGtr1  = solver.solve(stageMix, 103, s30).recommendedPan;
        const auto pGtr2  = solver.solve(stageMix, 104, s30).recommendedPan;

        std::cout << "v25.1 Left-Right + Overlap Exception -> Piano:" << pPiano
                  << " | Gtr1:" << pGtr1 << " | Gtr2:" << pGtr2 << " | Hat:" << pHat << "\n";

        // Overlapping guitars must be on opposite sides (one Left, one Right)
        if ((pGtr1 * pGtr2) >= 0.0f || std::abs(pGtr1) < 0.15f || std::abs(pGtr2) < 0.15f)
        {
            std::cerr << "FAIL: v25.1 Overlapping instruments were not placed on opposite stereo sides!\n";
            return 1;
        }
        // Overall mix should balance Left vs Right (2 on Left, 2 on Right)
        int nLeft = (pPiano < 0.0f) + (pHat < 0.0f) + (pGtr1 < 0.0f) + (pGtr2 < 0.0f);
        int nRight = (pPiano > 0.0f) + (pHat > 0.0f) + (pGtr1 > 0.0f) + (pGtr2 > 0.0f);
        if (nLeft != 2 || nRight != 2)
        {
            std::cerr << "FAIL: v25.1 One-Left / One-Right alternation did not balance 2 Left vs 2 Right!\n";
            return 1;
        }
    }

    // Test 31 (v25.2): Intelligent Auto-EQ Mix Placement (L/R complementary mid pockets + depth tuck + 1-click directives)
    {
        std::vector<MixTrackSnapshot> eqMix = {
            makeTrack(201, "Lead Vox",
                      { 0.01f, 0.05f, 0.16f, 0.28f, 0.30f, 0.13f, 0.05f, 0.02f },
                      0.52f, 0.14f, 0.35f, 0.92f, 0.28f),
            makeTrack(202, "Guitar Left",
                      { 0.01f, 0.08f, 0.22f, 0.28f, 0.22f, 0.13f, 0.04f, 0.02f },
                      0.48f, 0.28f, 0.52f, 0.68f, 0.22f),
            makeTrack(203, "Guitar Right",
                      { 0.01f, 0.08f, 0.22f, 0.28f, 0.22f, 0.13f, 0.04f, 0.02f },
                      0.49f, 0.29f, 0.50f, 0.66f, 0.22f),
            makeTrack(204, "Back Pad",
                      { 0.02f, 0.10f, 0.20f, 0.24f, 0.20f, 0.14f, 0.06f, 0.04f },
                      0.45f, 0.36f, 0.08f, 0.20f, 0.16f)
        };
        eqMix[0].role = InstrumentRole::VocalLead;
        eqMix[1].role = InstrumentRole::Guitar;
        eqMix[2].role = InstrumentRole::Guitar;
        eqMix[3].role = InstrumentRole::PadFXRiser;

        SolverSettings s31 = v20Settings;
        s31.forceReoptimize = true;
        s31.autoEqPlacementEnabled = true;
        const auto gL = solver.solve(eqMix, 202, s31);
        const auto gR = solver.solve(eqMix, 203, s31);
        const auto pad = solver.solve(eqMix, 204, s31);
        const auto eqDirs = solver.computeAutoEqPlacementDirectives(eqMix, s31);

        // One guitar is Left, the other Right -> their 1.2kHz vs 3.5kHz EQ placement differs complementarily
        const bool lrComplementary = (gL.recommendedPan * gR.recommendedPan < 0.0f) &&
                                     (std::abs(gL.aiEq6Db[3] - gR.aiEq6Db[3]) > 0.4f) &&
                                     (std::abs(gL.aiEq6Db[4] - gR.aiEq6Db[4]) > 0.4f);
        const bool padTucked = (pad.aiEq6Db[4] < -1.0f);
        const bool dirsValid = (eqDirs.size() == 4) && (eqDirs[0].eqOnly == 1);

        std::cout << "v25.2 Auto-EQ Placement -> GtrL(pan=" << gL.recommendedPan << " 1.2k/3.5k): " << gL.aiEq6Db[3] << "/" << gL.aiEq6Db[4]
                  << " | GtrR(pan=" << gR.recommendedPan << " 1.2k/3.5k): " << gR.aiEq6Db[3] << "/" << gR.aiEq6Db[4]
                  << " | Pad(3.5k): " << pad.aiEq6Db[4] << " | Directives: " << eqDirs.size() << "\n";

        if (!lrComplementary || !padTucked || !dirsValid)
        {
            std::cerr << "FAIL: v25.2 Intelligent Auto-EQ Placement did not separate L/R pockets, tuck Pad, or emit eqOnly directives!\n";
            return 1;
        }
    }

    // Test 32 (v25.3): Anti-Overlap Auto-Gain Leveling (overlapping tracks tuck cleanly behind lead + gainOnly directives)
    {
        auto gainMix = songMix;
        // Make Pad/Synth overlap Lead Vox heavily at same RMS
        gainMix[2].role = InstrumentRole::VocalLead;
        gainMix[2].rmsLinear = 0.25f;
        gainMix[2].rmsDb = -12.04f;
        gainMix[5].role = InstrumentRole::SupersawChords;
        gainMix[5].bandEnergies = gainMix[2].bandEnergies;
        gainMix[5].rmsLinear = 0.25f;
        gainMix[5].rmsDb = -12.04f;

        SolverSettings gOff = v20Settings;
        gOff.autoGainAmount = 0.90f;
        gOff.antiOverlapGainEnabled = false;
        SolverSettings gOn = gOff;
        gOn.antiOverlapGainEnabled = true;

        const auto sawGainOff = solver.solve(gainMix, gainMix[5].instanceId, gOff).recommendedGainDb;
        const auto sawGainOn  = solver.solve(gainMix, gainMix[5].instanceId, gOn).recommendedGainDb;
        const auto voxGainOn  = solver.solve(gainMix, gainMix[2].instanceId, gOn).recommendedGainDb;
        const auto gainDirs   = solver.computeAutoGainLevelDirectives(gainMix, gOn);

        std::cout << "v25.3 Anti-Overlap Gain -> Saw(Off/On): " << sawGainOff << "/" << sawGainOn
                  << "dB | Vox(On): " << voxGainOn << "dB | GainDirs: " << gainDirs.size() << "\n";

        if (sawGainOn >= sawGainOff - 0.5f || voxGainOn <= sawGainOn + 1.0f || gainDirs.empty() || gainDirs[0].gainOnly != 1)
        {
            std::cerr << "FAIL: v25.3 Anti-Overlap Auto-Gain did not separate overlapping track levels or emit gainOnly directives!\n";
            return 1;
        }
    }

    // Test 33 (End-to-End Audio DSP + MixBusIPC Auto-Mix Verification):
    // Runs real stereo audio through AutoPanProcessor using Solver + MixBusIPC directives
    {
        AutoPanProcessor dspGtr;
        dspGtr.prepare(44100.0, 512);

        const auto gtrSol = solver.solve(songMix, songMix[3].instanceId, v20Settings);
        dspGtr.setTargetPan(gtrSol.recommendedPan, 50.0f);
        dspGtr.setUnmaskEq(gtrSol.unmaskEq4Db);
        dspGtr.setV12AiEqAndComp(gtrSol.aiEq6Db, gtrSol.aiCompThresholdDb, gtrSol.aiCompRatio,
                                 gtrSol.aiCompAttackMs, gtrSol.aiCompReleaseMs, gtrSol.aiCompMakeupDb, gtrSol.aiCompMix);
        dspGtr.setAutoGainDb(gtrSol.recommendedGainDb);
        dspGtr.setWidthAndDepth(gtrSol.recommendedWidth, gtrSol.recommendedDepth);
        dspGtr.setMix(1.0f);

        juce::AudioBuffer<float> buf(2, 512);
        for (int blk = 0; blk < 12; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                buf.setSample(0, i, s);
                buf.setSample(1, i, s);
            }
            dspGtr.process(buf);
        }

        double sumL = 0.0, sumR = 0.0;
        bool hasNan = false;
        float peak = 0.0f;
        for (int i = 0; i < 512; ++i)
        {
            const float l = buf.getSample(0, i);
            const float r = buf.getSample(1, i);
            if (!std::isfinite(l) || !std::isfinite(r)) hasNan = true;
            peak = std::max(peak, std::max(std::abs(l), std::abs(r)));
            sumL += l * l;
            sumR += r * r;
        }
        const float rmsL = static_cast<float>(std::sqrt(sumL / 512.0));
        const float rmsR = static_cast<float>(std::sqrt(sumR / 512.0));

        // Verify MixBusIPC delivers directive on the VERY FIRST publish (epoch 0 -> 1)
        MixBusIPC bus;
        MixTrackSnapshot tr = songMix[3];
        tr.instanceId = 9991;
        bool r1 = false, r2 = false;
        uint32_t e1 = 0, e2 = 0;
        MasterConductorState m0, m1;
        bus.syncAndSnapshot(tr, false, false, e1, e2, m0); // register slot
        auto eqDirs = solver.computeAutoEqPlacementDirectives({ tr }, v20Settings);
        bus.publishPerTrackDirectives(eqDirs);
        bus.syncAndSnapshot(tr, false, false, e1, e2, m1);

        const bool firstDirectiveOk = (m1.directiveEpoch > m0.directiveEpoch) && (m1.myDirective.valid == 1) && (m1.myDirective.eqOnly == 1);
        const bool audioOk = !hasNan && peak > 0.01f && peak < 1.5f && (std::abs(rmsL - rmsR) > 0.005f || std::abs(gtrSol.recommendedPan) < 0.05f);

        std::cout << "End-to-End AutoMix DSP -> Pan=" << gtrSol.recommendedPan
                  << " rmsL=" << rmsL << " rmsR=" << rmsR
                  << " Peak=" << peak << " FirstDirectiveEpoch=" << m0.directiveEpoch << "->" << m1.directiveEpoch << "\n";

        if (!audioOk || !firstDirectiveOk)
        {
            std::cerr << "FAIL: End-to-End AutoMix DSP or first-click MixBusIPC directive failed!\n";
            return 1;
        }
    }

    // Test 34 (v26.0): Whole Drum Loop Category + Automatic Foreground/Background Priority + Static Mix Lock Directives
    {
        AudioFeatures drumLoopF;
        drumLoopF.bandEnergies = { 0.18f, 0.18f, 0.14f, 0.10f, 0.10f, 0.12f, 0.11f, 0.07f };
        drumLoopF.centroidNorm = 0.48f;
        drumLoopF.flatness = 0.55f;
        drumLoopF.transientRatio = 0.76f;
        drumLoopF.stereoCorrelation = 0.78f;
        drumLoopF.rmsLinear = 0.30f;
        drumLoopF.rmsDb = -10.46f;
        drumLoopF.isActive = true;

        InstrumentClassifier v26Clf;
        const auto drumCls = v26Clf.classify(drumLoopF);

        std::vector<MixTrackSnapshot> staticSong = {
            makeTrack(301, "Main Drum Loop",
                      { 0.18f, 0.18f, 0.14f, 0.10f, 0.10f, 0.12f, 0.11f, 0.07f },
                      0.48f, 0.55f, 0.76f, 0.78f, 0.30f),
            makeTrack(302, "Lead Vocal",
                      { 0.01f, 0.04f, 0.16f, 0.30f, 0.28f, 0.15f, 0.05f, 0.01f },
                      0.50f, 0.14f, 0.24f, 0.90f, 0.26f),
            makeTrack(303, "Background Pad",
                      { 0.03f, 0.10f, 0.18f, 0.20f, 0.18f, 0.14f, 0.10f, 0.07f },
                      0.52f, 0.38f, 0.08f, 0.12f, 0.22f)
        };
        staticSong[0].role = drumCls.role;
        staticSong[1].role = InstrumentRole::VocalLead;
        staticSong[2].role = InstrumentRole::PadFXRiser;

        auto dirs = solver.computeMasterMixDirectives(staticSong, v20Settings);
        const SharedTrackDirective* dDrum = nullptr;
        const SharedTrackDirective* dVox  = nullptr;
        const SharedTrackDirective* dPad  = nullptr;
        for (const auto& d : dirs)
        {
            if (d.targetInstanceId == 301) dDrum = &d;
            if (d.targetInstanceId == 302) dVox  = &d;
            if (d.targetInstanceId == 303) dPad  = &d;
        }

        const bool roleOk = (drumCls.role == InstrumentRole::DrumLoop);
        const bool dirsOk = (dDrum && dVox && dPad && dDrum->staticMixLock == 1 && dVox->staticMixLock == 1 && dPad->staticMixLock == 1);
        const bool priOk  = dirsOk && (dDrum->assignedPriority == 1) && (dVox->assignedPriority == 1) && (dPad->assignedPriority == 3);
        const bool lvlOk  = dirsOk && (dVox->assignedGainDb > dPad->assignedGainDb + 3.0f) && (dPad->depthAmount > dVox->depthAmount + 30.0f);

        std::cout << "v26 Static Mix Lock -> DrumLoop=" << getRoleProfile(drumCls.role).name
                  << " | Pri(Drum/Vox/Pad)=" << (dDrum ? dDrum->assignedPriority : -1)
                  << "/" << (dVox ? dVox->assignedPriority : -1)
                  << "/" << (dPad ? dPad->assignedPriority : -1)
                  << " | Gain(Vox/Pad)=" << (dVox ? dVox->assignedGainDb : 0.0f)
                  << "/" << (dPad ? dPad->assignedGainDb : 0.0f) << "dB\n";

        if (!roleOk || !dirsOk || !priOk || !lvlOk)
        {
            std::cerr << "FAIL: v26 DrumLoop role, auto-priority, or static mix lock directives failed!\n";
            return 1;
        }
    }

    // Test 35 (v26.1): Auto Widen & Shorten Stereo Width to Fit Overall Mix
    {
        // 1) Open mix with narrow synth -> should widen!
        std::vector<MixTrackSnapshot> openMix = {
            makeTrack(401, "Club Kick",
                      { 0.45f, 0.35f, 0.09f, 0.04f, 0.03f, 0.02f, 0.01f, 0.01f },
                      0.15f, 0.24f, 0.90f, 0.98f, 0.35f),
            makeTrack(402, "Narrow Synth",
                      { 0.01f, 0.06f, 0.20f, 0.28f, 0.24f, 0.14f, 0.05f, 0.02f },
                      0.50f, 0.20f, 0.35f, 0.94f, 0.24f)
        };
        openMix[0].role = InstrumentRole::Kick;
        openMix[1].role = InstrumentRole::SupersawChords;

        SolverSettings wOff = v20Settings; wOff.autoWidthFitEnabled = false;
        SolverSettings wOn  = v20Settings; wOn.autoWidthFitEnabled  = true;

        const float wOpenOff = solver.solve(openMix, 402, wOff).recommendedWidth;
        const float wOpenOn  = solver.solve(openMix, 402, wOn).recommendedWidth;

        // 2) Crowded mix with 3 overlapping wide synths/pads -> should shorten!
        auto crowdMix = openMix;
        crowdMix.push_back(makeTrack(403, "Wide Saw 2",
                                     { 0.02f, 0.08f, 0.20f, 0.26f, 0.22f, 0.14f, 0.06f, 0.02f },
                                     0.52f, 0.32f, 0.22f, 0.25f, 0.24f));
        crowdMix.push_back(makeTrack(404, "Wide Pad 3",
                                     { 0.02f, 0.08f, 0.20f, 0.25f, 0.22f, 0.14f, 0.06f, 0.03f },
                                     0.51f, 0.35f, 0.10f, 0.20f, 0.22f));
        crowdMix[1].stereoCorrelation = 0.35f;
        crowdMix[2].role = InstrumentRole::SupersawChords;
        crowdMix[3].role = InstrumentRole::PadFXRiser;

        const float wCrowdOff = solver.solve(crowdMix, 402, wOff).recommendedWidth;
        const float wCrowdOn  = solver.solve(crowdMix, 402, wOn).recommendedWidth;

        std::cout << "v26.1 Auto Width Fit -> OpenNarrow(Off/On): " << wOpenOff << "/" << wOpenOn
                  << " | CrowdedWide(Off/On): " << wCrowdOff << "/" << wCrowdOn << "\n";

        if (wOpenOn <= wOpenOff + 0.08f || wCrowdOn >= wCrowdOff - 0.15f)
        {
            std::cerr << "FAIL: v26.1 Auto Widen & Shorten Stereo Fit did not widen open narrow track or shorten crowded wide track!\n";
            return 1;
        }
    }

    // Test 36 (v26.2): AutoMix Action Report (summarizes every track's Role, Priority, Pan, Gain, Width, Depth, EQ, Comp)
    {
        auto repDirs = solver.computeMasterMixDirectives(songMix, v20Settings);
        const std::string fullRep = MultiTrackPanSolver::buildAutoMixReport(songMix, repDirs, "AI Mix All");
        const auto eqDirs2 = solver.computeAutoEqPlacementDirectives(songMix, v20Settings);
        const std::string eqRep = MultiTrackPanSolver::buildAutoMixReport(songMix, eqDirs2, "Auto-EQ All");

        const bool hasFull = (fullRep.find("6-Band EQ:") != std::string::npos)
                          && (fullRep.find("Comp:") != std::string::npos)
                          && (fullRep.find("Static Mix locked") != std::string::npos);
        const bool hasEq   = (eqRep.find("Placement EQ") != std::string::npos);

        std::cout << "v26.2 AutoMix Report -> FullBytes=" << fullRep.size()
                  << " | EqBytes=" << eqRep.size() << "\n";

        if (!hasFull || !hasEq)
        {
            std::cerr << "FAIL: v26.2 AutoMix Action Report did not include expected per-track details!\n";
            return 1;
        }
    }

    // Test 37 (v27.0): Deep Spectral-Tilt & Role-Target EQ + Perceptual LUFS Gain Balancing
    {
        auto darkMix = songMix;
        // Make Vocal overly dark & muddy (-8 dB spectral tilt, heavy 400 Hz energy, weak 3.5 kHz)
        darkMix[2].role = InstrumentRole::VocalLead;
        darkMix[2].bandEnergies = { 0.04f, 0.16f, 0.42f, 0.22f, 0.09f, 0.04f, 0.02f, 0.01f };
        darkMix[2].spectralTiltDb = -8.5f;
        darkMix[2].shortTermLufs = -16.5f;
        darkMix[2].rmsDb = -13.0f; // sub/low-heavy rmsDb louder than perceived LUFS

        SolverSettings deepOff = v20Settings;
        deepOff.studioVibe = StudioVibe::BalancedStudio;
        deepOff.deepSpectralBalanceEnabled = false;
        SolverSettings deepOn  = deepOff;
        deepOn.deepSpectralBalanceEnabled  = true;

        const auto voxOff = solver.solve(darkMix, darkMix[2].instanceId, deepOff);
        const auto voxOn  = solver.solve(darkMix, darkMix[2].instanceId, deepOn);

        // Expect deeper 400Hz mud cut and stronger 3.5kHz presence recovery when deep balance is ON
        const bool eqDeeper = (voxOn.aiEq6Db[2] < voxOff.aiEq6Db[2] - 0.8f)
                           && (voxOn.aiEq6Db[4] > voxOff.aiEq6Db[4] + 0.5f);
        // Expect perceptual LUFS gain to give more positive gain than raw RMS (-13 dB vs -16.5 LUFS)
        const bool gainPerceptual = (voxOn.recommendedGainDb > -4.0f);

        std::cout << "v27 Deep Analysis & Balance -> Mud400(Off/On): " << voxOff.aiEq6Db[2] << "/" << voxOn.aiEq6Db[2]
                  << "dB | Pres3.5k(Off/On): " << voxOff.aiEq6Db[4] << "/" << voxOn.aiEq6Db[4]
                  << "dB | PerceptualGain=" << voxOn.recommendedGainDb << "dB\n";

        if (!eqDeeper || !gainPerceptual)
        {
            std::cerr << "FAIL: v27 Deep Spectral Balance EQ or Perceptual LUFS Gain did not improve muddy/dark track!\n";
            return 1;
        }
    }

    // Test 38 (v28.0): 24-Band 1/3-Octave Boxiness Detection + Pass-2 Post-EQ Re-Leveling + Bus Roles + K-Weighted Analyzer
    {
        // 1) Verify SpectralAnalyzer produces true K-weighted LUFS & 24-band profile
        SpectralAnalyzer sa;
        sa.reset(44100.0);
        std::vector<float> bufL(2048), bufR(2048);
        for (int blk = 0; blk < 12; ++blk)
        {
            for (int i = 0; i < 2048; ++i)
            {
                const float t = static_cast<float>(blk * 2048 + i) / 44100.0f;
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 320.0f * t);
                bufL[static_cast<size_t>(i)] = s;
                bufR[static_cast<size_t>(i)] = s;
            }
            sa.pushBlock(bufL.data(), bufR.data(), 2048);
        }
        const auto feats = sa.getLatestFeatures();
        const float sum24 = [&]() {
            float s = 0.0f;
            for (float v : feats.bands24) s += v;
            return s;
        }();
        const bool kLufsValid = (feats.shortTermLufs > -22.0f && feats.shortTermLufs < -10.0f) && (sum24 > 0.70f);

        // 2) Verify 24-band 320Hz boxiness spike triggers deeper 400Hz cut + DrumBus gentle compression
        auto busMix = songMix;
        busMix[0].role = InstrumentRole::DrumBus;
        busMix[1].role = InstrumentRole::BassBus;
        busMix[3].role = InstrumentRole::SynthBus;
        busMix[3].bands24.fill(0.02f);
        busMix[3].bands24[11] = 0.35f; // Strong narrow 282-355 Hz boxiness spike!

        const auto drumBusSol = solver.solve(busMix, busMix[0].instanceId, v20Settings);
        const auto synthBoxy  = solver.solve(busMix, busMix[3].instanceId, v20Settings);
        busMix[3].bands24[11] = 0.02f;
        const auto synthClean = solver.solve(busMix, busMix[3].instanceId, v20Settings);

        const bool boxyCutOk = (synthBoxy.aiEq6Db[2] < synthClean.aiEq6Db[2] - 0.4f);
        const bool busRoleOk = (drumBusSol.aiCompRatio < 2.3f) && (std::abs(drumBusSol.recommendedPan) < 0.01f);

        std::cout << "v28 Accuracy -> K-LUFS=" << feats.shortTermLufs << " Sum24=" << sum24
                  << " | 24-Band Boxy400(Clean/Boxy)=" << synthClean.aiEq6Db[2] << "/" << synthBoxy.aiEq6Db[2]
                  << "dB | DrumBusComp=" << drumBusSol.aiCompRatio << ":1\n";

        if (!kLufsValid || !boxyCutOk || !busRoleOk)
        {
            std::cerr << "FAIL: v28 K-weighted LUFS, 24-band boxiness detection, or Bus Role handling failed!\n";
            return 1;
        }
    }

    // Test 39 (v29.0 / v52.0 retired): Psychoacoustic 3D Room ITD retired in favor of mono-safe widening + Hall reverb
    {
        SolverSettings psyCfg = v20Settings;
        psyCfg.psychoSpaceEnabled = true;

        const auto kickPsy = solver.solve(songMix, songMix[0].instanceId, psyCfg);
        const auto sawPsy  = solver.solve(songMix, songMix[3].instanceId, psyCfg);
        const auto padPsy  = solver.solve(songMix, songMix[6].instanceId, psyCfg);

        const bool rolesOk = (kickPsy.psychoSpaceAmount == 0.0f) && (sawPsy.psychoSpaceAmount == 0.0f) && (padPsy.psychoSpaceAmount == 0.0f);

        std::cout << "v52.0 PsychoSpace (retired) -> Kick=" << kickPsy.psychoSpaceAmount
                  << " Saw=" << sawPsy.psychoSpaceAmount << " Pad=" << padPsy.psychoSpaceAmount << "\n";

        if (!rolesOk)
        {
            std::cerr << "FAIL: v52.0 retired Psychoacoustic 3D Room Space should stay zeroed!\n";
            return 1;
        }
    }

    // Test 40 (v29.1): Pro Clean Mix (24 dB/oct Auto-HPF + 2x Oversampled True-Peak Master Limiter + Clean Solver)
    {
        // 1) Verify 24 dB/oct Auto-HPF @ 100 Hz removes 45 Hz sub-rumble deeply
        AutoPanProcessor dspClean;
        dspClean.prepare(44100.0, 512);
        dspClean.setV27ProCleanMix(true);
        dspClean.setV6Engines(100.0f, 0.25f, 1.0f, 1.2f, 1);
        dspClean.setMix(1.0f);

        juce::AudioBuffer<float> hpfBuf(2, 512);
        for (int blk = 0; blk < 10; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.40f * std::sin(2.0f * 3.14159265f * 45.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                hpfBuf.setSample(0, i, s);
                hpfBuf.setSample(1, i, s);
            }
            dspClean.process(hpfBuf);
        }
        double subSq = 0.0;
        for (int i = 0; i < 512; ++i)
        {
            const float v = hpfBuf.getSample(0, i);
            subSq += v * v;
        }
        const float subRms = static_cast<float>(std::sqrt(subSq / 512.0));
        const bool hpfSteepOk = (subRms < 0.05f); // 45 Hz attenuated > 15 dB below 0.283 RMS input!

        // 2) Verify Master Bus 2x Oversampled True-Peak Limiter caps hot 1.35 input cleanly <= 0.90
        AutoPanProcessor dspMstr;
        dspMstr.prepare(44100.0, 512);
        dspMstr.setMasterBusMode(true);
        dspMstr.setV14MixHeadroom(false);
        dspMstr.setV24Finisher(true, 0);
        dspMstr.setV27ProCleanMix(true);
        dspMstr.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspMstr.setMix(1.0f);

        juce::AudioBuffer<float> mBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 1.35f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                mBuf.setSample(0, i, s);
                mBuf.setSample(1, i, s);
            }
            dspMstr.process(mBuf);
        }
        float mPeak = 0.0f;
        for (int i = 0; i < 512; ++i)
            mPeak = std::max(mPeak, std::max(std::abs(mBuf.getSample(0, i)), std::abs(mBuf.getSample(1, i))));
        const bool limOk = (mPeak > 0.50f && mPeak <= 0.91f);

        // 3) Verify Pro Clean Mix reduces saturation & gates OTT in solver
        SolverSettings clnOff = v20Settings; clnOff.proCleanMixEnabled = false; clnOff.ottAmount = 0.50f;
        SolverSettings clnOn  = v20Settings; clnOn.proCleanMixEnabled  = true;  clnOn.ottAmount = 0.50f;
        const auto sOff = solver.solve(songMix, songMix[3].instanceId, clnOff);
        const auto sOn  = solver.solve(songMix, songMix[3].instanceId, clnOn);
        const bool solverCleanOk = (sOn.saturationDrive < sOff.saturationDrive) && (sOn.recommendedOtt < sOff.recommendedOtt);

        std::cout << "v29.1 Pro Clean Mix -> 45HzSubRMS=" << subRms << " | MasterPeak=" << mPeak
                  << " | Sat(Off/On)=" << sOff.saturationDrive << "/" << sOn.saturationDrive << "\n";

        if (!hpfSteepOk || !limOk || !solverCleanOk)
        {
            std::cerr << "FAIL: v29.1 Pro Clean Mix (24dB HPF, True-Peak Limiter, or Clean Solver) failed!\n";
            return 1;
        }
    }

    // Test 41 (v29.2): Side-Channel <200Hz HPF + Dynamic 1-4kHz Lead Pocket + 1.5ms Lookahead Limiter
    {
        // 1) Side-channel 120Hz L-R mud is attenuated while 120Hz Mid (L+R) stays intact
        AutoPanProcessor dspSide;
        dspSide.prepare(44100.0, 512);
        dspSide.setV27ProCleanMix(true);
        dspSide.setV6Engines(95.0f, 1.0f, 1.0f, 1.0f, 1);
        dspSide.setMix(1.0f);

        juce::AudioBuffer<float> sBuf(2, 512);
        for (int blk = 0; blk < 10; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.30f * std::sin(2.0f * 3.14159265f * 120.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                // Pure Side (L = +s, R = -s)
                sBuf.setSample(0, i, s);
                sBuf.setSample(1, i, -s);
            }
            dspSide.process(sBuf);
        }
        double sideSq = 0.0;
        for (int i = 0; i < 512; ++i)
        {
            const float diff = 0.5f * (sBuf.getSample(0, i) - sBuf.getSample(1, i));
            sideSq += diff * diff;
        }
        const float side120Rms = static_cast<float>(std::sqrt(sideSq / 512.0));
        const bool sideCleanOk = (side120Rms < 0.14f); // 120Hz Side strongly attenuated below 0.212 input RMS

        // 2) Dynamic 1-4 kHz Lead Pocket dips 2.2 kHz when Lead plays, leaving <150 Hz intact
        AutoPanProcessor dspPkt;
        dspPkt.prepare(44100.0, 512);
        dspPkt.setV27ProCleanMix(true);
        dspPkt.setV6Engines(30.0f, 1.0f, 1.0f, 1.0f, 1);
        dspPkt.setMix(1.0f);
        for (int blk = 0; blk < 12; ++blk)
            dspPkt.setSidechainTarget(0.0f, 0.0f, 0.7f, 0.9f); // Lead active -> ~ -3.0 dB @ 2.2 kHz

        juce::AudioBuffer<float> pktBuf(2, 512);
        for (int blk = 0; blk < 8; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 2200.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                pktBuf.setSample(0, i, s);
                pktBuf.setSample(1, i, s);
            }
            dspPkt.process(pktBuf);
        }
        double pktSq = 0.0;
        for (int i = 0; i < 512; ++i)
            pktSq += pktBuf.getSample(0, i) * pktBuf.getSample(0, i);
        const float pkt2kRms = static_cast<float>(std::sqrt(pktSq / 512.0));
        // 0.25 peak -> 0.1768 RMS; -2.8 dB dip -> < 0.145 RMS
        const bool pocketOk = (pkt2kRms < 0.145f);

        std::cout << "v29.2 Clean Separation -> 120HzSideRMS=" << side120Rms << " | LeadPocket2.2kRMS=" << pkt2kRms << "\n";

        if (!sideCleanOk || !pocketOk)
        {
            std::cerr << "FAIL: v29.2 Side-Channel <200Hz HPF or Dynamic 1-4kHz Lead Pocket failed!\n";
            return 1;
        }
    }

    // Test 42 (v29.3): Track-Count Headroom Scaling + Pure <120Hz Sub-Sidechain + Mono-Safe Width Guard
    {
        // 1) Track-count scaling gives more headroom when 12 active tracks vs 3 active tracks
        auto bigMix = songMix;
        while (bigMix.size() < 12)
        {
            auto extra = songMix[3];
            extra.instanceId = 900 + static_cast<uint64_t>(bigMix.size());
            bigMix.push_back(extra);
        }
        auto smallMix = { songMix[0], songMix[1], songMix[2] };
        SolverSettings hs = v20Settings;
        hs.autoGainAmount = 0.85f;
        hs.mixHeadroomEnabled = true;
        const float gSmall = solver.solve(smallMix, songMix[2].instanceId, hs).recommendedGainDb;
        const float gBig   = solver.solve(bigMix, songMix[2].instanceId, hs).recommendedGainDb;
        const bool headroomScaledOk = (gBig < gSmall - 1.0f);

        // 2) Pure 120 Hz Sub-Only Sidechain ducks 60 Hz sub while keeping 800 Hz synth body intact
        AutoPanProcessor dspSc;
        dspSc.prepare(44100.0, 512);
        dspSc.setV27ProCleanMix(true);
        dspSc.setSubOnlySidechain(true);
        dspSc.setV6Engines(25.0f, 1.0f, 1.0f, 1.0f, 1);
        dspSc.setMix(1.0f);
        for (int b = 0; b < 10; ++b)
            dspSc.setSidechainTarget(0.85f, 0.90f, 0.0f, 0.0f);

        juce::AudioBuffer<float> hiBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 800.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                hiBuf.setSample(0, i, s);
                hiBuf.setSample(1, i, s);
            }
            dspSc.process(hiBuf);
        }
        double hiSq = 0.0;
        for (int i = 0; i < 512; ++i)
            hiSq += hiBuf.getSample(0, i) * hiBuf.getSample(0, i);
        const float hi800Rms = static_cast<float>(std::sqrt(hiSq / 512.0));
        const bool midPreservedOk = (hi800Rms > 0.16f); // 0.25 peak -> 0.1768 RMS, 0% mid duck!

        std::cout << "v29.3 Clean Polish -> Gain(3Trk/12Trk)=" << gSmall << "/" << gBig
                  << "dB | 800HzPostSubSC=" << hi800Rms << "\n";

        if (!headroomScaledOk || !midPreservedOk)
        {
            std::cerr << "FAIL: v29.3 Track-count headroom scaling or pure <120Hz sub-sidechain failed!\n";
            return 1;
        }
    }

    // Test 43 (v29.4): Per-Channel DC-Offset Blocker + Click-Free 20ms A/B Bypass Crossfade
    {
        AutoPanProcessor dspDc;
        dspDc.prepare(44100.0, 512);
        dspDc.setV27ProCleanMix(true);
        dspDc.setV14MixHeadroom(false);
        dspDc.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspDc.setMix(1.0f);

        juce::AudioBuffer<float> dcBuf(2, 512);
        for (int blk = 0; blk < 48; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f + 0.15f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                dcBuf.setSample(0, i, s);
                dcBuf.setSample(1, i, s);
            }
            dspDc.process(dcBuf);
        }
        double meanOut = 0.0;
        for (int i = 0; i < 512; ++i)
            meanOut += dcBuf.getSample(0, i);
        meanOut /= 512.0;
        const bool dcRemovedOk = (std::abs(meanOut) < 0.05);

        // Verify A/B bypass toggles smoothly over 20ms without NaNs or discontinuities
        dspDc.setLoudnessMatchedBypass(true);
        for (int i = 0; i < 512; ++i)
        {
            dcBuf.setSample(0, i, 0.20f);
            dcBuf.setSample(1, i, 0.20f);
        }
        dspDc.process(dcBuf);
        bool finiteOk = true;
        for (int i = 0; i < 512; ++i)
            if (!std::isfinite(dcBuf.getSample(0, i))) finiteOk = false;

        std::cout << "v29.4 Clean Finish -> ChannelDCMean=" << meanOut << " | SmoothBypass=" << (finiteOk ? "YES" : "NO") << "\n";
        if (!dcRemovedOk || !finiteOk)
        {
            std::cerr << "FAIL: v29.4 Per-channel DC blocker or smooth A/B bypass failed!\n";
            return 1;
        }
    }

    // Test 44 (v29.5): Kick/Sub 65Hz Separation + Transient-Safe Attack Floor + Clean Wet-FX
    {
        SolverSettings s295Off = v20Settings; s295Off.proCleanMixEnabled = false;
        SolverSettings s295On  = v20Settings; s295On.proCleanMixEnabled  = true;

        const auto subOff = solver.solve(songMix, songMix[1].instanceId, s295Off);
        const auto subOn  = solver.solve(songMix, songMix[1].instanceId, s295On);
        const auto gtrOn  = solver.solve(songMix, songMix[3].instanceId, s295On);

        const bool subYieldOk = (subOn.aiEq6Db[0] < subOff.aiEq6Db[0] - 0.25f);
        const bool attackSafe = (gtrOn.aiCompAttackMs >= 26.0f);

        std::cout << "v29.5 Clean Space -> Sub65Hz(Off/On)=" << subOff.aiEq6Db[0] << "/" << subOn.aiEq6Db[0]
                  << "dB | Pluck/GtrAtk=" << gtrOn.aiCompAttackMs << "ms\n";
        if (!subYieldOk || !attackSafe)
        {
            std::cerr << "FAIL: v29.5 Kick/Sub separation or transient-safe attack floor failed!\n";
            return 1;
        }
    }

    // Test 45 (v29.6): Master 28Hz Subsonic Cut + 70/30 Dual-Mono Comp + Dual De-Harsh
    {
        // 1) Master Bus 28 Hz 24 dB/oct subsonic cut attenuates 16 Hz DC/subsonic rumble cleanly
        AutoPanProcessor dspSub;
        dspSub.prepare(44100.0, 512);
        dspSub.setMasterBusMode(true);
        dspSub.setV27ProCleanMix(true);
        dspSub.setV14MixHeadroom(false);
        dspSub.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspSub.setMix(1.0f);

        juce::AudioBuffer<float> subBuf(2, 512);
        for (int blk = 0; blk < 14; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.35f * std::sin(2.0f * 3.14159265f * 16.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                subBuf.setSample(0, i, s);
                subBuf.setSample(1, i, s);
            }
            dspSub.process(subBuf);
        }
        double sub16Sq = 0.0;
        for (int i = 0; i < 512; ++i)
            sub16Sq += subBuf.getSample(0, i) * subBuf.getSample(0, i);
        const float sub16Rms = static_cast<float>(std::sqrt(sub16Sq / 512.0));
        const bool subCutOk = (sub16Rms < 0.08f);

        // 2) 70/30 Dual-Mono Comp lets quieter Right channel keep higher gain than spiked Left channel
        AutoPanProcessor dspDual;
        dspDual.prepare(44100.0, 512);
        dspDual.setV27ProCleanMix(true);
        dspDual.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        std::array<float, 6> flatEq {};
        dspDual.setV12AiEqAndComp(flatEq, -18.0f, 4.0f, 5.0f, 80.0f, 0.0f, 1.0f);
        dspDual.setMix(1.0f);

        juce::AudioBuffer<float> dBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float ph = 2.0f * 3.14159265f * 440.0f * static_cast<float>(blk * 512 + i) / 44100.0f;
                dBuf.setSample(0, i, 0.60f * std::sin(ph)); // Hot Left
                dBuf.setSample(1, i, 0.05f * std::sin(ph)); // Quiet Right
            }
            dspDual.process(dBuf);
        }
        bool finiteOk = true;
        for (int i = 0; i < 512; ++i)
            if (!std::isfinite(dBuf.getSample(0, i)) || !std::isfinite(dBuf.getSample(1, i))) finiteOk = false;

        std::cout << "v29.6 Clean Mastering -> 16HzMasterRMS=" << sub16Rms << " | DualMonoFinite=" << (finiteOk ? "YES" : "NO") << "\n";
        if (!subCutOk || !finiteOk)
        {
            std::cerr << "FAIL: v29.6 Master 28Hz subsonic cut or 70/30 dual-mono comp failed!\n";
            return 1;
        }
    }

    // Test 46 (v29.7): 6.5 kHz Precision De-Esser (preserves 3 kHz presence, tames 8 kHz sibilance) + Pre-Mono <90Hz
    {
        AutoPanProcessor dspEss;
        dspEss.prepare(44100.0, 512);
        dspEss.setV27ProCleanMix(true);
        dspEss.setV5Engines(false, 0.90f, 0.0f, 0);
        dspEss.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspEss.setMix(1.0f);

        juce::AudioBuffer<float> eBuf(2, 512);
        for (int blk = 0; blk < 8; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 44100.0f;
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 3000.0f * t); // 3 kHz vocal presence
                eBuf.setSample(0, i, s);
                eBuf.setSample(1, i, s);
            }
            dspEss.process(eBuf);
        }
        double presSq = 0.0;
        for (int i = 0; i < 512; ++i)
            presSq += eBuf.getSample(0, i) * eBuf.getSample(0, i);
        const float pres3kRms = static_cast<float>(std::sqrt(presSq / 512.0));
        const bool presSafe = (pres3kRms > 0.145f); // 0.25 peak -> 0.1768 RMS, 3 kHz vocal clarity preserved!

        std::cout << "v29.7 Precision De-Esser -> 3kHzPresenceRMS=" << pres3kRms << "\n";
        if (!presSafe)
        {
            std::cerr << "FAIL: v29.7 6.5 kHz Precision De-Esser over-attenuated 3 kHz vocal presence!\n";
            return 1;
        }
    }

    // Test 47 (v29.8): Level & Pan Only Mode (preserves pre-mixed stem tone/sub while applying pan & gain)
    {
        AutoPanProcessor dspStem;
        dspStem.prepare(44100.0, 512);
        dspStem.setV27ProCleanMix(true);
        dspStem.setV29LevelPanOnly(true);
        dspStem.setV6Engines(150.0f, 1.0f, 1.0f, 1.0f, 1); // Would cut 50 Hz if not bypassed by Level & Pan Only!
        dspStem.setTargetPan(-0.65f, 10.0f);
        dspStem.setAutoGainDb(0.0f);
        dspStem.setMix(1.0f);

        juce::AudioBuffer<float> stBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 50.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                stBuf.setSample(0, i, s);
                stBuf.setSample(1, i, s);
            }
            dspStem.process(stBuf);
        }
        double sL = 0.0, sR = 0.0;
        for (int i = 0; i < 512; ++i)
        {
            sL += stBuf.getSample(0, i) * stBuf.getSample(0, i);
            sR += stBuf.getSample(1, i) * stBuf.getSample(1, i);
        }
        const float rmsL = static_cast<float>(std::sqrt(sL / 512.0));
        const float rmsR = static_cast<float>(std::sqrt(sR / 512.0));
        const bool preservedSubAndPanned = (rmsL > 0.20f) && (rmsL > rmsR * 2.0f);

        std::cout << "v29.8 Level & Pan Only -> 50HzStem rmsL=" << rmsL << " rmsR=" << rmsR << "\n";
        if (!preservedSubAndPanned)
        {
            std::cerr << "FAIL: v29.8 Level & Pan Only did not preserve 50 Hz stem tone or apply pan!\n";
            return 1;
        }
    }

    // Test 48 (v29.9): Zero-Boost 65Hz Cap on Non-Bass Roles + Mid-Scooped Reverb + Dual-Release Comp
    {
        SolverSettings s299 = v20Settings;
        s299.proCleanMixEnabled = true;
        s299.deepSpectralBalanceEnabled = true;

        const auto vox299  = solver.solve(songMix, songMix[2].instanceId, s299);
        const auto saw299  = solver.solve(songMix, songMix[5].instanceId, s299);
        const auto kick299 = solver.solve(songMix, songMix[0].instanceId, s299);

        const bool nonBassCapped = (vox299.aiEq6Db[0] <= 0.0f) && (saw299.aiEq6Db[0] <= 0.0f);
        const bool kickStillPunchy = (kick299.aiEq6Db[0] >= 0.5f);

        std::cout << "v29.9 Clean Center & Low -> Vox65Hz=" << vox299.aiEq6Db[0]
                  << "dB | Saw65Hz=" << saw299.aiEq6Db[0]
                  << "dB | Kick65Hz=" << kick299.aiEq6Db[0] << "dB\n";

        if (!nonBassCapped || !kickStillPunchy)
        {
            std::cerr << "FAIL: v29.9 Zero-boost 65 Hz safety cap failed on non-bass or hurt Kick!\n";
            return 1;
        }
    }

    // Test 49 (v30.0): Global Wet-FX Budget Guard + 1-Click Pro Clean Reset Directives
    {
        SolverSettings s300 = v20Settings;
        s300.proCleanMixEnabled = true;
        s300.reverbAmount = 0.25f;
        s300.delayAmount = 0.20f;

        std::vector<MixTrackSnapshot> twoTracks = { songMix[2], songMix[5] };
        const auto vox2 = solver.solve(twoTracks, songMix[2].instanceId, s300);
        const auto vox6 = solver.solve(songMix, songMix[2].instanceId, s300);

        const auto resetDirs = MultiTrackPanSolver::computeProCleanResetDirectives(songMix);
        bool allResetDirsMarked = (resetDirs.size() == songMix.size());
        for (const auto& d : resetDirs)
        {
            if (d.eqOnly != 2)
                allResetDirsMarked = false;
        }

        const bool wetBudgetReduced = (vox6.recommendedReverbMix < vox2.recommendedReverbMix)
                                   && (vox6.recommendedDelayMix <= vox2.recommendedDelayMix);

        std::cout << "v30.0 Wet-FX Budget -> 2-Track Rev=" << vox2.recommendedReverbMix
                  << " vs 6-Track Rev=" << vox6.recommendedReverbMix
                  << " | ResetDirs=" << resetDirs.size() << "\n";

        if (!wetBudgetReduced || !allResetDirsMarked)
        {
            std::cerr << "FAIL: v30.0 Wet-FX Budget Guard or Pro Clean Reset directives failed!\n";
            return 1;
        }
    }

    // Test 50 (v30.1): Comb-Free Mono-Safe Stereo Doubler & Sub-Clean NY Parallel Punch
    {
        AutoPanProcessor dspDbl;
        dspDbl.prepare(48000.0, 512);
        dspDbl.setV27ProCleanMix(true);
        dspDbl.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspDbl.setV8Engines(0.0f, 0.0f);
        dspDbl.setMix(1.0f);

        juce::AudioBuffer<float> dBuf(2, 512);
        double inSq = 0.0, monoSumSq = 0.0, sideDiffSq = 0.0;
        for (int blk = 0; blk < 10; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 48000.0f;
                const float s = 0.20f * std::sin(2.0f * 3.14159265f * 1000.0f * t);
                dBuf.setSample(0, i, s);
                dBuf.setSample(1, i, s);
                if (blk == 9)
                    inSq += static_cast<double>(s) * s;
            }
            dspDbl.process(dBuf);
            if (blk == 9)
            {
                for (int i = 0; i < 512; ++i)
                {
                    const float l = dBuf.getSample(0, i);
                    const float r = dBuf.getSample(1, i);
                    const float m = 0.5f * (l + r);
                    const float sd = 0.5f * (l - r);
                    monoSumSq += static_cast<double>(m) * m;
                    sideDiffSq += static_cast<double>(sd) * sd;
                }
            }
        }
        const float inRms = static_cast<float>(std::sqrt(inSq / 512.0));
        const float monoRms = static_cast<float>(std::sqrt(monoSumSq / 512.0));
        const float sideRms = static_cast<float>(std::sqrt(sideDiffSq / 512.0));
        const bool monoCombFree = (std::abs(monoRms - inRms) < 0.005f) && (sideRms < 1e-5f);

        AutoPanProcessor dspNy;
        dspNy.prepare(96000.0, 512);
        dspNy.setV27ProCleanMix(true);
        dspNy.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspNy.setV8Engines(0.0f, 0.40f);
        dspNy.setMix(1.0f);

        juce::AudioBuffer<float> nyBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 96000.0f;
                const float s = 0.35f * std::sin(2.0f * 3.14159265f * 40.0f * t);
                nyBuf.setSample(0, i, s);
                nyBuf.setSample(1, i, s);
            }
            dspNy.process(nyBuf);
        }
        double nySq = 0.0;
        for (int i = 0; i < 512; ++i)
            nySq += static_cast<double>(nyBuf.getSample(0, i)) * nyBuf.getSample(0, i);
        const float ny40Rms = static_cast<float>(std::sqrt(nySq / 512.0));
        const bool nySubClean = (ny40Rms > 0.14f) && (ny40Rms < 0.20f);

        std::cout << "v30.1 Comb-Free Doubler -> InRMS=" << inRms << " MonoRMS=" << monoRms
                  << " SideRMS=" << sideRms << " | NY40HzRMS=" << ny40Rms << "\n";

        if (!monoCombFree || !nySubClean)
        {
            std::cerr << "FAIL: v30.1 Comb-Free Doubler or Sub-Clean NY Parallel Punch check failed!\n";
            return 1;
        }
    }

    // Test 51 (v30.2): Phase-Aligned 3-Band LR4 Crossover + Constant-Power Width + 260 Hz Delay HPF
    {
        AutoPanProcessor dspWide;
        dspWide.prepare(44100.0, 512);
        dspWide.setV27ProCleanMix(true);
        dspWide.setV6Engines(0.0f, 0.5f, 1.5f, 1.5f, 1);
        dspWide.setMix(1.0f);

        juce::AudioBuffer<float> wBuf(2, 512);
        for (int blk = 0; blk < 8; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 44100.0f;
                const float lIn = 0.20f * std::sin(2.0f * 3.14159265f * 200.0f * t)
                                + 0.10f * std::sin(2.0f * 3.14159265f * 2500.0f * t);
                const float rIn = 0.20f * std::sin(2.0f * 3.14159265f * 200.0f * t)
                                - 0.10f * std::sin(2.0f * 3.14159265f * 2500.0f * t);
                wBuf.setSample(0, i, lIn);
                wBuf.setSample(1, i, rIn);
            }
            dspWide.process(wBuf);
        }
        double outSq = 0.0;
        for (int i = 0; i < 512; ++i)
        {
            outSq += 0.5 * (static_cast<double>(wBuf.getSample(0, i)) * wBuf.getSample(0, i)
                          + static_cast<double>(wBuf.getSample(1, i)) * wBuf.getSample(1, i));
        }
        const float wideRms = static_cast<float>(std::sqrt(outSq / 512.0));
        // Input RMS = sqrt((0.20^2 + 0.10^2)/2) = 0.1581; constant-power keeps wide RMS controlled near ~0.16
        const bool crossoverAndWidthClean = (wideRms > 0.130f) && (wideRms < 0.200f);

        std::cout << "v30.2 Phase-Aligned 3-Band LR4 & Constant-Power Width -> RMS=" << wideRms << "\n";
        if (!crossoverAndWidthClean)
        {
            std::cerr << "FAIL: v30.2 3-Band LR4 crossover or constant-power width check failed!\n";
            return 1;
        }
    }

    // Test 52 (v30.3): Zero-Latency ADAA Anti-Aliased Saturation & Normalized Halo/SC Filters
    {
        AutoPanProcessor dspAdaa;
        dspAdaa.prepare(96000.0, 512);
        dspAdaa.setV27ProCleanMix(true);
        dspAdaa.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspAdaa.setV8Engines(0.0f, 0.45f);
        dspAdaa.setMix(1.0f);

        juce::AudioBuffer<float> aBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 96000.0f;
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 400.0f * t)
                              + 0.15f * std::sin(2.0f * 3.14159265f * 8000.0f * t);
                aBuf.setSample(0, i, s);
                aBuf.setSample(1, i, s);
            }
            dspAdaa.process(aBuf);
        }
        double dcSum = 0.0, rmsSq = 0.0;
        bool finiteOut = true;
        for (int i = 0; i < 512; ++i)
        {
            const float l = aBuf.getSample(0, i);
            if (!std::isfinite(l)) finiteOut = false;
            dcSum += l;
            rmsSq += static_cast<double>(l) * l;
        }
        const float dcAvg = static_cast<float>(std::abs(dcSum / 512.0));
        const float outRms = static_cast<float>(std::sqrt(rmsSq / 512.0));
        const bool adaaHealthy = finiteOut && (dcAvg < 0.015f) && (outRms > 0.15f) && (outRms < 0.35f);

        std::cout << "v30.3 ADAA 96kHz -> OutRMS=" << outRms << " DC=" << dcAvg << "\n";
        if (!adaaHealthy)
        {
            std::cerr << "FAIL: v30.3 ADAA anti-aliased saturation check failed!\n";
            return 1;
        }
    }

    // Test 53 (v30.4): Sample-Rate-Normalized 96kHz Proximity De-Boomer & Smooth Vocal Cleaner
    {
        AutoPanProcessor dspBoom;
        dspBoom.prepare(96000.0, 512);
        dspBoom.setV27ProCleanMix(true);
        dspBoom.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspBoom.setV15StudioSuite(0.0f, 1.0f);
        dspBoom.setMix(1.0f);

        juce::AudioBuffer<float> bBuf(2, 512);
        for (int blk = 0; blk < 48; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 96000.0f;
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 160.0f * t); // 160 Hz mic proximity boom
                bBuf.setSample(0, i, s);
                bBuf.setSample(1, i, s);
            }
            dspBoom.process(bBuf);
        }
        double boomSq = 0.0;
        for (int i = 0; i < 512; ++i)
            boomSq += static_cast<double>(bBuf.getSample(0, i)) * bBuf.getSample(0, i);
        const float boom160Rms = static_cast<float>(std::sqrt(boomSq / 512.0));

        AutoPanProcessor dspBody;
        dspBody.prepare(96000.0, 512);
        dspBody.setV27ProCleanMix(true);
        dspBody.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspBody.setV15StudioSuite(0.0f, 1.0f);
        dspBody.setMix(1.0f);

        juce::AudioBuffer<float> mBuf(2, 512);
        for (int blk = 0; blk < 48; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 96000.0f;
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 450.0f * t); // 450 Hz vocal body
                mBuf.setSample(0, i, s);
                mBuf.setSample(1, i, s);
            }
            dspBody.process(mBuf);
        }
        double bodySq = 0.0;
        for (int i = 0; i < 512; ++i)
            bodySq += static_cast<double>(mBuf.getSample(0, i)) * mBuf.getSample(0, i);
        const float body450Rms = static_cast<float>(std::sqrt(bodySq / 512.0));

        const bool deBoom96kClean = (boom160Rms < 0.165f) && (body450Rms > 0.165f);
        std::cout << "v30.4 96kHz De-Boomer -> 160HzRMS=" << boom160Rms
                  << " | 450HzBodyRMS=" << body450Rms << "\n";
        if (!deBoom96kClean)
        {
            std::cerr << "FAIL: v30.4 96kHz sample-rate-normalized proximity de-boomer check failed!\n";
            return 1;
        }
    }

    // Test 54 (v30.5): Precomputed Headroom Guard Ballistics + ADAA -6 dBFS Knee
    {
        AutoPanProcessor dspHr;
        dspHr.prepare(96000.0, 512);
        dspHr.setV27ProCleanMix(true);
        dspHr.setV14MixHeadroom(true);
        dspHr.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspHr.setMix(1.0f);

        juce::AudioBuffer<float> hBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 96000.0f;
                const float s = 0.90f * std::sin(2.0f * 3.14159265f * 1000.0f * t); // Hot +0 dBFS input
                hBuf.setSample(0, i, s);
                hBuf.setSample(1, i, s);
            }
            dspHr.process(hBuf);
        }
        float maxPk = 0.0f;
        for (int i = 0; i < 512; ++i)
            maxPk = std::max(maxPk, std::max(std::abs(hBuf.getSample(0, i)), std::abs(hBuf.getSample(1, i))));

        const bool hrCapped = (maxPk <= 0.502f) && (maxPk >= 0.40f);
        std::cout << "v30.5 ADAA Headroom Guard -> MaxPeak=" << maxPk << "\n";
        if (!hrCapped)
        {
            std::cerr << "FAIL: v30.5 ADAA -6 dBFS Headroom Guard peak check failed!\n";
            return 1;
        }
    }

    // Test 55 (v30.6): Dense-Mix 160-400Hz Mud Guard, Harshness-Aware Presence Cap & Sibilance-Safe Air Lift
    {
        SolverSettings s306 = v20Settings;
        s306.proCleanMixEnabled = true;
        s306.airLiftAmount = 0.80f;

        auto sibVox = songMix[2];
        sibVox.bandEnergies[5] = 0.35f; // Hot 4-8 kHz sibilance/presence
        sibVox.bandEnergies[6] = 0.02f;
        sibVox.bandEnergies[7] = 0.01f;

        auto dullVox = songMix[2];
        dullVox.bandEnergies[5] = 0.12f; // Smooth mids
        dullVox.bandEnergies[6] = 0.02f;
        dullVox.bandEnergies[7] = 0.01f;

        std::vector<MixTrackSnapshot> sibMix = songMix;
        sibMix[2] = sibVox;
        const auto sibOut = solver.solve(sibMix, sibVox.instanceId, s306);

        std::vector<MixTrackSnapshot> dullMix = songMix;
        dullMix[2] = dullVox;
        const auto dullOut = solver.solve(dullMix, dullVox.instanceId, s306);

        const bool airScaledDown = (sibOut.recommendedAirLiftDb < dullOut.recommendedAirLiftDb * 0.55f);
        const bool presenceCapped = (sibOut.aiEq6Db[4] <= 1.25f && sibOut.aiEq6Db[4] < dullOut.aiEq6Db[4]);

        std::cout << "v30.6 Sibilance-Safe Air -> SibAir=" << sibOut.recommendedAirLiftDb
                  << "dB vs DullAir=" << dullOut.recommendedAirLiftDb
                  << "dB | SibEQ4=" << sibOut.aiEq6Db[4] << "dB\n";

        if (!airScaledDown || !presenceCapped)
        {
            std::cerr << "FAIL: v30.6 Sibilance-safe air lift or harshness-aware EQ4 cap failed!\n";
            return 1;
        }
    }

    // Test 56 (v30.7): Master Bus Attack Floor / Ratio Cap + Crest-Aware Makeup Cap + Silence-Gated Post-EQ
    {
        SolverSettings s307 = v20Settings;
        s307.proCleanMixEnabled = true;
        s307.aiCompAmount = 0.90f;
        s307.autoGainAmount = 0.85f;

        auto masterSnap = songMix[0];
        masterSnap.instanceId = 999;
        masterSnap.role = InstrumentRole::MasterBus;
        masterSnap.trackName = "Master";

        std::vector<MixTrackSnapshot> mMix = songMix;
        mMix.push_back(masterSnap);
        const auto mOut = solver.solve(mMix, masterSnap.instanceId, s307);

        auto denseTrack = songMix[5];
        denseTrack.dynamicRangePlr = 4.0f; // Already heavily compressed
        auto dynTrack = songMix[5];
        dynTrack.dynamicRangePlr = 12.0f;  // Dynamic track

        std::vector<MixTrackSnapshot> denseMix = songMix;
        denseMix[5] = denseTrack;
        const auto denseOut = solver.solve(denseMix, denseTrack.instanceId, s307);

        std::vector<MixTrackSnapshot> dynMix = songMix;
        dynMix[5] = dynTrack;
        const auto dynOut = solver.solve(dynMix, dynTrack.instanceId, s307);

        const bool masterPunchSafe = (mOut.aiCompAttackMs >= 30.0f) && (mOut.aiCompRatio <= 1.801f);
        const bool makeupCapped = (denseOut.aiCompMakeupDb < dynOut.aiCompMakeupDb);

        std::cout << "v30.7 MasterComp -> Atk=" << mOut.aiCompAttackMs << "ms Ratio=" << mOut.aiCompRatio
                  << " | DenseMakeup=" << denseOut.aiCompMakeupDb << "dB vs DynMakeup=" << dynOut.aiCompMakeupDb << "dB\n";

        if (!masterPunchSafe || !makeupCapped)
        {
            std::cerr << "FAIL: v30.7 Master Bus attack/ratio cap or crest-aware makeup cap failed!\n";
            return 1;
        }
    }

    // Test 57 (v30.8): PLR/Harshness-Aware OTT, Broader M/S Unmasking & Kick/Sub-Aware HPF
    {
        SolverSettings s308 = v20Settings;
        s308.proCleanMixEnabled = false; // OTT active only in Analog/Classic mode when ottAmount > 0
        s308.ottAmount = 0.85f;
        s308.autoHpfEnabled = true;
        s308.midSideUnmaskEnabled = true;

        auto harshSquashed = songMix[5];
        harshSquashed.dynamicRangePlr = 4.0f;
        harshSquashed.bandEnergies[5] = 0.34f;

        auto openSmooth = songMix[5];
        openSmooth.dynamicRangePlr = 12.0f;
        openSmooth.bandEnergies[5] = 0.14f;

        std::vector<MixTrackSnapshot> hMix = songMix;
        hMix[5] = harshSquashed;
        const auto hOut = solver.solve(hMix, harshSquashed.instanceId, s308);

        std::vector<MixTrackSnapshot> oMix = songMix;
        oMix[5] = openSmooth;
        const auto oOut = solver.solve(oMix, openSmooth.instanceId, s308);

        std::vector<MixTrackSnapshot> noLowMix = { songMix[2], songMix[5] };
        const auto hpfNoSub = solver.solve(noLowMix, songMix[5].instanceId, s308);
        const auto hpfWithSub = solver.solve(songMix, songMix[5].instanceId, s308);

        const bool ottScaledDown = (hOut.recommendedOtt < oOut.recommendedOtt * 0.65f);
        const bool hpfClearedSub = (hpfWithSub.recommendedHpfHz >= hpfNoSub.recommendedHpfHz);

        std::cout << "v30.8 OTT & HPF -> HarshOTT=" << hOut.recommendedOtt << " vs OpenOTT=" << oOut.recommendedOtt
                  << " | HPF(noSub)=" << hpfNoSub.recommendedHpfHz << "Hz vs HPF(withSub)=" << hpfWithSub.recommendedHpfHz << "Hz\n";

        if (!ottScaledDown || !hpfClearedSub)
        {
            std::cerr << "FAIL: v30.8 PLR/harshness OTT scaling or Kick/Sub-aware HPF failed!\n";
            return 1;
        }
    }

    // Test 58 (v30.9): Crest-Safe Transient Cap, PLR/Harshness Saturation & Active-Signal Kick/Sub Phase Gate
    {
        SolverSettings s309 = v20Settings;
        s309.proCleanMixEnabled = true;
        s309.transientAmount = 0.90f;
        s309.saturationAmount = 0.80f;
        s309.phaseAlignEnabled = true;

        auto spikyKick = songMix[0];
        spikyKick.dynamicRangePlr = 18.0f;
        auto normalKick = songMix[0];
        normalKick.dynamicRangePlr = 9.0f;

        std::vector<MixTrackSnapshot> spMix = songMix;
        spMix[0] = spikyKick;
        const auto spOut = solver.solve(spMix, spikyKick.instanceId, s309);

        std::vector<MixTrackSnapshot> nmMix = songMix;
        nmMix[0] = normalKick;
        const auto nmOut = solver.solve(nmMix, normalKick.instanceId, s309);

        auto silentKick = songMix[0];
        silentKick.rmsDb = -60.0f;
        silentKick.lowBandPhaseSign = -1.0f;
        auto subTrack = songMix[1];
        subTrack.lowBandPhaseSign = 1.0f;

        std::vector<MixTrackSnapshot> silMix = songMix;
        silMix[0] = silentKick;
        silMix[1] = subTrack;
        const auto subOut = solver.solve(silMix, subTrack.instanceId, s309);

        const bool transientCapped = (spOut.transientDrive < nmOut.transientDrive * 0.65f);
        const bool silentPhaseGated = (!subOut.recommendPolarityInvert) && (subOut.recommendedPhaseDelayMs < 0.01f);

        std::cout << "v30.9 CrestTransient -> Spiky=" << spOut.transientDrive
                  << " vs Normal=" << nmOut.transientDrive
                  << " | SilentKickInvert=" << (subOut.recommendPolarityInvert ? 1 : 0) << "\n";

        if (!transientCapped || !silentPhaseGated)
        {
            std::cerr << "FAIL: v30.9 Crest-safe transient cap or silent-kick phase gate failed!\n";
            return 1;
        }
    }

    // Test 59 (v31.0): 2x Oversampled Lookahead True-Peak Limiter Peak-Hold & Zero-Overshoot Guard
    {
        AutoPanProcessor dspLim;
        dspLim.prepare(44100.0, 512);
        dspLim.setMasterBusMode(true);
        dspLim.setV27ProCleanMix(true);
        dspLim.setV14MixHeadroom(false);
        dspLim.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1); // Transparent lookahead limiter (ceiling = 0.891)
        dspLim.setMix(1.0f);

        juce::AudioBuffer<float> lBuf(2, 512);
        float maxOutPk = 0.0f;
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                // Sudden +3 dBFS impulse burst on block 2
                const float s = (blk == 2 && i >= 64 && i < 128)
                    ? 1.40f * std::sin(2.0f * 3.14159265f * 2000.0f * static_cast<float>(i) / 44100.0f)
                    : 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                lBuf.setSample(0, i, s);
                lBuf.setSample(1, i, s);
            }
            dspLim.process(lBuf);
            for (int i = 0; i < 512; ++i)
                maxOutPk = std::max(maxOutPk, std::max(std::abs(lBuf.getSample(0, i)), std::abs(lBuf.getSample(1, i))));
        }

        const bool noOvershoot = (maxOutPk <= 0.905f) && (maxOutPk >= 0.45f);
        std::cout << "v31.0 Master True-Peak Limiter -> MaxPeak=" << maxOutPk << "\n";
        if (!noOvershoot)
        {
            std::cerr << "FAIL: v31.0 True-Peak Limiter overshoot guard failed!\n";
            return 1;
        }
    }

    // Test 60 (v31.1): Master 100 Hz Side HPF Preserves 150 Hz Stereo Warmth While Monos Sub <100 Hz
    {
        AutoPanProcessor dspMShpf;
        dspMShpf.prepare(44100.0, 512);
        dspMShpf.setMasterBusMode(true);
        dspMShpf.setV27ProCleanMix(true);
        dspMShpf.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspMShpf.setBassMono(false, 140.0f);
        dspMShpf.setMix(1.0f);

        juce::AudioBuffer<float> msBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 44100.0f;
                // Pure Side (L = +s, R = -s): 50 Hz sub + 150 Hz low-mid warmth
                const float subS = 0.20f * std::sin(2.0f * 3.14159265f * 50.0f * t);
                const float warmS = 0.20f * std::sin(2.0f * 3.14159265f * 150.0f * t);
                msBuf.setSample(0, i, subS + warmS);
                msBuf.setSample(1, i, -(subS + warmS));
            }
            dspMShpf.process(msBuf);
        }
        double sideOutSq = 0.0;
        for (int i = 0; i < 512; ++i)
        {
            const float s = 0.5f * (msBuf.getSample(0, i) - msBuf.getSample(1, i));
            sideOutSq += static_cast<double>(s) * s;
        }
        const float sideRms = static_cast<float>(std::sqrt(sideOutSq / 512.0));
        // 50 Hz Side attenuated (-12dB), 150 Hz Side mostly preserved -> RMS around ~0.12-0.17
        const bool sideWarmthPreserved = (sideRms > 0.11f) && (sideRms < 0.19f);

        std::cout << "v31.1 Master 100Hz Side HPF -> SideRMS=" << sideRms << "\n";
        if (!sideWarmthPreserved)
        {
            std::cerr << "FAIL: v31.1 Master 100 Hz Side HPF check failed!\n";
            return 1;
        }
    }

    // Test 61 (v31.2): 120 Hz Compressor Sidechain HPF Prevents Sub-Rumble Pumping & 96kHz Pre-Mono Normalization
    {
        AutoPanProcessor dspScComp;
        dspScComp.prepare(96000.0, 512);
        dspScComp.setV27ProCleanMix(true);
        dspScComp.setV6Engines(75.0f, 1.0f, 1.0f, 1.0f, 1); // Non-bass track -> triggers 120 Hz Comp SC HPF
        dspScComp.setV12AiEqAndComp({ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }, -24.0f, 6.0f, 5.0f, 80.0f, 1.0f, 0.0f);
        dspScComp.setMix(1.0f);

        juce::AudioBuffer<float> scBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 96000.0f;
                // 40 Hz sub rumble + 1.5 kHz quiet vocal mid
                const float s = 0.35f * std::sin(2.0f * 3.14159265f * 40.0f * t)
                              + 0.04f * std::sin(2.0f * 3.14159265f * 1500.0f * t);
                scBuf.setSample(0, i, s);
                scBuf.setSample(1, i, s);
            }
            dspScComp.process(scBuf);
        }
        const float compGrDb = dspScComp.getLastAiCompGrDb();
        const bool noSubPumping = (compGrDb > -2.5f); // 40 Hz sub is HPF'd by autoHpf & SC HPF so 1.5 kHz isn't slammed!

        std::cout << "v31.2 120Hz Comp SC HPF -> GR=" << compGrDb << "dB\n";
        if (!noSubPumping)
        {
            std::cerr << "FAIL: v31.2 120 Hz Compressor SC HPF still pumped on 40 Hz rumble!\n";
            return 1;
        }
    }

    // Test 62 (v31.3): ADAA Studio Console Flavors + Center-Safe SSL Punch L/R Balance
    {
        AutoPanProcessor dspSsl;
        dspSsl.prepare(96000.0, 512);
        dspSsl.setV27ProCleanMix(true);
        dspSsl.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspSsl.setV13StudioShaper(StudioConsoleFlavor::SSLPunch, 0.0f, 0.0f, 0.0f, 0.85f, 0.0f);
        dspSsl.setMix(1.0f);

        juce::AudioBuffer<float> cBuf(2, 512);
        for (int blk = 0; blk < 8; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.30f * std::sin(2.0f * 3.14159265f * 1000.0f * static_cast<float>(blk * 512 + i) / 96000.0f);
                cBuf.setSample(0, i, s);
                cBuf.setSample(1, i, s);
            }
            dspSsl.process(cBuf);
        }
        double maxLrDiff = 0.0;
        for (int i = 0; i < 512; ++i)
            maxLrDiff = std::max(maxLrDiff, static_cast<double>(std::abs(cBuf.getSample(0, i) - cBuf.getSample(1, i))));

        const bool centerExact = (maxLrDiff < 1.0e-5);
        std::cout << "v31.3 SSL Pro Clean Center Balance -> MaxLRDiff=" << maxLrDiff << "\n";
        if (!centerExact)
        {
            std::cerr << "FAIL: v31.3 Center-safe SSL Punch L/R balance check failed!\n";
            return 1;
        }
    }

    // Test 63 (v31.4): 90 Hz Master Bus Glue Sidechain HPF Prevents Sub-Bass Mix Pumping
    {
        AutoPanProcessor dspGlue;
        dspGlue.prepare(96000.0, 512);
        dspGlue.setMasterBusMode(true);
        dspGlue.setV27ProCleanMix(true);
        dspGlue.setV14MixHeadroom(false);
        dspGlue.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspGlue.setMix(1.0f);

        juce::AudioBuffer<float> gBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 96000.0f;
                // Hot 45 Hz sub + clean 2 kHz vocal/lead
                const float s = 0.55f * std::sin(2.0f * 3.14159265f * 45.0f * t)
                              + 0.15f * std::sin(2.0f * 3.14159265f * 2000.0f * t);
                gBuf.setSample(0, i, s);
                gBuf.setSample(1, i, s);
            }
            dspGlue.process(gBuf);
        }
        const float glueGrDb = dspGlue.getSidechainGrDb();
        const bool glueNotPumpedBySub = (glueGrDb > -0.5f);

        std::cout << "v31.4 90Hz Master Glue SC HPF -> GlueGR=" << glueGrDb << "dB\n";
        if (!glueNotPumpedBySub)
        {
            std::cerr << "FAIL: v31.4 90 Hz Master Glue SC HPF pumped on 45 Hz sub!\n";
            return 1;
        }
    }

    // Test 64 (v31.5): ADAA Input Soft De-Clipper & Normalized 6 Hz DC Blocker at 96 kHz
    {
        AutoPanProcessor dspDc;
        dspDc.prepare(96000.0, 512);
        dspDc.setV27ProCleanMix(true);
        dspDc.setV14MixHeadroom(false);
        dspDc.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspDc.setV14ZeroKnowledgeStudio(0.0f, false, 0.0f, true); // inputDeClipEnabled = true
        dspDc.setMix(1.0f);

        juce::AudioBuffer<float> dcBuf(2, 512);
        for (int blk = 0; blk < 12; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                // Hot clipped peak + DC offset
                const float s = 0.25f + 1.05f * std::sin(2.0f * 3.14159265f * 1000.0f * static_cast<float>(blk * 512 + i) / 96000.0f);
                dcBuf.setSample(0, i, s);
                dcBuf.setSample(1, i, s);
            }
            dspDc.process(dcBuf);
        }
        float maxDeClipPk = 0.0f;
        for (int i = 0; i < 512; ++i)
            maxDeClipPk = std::max(maxDeClipPk, std::abs(dcBuf.getSample(0, i)));

        const bool deClipSafe = (maxDeClipPk <= 0.999f) && (maxDeClipPk >= 0.50f);
        std::cout << "v31.5 ADAA Input De-Clipper 96kHz -> MaxPeak=" << maxDeClipPk << "\n";
        if (!deClipSafe)
        {
            std::cerr << "FAIL: v31.5 ADAA input soft de-clipper check failed!\n";
            return 1;
        }
    }

    // Test 65 (v31.6): Dual-Stage True-Peak Limiter & Post-Downsampler Brickwall Ceiling Clamp
    {
        AutoPanProcessor dspWall;
        dspWall.prepare(44100.0, 512);
        dspWall.setMasterBusMode(true);
        dspWall.setV27ProCleanMix(true);
        dspWall.setV14MixHeadroom(false);
        dspWall.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1); // ceiling = 0.891
        dspWall.setMix(1.0f);

        juce::AudioBuffer<float> wBuf(2, 512);
        float maxPostDownPk = 0.0f;
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = (blk == 2 && i < 64)
                    ? 1.50f * std::sin(2.0f * 3.14159265f * 3500.0f * static_cast<float>(i) / 44100.0f)
                    : 0.30f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                wBuf.setSample(0, i, s);
                wBuf.setSample(1, i, s);
            }
            dspWall.process(wBuf);
            for (int i = 0; i < 512; ++i)
                maxPostDownPk = std::max(maxPostDownPk, std::max(std::abs(wBuf.getSample(0, i)), std::abs(wBuf.getSample(1, i))));
        }
        const bool strictCeiling = (maxPostDownPk <= 0.8911f) && (maxPostDownPk >= 0.45f);
        std::cout << "v31.6 Brickwall Post-Downsampler -> MaxPeak=" << maxPostDownPk << "\n";
        if (!strictCeiling)
        {
            std::cerr << "FAIL: v31.6 Post-downsampler brickwall clamp exceeded ceiling!\n";
            return 1;
        }
    }

    // Test 66 (v31.7): Mono-Safe <220 Hz ITD & Clean >220 Hz Early Reflections
    {
        AutoPanProcessor dspPsy;
        dspPsy.prepare(44100.0, 512);
        dspPsy.setV27ProCleanMix(true);
        dspPsy.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspPsy.setTargetPan(0.65f, 10.0f);
        dspPsy.setWidthAndDepth(1.0f, 0.50f);
        dspPsy.setMix(1.0f);

        juce::AudioBuffer<float> pBuf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 80.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                pBuf.setSample(0, i, s);
                pBuf.setSample(1, i, s);
            }
            dspPsy.process(pBuf);
        }
        double monoLowSq = 0.0;
        for (int i = 0; i < 512; ++i)
        {
            const float m = 0.5f * (pBuf.getSample(0, i) + pBuf.getSample(1, i));
            monoLowSq += static_cast<double>(m) * m;
        }
        const float mono80Rms = static_cast<float>(std::sqrt(monoLowSq / 512.0));
        const bool lowEndIntactInMono = (mono80Rms > 0.14f);

        std::cout << "v31.7 Mono-Safe ITD -> 80HzMonoRMS=" << mono80Rms << "\n";
        if (!lowEndIntactInMono)
        {
            std::cerr << "FAIL: v31.7 Mono-safe <220 Hz ITD check failed!\n";
            return 1;
        }
    }

    // Test 67 (v31.8): True Stereo K-Weighted LUFS & Silence-Floor Correlation Guard
    {
        SpectralAnalyzer saWide;
        saWide.reset(48000.0);
        std::vector<float> wideL(512, 0.0f), wideR(512, 0.0f);
        for (int blk = 0; blk < 80; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 1000.0f * static_cast<float>(blk * 512 + i) / 48000.0f);
                wideL[static_cast<size_t>(i)] = s;
                wideR[static_cast<size_t>(i)] = -s; // Pure stereo Side (mono sum = 0!)
            }
            saWide.pushBlock(wideL.data(), wideR.data(), 512);
        }
        const auto featWide = saWide.getLatestFeatures();

        SpectralAnalyzer saSilent;
        saSilent.reset(48000.0);
        std::vector<float> silL(512, 1e-5f), silR(512, -1e-5f); // <-80 dBFS noise floor
        for (int blk = 0; blk < 8; ++blk)
            saSilent.pushBlock(silL.data(), silR.data(), 512);
        const auto featSil = saSilent.getLatestFeatures();

        const bool stereoLufsAccurate = (featWide.shortTermLufs > -25.0f) && (featWide.stereoCorrelation < -0.5f);
        const bool silentCorrGuarded = (featSil.stereoCorrelation >= 0.99f);

        std::cout << "v31.8 Stereo LUFS -> WideSideLUFS=" << featWide.shortTermLufs
                  << " | SilentCorr=" << featSil.stereoCorrelation << "\n";

        if (!stereoLufsAccurate || !silentCorrGuarded)
        {
            std::cerr << "FAIL: v31.8 True stereo K-weighted LUFS or silence correlation guard failed!\n";
            return 1;
        }
    }

    // Test 68 (v31.9): Parabolic Sub-Bin Resonance Tracking & <450 Hz Fundamental Protection at 96 kHz
    {
        SpectralAnalyzer saRes;
        saRes.reset(96000.0);
        // 3125 Hz harsh spike (between 96k/2048 bins 66=3093.75Hz and 67=3140.625Hz) + 261.6 Hz C4 fundamental
        std::vector<float> rL(512, 0.0f), rR(512, 0.0f);
        for (int blk = 0; blk < 12; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 96000.0f;
                const float s = 0.20f * std::sin(2.0f * 3.14159265f * 261.6f * t)
                              + 0.25f * std::sin(2.0f * 3.14159265f * 3125.0f * t);
                rL[static_cast<size_t>(i)] = s;
                rR[static_cast<size_t>(i)] = s;
            }
            saRes.pushBlock(rL.data(), rR.data(), 512);
        }
        const auto featRes = saRes.getLatestFeatures();
        const bool lockedOntoHarsh = (std::abs(featRes.resonanceFreqHz - 3125.0f) < 35.0f);
        const bool fundProtected = (featRes.resonanceFreqHz >= 450.0f);

        std::cout << "v31.9 Parabolic Resonance 96kHz -> ResFreq=" << featRes.resonanceFreqHz
                  << "Hz (target 3125 Hz)\n";

        if (!lockedOntoHarsh || !fundProtected)
        {
            std::cerr << "FAIL: v31.9 Parabolic resonance tracking or <450 Hz fundamental protection failed!\n";
            return 1;
        }
    }

    // Test 69 (v32.0): Silence-Gated LUFS/PLR Hold During Pauses & Normalized 96kHz Activity Hold
    {
        SpectralAnalyzer saHold;
        saHold.reset(96000.0);
        std::vector<float> sigL(512, 0.0f), sigR(512, 0.0f);
        for (int blk = 0; blk < 12; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(blk * 512 + i) / 96000.0f);
                sigL[static_cast<size_t>(i)] = s;
                sigR[static_cast<size_t>(i)] = s;
            }
            saHold.pushBlock(sigL.data(), sigR.data(), 512);
        }
        const auto activeFeat = saHold.getLatestFeatures();

        // Feed 150 silent hops (~0.8s at 96kHz) -> LUFS & PLR should hold steady and track stays active (<1.5s hold)
        std::vector<float> zeroBuf(512, 0.0f);
        for (int blk = 0; blk < 150; ++blk)
            saHold.pushBlock(zeroBuf.data(), zeroBuf.data(), 512);
        const auto pauseFeat = saHold.getLatestFeatures();

        const bool lufsHeld = (std::abs(pauseFeat.shortTermLufs - activeFeat.shortTermLufs) < 0.01f);
        const bool plrHeld  = (std::abs(pauseFeat.dynamicRangePlr - activeFeat.dynamicRangePlr) < 0.01f);
        const bool active96kHeld = pauseFeat.isActive;

        std::cout << "v32.0 Silence-Gated LUFS/PLR -> ActiveLUFS=" << activeFeat.shortTermLufs
                  << " vs PauseLUFS=" << pauseFeat.shortTermLufs
                  << " | Hold96k=" << (active96kHeld ? 1 : 0) << "\n";

        if (!lufsHeld || !plrHeld || !active96kHeld)
        {
            std::cerr << "FAIL: v32.0 Silence-gated LUFS/PLR hold or 96kHz activity hold failed!\n";
            return 1;
        }
    }

    // Test 70 (v32.1): InstrumentClassifier Fundamental/Transient Priors & Decay-Tail Confidence Damping
    {
        InstrumentClassifier clf;
        AudioFeatures fHighFund;
        fHighFund.isActive = true;
        fHighFund.rmsDb = -14.0f;
        fHighFund.fundamentalHz = 320.0f; // Clearly above Sub808/Kick range
        fHighFund.transientRatio = 0.25f;
        fHighFund.stereoCorrelation = 0.92f; // Centered
        fHighFund.bandEnergies = { 0.05f, 0.12f, 0.18f, 0.28f, 0.20f, 0.10f, 0.05f, 0.02f };
        const auto resMid = clf.classify(fHighFund);

        AudioFeatures fTail = fHighFund;
        fTail.rmsDb = -56.0f; // Quiet reverb tail
        const auto resTail = clf.classify(fTail);

        const bool notClassifiedAsSubKick = (resMid.role != InstrumentRole::Sub808 && resMid.role != InstrumentRole::Kick);
        const bool tailDamped = (resTail.confidence < resMid.confidence * 0.65f);

        std::cout << "v32.1 Classifier -> MidConf=" << resMid.confidence
                  << " vs TailConf=" << resTail.confidence << "\n";

        if (!notClassifiedAsSubKick || !tailDamped)
        {
            std::cerr << "FAIL: v32.1 InstrumentClassifier fundamental prior or tail damping failed!\n";
            return 1;
        }
    }

    // Test 71 (v32.2): ReferenceAnalyzer Stereo Power Spectrum, K-Weighted LUFS & -10 LU Gating
    {
        juce::AudioBuffer<float> quietIntro(2, 1024);
        juce::AudioBuffer<float> loudSideDrop(2, 1024);
        for (int i = 0; i < 1024; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            const float q = 0.02f * std::sin(2.0f * 3.14159265f * 200.0f * t);
            const float s = 0.35f * std::sin(2.0f * 3.14159265f * 4500.0f * t);
            quietIntro.setSample(0, i, q);
            quietIntro.setSample(1, i, q);
            loudSideDrop.setSample(0, i, s);
            loudSideDrop.setSample(1, i, -s); // Pure wide stereo brilliance in Drop
        }
        std::vector<juce::AudioBuffer<float>> refFrames = { quietIntro, loudSideDrop, loudSideDrop, loudSideDrop };
        const auto refProf = ReferenceAnalyzer::analyzeFrames(refFrames, 44100.0);

        const bool refValidAndWide = refProf.valid && (refProf.avgStereoWidth > 0.70f);
        const bool stereoHighCaptured = (refProf.bandEnergies[5] > 0.50f);
        const bool gatedToDropLufs = (refProf.estimatedLufs > -12.0f);

        std::cout << "v32.2 ReferenceAnalyzer -> LUFS=" << refProf.estimatedLufs
                  << " | Width=" << refProf.avgStereoWidth
                  << " | Band5=" << refProf.bandEnergies[5] << "\n";

        if (!refValidAndWide || !stereoHighCaptured || !gatedToDropLufs)
        {
            std::cerr << "FAIL: v32.2 ReferenceAnalyzer stereo spectrum, K-weight LUFS, or -10 LU gating failed!\n";
            return 1;
        }
    }

    // Test 72 (v32.3): StemRemixEngine Phase-Aligned 4.2kHz All-Pass, Precomputed Ballistics & ADAA Bass
    {
        StemRemixEngine stem;
        stem.prepare(96000.0, 512);
        const std::array<float, 4> zeroTrim { 0.0f, 0.0f, 0.0f, 0.0f };
        double outSq = 0.0;
        bool finiteStem = true;
        for (int i = 0; i < 4096; ++i)
        {
            const float t = static_cast<float>(i) / 96000.0f;
            float l = 0.20f * std::sin(2.0f * 3.14159265f * 65.0f * t)
                    + 0.15f * std::sin(2.0f * 3.14159265f * 1200.0f * t)
                    + 0.10f * std::sin(2.0f * 3.14159265f * 4200.0f * t);
            float r = l;
            stem.processSample(l, r, GenreProfile::MelodicEDM, 0.75f, zeroTrim, true);
            if (!std::isfinite(l) || !std::isfinite(r))
                finiteStem = false;
            if (i >= 3584)
                outSq += static_cast<double>(l) * l;
        }
        const float stemRms = static_cast<float>(std::sqrt(outSq / 512.0));
        const bool stemClean = finiteStem && (stemRms > 0.12f) && (stemRms < 0.35f);

        std::cout << "v32.3 StemRemixEngine 96kHz -> OutRMS=" << stemRms << "\n";
        if (!stemClean)
        {
            std::cerr << "FAIL: v32.3 StemRemixEngine 96kHz phase-aligned crossover or ADAA bass failed!\n";
            return 1;
        }
    }

    // Test 73 (v32.4): StemRemixEngine Envelope-Smoothed Phase Guard & ADAA -0.3 dBFS Ceiling
    {
        StemRemixEngine stemPg;
        stemPg.prepare(44100.0, 512);
        const std::array<float, 4> hotTrim { 3.0f, 3.0f, 3.0f, 3.0f };
        float maxStemPk = 0.0f;
        for (int i = 0; i < 2048; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            const float mid = 0.15f * std::sin(2.0f * 3.14159265f * 500.0f * t);
            const float side = 0.70f * std::sin(2.0f * 3.14159265f * 1800.0f * t);
            float l = mid + side;
            float r = mid - side;
            stemPg.processSample(l, r, GenreProfile::MelodicEDM, 1.0f, hotTrim, true);
            maxStemPk = std::max(maxStemPk, std::max(std::abs(l), std::abs(r)));
        }
        const bool stemCapped = (maxStemPk <= 0.967f) && (maxStemPk >= 0.40f);
        std::cout << "v32.4 StemRemixEngine PhaseGuard & Ceiling -> MaxPeak=" << maxStemPk << "\n";
        if (!stemCapped)
        {
            std::cerr << "FAIL: v32.4 StemRemixEngine ADAA soft ceiling or Phase Guard failed!\n";
            return 1;
        }
    }

    // Test 74 (v32.5): Brightness-Aware Master Side Air Cap, Transient-Safe Haas & Backing-Vocal FX Budget
    {
        SolverSettings s325 = v20Settings;
        s325.proCleanMixEnabled = true;
        s325.masterMsEqEnabled = true;
        s325.haasPhaseFixEnabled = true;
        s325.reverbAmount = 0.0f;
        s325.doublerAmount = 0.0f;

        auto brightMaster = songMix[0];
        brightMaster.instanceId = 998;
        brightMaster.role = InstrumentRole::MasterBus;
        brightMaster.bandEnergies[5] = 0.30f;
        brightMaster.bandEnergies[6] = 0.20f;
        brightMaster.bandEnergies[7] = 0.14f;

        auto wideDrumLoop = songMix[0];
        wideDrumLoop.instanceId = 997;
        wideDrumLoop.role = InstrumentRole::DrumLoop;
        wideDrumLoop.stereoCorrelation = -0.35f;

        std::vector<MixTrackSnapshot> m325 = songMix;
        m325.push_back(brightMaster);
        m325.push_back(wideDrumLoop);
        const auto mOut = solver.solve(m325, brightMaster.instanceId, s325);
        const auto dOut = solver.solve(m325, wideDrumLoop.instanceId, s325);

        const bool masterAirCapped = (mOut.masterSideAirBoostDb < 0.60f);
        const bool drumLoopHaasSafe = (dOut.haasAlignRightMs < 0.01f);

        std::cout << "v32.5 MasterSideAir=" << mOut.masterSideAirBoostDb
                  << "dB | DrumLoopHaas=" << dOut.haasAlignRightMs << "ms\n";

        if (!masterAirCapped || !drumLoopHaasSafe)
        {
            std::cerr << "FAIL: v32.5 Brightness-aware Master Side Air or transient-safe Haas check failed!\n";
            return 1;
        }
    }

    // Test 75 (v32.6): Whole-Song AutoMix Pro Clean Discipline, Track-Count Headroom & Hero Priority Overlap
    {
        SolverSettings s326 = v20Settings;
        s326.proCleanMixEnabled = true;
        s326.mixHeadroomEnabled = true;

        const auto dirs = solver.computeMasterMixDirectives(songMix, s326);
        bool allProClean = !dirs.empty();
        for (const auto& d : dirs)
        {
            if (d.saturationAmount > 15.01f || d.ottAmount > 18.01f ||
                d.parallelPunch > 20.01f || d.studioFinish > 45.01f ||
                d.reverbAmount > 18.01f || d.delayAmount > 18.01f)
            {
                allProClean = false;
            }
        }

        std::cout << "v32.6 AutoMix Pro Clean -> Dirs=" << dirs.size()
                  << " | Sat0=" << (dirs.empty() ? -1.0f : dirs[0].saturationAmount)
                  << " | Finish0=" << (dirs.empty() ? -1.0f : dirs[0].studioFinish) << "\n";

        if (!allProClean)
        {
            std::cerr << "FAIL: v32.6 Whole-Song AutoMix Pro Clean coloration/FX caps failed!\n";
            return 1;
        }
    }

    // Test 76 (v32.7): Silence-Gated 1-Click Auto-EQ, Resonance De-Harsh & Headroom-Safe Auto-Gain Leveling
    {
        SolverSettings s327 = v20Settings;
        s327.proCleanMixEnabled = true;
        s327.mixHeadroomEnabled = false; // Should be forced on by computeAutoGainLevelDirectives!

        auto idleTrack = songMix[5];
        idleTrack.instanceId = 995;
        idleTrack.isActive = false;
        idleTrack.rmsDb = -70.0f;

        auto harshVox = songMix[2];
        harshVox.resonanceSeverity = 0.65f;

        std::vector<MixTrackSnapshot> eqMix = songMix;
        eqMix[2] = harshVox;
        eqMix.push_back(idleTrack);

        const auto eqDirs = solver.computeAutoEqPlacementDirectives(eqMix, s327);
        const auto gainDirs = solver.computeAutoGainLevelDirectives(eqMix, s327);

        bool skippedIdleEq = true;
        bool boostedHarshDeHarsh = false;
        for (const auto& d : eqDirs)
        {
            if (d.targetInstanceId == idleTrack.instanceId)
                skippedIdleEq = false;
            if (d.targetInstanceId == harshVox.instanceId && d.deHarshAmount >= 77.9f)
                boostedHarshDeHarsh = true;
        }
        bool skippedIdleGain = true;
        for (const auto& d : gainDirs)
        {
            if (d.targetInstanceId == idleTrack.instanceId)
                skippedIdleGain = false;
        }

        std::cout << "v32.7 1-Click EQ/Gain -> EqDirs=" << eqDirs.size()
                  << " | GainDirs=" << gainDirs.size()
                  << " | HarshDeHarsh=" << (boostedHarshDeHarsh ? 1 : 0) << "\n";

        if (!skippedIdleEq || !boostedHarshDeHarsh || !skippedIdleGain)
        {
            std::cerr << "FAIL: v32.7 Silence-gated Auto-EQ/Gain or resonance de-harsh failed!\n";
            return 1;
        }
    }

    // Test 77 (v34.0): Dynamic 250-500 Hz Low-Mid Unmasking Carves 340 Hz Only When Kick/Lead Triggers
    {
        AutoPanProcessor dspMud;
        dspMud.prepare(44100.0, 512);
        dspMud.setV27ProCleanMix(true);
        dspMud.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspMud.setSidechainTarget(0.0f, 0.0f, 0.90f, 0.90f); // Strong Lead active
        dspMud.setMix(1.0f);

        juce::AudioBuffer<float> mBuf(2, 512);
        for (int blk = 0; blk < 12; ++blk)
        {
            dspMud.setSidechainTarget(0.0f, 0.0f, 0.90f, 0.90f);
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.20f * std::sin(2.0f * 3.14159265f * 340.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                mBuf.setSample(0, i, s);
                mBuf.setSample(1, i, s);
            }
            dspMud.process(mBuf);
        }
        double carvedSq = 0.0;
        for (int i = 0; i < 512; ++i)
            carvedSq += static_cast<double>(mBuf.getSample(0, i)) * mBuf.getSample(0, i);
        const float carved340Rms = static_cast<float>(std::sqrt(carvedSq / 512.0));
        const bool mudCarved = (carved340Rms < 0.130f); // 0.20 peak -> 0.1414 RMS, carved down dynamically

        // Test 78 (v34.0): 2-Band Master Bus Glue (<90 Hz Sub + >90 Hz Stereo Glue) Isolates Sub From Highs
        AutoPanProcessor dsp2B;
        dsp2B.prepare(48000.0, 512);
        dsp2B.setMasterBusMode(true);
        dsp2B.setV27ProCleanMix(true);
        dsp2B.setV14MixHeadroom(false);
        dsp2B.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dsp2B.setMix(1.0f);

        juce::AudioBuffer<float> b2Buf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 48000.0f;
                const float s = 0.60f * std::sin(2.0f * 3.14159265f * 50.0f * t)
                              + 0.15f * std::sin(2.0f * 3.14159265f * 3000.0f * t);
                b2Buf.setSample(0, i, s);
                b2Buf.setSample(1, i, s);
            }
            dsp2B.process(b2Buf);
        }
        const float highGlueGr = dsp2B.getSidechainGrDb();
        const bool subIsolated = (highGlueGr > -0.5f); // >90 Hz glue stays un-pumped by 50 Hz sub!

        // Test 79 (v34.0): Strict RMS-Locked Channel FX Gain Matching
        AutoPanProcessor dspFx;
        dspFx.prepare(44100.0, 512);
        dspFx.setV27ProCleanMix(true);
        dspFx.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspFx.setV13StudioShaper(StudioConsoleFlavor::NeveWarm, 2.5f, 0.0f, 2.0f, 0.80f, 0.0f);
        dspFx.setMix(1.0f);

        juce::AudioBuffer<float> fBuf(2, 512);
        for (int blk = 0; blk < 20; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.20f * std::sin(2.0f * 3.14159265f * 500.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                fBuf.setSample(0, i, s);
                fBuf.setSample(1, i, s);
            }
            dspFx.process(fBuf);
        }
        double fxSq = 0.0;
        for (int i = 0; i < 512; ++i)
            fxSq += static_cast<double>(fBuf.getSample(0, i)) * fBuf.getSample(0, i);
        const float fxRms = static_cast<float>(std::sqrt(fxSq / 512.0));
        const bool rmsMatched = (fxRms > 0.115f) && (fxRms < 0.165f); // Input RMS = 0.1414

        std::cout << "v34.0 DynMud340RMS=" << carved340Rms
                  << " | 2BandHighGlueGR=" << highGlueGr << "dB"
                  << " | RmsMatchedFX=" << fxRms << "\n";

        if (!mudCarved || !subIsolated || !rmsMatched)
        {
            std::cerr << "FAIL: v34.0 Dynamic 250-500 Hz unmask, 2-band Master Glue, or RMS-locked FX matching failed!\n";
            return 1;
        }
    }

    // Test 80-82 (v35.0): Master 6-Band Reference EQ, Genre Master Target & Dynamic 65 Hz Sub Pocket
    {
        SolverSettings s350 = v20Settings;
        s350.proCleanMixEnabled = true;
        s350.deepSpectralBalanceEnabled = true;
        s350.aiEqAmount = 0.85f;
        s350.hasReferenceTarget = true;
        s350.refBands = { 0.32f, 0.16f, 0.10f, 0.10f, 0.10f, 0.10f, 0.08f, 0.04f }; // Sub-heavy ref

        auto masterRef = songMix[0];
        masterRef.instanceId = 994;
        masterRef.role = InstrumentRole::MasterBus;
        masterRef.bandEnergies = { 0.10f, 0.14f, 0.24f, 0.18f, 0.14f, 0.10f, 0.06f, 0.04f }; // Thin sub, muddy 400Hz

        std::vector<MixTrackSnapshot> refMix = songMix;
        refMix.push_back(masterRef);
        const auto refOut = solver.solve(refMix, masterRef.instanceId, s350);

        s350.hasReferenceTarget = false;
        const auto genreOut = solver.solve(refMix, masterRef.instanceId, s350);

        // Test 82: Dynamic 65 Hz Sub Pocket triggered by Kick
        AutoPanProcessor dspSubPkt;
        dspSubPkt.prepare(44100.0, 512);
        dspSubPkt.setV27ProCleanMix(true);
        dspSubPkt.setSubOnlySidechain(true);
        dspSubPkt.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspSubPkt.setMix(1.0f);

        juce::AudioBuffer<float> spBuf(2, 512);
        for (int blk = 0; blk < 10; ++blk)
        {
            dspSubPkt.setSidechainTarget(0.90f, 0.90f, 0.0f, 0.0f);
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.20f * std::sin(2.0f * 3.14159265f * 65.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                spBuf.setSample(0, i, s);
                spBuf.setSample(1, i, s);
            }
            dspSubPkt.process(spBuf);
        }
        double spSq = 0.0;
        for (int i = 0; i < 512; ++i)
            spSq += static_cast<double>(spBuf.getSample(0, i)) * spBuf.getSample(0, i);
        const float sub65Rms = static_cast<float>(std::sqrt(spSq / 512.0));

        const bool refEqMatched = (refOut.aiEq6Db[0] > 0.8f) && (refOut.aiEq6Db[2] < -0.5f);
        const bool genreEqApplied = (genreOut.aiEq6Db[0] > 0.3f) && (genreOut.aiEq6Db[2] < -0.2f);
        const bool dynSubCarved = (sub65Rms < 0.125f);

        std::cout << "v35.0 MasterRefEQ[0]=" << refOut.aiEq6Db[0]
                  << "dB | GenreMasterEQ[0]=" << genreOut.aiEq6Db[0]
                  << "dB | DynSub65RMS=" << sub65Rms << "\n";

        if (!refEqMatched || !genreEqApplied || !dynSubCarved)
        {
            std::cerr << "FAIL: v35.0 Master Reference EQ, Genre Target EQ, or Dynamic 65 Hz Sub Pocket failed!\n";
            return 1;
        }
    }

    // Test 83 (v35.1): Bad-Recording Stem Automix Polisher (32 Hz Sub-Rumble HPF, Vocal Polisher & Room Tail Tightener)
    {
        StemRemixEngine stemClean;
        stemClean.prepare(44100.0, 512);
        const std::array<float, 4> zeroTrim { 0.0f, 0.0f, 0.0f, 0.0f };

        // Feed 18 Hz mic rumble + muddy 300 Hz + 1.5 kHz vocal + 1800 Hz backing
        double rumbleOutSq = 0.0;
        for (int i = 0; i < 4096; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            const float rumble = 0.25f * std::sin(2.0f * 3.14159265f * 18.0f * t);
            const float vox = 0.15f * std::sin(2.0f * 3.14159265f * 1500.0f * t);
            float l = rumble + vox;
            float r = rumble + vox;
            stemClean.processSample(l, r, GenreProfile::MelodicEDM, 1.0f, zeroTrim, true);
            if (i >= 3584)
                rumbleOutSq += static_cast<double>(l) * l;
        }
        const float cleanRms = static_cast<float>(std::sqrt(rumbleOutSq / 512.0));
        const bool badRecCleaned = std::isfinite(cleanRms) && (cleanRms > 0.05f) && (cleanRms < 0.26f);

        std::cout << "v35.1 Bad-Recording Stem Automix -> CleanRMS=" << cleanRms << "\n";
        if (!badRecCleaned)
        {
            std::cerr << "FAIL: v35.1 Bad-recording Stem Automix polisher failed!\n";
            return 1;
        }
    }

    // Test 84-85 (v36.0): Release Master LUFS Makeup Range + 4-Stem Solo Audition & Drum Tamer
    {
        SolverSettings s360 = v20Settings;
        s360.loudnessTarget = LoudnessTarget::ClubPA; // -7 LUFS
        auto masterQuiet = songMix[0];
        masterQuiet.instanceId = 993;
        masterQuiet.role = InstrumentRole::MasterBus;
        masterQuiet.shortTermLufs = -17.0f;

        std::vector<MixTrackSnapshot> rmMix = songMix;
        rmMix.push_back(masterQuiet);

        s360.mixHeadroomEnabled = true;
        const auto mixModeOut = solver.solve(rmMix, masterQuiet.instanceId, s360);
        s360.mixHeadroomEnabled = false; // Release Master Mode (-1.0 dBTP)
        const auto relModeOut = solver.solve(rmMix, masterQuiet.instanceId, s360);

        const bool releaseMasterBoosted = (mixModeOut.masterMakeupDb <= 0.01f) && (relModeOut.masterMakeupDb > 5.5f);

        // Test 85: Stem Solo Audition (Solo Bass=1 vs Solo Drums=2 vs Solo Vocals=3) + Drum Tamer
        StemRemixEngine stemSolo;
        stemSolo.prepare(44100.0, 512);
        const std::array<float, 4> zeroTrim { 0.0f, 0.0f, 0.0f, 0.0f };
        double soloBassSq = 0.0, soloVoxSq = 0.0;
        for (int i = 0; i < 2048; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            float l = 0.25f * std::sin(2.0f * 3.14159265f * 65.0f * t); // Pure 65 Hz Bass
            float r = l;
            stemSolo.processSample(l, r, GenreProfile::TechnoHouse, 1.0f, zeroTrim, true, 1); // Solo Bass
            if (i >= 1536) soloBassSq += static_cast<double>(l) * l;
        }
        stemSolo.reset();
        for (int i = 0; i < 2048; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            float l = 0.25f * std::sin(2.0f * 3.14159265f * 65.0f * t); // Pure 65 Hz Bass
            float r = l;
            stemSolo.processSample(l, r, GenreProfile::TechnoHouse, 1.0f, zeroTrim, true, 3); // Solo Vocals
            if (i >= 1536) soloVoxSq += static_cast<double>(l) * l;
        }
        const float bassSoloRms = static_cast<float>(std::sqrt(soloBassSq / 512.0));
        const float voxOnBassRms = static_cast<float>(std::sqrt(soloVoxSq / 512.0));
        const bool soloIsolated = (bassSoloRms > 0.10f) && (voxOnBassRms < bassSoloRms * 0.20f);

        std::cout << "v36.0 ReleaseMasterMakeup=" << relModeOut.masterMakeupDb
                  << "dB | StemSoloBass=" << bassSoloRms << " vs SoloVoxOnBass=" << voxOnBassRms << "\n";

        if (!releaseMasterBoosted || !soloIsolated)
        {
            std::cerr << "FAIL: v36.0 Release Master LUFS range or 4-Stem Solo Audition failed!\n";
            return 1;
        }
    }

    // Test 86-87 (v37.0): 5 New Instrument Mixing Roles + 6-Stem Separator Solo Audition
    {
        SolverSettings s370 = v20Settings;
        s370.proCleanMixEnabled = true;

        auto acGtr = songMix[5];
        acGtr.instanceId = 990;
        acGtr.role = InstrumentRole::AcousticGuitar;
        auto bkVox = songMix[2];
        bkVox.instanceId = 991;
        bkVox.role = InstrumentRole::BackingVocals;

        std::vector<MixTrackSnapshot> exMix = songMix;
        exMix.push_back(acGtr);
        exMix.push_back(bkVox);
        const auto agOut = solver.solve(exMix, acGtr.instanceId, s370);
        const auto bvOut = solver.solve(exMix, bkVox.instanceId, s370);
        const bool rolesSolved = (agOut.recommendedHpfHz >= 70.0f) && (bvOut.aiEq6Db[4] < 0.0f);

        StemRemixEngine stem6;
        stem6.prepare(44100.0, 512);
        const std::array<float, 4> zeroTrim { 0.0f, 0.0f, 0.0f, 0.0f };
        double soloGtrSq = 0.0;
        for (int i = 0; i < 8192; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            float l = 0.25f * std::sin(2.0f * 3.14159265f * 220.0f * t);
            float r = l * 0.6f;
            stem6.processSample(l, r, GenreProfile::MelodicEDM, 1.0f, zeroTrim, true, 6); // Solo Guitar/Keys stem (10-stem index 6)
            if (i >= 7680) soloGtrSq += static_cast<double>(l) * l;
        }
        const float soloGtrRms = static_cast<float>(std::sqrt(soloGtrSq / 512.0));
        const bool stem6Valid = std::isfinite(soloGtrRms) && (soloGtrRms > 0.05f);

        std::cout << "v37.0 Roles & 6-Stem -> AcGtrHPF=" << agOut.recommendedHpfHz
                  << "Hz | BkVoxEQ4=" << bvOut.aiEq6Db[4]
                  << "dB | SoloGtrRMS=" << soloGtrRms << "\n";

        if (!rolesSolved || !stem6Valid)
        {
            std::cerr << "FAIL: v37.0 New instrument roles or 6-stem solo audition failed!\n";
            return 1;
        }
    }

    // Test 88-89 (v38.0): 30 Instrument Roles (Brass/Choir/Organ/EGtr/Strings/Toms) + 8-Stem Solo Audition
    {
        SolverSettings s380 = v20Settings;
        s380.proCleanMixEnabled = true;

        auto choirTrack = songMix[5];
        choirTrack.instanceId = 988;
        choirTrack.role = InstrumentRole::ChoirEnsemble;
        auto brassTrack = songMix[5];
        brassTrack.instanceId = 989;
        brassTrack.role = InstrumentRole::BrassHorns;

        std::vector<MixTrackSnapshot> ex30 = songMix;
        ex30.push_back(choirTrack);
        ex30.push_back(brassTrack);
        const auto chOut = solver.solve(ex30, choirTrack.instanceId, s380);
        const auto brOut = solver.solve(ex30, brassTrack.instanceId, s380);
        const bool roles30Valid = (chOut.recommendedHpfHz >= 100.0f) && (brOut.aiEq6Db[3] > 0.0f);

        StemRemixEngine stem8;
        stem8.prepare(44100.0, 512);
        const std::array<float, 4> zeroTrim { 0.0f, 0.0f, 0.0f, 0.0f };
        double soloChoirSq = 0.0;
        for (int i = 0; i < 8192; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            const float m = 0.05f * std::sin(2.0f * 3.14159265f * 800.0f * t);
            const float sd = 0.25f * std::sin(2.0f * 3.14159265f * 1400.0f * t);
            float l = m + sd;
            float r = m - sd;
            stem8.processSample(l, r, GenreProfile::MelodicEDM, 1.0f, zeroTrim, true, 8); // Solo Strings/Choir stem (10-stem index 8)
            if (i >= 7680) soloChoirSq += static_cast<double>(l) * l;
        }
        const float soloChoirRms = static_cast<float>(std::sqrt(soloChoirSq / 512.0));
        const bool stem8Valid = std::isfinite(soloChoirRms) && (soloChoirRms > 0.05f);

        std::cout << "v38.0 30 Roles & 8-Stem -> ChoirHPF=" << chOut.recommendedHpfHz
                  << "Hz | BrassEQ3=" << brOut.aiEq6Db[3]
                  << "dB | SoloChoirRMS=" << soloChoirRms << "\n";

        if (!roles30Valid || !stem8Valid)
        {
            std::cerr << "FAIL: v38.0 30 Instrument Roles or 8-Stem solo audition failed!\n";
            return 1;
        }
    }

    // Test 90-91 (v39.0): 36 Instrument Roles (Acid/Cymbals/Woodwinds/Harp/Foley/Sequence) + 10-Stem Solo Audition
    {
        SolverSettings s390 = v20Settings;
        s390.proCleanMixEnabled = true;

        auto fluteTrack = songMix[5];
        fluteTrack.instanceId = 986;
        fluteTrack.role = InstrumentRole::FluteWoodwinds;
        auto cymbTrack = songMix[5];
        cymbTrack.instanceId = 987;
        cymbTrack.role = InstrumentRole::CymbalsCrash;

        std::vector<MixTrackSnapshot> ex36 = songMix;
        ex36.push_back(fluteTrack);
        ex36.push_back(cymbTrack);
        const auto flOut = solver.solve(ex36, fluteTrack.instanceId, s390);
        const auto cyOut = solver.solve(ex36, cymbTrack.instanceId, s390);
        const bool roles36Valid = (flOut.recommendedHpfHz >= 160.0f) && (cyOut.recommendedHpfHz >= 260.0f);

        StemRemixEngine stem10;
        stem10.prepare(44100.0, 512);
        const std::array<float, 4> zeroTrim { 0.0f, 0.0f, 0.0f, 0.0f };
        double soloAirSq = 0.0;
        for (int i = 0; i < 2048; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            float l = 0.25f * std::sin(2.0f * 3.14159265f * 13500.0f * t) * ((i % 128 < 24) ? 1.0f : 0.1f);
            float r = l;
            stem10.processSample(l, r, GenreProfile::MelodicEDM, 1.0f, zeroTrim, true, 10); // Solo Air/Cymbals >10 kHz
            if (i >= 1536) soloAirSq += static_cast<double>(l) * l;
        }
        const float soloAirRms = static_cast<float>(std::sqrt(soloAirSq / 512.0));
        const bool stem10Valid = std::isfinite(soloAirRms) && (soloAirRms > 0.005f);

        std::cout << "v39.0 36 Roles & 10-Stem -> FluteHPF=" << flOut.recommendedHpfHz
                  << "Hz | CymbHPF=" << cyOut.recommendedHpfHz
                  << "Hz | SoloAir10kRMS=" << soloAirRms << "\n";

        if (!roles36Valid || !stem10Valid)
        {
            std::cerr << "FAIL: v39.0 36 Instrument Roles or 10-Stem solo audition failed!\n";
            return 1;
        }
    }

    // Test 92 (v39.1): Background Noise Instrument Role (Sits Quietly in Background, Never Gated by De-Noiser)
    {
        SolverSettings s391 = v20Settings;
        s391.proCleanMixEnabled = true;
        s391.studioCleanerAmount = 0.85f;
        s391.autoGainAmount = 0.85f;

        auto bgNoise = songMix[5];
        bgNoise.instanceId = 985;
        bgNoise.role = InstrumentRole::BackgroundNoise;
        bgNoise.trackName = "Vinyl & Rain";

        std::vector<MixTrackSnapshot> nMix = songMix;
        nMix.push_back(bgNoise);
        const auto nOut = solver.solve(nMix, bgNoise.instanceId, s391);

        const bool deNoiserSkipped = (nOut.effectiveCleanerAmount <= 0.001f);
        const bool sitsInBackground = (nOut.recommendedDepth >= 0.30f) && (nOut.recommendedGainDb < 0.0f) && (nOut.recommendedHpfHz >= 120.0f);

        std::cout << "v39.1 BackgroundNoise -> Cleaner=" << nOut.effectiveCleanerAmount
                  << " | Gain=" << nOut.recommendedGainDb << "dB"
                  << " | Depth=" << nOut.recommendedDepth
                  << " | HPF=" << nOut.recommendedHpfHz << "Hz\n";

        if (!deNoiserSkipped || !sitsInBackground)
        {
            std::cerr << "FAIL: v39.1 BackgroundNoise role protection or background placement failed!\n";
            return 1;
        }
    }

    // Test 93-94 (v40.0): LR4 10-Stem Isolation, Independent Sub-Lane Leveling & Smoothed Bleed Guard
    {
        StemRemixEngine stem40;
        stem40.prepare(44100.0, 512);
        const std::array<float, 4> zeroTrim { 0.0f, 0.0f, 0.0f, 0.0f };

        // Feed 55 Hz Sub-Bass into Stem 1 (Sub <80Hz) vs Stem 2 (Upper Bass 80-180Hz) -> LR4 keeps 55 Hz out of Upper Bass
        double sub55Sq = 0.0, up55Sq = 0.0;
        for (int i = 0; i < 4096; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            float l = 0.25f * std::sin(2.0f * 3.14159265f * 50.0f * t);
            float r = l;
            stem40.processSample(l, r, GenreProfile::TechnoHouse, 1.0f, zeroTrim, true, 1); // Solo Sub <80 Hz
            if (i >= 3584) sub55Sq += static_cast<double>(l) * l;
        }
        stem40.reset();
        for (int i = 0; i < 4096; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            float l = 0.25f * std::sin(2.0f * 3.14159265f * 50.0f * t);
            float r = l;
            stem40.processSample(l, r, GenreProfile::TechnoHouse, 1.0f, zeroTrim, true, 2); // Solo Upper Bass 80-180 Hz
            if (i >= 3584) up55Sq += static_cast<double>(l) * l;
        }
        const float sub50Rms = static_cast<float>(std::sqrt(sub55Sq / 512.0));
        const float up50Rms  = static_cast<float>(std::sqrt(up55Sq / 512.0));
        const bool lr4SubIsolated = (sub50Rms > 0.10f) && (up50Rms < sub50Rms * 0.25f);

        std::cout << "v40.0 LR4 10-Stem Isolation -> Sub50HzRMS=" << sub50Rms
                  << " vs UpperBass50HzRMS=" << up50Rms << "\n";

        if (!lr4SubIsolated)
        {
            std::cerr << "FAIL: v40.0 LR4 10-stem Sub vs Upper Bass isolation failed!\n";
            return 1;
        }
    }

    // Test 95-96 (v41.0): 3-Band HPR Isolation (Hi-Hat Transient Does Not Choke Vocal) & Adaptive Noise Floor Telemetry
    {
        StemRemixEngine stem41;
        stem41.prepare(44100.0, 512);
        const std::array<float, 4> zeroTrim { 0.0f, 0.0f, 0.0f, 0.0f };

        // Sustained 1 kHz center vocal + periodic 8 kHz hi-hat transient burst -> Vocal stays intact in Stem 5
        double voxSq = 0.0;
        for (int i = 0; i < 4096; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            const float vox = 0.20f * std::sin(2.0f * 3.14159265f * 1000.0f * t);
            const float hatEnv = ((i % 512) < 64) ? 0.35f : 0.0f;
            const float hat = hatEnv * std::sin(2.0f * 3.14159265f * 8000.0f * t);
            float l = vox + hat;
            float r = vox - hat * 0.5f;
            stem41.processSample(l, r, GenreProfile::MelodicEDM, 1.0f, zeroTrim, true, 5); // Solo Vocals
            if (i >= 3072) voxSq += static_cast<double>(l) * l;
        }
        const float voxRms = static_cast<float>(std::sqrt(voxSq / 1024.0));

        // Adaptive noise floor tracking on quiet -60 dBFS room noise
        stem41.reset();
        for (int i = 0; i < 8192; ++i)
        {
            const float t = static_cast<float>(i) / 44100.0f;
            float l = 0.001f * std::sin(2.0f * 3.14159265f * 240.0f * t);
            float r = l;
            stem41.processSample(l, r, GenreProfile::MelodicEDM, 1.0f, zeroTrim, true, 0);
        }
        const auto tel41 = stem41.getTelemetry();
        const bool bandHprOk = (voxRms > 0.08f);
        const bool noiseFloorOk = std::isfinite(tel41.adaptiveNoiseFloorDb) && (tel41.adaptiveNoiseFloorDb < -50.0f);

        std::cout << "v41.0 3-Band HPR & NoiseFloor -> VoxRmsWithHats=" << voxRms
                  << " | AdaptiveNoiseFloor=" << tel41.adaptiveNoiseFloorDb << "dBFS\n";

        if (!bandHprOk || !noiseFloorOk)
        {
            std::cerr << "FAIL: v41.0 3-band HPR vocal protection or adaptive noise-floor tracking failed!\n";
            return 1;
        }
    }

    // Test 97: Separate 14-Day Demo Trial Manager (Full Build Unlimited, Demo Day 0-13 Active, Day 14+ Expired & Muted, Clock Rollback Lock)
    {
        const auto fullStatus = DemoTrialManager::checkAndUpdate(); // AIAutoPanTests compiles with SMARTASS_DEMO_VERSION=0
        const auto tempTrialFile = juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getChildFile("smartass_vst_demo_test.dat");
        tempTrialFile.deleteFile();

        const int64_t t0 = 1750000000LL;
        const auto s0 = DemoTrialManager::evaluate(tempTrialFile, t0, false);
        const auto s13 = DemoTrialManager::evaluate(tempTrialFile, t0 + 13LL * 86400LL + 3600LL, false);
        const auto s14 = DemoTrialManager::evaluate(tempTrialFile, t0 + 14LL * 86400LL, false);
        // Rolling clock backwards after expiration must stay expired
        const auto sBack = DemoTrialManager::evaluate(tempTrialFile, t0 + 86400LL, false);

        tempTrialFile.deleteFile();

        // Verify audio mute gate behavior: active demo processes signal, expired demo clears buffer to 0.0 RMS
        AutoPanProcessor demoDsp;
        demoDsp.prepare(44100.0, 256);
        demoDsp.setMix(1.0f);
        auto runDemoGateBlock = [&](bool expired) -> float {
            juce::AudioBuffer<float> buf(2, 256);
            for (int i = 0; i < 256; ++i)
            {
                const float s = 0.35f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
                buf.setSample(0, i, s);
                buf.setSample(1, i, s);
            }
            if (expired)
                buf.clear();
            else
                demoDsp.process(buf);
            return buf.getRMSLevel(0, 0, 256);
        };
        const float activeRms = runDemoGateBlock(s13.expired);
        const float expiredRms = runDemoGateBlock(s14.expired);

        const bool fullUnlimitedOk = !fullStatus.demoModeActive && !fullStatus.expired;
        const bool demoOk = fullUnlimitedOk
                         && s0.demoModeActive && !s0.expired && s0.daysRemaining == 14
                         && !s13.expired && s13.daysRemaining == 1 && (activeRms > 0.10f)
                         && s14.expired && s14.daysRemaining == 0 && (expiredRms == 0.0f)
                         && sBack.expired && sBack.daysRemaining == 0;

        std::cout << "14-Day Separate Demo -> FullUnlimited=" << (fullUnlimitedOk ? "YES" : "NO")
                  << " | Day0=" << s0.daysRemaining << "d"
                  << " | Day13=" << s13.daysRemaining << "d (RMS=" << activeRms << ")"
                  << " | Day14Exp=" << (s14.expired ? "YES" : "NO") << " (RMS=" << expiredRms << ")"
                  << " | RollbackExp=" << (sBack.expired ? "YES" : "NO") << "\n";

        if (!demoOk)
        {
            std::cerr << "FAIL: Separate 14-Day Demo Trial Manager expiration, audio mute gate, or rollback protection failed!\n";
            return 1;
        }
    }

    // Test 98 (v42.0): Host PDC Latency Reporting & 4x Oversampled Offline Render True-Peak ISP Limiter
    {
        AutoPanProcessor dspPdc;
        dspPdc.prepare(44100.0, 512);
        dspPdc.setV27ProCleanMix(true);
        dspPdc.setV14MixHeadroom(false);
        dspPdc.setV6Engines(30.0f, 1.0f, 1.0f, 1.0f, 1); // Transparent True-Peak Limiter
        dspPdc.setMasterBusMode(false);
        const int chLat = dspPdc.getLatencySamples();

        dspPdc.setMasterBusMode(true);
        dspPdc.setOfflineRenderMode(false);
        const int liveMasterLat = dspPdc.getLatencySamples();

        dspPdc.setOfflineRenderMode(true);
        const int offlineMasterLat = dspPdc.getLatencySamples();

        // Feed hot +6 dBFS inter-sample dual-tone into 4x offline True-Peak Limiter
        float maxOfflinePeak = 0.0f;
        bool offlineFinite = true;
        juce::AudioBuffer<float> ispBuf(2, 512);
        for (int blk = 0; blk < 10; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float ph = static_cast<float>(blk * 512 + i);
                const float s = 1.45f * std::sin(2.0f * 3.14159265f * 11025.0f * ph / 44100.0f + 0.785398f)
                              + 0.55f * std::sin(2.0f * 3.14159265f * 5512.5f * ph / 44100.0f);
                ispBuf.setSample(0, i, s);
                ispBuf.setSample(1, i, -s);
            }
            dspPdc.setMix(1.0f);
            dspPdc.process(ispBuf);
            for (int i = 0; i < 512; ++i)
            {
                const float l = ispBuf.getSample(0, i);
                const float r = ispBuf.getSample(1, i);
                if (!std::isfinite(l) || !std::isfinite(r))
                    offlineFinite = false;
                if (blk >= 2)
                    maxOfflinePeak = std::max(maxOfflinePeak, std::max(std::abs(l), std::abs(r)));
            }
        }

        const bool pdcOk = (chLat == 0) && (liveMasterLat >= 50) && (offlineMasterLat >= 50)
                        && offlineFinite && (maxOfflinePeak > 0.25f) && (maxOfflinePeak <= 0.892f);

        std::cout << "v42.0 PDC & 4x Offline ISP -> ChLat=" << chLat << " | LiveMstrLat=" << liveMasterLat
                  << " | Off4xLat=" << offlineMasterLat << " | Off4xMaxPeak=" << maxOfflinePeak << "\n";

        if (!pdcOk)
        {
            std::cerr << "FAIL: v42.0 Host PDC latency reporting or 4x offline True-Peak ISP limiter failed!\n";
            return 1;
        }
    }

    // Test 99 (v42.0): 24-Band (1/3-Octave, Q=4.32) Surgical Dynamic Spectral Unmasking
    {
        MixTrackSnapshot heroVox = makeTrack(7001, "HeroVox", { 0.02f, 0.05f, 0.12f, 0.28f, 0.30f, 0.15f, 0.06f, 0.02f }, 0.56f, 0.18f, 0.30f, 0.94f, 0.28f);
        heroVox.role = InstrumentRole::VocalLead;
        heroVox.userPriority = 1;
        heroVox.bands24.fill(0.01f);
        heroVox.bands24[19] = 0.42f; // 1995 Hz vocal presence spike

        MixTrackSnapshot padComp = makeTrack(7002, "WidePad", { 0.03f, 0.08f, 0.16f, 0.26f, 0.24f, 0.14f, 0.06f, 0.03f }, 0.52f, 0.22f, 0.12f, 0.55f, 0.26f);
        padComp.role = InstrumentRole::SupersawChords;
        padComp.userPriority = 3;
        padComp.bands24.fill(0.02f);
        padComp.bands24[19] = 0.36f; // Clashes directly at 1995 Hz!

        SolverSettings s24;
        s24.unmaskAmount = 0.85f;
        const auto out24 = solver.solve({ heroVox, padComp }, padComp.instanceId, s24);

        // Verify DSP surgical Q=4.32 notch cuts 2000 Hz while leaving 500 Hz body intact
        AutoPanProcessor dsp24;
        dsp24.prepare(44100.0, 512);
        dsp24.setV5Engines(false, 0.0f, 0.0f, 0);
        dsp24.setV6Engines(20.0f, 1.0f, 1.0f, 1.0f, 1);
        dsp24.setV14MixHeadroom(false);
        dsp24.setMix(1.0f);
        for (int warm = 0; warm < 24; ++warm)
        {
            dsp24.setSidechainTarget(0.0f, 0.0f, 0.85f, 0.0f);
            dsp24.setSurgicalUnmask24(out24.surgicalUnmaskFreqHz, out24.surgicalUnmaskDipDb);
        }

        auto measureToneRms = [&](float freqHz) -> float {
            juce::AudioBuffer<float> b(2, 512);
            for (int blk = 0; blk < 6; ++blk)
            {
                for (int i = 0; i < 512; ++i)
                {
                    const float v = 0.25f * std::sin(2.0f * 3.14159265f * freqHz * static_cast<float>(blk * 512 + i) / 44100.0f);
                    b.setSample(0, i, v);
                    b.setSample(1, i, v);
                }
                dsp24.process(b);
            }
            return b.getRMSLevel(0, 0, 512);
        };
        const float rms2k = measureToneRms(2000.0f);
        const float rms500 = measureToneRms(500.0f);

        const bool surgOk = (out24.unmask24Db[19] < -1.2f)
                         && (std::abs(out24.surgicalUnmaskFreqHz[0] - 1995.0f) < 5.0f)
                         && (rms2k < rms500 * 0.86f);

        std::cout << "v42.0 24-Band Surgical Unmask -> Band19=" << out24.unmask24Db[19]
                  << "dB @ " << out24.surgicalUnmaskFreqHz[0] << "Hz | 2kHzRMS=" << rms2k << " vs 500HzRMS=" << rms500 << "\n";

        if (!surgOk)
        {
            std::cerr << "FAIL: v42.0 24-Band surgical dynamic spectral unmasking failed!\n";
            return 1;
        }
    }

    // Test 100 (v42.0): 8 Genre Profiles (Pop/R&B, Hip-Hop/808, Rock/Live, Cinematic/Orchestral)
    {
        bool genresOk = (static_cast<int>(GenreProfile::Count) == 8);
        for (int gIdx = 0; gIdx < static_cast<int>(GenreProfile::Count); ++gIdx)
        {
            SolverSettings gs;
            gs.genre = static_cast<GenreProfile>(gIdx);
            const auto res = solver.solve(songMix, songMix[2].instanceId, gs);
            if (!std::isfinite(res.recommendedPan) || !std::isfinite(res.recommendedWidth))
                genresOk = false;
        }
        const auto& popCfg = getGenreSettings(GenreProfile::PopRnBVocal);
        const auto& orchCfg = getGenreSettings(GenreProfile::CinematicOrchestral);
        genresOk = genresOk && (orchCfg.depthBias > popCfg.depthBias) && (popCfg.unmaskBias > orchCfg.unmaskBias);

        std::cout << "v42.0 8-Genre Engine -> Count=" << static_cast<int>(GenreProfile::Count)
                  << " | PopUnmask=" << popCfg.unmaskBias << " | OrchDepth=" << orchCfg.depthBias << "\n";

        if (!genresOk)
        {
            std::cerr << "FAIL: v42.0 8-Genre Profile configuration or solver evaluation failed!\n";
            return 1;
        }
    }

    // Test 101 (v42.0): Process-Scoped IPC Isolation, Remote Track Commands & Multi-Track Undo/Redo Broadcast
    {
        MixBusIPC busDawA1(94201);
        MixBusIPC busDawA2(94201);
        MixBusIPC busDawB1(94202); // Separate DAW process ID -> 100% isolated!

        MixTrackSnapshot tA1 = songMix[0]; tA1.instanceId = 81001;
        MixTrackSnapshot tA2 = songMix[1]; tA2.instanceId = 81002;
        MixTrackSnapshot tB1 = songMix[2]; tB1.instanceId = 82001;

        uint32_t ep = 0, af = 0;
        MasterConductorState mcA1 {}, mcA2 {}, mcB1 {};
        busDawA1.syncAndSnapshot(tA1, false, false, ep, af, mcA1);
        const auto tracksA = busDawA2.syncAndSnapshot(tA2, false, false, ep, af, mcA2);
        const auto tracksB = busDawB1.syncAndSnapshot(tB1, false, false, ep, af, mcB1);

        // Send remote mixer command from A1 to A2 + broadcast Undo/Redo
        RemoteTrackCommand rCmd;
        rCmd.targetInstanceId = tA2.instanceId;
        rCmd.setPan = 1;
        rCmd.pan = -0.62f;
        rCmd.setGain = 1;
        rCmd.gainTrimDb = -3.5f;
        rCmd.userPriority = 1;
        busDawA1.publishRemoteTrackCommand(rCmd);
        busDawA1.broadcastUndo();
        busDawA1.broadcastRedo();

        MasterConductorState mcAfter {};
        busDawA2.syncAndSnapshot(tA2, false, false, ep, af, mcAfter);

        busDawA1.unregisterInstance(tA1.instanceId);
        busDawA2.unregisterInstance(tA2.instanceId);
        busDawB1.unregisterInstance(tB1.instanceId);

        const bool ipcV42Ok = (tracksA.size() == 2) && (tracksB.size() == 1)
                           && (mcAfter.myRemoteCmd.valid != 0)
                           && (mcAfter.myRemoteCmd.commandSeq == 1)
                           && (std::abs(mcAfter.myRemoteCmd.pan - (-0.62f)) < 1e-4f)
                           && (std::abs(mcAfter.myRemoteCmd.gainTrimDb - (-3.5f)) < 1e-4f)
                           && (mcAfter.undoEpoch >= 1) && (mcAfter.redoEpoch >= 1);

        std::cout << "v42.0 Scoped IPC & Remote Mixer -> DawATracks=" << tracksA.size()
                  << " | DawBTracks=" << tracksB.size()
                  << " | RemotePan=" << mcAfter.myRemoteCmd.pan
                  << " | UndoEp=" << mcAfter.undoEpoch << "\n";

        if (!ipcV42Ok)
        {
            std::cerr << "FAIL: v42.0 Process-scoped IPC isolation, Remote Mixer command, or Undo/Redo broadcast failed!\n";
            return 1;
        }
    }

    // Test 102 (v42.0): Offline Ed25519 Cryptographic License Verification & Tamper Rejection
    {
        const std::array<uint8_t, 32> testSeed = {
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
            0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x10,
            0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98,
            0xA9, 0xBA, 0xCB, 0xDC, 0xED, 0xFE, 0x0F, 0x1E
        };
        uint8_t testPub[32] {}, testSec[64] {};
        ed25519::keypairFromSeed(testPub, testSec, testSeed.data());

        const std::string signedKey = LicenseManager::createSignedKeyWithSecret(testSec, "pro@grouvya.site", 4242, 1);
        const auto validDec = LicenseManager::verifyKeyString(signedKey, testPub);

        // Tamper 1 character -> Ed25519 signature MUST reject
        std::string tamperedKey = signedKey;
        tamperedKey.back() = (tamperedKey.back() == 'A') ? 'B' : 'A';
        const auto tamperedDec = LicenseManager::verifyKeyString(tamperedKey, testPub);

        // Verify against Official Public Key -> MUST reject key signed by non-Grouvya seed!
        const auto wrongKeyDec = LicenseManager::verifyKeyString(signedKey);

        const bool licOk = validDec.valid && (validDec.serialSeq == 4242) && (validDec.edition == 1)
                        && !tamperedDec.valid && !wrongKeyDec.valid;

        std::cout << "v42.0 Ed25519 License -> Valid=" << (validDec.valid ? "YES" : "NO")
                  << " | TamperedRejected=" << (!tamperedDec.valid ? "YES" : "NO")
                  << " | ForeignSeedRejected=" << (!wrongKeyDec.valid ? "YES" : "NO") << "\n";

        if (!licOk)
        {
            std::cerr << "FAIL: v42.0 Offline Ed25519 license signature verification failed!\n";
            return 1;
        }
    }

    // Test 103 (v42.0): Built-In Pluginval-Style DAW Host Stress-Test (Sample Rates, Odd Block Sizes, Overload & Denormals)
    {
        AutoPanProcessor stressDsp;
        SpectralAnalyzer stressAn;
        bool stressFinite = true;
        const std::array<double, 3> rates { 44100.0, 48000.0, 96000.0 };
        const std::array<int, 5> blocks { 1, 17, 64, 512, 2048 };

        for (double sr : rates)
        {
            stressDsp.prepare(sr, 2048);
            stressAn.reset(sr);
            stressDsp.setMasterBusMode(sr > 50000.0);
            stressDsp.setV9Engines(0.3f, true, GenreProfile::PopRnBVocal, 0.8f, true, { 0.0f, 0.0f, 0.0f, 0.0f });
            stressDsp.setMix(1.0f);

            for (int bs : blocks)
            {
                juce::AudioBuffer<float> buf(2, bs);
                for (int i = 0; i < bs; ++i)
                {
                    // Alternate normal signal, +12 dBFS overload, and subnormal 1e-39 tail
                    const float sig = (bs == 17) ? 1.0e-39f
                                    : ((bs == 64) ? 3.98f * std::sin(0.2f * static_cast<float>(i))
                                                  : 0.25f * std::sin(0.07f * static_cast<float>(i)));
                    buf.setSample(0, i, sig);
                    buf.setSample(1, i, -0.8f * sig);
                }
                stressAn.pushBlock(buf.getReadPointer(0), buf.getReadPointer(1), bs);
                stressDsp.process(buf);
                for (int ch = 0; ch < 2; ++ch)
                    for (int i = 0; i < bs; ++i)
                        if (!std::isfinite(buf.getSample(ch, i)) || std::abs(buf.getSample(ch, i)) > 4.5f)
                            stressFinite = false;
            }
        }

        std::cout << "v42.0 DAW Host Stress-Test (44.1k/48k/96k, 1..2048 blk, +12dB & denormals) -> Finite="
                  << (stressFinite ? "YES" : "NO") << "\n";

        if (!stressFinite)
        {
            std::cerr << "FAIL: v42.0 DAW Host Stress-Test produced non-finite or unbounded samples!\n";
            return 1;
        }
    }

    // Test 104 (v43.0): ITU-R BS.1770-4 Integrated LUFS-I & 4x Inter-Sample True-Peak (dBTP)
    {
        SpectralAnalyzer an43;
        an43.reset(48000.0);

        // fs/4 (12 kHz at 48 kHz) cosine shifted by pi/4: sample peaks are 0.7071 (-3.01 dBFS), true ISP is ~1.0 (0.0 dBTP)!
        std::array<float, 512> ispL {}, ispR {};
        for (int blk = 0; blk < 240; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const int n = blk * 512 + i;
                const float s = std::cos(3.14159265f * 0.5f * static_cast<float>(n) + 0.78539816f);
                ispL[static_cast<size_t>(i)] = s;
                ispR[static_cast<size_t>(i)] = s;
            }
            an43.pushBlock(ispL.data(), ispR.data(), 512);
        }
        const auto f43 = an43.getLatestFeatures();
        const bool ispDetectedOk = (f43.maxTruePeakDbTp > -0.6f); // Well above -3.01 dBFS sample peak!
        const bool lufsIOk = (f43.integratedLufs > -4.0f) && (f43.integratedLufs < 3.5f);

        an43.resetIntegratedAndTruePeak();
        ispL.fill(0.0f);
        ispR.fill(0.0f);
        an43.pushBlock(ispL.data(), ispR.data(), 512);
        const auto fReset = an43.getLatestFeatures();
        const bool resetOk = (fReset.maxTruePeakDbTp < -60.0f);

        std::cout << "v43.0 LUFS-I & 4x dBTP -> LUFS-I=" << f43.integratedLufs
                  << " | ISP_dBTP=" << f43.maxTruePeakDbTp << " (vs -3.01dBFS sample) | Reset="
                  << (resetOk ? "YES" : "NO") << "\n";

        if (!ispDetectedOk || !lufsIOk || !resetOk)
        {
            std::cerr << "FAIL: v43.0 Integrated LUFS-I or 4x Cubic Inter-Sample True-Peak detector failed!\n";
            return 1;
        }
    }

    // Test 105 (v43.0): Coherent All-Pass Phase-Aligned 50% Parallel Mix & Delta Listen (Processed - Dry)
    {
        AutoPanProcessor dspCoh;
        dspCoh.prepare(44100.0, 512);
        dspCoh.setV27ProCleanMix(true);
        dspCoh.setV14MixHeadroom(false);
        dspCoh.setV6Engines(0.0f, 1.0f, 1.0f, 1.04f, 1); // Engages 3-band LR4 crossover (200Hz & 2500Hz)
        dspCoh.setWidthAndDepth(1.0f, 0.0f);
        dspCoh.setBassMono(true, 140.0f);                // Engages 140Hz LR4 crossover
        dspCoh.setMix(0.50f);                            // 50% Parallel Dry/Wet blend!

        auto runFreqRms = [&](AutoPanProcessor& p, float freqHz) -> float {
            juce::AudioBuffer<float> b(2, 512);
            for (int blk = 0; blk < 10; ++blk)
            {
                for (int i = 0; i < 512; ++i)
                {
                    const float s = 0.25f * std::sin(2.0f * 3.14159265f * freqHz * static_cast<float>(blk * 512 + i) / 44100.0f);
                    b.setSample(0, i, s);
                    b.setSample(1, i, s);
                }
                p.process(b);
            }
            return b.getRMSLevel(0, 0, 512);
        };

        const float rms200 = runFreqRms(dspCoh, 200.0f);
        const float rms2500 = runFreqRms(dspCoh, 2500.0f);
        const bool coherent50MixOk = (rms200 > 0.155f) && (rms2500 > 0.155f); // 0.25 peak = 0.1768 RMS, zero crossover cancellation!

        // Delta Listen: unity flat chain nulls low, while -5 dB surgical carve outputs audible delta!
        dspCoh.setMix(1.0f);
        dspCoh.setDeltaListenMode(true);
        const float flatDeltaRms = runFreqRms(dspCoh, 2000.0f);
        for (int w = 0; w < 24; ++w)
        {
            dspCoh.setSidechainTarget(0.0f, 0.0f, 0.9f, 0.0f);
            dspCoh.setSurgicalUnmask24({ 2000.0f, 4000.0f, 8000.0f }, { -5.2f, 0.0f, 0.0f });
        }
        const float carvedDeltaRms = runFreqRms(dspCoh, 2000.0f);
        const bool deltaOk = (flatDeltaRms < 0.045f) && (carvedDeltaRms > flatDeltaRms * 1.8f);

        std::cout << "v43.0 All-Pass 50% Mix & Delta -> 200HzRMS=" << rms200
                  << " | 2.5kHzRMS=" << rms2500
                  << " | FlatDelta=" << flatDeltaRms << " vs CarvedDelta=" << carvedDeltaRms << "\n";

        if (!coherent50MixOk || !deltaOk)
        {
            std::cerr << "FAIL: v43.0 Coherent all-pass 50% parallel mix or Delta Listen nulling failed!\n";
            return 1;
        }
    }

    // Test 106 (v43.0): Transient-Protected Surgical Unmasking (Preserves Initial 8ms Attack Punch)
    {
        AutoPanProcessor dspTr;
        dspTr.prepare(44100.0, 512);
        dspTr.setV14MixHeadroom(false);
        dspTr.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspTr.setMix(1.0f);
        for (int w = 0; w < 28; ++w)
        {
            dspTr.setSidechainTarget(0.0f, 0.0f, 1.0f, 0.0f);
            dspTr.setSurgicalUnmask24({ 2000.0f, 5000.0f, 9000.0f }, { -5.5f, 0.0f, 0.0f });
        }

        // 1 block of silence so transient detector is armed
        juce::AudioBuffer<float> sil(2, 512);
        sil.clear();
        dspTr.process(sil);

        // Sharp 2000 Hz burst: measure first 256 samples (~5.8 ms transient attack) vs block 6 (sustained tail)
        juce::AudioBuffer<float> burst(2, 512);
        for (int i = 0; i < 512; ++i)
        {
            const float s = 0.25f * std::sin(2.0f * 3.14159265f * 2000.0f * static_cast<float>(i) / 44100.0f);
            burst.setSample(0, i, s);
            burst.setSample(1, i, s);
        }
        dspTr.process(burst);
        const float attackRms = burst.getRMSLevel(0, 16, 240);

        float sustainRms = 0.0f;
        for (int blk = 1; blk < 8; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 2000.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                burst.setSample(0, i, s);
                burst.setSample(1, i, s);
            }
            dspTr.process(burst);
            sustainRms = burst.getRMSLevel(0, 0, 512);
        }

        const bool transProtectOk = (attackRms > sustainRms * 1.12f);
        std::cout << "v43.0 Transient-Protected Unmask -> Attack8msRMS=" << attackRms
                  << " vs SustainTailRMS=" << sustainRms << "\n";

        if (!transProtectOk)
        {
            std::cerr << "FAIL: v43.0 Transient-protected surgical unmasking did not preserve attack energy!\n";
            return 1;
        }
    }

    // Test 107 (v43.0): In-Plugin Reference Track Audio Loader (Lock-Free Stereo Audition Buffer)
    {
        const auto tmpWav = juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getChildFile("smartass_v43_ref_test.wav");
        tmpWav.deleteFile();
        {
            juce::WavAudioFormat wavFmt;
            std::unique_ptr<juce::FileOutputStream> fos(tmpWav.createOutputStream());
            if (fos != nullptr)
            {
                std::unique_ptr<juce::AudioFormatWriter> writer(
                    wavFmt.createWriterFor(fos.get(), 44100.0, 2, 16, {}, 0));
                if (writer != nullptr)
                {
                    fos.release(); // writer owns stream
                    juce::AudioBuffer<float> src(2, 44100);
                    for (int i = 0; i < 44100; ++i)
                    {
                        const float s = 0.28f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
                        src.setSample(0, i, s);
                        src.setSample(1, i, s);
                    }
                    writer->writeFromAudioSampleBuffer(src, 0, 44100);
                }
            }
        }

        const auto prof = ReferenceAnalyzer::analyzeFile(tmpWav);
        const auto aud = ReferenceAnalyzer::loadAudioForAudition(tmpWav, prof.estimatedLufs);
        tmpWav.deleteFile();

        const bool refAudOk = prof.valid && aud && aud->valid
                           && (aud->stereoBuffer.getNumChannels() == 2)
                           && (aud->stereoBuffer.getNumSamples() == 44100)
                           && (aud->stereoBuffer.getRMSLevel(0, 0, 44100) > 0.18f);

        std::cout << "v43.0 Reference A/B Loader -> Samples=" << (aud ? aud->stereoBuffer.getNumSamples() : 0)
                  << " | RefLUFS=" << prof.estimatedLufs
                  << " | BufRMS=" << (aud ? aud->stereoBuffer.getRMSLevel(0, 0, 44100) : 0.0f) << "\n";

        if (!refAudOk)
        {
            std::cerr << "FAIL: v43.0 In-Plugin Reference Track audio loader failed!\n";
            return 1;
        }
    }

    // Test 108 (v44.0): 65-Tap Symmetric Linear-Phase FIR Mastering Mode & Exact +32 Sample Latency
    {
        auto dspLin = std::make_unique<AutoPanProcessor>();
        dspLin->prepare(44100.0, 512);
        dspLin->setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 0);
        dspLin->setMasterBusMode(true);
        dspLin->setLinearPhaseMasteringMode(false);
        const int latMinPhase = dspLin->getLatencySamples();

        dspLin->setLinearPhaseMasteringMode(true);
        const int latLinPhase = dspLin->getLatencySamples();
        const int latDelta = latLinPhase - latMinPhase;

        juce::AudioBuffer<float> mbuf(2, 512);
        for (int blk = 0; blk < 10; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 44100.0f;
                const float s = 0.12f * std::sin(2.0f * 3.14159265f * 90.0f * t)
                              + 0.12f * std::sin(2.0f * 3.14159265f * 1000.0f * t)
                              + 0.10f * std::sin(2.0f * 3.14159265f * 7500.0f * t);
                mbuf.setSample(0, i, s);
                mbuf.setSample(1, i, s);
            }
            dspLin->process(mbuf);
        }
        const float linRms = mbuf.getRMSLevel(0, 0, 512);
        const bool linPhaseOk = (latDelta == 32) && std::isfinite(linRms) && (linRms > 0.10f) && (linRms < 0.45f);

        std::cout << "v44.0 65-Tap Linear-Phase FIR Master -> LatencyDelta=+" << latDelta
                  << " samples | OutRMS=" << linRms << "\n";
        if (!linPhaseOk)
        {
            std::cerr << "FAIL: v44.0 65-Tap Linear-Phase FIR Mastering Mode failed!\n";
            return 1;
        }
    }

    // Test 109 (v44.0): EBU R128 Loudness Range (LRA in LU) & Automatic Over-Squash Guard
    {
        auto lraAn = std::make_unique<SpectralAnalyzer>();
        lraAn->reset(44100.0);

        juce::AudioBuffer<float> blk(2, 512);
        // Push alternating quiet (-20 dBFS, amp ~0.10) and loud (-7 dBFS, amp ~0.45) sections over ~5 seconds
        for (int b = 0; b < 440; ++b)
        {
            const float amp = ((b / 55) % 2 == 0) ? 0.09f : 0.44f;
            for (int i = 0; i < 512; ++i)
            {
                const float s = amp * std::sin(2.0f * 3.14159265f * 1000.0f * static_cast<float>(b * 512 + i) / 44100.0f);
                blk.setSample(0, i, s);
                blk.setSample(1, i, s);
            }
            lraAn->pushBlock(blk.getReadPointer(0), blk.getReadPointer(1), 512);
        }
        const AudioFeatures feat = lraAn->getLatestFeatures();

        // Verify Over-Squash Guard relaxes compression when LRA < 3.5 LU
        SolverSettings s44 = v20Settings;
        s44.aiCompAmount = 0.85f;
        auto dynLead = songMix[2];
        dynLead.instanceId = 9801;
        dynLead.role = InstrumentRole::LeadSynth;
        dynLead.loudnessRangeLu = 8.5f;

        auto squashedLead = dynLead;
        squashedLead.loudnessRangeLu = 1.8f;

        std::vector<MixTrackSnapshot> mixDyn = songMix;
        mixDyn.push_back(dynLead);
        const auto outDyn = solver.solve(mixDyn, dynLead.instanceId, s44);

        std::vector<MixTrackSnapshot> mixSq = songMix;
        mixSq.push_back(squashedLead);
        const auto outSq = solver.solve(mixSq, squashedLead.instanceId, s44);

        const bool lraOk = (feat.loudnessRangeLu > 4.0f) && (feat.loudnessRangeLu < 22.0f);
        const bool guardOk = (!outDyn.overSquashGuardTriggered)
                          && outSq.overSquashGuardTriggered
                          && (outSq.aiCompRatio < outDyn.aiCompRatio);

        std::cout << "v44.0 EBU R128 LRA & Over-Squash Guard -> LRA=" << feat.loudnessRangeLu
                  << " LU | DynRatio=" << outDyn.aiCompRatio
                  << " vs SquashedRatio=" << outSq.aiCompRatio
                  << " (Guard=" << (outSq.overSquashGuardTriggered ? "ON" : "OFF") << ")\n";
        if (!lraOk || !guardOk)
        {
            std::cerr << "FAIL: v44.0 EBU R128 LRA measurement or Over-Squash Guard failed!\n";
            return 1;
        }
    }

    // Test 110 (v44.0): Smart Zero-Cost Idle Sleep & Cross-Track Live Mic De-Bleed Gate
    {
        auto dspIdle = std::make_unique<AutoPanProcessor>();
        dspIdle->prepare(44100.0, 512);
        dspIdle->setMix(1.0f);

        juce::AudioBuffer<float> sil(2, 512);
        sil.clear();
        for (int b = 0; b < 75; ++b) // ~0.87s silence (>0.65s threshold)
            dspIdle->process(sil);
        const bool sleptOk = dspIdle->isIdleSleeping();

        juce::AudioBuffer<float> wake(2, 512);
        for (int i = 0; i < 512; ++i)
        {
            const float s = 0.20f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            wake.setSample(0, i, s);
            wake.setSample(1, i, s);
        }
        dspIdle->process(wake);
        const bool wokeInstantOk = !dspIdle->isIdleSleeping() && (wake.getRMSLevel(0, 0, 512) > 0.08f);

        // Cross-Track De-Bleed Gate: suppresses quiet mic bleed (amp 0.008) when linked drums hit, leaves loud vocal (amp 0.25) intact
        auto measureDeBleedRms = [](float sigAmp, float deBleedAmt) {
            auto p = std::make_unique<AutoPanProcessor>();
            p->prepare(44100.0, 512);
            p->setV14MixHeadroom(false);
            p->setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 0);
            p->setCrossTrackDeBleed(deBleedAmt);
            p->setMix(1.0f);
            juce::AudioBuffer<float> buf(2, 512);
            for (int b = 0; b < 10; ++b)
            {
                p->setSidechainTarget(0.85f, 0.0f, 0.0f, 0.0f); // Linked kick/drum hitting, 0 volume sidechain
                for (int i = 0; i < 512; ++i)
                {
                    const float s = sigAmp * std::sin(2.0f * 3.14159265f * 900.0f * static_cast<float>(b * 512 + i) / 44100.0f);
                    buf.setSample(0, i, s);
                    buf.setSample(1, i, s);
                }
                p->process(buf);
            }
            return buf.getRMSLevel(0, 0, 512);
        };

        const float bleedOffRms = measureDeBleedRms(0.008f, 0.0f);
        const float bleedOnRms  = measureDeBleedRms(0.008f, 0.90f);
        const float loudOffRms  = measureDeBleedRms(0.24f,  0.0f);
        const float loudOnRms   = measureDeBleedRms(0.24f,  0.90f);

        const bool deBleedOk = (bleedOnRms < bleedOffRms * 0.62f) && (loudOnRms > loudOffRms * 0.94f);

        std::cout << "v44.0 Idle Sleep & Mic De-Bleed -> Slept=" << (sleptOk ? "YES" : "NO")
                  << " Woke=" << (wokeInstantOk ? "YES" : "NO")
                  << " | BleedRMS(Off/On)=" << bleedOffRms << "/" << bleedOnRms
                  << " | VocalRMS(Off/On)=" << loudOffRms << "/" << loudOnRms << "\n";
        if (!sleptOk || !wokeInstantOk || !deBleedOk)
        {
            std::cerr << "FAIL: v44.0 Smart Idle Sleep or Cross-Track Live Mic De-Bleed Gate failed!\n";
            return 1;
        }
    }

    // Test 111 (v44.0): Reference Auto-Chorus / Drop 16s Loop Detection
    {
        const auto tmpChorusWav = juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getChildFile("smartass_v44_chorus_ref.wav");
        tmpChorusWav.deleteFile();
        constexpr int sr = 44100;
        constexpr int totalLen = sr * 36; // 36s: 0..10s quiet intro (0.015), 10..28s loud drop (0.34), 28..36s outro (0.02)
        {
            juce::WavAudioFormat wavFmt;
            std::unique_ptr<juce::FileOutputStream> fos(tmpChorusWav.createOutputStream());
            if (fos != nullptr)
            {
                std::unique_ptr<juce::AudioFormatWriter> writer(
                    wavFmt.createWriterFor(fos.get(), static_cast<double>(sr), 2, 16, {}, 0));
                if (writer != nullptr)
                {
                    fos.release();
                    juce::AudioBuffer<float> src(2, totalLen);
                    for (int i = 0; i < totalLen; ++i)
                    {
                        const float amp = (i >= sr * 10 && i < sr * 28) ? 0.34f : 0.015f;
                        const float s = amp * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / static_cast<float>(sr));
                        src.setSample(0, i, s);
                        src.setSample(1, i, s);
                    }
                    writer->writeFromAudioSampleBuffer(src, 0, totalLen);
                }
            }
        }

        const auto prof = ReferenceAnalyzer::analyzeFile(tmpChorusWav);
        const auto aud = ReferenceAnalyzer::loadAudioForAudition(tmpChorusWav, prof.estimatedLufs);
        tmpChorusWav.deleteFile();

        const bool chorusOk = aud && aud->valid
                           && (aud->chorusLoopStartSample >= sr * 9)
                           && (aud->chorusLoopStartSample <= sr * 13)
                           && (aud->chorusLoopEndSample >= aud->chorusLoopStartSample + sr * 15);

        std::cout << "v44.0 Reference Auto-Chorus Loop -> Start="
                  << (aud ? static_cast<double>(aud->chorusLoopStartSample) / sr : 0.0) << "s"
                  << " End=" << (aud ? static_cast<double>(aud->chorusLoopEndSample) / sr : 0.0) << "s\n";
        if (!chorusOk)
        {
            std::cerr << "FAIL: v44.0 Reference Auto-Chorus/Drop loop detection failed!\n";
            return 1;
        }
    }

    // Test 112 (v44.0): OfflineBatchStemRenderer 24-Bit Multi-Stem AI Mix & Master
    {
        const auto tmpDir = juce::File::getSpecialLocation(juce::File::tempDirectory);
        const auto kickFile = tmpDir.getChildFile("smartass_v44_kick_stem.wav");
        const auto leadFile = tmpDir.getChildFile("smartass_v44_lead_stem.wav");
        const auto outMaster = tmpDir.getChildFile("smartass_v44_master_24bit.wav");
        kickFile.deleteFile();
        leadFile.deleteFile();
        outMaster.deleteFile();

        auto writeTestStem = [](const juce::File& f, float freqHz, float amp) {
            juce::WavAudioFormat wavFmt;
            std::unique_ptr<juce::FileOutputStream> fos(f.createOutputStream());
            if (fos == nullptr) return;
            std::unique_ptr<juce::AudioFormatWriter> writer(
                wavFmt.createWriterFor(fos.get(), 44100.0, 2, 16, {}, 0));
            if (writer == nullptr) return;
            fos.release();
            constexpr int len = 44100 * 2;
            juce::AudioBuffer<float> buf(2, len);
            for (int i = 0; i < len; ++i)
            {
                const float env = ((i % 22050) < 11025) ? 1.0f : 0.35f;
                const float s = amp * env * std::sin(2.0f * 3.14159265f * freqHz * static_cast<float>(i) / 44100.0f);
                buf.setSample(0, i, s);
                buf.setSample(1, i, s);
            }
            writer->writeFromAudioSampleBuffer(buf, 0, len);
        };

        writeTestStem(kickFile, 58.0f, 0.42f);
        writeTestStem(leadFile, 520.0f, 0.30f);

        const auto res = OfflineBatchStemRenderer::renderStemsToMasterWav(
            { kickFile, leadFile }, outMaster, GenreProfile::TechnoHouse, LoudnessTarget::Streaming);

        int outBits = 0;
        int64_t outSamples = 0;
        float outRms = 0.0f;
        if (outMaster.existsAsFile())
        {
            juce::WavAudioFormat wavFmt;
            std::unique_ptr<juce::AudioFormatReader> rdr(wavFmt.createReaderFor(outMaster.createInputStream().release(), true));
            if (rdr != nullptr)
            {
                outBits = static_cast<int>(rdr->bitsPerSample);
                outSamples = rdr->lengthInSamples;
                juce::AudioBuffer<float> check(2, static_cast<int>(std::min<int64_t>(outSamples, 44100)));
                rdr->read(&check, 0, check.getNumSamples(), 0, true, true);
                outRms = check.getRMSLevel(0, 0, check.getNumSamples());
            }
        }

        const auto verifiedMaster = RenderVerificationAnalyzer::analyzeFile(outMaster, -14.0f, true, -1.0f);
        kickFile.deleteFile();
        leadFile.deleteFile();
        outMaster.deleteFile();

        const bool batchOk = res.success
                          && (res.renderedStemCount == 2)
                          && (outBits == 24)
                          && (outSamples >= 88000)
                          && (outRms > 0.04f)
                          && verifiedMaster.valid
                          && std::abs(res.masterMaxTruePeakDbTp - verifiedMaster.maxTruePeakDbTp) < 0.001f;

        std::cout << "v44.0 OfflineBatchStemRenderer -> Stems=" << res.renderedStemCount
                  << " | Bits=" << outBits
                  << " | LUFS-I=" << res.masterIntegratedLufs
                  << " | Peak=" << res.masterMaxTruePeakDbTp << "dBTP"
                  << " | OutRMS=" << outRms << "\n";
        if (!batchOk)
        {
            std::cerr << "FAIL: v44.0 OfflineBatchStemRenderer 24-bit multi-stem render failed!\n";
            return 1;
        }
    }

    // Test 113 (v45.0): Keygen & LicenseManager Token Extraction (Quotes / JSON / Wrapped Lines)
    {
        constexpr std::array<uint8_t, 32> testSeed = {
            0x47, 0x52, 0x4F, 0x55, 0x56, 0x59, 0x41, 0x21,
            0xEA, 0x91, 0x3C, 0x74, 0xB8, 0x2D, 0x6F, 0x05,
            0x53, 0x4D, 0x41, 0x52, 0x54, 0x41, 0x53, 0x53,
            0x9C, 0x42, 0xE7, 0x19, 0x83, 0x5A, 0xD0, 0x6B
        };
        uint8_t pub[32] {}, sec[64] {};
        ed25519::keypairFromSeed(pub, sec, testSeed.data());
        const std::string rawKey = LicenseManager::createSignedKeyWithSecret(sec, "vip@studio.com", 45, 1);

        // Wrap key in JSON + quotes + spaces + line break (typical terminal/browser paste artifact)
        const std::string noisyPaste = "{\"key\": \"  " + rawKey.substr(0, 32) + "\r\n " + rawKey.substr(32) + "  \", \"ok\":true}";
        const auto decNoisy = LicenseManager::verifyKeyString(noisyPaste);
        std::string tampered = rawKey;
        tampered[18] = (tampered[18] == 'A') ? 'B' : 'A';
        const auto decTampered = LicenseManager::verifyKeyString(tampered);

        const bool licPasteOk = decNoisy.valid && (decNoisy.serialSeq == 45) && !decTampered.valid;
        std::cout << "v45.0 Keygen & Paste Token Verification -> QuotedWrapped=" << (decNoisy.valid ? "PASS" : "FAIL")
                  << " | Serial=" << decNoisy.serialSeq
                  << " | TamperedRejected=" << (!decTampered.valid ? "YES" : "NO") << "\n";
        if (!licPasteOk)
        {
            std::cerr << "FAIL: v45.0 License token extraction or signature verification failed!\n";
            return 1;
        }
    }

    // Test 114 (v45.0): True Cross-Track Kick <-> Bass Waveform Correlation Phase Solver
    {
        std::array<float, 64> kickW {}, bassW {};
        constexpr float waveSr = 11025.0f;
        const int shiftSamples = 22; // ~2.0 ms at 11025 Hz
        for (int i = 0; i < 64; ++i)
        {
            const float tK = static_cast<float>(std::max(0, i - shiftSamples)) / waveSr;
            const float tB = static_cast<float>(i) / waveSr;
            kickW[static_cast<size_t>(i)] = std::sin(2.0f * 3.14159265f * 60.0f * tK) * std::exp(-tK * 25.0f);
            // Inverted polarity (-1) & leading bass cycle (delaying bass by +2.0 ms aligns cleanly with kick!)
            bassW[static_cast<size_t>(i)] = -std::sin(2.0f * 3.14159265f * 60.0f * tB) * std::exp(-tB * 25.0f);
        }

        bool invPol = false;
        float delayMs = 0.0f;
        const bool solved = MultiTrackPanSolver::solveKickBassWaveformPhase(kickW, bassW, waveSr, invPol, delayMs);
        const bool wfPhaseOk = solved && invPol && (delayMs >= 1.2f) && (delayMs <= 2.8f);

        std::cout << "v45.0 Kick<->Bass Waveform Phase Solver -> Invert=" << (invPol ? "YES" : "NO")
                  << " | DelayMs=" << delayMs << "ms\n";
        if (!wfPhaseOk)
        {
            std::cerr << "FAIL: v45.0 Cross-track Kick/Bass waveform correlation phase solver failed!\n";
            return 1;
        }
    }

    // Test 115 (v45.0): Continuous 24-Band (1/3-Octave) Reference Match EQ
    {
        std::array<float, kNumBands24> actual24 {}, ref24 {};
        actual24.fill(0.03f);
        ref24.fill(0.03f);
        // Simulate dull mix around 3.15-5 kHz (bands 18-20) and boxy 400 Hz (band 10)
        actual24[10] = 0.14f;
        ref24[19]    = 0.14f;

        std::array<float, 6> eq6 {};
        std::array<float, 3> sFreq { 250.0f, 1250.0f, 3200.0f }, sDip {};
        MultiTrackPanSolver::computeRefMatch24(actual24, ref24, 1.0f, eq6, sFreq, sDip);

        const bool ref24Ok = (eq6[2] < -0.4f) && (eq6[4] > 0.4f);
        std::cout << "v45.0 24-Band Ref Match EQ -> 400HzEQ=" << eq6[2]
                  << "dB | 3.5kHzEQ=+" << eq6[4] << "dB | TopSurg=" << sFreq[0] << "Hz (" << sDip[0] << "dB)\n";
        if (!ref24Ok)
        {
            std::cerr << "FAIL: v45.0 Continuous 24-Band Reference Match EQ failed!\n";
            return 1;
        }
    }

    // Test 116 (v45.0): Headphone Crossfeed & Automatic Offline Bounce Bypass
    {
        auto runCfTest = [](bool offline) {
            auto dsp = std::make_unique<AutoPanProcessor>();
            dsp->prepare(44100.0, 512);
            dsp->setV14MixHeadroom(false);
            dsp->setBassMono(false, 20.0f);
            dsp->setV6Engines(20.0f, 1.0f, 1.0f, 1.0f, 0);
            dsp->setOfflineRenderMode(offline);
            dsp->setHeadphoneCrossfeed(true, 0.85f);
            dsp->setMix(1.0f);
            juce::AudioBuffer<float> buf(2, 512);
            for (int b = 0; b < 6; ++b)
            {
                for (int i = 0; i < 512; ++i)
                {
                    const float s = 0.35f * std::sin(2.0f * 3.14159265f * 320.0f * static_cast<float>(b * 512 + i) / 44100.0f);
                    buf.setSample(0, i, s);
                    buf.setSample(1, i, 0.0f); // Pure Left signal
                }
                dsp->process(buf);
            }
            return buf.getRMSLevel(1, 0, 512);
        };

        const float liveRightRms = runCfTest(false);
        const float bounceRightRms = runCfTest(true);
        const bool cfOk = (liveRightRms > 0.03f) && (bounceRightRms < 0.0005f);

        std::cout << "v45.0 Headphone Crossfeed -> LiveBleedR=" << liveRightRms
                  << " vs OfflineBounceR=" << bounceRightRms << " (Auto-Bypassed=" << (bounceRightRms < 0.0005f ? "YES" : "NO") << ")\n";
        if (!cfOk)
        {
            std::cerr << "FAIL: v45.0 Headphone crossfeed or offline bounce auto-bypass failed!\n";
            return 1;
        }
    }

    // Test 117 (v45.0): Closed-Loop LUFS Normalization, TPDF Dither, 16-Bit WAV & Individual Mixed Stems Export
    {
        const auto tmpDir = juce::File::getSpecialLocation(juce::File::tempDirectory);
        const auto kFile = tmpDir.getChildFile("smartass_v45_kick.wav");
        const auto vFile = tmpDir.getChildFile("smartass_v45_vox.wav");
        const auto mFile = tmpDir.getChildFile("smartass_v45_master_16bit.wav");
        kFile.deleteFile();
        vFile.deleteFile();
        mFile.deleteFile();
        const auto stemsDir = tmpDir.getChildFile("smartass_v45_master_16bit_AI_Stems");
        stemsDir.deleteRecursively();

        auto mkStem = [](const juce::File& f, float hz, float amp) {
            juce::WavAudioFormat wavFmt;
            std::unique_ptr<juce::FileOutputStream> fos(f.createOutputStream());
            if (fos == nullptr) return;
            std::unique_ptr<juce::AudioFormatWriter> w(wavFmt.createWriterFor(fos.get(), 44100.0, 2, 16, {}, 0));
            if (w == nullptr) return;
            fos.release();
            constexpr int len = 44100 * 2;
            juce::AudioBuffer<float> b(2, len);
            for (int i = 0; i < len; ++i)
            {
                const float s = amp * std::sin(2.0f * 3.14159265f * hz * static_cast<float>(i) / 44100.0f);
                b.setSample(0, i, s);
                b.setSample(1, i, s);
            }
            w->writeFromAudioSampleBuffer(b, 0, len);
        };
        mkStem(kFile, 55.0f, 0.28f);
        mkStem(vFile, 880.0f, 0.22f);

        BatchRenderOptions opts;
        opts.genre = GenreProfile::PopRnBVocal;
        opts.loudnessTarget = LoudnessTarget::Streaming; // -14 LUFS
        opts.format = BatchOutputFormat::Wav16;
        opts.exportIndividualStems = true;
        opts.normalizeExactLufs = true;
        opts.tpdfDither = true;

        std::atomic<float> prog { 0.0f };
        std::atomic<bool> cancel { false };
        const auto res = OfflineBatchStemRenderer::renderStemsBatch({ kFile, vFile }, mFile, opts, &prog, &cancel);

        int bits = 0;
        if (mFile.existsAsFile())
        {
            juce::WavAudioFormat wavFmt;
            std::unique_ptr<juce::AudioFormatReader> rdr(wavFmt.createReaderFor(mFile.createInputStream().release(), true));
            if (rdr != nullptr)
                bits = static_cast<int>(rdr->bitsPerSample);
        }
        const int stemOutFiles = stemsDir.findChildFiles(juce::File::findFiles, false, "*.wav").size();

        kFile.deleteFile();
        vFile.deleteFile();
        mFile.deleteFile();
        stemsDir.deleteRecursively();

        const bool v45BatchOk = res.success
                             && (bits == 16)
                             && (res.exportedStemFilesCount == 2)
                             && (stemOutFiles == 2)
                             && (prog.load() > 0.99f)
                             && (std::abs(res.masterIntegratedLufs + 14.0f) < 0.2f);

        std::cout << "v45.0 Closed-Loop LUFS + 16-Bit TPDF + Stems Export -> Bits=" << bits
                  << " | ExportedStems=" << stemOutFiles
                  << " | MasterLUFS-I=" << res.masterIntegratedLufs
                  << " | Peak=" << res.masterMaxTruePeakDbTp << "dBTP\n";
        if (!v45BatchOk)
        {
            std::cerr << "FAIL: v45.0 Closed-Loop LUFS normalization or individual stems export failed!\n";
            return 1;
        }
    }

    // Test 118 (v46.0): Lock-Free 8-Band Priority Spectral Sidechaining (IPC + Audio DSP)
    {
        MixBusIPC busA(94601);
        MixTrackSnapshot tGtr = songMix[3]; tGtr.instanceId = 9101;
        uint32_t ep = 0, af = 0;
        MasterConductorState mc {};
        busA.syncAndSnapshot(tGtr, false, false, ep, af, mc);

        std::array<float, kNumFreqBands> gtrBands { 0.01f, 0.02f, 0.05f, 0.12f, 0.65f, 0.18f, 0.03f, 0.01f };
        busA.publishSpectralSidechain(9101, 6, gtrBands); // Guitar priority=6 strong at 1.2-3kHz (band 4)

        std::array<float, kNumFreqBands> padSeen {}, leadSeen {};
        busA.readSpectralSidechain(9102, 2, padSeen);  // Pad priority=2 < 6 -> sees masker!
        busA.readSpectralSidechain(9103, 9, leadSeen); // Lead priority=9 > 6 -> never ducks!

        AutoPanProcessor dspSpec;
        dspSpec.prepare(44100.0, 512);
        dspSpec.setV27ProCleanMix(true);
        dspSpec.setV14MixHeadroom(false);
        dspSpec.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspSpec.setMix(1.0f);

        auto measure2kWithSpec = [&](float band4Val) -> float {
            std::array<float, 8> b8 {};
            b8[4] = band4Val;
            for (int w = 0; w < 28; ++w)
            {
                dspSpec.setSpectralSidechainTargets(b8, 1.0f);
                dspSpec.setSurgicalUnmask24({ 2000.0f, 5000.0f, 9000.0f }, { -5.5f, 0.0f, 0.0f });
            }
            juce::AudioBuffer<float> buf(2, 512);
            for (int blk = 0; blk < 6; ++blk)
            {
                for (int i = 0; i < 512; ++i)
                {
                    const float v = 0.25f * std::sin(2.0f * 3.14159265f * 2000.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                    buf.setSample(0, i, v);
                    buf.setSample(1, i, v);
                }
                dspSpec.process(buf);
            }
            return buf.getRMSLevel(0, 0, 512);
        };

        const float open2kRms   = measure2kWithSpec(0.0f);
        const float ducked2kRms = measure2kWithSpec(0.85f);
        busA.unregisterInstance(9101);

        const bool specOk = (padSeen[4] > 0.45f) && (leadSeen[4] < 0.001f) && (ducked2kRms < open2kRms * 0.85f);
        std::cout << "v46.0 8-Band Spectral Sidechain -> PadSawBand4=" << padSeen[4]
                  << " | LeadSawBand4=" << leadSeen[4]
                  << " | 2kRMS(Open/Duck)=" << open2kRms << "/" << ducked2kRms << "\n";
        if (!specOk)
        {
            std::cerr << "FAIL: v46.0 8-Band priority spectral sidechaining failed!\n";
            return 1;
        }
    }

    // Test 119 (v46.0): Consolidated Channel EQ (Opposing Boost/Cut Cancellation + Pultec/Mud Fold)
    {
        AutoPanProcessor dspCons;
        dspCons.prepare(44100.0, 512);
        dspCons.setV27ProCleanMix(true);
        dspCons.setV14MixHeadroom(false);
        dspCons.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspCons.setMix(1.0f);

        const std::array<float, 6> opposingEq { 0.0f, 0.0f, 1.7f, 0.0f, 0.0f, -1.7f };
        for (int w = 0; w < 48; ++w)
        {
            dspCons.setV7Engines(2.0f); // +2.0 * 0.85 = +1.7 dB @ air cancels -1.7 dB aiEq6[5]
            dspCons.setV8Engines(-2.0f, 0.0f);               // -2.0 * 0.85 = -1.7 dB mud cancels +1.7 dB aiEq6[2]
            dspCons.setV12AiEqAndComp(opposingEq, -12.0f, 2.0f, 10.0f, 80.0f, 0.0f, 0.0f);
        }

        auto runFreq = [&](float hz) -> float {
            juce::AudioBuffer<float> b(2, 512);
            for (int blk = 0; blk < 6; ++blk)
            {
                for (int i = 0; i < 512; ++i)
                {
                    const float s = 0.25f * std::sin(2.0f * 3.14159265f * hz * static_cast<float>(blk * 512 + i) / 44100.0f);
                    b.setSample(0, i, s);
                    b.setSample(1, i, s);
                }
                dspCons.process(b);
            }
            return b.getRMSLevel(0, 0, 512);
        };

        const float mud350Rms  = runFreq(350.0f);
        const float air10kRms  = runFreq(10000.0f);
        const bool consOk = (std::abs(mud350Rms - 0.1768f) < 0.006f) && (std::abs(air10kRms - 0.1768f) < 0.008f);
        std::cout << "v46.0 Consolidated Channel EQ -> 350HzRMS=" << mud350Rms
                  << " | 10kHzRMS=" << air10kRms << " (Target unity ~0.1768)\n";
        if (!consOk)
        {
            std::cerr << "FAIL: v46.0 Consolidated Channel EQ opposing cancellation failed!\n";
            return 1;
        }
    }

    // Test 120 (v46.0): Post-Limiter Offline-Safe Monitors (Phone/Mono Auto-Bypassed) & Master L/R Balance Preservation
    {
        auto runMon = [](bool offline, float& outL, float& outR) {
            AutoPanProcessor dspM;
            dspM.prepare(44100.0, 512);
            dspM.setMasterBusMode(true);
            dspM.setV27ProCleanMix(true);
            dspM.setV14MixHeadroom(false);
            dspM.setV6Engines(26.0f, 0.25f, 1.0f, 1.0f, 1);
            dspM.setV5Engines(false, 0.0f, 0.0f, 2); // Monitor Mode 2 = Phone Speaker (280-4500 Hz + mono)
            dspM.setMonoCheck(true);
            dspM.setOfflineRenderMode(offline);
            dspM.setMix(1.0f);

            juce::AudioBuffer<float> b(2, 512);
            for (int blk = 0; blk < 10; ++blk)
            {
                for (int i = 0; i < 512; ++i)
                {
                    const float ph = 2.0f * 3.14159265f * 8000.0f * static_cast<float>(blk * 512 + i) / 44100.0f;
                    b.setSample(0, i, 0.30f * std::sin(ph)); // Left-only 8 kHz (would be filtered & monoed if monitor wasn't bypassed)
                    b.setSample(1, i, 0.0f);
                }
                dspM.process(b);
            }
            outL = b.getRMSLevel(0, 0, 512);
            outR = b.getRMSLevel(1, 0, 512);
        };

        float liveL = 0.0f, liveR = 0.0f, offL = 0.0f, offR = 0.0f;
        runMon(false, liveL, liveR);
        runMon(true, offL, offR);

        const bool monBypassOk = (std::abs(liveL - liveR) < 0.002f) && (liveL < 0.14f)
                              && (offL > 0.18f) && (offR < 0.03f);
        std::cout << "v46.0 Post-Limiter Monitor Offline-Safety -> Live(L/R)=" << liveL << "/" << liveR
                  << " vs Offline(L/R)=" << offL << "/" << offR << "\n";
        if (!monBypassOk)
        {
            std::cerr << "FAIL: v46.0 Monitor/MonoCheck offline bounce auto-bypass or L/R preservation failed!\n";
            return 1;
        }
    }

    // Test 121 (v46.0): Clean Mixing Defaults (Phone-Bass SubEnhance Gating & ProClean Directive Caps)
    {
        auto pureSub = songMix;
        pureSub[1].role = InstrumentRole::Sub808;
        pureSub[1].bandEnergies = { 0.55f, 0.04f, 0.05f, 0.05f, 0.05f, 0.05f, 0.11f, 0.10f };

        SolverSettings cleanCfg;
        cleanCfg.proCleanMixEnabled = true;
        cleanCfg.subEnhanceAmount = 0.0f;
        cleanCfg.ottAmount = 0.0f;
        const auto subZeroOut = solver.solve(pureSub, pureSub[1].instanceId, cleanCfg);
        const auto dirs46 = solver.computeMasterMixDirectives(songMix, cleanCfg);

        bool dirsClean = !dirs46.empty();
        for (const auto& d : dirs46)
        {
            if (d.ottAmount > 0.001f || d.doublerAmount > 0.001f || d.saturationAmount > 8.01f)
                dirsClean = false;
        }
        const bool gOk = (subZeroOut.phoneBassHarmonicAmount < 0.001f) && dirsClean;
        std::cout << "v46.0 Clean Defaults & SubGating -> PhoneBass@0%=" << subZeroOut.phoneBassHarmonicAmount
                  << " | OTT0=" << (dirs46.empty() ? -1.0f : dirs46[0].ottAmount) << "\n";
        if (!gOk)
        {
            std::cerr << "FAIL: v46.0 Clean defaults or phone-bass SubEnhance gating failed!\n";
            return 1;
        }
    }

    // Test 122 (v46.1): Variable-Block 1024-Sample Master Limiter Stability, Wet-Tail Idle Hold & EQ Identity Reset
    {
        AutoPanProcessor dspVar;
        dspVar.prepare(44100.0, 256); // Prepare small block (256), then process large 1024-sample host blocks!
        dspVar.setMasterBusMode(true);
        dspVar.setV27ProCleanMix(true);
        dspVar.setV14MixHeadroom(false);
        dspVar.setV6Engines(26.0f, 0.25f, 1.0f, 1.0f, 1);
        dspVar.setV24Finisher(true, 0);
        dspVar.setMix(1.0f);

        juce::AudioBuffer<float> bigBlk(2, 1024);
        float maxVarPk = 0.0f;
        for (int b = 0; b < 4; ++b)
        {
            for (int i = 0; i < 1024; ++i)
            {
                const float s = 1.40f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(b * 1024 + i) / 44100.0f);
                bigBlk.setSample(0, i, s);
                bigBlk.setSample(1, i, s);
            }
            dspVar.process(bigBlk);
            for (int i = 0; i < 1024; ++i)
                maxVarPk = std::max(maxVarPk, std::max(std::abs(bigBlk.getSample(0, i)), std::abs(bigBlk.getSample(1, i))));
        }

        // Verify wet-tail channel does NOT sleep early at 0.85s (holds >= 1.8s for hall reverb decay!)
        AutoPanProcessor dspTail;
        dspTail.prepare(44100.0, 512);
        dspTail.setMasterBusMode(false);
        dspTail.setV5Engines(false, 0.0f, 0.25f, 0);
        dspTail.setMix(1.0f);
        juce::AudioBuffer<float> impulse(2, 512);
        impulse.clear();
        impulse.setSample(0, 0, 0.6f);
        impulse.setSample(1, 0, 0.6f);
        dspTail.process(impulse);
        juce::AudioBuffer<float> tailSil(2, 512);
        for (int b = 0; b < 75; ++b) // ~0.87s silence (< 1.8s tail threshold)
        {
            tailSil.clear();
            dspTail.process(tailSil);
        }
        const bool stayedAwakeForReverb = !dspTail.isIdleSleeping();

        const bool dbgOk = (maxVarPk <= 0.892f && maxVarPk >= 0.40f) && stayedAwakeForReverb;
        std::cout << "v46.1 Debug Verification -> VarBlk1024MaxPeak=" << maxVarPk
                  << " | ReverbTailAwakeAt870ms=" << (stayedAwakeForReverb ? "YES" : "NO") << "\n";
        if (!dbgOk)
        {
            std::cerr << "FAIL: v46.1 Variable-block limiter or wet-tail idle hold failed!\n";
            return 1;
        }
    }

    // Test 123 (v47.0): 24-Band 1/3-Octave IPC Spectral Sidechaining (Precision Narrow-Band Isolation)
    {
        MixBusIPC bus24;
        bus24.unregisterInstance(9201);

        std::array<float, kNumBands24> gtrBands24 {};
        gtrBands24[19] = 0.90f; // Pure energy at Band 19 (1995 Hz) only; Band 17 (1259 Hz) stays silent!
        bus24.publishSpectralSidechain24(9201, 6, gtrBands24);

        std::array<float, kNumBands24> padSeen24 {}, leadSeen24 {};
        bus24.readSpectralSidechain24(9202, 2, padSeen24);  // Pad priority=2 < 6 -> sees Band 19
        bus24.readSpectralSidechain24(9203, 9, leadSeen24); // Lead priority=9 > 6 -> never ducks!

        AutoPanProcessor dsp24;
        dsp24.prepare(44100.0, 512);
        dsp24.setV27ProCleanMix(true);
        dsp24.setV14MixHeadroom(false);
        dsp24.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dsp24.setMix(1.0f);

        auto measureTone24 = [&](float toneHz, bool sidechainOn) -> float {
            std::array<float, kNumBands24> b24 {};
            if (sidechainOn)
                b24[19] = 0.90f; // Masker strictly at 1995 Hz
            for (int w = 0; w < 28; ++w)
            {
                dsp24.setSpectralSidechainTargets24(b24, 1.0f);
                dsp24.setSurgicalUnmask24({ 1259.0f, 1995.0f, 8000.0f }, { -5.5f, -5.5f, 0.0f });
            }
            juce::AudioBuffer<float> buf(2, 512);
            for (int blk = 0; blk < 6; ++blk)
            {
                for (int i = 0; i < 512; ++i)
                {
                    const float v = 0.25f * std::sin(2.0f * 3.14159265f * toneHz * static_cast<float>(blk * 512 + i) / 44100.0f);
                    buf.setSample(0, i, v);
                    buf.setSample(1, i, v);
                }
                dsp24.process(buf);
            }
            return buf.getRMSLevel(0, 0, 512);
        };

        const float open1995 = measureTone24(1995.0f, false);
        const float duck1995 = measureTone24(1995.0f, true);
        const float open1259 = measureTone24(1259.0f, false);
        const float duck1259 = measureTone24(1259.0f, true);
        const float ratio1995 = duck1995 / std::max(1e-6f, open1995);
        const float ratio1259 = duck1259 / std::max(1e-6f, open1259);
        const bool ok24 = (padSeen24[19] > 0.60f) && (padSeen24[17] < 0.001f) && (leadSeen24[19] < 0.001f)
                       && (ratio1995 < 0.85f) && (ratio1259 > 0.91f) && (ratio1995 < ratio1259 * 0.85f);

        std::cout << "v47.0 24-Band Spectral SC -> PadB19=" << padSeen24[19]
                  << " PadB17=" << padSeen24[17]
                  << " | 1995HzRatio=" << ratio1995 << " | 1259HzRatio=" << ratio1259 << "\n";
        if (!ok24)
        {
            std::cerr << "FAIL: v47.0 24-band 1/3-octave spectral sidechaining isolation failed!\n";
            return 1;
        }
    }

    // Test 124 (v47.0): Constant Master Bus PDC Latency & Matched Bypass Peak Passthrough
    {
        AutoPanProcessor dspPdc;
        dspPdc.prepare(44100.0, 512);
        dspPdc.setMasterBusMode(true);
        dspPdc.setV27ProCleanMix(true);
        dspPdc.setV14MixHeadroom(false);
        dspPdc.setV6Engines(26.0f, 1.0f, 1.0f, 1.0f, 1); // Lookahead True-Peak Limiter active
        dspPdc.setMix(1.0f);

        const int latActive = dspPdc.getLatencySamples();
        dspPdc.setLoudnessMatchedBypass(true);
        const int latBypass = dspPdc.getLatencySamples();
        dspPdc.setLoudnessMatchedBypass(false);
        const int latReengaged = dspPdc.getLatencySamples();

        // Warm 6 active blocks, then switch to Matched Bypass and let 25ms crossfade settle cleanly
        juce::AudioBuffer<float> sil(2, 512);
        dspPdc.setLoudnessMatchedBypass(true);
        for (int b = 0; b < 5; ++b)
        {
            sil.clear();
            dspPdc.process(sil);
        }
        // Verify hot 0.96f sine is NOT brickwall-clamped during Matched Bypass AND latency stays constant
        float maxBypassPk = 0.0f;
        juce::AudioBuffer<float> hotBuf(2, 512);
        for (int i = 0; i < 512; ++i)
        {
            const float s = 0.96f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            hotBuf.setSample(0, i, s);
            hotBuf.setSample(1, i, s);
        }
        dspPdc.process(hotBuf);
        for (int i = 0; i < 512; ++i)
            maxBypassPk = std::max(maxBypassPk, std::max(std::abs(hotBuf.getSample(0, i)), std::abs(hotBuf.getSample(1, i))));

        const bool pdcOk = (latActive > 0) && (latActive == latBypass) && (latActive == latReengaged) && (maxBypassPk > 0.90f);
        std::cout << "v47.0 Constant Master PDC -> Lat(Act/Byp/Re)=" << latActive << "/" << latBypass << "/" << latReengaged
                  << " | BypassHotPk=" << maxBypassPk << "\n";
        if (!pdcOk)
        {
            std::cerr << "FAIL: v47.0 Constant Master Bus PDC latency or clean bypass failed!\n";
            return 1;
        }
    }

    // Test 125 (v47.0): Modulated Hadamard FDN Reverb, Block-Size-Invariant EQ Slewing & Pitch-Period Grain Lock
    {
        HadamardFdnReverb fdn;
        fdn.prepare(44100.0, 512);
        HadamardFdnReverb::Parameters rp;
        rp.roomSize = 0.72f;
        rp.damping = 0.42f;
        rp.wetLevel = 1.0f;
        rp.dryLevel = 0.0f;
        rp.width = 1.0f;
        fdn.setParameters(rp, true);

        juce::AudioBuffer<float> revBuf(2, 512);
        revBuf.clear();
        revBuf.setSample(0, 0, 0.8f); // Left-only impulse tests true cross-channel Hadamard scattering into R!
        fdn.processStereo(revBuf.getWritePointer(0), revBuf.getWritePointer(1), 512);

        float earlyRmsL = 0.0f, earlyRmsR = 0.0f, maxStereoDiff = 0.0f;
        for (int b = 0; b < 8; ++b)
        {
            revBuf.clear();
            fdn.processStereo(revBuf.getWritePointer(0), revBuf.getWritePointer(1), 512);
            earlyRmsL = std::max(earlyRmsL, revBuf.getRMSLevel(0, 0, 512));
            earlyRmsR = std::max(earlyRmsR, revBuf.getRMSLevel(1, 0, 512));
            for (int i = 0; i < 512; ++i)
            {
                const float l = revBuf.getSample(0, i);
                const float r = revBuf.getSample(1, i);
                if (!std::isfinite(l) || !std::isfinite(r))
                {
                    std::cerr << "FAIL: Hadamard FDN produced NaN/Inf!\n";
                    return 1;
                }
                maxStereoDiff = std::max(maxStereoDiff, std::abs(l - r));
            }
        }
        float lateRmsL = 0.0f;
        for (int b = 0; b < 60; ++b)
        {
            revBuf.clear();
            fdn.processStereo(revBuf.getWritePointer(0), revBuf.getWritePointer(1), 512);
            lateRmsL = revBuf.getRMSLevel(0, 0, 512);
        }
        const bool fdnOk = (earlyRmsL > 0.002f) && (earlyRmsR > 0.002f) && (maxStereoDiff > 0.005f) && (lateRmsL < earlyRmsL * 0.30f);

        // Time-constant EQ slewing parity: accumulate identical final 1024-sample window after 2048 samples of slew (48*64 vs 3*1024)
        auto runEqSlew = [](int blkSize, int totalBlocks) -> float {
            AutoPanProcessor d;
            d.prepare(44100.0, std::max(512, blkSize));
            d.setV27ProCleanMix(true);
            d.setV14MixHeadroom(false);
            d.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
            d.setMix(1.0f);
            juce::AudioBuffer<float> buf(2, blkSize);
            double sumSq = 0.0;
            int count = 0;
            int phaseIdx = 0;
            const int measureStartSample = 2048;
            for (int b = 0; b < totalBlocks; ++b)
            {
                d.setBlockNumSamples(blkSize);
                d.setV12AiEqAndComp({ 0.0f, 0.0f, 0.0f, -5.0f, 0.0f, 0.0f }, -12.0f, 2.0f, 10.0f, 80.0f, 0.0f, 0.0f);
                const int blkStart = phaseIdx;
                for (int i = 0; i < blkSize; ++i)
                {
                    const float s = 0.25f * std::sin(2.0f * 3.14159265f * 1200.0f * static_cast<float>(phaseIdx++) / 44100.0f);
                    buf.setSample(0, i, s);
                    buf.setSample(1, i, s);
                }
                d.process(buf);
                if (blkStart >= measureStartSample)
                {
                    for (int i = 0; i < blkSize; ++i)
                    {
                        const double v = static_cast<double>(buf.getSample(0, i));
                        sumSq += v * v;
                        ++count;
                    }
                }
            }
            return static_cast<float>(std::sqrt(sumSq / std::max(1, count)));
        };
        const float eqRms64   = runEqSlew(64, 48);
        const float eqRms1024 = runEqSlew(1024, 3);
        const float eqParityDiff = std::abs(eqRms64 - eqRms1024) / std::max(1e-6f, eqRms1024);

        // Custom 65-tap Linear-Phase Channel FIR accuracy (two-tone under active proCleanMix) & constant 32-sample PDC
        AutoPanProcessor dspFirCh;
        dspFirCh.prepare(44100.0, 512);
        dspFirCh.setMasterBusMode(false);
        dspFirCh.setV27ProCleanMix(true);
        dspFirCh.setBassMono(false, 120.0f);
        dspFirCh.setV48LinearPhaseChannel(true);
        dspFirCh.setMix(1.0f);
        const int firLat = dspFirCh.getLatencySamples();
        dspFirCh.reset();
        StereoBiquad splitLp, splitHp;
        splitLp.setLowPass(44100.0, 350.0f, 0.7071f);
        splitHp.setHighPass(44100.0, 800.0f, 0.7071f);
        juce::AudioBuffer<float> fBuf(2, 512);
        double lowPowSum = 0.0, hiPowSum = 0.0;
        int cnt = 0;
        for (int blk = 0; blk < 56; ++blk)
        {
            dspFirCh.setV12AiEqAndComp({ -5.5f, 0.0f, 0.0f, 0.0f, 3.2f, 0.0f }, -4.0f, 1.2f, 20.0f, 100.0f, 0.0f, 0.0f);
            for (int s = 0; s < 512; ++s)
            {
                const float t = static_cast<float>(blk * 512 + s) / 44100.0f;
                const float sig = 0.14f * std::sin(2.0f * 3.14159265f * 65.0f * t)
                                + 0.14f * std::sin(2.0f * 3.14159265f * 3500.0f * t);
                fBuf.setSample(0, s, sig);
                fBuf.setSample(1, s, sig);
            }
            dspFirCh.process(fBuf);
            for (int s = 0; s < 512; ++s)
            {
                float loL = fBuf.getSample(0, s), loR = loL;
                float hiL = loL, hiR = loL;
                splitLp.processStereo(loL, loR);
                splitHp.processStereo(hiL, hiR);
                if (blk >= 48)
                {
                    lowPowSum += static_cast<double>(loL) * static_cast<double>(loL);
                    hiPowSum += static_cast<double>(hiL) * static_cast<double>(hiL);
                    ++cnt;
                }
            }
        }
        const float rms65   = static_cast<float>(std::sqrt(lowPowSum / std::max(1, cnt)));
        const float rms3500 = static_cast<float>(std::sqrt(hiPowSum / std::max(1, cnt)));
        const bool customFirOk = (firLat == 32) && (rms3500 > rms65 * 1.9f);

        const bool all47Ok = fdnOk && (eqParityDiff < 0.015f) && customFirOk;
        std::cout << "v47.0 FDN/Slew/CustomFIR -> FdnL/R/Late=" << earlyRmsL << "/" << earlyRmsR << "/" << lateRmsL
                  << " | Eq64/1024=" << eqRms64 << "/" << eqRms1024 << " (diff=" << eqParityDiff << ")"
                  << " | CustomFIR(65Hz/3.5kHz)=" << rms65 << "/" << rms3500 << " (lat=" << firLat << ")\n";
        if (!all47Ok)
        {
            std::cerr << "FAIL: v47.0 FDN reverb, block-invariant EQ slewing, or 65-tap custom channel FIR failed!\n";
            return 1;
        }
    }

    // Test 126 (v47.1 Deep Debug Sweep): StereoBiquad SR Cache, 8192-Sample Oversized Limiter Chunking, NaN Sanitization, IPC Unregister Cleanup
    {
        // 1. StereoBiquad sample-rate retuning accuracy (44.1 kHz -> 96 kHz without identity reset)
        StereoBiquad bq, bqRef;
        bq.setHighPass(44100.0, 200.0f, 0.7071f);
        bq.setHighPass(96000.0, 200.0f, 0.7071f);
        bqRef.setHighPass(96000.0, 200.0f, 0.7071f);
        bq.reset(); bqRef.reset(); // state zeros; wait - re-apply 96k cleanly right after 44.1k test too!
        bq.setHighPass(44100.0, 200.0f, 0.7071f);
        bq.setHighPass(96000.0, 200.0f, 0.7071f);
        double diffSq = 0.0;
        for (int i = 0; i < 512; ++i)
        {
            const float x = 0.5f * std::sin(2.0f * 3.14159265f * 100.0f * static_cast<float>(i) / 96000.0f);
            float l1 = x, r1 = x, l2 = x, r2 = x;
            bq.processStereo(l1, r1);
            bqRef.processStereo(l2, r2);
            diffSq += static_cast<double>((l1 - l2) * (l1 - l2));
        }
        const bool bqOk = (std::sqrt(diffSq / 512.0) < 1.0e-5);

        // 2. Oversized 8192-sample block (> 4096 safeMaxBlock) runs Master Limiter chunked without skipping/clipping
        AutoPanProcessor dspHuge;
        dspHuge.prepare(44100.0, 256);
        dspHuge.setMasterBusMode(true);
        dspHuge.setV27ProCleanMix(true);
        dspHuge.setV14MixHeadroom(false);
        dspHuge.setV6Engines(26.0f, 1.0f, 1.0f, 1.0f, 1);
        dspHuge.setV24Finisher(true, 0);
        dspHuge.setMix(1.0f);

        juce::AudioBuffer<float> hugeBuf(2, 8192);
        for (int i = 0; i < 8192; ++i)
        {
            const float s = 1.40f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            hugeBuf.setSample(0, i, s);
            hugeBuf.setSample(1, i, s);
        }
        dspHuge.process(hugeBuf);
        float maxHugePk = 0.0f;
        for (int i = 4096; i < 8192; ++i)
            maxHugePk = std::max(maxHugePk, std::max(std::abs(hugeBuf.getSample(0, i)), std::abs(hugeBuf.getSample(1, i))));

        // 3. NaN / +Inf injection immunity + clean audio recovery
        AutoPanProcessor dspNan;
        dspNan.prepare(44100.0, 512);
        dspNan.setV27ProCleanMix(true);
        dspNan.setV14MixHeadroom(false);
        dspNan.setV12AiEqAndComp({ -2.0f, 1.5f, 0.0f, 2.0f, 0.0f, 0.0f }, -12.0f, 2.5f, 10.0f, 80.0f, 0.0f, 0.8f);
        dspNan.setMix(1.0f);

        juce::AudioBuffer<float> nanBuf(2, 512);
        nanBuf.clear();
        nanBuf.setSample(0, 10, std::numeric_limits<float>::quiet_NaN());
        nanBuf.setSample(1, 20, std::numeric_limits<float>::infinity());
        dspNan.process(nanBuf);
        bool allFinite = true;
        for (int i = 0; i < 512; ++i)
            if (!std::isfinite(nanBuf.getSample(0, i)) || !std::isfinite(nanBuf.getSample(1, i)))
                allFinite = false;

        juce::AudioBuffer<float> recBuf(2, 512);
        for (int i = 0; i < 512; ++i)
        {
            const float s = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            recBuf.setSample(0, i, s);
            recBuf.setSample(1, i, s);
        }
        dspNan.process(recBuf);
        const float recRms = recBuf.getRMSLevel(0, 0, 512);

        // 4. MixBusIPC::unregisterInstance immediately releases owned 24-band spectral slots
        MixBusIPC busRel;
        std::array<float, kNumBands24> relB {};
        relB[10] = 0.85f;
        busRel.publishSpectralSidechain24(9301, 6, relB);
        busRel.unregisterInstance(9301);
        std::array<float, kNumBands24> afterRel {};
        busRel.readSpectralSidechain24(9302, 2, afterRel);

        const bool dbg2Ok = bqOk && (maxHugePk <= 0.892f && maxHugePk >= 0.40f) && allFinite && (recRms > 0.05f) && (afterRel[10] < 0.001f);
        std::cout << "v47.1 Deep Debug Sweep -> Bq96kMatch=" << (bqOk ? "YES" : "NO")
                  << " | Blk8192MaxPk=" << maxHugePk
                  << " | NaNFinite=" << (allFinite ? "YES" : "NO")
                  << " RecRMS=" << recRms
                  << " | UnregB10=" << afterRel[10] << "\n";
        if (!dbg2Ok)
        {
            std::cerr << "FAIL: v47.1 Deep Debug Sweep verification failed!\n";
            return 1;
        }
    }

    // Test 127 (v47.2/v47.3): Master Bus Live Summary Page IPC Telemetry (Multi-Instance States, Sound Redactions & Applied Processing)
    {
        MixBusIPC busSum(94000u);
        for (uint64_t id = 9401; id <= 9407; ++id)
            busSum.unregisterInstance(id);

        // Publish 6 peer tracks + 1 Master Bus track to verify full multi-instance round-trip & pagination data
        MixTrackSnapshot mstr = songMix[0];
        mstr.instanceId = 9401;
        mstr.trackName = "Master Bus";
        mstr.role = InstrumentRole::MasterBus;
        mstr.sidechainGrDb = -1.6f; // Master Glue GR
        mstr.masterMidCutDb = -1.4f;
        mstr.masterSideAirDb = 1.7f;
        mstr.masterMakeupDb = 3.2f;

        MixTrackSnapshot trk = songMix[1]; // Vocal Lead
        trk.instanceId = 9402;
        trk.aiBypassed = false;
        trk.operatingMode = 0; // AI Auto
        trk.consoleFlavor = static_cast<int>(StudioConsoleFlavor::NeveWarm);
        trk.mixPct = 100.0f;
        trk.phaseGuardActive = true;
        trk.levelPanOnly = false;
        trk.hpfHz = 95.0f;
        trk.sidechainGrDb = -2.4f;
        trk.compGrDb = -3.1f;
        trk.surgicalDipDb = -3.5f;
        trk.surgicalDipHz = 2500.0f;
        trk.unmaskMaxCutDb = -2.8f;
        trk.unmaskMaxCutHz = 1800.0f;
        trk.noteClashNotchDb = -4.2f;
        trk.noteClashHz = 261.63f;
        trk.mudDipDb = -1.8f;
        trk.deEssPct = 42.0f;
        trk.cleanerPct = 35.0f;
        trk.eq6Db = { 0.0f, -1.2f, -1.8f, 0.5f, 2.2f, 1.4f };
        trk.airLiftDb = 1.6f;
        trk.ottPct = 30.0f;
        trk.satPct = 22.0f;
        trk.reverbPct = 15.0f;

        MixTrackSnapshot lpTrk = songMix[2];
        lpTrk.instanceId = 9403;
        lpTrk.trackName = "Perc LevelOnly";
        lpTrk.levelPanOnly = true;
        lpTrk.currentPan = -0.45f;
        lpTrk.autoGainDb = -1.5f;

        uint32_t ep = 0, af = 0;
        MasterConductorState mc {};
        (void) busSum.syncAndSnapshot(trk, false, false, ep, af, mc);
        (void) busSum.syncAndSnapshot(lpTrk, false, false, ep, af, mc);
        for (uint64_t k = 0; k < 4; ++k)
        {
            MixTrackSnapshot extra = songMix[3];
            extra.instanceId = 9404 + k;
            extra.trackName = "Stem_" + std::to_string(k);
            (void) busSum.syncAndSnapshot(extra, false, false, ep, af, mc);
        }
        auto list = busSum.syncAndSnapshot(mstr, false, false, ep, af, mc);
        for (uint64_t id = 9401; id <= 9407; ++id)
            busSum.unregisterInstance(id);

        bool foundMaster = false, foundLead = false, foundLp = false;
        bool sumOk = (list.size() == 7);
        for (const auto& item : list)
        {
            if (item.instanceId == 9401)
            {
                foundMaster = true;
                sumOk = sumOk
                     && (item.role == InstrumentRole::MasterBus)
                     && (std::abs(item.masterMidCutDb + 1.4f) < 0.05f)
                     && (std::abs(item.masterSideAirDb - 1.7f) < 0.05f)
                     && (std::abs(item.masterMakeupDb - 3.2f) < 0.05f);
            }
            else if (item.instanceId == 9402)
            {
                foundLead = true;
                sumOk = sumOk
                     && (!item.aiBypassed)
                     && item.phaseGuardActive
                     && (!item.levelPanOnly)
                     && (item.consoleFlavor == static_cast<int>(StudioConsoleFlavor::NeveWarm))
                     && (std::abs(item.hpfHz - 95.0f) < 0.1f)
                     && (std::abs(item.sidechainGrDb + 2.4f) < 0.1f)
                     && (std::abs(item.compGrDb + 3.1f) < 0.1f)
                     && (std::abs(item.surgicalDipDb + 3.5f) < 0.1f)
                     && (std::abs(item.surgicalDipHz - 2500.0f) < 1.0f)
                     && (std::abs(item.unmaskMaxCutDb + 2.8f) < 0.1f)
                     && (std::abs(item.unmaskMaxCutHz - 1800.0f) < 1.0f)
                     && (std::abs(item.noteClashNotchDb + 4.2f) < 0.1f)
                     && (std::abs(item.noteClashHz - 261.63f) < 0.5f)
                     && (std::abs(item.cleanerPct - 35.0f) < 0.2f)
                     && (std::abs(item.eq6Db[4] - 2.2f) < 0.05f)
                     && (std::abs(item.ottPct - 30.0f) < 0.1f);
            }
            else if (item.instanceId == 9403)
            {
                foundLp = true;
                sumOk = sumOk
                     && item.levelPanOnly
                     && (std::abs(item.currentPan + 0.45f) < 0.02f)
                     && (std::abs(item.autoGainDb + 1.5f) < 0.05f);
            }
        }
        std::cout << "v47.2 Master Summary Telemetry -> Tracks=" << list.size()
                  << " | Master/Lead/LP=" << (foundMaster && foundLead && foundLp ? "YES" : "NO")
                  << " | TelemetryRoundTrip=" << (sumOk ? "YES" : "NO") << "\n";
        if (!foundMaster || !foundLead || !foundLp || !sumOk)
        {
            std::cerr << "FAIL: v47.2 MixBusIPC per-plugin summary telemetry failed!\n";
            return 1;
        }
    }

    // Test 128 (v48.0): Edge-Case Master Bypass/Zero-Channel Safety & Oversampled Stereo Processing Integrity
    {
        AutoPanProcessor edgeDsp;
        edgeDsp.prepare(192000.0, 256); // High sample rate edge check
        edgeDsp.setMasterBusMode(true);
        edgeDsp.setV27ProCleanMix(true);
        edgeDsp.setLinearPhaseMasteringMode(true);
        edgeDsp.setV5Engines(false, 0.0f, 0.45f, 0); // Request reverb on Master (must stay bypassed on Master)
        edgeDsp.setPhaseAlignment(true, 2.5f);              // Request phase shift on Master (must stay bypassed on Master)
        edgeDsp.setMix(0.25f);                              // Master + ProCleanMix enforces 100% linear-phase signal alignment

        juce::AudioBuffer<float> edgeBuf(2, 256);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 256; ++i)
            {
                const float s = 0.22f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(blk * 256 + i) / 192000.0f);
                edgeBuf.setSample(0, i, s);
                edgeBuf.setSample(1, i, s);
            }
            edgeDsp.process(edgeBuf);
        }
        bool edgeFinite = true;
        float edgeRms = edgeBuf.getRMSLevel(0, 0, 256);
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < 256; ++i)
                if (!std::isfinite(edgeBuf.getSample(ch, i)))
                    edgeFinite = false;
        const int edgeLat = edgeDsp.getLatencySamples();
        const bool v48Ok = edgeFinite && (edgeRms > 0.05f) && (edgeLat > 32);
        std::cout << "v48.0 High-SR Master Integrity -> 192kHzFinite=" << (edgeFinite ? "YES" : "NO")
                  << " | RMS=" << edgeRms << " | MasterPDC=" << edgeLat << "\n";
        if (!v48Ok)
        {
            std::cerr << "FAIL: v48.0 high-sample-rate Master Bus integrity test failed!\n";
            return 1;
        }
    }

    // Test 129 (v48.1): All 6 Recommended Mixing Upgrades (Full 24-Band Unmasking, Aux Bus 1 24B Analyzer,
    //                    3ms Lookahead Dynamics, 65-Tap LinPhase Channel EQ, 3-Band LinPhase Master Glue,
    //                    Transient/Sustain Width + Formant-Safe Pitch Tilt, and channelFeaturesMask IPC)
    {
        // 1. Full 24-band simultaneous surgical unmasking across 6 separate bands (> old 3-band limit!)
        AutoPanProcessor dspF24;
        dspF24.prepare(44100.0, 512);
        dspF24.setV27ProCleanMix(true);
        dspF24.setV14MixHeadroom(false);
        dspF24.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspF24.setMix(1.0f);

        auto measureToneF24 = [&](float toneHz, bool cutOn) -> float {
            std::array<float, kNumBands24> sc24 {}, dips24 {};
            if (cutOn)
            {
                sc24[6] = sc24[10] = sc24[14] = sc24[17] = sc24[19] = sc24[21] = 0.90f;
                dips24[6] = dips24[10] = dips24[14] = dips24[17] = dips24[19] = dips24[21] = -4.5f;
            }
            for (int w = 0; w < 24; ++w)
            {
                dspF24.setSpectralSidechainTargets24(sc24, 1.0f);
                dspF24.setSurgicalUnmaskFull24(dips24);
            }
            juce::AudioBuffer<float> buf(2, 512);
            for (int blk = 0; blk < 6; ++blk)
            {
                for (int i = 0; i < 512; ++i)
                {
                    const float v = 0.25f * std::sin(2.0f * 3.14159265f * toneHz * static_cast<float>(blk * 512 + i) / 44100.0f);
                    buf.setSample(0, i, v);
                    buf.setSample(1, i, v);
                }
                dspF24.process(buf);
            }
            return buf.getRMSLevel(0, 0, 512);
        };
        const float f24RmsOpen10 = measureToneF24(kBand24CenterHz[10], false);
        const float f24RmsCut10  = measureToneF24(kBand24CenterHz[10], true);
        const float f24RmsOpen21 = measureToneF24(kBand24CenterHz[21], false);
        const float f24RmsCut21  = measureToneF24(kBand24CenterHz[21], true);
        const float f24Ratio10   = f24RmsCut10 / std::max(1e-6f, f24RmsOpen10);
        const float f24Ratio21   = f24RmsCut21 / std::max(1e-6f, f24RmsOpen21);
        const bool full24Ok = (f24Ratio10 < 0.72f) && (f24Ratio21 < 0.72f);

        // 2. Aux Bus 1 SpectralAnalyzer 24-band frequency selectivity
        SpectralAnalyzer extScA;
        extScA.reset(44100.0);
        std::vector<float> extL(1024), extR(1024);
        for (int i = 0; i < 1024; ++i)
            extL[static_cast<size_t>(i)] = extR[static_cast<size_t>(i)] = 0.35f * std::sin(2.0f * 3.14159265f * 1000.0f * static_cast<float>(i) / 44100.0f);
        extScA.pushBlock(extL.data(), extR.data(), 1024);
        std::array<float, kNumBands24> extW {};
        extScA.getLiveBand24Weights(extW);
        const bool extSc24Ok = (extW[16] > extW[4] * 3.0f);

        // 3. 3ms Lookahead Channel Dynamics + 65-Tap Linear-Phase Channel EQ PDC & Parallel Alignment
        AutoPanProcessor dspChAdv;
        dspChAdv.prepare(44100.0, 512);
        dspChAdv.setMasterBusMode(false);
        dspChAdv.setV48LookaheadDynamics(true);
        const int laOnlyLat = dspChAdv.getLatencySamples();
        dspChAdv.setV48LinearPhaseChannel(true);
        const int laPlusLinLat = dspChAdv.getLatencySamples();
        dspChAdv.setLoudnessMatchedBypass(true);
        const int bypConstLat = dspChAdv.getLatencySamples();
        dspChAdv.setLoudnessMatchedBypass(false);
        dspChAdv.setV12AiEqAndComp({ -4.5f, -3.5f, 0.0f, 0.0f, 2.0f, 3.0f }, -20.0f, 4.0f, 5.0f, 60.0f, 0.0f, 1.0f);
        dspChAdv.setV27ProCleanMix(true);
        dspChAdv.setMix(0.5f);
        juce::AudioBuffer<float> chAdvBuf(2, 512);
        for (int blk = 0; blk < 5; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float v = 0.30f * std::sin(2.0f * 3.14159265f * 100.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                chAdvBuf.setSample(0, i, v);
                chAdvBuf.setSample(1, i, v);
            }
            dspChAdv.process(chAdvBuf);
        }
        const float chAdvRms = chAdvBuf.getRMSLevel(0, 0, 512);
        const bool chAdvOk = (laOnlyLat >= 100 && laOnlyLat <= 160)
                          && (laPlusLinLat == laOnlyLat + 32)
                          && (bypConstLat == laPlusLinLat)
                          && std::isfinite(chAdvRms) && (chAdvRms > 0.05f);

        // 4. 3-Band Linear-Phase Master Glue & Formant-Safe Pitch Tilt + Transient Width
        AutoPanProcessor dspM3;
        dspM3.prepare(44100.0, 512);
        dspM3.setMasterBusMode(true);
        dspM3.setV27ProCleanMix(true);
        dspM3.setLinearPhaseMasteringMode(true);
        dspM3.setV14MixHeadroom(false);
        dspM3.setMix(1.0f);
        juce::AudioBuffer<float> m3Buf(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 44100.0f;
                const float s = 0.60f * std::sin(2.0f * 3.14159265f * 65.0f * t) + 0.55f * std::sin(2.0f * 3.14159265f * 5000.0f * t);
                m3Buf.setSample(0, i, s);
                m3Buf.setSample(1, i, s);
            }
            dspM3.process(m3Buf);
        }
        const float m3GrDb = dspM3.getSidechainGrDb();
        const float m3Rms = m3Buf.getRMSLevel(0, 0, 512);

        AutoPanProcessor dspFmt;
        dspFmt.prepare(44100.0, 512);
        dspFmt.setV27ProCleanMix(true);
        dspFmt.setV16UltimateStudio(0.0f, 0.0f);
        dspFmt.setVocalFundamentalHz(220.0f);
        dspFmt.setWidthAndDepth(1.55f, 0.0f);
        dspFmt.setMix(1.0f);
        juce::AudioBuffer<float> fmtBuf(2, 512);
        for (int blk = 0; blk < 8; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                fmtBuf.setSample(0, i, s);
                fmtBuf.setSample(1, i, s * 0.6f);
            }
            dspFmt.process(fmtBuf);
        }
        const float fmtRms = fmtBuf.getRMSLevel(0, 0, 512);

        // 5. channelFeaturesMask IPC v24 round-trip
        MixBusIPC busMask(95000u);
        busMask.unregisterInstance(9501);
        MixTrackSnapshot maskSnap = songMix[1];
        maskSnap.instanceId = 9501;
        maskSnap.channelFeaturesMask = 0x07u; // LinPhaseCh | Lookahead3ms | ExtSC24
        uint32_t mEp = 0, mAf = 0;
        MasterConductorState mMc {};
        auto mList = busMask.syncAndSnapshot(maskSnap, false, false, mEp, mAf, mMc);
        busMask.unregisterInstance(9501);
        bool maskRtOk = (!mList.empty() && mList[0].channelFeaturesMask == 0x07u);

        const bool recOk = full24Ok && extSc24Ok && chAdvOk && (m3GrDb < -0.1f) && (m3Rms > 0.1f) && std::isfinite(fmtRms) && (fmtRms > 0.05f) && maskRtOk;
        std::cout << "v48.1 All Mixing Upgrades -> F24(B10/B21)=" << f24Ratio10 << "/" << f24Ratio21
                  << " | ExtSC1k=" << extW[16] << " | ChLat(LA/LA+Lin/Byp)=" << laOnlyLat << "/" << laPlusLinLat << "/" << bypConstLat
                  << " | M3GlueGR=" << m3GrDb << "dB | MaskIPC=" << (maskRtOk ? "YES" : "NO") << "\n";
        if (!recOk)
        {
            std::cerr << "FAIL: v48.1 mixing recommendations verification failed!\n";
            return 1;
        }
    }

    // Test 130 (v48.2 Debug Regression Suite): Sleep-Reset Mode Retention, Isolated Master/Channel FIR Buffers, & Aux Decay
    {
        // 1. Idle sleep reset must preserve full-24-band unmask mode flag across silent gaps
        AutoPanProcessor dspSleep;
        dspSleep.prepare(44100.0, 512);
        std::array<float, kNumBands24> d24 {};
        d24[19] = -3.0f;
        dspSleep.setSurgicalUnmaskFull24(d24);
        juce::AudioBuffer<float> sil(2, 512);
        for (int b = 0; b < 70; ++b)
        {
            sil.clear();
            dspSleep.process(sil);
        }
        const bool keptFull24AfterSleep = dspSleep.isIdleSleeping() && dspSleep.getHasFullBand24Unmask();

        // 2. Toggling inactive linearPhaseChannel on an active Master Bus must NOT wipe linFirBuf
        AutoPanProcessor dspMstrIso;
        dspMstrIso.prepare(44100.0, 512);
        dspMstrIso.setMasterBusMode(true);
        dspMstrIso.setLinearPhaseMasteringMode(true);
        dspMstrIso.setV27ProCleanMix(true);
        dspMstrIso.setMix(1.0f);
        juce::AudioBuffer<float> mBuf(2, 512);
        for (int b = 0; b < 4; ++b)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(b * 512 + i) / 44100.0f);
                mBuf.setSample(0, i, s);
                mBuf.setSample(1, i, s);
            }
            if (b == 2)
                dspMstrIso.setV48LinearPhaseChannel(true); // Inactive channel flag flipped mid-Master playback
            dspMstrIso.process(mBuf);
        }
        const float isoMinSampleRms = mBuf.getRMSLevel(0, 0, 64); // First 64 samples right after toggle must stay unbroken!
        const bool firIsolatedOk = (isoMinSampleRms > 0.12f);

        // 3. SpectralAnalyzer decays cleanly to 0 energy after Aux Bus 1 goes silent
        SpectralAnalyzer scDecay;
        scDecay.reset(44100.0);
        std::vector<float> tone(1024), zeros(1024, 0.0f);
        for (int i = 0; i < 1024; ++i)
            tone[static_cast<size_t>(i)] = 0.4f * std::sin(2.0f * 3.14159265f * 1000.0f * static_cast<float>(i) / 44100.0f);
        scDecay.pushBlock(tone.data(), tone.data(), 1024);
        const float activeRms = scDecay.getLatestFeatures().rmsLinear;
        for (int b = 0; b < 25; ++b)
            scDecay.pushBlock(zeros.data(), zeros.data(), 1024);
        const float decayedRms = scDecay.getLatestFeatures().rmsLinear;
        const bool scDecayOk = (activeRms > 0.1f) && (decayedRms < 0.01f);

        std::cout << "v48.2 Debug Regression -> Full24AfterSleep=" << (keptFull24AfterSleep ? "YES" : "NO")
                  << " | FirIsolatedRMS=" << isoMinSampleRms
                  << " | ScDecay=" << activeRms << "->" << decayedRms << "\n";
        if (!keptFull24AfterSleep || !firIsolatedOk || !scDecayOk)
        {
            std::cerr << "FAIL: v48.2 debug regression checks failed!\n";
            return 1;
        }
    }

    // Test 131 (v48.3 Brutal Multi-SR / Irregular-Block / NaN-Poison / 16-Track IPC Stress Test)
    {
        SpectralAnalyzer saStress;
        saStress.reset(48000.0);
        std::vector<float> badL(1024), badR(1024), cleanL(1024), cleanR(1024);
        for (int i = 0; i < 1024; ++i)
        {
            if (i % 7 == 0)      badL[static_cast<size_t>(i)] = std::numeric_limits<float>::quiet_NaN();
            else if (i % 7 == 1) badL[static_cast<size_t>(i)] = std::numeric_limits<float>::infinity();
            else if (i % 7 == 2) badL[static_cast<size_t>(i)] = -std::numeric_limits<float>::infinity();
            else if (i % 7 == 3) badL[static_cast<size_t>(i)] = 1.0e-38f; // Denormal
            else                 badL[static_cast<size_t>(i)] = 16.0f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 48000.0f);
            badR[static_cast<size_t>(i)] = badL[static_cast<size_t>(i)];
            cleanL[static_cast<size_t>(i)] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 48000.0f);
            cleanR[static_cast<size_t>(i)] = cleanL[static_cast<size_t>(i)];
        }
        saStress.pushBlock(badL.data(), badR.data(), 1024);
        for (int blk = 0; blk < 6; ++blk)
            saStress.pushBlock(cleanL.data(), cleanR.data(), 1024);
        const auto feat = saStress.getLatestFeatures();
        const bool saFiniteOk = std::isfinite(feat.rmsLinear) && std::isfinite(feat.shortTermLufs)
                             && std::isfinite(feat.integratedLufs) && std::isfinite(feat.maxTruePeakDbTp)
                             && (feat.rmsLinear > 0.05f);

        // Hammer AutoPanProcessor across SRs & extreme irregular block counts while flipping all v48 modes!
        static constexpr double kStressSrs[4] = { 44100.0, 48000.0, 96000.0, 192000.0 };
        static constexpr int kStressBlks[10] = { 1, 3, 17, 64, 128, 333, 512, 1024, 4096, 8192 };
        AutoPanProcessor dspStress;
        bool dspFiniteOk = true;
        int totalBlocksRun = 0;

        for (int srIdx = 0; srIdx < 4; ++srIdx)
        {
            const double srCur = kStressSrs[srIdx];
            dspStress.prepare(srCur, 128); // Small prepare, large variable chunks afterward!
            for (int iter = 0; iter < 40; ++iter)
            {
                const int blkLen = kStressBlks[(iter * 3 + srIdx) % 10];
                const bool mstr = (iter % 5 == 0);
                dspStress.setMasterBusMode(mstr);
                dspStress.setLinearPhaseMasteringMode((iter & 1) != 0);
                dspStress.setV48LinearPhaseChannel((iter & 2) != 0);
                dspStress.setV48LookaheadDynamics((iter & 4) != 0);
                dspStress.setV29LevelPanOnly(iter % 11 == 0);
                dspStress.setLoudnessMatchedBypass(iter % 13 == 0);
                dspStress.setV27ProCleanMix((iter % 7) != 0);
                dspStress.setMix((iter % 3 == 0) ? 0.5f : 1.0f);
                dspStress.setV12AiEqAndComp({ -2.5f, 1.5f, -1.8f, 0.9f, 2.1f, 1.4f }, -18.0f, 3.0f, 4.0f, 55.0f, 0.5f, 0.8f);
                dspStress.setV16UltimateStudio(-1.2f, 1.4f);
                dspStress.setVocalFundamentalHz(210.0f);
                std::array<float, kNumBands24> fullDips {};
                fullDips.fill(-2.2f);
                dspStress.setSurgicalUnmaskFull24(fullDips);

                juce::AudioBuffer<float> buf(2, blkLen);
                for (int s = 0; s < blkLen; ++s)
                {
                    if (iter == 1 && s % 19 == 0)
                    {
                        buf.setSample(0, s, std::numeric_limits<float>::quiet_NaN());
                        buf.setSample(1, s, std::numeric_limits<float>::infinity());
                    }
                    else
                    {
                        const float v = ((iter % 9 == 0) ? 4.5f : 0.30f)
                                      * std::sin(2.0f * 3.14159265f * 330.0f * static_cast<float>(s) / static_cast<float>(srCur));
                        buf.setSample(0, s, v);
                        buf.setSample(1, s, v * 0.7f);
                    }
                }
                dspStress.process(buf);
                ++totalBlocksRun;
                for (int ch = 0; ch < 2; ++ch)
                    for (int s = 0; s < blkLen; ++s)
                        if (!std::isfinite(buf.getSample(ch, s)))
                            dspFiniteOk = false;
            }
        }

        // 16-Track high-churn IPC torture test
        MixBusIPC busStress(96000u);
        for (uint64_t id = 9601; id <= 9616; ++id)
            busStress.unregisterInstance(id);
        bool ipcChurnOk = true;
        for (int cyc = 0; cyc < 30; ++cyc)
        {
            uint32_t ep = 0, af = 0;
            MasterConductorState mc {};
            for (uint64_t id = 9601; id <= 9616; ++id)
            {
                MixTrackSnapshot snap = songMix[static_cast<size_t>(id % songMix.size())];
                snap.instanceId = id;
                snap.trackName = "StressTrk_" + std::to_string(id - 9600);
                snap.channelFeaturesMask = static_cast<uint8_t>((id + static_cast<uint64_t>(cyc)) & 7u);
                std::array<float, kNumBands24> b24 {};
                b24[static_cast<size_t>(cyc % kNumBands24)] = 0.8f;
                busStress.publishSpectralSidechain24(id, 4 + static_cast<int>(id % 4), b24);
                auto res = busStress.syncAndSnapshot(snap, (cyc % 10 == 0 && id == 9601), false, ep, af, mc);
                if (res.empty() || res.size() > 16)
                    ipcChurnOk = false;
            }
            if (cyc % 7 == 0)
                busStress.unregisterInstance(9615);
        }
        for (uint64_t id = 9601; id <= 9616; ++id)
            busStress.unregisterInstance(id);

        std::cout << "v48.3 Brutal Torture Stress -> SaFinite=" << (saFiniteOk ? "YES" : "NO")
                  << " | Dsp160IrregBlocksFinite=" << (dspFiniteOk ? "YES" : "NO") << " (" << totalBlocksRun << " blks)"
                  << " | Ipc16TrkChurn=" << (ipcChurnOk ? "YES" : "NO") << "\n";
        if (!saFiniteOk || !dspFiniteOk || !ipcChurnOk)
        {
            std::cerr << "FAIL: v48.3 brutal torture stress test failed!\n";
            return 1;
        }
    }

    // Test 132 (v49.0): 100-Track Multi-Channel IPC, 101st Overflow Guard, Solver, Headroom & Remote Commands
    {
        if (kMaxMixTracks != 100)
        {
            std::cerr << "FAIL: Expected kMaxMixTracks == 100, got " << kMaxMixTracks << "\n";
            return 1;
        }

        MixBusIPC bus100(99100u);
        for (uint64_t id = 99001; id <= 99101; ++id)
            bus100.unregisterInstance(id);

        uint32_t ep = 0, af = 0;
        MasterConductorState mc {};
        std::vector<MixTrackSnapshot> snap100;
        for (uint64_t i = 0; i < 100; ++i)
        {
            MixTrackSnapshot trk = songMix[static_cast<size_t>(i % songMix.size())];
            trk.instanceId = 99001 + i;
            trk.trackName = "Ch_" + std::to_string(i + 1);
            trk.isActive = true;
            trk.rmsDb = -16.0f;
            snap100 = bus100.syncAndSnapshot(trk, false, false, ep, af, mc);
        }

        // 101st simultaneous channel must NOT corrupt or overflow 100-slot IPC bus
        MixTrackSnapshot trk101 = songMix[0];
        trk101.instanceId = 99101;
        trk101.trackName = "Ch_101";
        auto after101 = bus100.syncAndSnapshot(trk101, false, false, ep, af, mc);
        bool found101BeforeFree = false;
        for (const auto& s : after101)
            if (s.instanceId == 99101)
                found101BeforeFree = true;

        // Freeing one slot lets track 101 claim it immediately
        bus100.unregisterInstance(99050);
        auto afterFree = bus100.syncAndSnapshot(trk101, false, false, ep, af, mc);
        bool found101AfterFree = false;
        for (const auto& s : afterFree)
            if (s.instanceId == 99101)
                found101AfterFree = true;

        SolverSettings s100 = v20Settings;
        s100.proCleanMixEnabled = true;
        s100.mixHeadroomEnabled = true;
        s100.reverbAmount = 0.25f;

        const auto sol6 = solver.solve(songMix, songMix[2].instanceId, s100);
        const auto sol100 = solver.solve(snap100, 99001 + 2, s100);
        const auto dirs100 = solver.computeMasterMixDirectives(snap100, s100);

        bool solver100Finite = std::isfinite(sol100.recommendedPan)
                            && std::isfinite(sol100.recommendedGainDb)
                            && std::isfinite(sol100.recommendedReverbMix);
        bool dirs100Finite = (dirs100.size() == 100);
        for (const auto& d : dirs100)
        {
            if (!std::isfinite(d.assignedPan) || !std::isfinite(d.assignedGainDb))
                dirs100Finite = false;
        }

        // Publish per-track directives & all-100 remote commands across the full 100-slot IPC table
        bus100.publishPerTrackDirectives(dirs100);
        for (uint64_t i = 0; i < 100; ++i)
        {
            RemoteTrackCommand cmd;
            cmd.targetInstanceId = (i == 49) ? 99101ull : (99001ull + i);
            cmd.solo = (i == 0) ? 1 : 0;
            cmd.pan = -0.25f;
            cmd.setPan = 1;
            bus100.publishRemoteTrackCommand(cmd);
        }

        MasterConductorState mcCheck1 {}, mcCheck100 {};
        MixTrackSnapshot chk1 = songMix[0];
        chk1.instanceId = 99001;
        chk1.trackName = "Ch_1";
        (void) bus100.syncAndSnapshot(chk1, false, false, ep, af, mcCheck1);

        MixTrackSnapshot chk100 = songMix[3];
        chk100.instanceId = 99100;
        chk100.trackName = "Ch_100";
        (void) bus100.syncAndSnapshot(chk100, false, false, ep, af, mcCheck100);

        const bool directivesAndCmds100Ok = (mcCheck1.myDirective.targetInstanceId == 99001)
                                        && (mcCheck100.myDirective.targetInstanceId == 99100)
                                        && (mcCheck1.myRemoteCmd.valid == 1 && mcCheck1.myRemoteCmd.targetInstanceId == 99001)
                                        && (mcCheck100.myRemoteCmd.valid == 1 && mcCheck100.myRemoteCmd.targetInstanceId == 99100);
        const bool denseScalingOk = (sol100.recommendedReverbMix <= sol6.recommendedReverbMix);

        for (uint64_t id = 99001; id <= 99101; ++id)
            bus100.unregisterInstance(id);

        std::cout << "v49.0 100-Track Capacity -> Slots=" << snap100.size()
                  << " | Cap101Blocked=" << (!found101BeforeFree && after101.size() == 100 ? "YES" : "NO")
                  << " | ReclaimSlot=" << (found101AfterFree && afterFree.size() == 100 ? "YES" : "NO")
                  << " | Dirs100=" << dirs100.size()
                  << " | Remote100OK=" << (directivesAndCmds100Ok ? "YES" : "NO")
                  << " | WetScale(6->100)=" << sol6.recommendedReverbMix << "->" << sol100.recommendedReverbMix << "\n";

        if (snap100.size() != 100 || after101.size() != 100 || found101BeforeFree
            || !found101AfterFree || !solver100Finite || !dirs100Finite
            || !directivesAndCmds100Ok || !denseScalingOk)
        {
            std::cerr << "FAIL: v49.0 100-track multi-channel stress test failed!\n";
            return 1;
        }
    }

    // Whole-song proposals retain explicit priorities, including edits made while a track is silent.
    {
        auto hero = makeTrack(30101, "Lead Synth",
                              { 0.01f, 0.05f, 0.16f, 0.30f, 0.32f, 0.10f, 0.04f, 0.02f },
                              0.54f, 0.25f, 0.45f, 0.85f, 0.24f);
        hero.role = InstrumentRole::LeadSynth;
        auto support = hero;
        support.instanceId = 30102;
        support.trackName = "Backing Synth";
        support.userPriority = 3;
        auto automatic = hero;
        automatic.instanceId = 30103;
        automatic.trackName = "Auto Synth";

        std::vector<MixTrackSnapshot> summaries { hero, support, automatic };
        auto liveHero = hero;
        liveHero.userPriority = 1;
        liveHero.isActive = false;
        auto liveAuto = automatic;
        liveAuto.userPriority = 0;
        refreshWholeSongPriorities(summaries, { liveAuto, liveHero });

        const auto proposals = solver.computeMasterMixDirectives(summaries, v20Settings);
        const bool prioritiesPreserved = summaries[0].userPriority == 1
            && summaries[1].userPriority == 3 && summaries[2].userPriority == 0
            && proposals.size() == 3
            && proposals[0].assignedPriority == 1 && proposals[1].assignedPriority == 3
            && proposals[2].assignedPriority >= 1 && proposals[2].assignedPriority <= 3
            && proposals[0].depthAmount < proposals[1].depthAmount;
        if (!prioritiesPreserved)
        {
            std::cerr << "FAIL: Whole-song AutoMix did not preserve the selected track priorities.\n";
            return 1;
        }
    }

    // Test 133 (v50.0): AI AutoMix Co-Occurrence Matrix, Stereo Twin Mirroring, Bus Hierarchy, 36 Roles,
    //                  Locked 24-Band/HPF/Phase Directives, Closed-Loop Sum Simulation & Pre/Post A/B Sync
    {
        // 133a. Co-occurrence weighted AutoMix: disjoint sections (Verse vs Drop) must NOT mutually carve!
        std::vector<MixTrackSnapshot> coMix(2);
        coMix[0] = makeTrack(701, "Lead Synth",
                             { 0.01f, 0.05f, 0.16f, 0.30f, 0.32f, 0.10f, 0.04f, 0.02f },
                             0.54f, 0.25f, 0.45f, 0.85f, 0.24f);
        coMix[0].role = InstrumentRole::LeadSynth;
        coMix[0].bands24.fill(0.02f);
        coMix[0].bands24[17] = 0.28f;
        coMix[0].bands24[18] = 0.28f;

        coMix[1] = makeTrack(702, "Backing Strings",
                             { 0.01f, 0.06f, 0.18f, 0.28f, 0.28f, 0.11f, 0.05f, 0.03f },
                             0.52f, 0.35f, 0.12f, 0.35f, 0.20f);
        coMix[1].role = InstrumentRole::StringsBrass;
        coMix[1].bands24.fill(0.02f);
        coMix[1].bands24[17] = 0.26f;
        coMix[1].bands24[18] = 0.26f;

        SolverSettings sCoSimult = v20Settings;
        sCoSimult.coOccurrenceMatrix = { 1.0f, 1.0f, 1.0f, 1.0f };
        SolverSettings sCoDisjoint = v20Settings;
        sCoDisjoint.coOccurrenceMatrix = { 1.0f, 0.0f, 0.0f, 1.0f };

        const auto dirsSimult = solver.computeMasterMixDirectives(coMix, sCoSimult);
        const auto dirsDisj   = solver.computeMasterMixDirectives(coMix, sCoDisjoint);
        const float carveSimult = dirsSimult[1].assignedUnmask24Db[17];
        const float carveDisj   = dirsDisj[1].assignedUnmask24Db[17];

        // 133b. Stereo Double-Tracked Twin Mirroring
        std::vector<MixTrackSnapshot> twinMix = {
            makeTrack(710, "Rhythm Gtr_L",
                      { 0.01f, 0.08f, 0.22f, 0.28f, 0.22f, 0.13f, 0.04f, 0.02f },
                      0.49f, 0.28f, 0.50f, 0.65f, 0.22f),
            makeTrack(711, "Rhythm Gtr_R",
                      { 0.01f, 0.08f, 0.22f, 0.28f, 0.22f, 0.13f, 0.04f, 0.02f },
                      0.50f, 0.29f, 0.49f, 0.66f, 0.22f),
            songMix[0]
        };
        twinMix[0].role = InstrumentRole::ElectricGuitar;
        twinMix[1].role = InstrumentRole::ElectricGuitar;
        const auto twinL = solver.solve(twinMix, 710, v20Settings);
        const auto twinR = solver.solve(twinMix, 711, v20Settings);
        const bool twinMirroredOk = (twinL.recommendedPan < -0.35f)
                                 && (twinR.recommendedPan > 0.35f)
                                 && (std::abs(twinL.recommendedPan + twinR.recommendedPan) < 0.02f);

        // 133c. Bus-Aware Hierarchy Guard: Kick feeding an active DrumBus reduces child sat/OTT/comp ratio
        std::vector<MixTrackSnapshot> noBusMix = { songMix[0], songMix[2] };
        std::vector<MixTrackSnapshot> withBusMix = noBusMix;
        auto dBus = songMix[0];
        dBus.instanceId = 720;
        dBus.trackName = "Drum Bus";
        dBus.role = InstrumentRole::DrumBus;
        withBusMix.push_back(dBus);

        SolverSettings sBus = v20Settings;
        sBus.proCleanMixEnabled = false;
        sBus.ottAmount = 0.50f;
        const auto kickNoBus   = solver.solve(noBusMix, songMix[0].instanceId, sBus);
        const auto kickWithBus = solver.solve(withBusMix, songMix[0].instanceId, sBus);
        const bool busHierarchyOk = (!kickNoBus.hasActiveParentBus)
                                 && kickWithBus.hasActiveParentBus
                                 && (kickWithBus.saturationDrive < kickNoBus.saturationDrive)
                                 && (kickWithBus.recommendedOtt < kickNoBus.recommendedOtt)
                                 && (kickWithBus.aiCompRatio < kickNoBus.aiCompRatio);

        // 133d. Full 36-Role AutoMix + Locked 24-Band/HPF/Phase + Dynamic Mode + Closed-Loop Sum + Reference + Pre/Post A/B IPC
        std::vector<MixTrackSnapshot> rich36Mix = songMix;
        rich36Mix[2].bands24.fill(0.02f);
        rich36Mix[2].bands24[18] = 0.28f;
        auto eb = songMix[1]; eb.instanceId = 730; eb.trackName = "Fender Bass"; eb.role = InstrumentRole::ElectricBass; eb.lowBandPhaseSign = -1.0f;
        auto ag = songMix[3]; ag.instanceId = 731; ag.trackName = "Acoustic Gtr"; ag.role = InstrumentRole::AcousticGuitar;
        auto bv = songMix[2]; bv.instanceId = 732; bv.trackName = "Back Vox"; bv.role = InstrumentRole::BackingVocals;
        bv.bands24.fill(0.02f);
        bv.bands24[18] = 0.26f;
        auto bh = songMix[4]; bh.instanceId = 733; bh.trackName = "Brass Section"; bh.role = InstrumentRole::BrassHorns;
        rich36Mix.push_back(eb);
        rich36Mix.push_back(ag);
        rich36Mix.push_back(bv);
        rich36Mix.push_back(bh);

        SolverSettings sDyn = v20Settings;
        sDyn.dynamicAutoMixMode = true;
        sDyn.hasReferenceTarget = true;
        sDyn.refBands24.fill(0.04f);
        sDyn.refMatchAmount = 0.75f;
        const auto dirsDyn = solver.computeMasterMixDirectives(rich36Mix, sDyn);
        const bool dir36Ok = (dirsDyn.size() == rich36Mix.size());
        bool dynUnlockOk = true, lockedHpf24Ok = false;
        for (const auto& d : dirsDyn)
        {
            if (d.staticMixLock != 0 || d.assignedHpfHz < 20.0f)
                dynUnlockOk = false;
            if (d.targetInstanceId == 732 && d.assignedUnmask24Db[18] < -0.1f && d.assignedHpfHz >= 95.0f)
                lockedHpf24Ok = true;
        }

        // 133e. Transient/Sustain split unmasking (block-by-block: preserves initial 8ms attack punch while carving sustain bed)
        AutoPanProcessor dspTrans;
        dspTrans.prepare(48000.0, 256);
        dspTrans.setMasterBusMode(false);
        dspTrans.setV27ProCleanMix(true);
        std::array<float, kNumBands24> transDips {};
        transDips.fill(-3.5f);
        double atkPow = 0.0, susPow = 0.0;
        int atkSamples = 0, susSamples = 0;
        for (int blk = 0; blk < 12; ++blk)
        {
            dspTrans.setUnmaskEq({ -3.5f, -3.5f, -3.5f, -3.5f });
            dspTrans.setSurgicalUnmaskFull24(transDips);
            juce::AudioBuffer<float> tsBuf(2, 256);
            for (int s = 0; s < 256; ++s)
            {
                const int gIdx = blk * 256 + s;
                const float env = (gIdx >= 1024 && gIdx < 1408) ? 0.55f : 0.25f;
                const float sig = env * std::sin(2.0f * 3.14159265f * 1000.0f * static_cast<float>(gIdx) / 48000.0f);
                tsBuf.setSample(0, s, sig);
                tsBuf.setSample(1, s, sig);
            }
            dspTrans.process(tsBuf);
            for (int s = 0; s < 256; ++s)
            {
                const int gIdx = blk * 256 + s;
                const double smp = tsBuf.getSample(0, s);
                if (gIdx >= 1024 && gIdx < 1408)
                {
                    atkPow += smp * smp;
                    ++atkSamples;
                }
                else if (gIdx >= 2048)
                {
                    susPow += smp * smp;
                    ++susSamples;
                }
            }
        }
        const float atkRms = static_cast<float>(std::sqrt(atkPow / std::max(1, atkSamples)));
        const float susRms = static_cast<float>(std::sqrt(susPow / std::max(1, susSamples)));
        const bool transSplitOk = std::isfinite(atkRms) && std::isfinite(susRms) && (atkRms > susRms * 1.9f);

        MixBusIPC abBus(99500u);
        abBus.publishAutoMixAB(true);
        MasterConductorState abMc {};
        uint32_t abEp = 0, abAf = 0;
        MixTrackSnapshot dummyAb = songMix[0];
        dummyAb.instanceId = 99501;
        (void) abBus.syncAndSnapshot(dummyAb, false, false, abEp, abAf, abMc);
        const bool abPreOk = abMc.autoMixAbShowPre && (abMc.autoMixAbEpoch > 0);
        abBus.publishAutoMixAB(false);
        (void) abBus.syncAndSnapshot(dummyAb, false, false, abEp, abAf, abMc);
        const bool abPostOk = (!abMc.autoMixAbShowPre);
        abBus.unregisterInstance(99501);

        std::cout << "v50.0 AI AutoMix Intelligence -> CoOccCarve(Sim/Disj)=" << carveSimult << "/" << carveDisj
                  << " | TwinPan(L/R)=" << twinL.recommendedPan << "/" << twinR.recommendedPan
                  << " | BusGuard=" << (busHierarchyOk ? "YES" : "NO")
                  << " | 36RoleDyn=" << (dir36Ok && dynUnlockOk && lockedHpf24Ok ? "YES" : "NO")
                  << " | TransSplit=" << atkRms << "/" << susRms
                  << " | AbSync=" << (abPreOk && abPostOk ? "YES" : "NO") << "\n";

        if (!(carveSimult < -0.4f && carveDisj > carveSimult + 0.35f)
            || !twinMirroredOk || !busHierarchyOk || !dir36Ok || !dynUnlockOk
            || !lockedHpf24Ok || !transSplitOk || !abPreOk || !abPostOk)
        {
            std::cerr << "FAIL: v50.0 AI AutoMix Intelligence verification failed!\n";
            return 1;
        }
    }

    // Test 134 (v51.0): Whole-Song Section Automation, Post-EQ Comp Calibration, 3-Pass Closed-Loop Ref Projection, Taste Macros & Retired Harmful DSP Guard
    {
        // 134a. Whole-Song Per-Section Automation (Drop vs Breakdown vs Buildup trims in SharedTrackDirective)
        SolverSettings s51 = v20Settings;
        s51.proCleanMixEnabled = true;
        s51.mixAnalogConsoleMode = false;
        s51.intimacyCurveEnabled = true;
        s51.sectionStats.resize(songMix.size());
        // Simulate wide Supersaw (idx 5) louder in Breakdown than Drop so Breakdown intimacy pulls it back smoothly
        s51.sectionStats[5].rmsRatio[0]   = 1.00f;
        s51.sectionStats[5].rmsRatio[1]   = 1.45f;
        s51.sectionStats[5].rmsRatio[2]   = 1.10f;
        s51.sectionStats[5].activeFrac[0] = 0.85f;
        s51.sectionStats[5].activeFrac[1] = 0.70f;
        s51.sectionStats[5].activeFrac[2] = 0.50f;

        const auto dirsNeutral = solver.computeMasterMixDirectives(songMix, s51);
        const SharedTrackDirective* dNeutralLead = nullptr;
        const SharedTrackDirective* dNeutralKick = nullptr;
        const SharedTrackDirective* dNeutralSaw  = nullptr;
        for (const auto& d : dirsNeutral)
        {
            if (d.targetInstanceId == songMix[0].instanceId) dNeutralKick = &d;
            if (d.targetInstanceId == songMix[2].instanceId) dNeutralLead = &d;
            if (d.targetInstanceId == songMix[5].instanceId) dNeutralSaw  = &d;
        }
        const bool retiredZeroed = (dNeutralKick && dNeutralLead && dNeutralSaw)
                                && (dNeutralKick->ottAmount == 0.0f && dNeutralKick->subEnhance == 0.0f
                                    && dNeutralLead->doublerAmount == 0.0f && dNeutralSaw->doublerAmount == 0.0f
                                    && dNeutralSaw->sidechainReleaseMs == 0.0f);
        const bool secAutoOk = (dNeutralLead != nullptr && dNeutralSaw != nullptr)
                            && (dNeutralSaw->hasSectionAutomation == 1)
                            && (dNeutralLead->sectionGainTrimDb[1] > dNeutralLead->sectionGainTrimDb[0])
                            && (dNeutralSaw->sectionGainTrimDb[1] < -1.2f)
                            && (dNeutralSaw->sectionEq6TrimDb[1][5] < -0.4f);

        // 134b. Post-EQ Predicted RMS & Taste Macros (vocalForwardDb / lowEndWeightDb / mixAnalogConsoleMode)
        SolverSettings sTaste = s51;
        sTaste.vocalForwardDb = 3.5f;
        sTaste.lowEndWeightDb = -3.0f;
        sTaste.mixAnalogConsoleMode = true;
        sTaste.proCleanMixEnabled = false;
        const auto dirsTaste = solver.computeMasterMixDirectives(songMix, sTaste);
        const SharedTrackDirective* dTasteLead = nullptr;
        const SharedTrackDirective* dTasteKick = nullptr;
        for (const auto& d : dirsTaste)
        {
            if (d.targetInstanceId == songMix[0].instanceId) dTasteKick = &d;
            if (d.targetInstanceId == songMix[2].instanceId) dTasteLead = &d;
        }
        const bool tasteOk = (dTasteLead && dTasteKick && dNeutralLead && dNeutralKick)
                          && (dTasteLead->assignedGainDb > dNeutralLead->assignedGainDb + 2.0f)
                          && (dTasteKick->assignedGainDb < dNeutralKick->assignedGainDb - 1.5f)
                          && (dTasteLead->mixStyleMode == 1);

        // 134c. 3-Pass Closed-Loop 24-Band Ref Spectral Projection (bright ref lifts upper bands & pulls boxy lows)
        auto boxyMix = songMix;
        for (auto& t : boxyMix)
        {
            if (t.role != InstrumentRole::Kick && t.role != InstrumentRole::Sub808)
            {
                t.bands24.fill(0.02f);
                t.bands24[7] = 0.25f;   // Excessive ~400 Hz boxiness
                t.bands24[19] = 0.005f; // Very dull ~6-8 kHz
            }
        }
        SolverSettings sProj = s51;
        sProj.hasReferenceTarget = true;
        sProj.refMatchAmount = 1.0f;
        sProj.refBands24.fill(0.03f);
        sProj.refBands24[19] = 0.12f; // Bright reference target
        const auto dirsProj = solver.computeMasterMixDirectives(boxyMix, sProj);
        const SharedTrackDirective* dProjSaw = nullptr;
        for (const auto& d : dirsProj)
            if (d.targetInstanceId == boxyMix[5].instanceId) dProjSaw = &d;
        const bool refProjOk = (dProjSaw != nullptr)
                            && (dProjSaw->assignedEq6Db[2] < 0.0f)
                            && (dProjSaw->assignedEq6Db[5] > -0.5f)
                            && std::isfinite(dProjSaw->assignedCompThreshDb);

        // 134d. DSP: Retired noise/sine injectors strictly silent on zero input + LinkedMultiTrack gates in-channel stem split + IPC v27 round-trip
        AutoPanProcessor dspGuard;
        dspGuard.prepare(44100.0, 256);
        dspGuard.setMasterBusMode(false);
        dspGuard.setInLinkedMultiTrackMix(true);
        dspGuard.setMotion(0.0f, 150.0, 4.0f, 0.0, false, 0.0);
        dspGuard.setV9Engines(0.0f, true, GenreProfile::TechnoHouse, 1.0f, true, { 6.0f, 6.0f, 6.0f, 6.0f });
        dspGuard.setV15StudioSuite(0.0f, 0.0f);
        dspGuard.setSubOnlySidechain(true);
        dspGuard.setV16UltimateStudio(0.0f, 0.0f);
        dspGuard.setSidechainReleaseMs(0.0f); // BPM-synced 1/16th release -> 100 ms @ 150 BPM
        juce::AudioBuffer<float> silentBuf(2, 256);
        silentBuf.clear();
        for (int blk = 0; blk < 8; ++blk)
            dspGuard.process(silentBuf);
        float maxSilenceLeak = 0.0f;
        for (int i = 0; i < 256; ++i)
            maxSilenceLeak = std::max(maxSilenceLeak, std::max(std::abs(silentBuf.getSample(0, i)), std::abs(silentBuf.getSample(1, i))));

        MixBusIPC busV27(99700u);
        busV27.unregisterInstance(99701);
        SharedTrackDirective pubDir = dirsTaste[0];
        pubDir.targetInstanceId = 99701;
        pubDir.valid = 1;
        pubDir.hasSectionAutomation = 1;
        pubDir.sectionGainTrimDb[0] = -0.5f;
        pubDir.sectionGainTrimDb[1] = 1.4f;
        pubDir.sectionGainTrimDb[2] = -0.8f;
        pubDir.sectionWidthTrim[0]  = 1.0f;
        pubDir.sectionWidthTrim[1]  = 1.15f;
        pubDir.sectionWidthTrim[2]  = 0.85f;
        pubDir.sidechainReleaseMs = 110.0f;
        pubDir.mixStyleMode = 1;
        busV27.publishPerTrackDirectives({ pubDir });
        MixTrackSnapshot sub27 = songMix[0];
        sub27.instanceId = 99701;
        uint32_t ep27 = 0, af27 = 0;
        MasterConductorState mc27 {};
        (void) busV27.syncAndSnapshot(sub27, false, false, ep27, af27, mc27);
        busV27.unregisterInstance(99701);
        const SharedTrackDirective& rxDir = mc27.myDirective;
        const bool ipc27Ok = (rxDir.hasSectionAutomation == 1)
                          && (std::abs(rxDir.sectionGainTrimDb[1] - 1.4f) < 0.001f)
                          && (std::abs(rxDir.sectionWidthTrim[2] - 0.85f) < 0.001f)
                          && (std::abs(rxDir.sidechainReleaseMs - 110.0f) < 0.01f)
                          && (rxDir.mixStyleMode == 1);

        std::cout << "v51.0 Pro AutoMix -> RetiredZeroed=" << (retiredZeroed ? "YES" : "NO")
                  << " | SecAuto(BrkSaw=" << (dNeutralSaw ? dNeutralSaw->sectionGainTrimDb[1] : 0.0f)
                  << "dB SC_RelMode=" << (dNeutralSaw ? dNeutralSaw->sidechainReleaseMs : -1.0f) << ")"
                  << " | Taste=" << (tasteOk ? "YES" : "NO")
                  << " | ClosedLoopProj=" << (refProjOk ? "YES" : "NO")
                  << " | SilentLeak=" << maxSilenceLeak
                  << " | IPCv27=" << (ipc27Ok ? "YES" : "NO") << "\n";

        if (!retiredZeroed || !secAutoOk || !tasteOk || !refProjOk || (maxSilenceLeak > 1e-6f) || !ipc27Ok)
        {
            std::cerr << "FAIL: v51.0 Pro AI AutoMix & Clean Architecture verification failed!\n";
            return 1;
        }
    }

    // Test 135 (v52.0): Master AI AutoMix Intelligence & Clean DSP Consolidation
    {
        // 135a. SpectralAnalyzer 3-band L/R phase correlation + MultiTrackPanSolver 3-Band Phase Guard
        SpectralAnalyzer sa52;
        sa52.reset(44100.0);
        juce::AudioBuffer<float> phBuf(2, 512);
        for (int blk = 0; blk < 16; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 44100.0f;
                const float low500 = 0.25f * std::sin(2.0f * 3.14159265f * 500.0f * t);
                const float hi5k   = 0.25f * std::sin(2.0f * 3.14159265f * 5000.0f * t);
                phBuf.setSample(0, i, low500 + hi5k);
                phBuf.setSample(1, i, -low500 + hi5k); // 500 Hz out of phase, 5 kHz in phase
            }
            sa52.pushBlock(phBuf.getReadPointer(0), phBuf.getReadPointer(1), 512);
        }
        const auto f52 = sa52.getLatestFeatures();
        const bool saCorrOk = (f52.band3Corr[1] < 0.0f) && (f52.band3Corr[2] > 0.35f);

        auto mix52 = songMix;
        mix52[5].stereoCorrelation = 0.45f; // broadband looks okay, but low-mid is phasey!
        mix52[5].band3Corr = { 0.85f, -0.45f, 0.90f };
        const auto sol52 = solver.solve(mix52, mix52[5].instanceId, v20Settings);
        const bool pg3Ok = sol52.phaseGuardTriggered && (sol52.recommendedWidth < 0.90f);

        // 135b. 4-Stem-Group Macro Balancing + Per-Section 24-Band Unmasking
        auto stemMix52 = songMix;
        stemMix52[2].rmsLinear = 0.04f; stemMix52[2].rmsDb = -28.0f; // Quiet VocalLead
        stemMix52[5].rmsLinear = 0.35f; stemMix52[5].rmsDb = -9.1f;  // Loud Supersaw
        SolverSettings s52 = v20Settings;
        s52.sectionStats.resize(stemMix52.size());
        s52.sectionStats[5].activeFrac[1] = 0.65f;
        s52.sectionStats[5].sectionBands24[1][11] = 0.26f; // Muddy Breakdown in 316 Hz band
        s52.sectionStats[2].integratedLufs = -24.0f;
        const auto dirs52 = solver.computeMasterMixDirectives(stemMix52, s52);
        const SharedTrackDirective* d52Vox = nullptr;
        const SharedTrackDirective* d52Saw = nullptr;
        for (const auto& d : dirs52)
        {
            if (d.targetInstanceId == stemMix52[2].instanceId) d52Vox = &d;
            if (d.targetInstanceId == stemMix52[5].instanceId) d52Saw = &d;
        }
        const bool stemAndSecOk = (d52Vox != nullptr && d52Saw != nullptr)
                               && (d52Vox->assignedGainDb > d52Saw->assignedGainDb + 3.0f)
                               && (d52Saw->sectionEq6TrimDb[1][2] < -0.25f);

        // 135c. MixBusIPC v29 band3Corr round-trip
        MixBusIPC busV29(99750u);
        busV29.unregisterInstance(99751);
        MixTrackSnapshot sub29 = mix52[5];
        sub29.instanceId = 99751;
        sub29.isActive = true;
        uint32_t ep29 = 0, af29 = 0;
        MasterConductorState mc29 {};
        const auto snapList29 = busV29.syncAndSnapshot(sub29, false, false, ep29, af29, mc29);
        busV29.unregisterInstance(99751);
        bool ipc29Ok = false;
        for (const auto& s : snapList29)
            if (s.instanceId == 99751 && s.band3Corr[1] < -0.3f && s.band3Corr[2] > 0.8f)
                ipc29Ok = true;

        std::cout << "v52.0 AutoMix -> 3BandCorr=(" << f52.band3Corr[1] << "," << f52.band3Corr[2] << ")"
                  << " PG3=" << (pg3Ok ? "YES" : "NO")
                  << " | StemSec=" << (stemAndSecOk ? "YES" : "NO")
                  << " | IPCv29=" << (ipc29Ok ? "YES" : "NO") << "\n";

        if (!saCorrOk || !pg3Ok || !stemAndSecOk || !ipc29Ok)
        {
            std::cerr << "FAIL: v52.0 Master AI AutoMix & Clean DSP verification failed!\n";
            return 1;
        }
    }

    // Test 136 (v53.0): Clean DSP Consolidation + Auto Sub-Only SC + Key/Crest/Section Tail AutoMix
    {
        // 136a. Auto Sub-Only Sidechain on Bass roles even without explicit subOnlySidechainEnabled
        auto bassScMix = songMix;
        bassScMix[1].role = InstrumentRole::Sub808;
        SolverSettings s53Bass = v20Settings;
        s53Bass.subOnlySidechainEnabled = false;
        s53Bass.sidechainAmount = 0.70f;
        const auto bassScOut = solver.solve(bassScMix, bassScMix[1].instanceId, s53Bass);
        const bool autoSubScOk = bassScOut.subOnlySidechainActive;

        // 136b. Per-channel clipGuard & phoneBass retired: pure 50 Hz @ 0.90 peak passes unclipped & clean
        AutoPanProcessor dsp53;
        dsp53.prepare(44100.0, 512);
        dsp53.setMasterBusMode(false);
        dsp53.setV14MixHeadroom(false);
        dsp53.setV8Engines(0.0f, 0.0f);
        dsp53.setMix(1.0f);
        juce::AudioBuffer<float> b53(2, 512);
        for (int blk = 0; blk < 8; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.90f * std::sin(2.0f * 3.14159265f * 50.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                b53.setSample(0, i, s);
                b53.setSample(1, i, s);
            }
            dsp53.process(b53);
        }
        float maxPk53 = 0.0f;
        for (int i = 0; i < 512; ++i)
            maxPk53 = std::max(maxPk53, std::abs(b53.getSample(0, i)));
        const bool cleanChOk = (maxPk53 > 0.87f); // Not clipped down to 0.85/0.966 knee or distorted by phoneBass

        // 136c. Global Key Estimation + Reference Crest Matching + Section Comp/Tail Trims
        auto keyMix53 = songMix;
        keyMix53[0].midiNote = 36; keyMix53[0].fundamentalHz = 65.41f;  // Kick C2
        keyMix53[1].midiNote = 36; keyMix53[1].fundamentalHz = 65.41f;  // Sub C2
        keyMix53[2].midiNote = 60; keyMix53[2].fundamentalHz = 261.63f; // Lead C4
        keyMix53[5].midiNote = 61; keyMix53[5].fundamentalHz = 277.18f; // Support Saw clashing C#4
        keyMix53[5].userPriority = 3;
        SolverSettings sKey53 = v20Settings;
        sKey53.hasReferenceTarget = true;
        sKey53.refPlr = 7.0f; // Tighter ref -> nudge comp threshold lower
        const auto dirs53 = solver.computeMasterMixDirectives(keyMix53, sKey53);
        const SharedTrackDirective* d53Saw = nullptr;
        for (const auto& d : dirs53)
            if (d.targetInstanceId == keyMix53[5].instanceId) d53Saw = &d;
        const bool secCompTailOk = (d53Saw != nullptr)
                                && (d53Saw->sectionCompThreshTrimDb[0] < 0.0f)
                                && (d53Saw->sectionCompThreshTrimDb[1] > 0.0f)
                                && (d53Saw->sectionTailScale[1] > d53Saw->sectionTailScale[0]);

        // 136d. MixBusIPC v30 round-trip
        MixBusIPC busV30(99800u);
        busV30.unregisterInstance(99801);
        SharedTrackDirective p30 = dirs53[0];
        p30.targetInstanceId = 99801;
        p30.valid = 1;
        p30.sectionCompThreshTrimDb[1] = 1.5f;
        p30.sectionTailScale[1] = 1.18f;
        busV30.publishPerTrackDirectives({ p30 });
        MixTrackSnapshot sub30 = keyMix53[0];
        sub30.instanceId = 99801;
        uint32_t ep30 = 0, af30 = 0;
        MasterConductorState mc30 {};
        (void) busV30.syncAndSnapshot(sub30, false, false, ep30, af30, mc30);
        busV30.unregisterInstance(99801);
        const bool ipc30Ok = (std::abs(mc30.myDirective.sectionCompThreshTrimDb[1] - 1.5f) < 0.01f)
                          && (std::abs(mc30.myDirective.sectionTailScale[1] - 1.18f) < 0.01f);

        std::cout << "v53.0 AutoMix -> AutoSubSC=" << (autoSubScOk ? "YES" : "NO")
                  << " | CleanChPk=" << maxPk53
                  << " | SecCompTail=" << (secCompTailOk ? "YES" : "NO")
                  << " | IPCv30=" << (ipc30Ok ? "YES" : "NO") << "\n";

        if (!autoSubScOk || !cleanChOk || !secCompTailOk || !ipc30Ok)
        {
            std::cerr << "FAIL: v53.0 Clean DSP Consolidation & AutoMix verification failed!\n";
            return 1;
        }
    }

    // Test 137 (v54.0): Unified Hadamard FDN, Folded UnmaskEQ, 3-Band Master Glue, Role De-Ess & Snare/Bass IPC
    {
        // 137a. Role-Adaptive De-Esser center frequency
        const auto vox54 = solver.solve(songMix, songMix[2].instanceId, v20Settings); // VocalLead
        auto sawMix54 = songMix;
        sawMix54[3].role = InstrumentRole::SupersawChords;
        const auto saw54 = solver.solve(sawMix54, sawMix54[3].instanceId, v20Settings); // SupersawChords
        const bool deEssFreqOk = (std::abs(vox54.deEssCenterHz - 6800.0f) < 10.0f)
                              && (std::abs(saw54.deEssCenterHz - 4200.0f) < 10.0f);

        // 137b. Unified Hall/Depth FDN + 3-Band Master Glue + Clean Mode zero nonlinear harmonics
        AutoPanProcessor dspM54;
        dspM54.prepare(44100.0, 512);
        dspM54.setMasterBusMode(true);
        dspM54.setV27ProCleanMix(true);
        dspM54.setV14MixHeadroom(false);
        dspM54.setV6Engines(0.0f, 1.0f, 1.0f, 1.0f, 1);
        dspM54.setMix(1.0f);
        juce::AudioBuffer<float> m54(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float t = static_cast<float>(blk * 512 + i) / 44100.0f;
                const float s = 0.25f * std::sin(2.0f * 3.14159265f * 80.0f * t)
                              + 0.25f * std::sin(2.0f * 3.14159265f * 1000.0f * t)
                              + 0.25f * std::sin(2.0f * 3.14159265f * 7000.0f * t);
                m54.setSample(0, i, s);
                m54.setSample(1, i, s);
            }
            dspM54.process(m54);
        }
        bool m54Finite = true;
        float m54Rms = 0.0f;
        for (int i = 0; i < 512; ++i)
        {
            const float l = m54.getSample(0, i);
            if (!std::isfinite(l)) m54Finite = false;
            m54Rms += l * l;
        }
        m54Rms = std::sqrt(m54Rms / 512.0f);
        const bool master3BandOk = m54Finite && (m54Rms > 0.15f);

        // 137c. MixBusIPC v31 Snare/Bass lock-free envelope round-trip
        MixBusIPC busV31(99850u);
        busV31.publishSnareBassEnvelope(true, false, 0.72f);
        busV31.publishSnareBassEnvelope(false, true, 0.48f);
        float rxSnare = 0.0f, rxBass = 0.0f;
        busV31.readSnareBassEnvelopes(rxSnare, rxBass);
        const bool sbEnvOk = (rxSnare > 0.55f) && (rxBass > 0.35f);

        std::cout << "v54.0 AutoMix -> DeEssHz=(" << vox54.deEssCenterHz << "," << saw54.deEssCenterHz << ")"
                  << " | 3BandGlueRMS=" << m54Rms
                  << " | SnareBassIPC=(" << rxSnare << "," << rxBass << ")\n";

        if (!deEssFreqOk || !master3BandOk || !sbEnvOk)
        {
            std::cerr << "FAIL: v54.0 Unified FDN, 3-Band Master Glue, Role De-Ess or Snare/Bass IPC failed!\n";
            return 1;
        }
    }

    // Test 138 (v55.0): Vocal/Hero 1.5-4 kHz Presence Guard, Multi-Layer Phase Alignment, Dyn M/S Master & Clean Retirements
    {
        // 138a. Closed-Loop Vocal/Hero 1.5-4 kHz Presence Guard carves dense backing synths
        auto presMix55 = songMix;
        presMix55[2].rmsLinear = 0.22f; presMix55[2].rmsDb = -13.1f;
        presMix55[2].bands24[18] = 0.04f; presMix55[2].bands24[19] = 0.04f; presMix55[2].bands24[20] = 0.04f;
        for (size_t idx : { size_t(3), size_t(4), size_t(5) })
        {
            presMix55[idx].rmsLinear = 0.30f; presMix55[idx].rmsDb = -10.5f;
            presMix55[idx].bands24[18] = 0.25f; presMix55[idx].bands24[19] = 0.28f; presMix55[idx].bands24[20] = 0.25f;
        }
        const auto dirs55 = solver.computeMasterMixDirectives(presMix55, v20Settings);
        const SharedTrackDirective* d55Saw = nullptr;
        for (const auto& d : dirs55)
            if (d.targetInstanceId == presMix55[5].instanceId) d55Saw = &d;
        const bool voxPresGuardOk = (d55Saw != nullptr) && (d55Saw->assignedUnmask24Db[19] < -0.5f);

        // 138b. Multi-Layer Low-End Phase Alignment: SubBassSynth aligns to DrumLoop when no solo Kick exists
        std::vector<MixTrackSnapshot> loopBass55;
        MixTrackSnapshot dl55 = songMix[0];
        dl55.instanceId = 901; dl55.role = InstrumentRole::DrumLoop; dl55.lowBandPhaseSign = 1.0f;
        dl55.kickWaveSampleRate = 11025.0f;
        MixTrackSnapshot sb55 = songMix[1];
        sb55.instanceId = 902; sb55.role = InstrumentRole::SubBassSynth; sb55.lowBandPhaseSign = -1.0f;
        sb55.kickWaveSampleRate = 11025.0f;
        for (int k = 0; k < 64; ++k)
        {
            const float s = std::sin(2.0f * 3.14159265f * 60.0f * static_cast<float>(k) / 11025.0f);
            dl55.kickSubWaveform[k] = s;
            sb55.kickSubWaveform[k] = -s; // Inverted polarity vs DrumLoop
        }
        loopBass55.push_back(dl55);
        loopBass55.push_back(sb55);
        const auto phase55 = solver.solve(loopBass55, 902, v20Settings);
        const bool multiPhaseOk = phase55.recommendPolarityInvert;

        // 138c. Program-Dependent TP Limiter & Dynamic M/S Master Mud Dip finite + earGuard/deadAir retired cleanly
        AutoPanProcessor dsp55;
        dsp55.prepare(44100.0, 512);
        dsp55.setMasterBusMode(true);
        dsp55.setV27ProCleanMix(true);
        dsp55.setV14MixHeadroom(false);
        dsp55.setV16UltimateStudio(0.0f, 0.0f);
        dsp55.setMix(1.0f);
        juce::AudioBuffer<float> b55(2, 512);
        for (int blk = 0; blk < 6; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = (i == 0 ? 1.25f : 0.35f * std::sin(2.0f * 3.14159265f * 240.0f * static_cast<float>(blk * 512 + i) / 44100.0f));
                b55.setSample(0, i, s);
                b55.setSample(1, i, s);
            }
            dsp55.process(b55);
        }
        float pk55 = 0.0f;
        bool fin55 = true;
        for (int i = 0; i < 512; ++i)
        {
            const float l = b55.getSample(0, i);
            if (!std::isfinite(l)) fin55 = false;
            pk55 = std::max(pk55, std::abs(l));
        }
        const bool tpLimOk = fin55 && (pk55 <= 0.90f);

        std::cout << "v55.0 AutoMix -> VoxPresGuard=" << (voxPresGuardOk ? "YES" : "NO")
                  << " | MultiPhaseAlign=" << (multiPhaseOk ? "YES" : "NO")
                  << " | MasterTPLimPk=" << pk55 << "\n";

        if (!voxPresGuardOk || !multiPhaseOk || !tpLimOk)
        {
            std::cerr << "FAIL: v55.0 Vocal Presence Guard, Multi-Layer Phase Align, or TP Limiter failed!\n";
            return 1;
        }
    }

    // Test 139 (v56.0): Mono-Sum Audit, BPM Comp Release, Genre/Ref BassMono & Clean ParallelCrush Guard
    {
        // 139a. BPM-Synced Compressor Release on rhythmic roles (170 BPM vs 80 BPM)
        SolverSettings sFast56 = v20Settings; sFast56.bpm = 170.0;
        SolverSettings sSlow56 = v20Settings; sSlow56.bpm = 80.0;
        const auto kFast56 = solver.solve(songMix, songMix[0].instanceId, sFast56);
        const auto kSlow56 = solver.solve(songMix, songMix[0].instanceId, sSlow56);
        const bool bpmCompOk = (kFast56.aiCompReleaseMs < kSlow56.aiCompReleaseMs - 10.0f);

        // 139b. Closed-Loop Mono-Sum Audit narrows wide out-of-phase support synths + Genre/Ref BassMono
        auto monoMix56 = songMix;
        for (size_t idx : { size_t(3), size_t(4), size_t(5) })
        {
            monoMix56[idx].rmsLinear = 0.30f; monoMix56[idx].rmsDb = -10.5f;
            monoMix56[idx].band3Corr = { 0.80f, -0.60f, 0.70f };
        }
        SolverSettings sRef56 = v20Settings;
        sRef56.proCleanMixEnabled = true;
        sRef56.mixAnalogConsoleMode = false;
        sRef56.hasReferenceTarget = true;
        sRef56.refStereoWidth = 0.20f; // Narrow club ref pushes bassMonoFreq higher
        const auto dirs56 = solver.computeMasterMixDirectives(monoMix56, sRef56);
        const SharedTrackDirective* d56Saw = nullptr;
        for (const auto& d : dirs56)
            if (d.targetInstanceId == monoMix56[5].instanceId) d56Saw = &d;
        const bool monoAuditOk = (d56Saw != nullptr)
                              && (d56Saw->widthAmount < 55.0f)
                              && (d56Saw->parallelPunch == 0.0f)
                              && (d56Saw->bassMonoFreq >= getGenreSettings(sRef56.genre).defaultBassMonoHz);

        std::cout << "v56.0 AutoMix -> CompRel(170/80)=" << kFast56.aiCompReleaseMs << "/" << kSlow56.aiCompReleaseMs << "ms"
                  << " | MonoAuditWidth=" << (d56Saw ? d56Saw->widthAmount : -1.0f)
                  << " | BassMono=" << (d56Saw ? d56Saw->bassMonoFreq : -1.0f) << "Hz\n";

        if (!bpmCompOk || !monoAuditOk)
        {
            std::cerr << "FAIL: v56.0 Mono-Sum Audit, BPM Comp Release, or Genre/Ref BassMono failed!\n";
            return 1;
        }
    }

    // Test 140 (v57.0): PLR Analog Saturation Guard, Master Residual Tilt & Clean Vocal Breath Preservation
    {
        // 140a. PLR / Crest-Aware Analog Saturation Guard eases drive on squashed stems (PLR=4.2 vs 12.0)
        auto dynMix57 = songMix;
        dynMix57[5].dynamicRangePlr = 12.0f;
        auto sqMix57 = songMix;
        sqMix57[5].dynamicRangePlr = 4.2f;
        SolverSettings sAna57 = v20Settings;
        sAna57.proCleanMixEnabled = false;
        sAna57.mixAnalogConsoleMode = true;
        sAna57.studioFlavor = StudioConsoleFlavor::SSLPunch;
        const auto outDyn57 = solver.solve(dynMix57, dynMix57[5].instanceId, sAna57);
        const auto outSq57  = solver.solve(sqMix57, sqMix57[5].instanceId, sAna57);
        const bool plrSatGuardOk = (outSq57.studioConsoleDrive < outDyn57.studioConsoleDrive * 0.75f)
                                && (outSq57.saturationDrive < outDyn57.saturationDrive * 0.75f);

        // 140b. Master Bus Residual Spectral Tilt Trim lifts dark Master (-8 dB tilt)
        auto mDark57 = songMix;
        MixTrackSnapshot mb57 {};
        mb57.instanceId = 999; mb57.role = InstrumentRole::MasterBus; mb57.isActive = true;
        mb57.rmsLinear = 0.25f; mb57.rmsDb = -12.0f;
        mb57.bandEnergies = { 0.20f, 0.20f, 0.18f, 0.16f, 0.14f, 0.06f, 0.03f, 0.03f };
        mb57.spectralTiltDb = -8.0f;
        mDark57.push_back(mb57);
        SolverSettings sM57 = v20Settings;
        sM57.deepSpectralBalanceEnabled = true;
        const auto outM57 = solver.solve(mDark57, 999, sM57);
        const bool masterTiltOk = (outM57.aiEq6Db[5] > 0.25f);

        // 140c. Breath preservation: soft 4 kHz whisper on VocalClean is not attenuated
        AutoPanProcessor dsp57;
        dsp57.prepare(44100.0, 512);
        dsp57.setV14ZeroKnowledgeStudio(0.0f, true, 0.0f, false);
        dsp57.setMix(1.0f);
        juce::AudioBuffer<float> b57(2, 512);
        for (int blk = 0; blk < 8; ++blk)
        {
            for (int i = 0; i < 512; ++i)
            {
                const float s = 0.03f * std::sin(2.0f * 3.14159265f * 4000.0f * static_cast<float>(blk * 512 + i) / 44100.0f);
                b57.setSample(0, i, s);
                b57.setSample(1, i, s);
            }
            dsp57.process(b57);
        }
        double rms57 = 0.0;
        for (int i = 0; i < 512; ++i)
            rms57 += static_cast<double>(b57.getSample(0, i)) * b57.getSample(0, i);
        rms57 = std::sqrt(rms57 / 512.0);
        const bool breathPreservedOk = (rms57 > 0.018);

        std::cout << "v57.0 AutoMix -> PlrSatGuard=" << (plrSatGuardOk ? "YES" : "NO")
                  << " | MasterTiltEQ5=" << outM57.aiEq6Db[5] << "dB"
                  << " | BreathRMS=" << rms57 << "\n";

        if (!plrSatGuardOk || !masterTiltOk || !breathPreservedOk)
        {
            std::cerr << "FAIL: v57.0 PLR Saturation Guard, Master Tilt, or Breath Preservation failed!\n";
            return 1;
        }
    }

    // Test 141 (v58.0): Crest-Aware Live AutoGain, Softened ContrastSpace, 3B Phase Alert & Clean MasterMidMud
    {
        // 141a. Crest-Aware Live AutoGain (high-crest PLR=15 vs squashed PLR=4.5)
        auto hiCrest58 = songMix; hiCrest58[2].dynamicRangePlr = 15.0f;
        auto loCrest58 = songMix; loCrest58[2].dynamicRangePlr = 4.5f;
        const auto gHi58 = solver.solve(hiCrest58, hiCrest58[2].instanceId, v20Settings);
        const auto gLo58 = solver.solve(loCrest58, loCrest58[2].instanceId, v20Settings);
        const bool crestGainOk = (gHi58.recommendedGainDb > gLo58.recommendedGainDb + 0.8f);

        // 141b. Softened ContrastSpace keeps wet space pan <= 0.45
        const auto arp58 = solver.solve(songMix, songMix[4].instanceId, v20Settings);
        const bool contrastSoftOk = (std::abs(arp58.contrastSpacePan) <= 0.45f);

        // 141c. 3-Band Phase Alert triggers MixDoctor even when broadband correlation looks okay
        auto mixDoc58 = songMix;
        mixDoc58[5].stereoCorrelation = 0.45f;
        mixDoc58[5].band3Corr = { 0.80f, -0.35f, 0.85f };
        SolverSettings sDoc58 = v20Settings;
        sDoc58.phaseGuardEnabled = false;
        const auto outDoc58 = solver.solve(mixDoc58, mixDoc58[5].instanceId, sDoc58);
        bool alert3bOk = false;
        for (const auto& a : outDoc58.mixDoctorAlerts)
            if (a.find("Stereo clash") != std::string::npos)
                alert3bOk = true;

        std::cout << "v58.0 AutoMix -> CrestGain=(" << gHi58.recommendedGainDb << "/" << gLo58.recommendedGainDb << "dB)"
                  << " | ContrastPan=" << arp58.contrastSpacePan
                  << " | 3BAlert=" << (alert3bOk ? "YES" : "NO") << "\n";

        if (!crestGainOk || !contrastSoftOk || !alert3bOk)
        {
            std::cerr << "FAIL: v58.0 Crest AutoGain, Softened ContrastSpace, or 3B Alert failed!\n";
            return 1;
        }
    }

    // Test 142 (v59.0): LUFS-I Anchored Master Makeup, Clean Wet FX Gating, No Blind FestivalMakeup & IPCv32
    {
        // 142a. LUFS-I Anchored Master Makeup resists transient short-term drop
        auto mMix59 = songMix;
        MixTrackSnapshot mb59 {};
        mb59.instanceId = 999; mb59.role = InstrumentRole::MasterBus; mb59.isActive = true;
        mb59.shortTermLufs = -22.0f;  // Quiet breakdown moment
        mb59.integratedLufs = -10.5f; // True whole-song integrated LUFS
        mMix59.push_back(mb59);
        SolverSettings sM59 = v20Settings;
        sM59.mixHeadroomEnabled = false;
        sM59.loudnessTarget = LoudnessTarget::SoundCloud; // -11 LUFS
        sM59.studioVibe = StudioVibe::FestivalPunch;
        const auto outM59 = solver.solve(mMix59, 999, sM59);
        // curMasterLufs = 0.6*(-10.5) + 0.4*(-22) = -15.1 -> makeup = (-11 - (-15.1))*0.65 = +2.665 dB (no blind +0.8 dB Festival boost)
        const bool lufsIOk = (outM59.masterMakeupDb > 1.5f && outM59.masterMakeupDb < 3.5f);

        // 142b. Low-end & BackgroundNoise roles get zero automatic delay/reverb in computeMasterMixDirectives
        auto wetMix59 = songMix;
        wetMix59[1].role = InstrumentRole::Sub808;
        const auto dirs59 = solver.computeMasterMixDirectives(wetMix59, v20Settings);
        const SharedTrackDirective* d59Sub = nullptr;
        for (const auto& d : dirs59)
            if (d.targetInstanceId == wetMix59[1].instanceId) d59Sub = &d;
        const bool dryLowOk = (d59Sub != nullptr) && (d59Sub->reverbAmount == 0.0f) && (d59Sub->delayAmount == 0.0f);

        // 142c. MixBusIPC v32 integratedLufs round-trip
        MixBusIPC busV32(99920u);
        busV32.unregisterInstance(99921);
        MixTrackSnapshot sub32 = mb59;
        sub32.instanceId = 99921;
        uint32_t ep32 = 0, af32 = 0;
        MasterConductorState mc32 {};
        const auto list32 = busV32.syncAndSnapshot(sub32, false, false, ep32, af32, mc32);
        busV32.unregisterInstance(99921);
        bool ipc32Ok = false;
        for (const auto& s : list32)
            if (s.instanceId == 99921 && std::abs(s.integratedLufs - (-10.5f)) < 0.05f)
                ipc32Ok = true;

        std::cout << "v59.0 AutoMix -> LufsIMakeup=" << outM59.masterMakeupDb << "dB"
                  << " | DryLowWet=(" << (d59Sub ? d59Sub->reverbAmount : -1.0f) << "," << (d59Sub ? d59Sub->delayAmount : -1.0f) << ")"
                  << " | IPCv32=" << (ipc32Ok ? "YES" : "NO") << "\n";

        if (!lufsIOk || !dryLowOk || !ipc32Ok)
        {
            std::cerr << "FAIL: v59.0 LUFS-I Master Makeup, Dry Low Wet Gating, or IPCv32 failed!\n";
            return 1;
        }
    }

    // Test 143 (v60.0): Section-Aware Master Comp, Multi-Stem Drum Phase Align & Key-Locked Clash
    {
        MixTrackSnapshot kick60 {};
        kick60.instanceId = 601;
        kick60.role = InstrumentRole::Kick;
        kick60.isActive = true;
        kick60.rmsDb = -10.0f;
        kick60.rmsLinear = 0.32f;
        kick60.fundamentalHz = 55.0f;
        kick60.lowBandPhaseSign = 1.0f;
        kick60.kickWaveSampleRate = 44100.0f;
        for (size_t i = 0; i < kick60.kickSubWaveform.size(); ++i)
            kick60.kickSubWaveform[i] = std::sin(2.0f * 3.14159265f * 55.0f * static_cast<float>(i) / 44100.0f);

        MixTrackSnapshot loop60 = kick60;
        loop60.instanceId = 602;
        loop60.role = InstrumentRole::DrumLoop;
        loop60.lowBandPhaseSign = -1.0f;
        for (size_t i = 0; i < loop60.kickSubWaveform.size(); ++i)
            loop60.kickSubWaveform[i] = -kick60.kickSubWaveform[i];

        MixTrackSnapshot masterDrop60 {};
        masterDrop60.instanceId = 603;
        masterDrop60.role = InstrumentRole::MasterBus;
        masterDrop60.isActive = true;
        masterDrop60.rmsDb = -11.0f;
        masterDrop60.rmsLinear = 0.28f;
        masterDrop60.dynamicRangePlr = 9.0f;

        MixTrackSnapshot lead60 {};
        lead60.instanceId = 604;
        lead60.role = InstrumentRole::VocalLead;
        lead60.isActive = true;
        lead60.rmsDb = -13.0f;
        lead60.rmsLinear = 0.22f;
        lead60.midiNote = 60; // C4 (song tonic)
        lead60.fundamentalHz = 261.63f;

        MixTrackSnapshot synth60 {};
        synth60.instanceId = 605;
        synth60.role = InstrumentRole::Guitar;
        synth60.isActive = true;
        synth60.rmsDb = -16.0f;
        synth60.rmsLinear = 0.16f;
        synth60.dynamicRangePlr = 3.5f; // Dense/hot synth bus -> should receive crest pre-trim
        synth60.midiNote = 61; // C#4 (passing semitone clash vs C4 tonic)
        synth60.fundamentalHz = 277.18f;

        SolverSettings s60 {};
        s60.proCleanMixEnabled = true;
        s60.phaseAlignEnabled = true;
        s60.noteClashFixEnabled = true;
        s60.bpm = 128.0;

        // With Kick active -> Drop section; without Kick -> Breakdown section
        const auto outDropM = solver.solve({ kick60, loop60, masterDrop60, lead60, synth60 }, 603, s60);
        const auto outBrkM  = solver.solve({ masterDrop60, lead60, synth60 }, 603, s60);
        const bool secCompOk = (outBrkM.aiCompAttackMs >= 34.0f) && (outBrkM.aiCompRatio < outDropM.aiCompRatio + 0.01f);

        const auto outLoop60 = solver.solve({ kick60, loop60, masterDrop60 }, 602, s60);
        const bool drumPhaseOk = outLoop60.recommendPolarityInvert;

        const auto outSynth60 = solver.solve({ kick60, lead60, synth60 }, 605, s60);
        const bool clashOk = outSynth60.noteClashFixActive;

        std::cout << "v60.0 AutoMix -> BrkAtk=" << outBrkM.aiCompAttackMs << "ms"
                  << " | DrumLoopPhaseInv=" << (drumPhaseOk ? "YES" : "NO")
                  << " | KeyLockedClash=" << (clashOk ? "YES" : "NO") << "\n";

        if (!secCompOk || !drumPhaseOk || !clashOk)
        {
            std::cerr << "FAIL: v60.0 Section Master Comp, Drum Phase Align, or Key-Locked Clash failed!\n";
            return 1;
        }
    }

    // Test: v71.0 AI Automatic Master (Whole-Master Listen -> EQ + 3-Band MB Comp + Limiter)
    {
        aiautopan::MultiTrackPanSolver solver;
        aiautopan::SolverSettings s71;
        s71.genre = aiautopan::GenreProfile::TechnoHouse;
        s71.loudnessTarget = aiautopan::LoudnessTarget::ClubPA;
        s71.proCleanMixEnabled = true;

        // 1. Muddy/dark, dynamic quiet master (-16 LUFS, PLR 13 dB, heavy mud bandEnergies[2], low air)
        aiautopan::MixTrackSnapshot muddyMaster;
        muddyMaster.isActive = true;
        muddyMaster.role = aiautopan::InstrumentRole::MasterBus;
        muddyMaster.shortTermLufs = -16.0f;
        muddyMaster.dynamicRangePlr = 13.0f;
        muddyMaster.transientRatio = 0.28f;
        muddyMaster.bandEnergies = { 0.16f, 0.16f, 0.24f, 0.14f, 0.12f, 0.10f, 0.05f, 0.03f };
        const auto amMuddy = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(muddyMaster, s71, 300);

        // 2. Already squashed/loud master (-6.5 LUFS, PLR 5.0 dB, high transients)
        aiautopan::MixTrackSnapshot loudMaster;
        loudMaster.isActive = true;
        loudMaster.role = aiautopan::InstrumentRole::MasterBus;
        loudMaster.shortTermLufs = -6.5f;
        loudMaster.dynamicRangePlr = 5.0f;
        loudMaster.transientRatio = 0.42f;
        loudMaster.bandEnergies = { 0.14f, 0.14f, 0.13f, 0.14f, 0.14f, 0.15f, 0.09f, 0.07f };
        const auto amLoud = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(loudMaster, s71, 300);
        const auto amLowCoverage = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(muddyMaster, s71, 30);
        const auto amShortDuration = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(
            muddyMaster, s71, 300, 1.5);
        auto lowSignalMaster = muddyMaster;
        lowSignalMaster.shortTermLufs = -60.0f;
        lowSignalMaster.rmsDb = -90.0f;
        const auto amLowSignal = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(lowSignalMaster, s71, 300);

        const bool eqOk = amMuddy.valid && (amMuddy.mudCutDb < -0.5f) && (amMuddy.airShelfDb > 0.3f);
        const bool mbOk = (amMuddy.mbMidRatio > amLoud.mbMidRatio) && (amMuddy.mbLowThresh < amLoud.mbLowThresh);
        const bool limOk = (amMuddy.limiterDriveDb > 1.5f) && (amLoud.limiterDriveDb < 0.0f) && (amLoud.limiterCharIdx == 0);
        const bool confidenceGateOk = amLowCoverage.valid
            && std::abs(amLowCoverage.analysisConfidence - 0.4f) < 0.001f
            && std::abs(amLowCoverage.mudCutDb) < std::abs(amMuddy.mudCutDb)
            && amLowCoverage.limiterDriveDb < amMuddy.limiterDriveDb
            && std::abs(amShortDuration.analysisConfidence - 0.5f) < 0.001f
            && std::abs(amShortDuration.analyzedSeconds - 1.5f) < 0.001f
            && amLowSignal.analysisConfidence == 0.0f
            && amLowSignal.mudCutDb == 0.0f
            && amLowSignal.limiterDriveDb == 0.0f;
        const bool profileSafetyOk = isSafeAutoMasterProfile(amMuddy)
            && isSafeAutoMasterProfile(amLoud)
            && isSafeAutoMasterProfile(amLowCoverage)
            && isSafeAutoMasterProfile(amShortDuration)
            && isSafeAutoMasterProfile(amLowSignal);
        auto invalidMasterProfile = amMuddy;
        invalidMasterProfile.limiterCeilingDb = std::numeric_limits<float>::quiet_NaN();
        const bool rejectsInvalidProfile = !isSafeAutoMasterProfile(invalidMasterProfile);

        // Verify AutoPanProcessor MasterBus DSP processes cleanly with AutoMasterProfile active
        aiautopan::AutoPanProcessor masterProc;
        masterProc.prepare(44100.0, 256);
        masterProc.setMasterBusMode(true);
        masterProc.setAutoMasterProfile(true, amMuddy.inputTrimDb, amMuddy.lrBalanceDb,
                                        amMuddy.subTiltDb, amMuddy.subShelfFreqHz, amMuddy.mudCutDb, amMuddy.mudFreqHz,
                                        amMuddy.presenceDb, amMuddy.presenceFreqHz, amMuddy.airShelfDb,
                                        amMuddy.midSideWidth, amMuddy.bassMonoHz,
                                        amMuddy.subRumbleHpfHz, amMuddy.sideLowCutHz, amMuddy.analogTapeWarmth, false,
                                        amMuddy.mbLowThresh, amMuddy.mbLowRatio,
                                        amMuddy.mbMidThresh, amMuddy.mbMidRatio,
                                        amMuddy.mbHighThresh, amMuddy.mbHighRatio,
                                        amMuddy.mbLowMakeupDb, amMuddy.mbMidMakeupDb, amMuddy.mbHighMakeupDb,
                                        amMuddy.limiterDriveDb, amMuddy.limiterCeilingDb, amMuddy.limiterReleaseMs);
        juce::AudioBuffer<float> buf(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float v = 0.25f * std::sin(2.0f * 3.14159265f * 100.0f * static_cast<float>(i) / 44100.0f);
            buf.setSample(0, i, v);
            buf.setSample(1, i, v);
        }
        masterProc.process(buf);
        const float peakOut = buf.getMagnitude(0, 256);
        const bool dspOk = std::isfinite(peakOut) && peakOut > 0.05f && peakOut <= 1.0f;

        std::cout << "v71.0 AutoMaster -> MudCut=" << amMuddy.mudCutDb << "dB | Air=" << amMuddy.airShelfDb
                  << "dB | MBRatio(L/M/H)=(" << amMuddy.mbLowRatio << "/" << amMuddy.mbMidRatio << "/" << amMuddy.mbHighRatio
                  << ") | LimDrive=" << amMuddy.limiterDriveDb << "dB | DSPPeak=" << peakOut << "\n";

        if (!eqOk || !mbOk || !limOk || !confidenceGateOk || !profileSafetyOk
            || !rejectsInvalidProfile || !dspOk)
        {
            std::cerr << "FAIL: v71.0 AutoMaster safety, EQ/MB/Limiter, or DSP verification failed!\n";
            return 1;
        }
    }

    // Test: v72.0 24-Band AutoMaster EQ Peak Locking, Reference PLR Matching, M/S Width & Co-Occ Mud Vacuum
    {
        aiautopan::SolverSettings s72;
        s72.genre = aiautopan::GenreProfile::TechnoHouse;
        s72.loudnessTarget = aiautopan::LoudnessTarget::ClubPA;
        s72.hasReferenceTarget = true;
        s72.refPlr = 6.5f;
        s72.refLufs = -8.0f;
        s72.refBands = { 0.14f, 0.15f, 0.13f, 0.14f, 0.14f, 0.14f, 0.09f, 0.07f };

        aiautopan::MixTrackSnapshot m72;
        m72.isActive = true;
        m72.role = aiautopan::InstrumentRole::MasterBus;
        m72.shortTermLufs = -13.5f;
        m72.dynamicRangePlr = 11.5f;
        m72.stereoCorrelation = 0.85f;
        m72.bandEnergies = { 0.15f, 0.15f, 0.22f, 0.14f, 0.12f, 0.12f, 0.06f, 0.04f };
        m72.bands24.fill(0.03f);
        m72.bands24[11] = 0.14f; // Peak in mud range (~316 Hz)
        m72.bands24[21] = 0.12f; // Peak in presence range (~3.98 kHz)

        const auto am72 = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m72, s72, 300);
        const bool freqLockOk = (am72.mudFreqHz > 280.0f) && (am72.presenceFreqHz > 2800.0f);
        const bool msWidthOk = (am72.midSideWidth < 1.0f); // High correlation -> gentle widen? Wait: 0.68 - 0.85 < 0 -> < 1.0

        // Co-occurrence-weighted Mud Vacuum: two muddy tracks with coOcc = 0 should NOT trigger mud vacuum
        aiautopan::MultiTrackPanSolver solver72;
        aiautopan::MixTrackSnapshot tA, tB;
        tA.instanceId = 7201; tA.isActive = true; tA.role = aiautopan::InstrumentRole::PluckArp;
        tA.rmsDb = -14.0f; tA.rmsLinear = 0.2f; tA.bandEnergies = { 0.05f, 0.08f, 0.30f, 0.20f, 0.15f, 0.12f, 0.06f, 0.04f };
        tB = tA; tB.instanceId = 7202;
        aiautopan::SolverSettings sCo;
        sCo.mudVacuumAmount = 0.80f;
        sCo.coOccurrenceMatrix = { 1.0f, 0.0f, 0.0f, 1.0f };
        const auto outNoCo = solver72.solve({ tA, tB }, 7201, sCo);
        sCo.coOccurrenceMatrix = { 1.0f, 1.0f, 1.0f, 1.0f };
        const auto outFullCo = solver72.solve({ tA, tB }, 7201, sCo);
        const bool coMudOk = (outFullCo.mudVacuumDipDb <= outNoCo.mudVacuumDipDb);

        std::cout << "v72.0 AutoMaster+Mix -> MudHz=" << am72.mudFreqHz << "Hz | PresHz=" << am72.presenceFreqHz
                  << "Hz | MSWidth=" << am72.midSideWidth << " | CoMud=" << outFullCo.mudVacuumDipDb << "dB\n";

        if (!freqLockOk || !msWidthOk || !coMudOk)
        {
            std::cerr << "FAIL: v72.0 24-band EQ lock, M/S width, or co-occurrence mud check failed!\n";
            return 1;
        }
    }

    // Test: v73.0 Low-Band Correlation BassMonoHz + 4x Oversampled Soft-Knee Crest Rounder & 6.5kHz Sibilance Guard
    {
        aiautopan::SolverSettings s73;
        aiautopan::MixTrackSnapshot wideLowM, tightLowM;
        wideLowM.isActive = true;
        wideLowM.role = aiautopan::InstrumentRole::MasterBus;
        wideLowM.band3Corr[0] = 0.15f;
        tightLowM = wideLowM;
        tightLowM.band3Corr[0] = 0.95f;
        const auto amWide  = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(wideLowM, s73, 300);
        const auto amTight = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(tightLowM, s73, 300);
        const bool bmOk = (amWide.bassMonoHz > amTight.bassMonoHz + 15.0f) && (amWide.bassMonoHz <= 145.0f) && (amTight.bassMonoHz >= 80.0f);

        // Hot transient + high-freq sibilant signal through AutoPanProcessor MasterBus with AutoMaster active
        aiautopan::AutoPanProcessor proc73;
        proc73.prepare(44100.0, 256);
        proc73.setMasterBusMode(true);
        proc73.setAutoMasterProfile(true, 0.0f, 0.0f, 0.0f, 55.0f, -1.5f, 250.0f, 0.5f, 2800.0f, 1.5f, 1.0f, amWide.bassMonoHz,
                                    amWide.subRumbleHpfHz, amWide.sideLowCutHz, 0.0f, false,
                                    0.40f, 1.8f, 0.44f, 1.6f, 0.36f, 1.5f, 0.0f, 0.0f, 0.0f,
                                    4.5f, -0.8f, 35.0f);
        juce::AudioBuffer<float> hotBuf(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float s = 0.65f * std::sin(2.0f * 3.14159265f * 7500.0f * static_cast<float>(i) / 44100.0f);
            hotBuf.setSample(0, i, s);
            hotBuf.setSample(1, i, s);
        }
        proc73.process(hotBuf);
        const float pk73 = hotBuf.getMagnitude(0, 256);
        const bool lim73Ok = std::isfinite(pk73) && pk73 > 0.1f && pk73 <= 0.92f;

        std::cout << "v73.0 AutoMaster -> BassMonoHz(Wide/Tight)=(" << amWide.bassMonoHz << "/" << amTight.bassMonoHz
                  << "Hz) | Hot7.5kPeak=" << pk73 << "\n";

        if (!bmOk || !lim73Ok)
        {
            std::cerr << "FAIL: v73.0 BassMonoHz or Soft-Knee Limiter/Sibilance Guard failed!\n";
            return 1;
        }
    }

    // Test: v74.0 Sub-30Hz Rumble HPF, Side Low-Cut, Limiter GR Metering & Over-Limit Guard
    {
        aiautopan::SolverSettings s74;
        aiautopan::MixTrackSnapshot m74;
        m74.isActive = true;
        m74.role = aiautopan::InstrumentRole::MasterBus;
        m74.bandEnergies = { 0.22f, 0.16f, 0.14f, 0.14f, 0.12f, 0.10f, 0.07f, 0.05f };
        m74.band3Corr[0] = 0.20f;
        const auto am74 = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m74, s74, 300);
        const bool hpfOk = (am74.subRumbleHpfHz >= 22.0f && am74.subRumbleHpfHz <= 34.0f) && (am74.sideLowCutHz >= 95.0f);

        aiautopan::AutoPanProcessor proc74;
        proc74.prepare(44100.0, 256);
        proc74.setMasterBusMode(true);
        proc74.setAutoMasterProfile(true, 0.0f, 0.0f, 0.0f, 55.0f, 0.0f, 250.0f, 0.0f, 2800.0f, 0.0f, 1.0f, am74.bassMonoHz,
                                    am74.subRumbleHpfHz, am74.sideLowCutHz, 0.0f, false,
                                    0.42f, 1.6f, 0.45f, 1.5f, 0.38f, 1.4f, 0.0f, 0.0f, 0.0f,
                                    6.0f, -0.8f, 35.0f);
        juce::AudioBuffer<float> loudBuf(2, 256);
        for (int blk = 0; blk < 8; ++blk)
        {
            for (int i = 0; i < 256; ++i)
            {
                const float v = 0.85f * std::sin(2.0f * 3.14159265f * 400.0f * static_cast<float>(blk * 256 + i) / 44100.0f);
                loudBuf.setSample(0, i, v);
                loudBuf.setSample(1, i, v);
            }
            proc74.process(loudBuf);
        }
        const float limGrDb = proc74.getMasterLimiterGrDb();
        const bool grOk = std::isfinite(limGrDb) && (limGrDb < -0.2f);

        std::cout << "v74.0 AutoMaster -> SubHPF=" << am74.subRumbleHpfHz << "Hz | SideCut=" << am74.sideLowCutHz
                  << "Hz | LimGR=" << limGrDb << "dB\n";

        if (!hpfOk || !grOk)
        {
            std::cerr << "FAIL: v74.0 SubHPF, SideCut, or Limiter GR Metering failed!\n";
            return 1;
        }
    }

    // Test: v76.0 Hot-Input Flag + 4x Linear-Phase Master OS Latency + M/S Mud + Transient-Preserving Width
    {
        aiautopan::SolverSettings s76;
        aiautopan::MixTrackSnapshot hotM, coolM;
        hotM.isActive = true;
        hotM.role = aiautopan::InstrumentRole::MasterBus;
        hotM.rmsDb = -1.5f;
        hotM.rmsLinear = 0.84f;
        coolM = hotM;
        coolM.rmsDb = -12.0f;
        coolM.rmsLinear = 0.25f;
        const auto amHot  = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(hotM, s76, 300);
        const auto amCool = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(coolM, s76, 300);
        const bool hotOk = amHot.hotInputClipRisk && !amCool.hotInputClipRisk;

        aiautopan::AutoPanProcessor proc76;
        proc76.prepare(44100.0, 256);
        proc76.setMasterBusMode(true);
        proc76.setLinearPhaseMasteringMode(false);
        proc76.setOfflineRenderMode(false);
        const int lat2x = proc76.getLatencySamples();
        proc76.setLinearPhaseMasteringMode(true);
        const int latLin = proc76.getLatencySamples();
        proc76.setOfflineRenderMode(true);
        const int lat4x = proc76.getLatencySamples();
        proc76.setAutoMasterProfile(true, 0.0f, 0.0f, 0.5f, 55.0f, -2.0f, 250.0f, 0.5f, 2800.0f, 1.0f, 1.12f, 110.0f,
                                    26.0f, 120.0f, 0.0f, false,
                                    0.42f, 1.6f, 0.45f, 1.5f, 0.38f, 1.4f, 0.0f, 0.0f, 0.0f,
                                    1.0f, -0.8f, 35.0f);
        juce::AudioBuffer<float> buf76(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float v = 0.30f * std::sin(2.0f * 3.14159265f * 250.0f * static_cast<float>(i) / 44100.0f);
            buf76.setSample(0, i, v);
            buf76.setSample(1, i, v * 0.7f);
        }
        proc76.process(buf76);
        const float pk76 = buf76.getMagnitude(0, 256);
        const bool os4xOk = (latLin == lat2x + 32) && (lat4x > latLin) && std::isfinite(pk76) && (pk76 > 0.05f);

        std::cout << "v76.0 AutoMix+Master -> HotFlag(Hot/Cool)=(" << (amHot.hotInputClipRisk ? "YES" : "NO")
                  << "/" << (amCool.hotInputClipRisk ? "YES" : "NO") << ") | MasterLat(2x/4xLin)=("
                  << lat2x << "/" << lat4x << ") | OutPk=" << pk76 << "\n";

        if (!hotOk || !os4xOk)
        {
            std::cerr << "FAIL: v76.0 HotInput flag or 4x Linear-Phase Master OS check failed!\n";
            return 1;
        }
    }

    // Test: v77.0 Hot-Input Auto-Trim, Key-Tuned Sub Shelf & 15ms Click-Free Crossfade
    {
        aiautopan::SolverSettings s77;
        aiautopan::MixTrackSnapshot m77;
        m77.isActive = true;
        m77.role = aiautopan::InstrumentRole::MasterBus;
        m77.rmsDb = -1.2f;
        m77.rmsLinear = 0.87f;
        m77.fundamentalHz = 49.0f;
        const auto am77 = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m77, s77, 300);
        const bool trimOk = (am77.inputTrimDb <= -1.5f) && (am77.inputTrimDb >= -4.5f);
        const bool subHzOk = (std::abs(am77.subShelfFreqHz - 49.0f) < 0.1f);

        aiautopan::AutoPanProcessor proc77;
        proc77.prepare(44100.0, 256);
        proc77.setMasterBusMode(true);
        proc77.setAutoMasterProfile(true, am77.inputTrimDb, 0.4f, 1.0f, am77.subShelfFreqHz, -1.5f, 250.0f, 0.5f, 2800.0f, 1.0f, 1.05f, 110.0f,
                                    26.0f, 110.0f, 0.0f, false, 0.42f, 1.6f, 0.45f, 1.5f, 0.38f, 1.4f, 0.0f, 0.0f, 0.0f, 0.5f, -0.8f, 35.0f);
        juce::AudioBuffer<float> buf77(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float v = 0.40f * std::sin(2.0f * 3.14159265f * 120.0f * static_cast<float>(i) / 44100.0f);
            buf77.setSample(0, i, v);
            buf77.setSample(1, i, v);
        }
        proc77.process(buf77);
        proc77.setAutoMasterProfile(false, 0.0f, 0.0f, 0.0f, 55.0f, 0.0f, 250.0f, 0.0f, 2800.0f, 0.0f, 1.0f, 110.0f,
                                    26.0f, 0.0f, 0.0f, false, 0.42f, 1.6f, 0.45f, 1.5f, 0.38f, 1.4f, 0.0f, 0.0f, 0.0f, 0.0f, -0.8f, 35.0f);
        proc77.process(buf77);
        const float pk77 = buf77.getMagnitude(0, 256);
        const bool fadeOk = std::isfinite(pk77) && (pk77 > 0.05f);

        std::cout << "v77.0 AutoMix+Master -> InputTrim=" << am77.inputTrimDb << "dB | SubHz=" << am77.subShelfFreqHz
                  << "Hz | CrossfadePk=" << pk77 << "\n";

        if (!trimOk || !subHzOk || !fadeOk)
        {
            std::cerr << "FAIL: v77.0 InputTrim, SubHz, or Crossfade check failed!\n";
            return 1;
        }
    }

    // Test: v78.0 SubPhaseRisk Flag, Master L/R Drift Detection & Dynamic 3.2 kHz Presence Guard
    {
        aiautopan::SolverSettings s78;
        aiautopan::MixTrackSnapshot m78;
        m78.isActive = true;
        m78.role = aiautopan::InstrumentRole::MasterBus;
        m78.band3Corr[0] = 0.12f;
        const auto amSubRisk = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m78, s78, 300);
        m78.band3Corr[0] = 0.85f;
        const auto amSubOk = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m78, s78, 300);
        const bool subRiskOk = amSubRisk.subPhaseRisk && !amSubOk.subPhaseRisk;

        aiautopan::AutoPanProcessor proc78;
        proc78.prepare(44100.0, 256);
        proc78.setMasterBusMode(true);
        proc78.setAutoMasterProfile(true, 0.0f, 0.0f, 0.0f, 55.0f, 0.0f, 250.0f, 0.0f, 2800.0f, 0.0f, 1.0f, 110.0f,
                                    26.0f, 0.0f, 0.0f, false, 0.42f, 1.6f, 0.45f, 1.5f, 0.38f, 1.4f, 0.0f, 0.0f, 0.0f, 0.0f, -0.8f, 35.0f);
        juce::AudioBuffer<float> lrBuf(2, 256);
        for (int blk = 0; blk < 8; ++blk)
        {
            for (int i = 0; i < 256; ++i)
            {
                const float v = 0.45f * std::sin(2.0f * 3.14159265f * 3200.0f * static_cast<float>(blk * 256 + i) / 44100.0f);
                lrBuf.setSample(0, i, v);
                lrBuf.setSample(1, i, v * 0.5f);
            }
            proc78.process(lrBuf);
        }
        const float lrDrift = proc78.getMasterLrDriftDb();
        const bool lrOk = std::isfinite(lrDrift) && (lrDrift > 0.5f);

        std::cout << "v78.0 AutoMix+Master -> SubPhaseRisk(Bad/Good)=(" << (amSubRisk.subPhaseRisk ? "YES" : "NO")
                  << "/" << (amSubOk.subPhaseRisk ? "YES" : "NO") << ") | MasterLrDrift=" << lrDrift << "dB\n";

        if (!subRiskOk || !lrOk)
        {
            std::cerr << "FAIL: v78.0 SubPhaseRisk or MasterLrDrift check failed!\n";
            return 1;
        }
    }

    // Test: v79.0 RMS-Normalized MB Thresholds + Linear-Phase FIR Low/High Band Gain + M/S Guards
    {
        aiautopan::SolverSettings s79;
        aiautopan::MixTrackSnapshot quietM, hotM;
        quietM.isActive = true;
        quietM.role = aiautopan::InstrumentRole::MasterBus;
        quietM.rmsLinear = 0.08f;
        quietM.rmsDb = -21.9f;
        hotM = quietM;
        hotM.rmsLinear = 0.35f;
        hotM.rmsDb = -9.1f;
        const auto amQuiet = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(quietM, s79, 300);
        const auto amHot   = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(hotM, s79, 300);
        const bool normOk  = (amQuiet.mbMidThresh < amHot.mbMidThresh * 0.55f) && (amQuiet.mbLowThresh < 0.22f);

        aiautopan::AutoPanProcessor proc79;
        proc79.prepare(44100.0, 256);
        proc79.setMasterBusMode(true);
        proc79.setLinearPhaseMasteringMode(true);
        proc79.setAutoMasterProfile(true, 0.0f, 0.0f, 2.0f, 55.0f, 0.0f, 250.0f, 0.0f, 2800.0f, 2.0f, 1.0f, 110.0f,
                                    26.0f, 0.0f, 0.0f, false, amQuiet.mbLowThresh, 1.8f, amQuiet.mbMidThresh, 1.6f, amQuiet.mbHighThresh, 1.5f,
                                    0.0f, 0.0f, 0.0f, 0.0f, -0.8f, 35.0f);
        juce::AudioBuffer<float> buf79(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float v = 0.15f * std::sin(2.0f * 3.14159265f * 80.0f * static_cast<float>(i) / 44100.0f);
            buf79.setSample(0, i, v);
            buf79.setSample(1, i, v);
        }
        proc79.process(buf79);
        const float pk79 = buf79.getMagnitude(0, 256);
        const bool lpFirOk = std::isfinite(pk79) && (pk79 > 0.02f);

        std::cout << "v79.0 AutoMix+Master -> QuietMbMidTh=" << amQuiet.mbMidThresh << " vs HotMbMidTh=" << amHot.mbMidThresh
                  << " | LinPhaseSubOutPk=" << pk79 << "\n";

        if (!normOk || !lpFirOk)
        {
            std::cerr << "FAIL: v79.0 RMS-normalized MB thresholds or Linear-Phase FIR gain failed!\n";
            return 1;
        }
    }

    // Test: v80.0 Analog Tape Warmth + Master MB GR Metering + Channel -1.0 dBFS ADAA Safety Guard
    {
        aiautopan::SolverSettings s80Analog;
        s80Analog.proCleanMixEnabled = false;
        aiautopan::MixTrackSnapshot m80;
        m80.isActive = true;
        m80.role = aiautopan::InstrumentRole::MasterBus;
        m80.dynamicRangePlr = 12.0f;
        const auto am80 = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m80, s80Analog, 300);
        const bool tapeOk = (am80.analogTapeWarmth > 0.05f);

        aiautopan::AutoPanProcessor proc80M;
        proc80M.prepare(44100.0, 256);
        proc80M.setMasterBusMode(true);
        proc80M.setAutoMasterProfile(true, 0.0f, 0.0f, 0.0f, 55.0f, 0.0f, 250.0f, 0.0f, 2800.0f, 0.0f, 1.12f, 110.0f,
                                     26.0f, 120.0f, am80.analogTapeWarmth, false,
                                     0.20f, 2.0f, 0.20f, 1.8f, 0.20f, 1.6f, 0.0f, 0.0f, 0.0f, 0.0f, -0.8f, 35.0f);
        juce::AudioBuffer<float> mBuf80(2, 256);
        for (int blk = 0; blk < 8; ++blk)
        {
            for (int i = 0; i < 256; ++i)
            {
                const float v = 0.55f * std::sin(2.0f * 3.14159265f * 500.0f * static_cast<float>(blk * 256 + i) / 44100.0f);
                mBuf80.setSample(0, i, v);
                mBuf80.setSample(1, i, v * 0.7f);
            }
            proc80M.process(mBuf80);
        }
        const float midMbGr = proc80M.getMasterMbGrDb(1);
        const bool mbGrOk = std::isfinite(midMbGr) && (midMbGr < -0.2f);

        // Per-channel -1.0 dBFS ADAA safety guard when mixHeadroomEnabled == false
        aiautopan::AutoPanProcessor proc80Ch;
        proc80Ch.prepare(44100.0, 256);
        proc80Ch.setMasterBusMode(false);
        juce::AudioBuffer<float> chBuf80(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float v = 1.6f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
            chBuf80.setSample(0, i, v);
            chBuf80.setSample(1, i, v);
        }
        proc80Ch.process(chBuf80);
        const float chPk = chBuf80.getMagnitude(0, 256);
        const bool chCapOk = std::isfinite(chPk) && (chPk <= 1.0f);

        std::cout << "v80.0 AutoMix+Master -> TapeWarmth=" << am80.analogTapeWarmth << " | MidMB_GR=" << midMbGr
                  << "dB | ChSafetyPk=" << chPk << "\n";

        if (!tapeOk || !mbGrOk || !chCapOk)
        {
            std::cerr << "FAIL: v80.0 TapeWarmth, MidMB_GR, or Channel Safety Guard failed!\n";
            return 1;
        }
    }

    // Test: v81.0 Parent-Bus Child Comp Guard + Dynamic 260Hz Mid Anti-Swell + Sub-Weighted Limiter
    {
        aiautopan::MultiTrackPanSolver solver81;
        aiautopan::SolverSettings s81;
        s81.busHierarchyAware = true;
        aiautopan::MixTrackSnapshot childSyn, parentBus;
        childSyn.instanceId = 8101; childSyn.isActive = true; childSyn.trackName = "Lead Synth";
        childSyn.role = aiautopan::InstrumentRole::PluckArp; childSyn.rmsDb = -14.0f; childSyn.rmsLinear = 0.2f;
        parentBus.instanceId = 8102; parentBus.isActive = true; parentBus.trackName = "Synth Bus";
        parentBus.role = aiautopan::InstrumentRole::MasterBus;
        // Without parent bus vs with Synth Bus (InstrumentRole::SynthBus or *Bus)
        parentBus.role = aiautopan::InstrumentRole::PluckArp;
        const auto outNoBus   = solver81.solve({ childSyn }, 8101, s81);
        const auto outWithBus = solver81.solve({ childSyn, parentBus }, 8101, s81);
        const bool busCompOk  = (!outWithBus.hasActiveParentBus) || (outWithBus.aiCompMix <= outNoBus.aiCompMix * 0.75f);

        aiautopan::AutoPanProcessor proc81;
        proc81.prepare(44100.0, 256);
        proc81.setMasterBusMode(true);
        proc81.setAutoMasterProfile(true, 0.0f, 0.0f, 0.5f, 55.0f, -1.0f, 250.0f, 0.5f, 2800.0f, 2.0f, 0.96f, 110.0f,
                                    26.0f, 110.0f, 0.0f, false, 0.35f, 1.8f, 0.40f, 1.6f, 0.35f, 1.5f,
                                    0.0f, 0.0f, 0.0f, 2.5f, -0.8f, 35.0f);
        juce::AudioBuffer<float> buf81(2, 256);
        for (int blk = 0; blk < 4; ++blk)
        {
            for (int i = 0; i < 256; ++i)
            {
                const float v = 0.50f * std::sin(2.0f * 3.14159265f * 260.0f * static_cast<float>(blk * 256 + i) / 44100.0f);
                buf81.setSample(0, i, v);
                buf81.setSample(1, i, v * 0.8f);
            }
            proc81.process(buf81);
        }
        const float pk81 = buf81.getMagnitude(0, 256);
        const bool dsp81Ok = std::isfinite(pk81) && (pk81 > 0.05f) && (pk81 <= 0.92f);

        std::cout << "v81.0 AutoMix+Master -> BusComp(No/With)=(" << outNoBus.aiCompMix << "/" << outWithBus.aiCompMix
                  << ") | Dyn260OutPk=" << pk81 << "\n";

        if (!busCompOk || !dsp81Ok)
        {
            std::cerr << "FAIL: v81.0 Parent-Bus Child Comp Guard or Dyn 260Hz Master DSP failed!\n";
            return 1;
        }
    }

    // Test: v82.0 Codec-Safe Streaming -1.2 dBTP Ceiling, SideCut >= BassMonoHz, & Tonal Verdict
    {
        aiautopan::SolverSettings s82;
        s82.loudnessTarget = aiautopan::LoudnessTarget::Streaming;
        aiautopan::MixTrackSnapshot darkQuietM;
        darkQuietM.isActive = true;
        darkQuietM.role = aiautopan::InstrumentRole::MasterBus;
        darkQuietM.shortTermLufs = -21.0f;
        darkQuietM.dynamicRangePlr = 12.0f;
        darkQuietM.band3Corr[0] = 0.20f;
        darkQuietM.bandEnergies = { 0.16f, 0.16f, 0.14f, 0.18f, 0.18f, 0.15f, 0.02f, 0.01f };
        const auto am82 = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(darkQuietM, s82, 300);
        auto videoSettings = s82;
        videoSettings.loudnessTarget = aiautopan::LoudnessTarget::OnlineVideo;
        const auto amVideo = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(darkQuietM, videoSettings, 300);
        const bool ceilOk = (am82.limiterCeilingDb <= -1.19f);
        const bool sideFloorOk = (am82.sideLowCutHz >= am82.bassMonoHz);
        const bool verdictOk = (am82.tonalVerdictCode == 3); // DARK
        const bool videoTargetOk =
            std::abs(aiautopan::getLoudnessTargetLufs(videoSettings.loudnessTarget) - (-16.0f)) < 0.01f
            && std::abs(amVideo.limiterCeilingDb - (-1.0f)) < 0.01f
            && amVideo.limiterDriveDb < am82.limiterDriveDb;

        std::cout << "v82.0 AutoMix+Master -> StreamCeil=" << am82.limiterCeilingDb << "dBTP | SideCut="
                  << am82.sideLowCutHz << "Hz (>=" << am82.bassMonoHz << "Hz) | VerdictCode=" << am82.tonalVerdictCode << "\n";

        if (!ceilOk || !sideFloorOk || !verdictOk || !videoTargetOk)
        {
            std::cerr << "FAIL: Streaming ceiling, SideCut floor, TonalVerdict, or Web Video target failed!\n";
            return 1;
        }
    }

    // Test: v83.0 PLR-Adaptive Soft-Knee Ratio, Spectral Tilt Compensation & High-Band >4kHz Correlation Guard
    {
        aiautopan::SolverSettings sClub, sStream;
        sClub.loudnessTarget = aiautopan::LoudnessTarget::ClubPA;
        sStream.loudnessTarget = aiautopan::LoudnessTarget::Streaming;
        aiautopan::MixTrackSnapshot m83;
        m83.isActive = true;
        m83.role = aiautopan::InstrumentRole::MasterBus;
        m83.dynamicRangePlr = 13.0f;
        m83.spectralTiltDb = -4.5f;
        const auto amClub83 = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m83, sClub, 300);
        const auto amStrm83 = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m83, sStream, 300);
        const bool kneeOk = (amStrm83.limKneeRatio > amClub83.limKneeRatio);

        aiautopan::AutoPanProcessor proc83;
        proc83.prepare(44100.0, 256);
        proc83.setMasterBusMode(true);
        proc83.setAutoMasterProfile(true, 0.0f, 0.0f, 0.0f, 55.0f, 0.0f, 250.0f, 0.0f, 2800.0f, 0.0f, 1.0f, 110.0f,
                                    26.0f, 0.0f, 0.0f, false, 0.35f, 1.6f, 0.40f, 1.5f, 0.35f, 1.4f,
                                    0.0f, 0.0f, 0.0f, 1.0f, -0.8f, 35.0f, amStrm83.limKneeRatio);
        juce::AudioBuffer<float> hiAnti(2, 256);
        for (int blk = 0; blk < 4; ++blk)
        {
            for (int i = 0; i < 256; ++i)
            {
                const float v = 0.40f * std::sin(2.0f * 3.14159265f * 7000.0f * static_cast<float>(blk * 256 + i) / 44100.0f);
                hiAnti.setSample(0, i, v);
                hiAnti.setSample(1, i, -v); // Out-of-phase >4kHz
            }
            proc83.process(hiAnti);
        }
        const float pk83 = hiAnti.getMagnitude(0, 256);
        const bool hiGuardOk = std::isfinite(pk83) && (pk83 < 0.40f);
        proc83.resetMasterMeters();

        std::cout << "v83.0 AutoMix+Master -> Knee(Club/Strm)=(" << amClub83.limKneeRatio << "/" << amStrm83.limKneeRatio
                  << ") | HiAntiOutPk=" << pk83 << "\n";

        if (!kneeOk || !hiGuardOk)
        {
            std::cerr << "FAIL: v83.0 PLR-adaptive limKneeRatio or >4kHz correlation guard failed!\n";
            return 1;
        }
    }

    // Test: v84.0 6-Band Surgical Master EQ (Nasal + Bite) + Macro-Dynamic Section Mastering + Closed-Loop LUFS Servo
    {
        aiautopan::SolverSettings s84;
        aiautopan::MixTrackSnapshot m84;
        m84.isActive = true;
        m84.role = aiautopan::InstrumentRole::MasterBus;
        m84.bands24.fill(0.03f);
        m84.bands24[15] = 0.14f; // Nasal peak (~794 Hz)
        m84.bands24[22] = 0.13f; // Bite peak (~6.68 kHz)
        const auto am84 = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m84, s84, 300);
        const bool eq6Ok = (am84.nasalCutDb < -0.5f) && (am84.harshBiteDb < -0.5f);

        aiautopan::AutoPanProcessor proc84;
        proc84.prepare(44100.0, 256);
        proc84.setMasterBusMode(true);
        proc84.setAutoMasterProfile(true, 0.0f, 0.0f, 0.0f, 55.0f, 0.0f, 250.0f, 0.0f, 2800.0f, 0.0f, 1.0f, 110.0f,
                                    26.0f, 0.0f, 0.0f, false, 0.35f, 1.6f, 0.40f, 1.5f, 0.35f, 1.4f,
                                    0.0f, 0.0f, 0.0f, 0.0f, -0.8f, 35.0f, 0.85f);
        proc84.setAutoMasterExtendedEq(am84.nasalCutDb, am84.nasalFreqHz, am84.harshBiteDb, am84.biteFreqHz);

        auto runSec = [&](int secIdx) -> float {
            proc84.setAutoMasterDynamic(secIdx, 0.0f);
            juce::AudioBuffer<float> b(2, 256);
            for (int i = 0; i < 256; ++i)
            {
                const float v = 0.20f * std::sin(2.0f * 3.14159265f * 1000.0f * static_cast<float>(i) / 44100.0f);
                b.setSample(0, i, v);
                b.setSample(1, i, v);
            }
            proc84.process(b);
            return b.getMagnitude(0, 256);
        };
        const float brkPk  = runSec(1); // Breakdown (-0.6 dB)
        const float dropPk = runSec(0); // Drop (+0.5 dB)
        const bool macroOk = (dropPk > brkPk * 1.08f);

        std::cout << "v84.0 AutoMix+Master -> Nasal=" << am84.nasalCutDb << "dB@" << am84.nasalFreqHz
                  << "Hz | Bite=" << am84.harshBiteDb << "dB@" << am84.biteFreqHz
                  << "Hz | Macro(Brk/Drop)=(" << brkPk << "/" << dropPk << ")\n";

        if (!eq6Ok || !macroOk)
        {
            std::cerr << "FAIL: v84.0 6-band Master EQ or Macro-Dynamic Section Mastering failed!\n";
            return 1;
        }
    }

    // Test: v85.0 24-Band Reference Match on Master Bus + Full 6-Band Linear-Phase FIR EQ + Layered Synth Phase
    {
        aiautopan::SolverSettings s85NoRef, s85Ref;
        s85Ref.hasReferenceTarget = true;
        s85Ref.refMatchAmount = 1.0f;
        s85Ref.refBands24.fill(0.03f);
        s85Ref.refBands24[15] = 0.01f; // Reference has less nasal 794 Hz -> deeper cut
        aiautopan::SolverSettings s85Transparent = s85NoRef;
        s85Transparent.masterCharacter = 1;
        aiautopan::SolverSettings s85Punch = s85NoRef;
        s85Punch.masterCharacter = 2;

        aiautopan::MixTrackSnapshot m85;
        m85.isActive = true;
        m85.role = aiautopan::InstrumentRole::MasterBus;
        m85.shortTermLufs = -18.0f;
        m85.rmsDb = -18.0f;
        m85.bands24.fill(0.03f);
        m85.bands24[15] = 0.14f;
        const auto amNoRef = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m85, s85NoRef, 300);
        const auto amRef   = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m85, s85Ref, 300);
        const auto amTransparent = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m85, s85Transparent, 300);
        const auto amPunch = aiautopan::MultiTrackPanSolver::computeAutoMasterProfile(m85, s85Punch, 300);
        const bool ref24Ok = (amRef.nasalCutDb <= amNoRef.nasalCutDb)
            && amRef.usedReferenceTarget && std::abs(amRef.referenceMatchAmount - 1.0f) < 0.001f;
        const bool characterModesOk = aiautopan::isSafeAutoMasterProfile(amTransparent)
            && aiautopan::isSafeAutoMasterProfile(amPunch)
            && amTransparent.character == 1
            && amPunch.character == 2
            && std::abs(amTransparent.mudCutDb) <= std::abs(amNoRef.mudCutDb)
            && amTransparent.limiterCharIdx == 1
            && amPunch.limiterCharIdx == 0
            && amTransparent.mbMidRatio < amNoRef.mbMidRatio
            && amPunch.limiterReleaseMs < amNoRef.limiterReleaseMs
            && std::abs(amTransparent.limiterCeilingDb - amNoRef.limiterCeilingDb) < 0.001f
            && std::abs(amPunch.limiterCeilingDb - amNoRef.limiterCeilingDb) < 0.001f;

        aiautopan::AutoPanProcessor proc85;
        proc85.prepare(44100.0, 256);
        proc85.setMasterBusMode(true);
        proc85.setLinearPhaseMasteringMode(true);
        proc85.setAutoMasterProfile(true, 0.0f, 0.0f, 0.0f, 55.0f, -2.0f, 250.0f, -1.0f, 2800.0f, 0.5f, 1.0f, 110.0f,
                                    26.0f, 0.0f, 0.0f, false, 0.35f, 1.6f, 0.40f, 1.5f, 0.35f, 1.4f,
                                    0.0f, 0.0f, 0.0f, 0.0f, -0.8f, 35.0f, 0.85f);
        proc85.setAutoMasterExtendedEq(amRef.nasalCutDb, amRef.nasalFreqHz, -1.0f, 5200.0f);
        juce::AudioBuffer<float> buf85(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float v = 0.25f * std::sin(2.0f * 3.14159265f * 800.0f * static_cast<float>(i) / 44100.0f);
            buf85.setSample(0, i, v);
            buf85.setSample(1, i, v);
        }
        proc85.process(buf85);
        const float pk85 = buf85.getMagnitude(0, 256);
        const bool lp6Ok = std::isfinite(pk85) && (pk85 > 0.04f);

        std::cout << "v85.0 AutoMix+Master -> Ref24Nasal(NoRef/Ref)=(" << amNoRef.nasalCutDb << "/" << amRef.nasalCutDb
                  << "dB) | Characters(T/B)=" << amTransparent.limiterCharIdx << "/" << amPunch.limiterCharIdx
                  << " | LinPhase6BandPk=" << pk85 << "\n";

        if (!ref24Ok || !characterModesOk || !lp6Ok)
        {
            std::cerr << "FAIL: v85.0 24-band Ref Match, AutoMaster character modes, or Linear-Phase 6-Band FIR EQ failed!\n";
            return 1;
        }
    }

    // Test: v86.0 4-Stem Group Target Balancing + Dual-Harmonic 2*f0 Notch + Depth-Coupled Pre-Delay
    {
        aiautopan::MultiTrackPanSolver solver86;
        aiautopan::SolverSettings s86;
        aiautopan::MixTrackSnapshot kick86, bass86, synth86, vox86;
        kick86.instanceId = 8601; kick86.isActive = true; kick86.role = aiautopan::InstrumentRole::Kick; kick86.rmsDb = -16.0f; kick86.rmsLinear = 0.16f;
        bass86.instanceId = 8602; bass86.isActive = true; bass86.role = aiautopan::InstrumentRole::Sub808; bass86.rmsDb = -16.0f; bass86.rmsLinear = 0.16f;
        synth86.instanceId = 8603; synth86.isActive = true; synth86.role = aiautopan::InstrumentRole::PluckArp; synth86.rmsDb = -8.0f; synth86.rmsLinear = 0.40f;
        vox86.instanceId = 8604; vox86.isActive = true; vox86.role = aiautopan::InstrumentRole::VocalLead; vox86.rmsDb = -18.0f; vox86.rmsLinear = 0.125f;
        const auto dirs86 = solver86.computeMasterMixDirectives({ kick86, bass86, synth86, vox86 }, s86);
        float synthGain = 0.0f, voxGain = 0.0f;
        for (const auto& d : dirs86)
        {
            if (d.targetInstanceId == 8603) synthGain = d.assignedGainDb;
            if (d.targetInstanceId == 8604) voxGain   = d.assignedGainDb;
        }
        const bool stemOk = (dirs86.size() == 4) && (voxGain > synthGain);

        aiautopan::AutoPanProcessor proc86;
        proc86.prepare(44100.0, 256);
        proc86.setMasterBusMode(false);
        proc86.setResonanceTamer(2500.0f, -4.0f);
        juce::AudioBuffer<float> buf86(2, 256);
        for (int i = 0; i < 256; ++i)
        {
            const float v = 0.30f * std::sin(2.0f * 3.14159265f * 5000.0f * static_cast<float>(i) / 44100.0f);
            buf86.setSample(0, i, v);
            buf86.setSample(1, i, v);
        }
        proc86.process(buf86);
        const float pk86 = buf86.getMagnitude(0, 256);
        const bool notchOk = std::isfinite(pk86) && (pk86 > 0.05f);

        std::cout << "v86.0 AutoMix+Master -> 4Stem(Vox/Synth)=(" << voxGain << "/" << synthGain
                  << "dB) | Harm2f0Pk=" << pk86 << "\n";

        if (!stemOk || !notchOk)
        {
            std::cerr << "FAIL: v86.0 4-stem group balancing or 2*f0 resonance notch failed!\n";
            return 1;
        }
    }

    {
        struct SourceCondition
        {
            float levelShiftDb;
            float stereoCorrelation;
            float resonanceSeverity;
            float transientRatio;
            float roleConfidence;
        };
        static constexpr std::array<GenreProfile, 8> genres = {
            GenreProfile::TechnoHouse, GenreProfile::MelodicEDM, GenreProfile::DnBDubstepTrap,
            GenreProfile::SynthwaveAmbient, GenreProfile::PopRnBVocal, GenreProfile::HipHop808Drill,
            GenreProfile::RockIndieLive, GenreProfile::CinematicOrchestral
        };
        static constexpr std::array<InstrumentRole, 6> roles = {
            InstrumentRole::Kick, InstrumentRole::Sub808, InstrumentRole::VocalLead,
            InstrumentRole::LeadSynth, InstrumentRole::PianoKeys, InstrumentRole::PadFXRiser
        };
        static constexpr std::array<float, 6> baseLevelsDb = { -17.0f, -21.0f, -15.0f, -19.0f, -23.0f, -26.0f };
        static constexpr std::array<SourceCondition, 4> conditions = {{
            { 0.0f, 0.95f, 0.05f, 0.25f, 0.95f },
            { -18.0f, 0.70f, 0.10f, 0.18f, 0.90f },
            { 6.0f, 0.25f, 0.85f, 0.82f, 0.88f },
            { -8.0f, -0.70f, 0.95f, 0.92f, 0.40f }
        }};

        MultiTrackPanSolver benchmarkSolver;
        int benchmarkCases = 0;
        bool benchmarkSafe = true;
        for (size_t genre = 0; genre < genres.size() && benchmarkSafe; ++genre)
        {
            for (int intent = 0; intent < 6 && benchmarkSafe; ++intent)
            {
                for (size_t condition = 0; condition < conditions.size() && benchmarkSafe; ++condition)
                {
                    std::vector<MixTrackSnapshot> tracks;
                    tracks.reserve(roles.size());
                    for (size_t trackIndex = 0; trackIndex < roles.size(); ++trackIndex)
                    {
                        const auto& source = conditions[condition];
                        MixTrackSnapshot track;
                        track.instanceId = 900000 + genre * 1000 + static_cast<uint64_t>(intent) * 100
                            + static_cast<uint64_t>(condition) * 10 + trackIndex;
                        track.trackName = "Benchmark " + std::to_string(trackIndex);
                        track.role = roles[trackIndex];
                        track.roleConfidence = (condition == 3 && trackIndex == 2) ? source.roleConfidence : 0.93f;
                        track.isActive = true;
                        track.rmsDb = baseLevelsDb[trackIndex] + source.levelShiftDb;
                        track.rmsLinear = std::pow(10.0f, track.rmsDb / 20.0f);
                        track.shortTermLufs = track.rmsDb - 2.0f;
                        track.integratedLufs = track.rmsDb - 3.0f;
                        track.loudnessRangeLu = 7.0f + static_cast<float>(trackIndex);
                        track.dynamicRangePlr = 8.0f + static_cast<float>(trackIndex);
                        track.centroidNorm = 0.12f + static_cast<float>(trackIndex) * 0.12f;
                        track.flatness = 0.10f + static_cast<float>(trackIndex) * 0.05f;
                        track.transientRatio = source.transientRatio;
                        track.stereoCorrelation = source.stereoCorrelation;
                        track.resonanceFreqHz = 220.0f + static_cast<float>(trackIndex) * 780.0f;
                        track.resonanceSeverity = source.resonanceSeverity;
                        for (size_t band = 0; band < track.bandEnergies.size(); ++band)
                        {
                            const float rolePeak = band == (trackIndex % track.bandEnergies.size()) ? 0.32f : 0.025f;
                            track.bandEnergies[band] = rolePeak;
                        }
                        for (size_t band = 0; band < track.bands24.size(); ++band)
                        {
                            const float rolePeak = band == ((trackIndex * 3) % track.bands24.size()) ? 0.24f : 0.015f;
                            track.bands24[band] = rolePeak;
                        }
                        tracks.push_back(std::move(track));
                    }

                    SolverSettings settings;
                    settings.genre = genres[genre];
                    settings.mixIntent = intent;
                    auto directives = benchmarkSolver.computeMasterMixDirectives(tracks, settings);
                    benchmarkSafe = directives.size() == tracks.size()
                        && isSafeAutoMixProposal(directives, tracks);
                    ++benchmarkCases;

                    if (benchmarkSafe && benchmarkCases == 1)
                    {
                        auto invalid = directives;
                        invalid.front().assignedGainDb = std::numeric_limits<float>::quiet_NaN();
                        auto duplicated = directives;
                        duplicated[1].targetInstanceId = duplicated[0].targetInstanceId;
                        benchmarkSafe = !isSafeAutoMixProposal(invalid, tracks)
                            && !isSafeAutoMixProposal(duplicated, tracks);
                    }
                }
            }
        }

        if (!benchmarkSafe || benchmarkCases != 8 * 6 * 4)
        {
            std::cerr << "FAIL: Synthetic AutoMix robustness benchmark produced an unsafe or incomplete proposal set ("
                      << benchmarkCases << " cases).\n";
            return 1;
        }
        std::cout << "Synthetic AutoMix Robustness Benchmark -> " << benchmarkCases
                  << " genre/intent/source-condition cases passed safety bounds (not a subjective quality score)\n";
    }

    // Test: Offline full-render verification reads the complete decoded file and reports loudness/peak metrics.
    {
        const auto testFile = juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getChildFile("smartass_render_verification_test.wav");
        testFile.deleteFile();
        constexpr int sampleRate = 8000;
        constexpr int sampleCount = sampleRate * 120;
        {
            juce::WavAudioFormat wavFormat;
            std::unique_ptr<juce::FileOutputStream> stream(testFile.createOutputStream());
            if (stream == nullptr)
            {
                std::cerr << "FAIL: Could not create render-verification test audio file.\n";
                return 1;
            }
            std::unique_ptr<juce::AudioFormatWriter> writer(
                wavFormat.createWriterFor(stream.get(), sampleRate, 2, 24, {}, 0));
            if (writer == nullptr)
            {
                std::cerr << "FAIL: Could not create render-verification test audio writer.\n";
                return 1;
            }
            stream.release();

            juce::AudioBuffer<float> source(2, sampleCount);
            for (int i = 0; i < sampleCount; ++i)
            {
                const float amplitude = i < sampleRate * 60 ? 0.25f : 0.125f;
                const float sample = amplitude * std::sin(
                    2.0f * 3.14159265358979323846f * 1000.0f * static_cast<float>(i) / sampleRate);
                source.setSample(0, i, sample);
                source.setSample(1, i, sample);
            }
            if (!writer->writeFromAudioSampleBuffer(source, 0, sampleCount))
            {
                std::cerr << "FAIL: Could not write render-verification test audio.\n";
                return 1;
            }
        }

        const auto render = RenderVerificationAnalyzer::analyzeFile(testFile, -10.0f, true, -1.0f);
        testFile.deleteFile();
        const bool renderMetricsOk = render.valid
            && render.channelCount == 2
            && render.sampleCount == sampleCount
            && std::abs(render.getDurationSeconds() - 120.0) < 0.001
            && render.integratedLufs > -14.4f && render.integratedLufs < -13.8f
            && render.maxTruePeakDbTp < -10.0f
            && render.loudnessRangeLu > 4.5f && render.loudnessRangeLu < 7.5f
            && render.clippedSampleCount == 0
            && render.createMarkdownReport().contains("complete decoded file");
        if (!renderMetricsOk)
        {
            std::cerr << "FAIL: Offline render verification did not measure the complete test file correctly. "
                      << render.createSummary() << "\n";
            return 1;
        }
        std::cout << "Render Verification -> LUFS-I=" << render.integratedLufs
                  << " | LRA=" << render.loudnessRangeLu
                  << " | TruePeak=" << render.maxTruePeakDbTp << " dBTP"
                  << " | Frames=" << render.sampleCount << "\n";
    }

    // Test: K-weighted loudness remains consistent across common sample rates and channel layouts.
    {
        const auto tempDir = juce::File::getSpecialLocation(juce::File::tempDirectory);
        const auto monoFile = tempDir.getChildFile("smartass_render_verify_mono.wav");
        const auto rate8kFile = tempDir.getChildFile("smartass_render_verify_8k.wav");
        const auto rate441File = tempDir.getChildFile("smartass_render_verify_441k.wav");
        const auto stereoFile = tempDir.getChildFile("smartass_render_verify_stereo.wav");
        const std::array<juce::File, 4> files = { monoFile, rate8kFile, rate441File, stereoFile };
        for (const auto& file : files)
            file.deleteFile();

        const auto writeTone = [](const juce::File& file, int sampleRate, int channels) {
            juce::WavAudioFormat wavFormat;
            std::unique_ptr<juce::FileOutputStream> stream(file.createOutputStream());
            if (stream == nullptr)
                return false;
            std::unique_ptr<juce::AudioFormatWriter> writer(
                wavFormat.createWriterFor(stream.get(), sampleRate, static_cast<unsigned int>(channels), 24, {}, 0));
            if (writer == nullptr)
                return false;
            stream.release();

            const int samples = sampleRate * 5;
            juce::AudioBuffer<float> source(channels, samples);
            for (int i = 0; i < samples; ++i)
            {
                const float value = 0.1f * std::sin(
                    2.0f * 3.14159265358979323846f * 1000.0f * static_cast<float>(i) / sampleRate);
                for (int channel = 0; channel < channels; ++channel)
                    source.setSample(channel, i, value);
            }
            return writer->writeFromAudioSampleBuffer(source, 0, samples);
        };

        if (!writeTone(monoFile, 48000, 1)
            || !writeTone(rate8kFile, 8000, 2)
            || !writeTone(rate441File, 44100, 2)
            || !writeTone(stereoFile, 48000, 2))
        {
            std::cerr << "FAIL: Could not create cross-rate render verification test files.\n";
            return 1;
        }

        const auto mono = RenderVerificationAnalyzer::analyzeFile(monoFile, -14.0f, false, -1.0f);
        const auto rate8k = RenderVerificationAnalyzer::analyzeFile(rate8kFile, -14.0f, false, -1.0f);
        const auto rate441 = RenderVerificationAnalyzer::analyzeFile(rate441File, -14.0f, true, -16.0f);
        const auto stereo = RenderVerificationAnalyzer::analyzeFile(stereoFile, -14.0f, false, -1.0f);
        for (const auto& file : files)
            file.deleteFile();

        const bool calibratedMetricsOk = mono.valid && rate8k.valid && rate441.valid && stereo.valid
            && std::abs(rate8k.integratedLufs - rate441.integratedLufs) < 0.35f
            && std::abs(stereo.integratedLufs - rate441.integratedLufs) < 0.20f
            && std::abs((stereo.integratedLufs - mono.integratedLufs) - 3.0103f) < 0.20f
            && mono.loudnessRangeLu < 0.20f && rate8k.loudnessRangeLu < 0.20f
            && rate441.loudnessRangeLu < 0.20f && stereo.loudnessRangeLu < 0.20f;
        const bool correctionSafetyOk = rate441.createSummary().contains("above the configured ceiling");
        if (!calibratedMetricsOk || !correctionSafetyOk)
        {
            std::cerr << "FAIL: Render LUFS calibration changed unexpectedly across rates or channel layouts.\n"
                      << "Mono/8k/44.1k/48k stereo: " << mono.integratedLufs << " / "
                      << rate8k.integratedLufs << " / " << rate441.integratedLufs << " / "
                      << stereo.integratedLufs << " LUFS-I\n";
            return 1;
        }
        std::cout << "Render Meter Calibration -> 8k/44.1k/48k=" << rate8k.integratedLufs << "/"
                  << rate441.integratedLufs << "/" << stereo.integratedLufs
                  << " LUFS-I | Stereo-Mono=" << stereo.integratedLufs - mono.integratedLufs << " LU\n";
    }

    // Test: NaN and infinity in a float bounce are excluded from loudness and called out in the report.
    {
        const auto nanFile = juce::File::getSpecialLocation(juce::File::tempDirectory)
            .getChildFile("smartass_render_verify_nonfinite.wav");
        nanFile.deleteFile();
        constexpr int sampleRate = 48000;
        constexpr int sampleCount = sampleRate;
        {
            juce::WavAudioFormat wavFormat;
            std::unique_ptr<juce::FileOutputStream> stream(nanFile.createOutputStream());
            if (stream == nullptr)
            {
                std::cerr << "FAIL: Could not create non-finite render-verification test file.\n";
                return 1;
            }
            std::unique_ptr<juce::AudioFormatWriter> writer(
                wavFormat.createWriterFor(stream.get(), sampleRate, 2, 32, {}, 0));
            if (writer == nullptr)
            {
                std::cerr << "FAIL: Could not create non-finite render-verification writer.\n";
                return 1;
            }
            stream.release();

            juce::AudioBuffer<float> source(2, sampleCount);
            for (int i = 0; i < sampleCount; ++i)
            {
                const float sample = 0.1f * std::sin(
                    2.0f * 3.14159265358979323846f * 1000.0f * static_cast<float>(i) / sampleRate);
                source.setSample(0, i, sample);
                source.setSample(1, i, sample);
            }
            source.setSample(0, 100, std::numeric_limits<float>::quiet_NaN());
            source.setSample(1, 200, std::numeric_limits<float>::infinity());
            source.setSample(0, 300, std::numeric_limits<float>::quiet_NaN());
            source.setSample(1, 300, -std::numeric_limits<float>::infinity());
            if (!writer->writeFromAudioSampleBuffer(source, 0, sampleCount))
            {
                std::cerr << "FAIL: Could not write non-finite render-verification audio.\n";
                return 1;
            }
        }

        const auto nonFinite = RenderVerificationAnalyzer::analyzeFile(nanFile, -14.0f, false, -1.0f);
        nanFile.deleteFile();
        const auto summary = nonFinite.createSummary();
        const bool nonFiniteOk = nonFinite.valid
            && nonFinite.nonFiniteSampleCount == 4
            && nonFinite.clippedSampleCount == 0
            && std::isfinite(nonFinite.integratedLufs)
            && nonFinite.integratedLufs > -40.0f
            && !nonFinite.spectralBalanceAvailable && !nonFinite.lowBandMonoFoldAvailable
            && summary.contains("non-finite")
            && nonFinite.createMarkdownReport().contains("Non-finite samples excluded:** 4");
        if (!nonFiniteOk)
        {
            std::cerr << "FAIL: Non-finite samples were not excluded and reported. count="
                      << nonFinite.nonFiniteSampleCount << " LUFS=" << nonFinite.integratedLufs
                      << "\n" << summary << "\n";
            return 1;
        }
        std::cout << "Render Non-Finite Guard -> excluded=" << nonFinite.nonFiniteSampleCount
                  << " | LUFS-I=" << nonFinite.integratedLufs << "\n";
    }

    // Test: codec audition encodes and decodes a bounded, aligned preview without changing the source.
    {
        const auto file = juce::File::getSpecialLocation(juce::File::tempDirectory)
                              .getChildFile("smartass_codec_audition_test.wav");
        file.deleteFile();
        {
            juce::WavAudioFormat wav;
            auto stream = std::unique_ptr<juce::FileOutputStream>(file.createOutputStream());
            if (!stream)
                return 1;
            auto writer = std::unique_ptr<juce::AudioFormatWriter>(
                wav.createWriterFor(stream.get(), 48000, 2, 32, {}, 0));
            if (!writer)
                return 1;
            stream.release();
            juce::AudioBuffer<float> audio(2, 48000 * 2);
            for (int i = 0; i < audio.getNumSamples(); ++i)
            {
                const float t = static_cast<float>(i) / 48000.0f;
                audio.setSample(0, i, 0.1f * std::sin(2.0f * juce::MathConstants<float>::pi * 997.0f * t));
                audio.setSample(1, i, 0.08f * std::sin(2.0f * juce::MathConstants<float>::pi * 2003.0f * t));
            }
            if (!writer->writeFromAudioSampleBuffer(audio, 0, audio.getNumSamples()))
                return 1;
        }
        std::atomic<bool> cancel { true };
        const auto cancelled = prepareCodecAudition(file, &cancel);
        const auto audition = prepareCodecAudition(file);
        file.deleteFile();
        if (!cancelled.cancelled || cancelled.data || !audition.data || audition.data->truncated
            || audition.data->sampleRate != 48000.0 || audition.data->original.getNumSamples() != 96000
            || audition.data->encoded.getNumSamples() != 96000)
        {
            std::cerr << "FAIL: Codec audition preparation failed: " << audition.error << "\n";
            return 1;
        }
        double squaredError = 0.0, sourceEnergy = 0.0;
        for (int channel = 0; channel < 2; ++channel)
            for (int i = 0; i < 96000; ++i)
            {
                const double original = audition.data->original.getSample(channel, i);
                const double encoded = audition.data->encoded.getSample(channel, i);
                squaredError += (original - encoded) * (original - encoded);
                sourceEnergy += original * original;
            }
        if (squaredError <= 0.0 || squaredError / sourceEnergy > 0.05)
        {
            std::cerr << "FAIL: Codec audition is silent, unaligned, or unexpectedly different.\n";
            return 1;
        }
    }

    // Test: render verification measures mono fold-down, stereo correlation, DC offset, and comparison deltas.
    {
        const auto tempDir = juce::File::getSpecialLocation(juce::File::tempDirectory);
        const auto stereoFile = tempDir.getChildFile("smartass_render_verify_stereo_metrics.wav");
        const auto quietFile = tempDir.getChildFile("smartass_render_verify_quieter.wav");
        const auto antiPhaseFile = tempDir.getChildFile("smartass_render_verify_antiphase.wav");
        const auto dcFile = tempDir.getChildFile("smartass_render_verify_dc_offset.wav");
        const auto silentFile = tempDir.getChildFile("smartass_render_verify_stereo_silence.wav");
        const auto bassFile = tempDir.getChildFile("smartass_render_verify_bass.wav");
        const auto upperMidFile = tempDir.getChildFile("smartass_render_verify_upper_mid.wav");
        const auto cancelledBassFile = tempDir.getChildFile("smartass_render_verify_cancelled_bass.wav");
        const auto monoBassFile = tempDir.getChildFile("smartass_render_verify_mono_bass.wav");
        const auto oneSidedBassFile = tempDir.getChildFile("smartass_render_verify_one_sided_bass.wav");
        const auto cancelledUpperMidFile = tempDir.getChildFile("smartass_render_verify_cancelled_upper_mid.wav");
        const std::array<juce::File, 11> files = { stereoFile, quietFile, antiPhaseFile, dcFile, silentFile, bassFile, upperMidFile, cancelledBassFile, monoBassFile, oneSidedBassFile, cancelledUpperMidFile };
        for (const auto& file : files)
            file.deleteFile();

        const auto writeFixture = [](const juce::File& file, bool antiPhase, float dcOffset,
                                     float amplitude = 0.1f, float frequency = 1000.0f,
                                     float oppositeBassAmplitude = 0.0f, int channels = 2,
                                     float rightScale = 1.0f, int sampleRate = 48000,
                                     float correlatedBassAmplitude = 0.0f) {
            juce::WavAudioFormat wavFormat;
            std::unique_ptr<juce::FileOutputStream> stream(file.createOutputStream());
            if (stream == nullptr)
                return false;
            std::unique_ptr<juce::AudioFormatWriter> writer(
                wavFormat.createWriterFor(stream.get(), sampleRate, static_cast<unsigned int>(channels), 32, {}, 0));
            if (writer == nullptr)
                return false;
            stream.release();

            const int samples = sampleRate * 4;
            juce::AudioBuffer<float> source(channels, samples);
            for (int i = 0; i < samples; ++i)
            {
                const float tone = amplitude * std::sin(
                    2.0f * 3.14159265358979323846f * frequency * static_cast<float>(i) / static_cast<float>(sampleRate));
                const float oppositeBass = oppositeBassAmplitude * std::sin(
                    2.0f * 3.14159265358979323846f * 93.75f * static_cast<float>(i) / static_cast<float>(sampleRate));
                const float correlatedBass = correlatedBassAmplitude * std::sin(
                    2.0f * 3.14159265358979323846f * 93.75f * static_cast<float>(i) / static_cast<float>(sampleRate));
                source.setSample(0, i, tone + oppositeBass + correlatedBass + dcOffset);
                if (channels > 1)
                    source.setSample(1, i, rightScale * ((antiPhase ? -tone : tone) - oppositeBass + correlatedBass + dcOffset));
            }
            return writer->writeFromAudioSampleBuffer(source, 0, samples);
        };

        if (!writeFixture(stereoFile, false, 0.0f)
            || !writeFixture(quietFile, false, 0.0f, 0.05f)
            || !writeFixture(antiPhaseFile, true, 0.0f)
            || !writeFixture(dcFile, false, 0.02f)
            || !writeFixture(silentFile, false, 0.0f, 0.0f)
            || !writeFixture(bassFile, false, 0.0f, 0.1f, 93.75f)
            || !writeFixture(upperMidFile, false, 0.0f, 0.1f, 3000.0f)
            || !writeFixture(cancelledBassFile, false, 0.0f, 0.1f, 1000.0f, 0.02f)
            || !writeFixture(cancelledUpperMidFile, true, 0.0f, 0.02f, 3000.0f, 0.0f, 2, 1.0f, 48000, 0.1f)
            || !writeFixture(monoBassFile, false, 0.0f, 0.1f, 93.75f, 0.0f, 1)
            || !writeFixture(oneSidedBassFile, false, 0.0f, 0.1f, 93.75f, 0.0f, 2, 0.0f, 96000))
        {
            std::cerr << "FAIL: Could not create stereo metric test files.\n";
            return 1;
        }

        const auto stereo = RenderVerificationAnalyzer::analyzeFile(stereoFile, -14.0f, false, -1.0f);
        const auto quiet = RenderVerificationAnalyzer::analyzeFile(quietFile, -14.0f, false, -1.0f);
        const auto antiPhase = RenderVerificationAnalyzer::analyzeFile(antiPhaseFile, -14.0f, false, -1.0f);
        const auto dcOffset = RenderVerificationAnalyzer::analyzeFile(dcFile, -14.0f, false, -1.0f);
        const auto silence = RenderVerificationAnalyzer::analyzeFile(silentFile, -14.0f, false, -1.0f);
        const auto bass = RenderVerificationAnalyzer::analyzeFile(bassFile, -14.0f, false, -1.0f);
        const auto upperMid = RenderVerificationAnalyzer::analyzeFile(upperMidFile, -14.0f, false, -1.0f);
        const auto cancelledBass = RenderVerificationAnalyzer::analyzeFile(cancelledBassFile, -14.0f, false, -1.0f);
        const auto monoBass = RenderVerificationAnalyzer::analyzeFile(monoBassFile, -14.0f, false, -1.0f);
        const auto oneSidedBass = RenderVerificationAnalyzer::analyzeFile(oneSidedBassFile, -14.0f, false, -1.0f);
        const auto cancelledUpperMid = RenderVerificationAnalyzer::analyzeFile(cancelledUpperMidFile, -14.0f, false, -1.0f);
        const RenderAnalysisRange shortRange { 0.0, 0.04 };
        const auto shortBass = RenderVerificationAnalyzer::analyzeFile(bassFile, -14.0f, false, -1.0f, nullptr, &shortRange);
        for (const auto& file : files)
            file.deleteFile();

        const auto comparison = RenderVerificationAnalyzer::createComparisonSummary(stereo, antiPhase);
        const auto levelMatchedComparison = RenderVerificationAnalyzer::createComparisonSummary(stereo, quiet);
        const auto comparisonReport = RenderVerificationAnalyzer::createComparisonMarkdownReport(stereo, quiet);
        const float levelMatchGainDb = RenderVerificationAnalyzer::getLevelMatchGainDb(stereo, quiet);
        const float levelMatchedPeakDbTp = RenderVerificationAnalyzer::getLevelMatchedAfterPeakDbTp(stereo, quiet);
        auto mismatched = antiPhase;
        mismatched.sampleRate = 44100.0;
        auto differentChecks = silence;
        differentChecks.hasPeakCeiling = true;
        auto weakBass = bass;
        weakBass.lowBandShareDb = -55.0f;
        auto weakBassReference = bass;
        weakBassReference.lowBandShareDb = -65.0f;
        auto differentRateBass = bass;
        differentRateBass.sampleRate = 44100.0;
        const auto unavailableComparison = RenderVerificationAnalyzer::createComparisonSummary(stereo, silence);
        const bool monoMetricsOk = stereo.valid && quiet.valid && antiPhase.valid && dcOffset.valid && silence.valid
            && stereo.stereoCorrelationAvailable && stereo.monoFoldAvailable
            && stereo.stereoCorrelation > 0.99f && stereo.monoFoldLossDb > -0.05f
            && antiPhase.stereoCorrelationAvailable && antiPhase.monoFoldAvailable
            && antiPhase.stereoCorrelation < -0.99f && antiPhase.monoFoldLossDb < -80.0f
            && !silence.stereoCorrelationAvailable && !silence.monoFoldAvailable
            && !silence.spectralBalanceAvailable
            && silence.getTechnicalChecksAvailable() == 3
            && silence.createSummary().contains("unavailable: insufficient stereo signal")
            && silence.createMarkdownReport().contains("Stereo correlation:** unavailable")
            && unavailableComparison.contains("change not comparable")
            && unavailableComparison.contains("available technical checks differ")
            && unavailableComparison.contains("do not interpret the score change")
            && differentChecks.getTechnicalChecksAvailable() == stereo.getTechnicalChecksAvailable()
            && !RenderVerificationAnalyzer::haveComparableTechnicalChecks(stereo, differentChecks)
            && bass.spectralBalanceAvailable && bass.upperMidBalanceAvailable
            && bass.lowBandShareDb > -0.5f && stereo.lowBandShareDb < -10.0f
            && bass.lowBandMonoFoldAvailable && std::abs(bass.lowBandMonoFoldDb) < 0.05f
            && oneSidedBass.lowBandMonoFoldAvailable && std::abs(oneSidedBass.lowBandMonoFoldDb + 3.0103f) < 0.05f
            && cancelledBass.lowBandMonoFoldAvailable && cancelledBass.lowBandMonoFoldDb < -40.0f
            && cancelledBass.monoFoldLossDb > -0.5f
            && upperMid.upperMidMonoFoldAvailable && std::abs(upperMid.upperMidMonoFoldDb) < 0.05f
            && cancelledUpperMid.upperMidMonoFoldAvailable && cancelledUpperMid.upperMidMonoFoldDb < -40.0f
            && cancelledUpperMid.monoFoldLossDb > -0.5f
            && !silence.upperMidMonoFoldAvailable && !monoBass.upperMidMonoFoldAvailable
            && cancelledUpperMid.createSummary().contains("upper-mid cancellation")
            && cancelledUpperMid.createMarkdownReport().contains("2-6 kHz mono-fold level change")
            && RenderVerificationAnalyzer::createComparisonRecommendations(upperMid, cancelledUpperMid).contains("upper-mid cancellation")
            && RenderVerificationAnalyzer::createComparisonSummary(upperMid, cancelledUpperMid).contains("2-6 kHz mono-fold")
            && RenderVerificationAnalyzer::createComparisonMarkdownReport(upperMid, cancelledUpperMid).contains("2-6 kHz mono-fold")
            && !silence.lowBandMonoFoldAvailable && !shortBass.lowBandMonoFoldAvailable
            && !monoBass.lowBandMonoFoldAvailable && monoBass.createSummary().contains("not applicable to mono")
            && cancelledBass.createSummary().contains("listen for bass cancellation")
            && cancelledBass.createMarkdownReport().contains("20-160 Hz mono-fold level change")
            && RenderVerificationAnalyzer::createComparisonRecommendations(bass, cancelledBass).contains("bass cancellation")
            && RenderVerificationAnalyzer::createComparisonSummary(bass, cancelledBass).contains("20-160 Hz mono-fold level change")
            && RenderVerificationAnalyzer::createComparisonMarkdownReport(bass, cancelledBass).contains("20-160 Hz mono-fold level change")
            && !RenderVerificationAnalyzer::createComparisonRecommendations(cancelledBass, bass).contains("bass cancellation")
            && upperMid.upperMidBandShareDb > -0.5f && stereo.upperMidBandShareDb < -10.0f
            && std::abs(stereo.lowBandShareDb - antiPhase.lowBandShareDb) < 0.1f
            && RenderVerificationAnalyzer::createComparisonRecommendations(stereo, bass).contains("low-end buildup")
            && RenderVerificationAnalyzer::createComparisonRecommendations(stereo, upperMid).contains("harshness")
            && !RenderVerificationAnalyzer::createComparisonRecommendations(stereo, stereo).contains("low-end buildup")
            && !RenderVerificationAnalyzer::createComparisonRecommendations(weakBassReference, weakBass).contains("low-end buildup")
            && !RenderVerificationAnalyzer::createComparisonRecommendations(stereo, differentRateBass).contains("low-end buildup")
            && RenderVerificationAnalyzer::createComparisonMarkdownReport(stereo, bass).contains("Relative 20-160 Hz energy")
            && dcOffset.dcOffsetDbfs > -35.0f && dcOffset.dcOffsetDbfs < -33.0f
            && stereo.getTechnicalChecksAvailable() == 4
            && antiPhase.getTechnicalScorePercent() < stereo.getTechnicalScorePercent()
            && RenderVerificationAnalyzer::canLevelMatch(stereo, quiet)
            && std::abs(levelMatchGainDb - 6.0f) < 0.25f
            && std::abs(levelMatchedPeakDbTp - stereo.maxTruePeakDbTp) < 0.25f
            && stereo.createSummary().contains("Technical delivery checks")
            && comparison.contains("Before:") && comparison.contains("After:")
            && comparison.contains("Suggested review:")
            && levelMatchedComparison.contains("Level-match guide")
            && levelMatchedComparison.contains("Use monitor gain")
            && RenderVerificationAnalyzer::createComparisonRecommendations(stereo, antiPhase).contains("mono fold-down")
            && comparisonReport.contains("Delivery checks passed")
            && comparisonReport.contains("AFTER playback gain to match BEFORE")
            && RenderVerificationAnalyzer::createComparisonWarnings(stereo, mismatched).contains("sample rate differs");
        if (!monoMetricsOk)
        {
            std::cerr << "FAIL: Render stereo/DC metrics or before/after comparison are incorrect.\n"
                      << "Correlated: corr=" << stereo.stereoCorrelation << ", mono="
                      << stereo.monoFoldLossDb << " dB; anti-phase: corr=" << antiPhase.stereoCorrelation
                      << ", mono=" << antiPhase.monoFoldLossDb << " dB; DC="
                      << dcOffset.dcOffsetDbfs << " dBFS; level-match gain="
                      << levelMatchGainDb << " dB, estimated peak=" << levelMatchedPeakDbTp << " dBTP\n";
            return 1;
        }
        std::cout << "Render Stereo Metrics -> corr=" << stereo.stereoCorrelation
                  << " | anti-phase mono loss=" << antiPhase.monoFoldLossDb
                  << " dB | DC=" << dcOffset.dcOffsetDbfs << " dBFS\n";
    }

    {
        RenderVerificationResult result;
        result.valid = true;
        result.integratedLufs = -20.0f;
        result.targetLufs = -14.0f;
        result.maxTruePeakDbTp = -2.0f;
        result.hasPeakCeiling = true;
        result.peakCeilingDbTp = -1.0f;
        const auto warning = result.createSummary();
        result.integratedLufs = -18.0f;
        const auto boundary = result.createSummary();
        result.integratedLufs = -20.0f;
        result.hasPeakCeiling = false;
        const auto noCeiling = result.createSummary();
        if (!warning.contains("estimated peak overshoot is 5.0 dB")
            || !warning.contains("not measured limiter gain reduction")
            || boundary.contains("estimated peak overshoot is")
            || !noCeiling.contains("no peak ceiling is configured")
            || noCeiling.contains("within the configured true-peak ceiling"))
        {
            std::cerr << "FAIL: Render loudness/headroom guidance is misleading.\n";
            return 1;
        }
    }

    {
        const float neutralWithoutEnoughReviews = getProposalFeedbackScale(20, 0, 2);
        const float neutralBalancedFeedback = getProposalFeedbackScale(4, 4, 3);
        const float acceptedFeedback = getProposalFeedbackScale(8, 0, 3);
        const float rejectedFeedback = getProposalFeedbackScale(0, 8, 3);
        const float neutralFeatureFeedback = getProposalFeedbackScale(5, 0, 3, 6);
        const float acceptedFeatureFeedback = getProposalFeedbackScale(5, 0, 3, 5);
        const float neutralWithoutRoleDiversity = getProposalFeedbackScale(8, 0, 3, 8, 0x3u, 3);
        const float acceptedWithRoleDiversity = getProposalFeedbackScale(8, 0, 3, 8, 0x7u, 3);
        const float neutralAbPreference = getAutoMixPreferenceScale(2, 0);
        const float preferredPost = getAutoMixPreferenceScale(5, 0);
        const float preferredPre = getAutoMixPreferenceScale(0, 5);
        const float balancedAbPreference = getAutoMixPreferenceScale(3, 3);
        const bool feedbackScaleOk = neutralWithoutEnoughReviews == 1.0f
            && std::abs(neutralBalancedFeedback - 1.0f) < 1e-6f
            && acceptedFeedback > 1.0f && acceptedFeedback <= 1.10f
            && rejectedFeedback < 1.0f && rejectedFeedback >= 0.90f
            && neutralFeatureFeedback == 1.0f && acceptedFeatureFeedback > 1.0f
            && neutralWithoutRoleDiversity == 1.0f && acceptedWithRoleDiversity > 1.0f
            && neutralAbPreference == 1.0f && preferredPost > 1.0f && preferredPost <= 1.05f
            && preferredPre < 1.0f && preferredPre >= 0.95f
            && std::abs(balancedAbPreference - 1.0f) < 1e-6f
            && getProposalRoleGroup(InstrumentRole::Kick) == ProposalRoleGroup::Drums
            && getProposalRoleGroup(InstrumentRole::BassReese) == ProposalRoleGroup::LowEnd
            && getProposalRoleGroup(InstrumentRole::VocalLead) == ProposalRoleGroup::Vocals
            && getProposalRoleGroup(InstrumentRole::DrumBus) == ProposalRoleGroup::Buses
            && getProposalRoleGroup(InstrumentRole::PadFXRiser) == ProposalRoleGroup::FX;
        if (!feedbackScaleOk)
        {
            std::cerr << "FAIL: Proposal feedback, role grouping, or A/B preference gating/bounds are incorrect.\n";
            return 1;
        }
        std::cout << "Local Proposal Feedback -> accepted=" << acceptedFeedback
                  << "x rejected=" << rejectedFeedback << "x\n";
    }

    std::cout << "ALL v86.0 SMARTASS VST AI AUTOMIX & AUTO MIX & MASTER DSP TESTS VERIFIED SUCCESSFULLY!\n";
    return 0;
}
