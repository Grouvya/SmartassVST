#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include "AudioFeatures.h"
#include "BroadbandPhaseAlignment.h"
#include "ClosedLoopMixCorrection.h"
#include "DynamicMasking.h"
#include "InstrumentClassifier.h"
#include "MixDecisionExplainer.h"
#include "MultiTrackPanSolver.h"
#include "OnnxRoleClassifier.h"
#include "OnnxStemSeparator.h"
#include "RenderVerification.h"
#include "RoleLearning.h"
#include "../DSP/AutoPanProcessor.h"
#include "../DSP/SpectralAnalyzer.h"
#include "../DSP/TruePeakLimiter.h"
#include "../DSP/WindowedSincKernel.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace aiautopan
{

enum class BatchOutputFormat : int
{
    Wav24 = 0,
    Wav16 = 1,
    Wav32Float = 2,
    Flac24 = 3
};

enum class BatchMixVariant : int
{
    FullMix = 0,
    Instrumental,
    VocalUp,
    Acapella
};

struct BatchRenderOptions
{
    GenreProfile genre = GenreProfile::PopRnBVocal;
    LoudnessTarget loudnessTarget = LoudnessTarget::Streaming;
    BatchOutputFormat format = BatchOutputFormat::Wav24;
    bool exportIndividualStems = false;
    bool exportMixVariants = false;
    bool exportJsonReport = false;
    bool normalizeExactLufs = true;
    bool tpdfDither = true;
    bool linearPhaseMaster = true;
    float refMatchPercent = 0.65f;
    float exportTailSeconds = 0.0f; // Optional 0-4s tail padding so reverb/delay tails decay cleanly
    // Extra measure-and-correct renders (0 disables). Each one re-solves using what the
    // previous render measured, and the best-measuring render is the one kept.
    int closedLoopPasses = 0;
    BatchMixVariant mixVariant = BatchMixVariant::FullMix;
    std::shared_ptr<const std::vector<SharedTrackDirective>> fixedPlan;
    // Immutable snapshot of the user's role corrections; shared so a render thread never sees edits.
    std::shared_ptr<const RoleCorrectionStore> learnedRoles;
    // Internal to the closed loop: corrective settings and this pass's slice of the progress bar.
    MixCorrectionPlan correction;
    float progressOffset = 0.0f;
    float progressScale = 1.0f;
    std::string neuralStemModelPath; // Optional ONNX 4-stem model path for single-mix neural stem separation
};

struct BatchStemSummary
{
    std::string name;
    int role = 0;
    std::string roleName;
    float roleConfidence = 0.0f;
    float pan = 0.0f;
    float gainDb = 0.0f;
    float widthPercent = 0.0f;
    float hpfHz = 0.0f;
    std::array<float, 6> eq6Db {};
    std::vector<std::string> reasons;
};

struct BatchRenderResult
{
    bool success = false;
    bool cancelled = false;
    int renderedStemCount = 0;
    int exportedStemFilesCount = 0;
    int64_t totalRenderedSamples = 0;
    double sampleRate = 44100.0;
    float masterIntegratedLufs = -70.0f;
    float masterLoudnessRangeLu = 0.0f;
    float masterMaxTruePeakDbTp = -90.0f;
    std::string exportedStemsDir;
    std::string summaryReport;
    RenderVerificationResult verification;
    std::vector<BatchStemSummary> stems;
    int closedLoopRenders = 0;               // Analysis renders performed, including the baseline.
    float baselinePenalty = 0.0f;            // Measured penalty before any correction.
    float finalPenalty = 0.0f;               // Measured penalty of the render that was kept.
    MixCorrectionPlan appliedCorrection;     // Empty when the baseline render was kept.
    bool loudnessLimitedByPeak = false;
    float loudnessShortfallLu = 0.0f;
    std::vector<std::string> alternateMixFiles;
    std::vector<SharedTrackDirective> approvedPlan;
    std::vector<std::string> alignmentWarnings;
    bool neuralSeparationUsed = false;
};

// Attempts optional ONNX 4-stem separation for a mixed stereo buffer when a model path is provided.
// Falls back gracefully (returns valid=false) when ONNX Runtime is absent or the model fails to load.
inline OnnxStemSeparator::SeparatedStems trySeparateNeuralStemsForBatch(
    const juce::AudioBuffer<float>& stereoMix,
    double sampleRate,
    const std::string& onnxModelPath)
{
    OnnxStemSeparator::SeparatedStems empty;
    if (onnxModelPath.empty() || stereoMix.getNumChannels() < 2 || stereoMix.getNumSamples() <= 0)
        return empty;
    OnnxStemSeparator sep;
    if (!sep.isRuntimeCompiledIn() || !sep.loadModel(onnxModelPath))
        return empty;
    (void) sampleRate;
    return sep.separateOffline(stereoMix);
}

inline bool isConfidentVocalMixStem(const MixTrackSnapshot& track) noexcept
{
    return (track.role == InstrumentRole::VocalLead
            || track.role == InstrumentRole::BackingVocals
            || track.role == InstrumentRole::ChoirEnsemble
            || track.role == InstrumentRole::VocalBus)
        && track.roleConfidence >= 0.60f;
}

inline bool includeStemInMixVariant(const MixTrackSnapshot& track, BatchMixVariant variant) noexcept
{
    const bool vocal = isConfidentVocalMixStem(track);
    switch (variant)
    {
        case BatchMixVariant::FullMix:
        case BatchMixVariant::VocalUp:
            return true;
        case BatchMixVariant::Instrumental:
            return !vocal;
        case BatchMixVariant::Acapella:
            return vocal;
    }
    return false;
}

/**
 * v44.0 / v45.0 Offline Multi-Stem AI Mix & Master Batch Renderer.
 * Supports background execution with progress & cancel, individual AI-mixed stem export,
 * WAV (16/24/32-float) & 24-bit FLAC, closed-loop LUFS target normalization,
 * and psychoacoustic F-weighted TPDF noise-shaped dithering.
 */
class OfflineBatchStemRenderer
{
    class CheckedOutputStream final : public juce::FileOutputStream
    {
    public:
        CheckedOutputStream(const juce::File& file, juce::Result& result)
            : juce::FileOutputStream(file), status(result) {}
        ~CheckedOutputStream() override
        {
            flush();
            status = getStatus();
        }
    private:
        juce::Result& status;
    };

    friend struct OfflineBatchStemRendererTestAccess;

    static MixTrackSnapshot analyzeStem(const juce::AudioBuffer<float>& audio,
                                        const std::string& name, uint64_t instanceId,
                                        bool singleStem, double sampleRate,
                                        SpectralAnalyzer& analyzer, InstrumentClassifier& classifier,
                                        const std::atomic<bool>* cancelFlag = nullptr,
                                        const OnnxRoleClassifier* onnxClassifier = nullptr)
    {
        constexpr int blockSize = 512;
        analyzer.reset(sampleRate);
        const int length = audio.getNumSamples();
        const float* left = audio.getReadPointer(0);
        const float* right = audio.getReadPointer(1);
        AudioFeatures accum {};
        accum.bandEnergies.fill(0.0f);
        accum.bands24.fill(0.0f);
        accum.centroidNorm = accum.flatness = accum.transientRatio = 0.0f;
        accum.stereoCorrelation = accum.rmsLinear = accum.shortTermLufs = 0.0f;
        accum.dynamicRangePlr = accum.spectralTiltDb = accum.resonanceSeverity = 0.0f;
        int activeBlocks = 0;
        float peakRms = 0.0f;
        int pulseBlocks = 0;
        float pulseRatioSum = 0.0f;
        for (int pos = 0; pos < length; pos += blockSize)
        {
            if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_relaxed))
                return {};
            analyzer.pushBlock(left + pos, right + pos, std::min(blockSize, length - pos));
            const auto feat = analyzer.getLatestFeatures();
            if (feat.isActive && feat.rmsDb > -65.0f)
            {
                for (int b = 0; b < kNumFreqBands; ++b)
                    accum.bandEnergies[static_cast<size_t>(b)] += feat.bandEnergies[static_cast<size_t>(b)];
                for (int b = 0; b < kNumBands24; ++b)
                    accum.bands24[static_cast<size_t>(b)] += feat.bands24[static_cast<size_t>(b)];
                accum.centroidNorm += feat.centroidNorm;
                accum.flatness += feat.flatness;
                accum.transientRatio += feat.transientRatio;
                accum.stereoCorrelation += feat.stereoCorrelation;
                accum.rmsLinear += feat.rmsLinear;
                accum.shortTermLufs += feat.shortTermLufs;
                accum.dynamicRangePlr += feat.dynamicRangePlr;
                accum.spectralTiltDb += feat.spectralTiltDb;
                peakRms = std::max(peakRms, feat.rmsLinear);
                const float lowBandShare = feat.bandEnergies[0] + feat.bandEnergies[1];
                if (lowBandShare >= 0.35f && feat.lowPulseRatio > 0.0f)
                {
                    ++pulseBlocks;
                    pulseRatioSum += feat.lowPulseRatio;
                }
                if (feat.resonanceSeverity > accum.resonanceSeverity)
                {
                    accum.resonanceSeverity = feat.resonanceSeverity;
                    accum.resonanceFreqHz = feat.resonanceFreqHz;
                }
                if (feat.midiNote >= 0)
                {
                    accum.fundamentalHz = feat.fundamentalHz;
                    accum.midiNote = feat.midiNote;
                }
                ++activeBlocks;
            }
        }
        // Flush the analyzer's last partial hop so end-of-file peaks are included.
        std::array<float, blockSize> silence {};
        analyzer.pushBlock(silence.data(), silence.data(), blockSize);
        const auto finalFeat = analyzer.getLatestFeatures();
        if (activeBlocks > 0)
        {
            const float inv = 1.0f / static_cast<float>(activeBlocks);
            for (auto& e : accum.bandEnergies) e *= inv;
            for (auto& e : accum.bands24) e *= inv;
            accum.centroidNorm *= inv;
            accum.flatness *= inv;
            accum.transientRatio *= inv;
            accum.stereoCorrelation *= inv;
            accum.rmsLinear = std::max(accum.rmsLinear * inv, 0.70f * peakRms);
            accum.rmsDb = 20.0f * std::log10(std::max(accum.rmsLinear, 1e-6f));
            const int totalBlocks = std::max(1, (length + blockSize - 1) / blockSize);
            const float activeRatio = static_cast<float>(activeBlocks) / static_cast<float>(totalBlocks);
            const float activeShortTermLufs = accum.shortTermLufs * inv;
            accum.shortTermLufs = (activeRatio >= 0.65f && finalFeat.integratedLufs > -60.0f)
                ? finalFeat.integratedLufs
                : std::max(activeShortTermLufs, accum.rmsDb - 4.5f);
            accum.loudnessRangeLu = finalFeat.loudnessRangeLu;
            accum.dynamicRangePlr *= inv;
            accum.spectralTiltDb *= inv;
            accum.isActive = true;
        }
        else
            accum = finalFeat;

        const auto temporal = makeTemporalRoleEvidence(
            pulseBlocks > 0 ? pulseRatioSum / static_cast<float>(pulseBlocks) : 0.0f, pulseBlocks);
        auto cls = classifier.classify(accum, name, &temporal);
        if (onnxClassifier != nullptr)
            onnxClassifier->blendWithHeuristic(accum, cls, 0.65f, name);
        MixTrackSnapshot snap;
        snap.instanceId = instanceId;
        snap.trackName = name;
        snap.bandEnergies = accum.bandEnergies;
        snap.bands24 = accum.bands24;
        snap.rmsLinear = accum.rmsLinear;
        snap.rmsDb = accum.rmsDb;
        snap.centroidNorm = accum.centroidNorm;
        snap.flatness = accum.flatness;
        snap.transientRatio = accum.transientRatio;
        snap.stereoCorrelation = accum.stereoCorrelation;
        snap.resonanceFreqHz = accum.resonanceFreqHz;
        snap.resonanceSeverity = accum.resonanceSeverity;
        snap.fundamentalHz = accum.fundamentalHz;
        snap.midiNote = accum.midiNote;
        snap.shortTermLufs = accum.shortTermLufs;
        snap.integratedLufs = finalFeat.integratedLufs;
        snap.maxTruePeakDbTp = finalFeat.maxTruePeakDbTp;
        snap.loudnessRangeLu = accum.loudnessRangeLu;
        snap.dynamicRangePlr = accum.dynamicRangePlr;
        snap.spectralTiltDb = accum.spectralTiltDb;
        snap.role = singleStem ? InstrumentRole::DrumLoop : cls.role;
        snap.roleConfidence = cls.confidence;
        snap.isActive = accum.isActive;
        return snap;
    }

    static bool resampleStem(const juce::AudioBuffer<float>& input, juce::AudioBuffer<float>& output,
                             double sourceRate, double targetRate, const std::atomic<bool>* cancelFlag)
    {
        const double ratio = sourceRate / targetRate;
        WindowedSincKernel filter;
        if (!filter.prepare(ratio, 1024, [cancelFlag] {
                return cancelFlag != nullptr && cancelFlag->load(std::memory_order_relaxed);
            }))
            return false;
        const int radius = filter.getRadius();
        const int taps = filter.getTaps();

        const int inputLength = input.getNumSamples();
        const int outputLength = output.getNumSamples();
        for (int ch = 0; ch < 2; ++ch)
        {
            const float* src = input.getReadPointer(ch);
            float* dst = output.getWritePointer(ch);
            for (int i = 0; i < outputLength; ++i)
            {
                if ((i & 4095) == 0 && cancelFlag != nullptr
                    && cancelFlag->load(std::memory_order_relaxed))
                    return false;
                const double position = static_cast<double>(i) * ratio;
                const int center = static_cast<int>(std::floor(position));
                const float* kernel = filter.getCoefficients(position - center);
                double value = 0.0;
                const int start = center - radius + 1;
                if (start >= 0 && start <= inputLength - taps)
                {
                    for (int tap = 0; tap < taps; ++tap)
                        value += static_cast<double>(src[start + tap]) * kernel[tap];
                }
                else
                    for (int tap = 0; tap < taps; ++tap)
                        value += static_cast<double>(src[std::clamp(start + tap, 0, inputLength - 1)]) * kernel[tap];
                dst[i] = static_cast<float>(value);
            }
        }
        return true;
    }

    static bool getDestinationLength(int64_t sourceLength, double sourceRate, double targetRate,
                                     int& destinationLength) noexcept
    {
        constexpr int maxBufferSamples = std::numeric_limits<int>::max() - 65536;
        const double length = std::round(static_cast<double>(sourceLength) * targetRate / sourceRate);
        if (sourceLength <= 0 || sourceLength > maxBufferSamples
            || !std::isfinite(length) || length > maxBufferSamples)
            return false;
        destinationLength = std::max(1, static_cast<int>(length));
        return true;
    }

    static float peakLimitedStemGain(const SolverOutput& solved, SharedTrackDirective directive,
                                     const MixTrackSnapshot& snapshot) noexcept
    {
        directive.assignedGainDb = solved.recommendedGainDb
                                 + std::clamp(solved.vocalRiderTrimDb, -3.5f, 3.5f);
        for (size_t k = 0; k < 6; ++k)
            directive.assignedEq6Db[k] = std::max(directive.assignedEq6Db[k], solved.aiEq6Db[k]);
        for (size_t k = 0; k < static_cast<size_t>(kNumBands24); ++k)
            directive.assignedUnmask24Db[k] = std::max(directive.assignedUnmask24Db[k], solved.unmask24Db[k]);
        directive.assignedCompMakeupDb = std::max(directive.assignedCompMakeupDb, solved.aiCompMakeupDb);
        const float wantedGainDb = directive.assignedGainDb;
        limitAutoMixGainForPeak(directive, snapshot);
        if (std::isfinite(snapshot.rmsDb) && snapshot.rmsDb < -18.0f && snapshot.dynamicRangePlr > 10.0f
            && snapshot.stereoCorrelation > 0.25f)
            directive.assignedGainDb = std::max(directive.assignedGainDb,
                                                std::min(wantedGainDb, 6.0f - snapshot.maxTruePeakDbTp));
        return std::clamp(directive.assignedGainDb, -16.5f, 14.0f);
    }

    static void copyCompensatedMasterBlock(juce::AudioBuffer<float>& destination,
                                            const juce::AudioBuffer<float>& block,
                                            int pos, int latency)
    {
        const int blockSize = block.getNumSamples();
        const int first = std::clamp(latency - pos, 0, blockSize);
        const int outputPos = pos + first - latency;
        const int count = std::min(blockSize - first, destination.getNumSamples() - outputPos);
        if (count > 0)
            for (int ch = 0; ch < 2; ++ch)
                destination.copyFrom(ch, outputPos, block, ch, first, count);
    }

    static bool outputIsSafe(const juce::File& output, const std::vector<juce::File>& inputs,
                         std::string& error)
    {
        for (const auto& input : inputs)
        {
            if (input == output)
            {
                error = "Output must not overwrite a protected file: " + output.getFullPathName().toStdString();
                return false;
            }
            if (!output.exists())
                continue;
            std::error_code ec;
#if JUCE_WINDOWS
            const auto sourcePath = std::filesystem::path(input.getFullPathName().toWideCharPointer());
            const auto outputPath = std::filesystem::path(output.getFullPathName().toWideCharPointer());
#else
            const auto sourcePath = std::filesystem::path(input.getFullPathName().toRawUTF8());
            const auto outputPath = std::filesystem::path(output.getFullPathName().toRawUTF8());
#endif
            const bool equivalent = std::filesystem::equivalent(sourcePath, outputPath, ec);
            if (ec)
            {
                error = "Could not check whether output aliases a protected file: "
                  + output.getFullPathName().toStdString() + " (" + ec.message() + ")";
                return false;
            }
            if (equivalent)
            {
                error = "Output must not overwrite a protected file: " + output.getFullPathName().toStdString();
                return false;
            }
        }
        return true;
    }

    static bool distinctOutputFiles(const juce::File& stem, const juce::File& master,
                                    std::string& error)
    {
#if JUCE_WINDOWS
        const auto stemPath = std::filesystem::path(stem.getFullPathName().toWideCharPointer());
        const auto masterPath = std::filesystem::path(master.getFullPathName().toWideCharPointer());
#else
        const auto stemPath = std::filesystem::path(stem.getFullPathName().toRawUTF8());
        const auto masterPath = std::filesystem::path(master.getFullPathName().toRawUTF8());
#endif
        if (stem.exists() && master.exists())
        {
            std::error_code ec;
            const bool equivalent = std::filesystem::equivalent(stemPath, masterPath, ec);
            if (ec)
            {
                error = "Could not compare stem and master outputs: " + ec.message();
                return false;
            }
            if (equivalent)
            {
                error = "Stem and master output paths refer to the same file: " + master.getFullPathName().toStdString();
                return false;
            }
        }
        const auto stemName = stem.getFileName();
        const auto masterName = master.getFileName();
        const bool sameName = juce::File::areFileNamesCaseSensitive()
            ? stemName == masterName : stemName.equalsIgnoreCase(masterName);
        if (!sameName)
            return true;
        std::error_code ec;
        const bool sameDirectory = std::filesystem::equivalent(stemPath.parent_path(), masterPath.parent_path(), ec);
        if (ec)
        {
            error = "Could not compare stem and master output directories: " + ec.message();
            return false;
        }
        if (sameDirectory)
        {
            error = "Stem and master output paths refer to the same file: " + master.getFullPathName().toStdString();
            return false;
        }
        return true;
    }

public:
    static std::unique_ptr<juce::AudioFormatWriter> createWriterForFormat(
        const juce::File& file,
        double sampleRate,
        BatchOutputFormat format,
        juce::Result& status)
    {
        const auto parent = file.getParentDirectory();
        if (!parent.exists())
        {
            status = parent.createDirectory();
            if (status.failed())
                return nullptr;
        }
        if (file.exists() && !file.deleteFile())
        {
            status = juce::Result::fail("Existing output could not be replaced.");
            return nullptr;
        }

        std::unique_ptr<juce::FileOutputStream> outStream(new CheckedOutputStream(file, status));
        if (!outStream->openedOk())
            return nullptr;

        if (format == BatchOutputFormat::Flac24)
        {
            juce::FlacAudioFormat flacFmt;
            std::unique_ptr<juce::AudioFormatWriter> w(
                flacFmt.createWriterFor(outStream.get(), sampleRate, 2, 24, {}, 5));
            if (w != nullptr)
                outStream.release();
            return w;
        }

        const int bits = (format == BatchOutputFormat::Wav16) ? 16
                       : (format == BatchOutputFormat::Wav32Float) ? 32 : 24;
        juce::WavAudioFormat wavFmt;
        std::unique_ptr<juce::AudioFormatWriter> w(
            wavFmt.createWriterFor(outStream.get(), sampleRate, 2, bits, {}, 0));
        if (w != nullptr)
            outStream.release();
        return w;
    }

    // F-weighted TPDF noise-shaped dither for 16-bit and 24-bit integer master exports
    static bool applyTpdfNoiseShapedDither(juce::AudioBuffer<float>& buf, int numSamples, int bitDepth,
                                           const std::atomic<bool>* cancelFlag = nullptr) noexcept
    {
        if (bitDepth >= 32 || numSamples <= 0 || buf.getNumChannels() < 2)
            return true;

        const double qStep = 1.0 / static_cast<double>(1LL << (bitDepth - 1));
        const double invQ  = static_cast<double>(1LL << (bitDepth - 1));
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        auto nextUni = [&rng]() noexcept -> double {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            const uint64_t v = rng * 0x2545F4914F6CDD1DULL;
            return static_cast<double>(v >> 11) * (1.0 / 9007199254740992.0); // [0..1)
        };

        for (int ch = 0; ch < 2; ++ch)
        {
            float* ptr = buf.getWritePointer(ch);
            double errPrev = 0.0;
            for (int i = 0; i < numSamples; ++i)
            {
                if ((i & 16383) == 0 && cancelFlag != nullptr
                    && cancelFlag->load(std::memory_order_relaxed))
                    return false;
                const double x = static_cast<double>(ptr[i]);
                // First-order HF noise-shaping error feedback (pushes quantization energy upward)
                const double shaped = x - 0.50 * errPrev;
                const double tpdf = (nextUni() - nextUni()) * qStep;
                const double withNoise = shaped + tpdf;
                const double quantized = std::round(withNoise * invQ) * qStep;
                errPrev = std::clamp(quantized - shaped, -2.0 * qStep, 2.0 * qStep);
                ptr[i] = static_cast<float>(std::clamp(withNoise, -0.99999, 0.99999));
            }
        }
        return true;
    }

    static BatchRenderResult renderStemsToMasterWav(const std::vector<juce::File>& inputFiles,
                                                    const juce::File& outputWavFile,
                                                    GenreProfile genre = GenreProfile::PopRnBVocal,
                                                    LoudnessTarget loudnessTarget = LoudnessTarget::Streaming)
    {
        BatchRenderOptions opts;
        opts.genre = genre;
        opts.loudnessTarget = loudnessTarget;
        return renderStemsBatch(inputFiles, outputWavFile, opts, nullptr, nullptr);
    }

    static BatchRenderResult renderStemsBatch(const std::vector<juce::File>& inputFiles,
                                              const juce::File& outputFile,
                                              const BatchRenderOptions& options,
                                              std::atomic<float>* progress01 = nullptr,
                                              std::atomic<bool>* cancelFlag = nullptr)
    {
        try
        {
            BatchRenderOptions baseOptions = options;
            const bool exportVariants = baseOptions.exportMixVariants;
            baseOptions.exportMixVariants = false;
            baseOptions.mixVariant = BatchMixVariant::FullMix;
            if (exportVariants)
                baseOptions.progressScale *= 0.25f;

            auto result = baseOptions.closedLoopPasses <= 0
                ? renderStemsBatchImpl(inputFiles, outputFile, baseOptions, progress01, cancelFlag)
                : renderStemsClosedLoop(inputFiles, outputFile, baseOptions, progress01, cancelFlag);
            if (!result.success || !exportVariants)
                return result;

            const std::array<std::pair<BatchMixVariant, const char*>, 3> variants {{
                { BatchMixVariant::Instrumental, "_Instrumental" },
                { BatchMixVariant::VocalUp, "_VocalUp" },
                { BatchMixVariant::Acapella, "_Acapella" }
            }};
            for (size_t i = 0; i < variants.size(); ++i)
            {
                if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_relaxed))
                {
                    result.success = false;
                    result.cancelled = true;
                    result.summaryReport += "\n\nAlternate mix export was cancelled.";
                    return result;
                }

                BatchRenderOptions variantOptions = baseOptions;
                variantOptions.closedLoopPasses = 0;
                variantOptions.exportIndividualStems = false;
                variantOptions.mixVariant = variants[i].first;
                variantOptions.correction = result.appliedCorrection;
                variantOptions.fixedPlan =
                    std::make_shared<const std::vector<SharedTrackDirective>>(result.approvedPlan);
                variantOptions.progressOffset = options.progressOffset
                    + options.progressScale * (0.25f * static_cast<float>(i + 1));
                variantOptions.progressScale = options.progressScale * 0.25f;
                auto outputExtension = outputFile.getFileExtension();
                if (outputExtension.isEmpty())
                    outputExtension = options.format == BatchOutputFormat::Flac24 ? ".flac" : ".wav";
                const auto variantFile = outputFile.getSiblingFile(
                    outputFile.getFileNameWithoutExtension() + variants[i].second
                        + outputExtension);
                if (!outputIsSafe(variantFile, inputFiles, result.summaryReport)
                    || !distinctOutputFiles(variantFile, outputFile, result.summaryReport))
                {
                    result.success = false;
                    return result;
                }
                auto variantResult = renderStemsBatchImpl(
                    inputFiles, variantFile, variantOptions, progress01, cancelFlag);
                if (!variantResult.success)
                {
                    result.success = false;
                    result.cancelled = variantResult.cancelled;
                    result.summaryReport += "\n\nCould not export " + std::string(variants[i].second + 1)
                        + " mix: " + variantResult.summaryReport;
                    return result;
                }
                result.alternateMixFiles.push_back(variantFile.getFullPathName().toStdString());
            }
            result.summaryReport += "\n\nAlternate mixes use the same approved per-track plan: Instrumental, "
                "Vocal Up (+3 dB before master processing), and Acapella. Vocal variants use only supplied stems "
                "confidently classified as vocals; no source separation is performed.";
            return result;
        }
        catch (const std::bad_alloc&)
        {
            BatchRenderResult oom;
            oom.summaryReport = "Offline batch stopped: insufficient RAM for loaded stem count/length.";
            return oom;
        }
    }

private:
    // Renders once, measures the master, and re-renders with corrective settings while the
    // measurements improve. Analysis renders go to temporary files and never export stems.
    static BatchRenderResult renderStemsClosedLoop(const std::vector<juce::File>& inputFiles,
                                                   const juce::File& outputFile,
                                                   const BatchRenderOptions& options,
                                                   std::atomic<float>* progress01,
                                                   std::atomic<bool>* cancelFlag)
    {
        const int maxCorrections = std::clamp(options.closedLoopPasses, 1, 3);
        const int plannedRenders = 1 + maxCorrections + (options.exportIndividualStems ? 1 : 0);
        const float slice = 1.0f / static_cast<float>(plannedRenders);
        const juce::String extension = (options.format == BatchOutputFormat::Flac24) ? ".flac" : ".wav";

        // Same destination checks a direct render performs, before anything is overwritten.
        std::string unsafeReason;
        for (const auto& input : inputFiles)
        {
            if (input == outputFile)
            {
                BatchRenderResult rejected;
                rejected.summaryReport = "The master output must not overwrite an input stem: "
                                       + input.getFullPathName().toStdString();
                return rejected;
            }
        }
        if (!outputIsSafe(outputFile, inputFiles, unsafeReason))
        {
            BatchRenderResult rejected;
            rejected.summaryReport = unsafeReason;
            return rejected;
        }

        BatchRenderOptions trial = options;
        trial.closedLoopPasses = 0;
        trial.exportIndividualStems = false;
        trial.progressScale = options.progressScale * slice;

        int rendersDone = 0;
        std::vector<juce::File> tempFiles;
        struct TempCleanup
        {
            std::vector<juce::File>& files;
            ~TempCleanup()
            {
                for (const auto& file : files)
                    file.deleteFile();
            }
        } tempCleanup { tempFiles };
        const auto runTrial = [&](const MixCorrectionPlan& correction, juce::File& tempFile) {
            tempFile = juce::File::createTempFile(extension);
            tempFiles.push_back(tempFile);
            trial.correction = correction;
            trial.progressOffset = options.progressOffset + options.progressScale * slice * static_cast<float>(rendersDone);
            ++rendersDone;
            return renderStemsBatchImpl(inputFiles, tempFile, trial, progress01, cancelFlag);
        };

        juce::File bestFile;
        auto best = runTrial({}, bestFile);
        if (!best.success)
        {
            bestFile.deleteFile();
            return best;
        }

        const float baselinePenalty = best.finalPenalty;
        MixCorrectionPlan bestCorrection;
        MixCorrectionPlan accumulated;
        RenderVerificationResult latest = best.verification;
        for (int pass = 0; pass < maxCorrections; ++pass)
        {
            const auto plan = planMixCorrection(latest);
            if (!plan.needed)
                break;
            accumulated.merge(plan);

            juce::File candidateFile;
            auto candidate = runTrial(accumulated, candidateFile);
            if (!candidate.success)
            {
                candidateFile.deleteFile();
                if (candidate.cancelled)
                {
                    bestFile.deleteFile();
                    return candidate;
                }
                break;
            }

            latest = candidate.verification;
            if (candidate.finalPenalty + 1.0e-3f < best.finalPenalty)
            {
                bestFile.deleteFile();
                bestFile = candidateFile;
                best = std::move(candidate);
                bestCorrection = accumulated;
            }
            else
            {
                candidateFile.deleteFile();
                // Worse means stop. A flat result means the step was too small to measure: tighten and retry.
                if (candidate.finalPenalty > best.finalPenalty + 1.0e-3f)
                    break;
            }
        }

        BatchRenderResult finalResult;
        if (options.exportIndividualStems)
        {
            // Stem export needs the chosen settings rendered for real, so repeat the winning pass.
            bestFile.deleteFile();
            BatchRenderOptions finalOptions = options;
            finalOptions.closedLoopPasses = 0;
            finalOptions.correction = bestCorrection;
            finalOptions.progressOffset = options.progressOffset
                + options.progressScale * slice * static_cast<float>(rendersDone);
            finalOptions.progressScale = options.progressScale * slice;
            finalResult = renderStemsBatchImpl(inputFiles, outputFile, finalOptions, progress01, cancelFlag);
            if (!finalResult.success)
                return finalResult;
        }
        else
        {
            finalResult = std::move(best);
            if (!bestFile.moveFileTo(outputFile))
            {
                bestFile.deleteFile();
                BatchRenderOptions finalOptions = options;
                finalOptions.closedLoopPasses = 0;
                finalOptions.correction = bestCorrection;
                finalResult = renderStemsBatchImpl(inputFiles, outputFile, finalOptions, progress01, cancelFlag);
                if (!finalResult.success)
                    return finalResult;
            }
        }

        finalResult.closedLoopRenders = rendersDone;
        finalResult.baselinePenalty = baselinePenalty;
        finalResult.appliedCorrection = bestCorrection;
        finalResult.verification.fileName = outputFile.getFileName();

        finalResult.summaryReport += "\n\nClosed-loop check: " + std::to_string(rendersDone)
                                   + (rendersDone == 1 ? " render" : " renders") + " measured, penalty "
                                   + formatDb(baselinePenalty) + " -> " + formatDb(finalResult.finalPenalty) + ".";
        if (bestCorrection.needed)
        {
            for (const auto& reason : bestCorrection.reasons)
                finalResult.summaryReport += "\n- " + reason;
        }
        else if (rendersDone > 1)
            finalResult.summaryReport += " Corrective renders did not measure better, so the first render was kept.";
        else
            finalResult.summaryReport += " The first render already measured clean enough.";
        if (progress01 != nullptr && options.progressOffset + options.progressScale >= 0.999f)
            progress01->store(1.0f, std::memory_order_relaxed);
        return finalResult;
    }

    static BatchRenderResult renderStemsBatchImpl(const std::vector<juce::File>& inputFiles,
                                                  const juce::File& outputFile,
                                                  const BatchRenderOptions& options,
                                                  std::atomic<float>* progress01,
                                                  std::atomic<bool>* cancelFlag)
    {
        BatchRenderResult result;
        if (inputFiles.empty())
        {
            result.summaryReport = "No input stems were selected.";
            return result;
        }

        auto setProg = [progress01, &options](float p) {
            if (progress01 != nullptr)
                progress01->store(std::clamp(options.progressOffset + options.progressScale * std::clamp(p, 0.0f, 1.0f), 0.0f, 1.0f),
                                  std::memory_order_relaxed);
        };
        auto isCancelled = [cancelFlag]() -> bool {
            return (cancelFlag != nullptr && cancelFlag->load(std::memory_order_relaxed));
        };

        setProg(0.02f);
        juce::AudioFormatManager fmtMgr;
        fmtMgr.registerBasicFormats();

        struct LoadedStem
        {
            std::string name;
            double srcRate = 44100.0;
            juce::AudioBuffer<float> audio;
            MixTrackSnapshot snapshot;
        };

        std::vector<LoadedStem> stems;
        stems.reserve(std::min<size_t>(inputFiles.size(), kMaxMixTracks));
        double targetRate = 44100.0;
        int maxSamples = 0;

        for (const auto& f : inputFiles)
        {
            if (isCancelled()) { result.cancelled = true; return result; }
            if (f == outputFile)
            {
                result.summaryReport = "The master output must not overwrite an input stem: "
                                     + f.getFullPathName().toStdString();
                return result;
            }
            if (!f.existsAsFile() || stems.size() >= kMaxMixTracks)
            {
                result.summaryReport = "Cannot load input stem (missing file or track limit exceeded): "
                                     + f.getFullPathName().toStdString();
                return result;
            }
            std::unique_ptr<juce::AudioFormatReader> reader(fmtMgr.createReaderFor(f));
            if (reader == nullptr || reader->lengthInSamples < 256
                || !std::isfinite(reader->sampleRate) || reader->sampleRate < 8000.0
                || reader->sampleRate > 384000.0 || reader->numChannels == 0)
            {
                result.summaryReport = "Cannot decode input stem: " + f.getFullPathName().toStdString();
                return result;
            }
            if (reader->numChannels > 2)
            {
                result.summaryReport = "Only mono or stereo input stems are supported: "
                                     + f.getFullPathName().toStdString();
                return result;
            }

            if (stems.empty())
                targetRate = std::clamp(reader->sampleRate, 44100.0, 96000.0);

            int destinationLength = 0;
            if (!getDestinationLength(reader->lengthInSamples, reader->sampleRate, targetRate, destinationLength))
            {
                result.summaryReport = "Input stem is too long to render in memory: "
                                     + f.getFullPathName().toStdString();
                return result;
            }
            const int srcLen = static_cast<int>(reader->lengthInSamples);
            juce::AudioBuffer<float> raw(2, srcLen);
            raw.clear();
            for (int pos = 0; pos < srcLen;)
            {
                if (isCancelled()) { result.cancelled = true; return result; }
                const int chunk = std::min(65536, srcLen - pos);
                if (!reader->read(&raw, pos, chunk, pos, true, true))
                {
                    result.summaryReport = "Could not read the entire input stem: " + f.getFullPathName().toStdString();
                    return result;
                }
                if (reader->numChannels == 1)
                    raw.copyFrom(1, pos, raw, 0, pos, chunk);
                pos += chunk;
            }

            LoadedStem ls;
            ls.name = f.getFileNameWithoutExtension().toStdString();
            ls.srcRate = reader->sampleRate;

            if (reader->sampleRate == targetRate)
            {
                ls.audio = std::move(raw);
            }
            else
            {
                const int dstLen = destinationLength;
                ls.audio.setSize(2, dstLen, false, true, false);
                if (!resampleStem(raw, ls.audio, reader->sampleRate, targetRate, cancelFlag))
                {
                    result.cancelled = true;
                    return result;
                }
            }

            maxSamples = std::max(maxSamples, ls.audio.getNumSamples());
            stems.push_back(std::move(ls));
        }

        if (stems.empty() || maxSamples <= 0)
            return result;
        if (!outputIsSafe(outputFile, inputFiles, result.summaryReport))
            return result;

        if (stems.size() == 1 && options.exportIndividualStems && !options.neuralStemModelPath.empty())
        {
            auto sep = trySeparateNeuralStemsForBatch(stems[0].audio, targetRate, options.neuralStemModelPath);
            if (sep.valid)
            {
                const std::string baseName = stems[0].name;
                std::vector<LoadedStem> neuralStems;
                neuralStems.reserve(4);
                auto pushNeural = [&](const char* suffix, juce::AudioBuffer<float>& buf) {
                    if (buf.getNumChannels() >= 2 && buf.getNumSamples() > 0)
                    {
                        LoadedStem ns;
                        ns.name = baseName + "_" + suffix;
                        ns.srcRate = targetRate;
                        ns.audio = std::move(buf);
                        maxSamples = std::max(maxSamples, ns.audio.getNumSamples());
                        neuralStems.push_back(std::move(ns));
                    }
                };
                pushNeural("Drums", sep.drums);
                pushNeural("Bass", sep.bass);
                pushNeural("Vocals", sep.vocals);
                pushNeural("Other", sep.other);
                if (neuralStems.size() == 4)
                {
                    stems = std::move(neuralStems);
                    result.neuralSeparationUsed = true;
                }
            }
        }

        // Check for sample-rate or duration mismatches across stems and record clear warnings.
        if (stems.size() >= 2)
        {
            int minStemSamples = maxSamples;
            bool rateMismatch = false;
            for (const auto& st : stems)
            {
                minStemSamples = std::min(minStemSamples, st.audio.getNumSamples());
                if (std::abs(st.srcRate - targetRate) > 1.0)
                    rateMismatch = true;
            }
            if (rateMismatch)
                result.alignmentWarnings.push_back("Input stems had mixed sample rates and were resampled to "
                    + std::to_string(static_cast<int>(std::llround(targetRate))) + " Hz.");
            const double lengthDiffSec = static_cast<double>(maxSamples - minStemSamples) / targetRate;
            if (lengthDiffSec > 0.15)
                result.alignmentWarnings.push_back("Input stem lengths differ by "
                    + juce::String(lengthDiffSec, 2).toStdString()
                    + " s; shorter stems are zero-padded at the end.");
        }

        // Optional tail padding (0-4s) so reverb/delay tails decay cleanly instead of truncating.
        const float tailSec = std::clamp(options.exportTailSeconds, 0.0f, 4.0f);
        if (tailSec > 0.001f)
        {
            const int extraTail = static_cast<int>(std::llround(tailSec * targetRate));
            if (extraTail > 0 && maxSamples < (std::numeric_limits<int>::max() - 65536 - extraTail))
                maxSamples += extraTail;
        }

        // PASS 1: Whole-Song Spectral & Role Classification per Stem
        constexpr int kBlock = 512;
        InstrumentClassifier classifier;
        classifier.setLearnedCorrections(options.learnedRoles.get());
        OnnxRoleClassifier onnxRoleClassifier;
        {
            const auto onnxModelFile = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                .getChildFile("SmartassVST").getChildFile("Models").getChildFile("role_classifier.onnx");
            if (onnxModelFile.existsAsFile())
                onnxRoleClassifier.loadModel(onnxModelFile.getFullPathName().toStdString());
        }
        std::vector<MixTrackSnapshot> snapshots;
        snapshots.reserve(stems.size());

        auto reusableAn = std::make_unique<SpectralAnalyzer>();
        for (size_t idx = 0; idx < stems.size(); ++idx)
        {
            if (isCancelled()) { result.cancelled = true; return result; }
            setProg(0.05f + 0.30f * static_cast<float>(idx) / static_cast<float>(stems.size()));

            auto& st = stems[idx];
            st.snapshot = analyzeStem(st.audio, st.name, 50000ULL + idx, stems.size() == 1,
                                      targetRate, *reusableAn, classifier, cancelFlag, &onnxRoleClassifier);
            if (isCancelled()) { result.cancelled = true; return result; }
            snapshots.push_back(st.snapshot);
        }

        // Optional ONNX 4-stem separation when a single stereo mix needs alternate variants
        if (options.mixVariant != BatchMixVariant::FullMix && stems.size() == 1)
        {
            OnnxStemSeparator sep;
            const auto sepModel = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                .getChildFile("SmartassVST").getChildFile("Models").getChildFile("stem_separator.onnx");
            if (sepModel.existsAsFile() && sep.loadModel(sepModel.getFullPathName().toStdString()))
            {
                auto separated = sep.separateOffline(stems[0].audio);
                if (separated.valid)
                {
                    stems.clear();
                    snapshots.clear();
                    auto pushSep = [&](const std::string& label, juce::AudioBuffer<float>&& buf) {
                        LoadedStem ls;
                        ls.name = label;
                        ls.audio = std::move(buf);
                        ls.snapshot = analyzeStem(ls.audio, ls.name, 50000ULL + stems.size(), false,
                                                  targetRate, *reusableAn, classifier, cancelFlag, &onnxRoleClassifier);
                        snapshots.push_back(ls.snapshot);
                        stems.push_back(std::move(ls));
                    };
                    pushSep("Drums", std::move(separated.drums));
                    pushSep("Bass", std::move(separated.bass));
                    pushSep("Vocals", std::move(separated.vocals));
                    pushSep("Other", std::move(separated.other));
                }
            }
        }

        if (options.mixVariant != BatchMixVariant::FullMix)
        {
            const auto vocalRole = [](InstrumentRole role) {
                return role == InstrumentRole::VocalLead || role == InstrumentRole::BackingVocals
                    || role == InstrumentRole::ChoirEnsemble || role == InstrumentRole::VocalBus;
            };
            const int vocalCount = static_cast<int>(std::count_if(
                snapshots.begin(), snapshots.end(), [](const auto& track) {
                    return isConfidentVocalMixStem(track);
                }));
            const bool ambiguousVocal = std::any_of(
                snapshots.begin(), snapshots.end(), [&vocalRole](const auto& track) {
                    return vocalRole(track.role) && !isConfidentVocalMixStem(track);
                });
            if (vocalCount == 0 || ambiguousVocal)
            {
                result.summaryReport = vocalCount == 0
                    ? "This alternate mix needs at least one confidently classified vocal stem."
                    : "A vocal role is ambiguous; confirm the supplied stem roles before exporting vocal variants.";
                return result;
            }
        }

        // Solve multi-track AI parameters for every stem
        MultiTrackPanSolver solver;
        SolverSettings settings;
        settings.genre = options.genre;
        settings.loudnessTarget = options.loudnessTarget;
        settings.autoGainAmount = (stems.size() > 1) ? 0.90f : 0.35f;
        settings.proCleanMixEnabled = true;
        settings.mixHeadroomEnabled = true;
        settings.allowFloatStemHeadroom = true;
        settings.ottAmount = 0.0f;
        settings.saturationAmount = 0.0f;
        settings.parallelPunchAmount = 0.0f;
        settings.doublerAmount = 0.0f;
        settings.subEnhanceAmount = 0.0f;
        settings.reverbAmount = 0.0f;
        settings.delayAmount = 0.0f;
        settings.studioFinishAmount = 0.0f;
        settings.psychoSpaceEnabled = false;
        settings.haasPhaseFixEnabled = false;
        settings.refMatchAmount = std::clamp(options.refMatchPercent, 0.0f, 1.0f);
        settings.widthAmount *= options.correction.widthScale;
        settings.spread *= options.correction.spreadScale;

        std::vector<SharedTrackDirective> directives = options.fixedPlan != nullptr
            ? *options.fixedPlan : solver.computeMasterMixDirectives(snapshots, settings);
        const bool hasUnknownPlannedTrack = std::any_of(
            directives.begin(), directives.end(), [&snapshots](const auto& directive) {
                return std::none_of(snapshots.begin(), snapshots.end(), [&directive](const auto& track) {
                    return track.instanceId == directive.targetInstanceId;
                });
            });
        if (hasUnknownPlannedTrack)
        {
            result.summaryReport = "The approved mix plan references a track outside the selected stem set.";
            return result;
        }
        result.approvedPlan = directives;
        std::vector<SolverOutput> solved(stems.size());
        std::vector<AutoPanProcessor> stemDsps(stems.size());

        std::vector<juce::Result> stemWriteStatus(stems.size(), juce::Result::ok());
        std::vector<std::unique_ptr<juce::AudioFormatWriter>> stemWriters;
        std::vector<juce::File> stemFiles;
        juce::File stemsOutDir;
        if (options.exportIndividualStems && stems.size() >= 1)
        {
            stemsOutDir = outputFile.getParentDirectory().getChildFile(
                outputFile.getFileNameWithoutExtension() + "_AI_Stems");
            const auto directoryResult = stemsOutDir.createDirectory();
            if (directoryResult.failed())
            {
                result.summaryReport = "Cannot create stem output directory: " + stemsOutDir.getFullPathName().toStdString()
                                     + " (" + directoryResult.getErrorMessage().toStdString() + ")";
                return result;
            }
            result.exportedStemsDir = stemsOutDir.getFullPathName().toStdString();
            const juce::String ext = (options.format == BatchOutputFormat::Flac24) ? ".flac" : ".wav";
            stemWriters.resize(stems.size());
            stemFiles.resize(stems.size());
            for (size_t i = 0; i < stems.size(); ++i)
            {
                const juce::File sf = stemsOutDir.getChildFile(
                    juce::File::createLegalFileName(juce::String(stems[i].name) + "_AI_Mixed" + ext));
                stemFiles[i] = sf;
                for (size_t j = 0; j < i; ++j)
                {
                    if (stemFiles[j] == sf)
                    {
                        result.summaryReport = "Multiple stems would overwrite the same output: " + sf.getFullPathName().toStdString();
                        return result;
                    }
                }
                if (std::find(inputFiles.begin(), inputFiles.end(), sf) != inputFiles.end())
                {
                    result.summaryReport = "Stem output must not overwrite an input: " + sf.getFullPathName().toStdString();
                    return result;
                }
                if (!outputIsSafe(sf, inputFiles, result.summaryReport))
                    return result;
                if (!distinctOutputFiles(sf, outputFile, result.summaryReport))
                    return result;
            }
            for (size_t i = 0; i < stems.size(); ++i)
            {
                stemWriters[i] = createWriterForFormat(stemFiles[i], targetRate, options.format, stemWriteStatus[i]);
                if (stemWriters[i] == nullptr)
                {
                    result.summaryReport = "Cannot create stem output: " + stemFiles[i].getFullPathName().toStdString();
                    if (stemWriteStatus[i].failed())
                        result.summaryReport += " (" + stemWriteStatus[i].getErrorMessage().toStdString() + ")";
                    return result;
                }
            }
        }

        // Broadband phase & delay alignment for layered same-family stems (e.g. Vocal doubles, Drum layers)
        if (stems.size() >= 2 && options.fixedPlan == nullptr)
        {
            for (size_t i = 0; i < stems.size(); ++i)
            {
                const auto roleI = snapshots[i].role;
                const bool isLayerTarget = (roleI == InstrumentRole::BackingVocals
                    || roleI == InstrumentRole::SnareClap
                    || roleI == InstrumentRole::Guitar
                    || roleI == InstrumentRole::ElectricGuitar);
                if (!isLayerTarget || stems[i].audio.getNumSamples() < 4096)
                    continue;
                for (size_t j = 0; j < stems.size(); ++j)
                {
                    if (i == j || getRoleProfile(snapshots[j].role).stemGroup != getRoleProfile(roleI).stemGroup)
                        continue;
                    if (snapshots[j].rmsDb <= snapshots[i].rmsDb - 3.0f || stems[j].audio.getNumSamples() < 4096)
                        continue;
                    const int checkLen = std::min({ 32768, stems[i].audio.getNumSamples(), stems[j].audio.getNumSamples() });
                    const auto align = computeBroadbandPhaseAndDelayAlignment(
                        stems[j].audio.getReadPointer(0), stems[i].audio.getReadPointer(0),
                        checkLen, targetRate, 5.0f);
                    if (align.valid && align.afterCorrelation > align.beforeCorrelation + 0.15f && align.afterCorrelation > 0.45f)
                    {
                        const int shiftSamples = static_cast<int>(std::round(align.delayMs * 0.001 * targetRate));
                        const float sign = align.invertPolarity ? -1.0f : 1.0f;
                        const int nSamp = stems[i].audio.getNumSamples();
                        for (int ch = 0; ch < stems[i].audio.getNumChannels(); ++ch)
                        {
                            float* data = stems[i].audio.getWritePointer(ch);
                            if (shiftSamples > 0 && shiftSamples < nSamp)
                            {
                                for (int s = nSamp - 1; s >= shiftSamples; --s)
                                    data[s] = sign * data[s - shiftSamples];
                                for (int s = 0; s < shiftSamples; ++s)
                                    data[s] = 0.0f;
                            }
                            else if (align.invertPolarity)
                            {
                                for (int s = 0; s < nSamp; ++s)
                                    data[s] = -data[s];
                            }
                        }
                        break;
                    }
                }
            }
        }

        std::vector<SharedTrackDirective> stemDirectives(stems.size());
        std::vector<float> baseStemGainDb(stems.size(), 0.0f);
        std::vector<float> secSmoothGainDb(stems.size(), 0.0f);
        std::vector<float> secSmoothWidth(stems.size(), 1.0f);
        std::vector<float> secSmoothDepth(stems.size(), 0.0f);
        float songRmsSum = 0.0f;
        int songRmsCount = 0;

        for (size_t i = 0; i < stems.size(); ++i)
        {
            if (isCancelled()) { result.cancelled = true; return result; }
            solved[i] = solver.solve(snapshots, snapshots[i].instanceId, settings);
            float stemBassMonoHz = getGenreSettings(options.genre).defaultBassMonoHz;
            SharedTrackDirective peakDirective;
            for (const auto& d : directives)
            {
                if (d.targetInstanceId == snapshots[i].instanceId && d.valid != 0)
                {
                    peakDirective = d;
                    solved[i].recommendedPan = d.assignedPan;
                    solved[i].recommendedGainDb = d.assignedGainDb;
                    stemBassMonoHz = std::max(stemBassMonoHz, d.bassMonoFreq);
                    for (size_t k = 0; k < 6; ++k)
                        solved[i].aiEq6Db[k] = d.assignedEq6Db[k];
                }
            }
            stemBassMonoHz = std::max(stemBassMonoHz, options.correction.bassMonoMinHz);
            if (!isDrumAnchorRole(snapshots[i].role) && !isBassFamilyRole(snapshots[i].role))
                solved[i].aiEq6Db[1] = std::clamp(solved[i].aiEq6Db[1] + options.correction.lowMudTrimDb, -6.0f, 6.0f);
            else if (options.correction.lowMudTrimDb < 0.0f)
                solved[i].aiEq6Db[1] = std::clamp(solved[i].aiEq6Db[1] + 0.5f * options.correction.lowMudTrimDb, -6.0f, 6.0f);
            solved[i].aiEq6Db[4] = std::clamp(solved[i].aiEq6Db[4] + options.correction.upperMidTrimDb, -6.0f, 6.0f);

            float stemGainDb = peakLimitedStemGain(solved[i], peakDirective, snapshots[i]);
            if (options.correction.drumPeakTrimDb < 0.0f
                && (isDrumAnchorRole(snapshots[i].role) || snapshots[i].role == InstrumentRole::SnareClap))
                stemGainDb = std::clamp(stemGainDb + options.correction.drumPeakTrimDb, -18.0f, 12.0f);

            auto& dsp = stemDsps[i];
            dsp.prepare(targetRate, kBlock);
            dsp.setOfflineRenderMode(true);
            dsp.setMasterBusMode(false);
            dsp.setV27ProCleanMix(true);
            dsp.setV14MixHeadroom(true);
            dsp.setV5Engines(solved[i].midOnlyUnmaskActive, solved[i].recommendedDeEss,
                             solved[i].recommendedReverbMix, 0);
            dsp.setV6Engines(solved[i].recommendedHpfHz, solved[i].widthLow,
                             solved[i].widthMid, solved[i].widthHigh, 1);
            dsp.setV7Engines(solved[i].recommendedAirLiftDb);
            dsp.setV8Engines(solved[i].mudVacuumDipDb, solved[i].parallelCrushMix);
            dsp.setV9Engines(solved[i].contrastSpacePan, (stems.size() == 1),
                             options.genre, 0.78f, true, { 0.0f, 0.0f, 0.0f, 0.0f });
            dsp.setV12AiEqAndComp(solved[i].aiEq6Db, solved[i].aiCompThresholdDb,
                                  solved[i].aiCompRatio, solved[i].aiCompAttackMs,
                                  solved[i].aiCompReleaseMs, solved[i].aiCompMakeupDb, solved[i].aiCompMix);
            dsp.setV13StudioShaper(solved[i].resolvedStudioFlavor, solved[i].studioPultecBoostDb,
                                   solved[i].studioPultecDipDb, solved[i].studioMaagAirDb,
                                   solved[i].studioConsoleDrive, solved[i].studioTapeGlue);
            dsp.setUnmaskEq(solved[i].unmaskEq4Db);
            dsp.setResonanceTamer(solved[i].resonanceFreqHz, solved[i].resonanceDipDb);
            dsp.setWidthAndDepth(solved[i].recommendedWidth, solved[i].recommendedDepth, true);
            dsp.setAutoGainDb(stemGainDb, true);
            stemDirectives[i] = peakDirective;
            baseStemGainDb[i] = stemGainDb;
            secSmoothWidth[i] = solved[i].recommendedWidth;
            secSmoothDepth[i] = solved[i].recommendedDepth;
            if (snapshots[i].isActive && snapshots[i].rmsDb > -60.0f)
            {
                songRmsSum += snapshots[i].rmsDb;
                ++songRmsCount;
            }
            dsp.setTargetPan(solved[i].recommendedPan, 60.0f, true);
            dsp.setBassMono(true, stemBassMonoHz);
            dsp.setCrossTrackDeBleed(solved[i].crossTrackDeBleedAmount);
            {
                std::array<float, kNumBands24> dynMask24 {};
                const float trackAct = snapshots[i].isActive ? 1.0f : 0.0f;
                for (size_t b24 = 0; b24 < static_cast<size_t>(kNumBands24); ++b24)
                {
                    const float rawCut = solved[i].unmask24Db[b24];
                    dynMask24[b24] = (rawCut < 0.0f)
                        ? computeDynamicSidechainMaskDb(rawCut, 0.85f, trackAct, 1.0f)
                        : rawCut;
                }
                dsp.setSurgicalUnmaskFull24(dynMask24, dynMask24, true);
            }
            dsp.setMix(1.0f);
        }

        // Configure Linear-Phase + 4x True-Peak ISP Master Bus Processor
        auto masterDsp = std::make_unique<AutoPanProcessor>();
        masterDsp->prepare(targetRate, kBlock);
        masterDsp->setMasterBusMode(true);
        masterDsp->setOfflineRenderMode(true);
        masterDsp->setLinearPhaseMasteringMode(options.linearPhaseMaster);
        masterDsp->setV27ProCleanMix(true);
        masterDsp->setV14MixHeadroom(false);
        masterDsp->setV6Engines(26.0f, 0.25f, 1.0f, 1.08f, 1);
        masterDsp->setV16UltimateStudio(-0.8f, 1.1f);
        masterDsp->setV24Finisher(true, static_cast<int>(options.loudnessTarget));
        const float targetMasterLufs = getLoudnessTargetLufs(options.loudnessTarget);
        const float masterDriveScale = (targetMasterLufs > -8.0f) ? 1.08f
                                     : (targetMasterLufs > -11.0f) ? 0.90f
                                                                   : 0.55f;
        const float closedLoopDriveBoost = (options.correction.drumPeakTrimDb < 0.0f)
            ? std::clamp(-options.correction.drumPeakTrimDb * 0.6f, 0.0f, 2.5f)
            : 0.0f;
        masterDsp->setMasterMakeupDb(std::clamp((targetMasterLufs - (-15.0f)) * masterDriveScale + closedLoopDriveBoost, 0.0f, 9.5f));
        masterDsp->setMix(1.0f);

        // PASS 2: Mix Stems + Process Master into Float Stereo Master Buffer
        setProg(0.38f);
        juce::AudioBuffer<float> masterRenderBuf(2, maxSamples);
        masterRenderBuf.clear();

        juce::AudioBuffer<float> stemBlock(2, kBlock);
        juce::AudioBuffer<float> masterBlock(2, kBlock);
        const int masterLatency = masterDsp->getLatencySamples();

        const float songAvgRmsDb = (songRmsCount > 0) ? (songRmsSum / static_cast<float>(songRmsCount)) : -18.0f;
        std::array<TemporalSectionFrame, 16> secRing {};
        int secRingPos = 0;
        int secRingCount = 0;
        MixSection curDynamicSection = MixSection::Idle;
        bool hasActiveLeadTrack = false;
        for (size_t i = 0; i < stems.size(); ++i)
            if (includeStemInMixVariant(snapshots[i], options.mixVariant)
                && (snapshots[i].role == InstrumentRole::VocalLead || snapshots[i].role == InstrumentRole::VocalBus))
                hasActiveLeadTrack = true;
        int leadPauseBlocks = 0;
        std::vector<float> fillLiftSmoothDb(stems.size(), 0.0f);

        int pos = 0;
        for (; pos < maxSamples; pos += kBlock)
        {
            if (isCancelled()) { result.cancelled = true; return result; }
            const int chunk = std::min(kBlock, maxSamples - pos);
            masterBlock.clear();

            std::vector<float> chunkPeaks(stems.size(), 0.0f);
            float kickEnv = 0.0f;
            float leadEnv = 0.0f;
            double mixEnergySq = 0.0, lowShareSum = 0.0, highShareSum = 0.0, tranSum = 0.0, pkWeightSum = 0.0;
            for (size_t i = 0; i < stems.size(); ++i)
            {
                if (!includeStemInMixVariant(snapshots[i], options.mixVariant))
                    continue;
                const auto role = snapshots[i].role;
                const int sLen = stems[i].audio.getNumSamples();
                if (pos >= sLen)
                    continue;
                const int avail = std::min(chunk, sLen - pos);
                const float pk = std::max(stems[i].audio.getMagnitude(0, pos, avail),
                                          stems[i].audio.getMagnitude(1, pos, avail));
                chunkPeaks[i] = pk;
                if (role == InstrumentRole::Kick)
                    kickEnv = std::max(kickEnv, pk);
                if (role == InstrumentRole::VocalLead)
                    leadEnv = std::max(leadEnv, pk);
                if (pk > 0.001f)
                {
                    const double w = static_cast<double>(pk);
                    mixEnergySq += w * w;
                    lowShareSum += w * static_cast<double>(snapshots[i].bandEnergies[0] + snapshots[i].bandEnergies[1]);
                    highShareSum += w * static_cast<double>(snapshots[i].bandEnergies[5] + snapshots[i].bandEnergies[6] + snapshots[i].bandEnergies[7]);
                    tranSum += w * static_cast<double>(snapshots[i].transientRatio);
                    pkWeightSum += w;
                }
            }

            if (pkWeightSum > 1e-6)
            {
                TemporalSectionFrame sf;
                const float blockRms = static_cast<float>(std::sqrt(mixEnergySq / static_cast<double>(std::max<size_t>(1, stems.size()))));
                sf.rmsDb = 20.0f * std::log10(std::max(blockRms, 1e-5f));
                sf.lowBandShare = static_cast<float>(lowShareSum / pkWeightSum);
                sf.highBandShare = static_cast<float>(highShareSum / pkWeightSum);
                sf.transientDensity = static_cast<float>(tranSum / pkWeightSum);
                secRing[static_cast<size_t>(secRingPos)] = sf;
                secRingPos = (secRingPos + 1) % static_cast<int>(secRing.size());
                secRingCount = std::min(secRingCount + 1, static_cast<int>(secRing.size()));
                curDynamicSection = classifySectionWithTemporalContext(secRing.data(), secRingCount, songAvgRmsDb, curDynamicSection);
            }
            if (hasActiveLeadTrack)
                leadPauseBlocks = (leadEnv < 0.008f) ? std::min(leadPauseBlocks + 1, 64) : 0;

            for (size_t i = 0; i < stems.size(); ++i)
            {
                stemBlock.clear();
                const int sLen = stems[i].audio.getNumSamples();
                if (pos < sLen)
                {
                    const int avail = std::min(chunk, sLen - pos);
                    stemBlock.copyFrom(0, 0, stems[i].audio, 0, pos, avail);
                    stemBlock.copyFrom(1, 0, stems[i].audio, 1, pos, avail);
                }

                // v47.0: Real-time 24-band (1/3-octave) priority spectral sidechain across all higher-priority stems
                stemDsps[i].setBlockNumSamples(chunk);
                std::array<float, kNumBands24> specMaskBands24 {};
                const int selfPri = MultiTrackPanSolver::effectiveTrackPriority(snapshots[i]);
                for (size_t j = 0; j < stems.size(); ++j)
                {
                    if (j == i || !includeStemInMixVariant(snapshots[j], options.mixVariant)
                        || chunkPeaks[j] <= 0.002f)
                        continue;
                    const int otherPri = MultiTrackPanSolver::effectiveTrackPriority(snapshots[j]);
                    if (otherPri > selfPri || (otherPri == selfPri && snapshots[j].instanceId < snapshots[i].instanceId))
                    {
                        float sum24 = 0.0f;
                        for (float v : snapshots[j].bands24) sum24 += v;
                        for (int b = 0; b < kNumBands24; ++b)
                        {
                            const float share = (sum24 > 0.01f)
                                ? snapshots[j].bands24[static_cast<size_t>(b)]
                                : snapshots[j].bandEnergies[static_cast<size_t>(MixBusIPC::broadBandFor24(b))];
                            const float bandVal = std::clamp(
                                chunkPeaks[j] * std::sqrt(std::max(0.0f, share)) * 2.2f,
                                0.0f, 1.5f);
                            specMaskBands24[static_cast<size_t>(b)] = std::max(specMaskBands24[static_cast<size_t>(b)], bandVal);
                        }
                    }
                }

                const bool isKick = (snapshots[i].role == InstrumentRole::Kick);
                const bool isLead = (snapshots[i].role == InstrumentRole::VocalLead);
                const float specScDepth = (snapshots[i].rmsDb < -20.0f && snapshots[i].stereoCorrelation > 0.25f)
                                          ? 0.28f : 0.55f;
                stemDsps[i].setSpectralSidechainTargets24(specMaskBands24, specScDepth);
                float batchLeadFundHz = 0.0f;
                for (size_t j = 0; j < stems.size(); ++j)
                    if (snapshots[j].role == InstrumentRole::VocalLead && chunkPeaks[j] > 0.002f && snapshots[j].fundamentalHz > 70.0f)
                        { batchLeadFundHz = snapshots[j].fundamentalHz; break; }
                stemDsps[i].setVocalFundamentalHz(isLead ? 0.0f : batchLeadFundHz);
                stemDsps[i].setSidechainTarget(kickEnv, isKick ? 0.0f : solved[i].kickDuckStrength,
                                               leadEnv, isLead ? 0.0f : solved[i].leadDuckStrength);
                stemDsps[i].setSurgicalUnmask24(solved[i].surgicalUnmaskFreqHz, solved[i].surgicalUnmaskDipDb);
                {
                    std::array<float, kNumBands24> dynMask24 {};
                    const float selfAct = std::clamp(chunkPeaks[i] * 4.0f, 0.0f, 1.0f);
                    for (size_t b24 = 0; b24 < static_cast<size_t>(kNumBands24); ++b24)
                    {
                        const float rawCut = solved[i].unmask24Db[b24];
                        const float maskerAct = std::clamp(specMaskBands24[b24], 0.0f, 1.0f);
                        dynMask24[b24] = (rawCut < 0.0f)
                            ? computeDynamicSidechainMaskDb(rawCut, maskerAct, selfAct, 1.0f)
                            : rawCut;
                    }
                    stemDsps[i].setSurgicalUnmaskFull24(dynMask24, dynMask24, true);
                }
                stemDsps[i].setUnmaskEq(solved[i].unmaskEq4Db);

                if (stemDirectives[i].hasSectionAutomation != 0 && curDynamicSection != MixSection::Idle)
                {
                    const int secIdx = (curDynamicSection == MixSection::Drop) ? 0
                                     : (curDynamicSection == MixSection::Breakdown ? 1 : 2);
                    const float tgtGainTrim = std::clamp(stemDirectives[i].sectionGainTrimDb[secIdx], -2.5f, 1.5f);
                    const float tgtWidth = std::clamp(solved[i].recommendedWidth + stemDirectives[i].sectionWidthTrim[secIdx], 0.15f, 1.65f);
                    const float tgtDepth = std::clamp(solved[i].recommendedDepth + stemDirectives[i].sectionDepthTrim[secIdx], 0.0f, 1.0f);
                    constexpr float kSecAlpha = 0.08f;
                    secSmoothGainDb[i] += kSecAlpha * (tgtGainTrim - secSmoothGainDb[i]);
                    secSmoothWidth[i]  += kSecAlpha * (tgtWidth - secSmoothWidth[i]);
                    secSmoothDepth[i]  += kSecAlpha * (tgtDepth - secSmoothDepth[i]);
                    const auto r = snapshots[i].role;
                    const bool isCounterMelody = (r == InstrumentRole::Guitar || r == InstrumentRole::AcousticGuitar
                                               || r == InstrumentRole::ElectricGuitar || r == InstrumentRole::PianoKeys
                                               || r == InstrumentRole::PluckArp || r == InstrumentRole::LeadSynth
                                               || r == InstrumentRole::FluteWoodwinds || r == InstrumentRole::HarpPlucked);
                    const float tgtFillDb = (hasActiveLeadTrack && isCounterMelody && leadPauseBlocks >= 4 && chunkPeaks[i] > 0.005f)
                        ? 1.15f : 0.0f;
                    fillLiftSmoothDb[i] += kSecAlpha * (tgtFillDb - fillLiftSmoothDb[i]);
                    stemDsps[i].setAutoGainDb(std::clamp(baseStemGainDb[i] + secSmoothGainDb[i] + fillLiftSmoothDb[i], -18.0f, 14.0f), false);
                    stemDsps[i].setWidthAndDepth(secSmoothWidth[i], secSmoothDepth[i], false);
                }

                stemDsps[i].process(stemBlock);

                if (options.mixVariant == BatchMixVariant::VocalUp && isConfidentVocalMixStem(snapshots[i]))
                    stemBlock.applyGain(0, chunk, std::pow(10.0f, 3.0f / 20.0f));

                if (options.exportIndividualStems && !stemWriters[i]->writeFromAudioSampleBuffer(stemBlock, 0, chunk))
                {
                    result.summaryReport = "Could not write stem output: " + stemFiles[i].getFullPathName().toStdString();
                    return result;
                }

                if (!includeStemInMixVariant(snapshots[i], options.mixVariant))
                    continue;
                masterBlock.addFrom(0, 0, stemBlock, 0, 0, chunk);
                masterBlock.addFrom(1, 0, stemBlock, 1, 0, chunk);
            }

            if (chunk < kBlock)
            {
                masterBlock.clear(0, chunk, kBlock - chunk);
                masterBlock.clear(1, chunk, kBlock - chunk);
            }
            masterDsp->process(masterBlock);
            copyCompensatedMasterBlock(masterRenderBuf, masterBlock, pos, masterLatency);

            setProg(0.38f + 0.42f * static_cast<float>(pos) / static_cast<float>(std::max(1, maxSamples)));
        }
        for (; pos < maxSamples + masterLatency; pos += kBlock)
        {
            if (isCancelled()) { result.cancelled = true; return result; }
            masterBlock.clear();
            masterDsp->process(masterBlock);
            copyCompensatedMasterBlock(masterRenderBuf, masterBlock, pos, masterLatency);
        }

        int exportedCount = 0;
        for (size_t i = 0; i < stemWriters.size(); ++i)
        {
            stemWriters[i].reset();
            if (stemWriteStatus[i].failed())
            {
                result.summaryReport = "Could not finish stem output: " + stemFiles[i].getFullPathName().toStdString()
                                     + " (" + stemWriteStatus[i].getErrorMessage().toStdString() + ")";
                return result;
            }
            ++exportedCount;
        }

        // PASS 3: Peak-first gain staging. Do not trade true-peak safety for exact LUFS.
        setProg(0.84f);
        const float ispCeilDbTp = getLoudnessTargetTruePeakDbTp(options.loudnessTarget);
        const float effectivePeakCeilingDbTp = ispCeilDbTp + options.correction.peakCeilingTrimDb;
        float preGainLufs = -70.0f;
        float preGainTruePeakDbTp = -90.0f;
        if (!RenderVerificationAnalyzer::measureBufferLoudness(
                masterRenderBuf, targetRate, preGainLufs, cancelFlag)
            || !RenderVerificationAnalyzer::measureBufferTruePeakDbTp(
                masterRenderBuf, preGainTruePeakDbTp, cancelFlag))
        {
            if (isCancelled())
                result.cancelled = true;
            else
                result.summaryReport = "Could not measure the pre-encode master peak and loudness.";
            return result;
        }

        const auto gainPlan = planPeakFirstGain(
            preGainLufs, preGainTruePeakDbTp, targetMasterLufs,
            effectivePeakCeilingDbTp, options.normalizeExactLufs);
        if (!gainPlan.valid)
        {
            result.summaryReport = "Could not calculate a safe peak-first master gain.";
            return result;
        }
        const float gainLin = std::pow(10.0f, gainPlan.gainDb / 20.0f);
        if (!std::isfinite(gainLin) || gainLin <= 0.0f)
        {
            result.summaryReport = "The peak-first master gain is not finite and positive.";
            return result;
        }
        for (int gainPos = 0; gainPos < maxSamples; gainPos += 65536)
        {
            if (isCancelled()) { result.cancelled = true; return result; }
            masterRenderBuf.applyGain(gainPos, std::min(65536, maxSamples - gainPos), gainLin);
        }

        // Strict 4x oversampled true-peak ceiling guard so exported masters never exceed the target dBTP ceiling.
        if (std::isfinite(effectivePeakCeilingDbTp) && (preGainTruePeakDbTp + gainPlan.gainDb) > (effectivePeakCeilingDbTp - 0.05f))
        {
            const float ceilingLin = std::pow(10.0f, effectivePeakCeilingDbTp / 20.0f);
            if (std::isfinite(ceilingLin) && ceilingLin > 0.0f && masterRenderBuf.getNumChannels() >= 2)
            {
                TruePeakLimiter::processBufferLatencyCompensated(
                    masterRenderBuf.getWritePointer(0),
                    masterRenderBuf.getWritePointer(1),
                    maxSamples,
                    ceilingLin);
            }
        }

        // PASS 4: F-Weighted TPDF Noise-Shaped Dither for 16-bit / 24-bit Integer Formats & Disk Write
        setProg(0.92f);
        if (options.tpdfDither && options.format != BatchOutputFormat::Wav32Float)
        {
            const int bits = (options.format == BatchOutputFormat::Wav16) ? 16 : 24;
            if (!applyTpdfNoiseShapedDither(masterRenderBuf, maxSamples, bits, cancelFlag))
            {
                result.cancelled = true;
                return result;
            }
        }

        juce::Result masterWriteStatus = juce::Result::ok();
        if (!outputIsSafe(outputFile, stemFiles, result.summaryReport))
            return result;
        auto masterWriter = createWriterForFormat(outputFile, targetRate, options.format, masterWriteStatus);
        if (masterWriter == nullptr)
        {
            result.summaryReport = "Cannot create master output: " + outputFile.getFullPathName().toStdString();
            if (masterWriteStatus.failed())
                result.summaryReport += " (" + masterWriteStatus.getErrorMessage().toStdString() + ")";
            return result;
        }
        bool masterWritten = true;
        for (int start = 0; start < maxSamples; start += 65536)
        {
            if (isCancelled()) { result.cancelled = true; return result; }
            if (!masterWriter->writeFromAudioSampleBuffer(masterRenderBuf, start,
                                                          std::min(65536, maxSamples - start)))
            {
                masterWritten = false;
                break;
            }
        }
        masterWriter.reset();
        if (!masterWritten || masterWriteStatus.failed())
        {
            result.summaryReport = "Could not finish master output: " + outputFile.getFullPathName().toStdString();
            if (masterWriteStatus.failed())
                result.summaryReport += " (" + masterWriteStatus.getErrorMessage().toStdString() + ")";
            return result;
        }

        const auto verified = RenderVerificationAnalyzer::analyzeFile(
            outputFile, targetMasterLufs, true, ispCeilDbTp, cancelFlag);
        if (verified.cancelled)
        {
            result.cancelled = true;
            return result;
        }
        if (!verified.valid || verified.sampleCount != maxSamples)
        {
            result.summaryReport = "Could not verify the written master: " + outputFile.getFullPathName().toStdString();
            if (verified.errorMessage.isNotEmpty())
                result.summaryReport += " (" + verified.errorMessage.toStdString() + ")";
            return result;
        }

        setProg(1.0f);
        result.success = true;
        result.renderedStemCount = static_cast<int>(stems.size());
        result.exportedStemFilesCount = exportedCount;
        result.totalRenderedSamples = maxSamples;
        result.sampleRate = targetRate;
        result.masterIntegratedLufs = verified.integratedLufs;
        result.masterLoudnessRangeLu = verified.loudnessRangeLu;
        result.masterMaxTruePeakDbTp = verified.maxTruePeakDbTp;
        result.verification = verified;
        result.loudnessLimitedByPeak = gainPlan.peakConstrained;
        result.loudnessShortfallLu = gainPlan.loudnessShortfallLu;
        result.finalPenalty = result.baselinePenalty = mixVerificationPenalty(verified);
        result.summaryReport = MultiTrackPanSolver::buildAutoMixReport(
            snapshots, directives, "Offline Batch AI Mix & Linear-Phase Master", false);
        if (!result.alignmentWarnings.empty())
        {
            result.summaryReport += "\n\nStem Alignment Notes:";
            for (const auto& w : result.alignmentWarnings)
                result.summaryReport += "\n- " + w;
        }
        if (gainPlan.peakConstrained)
            result.summaryReport += "\n\nPeak-first normalization preserved the configured true-peak ceiling. "
                "Loudness target shortfall: " + formatDb(gainPlan.loudnessShortfallLu) + " LU; "
                "no extra limiting was added to force the target.";
        if (verified.maxTruePeakDbTp > effectivePeakCeilingDbTp + 0.05f)
        {
            result.summaryReport += "\n\nError: the encoded output exceeded the true-peak ceiling after the safety margin. "
                "This render is rejected; lower the target or adjust the source mix.";
            result.success = false;
            return result;
        }

        const auto explanations = explainMixDecisions(snapshots, directives);
        for (const auto& directive : directives)
        {
            if (directive.valid == 0)
                continue;
            const auto snapshot = std::find_if(snapshots.begin(), snapshots.end(), [&directive](const auto& s) {
                return s.instanceId == directive.targetInstanceId;
            });
            if (snapshot == snapshots.end())
                continue;
            BatchStemSummary summary;
            summary.name = snapshot->trackName;
            summary.role = directive.assignedRole;
            summary.roleName = getRoleProfile(static_cast<InstrumentRole>(directive.assignedRole)).name;
            summary.roleConfidence = snapshot->roleConfidence;
            summary.pan = directive.assignedPan;
            summary.gainDb = directive.assignedGainDb;
            summary.widthPercent = directive.widthAmount;
            summary.hpfHz = directive.assignedHpfHz;
            for (size_t k = 0; k < summary.eq6Db.size(); ++k)
                summary.eq6Db[k] = directive.assignedEq6Db[k];
            const auto explanation = std::find_if(explanations.begin(), explanations.end(), [&directive](const auto& e) {
                return e.instanceId == directive.targetInstanceId;
            });
            if (explanation != explanations.end())
                summary.reasons = explanation->reasons;
            result.stems.push_back(std::move(summary));
        }
        return result;
    }

    // v74.0 AI Zero-Crossing & Tail-Safe Stem Boundary Cleaner (DC trim + micro fade-in/out)
public:
    static void cleanStemBoundaries(juce::AudioBuffer<float>& buf, double sampleRate) noexcept
    {
        const int n = buf.getNumSamples();
        const int chs = buf.getNumChannels();
        if (n < 64 || chs <= 0 || !std::isfinite(sampleRate) || sampleRate < 8000.0)
            return;

        for (int c = 0; c < chs; ++c)
        {
            float* ptr = buf.getWritePointer(c);
            double sum = 0.0;
            for (int i = 0; i < n; ++i)
                sum += static_cast<double>(ptr[i]);
            const float dc = static_cast<float>(sum / static_cast<double>(n));
            if (std::abs(dc) > 1.0e-5f)
            {
                for (int i = 0; i < n; ++i)
                    ptr[i] -= dc;
            }
        }

        const int fadeInLen = std::min(n / 4, std::max(8, static_cast<int>(std::llround(sampleRate * 0.0025))));
        const int fadeOutLen = std::min(n / 3, std::max(16, static_cast<int>(std::llround(sampleRate * 0.012))));
        for (int c = 0; c < chs; ++c)
        {
            float* ptr = buf.getWritePointer(c);
            for (int i = 0; i < fadeInLen; ++i)
                ptr[i] *= static_cast<float>(i) / static_cast<float>(fadeInLen);
            for (int i = 0; i < fadeOutLen; ++i)
                ptr[n - 1 - i] *= static_cast<float>(i) / static_cast<float>(fadeOutLen);
        }
    }

    struct LoopTrimBounds
    {
        bool valid = false;
        int startSample = 0;
        int endSample = 0;
        int alignedBars = 0;
    };

    // Finds zero-crossing boundaries aligned to musical bar lengths for click-free Standalone loops.
    static LoopTrimBounds findZeroCrossingBarLoop(const float* monoSamples,
                                                  int numSamples,
                                                  double sampleRate,
                                                  float bpm) noexcept
    {
        LoopTrimBounds out;
        if (monoSamples == nullptr || numSamples < 1024 || !std::isfinite(sampleRate) || sampleRate < 8000.0)
            return out;
        const float safeBpm = std::isfinite(bpm) ? std::clamp(bpm, 60.0f, 200.0f) : 124.0f;
        const int barSamples = std::max(512, static_cast<int>(std::llround(sampleRate * 4.0 * 60.0 / static_cast<double>(safeBpm))));
        const int bars = std::max(1, numSamples / barSamples);
        int targetEnd = std::min(numSamples - 1, bars * barSamples);

        auto findNearestZero = [&](int center) noexcept -> int {
            int best = center;
            float bestAbs = std::abs(monoSamples[center]);
            const int lo = std::max(0, center - 128);
            const int hi = std::min(numSamples - 1, center + 128);
            for (int i = lo; i <= hi; ++i)
            {
                const float a = std::abs(monoSamples[i]);
                if (a < bestAbs)
                {
                    bestAbs = a;
                    best = i;
                }
            }
            return best;
        };

        out.valid = true;
        out.startSample = findNearestZero(0);
        out.endSample = std::max(out.startSample + 256, findNearestZero(targetEnd));
        out.alignedBars = bars;
        return out;
    }

    // Scales a stem pack uniformly if any stem exceeds targetMaxPeakLinear (-6 dBFS = 0.501187),
    // preserving exact unity-fader mix balance when re-imported into a DAW.
    static float equalizeStemPackHeadroom(std::vector<juce::AudioBuffer<float>>& stems,
                                          float targetMaxPeakLinear = 0.501187f) noexcept
    {
        if (stems.empty() || targetMaxPeakLinear <= 0.01f)
            return 1.0f;
        float globalPeak = 0.0f;
        for (const auto& buf : stems)
        {
            for (int c = 0; c < buf.getNumChannels(); ++c)
                globalPeak = std::max(globalPeak, buf.getMagnitude(c, 0, buf.getNumSamples()));
        }
        if (globalPeak <= targetMaxPeakLinear)
            return 1.0f;
        const float scale = targetMaxPeakLinear / globalPeak;
        for (auto& buf : stems)
            buf.applyGain(scale);
        return scale;
    }
};

} // namespace aiautopan
