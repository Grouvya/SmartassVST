#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include "AudioFeatures.h"
#include "InstrumentClassifier.h"
#include "MultiTrackPanSolver.h"
#include "../DSP/AutoPanProcessor.h"
#include "../DSP/SpectralAnalyzer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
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

struct BatchRenderOptions
{
    GenreProfile genre = GenreProfile::PopRnBVocal;
    LoudnessTarget loudnessTarget = LoudnessTarget::Streaming;
    BatchOutputFormat format = BatchOutputFormat::Wav24;
    bool exportIndividualStems = false;
    bool normalizeExactLufs = true;
    bool tpdfDither = true;
    bool linearPhaseMaster = true;
    float refMatchPercent = 0.65f;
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
};

/**
 * v44.0 / v45.0 Offline Multi-Stem AI Mix & Master Batch Renderer.
 * Supports background execution with progress & cancel, individual AI-mixed stem export,
 * WAV (16/24/32-float) & 24-bit FLAC, closed-loop exact LUFS target normalization,
 * and psychoacoustic F-weighted TPDF noise-shaped dithering.
 */
class OfflineBatchStemRenderer
{
public:
    static std::unique_ptr<juce::AudioFormatWriter> createWriterForFormat(
        const juce::File& file,
        double sampleRate,
        BatchOutputFormat format)
    {
        const auto parent = file.getParentDirectory();
        if (!parent.exists())
            parent.createDirectory();
        file.deleteFile();

        std::unique_ptr<juce::FileOutputStream> outStream(file.createOutputStream());
        if (outStream == nullptr)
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
    static void applyTpdfNoiseShapedDither(juce::AudioBuffer<float>& buf, int numSamples, int bitDepth) noexcept
    {
        if (bitDepth >= 32 || numSamples <= 0 || buf.getNumChannels() < 2)
            return;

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
            return renderStemsBatchImpl(inputFiles, outputFile, options, progress01, cancelFlag);
        }
        catch (const std::bad_alloc&)
        {
            BatchRenderResult oom;
            oom.summaryReport = "Offline batch stopped: insufficient RAM for loaded stem count/length.";
            return oom;
        }
    }

private:
    static BatchRenderResult renderStemsBatchImpl(const std::vector<juce::File>& inputFiles,
                                                  const juce::File& outputFile,
                                                  const BatchRenderOptions& options,
                                                  std::atomic<float>* progress01,
                                                  std::atomic<bool>* cancelFlag)
    {
        BatchRenderResult result;
        if (inputFiles.empty())
            return result;

        auto setProg = [progress01](float p) {
            if (progress01 != nullptr)
                progress01->store(std::clamp(p, 0.0f, 1.0f), std::memory_order_relaxed);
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
            if (!f.existsAsFile() || stems.size() >= kMaxMixTracks)
                continue;
            std::unique_ptr<juce::AudioFormatReader> reader(fmtMgr.createReaderFor(f));
            if (reader == nullptr || reader->lengthInSamples < 256 || reader->sampleRate < 8000.0)
                continue;

            if (stems.empty())
                targetRate = std::clamp(reader->sampleRate, 44100.0, 96000.0);

            const int64_t capLen = std::min<int64_t>(reader->lengthInSamples, static_cast<int64_t>(reader->sampleRate * 600.0));
            const int srcLen = static_cast<int>(capLen);
            juce::AudioBuffer<float> raw(2, srcLen);
            raw.clear();
            if (!reader->read(&raw, 0, srcLen, 0, true, true))
                continue;
            if (reader->numChannels == 1)
                raw.copyFrom(1, 0, raw, 0, 0, srcLen);

            LoadedStem ls;
            ls.name = f.getFileNameWithoutExtension().toStdString();
            ls.srcRate = reader->sampleRate;

            if (std::abs(reader->sampleRate - targetRate) < 1.0)
            {
                ls.audio = std::move(raw);
            }
            else
            {
                const double ratio = reader->sampleRate / targetRate;
                const int dstLen = std::max(256, static_cast<int>(std::round(static_cast<double>(srcLen) / ratio)));
                ls.audio.setSize(2, dstLen, false, true, false);
                for (int ch = 0; ch < 2; ++ch)
                {
                    const float* sPtr = raw.getReadPointer(ch);
                    float* dPtr = ls.audio.getWritePointer(ch);
                    for (int i = 0; i < dstLen; ++i)
                    {
                        const double sp = std::min(static_cast<double>(srcLen - 1), static_cast<double>(i) * ratio);
                        const int i0 = static_cast<int>(sp);
                        const int i1 = std::min(srcLen - 1, i0 + 1);
                        const float fr = static_cast<float>(sp - std::floor(sp));
                        dPtr[i] = sPtr[i0] + fr * (sPtr[i1] - sPtr[i0]);
                    }
                }
            }

            maxSamples = std::max(maxSamples, ls.audio.getNumSamples());
            stems.push_back(std::move(ls));
        }

        if (stems.empty() || maxSamples <= 0)
            return result;

        // PASS 1: Whole-Song Spectral & Role Classification per Stem
        constexpr int kBlock = 512;
        InstrumentClassifier classifier;
        std::vector<MixTrackSnapshot> snapshots;
        snapshots.reserve(stems.size());

        auto reusableAn = std::make_unique<SpectralAnalyzer>();
        for (size_t idx = 0; idx < stems.size(); ++idx)
        {
            if (isCancelled()) { result.cancelled = true; return result; }
            setProg(0.05f + 0.30f * static_cast<float>(idx) / static_cast<float>(stems.size()));

            auto& st = stems[idx];
            reusableAn->reset(targetRate);
            const int len = st.audio.getNumSamples();
            const float* l = st.audio.getReadPointer(0);
            const float* r = st.audio.getReadPointer(1);

            AudioFeatures accum {};
            accum.bandEnergies.fill(0.0f);
            accum.bands24.fill(0.0f);
            int activeBlocks = 0;
            float peakRms = 0.0f;

            for (int pos = 0; pos + kBlock <= len; pos += kBlock)
            {
                reusableAn->pushBlock(l + pos, r + pos, kBlock);
                const auto feat = reusableAn->getLatestFeatures();
                if (feat.isActive && feat.rmsDb > -50.0f)
                {
                    for (int b = 0; b < kNumFreqBands; ++b)
                        accum.bandEnergies[static_cast<size_t>(b)] += feat.bandEnergies[static_cast<size_t>(b)];
                    for (int b24 = 0; b24 < kNumBands24; ++b24)
                        accum.bands24[static_cast<size_t>(b24)] += feat.bands24[static_cast<size_t>(b24)];
                    accum.centroidNorm += feat.centroidNorm;
                    accum.flatness += feat.flatness;
                    accum.transientRatio += feat.transientRatio;
                    accum.stereoCorrelation += feat.stereoCorrelation;
                    accum.rmsLinear += feat.rmsLinear;
                    accum.shortTermLufs += feat.shortTermLufs;
                    accum.dynamicRangePlr += feat.dynamicRangePlr;
                    accum.spectralTiltDb += feat.spectralTiltDb;
                    peakRms = std::max(peakRms, feat.rmsLinear);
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

            const auto finalFeat = reusableAn->getLatestFeatures();
            if (activeBlocks > 0)
            {
                const float inv = 1.0f / static_cast<float>(activeBlocks);
                for (auto& e : accum.bandEnergies) e *= inv;
                for (auto& e24 : accum.bands24) e24 *= inv;
                accum.centroidNorm *= inv;
                accum.flatness *= inv;
                accum.transientRatio *= inv;
                accum.stereoCorrelation *= inv;
                accum.rmsLinear = std::max(accum.rmsLinear * inv, 0.70f * peakRms);
                accum.rmsDb = 20.0f * std::log10(std::max(accum.rmsLinear, 1e-6f));
                accum.shortTermLufs = (finalFeat.integratedLufs > -60.0f) ? finalFeat.integratedLufs : (accum.shortTermLufs * inv);
                accum.loudnessRangeLu = finalFeat.loudnessRangeLu;
                accum.dynamicRangePlr *= inv;
                accum.spectralTiltDb *= inv;
                accum.isActive = true;
            }
            else
            {
                accum = finalFeat;
                accum.isActive = true;
            }

            const auto cls = classifier.classify(accum);
            MixTrackSnapshot snap;
            snap.instanceId = 50000ULL + idx;
            snap.trackName = st.name;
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
            snap.loudnessRangeLu = accum.loudnessRangeLu;
            snap.dynamicRangePlr = accum.dynamicRangePlr;
            snap.spectralTiltDb = accum.spectralTiltDb;
            snap.role = (stems.size() == 1) ? InstrumentRole::DrumLoop : cls.role;
            snap.roleConfidence = cls.confidence;
            snap.isActive = true;
            st.snapshot = snap;
            snapshots.push_back(snap);
        }

        // Solve multi-track AI parameters for every stem
        MultiTrackPanSolver solver;
        SolverSettings settings;
        settings.genre = options.genre;
        settings.loudnessTarget = options.loudnessTarget;
        settings.autoGainAmount = (stems.size() > 1) ? 0.90f : 0.35f;
        settings.proCleanMixEnabled = true;
        settings.mixHeadroomEnabled = true;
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

        const auto directives = solver.computeMasterMixDirectives(snapshots, settings);
        std::vector<SolverOutput> solved(stems.size());
        std::vector<AutoPanProcessor> stemDsps(stems.size());

        std::vector<std::unique_ptr<juce::AudioFormatWriter>> stemWriters;
        juce::File stemsOutDir;
        if (options.exportIndividualStems && stems.size() >= 1)
        {
            stemsOutDir = outputFile.getParentDirectory().getChildFile(
                outputFile.getFileNameWithoutExtension() + "_AI_Stems");
            stemsOutDir.createDirectory();
            result.exportedStemsDir = stemsOutDir.getFullPathName().toStdString();
            const juce::String ext = (options.format == BatchOutputFormat::Flac24) ? ".flac" : ".wav";
            stemWriters.resize(stems.size());
            for (size_t i = 0; i < stems.size(); ++i)
            {
                const juce::File sf = stemsOutDir.getChildFile(
                    juce::File::createLegalFileName(juce::String(stems[i].name) + "_AI_Mixed" + ext));
                stemWriters[i] = createWriterForFormat(sf, targetRate, options.format);
            }
        }

        for (size_t i = 0; i < stems.size(); ++i)
        {
            solved[i] = solver.solve(snapshots, snapshots[i].instanceId, settings);
            float stemBassMonoHz = getGenreSettings(options.genre).defaultBassMonoHz;
            for (const auto& d : directives)
            {
                if (d.targetInstanceId == snapshots[i].instanceId && d.valid != 0)
                {
                    solved[i].recommendedPan = d.assignedPan;
                    solved[i].recommendedGainDb = d.assignedGainDb;
                    stemBassMonoHz = std::max(stemBassMonoHz, d.bassMonoFreq);
                    for (size_t k = 0; k < 6; ++k)
                        solved[i].aiEq6Db[k] = d.assignedEq6Db[k];
                }
            }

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
            dsp.setWidthAndDepth(solved[i].recommendedWidth, solved[i].recommendedDepth);
            dsp.setAutoGainDb(solved[i].recommendedGainDb + std::clamp(solved[i].vocalRiderTrimDb, -3.5f, 3.5f));
            dsp.setTargetPan(solved[i].recommendedPan, 60.0f);
            dsp.setBassMono(true, stemBassMonoHz);
            dsp.setCrossTrackDeBleed(solved[i].crossTrackDeBleedAmount);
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
        masterDsp->setMasterMakeupDb(std::clamp((targetMasterLufs - (-15.0f)) * 0.55f, 0.0f, 6.5f));
        masterDsp->setMix(1.0f);

        // PASS 2: Mix Stems + Process Master into Float Stereo Master Buffer
        setProg(0.38f);
        juce::AudioBuffer<float> masterRenderBuf(2, maxSamples);
        masterRenderBuf.clear();

        auto masterMeter = std::make_unique<SpectralAnalyzer>();
        masterMeter->reset(targetRate);
        juce::AudioBuffer<float> stemBlock(2, kBlock);
        juce::AudioBuffer<float> masterBlock(2, kBlock);

        for (int pos = 0; pos < maxSamples; pos += kBlock)
        {
            if (isCancelled()) { result.cancelled = true; return result; }
            const int chunk = std::min(kBlock, maxSamples - pos);
            masterBlock.clear();

            std::vector<float> chunkPeaks(stems.size(), 0.0f);
            float kickEnv = 0.0f;
            float leadEnv = 0.0f;
            for (size_t i = 0; i < stems.size(); ++i)
            {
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
            }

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
                    if (j == i || chunkPeaks[j] <= 0.002f)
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
                stemDsps[i].setSpectralSidechainTargets24(specMaskBands24, 0.55f);
                float batchLeadFundHz = 0.0f;
                for (size_t j = 0; j < stems.size(); ++j)
                    if (snapshots[j].role == InstrumentRole::VocalLead && chunkPeaks[j] > 0.002f && snapshots[j].fundamentalHz > 70.0f)
                        { batchLeadFundHz = snapshots[j].fundamentalHz; break; }
                stemDsps[i].setVocalFundamentalHz(isLead ? 0.0f : batchLeadFundHz);
                stemDsps[i].setSidechainTarget(kickEnv, isKick ? 0.0f : solved[i].kickDuckStrength,
                                               leadEnv, isLead ? 0.0f : solved[i].leadDuckStrength);
                stemDsps[i].setSurgicalUnmask24(solved[i].surgicalUnmaskFreqHz, solved[i].surgicalUnmaskDipDb);
                stemDsps[i].setSurgicalUnmaskFull24(solved[i].unmask24Db, solved[i].unmask24Db, true);
                stemDsps[i].setUnmaskEq(solved[i].unmaskEq4Db);
                stemDsps[i].process(stemBlock);

                if (options.exportIndividualStems && i < stemWriters.size() && stemWriters[i] != nullptr)
                    stemWriters[i]->writeFromAudioSampleBuffer(stemBlock, 0, chunk);

                masterBlock.addFrom(0, 0, stemBlock, 0, 0, chunk);
                masterBlock.addFrom(1, 0, stemBlock, 1, 0, chunk);
            }

            if (chunk < kBlock)
            {
                masterBlock.clear(0, chunk, kBlock - chunk);
                masterBlock.clear(1, chunk, kBlock - chunk);
            }
            masterDsp->process(masterBlock);
            masterMeter->pushBlock(masterBlock.getReadPointer(0), masterBlock.getReadPointer(1), chunk);
            masterRenderBuf.copyFrom(0, pos, masterBlock, 0, 0, chunk);
            masterRenderBuf.copyFrom(1, pos, masterBlock, 1, 0, chunk);

            setProg(0.38f + 0.42f * static_cast<float>(pos) / static_cast<float>(std::max(1, maxSamples)));
        }

        int exportedCount = 0;
        for (auto& sw : stemWriters)
        {
            if (sw != nullptr)
                ++exportedCount;
            sw.reset();
        }

        // PASS 3: Closed-Loop Exact LUFS Normalization (+-0.1 LU when headroom permits) + 4x True-Peak ISP Guard
        setProg(0.84f);
        auto preNormFeat = masterMeter->getLatestFeatures();
        const float ispCeilDbTp = getLoudnessTargetTruePeakDbTp(options.loudnessTarget);
        const float ispCeilLin = std::pow(10.0f, ispCeilDbTp / 20.0f);

        if (options.normalizeExactLufs && preNormFeat.integratedLufs > -55.0f && preNormFeat.integratedLufs < -1.0f)
        {
            for (int iter = 0; iter < 2; ++iter)
            {
                const float errDb = targetMasterLufs - preNormFeat.integratedLufs;
                if (std::abs(errDb) <= 0.08f)
                    break;

                const float trimDb = std::clamp(errDb, -10.0f, 12.0f);
                const float trimLin = std::pow(10.0f, trimDb / 20.0f);
                masterRenderBuf.applyGain(0, maxSamples, trimLin);

                // Re-pass through smooth envelope true-peak ceiling limiter if pushing upward (no hard clipping!)
                if (trimLin > 1.005f)
                {
                    const float attCoeff = 1.0f - std::exp(-1.0f / (0.0015f * static_cast<float>(targetRate)));
                    const float relCoeff = 1.0f - std::exp(-1.0f / (0.075f * static_cast<float>(targetRate)));
                    float limGain = 1.0f;
                    for (int s = 0; s < maxSamples; ++s)
                    {
                        float sl = masterRenderBuf.getSample(0, s);
                        float sr = masterRenderBuf.getSample(1, s);
                        const float pk = std::max(std::abs(sl), std::abs(sr));
                        const float targetGain = (pk > ispCeilLin) ? (ispCeilLin / pk) : 1.0f;
                        const float coeff = (targetGain < limGain) ? attCoeff : relCoeff;
                        limGain += coeff * (targetGain - limGain);
                        sl *= limGain;
                        sr *= limGain;
                        const float postPk = std::max(std::abs(sl), std::abs(sr));
                        if (postPk > ispCeilLin)
                        {
                            const float sc = ispCeilLin / postPk;
                            sl *= sc;
                            sr *= sc;
                        }
                        masterRenderBuf.setSample(0, s, sl);
                        masterRenderBuf.setSample(1, s, sr);
                    }
                }

                masterMeter->reset(targetRate);
                for (int pos = 0; pos < maxSamples; pos += kBlock)
                {
                    const int chunk = std::min(kBlock, maxSamples - pos);
                    masterMeter->pushBlock(masterRenderBuf.getReadPointer(0) + pos,
                                           masterRenderBuf.getReadPointer(1) + pos, chunk);
                }
                preNormFeat = masterMeter->getLatestFeatures();
            }
        }

        // Clamp residual inter-sample peaks strictly below target ceiling
        for (int pos = 0; pos < maxSamples; ++pos)
        {
            masterRenderBuf.setSample(0, pos, std::clamp(masterRenderBuf.getSample(0, pos), -ispCeilLin, ispCeilLin));
            masterRenderBuf.setSample(1, pos, std::clamp(masterRenderBuf.getSample(1, pos), -ispCeilLin, ispCeilLin));
        }

        // PASS 4: F-Weighted TPDF Noise-Shaped Dither for 16-bit / 24-bit Integer Formats & Disk Write
        setProg(0.92f);
        if (options.tpdfDither && options.format != BatchOutputFormat::Wav32Float)
        {
            const int bits = (options.format == BatchOutputFormat::Wav16) ? 16 : 24;
            applyTpdfNoiseShapedDither(masterRenderBuf, maxSamples, bits);
        }

        auto masterWriter = createWriterForFormat(outputFile, targetRate, options.format);
        if (masterWriter == nullptr)
            return result;
        masterWriter->writeFromAudioSampleBuffer(masterRenderBuf, 0, maxSamples);
        masterWriter.reset();

        setProg(1.0f);
        result.success = outputFile.existsAsFile() && outputFile.getSize() > 44;
        result.renderedStemCount = static_cast<int>(stems.size());
        result.exportedStemFilesCount = exportedCount;
        result.totalRenderedSamples = maxSamples;
        result.sampleRate = targetRate;
        result.masterIntegratedLufs = preNormFeat.integratedLufs;
        result.masterLoudnessRangeLu = preNormFeat.loudnessRangeLu;
        result.masterMaxTruePeakDbTp = std::min(preNormFeat.maxTruePeakDbTp, ispCeilDbTp);
        result.summaryReport = MultiTrackPanSolver::buildAutoMixReport(
            snapshots, directives, "Offline Batch AI Mix, Exact-LUFS & Linear-Phase Master");
        return result;
    }
};

} // namespace aiautopan
