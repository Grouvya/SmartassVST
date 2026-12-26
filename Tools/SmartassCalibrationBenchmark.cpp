#include "AI/OfflineBatchStemRenderer.h"
#include "AI/OnnxRoleClassifier.h"
#include "AI/OnnxStemSeparator.h"
#include <juce_audio_utils/juce_audio_utils.h>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace
{

constexpr double kSampleRate = 44100.0;
constexpr double kPi = 3.14159265358979323846;

bool writeWav(const juce::File& file, const juce::AudioBuffer<float>& buf)
{
    file.deleteFile();
    juce::WavAudioFormat wav;
    auto stream = std::unique_ptr<juce::FileOutputStream>(file.createOutputStream());
    if (!stream || !stream->openedOk())
        return false;
    auto writer = std::unique_ptr<juce::AudioFormatWriter>(
        wav.createWriterFor(stream.get(), kSampleRate, static_cast<unsigned int>(buf.getNumChannels()), 24, {}, 0));
    if (!writer)
        return false;
    stream.release();
    return writer->writeFromAudioSampleBuffer(buf, 0, buf.getNumSamples());
}

std::vector<juce::File> generateSyntheticSong(const juce::File& dir, double bpm, bool includeVocal)
{
    dir.createDirectory();
    const int totalSamples = static_cast<int>(kSampleRate * 4.0);
    const double beatSamples = kSampleRate * 60.0 / bpm;

    auto makeBuf = [&]() {
        juce::AudioBuffer<float> b(2, totalSamples);
        b.clear();
        return b;
    };

    // Kick
    auto kick = makeBuf();
    for (int i = 0; i < totalSamples; ++i)
    {
        const double beatPos = std::fmod(static_cast<double>(i), beatSamples);
        const double t = beatPos / kSampleRate;
        const double env = std::exp(-t * 18.0);
        const double freq = 52.0 + 90.0 * std::exp(-t * 45.0);
        const float s = static_cast<float>(0.65 * env * std::sin(2.0 * kPi * freq * t));
        kick.setSample(0, i, s);
        kick.setSample(1, i, s);
    }

    // Bass
    auto bass = makeBuf();
    for (int i = 0; i < totalSamples; ++i)
    {
        const double t = static_cast<double>(i) / kSampleRate;
        const float s = static_cast<float>(0.32 * std::sin(2.0 * kPi * 55.0 * t)
                                         + 0.10 * std::sin(2.0 * kPi * 110.0 * t));
        bass.setSample(0, i, s);
        bass.setSample(1, i, s);
    }

    // Wide Synth Chords
    auto synth = makeBuf();
    for (int i = 0; i < totalSamples; ++i)
    {
        const double t = static_cast<double>(i) / kSampleRate;
        const float l = static_cast<float>(0.18 * std::sin(2.0 * kPi * 440.0 * t)
                                         + 0.14 * std::sin(2.0 * kPi * 659.25 * t));
        const float r = static_cast<float>(0.18 * std::sin(2.0 * kPi * 441.5 * t)
                                         + 0.14 * std::sin(2.0 * kPi * 660.5 * t));
        synth.setSample(0, i, l);
        synth.setSample(1, i, r);
    }

    std::vector<juce::File> files;
    auto addStem = [&](const juce::String& name, const juce::AudioBuffer<float>& b) {
        const auto f = dir.getChildFile(name);
        if (writeWav(f, b))
            files.push_back(f);
    };
    addStem("kick.wav", kick);
    addStem("bass.wav", bass);
    addStem("synth_chords.wav", synth);

    if (includeVocal)
    {
        auto vox = makeBuf();
        for (int i = 0; i < totalSamples; ++i)
        {
            const double t = static_cast<double>(i) / kSampleRate;
            const double phraseEnv = 0.5 + 0.5 * std::sin(2.0 * kPi * 0.5 * t);
            const float s = static_cast<float>(0.26 * phraseEnv * (
                std::sin(2.0 * kPi * 330.0 * t)
                + 0.55 * std::sin(2.0 * kPi * 1650.0 * t)
                + 0.35 * std::sin(2.0 * kPi * 3100.0 * t)));
            vox.setSample(0, i, s);
            vox.setSample(1, i, s);
        }
        addStem("lead_vocal.wav", vox);
    }
    return files;
}

} // namespace

int main(int argc, char* argv[])
{
    juce::ScopedJuceInitialiser_GUI juceInit;
    aiautopan::OnnxRoleClassifier onnxProbe;
    aiautopan::OnnxMixRegressor regProbe;
    const auto modelsDir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
        .getChildFile("SmartassVST").getChildFile("Models");
    const bool roleLoaded = onnxProbe.loadModel(modelsDir.getChildFile("role_classifier.onnx").getFullPathName().toStdString());
    const bool regLoaded = regProbe.loadModel(modelsDir.getChildFile("mix_regressor.onnx").getFullPathName().toStdString());
    std::cout << "=== Smartass VST Multi-Genre Calibration Benchmark ===\n"
              << "ONNX Runtime support compiled in: " << (onnxProbe.isRuntimeCompiledIn() ? "YES" : "NO (heuristic fallback)") << "\n"
              << "ONNX Models loaded (role/regressor): " << (roleLoaded ? "YES" : "NO") << " / " << (regLoaded ? "YES" : "NO") << "\n\n";

    juce::File customDir;
    juce::File dumpCsvFile;
    for (int i = 1; i + 1 < argc; ++i)
    {
        if (juce::String(argv[i]) == "--stems-dir")
            customDir = juce::File(argv[i + 1]);
        else if (juce::String(argv[i]) == "--dump-features")
            dumpCsvFile = juce::File(argv[i + 1]);
    }

    if (dumpCsvFile != juce::File())
    {
        if (!customDir.isDirectory())
        {
            std::cerr << "--dump-features requires --stems-dir <folder-of-stems>.\n";
            return 2;
        }
        juce::Array<juce::File> found;
        customDir.findChildFiles(found, juce::File::findFiles, true, "*.wav;*.flac;*.aif;*.aiff;*.mp3");
        juce::AudioFormatManager fm;
        fm.registerBasicFormats();
        aiautopan::SpectralAnalyzer analyzer;
        aiautopan::InstrumentClassifier classifier;
        juce::String csv;
        int rowsWritten = 0;
        for (const auto& f : found)
        {
            std::unique_ptr<juce::AudioFormatReader> reader(fm.createReaderFor(f));
            if (!reader || reader->lengthInSamples < 2048 || reader->sampleRate < 8000.0)
                continue;
            const int len = static_cast<int>(std::min<juce::int64>(reader->lengthInSamples, static_cast<juce::int64>(reader->sampleRate * 30.0)));
            juce::AudioBuffer<float> buf(2, len);
            buf.clear();
            if (!reader->read(&buf, 0, len, 0, true, true))
                continue;
            if (reader->numChannels == 1)
                buf.copyFrom(1, 0, buf, 0, 0, len);
            analyzer.reset(reader->sampleRate);
            for (int pos = 0; pos < len; pos += 512)
            {
                const int chunk = std::min(512, len - pos);
                analyzer.pushBlock(buf.getReadPointer(0) + pos, buf.getReadPointer(1) + pos, chunk);
            }
            const auto feat = analyzer.getLatestFeatures();
            const auto cls = classifier.classify(feat, f.getFileNameWithoutExtension().toStdString());
            const auto vec = aiautopan::InstrumentClassifier::extractFeatureVector(feat);
            for (size_t k = 0; k < vec.size(); ++k)
                csv << juce::String(vec[k], 6) << ",";
            csv << static_cast<int>(cls.role) << "\n";
            ++rowsWritten;
        }
        if (!dumpCsvFile.replaceWithText(csv))
        {
            std::cerr << "Failed to write feature CSV: " << dumpCsvFile.getFullPathName() << "\n";
            return 1;
        }
        std::cout << "Exported " << rowsWritten << " labeled feature rows to " << dumpCsvFile.getFullPathName() << "\n";
        return 0;
    }

    struct CaseSpec
    {
        const char* label;
        aiautopan::GenreProfile genre;
        aiautopan::LoudnessTarget target;
        double bpm;
        bool vocal;
    };

    const std::vector<CaseSpec> cases {
        { "Techno Club (-7 LUFS)",      aiautopan::GenreProfile::TechnoHouse,    aiautopan::LoudnessTarget::ClubPA,      132.0, false },
        { "Pop Vocal Stream (-14 LUFS)",aiautopan::GenreProfile::PopRnBVocal,    aiautopan::LoudnessTarget::Streaming,   118.0, true  },
        { "Hip-Hop Broadcast (-23 LUFS)",aiautopan::GenreProfile::HipHop808Drill,aiautopan::LoudnessTarget::Broadcast,   92.0,  true  },
        { "Rock Vinyl (-9 LUFS)",       aiautopan::GenreProfile::RockIndieLive,  aiautopan::LoudnessTarget::VinylMaster, 124.0, true  }
    };

    const auto root = juce::File::getSpecialLocation(juce::File::tempDirectory)
        .getChildFile("SmartassCalibrationBench_" + juce::String(juce::Random::getSystemRandom().nextInt(999999)));
    root.createDirectory();

    int failures = 0;
    std::cout << std::fixed << std::setprecision(2);
    for (size_t idx = 0; idx < cases.size(); ++idx)
    {
        const auto& c = cases[idx];
        std::vector<juce::File> stems;
        if (customDir.isDirectory())
        {
            juce::Array<juce::File> found;
            customDir.findChildFiles(found, juce::File::findFiles, false, "*.wav;*.flac;*.aif;*.aiff;*.mp3");
            for (const auto& f : found)
                stems.push_back(f);
        }
        else
        {
            stems = generateSyntheticSong(root.getChildFile("case_" + juce::String(static_cast<int>(idx))), c.bpm, c.vocal);
        }

        aiautopan::BatchRenderOptions opts;
        opts.genre = c.genre;
        opts.loudnessTarget = c.target;
        opts.closedLoopPasses = 1;
        opts.normalizeExactLufs = true;
        opts.tpdfDither = true;

        const auto outWav = root.getChildFile("out_" + juce::String(static_cast<int>(idx)) + ".wav");
        const auto res = aiautopan::OfflineBatchStemRenderer::renderStemsBatch(stems, outWav, opts);
        const float targetLufs = aiautopan::getLoudnessTargetLufs(c.target);
        const float ceilDbTp = aiautopan::getLoudnessTargetTruePeakDbTp(c.target);
        const bool ok = res.success && res.masterMaxTruePeakDbTp <= ceilDbTp + 0.15f;
        if (!ok)
            ++failures;

        std::cout << (ok ? "[PASS] " : "[FAIL] ") << c.label
                  << " | LUFS=" << res.masterIntegratedLufs << " (tgt " << targetLufs << ")"
                  << " | TP=" << res.masterMaxTruePeakDbTp << " dBTP (ceil " << ceilDbTp << ")"
                  << " | LRA=" << res.masterLoudnessRangeLu << " LU"
                  << " | Penalty=" << res.finalPenalty << "\n";
    }

    root.deleteRecursively();
    std::cout << "\nCalibration benchmark complete: " << (cases.size() - static_cast<size_t>(failures))
              << "/" << cases.size() << " passed.\n";
    return failures == 0 ? 0 : 1;
}
