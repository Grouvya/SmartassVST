#pragma once

#include "OnnxRuntimeLoader.h"
#include <juce_audio_basics/juce_audio_basics.h>
#include <array>
#include <filesystem>
#include <memory>
#include <string>

#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
  #include <onnxruntime_cxx_api.h>
#endif

namespace aiautopan
{

// Optional on-device ONNX 4-stem separator adapter (Drums, Bass, Vocals, Other/Synths).
// Designed for offline / background-thread separation (e.g., HTDemucs / MDX-Net ONNX models).
// Compiles cleanly with zero runtime overhead when SMARTASS_ENABLE_ONNXRUNTIME is OFF.
class OnnxStemSeparator
{
public:
    struct SeparatedStems
    {
        bool valid = false;
        juce::AudioBuffer<float> drums;
        juce::AudioBuffer<float> bass;
        juce::AudioBuffer<float> vocals;
        juce::AudioBuffer<float> other;
    };

    bool isRuntimeCompiledIn() const noexcept
    {
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
        return true;
#else
        return false;
#endif
    }

    bool isModelLoaded() const noexcept { return modelLoaded; }

    bool loadModel(const std::string& onnxPath)
    {
        unload();
        if (onnxPath.empty() || !std::filesystem::exists(onnxPath))
            return false;
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
        if (!ensureOnnxRuntimeDllLoaded())
            return false;
        try
        {
            env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "SmartassStemSep");
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(2);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#if defined(_WIN32)
            const std::wstring wpath = std::filesystem::path(onnxPath).wstring();
            session = std::make_unique<Ort::Session>(*env, wpath.c_str(), opts);
#else
            session = std::make_unique<Ort::Session>(*env, onnxPath.c_str(), opts);
#endif
            modelLoaded = true;
            return true;
        }
        catch (...)
        {
            unload();
            return false;
        }
#else
        (void)onnxPath;
        return false;
#endif
    }

    void unload() noexcept
    {
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
        session.reset();
        env.reset();
#endif
        modelLoaded = false;
    }

    // Computes a symmetric raised-cosine (Hann) crossfade window of length `overlapSamples` for OLA stitching.
    static std::vector<float> computeFadeInWeights(int overlapSamples)
    {
        std::vector<float> w;
        if (overlapSamples <= 0)
            return w;
        w.resize(static_cast<size_t>(overlapSamples));
        constexpr double kPi = 3.14159265358979323846;
        for (int i = 0; i < overlapSamples; ++i)
        {
            const double phase = (static_cast<double>(i) + 0.5) / static_cast<double>(overlapSamples);
            w[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos(kPi * phase)));
        }
        return w;
    }

    // Accumulates a processed chunk into `dst` using raised-cosine crossfading over `overlapSamples`.
    static void overlapAddChunk(juce::AudioBuffer<float>& dst,
                                const juce::AudioBuffer<float>& chunk,
                                int dstStartSample,
                                int validChunkSamples,
                                int overlapSamples,
                                bool isFirstChunk,
                                bool isLastChunk)
    {
        const int totalSamples = dst.getNumSamples();
        const int channels = std::min(dst.getNumChannels(), chunk.getNumChannels());
        const int copyLen = std::min(validChunkSamples, totalSamples - dstStartSample);
        if (copyLen <= 0 || channels <= 0)
            return;

        const int fadeInLen = isFirstChunk ? 0 : std::min(overlapSamples, copyLen);
        const auto fadeIn = computeFadeInWeights(fadeInLen);
        const int fadeOutStart = isLastChunk ? copyLen : std::max(fadeInLen, copyLen - overlapSamples);
        const int fadeOutLen = copyLen - fadeOutStart;
        const auto fadeOutW = computeFadeInWeights(fadeOutLen);

        for (int ch = 0; ch < channels; ++ch)
        {
            float* outPtr = dst.getWritePointer(ch);
            const float* inPtr = chunk.getReadPointer(ch);
            for (int i = 0; i < copyLen; ++i)
            {
                float weight = 1.0f;
                if (i < fadeInLen)
                    weight = fadeIn[static_cast<size_t>(i)];
                else if (i >= fadeOutStart && fadeOutLen > 0)
                    weight = 1.0f - fadeOutW[static_cast<size_t>(i - fadeOutStart)];
                outPtr[dstStartSample + i] += inPtr[i] * weight;
            }
        }
    }

    // Runs offline 4-stem separation on a stereo buffer using chunked overlap-add
    // (6 s chunks with 0.5 s Hann crossfade) so arbitrarily long tracks don't OOM.
    // Returns valid=false if no ONNX model is loaded so callers fall back to heuristic StemRemixEngine.
    SeparatedStems separateOffline(const juce::AudioBuffer<float>& stereoMix,
                                   int chunkSamples = 264600,
                                   int overlapSamples = 22050) const
    {
        SeparatedStems out;
        if (!modelLoaded || stereoMix.getNumChannels() < 2 || stereoMix.getNumSamples() <= 0)
            return out;
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
        try
        {
            const int totalSamples = stereoMix.getNumSamples();
            const int effChunk = std::max(4096, std::min(chunkSamples, totalSamples));
            const int effOverlap = (effChunk < totalSamples) ? std::clamp(overlapSamples, 0, effChunk / 4) : 0;
            const int hop = std::max(1, effChunk - effOverlap);

            out.drums.setSize(2, totalSamples, false, true, true);
            out.bass.setSize(2, totalSamples, false, true, true);
            out.vocals.setSize(2, totalSamples, false, true, true);
            out.other.setSize(2, totalSamples, false, true, true);

            Ort::AllocatorWithDefaultOptions alloc;
            auto inName = session->GetInputNameAllocated(0, alloc);
            auto outName = session->GetOutputNameAllocated(0, alloc);
            const char* inNames[] { inName.get() };
            const char* outNames[] { outName.get() };
            auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

            std::vector<float> inputData;
            juce::AudioBuffer<float> chunkStem(2, effChunk);

            for (int start = 0; start < totalSamples; start += hop)
            {
                const int validLen = std::min(effChunk, totalSamples - start);
                const bool isFirst = (start == 0);
                const bool isLast = (start + effChunk >= totalSamples);

                inputData.assign(static_cast<size_t>(2 * validLen), 0.0f);
                std::copy_n(stereoMix.getReadPointer(0) + start, validLen, inputData.data());
                std::copy_n(stereoMix.getReadPointer(1) + start, validLen, inputData.data() + validLen);

                const std::array<int64_t, 3> inShape { 1, 2, validLen };
                Ort::Value inTensor = Ort::Value::CreateTensor<float>(
                    memInfo, inputData.data(), inputData.size(), inShape.data(), inShape.size());

                auto outputs = session->Run(Ort::RunOptions{ nullptr }, inNames, &inTensor, 1, outNames, 1);
                if (outputs.empty() || !outputs[0].IsTensor())
                    return {};
                const auto info = outputs[0].GetTensorTypeAndShapeInfo();
                if (info.GetElementCount() < static_cast<size_t>(4 * 2 * validLen))
                    return {};

                const float* raw = outputs[0].GetTensorData<float>();
                auto accumStem = [&](juce::AudioBuffer<float>& dst, int stemIdx) {
                    const float* base = raw + static_cast<size_t>(stemIdx) * static_cast<size_t>(2 * validLen);
                    std::copy_n(base, validLen, chunkStem.getWritePointer(0));
                    std::copy_n(base + validLen, validLen, chunkStem.getWritePointer(1));
                    overlapAddChunk(dst, chunkStem, start, validLen, effOverlap, isFirst, isLast);
                };
                accumStem(out.drums, 0);
                accumStem(out.bass, 1);
                accumStem(out.other, 2);
                accumStem(out.vocals, 3);

                if (isLast)
                    break;
            }
            out.valid = true;
            return out;
        }
        catch (...)
        {
            return {};
        }
#else
        (void)stereoMix;
        (void)chunkSamples;
        (void)overlapSamples;
        return out;
#endif
    }

private:
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
#endif
    bool modelLoaded = false;
};

} // namespace aiautopan
