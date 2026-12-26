#pragma once

#include "AudioFeatures.h"
#include "InstrumentClassifier.h"
#include "OnnxRuntimeLoader.h"
#include <array>
#include <cmath>
#include <filesystem>
#include <string>

#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
  #include <onnxruntime_cxx_api.h>
#endif

namespace aiautopan
{

// Optional on-device ONNX Runtime adapter for quantized neural instrument/role classification.
// Compiles cleanly with zero runtime dependency when SMARTASS_ENABLE_ONNXRUNTIME is OFF,
// and blends seamlessly with the built-in heuristic InstrumentClassifier when a model is loaded.
class OnnxRoleClassifier
{
public:
    static constexpr int kInputFeatureDim = InstrumentClassifier::kInputDim;
    static constexpr int kExtendedInputFeatureDim = InstrumentClassifier::kExtendedInputDim;
    static constexpr int kOutputClassCount = InstrumentClassifier::kNumClasses;

    bool isRuntimeCompiledIn() const noexcept
    {
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
        return true;
#else
        return false;
#endif
    }

    bool isModelLoaded() const noexcept { return modelLoaded; }
    const std::string& getLoadedModelPath() const noexcept { return loadedPath; }

    bool loadModel(const std::string& onnxFilePath)
    {
        unload();
        if (onnxFilePath.empty() || !std::filesystem::exists(onnxFilePath))
            return false;
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
        if (!ensureOnnxRuntimeDllLoaded())
            return false;
        try
        {
            env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "SmartassVST");
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
#if defined(_WIN32)
            const std::wstring wpath = std::filesystem::path(onnxFilePath).wstring();
            session = std::make_unique<Ort::Session>(*env, wpath.c_str(), opts);
#else
            session = std::make_unique<Ort::Session>(*env, onnxFilePath.c_str(), opts);
#endif
            modelLoaded = true;
            loadedPath = onnxFilePath;
            expectedInputDim = kInputFeatureDim;
            try
            {
                const auto inShape = session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
                if (inShape.size() >= 2 && inShape[1] == kExtendedInputFeatureDim)
                    expectedInputDim = kExtendedInputFeatureDim;
            }
            catch (...) {}
            return true;
        }
        catch (...)
        {
            unload();
            return false;
        }
#else
        (void)onnxFilePath;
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
        expectedInputDim = kInputFeatureDim;
        loadedPath.clear();
    }

    // Blends neural logits/probabilities with the heuristic ClassificationResult when loaded.
    // Returns false (leaving `heuristic` untouched) if no ONNX model is active.
    bool blendWithHeuristic(const AudioFeatures& features,
                            ClassificationResult& heuristic,
                            float neuralWeight = 0.65f,
                            std::string_view trackName = {}) const noexcept
    {
        if (!modelLoaded)
            return false;
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
        try
        {
            auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            std::array<float, kInputFeatureDim> inputData12 {};
            std::array<float, kExtendedInputFeatureDim> inputData18 {};
            std::array<int64_t, 2> inputShape { 1, expectedInputDim };
            Ort::Value inputTensor(nullptr);
            if (expectedInputDim == kExtendedInputFeatureDim)
            {
                inputData18 = InstrumentClassifier::extractExtendedFeatureVector(features);
                inputTensor = Ort::Value::CreateTensor<float>(
                    memInfo, inputData18.data(), inputData18.size(), inputShape.data(), inputShape.size());
            }
            else
            {
                inputData12 = InstrumentClassifier::extractFeatureVector(features);
                inputTensor = Ort::Value::CreateTensor<float>(
                    memInfo, inputData12.data(), inputData12.size(), inputShape.data(), inputShape.size());
            }

            Ort::AllocatorWithDefaultOptions alloc;
            auto inName = session->GetInputNameAllocated(0, alloc);
            auto outName = session->GetOutputNameAllocated(0, alloc);
            const char* inNames[] { inName.get() };
            const char* outNames[] { outName.get() };

            auto outputs = session->Run(Ort::RunOptions{ nullptr }, inNames, &inputTensor, 1, outNames, 1);
            if (outputs.empty() || !outputs[0].IsTensor())
                return false;
            const auto info = outputs[0].GetTensorTypeAndShapeInfo();
            const size_t outCount = info.GetElementCount();
            if (outCount < static_cast<size_t>(kOutputClassCount))
                return false;

            const float* raw = outputs[0].GetTensorData<float>();
            std::array<float, kOutputClassCount> probs {};
            float maxLogit = raw[0];
            for (int c = 1; c < kOutputClassCount; ++c)
                if (std::isfinite(raw[c]))
                    maxLogit = std::max(maxLogit, raw[c]);
            float sumExp = 1e-9f;
            for (int c = 0; c < kOutputClassCount; ++c)
            {
                const float v = std::isfinite(raw[c]) ? std::exp(std::clamp(raw[c] - maxLogit, -30.0f, 0.0f)) : 0.0f;
                probs[static_cast<size_t>(c)] = v;
                sumExp += v;
            }
            const float w = std::clamp(neuralWeight * (1.0f - 0.45f * std::clamp(heuristic.margin, 0.0f, 1.0f)), 0.0f, 1.0f);
            const int nameHint = InstrumentClassifier::roleHintFromTrackName(trackName);
            const float lowEnergy = features.bandEnergies[0] + features.bandEnergies[1];
            const auto hintRole = static_cast<InstrumentRole>(std::max(0, nameHint));
            const bool plausibleHint = (nameHint >= 0)
                && !((hintRole == InstrumentRole::Kick || hintRole == InstrumentRole::Sub808) && lowEnergy < 0.25f)
                && !((hintRole == InstrumentRole::SupersawChords || hintRole == InstrumentRole::PluckArp
                      || hintRole == InstrumentRole::VocalLead || hintRole == InstrumentRole::BackingVocals
                      || hintRole == InstrumentRole::ChoirEnsemble || hintRole == InstrumentRole::LeadSynth
                      || hintRole == InstrumentRole::PadFXRiser || hintRole == InstrumentRole::FluteWoodwinds
                      || hintRole == InstrumentRole::HarpPlucked || hintRole == InstrumentRole::OrganRhodes)
                     && lowEnergy > 0.70f);

            float bestProb = -1.0f;
            float secondProb = 0.0f;
            int bestIdx = 0;
            for (int c = 0; c < kOutputClassCount; ++c)
            {
                float p = (1.0f - w) * heuristic.probabilities[static_cast<size_t>(c)]
                        + w * (probs[static_cast<size_t>(c)] / sumExp);
                if (plausibleHint && c == nameHint)
                    p = std::min(1.0f, p + (hintRole == InstrumentRole::PadFXRiser ? 0.90f : 0.55f));
                heuristic.probabilities[static_cast<size_t>(c)] = p;
                if (p > bestProb)
                {
                    secondProb = std::max(bestProb, 0.0f);
                    bestProb = p;
                    bestIdx = c;
                }
                else if (p > secondProb)
                {
                    secondProb = p;
                }
            }
            heuristic.role = (plausibleHint && nameHint >= kOutputClassCount)
                               ? hintRole
                               : static_cast<InstrumentRole>(bestIdx);
            heuristic.confidence = std::clamp(bestProb, 0.0f, 1.0f);
            heuristic.margin = std::max(0.0f, bestProb - secondProb);
            return true;
        }
        catch (...)
        {
            return false;
        }
#else
        (void)features;
        (void)heuristic;
        (void)neuralWeight;
        (void)trackName;
        return false;
#endif
    }

private:
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
#endif
    bool modelLoaded = false;
    int expectedInputDim = kInputFeatureDim;
    std::string loadedPath;
};

} // namespace aiautopan
