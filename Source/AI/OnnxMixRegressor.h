#pragma once

#include "AudioFeatures.h"
#include "OnnxRuntimeLoader.h"
#include "InstrumentClassifier.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>

#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
  #include <onnxruntime_cxx_api.h>
#endif

namespace aiautopan
{

struct MixRegressorDeltas
{
    bool valid = false;
    float gainDeltaDb = 0.0f;           // [-4.0 .. +4.0 dB]
    float panDelta = 0.0f;              // [-0.35 .. +0.35]
    std::array<float, 6> eq6DeltaDb {}; // [-3.5 .. +3.5 dB]
};

// Optional on-device ONNX Runtime adapter for multi-track neural gain/pan/EQ regression.
// Input: float32 [1, 36] (18-D track features + 18-D arrangement context features).
// Output: float32 [1, 8] ([gainDeltaDb, panDelta, eq6DeltaDb[0..5]]).
// Compiles cleanly with zero runtime dependency when SMARTASS_ENABLE_ONNXRUNTIME is OFF.
class OnnxMixRegressor
{
public:
    static constexpr int kTrackDim = InstrumentClassifier::kExtendedInputDim; // 18
    static constexpr int kInputDim = kTrackDim * 2;                           // 36
    static constexpr int kOutputDim = 8;

    bool isRuntimeCompiledIn() const noexcept
    {
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
        return true;
#else
        return false;
#endif
    }

    bool isModelLoaded() const noexcept { return modelLoaded; }

    static MixRegressorDeltas clampPredictedDeltas(const std::array<float, kOutputDim>& raw) noexcept
    {
        MixRegressorDeltas out;
        auto finiteOrZero = [](float v) noexcept { return std::isfinite(v) ? v : 0.0f; };
        out.gainDeltaDb = std::clamp(finiteOrZero(raw[0]), -4.0f, 4.0f);
        out.panDelta = std::clamp(finiteOrZero(raw[1]), -0.35f, 0.35f);
        for (size_t i = 0; i < 6; ++i)
            out.eq6DeltaDb[i] = std::clamp(finiteOrZero(raw[2 + i]), -3.5f, 3.5f);
        out.valid = true;
        return out;
    }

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
            env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "SmartassMixReg");
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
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

    MixRegressorDeltas predict(const AudioFeatures& trackFeatures,
                               const AudioFeatures& mixContextFeatures) const noexcept
    {
        if (!modelLoaded)
            return {};
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME
        try
        {
            const auto tVec = InstrumentClassifier::extractExtendedFeatureVector(trackFeatures);
            const auto mVec = InstrumentClassifier::extractExtendedFeatureVector(mixContextFeatures);
            std::array<float, kInputDim> inputData {};
            std::copy_n(tVec.data(), kTrackDim, inputData.data());
            std::copy_n(mVec.data(), kTrackDim, inputData.data() + kTrackDim);

            const std::array<int64_t, 2> inShape { 1, kInputDim };
            auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value inTensor = Ort::Value::CreateTensor<float>(
                memInfo, inputData.data(), inputData.size(), inShape.data(), inShape.size());

            Ort::AllocatorWithDefaultOptions alloc;
            auto inName = session->GetInputNameAllocated(0, alloc);
            auto outName = session->GetOutputNameAllocated(0, alloc);
            const char* inNames[] { inName.get() };
            const char* outNames[] { outName.get() };

            auto outputs = session->Run(Ort::RunOptions{ nullptr }, inNames, &inTensor, 1, outNames, 1);
            if (outputs.empty() || !outputs[0].IsTensor())
                return {};
            const auto info = outputs[0].GetTensorTypeAndShapeInfo();
            if (info.GetElementCount() < static_cast<size_t>(kOutputDim))
                return {};

            const float* rawPtr = outputs[0].GetTensorData<float>();
            std::array<float, kOutputDim> rawArr {};
            std::copy_n(rawPtr, kOutputDim, rawArr.data());
            return clampPredictedDeltas(rawArr);
        }
        catch (...)
        {
            return {};
        }
#else
        (void)trackFeatures;
        (void)mixContextFeatures;
        return {};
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
