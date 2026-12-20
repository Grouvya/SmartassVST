#pragma once

#include "OfflineBatchStemRenderer.h"

#include <juce_core/juce_core.h>

#include <cmath>
#include <string>
#include <vector>

namespace aiautopan
{

/** Machine-readable summary of an offline render, for scripts and CI. */
inline juce::String buildBatchReportJson(const BatchRenderResult& result,
                                         const std::vector<juce::File>& inputs,
                                         const juce::File& masterFile,
                                         const BatchRenderOptions& options)
{
    const auto number = [](double value, int decimals) -> juce::var {
        if (!std::isfinite(value))
            return {};
        const double scale = std::pow(10.0, decimals);
        return std::round(value * scale) / scale;
    };
    const auto strings = [](const std::vector<std::string>& values) {
        juce::Array<juce::var> array;
        for (const auto& value : values)
            array.add(juce::String::fromUTF8(value.c_str()));
        return juce::var(array);
    };

    const auto& v = result.verification;
    auto* root = new juce::DynamicObject();
    juce::var rootVar(root);
    root->setProperty("schemaVersion", 1);
    root->setProperty("success", result.success);
    root->setProperty("master", masterFile.getFullPathName());
    root->setProperty("genre", juce::String(getGenreSettings(options.genre).name));
    root->setProperty("targetLufs", number(getLoudnessTargetLufs(options.loudnessTarget), 1));
    root->setProperty("sampleRate", result.sampleRate);
    root->setProperty("stemCount", result.renderedStemCount);

    juce::Array<juce::var> inputNames;
    for (const auto& input : inputs)
        inputNames.add(input.getFileName());
    root->setProperty("inputs", inputNames);

    auto* loudness = new juce::DynamicObject();
    loudness->setProperty("integratedLufs", number(result.masterIntegratedLufs, 2));
    loudness->setProperty("loudnessRangeLu", number(result.masterLoudnessRangeLu, 2));
    loudness->setProperty("truePeakDbTp", number(result.masterMaxTruePeakDbTp, 2));
    loudness->setProperty("samplePeakDbfs", number(v.maxSamplePeakDbfs, 2));
    root->setProperty("loudness", juce::var(loudness));

    auto* stereo = new juce::DynamicObject();
    stereo->setProperty("correlation", v.stereoCorrelationAvailable ? number(v.stereoCorrelation, 3) : juce::var());
    stereo->setProperty("monoFoldDb", v.monoFoldAvailable ? number(v.monoFoldLossDb, 2) : juce::var());
    stereo->setProperty("lowBandMonoFoldDb", v.lowBandMonoFoldAvailable ? number(v.lowBandMonoFoldDb, 2) : juce::var());
    stereo->setProperty("upperMidMonoFoldDb", v.upperMidMonoFoldAvailable ? number(v.upperMidMonoFoldDb, 2) : juce::var());
    root->setProperty("stereo", juce::var(stereo));

    auto* checks = new juce::DynamicObject();
    checks->setProperty("passed", v.getTechnicalChecksPassed());
    checks->setProperty("available", v.getTechnicalChecksAvailable());
    root->setProperty("technicalChecks", juce::var(checks));

    auto* loop = new juce::DynamicObject();
    loop->setProperty("renders", result.closedLoopRenders);
    loop->setProperty("baselinePenalty", number(result.baselinePenalty, 3));
    loop->setProperty("finalPenalty", number(result.finalPenalty, 3));
    loop->setProperty("applied", result.appliedCorrection.needed);
    loop->setProperty("widthScale", number(result.appliedCorrection.widthScale, 3));
    loop->setProperty("spreadScale", number(result.appliedCorrection.spreadScale, 3));
    loop->setProperty("bassMonoMinHz", number(result.appliedCorrection.bassMonoMinHz, 1));
    loop->setProperty("peakCeilingTrimDb", number(result.appliedCorrection.peakCeilingTrimDb, 2));
    loop->setProperty("reasons", strings(result.appliedCorrection.reasons));
    root->setProperty("closedLoop", juce::var(loop));

    juce::Array<juce::var> stems;
    for (const auto& stem : result.stems)
    {
        auto* item = new juce::DynamicObject();
        item->setProperty("name", juce::String::fromUTF8(stem.name.c_str()));
        item->setProperty("role", stem.role);
        item->setProperty("roleName", juce::String::fromUTF8(stem.roleName.c_str()));
        item->setProperty("roleConfidence", number(stem.roleConfidence, 3));
        item->setProperty("pan", number(stem.pan, 3));
        item->setProperty("gainDb", number(stem.gainDb, 2));
        item->setProperty("widthPercent", number(stem.widthPercent, 1));
        item->setProperty("hpfHz", number(stem.hpfHz, 1));
        juce::Array<juce::var> eq;
        for (const float band : stem.eq6Db)
            eq.add(number(band, 2));
        item->setProperty("eq6Db", eq);
        item->setProperty("reasons", strings(stem.reasons));
        stems.add(juce::var(item));
    }
    root->setProperty("stems", stems);

    return juce::JSON::toString(rootVar, false);
}

} // namespace aiautopan
