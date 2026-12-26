#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>

namespace aiautopan
{

struct CodecAuditionData
{
    juce::AudioBuffer<float> original;
    juce::AudioBuffer<float> encoded;
    double sampleRate = 0.0;
    juce::String fileName;
    bool truncated = false;
    bool resampled = false;
};

struct CodecAuditionResult
{
    std::shared_ptr<const CodecAuditionData> data;
    juce::String error;
    bool cancelled = false;
};

inline juce::AudioBuffer<float> resampleStereoBuffer(const juce::AudioBuffer<float>& src,
                                                     double srcRate,
                                                     double dstRate)
{
    const int srcSamples = src.getNumSamples();
    if (srcSamples <= 0 || !std::isfinite(srcRate) || !std::isfinite(dstRate) || srcRate <= 0.0 || dstRate <= 0.0)
        return {};
    const double ratio = srcRate / dstRate;
    const int dstSamples = std::max(1, static_cast<int>(std::llround(static_cast<double>(srcSamples) * dstRate / srcRate)));
    juce::AudioBuffer<float> dst(2, dstSamples);
    dst.clear();
    constexpr int kPad = 16;
    std::vector<float> padded(static_cast<size_t>(srcSamples + kPad), 0.0f);
    for (int ch = 0; ch < 2; ++ch)
    {
        const float* inPtr = src.getReadPointer(std::min(ch, src.getNumChannels() - 1));
        std::copy(inPtr, inPtr + srcSamples, padded.begin());
        std::fill(padded.begin() + srcSamples, padded.end(), 0.0f);

        juce::LagrangeInterpolator interp;
        interp.reset();
        float* outPtr = dst.getWritePointer(ch);
        int inPos = 0;
        int outPos = 0;
        while (outPos < dstSamples && inPos < srcSamples)
        {
            const int availIn = (srcSamples + kPad - 4) - inPos;
            if (availIn <= 0)
                break;
            const int maxOutForAvail = std::max(1, static_cast<int>(std::floor(static_cast<double>(availIn) / ratio)));
            const int chunkOut = std::min({ 4096, dstSamples - outPos, maxOutForAvail });
            const int used = interp.process(ratio, padded.data() + inPos, outPtr + outPos, chunkOut);
            outPos += chunkOut;
            inPos += std::max(0, used);
            if (used <= 0 && inPos >= srcSamples - 1)
                break;
        }
        for (int i = 0; i < dstSamples; ++i)
            if (!std::isfinite(outPtr[i]))
                outPtr[i] = 0.0f;
    }
    return dst;
}

inline CodecAuditionResult prepareCodecAudition(const juce::File& file,
                                               const std::atomic<bool>* cancel = nullptr,
                                               double targetSampleRate = 0.0)
{
    auto cancelled = [cancel] { return cancel != nullptr && cancel->load(std::memory_order_relaxed); };
    if (cancelled())
        return { {}, {}, true };

    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    auto reader = std::unique_ptr<juce::AudioFormatReader>(formats.createReaderFor(file));
    if (!reader)
        return { {}, "The selected audio file could not be decoded.", false };
    if (!std::isfinite(reader->sampleRate) || reader->sampleRate < 8000.0 || reader->sampleRate > 192000.0
        || reader->lengthInSamples <= 0 || reader->numChannels < 1 || reader->numChannels > 2)
        return { {}, "Choose a non-empty mono or stereo file between 8 and 192 kHz.", false };

    try
    {
        const auto limit = static_cast<juce::int64>(std::floor(reader->sampleRate * 30.0));
        const int samples = static_cast<int>(std::min(reader->lengthInSamples, limit));
        auto data = std::make_shared<CodecAuditionData>();
        data->sampleRate = reader->sampleRate;
        data->fileName = file.getFileName();
        data->truncated = reader->lengthInSamples > samples;
        data->original.setSize(2, samples);
        if (!reader->read(&data->original, 0, samples, 0, true, true))
            return { {}, "The selected audio could not be read completely.", false };
        if (reader->numChannels == 1)
            data->original.copyFrom(1, 0, data->original, 0, 0, samples);
        for (int channel = 0; channel < 2; ++channel)
            for (int i = 0; i < samples; ++i)
                if (!std::isfinite(data->original.getSample(channel, i)))
                    return { {}, "The selected audio contains non-finite samples.", false };
        if (cancelled())
            return { {}, {}, true };

        juce::MemoryBlock compressed;
        juce::OggVorbisAudioFormat vorbis;
        auto stream = std::make_unique<juce::MemoryOutputStream>(compressed, false);
        auto writer = std::unique_ptr<juce::AudioFormatWriter>(
            vorbis.createWriterFor(stream.get(), data->sampleRate, 2, 32, {}, 4));
        if (!writer)
            return { {}, "The Vorbis encoder does not support this audio format.", false };
        stream.release();
        for (int offset = 0; offset < samples; offset += 4096)
        {
            if (cancelled())
                return { {}, {}, true };
            const int count = std::min(4096, samples - offset);
            if (!writer->writeFromAudioSampleBuffer(data->original, offset, count))
                return { {}, "Could not encode the Vorbis preview.", false };
        }
        writer.reset();
        if (cancelled())
            return { {}, {}, true };
        auto encodedReader = std::unique_ptr<juce::AudioFormatReader>(
            vorbis.createReaderFor(new juce::MemoryInputStream(compressed, false), true));
        if (!encodedReader || encodedReader->sampleRate != data->sampleRate
            || encodedReader->numChannels != 2 || encodedReader->lengthInSamples != samples)
            return { {}, "The decoded Vorbis preview has an unexpected format or length.", false };
        data->encoded.setSize(2, samples);
        if (!encodedReader->read(&data->encoded, 0, samples, 0, true, true))
            return { {}, "Could not decode the Vorbis preview.", false };
        for (int channel = 0; channel < 2; ++channel)
            for (int i = 0; i < samples; ++i)
                if (!std::isfinite(data->encoded.getSample(channel, i)))
                    return { {}, "The decoded Vorbis preview contains non-finite samples.", false };
        if (cancelled())
            return { {}, {}, true };

        if (std::isfinite(targetSampleRate) && targetSampleRate >= 8000.0 && targetSampleRate <= 192000.0
            && std::abs(targetSampleRate - data->sampleRate) > 0.5)
        {
            auto resampledOrig = resampleStereoBuffer(data->original, data->sampleRate, targetSampleRate);
            if (cancelled())
                return { {}, {}, true };
            auto resampledEnc = resampleStereoBuffer(data->encoded, data->sampleRate, targetSampleRate);
            if (cancelled())
                return { {}, {}, true };
            if (resampledOrig.getNumSamples() > 0 && resampledOrig.getNumSamples() == resampledEnc.getNumSamples())
            {
                data->original = std::move(resampledOrig);
                data->encoded = std::move(resampledEnc);
                data->sampleRate = targetSampleRate;
                data->resampled = true;
            }
        }
        return { std::move(data), {}, false };
    }
    catch (const std::bad_alloc&)
    {
        return { {}, "Not enough memory to prepare the codec preview.", false };
    }
}

struct StreamingPlatformResult
{
    const char* platformName = "";
    float targetLufs = -14.0f;
    float maxCeilingDbTp = -1.0f;
    float normalizationGainDb = 0.0f; // Negative = turned down by platform
    float postNormPeakDbTp = -1.0f;
    bool codecClipRisk = false;       // True if AAC/Opus overshoot risks clipping
};

struct StreamingPlatformAudit
{
    StreamingPlatformResult spotify;
    StreamingPlatformResult appleSoundCheck;
    StreamingPlatformResult youtube;
    StreamingPlatformResult clubPa;
    bool anyClipRisk = false;
};

// Pre-release streaming normalization & lossy-codec inter-sample peak audit
inline StreamingPlatformAudit auditStreamingTargets(float integratedLufs,
                                                    float maxTruePeakDbTp,
                                                    float dynamicRangePlr) noexcept
{
    StreamingPlatformAudit audit;
    const float lufs = std::isfinite(integratedLufs) ? integratedLufs : -14.0f;
    const float tp = std::isfinite(maxTruePeakDbTp) ? maxTruePeakDbTp : -1.0f;
    const float plr = std::isfinite(dynamicRangePlr) ? dynamicRangePlr : 8.0f;
    const float aacCodecOvershootDb = (plr < 7.5f) ? 0.55f : 0.30f;

    auto evalPlatform = [&](const char* name, float tgtLufs, float ceilTp, bool allowUp) {
        StreamingPlatformResult r;
        r.platformName = name;
        r.targetLufs = tgtLufs;
        r.maxCeilingDbTp = ceilTp;
        float delta = tgtLufs - lufs;
        if (!allowUp && delta > 0.0f)
            delta = 0.0f; // Spotify/YouTube default normalization turns down loud masters without boosting quiet ones
        r.normalizationGainDb = delta;
        r.postNormPeakDbTp = tp + delta + aacCodecOvershootDb;
        r.codecClipRisk = (r.postNormPeakDbTp > ceilTp);
        return r;
    };

    audit.spotify = evalPlatform("Spotify", -14.0f, -1.0f, false);
    audit.appleSoundCheck = evalPlatform("Apple Sound Check", -16.0f, -1.0f, true);
    audit.youtube = evalPlatform("YouTube", -14.0f, -1.0f, false);
    audit.clubPa = evalPlatform("Club PA", -7.0f, -0.8f, true);
    audit.anyClipRisk = audit.spotify.codecClipRisk || audit.appleSoundCheck.codecClipRisk
                     || audit.youtube.codecClipRisk || audit.clubPa.codecClipRisk;
    return audit;
}

struct MixTranslationReport
{
    int clubScore = 100;
    int carScore = 100;
    int phoneScore = 100;
    int headphoneScore = 100;
    int overallScore = 100;
    std::vector<std::string> warnings;
};

// Multi-system Mix Translation Score across Club PA, Car Stereo, Phone Speaker, and Studio Headphones
inline MixTranslationReport computeMixTranslationReport(float integratedLufs,
                                                        float lowBandShare,
                                                        float midUpperBassShare,
                                                        float monoFoldLossDb,
                                                        float stereoCorrelation)
{
    MixTranslationReport rep;
    const float lufs = std::isfinite(integratedLufs) ? integratedLufs : -14.0f;
    const float low = std::isfinite(lowBandShare) ? std::clamp(lowBandShare, 0.0f, 1.0f) : 0.25f;
    const float upBass = std::isfinite(midUpperBassShare) ? std::clamp(midUpperBassShare, 0.0f, 1.0f) : 0.15f;
    const float monoLoss = std::isfinite(monoFoldLossDb) ? monoFoldLossDb : 0.0f;
    const float corr = std::isfinite(stereoCorrelation) ? std::clamp(stereoCorrelation, -1.0f, 1.0f) : 0.8f;

    if (monoLoss < -2.5f)
    {
        rep.clubScore -= 30;
        rep.phoneScore -= 25;
        rep.warnings.push_back("Mono fold-down loss exceeds 2.5 dB (Club PA & Phone mono risk).");
    }
    if (low > 0.22f && upBass < 0.08f)
    {
        rep.phoneScore -= 32;
        rep.warnings.push_back("Sub-only bass lacks 100-250 Hz harmonics (may vanish on Phone speakers).");
    }
    if (low > 0.44f)
    {
        rep.carScore -= 20;
        rep.warnings.push_back("Sub-bass share (>44%) may overload Car stereo subwoofers.");
    }
    if (corr < 0.20f)
    {
        rep.headphoneScore -= 22;
        rep.clubScore -= 18;
        rep.warnings.push_back("Low stereo correlation (<0.20) risks phase hollowing.");
    }
    if (lufs < -16.5f)
        rep.clubScore -= 15;

    rep.clubScore = std::clamp(rep.clubScore, 10, 100);
    rep.carScore = std::clamp(rep.carScore, 10, 100);
    rep.phoneScore = std::clamp(rep.phoneScore, 10, 100);
    rep.headphoneScore = std::clamp(rep.headphoneScore, 10, 100);
    rep.overallScore = (rep.clubScore + rep.carScore + rep.phoneScore + rep.headphoneScore) / 4;
    return rep;
}

}
