#pragma once

#include "AudioFeatures.h"
#include "RoleLearning.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <initializer_list>
#include <string_view>

namespace aiautopan
{

/**
 * Real-time Radial Basis Function Neural Network (RBF-Net) calibrated for
 * Electronic Music (EDM, House, Techno, DnB, Trance, Synthwave, Trap)
 * mixing role classification. Zero heap allocations, microsecond latency.
 *
 * Input feature vector (12 dims):
 *   [0..7] : 8-band normalized spectral energy (Sub, Bass, LowMid, Mid, UpperMid, Presence, Brilliance, Air)
 *   [8]    : Spectral Centroid (normalized 0..1)
 *   [9]    : Spectral Flatness (0 = tonal/pure, 1 = noisy/bright)
 *   [10]   : Transient / Crest Ratio (0 = sustained pad/sub, 1 = sharp pluck/kick/clap)
 *   [11]   : Stereo Width = 1.0 - max(0, stereoCorrelation)  (0 = mono, 1 = wide unison/stereo)
 */
class InstrumentClassifier
{
public:
    static constexpr int kInputDim = 12;
    static constexpr int kNumClasses = 13; // 13 instrument roles (MasterBus is user-selected)

    ClassificationResult classify(const AudioFeatures& f, std::string_view trackName = {}) const noexcept
    {
        ClassificationResult result;
        if (!f.isActive)
        {
            result.role = InstrumentRole::PluckArp;
            result.confidence = 0.0f;
            return result;
        }

        const std::array<float, kInputDim> x = extractFeatureVector(f);
        const float stereoWidth = x[11];

        std::array<float, kNumClasses> logits {};
        float maxLogit = -1e9f;

        for (int c = 0; c < kNumClasses; ++c)
        {
            float distSq = 0.0f;
            for (int i = 0; i < kInputDim; ++i)
            {
                const float d = x[static_cast<size_t>(i)] - prototypes[static_cast<size_t>(c)][static_cast<size_t>(i)];
                distSq += featureWeights[static_cast<size_t>(i)] * d * d;
            }
            float logit = -distSq / (2.0f * kSigmaSq);
            const auto roleC = static_cast<InstrumentRole>(c);
            // v32.1: Soft fundamental, transient & stereo-width priors
            if (f.fundamentalHz > 140.0f && (roleC == InstrumentRole::Sub808 || roleC == InstrumentRole::Kick))
                logit -= 1.25f;
            if (f.bandEnergies[0] > 0.25f && f.transientRatio > 0.62f && roleC == InstrumentRole::Kick)
                logit += 0.45f;
            if (f.bandEnergies[0] > 0.35f && f.transientRatio < 0.32f && roleC == InstrumentRole::Sub808)
                logit += 0.45f;
            if (stereoWidth < 0.25f && roleC == InstrumentRole::VocalLead)
                logit += 0.35f;
            if (stereoWidth > 0.35f && (roleC == InstrumentRole::SupersawChords || roleC == InstrumentRole::PadFXRiser))
                logit += 0.30f;

            logits[static_cast<size_t>(c)] = logit;
        }

        // The user's own past corrections pull similar-sounding material toward the corrected role.
        if (learned != nullptr && !learned->empty())
        {
            std::array<float, kNumClasses> bonus {};
            learned->accumulateLogitBonus(x, featureWeights, bonus);
            for (int c = 0; c < kNumClasses; ++c)
                logits[static_cast<size_t>(c)] += bonus[static_cast<size_t>(c)];
        }
        for (const float logit : logits)
            maxLogit = std::max(maxLogit, logit);

        const int nameHint = roleHintFromTrackName(trackName);
        if (nameHint >= 0)
        {
            const size_t hintIndex = static_cast<size_t>(nameHint);
            const float audioGap = maxLogit - logits[hintIndex];
            if (audioGap < 0.9f)
                logits[hintIndex] += 0.45f * (1.0f - audioGap / 0.9f);
        }

        float expSum = 0.0f;
        for (int c = 0; c < kNumClasses; ++c)
        {
            const float e = std::exp(logits[static_cast<size_t>(c)] - maxLogit);
            result.probabilities[static_cast<size_t>(c)] = e;
            expSum += e;
        }

        int bestIdx = 0;
        float bestProb = -1.0f;
        float secondProb = 0.0f;
        for (int c = 0; c < kNumClasses; ++c)
        {
            result.probabilities[static_cast<size_t>(c)] /= (expSum + 1e-12f);
            const float probability = result.probabilities[static_cast<size_t>(c)];
            if (probability > bestProb)
            {
                secondProb = std::max(bestProb, 0.0f);
                bestProb = probability;
                bestIdx = c;
            }
            else if (probability > secondProb)
                secondProb = probability;
        }

        // v32.1: Damp confidence during low-level decay tails so roles don't flip on reverb tails
        if (f.rmsDb < -48.0f)
        {
            const float tailScale = std::clamp((f.rmsDb + 60.0f) / 12.0f, 0.15f, 1.0f);
            bestProb *= tailScale;
            secondProb *= tailScale;
        }

        result.role = static_cast<InstrumentRole>(bestIdx);
        result.confidence = bestProb;
        result.margin = std::max(0.0f, bestProb - secondProb);
        return result;
    }

    // Classifier inputs; also the key under which user role corrections are remembered.
    static std::array<float, kInputDim> extractFeatureVector(const AudioFeatures& f) noexcept
    {
        const float stereoWidth = std::clamp(1.0f - std::max(0.0f, f.stereoCorrelation), 0.0f, 1.0f);
        return {
            f.bandEnergies[0], f.bandEnergies[1], f.bandEnergies[2], f.bandEnergies[3],
            f.bandEnergies[4], f.bandEnergies[5], f.bandEnergies[6], f.bandEnergies[7],
            f.centroidNorm, f.flatness, f.transientRatio, stereoWidth
        };
    }

    // The learned centre of each output class; exposed so tests can check separability.
    static const std::array<float, kInputDim>& prototypeFor(int classIndex) noexcept
    {
        return prototypes[static_cast<size_t>(std::clamp(classIndex, 0, kNumClasses - 1))];
    }

    // The store must outlive the classifier and only change while classification is not running.
    void setLearnedCorrections(const RoleCorrectionStore* store) noexcept { learned = store; }

    static int roleHintFromTrackName(std::string_view trackName) noexcept
    {
        const auto has = [trackName](std::initializer_list<std::string_view> tokens) {
            for (const auto token : tokens)
            {
                size_t pos = 0;
                while (pos < trackName.size())
                {
                    while (pos < trackName.size()
                           && !std::isalnum(static_cast<unsigned char>(trackName[pos])))
                        ++pos;
                    const size_t start = pos;
                    while (pos < trackName.size()
                           && std::isalnum(static_cast<unsigned char>(trackName[pos])))
                        ++pos;
                    if (pos - start != token.size())
                        continue;
                    bool equal = true;
                    for (size_t i = 0; i < token.size(); ++i)
                    {
                        const auto ch = static_cast<unsigned char>(trackName[start + i]);
                        if (std::tolower(ch) != token[i])
                        {
                            equal = false;
                            break;
                        }
                    }
                    if (equal)
                        return true;
                }
            }
            return false;
        };

        int candidate = -1;
        const auto consider = [&candidate](bool matched, InstrumentRole role) {
            if (!matched)
                return true;
            const int roleIndex = static_cast<int>(role);
            if (candidate >= 0 && candidate != roleIndex)
                return false;
            candidate = roleIndex;
            return true;
        };

        if (!consider(has({ "kick" }), InstrumentRole::Kick)
            || !consider(has({ "sub", "808" }), InstrumentRole::Sub808)
            || !consider(has({ "bass", "reese" }), InstrumentRole::BassReese)
            || !consider(has({ "vocal", "vox", "voice", "singer", "choir" }), InstrumentRole::VocalLead)
            || !consider(has({ "snare", "clap" }), InstrumentRole::SnareClap)
            || !consider(has({ "pluck", "arp", "arpeggio" }), InstrumentRole::PluckArp)
            || !consider(has({ "supersaw", "synth" }), InstrumentRole::SupersawChords)
            || !consider(has({ "hat", "hihat", "cymbal" }), InstrumentRole::HiHatPerc)
            || !consider(has({ "pad", "riser", "ambience", "fx" }), InstrumentRole::PadFXRiser)
            || !consider(has({ "piano", "keys" }), InstrumentRole::PianoKeys)
            || !consider(has({ "guitar", "gtr" }), InstrumentRole::Guitar)
            || !consider(has({ "strings", "brass", "horns" }), InstrumentRole::StringsBrass)
            || !consider(has({ "drum", "drums", "percussion", "perc" }), InstrumentRole::DrumLoop))
            return -1;

        return candidate;
    }

private:
    const RoleCorrectionStore* learned = nullptr;

    static constexpr float kSigmaSq = 0.13f;

    static constexpr std::array<float, kInputDim> featureWeights = {
        2.4f, 2.0f, 1.4f, 1.5f, 1.5f, 1.4f, 1.8f, 1.8f, // 8 spectral bands
        1.7f,                                            // Centroid
        1.5f,                                            // Flatness
        2.1f,                                            // Transient ratio
        1.8f                                             // Stereo width (critical for EDM unison/pads/reese)
    };

    // Learned 12-D electronic music acoustic prototypes
    static constexpr std::array<std::array<float, kInputDim>, kNumClasses> prototypes = {{
        // Sub   Bass  LMid  Mid   UMid  Pres  Bril  Air   Cent  Flat  Tran  Width
        { 0.58f, 0.30f, 0.07f, 0.03f, 0.01f, 0.01f, 0.00f, 0.00f, 0.10f, 0.08f, 0.14f, 0.04f }, // Sub808
        { 0.44f, 0.34f, 0.10f, 0.04f, 0.03f, 0.03f, 0.01f, 0.01f, 0.16f, 0.25f, 0.88f, 0.04f }, // Kick
        { 0.26f, 0.34f, 0.20f, 0.10f, 0.06f, 0.03f, 0.01f, 0.00f, 0.26f, 0.22f, 0.28f, 0.48f }, // BassReese
        { 0.01f, 0.04f, 0.16f, 0.30f, 0.28f, 0.15f, 0.05f, 0.01f, 0.50f, 0.14f, 0.24f, 0.12f }, // VocalLead
        { 0.02f, 0.10f, 0.18f, 0.14f, 0.16f, 0.20f, 0.14f, 0.06f, 0.54f, 0.68f, 0.90f, 0.22f }, // SnareClap
        { 0.01f, 0.06f, 0.18f, 0.26f, 0.24f, 0.15f, 0.07f, 0.03f, 0.52f, 0.24f, 0.72f, 0.36f }, // PluckArp
        { 0.02f, 0.08f, 0.18f, 0.22f, 0.20f, 0.15f, 0.10f, 0.05f, 0.56f, 0.34f, 0.26f, 0.72f }, // SupersawChords
        { 0.00f, 0.00f, 0.02f, 0.04f, 0.08f, 0.22f, 0.36f, 0.28f, 0.85f, 0.80f, 0.78f, 0.24f }, // HiHatPerc
        { 0.03f, 0.10f, 0.18f, 0.20f, 0.18f, 0.14f, 0.10f, 0.07f, 0.52f, 0.38f, 0.08f, 0.90f }, // PadFXRiser
        { 0.03f, 0.14f, 0.26f, 0.26f, 0.16f, 0.09f, 0.04f, 0.02f, 0.38f, 0.10f, 0.52f, 0.34f }, // PianoKeys
        { 0.01f, 0.08f, 0.22f, 0.24f, 0.22f, 0.14f, 0.06f, 0.03f, 0.48f, 0.30f, 0.58f, 0.26f }, // Guitar
        { 0.02f, 0.10f, 0.20f, 0.26f, 0.20f, 0.12f, 0.07f, 0.03f, 0.44f, 0.14f, 0.12f, 0.62f }, // StringsBrass
        { 0.18f, 0.18f, 0.14f, 0.10f, 0.10f, 0.12f, 0.11f, 0.07f, 0.48f, 0.55f, 0.76f, 0.22f }  // DrumLoop
    }};
};

} // namespace aiautopan
