#pragma once

#include "AudioFeatures.h"
#include <algorithm>
#include <array>
#include <cmath>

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

    ClassificationResult classify(const AudioFeatures& f) const noexcept
    {
        ClassificationResult result;
        if (!f.isActive)
        {
            result.role = InstrumentRole::PluckArp;
            result.confidence = 0.0f;
            return result;
        }

        const float stereoWidth = std::clamp(1.0f - std::max(0.0f, f.stereoCorrelation), 0.0f, 1.0f);

        const std::array<float, kInputDim> x = {
            f.bandEnergies[0],
            f.bandEnergies[1],
            f.bandEnergies[2],
            f.bandEnergies[3],
            f.bandEnergies[4],
            f.bandEnergies[5],
            f.bandEnergies[6],
            f.bandEnergies[7],
            f.centroidNorm,
            f.flatness,
            f.transientRatio,
            stereoWidth
        };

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
            maxLogit = std::max(maxLogit, logit);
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
        for (int c = 0; c < kNumClasses; ++c)
        {
            result.probabilities[static_cast<size_t>(c)] /= (expSum + 1e-12f);
            if (result.probabilities[static_cast<size_t>(c)] > bestProb)
            {
                bestProb = result.probabilities[static_cast<size_t>(c)];
                bestIdx = c;
            }
        }

        // v32.1: Damp confidence during low-level decay tails so roles don't flip on reverb tails
        if (f.rmsDb < -48.0f)
        {
            const float tailScale = std::clamp((f.rmsDb + 60.0f) / 12.0f, 0.15f, 1.0f);
            bestProb *= tailScale;
        }

        result.role = static_cast<InstrumentRole>(bestIdx);
        result.confidence = bestProb;
        return result;
    }

private:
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
