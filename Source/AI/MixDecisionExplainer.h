#pragma once

#include "InstrumentClassifier.h"
#include "MixBusIPC.h"
#include "ReferenceAnalyzer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace aiautopan
{

struct TrackDecisionExplanation
{
    uint64_t instanceId = 0;
    std::string trackName;
    std::vector<std::string> reasons;
};

namespace decision_explainer
{

inline std::string number(float value, const char* format)
{
    char buffer[48];
    std::snprintf(buffer, sizeof(buffer), format, static_cast<double>(value));
    return buffer;
}

inline std::string hertz(float hz)
{
    return hz >= 1000.0f ? number(hz / 1000.0f, "%.1f kHz") : number(hz, "%.0f Hz");
}

// Histogram intersection of two normalised 24-band profiles: 0 = disjoint, 1 = identical.
inline float spectralOverlap(const MixTrackSnapshot& a, const MixTrackSnapshot& b) noexcept
{
    float sumA = 0.0f, sumB = 0.0f;
    for (size_t i = 0; i < a.bands24.size(); ++i)
    {
        sumA += std::max(0.0f, a.bands24[i]);
        sumB += std::max(0.0f, b.bands24[i]);
    }
    if (!(sumA > 1.0e-6f) || !(sumB > 1.0e-6f))
        return 0.0f;
    float overlap = 0.0f;
    for (size_t i = 0; i < a.bands24.size(); ++i)
        overlap += std::min(std::max(0.0f, a.bands24[i]) / sumA, std::max(0.0f, b.bands24[i]) / sumB);
    return std::clamp(overlap, 0.0f, 1.0f);
}

inline const MixTrackSnapshot* findTrack(const std::vector<MixTrackSnapshot>& tracks, uint64_t id) noexcept
{
    for (const auto& track : tracks)
        if (track.instanceId == id)
            return &track;
    return nullptr;
}

inline std::string trackLabel(const MixTrackSnapshot& track)
{
    return track.trackName.empty() ? "Track #" + std::to_string(track.instanceId) : track.trackName;
}

} // namespace decision_explainer

/**
 * Turns the solver's numeric directives into plain-English reasons, using only facts that are
 * measurable from the analysed stems (spectral overlap, level against the mix, role).
 */
inline std::vector<TrackDecisionExplanation> explainMixDecisions(
    const std::vector<MixTrackSnapshot>& tracks,
    const std::vector<SharedTrackDirective>& directives)
{
    using namespace decision_explainer;

    static constexpr std::array<float, 6> kEqCentersHz = { 65.0f, 160.0f, 400.0f, 1200.0f, 3500.0f, 9500.0f };

    float levelSum = 0.0f;
    int levelCount = 0;
    for (const auto& track : tracks)
    {
        if (track.isActive && std::isfinite(track.rmsDb) && track.rmsDb > -80.0f)
        {
            levelSum += track.rmsDb;
            ++levelCount;
        }
    }
    const float meanLevelDb = levelCount > 0 ? levelSum / static_cast<float>(levelCount) : -90.0f;

    std::vector<TrackDecisionExplanation> explanations;
    explanations.reserve(directives.size());

    for (const auto& d : directives)
    {
        if (d.valid == 0 || d.eqOnly != 0 || d.gainOnly != 0)
            continue;
        const auto* self = findTrack(tracks, d.targetInstanceId);
        if (self == nullptr)
            continue;

        TrackDecisionExplanation out;
        out.instanceId = d.targetInstanceId;
        out.trackName = trackLabel(*self);

        const auto role = static_cast<InstrumentRole>(d.assignedRole);
        const auto& profile = getRoleProfile(role);

        std::string roleReason = std::string("Role: ") + profile.name + " ("
                               + number(std::clamp(self->roleConfidence, 0.0f, 1.0f) * 100.0f, "%.0f") + "% confidence";
        if (InstrumentClassifier::roleHintFromTrackName(self->trackName) == d.assignedRole)
            roleReason += "; the track name agrees";
        roleReason += ")";
        out.reasons.push_back(std::move(roleReason));

        // Find the track whose spectrum collides most with this one.
        const MixTrackSnapshot* rival = nullptr;
        float rivalOverlap = 0.0f;
        for (const auto& other : tracks)
        {
            if (other.instanceId == self->instanceId || !other.isActive)
                continue;
            const float overlap = spectralOverlap(*self, other);
            if (overlap > rivalOverlap)
            {
                rivalOverlap = overlap;
                rival = &other;
            }
        }

        const int panPercent = static_cast<int>(std::lround(std::abs(d.assignedPan) * 100.0f));
        if (panPercent < 4)
        {
            if (isBassFamilyRole(role) || isLeadFocusRole(role))
                out.reasons.push_back("Pan: centred because bass and lead material must stay solid on every speaker");
            else if (rival == nullptr || rivalOverlap < 0.45f)
                out.reasons.push_back("Pan: centred; no other track shares its frequency range closely"
                                      + (rival != nullptr ? " (closest overlap " + number(rivalOverlap, "%.2f") + ")" : std::string()));
            else
                out.reasons.push_back("Pan: left centred to anchor the mix even though it overlaps " + trackLabel(*rival)
                                      + " (" + number(rivalOverlap, "%.2f") + ")");
        }
        else
        {
            std::string pan = "Pan: " + std::to_string(panPercent) + (d.assignedPan < 0.0f ? "% left" : "% right");
            if (rival != nullptr && rivalOverlap >= 0.45f)
                pan += " to separate it from " + trackLabel(*rival) + " (spectral overlap " + number(rivalOverlap, "%.2f") + ")";
            else
                pan += " to widen the stage; its role favours off-centre placement";
            out.reasons.push_back(std::move(pan));
        }

        if (std::abs(d.assignedGainDb) >= 0.3f)
        {
            std::string gain = "Gain: " + number(d.assignedGainDb, "%+.1f") + " dB";
            if (levelCount > 1 && std::isfinite(self->rmsDb) && self->rmsDb > -80.0f)
            {
                const float delta = self->rmsDb - meanLevelDb;
                gain += d.assignedGainDb < 0.0f
                    ? " to rebalance a track measured " + number(delta, "%+.1f") + " dB against the mix average"
                    : " to lift a track measured " + number(delta, "%+.1f") + " dB against the mix average";
            }
            out.reasons.push_back(std::move(gain));
        }

        // The two deepest surgical cuts, each attributed to the track that owns that band.
        std::array<int, 2> cutBands = { -1, -1 };
        for (int band = 0; band < kNumBands24; ++band)
        {
            const float cut = d.assignedUnmask24Db[band];
            if (!(cut < -0.6f))
                continue;
            if (cutBands[0] < 0 || cut < d.assignedUnmask24Db[cutBands[0]])
            {
                cutBands[1] = cutBands[0];
                cutBands[0] = band;
            }
            else if (cutBands[1] < 0 || cut < d.assignedUnmask24Db[cutBands[1]])
                cutBands[1] = band;
        }
        for (const int band : cutBands)
        {
            if (band < 0)
                continue;
            const MixTrackSnapshot* owner = nullptr;
            float ownerShare = 0.03f;
            for (const auto& other : tracks)
            {
                if (other.instanceId == self->instanceId || !other.isActive)
                    continue;
                float sum = 0.0f;
                for (const float value : other.bands24)
                    sum += std::max(0.0f, value);
                if (!(sum > 1.0e-6f))
                    continue;
                const float share = std::max(0.0f, other.bands24[static_cast<size_t>(band)]) / sum;
                if (share > ownerShare)
                {
                    ownerShare = share;
                    owner = &other;
                }
            }
            std::string cut = "Cut: " + number(d.assignedUnmask24Db[band], "%.1f") + " dB near "
                            + hertz(kBand24CenterHz[static_cast<size_t>(band)]);
            cut += owner != nullptr ? " to leave room for " + trackLabel(*owner) : " to reduce buildup";
            out.reasons.push_back(std::move(cut));
        }

        size_t strongestEq = 0;
        for (size_t i = 1; i < kEqCentersHz.size(); ++i)
            if (std::abs(d.assignedEq6Db[i]) > std::abs(d.assignedEq6Db[strongestEq]))
                strongestEq = i;
        if (std::abs(d.assignedEq6Db[strongestEq]) >= 1.0f)
            out.reasons.push_back("Tone: " + number(d.assignedEq6Db[strongestEq], "%+.1f") + " dB around "
                                  + hertz(kEqCentersHz[strongestEq]) + " to fit the " + profile.name + " role");

        if (d.assignedHpfHz > 15.0f)
            out.reasons.push_back("High-pass: " + hertz(d.assignedHpfHz) + " removes low-end this role does not use");

        if (isBassFamilyRole(role) && d.bassMonoFreq > 20.0f)
            out.reasons.push_back("Low end: mono below " + hertz(d.bassMonoFreq) + " for mono-compatible bass");

        if (d.assignedCompMix > 0.2f && d.assignedCompRatio > 1.2f)
            out.reasons.push_back("Compression: " + number(d.assignedCompRatio, "%.1f") + ":1 above "
                                  + number(d.assignedCompThreshDb, "%.0f") + " dB to control dynamics");

        explanations.push_back(std::move(out));
    }
    return explanations;
}

// Compares current mix telemetry against a ReferenceProfile and emits a plain-English Mix Recipe Diff.
inline std::vector<std::string> buildReferenceMixRecipeDiff(const ReferenceProfile& ref,
                                                            float currentVocalVsInstrDb,
                                                            float currentBassVsDrumsDb,
                                                            float currentMidWidth,
                                                            float currentPlr,
                                                            float currentReverbDecayMs)
{
    using namespace decision_explainer;
    std::vector<std::string> recipe;
    if (!ref.valid)
        return recipe;

    if (ref.hasStemBalance)
    {
        const float vDiff = ref.refVocalVsInstrDb - currentVocalVsInstrDb;
        if (std::abs(vDiff) >= 0.6f)
            recipe.push_back("Vocal vs. Music: " + number(vDiff, "%+.1f") + " dB to match reference vocal presence");
        const float bDiff = ref.refBassVsDrumsDb - currentBassVsDrumsDb;
        if (std::abs(bDiff) >= 0.6f)
            recipe.push_back("Bass vs. Drums: " + number(bDiff, "%+.1f") + " dB to match reference low-end weight");
    }

    const float wDiffPct = (ref.band3Width[1] - currentMidWidth) * 100.0f;
    if (std::abs(wDiffPct) >= 6.0f)
        recipe.push_back("Mid Width: " + number(wDiffPct, "%+.0f") + "% to match reference stereo spread");

    const float plrDiff = ref.estimatedPlr - currentPlr;
    if (std::abs(plrDiff) >= 1.0f)
        recipe.push_back(plrDiff > 0.0f
            ? ("Dynamic Punch: ease bus compression (" + number(plrDiff, "+%.1f") + " dB crest)")
            : ("Dynamic Density: tighten bus compression (" + number(plrDiff, "%.1f") + " dB crest)"));

    if (ref.hasRoomProfile)
    {
        const float rDiffMs = ref.refReverbDecayMs - currentReverbDecayMs;
        if (std::abs(rDiffMs) >= 120.0f)
            recipe.push_back("Reverb Space: " + number(rDiffMs, "%+.0f") + " ms decay to match reference room");
    }
    return recipe;
}

struct BottleneckSummary
{
    std::string topBottleneck;
    int projectedHealthGainPts = 0;
    std::vector<std::string> actions;
};

// Ranks mix issues into a single prioritized root-cause bottleneck diagnosis.
template <typename SolverOut>
inline BottleneckSummary analyzeMixBottleneck(const SolverOut& sol)
{
    BottleneckSummary sum;
    if (!sol.duplicateStems.empty())
    {
        sum.topBottleneck = "Duplicate stem conflict: " + sol.duplicateStems[0].trackA + " & " + sol.duplicateStems[0].trackB;
        sum.projectedHealthGainPts = 18;
        sum.actions.push_back("Mute or stereo-spread the duplicate layer.");
    }
    else if (sol.kick808CollisionHz > 0.0f)
    {
        sum.topBottleneck = "Kick/808 sub collision at " + decision_explainer::hertz(sol.kick808CollisionHz);
        sum.projectedHealthGainPts = 16;
        sum.actions.push_back("Apply Kick/808 detangler notch and upward punch shift.");
    }
    else if (!sol.mixDoctorFixes.empty())
    {
        sum.topBottleneck = sol.mixDoctorFixes[0].issueLabel + " on " + sol.mixDoctorFixes[0].targetTrackName;
        sum.projectedHealthGainPts = std::min(30, static_cast<int>(sol.mixDoctorFixes.size()) * 12);
        sum.actions.push_back("Click Fix My Mix to apply " + std::to_string(sol.mixDoctorFixes.size()) + " queued fix(es).");
    }
    else if (!sol.pairwiseClashes.empty())
    {
        sum.topBottleneck = "Spectral clash: " + sol.pairwiseClashes[0].trackA + " vs " + sol.pairwiseClashes[0].trackB
                          + " at " + decision_explainer::hertz(sol.pairwiseClashes[0].peakFreqHz);
        sum.projectedHealthGainPts = 12;
        sum.actions.push_back("Increase 24-band unmasking or pan separation.");
    }
    else
    {
        sum.topBottleneck = "No major bottlenecks detected";
        sum.projectedHealthGainPts = 0;
        sum.actions.push_back("Mix health is already optimal.");
    }
    return sum;
}

struct MixSessionSnapshot
{
    int healthScore = 70;
    float maskingScore = 0.35f;
    float stereoCorrelation = 0.85f;
};

// Summarizes measurable Before -> After session improvements achieved by the AI mix.
inline std::vector<std::string> buildSessionProgressReport(const MixSessionSnapshot& before,
                                                         const MixSessionSnapshot& after)
{
    using namespace decision_explainer;
    std::vector<std::string> lines;
    const int healthDelta = after.healthScore - before.healthScore;
    lines.push_back("Mix Health: " + std::to_string(before.healthScore) + "% -> "
                    + std::to_string(after.healthScore) + "% ("
                    + (healthDelta >= 0 ? "+" : "") + std::to_string(healthDelta) + " pts)");
    const float maskDeltaPct = (before.maskingScore - after.maskingScore) * 100.0f;
    if (std::abs(maskDeltaPct) >= 1.0f)
        lines.push_back("Masking Reduction: " + number(maskDeltaPct, "%+.0f") + "%");
    const float corrDelta = after.stereoCorrelation - before.stereoCorrelation;
    if (std::abs(corrDelta) >= 0.02f)
        lines.push_back("Stereo Correlation: " + number(before.stereoCorrelation, "%.2f")
                        + " -> " + number(after.stereoCorrelation, "%.2f"));
    return lines;
}

} // namespace aiautopan
