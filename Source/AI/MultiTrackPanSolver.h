#pragma once

#include "ArrangementDensitySolver.h"
#include "AudioFeatures.h"
#include "DrumTransientGuard.h"
#include "DynamicMasking.h"
#include "GrooveTimingSolver.h"
#include "MixBusIPC.h"
#include "MusicalKeyConsensus.h"
#include "OnnxMixRegressor.h"
#include "PsychoacousticMasking.h"
#include "SectionAutomation.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace aiautopan
{

inline MixTrackSnapshot makeWholeSongAccumulatorSnapshot()
{
    MixTrackSnapshot result;
    result.centroidNorm = 0.0f;
    result.flatness = 0.0f;
    result.transientRatio = 0.0f;
    result.stereoCorrelation = 0.0f;
    result.band3Corr.fill(0.0f);
    result.shortTermLufs = 0.0f;
    result.dynamicRangePlr = 0.0f;
    return result;
}

inline void refreshWholeSongPriorities(std::vector<MixTrackSnapshot>& summaries,
                                       const std::vector<MixTrackSnapshot>& liveTracks)
{
    for (auto& summary : summaries)
    {
        const auto live = std::find_if(liveTracks.begin(), liveTracks.end(),
            [&summary](const MixTrackSnapshot& track) {
                return track.instanceId == summary.instanceId;
            });
        if (live != liveTracks.end())
            summary.userPriority = live->userPriority;
    }
}

inline float getWholeSongRoleConfidence(double winningRoleConfidenceSum, int activeFrames) noexcept
{
    if (activeFrames <= 0 || !std::isfinite(winningRoleConfidenceSum))
        return 0.0f;
    return static_cast<float>(std::clamp(winningRoleConfidenceSum / activeFrames, 0.0, 1.0));
}

inline float getProposalFeedbackScale(uint64_t accepted,
                                      uint64_t rejected,
                                      uint64_t completedReviews,
                                      uint64_t minimumDecisions = 8,
                                      uint32_t contextMask = 0xFFFFFFFFu,
                                      uint64_t minimumContexts = 1) noexcept
{
    const double decisions = static_cast<double>(accepted) + static_cast<double>(rejected);
    uint64_t observedContexts = 0;
    for (uint32_t mask = contextMask; mask != 0; mask &= (mask - 1))
        ++observedContexts;
    if (completedReviews < 3 || decisions < static_cast<double>(minimumDecisions)
        || observedContexts < minimumContexts)
        return 1.0f;

    const double smoothedAcceptance = (static_cast<double>(accepted) + 2.0) / (decisions + 4.0);
    return static_cast<float>(std::clamp(1.0 + 0.2 * (smoothedAcceptance - 0.5), 0.90, 1.10));
}

inline float getAutoMixPreferenceScale(uint64_t preferredPost, uint64_t preferredPre) noexcept
{
    const double ratings = static_cast<double>(preferredPost) + static_cast<double>(preferredPre);
    if (ratings < 3.0)
        return 1.0f;

    const double smoothedPostPreference = (static_cast<double>(preferredPost) + 1.0) / (ratings + 2.0);
    return static_cast<float>(std::clamp(1.0 + 0.1 * (smoothedPostPreference - 0.5), 0.95, 1.05));
}

enum class ProposalRoleGroup : int
{
    LowEnd = 0,
    Drums,
    Vocals,
    Buses,
    FX,
    Harmonic,
    Count
};

inline ProposalRoleGroup getProposalRoleGroup(InstrumentRole role) noexcept
{
    if (role == InstrumentRole::DrumBus || role == InstrumentRole::BassBus
        || role == InstrumentRole::SynthBus || role == InstrumentRole::VocalBus
        || role == InstrumentRole::FXBus || role == InstrumentRole::MasterBus)
        return ProposalRoleGroup::Buses;
    if (isDrumAnchorRole(role) || role == InstrumentRole::SnareClap
        || role == InstrumentRole::HiHatPerc || role == InstrumentRole::Percussion
        || role == InstrumentRole::Toms808Tom || role == InstrumentRole::CymbalsCrash)
        return ProposalRoleGroup::Drums;
    if (isBassFamilyRole(role) || role == InstrumentRole::ElectricBass)
        return ProposalRoleGroup::LowEnd;
    if (role == InstrumentRole::VocalLead || role == InstrumentRole::BackingVocals
        || role == InstrumentRole::ChoirEnsemble)
        return ProposalRoleGroup::Vocals;
    if (role == InstrumentRole::PadFXRiser || role == InstrumentRole::FoleyAmbience
        || role == InstrumentRole::BackgroundNoise)
        return ProposalRoleGroup::FX;
    return ProposalRoleGroup::Harmonic;
}

enum class ProposalChangeCategory : int
{
    Gain = 0,
    Stereo,
    Tone,
    Dynamics,
    Space,
    Count
};

inline bool isFiniteWithin(float value, float minimum, float maximum) noexcept
{
    return std::isfinite(value) && value >= minimum && value <= maximum;
}

inline bool isSafeAutoMixDirective(const SharedTrackDirective& directive) noexcept
{
    if (!isFiniteWithin(directive.proposalStrengthPct, 0.0f, 100.0f)
        || directive.assignedRole < 0
        || directive.assignedRole >= static_cast<int32_t>(InstrumentRole::Count)
        || directive.assignedPriority < 0 || directive.assignedPriority > 3
        || !isFiniteWithin(directive.assignedPan, -1.0f, 1.0f)
        || !isFiniteWithin(directive.assignedGainDb, -18.0f, 12.0f)
        || !isFiniteWithin(directive.spread, 0.0f, 100.0f)
        || !isFiniteWithin(directive.unmaskAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.sidechainAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.deHarshAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.deEssAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.ottAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.transientAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.saturationAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.subEnhance, 0.0f, 100.0f)
        || !isFiniteWithin(directive.airLift, 0.0f, 100.0f)
        || !isFiniteWithin(directive.depthAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.widthAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.delayAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.reverbAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.tightenAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.mudVacuum, 0.0f, 100.0f)
        || !isFiniteWithin(directive.parallelPunch, 0.0f, 100.0f)
        || !isFiniteWithin(directive.doublerAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.bassMonoFreq, 20.0f, 1000.0f)
        || !isFiniteWithin(directive.aiPolish, 0.0f, 100.0f)
        || !isFiniteWithin(directive.aiEqAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.aiCompAmount, 0.0f, 100.0f)
        || !isFiniteWithin(directive.studioFinish, 0.0f, 100.0f)
        || directive.studioFlavor < 0 || directive.studioFlavor > 4
        || directive.hasSeparatedMasking24 > 1
        || !isFiniteWithin(directive.assignedCompThreshDb, -60.0f, 0.0f)
        || !isFiniteWithin(directive.assignedCompRatio, 1.0f, 20.0f)
        || !isFiniteWithin(directive.assignedCompAttackMs, 0.0f, 500.0f)
        || !isFiniteWithin(directive.assignedCompReleaseMs, 0.0f, 2000.0f)
        || !isFiniteWithin(directive.assignedCompMakeupDb, -24.0f, 24.0f)
        || !isFiniteWithin(directive.assignedCompMix, 0.0f, 1.0f)
        || !isFiniteWithin(directive.assignedHpfHz, 0.0f, 1000.0f)
        || !isFiniteWithin(directive.assignedPhaseDelayMs, -10.0f, 10.0f)
        || !isFiniteWithin(directive.preAbMatchGainDb, -12.0f, 12.0f)
        || !(directive.sectionTransitionMs == -1.0f
             || isFiniteWithin(directive.sectionTransitionMs, 50.0f, 3000.0f))
        || !isFiniteWithin(directive.sidechainReleaseMs, 0.0f, 2000.0f))
        return false;

    for (float db : directive.assignedEq6Db)
        if (!isFiniteWithin(db, -24.0f, 24.0f))
            return false;
    for (float db : directive.assignedUnmask24Db)
        if (!isFiniteWithin(db, -24.0f, 24.0f))
            return false;
    for (float db : directive.assignedMasking24Db)
        if (!isFiniteWithin(db, -24.0f, 0.0f))
            return false;
    for (int section = 0; section < 3; ++section)
    {
        const auto i = static_cast<size_t>(section);
        if (!isFiniteWithin(directive.sectionGainTrimDb[i], -24.0f, 24.0f)
            || !isFiniteWithin(directive.sectionDepthTrim[i], -2.0f, 2.0f)
            || !isFiniteWithin(directive.sectionWidthTrim[i], -2.0f, 2.0f)
            || !isFiniteWithin(directive.sectionCompThreshTrimDb[i], -24.0f, 24.0f)
            || !isFiniteWithin(directive.sectionTailScale[i], 0.0f, 2.0f))
            return false;
        for (int band = 0; band < 6; ++band)
        {
            if (!isFiniteWithin(directive.sectionEq6TrimDb[i][static_cast<size_t>(band)], -24.0f, 24.0f))
                return false;
        }
    }
    return true;
}

inline float autoMixPeakGainLimit(const SharedTrackDirective& directive,
                                  const MixTrackSnapshot& track) noexcept
{
    float eqBoost = 0.0f;
    for (float db : directive.assignedEq6Db)
        eqBoost = std::max(eqBoost, db);
    float unmaskBoost = 0.0f;
    for (size_t band = 0; band < static_cast<size_t>(kNumBands24); ++band)
    {
        const float db = directive.assignedUnmask24Db[band];
        unmaskBoost = std::max(unmaskBoost, db);
        if (directive.hasSeparatedMasking24)
            unmaskBoost = std::max(unmaskBoost,
                                   std::min(1.8f, db - directive.assignedMasking24Db[band]));
    }
    float sectionBoost = 0.0f;
    if (directive.staticMixLock == 0 && directive.hasSectionAutomation != 0)
        for (size_t section = 0; section < 3; ++section)
        {
            float sectionEqBoost = 0.0f;
            for (float db : directive.sectionEq6TrimDb[section])
                sectionEqBoost = std::max(sectionEqBoost, db);
            sectionBoost = std::max(sectionBoost,
                                    directive.sectionGainTrimDb[section] + sectionEqBoost);
        }

    const float makeupBoost = std::max(0.0f, directive.assignedCompMakeupDb);
    return -1.0f - track.maxTruePeakDbTp - eqBoost - unmaskBoost - sectionBoost - makeupBoost;
}

inline void limitAutoMixGainForPeak(SharedTrackDirective& directive,
                                   const MixTrackSnapshot& track) noexcept
{
    if (!std::isfinite(track.maxTruePeakDbTp) || track.maxTruePeakDbTp <= -70.0f)
        return;
    directive.assignedGainDb = std::min(directive.assignedGainDb,
                                        std::max(-10.5f, autoMixPeakGainLimit(directive, track)));
}

inline void applyAutoMixProposalProfile(SharedTrackDirective& directive,
                                       const MixTrackSnapshot& track,
                                       int profile) noexcept
{
    const float scale = profile == 0 ? 0.70f : (profile == 2 ? 1.15f : 1.0f);
    if (scale == 1.0f)
        return;

    directive.assignedGainDb = std::clamp(directive.assignedGainDb * scale, -10.5f, 10.5f);
    directive.assignedPan = std::clamp(track.currentPan
        + (directive.assignedPan - track.currentPan) * scale, -1.0f, 1.0f);
    for (float& db : directive.assignedEq6Db)
        db = std::clamp(db * scale, -9.0f, 9.0f);
    for (float& db : directive.assignedUnmask24Db)
        db = std::clamp(db * scale, -6.0f, 2.0f);
    for (float& db : directive.assignedMasking24Db)
        db = std::clamp(db * scale, -6.0f, 0.0f);
    directive.assignedCompRatio = std::clamp(
        1.0f + (directive.assignedCompRatio - 1.0f) * scale, 1.0f, 10.0f);
    directive.assignedCompMix = std::clamp(directive.assignedCompMix * scale, 0.0f, 1.0f);
    directive.assignedCompMakeupDb = std::clamp(directive.assignedCompMakeupDb * scale, -24.0f, 24.0f);
    directive.aiCompAmount = std::clamp(directive.aiCompAmount * scale, 0.0f, 100.0f);
    directive.saturationAmount = std::clamp(directive.saturationAmount * scale, 0.0f, 100.0f);
    directive.delayAmount = std::clamp(directive.delayAmount * scale, 0.0f, 100.0f);
    directive.reverbAmount = std::clamp(directive.reverbAmount * scale, 0.0f, 100.0f);
    directive.doublerAmount = std::clamp(directive.doublerAmount * scale, 0.0f, 100.0f);
    for (size_t section = 0; section < 3; ++section)
    {
        directive.sectionGainTrimDb[section] *= scale;
        directive.sectionCompThreshTrimDb[section] *= scale;
        for (float& db : directive.sectionEq6TrimDb[section])
            db *= scale;
    }
}

inline bool isSafeAutoMixProposal(const std::vector<SharedTrackDirective>& directives,
                                  const std::vector<MixTrackSnapshot>& tracks) noexcept
{
    if (directives.empty() || tracks.empty() || directives.size() > tracks.size())
        return false;

    for (size_t i = 0; i < directives.size(); ++i)
    {
        const auto& directive = directives[i];
        if (!isSafeAutoMixDirective(directive))
            return false;
        for (size_t previous = 0; previous < i; ++previous)
            if (directives[previous].targetInstanceId == directive.targetInstanceId)
                return false;

        const auto track = std::find_if(tracks.begin(), tracks.end(),
            [&directive](const MixTrackSnapshot& candidate) {
                return candidate.instanceId == directive.targetInstanceId && candidate.isActive;
            });
        if (track == tracks.end()
            || !isFiniteWithin(track->rmsLinear, 0.0f, 16.0f)
            || !isFiniteWithin(track->rmsDb, -200.0f, 48.0f)
            || !isFiniteWithin(track->roleConfidence, 0.0f, 1.0f)
            || !isFiniteWithin(track->centroidNorm, -1.0f, 2.0f)
            || !isFiniteWithin(track->flatness, 0.0f, 2.0f)
            || !isFiniteWithin(track->transientRatio, 0.0f, 10.0f)
            || !isFiniteWithin(track->stereoCorrelation, -1.0f, 1.0f)
            || !isFiniteWithin(track->resonanceFreqHz, 0.0f, 24000.0f)
            || !isFiniteWithin(track->resonanceSeverity, 0.0f, 10.0f)
            || !isFiniteWithin(track->dynamicRangePlr, -10.0f, 100.0f)
            || !isFiniteWithin(track->shortTermLufs, -200.0f, 30.0f)
            || !isFiniteWithin(track->integratedLufs, -200.0f, 30.0f)
            || !isFiniteWithin(track->loudnessRangeLu, 0.0f, 100.0f)
            || !isFiniteWithin(track->spectralTiltDb, -120.0f, 120.0f)
            || !isFiniteWithin(track->fundamentalHz, 0.0f, 24000.0f))
            return false;
        for (float band : track->bandEnergies)
            if (!isFiniteWithin(band, 0.0f, 1.0e6f))
                return false;
        for (float band : track->bands24)
            if (!isFiniteWithin(band, 0.0f, 1.0e6f))
                return false;
    }
    return true;
}

struct SolverSettings
{
    GenreProfile genre = GenreProfile::TechnoHouse;
    float spread = 0.85f;
    float centerAnchor = 0.82f;
    float unmaskAmount = 0.55f;
    float widthAmount = 0.50f;
    float depthAmount = 0.40f;
    float sidechainAmount = 0.40f;
    float autoGainAmount = 0.0f;
    float deHarshAmount = 0.45f;      // AI Resonance Tamer strength [0..1]
    float transientAmount = 0.35f;    // AI Role-Adaptive Transient Shaper [0..1]
    float saturationAmount = 0.25f;   // AI Role-Adaptive Saturation/Exciter [0..1]
    float delayAmount = 0.25f;        // AI Ducking Stereo Delay ear-candy [0..1]
    float tightenAmount = 0.30f;      // AI Surgical Expander / Tail Tightener [0..1]
    float deEssAmount = 0.45f;        // AI Smart De-Esser [0..1]
    float ottAmount = 0.25f;          // AI 3-Band OTT Multiband Dynamics [0..1]
    float reverbAmount = 0.20f;       // AI Ducking Hall Reverb [0..1]
    bool midSideUnmaskEnabled = true; // Carve only Mid channel on wide synths/pads
    bool autoHpfEnabled = true;       // AI Dynamic High-Pass rumble cleaner
    float subEnhanceAmount = 0.35f;   // AI Phase-Locked Sub-Bass Enhancer [0..1]
    float airLiftAmount = 0.35f;      // AI Silky 12kHz Air Lifter [0..1]
    bool vocalRiderEnabled = true;    // AI Vocal/Lead phrase-level rider
    GroovePumpMode groovePumpMode = GroovePumpMode::Off;
    float aiPolishMacro = 0.75f;      // v8.0: Master AI intensity macro [0..1]
    float mudVacuumAmount = 0.45f;    // v8.0: Mix-wide 200-450Hz De-Mud [0..1]
    float parallelPunchAmount = 0.30f;// v8.0: NY Parallel Compression [0..1]
    float doublerAmount = 0.25f;      // v8.0: Mono-safe micro-pitch doubler [0..1]
    bool clipGuardEnabled = true;     // v8.0: Per-channel -0.3 dBFS soft safety
    bool contrastSpaceEnabled = true; // v9.0: Opposite-side pan for wet Delay/Reverb
    bool buildupFilterEnabled = true; // v9.0: Auto rising HPF sweep on Buildups
    bool stemRemixEnabled = false;    // v9.0: Single-track 4-stem De-Mix / Remix mode
    float aiEqAmount = 0.65f;         // v12.0: Intelligent 6-Band Complementary Pocket EQ [0..1]
    float aiCompAmount = 0.55f;       // v12.0: Intelligent Role & Mix-Adaptive Channel Compressor [0..1]
    float studioFinishAmount = 0.70f; // v13.0: Pro Studio Analog Console, Pultec & Air Shaper [0..1]
    StudioConsoleFlavor studioFlavor = StudioConsoleFlavor::AutoAI;
    StudioVibe studioVibe = StudioVibe::BalancedStudio; // v14.0: 1-Click Zero-Jargon Studio Vibe
    int mixIntent = 0; // v24.0: 0=Off 1=More Energy 2=Warmer 3=Cleaner 4=Wider 5=Radio-Ready
    float proposalStrengthScale = 1.0f; // Local, explicit review feedback; bounded to 0.90..1.10 by the processor
    float studioCleanerAmount = 0.35f;// v14.0: AI De-Noise, De-Reverb & 50/60Hz Hum Killer [0..1]
    bool vocalCleanEnabled = true;    // v14.0: AI Vocal De-Plosive & Breath Tamer
    bool inputGuardEnabled = true;    // v14.0: AI Input Sweet-Spot Auto-Trim & De-Clipper
    bool noteClashFixEnabled = true;  // v14.1: AI Automatic Note Clash Fixer (Harmonic Notch + Mono Pitch Snap)
    bool mixHeadroomEnabled = true;   // v14.3: Automatic -6.0 dBFS Mixing Headroom Guard
    bool allowFloatStemHeadroom = false; // Offline 32-bit float batch render headroom for quiet high-crest stems
    bool spotlightRiderEnabled = true;// v15.0: AI Spotlight Fader Rider (Smart Mix Automation)
    bool callResponseEnabled = true;  // v15.0: AI Call-and-Response Stereo Choreography
    float sidechainFrequencyRange = 200.0f; // AI Smart Ducking target frequency [Hz] (Default 200Hz for Kick/Bass conflict)
    float duckStrength = 0.50f;       // AI Smart Ducking depth [0..1] (Standard sidechain depth)
    bool proximityDeBoomEnabled = true;// v15.0: AI Dynamic 100-250Hz Proximity De-Boomer
    bool masterMsEqEnabled = true;    // v16.0: Master Mid/Side Finishing EQ (Mid 250Hz clean + Side 10kHz air)
    bool deadAirMuterEnabled = true;  // v16.0: Smart Dead-Air Track Auto-Muter
    bool vocalAutoStackEnabled = true;// v17.0: AI Multi-Vocal Auto-Stacker (Lead Center vs Backing Wide L/R)
    bool subOnlySidechainEnabled = true;// v17.0: AI Frequency-Selective <140Hz Sub-Only Kick Sidechain
    bool haasPhaseFixEnabled = true;  // v17.0: AI Haas / Comb-Filter L/R Time-Aligner
    bool intimacyCurveEnabled = true; // v17.0: AI Intro / Breakdown Intimacy Curve (-1.5 dB warmer)
    bool lowEndLockEnabled = true;     // v23.0: Kick <-> Sub/Bass Low-End Lock (30-120 Hz balance anchor)
    bool autoEqPlacementEnabled = true;// v25.2: Intelligent stereo/depth-aware Mix Placement Auto-EQ
    bool antiOverlapGainEnabled = true;// v25.3: Automatic anti-overlap gain leveling
    bool autoWidthFitEnabled = true;   // v26.1: Automatically widen or shorten per-track stereo width to fit mix
    bool deepSpectralBalanceEnabled = true; // v27.0: Deep spectral-tilt & role-target EQ + perceptual LUFS gain balance
    bool psychoSpaceEnabled = true;         // v29.0: Psychoacoustic 3D Room Space (ITD + Head-Shadow + Early Reflections)
    bool proCleanMixEnabled = true;         // v29.1: Transparent Clean Mix Mode (24dB HPF + less coloration + True-Peak Limiter)
    bool staticStageLockEnabled = true;// v20.0: Static Studio Stage (Kick/Bass/Lead dead-center, others locked non-clashing L/R!)
    bool naturalUnmaskEnabled = true; // v20.0: Ear-Natural Musical Unmasking (transparent -3.2 dB cap, zero hollow pumping!)
    LoudnessTarget loudnessTarget = LoudnessTarget::ClubPA;
    bool phaseAlignEnabled = true;    // AI Kick & Sub low-end phase alignment
    bool sectionDynamicsEnabled = true;
    bool phaseGuardEnabled = true;
    bool forceReoptimize = false;
    int masterCharacter = 0; // 0=Balanced, 1=Transparent, 2=Punch

    // Optional Reference Track tonal + loudness + punch target ("Clone Reference Track")
    bool hasReferenceTarget = false;
    std::array<float, kNumFreqBands> refBands {};
    std::array<float, kNumBands24> refBands24 {}; // v45.0: 24-band 1/3-oct reference spectral target
    float refMatchAmount = 0.65f;                 // v45.0: [0..1] Continuous Reference Match EQ macro
    float refStereoWidth = 0.5f;
    float refLufs = -9.5f;
    float refPlr = 7.5f;

    // v50.0 / v51.0 Advanced AutoMix & Cross-Track Intelligence
    using SectionSongStats = ::aiautopan::SectionSongStats;
    bool dynamicAutoMixMode = false;       // false = Static Mix Lock (default), true = Dynamic Section/Spotlight AutoMix
    bool stereoTwinPairMirror = true;      // Mirror L/R double-tracked pairs symmetrically in stereo field
    bool busHierarchyAware = true;         // Reduce duplicate child-track crush/sat when feeding an active Group Bus
    bool groupAwareMasking = true;         // Ease masking cuts between layers of the same stem family
    float intraGroupMaskingRelief = 0.25f; // [0..0.5] How much those within-family cuts are reduced
    std::vector<TrackMaskingRule> trackMaskingRules; // Directed, track-specific priorities with a bounded 24-band cut
    std::vector<float> coOccurrenceMatrix; // Optional N*N [0..1] concurrent playback weights (sorted by instanceId)
    std::vector<std::array<float, kNumBands24>> concurrentBandOverlap; // Conditional mean while each pair is active
    std::vector<SectionSongStats> sectionStats; // v51.0: Optional per-track section telemetry from song listening
    float vocalForwardDb = 0.0f;           // v51.0: [-4..+4 dB] Producer Lead/Vocal balance bias
    float lowEndWeightDb = 0.0f;           // v51.0: [-4..+4 dB] Producer Kick/Bass low-end bias
    float sectionLevelStrength = 1.0f;     // [0..1.5] How firmly measured section-level swings are evened out (1 = default)
    float sectionLevelToleranceDb = 0.0f;  // [0..6 dB] Section loudness swings inside this window are left alone
    bool mixAnalogConsoleMode = false;     // v51.0: Unified Mix Style (false = Clean Transparent, true = Analog Console)
    double bpm = 128.0;                    // v56.0: Host BPM for rhythmic compressor release & tail sync
    // Cross-session personal mix taste nudges (bounded +/-1.5 dB / 0.90..1.10x)
    float tasteVocalBalanceDb = 0.0f;
    float tasteBassWeightDb = 0.0f;
    float tasteBrightnessDb = 0.0f;
    float tasteWidthScale = 1.0f;
    std::array<RoleTasteNudge, static_cast<size_t>(InstrumentRole::Count)> tasteRoleNudges {};
    bool hasBreakdownReference = false;
    std::array<float, kNumBands24> refBreakdownBands24 {};
    std::array<float, 3> refBand3Plr { 7.5f, 7.5f, 7.5f };
    bool hasRefStemBalance = false;
    float refVocalVsInstrDb = 0.0f;
    float refBassVsDrumsDb = 0.0f;
    bool hasRefRoomProfile = false;
    float refReverbDecayMs = 950.0f;
    float refReverbWetHint = 0.16f;
    float refSectionLiftDb = 3.0f;
    const OnnxMixRegressor* mixRegressor = nullptr;
};

struct PairwiseClash
{
    std::string trackA;
    std::string trackB;
    uint64_t idA = 0;
    uint64_t idB = 0;
    float peakFreqHz = 1000.0f;
    float severity = 0.0f; // [0..1]
};

struct MixDoctorFixAction
{
    std::string issueLabel;
    std::string targetTrackName;
    uint64_t targetInstanceId = 0;
    int fixKind = 0; // 1=PhaseGuard, 2=DeHarsh, 3=RebalanceLR, 4=NoteClash, 5=MonoBass
    float fixValue = 0.0f;
};

struct SolverOutput
{
    MixSection detectedSection = MixSection::Idle;
    float recommendedPan = 0.0f;
    float recommendedWidth = 1.0f;
    float widthLow = 0.2f;            // 3-Band Imager Low (<200 Hz) width
    float widthMid = 1.0f;            // 3-Band Imager Mid (200-2500 Hz) width
    float widthHigh = 1.2f;           // 3-Band Imager High (>2500 Hz) airy width
    float recommendedHpfHz = 30.0f;   // AI Dynamic High-Pass Filter cutoff (Hz)
    float recommendedSubBoost = 0.0f; // [0..1] AI Sub-Bass octave enhancer
    float recommendedAirLiftDb = 0.0f;// [0..+3.5 dB] AI Silky 12kHz Air Lifter
    float vocalRiderTrimDb = 0.0f;    // [-3.5..+3.5 dB] AI Vocal/Lead phrase rider
    float effectivePumpDepth = 0.0f;  // [0..1] BPM Groove Pump depth (auto-off in Breakdown!)
    float mudVacuumDipDb = 0.0f;      // [-4.5..0 dB] v8.0 mix-wide 310Hz mud scoop
    float parallelCrushMix = 0.0f;    // [0..0.45] v8.0 NY parallel punch compression
    float doublerMix = 0.0f;          // [0..0.38] v8.0 mono-safe stereo doubler
    float buildupHpfTargetHz = 0.0f;  // [0..240 Hz] v9.0 Buildup Tension Filter target
    float contrastSpacePan = 0.0f;    // [-1..+1] v9.0 Opposite-side wet space pan
    std::array<float, 4> stemRemixGainsDb {}; // v9.0: Bass, Drums, Vocals, Synths auto-balance
    // v12.0: Intelligent 6-Band Complementary Pocket EQ (65Hz, 160Hz, 400Hz, 1.2kHz, 3.5kHz, 9.5kHz)
    std::array<float, 6> aiEq6Db {};
    // v12.0: Intelligent Role & Mix-Adaptive Channel Compressor
    float aiCompThresholdDb = -16.0f;
    float aiCompRatio = 2.5f;
    float aiCompAttackMs = 12.0f;
    float aiCompReleaseMs = 80.0f;
    float aiCompMakeupDb = 0.0f;
    float aiCompMix = 0.0f;           // [0..1]
    // v13.0: AI Pro Studio Shaper (Console Transformer + Pultec Low-End Trick + Maag 16kHz Air + Tape Glue)
    StudioConsoleFlavor resolvedStudioFlavor = StudioConsoleFlavor::CleanModern;
    float studioPultecBoostDb = 0.0f; // [0..+3.2 dB] @ 60 Hz
    float studioPultecDipDb = 0.0f;   // [-2.6..0 dB] @ 135 Hz (tightens boominess!)
    float studioMaagAirDb = 0.0f;     // [0..+3.0 dB] @ 16 kHz silky air
    float studioConsoleDrive = 0.0f;  // [0..1] analog transformer harmonic warmth
    float studioTapeGlue = 0.0f;      // [0..1] Studer tape high-transient smoothing & glue
    // v14.0: Zero-Knowledge Studio Suite outputs
    float effectiveCleanerAmount = 0.0f; // [0..1] Role-safe De-Noise + De-Reverb + Hum Killer
    bool vocalDePlosiveActive = false;// Active on VocalLead when vocalCleanEnabled
    float inputAutoTrimDb = 0.0f;     // [-9..+9 dB] Pre-DSP analog sweet-spot auto-trim
    // v14.1: AI Automatic Note Clash Fixer
    bool noteClashFixActive = false;
    float noteClashNotchHz = 0.0f;    // Fundamental Hz of clashing note (notched at f0, 2*f0, 3*f0)
    float noteClashNotchDb = 0.0f;    // [-9..0 dB] Surgical harmonic notch depth
    int noteClashPitchSemitones = 0;  // -1, 0, or +1 semitone smooth snap for monophonic clashers
    // v15.0: Complete Studio AI Release Suite outputs
    float spotlightTrimDb = 0.0f;     // [-2.5..+1.5 dB] AI Spotlight Fader Rider
    float proximityDeBoomAmount = 0.0f;// [0..1] Dynamic 100-250Hz proximity swell clamper
    // v16.0: Master M/S Finishing EQ
    float masterMidMudCutDb = 0.0f;      // [-2.2..0 dB] Master Mid-only 250 Hz clarity carve
    float masterSideAirBoostDb = 0.0f;   // [0..+2.4 dB] Master Side-only 10 kHz 3D shimmer
    // v17.0: Pro Secret-Weapon Suite outputs
    bool isBackingVocalAutoStacked = false;
    bool subOnlySidechainActive = false;
    float haasAlignRightMs = 0.0f;       // [0..2.2 ms] L/R micro-alignment for Haas-hollow synths
    // v18.0: Phone Bass Translator + Plain-English Live AI Activity Line
    float phoneBassHarmonicAmount = 0.0f;// [0..0.45] Missing-fundamental 2nd/3rd harmonics for phone speakers
    float psychoSpaceAmount = 0.0f;      // v29.0: [0..1] Psychoacoustic 3D Room Space (ITD + Head-Shadow + ER)
    std::string liveActivityLine;        // Plain-English live summary of what Smartass AI is doing right now
    // v22.0: Master Bus Pre-Fader Clip Watchdog
    std::string clippingTrackName;       // Empty when all linked tracks are clean!
    // v23.0: Low-End Lock status ("KICK BURIED" / "CLUB-LOCKED LOW END" / "SUB TOO THIN") + per-track balance trim
    std::string lowEndStatus;
    float lowEndLockTrimDb = 0.0f;
    struct StudioScorecard
    {
        bool headroomSafe = true;
        bool vocalClarity = true;
        bool monoSafe = true;
        bool bassTight = true;
        bool stereoBalanced = true;
        bool dynamicPunch = true;
        int passedCount = 6;
        std::string grade = "A+";
    } scorecard;
    float recommendedDepth = 0.0f;
    float recommendedGainDb = 0.0f;
    float kickDuckStrength = 0.0f;
    float leadDuckStrength = 0.0f;
    float transientDrive = 0.0f;      // [-1..+1] punch (+) vs smooth (-)
    float saturationDrive = 0.0f;     // [0..1]
    int saturationStyle = 1;          // 0 = sub/tube, 1 = tape, 2 = air sheen
    float resonanceFreqHz = 3000.0f;
    float resonanceDipDb = 0.0f;      // [-5..0 dB]
    float recommendedDelayMix = 0.0f; // [0..0.38] role-scaled ducking stereo delay
    float recommendedTighten = 0.0f;  // [0..1.0] role-scaled surgical expander
    float recommendedDeEss = 0.0f;    // [0..1.0] role-scaled split-band de-esser
    float deEssCenterHz = 6500.0f;    // v54.0: Role-adaptive de-ess/harshness center frequency (Hz)
    float recommendedOtt = 0.0f;      // [0..1.0] role-scaled 3-band OTT multiband dynamics
    float recommendedReverbMix = 0.0f;// [0..0.42] role-scaled ducking hall reverb
    bool midOnlyUnmaskActive = false; // True when carving only Mid channel to keep Sides wide
    int mixHealthScore = 100;         // [0..100] overall mix health score
    bool recommendPolarityInvert = false;
    float recommendedPhaseDelayMs = 0.0f; // [0..3.5 ms] Kick/Sub phase alignment
    float masterMakeupDb = 0.0f;      // [-6..+6 dB] Master Bus LUFS target trim
    bool phaseGuardTriggered = false;
    std::array<float, kNumFreqBands> unmaskBandGainsDb {};
    std::array<float, 4> unmaskEq4Db {}; // Combined Unmasking + Ref-Match tilt
    // v42.0: 24-Band (1/3-Octave) Surgical Dynamic Spectral Unmasking profile + top-3 Q=4.32 dynamic notches
    std::array<float, kNumBands24> unmask24Db {};
    std::array<float, 3> surgicalUnmaskFreqHz { 250.0f, 1250.0f, 3200.0f };
    std::array<float, 3> surgicalUnmaskDipDb { 0.0f, 0.0f, 0.0f };
    // v44.0: EBU R128 Over-Squash Guard & Cross-Track Live Mic De-Bleed Gate
    bool overSquashGuardTriggered = false;
    float crossTrackDeBleedAmount = 0.0f;
    float mixLRBalance = 0.0f;
    float maskingScore = 0.0f;
    std::vector<float> allTargetPans;
    std::array<float, 5> stemGroupLevels {}; // Drums, Bass, Synths, Vocals, FX [0..1]
    bool hasActiveParentBus = false;         // v50.0: True when child track feeds an active *Bus group instance
    // v72.0 Advanced AI Mixing Outputs
    float humDetectHz = 0.0f;                // 0, 50, or 60 Hz mains hum detected
    float humNotchDepthDb = 0.0f;            // [-12..0 dB] surgical hum notch depth
    float roomModeHz = 0.0f;                 // [180..550 Hz] boxy standing-wave room resonance
    float roomModeDipDb = 0.0f;              // [-6..0 dB] surgical room-mode dip
    float transientBrightDb = 0.0f;          // [-2.5..+3.5 dB] attack-only brightness/snap
    float tonalBodyTiltDb = 0.0f;            // [-2.5..+2.5 dB] sustain-only tonal warmth/cleanliness
    float recommendedReverbDecayScale = 1.0f;// [0.55..1.50] reference/BPM-matched reverb decay scale
    std::array<float, kNumBands24> sideUnmask24Db {}; // Side-channel spectral unmasking compensation
    float lrSpectralTrimDb = 0.0f;           // [-1.5..+1.5 dB] automatic L/R balance trim
    float recommendedPocketDelayMs = 0.0f;   // [0..8.0 ms] micro-timing groove pocket alignment
    float doublerDropBoost = 0.0f;           // [0..0.20] extra vocal doubler width during Drop/Chorus
    float doublerConsonantDuck = 0.0f;       // [0..0.75] consonant-triggered doubler ducking
    // v73.0 Next-Gen AI Mixing Outputs
    float inKeyHarmonicFocusHz = 0.0f;       // Tuned harmonic exciter / sub-octave root frequency (Hz)
    float inKeySubHarmonicScale = 1.0f;      // [0.75..1.35] In-key sub/harmonic boost multiplier
    int virtualBusGroup = 0;                 // 0=None, 1=DrumBus, 2=BassBus, 3=VocalBus, 4=HarmonyBus
    float virtualBusGlueDb = 0.0f;           // [-1.5..+1.5 dB] Virtual bus tonal cohesion trim
    float virtualBusCompMix = 0.0f;          // [0..0.35] Virtual bus glue compression blend
    float hookWidthChoreographyScale = 1.0f; // [0.80..1.20] Verse-narrow / Drop-wide stereo choreography
    float backingFormantGuardDb = 0.0f;      // [-3.0..0.0 dB] 2.2-3.8 kHz formant carve for backing vocals
    float backingSpreadPan = 0.0f;           // [-0.85..+0.85] Alternating L/R harmony spread target
    // v74.0 Advanced AI Outputs
    float lowIntervalMudDipDb = 0.0f;        // [-3.5..0.0 dB] Polyphonic chord-register mud carve (140-360 Hz)
    float parallelMakeupTrimDb = 0.0f;       // [-2.0..0.0 dB] Loudness-compensated parallel crush trim
    // v75.0 Advanced AI Mixing Outputs
    float throwDelayMix = 0.0f;              // [0..0.42] End-of-phrase delay throw target
    float bassSubCrossoverHz = 120.0f;       // [90..160 Hz] Split-band sub/growl crossover
    float upperBassGrowlDrive = 0.0f;        // [0..0.45] Upper-bass harmonic exciter drive
    float highBandLRSymmetryBias = 0.0f;     // [-0.25..+0.25] >4kHz L/R brightness balance bias
    // v76.0 Advanced AI Mixing Outputs
    float subNoteLevelTrimDb = 0.0f;         // [-3.0..+3.0 dB] Pitch-tracked sub-bass note leveling
    float deBoxAirTiltDb = 0.0f;             // [0.0..+2.5 dB] Coupled 400Hz de-box / 10kHz air see-saw tilt
    float melodicCallResponseBias = 0.0f;    // [-1.0..+1.0] + soloist forward / - responder tuck wider
    // v77.0 Advanced AI Mixing Outputs
    float kick808CollisionHz = 0.0f;         // Detected Kick<->808 fundamental clash Hz
    float kick808CarveDb = 0.0f;             // [-4.5..0.0 dB] Surgical notch on 808 at Kick thump Hz
    float kickPunchShiftHz = 0.0f;           // [0 or +15 Hz] Upward Kick punch shift when colliding with 808
    float fxReturnMonoBelowHz = 300.0f;      // Force wet reverb/delay returns mono below 300 Hz
    float fxReturnTransientDuckDb = 0.0f;    // [-4.5..0.0 dB] Transient-triggered FX return ducking
    // v78.0 Advanced AI Mixing Outputs
    float vocalSibilanceAwareAirScale = 1.0f;// [0.40..1.25] Ducks air exciter during sibilance
    int bassMonoSlopeDbOct = 24;             // 12, 24, or 48 dB/oct bass-mono crossover slope
    float preFaderCalibTrimDb = 0.0f;        // [-12..+12 dB] -18 dBFS gain-staging sweet-spot trim
    float secondaryHarshFreqHz = 0.0f;       // [2000..6683 Hz] Second narrow-Q de-harsh center
    float secondaryHarshDipDb = 0.0f;        // [-4.0..0.0 dB] Second narrow-Q de-harsh cut
    // v79.0 Advanced AI Mixing Outputs
    float drumBusGlueBlend = 0.0f;           // [0..0.45] Transient-preserving drum glue blend
    int widenerMode = 0;                     // 0=None, 1=MicroPitchDoubler, 2=MidSideAirLift
    float bassVocalMidCarveDb = 0.0f;        // [-3.0..0.0 dB] 700Hz-2kHz bass harmonic carve for vocal clarity
    // v80.0 Advanced AI Mixing Outputs
    float lowEndAttackPunchDb = 0.0f;        // [0..+2.5 dB] <120Hz attack thump preservation
    float lowEndTailTightenScale = 1.0f;     // [0.60..1.0] <120Hz sustain tail tightening
    float drumTransientWidthScale = 1.0f;    // [0.75..1.0] Focuses hi-hat/overhead transients
    float drumTailWidthScale = 1.0f;         // [1.0..1.25] Blooms cymbal/overhead sustain tails
    float backingDetuneCents = 0.0f;         // [0..12.0] Backing vocal micro-detune (cents)
    float backingSpreadDelayMs = 0.0f;       // [0..16.0] Backing vocal L/R spread delay (ms)
    float monoRepairSideTrimDb = 0.0f;       // [-4.5..0.0 dB] Side trim when mono compatibility is at risk
    // v81.0 Advanced AI Mixing Outputs
    float consoleCrosstalkDb = 0.0f;         // -42 dB in Analog Console mode
    float consoleChannelToleranceDb = 0.0f;  // [-0.35..+0.35 dB] per-instance analog dispersion
    float vocalVerbPreDelayBoostMs = 0.0f;   // [0..+20 ms] syllable-rate reverb pre-delay
    float vocalVerbHighDampDb = 0.0f;        // [-4.0..0.0 dB] rapid-vocal reverb HF damping
    float missingFundSubHarmonicDrive = 0.0f;// [0..0.45] <55 Hz missing-fundamental harmonic synth
    float eqComplexityTotalDb = 0.0f;        // Cumulative EQ excursion across 6-band + 24-band + Pultec
    float eqBudgetScaleApplied = 1.0f;       // [0.55..1.0] Anti-over-processing scale
    struct RoleCandidateAlert
    {
        std::string trackName;
        uint64_t instanceId = 0;
        InstrumentRole detectedRole = InstrumentRole::PluckArp;
        InstrumentRole altRole = InstrumentRole::LeadSynth;
        float confidence = 1.0f;
    };
    std::vector<RoleCandidateAlert> lowConfidenceRoles;
    // v82.0 Advanced AI Mixing Outputs
    float cleanSubSineFreqHz = 0.0f;         // [0 or 35..60 Hz] Phase-locked clean sub-sine reinforcement
    float cleanSubSineMix = 0.0f;            // [0..0.35] Sub-sine blend for thin kicks/basses
    float liveMidOnlyVocalDuckDb = 0.0f;     // [-3.5..0.0 dB] Live Mid-only ducking for vocal clarity
    int resolvedReverbCharacter = 0;         // 0=Plate, 1=Hall, 2=Room, 3=TightSlap
    // v83.0 Advanced AI Mixing Outputs
    float hiHatVocalAirYieldDb = 0.0f;       // [-2.5..0.0 dB] >9 kHz cymbal yield for vocal air
    float wetReverbHpfHz = 450.0f;           // [380..600 Hz] Abbey-Road wet reverb HPF
    float wetReverbLpfHz = 6500.0f;          // [4800..7500 Hz] Abbey-Road wet reverb LPF
    float combGuardBandHz = 0.0f;            // Offending comb-filter frequency band (Hz)
    float combGuardWidthScale = 1.0f;        // [0.45..1.0] Band-selective comb-filter narrowing
    float loudnessLockedCompMakeupDb = 0.0f; // [0..+6.0 dB] Perceived-loudness locked comp makeup
    float sectionEnergyArcMatchScale = 1.0f; // [0.7..1.4] Reference Breakdown->Drop lift match scale
    struct DuplicateStemPair
    {
        std::string trackA;
        std::string trackB;
        uint64_t idA = 0;
        uint64_t idB = 0;
        float similarity01 = 0.0f;
    };
    std::vector<DuplicateStemPair> duplicateStems;
    std::vector<PairwiseClash> pairwiseClashes;
    std::vector<std::string> mixDoctorAlerts;
    std::vector<MixDoctorFixAction> mixDoctorFixes;
};

// v71.0: AI Automatic Master Profile (whole-master listen -> EQ + 3-Band MB Compression + Limiter)
struct AutoMasterProfile
{
    bool valid = false;
    int character = 0;              // 0=Balanced, 1=Transparent, 2=Punch

    // 4-Band Master EQ
    float subTiltDb = 0.0f;         // [-2.5..+2.5 dB] @ subShelfFreqHz Low Shelf
    float subShelfFreqHz = 55.0f;   // [45..65 Hz] Key-tuned Sub Shelf corner
    float inputTrimDb = 0.0f;       // [-4.5..0 dB] Pre-EQ/MB Hot-Input sweet-spot trim
    float lrBalanceDb = 0.0f;       // [-1.0..+1.0 dB] Gentle Master L/R balance correction
    float analogTapeWarmth = 0.0f;  // [0..0.16] Analog-mode pre-limiter ADAA tape warmth
    float mudCutDb = 0.0f;          // [-3.2..+0.4 dB] @ mudFreqHz Bell
    float mudFreqHz = 260.0f;       // [160..400 Hz] 24-band peak-tuned mud center
    float presenceDb = 0.0f;        // [-2.0..+2.0 dB] @ presenceFreqHz Bell
    float presenceFreqHz = 2800.0f; // [1600..5000 Hz] 24-band peak-tuned presence/harsh center
    float nasalCutDb = 0.0f;        // [-2.5..+0.5 dB] @ nasalFreqHz (631..1259 Hz)
    float nasalFreqHz = 900.0f;     // [631..1259 Hz] 24-band peak-tuned nasal center
    float harshBiteDb = 0.0f;       // [-2.2..+0.5 dB] @ biteFreqHz (3981..6683 Hz)
    float biteFreqHz = 5200.0f;     // [3981..6683 Hz] 24-band peak-tuned bite center
    float airShelfDb = 0.0f;        // [-1.8..+2.8 dB] @ 11 kHz High Shelf
    float midSideWidth = 1.0f;      // [0.88..1.15] Correlation-adaptive Master M/S width
    float bassMonoHz = 110.0f;      // [80..145 Hz] Low-band correlation-adaptive Bass Mono crossover
    float subRumbleHpfHz = 26.0f;   // [22..34 Hz] Headroom-saving 12dB/oct sub-rumble HPF
    float sideLowCutHz = 120.0f;    // [0 or 95..145 Hz] Side-only low-end mono cleaner

    // 3-Band Multiband Compression (<120 Hz Sub, 120-4k Hz Mid, >4k Hz Air)
    float mbLowThresh = 0.42f;      // [0.24..0.65] linear detector threshold
    float mbLowRatio = 1.80f;       // [1.25..2.80]
    float mbMidThresh = 0.46f;      // [0.26..0.68]
    float mbMidRatio = 1.60f;       // [1.20..2.40]
    float mbHighThresh = 0.38f;     // [0.22..0.62]
    float mbHighRatio = 1.50f;      // [1.20..2.30]
    float mbLowMakeupDb = 0.0f;     // [-1.2..+1.2 dB]
    float mbMidMakeupDb = 0.0f;     // [-1.2..+1.2 dB]
    float mbHighMakeupDb = 0.0f;    // [-1.2..+1.2 dB]

    // True-Peak Limiter
    float limiterDriveDb = 0.0f;    // [-3.0..+6.0 dB]
    float limiterCeilingDb = -1.0f; // [-1.5..-0.3 dBTP]
    float limiterReleaseMs = 40.0f; // [22..70 ms]
    float limKneeRatio = 0.84f;     // [0.81..0.91] PLR-adaptive soft-knee threshold ratio
    float adaptiveClipperDrive = 0.0f; // [0..0.65] Crest-adaptive pre-limiter soft-clipper drive
    int limiterCharIdx = 1;         // 0=Punch, 1=Transparent, 2=Club

    // Telemetry from listened master
    float analyzedLufs = -14.0f;
    float analyzedPlr = 10.0f;
    int analyzedFrames = 0;
    float analyzedSeconds = 0.0f;
    float analysisConfidence = 0.0f;
    bool usedReferenceTarget = false;
    float referenceMatchAmount = 0.0f;
    float referenceLufs = -14.0f;
    bool hotInputClipRisk = false; // v76.0: Pre-limiter master input > -2.5 dBFS RMS
    bool subPhaseRisk = false;     // v78.0: Low-band stereo correlation < +0.35
    bool monoLossRisk = false;     // v87.0: Mono-sum level loss > 2.5 dB or low stereo correlation
    int tonalVerdictCode = 0;      // v82.0: 0=BALANCED, 1=SUB-HEAVY, 2=BOX/MUD, 3=DARK, 4=BRIGHT/HARSH
    float tubeEvenWarmth = 0.0f;   // [0..0.35] v76.0 Triode even-harmonic low-mid warmth
    float tapeOddRounding = 0.0f;  // [0..0.35] v76.0 Tape odd-harmonic high-transient rounding
    float limiterLookaheadMs = 2.5f; // [1.5..4.0 ms] v77.0 Genre/transient-adaptive lookahead
    int bassMonoSlopeDbOct = 24;     // 12, 24, or 48 dB/oct v78.0 Genre-adaptive bass-mono slope
    float masterSlopeTiltDb = 0.0f;  // [-1.5..+1.5 dB] v79.0 Pink-noise spectral slope auto-tilt
    float predictedCodecOvershootDb = 0.35f; // [0.25..0.80 dB] v79.0 AAC/Opus overshoot estimate
    float codecSafeCeilingDb = -1.0f;// [-1.6..-0.8 dBTP] v79.0 Predictive codec-safe ceiling
    std::array<float, 3> refMatchedBand3Ratios { 1.80f, 1.60f, 1.50f }; // v80.0 Low/Mid/High crest-matched ratios
    float masterDynamicLowMonoCutDb = 0.0f; // [-12..0 dB] v82.0 <110Hz Side attenuation from low correlation
};

inline bool isSafeAutoMasterProfile(const AutoMasterProfile& profile) noexcept
{
    if (!profile.valid)
        return true;

    return profile.character >= 0 && profile.character <= 2
        && isFiniteWithin(profile.subTiltDb, -4.0f, 4.0f)
        && isFiniteWithin(profile.subShelfFreqHz, 20.0f, 200.0f)
        && isFiniteWithin(profile.inputTrimDb, -12.0f, 0.0f)
        && isFiniteWithin(profile.lrBalanceDb, -3.0f, 3.0f)
        && isFiniteWithin(profile.analogTapeWarmth, 0.0f, 0.5f)
        && isFiniteWithin(profile.mudCutDb, -6.0f, 3.0f)
        && isFiniteWithin(profile.mudFreqHz, 80.0f, 1000.0f)
        && isFiniteWithin(profile.presenceDb, -4.0f, 4.0f)
        && isFiniteWithin(profile.presenceFreqHz, 500.0f, 12000.0f)
        && isFiniteWithin(profile.nasalCutDb, -5.0f, 3.0f)
        && isFiniteWithin(profile.nasalFreqHz, 200.0f, 5000.0f)
        && isFiniteWithin(profile.harshBiteDb, -5.0f, 3.0f)
        && isFiniteWithin(profile.biteFreqHz, 1500.0f, 12000.0f)
        && isFiniteWithin(profile.airShelfDb, -5.0f, 5.0f)
        && isFiniteWithin(profile.midSideWidth, 0.5f, 1.5f)
        && isFiniteWithin(profile.bassMonoHz, 40.0f, 250.0f)
        && isFiniteWithin(profile.subRumbleHpfHz, 10.0f, 60.0f)
        && isFiniteWithin(profile.sideLowCutHz, 0.0f, 300.0f)
        && isFiniteWithin(profile.mbLowThresh, 0.0f, 1.0f)
        && isFiniteWithin(profile.mbLowRatio, 1.0f, 10.0f)
        && isFiniteWithin(profile.mbMidThresh, 0.0f, 1.0f)
        && isFiniteWithin(profile.mbMidRatio, 1.0f, 10.0f)
        && isFiniteWithin(profile.mbHighThresh, 0.0f, 1.0f)
        && isFiniteWithin(profile.mbHighRatio, 1.0f, 10.0f)
        && isFiniteWithin(profile.mbLowMakeupDb, -6.0f, 6.0f)
        && isFiniteWithin(profile.mbMidMakeupDb, -6.0f, 6.0f)
        && isFiniteWithin(profile.mbHighMakeupDb, -6.0f, 6.0f)
        && isFiniteWithin(profile.limiterDriveDb, -12.0f, 12.0f)
        && isFiniteWithin(profile.limiterCeilingDb, -3.0f, -0.1f)
        && isFiniteWithin(profile.limiterReleaseMs, 1.0f, 200.0f)
        && isFiniteWithin(profile.limKneeRatio, 0.0f, 1.0f)
        && profile.limiterCharIdx >= 0 && profile.limiterCharIdx <= 2
        && isFiniteWithin(profile.analyzedLufs, -80.0f, 0.0f)
        && isFiniteWithin(profile.analyzedPlr, 0.0f, 60.0f)
        && profile.analyzedFrames >= 0
        && isFiniteWithin(profile.analyzedSeconds, 0.0f, 86400.0f)
        && isFiniteWithin(profile.analysisConfidence, 0.0f, 1.0f)
        && isFiniteWithin(profile.referenceMatchAmount, 0.0f, 1.0f)
        && isFiniteWithin(profile.referenceLufs, -80.0f, 0.0f)
        && profile.tonalVerdictCode >= 0 && profile.tonalVerdictCode <= 4
        && isFiniteWithin(profile.adaptiveClipperDrive, 0.0f, 0.65f)
        && isFiniteWithin(profile.tubeEvenWarmth, 0.0f, 0.35f)
        && isFiniteWithin(profile.tapeOddRounding, 0.0f, 0.35f)
        && isFiniteWithin(profile.limiterLookaheadMs, 1.5f, 4.0f)
        && (profile.bassMonoSlopeDbOct == 12 || profile.bassMonoSlopeDbOct == 24 || profile.bassMonoSlopeDbOct == 48)
        && isFiniteWithin(profile.masterSlopeTiltDb, -1.5f, 1.5f)
        && isFiniteWithin(profile.predictedCodecOvershootDb, 0.25f, 0.80f)
        && isFiniteWithin(profile.codecSafeCeilingDb, -1.6f, -0.8f)
        && isFiniteWithin(profile.masterDynamicLowMonoCutDb, -12.0f, 0.0f);
}

/**
 * Multi-Track Electronic AI Mix & Mastering Solver (v3.0).
 *
 * Jointly solves across all linked DAW channels:
 *   1. Stereo Panning (anti-masking repulsion + club center lock + L/R balance)
 *   2. AI Section Detector (Breakdown / Buildup / Drop arrangement dynamics)
 *   3. Cross-Channel Dynamic Unmasking EQ + Reference Track Tonal Matching
 *   4. AI Resonance Tamer / De-Harsh
 *   5. AI Role-Adaptive Transient Shaper & Harmonic Saturation
 *   6. 3D Front-to-Back Depth + Mid/Side Width + Club Phase Guard
 *   7. Auto-Gain Staging + Zero-Routing Kick/Lead Sidechain
 *   8. AI Mix Doctor live diagnostics
 */
class MultiTrackPanSolver
{
public:
    static constexpr std::array<float, kNumFreqBands> kBandMaskWeights = {
        0.35f, 0.55f, 1.00f, 1.35f, 1.45f, 1.25f, 0.95f, 0.60f
    };

    // v45.0: True cross-track Kick <-> Bass sub-waveform correlation phase solver (0..5.0 ms + polarity)
    static bool solveKickBassWaveformPhase(const std::array<float, 64>& kickWave,
                                           const std::array<float, 64>& bassWave,
                                           float waveSampleRate,
                                           bool& outInvertPolarity,
                                           float& outDelayMs) noexcept
    {
        double kSq = 0.0, bSq = 0.0;
        for (int i = 0; i < 64; ++i)
        {
            kSq += static_cast<double>(kickWave[static_cast<size_t>(i)]) * kickWave[static_cast<size_t>(i)];
            bSq += static_cast<double>(bassWave[static_cast<size_t>(i)]) * bassWave[static_cast<size_t>(i)];
        }
        if (kSq < 1e-6 || bSq < 1e-6 || waveSampleRate < 2000.0f)
            return false;

        const int maxLag = std::clamp(static_cast<int>(std::round(0.005 * static_cast<double>(waveSampleRate))), 1, 56);
        double bestSignedR = 0.0;
        double bestAbsR = -1.0;
        int bestLag = 0;

        // Evaluate delay tau in [0..5 ms] applied to bass (shift bass backward or compare against shifted kick)
        for (int lag = 0; lag <= maxLag; ++lag)
        {
            const int len = 64 - lag;
            if (len < 12)
                break;
            double dot = 0.0, normK = 0.0, normB = 0.0;
            for (int n = 0; n < len; ++n)
            {
                const double kv = static_cast<double>(kickWave[static_cast<size_t>(n + lag)]);
                const double bv = static_cast<double>(bassWave[static_cast<size_t>(n)]);
                dot += kv * bv;
                normK += kv * kv;
                normB += bv * bv;
            }
            const double denom = std::sqrt(normK * normB);
            if (denom > 1e-9)
            {
                const double r = dot / denom;
                if (std::abs(r) > bestAbsR)
                {
                    bestAbsR = std::abs(r);
                    bestSignedR = r;
                    bestLag = lag;
                }
            }
        }

        if (bestAbsR < 0.15)
            return false;

        outInvertPolarity = (bestSignedR < -0.15);
        outDelayMs = std::clamp(static_cast<float>(bestLag) * 1000.0f / waveSampleRate, 0.0f, 5.0f);
        return true;
    }

    // v71.0: AI Automatic Master Solver (analyzes whole listened master -> EQ, 3-Band MB Comp, Limiter)
    static AutoMasterProfile computeAutoMasterProfile(const MixTrackSnapshot& masterSummary,
                                                      const SolverSettings& settings,
                                                      int analyzedFrames = 1,
                                                      double analyzedSeconds = -1.0) noexcept
    {
        AutoMasterProfile p;
        if (!masterSummary.isActive || analyzedFrames <= 0)
            return p;

        p.valid = true;
        p.character = std::clamp(settings.masterCharacter, 0, 2);
        p.analyzedFrames = analyzedFrames;
        p.analyzedSeconds = analyzedSeconds >= 0.0
            ? static_cast<float>(analyzedSeconds)
            : static_cast<float>(analyzedFrames) / 25.0f;
        const float coverageConfidence = std::clamp(p.analyzedSeconds / 3.0f, 0.0f, 1.0f);
        p.analyzedLufs = std::clamp(masterSummary.shortTermLufs, -60.0f, 0.0f);
        const float signalLevelDb = std::max(masterSummary.rmsDb, p.analyzedLufs);
        const bool hasSignalLevelTelemetry = masterSummary.rmsDb > -80.0f
                                          || masterSummary.shortTermLufs > -70.0f;
        const float signalConfidence = hasSignalLevelTelemetry
            ? std::clamp((signalLevelDb + 54.0f) / 18.0f, 0.0f, 1.0f)
            : 1.0f;
        p.analysisConfidence = coverageConfidence * signalConfidence;
        p.analyzedPlr  = (masterSummary.dynamicRangePlr > 0.5f)
            ? std::clamp(masterSummary.dynamicRangePlr, 3.0f, 22.0f)
            : 10.0f;
        p.usedReferenceTarget = settings.hasReferenceTarget;
        p.referenceMatchAmount = settings.hasReferenceTarget
            ? std::clamp(settings.refMatchAmount, 0.0f, 1.0f)
            : 0.0f;
        p.referenceLufs = settings.hasReferenceTarget && settings.refLufs > -30.0f && settings.refLufs < -4.0f
            ? settings.refLufs
            : p.analyzedLufs;
        p.hotInputClipRisk = (masterSummary.rmsDb > -2.5f) || (masterSummary.rmsLinear > 0.78f);
        p.inputTrimDb = p.hotInputClipRisk
            ? -std::clamp((masterSummary.rmsDb + 2.5f) * 0.9f + 1.5f, 1.5f, 4.5f)
            : 0.0f;
        p.subShelfFreqHz = (masterSummary.fundamentalHz >= 40.0f && masterSummary.fundamentalHz <= 75.0f)
            ? std::clamp(masterSummary.fundamentalHz, 45.0f, 65.0f)
            : 55.0f;
        p.analogTapeWarmth = (!settings.proCleanMixEnabled && p.analyzedPlr > 7.5f)
            ? std::clamp((p.analyzedPlr - 7.5f) * 0.025f, 0.0f, 0.16f)
            : 0.0f;

        const float subE  = masterSummary.bandEnergies[0] + masterSummary.bandEnergies[1];
        const float mudE  = masterSummary.bandEnergies[2];
        const float midE  = masterSummary.bandEnergies[3] + masterSummary.bandEnergies[4];
        const float presE = masterSummary.bandEnergies[5];
        const float airE  = masterSummary.bandEnergies[6] + masterSummary.bandEnergies[7];

        // Genre-adaptive spectral target balance (or Reference Track target if loaded)
        const bool clubGenre = (settings.genre == GenreProfile::TechnoHouse
                             || settings.genre == GenreProfile::MelodicEDM
                             || settings.genre == GenreProfile::HipHop808Drill
                             || settings.genre == GenreProfile::DnBDubstepTrap);
        float tgtSub  = clubGenre ? 0.29f : 0.23f;
        float tgtMud  = clubGenre ? 0.13f : 0.14f;
        float tgtMid  = 0.28f;
        float tgtPres = clubGenre ? 0.14f : 0.16f;
        float tgtAir  = clubGenre ? 0.16f : 0.15f;

        if (settings.hasReferenceTarget)
        {
            const float refSub  = settings.refBands[0] + settings.refBands[1];
            const float refMud  = settings.refBands[2];
            const float refMid  = settings.refBands[3] + settings.refBands[4];
            const float refPres = settings.refBands[5];
            const float refAir  = settings.refBands[6] + settings.refBands[7];
            const float rAmt = std::clamp(settings.refMatchAmount, 0.25f, 1.0f);
            tgtSub  = tgtSub  + rAmt * (refSub  - tgtSub);
            tgtMud  = tgtMud  + rAmt * (refMud  - tgtMud);
            tgtMid  = tgtMid  + rAmt * (refMid  - tgtMid);
            tgtPres = tgtPres + rAmt * (refPres - tgtPres);
            tgtAir  = tgtAir  + rAmt * (refAir  - tgtAir);
        }

        const float polish = std::clamp(settings.aiPolishMacro, 0.35f, 1.0f);
        const float cleanScale = settings.proCleanMixEnabled ? 0.85f : 1.0f;

        // 1. 4-Band Master EQ (with 24-band dynamic peak tuning for Mud & Presence + broadband tilt feedback)
        const float tiltBias = (std::abs(masterSummary.spectralTiltDb) > 0.1f)
            ? std::clamp((masterSummary.spectralTiltDb + 1.5f) * 0.14f, -0.8f, 0.8f)
            : 0.0f;
        p.subTiltDb  = std::clamp((tgtSub  - subE)  * 14.0f * polish * cleanScale + settings.lowEndWeightDb * 0.25f - tiltBias, -2.5f, 2.5f);
        p.mudCutDb   = std::clamp(((tgtMud - mudE)  * 18.0f - std::max(0.0f, mudE - tgtMud) * 6.0f) * polish, -3.2f, 0.4f);
        p.presenceDb = std::clamp((tgtPres - presE) * 14.0f * polish * cleanScale + settings.vocalForwardDb * 0.20f, -2.0f, 2.0f);
        p.airShelfDb = std::clamp((tgtAir  - airE)  * 15.0f * polish * cleanScale + tiltBias, -1.8f, 2.8f);

        // v72.0: Scan 24-band (1/3-oct) spectrum to lock Mud EQ & Presence EQ onto actual peak bins
        float bestMudVal = -1.0f;
        for (int b = 8; b <= 12; ++b) // ~158..398 Hz
        {
            const float v = masterSummary.bands24[static_cast<size_t>(b)];
            if (v > bestMudVal)
            {
                bestMudVal = v;
                p.mudFreqHz = std::clamp(kBand24CenterHz[static_cast<size_t>(b)], 158.0f, 400.0f);
            }
        }
        float bestPresVal = -1.0f;
        for (int b = 18; b <= 21; ++b) // ~1.58..3.98 kHz
        {
            const float v = masterSummary.bands24[static_cast<size_t>(b)];
            if (v > bestPresVal)
            {
                bestPresVal = v;
                p.presenceFreqHz = std::clamp(kBand24CenterHz[static_cast<size_t>(b)], 1600.0f, 5000.0f);
            }
        }
        // v84.0/v85.0: 6-Band Surgical Master EQ (with 24-band Reference Match when loaded)
        float bestNasalVal = -1.0f;
        int bestNasalBin = 15;
        for (int b = 14; b <= 17; ++b)
        {
            const float v = masterSummary.bands24[static_cast<size_t>(b)];
            if (v > bestNasalVal)
            {
                bestNasalVal = v;
                bestNasalBin = b;
                p.nasalFreqHz = std::clamp(kBand24CenterHz[static_cast<size_t>(b)], 630.0f, 1260.0f);
            }
        }
        p.nasalCutDb = (bestNasalVal > 0.065f)
            ? -std::clamp((bestNasalVal - 0.065f) * 28.0f * polish, 0.0f, 2.5f)
            : std::clamp((0.04f - bestNasalVal) * 10.0f * polish, 0.0f, 0.5f);

        float bestBiteVal = -1.0f;
        int bestBiteBin = 21;
        for (int b = 21; b <= 22; ++b)
        {
            const float v = masterSummary.bands24[static_cast<size_t>(b)];
            if (v > bestBiteVal)
            {
                bestBiteVal = v;
                bestBiteBin = b;
                p.biteFreqHz = std::clamp(kBand24CenterHz[static_cast<size_t>(b)], 3980.0f, 6685.0f);
            }
        }
        p.harshBiteDb = (bestBiteVal > 0.060f)
            ? -std::clamp((bestBiteVal - 0.060f) * 25.0f * polish, 0.0f, 2.2f)
            : std::clamp((0.035f - bestBiteVal) * 10.0f * polish, 0.0f, 0.5f);

        if (settings.hasReferenceTarget)
        {
            const float rAmt = std::clamp(settings.refMatchAmount, 0.25f, 1.0f);
            const float nasalDiff = settings.refBands24[static_cast<size_t>(bestNasalBin)] - bestNasalVal;
            const float biteDiff  = settings.refBands24[static_cast<size_t>(bestBiteBin)]  - bestBiteVal;
            p.nasalCutDb  = std::clamp(p.nasalCutDb  + nasalDiff * 18.0f * rAmt, -2.5f, 0.5f);
            p.harshBiteDb = std::clamp(p.harshBiteDb + biteDiff  * 18.0f * rAmt, -2.2f, 0.5f);
        }
        const float corr = std::clamp(masterSummary.stereoCorrelation, -1.0f, 1.0f);
        p.midSideWidth = (corr < 0.25f)
            ? std::clamp(0.90f + (corr + 0.25f) * 0.20f, 0.88f, 0.98f)
            : std::clamp(1.0f + (0.68f - corr) * 0.16f, 0.94f, 1.15f);
        if (settings.hasReferenceTarget && corr >= 0.25f)
        {
            const float rAmt = std::clamp(settings.refMatchAmount, 0.25f, 1.0f);
            const float refMsTarget = std::clamp(0.92f + 0.22f * settings.refStereoWidth, 0.90f, 1.16f);
            p.midSideWidth = std::clamp(p.midSideWidth + (refMsTarget - p.midSideWidth) * 0.45f * rAmt, 0.90f, 1.16f);
        }
        p.monoLossRisk = (corr < 0.15f);
        const float lowCorr = std::clamp(masterSummary.band3Corr[0], -1.0f, 1.0f);
        p.subPhaseRisk = (lowCorr < 0.35f);
        p.bassMonoHz = std::clamp(115.0f + (0.75f - lowCorr) * 40.0f, 80.0f, 145.0f);
        p.subRumbleHpfHz = clubGenre
            ? std::clamp(26.0f + (masterSummary.bandEnergies[0] - 0.14f) * 35.0f, 22.0f, 32.0f)
            : std::clamp(28.0f + (masterSummary.bandEnergies[0] - 0.12f) * 35.0f, 24.0f, 34.0f);
        p.sideLowCutHz = (lowCorr > 0.85f) ? 0.0f : std::clamp(110.0f + (0.75f - lowCorr) * 45.0f, 95.0f, 145.0f);
        if (p.sideLowCutHz > 40.0f)
            p.sideLowCutHz = std::max(p.sideLowCutHz, p.bassMonoHz);
        if (p.monoLossRisk)
        {
            p.midSideWidth = std::min(p.midSideWidth, 0.88f);
            p.sideLowCutHz = std::max(p.sideLowCutHz, 140.0f);
        }

        // 2. 3-Band Multiband Compression (<120 Hz, 120-4k Hz, >4k Hz) with Reference PLR matching
        float densityFactor = std::clamp((12.0f - p.analyzedPlr) / 6.0f, 0.0f, 1.0f);
        if (settings.hasReferenceTarget && settings.refPlr > 3.0f && settings.refPlr < 20.0f)
        {
            const float plrDelta = std::clamp((p.analyzedPlr - settings.refPlr) / 6.0f, -0.45f, 0.45f);
            densityFactor = std::clamp(densityFactor - plrDelta, 0.0f, 1.0f);
        }
        const float postTrimRms = (masterSummary.rmsLinear > 0.01f)
            ? (masterSummary.rmsLinear * std::pow(10.0f, p.inputTrimDb / 20.0f))
            : 0.25f;
        const float levelScale = std::clamp(postTrimRms / 0.25f, 0.28f, 1.25f);
        p.mbLowThresh  = std::clamp((0.42f - (subE - tgtSub) * 0.55f + densityFactor * 0.12f) * levelScale, 0.08f, 0.72f);
        p.mbMidThresh  = std::clamp((0.46f - ((mudE + midE) - (tgtMud + tgtMid)) * 0.45f + densityFactor * 0.12f) * levelScale, 0.08f, 0.72f);
        p.mbHighThresh = std::clamp((0.38f - ((presE + airE) - (tgtPres + tgtAir)) * 0.50f + densityFactor * 0.10f) * levelScale, 0.07f, 0.68f);

        p.mbLowRatio  = std::clamp(1.75f + std::max(0.0f, subE - tgtSub) * 3.5f - densityFactor * 0.45f, 1.25f, 2.80f);
        p.mbMidRatio  = std::clamp(1.55f + std::max(0.0f, mudE - tgtMud) * 2.8f - densityFactor * 0.35f, 1.20f, 2.40f);
        p.mbHighRatio = std::clamp(1.45f + std::max(0.0f, airE - tgtAir) * 3.0f - densityFactor * 0.30f, 1.20f, 2.30f);

        p.mbLowMakeupDb  = std::clamp((tgtSub - subE) * 4.5f, -1.2f, 1.2f);
        p.mbMidMakeupDb  = std::clamp((tgtMid - midE) * 3.5f, -1.0f, 1.0f);
        p.mbHighMakeupDb = std::clamp((tgtAir - airE) * 4.0f, -1.0f, 1.2f);

        // 3. True-Peak Limiter (Loudness Target + PLR Over-Squash Guard + Transient-Adaptive Release)
        float targetLufs = getLoudnessTargetLufs(settings.loudnessTarget);
        float baseCeilDb = getLoudnessTargetTruePeakDbTp(settings.loudnessTarget);
        if (settings.hasReferenceTarget && settings.refLufs > -30.0f && settings.refLufs < -4.0f)
            targetLufs = 0.6f * targetLufs + 0.4f * settings.refLufs;

        const float maxSafeDrive = std::clamp((p.analyzedPlr - 4.5f) * 1.05f, 0.5f, 6.0f);
        const float lufsGap = (p.analyzedLufs > -55.0f) ? (targetLufs - p.analyzedLufs) : 0.0f;
        float refPunchNudge = 0.0f;
        if (settings.hasReferenceTarget && settings.refPlr >= 3.5f && settings.refPlr <= 16.0f)
        {
            // Gently steer dynamics punch toward loaded reference PLR without over-squashing
            const float plrDiff = p.analyzedPlr - settings.refPlr;
            refPunchNudge = std::clamp(plrDiff * 0.18f, -0.9f, 0.9f);
            p.mbMidRatio = std::clamp(p.mbMidRatio + std::clamp(plrDiff * 0.04f, -0.18f, 0.22f), 1.15f, 3.2f);
            const float lowPlrDelta = settings.refBand3Plr[0] - 7.5f;
            const float hiPlrDelta = settings.refBand3Plr[2] - 7.5f;
            p.mbLowRatio = std::clamp(p.mbLowRatio - std::clamp(lowPlrDelta * 0.05f, -0.25f, 0.25f), 1.15f, 3.0f);
            p.mbHighRatio = std::clamp(p.mbHighRatio - std::clamp(hiPlrDelta * 0.04f, -0.20f, 0.20f), 1.10f, 2.5f);
        }
        p.limiterDriveDb   = std::clamp(lufsGap * 0.78f + refPunchNudge, -3.0f, maxSafeDrive);
        if (settings.loudnessTarget == LoudnessTarget::VinylMaster)
        {
            // Vinyl cutting safety: protect sibilance and tighten low-end mono
            p.harshBiteDb = std::min(p.harshBiteDb, -0.6f);
            p.bassMonoHz = std::max(p.bassMonoHz, 120.0f);
        }
        if (settings.loudnessTarget == LoudnessTarget::Streaming && (p.airShelfDb > 1.5f || p.limiterDriveDb > 3.0f))
            baseCeilDb = -1.2f; // v82.0: Codec-safe AAC/MP3/Opus streaming ceiling
        p.limiterCeilingDb = baseCeilDb;

        if (p.mudCutDb <= -1.2f)
            p.tonalVerdictCode = 2; // BOX/MUD
        else if (p.subTiltDb <= -1.0f)
            p.tonalVerdictCode = 1; // SUB-HEAVY
        else if (p.airShelfDb >= 1.2f)
            p.tonalVerdictCode = 3; // DARK
        else if (p.airShelfDb <= -0.9f || p.presenceDb <= -0.9f)
            p.tonalVerdictCode = 4; // BRIGHT/HARSH
        else
            p.tonalVerdictCode = 0; // BALANCED

        const float tr = std::clamp(masterSummary.transientRatio, 0.0f, 1.0f);
        if (tr > 0.32f)
            p.limiterCharIdx = 0; // Punch
        else if (settings.loudnessTarget == LoudnessTarget::ClubPA || subE > 0.30f)
            p.limiterCharIdx = 2; // Club
        else
            p.limiterCharIdx = 1; // Transparent

        p.limiterReleaseMs = std::clamp(38.0f - (tr - 0.25f) * 40.0f + (subE - 0.24f) * 55.0f, 22.0f, 70.0f);
        p.limKneeRatio = (settings.loudnessTarget == LoudnessTarget::ClubPA)
            ? std::clamp(0.81f + (p.analyzedPlr - 7.0f) * 0.008f, 0.81f, 0.87f)
            : std::clamp(0.84f + (p.analyzedPlr - 8.0f) * 0.010f, 0.83f, 0.91f);

        // v72.0 AI Adaptive Clipper + Lookahead Limiter Optimizer
        // Shaves spiky transient crests transparently before the True-Peak limiter on Punch/Club mixes
        {
            const float crestExcess = std::clamp((p.analyzedPlr - 7.5f) / 6.5f, 0.0f, 1.0f);
            const float driveDemand = std::clamp(p.limiterDriveDb / 5.0f, 0.0f, 1.0f);
            const float charScale = (settings.masterCharacter == 1) ? 0.15f
                                  : (p.limiterCharIdx == 2) ? 0.95f : 0.70f;
            p.adaptiveClipperDrive = std::clamp((0.12f + 0.38f * crestExcess + 0.25f * driveDemand) * charScale, 0.0f, 0.65f);
            // v76.0 Multi-Stage Master Saturation Profiler (Tube Even Warmth vs Tape Odd Rounding)
            p.tubeEvenWarmth = std::clamp((0.28f - subE) * 1.1f * (settings.masterCharacter == 1 ? 0.3f : 0.85f), 0.0f, 0.35f);
            p.tapeOddRounding = std::clamp((airE - 0.10f) * 1.3f + crestExcess * 0.12f, 0.0f, 0.35f);
            const bool isPunchyGenre = (settings.genre == GenreProfile::TechnoHouse
                                        || settings.genre == GenreProfile::DnBDubstepTrap
                                        || settings.genre == GenreProfile::HipHop808Drill);
            p.limiterLookaheadMs = std::clamp((isPunchyGenre ? 1.8f : 3.2f) - (tr - 0.35f) * 1.2f, 1.5f, 4.0f);
            if (settings.genre == GenreProfile::RockIndieLive || settings.genre == GenreProfile::CinematicOrchestral)
                p.bassMonoSlopeDbOct = 12;
            else if (isPunchyGenre && p.subPhaseRisk)
                p.bassMonoSlopeDbOct = 48;
            else
                p.bassMonoSlopeDbOct = 24;

            // v79.0 Master Spectral Slope Auto-Tilt & Codec-Overshoot Predictive Ceiling
            const float targetTilt = isPunchyGenre ? 0.14f : 0.12f;
            p.masterSlopeTiltDb = std::clamp((targetTilt - (airE - subE * 0.45f)) * 4.5f, -1.5f, 1.5f);
            p.predictedCodecOvershootDb = std::clamp(0.28f + airE * 1.4f + crestExcess * 0.25f, 0.25f, 0.80f);
            p.codecSafeCeilingDb = std::clamp(p.limiterCeilingDb - std::max(0.0f, p.predictedCodecOvershootDb - 0.30f), -1.6f, -0.8f);
            p.refMatchedBand3Ratios = { p.mbLowRatio, p.mbMidRatio, p.mbHighRatio };
            p.masterDynamicLowMonoCutDb = (lowCorr < 0.85f)
                ? -std::clamp((0.85f - lowCorr) * 10.0f, 0.5f, 12.0f)
                : 0.0f;
        }

        switch (std::clamp(settings.masterCharacter, 0, 2))
        {
            case 1:
                p.subTiltDb *= 0.65f;
                p.mudCutDb *= 0.65f;
                p.presenceDb *= 0.65f;
                p.nasalCutDb *= 0.65f;
                p.harshBiteDb *= 0.65f;
                p.airShelfDb *= 0.65f;
                p.mbLowRatio = 1.0f + (p.mbLowRatio - 1.0f) * 0.70f;
                p.mbMidRatio = 1.0f + (p.mbMidRatio - 1.0f) * 0.70f;
                p.mbHighRatio = 1.0f + (p.mbHighRatio - 1.0f) * 0.70f;
                p.mbLowMakeupDb *= 0.70f;
                p.mbMidMakeupDb *= 0.70f;
                p.mbHighMakeupDb *= 0.70f;
                p.limiterDriveDb = std::min(p.limiterDriveDb, 2.0f);
                p.limiterReleaseMs = std::clamp(p.limiterReleaseMs * 1.12f, 22.0f, 70.0f);
                p.limiterCharIdx = 1;
                p.analogTapeWarmth = 0.0f;
                break;
            case 2:
                p.mbLowRatio = 1.0f + (p.mbLowRatio - 1.0f) * 0.85f;
                p.mbMidRatio = 1.0f + (p.mbMidRatio - 1.0f) * 0.85f;
                p.mbHighRatio = 1.0f + (p.mbHighRatio - 1.0f) * 0.85f;
                p.limiterDriveDb *= 0.90f;
                p.limiterReleaseMs = std::clamp(p.limiterReleaseMs * 0.78f, 22.0f, 45.0f);
                p.limiterCharIdx = 0;
                break;
            default:
                break;
        }

        const float confidence = p.analysisConfidence;
        const auto scaleFromNeutral = [confidence](float value, float neutral) {
            return neutral + (value - neutral) * confidence;
        };
        p.inputTrimDb = scaleFromNeutral(p.inputTrimDb, 0.0f);
        p.lrBalanceDb = scaleFromNeutral(p.lrBalanceDb, 0.0f);
        p.analogTapeWarmth *= confidence;
        p.subTiltDb = scaleFromNeutral(p.subTiltDb, 0.0f);
        p.mudCutDb = scaleFromNeutral(p.mudCutDb, 0.0f);
        p.presenceDb = scaleFromNeutral(p.presenceDb, 0.0f);
        p.nasalCutDb = scaleFromNeutral(p.nasalCutDb, 0.0f);
        p.harshBiteDb = scaleFromNeutral(p.harshBiteDb, 0.0f);
        p.airShelfDb = scaleFromNeutral(p.airShelfDb, 0.0f);
        p.midSideWidth = scaleFromNeutral(p.midSideWidth, 1.0f);
        p.bassMonoHz = scaleFromNeutral(p.bassMonoHz, 110.0f);
        p.subRumbleHpfHz = scaleFromNeutral(p.subRumbleHpfHz, 26.0f);
        if (p.sideLowCutHz > 0.0f)
            p.sideLowCutHz = scaleFromNeutral(p.sideLowCutHz, 120.0f);
        p.mbLowThresh = scaleFromNeutral(p.mbLowThresh, 0.42f);
        p.mbLowRatio = scaleFromNeutral(p.mbLowRatio, 1.80f);
        p.mbMidThresh = scaleFromNeutral(p.mbMidThresh, 0.46f);
        p.mbMidRatio = scaleFromNeutral(p.mbMidRatio, 1.60f);
        p.mbHighThresh = scaleFromNeutral(p.mbHighThresh, 0.38f);
        p.mbHighRatio = scaleFromNeutral(p.mbHighRatio, 1.50f);
        p.mbLowMakeupDb *= confidence;
        p.mbMidMakeupDb *= confidence;
        p.mbHighMakeupDb *= confidence;
        p.limiterDriveDb *= confidence;
        p.limiterReleaseMs = scaleFromNeutral(p.limiterReleaseMs, 40.0f);
        p.limKneeRatio = scaleFromNeutral(p.limKneeRatio, 0.84f);
        if (p.limiterDriveDb > 0.0f && std::isfinite(masterSummary.maxTruePeakDbTp)
            && masterSummary.maxTruePeakDbTp > -70.0f)
        {
            const float peakBudgetDb = std::max(0.0f, p.limiterCeilingDb
                - masterSummary.maxTruePeakDbTp - p.inputTrimDb + 2.0f);
            p.limiterDriveDb = std::min(p.limiterDriveDb, peakBudgetDb);
        }
        if (confidence < 0.5f)
        {
            p.limiterCharIdx = 1;
            p.tonalVerdictCode = 0;
        }
        return p;
    }

    // v45.0: Continuous 24-band (1/3-octave) Reference Match EQ with <45 Hz & >14 kHz safety clamps
    static void computeRefMatch24(const std::array<float, kNumBands24>& actual24,
                                  const std::array<float, kNumBands24>& ref24,
                                  float matchAmt01,
                                  std::array<float, 6>& outEq6Db,
                                  std::array<float, 3>& outSurgFreqHz,
                                  std::array<float, 3>& outSurgDipDb) noexcept
    {
        const float amt = std::clamp(matchAmt01, 0.0f, 1.0f);
        if (amt < 0.01f)
            return;

        // Bucket the 24 ISO 1/3-octave bands into the 6 Master EQ bands with safety clamps at extremes
        static constexpr std::array<int, 6> bStart = { 1, 5, 9, 13, 17, 21 }; // skips sub <45Hz b0 & >14kHz clamp
        static constexpr std::array<int, 6> bEnd   = { 5, 9, 13, 17, 21, 23 };
        std::array<float, 24> diff24Db {};
        for (int b = 0; b < 24; ++b)
        {
            // Safety clamp: protect sub rumble (<45 Hz) and ultra-air hiss (>14 kHz)
            const float safety = (b <= 1 || b >= 22) ? 0.35f : 1.0f;
            diff24Db[static_cast<size_t>(b)] = std::clamp(
                (ref24[static_cast<size_t>(b)] - actual24[static_cast<size_t>(b)]) * 28.0f * amt * safety,
                -3.2f, 2.8f);
        }

        for (size_t k = 0; k < 6; ++k)
        {
            double sum = 0.0;
            const int cnt = std::max(1, bEnd[k] - bStart[k]);
            for (int b = bStart[k]; b < bEnd[k]; ++b)
                sum += static_cast<double>(diff24Db[static_cast<size_t>(b)]);
            outEq6Db[k] = std::clamp(static_cast<float>(sum / cnt), -3.2f, 2.8f);
        }

        // Top 3 fine 1/3-octave correction peaks/dips in 63 Hz .. 10 kHz range
        std::array<int, 3> used { -1, -1, -1 };
        for (int slot = 0; slot < 3; ++slot)
        {
            int bestB = -1;
            float bestMag = 0.25f;
            for (int b = 2; b < 22; ++b)
            {
                bool nearPrev = false;
                for (int p = 0; p < slot; ++p)
                    if (used[static_cast<size_t>(p)] >= 0 && std::abs(b - used[static_cast<size_t>(p)]) < 2)
                        nearPrev = true;
                if (nearPrev)
                    continue;
                const float mag = std::abs(diff24Db[static_cast<size_t>(b)]);
                if (mag > bestMag)
                {
                    bestMag = mag;
                    bestB = b;
                }
            }
            if (bestB >= 0)
            {
                used[static_cast<size_t>(slot)] = bestB;
                outSurgFreqHz[static_cast<size_t>(slot)] = kBand24CenterHz[static_cast<size_t>(bestB)];
                outSurgDipDb[static_cast<size_t>(slot)]  = std::clamp(diff24Db[static_cast<size_t>(bestB)], -3.5f, 2.5f);
            }
        }
    }

    static AudioFeatures snapshotToAudioFeatures(const MixTrackSnapshot& t) noexcept
    {
        AudioFeatures tf {};
        tf.isActive = t.isActive;
        tf.bandEnergies = t.bandEnergies;
        tf.centroidNorm = t.centroidNorm;
        tf.flatness = t.flatness;
        tf.transientRatio = t.transientRatio;
        tf.stereoCorrelation = t.stereoCorrelation;
        tf.band3Corr = t.band3Corr;
        tf.dynamicRangePlr = t.dynamicRangePlr;
        tf.spectralTiltDb = t.spectralTiltDb;
        tf.fundamentalHz = t.fundamentalHz;
        tf.resonanceSeverity = t.resonanceSeverity;
        return tf;
    }

    static AudioFeatures buildMixContextFeatures(const std::vector<MixTrackSnapshot>& tracks) noexcept
    {
        AudioFeatures mixCtx {};
        mixCtx.isActive = true;
        mixCtx.bandEnergies.fill(0.0f);
        mixCtx.centroidNorm = 0.0f;
        mixCtx.flatness = 0.0f;
        mixCtx.transientRatio = 0.0f;
        mixCtx.stereoCorrelation = 0.0f;
        mixCtx.dynamicRangePlr = 0.0f;
        mixCtx.spectralTiltDb = 0.0f;
        int ctxN = 0;
        for (const auto& t : tracks)
        {
            if (!t.isActive || t.role == InstrumentRole::MasterBus)
                continue;
            for (size_t b = 0; b < static_cast<size_t>(kNumFreqBands); ++b)
                mixCtx.bandEnergies[b] += t.bandEnergies[b];
            mixCtx.centroidNorm += t.centroidNorm;
            mixCtx.flatness += t.flatness;
            mixCtx.transientRatio += t.transientRatio;
            mixCtx.stereoCorrelation += t.stereoCorrelation;
            mixCtx.dynamicRangePlr += t.dynamicRangePlr;
            mixCtx.spectralTiltDb += t.spectralTiltDb;
            ++ctxN;
        }
        if (ctxN > 0)
        {
            const float inv = 1.0f / static_cast<float>(ctxN);
            for (auto& e : mixCtx.bandEnergies) e *= inv;
            mixCtx.centroidNorm *= inv;
            mixCtx.flatness *= inv;
            mixCtx.transientRatio *= inv;
            mixCtx.stereoCorrelation *= inv;
            mixCtx.dynamicRangePlr *= inv;
            mixCtx.spectralTiltDb *= inv;
        }
        return mixCtx;
    }

    static int effectiveTrackPriority(const MixTrackSnapshot& t) noexcept
    {
        int pri = getRoleProfile(t.role).priority;
        if (t.userPriority == 1)      pri += 4; // Hero (Top Priority)
        else if (t.userPriority == 3) pri -= 3; // Support / Background
        return pri;
    }

    /** Caps panning on already-wide stereo chord/pad/FX beds so hard panning doesn't collapse one side or skew L/R energy. */
    static float effectiveMaxPanForTrack(const MixTrackSnapshot& t, float spread, float spreadBias = 1.0f) noexcept
    {
        float maxP = std::clamp(getRoleProfile(t.role).maxPan * spread * spreadBias, 0.0f, 1.0f);
        const bool isStereoBed = (t.role == InstrumentRole::SupersawChords
                                  || t.role == InstrumentRole::PadFXRiser
                                  || t.role == InstrumentRole::StringsBrass
                                  || t.role == InstrumentRole::ChoirEnsemble
                                  || t.role == InstrumentRole::FXBus
                                  || t.role == InstrumentRole::SynthBus);
        if (isStereoBed && t.stereoCorrelation < 0.78f)
        {
            const float stereoCap = std::clamp(0.18f + 0.45f * std::max(0.0f, t.stereoCorrelation), 0.18f, 0.55f);
            maxP = std::min(maxP, stereoCap);
        }
        if (t.role == InstrumentRole::SnareClap)
            maxP = std::min(maxP, 0.16f);
        return maxP;
    }

    static float computeSpectralOverlap(const std::array<float, kNumFreqBands>& a,
                                        const std::array<float, kNumFreqBands>& b) noexcept
    {
        // v53.0: Presence-weighted (1.2-5 kHz) overlap so L/R panning prioritizes vocal/lead intelligibility
        static constexpr std::array<float, kNumFreqBands> kPresBias = { 0.70f, 0.85f, 1.00f, 1.15f, 1.35f, 1.35f, 1.00f, 0.80f };
        float dot = 0.0f, normA = 0.0f, normB = 0.0f;
        for (int k = 0; k < kNumFreqBands; ++k)
        {
            const float w = kBandMaskWeights[static_cast<size_t>(k)] * kPresBias[static_cast<size_t>(k)];
            const float wa = a[static_cast<size_t>(k)] * w;
            const float wb = b[static_cast<size_t>(k)] * w;
            dot += wa * wb;
            normA += wa * wa;
            normB += wb * wb;
        }
        const float denom = std::sqrt(normA * normB);
        return (denom > 1e-9f) ? std::clamp(dot / denom, 0.0f, 1.0f) : 0.0f;
    }

    static MixSection detectMixSection(const std::vector<MixTrackSnapshot>& tracks) noexcept
    {
        int activeChannels = 0;
        bool kickActive = false;
        bool subActive = false;
        bool snareActive = false;
        float totalRms = 0.0f;
        float weightedCentroid = 0.0f;
        float weightedTransient = 0.0f;

        for (const auto& t : tracks)
        {
            if (t.role == InstrumentRole::MasterBus || !t.isActive)
                continue;
            ++activeChannels;
            totalRms += t.rmsLinear;
            weightedCentroid += t.centroidNorm * t.rmsLinear;
            weightedTransient += t.transientRatio * t.rmsLinear;

            if (t.role == InstrumentRole::Kick && t.rmsLinear > 0.08f)
                kickActive = true;
            if ((t.role == InstrumentRole::Sub808 || t.role == InstrumentRole::BassReese) && t.rmsLinear > 0.07f)
                subActive = true;
            if (t.role == InstrumentRole::SnareClap && t.rmsLinear > 0.06f)
                snareActive = true;
        }

        if (activeChannels == 0 || totalRms < 0.02f)
            return MixSection::Idle;

        const float avgCentroid = weightedCentroid / (totalRms + 1e-6f);
        const float avgTransient = weightedTransient / (totalRms + 1e-6f);

        if (kickActive && (subActive || totalRms >= 0.35f))
            return MixSection::Drop;
        if (!kickActive && ((snareActive && avgTransient > 0.45f) || (avgCentroid > 0.62f && avgTransient > 0.50f)))
            return MixSection::Buildup;
        return MixSection::Breakdown;
    }

    SolverOutput solve(std::vector<MixTrackSnapshot> tracks,
                       uint64_t selfId,
                       const SolverSettings& settings) const
    {
        SolverOutput out;
        if (tracks.empty())
            return out;

        const auto& genreCfg = getGenreSettings(settings.genre);

        std::sort(tracks.begin(), tracks.end(),
                  [](const MixTrackSnapshot& a, const MixTrackSnapshot& b) {
                      return a.instanceId < b.instanceId;
                  });

        // 0. DETECT ARRANGEMENT SECTION (Breakdown / Buildup / Drop)
        out.detectedSection = detectMixSection(tracks);

        float sectionWidthBoost = 1.0f;
        float sectionDepthBoost = 1.0f;
        float sectionPunchBoost = 1.0f;
        float sectionSidechainBoost = 1.0f;

        if (settings.sectionDynamicsEnabled)
        {
            if (out.detectedSection == MixSection::Drop)
            {
                sectionPunchBoost = 1.25f;
                sectionSidechainBoost = 1.15f;
                sectionDepthBoost = 0.85f; // Tighter, punchier drop
            }
            else if (out.detectedSection == MixSection::Breakdown)
            {
                sectionWidthBoost = 1.18f;
                sectionDepthBoost = 1.25f; // Lush, wide breakdown
                sectionPunchBoost = 0.75f;
            }
            else if (out.detectedSection == MixSection::Buildup)
            {
                sectionWidthBoost = 1.10f;
                sectionPunchBoost = 1.10f;
            }
        }

        const size_t n = tracks.size();
        std::vector<float> pan(n, 0.0f);
        std::vector<float> prevPan(n, 0.0f);
        std::vector<float> maxPan(n, 0.85f);
        std::vector<float> anchor(n, 0.2f);
        std::vector<float> weight(n, 1.0f);

        size_t selfIdx = n;
        std::vector<size_t> pannableIndices;

        for (size_t i = 0; i < n; ++i)
        {
            if (tracks[i].instanceId == selfId)
                selfIdx = i;

            const auto& profile = getRoleProfile(tracks[i].role);
            if (tracks[i].role == InstrumentRole::MasterBus)
            {
                maxPan[i] = 0.0f;
                anchor[i] = 2.0f;
                weight[i] = 0.0f;
                pan[i] = 0.0f;
                continue;
            }

            const bool isStaticCenterRole = settings.staticStageLockEnabled &&
                (tracks[i].role == InstrumentRole::Sub808 ||
                 tracks[i].role == InstrumentRole::Kick ||
                 tracks[i].role == InstrumentRole::BassReese ||
                 tracks[i].role == InstrumentRole::VocalLead ||
                 tracks[i].role == InstrumentRole::DrumLoop ||
                 tracks[i].role == InstrumentRole::DrumBus ||
                 tracks[i].role == InstrumentRole::BassBus ||
                 tracks[i].role == InstrumentRole::VocalBus);

            if (isStaticCenterRole)
            {
                maxPan[i] = 0.0f;
                anchor[i] = 2.0f;
                pan[i] = 0.0f;
                prevPan[i] = 0.0f;
                weight[i] = tracks[i].isActive ? std::clamp(std::sqrt(std::max(tracks[i].rmsLinear, 0.005f)) * 2.2f, 0.25f, 1.4f) : 0.30f;
                continue;
            }

            maxPan[i] = effectiveMaxPanForTrack(tracks[i], settings.spread, genreCfg.spreadBias);
            if (tracks[i].role == InstrumentRole::SnareClap)
            {
                int snareCount = 0;
                for (const auto& tr : tracks)
                    if (tr.role == InstrumentRole::SnareClap && tr.isActive)
                        ++snareCount;
                maxPan[i] = std::min(maxPan[i], (snareCount <= 1) ? 0.08f : 0.22f);
            }
            anchor[i] = profile.centerAnchor * (0.25f + 1.25f * settings.centerAnchor) * genreCfg.centerLockBias;

            const float rmsW = std::clamp(std::sqrt(std::max(tracks[i].rmsLinear, 0.005f)) * 2.2f, 0.25f, 1.4f);
            weight[i] = tracks[i].isActive ? rmsW : 0.30f;
            prevPan[i] = tracks[i].currentPan;

            if (tracks[i].isLocked)
                pan[i] = std::clamp(tracks[i].currentPan, -1.0f, 1.0f);
            else if (profile.centerAnchor < 0.55f)
                pannableIndices.push_back(i);
            else
                pan[i] = 0.0f;
        }

        // v50.0 Co-occurrence weighting helper (1.0 when real-time or matrix not provided)
        auto getCoOcc = [&](size_t a, size_t b) noexcept -> float {
            if (a == b) return 1.0f;
            if (settings.coOccurrenceMatrix.size() == n * n)
                return std::clamp(settings.coOccurrenceMatrix[a * n + b], 0.0f, 1.0f);
            return 1.0f;
        };

        // v50.0 Stereo Double-Tracked Twin Pair Detection + Bus-Hierarchy Detection
        struct TwinNameInfo
        {
            std::string baseName;
            int sideHint = 0; // -1 = Left/1, +1 = Right/2, 0 = none
        };
        auto parseTwinName = [](const std::string& raw) -> TwinNameInfo {
            TwinNameInfo info;
            std::string s;
            s.reserve(raw.size());
            for (unsigned char c : raw)
                s.push_back(static_cast<char>(std::tolower(c)));
            while (!s.empty() && (s.back() == ' ' || s.back() == '_' || s.back() == '-'))
                s.pop_back();
            auto stripSuf = [&](const char* suf, int hint) -> bool {
                const size_t len = std::strlen(suf);
                if (s.size() > len + 1 && s.compare(s.size() - len, len, suf) == 0)
                {
                    info.baseName = s.substr(0, s.size() - len);
                    while (!info.baseName.empty() &&
                           (info.baseName.back() == ' ' || info.baseName.back() == '_' || info.baseName.back() == '-'))
                        info.baseName.pop_back();
                    info.sideHint = hint;
                    return info.baseName.size() >= 2;
                }
                return false;
            };
            if (stripSuf("_left", -1) || stripSuf(" left", -1) || stripSuf("-left", -1) ||
                stripSuf("_l", -1) || stripSuf(" l", -1) || stripSuf("-l", -1) || stripSuf(".l", -1) ||
                stripSuf(" 1", -1) || stripSuf("_1", -1))
                return info;
            if (stripSuf("_right", 1) || stripSuf(" right", 1) || stripSuf("-right", 1) ||
                stripSuf("_r", 1) || stripSuf(" r", 1) || stripSuf("-r", 1) || stripSuf(".r", 1) ||
                stripSuf(" 2", 1) || stripSuf("_2", 1))
                return info;
            info.baseName = s;
            return info;
        };

        std::vector<TwinNameInfo> twinNames(n);
        std::array<bool, static_cast<size_t>(StemGroup::Master)> hasActiveBusForGroup {};
        for (size_t i = 0; i < n; ++i)
        {
            twinNames[i] = parseTwinName(tracks[i].trackName);
            if (settings.busHierarchyAware && tracks[i].isActive && isGroupBusRole(tracks[i].role))
            {
                const int gi = static_cast<int>(getRoleProfile(tracks[i].role).stemGroup);
                if (gi >= 0 && gi < static_cast<int>(StemGroup::Master))
                    hasActiveBusForGroup[static_cast<size_t>(gi)] = true;
            }
        }

        // 1. MULTI-TRACK STEREO PANNING OPTIMIZATION (v25.1: One-Left / One-Right Principle + Overlap Exception)
        std::vector<uint8_t> hasEnergy(n, 0);
        for (size_t i = 0; i < n; ++i)
        {
            float eSum = 0.0f;
            for (int k = 0; k < kNumFreqBands; ++k)
                eSum += std::abs(tracks[i].bandEnergies[static_cast<size_t>(k)]);
            hasEnergy[i] = (eSum > 1e-5f) ? 1 : 0;
        }

        std::vector<float> masking(n * n, 0.0f);
        std::vector<float> rawOverlapMat(n * n, 0.0f);
        for (size_t i = 0; i < n; ++i)
        {
            if (tracks[i].role == InstrumentRole::MasterBus)
                continue;
            const bool eA = (hasEnergy[i] != 0);
            for (size_t j = i + 1; j < n; ++j)
            {
                if (tracks[j].role == InstrumentRole::MasterBus)
                    continue;
                const float rawOv = (eA && hasEnergy[j] != 0)
                    ? computeSpectralOverlap(tracks[i].bandEnergies, tracks[j].bandEnergies)
                    : 0.0f;
                rawOverlapMat[i * n + j] = rawOv;
                rawOverlapMat[j * n + i] = rawOv;

                const float cOcc = getCoOcc(i, j);
                float overlap = rawOv;
                if (cOcc > 0.08f && tracks[i].role == tracks[j].role && getRoleProfile(tracks[i].role).centerAnchor < 0.55f)
                    overlap = std::min(1.0f, overlap + 0.28f);
                overlap *= cOcc;

                masking[i * n + j] = overlap;
                masking[j * n + i] = overlap;
            }
        }

        std::vector<size_t> twinPartner(n, n);
        if (settings.stereoTwinPairMirror)
        {
            for (size_t i = 0; i < n; ++i)
            {
                if (twinPartner[i] < n || !tracks[i].isActive || tracks[i].isLocked)
                    continue;
                const auto& rpA = getRoleProfile(tracks[i].role);
                if (rpA.centerAnchor >= 0.55f || isGroupBusRole(tracks[i].role))
                    continue;
                for (size_t j = i + 1; j < n; ++j)
                {
                    if (twinPartner[j] < n || !tracks[j].isActive || tracks[j].isLocked)
                        continue;
                    const auto& rpB = getRoleProfile(tracks[j].role);
                    if (rpB.centerAnchor >= 0.55f || isGroupBusRole(tracks[j].role) || rpA.stemGroup != rpB.stemGroup)
                        continue;
                    if (getCoOcc(i, j) < 0.25f)
                        continue;

                    const bool nameMatch = (twinNames[i].sideHint * twinNames[j].sideHint == -1)
                                        && (twinNames[i].baseName == twinNames[j].baseName);
                    const bool spectralTwin = (tracks[i].role == tracks[j].role)
                                           && (tracks[i].role == InstrumentRole::Guitar ||
                                               tracks[i].role == InstrumentRole::ElectricGuitar ||
                                               tracks[i].role == InstrumentRole::AcousticGuitar ||
                                               tracks[i].role == InstrumentRole::SupersawChords ||
                                               tracks[i].role == InstrumentRole::BackingVocals ||
                                               tracks[i].role == InstrumentRole::PianoKeys)
                                           && rawOverlapMat[i * n + j] >= 0.90f
                                           && std::abs(tracks[i].centroidNorm - tracks[j].centroidNorm) < 0.06f
                                           && std::abs(tracks[i].rmsDb - tracks[j].rmsDb) < 3.5f;
                    if (nameMatch || spectralTwin)
                    {
                        twinPartner[i] = j;
                        twinPartner[j] = i;
                        break;
                    }
                }
            }
        }

        std::sort(pannableIndices.begin(), pannableIndices.end(),
                  [&](size_t a, size_t b) {
                      const int binA = static_cast<int>(std::round(tracks[a].centroidNorm * 20.0f));
                      const int binB = static_cast<int>(std::round(tracks[b].centroidNorm * 20.0f));
                      if (binA != binB)
                          return binA < binB;
                      return tracks[a].instanceId < tracks[b].instanceId;
                  });

        int leftCount = 0;
        int rightCount = 0;
        std::vector<size_t> leftAssigned;
        std::vector<size_t> rightAssigned;

        auto maxOverlapWithSide = [&](size_t idx, const std::vector<size_t>& sideList) -> float {
            float mx = 0.0f;
            for (size_t other : sideList)
                mx = std::max(mx, masking[idx * n + other]);
            return mx;
        };

        for (size_t rank = 0; rank < pannableIndices.size(); ++rank)
        {
            const size_t idx = pannableIndices[rank];
            const float ovLeft = maxOverlapWithSide(idx, leftAssigned);
            const float ovRight = maxOverlapWithSide(idx, rightAssigned);

            // One-Left / One-Right principle: alternate sides evenly
            bool pickLeft = (leftCount <= rightCount);

            // Exception: if two instruments can overlap on that side, push to the cleaner opposite side
            const float chosenOv = pickLeft ? ovLeft : ovRight;
            const float otherOv  = pickLeft ? ovRight : ovLeft;
            if (chosenOv > 0.42f && (otherOv + 0.04f) < chosenOv)
                pickLeft = !pickLeft;

            const float sign = pickLeft ? -1.0f : 1.0f;
            const size_t sideRank = static_cast<size_t>(pickLeft ? leftCount : rightCount);
            const float baseSpread = std::min(maxPan[idx], 0.38f + 0.14f * static_cast<float>(sideRank));

            // Keep settled pan only if it doesn't collide heavily on the same side
            const float prevSideOv = (prevPan[idx] < 0.0f) ? ovLeft : ovRight;
            if (settings.forceReoptimize || std::abs(prevPan[idx]) < 0.04f || prevSideOv > 0.48f)
                pan[idx] = sign * baseSpread;
            else
                pan[idx] = std::clamp(prevPan[idx], -maxPan[idx], maxPan[idx]);

            if (pan[idx] < 0.0f)
            {
                ++leftCount;
                leftAssigned.push_back(idx);
            }
            else
            {
                ++rightCount;
                rightAssigned.push_back(idx);
            }
        }

        constexpr int kIterations = 40;
        constexpr float kStep = 0.08f;
        constexpr float kSigmaSq = 0.34f * 0.34f;
        constexpr float kBalanceLambda = 0.55f;
        const float kHysteresisLambda = settings.forceReoptimize
            ? 0.02f
            : (settings.staticStageLockEnabled ? 0.65f : 0.14f);

        std::vector<float> grad(n, 0.0f);
        for (int iter = 0; iter < kIterations; ++iter)
        {
            float lrSum = 0.0f, wSum = 1e-6f;
            for (size_t i = 0; i < n; ++i)
            {
                lrSum += weight[i] * pan[i];
                wSum += weight[i];
            }
            const float lrMean = lrSum / wSum;

            std::fill(grad.begin(), grad.end(), 0.0f);
            for (size_t i = 0; i < n; ++i)
            {
                if (tracks[i].isLocked || tracks[i].role == InstrumentRole::MasterBus)
                    continue;

                float g = 1.6f * anchor[i] * pan[i]
                        + 2.0f * kBalanceLambda * weight[i] * lrMean
                        + 2.0f * kHysteresisLambda * (pan[i] - prevPan[i]);

                for (size_t j = 0; j < n; ++j)
                {
                    if (i == j || tracks[j].role == InstrumentRole::MasterBus)
                        continue;
                    const float m = masking[i * n + j];
                    if (m < 0.05f)
                        continue;

                    float diff = pan[i] - pan[j];
                    if (std::abs(diff) < 1e-3f)
                        diff = (tracks[i].instanceId < tracks[j].instanceId) ? -0.01f : 0.01f;

                    const float gauss = std::exp(-(diff * diff) / (2.0f * kSigmaSq));
                    g += -2.2f * m * weight[i] * weight[j] * (diff / kSigmaSq) * gauss;
                }
                grad[i] = g;
            }

            for (size_t i = 0; i < n; ++i)
            {
                if (!tracks[i].isLocked && tracks[i].role != InstrumentRole::MasterBus)
                    pan[i] = std::clamp(pan[i] - kStep * grad[i], -maxPan[i], maxPan[i]);
            }
        }

        // v50.0 Stereo Double-Tracked Twin Mirroring (symmetric L/R panorama + matched spread)
        if (settings.stereoTwinPairMirror)
        {
            for (size_t i = 0; i < n; ++i)
            {
                const size_t j = twinPartner[i];
                if (j >= n || j <= i || tracks[i].isLocked || tracks[j].isLocked)
                    continue;
                const float capMag = std::min(maxPan[i], maxPan[j]);
                if (capMag < 0.15f)
                    continue;
                const float mag = std::clamp(0.5f * (std::abs(pan[i]) + std::abs(pan[j])),
                                             std::min(0.42f, capMag), capMag);
                float signI = (pan[i] < 0.0f) ? -1.0f : 1.0f;
                if (twinNames[i].sideHint != 0 && twinNames[j].sideHint != 0 &&
                    twinNames[i].sideHint * twinNames[j].sideHint == -1)
                {
                    signI = (twinNames[i].sideHint < 0) ? -1.0f : 1.0f;
                }
                else if (pan[i] * pan[j] > 0.0f)
                {
                    signI = ((i + j) % 2 == 0) ? -1.0f : 1.0f;
                }
                pan[i] = signI * mag;
                pan[j] = -signI * mag;
            }
        }

        // v20.0 Static Studio Stage Deadband: once an instrument settles into its L/R slot, never drift or swim!
        if (settings.staticStageLockEnabled && !settings.forceReoptimize)
        {
            for (size_t i = 0; i < n; ++i)
            {
                if (tracks[i].role == InstrumentRole::MasterBus || maxPan[i] <= 0.001f)
                    continue;
                if (std::abs(prevPan[i]) >= 0.05f && std::abs(pan[i] - prevPan[i]) < 0.14f)
                    pan[i] = std::clamp(prevPan[i], -maxPan[i], maxPan[i]);
            }
        }

        float lrSum = 0.0f, wSum = 1e-6f, residualMask = 0.0f;
        int pairCount = 0;
        std::array<float, kNumFreqBands> mixAvgBands {};
        float mixBandWeight = 1e-6f;

        for (size_t i = 0; i < n; ++i)
        {
            if (tracks[i].role == InstrumentRole::MasterBus)
                continue;
            lrSum += weight[i] * pan[i];
            wSum += weight[i];
            if (tracks[i].isActive)
            {
                for (int b = 0; b < kNumFreqBands; ++b)
                    mixAvgBands[static_cast<size_t>(b)] += tracks[i].bandEnergies[static_cast<size_t>(b)] * weight[i];
                mixBandWeight += weight[i];
            }
            for (size_t j = i + 1; j < n; ++j)
            {
                if (tracks[j].role == InstrumentRole::MasterBus)
                    continue;
                const float diff = pan[i] - pan[j];
                const float gauss = std::exp(-(diff * diff) / (2.0f * kSigmaSq));
                residualMask += masking[i * n + j] * gauss;
                ++pairCount;
            }
        }
        for (int b = 0; b < kNumFreqBands; ++b)
            mixAvgBands[static_cast<size_t>(b)] /= mixBandWeight;

        out.mixLRBalance = std::clamp(lrSum / wSum, -1.0f, 1.0f);
        out.maskingScore = (pairCount > 0) ? std::clamp(residualMask / static_cast<float>(pairCount), 0.0f, 1.0f) : 0.0f;
        out.allTargetPans = pan;

        // Aggregate per-Stem-Group live energy (Drums, Bass, Synths, Vocals, FX)
        out.stemGroupLevels.fill(0.0f);
        for (const auto& t : tracks)
        {
            if (!t.isActive || t.role == InstrumentRole::MasterBus)
                continue;
            const int gIdx = static_cast<int>(getRoleProfile(t.role).stemGroup);
            if (gIdx >= 0 && gIdx < 5)
                out.stemGroupLevels[static_cast<size_t>(gIdx)] = std::clamp(
                    out.stemGroupLevels[static_cast<size_t>(gIdx)] + t.rmsLinear * 2.2f, 0.0f, 1.0f);
        }

        // 8. AI MIX DOCTOR LIVE DIAGNOSTICS (aware of active fixes!)
        buildMixDoctorAlerts(tracks, settings, out);

        if (selfIdx >= n)
            return out;

        const auto& self = tracks[selfIdx];
        const auto& selfProf = getRoleProfile(self.role);
        out.recommendedPan = pan[selfIdx];

        // v54.0: Phrase-Aware Dynamic Counter-Panning for non-anchor melodic layers
        if (!settings.staticStageLockEnabled && self.isActive &&
            !isDrumAnchorRole(self.role) && !isBassFamilyRole(self.role) && !isLeadFocusRole(self.role) &&
            std::abs(out.recommendedPan) > 0.12f)
        {
            int activeMelodicPeers = 0;
            bool sameSideCollision = false;
            for (size_t j = 0; j < n; ++j)
            {
                if (j == selfIdx || !tracks[j].isActive || tracks[j].role == InstrumentRole::MasterBus)
                    continue;
                if (isMelodicHeroCandidate(tracks[j].role) && tracks[j].rmsDb > -48.0f)
                {
                    ++activeMelodicPeers;
                    if (pan[j] * out.recommendedPan > 0.08f && std::abs(pan[j] - out.recommendedPan) < 0.25f)
                        sameSideCollision = true;
                }
            }
            if (sameSideCollision)
            {
                const float pushSign = (out.recommendedPan >= 0.0f) ? 1.0f : -1.0f;
                out.recommendedPan = std::clamp(out.recommendedPan + pushSign * 0.14f * settings.spread, -0.95f, 0.95f);
            }
            else if (activeMelodicPeers == 0)
            {
                // Intimate solo phrase: gently draw slightly inward so sparse sections feel cohesive
                out.recommendedPan *= 0.88f;
            }
        }

        // 2. CROSS-CHANNEL UNMASKING EQ + REFERENCE TRACK TONAL MATCHING
        const float unmaskScale = std::clamp(settings.unmaskAmount * genreCfg.unmaskBias, 0.0f, 1.5f);
        out.unmaskBandGainsDb.fill(0.0f);
        out.unmask24Db.fill(0.0f);
        out.surgicalUnmaskDipDb = { 0.0f, 0.0f, 0.0f };

        if (unmaskScale > 0.01f && self.role != InstrumentRole::MasterBus)
        {
            const auto ruleBindsPair = [&tracks, n](const TrackMaskingRule& rule, size_t priority, size_t yielding) {
                if (rule.priorityTrackId == tracks[priority].instanceId
                    && rule.yieldingTrackId == tracks[yielding].instanceId)
                    return true;
                size_t priorityNameMatches = 0;
                size_t yieldingNameMatches = 0;
                size_t priorityIndex = n;
                size_t yieldingIndex = n;
                for (size_t candidate = 0; candidate < n; ++candidate)
                {
                    if (tracks[candidate].trackName == rule.priorityTrackName)
                    {
                        ++priorityNameMatches;
                        priorityIndex = candidate;
                    }
                    if (tracks[candidate].trackName == rule.yieldingTrackName)
                    {
                        ++yieldingNameMatches;
                        yieldingIndex = candidate;
                    }
                }
                return priorityNameMatches == 1 && yieldingNameMatches == 1
                    && priorityIndex == priority && yieldingIndex == yielding;
            };
            for (size_t j = 0; j < n; ++j)
            {
                if (j == selfIdx || !tracks[j].isActive || tracks[j].role == InstrumentRole::MasterBus)
                    continue;

                const TrackMaskingRule* pairRule = nullptr;
                bool selfKeptClear = false;
                for (const auto& rule : settings.trackMaskingRules)
                {
                    if (!isValidTrackMaskingRule(rule))
                        continue;
                    if (pairRule == nullptr && ruleBindsPair(rule, j, selfIdx))
                        pairRule = &rule;
                    else if (ruleBindsPair(rule, selfIdx, j))
                        selfKeptClear = true;
                }

                const int selfPri = effectiveTrackPriority(self);
                const int otherPri = effectiveTrackPriority(tracks[j]);
                const bool otherWins = (otherPri > selfPri) ||
                                       (otherPri == selfPri && tracks[j].instanceId < self.instanceId && selfPri <= 6);
                // A user rule naming this track as the one to keep clear overrides the default priority order.
                if ((!otherWins || selfKeptClear) && pairRule == nullptr)
                    continue;
                const float cOcc = getCoOcc(selfIdx, j);
                if (cOcc < 0.08f)
                    continue;

                const float panDist = std::abs(pan[selfIdx] - pan[j]);
                const float groupScale = settings.groupAwareMasking
                    ? intraGroupMaskingScale(self.role, tracks[j].role, settings.intraGroupMaskingRelief)
                    : 1.0f;
                const float spatialProx = (0.35f + 0.65f * std::exp(-(panDist * panDist) / (2.0f * 0.55f * 0.55f))) * cOcc * groupScale;
                const float priWeight = std::clamp(0.45f + 0.12f * static_cast<float>(otherPri - selfPri), 0.35f, 1.2f);
                const float maxCutDb = settings.naturalUnmaskEnabled ? -3.2f : -6.0f;
                const float cutSlope = settings.naturalUnmaskEnabled ? -3.8f : -5.5f;
                static constexpr std::array<float, kNumFreqBands> kMixBandCenterHz = {
                    40.0f, 126.0f, 316.0f, 775.0f, 1732.0f, 4243.0f, 10954.0f, 15492.0f
                };

                for (int b = 0; b < kNumFreqBands; ++b)
                {
                    if (pairRule != nullptr
                        && (kMixBandCenterHz[static_cast<size_t>(b)] < pairRule->minFrequencyHz
                            || kMixBandCenterHz[static_cast<size_t>(b)] > pairRule->maxFrequencyHz))
                        continue;
                    const float selfE = self.bandEnergies[static_cast<size_t>(b)];
                    const float otherE = tracks[j].bandEnergies[static_cast<size_t>(b)];
                    const float clash = std::sqrt(std::max(0.0f, selfE * otherE));
                    if (clash > 0.08f)
                    {
                        const float dipDb = cutSlope * unmaskScale * priWeight * spatialProx * (clash - 0.06f);
                        const float pairCutLimitDb = pairRule != nullptr
                            ? std::clamp(pairRule->maxCutDb, 0.5f, 6.0f)
                            : -maxCutDb;
                        out.unmaskBandGainsDb[static_cast<size_t>(b)] = std::min(
                            out.unmaskBandGainsDb[static_cast<size_t>(b)],
                            std::clamp(dipDb, -pairCutLimitDb, 0.0f));
                    }
                }

                // v42.0: 24-Band (1/3-Octave) Surgical Dynamic Spectral Unmasking
                const float surgMaxCutDb = settings.naturalUnmaskEnabled ? -4.0f : -5.5f;
                std::array<float, kNumBands24> pairOverlap24 {};
                if (settings.concurrentBandOverlap.size() == n * n)
                {
                    pairOverlap24 = settings.concurrentBandOverlap[selfIdx * n + j];
                }
                else
                {
                    for (int b24 = 0; b24 < kNumBands24; ++b24)
                    {
                        const size_t band = static_cast<size_t>(b24);
                        pairOverlap24[band] = std::sqrt(std::max(
                            0.0f, self.bands24[band] * tracks[j].bands24[band]));
                    }
                }
                const auto songKey = estimateSongKeyConsensus(tracks);
                const auto upwardSpread24 = applyUpwardMaskingSpread(pairOverlap24);
                for (int b24 = 0; b24 < kNumBands24; ++b24)
                {
                    const float centerHz = kBand24CenterHz[static_cast<size_t>(b24)];
                    if (pairRule != nullptr
                        && (centerHz < pairRule->minFrequencyHz || centerHz > pairRule->maxFrequencyHz))
                        continue;

                    const float baseClash = spreadMaskingOverlap(pairOverlap24, static_cast<size_t>(b24));
                    const float clash24 = std::max(baseClash, upwardSpread24[static_cast<size_t>(b24)] * 0.72f);
                    if (clash24 > 0.035f)
                    {
                        float dip24 = -10.5f * unmaskScale * priWeight * spatialProx * (clash24 - 0.025f);
                        if (self.fundamentalHz >= 32.0f)
                        {
                            if (std::abs(centerHz - self.fundamentalHz) < self.fundamentalHz * 0.16f)
                                dip24 = std::max(dip24, -1.0f);
                        }
                        if (pairRule == nullptr && songKey.valid && isHarmonicProtectedHz(centerHz, songKey))
                            dip24 *= 0.78f;
                        const float pairCutLimitDb = pairRule != nullptr
                            ? std::clamp(pairRule->maxCutDb, 0.5f, 6.0f)
                            : -surgMaxCutDb;
                        out.unmask24Db[static_cast<size_t>(b24)] = std::min(
                            out.unmask24Db[static_cast<size_t>(b24)],
                            std::clamp(dip24, -pairCutLimitDb, 0.0f));
                    }
                }

                // Multi-Harmonic Key-Locked Dynamic EQ: carve 2*f0 and 3*f0 overtones of higher-priority melodic/vocal tracks
                if (pairRule == nullptr && tracks[j].fundamentalHz >= 32.0f && tracks[j].fundamentalHz <= 2500.0f
                    && !isDrumAnchorRole(tracks[j].role) && !isDrumAnchorRole(self.role))
                {
                    const auto carveHarmonic = [&](float harmHz, float maxDipDb) {
                        if (harmHz < 50.0f || harmHz > 14000.0f) return;
                        int bestB = -1;
                        float bestD = 1.0e9f;
                        for (int b24 = 2; b24 < kNumBands24 - 1; ++b24)
                        {
                            const float d = std::abs(std::log2(kBand24CenterHz[static_cast<size_t>(b24)] / harmHz));
                            if (d < bestD) { bestD = d; bestB = b24; }
                        }
                        if (bestB >= 0 && bestD < 0.28f && self.bands24[static_cast<size_t>(bestB)] > 0.025f)
                        {
                            const float scaledDip = maxDipDb * unmaskScale * spatialProx;
                            out.unmask24Db[static_cast<size_t>(bestB)] = std::min(
                                out.unmask24Db[static_cast<size_t>(bestB)],
                                std::clamp(scaledDip, -2.5f, 0.0f));
                        }
                    };
                    carveHarmonic(tracks[j].fundamentalHz * 2.0f, -1.1f);
                    carveHarmonic(tracks[j].fundamentalHz * 3.0f, -0.7f);
                }
            }

            // Key-Aware Fundamental Protection on 1/3-octave unmask24Db: preserve musical root body
            if (self.fundamentalHz >= 32.0f)
            {
                int fundBand24 = 0;
                float bestDist = 1.0e9f;
                for (int b24 = 0; b24 < kNumBands24; ++b24)
                {
                    const float dist = std::abs(std::log2(kBand24CenterHz[static_cast<size_t>(b24)] / self.fundamentalHz));
                    if (dist < bestDist)
                    {
                        bestDist = dist;
                        fundBand24 = b24;
                    }
                }
                out.unmask24Db[static_cast<size_t>(fundBand24)] = std::max(
                    out.unmask24Db[static_cast<size_t>(fundBand24)], -1.5f);
            }

            // Pick top 3 distinct 1/3-octave surgical notches (separated by >= 2 bands)
            std::array<int, 3> pickedBands { -1, -1, -1 };
            for (int slot = 0; slot < 3; ++slot)
            {
                int bestBand = -1;
                float deepestDb = -0.15f;
                for (int b24 = 2; b24 < kNumBands24 - 1; ++b24)
                {
                    bool tooClose = false;
                    for (int prev = 0; prev < slot; ++prev)
                        if (pickedBands[static_cast<size_t>(prev)] >= 0 &&
                            std::abs(b24 - pickedBands[static_cast<size_t>(prev)]) < 2)
                            tooClose = true;
                    if (tooClose)
                        continue;

                    const float d = out.unmask24Db[static_cast<size_t>(b24)];
                    if (d < deepestDb)
                    {
                        deepestDb = d;
                        bestBand = b24;
                    }
                }
                if (bestBand >= 0)
                {
                    pickedBands[static_cast<size_t>(slot)] = bestBand;
                    out.surgicalUnmaskFreqHz[static_cast<size_t>(slot)] = kBand24CenterHz[static_cast<size_t>(bestBand)];
                    out.surgicalUnmaskDipDb[static_cast<size_t>(slot)]  = deepestDb;
                }
            }
        }

        // Reference Track Tonal Tilt (-2.5 .. +2.5 dB toward loaded reference song!)
        std::array<float, 4> refTilt4Db {};
        if (settings.hasReferenceTarget)
        {
            auto bandDiffDb = [&](int b0, int b1) -> float {
                const float curE = 0.5f * (mixAvgBands[static_cast<size_t>(b0)] + mixAvgBands[static_cast<size_t>(b1)]);
                const float refE = 0.5f * (settings.refBands[static_cast<size_t>(b0)] + settings.refBands[static_cast<size_t>(b1)]);
                return std::clamp((refE - curE) * 14.0f, -2.5f, 2.5f);
            };
            refTilt4Db[0] = bandDiffDb(0, 1);
            refTilt4Db[1] = std::clamp((settings.refBands[2] - mixAvgBands[2]) * 14.0f, -2.5f, 2.5f);
            refTilt4Db[2] = bandDiffDb(3, 4);
            refTilt4Db[3] = bandDiffDb(5, 6);
        }

        out.unmaskEq4Db[0] = std::clamp(std::min(out.unmaskBandGainsDb[0], out.unmaskBandGainsDb[1]) + refTilt4Db[0], -6.0f, 3.0f);
        out.unmaskEq4Db[1] = std::clamp(out.unmaskBandGainsDb[2] + refTilt4Db[1], -6.0f, 3.0f);
        out.unmaskEq4Db[2] = std::clamp(std::min(out.unmaskBandGainsDb[3], out.unmaskBandGainsDb[4]) + refTilt4Db[2], -6.0f, 3.0f);
        out.unmaskEq4Db[3] = std::clamp(std::min(out.unmaskBandGainsDb[5], out.unmaskBandGainsDb[6]) + refTilt4Db[3], -6.0f, 3.0f);

        // Key-Aware EQ Protection: never over-cut the band holding this track's musical root note!
        if (self.fundamentalHz >= 32.0f)
        {
            const int rootEqBand = (self.fundamentalHz < 220.0f) ? 0
                                 : (self.fundamentalHz < 650.0f) ? 1
                                 : (self.fundamentalHz < 3000.0f) ? 2 : 3;
            out.unmaskEq4Db[static_cast<size_t>(rootEqBand)] = std::max(
                out.unmaskEq4Db[static_cast<size_t>(rootEqBand)], -1.2f);
        }

        // 3. AI RESONANCE TAMER / DE-HARSH
        out.resonanceFreqHz = std::clamp(self.resonanceFreqHz, 200.0f, 6500.0f);
        out.resonanceDipDb = (self.isActive && settings.deHarshAmount > 0.01f)
            ? std::clamp(-5.0f * self.resonanceSeverity * settings.deHarshAmount, -5.0f, 0.0f)
            : 0.0f;

        // 4. AI MID/SIDE WIDTH + CLUB PHASE GUARD (+ Section & Ref Width modulation)
        float width = 1.0f;
        if (self.role != InstrumentRole::MasterBus)
        {
            const float refMatchW = std::clamp(settings.refMatchAmount, 0.0f, 1.0f);
            const float rawRefWidthMult = settings.hasReferenceTarget
                ? std::clamp(0.85f + 0.35f * settings.refStereoWidth, 0.8f, 1.25f)
                : 1.0f;
            const float refWidthMult = 1.0f + refMatchW * (rawRefWidthMult - 1.0f);
            const float rawTargetWidth = 1.0f + (selfProf.targetWidth - 1.0f) * settings.widthAmount * genreCfg.widthBias * sectionWidthBoost * refWidthMult;
            width = std::clamp(rawTargetWidth, 0.0f, 1.75f);

            // v26.1: Automatically widen narrow tracks in open space or shorten wide tracks in crowded/panned slots
            if (settings.autoWidthFitEnabled && self.isActive)
            {
                const bool isCenterAnchor = (self.role == InstrumentRole::Kick ||
                                             self.role == InstrumentRole::Sub808 ||
                                             self.role == InstrumentRole::DrumLoop ||
                                             self.role == InstrumentRole::VocalLead);
                float stereoCrowd = 0.0f;
                for (size_t j = 0; j < n; ++j)
                {
                    if (j == selfIdx || !tracks[j].isActive || tracks[j].role == InstrumentRole::MasterBus)
                        continue;
                    const bool otherWide = (tracks[j].stereoCorrelation < 0.65f) || (getRoleProfile(tracks[j].role).targetWidth > 1.12f);
                    if (otherWide && masking[selfIdx * n + j] > 0.34f)
                        stereoCrowd += (masking[selfIdx * n + j] - 0.30f);
                }
                stereoCrowd = std::clamp(stereoCrowd, 0.0f, 1.0f);

                if (stereoCrowd > 0.25f)
                {
                    // Shorten stereo width when competing wide tracks overlap
                    const float shortenScale = 1.0f - std::clamp(stereoCrowd * 0.42f, 0.0f, 0.42f);
                    width *= shortenScale;
                }
                else if (!isCenterAnchor && self.stereoCorrelation > 0.72f && stereoCrowd < 0.18f)
                {
                    // Widen narrow stereo tracks when the stereo field has room
                    const float widenScale = 1.0f + std::clamp((self.stereoCorrelation - 0.70f) * 0.85f, 0.0f, 0.28f);
                    width *= widenScale;
                }

                // Focus wide hard-panned L/R instruments slightly tighter so they don't smear across the center
                if (!isCenterAnchor && self.stereoCorrelation < 0.72f && std::abs(out.recommendedPan) > 0.42f)
                    width *= 0.88f;
            }
        }

        if (settings.phaseGuardEnabled && self.isActive)
        {
            const float lowMidCorr = std::min(self.band3Corr[0], self.band3Corr[1]);
            if (self.stereoCorrelation < 0.08f)
            {
                const float severity = std::clamp((0.08f - self.stereoCorrelation) / 0.65f, 0.0f, 1.0f);
                width = std::min(width, 1.0f - 0.72f * severity);
                out.phaseGuardTriggered = true;
            }
            else if (lowMidCorr < 0.08f && self.band3Corr[2] >= 0.12f)
            {
                // v52.0: 3-Band Phase Guard — tame phasey lows/mids (<2 kHz) while keeping >2 kHz air wide
                const float lmSev = std::clamp((0.08f - lowMidCorr) / 0.65f, 0.0f, 1.0f);
                width = std::min(width, 1.0f - 0.50f * lmSev);
                out.phaseGuardTriggered = true;
            }
        }
        out.recommendedWidth = std::clamp(width, 0.0f, 1.75f);

        // 5. AI 3D FRONT-TO-BACK DEPTH PLACEMENT (+ Section modulation)
        if (self.role != InstrumentRole::MasterBus)
        {
            float crowdPush = 0.0f;
            if (selfProf.priority <= 6)
            {
                for (size_t j = 0; j < n; ++j)
                {
                    if (j != selfIdx && tracks[j].role != InstrumentRole::MasterBus && getRoleProfile(tracks[j].role).priority >= 8)
                        crowdPush = std::max(crowdPush, 0.18f * masking[selfIdx * n + j]);
                }
            }
            out.recommendedDepth = std::clamp((selfProf.targetDepth + crowdPush) * settings.depthAmount * genreCfg.depthBias * sectionDepthBoost,
                                              0.0f, 1.0f);
        }

        // 6. AI ROLE-ADAPTIVE TRANSIENT SHAPER & HARMONIC SATURATION (v30.9: crest & harshness-safe)
        float rawTransient = std::clamp(selfProf.transientBias * settings.transientAmount * sectionPunchBoost, -1.0f, 1.0f);
        if (rawTransient > 0.0f && self.dynamicRangePlr > 13.0f)
            rawTransient *= std::clamp(1.0f - (self.dynamicRangePlr - 13.0f) * 0.14f, 0.25f, 1.0f);
        // v67.0: Time-domain transient-vs-sustain separation for overlapping midrange tracks
        if (self.role != InstrumentRole::MasterBus && self.role != InstrumentRole::Kick && self.isActive)
        {
            float maxPunchyDiff = 0.0f;
            float maxSoftDiff = 0.0f;
            for (size_t j = 0; j < n; ++j)
            {
                if (j == selfIdx || !tracks[j].isActive || tracks[j].role == InstrumentRole::MasterBus)
                    continue;
                if (masking[selfIdx * n + j] > 0.35f)
                {
                    maxPunchyDiff = std::max(maxPunchyDiff, tracks[j].transientRatio - self.transientRatio);
                    maxSoftDiff   = std::max(maxSoftDiff,   self.transientRatio - tracks[j].transientRatio);
                }
            }
            if (maxPunchyDiff > 0.12f && self.transientRatio < 0.35f)
                rawTransient = std::clamp(rawTransient - 0.10f, -1.0f, 1.0f);
            else if (maxSoftDiff > 0.15f)
                rawTransient = std::clamp(rawTransient + 0.08f, -1.0f, 1.0f);
        }
        out.transientDrive = rawTransient;

        float rawSat = std::clamp(settings.saturationAmount * (out.detectedSection == MixSection::Drop ? 1.15f : 1.0f), 0.0f, 1.0f);
        if (settings.proCleanMixEnabled)
        {
            const float satPlrScale = std::clamp((self.dynamicRangePlr - 3.5f) / 4.5f, 0.35f, 1.0f);
            const float satHarshScale = std::clamp(1.0f - (self.bandEnergies[5] - 0.22f) * 3.0f, 0.40f, 1.0f);
            rawSat *= satPlrScale * satHarshScale;
        }
        out.saturationDrive = rawSat;
        out.saturationStyle = static_cast<int>(selfProf.saturationStyle);

        // 7. AI AUTO-GAIN STAGING + ZERO-ROUTING SIDECHAIN
        if (settings.autoGainAmount > 0.01f && self.isActive && self.rmsDb > -52.0f && self.role != InstrumentRole::MasterBus)
        {
            float refDbSum = 0.0f, refW = 0.0f;
            for (size_t i = 0; i < n; ++i)
            {
                if (tracks[i].role == InstrumentRole::MasterBus || !tracks[i].isActive || tracks[i].rmsDb <= -52.0f)
                    continue;
                const auto& rp = getRoleProfile(tracks[i].role);
                const float lvlDb = perceptualLevelDb(tracks[i]);
                const float impliedRef = lvlDb - rp.targetRelDb;
                const float w = (rp.priority >= 8) ? 2.5f : 1.0f;
                refDbSum += impliedRef * w;
                refW += w;
            }
            float mixRefDb = (refW > 0.0f) ? (refDbSum / refW) : -14.0f;
            if (settings.mixHeadroomEnabled)
            {
                mixRefDb = std::min(mixRefDb - 2.0f, -15.5f);
                // v29.3 / v49.0: Track-count headroom scaling up to 100 tracks so dense sessions don't overdrive Master glue
                int activeCount = 0;
                for (const auto& t : tracks)
                    if (t.role != InstrumentRole::MasterBus && t.isActive && t.rmsDb > -52.0f)
                        ++activeCount;
                if (activeCount > 4)
                    mixRefDb -= std::clamp(1.5f * std::log2(static_cast<float>(activeCount) / 4.0f), 0.0f, 7.0f);
            }
            const float desiredDb = mixRefDb + selfProf.targetRelDb;
            float antiOverlapDb = 0.0f;
            if (settings.antiOverlapGainEnabled)
            {
                const int selfPri = effectiveTrackPriority(self);
                float maxOverlap = 0.0f;
                for (size_t j = 0; j < n; ++j)
                {
                    if (j == selfIdx || !tracks[j].isActive || tracks[j].role == InstrumentRole::MasterBus)
                        continue;
                    const int otherPri = effectiveTrackPriority(tracks[j]);
                    const bool otherWins = (otherPri > selfPri) ||
                                           (otherPri == selfPri && tracks[j].instanceId < self.instanceId);
                    if (!otherWins)
                        continue;

                    const float specOv = masking[selfIdx * n + j];
                    if (specOv > 0.35f)
                    {
                        const float panDist = std::abs(pan[selfIdx] - pan[j]);
                        const float prox = 0.45f + 0.55f * std::exp(-(panDist * panDist) / (2.0f * 0.55f * 0.55f));
                        maxOverlap = std::max(maxOverlap, (specOv - 0.30f) * prox);
                    }
                }
                if (maxOverlap > 0.0f)
                    antiOverlapDb = -std::clamp(maxOverlap * 4.2f, 0.0f, 2.8f);
                else if (self.role == InstrumentRole::VocalLead || self.userPriority == 1)
                    antiOverlapDb = 0.5f;
            }
            const float selfLvlDb = perceptualLevelDb(self);
            if (selfLvlDb < desiredDb - 4.0f && antiOverlapDb < 0.0f)
                antiOverlapDb = 0.0f;
            const float liveCrestOff = (self.dynamicRangePlr > 13.0f) ? 0.6f : (self.dynamicRangePlr < 6.0f ? -0.6f : 0.0f);
            float rawGainDb = desiredDb - selfLvlDb + liveCrestOff + antiOverlapDb * settings.autoGainAmount;
            if (self.role != InstrumentRole::BackgroundNoise && self.role != InstrumentRole::FoleyAmbience
                && self.stereoCorrelation > 0.15f
                && selfLvlDb < mixRefDb - 10.5f)
            {
                const float minAudibleGain = std::clamp((mixRefDb - 10.5f) - selfLvlDb, -6.5f, 13.5f);
                rawGainDb = std::max(rawGainDb, minAudibleGain);
            }
            out.recommendedGainDb = std::clamp(rawGainDb, -16.5f, 14.0f) * settings.autoGainAmount;
        }

        out.kickDuckStrength = std::clamp(selfProf.kickDuckScale * settings.sidechainAmount * genreCfg.sidechainBias * sectionSidechainBoost, 0.0f, 1.0f);
        out.leadDuckStrength = std::clamp(selfProf.leadDuckScale * settings.sidechainAmount * genreCfg.sidechainBias * 0.70f, 0.0f, 1.0f);

        // 8. AI DUCKING STEREO DELAY & SURGICAL TAIL TIGHTENER + TRANSIENT-VS-SUSTAIN SHAPER
        const float delaySectionMult = (out.detectedSection == MixSection::Breakdown) ? 1.25f : 1.0f;
        const float tightenSectionMult = (out.detectedSection == MixSection::Drop) ? 1.20f : 0.85f;
        const bool isDryLowRole = isDrumAnchorRole(self.role) || isBassFamilyRole(self.role);
        const bool hasVocalDelayClash = std::any_of(tracks.begin(), tracks.end(), [&self](const MixTrackSnapshot& t) {
            return t.instanceId != self.instanceId && t.isActive && t.rmsDb > -42.0f
                && (t.role == InstrumentRole::VocalLead || t.role == InstrumentRole::VocalBus);
        }) && !isLeadFocusRole(self.role) && self.role != InstrumentRole::BackingVocals
           && (self.bandEnergies[3] + self.bandEnergies[4]) > 0.30f;
        const float delayVocalDuck = hasVocalDelayClash ? 0.78f : 1.0f;
        out.recommendedDelayMix = isDryLowRole
            ? 0.0f
            : std::clamp(selfProf.delayScale * settings.delayAmount * delaySectionMult * delayVocalDuck * 0.36f, 0.0f, 0.38f);

        // v75.0 End-of-Phrase Delay Throw + Split-Band Bass Crossover + >4kHz L/R Symmetry Bias
        out.throwDelayMix = ((self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::LeadSynth)
                             && settings.delayAmount > 0.05f)
            ? std::clamp(settings.delayAmount * 0.38f + 0.08f, 0.0f, 0.42f)
            : 0.0f;

        out.bassSubCrossoverHz = 120.0f;
        out.upperBassGrowlDrive = 0.0f;
        if (isBassFamilyRole(self.role) && self.isActive)
        {
            out.bassSubCrossoverHz = (self.role == InstrumentRole::Sub808) ? 105.0f : 135.0f;
            const float upperBassShare = self.bands24[6] + self.bands24[7] + self.bands24[8]; // 100-158 Hz
            if (upperBassShare < 0.16f)
                out.upperBassGrowlDrive = std::clamp((0.18f - upperBassShare) * 2.2f, 0.08f, 0.42f);
        }

        {
            float hiL = 0.0f, hiR = 0.0f;
            for (const auto& t : tracks)
            {
                if (!t.isActive || t.role == InstrumentRole::MasterBus)
                    continue;
                const float hiE = (t.bandEnergies[5] + t.bandEnergies[6]) * std::max(0.01f, t.rmsLinear);
                if (t.currentPan < -0.10f)
                    hiL += hiE * std::abs(t.currentPan);
                else if (t.currentPan > 0.10f)
                    hiR += hiE * std::abs(t.currentPan);
            }
            const float hiSum = hiL + hiR;
            out.highBandLRSymmetryBias = (hiSum > 1.0e-4f)
                ? std::clamp(((hiL - hiR) / hiSum) * 0.22f, -0.25f, 0.25f)
                : 0.0f;
        }

        // v76.0 Pitch-Tracked Sub-Bass Note Leveler (equal-energy compensation relative to 65 Hz C2)
        out.subNoteLevelTrimDb = 0.0f;
        if (isBassFamilyRole(self.role) && self.isActive && self.fundamentalHz >= 28.0f && self.fundamentalHz <= 140.0f)
        {
            if (self.fundamentalHz >= 60.0f && self.fundamentalHz <= 95.0f)
                out.subNoteLevelTrimDb = -std::clamp((self.fundamentalHz - 58.0f) * 0.055f, 0.4f, 2.2f);
            else if (self.fundamentalHz < 46.0f)
                out.subNoteLevelTrimDb = std::clamp((46.0f - self.fundamentalHz) * 0.11f, 0.3f, 1.8f);
        }

        // v76.0 Coupled "De-Box & Air" See-Saw Tilt EQ
        out.deBoxAirTiltDb = 0.0f;
        if (self.isActive && self.role != InstrumentRole::MasterBus && !isBassFamilyRole(self.role))
        {
            const float boxSum = self.bands24[11] + self.bands24[12] + self.bands24[13]; // 316-501 Hz
            const float airSum = self.bands24[22] + self.bands24[23];                     // >6.6 kHz
            if (boxSum > 0.28f && airSum < 0.08f)
                out.deBoxAirTiltDb = std::clamp((boxSum - 0.26f) * 4.5f, 0.4f, 2.4f);
        }

        // v76.0 Interactive Call-and-Response Melodic Choreography
        out.melodicCallResponseBias = 0.0f;
        {
            auto isMelodicVoice = [](InstrumentRole r) noexcept {
                return r == InstrumentRole::Guitar || r == InstrumentRole::ElectricGuitar
                    || r == InstrumentRole::AcousticGuitar || r == InstrumentRole::PianoKeys
                    || r == InstrumentRole::LeadSynth || r == InstrumentRole::PluckArp;
            };
            if (self.isActive && isMelodicVoice(self.role))
            {
                float maxOtherRms = -90.0f;
                for (const auto& t : tracks)
                {
                    if (t.instanceId != self.instanceId && t.isActive && isMelodicVoice(t.role))
                        maxOtherRms = std::max(maxOtherRms, t.rmsDb);
                }
                if (maxOtherRms > -45.0f)
                    out.melodicCallResponseBias = std::clamp((self.rmsDb - maxOtherRms) / 6.0f, -1.0f, 1.0f);
            }
        }

        // v77.0 Kick-vs-808 Frequency-Collision Detangler
        out.kick808CollisionHz = 0.0f;
        out.kick808CarveDb = 0.0f;
        out.kickPunchShiftHz = 0.0f;
        if (self.isActive && self.fundamentalHz >= 38.0f && self.fundamentalHz <= 90.0f
            && (self.role == InstrumentRole::Sub808 || self.role == InstrumentRole::Kick))
        {
            for (const auto& t : tracks)
            {
                if (!t.isActive || t.instanceId == self.instanceId || t.fundamentalHz < 38.0f)
                    continue;
                if (self.role == InstrumentRole::Sub808 && t.role == InstrumentRole::Kick
                    && std::abs(self.fundamentalHz - t.fundamentalHz) <= 6.0f)
                {
                    out.kick808CollisionHz = t.fundamentalHz;
                    out.kick808CarveDb = -3.2f;
                    break;
                }
                if (self.role == InstrumentRole::Kick && t.role == InstrumentRole::Sub808
                    && std::abs(self.fundamentalHz - t.fundamentalHz) <= 6.0f)
                {
                    out.kick808CollisionHz = self.fundamentalHz;
                    out.kickPunchShiftHz = 15.0f;
                    break;
                }
            }
        }

        // v77.0 Smart FX-Return Width Tapering & Transient Ducking
        out.fxReturnMonoBelowHz = 300.0f;
        out.fxReturnTransientDuckDb = 0.0f;
        if ((out.recommendedReverbMix > 0.02f || out.recommendedDelayMix > 0.02f)
            && std::any_of(tracks.begin(), tracks.end(), [](const MixTrackSnapshot& t) {
                return t.isActive && t.rmsDb > -35.0f
                    && (t.role == InstrumentRole::VocalLead || t.role == InstrumentRole::SnareClap);
            }))
        {
            out.fxReturnTransientDuckDb = -3.0f;
        }

        // v78.0 Sibilance-Aware Vocal Presence/Air Exciter, Genre Bass-Mono Slope, -18 dBFS Gain-Staging & Dual De-Harsher
        out.vocalSibilanceAwareAirScale = 1.0f;
        if (self.isActive && self.role == InstrumentRole::VocalLead)
        {
            const float sibEnergy = self.bands24[22]; // 6.7 kHz sibilance band
            if (sibEnergy > 0.22f)
                out.vocalSibilanceAwareAirScale = std::clamp(1.0f - (sibEnergy - 0.20f) * 3.0f, 0.45f, 1.0f);
            else if (sibEnergy < 0.14f)
                out.vocalSibilanceAwareAirScale = 1.18f;
        }

        if (settings.genre == GenreProfile::RockIndieLive || settings.genre == GenreProfile::CinematicOrchestral)
            out.bassMonoSlopeDbOct = 12;
        else if ((settings.genre == GenreProfile::TechnoHouse || settings.genre == GenreProfile::HipHop808Drill
                  || settings.genre == GenreProfile::DnBDubstepTrap) && self.band3Corr[0] < 0.70f)
            out.bassMonoSlopeDbOct = 48;
        else
            out.bassMonoSlopeDbOct = 24;

        out.preFaderCalibTrimDb = (self.isActive && self.role != InstrumentRole::MasterBus && self.rmsDb > -60.0f)
            ? std::clamp(-18.0f - self.rmsDb, -12.0f, 12.0f)
            : 0.0f;

        out.secondaryHarshFreqHz = 0.0f;
        out.secondaryHarshDipDb = 0.0f;
        if (self.isActive && self.role != InstrumentRole::MasterBus && settings.deHarshAmount > 0.05f)
        {
            float bestRatio = 1.60f;
            int bestB = -1;
            for (int b = 19; b <= 22; ++b) // 1995..6683 Hz
            {
                const float f = kBand24CenterHz[static_cast<size_t>(b)];
                if (std::abs(f - self.resonanceFreqHz) < 500.0f)
                    continue;
                const float nb = 0.5f * (self.bands24[static_cast<size_t>(b - 1)] + self.bands24[static_cast<size_t>(b + 1)]);
                const float r = self.bands24[static_cast<size_t>(b)] / std::max(1.0e-5f, nb);
                if (r > bestRatio && self.bands24[static_cast<size_t>(b)] > 0.06f)
                {
                    bestRatio = r;
                    bestB = b;
                }
            }
            if (bestB >= 0)
            {
                out.secondaryHarshFreqHz = kBand24CenterHz[static_cast<size_t>(bestB)];
                out.secondaryHarshDipDb = -std::clamp((bestRatio - 1.50f) * 2.4f * settings.deHarshAmount, 0.5f, 3.8f);
            }
        }

        // v79.0 Drum Bus Parallel Glue Blender, Mono-Safe Widener Selector & Bass-to-Vocal Mid Guard
        out.drumBusGlueBlend = 0.0f;
        if (self.isActive && (self.role == InstrumentRole::DrumBus || self.role == InstrumentRole::DrumLoop
                              || self.role == InstrumentRole::Kick || self.role == InstrumentRole::SnareClap))
        {
            const float crestNorm = std::clamp((self.dynamicRangePlr - 6.0f) / 10.0f, 0.15f, 1.0f);
            const float tempoScale = (settings.bpm <= 130.0) ? 1.15f : 0.85f;
            out.drumBusGlueBlend = std::clamp(0.22f * crestNorm * tempoScale * std::clamp(settings.aiPolishMacro, 0.2f, 1.0f), 0.0f, 0.45f);
        }

        out.widenerMode = 0;
        if (self.isActive && (self.role == InstrumentRole::SupersawChords || self.role == InstrumentRole::PadFXRiser
                              || self.role == InstrumentRole::ElectricGuitar || self.role == InstrumentRole::AcousticGuitar
                              || self.role == InstrumentRole::PluckArp))
        {
            out.widenerMode = (self.stereoCorrelation < 0.55f) ? 2 : 1; // 2=MidSideAirLift, 1=MicroPitchDoubler
        }

        out.bassVocalMidCarveDb = 0.0f;
        if (self.isActive && (self.role == InstrumentRole::BassReese || self.role == InstrumentRole::ElectricBass)
            && std::any_of(tracks.begin(), tracks.end(), [](const MixTrackSnapshot& t) {
                return t.isActive && t.role == InstrumentRole::VocalLead && t.rmsDb > -40.0f;
            }))
        {
            const float harmShare = self.bands24[15] + self.bands24[16] + self.bands24[17] + self.bands24[18]; // 794..1585 Hz
            if (harmShare > 0.14f)
                out.bassVocalMidCarveDb = -std::clamp((harmShare - 0.12f) * 9.0f, 0.8f, 3.0f);
        }

        // v80.0 Low-End Attack/Tail Sculptor, Drum Width Envelope & Mono Side-Trim Repair
        out.lowEndAttackPunchDb = 0.0f;
        out.lowEndTailTightenScale = 1.0f;
        if (self.isActive && (self.role == InstrumentRole::Kick || isBassFamilyRole(self.role)))
        {
            if (self.transientRatio < 0.35f)
                out.lowEndAttackPunchDb = std::clamp((0.38f - self.transientRatio) * 5.0f, 0.4f, 2.2f);
            if (self.dynamicRangePlr < 8.5f)
                out.lowEndTailTightenScale = std::clamp(0.68f + (self.dynamicRangePlr - 4.0f) * 0.06f, 0.65f, 0.96f);
        }

        out.drumTransientWidthScale = 1.0f;
        out.drumTailWidthScale = 1.0f;
        if (self.isActive && (self.role == InstrumentRole::HiHatPerc || self.role == InstrumentRole::CymbalsCrash
                              || self.role == InstrumentRole::DrumLoop))
        {
            out.drumTransientWidthScale = 0.82f;
            out.drumTailWidthScale = 1.16f;
        }

        out.monoRepairSideTrimDb = 0.0f;
        if (self.isActive && self.role != InstrumentRole::MasterBus
            && (self.stereoCorrelation < 0.25f || std::min(self.band3Corr[0], self.band3Corr[1]) < 0.20f))
        {
            const float worstCorr = std::min(self.stereoCorrelation, std::min(self.band3Corr[0], self.band3Corr[1]));
            out.monoRepairSideTrimDb = -std::clamp((0.28f - worstCorr) * 6.5f, 1.2f, 4.2f);
        }

        float tempoTightenAdj = 0.0f;
        if (settings.bpm >= 145.0 && (selfProf.stemGroup == StemGroup::Drums || self.role == InstrumentRole::PluckArp))
            tempoTightenAdj = 0.14f;
        else if (settings.bpm <= 115.0 && self.dynamicRangePlr > 11.0f
                 && (self.role == InstrumentRole::SnareClap || self.role == InstrumentRole::Guitar || self.role == InstrumentRole::AcousticGuitar))
        {
            tempoTightenAdj = -0.10f;
            out.transientDrive = std::clamp(out.transientDrive + 0.10f, -1.0f, 1.0f);
        }
        out.recommendedTighten = std::clamp(selfProf.tightenScale * settings.tightenAmount * tightenSectionMult + tempoTightenAdj, 0.0f, 1.0f);

        // 9. AI MULTI-TRACK PHASE ALIGNMENT (Kick/Sub/DrumLoop/Snare + Layered Guitars/Synths/Overheads)
        const bool isLayeredPairRole = (self.role == InstrumentRole::LeadSynth
                                     || self.role == InstrumentRole::PluckArp
                                     || self.role == InstrumentRole::SupersawChords
                                     || self.role == InstrumentRole::Guitar
                                     || self.role == InstrumentRole::ElectricGuitar
                                     || self.role == InstrumentRole::AcousticGuitar
                                     || self.role == InstrumentRole::PianoKeys
                                     || self.role == InstrumentRole::Percussion
                                     || self.role == InstrumentRole::Toms808Tom
                                     || self.role == InstrumentRole::CymbalsCrash
                                     || self.role == InstrumentRole::HiHatPerc);
        if (settings.phaseAlignEnabled && self.rmsDb > -48.0f &&
            (self.role == InstrumentRole::Sub808 || self.role == InstrumentRole::BassReese ||
             self.role == InstrumentRole::ElectricBass || self.role == InstrumentRole::SubBassSynth ||
             self.role == InstrumentRole::DrumLoop || self.role == InstrumentRole::SnareClap || isLayeredPairRole))
        {
            const MixTrackSnapshot* anchorTrack = nullptr;
            for (const auto& t : tracks)
            {
                if (t.instanceId == self.instanceId || !t.isActive || t.rmsDb <= -48.0f)
                    continue;
                if (isLayeredPairRole)
                {
                    if (t.role == self.role && t.instanceId < self.instanceId)
                    {
                        anchorTrack = &t;
                        break;
                    }
                    continue;
                }
                if (t.role == InstrumentRole::Kick)
                {
                    anchorTrack = &t;
                    break;
                }
                if (anchorTrack == nullptr && (t.role == InstrumentRole::DrumLoop || t.role == InstrumentRole::DrumBus))
                    anchorTrack = &t;
                else if (anchorTrack == nullptr && self.role == InstrumentRole::SubBassSynth && t.role == InstrumentRole::Sub808)
                    anchorTrack = &t;
            }
            if (anchorTrack != nullptr)
            {
                const auto& t = *anchorTrack;
                {
                    bool wfInvert = false;
                    float wfDelayMs = 0.0f;
                    if (solveKickBassWaveformPhase(t.kickSubWaveform, self.kickSubWaveform,
                                                   t.kickWaveSampleRate, wfInvert, wfDelayMs))
                    {
                        out.recommendPolarityInvert = wfInvert;
                        out.recommendedPhaseDelayMs = wfDelayMs;
                    }
                    else
                    {
                        if (t.lowBandPhaseSign * self.lowBandPhaseSign < -0.15f)
                            out.recommendPolarityInvert = true;

                        // If Kick and Sub fundamentals are close (<25 Hz apart), add quarter-wave micro-delay
                        if (t.fundamentalHz > 30.0f && self.fundamentalHz > 30.0f &&
                            std::abs(t.fundamentalHz - self.fundamentalHz) < 25.0f)
                        {
                            const float avgHz = 0.5f * (t.fundamentalHz + self.fundamentalHz);
                            out.recommendedPhaseDelayMs = std::clamp(250.0f / avgHz * 0.5f, 0.5f, 3.2f);
                        }
                    }
                }
            }
        }

        // 10. MASTER BUS LUFS LOUDNESS TARGETER (+ v59.0 LUFS-I Anchoring)
        if (self.role == InstrumentRole::MasterBus && self.isActive && self.shortTermLufs > -45.0f)
        {
            const float targetLufs = settings.hasReferenceTarget
                ? std::clamp(settings.refLufs, -18.0f, -5.0f)
                : getLoudnessTargetLufs(settings.loudnessTarget);
            const float curMasterLufs = (self.integratedLufs > -55.0f)
                ? (0.60f * self.integratedLufs + 0.40f * self.shortTermLufs)
                : self.shortTermLufs;
            if (settings.mixHeadroomEnabled)
                out.masterMakeupDb = std::min(std::clamp((targetLufs - curMasterLufs) * 0.45f, -5.0f, 5.5f), 0.0f);
            else
            {
                float rawMakeup = std::clamp((targetLufs - curMasterLufs) * 0.65f, -5.0f, 8.5f);
                // v62.0: Peak-Headroom Guard (from RMS + PLR crest factor) prevents LUFS makeup from slamming limiter
                const float estPeakDb = self.rmsDb + self.dynamicRangePlr;
                if (self.dynamicRangePlr > 0.5f && estPeakDb > -12.0f && estPeakDb < 3.0f && rawMakeup > 0.0f)
                {
                    const float tpCapDb = std::max(0.0f, -1.2f - estPeakDb) + 3.0f;
                    rawMakeup = std::min(rawMakeup, tpCapDb);
                }
                out.masterMakeupDb = rawMakeup;
            }
        }

        // 11. v5.0/v30.8 AI MID/SIDE UNMASKING + PHRASE-AWARE VOCAL POCKET + GROOVE-LOCKED REVERB
        const bool activeVocalPresent = std::any_of(tracks.begin(), tracks.end(),
            [&self](const MixTrackSnapshot& t) {
                return t.instanceId != self.instanceId && t.isActive && t.rmsDb > -42.0f
                    && (t.role == InstrumentRole::VocalLead || t.role == InstrumentRole::VocalBus);
            });
        const bool isMidRangeStereoRole = (self.role == InstrumentRole::Guitar
                                        || self.role == InstrumentRole::ElectricGuitar
                                        || self.role == InstrumentRole::AcousticGuitar
                                        || self.role == InstrumentRole::PianoKeys
                                        || self.role == InstrumentRole::OrganRhodes
                                        || self.role == InstrumentRole::PluckArp);
        const bool isWideStereoRole = (self.role == InstrumentRole::SupersawChords ||
                                       self.role == InstrumentRole::PadFXRiser ||
                                       (activeVocalPresent && isMidRangeStereoRole && self.stereoCorrelation < 0.88f) ||
                                       (self.stereoCorrelation < 0.78f &&
                                        self.role != InstrumentRole::Kick &&
                                        self.role != InstrumentRole::Sub808 &&
                                        self.role != InstrumentRole::BassReese &&
                                        self.role != InstrumentRole::MasterBus));
        const bool hasAnyCarve = (out.unmaskEq4Db[1] < -0.25f || out.unmaskEq4Db[2] < -0.25f || out.unmaskEq4Db[3] < -0.25f);
        out.midOnlyUnmaskActive = settings.midSideUnmaskEnabled && isWideStereoRole && hasAnyCarve;

        // v72.0 Mid/Side Spectral Unmasking & L/R Balance Guard
        out.sideUnmask24Db.fill(0.0f);
        if (out.midOnlyUnmaskActive)
        {
            // When carving Mid for Vocal/Lead clarity, gently lift Side upper-mids/air (+0.35x of Mid dip, capped at +1.4 dB)
            for (int b = 12; b < kNumBands24; ++b)
            {
                const float midDip = out.unmask24Db[static_cast<size_t>(b)];
                if (midDip < -0.20f)
                    out.sideUnmask24Db[static_cast<size_t>(b)] = std::clamp(-midDip * 0.35f, 0.0f, 1.4f);
            }
        }
        out.lrSpectralTrimDb = (std::abs(out.mixLRBalance) > 0.08f)
            ? std::clamp(-out.mixLRBalance * 1.8f, -1.5f, 1.5f)
            : 0.0f;

        out.recommendedDeEss = std::clamp(selfProf.deEssScale * settings.deEssAmount, 0.0f, 1.0f);
        if (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::VocalBus ||
            self.role == InstrumentRole::BackingVocals)
            out.deEssCenterHz = 6800.0f;
        else if (self.role == InstrumentRole::SupersawChords || self.role == InstrumentRole::ElectricGuitar ||
                 self.role == InstrumentRole::LeadSynth)
            out.deEssCenterHz = 4200.0f;
        else if (self.role == InstrumentRole::HiHatPerc || self.role == InstrumentRole::CymbalsCrash)
            out.deEssCenterHz = 8500.0f;
        else
            out.deEssCenterHz = 6500.0f;

        // v51.0: OTT deprecated from automatic mixing; only apply if user explicitly dials ottAmount (> 0.01) outside proCleanMix
        if (!settings.proCleanMixEnabled && settings.ottAmount > 0.01f)
        {
            const float ottSectionMult = (out.detectedSection == MixSection::Drop) ? 1.15f : 0.90f;
            const float ottPlrScale = std::clamp((self.dynamicRangePlr - 3.5f) / 4.5f, 0.35f, 1.0f);
            const float ottHarshScale = std::clamp(1.0f - (self.bandEnergies[5] - 0.22f) * 3.0f, 0.45f, 1.0f);
            out.recommendedOtt = std::clamp(selfProf.ottScale * settings.ottAmount * ottSectionMult * ottPlrScale * ottHarshScale, 0.0f, 1.0f);
        }
        else
        {
            out.recommendedOtt = 0.0f;
        }

        const auto groovePlan = computeGrooveTimingPlan(static_cast<float>(settings.bpm));
        const auto densityPlan = computeArrangementDensityPlan(tracks);
        const float verbSectionMult = (out.detectedSection == MixSection::Breakdown) ? 1.35f : 0.85f;
        const float vocalVerbDuck = (activeVocalPresent && !isLeadFocusRole(self.role)
                                     && self.role != InstrumentRole::BackingVocals
                                     && (self.bandEnergies[3] + self.bandEnergies[4]) > 0.30f)
            ? 0.78f : 1.0f;
        out.recommendedReverbDecayScale = groovePlan.reverbDecayScale;
        float refVerbTarget = 1.0f;
        if (settings.hasRefRoomProfile && settings.refMatchAmount > 0.01f)
        {
            const float refDecayRatio = std::clamp(settings.refReverbDecayMs / 950.0f, 0.55f, 1.50f);
            out.recommendedReverbDecayScale = std::clamp(
                out.recommendedReverbDecayScale * (1.0f - 0.55f * settings.refMatchAmount)
                    + refDecayRatio * (0.55f * settings.refMatchAmount),
                0.55f, 1.50f);
            refVerbTarget = std::clamp(settings.refReverbWetHint / 0.16f, 0.55f, 1.65f);
        }
        out.recommendedReverbMix = std::clamp(
            selfProf.reverbScale * settings.reverbAmount * verbSectionMult * out.recommendedReverbDecayScale
                * densityPlan.reverbTightenScale * vocalVerbDuck * refVerbTarget * 0.42f,
            0.0f, 0.42f);

        // Arrangement-density width choreography on secondary non-hero stereo layers
        out.hookWidthChoreographyScale = 1.0f;
        if (self.userPriority != 1 && self.role != InstrumentRole::MasterBus
            && self.role != InstrumentRole::Kick && self.role != InstrumentRole::Sub808
            && self.role != InstrumentRole::VocalLead && out.recommendedWidth > 0.35f)
        {
            const float tasteW = std::clamp(settings.tasteWidthScale, 0.90f, 1.10f);
            // v73.0 Dynamic Hook-Expansion Stereo Choreography: tighten verses/buildups so Drop hits wider
            if (out.detectedSection == MixSection::Breakdown || out.detectedSection == MixSection::Buildup)
                out.hookWidthChoreographyScale = 0.85f;
            else if (out.detectedSection == MixSection::Drop)
                out.hookWidthChoreographyScale = 1.06f;
            const float choreoScale = !settings.autoWidthFitEnabled ? out.hookWidthChoreographyScale : 1.0f;
            out.recommendedWidth = std::clamp(
                out.recommendedWidth * densityPlan.secondaryWidthScale * tasteW * choreoScale,
                0.10f, 1.55f);
        }

        // v73.0 In-Key Harmonic Saturation & Sub-Octave Exciter
        out.inKeyHarmonicFocusHz = 0.0f;
        out.inKeySubHarmonicScale = 1.0f;
        if (self.isActive && self.role != InstrumentRole::MasterBus && self.fundamentalHz >= 32.0f && self.fundamentalHz <= 500.0f)
        {
            out.inKeyHarmonicFocusHz = self.fundamentalHz;
            const auto keyConsensus = estimateSongKeyConsensus(tracks);
            const int pc = (self.midiNote >= 0) ? (self.midiNote % 12) : -1;
            if (keyConsensus.valid && keyConsensus.confidence >= 0.40f && pc >= 0)
            {
                const bool keyAligned = (pc == keyConsensus.rootPitchClass
                                         || ((pc - keyConsensus.rootPitchClass + 12) % 12) == 7);
                out.inKeySubHarmonicScale = keyAligned ? 1.24f : 0.85f;
            }
            else
            {
                out.inKeySubHarmonicScale = 1.0f;
            }
            if (self.role == InstrumentRole::Sub808 || self.role == InstrumentRole::BassReese ||
                self.role == InstrumentRole::ElectricBass)
            {
                out.recommendedSubBoost = std::clamp(out.recommendedSubBoost * out.inKeySubHarmonicScale, 0.0f, 1.0f);
            }
        }

        // v73.0 Virtual Multi-Track Bus Grouping & Auto-Glue (when no manual DAW Group Bus is active)
        out.virtualBusGroup = 0;
        out.virtualBusGlueDb = 0.0f;
        out.virtualBusCompMix = 0.0f;
        if (!out.hasActiveParentBus && self.isActive && self.role != InstrumentRole::MasterBus)
        {
            const auto sg = getRoleProfile(self.role).stemGroup;
            out.virtualBusGroup = (sg == StemGroup::Drums) ? 1
                                : (sg == StemGroup::Bass) ? 2
                                : (sg == StemGroup::Vocals) ? 3 : 4;
            int groupMembers = 0;
            for (const auto& t : tracks)
                if (t.isActive && t.role != InstrumentRole::MasterBus && getRoleProfile(t.role).stemGroup == sg)
                    ++groupMembers;
            if (groupMembers >= 2)
            {
                const float macroPolish = std::clamp(settings.aiPolishMacro, 0.0f, 1.0f);
                out.virtualBusCompMix = std::clamp(0.14f * macroPolish, 0.0f, 0.30f);
                out.virtualBusGlueDb = (sg == StemGroup::Drums) ? 0.35f : (sg == StemGroup::Vocals ? 0.25f : -0.20f);
            }
        }

        // Drum transient-preserving guard when competing bass/mid layers threaten to bury Kick/Snare
        const auto drumGuard = computeDrumTransientProtection(tracks, self);
        if (drumGuard.buried)
        {
            out.transientDrive = std::clamp(out.transientDrive + drumGuard.transientPunchBoost, -1.0f, 1.0f);
            if (drumGuard.minCompAttackMs > 0.0f)
                out.aiCompAttackMs = std::max(out.aiCompAttackMs, drumGuard.minCompAttackMs);
        }

        // Apply gentle personal mix-taste nudges when enabled for this genre
        if (std::abs(settings.tasteVocalBalanceDb) > 0.02f
            && (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::VocalBus))
            out.recommendedGainDb = std::clamp(out.recommendedGainDb + std::clamp(settings.tasteVocalBalanceDb, -1.5f, 1.5f) * 0.5f, -12.0f, 12.0f);
        if (std::abs(settings.tasteBassWeightDb) > 0.02f
            && getRoleProfile(self.role).stemGroup == StemGroup::Bass)
            out.recommendedGainDb = std::clamp(out.recommendedGainDb + std::clamp(settings.tasteBassWeightDb, -1.5f, 1.5f) * 0.5f, -12.0f, 12.0f);

        // v30.0 Global Wet-FX Budget Guard: prevent stacked reverb/delay wash across dense mixes
        if (settings.proCleanMixEnabled)
        {
            int fxTracks = 0;
            for (const auto& t : tracks)
            {
                if (t.isActive && t.role != InstrumentRole::MasterBus && getRoleProfile(t.role).reverbScale > 0.25f)
                    ++fxTracks;
            }
            if (fxTracks > 2)
            {
                const float minBudget = (fxTracks > 8) ? 0.22f : 0.45f;
                const float fxBudget = std::clamp(2.0f / static_cast<float>(fxTracks), minBudget, 1.0f);
                out.recommendedReverbMix *= fxBudget;
                out.recommendedDelayMix  *= fxBudget;
            }
        }

        // 12. v6.0/v30.8 AI DYNAMIC HIGH-PASS FILTER (key-safe rumble & Kick/Sub-aware clearance)
        if (settings.autoHpfEnabled)
        {
            float hpf = selfProf.defaultHpfHz;
            if (settings.proCleanMixEnabled &&
                (self.role == InstrumentRole::PadFXRiser || self.role == InstrumentRole::SupersawChords ||
                 self.role == InstrumentRole::PianoKeys || self.role == InstrumentRole::Guitar ||
                 self.role == InstrumentRole::VocalLead))
            {
                bool hasKickOrSub = false;
                for (const auto& t : tracks)
                {
                    if (t.isActive && (t.role == InstrumentRole::Kick || t.role == InstrumentRole::Sub808))
                    {
                        hasKickOrSub = true;
                        break;
                    }
                }
                if (hasKickOrSub)
                    hpf += 20.0f;
            }
            if (self.userPriority != 1 && !isDrumAnchorRole(self.role)
                && !isBassFamilyRole(self.role) && !isLeadFocusRole(self.role))
            {
                hpf += densityPlan.secondaryHpfLiftHz;
            }
            if (self.fundamentalHz >= 32.0f && self.role != InstrumentRole::HiHatPerc)
                hpf = std::min(hpf, std::max(24.0f, self.fundamentalHz * 0.72f));
            out.recommendedHpfHz = std::clamp(hpf, 24.0f, 280.0f);
        }
        else
        {
            out.recommendedHpfHz = 0.0f;
        }

        // 13. v6.0 AI 3-BAND FREQUENCY-DEPENDENT STEREO IMAGER (Low / Mid / High Width)
        const float guardCap = out.phaseGuardTriggered ? out.recommendedWidth : 1.75f;
        out.widthLow  = std::clamp(std::min(out.recommendedWidth * 0.35f, 0.40f), 0.0f, guardCap);
        out.widthMid  = std::clamp(out.recommendedWidth, 0.0f, guardCap);
        out.widthHigh = std::clamp(out.recommendedWidth * selfProf.highWidthBoost, 0.0f, std::min(1.85f, guardCap * 1.15f));

        // 14. v51.0: Zero-crossing sub synthesizer removed; fold thin bass rescue into harmonic-free 65 Hz boost instead!
        out.recommendedSubBoost = 0.0f;

        // 15. v7.0 AI SILKY 12kHz AIR / BRILLIANCE LIFTER (auto-polishes dull tracks/masters)
        if (settings.airLiftAmount > 0.01f && self.isActive &&
            (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::SupersawChords ||
             self.role == InstrumentRole::PluckArp || self.role == InstrumentRole::PadFXRiser ||
             self.role == InstrumentRole::MasterBus))
        {
            const float highAir = self.bandEnergies[6] + self.bandEnergies[7];
            const float dullness = std::clamp((0.18f - highAir) / 0.14f, 0.0f, 1.0f);
            // v30.6 Sibilance-safe air lift: scale back when 4-8 kHz sibilance/presence is already elevated
            const float sibGuard = std::clamp(1.0f - (self.bandEnergies[5] - 0.18f) * 3.5f, 0.25f, 1.0f);
            out.recommendedAirLiftDb = std::clamp(dullness * settings.airLiftAmount * 3.5f * sibGuard, 0.0f, 3.5f);
        }

        // 16. v7.0 AI VOCAL / LEAD PHRASE RIDER (keeps lead +1.5 dB clear above backing instruments)
        if (settings.vocalRiderEnabled && self.role == InstrumentRole::VocalLead && self.isActive && self.rmsDb > -48.0f)
        {
            float backDbSum = 0.0f;
            int backCount = 0;
            for (size_t i = 0; i < n; ++i)
            {
                if (i == selfIdx || !tracks[i].isActive || tracks[i].rmsDb <= -48.0f)
                    continue;
                if (tracks[i].role == InstrumentRole::MasterBus || tracks[i].role == InstrumentRole::Kick || tracks[i].role == InstrumentRole::Sub808)
                    continue;
                backDbSum += tracks[i].rmsDb;
                ++backCount;
            }
            if (backCount > 0)
            {
                const float backingAvgDb = backDbSum / static_cast<float>(backCount);
                const float targetLeadDb = backingAvgDb + 1.5f;
                out.vocalRiderTrimDb = std::clamp((targetLeadDb - self.rmsDb) * 0.55f, -3.5f, 3.5f);
            }
        }

        // 17. v52.0: Blind LFO BPM Groove Pump retired (real Kick envelope sidechain handles rhythmic ducking)
        out.effectivePumpDepth = 0.0f;

        // 18. v8.0 AI POLISH MASTER MACRO + MIX-WIDE MUD VACUUM + NY PARALLEL PUNCH + STEREO DOUBLER
        const float polish = std::clamp(settings.aiPolishMacro, 0.0f, 1.25f);
        // Scale tonal & dynamics intensity proportionally by AI Polish macro
        for (size_t b = 0; b < 4; ++b)
            out.unmaskEq4Db[b] *= polish;
        out.resonanceDipDb *= polish;
        out.transientDrive = std::clamp(out.transientDrive * polish, -1.0f, 1.0f);
        out.saturationDrive = std::clamp(out.saturationDrive * polish * (settings.proCleanMixEnabled ? 0.35f : 1.0f), 0.0f, 1.0f);
        out.recommendedDeEss = std::clamp(out.recommendedDeEss * polish, 0.0f, 1.0f);
        out.recommendedOtt = std::clamp(out.recommendedOtt * polish * (settings.proCleanMixEnabled ? 0.50f : 1.0f), 0.0f, 1.0f);
        out.recommendedAirLiftDb = std::clamp(out.recommendedAirLiftDb * polish, 0.0f, 3.5f);

        // Mix-Wide Low-Mid Mud Vacuum (200-450 Hz): co-occurrence-weighted so non-overlapping sections don't over-carve
        if (settings.mudVacuumAmount > 0.01f && self.isActive &&
            self.role != InstrumentRole::Kick && self.role != InstrumentRole::Sub808)
        {
            float mixLowMid = mixAvgBands[2]; // 200-500 Hz mix-wide density
            if (settings.coOccurrenceMatrix.size() == n * n)
            {
                float coSum = 0.0f, coWSum = 0.0f;
                for (size_t i = 0; i < n; ++i)
                {
                    if (!tracks[i].isActive || tracks[i].role == InstrumentRole::MasterBus)
                        continue;
                    const float w = getCoOcc(selfIdx, i);
                    coSum  += tracks[i].bandEnergies[2] * w;
                    coWSum += w;
                }
                if (coWSum > 0.01f)
                    mixLowMid = coSum / coWSum;
            }
            const float selfLowMid = self.bandEnergies[2];
            if (mixLowMid > 0.16f && selfLowMid > 0.14f)
            {
                const float mudExcess = std::clamp((mixLowMid - 0.14f) * 3.8f + (selfLowMid - 0.14f) * 2.2f, 0.0f, 1.0f);
                out.mudVacuumDipDb = std::clamp(-4.5f * mudExcess * settings.mudVacuumAmount * polish, -4.5f, 0.0f);
            }
        }

        // v74.0 Polyphonic Chord-Register & Low-Interval Mud Solver (158-316 Hz across Piano/Guitar/Pads)
        out.lowIntervalMudDipDb = 0.0f;
        {
            auto isPolyHarmonic = [](InstrumentRole r) noexcept {
                return r == InstrumentRole::PianoKeys || r == InstrumentRole::OrganRhodes
                    || r == InstrumentRole::Guitar || r == InstrumentRole::AcousticGuitar
                    || r == InstrumentRole::ElectricGuitar || r == InstrumentRole::SupersawChords
                    || r == InstrumentRole::PadFXRiser;
            };
            if (self.isActive && isPolyHarmonic(self.role))
            {
                int polyCount = 0;
                float polyLowMidSum = 0.0f;
                for (const auto& t : tracks)
                {
                    if (!t.isActive || !isPolyHarmonic(t.role))
                        continue;
                    ++polyCount;
                    polyLowMidSum += t.bands24[8] + t.bands24[9] + t.bands24[10] + t.bands24[11];
                }
                const float selfLoMid = self.bands24[8] + self.bands24[9] + self.bands24[10] + self.bands24[11];
                if (polyCount >= 2 && polyLowMidSum > 0.36f && selfLoMid > 0.16f)
                    out.lowIntervalMudDipDb = -std::clamp((selfLoMid - 0.14f) * 8.5f * polish, 0.6f, 3.2f);
            }
        }

        // AI Parallel "NY Punch" Compression (PLR-adaptive electronic density)
        out.parallelMakeupTrimDb = 0.0f;
        if (settings.parallelPunchAmount > 0.01f && self.isActive && self.role != InstrumentRole::MasterBus)
        {
            const float roleNy = (self.role == InstrumentRole::Kick || self.role == InstrumentRole::SnareClap) ? 0.90f
                               : (self.role == InstrumentRole::BassReese || self.role == InstrumentRole::VocalLead) ? 0.70f
                               : (self.role == InstrumentRole::PluckArp) ? 0.50f : 0.20f;
            const float plrFactor = std::clamp((self.dynamicRangePlr - 5.0f) / 10.0f, 0.25f, 1.15f);
            out.parallelCrushMix = std::clamp(roleNy * plrFactor * settings.parallelPunchAmount * polish * 0.42f, 0.0f, 0.45f);
            // v74.0 Loudness-Compensated Parallel Processing: keep perceived fader level constant
            if (out.parallelCrushMix > 0.01f)
                out.parallelMakeupTrimDb = std::clamp(-out.parallelCrushMix * 2.8f, -1.6f, 0.0f);
        }

        // AI Mono-Safe Stereo Doubler (micro-pitch shimmer for narrow mono Vocals/Plucks/Leads)
        out.doublerDropBoost = 0.0f;
        out.doublerConsonantDuck = 0.0f;
        if (settings.doublerAmount > 0.01f && self.isActive && self.stereoCorrelation > 0.72f &&
            (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::PluckArp || self.role == InstrumentRole::SupersawChords))
        {
            const float monoNarrow = std::clamp((self.stereoCorrelation - 0.70f) / 0.30f, 0.0f, 1.0f);
            if (self.role == InstrumentRole::VocalLead)
            {
                if (out.detectedSection == MixSection::Drop)
                    out.doublerDropBoost = 0.10f * polish;
                out.doublerConsonantDuck = (settings.vocalCleanEnabled || out.recommendedDeEss > 0.20f) ? 0.55f : 0.25f;
            }
            out.doublerMix = std::clamp(monoNarrow * settings.doublerAmount * polish * 0.36f + out.doublerDropBoost, 0.0f, 0.38f);
        }

        // v72.0 AI Micro-Timing & Groove Pocket Alignment
        {
            float kickTr = 0.5f;
            for (const auto& t : tracks)
            {
                if (t.isActive && t.role == InstrumentRole::Kick)
                {
                    kickTr = t.transientRatio;
                    break;
                }
            }
            const auto pocket = computePocketAlignment(static_cast<float>(settings.bpm),
                                                       static_cast<int>(self.role),
                                                       kickTr,
                                                       self.transientRatio);
            out.recommendedPocketDelayMs = pocket.pocketOffsetMs;
        }

        // 19. v9.0 / v58.0 Subtle AI Contrast-Panned Space (gentle ±0.35x keeps stereo room balanced)
        if (settings.contrastSpaceEnabled && std::abs(out.recommendedPan) > 0.12f)
            out.contrastSpacePan = std::clamp(-out.recommendedPan * 0.35f, -0.45f, 0.45f);
        else
            out.contrastSpacePan = 0.0f;

        out.buildupHpfTargetHz = 0.0f;

        if (settings.stemRemixEnabled && self.isActive && n == 1)
        {
            // Standalone single-track 4-Stem AI Re-Mixer only
            const float lowE = self.bandEnergies[0] + self.bandEnergies[1];
            const float midE = self.bandEnergies[3] + self.bandEnergies[4];
            const float hiE  = self.bandEnergies[5] + self.bandEnergies[6] + self.bandEnergies[7];
            out.stemRemixGainsDb[0] = std::clamp((0.30f - lowE) * 9.0f, -3.5f, 3.5f); // Bass stem
            out.stemRemixGainsDb[1] = std::clamp((0.40f - self.transientRatio) * 5.0f, -2.5f, 3.0f); // Drums/Transients
            out.stemRemixGainsDb[2] = std::clamp((0.28f - midE) * 8.0f, -3.0f, 3.0f); // Center Vocals/Lead
            out.stemRemixGainsDb[3] = std::clamp((0.24f - hiE)  * 8.0f, -3.0f, 3.5f); // Wide Synths/Sides
        }

        // 20. v12.0 INTELLIGENT AI 6-BAND COMPLEMENTARY POCKET EQ (Makes room for every track!)
        //     Bands: 0=65Hz (Sub), 1=160Hz (Weight), 2=400Hz (Mud/Body), 3=1.2kHz (Mid), 4=3.5kHz (Presence), 5=9.5kHz (Air)
        out.aiEq6Db.fill(0.0f);
        if (settings.aiEqAmount > 0.01f && self.isActive)
        {
            const float eqScale = std::clamp(settings.aiEqAmount * polish, 0.0f, 1.2f);
            // 20a. Role signature "hero lane" template (gentle boosts in own lane, cleans unused lanes)
            std::array<float, 6> roleCurve {};
            switch (self.role)
            {
                case InstrumentRole::Sub808:         roleCurve = { +2.2f, -1.6f, -2.5f, -1.8f, -1.5f, -1.0f }; break;
                case InstrumentRole::Kick:           roleCurve = { +2.0f, -1.2f, -2.4f, -0.6f, +1.5f,  0.0f }; break;
                case InstrumentRole::BassReese:      roleCurve = { -1.4f, +2.0f, -1.2f, +1.6f, -1.4f, -0.8f }; break;
                case InstrumentRole::VocalLead:      roleCurve = { -2.8f, -1.6f, -1.4f, +0.8f, +2.6f, +1.8f }; break;
                case InstrumentRole::SnareClap:      roleCurve = { -2.2f, +1.4f, -1.5f, +0.6f, +2.0f, +1.2f }; break;
                case InstrumentRole::PluckArp:       roleCurve = { -2.5f, -1.4f, -0.8f, +1.5f, +1.0f, +1.0f }; break;
                case InstrumentRole::SupersawChords: roleCurve = { -2.6f, -1.2f, -1.6f, +1.2f, -1.2f, +2.0f }; break;
                case InstrumentRole::HiHatPerc:      roleCurve = { -3.5f, -2.8f, -2.2f, -0.8f, +0.8f, +2.4f }; break;
                case InstrumentRole::PadFXRiser:     roleCurve = { -2.8f, -1.5f, -1.8f, -0.5f, -2.0f, +1.2f }; break;
                case InstrumentRole::PianoKeys:      roleCurve = { -2.4f, -0.8f, -1.6f, +1.2f, +1.0f, +1.2f }; break;
                case InstrumentRole::Guitar:         roleCurve = { -2.8f, -1.6f, -1.4f, +1.6f, +1.2f, +0.6f }; break;
                case InstrumentRole::StringsBrass:   roleCurve = { -2.8f, -1.2f, -1.4f, +1.0f, -1.6f, +1.6f }; break;
                case InstrumentRole::AcousticGuitar: roleCurve = { -3.0f, -1.4f, -1.6f, +1.4f, +1.2f, +1.5f }; break;
                case InstrumentRole::ElectricBass:   roleCurve = { +0.8f, +2.0f, -1.4f, +1.6f, -1.2f, -1.0f }; break;
                case InstrumentRole::BackingVocals:  roleCurve = { -3.2f, -2.0f, -1.8f, +0.4f, -1.5f, +1.8f }; break;
                case InstrumentRole::LeadSynth:      roleCurve = { -2.6f, -1.2f, -1.2f, +1.6f, +1.8f, +1.2f }; break;
                case InstrumentRole::Percussion:     roleCurve = { -3.2f, -1.8f, -1.2f, +0.8f, +1.4f, +1.8f }; break;
                case InstrumentRole::BrassHorns:     roleCurve = { -2.8f, -0.8f, -1.4f, +1.8f, +1.2f, +0.8f }; break;
                case InstrumentRole::ChoirEnsemble:  roleCurve = { -3.0f, -1.8f, -2.0f, +0.8f, -1.4f, +2.0f }; break;
                case InstrumentRole::OrganRhodes:    roleCurve = { -2.4f, +0.6f, -1.2f, +1.2f, +0.8f, +0.6f }; break;
                case InstrumentRole::ElectricGuitar: roleCurve = { -3.0f, -1.2f, -1.8f, +1.6f, +1.8f, +0.4f }; break;
                case InstrumentRole::StringsSolo:    roleCurve = { -2.8f, -0.8f, -1.2f, +1.4f, +1.0f, +1.6f }; break;
                case InstrumentRole::Toms808Tom:     roleCurve = { +0.8f, +1.8f, -1.8f, +0.6f, +1.2f,  0.0f }; break;
                case InstrumentRole::SubBassSynth:   roleCurve = { +0.4f, +1.8f, -1.4f, +1.4f, -1.2f, -0.8f }; break;
                case InstrumentRole::CymbalsCrash:   roleCurve = { -3.5f, -3.0f, -2.5f, -1.2f, -1.0f, +2.2f }; break;
                case InstrumentRole::FluteWoodwinds: roleCurve = { -3.0f, -1.6f, -1.2f, +1.4f, +1.0f, +1.8f }; break;
                case InstrumentRole::HarpPlucked:    roleCurve = { -2.8f, -1.2f, -1.4f, +1.4f, +1.2f, +1.6f }; break;
                case InstrumentRole::FoleyAmbience:   roleCurve = { -3.2f, -2.0f, -2.2f,  0.0f, -1.4f, +1.2f }; break;
                case InstrumentRole::ArpSequence:     roleCurve = { -2.6f, -1.4f, -1.2f, +1.5f, +1.2f, +1.2f }; break;
                case InstrumentRole::BackgroundNoise: roleCurve = { -3.5f, -2.5f, -2.2f, -0.8f, -2.4f, +0.4f }; break;
                case InstrumentRole::DrumLoop:       roleCurve = { +1.6f, -0.6f, -1.8f, +0.4f, +1.4f, +1.2f }; break;
                case InstrumentRole::DrumBus:        roleCurve = { +1.0f, -0.5f, -1.2f, +0.3f, +1.0f, +0.9f }; break;
                case InstrumentRole::BassBus:        roleCurve = { +1.2f, +0.6f, -1.4f, -0.8f, -1.0f, -0.8f }; break;
                case InstrumentRole::SynthBus:       roleCurve = { -2.2f, -1.0f, -1.2f, +0.8f, -0.6f, +1.2f }; break;
                case InstrumentRole::VocalBus:       roleCurve = { -2.4f, -1.2f, -1.0f, +0.6f, +1.8f, +1.4f }; break;
                case InstrumentRole::FXBus:          roleCurve = { -2.6f, -1.2f, -1.4f, -0.4f, -1.4f, +1.0f }; break;
                case InstrumentRole::MasterBus:      roleCurve = { +0.6f, -0.4f, -0.6f, +0.2f, +0.5f, +0.8f }; break;
                default:                             roleCurve = {  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f }; break;
            }

            // 20b. Cross-track complementary pocket allocation:
            //      Check if higher-priority or stronger tracks occupy each of the 6 frequency lanes.
            //      If another track owns a lane, carve a clean pocket here; if uncontested, keep/lift hero lane!
            auto mapBand6 = [](const std::array<float, kNumFreqBands>& b8, int idx6) -> float {
                switch (idx6)
                {
                    case 0: return b8[0];
                    case 1: return b8[1];
                    case 2: return b8[2];
                    case 3: return 0.5f * (b8[3] + b8[4]);
                    case 4: return b8[5];
                    default: return 0.5f * (b8[6] + b8[7]);
                }
            };

            std::array<float, 6> rivalPressure {};
            if (self.role != InstrumentRole::MasterBus)
            {
                for (size_t j = 0; j < n; ++j)
                {
                    if (j == selfIdx || !tracks[j].isActive || tracks[j].role == InstrumentRole::MasterBus)
                        continue;

                    const int selfPri = effectiveTrackPriority(self);
                    const int otherPri = effectiveTrackPriority(tracks[j]);
                    const bool otherHigher = (otherPri > selfPri) ||
                                             (otherPri == selfPri && tracks[j].instanceId < self.instanceId);
                    if (!otherHigher)
                        continue;
                    const float cOcc = getCoOcc(selfIdx, j);
                    if (cOcc < 0.08f)
                        continue;

                    // Weight carve stronger when tracks sit close in the stereo field
                    const float panDist = std::abs(pan[selfIdx] - pan[j]);
                    const float prox = (0.45f + 0.55f * std::exp(-(panDist * panDist) / (2.0f * 0.60f * 0.60f))) * cOcc;
                    const float priScale = std::clamp(0.65f + 0.12f * static_cast<float>(otherPri - selfPri), 0.5f, 1.35f);

                    for (int k = 0; k < 6; ++k)
                    {
                        const float selfE = mapBand6(self.bandEnergies, k);
                        const float otherE = mapBand6(tracks[j].bandEnergies, k);
                        const float overlap = std::sqrt(std::max(0.0f, selfE * otherE));
                        if (overlap > 0.06f && otherE > 0.08f)
                            rivalPressure[static_cast<size_t>(k)] = std::max(
                                rivalPressure[static_cast<size_t>(k)],
                                (overlap - 0.05f) * prox * priScale);
                    }
                }
            }

            for (int k = 0; k < 6; ++k)
            {
                const float carveSlope = settings.naturalUnmaskEnabled ? -4.2f : -6.2f;
                const float carveDb = std::max(settings.naturalUnmaskEnabled ? -3.0f : -5.0f, carveSlope * rivalPressure[static_cast<size_t>(k)]);
                float combined = (roleCurve[static_cast<size_t>(k)] + carveDb) * eqScale;
                const float minEq = settings.naturalUnmaskEnabled ? -3.8f : -5.5f;
                out.aiEq6Db[static_cast<size_t>(k)] = std::clamp(combined, minEq, 3.2f);
            }

            // Key-aware root protection: never hollow out the band carrying this track's fundamental note
            if (self.fundamentalHz >= 32.0f)
            {
                const int rootBand6 = (self.fundamentalHz < 105.0f) ? 0
                                    : (self.fundamentalHz < 260.0f) ? 1
                                    : (self.fundamentalHz < 700.0f) ? 2
                                    : (self.fundamentalHz < 2200.0f) ? 3
                                    : (self.fundamentalHz < 6000.0f) ? 4 : 5;
                out.aiEq6Db[static_cast<size_t>(rootBand6)] = std::max(
                    out.aiEq6Db[static_cast<size_t>(rootBand6)], -1.0f);
            }

            // 20c. v25.2 Intelligent Mix-Placement Auto-EQ (Stereo L/R + Depth + Center Hero separation)
            if (settings.autoEqPlacementEnabled && self.role != InstrumentRole::MasterBus)
            {
                // v29.5/v35.0 Kick vs Sub/Bass fundamental separation: use gentle -0.4 dB static trim when dynamic 65 Hz pocket is active
                if (self.role == InstrumentRole::Sub808 || self.role == InstrumentRole::BassReese || self.role == InstrumentRole::BassBus)
                {
                    bool kickActive = false;
                    for (const auto& t : tracks)
                        if (t.isActive && (t.role == InstrumentRole::Kick || t.role == InstrumentRole::DrumLoop)) { kickActive = true; break; }
                    if (kickActive && settings.proCleanMixEnabled)
                    {
                        const float staticCut = (settings.sidechainAmount > 0.10f) ? 0.4f : 1.8f;
                        out.aiEq6Db[0] = std::clamp(out.aiEq6Db[0] - staticCut * eqScale, -5.5f, 3.2f);
                    }
                }
                const bool isLowAnchor = (self.role == InstrumentRole::Kick ||
                                          self.role == InstrumentRole::Sub808 ||
                                          self.role == InstrumentRole::BassReese);
                if (!isLowAnchor && std::abs(out.recommendedPan) > 0.25f)
                {
                    // Clean low-end off wide L/R instruments so center Kick/Bass stay punchy
                    out.aiEq6Db[0] = std::clamp(out.aiEq6Db[0] - 0.8f * eqScale, -5.5f, 3.2f);
                    out.aiEq6Db[1] = std::clamp(out.aiEq6Db[1] - 0.5f * eqScale, -5.5f, 3.2f);
                    // Complementary Left vs Right mid/presence pocket so L & R instruments don't mask
                    if (out.recommendedPan < 0.0f)
                    {
                        out.aiEq6Db[3] = std::clamp(out.aiEq6Db[3] + 0.75f * eqScale, -5.5f, 3.2f);
                        out.aiEq6Db[4] = std::clamp(out.aiEq6Db[4] - 0.65f * eqScale, -5.5f, 3.2f);
                    }
                    else
                    {
                        out.aiEq6Db[3] = std::clamp(out.aiEq6Db[3] - 0.65f * eqScale, -5.5f, 3.2f);
                        out.aiEq6Db[4] = std::clamp(out.aiEq6Db[4] + 0.75f * eqScale, -5.5f, 3.2f);
                    }
                }
                if (out.recommendedDepth > 0.45f && self.role != InstrumentRole::VocalLead && self.userPriority != 1)
                {
                    // Push background/deep instruments slightly back so Lead/Hero sits in front
                    out.aiEq6Db[4] = std::clamp(out.aiEq6Db[4] - 0.8f * eqScale, -5.5f, 3.2f);
                    out.aiEq6Db[5] = std::clamp(out.aiEq6Db[5] - 0.4f * eqScale, -5.5f, 3.2f);
                }
                else if (self.role == InstrumentRole::VocalLead || self.userPriority == 1)
                {
                    // Center/Hero focus: clean 400Hz mud, gentle presence lift
                    out.aiEq6Db[2] = std::clamp(out.aiEq6Db[2] - 0.5f * eqScale, -5.5f, 3.2f);
                    out.aiEq6Db[4] = std::clamp(out.aiEq6Db[4] + 0.5f * eqScale, -5.5f, 3.2f);
                }
            }

            // 20d. v27.0 Deep Self-Spectral Balance EQ (compares track's own 6-band energy & spectral tilt vs ideal studio profile)
            if (settings.deepSpectralBalanceEnabled && self.role != InstrumentRole::MasterBus)
            {
                std::array<float, 6> ideal6 {};
                switch (self.role)
                {
                    case InstrumentRole::Sub808:         ideal6 = { 0.55f, 0.28f, 0.06f, 0.02f, 0.01f, 0.00f }; break;
                    case InstrumentRole::Kick:           ideal6 = { 0.42f, 0.32f, 0.09f, 0.04f, 0.04f, 0.01f }; break;
                    case InstrumentRole::BassReese:      ideal6 = { 0.24f, 0.32f, 0.18f, 0.10f, 0.04f, 0.01f }; break;
                    case InstrumentRole::VocalLead:      ideal6 = { 0.01f, 0.05f, 0.14f, 0.27f, 0.22f, 0.06f }; break;
                    case InstrumentRole::SnareClap:      ideal6 = { 0.02f, 0.10f, 0.16f, 0.16f, 0.20f, 0.10f }; break;
                    case InstrumentRole::PluckArp:       ideal6 = { 0.01f, 0.06f, 0.16f, 0.25f, 0.18f, 0.06f }; break;
                    case InstrumentRole::SupersawChords: ideal6 = { 0.02f, 0.08f, 0.16f, 0.22f, 0.18f, 0.09f }; break;
                    case InstrumentRole::HiHatPerc:      ideal6 = { 0.00f, 0.01f, 0.02f, 0.06f, 0.20f, 0.30f }; break;
                    case InstrumentRole::PadFXRiser:     ideal6 = { 0.02f, 0.09f, 0.16f, 0.20f, 0.15f, 0.08f }; break;
                    case InstrumentRole::PianoKeys:      ideal6 = { 0.03f, 0.13f, 0.20f, 0.22f, 0.12f, 0.04f }; break;
                    case InstrumentRole::Guitar:         ideal6 = { 0.01f, 0.08f, 0.18f, 0.24f, 0.17f, 0.05f }; break;
                    case InstrumentRole::StringsBrass:   ideal6 = { 0.02f, 0.10f, 0.18f, 0.24f, 0.15f, 0.06f }; break;
                    case InstrumentRole::AcousticGuitar: ideal6 = { 0.01f, 0.09f, 0.17f, 0.23f, 0.18f, 0.08f }; break;
                    case InstrumentRole::ElectricBass:   ideal6 = { 0.28f, 0.34f, 0.16f, 0.11f, 0.04f, 0.01f }; break;
                    case InstrumentRole::BackingVocals:  ideal6 = { 0.01f, 0.04f, 0.12f, 0.24f, 0.20f, 0.09f }; break;
                    case InstrumentRole::LeadSynth:      ideal6 = { 0.01f, 0.07f, 0.16f, 0.26f, 0.22f, 0.08f }; break;
                    case InstrumentRole::Percussion:     ideal6 = { 0.01f, 0.04f, 0.10f, 0.18f, 0.22f, 0.20f }; break;
                    case InstrumentRole::BrassHorns:     ideal6 = { 0.02f, 0.10f, 0.18f, 0.28f, 0.18f, 0.06f }; break;
                    case InstrumentRole::ChoirEnsemble:  ideal6 = { 0.01f, 0.06f, 0.14f, 0.24f, 0.18f, 0.12f }; break;
                    case InstrumentRole::OrganRhodes:    ideal6 = { 0.03f, 0.16f, 0.22f, 0.22f, 0.14f, 0.05f }; break;
                    case InstrumentRole::ElectricGuitar: ideal6 = { 0.01f, 0.10f, 0.18f, 0.26f, 0.20f, 0.05f }; break;
                    case InstrumentRole::StringsSolo:    ideal6 = { 0.01f, 0.08f, 0.18f, 0.26f, 0.18f, 0.10f }; break;
                    case InstrumentRole::Toms808Tom:     ideal6 = { 0.18f, 0.30f, 0.16f, 0.10f, 0.08f, 0.02f }; break;
                    case InstrumentRole::SubBassSynth:   ideal6 = { 0.22f, 0.32f, 0.20f, 0.14f, 0.06f, 0.01f }; break;
                    case InstrumentRole::CymbalsCrash:   ideal6 = { 0.00f, 0.01f, 0.02f, 0.06f, 0.18f, 0.32f }; break;
                    case InstrumentRole::FluteWoodwinds: ideal6 = { 0.00f, 0.04f, 0.14f, 0.28f, 0.22f, 0.12f }; break;
                    case InstrumentRole::HarpPlucked:    ideal6 = { 0.01f, 0.08f, 0.18f, 0.25f, 0.18f, 0.10f }; break;
                    case InstrumentRole::FoleyAmbience:   ideal6 = { 0.01f, 0.06f, 0.14f, 0.20f, 0.16f, 0.12f }; break;
                    case InstrumentRole::ArpSequence:     ideal6 = { 0.01f, 0.07f, 0.16f, 0.26f, 0.18f, 0.08f }; break;
                    case InstrumentRole::BackgroundNoise: ideal6 = { 0.01f, 0.05f, 0.12f, 0.18f, 0.16f, 0.14f }; break;
                    case InstrumentRole::DrumLoop:       ideal6 = { 0.18f, 0.18f, 0.13f, 0.11f, 0.13f, 0.09f }; break;
                    default:                             ideal6 = { 0.10f, 0.12f, 0.14f, 0.16f, 0.14f, 0.08f }; break;
                }
                for (int k = 0; k < 6; ++k)
                {
                    const float actual = mapBand6(self.bandEnergies, k);
                    const float diff = ideal6[static_cast<size_t>(k)] - actual; // >0 means deficit (boost), <0 means excess (cut)
                    const float corrDb = std::clamp(diff * 11.0f, -2.2f, 2.0f) * 0.65f * eqScale;
                    out.aiEq6Db[static_cast<size_t>(k)] = std::clamp(out.aiEq6Db[static_cast<size_t>(k)] + corrDb, -5.5f, 3.2f);
                }
                // Spectral tilt correction for overly dark/muddy (<-5 dB) or overly thin/bright (>+4 dB) non-sub tracks
                if (self.role != InstrumentRole::Sub808 && self.role != InstrumentRole::Kick && self.role != InstrumentRole::HiHatPerc)
                {
                    if (self.spectralTiltDb < -5.0f)
                    {
                        const float darkAmt = std::clamp((-5.0f - self.spectralTiltDb) / 6.0f, 0.0f, 1.0f);
                        out.aiEq6Db[2] = std::clamp(out.aiEq6Db[2] - 0.9f * darkAmt * eqScale, -5.5f, 3.2f);
                        out.aiEq6Db[4] = std::clamp(out.aiEq6Db[4] + 0.9f * darkAmt * eqScale, -5.5f, 3.2f);
                    }
                    else if (self.spectralTiltDb > 4.5f)
                    {
                        const float brightAmt = std::clamp((self.spectralTiltDb - 4.5f) / 6.0f, 0.0f, 1.0f);
                        out.aiEq6Db[1] = std::clamp(out.aiEq6Db[1] + 0.7f * brightAmt * eqScale, -5.5f, 3.2f);
                        out.aiEq6Db[5] = std::clamp(out.aiEq6Db[5] - 0.9f * brightAmt * eqScale, -5.5f, 3.2f);
                    }
                }
            }
            // 20d2. v35.0 / v45.0 Master Bus Continuous 24-Band Reference Tonal Matching & Genre-Calibrated Master Target EQ
            if (self.role == InstrumentRole::MasterBus && self.isActive)
            {
                if (settings.hasReferenceTarget)
                {
                    double ref24Sum = 0.0;
                    double self24Sum = 0.0;
                    for (int b = 0; b < kNumBands24; ++b)
                    {
                        ref24Sum += settings.refBands24[static_cast<size_t>(b)];
                        self24Sum += self.bands24[static_cast<size_t>(b)];
                    }
                    const float refMatch = std::clamp(settings.refMatchAmount, 0.0f, 1.0f);
                    if (ref24Sum > 0.05 && self24Sum > 0.05)
                    {
                        computeRefMatch24(self.bands24, settings.refBands24, refMatch * eqScale,
                                          out.aiEq6Db, out.surgicalUnmaskFreqHz, out.surgicalUnmaskDipDb);
                    }
                    else
                    {
                        for (int k = 0; k < 6; ++k)
                        {
                            const float target6 = mapBand6(settings.refBands, k);
                            const float actual6 = mapBand6(self.bandEnergies, k);
                            out.aiEq6Db[static_cast<size_t>(k)] = std::clamp((target6 - actual6) * 9.0f * eqScale * (0.4f + 0.6f * refMatch), -2.8f, 2.8f);
                        }
                    }
                }
                else if (settings.deepSpectralBalanceEnabled)
                {
                    std::array<float, 6> masterTarget {};
                    switch (settings.genre)
                    {
                        case GenreProfile::TechnoHouse:         masterTarget = { 0.24f, 0.20f, 0.16f, 0.14f, 0.14f, 0.08f }; break;
                        case GenreProfile::MelodicEDM:          masterTarget = { 0.21f, 0.18f, 0.17f, 0.16f, 0.16f, 0.09f }; break;
                        case GenreProfile::DnBDubstepTrap:      masterTarget = { 0.27f, 0.19f, 0.14f, 0.14f, 0.15f, 0.10f }; break;
                        case GenreProfile::PopRnBVocal:         masterTarget = { 0.20f, 0.18f, 0.16f, 0.18f, 0.18f, 0.10f }; break;
                        case GenreProfile::HipHop808Drill:      masterTarget = { 0.28f, 0.18f, 0.14f, 0.16f, 0.15f, 0.09f }; break;
                        case GenreProfile::RockIndieLive:       masterTarget = { 0.19f, 0.20f, 0.18f, 0.18f, 0.16f, 0.09f }; break;
                        case GenreProfile::CinematicOrchestral: masterTarget = { 0.21f, 0.22f, 0.19f, 0.16f, 0.13f, 0.09f }; break;
                        default:                                masterTarget = { 0.20f, 0.21f, 0.18f, 0.16f, 0.14f, 0.08f }; break;
                    }
                    for (int k = 0; k < 6; ++k)
                    {
                        const float actual6 = mapBand6(self.bandEnergies, k);
                        const float corrDb = std::clamp((masterTarget[static_cast<size_t>(k)] - actual6) * 7.5f * eqScale, -1.5f, 1.5f);
                        out.aiEq6Db[static_cast<size_t>(k)] = std::clamp(corrDb, -1.5f, 1.5f);
                    }
                    // v57.0: Residual Spectral Tilt macro finish on Master Bus
                    if (self.isActive && self.spectralTiltDb < -4.5f)
                    {
                        const float tiltLift = std::clamp((-4.5f - self.spectralTiltDb) * 0.14f, 0.0f, 0.8f);
                        out.aiEq6Db[5] = std::clamp(out.aiEq6Db[5] + tiltLift, -1.8f, 2.2f);
                    }
                    else if (self.isActive && self.spectralTiltDb > 3.5f)
                    {
                        const float warmCut = std::clamp((self.spectralTiltDb - 3.5f) * 0.14f, 0.0f, 0.8f);
                        out.aiEq6Db[5] = std::clamp(out.aiEq6Db[5] - warmCut, -2.0f, 1.8f);
                    }
                }
            }

            // 20e. v28.0 24-Band (1/3-Octave) Pinpoint Honk/Boxiness Check + Pass-2 Post-EQ Gain Re-Leveling
            if (settings.deepSpectralBalanceEnabled && self.role != InstrumentRole::MasterBus)
            {
                // Detect narrow 1/3-octave boxiness spike around 224-447 Hz (bands 10..12) if 24-band data is populated
                const float boxPeak = std::max({ self.bands24[10], self.bands24[11], self.bands24[12] });
                const float boxBase = 0.5f * (self.bands24[8] + self.bands24[14]) + 1e-4f;
                if (boxPeak > boxBase * 2.2f && boxPeak > 0.08f)
                    out.aiEq6Db[2] = std::clamp(out.aiEq6Db[2] - 1.1f * eqScale, -5.5f, 3.2f);
            }

            // 20f. v29.9 Zero-Boost 65 Hz Safety Cap on non-bass roles in Pro Clean Mix
            if (settings.proCleanMixEnabled &&
                self.role != InstrumentRole::Kick && self.role != InstrumentRole::Sub808 &&
                self.role != InstrumentRole::BassReese && self.role != InstrumentRole::BassBus &&
                self.role != InstrumentRole::DrumLoop && self.role != InstrumentRole::DrumBus &&
                self.role != InstrumentRole::MasterBus)
            {
                out.aiEq6Db[0] = std::min(out.aiEq6Db[0], 0.0f);
            }

            // 20g. v30.6 Dense-Mix 160-400 Hz Mud Build-Up Guard + Harshness-Aware Presence Cap
            if (settings.proCleanMixEnabled && self.role != InstrumentRole::MasterBus)
            {
                const bool isAnchorRole = (self.role == InstrumentRole::Kick ||
                                           self.role == InstrumentRole::Sub808 ||
                                           self.role == InstrumentRole::BassReese ||
                                           self.role == InstrumentRole::BassBus);
                if (!isAnchorRole)
                {
                    int mudCrowding = 0;
                    for (size_t j = 0; j < n; ++j)
                    {
                        if (!tracks[j].isActive || tracks[j].role == InstrumentRole::MasterBus ||
                            tracks[j].role == InstrumentRole::Kick || tracks[j].role == InstrumentRole::Sub808)
                            continue;
                        if ((tracks[j].bandEnergies[1] + tracks[j].bandEnergies[2]) > 0.22f)
                            ++mudCrowding;
                    }
                    if (mudCrowding >= 4 && (self.bandEnergies[1] + self.bandEnergies[2]) > 0.20f)
                    {
                        const float crowdCarve = std::clamp(0.35f * static_cast<float>(mudCrowding - 3), 0.35f, 1.2f) * eqScale;
                        out.aiEq6Db[1] = std::clamp(out.aiEq6Db[1] - crowdCarve * 0.65f, -5.5f, 3.2f);
                        out.aiEq6Db[2] = std::clamp(out.aiEq6Db[2] - crowdCarve, -5.5f, 3.2f);
                    }
                }
                // Prevent positive 3.5 kHz boost when track already has elevated 2.5-5.5 kHz energy
                if (self.bandEnergies[5] > 0.24f && out.aiEq6Db[4] > 0.0f)
                    out.aiEq6Db[4] = 0.0f;
            }
        }

        // v51.0: Harmonic-free sub rescue via clean 65 Hz Pultec/low-shelf boost when bass lacks sub fundamental
        if (self.isActive && isBassFamilyRole(self.role) && self.bandEnergies[0] < 0.22f && out.aiEq6Db[0] < 2.2f)
        {
            const float subNeed = std::clamp((0.22f - self.bandEnergies[0]) / 0.16f, 0.0f, 1.0f);
            out.aiEq6Db[0] = std::clamp(out.aiEq6Db[0] + subNeed * 1.8f, -5.5f, 2.8f);
        }

        // v69.0: Combined 6-Band + 24-Band Spectral Cut Budget (>= -6.5 dB) prevents hollowing out supporting instruments
        if (self.isActive && self.role != InstrumentRole::MasterBus)
        {
            static constexpr int kB24Start[4] = { 4, 8, 12, 17 };
            static constexpr int kB24End[4]   = { 7, 11, 16, 20 };
            for (int k = 1; k <= 4; ++k)
            {
                if (out.aiEq6Db[static_cast<size_t>(k)] < 0.0f)
                {
                    float sum24 = 0.0f;
                    const int sB = kB24Start[k - 1], eB = kB24End[k - 1];
                    for (int b = sB; b <= eB; ++b)
                        sum24 += out.unmask24Db[static_cast<size_t>(b)];
                    const float avg24 = sum24 / static_cast<float>(eB - sB + 1);
                    if (out.aiEq6Db[static_cast<size_t>(k)] + avg24 < -6.5f)
                        out.aiEq6Db[static_cast<size_t>(k)] = std::min(0.0f, -6.5f - avg24);
                }
            }
        }

        // Pass-2 Post-EQ Predicted RMS & Loudness Compensation:
        // Evaluates combined 6-Band EQ + 24-Band Surgical cuts + HPF rolloff + Mud Vacuum + Air Lift!
        float totalPreCompEqShiftDb = 0.0f;
        if (self.isActive && self.role != InstrumentRole::MasterBus)
        {
            const float w[6] = {
                self.bandEnergies[0],
                self.bandEnergies[1],
                self.bandEnergies[2],
                0.5f * (self.bandEnergies[3] + self.bandEnergies[4]),
                self.bandEnergies[5],
                0.5f * (self.bandEnergies[6] + self.bandEnergies[7])
            };
            for (int k = 0; k < 6; ++k)
                totalPreCompEqShiftDb += w[k] * out.aiEq6Db[static_cast<size_t>(k)];

            float sum24 = 0.0f, dot24 = 0.0f;
            for (int b = 0; b < kNumBands24; ++b)
            {
                sum24 += self.bands24[static_cast<size_t>(b)];
                dot24 += self.bands24[static_cast<size_t>(b)] * out.unmask24Db[static_cast<size_t>(b)];
            }
            if (sum24 > 0.05f)
                totalPreCompEqShiftDb += dot24 / sum24;
            if (out.recommendedHpfHz >= 50.0f)
            {
                const float hpfFrac0 = std::clamp((out.recommendedHpfHz - 25.0f) / 65.0f, 0.0f, 1.0f);
                const float hpfFrac1 = std::clamp((out.recommendedHpfHz - 95.0f) / 110.0f, 0.0f, 1.0f);
                totalPreCompEqShiftDb -= (self.bandEnergies[0] * hpfFrac0 + self.bandEnergies[1] * hpfFrac1 * 0.6f) * 5.5f;
            }
            totalPreCompEqShiftDb += self.bandEnergies[2] * out.mudVacuumDipDb * 0.65f;
            totalPreCompEqShiftDb += 0.5f * (self.bandEnergies[6] + self.bandEnergies[7]) * out.recommendedAirLiftDb * 0.65f;
            totalPreCompEqShiftDb = std::clamp(totalPreCompEqShiftDb, -7.5f, 4.5f);

            if (settings.autoGainAmount > 0.01f && self.rmsDb > -48.0f)
                out.recommendedGainDb = std::clamp(out.recommendedGainDb - totalPreCompEqShiftDb * 0.65f * settings.autoGainAmount, -10.5f, 10.5f);
        }

        // 21. v12.0 INTELLIGENT AI ADAPTIVE CHANNEL COMPRESSOR (Role + Crest + Mix-Crowd Aware!)
        out.aiCompMix = 0.0f;
        out.aiCompMakeupDb = 0.0f;
        if (settings.aiCompAmount > 0.01f && self.isActive)
        {
            const float compAmt = std::clamp(settings.aiCompAmount * polish, 0.0f, 1.0f);
            float baseRatio = 2.6f;
            float atkMs = 12.0f;
            float relMs = 80.0f;
            float threshOffsetDb = -3.0f; // Relative to track's live RMS

            switch (self.role)
            {
                case InstrumentRole::Kick:           baseRatio = 3.5f; atkMs = 18.0f; relMs = 65.0f;  threshOffsetDb = -2.5f; break;
                case InstrumentRole::Sub808:         baseRatio = 4.0f; atkMs = 12.0f; relMs = 95.0f;  threshOffsetDb = -4.0f; break;
                case InstrumentRole::BassReese:      baseRatio = 3.8f; atkMs = 10.0f; relMs = 75.0f;  threshOffsetDb = -3.5f; break;
                case InstrumentRole::VocalLead:      baseRatio = 3.2f; atkMs = 6.0f;  relMs = 85.0f;  threshOffsetDb = -4.2f; break;
                case InstrumentRole::SnareClap:      baseRatio = 3.4f; atkMs = 22.0f; relMs = 70.0f;  threshOffsetDb = -2.5f; break;
                case InstrumentRole::PluckArp:       baseRatio = 2.6f; atkMs = 14.0f; relMs = 55.0f;  threshOffsetDb = -2.8f; break;
                case InstrumentRole::SupersawChords: baseRatio = 2.8f; atkMs = 4.0f;  relMs = 115.0f; threshOffsetDb = -3.8f; break;
                case InstrumentRole::HiHatPerc:      baseRatio = 2.5f; atkMs = 12.0f; relMs = 50.0f;  threshOffsetDb = -2.2f; break;
                case InstrumentRole::PadFXRiser:     baseRatio = 2.4f; atkMs = 5.0f;  relMs = 135.0f; threshOffsetDb = -3.6f; break;
                case InstrumentRole::PianoKeys:      baseRatio = 2.6f; atkMs = 14.0f; relMs = 95.0f;  threshOffsetDb = -3.0f; break;
                case InstrumentRole::Guitar:         baseRatio = 3.0f; atkMs = 16.0f; relMs = 75.0f;  threshOffsetDb = -3.2f; break;
                case InstrumentRole::StringsBrass:   baseRatio = 2.4f; atkMs = 18.0f; relMs = 125.0f; threshOffsetDb = -3.4f; break;
                case InstrumentRole::AcousticGuitar: baseRatio = 2.8f; atkMs = 20.0f; relMs = 80.0f;  threshOffsetDb = -3.0f; break;
                case InstrumentRole::ElectricBass:   baseRatio = 3.6f; atkMs = 14.0f; relMs = 80.0f;  threshOffsetDb = -3.5f; break;
                case InstrumentRole::BackingVocals:  baseRatio = 3.4f; atkMs = 6.0f;  relMs = 90.0f;  threshOffsetDb = -4.5f; break;
                case InstrumentRole::LeadSynth:      baseRatio = 2.8f; atkMs = 10.0f; relMs = 75.0f;  threshOffsetDb = -3.2f; break;
                case InstrumentRole::Percussion:     baseRatio = 2.8f; atkMs = 20.0f; relMs = 55.0f;  threshOffsetDb = -2.5f; break;
                case InstrumentRole::BrassHorns:     baseRatio = 2.8f; atkMs = 14.0f; relMs = 95.0f;  threshOffsetDb = -3.2f; break;
                case InstrumentRole::ChoirEnsemble:  baseRatio = 2.4f; atkMs = 12.0f; relMs = 130.0f; threshOffsetDb = -3.6f; break;
                case InstrumentRole::OrganRhodes:    baseRatio = 2.4f; atkMs = 16.0f; relMs = 105.0f; threshOffsetDb = -3.0f; break;
                case InstrumentRole::ElectricGuitar: baseRatio = 3.2f; atkMs = 15.0f; relMs = 75.0f;  threshOffsetDb = -3.4f; break;
                case InstrumentRole::StringsSolo:    baseRatio = 2.4f; atkMs = 18.0f; relMs = 120.0f; threshOffsetDb = -3.2f; break;
                case InstrumentRole::Toms808Tom:     baseRatio = 3.2f; atkMs = 22.0f; relMs = 70.0f;  threshOffsetDb = -2.8f; break;
                case InstrumentRole::SubBassSynth:   baseRatio = 3.6f; atkMs = 12.0f; relMs = 75.0f;  threshOffsetDb = -3.4f; break;
                case InstrumentRole::CymbalsCrash:   baseRatio = 2.4f; atkMs = 14.0f; relMs = 95.0f;  threshOffsetDb = -2.5f; break;
                case InstrumentRole::FluteWoodwinds: baseRatio = 2.6f; atkMs = 12.0f; relMs = 95.0f;  threshOffsetDb = -3.2f; break;
                case InstrumentRole::HarpPlucked:    baseRatio = 2.6f; atkMs = 18.0f; relMs = 80.0f;  threshOffsetDb = -2.8f; break;
                case InstrumentRole::FoleyAmbience:   baseRatio = 2.2f; atkMs = 14.0f; relMs = 135.0f; threshOffsetDb = -3.0f; break;
                case InstrumentRole::ArpSequence:     baseRatio = 2.8f; atkMs = 14.0f; relMs = 55.0f;  threshOffsetDb = -3.0f; break;
                case InstrumentRole::BackgroundNoise: baseRatio = 2.0f; atkMs = 18.0f; relMs = 160.0f; threshOffsetDb = -3.0f; break;
                case InstrumentRole::DrumLoop:       baseRatio = 3.0f; atkMs = 20.0f; relMs = 70.0f;  threshOffsetDb = -2.8f; break;
                case InstrumentRole::DrumBus:        baseRatio = 2.2f; atkMs = 25.0f; relMs = 80.0f;  threshOffsetDb = -2.2f; break;
                case InstrumentRole::BassBus:        baseRatio = 2.6f; atkMs = 15.0f; relMs = 85.0f;  threshOffsetDb = -2.5f; break;
                case InstrumentRole::SynthBus:       baseRatio = 2.0f; atkMs = 12.0f; relMs = 110.0f; threshOffsetDb = -2.4f; break;
                case InstrumentRole::VocalBus:       baseRatio = 2.5f; atkMs = 10.0f; relMs = 90.0f;  threshOffsetDb = -2.8f; break;
                case InstrumentRole::FXBus:          baseRatio = 1.8f; atkMs = 18.0f; relMs = 130.0f; threshOffsetDb = -2.0f; break;
                case InstrumentRole::MasterBus:      baseRatio = 2.0f; atkMs = 20.0f; relMs = 110.0f; threshOffsetDb = -2.0f; break;
                default: break;
            }

            if (settings.proCleanMixEnabled &&
                (self.role == InstrumentRole::Kick || self.role == InstrumentRole::SnareClap ||
                 self.role == InstrumentRole::DrumLoop || self.role == InstrumentRole::DrumBus ||
                 self.role == InstrumentRole::PluckArp || self.role == InstrumentRole::PianoKeys ||
                 self.role == InstrumentRole::Guitar))
            {
                atkMs = std::max(atkMs, 26.0f); // v29.5: Transient-safe attack floor
            }
            if (settings.proCleanMixEnabled && self.role == InstrumentRole::MasterBus)
            {
                atkMs = std::max(atkMs, 30.0f); // v30.7: SSL-style Master Bus punch-preserving attack floor
                baseRatio = std::min(baseRatio, 1.8f);
            }

            // Dynamic adaptation: wild dynamics (high PLR) get tighter control; crowded mix lowers threshold on supporting tracks
            const float plrDrive = std::clamp((self.dynamicRangePlr - 6.0f) / 10.0f, -0.3f, 0.8f);
            const float crowdClampDb = (selfProf.priority <= 6 && out.maskingScore > 0.30f)
                ? -std::clamp((out.maskingScore - 0.30f) * 6.0f, 0.0f, 3.5f)
                : 0.0f;

            const float trackRefDb = std::clamp(self.rmsDb + totalPreCompEqShiftDb, -46.0f, -4.0f);
            out.aiCompThresholdDb = std::clamp(trackRefDb + threshOffsetDb - (2.5f * plrDrive * compAmt) + crowdClampDb, -44.0f, -4.0f);
            out.aiCompRatio = std::clamp(1.0f + (baseRatio - 1.0f) * (0.45f + 0.55f * compAmt), 1.2f, 6.0f);
            if (settings.proCleanMixEnabled && self.role == InstrumentRole::MasterBus)
                out.aiCompRatio = std::min(out.aiCompRatio, 1.8f);
            // v60.0: Section-Aware Master Bus Compression Profiles (open Breakdown, cohesive Drop, gradual Buildup)
            if (self.role == InstrumentRole::MasterBus)
            {
                if (out.detectedSection == MixSection::Breakdown)
                {
                    out.aiCompRatio = 1.0f + (out.aiCompRatio - 1.0f) * 0.78f;
                    out.aiCompThresholdDb = std::min(-4.0f, out.aiCompThresholdDb + 1.8f);
                    atkMs = std::max(atkMs, 34.0f);
                }
                else if (out.detectedSection == MixSection::Buildup)
                {
                    out.aiCompThresholdDb = std::min(-4.0f, out.aiCompThresholdDb + 0.8f);
                }
                else if (out.detectedSection == MixSection::Drop)
                {
                    atkMs = std::max(atkMs, 30.0f);
                    if (settings.bpm > 40.0)
                    {
                        const float bpm16thMs = std::clamp(15000.0f / static_cast<float>(settings.bpm), 45.0f, 180.0f);
                        relMs = 0.5f * relMs + 0.5f * bpm16thMs;
                    }
                }
            }
            out.aiCompAttackMs = atkMs;
            // v56.0: BPM-Synced Release on rhythmic roles so compression breathes with groove
            if (settings.bpm > 40.0 &&
                (self.role == InstrumentRole::Kick || self.role == InstrumentRole::Sub808 ||
                 self.role == InstrumentRole::BassReese || self.role == InstrumentRole::ElectricBass ||
                 self.role == InstrumentRole::SubBassSynth || self.role == InstrumentRole::PluckArp ||
                 self.role == InstrumentRole::ArpSequence || self.role == InstrumentRole::DrumLoop))
            {
                const float bpm16thMs = std::clamp(15000.0f / static_cast<float>(settings.bpm), 45.0f, 180.0f);
                relMs = 0.5f * relMs + 0.5f * bpm16thMs;
            }
            out.aiCompReleaseMs = relMs;
            out.aiCompMix = compAmt;

            // v30.7 Crest-aware & crowd-aware auto-makeup gain cap
            const float expectedGrDb = std::max(0.0f, (-threshOffsetDb + 2.5f * std::max(0.0f, plrDrive)) * (1.0f - 1.0f / out.aiCompRatio));
            const float plrMakeupScale = std::clamp((self.dynamicRangePlr - 3.5f) / 4.5f, 0.35f, 1.0f);
            const float crowdMakeupScale = (crowdClampDb < -0.5f) ? std::clamp(1.0f + crowdClampDb * 0.15f, 0.50f, 1.0f) : 1.0f;
            out.aiCompMakeupDb = std::clamp(expectedGrDb * 0.52f * compAmt * plrMakeupScale * crowdMakeupScale, 0.0f, 5.5f);

            // v44.0: EBU R128 Loudness Range (LRA) Over-Squash Guard (backs off compression if macro-dynamics < 3.5 LU!)
            if ((self.loudnessRangeLu > 0.2f && self.loudnessRangeLu < 3.5f) ||
                (self.role == InstrumentRole::MasterBus && self.dynamicRangePlr < 6.2f))
            {
                const float relax = (self.loudnessRangeLu > 0.2f)
                    ? std::clamp(self.loudnessRangeLu / 3.5f, 0.35f, 0.85f)
                    : 0.60f;
                out.aiCompRatio = 1.0f + (out.aiCompRatio - 1.0f) * relax;
                out.aiCompMakeupDb *= relax;
                if (self.role == InstrumentRole::MasterBus)
                    out.masterMakeupDb = std::min(out.masterMakeupDb, 2.5f * relax);
                out.overSquashGuardTriggered = true;
            }
        }

        // v44.0: Cross-Track Live Mic De-Bleed Gate (suppresses linked drum bleed on Vocal/Acoustic mics during pauses!)
        if (settings.studioCleanerAmount > 0.05f &&
            (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::BackingVocals ||
             self.role == InstrumentRole::AcousticGuitar || self.role == InstrumentRole::FluteWoodwinds))
        {
            bool hasLinkedDrums = false;
            for (const auto& t : tracks)
            {
                if (t.instanceId != self.instanceId && t.isActive &&
                    (t.role == InstrumentRole::Kick || t.role == InstrumentRole::SnareClap ||
                     t.role == InstrumentRole::DrumLoop || t.role == InstrumentRole::DrumBus ||
                     t.role == InstrumentRole::HiHatPerc || t.role == InstrumentRole::CymbalsCrash))
                {
                    hasLinkedDrums = true;
                    break;
                }
            }
            if (hasLinkedDrums)
                out.crossTrackDeBleedAmount = std::clamp(settings.studioCleanerAmount * 0.95f, 0.0f, 0.90f);
        }

        // 22. v13.0 AI PRO STUDIO SHAPER (Analog Console Transformer + Pultec Low Trick + Maag 16kHz Air + Tape Glue)
        out.resolvedStudioFlavor = settings.studioFlavor;
        if (out.resolvedStudioFlavor == StudioConsoleFlavor::AutoAI)
        {
            switch (self.role)
            {
                case InstrumentRole::Kick:
                case InstrumentRole::SnareClap:
                case InstrumentRole::HiHatPerc:
                case InstrumentRole::PluckArp:
                case InstrumentRole::Guitar:
                case InstrumentRole::DrumLoop:
                case InstrumentRole::DrumBus:
                    out.resolvedStudioFlavor = StudioConsoleFlavor::SSLPunch;
                    break;
                case InstrumentRole::BassBus:
                case InstrumentRole::VocalBus:
                    out.resolvedStudioFlavor = StudioConsoleFlavor::NeveWarm;
                    break;
                case InstrumentRole::SynthBus:
                case InstrumentRole::FXBus:
                    out.resolvedStudioFlavor = StudioConsoleFlavor::StuderTape;
                    break;
                case InstrumentRole::Sub808:
                case InstrumentRole::BassReese:
                case InstrumentRole::VocalLead:
                case InstrumentRole::PianoKeys:
                    out.resolvedStudioFlavor = StudioConsoleFlavor::NeveWarm;
                    break;
                case InstrumentRole::SupersawChords:
                case InstrumentRole::PadFXRiser:
                case InstrumentRole::StringsBrass:
                case InstrumentRole::MasterBus:
                    out.resolvedStudioFlavor = StudioConsoleFlavor::StuderTape;
                    break;
                default:
                    out.resolvedStudioFlavor = StudioConsoleFlavor::CleanModern;
                    break;
            }
        }

        out.studioPultecBoostDb = 0.0f;
        out.studioPultecDipDb = 0.0f;
        out.studioMaagAirDb = 0.0f;
        out.studioConsoleDrive = 0.0f;
        out.studioTapeGlue = 0.0f;

        if (settings.studioFinishAmount > 0.01f && self.isActive)
        {
            const float finish = std::clamp(settings.studioFinishAmount * polish, 0.0f, 1.0f);
            const bool isLowRole = (self.role == InstrumentRole::Kick || self.role == InstrumentRole::Sub808 ||
                                    self.role == InstrumentRole::BassReese || self.role == InstrumentRole::MasterBus);
            const bool isAirRole = (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::SupersawChords ||
                                    self.role == InstrumentRole::HiHatPerc || self.role == InstrumentRole::SnareClap ||
                                    self.role == InstrumentRole::PluckArp || self.role == InstrumentRole::MasterBus);

            // Pultec Low-End Trick: boost 60Hz punch while dipping 135Hz mud (scaled inversely to existing sub energy!)
            if (isLowRole)
            {
                const float subNeed = std::clamp((0.36f - self.bandEnergies[0]) * 2.8f, 0.25f, 1.0f);
                const float mudAmt  = std::clamp(self.bandEnergies[1] * 3.0f, 0.35f, 1.0f);
                const float roleMul = (self.role == InstrumentRole::MasterBus) ? 0.55f : 1.0f;
                out.studioPultecBoostDb = std::clamp(2.4f * subNeed * finish * roleMul, 0.0f, 3.0f);
                out.studioPultecDipDb   = -std::clamp(2.0f * mudAmt * finish * roleMul, 0.0f, 2.4f);
            }

            // Maag-Style 16kHz Silky Air Band (only adds air where track isn't already overly bright)
            if (isAirRole)
            {
                const float hiEnergy = self.bandEnergies[6] + self.bandEnergies[7];
                const float airNeed = std::clamp((0.28f - hiEnergy) * 3.2f, 0.15f, 1.0f);
                const float roleMul = (self.role == InstrumentRole::VocalLead) ? 1.15f
                                    : (self.role == InstrumentRole::MasterBus ? 0.65f : 0.85f);
                out.studioMaagAirDb = std::clamp(2.4f * airNeed * finish * roleMul, 0.0f, 3.0f);
            }

            // Analog Console Transformer Drive & Studer Tape Glue scaled by resolved studio flavor
            switch (out.resolvedStudioFlavor)
            {
                case StudioConsoleFlavor::NeveWarm:
                    out.studioConsoleDrive = 0.68f * finish;
                    out.studioTapeGlue = 0.25f * finish;
                    break;
                case StudioConsoleFlavor::SSLPunch:
                    out.studioConsoleDrive = 0.52f * finish;
                    out.studioTapeGlue = 0.18f * finish;
                    break;
                case StudioConsoleFlavor::StuderTape:
                    out.studioConsoleDrive = 0.45f * finish;
                    out.studioTapeGlue = 0.72f * finish;
                    break;
                case StudioConsoleFlavor::CleanModern:
                default:
                    out.studioConsoleDrive = 0.18f * finish;
                    out.studioTapeGlue = 0.12f * finish;
                    break;
            }
        }

        // v50.0 Bus-Hierarchy Protection: ease redundant child-track sat/OTT/comp if active Group Bus handles this stem group
        if (settings.busHierarchyAware && !isGroupBusRole(self.role) && self.role != InstrumentRole::MasterBus)
        {
            const int gIdx = static_cast<int>(selfProf.stemGroup);
            if (gIdx >= 0 && gIdx < static_cast<int>(StemGroup::Master) &&
                hasActiveBusForGroup[static_cast<size_t>(gIdx)])
            {
                out.hasActiveParentBus = true;
                out.saturationDrive *= 0.55f;
                out.recommendedOtt *= 0.50f;
                out.parallelCrushMix *= 0.55f;
                out.studioConsoleDrive *= 0.65f;
                out.studioTapeGlue *= 0.65f;
                out.aiCompMix *= 0.72f; // v81.0: Preserve child transient life under active parent bus glue
                out.aiCompRatio = 1.0f + (out.aiCompRatio - 1.0f) * 0.72f;
            }
        }

        // v57.0: PLR / Crest-Aware Analog Saturation Guard (protects already-dense tracks from over-saturation)
        if (self.dynamicRangePlr > 0.5f && self.dynamicRangePlr < 6.5f)
        {
            const float crestGuard = std::clamp((self.dynamicRangePlr - 3.5f) / 3.0f, 0.25f, 1.0f);
            out.studioConsoleDrive *= crestGuard;
            out.studioTapeGlue     *= crestGuard;
            out.saturationDrive    *= crestGuard;
        }

        // 23. v14.0 1-CLICK STUDIO VIBE SHAPER (Zero-Jargon Mix-Wide Character!)
        switch (settings.studioVibe)
        {
            case StudioVibe::FestivalPunch:
                out.studioPultecBoostDb = std::clamp(out.studioPultecBoostDb + 0.7f, 0.0f, 3.2f);
                out.transientDrive = std::clamp(out.transientDrive + 0.18f, -1.0f, 1.0f);
                break;
            case StudioVibe::RadioVocal:
                if (self.role == InstrumentRole::VocalLead)
                {
                    out.aiEq6Db[4] = std::clamp(out.aiEq6Db[4] + 1.2f, -5.5f, 3.5f);
                    out.studioMaagAirDb = std::clamp(out.studioMaagAirDb + 0.9f, 0.0f, 3.2f);
                    out.recommendedGainDb = std::clamp(out.recommendedGainDb + 1.5f, -9.0f, 9.0f);
                }
                else if (self.role == InstrumentRole::SupersawChords || self.role == InstrumentRole::PadFXRiser)
                {
                    out.aiEq6Db[4] = std::clamp(out.aiEq6Db[4] - 1.2f, -5.5f, 3.2f);
                }
                break;
            case StudioVibe::WarmAnalog:
                if (settings.studioFlavor == StudioConsoleFlavor::AutoAI)
                    out.resolvedStudioFlavor = StudioConsoleFlavor::NeveWarm;
                out.studioConsoleDrive = std::clamp(out.studioConsoleDrive + 0.25f, 0.0f, 1.0f);
                out.studioTapeGlue = std::clamp(out.studioTapeGlue + 0.28f, 0.0f, 1.0f);
                out.aiEq6Db[1] = std::clamp(out.aiEq6Db[1] + 0.8f, -5.5f, 3.2f);
                out.studioMaagAirDb *= 0.65f;
                break;
            case StudioVibe::WideDreamy:
                if (!out.phaseGuardTriggered && self.role != InstrumentRole::Kick && self.role != InstrumentRole::Sub808)
                {
                    out.recommendedWidth = std::clamp(out.recommendedWidth * 1.18f, 0.0f, 1.75f);
                    out.widthMid = std::clamp(out.widthMid * 1.16f, 0.0f, 1.75f);
                    out.widthHigh = std::clamp(out.widthHigh * 1.22f, 0.0f, 1.85f);
                }
                out.recommendedReverbMix = std::clamp(out.recommendedReverbMix + 0.10f, 0.0f, 0.42f);
                out.recommendedDepth = std::clamp(out.recommendedDepth + 0.14f, 0.0f, 1.0f);
                break;
            case StudioVibe::BalancedStudio:
            default:
                break;
        }

        // 23b. v24.0 ONE-KNOB MIX INTENT (plain-English goal -> many coordinated AI moves)
        if (settings.mixIntent > 0 && self.isActive && self.role != InstrumentRole::MasterBus)
        {
            const bool isLowRole = (self.role == InstrumentRole::Kick || self.role == InstrumentRole::Sub808);
            auto addEq = [&](size_t b, float db) { out.aiEq6Db[b] = std::clamp(out.aiEq6Db[b] + db, -5.5f, 3.2f); };
            switch (settings.mixIntent)
            {
                case 1: // More Energy
                    out.transientDrive = std::clamp(out.transientDrive + 0.20f, -1.0f, 1.0f);
                    if (!settings.proCleanMixEnabled && settings.ottAmount > 0.01f)
                        out.recommendedOtt = std::clamp(out.recommendedOtt + 0.10f, 0.0f, 1.0f);
                    if (!isLowRole) addEq(4, 0.8f);
                    out.studioPultecBoostDb = std::clamp(out.studioPultecBoostDb + 0.5f, 0.0f, 3.2f);
                    break;
                case 2: // Warmer
                    out.studioConsoleDrive = std::clamp(out.studioConsoleDrive + 0.20f, 0.0f, 1.0f);
                    out.studioTapeGlue = std::clamp(out.studioTapeGlue + 0.20f, 0.0f, 1.0f);
                    addEq(1, 0.6f);
                    addEq(5, -0.8f);
                    out.studioMaagAirDb *= 0.6f;
                    break;
                case 3: // Cleaner
                    if (!isLowRole) addEq(2, -0.8f);
                    out.resonanceDipDb = std::clamp(out.resonanceDipDb - 0.8f, -5.0f, 0.0f);
                    out.recommendedOtt *= 0.6f;
                    out.saturationDrive *= 0.6f;
                    out.recommendedDeEss = std::clamp(out.recommendedDeEss + 0.10f, 0.0f, 1.0f);
                    break;
                case 4: // Wider
                    if (!out.phaseGuardTriggered && !isLowRole)
                    {
                        out.recommendedWidth = std::clamp(out.recommendedWidth * 1.15f, 0.0f, 1.75f);
                        out.widthMid = std::clamp(out.widthMid * 1.14f, 0.0f, 1.75f);
                        out.widthHigh = std::clamp(out.widthHigh * 1.18f, 0.0f, 1.85f);
                    }
                    break;
                case 5: // Radio-Ready
                    if (!isLowRole) addEq(4, 0.6f);
                    if (!settings.proCleanMixEnabled && settings.ottAmount > 0.01f)
                        out.recommendedOtt = std::clamp(out.recommendedOtt + 0.08f, 0.0f, 1.0f);
                    out.recommendedDeEss = std::clamp(out.recommendedDeEss + 0.10f, 0.0f, 1.0f);
                    out.transientDrive = std::clamp(out.transientDrive + 0.10f, -1.0f, 1.0f);
                    break;
                default: break;
            }
        }

        // 25. v14.0/v60.0 REFERENCE TRACK DYNAMIC PUNCH (PLR) CLONE (scaled by refMatchAmount)
        if (settings.hasReferenceTarget && self.isActive && self.dynamicRangePlr > 2.0f)
        {
            const float refMatchD = std::clamp(settings.refMatchAmount, 0.0f, 1.0f);
            // If our track is looser than the pro reference (higher PLR), tighten AI Comp; if already squashed, ease off!
            const float plrDiff = (self.dynamicRangePlr - settings.refPlr) * refMatchD;
            if (plrDiff > 1.5f)
            {
                out.aiCompThresholdDb = std::clamp(out.aiCompThresholdDb - std::min(4.0f, plrDiff * 0.65f), -44.0f, -4.0f);
                if (self.role == InstrumentRole::MasterBus)
                    out.aiCompRatio = std::min(1.8f, out.aiCompRatio + std::min(0.25f, plrDiff * 0.05f));
            }
            else if (plrDiff < -2.0f)
            {
                out.aiCompMix *= std::clamp(1.0f - 0.35f * refMatchD, 0.65f, 1.0f);
                if (self.role == InstrumentRole::MasterBus)
                    out.aiCompRatio = std::max(1.2f, out.aiCompRatio - std::min(0.25f, -plrDiff * 0.05f));
            }
        }

        // 26. v14.0/v39.1 AI BEDROOM-TO-STUDIO CLEANER (never gates intentional BackgroundNoise tracks!)
        const bool skipCleaner = (self.role == InstrumentRole::Sub808 || self.role == InstrumentRole::Kick ||
                                  self.role == InstrumentRole::MasterBus || self.role == InstrumentRole::BackgroundNoise);
        out.effectiveCleanerAmount = (!skipCleaner) ? std::clamp(settings.studioCleanerAmount * polish, 0.0f, 1.0f) : 0.0f;
        out.vocalDePlosiveActive = settings.vocalCleanEnabled && (self.role == InstrumentRole::VocalLead);

        // 26b. v72.0 AI Acoustic Bleed, Mains Hum (50/60 Hz) & Boxy Room-Mode Cleanup
        out.humDetectHz = 0.0f;
        out.humNotchDepthDb = 0.0f;
        out.roomModeHz = 0.0f;
        out.roomModeDipDb = 0.0f;
        if (!skipCleaner && self.isActive && self.rmsDb > -65.0f && settings.studioCleanerAmount > 0.05f)
        {
            const float cleanScale = std::clamp(settings.studioCleanerAmount * polish, 0.1f, 1.0f);
            // Check 50 Hz (band 3) vs neighbors (bands 2,4) and 63 Hz (band 4) vs neighbors (bands 3,5)
            const float b50Ratio = self.bands24[3] / std::max(1e-5f, 0.5f * (self.bands24[2] + self.bands24[4]));
            const float b60Ratio = self.bands24[4] / std::max(1e-5f, 0.5f * (self.bands24[3] + self.bands24[5]));
            const bool notSubRole = (self.role != InstrumentRole::Sub808 && self.role != InstrumentRole::BassReese &&
                                     self.role != InstrumentRole::ElectricBass);
            if (notSubRole && b50Ratio > 2.35f && self.bands24[3] > 0.025f)
            {
                out.humDetectHz = 50.0f;
                out.humNotchDepthDb = -std::clamp((b50Ratio - 2.0f) * 3.8f * cleanScale, 2.0f, 11.5f);
            }
            else if (notSubRole && b60Ratio > 2.35f && self.bands24[4] > 0.025f)
            {
                out.humDetectHz = 60.0f;
                out.humNotchDepthDb = -std::clamp((b60Ratio - 2.0f) * 3.8f * cleanScale, 2.0f, 11.5f);
            }

            // Boxy room-mode standing-wave peak in 200..501 Hz (bands 9..13)
            float bestRoomRatio = 1.65f;
            int bestRoomBand = -1;
            for (int b = 9; b <= 13; ++b)
            {
                const float nb = 0.5f * (self.bands24[static_cast<size_t>(b - 1)] + self.bands24[static_cast<size_t>(b + 1)]);
                const float ratio = self.bands24[static_cast<size_t>(b)] / std::max(1e-5f, nb);
                if (ratio > bestRoomRatio && self.bands24[static_cast<size_t>(b)] > 0.04f)
                {
                    bestRoomRatio = ratio;
                    bestRoomBand = b;
                }
            }
            if (bestRoomBand >= 0)
            {
                out.roomModeHz = kBand24CenterHz[static_cast<size_t>(bestRoomBand)];
                out.roomModeDipDb = -std::clamp((bestRoomRatio - 1.55f) * 2.6f * cleanScale, 1.0f, 5.5f);
            }
        }

        // 26c. v72.0 Per-Track Transient vs. Tonal Split Processing
        out.transientBrightDb = 0.0f;
        out.tonalBodyTiltDb = 0.0f;
        if (self.role != InstrumentRole::MasterBus && self.isActive)
        {
            const float tr = std::clamp(self.transientRatio, 0.0f, 1.0f);
            if (self.role == InstrumentRole::Kick || self.role == InstrumentRole::SnareClap ||
                self.role == InstrumentRole::PluckArp || self.role == InstrumentRole::Guitar ||
                self.role == InstrumentRole::AcousticGuitar || self.role == InstrumentRole::ElectricGuitar ||
                self.role == InstrumentRole::PianoKeys)
            {
                // Crisp attack snap on duller transients; tighten muddy sustain if tilt is dark
                if (self.spectralTiltDb < -1.5f)
                    out.transientBrightDb = std::clamp((-self.spectralTiltDb - 1.0f) * 0.45f * polish, 0.0f, 3.0f);
                if (tr < 0.35f && self.bands24[10] > 0.10f)
                    out.tonalBodyTiltDb = -std::clamp((0.35f - tr) * 3.5f * polish, 0.0f, 2.0f);
            }
            else if (self.role == InstrumentRole::PadFXRiser || self.role == InstrumentRole::StringsBrass)
            {
                // Smooth overly sharp attacks on pads while keeping sustain warm
                if (tr > 0.55f)
                    out.transientBrightDb = -std::clamp((tr - 0.55f) * 4.0f * polish, 0.0f, 2.2f);
                if (self.spectralTiltDb > 2.0f)
                    out.tonalBodyTiltDb = std::clamp((self.spectralTiltDb - 1.5f) * 0.35f * polish, 0.0f, 1.8f);
            }
        }

        out.inputAutoTrimDb = 0.0f;
        if (settings.inputGuardEnabled && self.isActive && self.role != InstrumentRole::MasterBus && self.rmsDb > -50.0f)
        {
            // Gently guide extreme inputs (> -6 dBFS too hot or < -30 dBFS too quiet) toward the -18 dBFS studio sweet spot
            if (self.rmsDb > -6.5f)
                out.inputAutoTrimDb = std::clamp((-14.0f - self.rmsDb) * 0.65f, -9.0f, 0.0f);
            else if (self.rmsDb < -30.0f)
                out.inputAutoTrimDb = std::clamp((-22.0f - self.rmsDb) * 0.55f, 0.0f, 8.0f);
        }

        // 27. v22.1 AI AUTOMATIC NOTE CLASH FIXER (100% Surgical 3-Harmonic EQ Notch — Zero Pitch Morphing!)
        out.noteClashFixActive = false;
        out.noteClashNotchHz = 0.0f;
        out.noteClashNotchDb = 0.0f;
        out.noteClashPitchSemitones = 0;

        const bool isPitchTrack = (self.role != InstrumentRole::MasterBus &&
                                   self.role != InstrumentRole::Kick &&
                                   self.role != InstrumentRole::SnareClap &&
                                   self.role != InstrumentRole::HiHatPerc);
        if (settings.noteClashFixEnabled && self.isActive && isPitchTrack && self.midiNote >= 0 && self.fundamentalHz >= 32.0f)
        {
            // v61.0: Song-wide pitch-class energy histogram so harmonic anchor notes are protected
            std::array<float, 12> pitchHist {};
            for (size_t k = 0; k < n; ++k)
            {
                if (!tracks[k].isActive || tracks[k].midiNote < 0 || tracks[k].rmsDb <= -55.0f)
                    continue;
                const auto rk = tracks[k].role;
                if (rk == InstrumentRole::MasterBus || rk == InstrumentRole::Kick ||
                    rk == InstrumentRole::SnareClap || rk == InstrumentRole::HiHatPerc)
                    continue;
                const float rmsW = std::clamp((tracks[k].rmsDb + 55.0f) / 45.0f, 0.1f, 1.2f);
                const float priW = static_cast<float>(getRoleProfile(rk).priority) * 0.15f;
                pitchHist[static_cast<size_t>(tracks[k].midiNote % 12)] += rmsW * (0.5f + priW);
            }
            const int selfPc = self.midiNote % 12;

            for (size_t j = 0; j < n; ++j)
            {
                if (j == selfIdx || !tracks[j].isActive || tracks[j].midiNote < 0)
                    continue;
                if (getCoOcc(selfIdx, j) < 0.08f)
                    continue;
                const auto rOther = tracks[j].role;
                if (rOther == InstrumentRole::MasterBus || rOther == InstrumentRole::Kick ||
                    rOther == InstrumentRole::SnareClap || rOther == InstrumentRole::HiHatPerc)
                    continue;

                const auto& otherProf = getRoleProfile(rOther);
                const bool otherAnchors = (otherProf.priority > selfProf.priority) ||
                                          (otherProf.priority == selfProf.priority && tracks[j].instanceId < self.instanceId);
                if (!otherAnchors)
                    continue;

                // Signed pitch-class difference in [-6..+6] semitones
                const int otherPc = tracks[j].midiNote % 12;
                int rawDiff = otherPc - selfPc;
                if (rawDiff > 6)  rawDiff -= 12;
                if (rawDiff < -6) rawDiff += 12;

                if (std::abs(rawDiff) == 1 &&
                    pitchHist[static_cast<size_t>(selfPc)] <= pitchHist[static_cast<size_t>(otherPc)] * 1.15f)
                {
                    out.noteClashFixActive = true;
                    out.noteClashNotchHz = std::clamp(self.fundamentalHz, 40.0f, 3500.0f);

                    // Always resolve note clashes via surgical 3-harmonic EQ notch — NEVER morph pitch!
                    out.noteClashPitchSemitones = 0;
                    const bool isLowOrMonoRole = (self.role == InstrumentRole::Sub808 ||
                                                  self.role == InstrumentRole::BassReese ||
                                                  self.role == InstrumentRole::PluckArp);
                    out.noteClashNotchDb = isLowOrMonoRole ? -5.5f : -7.5f;
                    break;
                }
            }
        }

        // 28. v15.0 AI SPOTLIGHT FADER RIDER & CALL-AND-RESPONSE STEREO CHOREOGRAPHY
        out.spotlightTrimDb = 0.0f;
        bool vocalExistsInMix = false;
        bool vocalActiveNow = false;
        uint64_t spotlightId = 0;
        int bestSpotPriority = -1;

        for (const auto& t : tracks)
        {
            if (t.role == InstrumentRole::VocalLead)
            {
                vocalExistsInMix = true;
                if (t.isActive && t.rmsDb > -34.0f)
                    vocalActiveNow = true;
            }
            if (!t.isActive || t.rmsDb <= -36.0f)
                continue;
            const bool isMelodic = (t.role == InstrumentRole::VocalLead || t.role == InstrumentRole::PluckArp ||
                                    t.role == InstrumentRole::SupersawChords || t.role == InstrumentRole::PadFXRiser ||
                                    t.role == InstrumentRole::PianoKeys || t.role == InstrumentRole::Guitar ||
                                    t.role == InstrumentRole::StringsBrass);
            if (isMelodic)
            {
                const int pri = effectiveTrackPriority(t);
                if (pri > bestSpotPriority)
                {
                    bestSpotPriority = pri;
                    spotlightId = t.instanceId;
                }
            }
        }

        const bool selfIsMelodic = (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::PluckArp ||
                                    self.role == InstrumentRole::SupersawChords || self.role == InstrumentRole::PadFXRiser ||
                                    self.role == InstrumentRole::PianoKeys || self.role == InstrumentRole::Guitar ||
                                    self.role == InstrumentRole::StringsBrass);
        if (settings.spotlightRiderEnabled && self.isActive && selfIsMelodic && spotlightId != 0)
        {
            if (self.instanceId == spotlightId)
                out.spotlightTrimDb = (self.role == InstrumentRole::VocalLead || self.userPriority == 1) ? 1.2f : 0.8f;
            else if (effectiveTrackPriority(self) < bestSpotPriority)
                out.spotlightTrimDb = -1.8f; // Smoothly tuck backing tracks when Spotlight track enters!
        }

        // Call-and-Response Stereo Choreography: when Vocal pauses, answering synths/plucks open wider & step forward!
        if (settings.callResponseEnabled && self.isActive && vocalExistsInMix && !vocalActiveNow &&
            (self.role == InstrumentRole::PluckArp || self.role == InstrumentRole::SupersawChords ||
             self.role == InstrumentRole::PadFXRiser || self.role == InstrumentRole::PianoKeys ||
             self.role == InstrumentRole::Guitar || self.role == InstrumentRole::StringsBrass))
        {
            if (!out.phaseGuardTriggered)
            {
                out.recommendedWidth = std::clamp(out.recommendedWidth * 1.14f, 0.0f, 1.75f);
                out.widthMid = std::clamp(out.widthMid * 1.12f, 0.0f, 1.75f);
                out.widthHigh = std::clamp(out.widthHigh * 1.16f, 0.0f, 1.85f);
            }
            out.recommendedDepth = std::clamp(out.recommendedDepth * 0.88f, 0.0f, 1.0f);
        }

        // 30. v15.0 AI DYNAMIC PROXIMITY DE-BOOMER (clamps sudden 100-250Hz mic proximity swells on Vocals/Bass)
        out.proximityDeBoomAmount = 0.0f;
        if (settings.proximityDeBoomEnabled && self.isActive &&
            (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::BassReese || self.role == InstrumentRole::PluckArp))
        {
            out.proximityDeBoomAmount = std::clamp((self.role == InstrumentRole::VocalLead ? 0.85f : 0.55f) * polish, 0.0f, 1.0f);
        }

        // 31. v15.0 AI STUDIO RELEASE SCORECARD (A+ to C plain-English readiness grade!)
        {
            auto& sc = out.scorecard;
            sc.headroomSafe = settings.mixHeadroomEnabled || (self.rmsDb < -6.5f);
            sc.vocalClarity = (out.maskingScore < 0.50f) || (settings.unmaskAmount >= 0.55f && settings.aiEqAmount >= 0.50f);
            sc.monoSafe = settings.phaseGuardEnabled || !out.phaseGuardTriggered;
            sc.bassTight = settings.autoHpfEnabled && (settings.mudVacuumAmount >= 0.35f || settings.aiEqAmount >= 0.50f);
            sc.stereoBalanced = (std::abs(out.mixLRBalance) <= 0.28f);
            sc.dynamicPunch = (self.dynamicRangePlr >= 4.5f && self.dynamicRangePlr <= 14.5f) || (settings.aiCompAmount >= 0.45f);

            sc.passedCount = (sc.headroomSafe ? 1 : 0) + (sc.vocalClarity ? 1 : 0) + (sc.monoSafe ? 1 : 0)
                           + (sc.bassTight ? 1 : 0) + (sc.stereoBalanced ? 1 : 0) + (sc.dynamicPunch ? 1 : 0);
            if (sc.passedCount == 6 && out.mixHealthScore >= 85) sc.grade = "A+";
            else if (sc.passedCount >= 5 && out.mixHealthScore >= 75) sc.grade = "A";
            else if (sc.passedCount >= 4) sc.grade = "B+";
            else if (sc.passedCount >= 3) sc.grade = "B";
            else sc.grade = "C";
        }

        // 33. v16.0/v32.5 AI MASTER MID/SIDE FINISHING EQ (brightness-aware Side 10kHz air + clean Mid 250Hz)
        out.masterMidMudCutDb = 0.0f;
        out.masterSideAirBoostDb = 0.0f;
        if (settings.masterMsEqEnabled && self.role == InstrumentRole::MasterBus && self.isActive)
        {
            const float finish = std::clamp(settings.studioFinishAmount * polish, 0.25f, 1.0f);
            const float densityScale = std::clamp(0.85f + out.maskingScore * 0.45f, 0.85f, 1.25f);
            out.masterMidMudCutDb = std::clamp(-1.6f * finish * densityScale, -2.2f, 0.0f);
            const float hiAir = self.bandEnergies[6] + self.bandEnergies[7];
            const float airScale = settings.proCleanMixEnabled
                ? std::clamp(1.0f - (hiAir - 0.14f) * 4.5f, 0.20f, 1.0f) * std::clamp(1.0f - (self.bandEnergies[5] - 0.22f) * 3.0f, 0.35f, 1.0f)
                : 1.0f;
            out.masterSideAirBoostDb = std::clamp(1.8f * finish * airScale * densityScale, 0.0f, 2.4f);
        }

        // 34. v17.0 / v73.0 AI MULTI-VOCAL AUTO-STACKER + BACKING FORMANT-CLASH GUARD
        out.isBackingVocalAutoStacked = false;
        out.backingFormantGuardDb = 0.0f;
        out.backingSpreadPan = 0.0f;
        out.backingDetuneCents = 0.0f;
        out.backingSpreadDelayMs = 0.0f;
        if (settings.vocalAutoStackEnabled && self.isActive &&
            (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::BackingVocals ||
             self.role == InstrumentRole::ChoirEnsemble))
        {
            uint64_t primaryVoxId = 0;
            float bestVoxRms = -1.0f;
            int vocalCount = 0;
            for (const auto& t : tracks)
            {
                if (t.isActive && t.role == InstrumentRole::VocalLead)
                {
                    ++vocalCount;
                    if (t.rmsLinear > bestVoxRms + 0.005f ||
                        (std::abs(t.rmsLinear - bestVoxRms) <= 0.005f && (primaryVoxId == 0 || t.instanceId < primaryVoxId)))
                    {
                        bestVoxRms = t.rmsLinear;
                        primaryVoxId = t.instanceId;
                    }
                }
            }
            const bool isExplicitBacking = (self.role == InstrumentRole::BackingVocals || self.role == InstrumentRole::ChoirEnsemble);
            if ((vocalCount >= 2 && self.instanceId != primaryVoxId) || (vocalCount >= 1 && isExplicitBacking))
            {
                out.isBackingVocalAutoStacked = true;
                int backingRank = 0;
                for (const auto& t : tracks)
                {
                    const bool tBacking = (t.role == InstrumentRole::BackingVocals || t.role == InstrumentRole::ChoirEnsemble ||
                                           (t.role == InstrumentRole::VocalLead && t.instanceId != primaryVoxId));
                    if (t.isActive && tBacking)
                    {
                        if (t.instanceId == self.instanceId)
                            break;
                        ++backingRank;
                    }
                }
                const float sideSign = (backingRank % 2 == 0) ? -1.0f : 1.0f;
                const float panMag = (backingRank < 2) ? 0.50f : 0.70f;
                out.backingSpreadPan = std::clamp(sideSign * panMag * settings.spread, -0.85f, 0.85f);
                out.recommendedPan = out.backingSpreadPan;
                out.backingFormantGuardDb = isExplicitBacking ? -2.6f : -2.2f;
                out.backingDetuneCents = isExplicitBacking ? 9.0f : 6.5f;
                out.backingSpreadDelayMs = (backingRank % 2 == 0) ? 10.5f : 14.0f;
                out.aiEq6Db[4] = std::clamp(out.aiEq6Db[4] + out.backingFormantGuardDb, -5.5f, 3.2f); // Carve 2.2-3.8 kHz formant clash for main lead!
                out.spotlightTrimDb = std::min(out.spotlightTrimDb, -2.0f);
                const float backingBudget = settings.proCleanMixEnabled ? std::clamp(2.0f / static_cast<float>(std::max(2, vocalCount)), 0.45f, 1.0f) : 1.0f;
                const float minBackVerb = settings.proCleanMixEnabled ? std::min(0.14f, settings.reverbAmount * 0.50f * backingBudget) : 0.14f;
                out.recommendedReverbMix = std::max(out.recommendedReverbMix, minBackVerb);
                if (!out.phaseGuardTriggered)
                    out.widthHigh = std::clamp(out.widthHigh * 1.16f, 0.0f, 1.85f);
            }
        }

        // 35. v17.0 / v53.0 Automatic Frequency-Selective Sub-Only Sidechain (<120 Hz on Bass-family + opted-in synths)
        const bool isBassScRole = (self.role == InstrumentRole::Sub808 || self.role == InstrumentRole::BassReese ||
                                   self.role == InstrumentRole::ElectricBass || self.role == InstrumentRole::SubBassSynth ||
                                   self.role == InstrumentRole::BassBus);
        out.subOnlySidechainActive = (isBassScRole || (settings.subOnlySidechainEnabled &&
            (self.role == InstrumentRole::SupersawChords || self.role == InstrumentRole::PluckArp))) &&
            (out.kickDuckStrength > 0.05f);

        // 36. v51.0: Haas L/R delay-shifting retired for mono-safe, comb-free stereo imaging
        out.haasAlignRightMs = 0.0f;

        // 37. v17.0 / v51.0 AI INTRO / BREAKDOWN INTIMACY CURVE (routed cleanly via gain & warm HF shelf)
        if (settings.intimacyCurveEnabled && self.isActive && out.detectedSection == MixSection::Breakdown)
        {
            if (settings.autoGainAmount > 0.01f)
                out.recommendedGainDb = std::clamp(out.recommendedGainDb - 1.5f, -10.5f, 10.5f);
            out.aiEq6Db[5] = std::clamp(out.aiEq6Db[5] - 0.8f, -5.5f, 3.2f);
        }

        // 37b. Optional ONNX Multi-Track Mix Regressor refinement in live DAW mode
        if (settings.mixRegressor != nullptr && settings.mixRegressor->isModelLoaded()
            && self.isActive && !isDrumAnchorRole(self.role) && !isBassFamilyRole(self.role)
            && !isGroupBusRole(self.role) && self.role != InstrumentRole::MasterBus)
        {
            const auto mixCtx = buildMixContextFeatures(tracks);
            const auto tf = snapshotToAudioFeatures(self);
            const auto pred = settings.mixRegressor->predict(tf, mixCtx);
            if (pred.valid)
            {
                if (settings.autoGainAmount > 0.01f)
                    out.recommendedGainDb = std::clamp(out.recommendedGainDb + 0.35f * pred.gainDeltaDb, -16.5f, 14.0f);
                if (!self.isLocked && !settings.staticStageLockEnabled)
                {
                    const float maxP = effectiveMaxPanForTrack(self, settings.spread, genreCfg.spreadBias);
                    out.recommendedPan = std::clamp(out.recommendedPan + 0.35f * pred.panDelta, -maxP, maxP);
                }
                for (size_t eqi = 0; eqi < 6; ++eqi)
                    out.aiEq6Db[eqi] = std::clamp(out.aiEq6Db[eqi] + 0.35f * pred.eq6DeltaDb[eqi], -5.5f, 3.5f);
            }
        }

        // 38. v53.0: Phone-Bass harmonic waveshaper retired (keeps sub-bass clean and mud-free)
        out.phoneBassHarmonicAmount = 0.0f;

        // v81.0 Analog Console Crosstalk & Per-Instance Dispersion
        out.consoleCrosstalkDb = settings.mixAnalogConsoleMode ? -42.0f : 0.0f;
        out.consoleChannelToleranceDb = 0.0f;
        if (settings.mixAnalogConsoleMode && self.isActive && self.role != InstrumentRole::MasterBus)
        {
            const uint32_t h = static_cast<uint32_t>((self.instanceId * 2654435761ULL) & 0xFFFFu);
            out.consoleChannelToleranceDb = (static_cast<float>(h) / 32768.0f - 1.0f) * 0.35f;
        }

        // v81.0 Syllable-Rate Vocal Reverb Pre-Delay & Tail-Damping Adapter
        out.vocalVerbPreDelayBoostMs = 0.0f;
        out.vocalVerbHighDampDb = 0.0f;
        if (self.isActive && (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::VocalBus)
            && self.transientRatio > 0.30f)
        {
            const float dense = std::clamp((self.transientRatio - 0.30f) / 0.40f, 0.0f, 1.0f);
            out.vocalVerbPreDelayBoostMs = dense * 18.0f;
            out.vocalVerbHighDampDb = -dense * 3.5f;
        }

        // v81.0 Phase-Locked Missing-Fundamental Sub-Bass Translator (< 55 Hz)
        out.missingFundSubHarmonicDrive = 0.0f;
        if (self.isActive && (self.role == InstrumentRole::Sub808 || self.role == InstrumentRole::BassReese)
            && self.fundamentalHz >= 28.0f && self.fundamentalHz < 55.0f)
        {
            const float overtoneShare = self.bands24[6] + self.bands24[7]; // 100-126 Hz
            if (overtoneShare < 0.14f)
                out.missingFundSubHarmonicDrive = std::clamp((0.16f - overtoneShare) * 2.5f, 0.10f, 0.45f);
        }

        // v82.0 Clean Sub-Sine Reinforcement (35-60 Hz), Live Mid-Only Vocal Duck & Reverb Character Selector
        out.cleanSubSineFreqHz = 0.0f;
        out.cleanSubSineMix = 0.0f;
        if (self.isActive && (self.role == InstrumentRole::Kick || self.role == InstrumentRole::ElectricBass)
            && self.fundamentalHz >= 35.0f && self.fundamentalHz <= 75.0f)
        {
            const float subShare = self.bands24[1] + self.bands24[2]; // 31.5-39.5 Hz
            if (subShare < 0.08f)
            {
                out.cleanSubSineFreqHz = std::clamp(self.fundamentalHz, 35.0f, 60.0f);
                out.cleanSubSineMix = std::clamp((0.10f - subShare) * 3.0f, 0.08f, 0.35f);
            }
        }

        out.liveMidOnlyVocalDuckDb = (out.midOnlyUnmaskActive && std::any_of(tracks.begin(), tracks.end(), [](const MixTrackSnapshot& t) {
            return t.isActive && t.role == InstrumentRole::VocalLead && t.rmsDb > -40.0f;
        })) ? -2.2f : 0.0f;

        if (self.role == InstrumentRole::VocalLead || self.role == InstrumentRole::VocalBus || self.role == InstrumentRole::BackingVocals)
            out.resolvedReverbCharacter = (settings.genre == GenreProfile::HipHop808Drill) ? 3 : 0; // TightSlap or Plate
        else if (self.role == InstrumentRole::PadFXRiser || self.role == InstrumentRole::StringsBrass || settings.genre == GenreProfile::CinematicOrchestral)
            out.resolvedReverbCharacter = 1; // Wide Hall
        else if (selfProf.stemGroup == StemGroup::Drums || self.role == InstrumentRole::Guitar || self.role == InstrumentRole::AcousticGuitar)
            out.resolvedReverbCharacter = 2; // Short Room
        else
            out.resolvedReverbCharacter = 0; // Plate

        // v81.0 Per-Track EQ Complexity Budget (Anti-Over-Processing Guard)
        {
            float sumEq = std::abs(out.studioPultecBoostDb) + std::abs(out.studioPultecDipDb);
            for (float v : out.aiEq6Db)
                sumEq += std::abs(v);
            for (float v : out.unmask24Db)
                sumEq += std::abs(v) * 0.25f; // weighted 1/3-oct density
            out.eqComplexityTotalDb = sumEq;
            out.eqBudgetScaleApplied = 1.0f;
            if (sumEq > 16.0f)
            {
                out.eqBudgetScaleApplied = std::clamp(16.0f / sumEq, 0.55f, 1.0f);
                for (float& v : out.aiEq6Db)
                    v *= out.eqBudgetScaleApplied;
            }
        }

        // 38b. v23.0 AI LOW-END LOCK (Kick <-> Sub/Bass 30-120 Hz studio balance anchor)
        out.lowEndStatus.clear();
        out.lowEndLockTrimDb = 0.0f;
        if (settings.lowEndLockEnabled)
        {
            float kickPow = 0.0f, bassPow = 0.0f;
            for (const auto& t : tracks)
            {
                if (!t.isActive)
                    continue;
                const float lowLvl = t.rmsLinear * (t.bandEnergies[0] + t.bandEnergies[1]);
                if (t.role == InstrumentRole::Kick)
                    kickPow += lowLvl * lowLvl;
                else if (t.role == InstrumentRole::Sub808 || t.role == InstrumentRole::BassReese)
                    bassPow += lowLvl * lowLvl;
            }
            if (kickPow > 1e-8f && bassPow > 1e-8f)
            {
                const float diffDb = 10.0f * std::log10(kickPow / bassPow); // kick minus bass, in dB
                constexpr float kTargetDb = 1.5f; // pro club reference: kick slightly above sub
                out.lowEndStatus = (diffDb < -4.0f) ? "KICK BURIED"
                                 : (diffDb > 6.0f ? "SUB TOO THIN" : "CLUB-LOCKED LOW END");
                const float shift = std::clamp((kTargetDb - diffDb) * 0.5f, -2.0f, 2.0f);
                if (self.isActive && self.role == InstrumentRole::Kick)
                    out.lowEndLockTrimDb = shift * 0.5f;
                else if (self.isActive && (self.role == InstrumentRole::Sub808 || self.role == InstrumentRole::BassReese))
                {
                    out.lowEndLockTrimDb = -shift * 0.5f;
                    if (diffDb < -4.0f) // Kick buried: let bass duck deeper under the kick
                        out.kickDuckStrength = std::clamp(out.kickDuckStrength + 0.12f, 0.0f, 1.0f);
                }
                out.recommendedGainDb = std::clamp(out.recommendedGainDb + out.lowEndLockTrimDb, -9.0f, 9.0f);
            }
        }

        // 38c. v52.0: Psychoacoustic 3D Room ITD retired (mono-safe stereo widening + Hall/Ambience handle space cleanly)
        out.psychoSpaceAmount = 0.0f;

        if (settings.aiCompAmount > 0.01f && self.isActive
            && std::isfinite(self.dynamicRangePlr)
            && self.dynamicRangePlr > 0.5f && self.dynamicRangePlr < 6.0f)
        {
            const float relaxation = std::clamp((self.dynamicRangePlr - 2.0f) / 4.0f, 0.35f, 1.0f);
            out.aiCompRatio = std::min(out.aiCompRatio,
                                       std::max(1.2f, 1.0f + (out.aiCompRatio - 1.0f) * relaxation));
            out.aiCompThresholdDb = std::max(out.aiCompThresholdDb,
                                             std::min(-4.0f, out.aiCompThresholdDb + 2.0f * (1.0f - relaxation)));
            out.aiCompMakeupDb *= relaxation;
            out.aiCompMix *= relaxation;
            out.aiCompReleaseMs = std::max(out.aiCompReleaseMs, 70.0f);
            if (self.transientRatio > 0.3f)
                out.aiCompAttackMs = std::max(out.aiCompAttackMs, 18.0f);
            out.overSquashGuardTriggered = true;
        }

        // v83.0 Vocal-Air vs Hi-Hat Yield, Abbey-Road Reverb Shaper, Comb Guard, Comp Makeup Lock & Section Arc
        out.hiHatVocalAirYieldDb = 0.0f;
        if (self.isActive && (self.role == InstrumentRole::HiHatPerc || self.role == InstrumentRole::CymbalsCrash)
            && self.bands24[23] > 0.08f
            && std::any_of(tracks.begin(), tracks.end(), [](const MixTrackSnapshot& t) {
                return t.isActive && t.role == InstrumentRole::VocalLead && t.rmsDb > -40.0f && t.bands24[23] > 0.06f;
            }))
        {
            out.hiHatVocalAirYieldDb = -std::clamp((self.bands24[23] - 0.06f) * 14.0f, 0.8f, 2.5f);
        }

        {
            int activeNonMaster = 0;
            for (const auto& t : tracks)
                if (t.isActive && t.role != InstrumentRole::MasterBus)
                    ++activeNonMaster;
            const float density01 = std::clamp(static_cast<float>(activeNonMaster - 2) / 8.0f, 0.0f, 1.0f);
            out.wetReverbHpfHz = 420.0f + 160.0f * density01;
            out.wetReverbLpfHz = 7200.0f - 2000.0f * density01;
        }

        out.combGuardBandHz = 0.0f;
        out.combGuardWidthScale = 1.0f;
        if (self.isActive && self.role != InstrumentRole::MasterBus
            && (self.stereoCorrelation < 0.25f || self.band3Corr[1] < 0.20f))
        {
            int peakB = 14;
            float peakV = 0.0f;
            for (int b = 10; b <= 20; ++b)
            {
                if (self.bands24[static_cast<size_t>(b)] > peakV)
                {
                    peakV = self.bands24[static_cast<size_t>(b)];
                    peakB = b;
                }
            }
            out.combGuardBandHz = kBand24CenterHz[static_cast<size_t>(peakB)];
            const float worstC = std::min(self.stereoCorrelation, self.band3Corr[1]);
            out.combGuardWidthScale = std::clamp(0.85f - (0.25f - worstC) * 0.8f, 0.45f, 0.92f);
        }

        out.loudnessLockedCompMakeupDb = 0.0f;
        if (out.aiCompMix > 0.05f && out.aiCompRatio > 1.05f && self.rmsDb > -55.0f)
        {
            const float overThresh = std::max(0.0f, self.rmsDb - out.aiCompThresholdDb);
            const float estGr = overThresh * (1.0f - 1.0f / out.aiCompRatio) * out.aiCompMix;
            out.loudnessLockedCompMakeupDb = std::clamp(estGr * 0.72f, 0.0f, 6.0f);
        }

        out.sectionEnergyArcMatchScale = settings.hasReferenceTarget
            ? std::clamp(settings.refSectionLiftDb / 3.0f, 0.70f, 1.40f)
            : 1.0f;

        // 39. v18.0 PLAIN-ENGLISH LIVE AI ACTIVITY NARRATOR & v22.0 CLIP WATCHDOG
        out.clippingTrackName.clear();
        for (const auto& t : tracks)
        {
            if (t.role != InstrumentRole::MasterBus && t.isActive && t.rmsDb > -4.5f)
            {
                out.clippingTrackName = t.trackName;
                break;
            }
        }
        {
            std::vector<std::string> actions;
            if (out.noteClashFixActive)
                actions.push_back(out.noteClashPitchSemitones != 0 ? "Snapping Note Clash to Key" : "Notching Note Clash");
            if (out.isBackingVocalAutoStacked)
                actions.push_back("Stacking Backing Vocal Wide");
            else if (out.spotlightTrimDb < -0.8f)
                actions.push_back("Making Room for Lead");
            else if (out.spotlightTrimDb > 0.5f)
                actions.push_back("Spotlighting Lead");
            if (out.phoneBassHarmonicAmount > 0.08f)
                actions.push_back("Phone Bass Revival");
            if (out.subOnlySidechainActive)
                actions.push_back("Sub-Only Kick Duck");
            if (out.haasAlignRightMs > 0.2f)
                actions.push_back("Fixing Mono Phase");
            if (actions.empty() && self.isActive)
                actions.push_back(std::string("Studio ") + getStudioFlavorName(out.resolvedStudioFlavor));
            actions.push_back(settings.mixHeadroomEnabled ? "-6 dB Headroom Safe" : "Loud Master Mode");

            out.liveActivityLine.clear();
            const size_t lim = std::min<size_t>(3, actions.size());
            for (size_t i = 0; i < lim; ++i)
            {
                if (i > 0) out.liveActivityLine += "  •  ";
                out.liveActivityLine += actions[i];
            }
        }

        return out;
    }

    /**
     * v10.0 Whole-Track Master Mix Director:
     * Takes the song-averaged snapshot of EVERY linked DAW track collected while
     * the Master Bus listened to the full track, and computes a complete tailored
     * SharedTrackDirective (gain, pan, EQ, unmask, sidechain, de-harsh, de-ess,
     * mud vacuum, sub enhance, air lift, OTT, punch, delay, reverb, width, depth)
     * for EVERY individual plugin instance!
     */
    std::vector<SharedTrackDirective> computeMasterMixDirectives(std::vector<MixTrackSnapshot> songTracks,
                                                                 const SolverSettings& masterSettings) const
    {
        std::vector<SharedTrackDirective> directives;
        if (songTracks.empty())
            return directives;

        const auto& genreCfg = getGenreSettings(masterSettings.genre);

        // Sort deterministically by instanceId
        std::sort(songTracks.begin(), songTracks.end(),
                  [](const MixTrackSnapshot& a, const MixTrackSnapshot& b) {
                      return a.instanceId < b.instanceId;
                  });

        // 0. v26.0 / v50.0 AUTOMATIC MIX PRIORITY TIERING ACROSS ALL 36 ROLES
        //    Pick who leads the mix and who sits cleanly in the background before solving pans/EQ/gains!
        const size_t nAll = songTracks.size();
        auto getSongCoOcc = [&](size_t a, size_t b) noexcept -> float {
            if (a == b) return 1.0f;
            if (masterSettings.coOccurrenceMatrix.size() == nAll * nAll)
                return std::clamp(masterSettings.coOccurrenceMatrix[a * nAll + b], 0.0f, 1.0f);
            return 1.0f;
        };

        uint64_t heroMelodicId = 0;
        float bestMelodicScore = -1e6f;
        for (const auto& t : songTracks)
        {
            if (t.role == InstrumentRole::MasterBus || !t.isActive)
                continue;
            if (!isMelodicHeroCandidate(t.role))
                continue;
            const float score = static_cast<float>(getRoleProfile(t.role).priority) * 3.0f + t.rmsDb + t.transientRatio * 4.0f;
            if (score > bestMelodicScore)
            {
                bestMelodicScore = score;
                heroMelodicId = t.instanceId;
            }
        }
        for (auto& t : songTracks)
        {
            if (t.role == InstrumentRole::MasterBus || t.userPriority != 0)
                continue; // Preserve explicit user priority if set
            const int basePri = getRoleProfile(t.role).priority;
            if (isDrumAnchorRole(t.role) || t.role == InstrumentRole::VocalLead ||
                t.role == InstrumentRole::VocalBus || t.instanceId == heroMelodicId)
            {
                t.userPriority = 1; // Foreground / Hero (loud & clear)
            }
            else if (basePri <= 3 || t.role == InstrumentRole::BackingVocals ||
                     t.role == InstrumentRole::FXBus)
            {
                t.userPriority = 3; // Background / Support (audible in background, never crowds lead)
            }
            else
            {
                t.userPriority = 2; // Midground / Normal
            }
        }

        // 1. Solve globally optimal pan layout across the whole song (co-occurrence + twin + bus-hierarchy aware)
        SolverSettings optSettings = masterSettings;
        optSettings.forceReoptimize = true;
        const auto panSol = solve(songTracks, songTracks.front().instanceId, optSettings);

        // 2. Compute song-wide reference loudness (anchored to Kick / Sub / Lead)
        const auto gainLevelFor = [&](size_t index) noexcept {
            const float base = perceptualLevelDb(songTracks[index]);
            if (index >= masterSettings.sectionStats.size())
                return base;
            const auto& stats = masterSettings.sectionStats[index];
            if (stats.activeFrames < 75 || !std::isfinite(stats.integratedLufs)
                || stats.integratedLufs <= -60.0f || stats.integratedLufs > 0.0f)
                return base;
            return base + 0.45f * std::clamp(stats.integratedLufs - base, -6.0f, 6.0f);
        };
        float refDbSum = 0.0f, refW = 0.0f;
        bool hasKick = false;
        for (size_t i = 0; i < songTracks.size(); ++i)
        {
            const auto& t = songTracks[i];
            if (t.role == InstrumentRole::MasterBus || !t.isActive)
                continue;
            if (t.role == InstrumentRole::Kick || t.role == InstrumentRole::DrumLoop || t.role == InstrumentRole::DrumBus)
                hasKick = true;
            if (t.rmsDb > -52.0f)
            {
                const auto& rp = getRoleProfile(t.role);
                const float impliedRef = gainLevelFor(i) - rp.targetRelDb;
                const float w = (rp.priority >= 8) ? 2.5f : 1.0f;
                refDbSum += impliedRef * w;
                refW += w;
            }
        }
        float mixRefDb = (refW > 0.0f) ? (refDbSum / refW) : -14.0f;
        // v14.3/v50.0 Automatic Mixing Headroom scaled by peak concurrent active track density
        float concurrentActive = 0.0f;
        for (size_t i = 0; i < nAll; ++i)
        {
            if (songTracks[i].role == InstrumentRole::MasterBus || !songTracks[i].isActive || songTracks[i].rmsDb <= -52.0f)
                continue;
            float rowConc = 0.0f;
            for (size_t j = 0; j < nAll; ++j)
            {
                if (songTracks[j].role == InstrumentRole::MasterBus || !songTracks[j].isActive || songTracks[j].rmsDb <= -52.0f)
                    continue;
                const float c = getSongCoOcc(i, j);
                if (i == j || c > 0.12f)
                    rowConc += c;
            }
            concurrentActive = std::max(concurrentActive, rowConc);
        }
        if (masterSettings.mixHeadroomEnabled)
        {
            mixRefDb = std::min(mixRefDb - 2.0f, -15.5f);
            if (concurrentActive > 4.0f)
                mixRefDb -= std::clamp(1.5f * std::log2(concurrentActive / 4.0f), 0.0f, 7.0f);
        }

        // 3. Build a custom directive for every non-Master track (across all 36 roles)
        const size_t n = songTracks.size();

        // v53.0: Estimate Global Song Key Root (0..11) + Average Mix Crest (PLR) for Reference Punch Matching
        std::array<float, 12> keyVotes {};
        float mixPlrSum = 0.0f;
        int mixPlrCount = 0;
        for (const auto& st : songTracks)
        {
            if (!st.isActive || st.role == InstrumentRole::MasterBus)
                continue;
            mixPlrSum += st.dynamicRangePlr;
            ++mixPlrCount;
            if (st.midiNote >= 0)
            {
                const int pc = st.midiNote % 12;
                const float w = (isBassFamilyRole(st.role) || isLeadFocusRole(st.role)) ? 2.0f : 1.0f;
                keyVotes[static_cast<size_t>(pc)] += w;
            }
        }
        int songRootPc = -1;
        float bestKeyVote = 1.9f;
        for (int pc = 0; pc < 12; ++pc)
        {
            if (keyVotes[static_cast<size_t>(pc)] > bestKeyVote)
            {
                bestKeyVote = keyVotes[static_cast<size_t>(pc)];
                songRootPc = pc;
            }
        }
        const float avgMixPlr = (mixPlrCount > 0) ? (mixPlrSum / static_cast<float>(mixPlrCount)) : 10.0f;
        const float refCrestDiffDb = (masterSettings.hasReferenceTarget && masterSettings.refPlr > 2.0f)
            ? std::clamp(avgMixPlr - masterSettings.refPlr, -4.0f, 4.0f)
            : 0.0f;

        int fxActiveCount = 0;
        for (const auto& ft : songTracks)
            if (ft.isActive && ft.role != InstrumentRole::MasterBus && getRoleProfile(ft.role).reverbScale > 0.25f)
                ++fxActiveCount;
        const float minFxScale = (fxActiveCount > 8) ? 0.22f : 0.45f;
        const float globalProCleanFxScale = (fxActiveCount > 2)
            ? std::clamp(2.0f / static_cast<float>(fxActiveCount), minFxScale, 1.0f)
            : 1.0f;

        std::vector<size_t> dirToSongIdx;
        dirToSongIdx.reserve(n);
        std::vector<float> avgCoOccPerDir;
        avgCoOccPerDir.reserve(n);

        for (size_t i = 0; i < n; ++i)
        {
            const auto& t = songTracks[i];
            if (t.role == InstrumentRole::MasterBus || t.instanceId == 0)
                continue;

            const auto& rp = getRoleProfile(t.role);
            SharedTrackDirective d;
            d.valid = 1;
            d.targetInstanceId = t.instanceId;
            d.assignedRole = static_cast<int32_t>(t.role);
            d.assignedPriority = t.userPriority;
            d.staticMixLock = masterSettings.dynamicAutoMixMode ? 0 : 1;
            d.assignedPan = (i < panSol.allTargetPans.size()) ? panSol.allTargetPans[i] : 0.0f;

            // Compute co-occurrence-weighted spectral overlap with higher effective-priority tracks
            float maxHigherOverlap = 0.0f;
            float coSum = 0.0f;
            int activePeers = 0;
            const int selfEffPri = effectiveTrackPriority(t);
            for (size_t j = 0; j < n; ++j)
            {
                if (i == j || songTracks[j].role == InstrumentRole::MasterBus || !songTracks[j].isActive)
                    continue;
                const float cOcc = getSongCoOcc(i, j);
                coSum += cOcc;
                ++activePeers;
                if (cOcc < 0.08f)
                    continue;
                if (effectiveTrackPriority(songTracks[j]) > selfEffPri)
                    maxHigherOverlap = std::max(maxHigherOverlap, computeSpectralOverlap(t.bandEnergies, songTracks[j].bandEnergies) * cOcc);
            }
            const float trackAvgCoOcc = (activePeers > 0) ? std::clamp(coSum / static_cast<float>(activePeers), 0.15f, 1.0f) : 1.0f;

            // Exact whole-song gain staging + anti-overlap trim + v52.0 LUFS-I & Crest-Aware Auto-Gain
            if (t.isActive && t.rmsDb > -65.0f)
            {
                const float priTrimDb = (t.userPriority == 1) ? 1.0f : (t.userPriority == 3 ? -0.8f : 0.0f);
                const float trackLvlDb = gainLevelFor(i);
                const float baseDesiredDb = mixRefDb + rp.targetRelDb;
                // Do not stack anti-overlap cuts on tracks already quieter than their target level.
                const float overlapDuckDb = (masterSettings.antiOverlapGainEnabled && maxHigherOverlap > 0.35f
                                             && trackLvlDb >= baseDesiredDb - 4.0f)
                    ? -std::clamp((maxHigherOverlap - 0.30f) * 2.4f, 0.0f, 1.5f)
                    : 0.0f;
                const float crestOffsetDb = (t.dynamicRangePlr > 13.0f) ? 0.8f
                                          : (t.dynamicRangePlr < 6.0f ? -0.8f : 0.0f);
                const float desiredDb = baseDesiredDb + priTrimDb + overlapDuckDb + crestOffsetDb;
                float gainDb = desiredDb - trackLvlDb;
                if (t.role != InstrumentRole::BackgroundNoise && t.role != InstrumentRole::FoleyAmbience
                    && t.stereoCorrelation > 0.15f
                    && trackLvlDb < mixRefDb - 10.5f)
                {
                    const float minAudibleGain = std::clamp((mixRefDb - 10.5f) - trackLvlDb, -6.5f, 13.5f);
                    gainDb = std::max(gainDb, minAudibleGain);
                }
                d.assignedGainDb = std::clamp(gainDb, -16.5f, 14.0f);
            }

            const bool isLowAnchor  = isDrumAnchorRole(t.role);
            const bool isBassFamily = isBassFamilyRole(t.role);
            const bool isLeadOrVox  = isLeadFocusRole(t.role);
            const bool isBrightTop  = isBrightTopRole(t.role);
            const bool isTransientPerc = (t.role == InstrumentRole::Kick || t.role == InstrumentRole::SnareClap ||
                                          t.role == InstrumentRole::PluckArp || t.role == InstrumentRole::DrumLoop ||
                                          t.role == InstrumentRole::Percussion || t.role == InstrumentRole::Toms808Tom ||
                                          t.role == InstrumentRole::ArpSequence || t.role == InstrumentRole::HarpPlucked);

            d.spread = std::clamp(85.0f * genreCfg.spreadBias, 40.0f, 100.0f);
            d.unmaskAmount = isLowAnchor ? 25.0f : (maxHigherOverlap > 0.62f ? 78.0f : 55.0f);
            d.sidechainAmount = (hasKick && rp.kickDuckScale > 0.35f) ? std::clamp(62.0f * genreCfg.sidechainBias, 20.0f, 88.0f)
                              : (rp.leadDuckScale > 0.35f ? 42.0f : 0.0f);
            if (perceptualLevelDb(t) < mixRefDb - 8.0f && t.stereoCorrelation > 0.25f)
                d.sidechainAmount *= 0.55f;
            d.deHarshAmount = (t.resonanceSeverity > 0.35f) ? 78.0f : (isLowAnchor ? 15.0f : 42.0f);
            d.deEssAmount = isBrightTop ? 65.0f : (isBassFamily ? 0.0f : std::clamp(rp.deEssScale * 55.0f, 0.0f, 55.0f));
            d.ottAmount = 0.0f; // v51.0: Zero OTT auto-squash in AI AutoMix (transparent pro mixing)
            d.transientAmount = isTransientPerc ? 62.0f : (rp.transientBias < -0.15f ? 18.0f : 34.0f);
            const bool analogStyle = masterSettings.mixAnalogConsoleMode || !masterSettings.proCleanMixEnabled;
            d.saturationAmount = analogStyle
                ? (isBassFamily ? 34.0f : (isLeadOrVox ? 22.0f : 16.0f))
                : 8.0f;

            // v51.0: Harmonic-free sub rescue via clean +65 Hz EQ rather than zero-crossing synth; Air Lift via shelf
            d.subEnhance = 0.0f;
            const float highAir = t.bandEnergies[6] + t.bandEnergies[7];
            d.airLift = (!isBassFamily && highAir < 0.12f) ? 70.0f : (!isBassFamily ? 28.0f : 0.0f);
            const float presenceGuard = std::clamp(1.0f - (t.bandEnergies[5] - 0.18f) * 3.5f, 0.25f, 1.0f);
            d.airLift *= presenceGuard;
            if (t.dynamicRangePlr > 0.5f)
                d.saturationAmount *= std::clamp((t.dynamicRangePlr - 3.5f) / 4.5f, 0.35f, 1.0f);

            d.depthAmount = isLowAnchor ? 0.0f
                          : (t.userPriority == 1 ? 15.0f
                          : (t.userPriority == 3 ? 62.0f : std::clamp(45.0f * genreCfg.depthBias, 15.0f, 80.0f)));
            d.widthAmount = isLowAnchor ? 20.0f : std::clamp(58.0f * genreCfg.widthBias, 25.0f, 85.0f);
            const bool noWetRole = isLowAnchor || isBassFamily ||
                                   t.role == InstrumentRole::Toms808Tom ||
                                   t.role == InstrumentRole::BackgroundNoise;
            d.delayAmount = noWetRole ? 0.0f : std::clamp(rp.delayScale * 40.0f, 0.0f, 38.0f);
            d.reverbAmount = noWetRole ? 0.0f
                           : ((t.role == InstrumentRole::PadFXRiser || t.role == InstrumentRole::FXBus ||
                               t.role == InstrumentRole::FoleyAmbience) ? 45.0f
                            : std::clamp(rp.reverbScale * 34.0f, 0.0f, 36.0f));
            d.tightenAmount = (rp.tightenScale >= 0.65f) ? 52.0f : std::clamp(rp.tightenScale * 45.0f, 0.0f, 45.0f);
            d.mudVacuum = (!isLowAnchor && t.bandEnergies[2] > 0.18f) ? 74.0f : (!isLowAnchor ? 35.0f : 0.0f);
            d.parallelPunch = analogStyle
                ? (((isTransientPerc || isBassFamily || isLeadOrVox) && t.dynamicRangePlr > 8.5f) ? 54.0f : 18.0f)
                : 0.0f;
            d.doublerAmount = 0.0f; // v51.0: Comb-free AutoMix never auto-injects chorus doubler

            const float refBassMonoBias = masterSettings.hasReferenceTarget
                ? std::clamp((0.5f - masterSettings.refStereoWidth) * 30.0f, -15.0f, 15.0f)
                : 0.0f;
            d.bassMonoFreq = std::clamp(genreCfg.defaultBassMonoHz + refBassMonoBias, 85.0f, 145.0f);
            // v61.0: Kick/Bass Spectral Peak Analysis & Dynamic Notch
            if (t.role == InstrumentRole::Kick || t.role == InstrumentRole::Sub808 || isBassFamilyRole(t.role))
            {
                float peakFreq = 0.0f;
                float maxSubEnergy = -1.0f;
                for (int b = 0; b < 6; ++b)
                {
                    if (t.bands24[b] > maxSubEnergy)
                    {
                        maxSubEnergy = t.bands24[b];
                        peakFreq = kBand24CenterHz[b];
                    }
                }

                float otherPeakFreq = 0.0f;
                float otherMaxSubEnergy = -1.0f;
                for (const auto& otherT : songTracks)
                {
                    if (otherT.instanceId == t.instanceId) continue;
                    if (otherT.role == InstrumentRole::Kick || otherT.role == InstrumentRole::Sub808 || isBassFamilyRole(otherT.role))
                    {
                        float otherMaxEnergy = -1.0f;
                        float otherPeakFreqLocal = 0.0f;
                        for (int b = 0; b < 6; ++b)
                        {
                            if (otherT.bands24[b] > otherMaxEnergy)
                            {
                                otherMaxEnergy = otherT.bands24[b];
                                otherPeakFreqLocal = kBand24CenterHz[b];
                            }
                        }
                        if (otherMaxEnergy > otherMaxSubEnergy)
                        {
                            otherMaxSubEnergy = otherMaxEnergy;
                            otherPeakFreq = otherPeakFreqLocal;
                        }
                    }
                }

                if (otherMaxSubEnergy > 0.1f && std::abs(peakFreq - otherPeakFreq) < 15.0f)
                {
                    for (int b = 0; b < static_cast<int>(kNumBands24); ++b)
                    {
                        if (std::abs(kBand24CenterHz[b] - peakFreq) < 15.0f)
                        {
                            d.assignedUnmask24Db[b] = std::clamp(d.assignedUnmask24Db[b] - 3.0f, -6.0f, 1.5f);
                        }
                    }
                }
            }
            // v60.0: Automatic Sub-Bass Mono-Fold Cancellation Guard
            if (t.isActive && (t.bandEnergies[0] + t.bandEnergies[1]) > 0.35f && t.stereoCorrelation < 0.35f)
                d.bassMonoFreq = std::max(d.bassMonoFreq, 150.0f);
            // v62.0: Automatic Sub-Bass Mono-Fold Cancellation Guard (Update)
            if (t.isActive && (t.bandEnergies[0] + t.bandEnergies[1]) > 0.35f && t.stereoCorrelation < 0.35f)
                d.bassMonoFreq = std::max(d.bassMonoFreq, 150.0f);
            d.aiPolish = 80.0f * std::clamp(masterSettings.proposalStrengthScale, 0.90f, 1.10f);
            d.aiEqAmount = (maxHigherOverlap > 0.55f) ? 85.0f : (isLowAnchor ? 60.0f : 72.0f);
            d.aiCompAmount = (t.dynamicRangePlr > 10.0f) ? 78.0f
                           : (t.dynamicRangePlr < 5.5f) ? 28.0f
                           : (isLeadOrVox || isBassFamily ? 68.0f : 55.0f);
            d.studioFinish = analogStyle ? 65.0f : 25.0f;
            d.studioFlavor = 0; // AutoAI picks SSL/Neve/Tape/Clean per role
            d.mixStyleMode = analogStyle ? 1 : 0;
            d.sidechainReleaseMs = 0.0f; // 0 = BPM-synced 1/16th release (crest-scaled in DSP)

            // Apply explicit Producer Target Bias (Vocal Forwardness & Low-End Weight)
            if (isLeadOrVox && t.isActive)
                d.assignedGainDb = std::clamp(d.assignedGainDb + masterSettings.vocalForwardDb, -16.5f, 12.0f);
            else if (!isLowAnchor && !isBassFamily && t.userPriority >= 2 && std::abs(masterSettings.vocalForwardDb) > 0.05f && t.isActive)
                d.assignedGainDb = std::clamp(d.assignedGainDb - masterSettings.vocalForwardDb * 0.35f, -16.5f, 12.0f);
            if ((t.role == InstrumentRole::Kick || isBassFamily || t.role == InstrumentRole::BassBus) && t.isActive)
                d.assignedGainDb = std::clamp(d.assignedGainDb + masterSettings.lowEndWeightDb, -16.5f, 12.0f);

            // Clean vs Analog discipline
            if (!analogStyle)
            {
                d.saturationAmount = std::min(d.saturationAmount, 8.0f);
                d.ottAmount        = 0.0f;
                d.parallelPunch    = std::min(d.parallelPunch, 12.0f);
                d.studioFinish     = std::min(d.studioFinish, 25.0f);
                d.subEnhance       = 0.0f;
                d.doublerAmount    = 0.0f;
                d.reverbAmount = std::min(d.reverbAmount * globalProCleanFxScale, 12.0f);
                d.delayAmount  = std::min(d.delayAmount  * globalProCleanFxScale, 10.0f);
            }

            // v21.0 / v51.0: Solve exact whole-song 6-Band EQ, 24-Band Surgical Pocket, HPF, Phase Align & Comp
            SolverSettings trackSolveCfg = optSettings;
            trackSolveCfg.proCleanMixEnabled = !analogStyle;
            trackSolveCfg.mixAnalogConsoleMode = analogStyle;
            trackSolveCfg.aiEqAmount = d.aiEqAmount * 0.01f;
            trackSolveCfg.aiCompAmount = d.aiCompAmount * 0.01f;
            trackSolveCfg.aiPolishMacro = d.aiPolish * 0.01f;
            const auto trackSol = solve(songTracks, t.instanceId, trackSolveCfg);

            if (trackSol.hasActiveParentBus)
            {
                d.saturationAmount *= 0.55f;
                d.ottAmount        = 0.0f;
                d.parallelPunch    *= 0.55f;
            }
            if (!isLowAnchor)
                d.widthAmount = std::clamp(trackSol.recommendedWidth * 50.0f * genreCfg.widthBias, 22.0f, 88.0f);
            for (size_t k = 0; k < 6; ++k)
                d.assignedEq6Db[k] = trackSol.aiEq6Db[k];
            d.hasSeparatedMasking24 = 1;
            for (size_t b24 = 0; b24 < static_cast<size_t>(kNumBands24); ++b24)
            {
                d.assignedUnmask24Db[b24] = trackSol.unmask24Db[b24];
                d.assignedMasking24Db[b24] = trackSol.unmask24Db[b24];
            }
            d.assignedHpfHz = trackSol.recommendedHpfHz;
            d.assignedPhaseInvert = trackSol.recommendPolarityInvert ? 1 : 0;
            d.assignedPhaseDelayMs = trackSol.recommendedPhaseDelayMs;

            // v51.0 Full Post-EQ Predicted RMS Re-Leveling & Comp Threshold Calibration (HPF + 24B + 6B + Mud + Air)
            float fullPostEqShiftDb = 0.0f;
            {
                const float w[6] = {
                    t.bandEnergies[0], t.bandEnergies[1], t.bandEnergies[2],
                    0.5f * (t.bandEnergies[3] + t.bandEnergies[4]), t.bandEnergies[5],
                    0.5f * (t.bandEnergies[6] + t.bandEnergies[7])
                };
                for (int k = 0; k < 6; ++k)
                    fullPostEqShiftDb += w[k] * d.assignedEq6Db[k];
                float sum24 = 0.0f, dot24 = 0.0f;
                for (int b24 = 0; b24 < kNumBands24; ++b24)
                {
                    sum24 += t.bands24[static_cast<size_t>(b24)];
                    dot24 += t.bands24[static_cast<size_t>(b24)] * d.assignedUnmask24Db[b24];
                }
                if (sum24 > 0.05f)
                    fullPostEqShiftDb += dot24 / sum24;
                if (d.assignedHpfHz >= 50.0f)
                {
                    const float h0 = std::clamp((d.assignedHpfHz - 25.0f) / 65.0f, 0.0f, 1.0f);
                    const float h1 = std::clamp((d.assignedHpfHz - 95.0f) / 110.0f, 0.0f, 1.0f);
                    fullPostEqShiftDb -= (t.bandEnergies[0] * h0 + t.bandEnergies[1] * h1 * 0.6f) * 5.5f;
                }
                fullPostEqShiftDb = std::clamp(fullPostEqShiftDb, -7.5f, 4.5f);
                if (t.isActive && t.rmsDb > -65.0f)
                {
                    // v61.0: K-weighted LUFS skew + Crest-aware headroom pre-trim
                    const float lufsSkewDb = (t.integratedLufs > -55.0f)
                        ? std::clamp((t.integratedLufs - t.rmsDb) * 0.25f, -1.5f, 1.5f)
                        : 0.0f;
                    const float crestTrimDb = (!isLowAnchor && !isLeadOrVox && t.rmsDb > -20.0f && t.dynamicRangePlr > 0.5f && t.dynamicRangePlr < 6.0f)
                        ? -std::clamp((6.0f - t.dynamicRangePlr) * 0.35f, 0.0f, 1.5f)
                        : 0.0f;
                    d.assignedGainDb = std::clamp(d.assignedGainDb - fullPostEqShiftDb * 0.65f - lufsSkewDb + crestTrimDb, -16.5f, 12.0f);
                }
            }
            d.assignedCompThreshDb = std::clamp(trackSol.aiCompThresholdDb, -46.0f, -4.0f);
            d.assignedCompRatio = trackSol.aiCompRatio;
            d.assignedCompAttackMs = trackSol.aiCompAttackMs;
            d.assignedCompReleaseMs = trackSol.aiCompReleaseMs;
            d.assignedCompMakeupDb = trackSol.aiCompMakeupDb;
            d.assignedCompMix = trackSol.aiCompMix;

            // v51.0 Whole-Song Per-Section Automation (0=Drop, 1=Breakdown, 2=Buildup)
            {
                SectionAutomationContext sectionCtx;
                sectionCtx.isLowAnchor = isLowAnchor;
                sectionCtx.isBassFamily = isBassFamily;
                sectionCtx.isLeadOrVox = isLeadOrVox;
                sectionCtx.intimacyCurveEnabled = masterSettings.intimacyCurveEnabled;
                sectionCtx.dynamicAutoMixMode = masterSettings.dynamicAutoMixMode;
                sectionCtx.userPriority = t.userPriority;
                sectionCtx.trackAvgCoOcc = trackAvgCoOcc;
                sectionCtx.levelStrength = masterSettings.sectionLevelStrength;
                sectionCtx.levelToleranceDb = masterSettings.sectionLevelToleranceDb;
                applySectionAutomation(d, sectionCtx,
                                       i < masterSettings.sectionStats.size() ? &masterSettings.sectionStats[i] : nullptr,
                                       t.bands24);
            }

            // v53.0: Reference Per-Band Crest & Punch Matching
            if (std::abs(refCrestDiffDb) > 1.2f && !isLowAnchor)
            {
                d.assignedCompThreshDb = std::clamp(d.assignedCompThreshDb - refCrestDiffDb * 0.45f, -28.0f, -6.0f);
                if (refCrestDiffDb < -1.5f)
                    d.transientAmount = std::clamp(d.transientAmount + 10.0f, 0.0f, 100.0f);
            }

            // v53.0: Global Song Key-Aware 24-Band Unmasking (protect root/5th harmonics, tame non-scale buildup)
            if (songRootPc >= 0 && t.midiNote >= 0 && !isLowAnchor && !isLeadOrVox && t.userPriority >= 2)
            {
                const int relPc = ((t.midiNote % 12) - songRootPc + 12) % 12;
                const bool isNonDiatonicClash = (relPc == 1 || relPc == 6 || relPc == 11);
                if (isNonDiatonicClash && t.fundamentalHz >= 45.0f && t.fundamentalHz <= 1200.0f)
                {
                    int clashB24 = 0;
                    float bestDist = 1e9f;
                    for (int b24 = 2; b24 < 16; ++b24)
                    {
                        const float dist = std::abs(kBand24CenterHz[static_cast<size_t>(b24)] - t.fundamentalHz);
                        if (dist < bestDist) { bestDist = dist; clashB24 = b24; }
                    }
                    d.assignedUnmask24Db[clashB24] = std::clamp(d.assignedUnmask24Db[clashB24] - 0.65f, -5.5f, 1.8f);
                }
            }

            d.phaseGuard = 1;
            d.autoHpf = 1;
            d.autoGain = 1;
            d.contrastSpace = 1;
            d.vocalRider = isLeadOrVox ? 1 : 0;

            directives.push_back(d);
            dirToSongIdx.push_back(i);
            avgCoOccPerDir.push_back(trackAvgCoOcc);
        }

        // 3b. v60.0 Stereo-Pair & Stack Coherence Lock (harmonize HPF & Comp timing across paired tracks)
        for (size_t a = 0; a < directives.size(); ++a)
        {
            const auto roleA = static_cast<InstrumentRole>(directives[a].assignedRole);
            if (roleA == InstrumentRole::MasterBus || roleA == InstrumentRole::Kick || roleA == InstrumentRole::Sub808)
                continue;
            const bool pairableRole = (roleA == InstrumentRole::Guitar || roleA == InstrumentRole::BackingVocals ||
                                       roleA == InstrumentRole::PianoKeys || roleA == InstrumentRole::StringsBrass ||
                                       roleA == InstrumentRole::PadFXRiser);
            if (!pairableRole)
                continue;
            for (size_t b = a + 1; b < directives.size(); ++b)
            {
                if (static_cast<InstrumentRole>(directives[b].assignedRole) != roleA)
                    continue;
                const bool oppositePan = (directives[a].assignedPan * directives[b].assignedPan < -0.15f);
                if (oppositePan || roleA == InstrumentRole::BackingVocals)
                {
                    const float sharedHpf = std::max(directives[a].assignedHpfHz, directives[b].assignedHpfHz);
                    const float sharedAtk = 0.5f * (directives[a].assignedCompAttackMs + directives[b].assignedCompAttackMs);
                    const float sharedRel = 0.5f * (directives[a].assignedCompReleaseMs + directives[b].assignedCompReleaseMs);
                    directives[a].assignedHpfHz = sharedHpf;
                    directives[b].assignedHpfHz = sharedHpf;
                    directives[a].assignedCompAttackMs = sharedAtk;
                    directives[b].assignedCompAttackMs = sharedAtk;
                    directives[a].assignedCompReleaseMs = sharedRel;
                    directives[b].assignedCompReleaseMs = sharedRel;
                }
            }
        }

        // 3c. v68.0 Stereo L/R Energy Balance Trim across opposing secondary panned tracks
        {
            double energyL = 0.0, energyR = 0.0;
            for (size_t idx = 0; idx < directives.size(); ++idx)
            {
                const auto& t = songTracks[dirToSongIdx[idx]];
                if (!t.isActive || t.rmsDb <= -52.0f)
                    continue;
                const float lin = std::pow(10.0f, (t.rmsDb + directives[idx].assignedGainDb) / 20.0f);
                const float angle = (directives[idx].assignedPan + 1.0f) * 0.5f * 1.5707963268f;
                const float gL = std::cos(angle);
                const float gR = std::sin(angle);
                energyL += static_cast<double>(lin * lin * gL * gL);
                energyR += static_cast<double>(lin * lin * gR * gR);
            }
            if (energyL > 1e-7 && energyR > 1e-7)
            {
                const float lrDiffDb = static_cast<float>(10.0 * std::log10(energyL / energyR));
                if (std::abs(lrDiffDb) > 1.5f)
                {
                    const float trimHeavy = -std::clamp((std::abs(lrDiffDb) - 1.5f) * 0.25f, 0.0f, 0.80f);
                    const bool leftHeavy = (lrDiffDb > 0.0f);
                    for (size_t idx = 0; idx < directives.size(); ++idx)
                    {
                        const auto role = static_cast<InstrumentRole>(directives[idx].assignedRole);
                        if (role == InstrumentRole::MasterBus || role == InstrumentRole::Kick ||
                            role == InstrumentRole::Sub808 || role == InstrumentRole::VocalLead)
                            continue;
                        if ((leftHeavy && directives[idx].assignedPan < -0.18f) ||
                            (!leftHeavy && directives[idx].assignedPan > 0.18f))
                        {
                            directives[idx].assignedGainDb = std::clamp(directives[idx].assignedGainDb + trimHeavy, -10.5f, 10.5f);
                        }
                    }
                }
            }
        }

        // 3d. v90.1 Automatic 4-Stem Group Target Balancing (Drums / Bass / Synths / Vocals)
        if (directives.size() >= 3)
        {
            std::array<double, 4> stemPow { 0.0, 0.0, 0.0, 0.0 };
            std::array<int, 4> stemCount { 0, 0, 0, 0 };
            auto getStemIdx = [](InstrumentRole r) noexcept -> int {
                if (r == InstrumentRole::Kick || r == InstrumentRole::SnareClap || r == InstrumentRole::HiHatPerc ||
                    r == InstrumentRole::CymbalsCrash || r == InstrumentRole::DrumLoop ||
                    r == InstrumentRole::Percussion || r == InstrumentRole::Toms808Tom)
                    return 0; // Drums
                if (r == InstrumentRole::Sub808 || r == InstrumentRole::BassReese || r == InstrumentRole::ElectricBass || r == InstrumentRole::SubBassSynth)
                    return 1; // Bass
                if (r == InstrumentRole::VocalLead || r == InstrumentRole::BackingVocals || r == InstrumentRole::ChoirEnsemble)
                    return 3; // Vocals
                if (r == InstrumentRole::MasterBus)
                    return -1;
                return 2; // Synths / Guitars / Keys
            };
            for (size_t idx = 0; idx < directives.size(); ++idx)
            {
                const auto& t = songTracks[dirToSongIdx[idx]];
                if (!t.isActive || t.rmsDb <= -52.0f)
                    continue;
                const int sg = getStemIdx(static_cast<InstrumentRole>(directives[idx].assignedRole));
                if (sg >= 0)
                {
                    const double lin = std::pow(10.0, static_cast<double>(t.rmsDb + directives[idx].assignedGainDb) / 20.0);
                    stemPow[static_cast<size_t>(sg)] += lin * lin;
                    ++stemCount[static_cast<size_t>(sg)];
                }
            }
            const double totPow = stemPow[0] + stemPow[1] + stemPow[2] + stemPow[3];
            if (totPow > 1e-8)
            {
                const std::array<float, 4> tgtShare { 0.30f, 0.24f, 0.24f, 0.22f };
                std::array<float, 4> stemTrimDb { 0.0f, 0.0f, 0.0f, 0.0f };
                for (size_t sg = 0; sg < 4; ++sg)
                {
                    if (stemCount[sg] > 0 && stemPow[sg] > 1e-9)
                    {
                        const float curShare = static_cast<float>(stemPow[sg] / totPow);
                        const float ratioDb = 10.0f * std::log10(std::clamp(tgtShare[sg] / std::max(curShare, 0.02f), 0.5f, 2.0f));
                        stemTrimDb[sg] = std::clamp(ratioDb * 0.45f, -1.5f, 1.5f);
                    }
                }
                for (size_t idx = 0; idx < directives.size(); ++idx)
                {
                    const int sg = getStemIdx(static_cast<InstrumentRole>(directives[idx].assignedRole));
                    if (sg >= 0)
                        directives[idx].assignedGainDb = std::clamp(directives[idx].assignedGainDb + stemTrimDb[static_cast<size_t>(sg)], -10.5f, 10.5f);
                }
            }
        }

        // 4. v51.0 Iterative 3-Pass Closed-Loop Virtual Master Sum + Proactive 24-Band Ref/Genre Spectral Projection
        if (directives.size() >= 2)
        {
            // Build normalized 24-band spectral target (Reference Track if loaded, else smoothly interpolated Genre Curve)
            std::array<float, kNumBands24> target24 {};
            double t24Sum = 0.0;
            bool use24Proj = false;
            if (masterSettings.hasReferenceTarget)
            {
                for (int b = 0; b < kNumBands24; ++b)
                {
                    target24[static_cast<size_t>(b)] = std::max(0.0f, masterSettings.refBands24[static_cast<size_t>(b)]);
                    t24Sum += target24[static_cast<size_t>(b)];
                }
                use24Proj = (t24Sum > 0.05);
            }
            if (!use24Proj)
            {
                std::array<float, 6> g6 {};
                switch (masterSettings.genre)
                {
                    case GenreProfile::TechnoHouse:         g6 = { 0.24f, 0.20f, 0.16f, 0.14f, 0.14f, 0.08f }; break;
                    case GenreProfile::MelodicEDM:          g6 = { 0.21f, 0.18f, 0.17f, 0.16f, 0.16f, 0.09f }; break;
                    case GenreProfile::DnBDubstepTrap:      g6 = { 0.27f, 0.19f, 0.14f, 0.14f, 0.15f, 0.10f }; break;
                    case GenreProfile::PopRnBVocal:         g6 = { 0.20f, 0.18f, 0.16f, 0.18f, 0.18f, 0.10f }; break;
                    case GenreProfile::HipHop808Drill:      g6 = { 0.28f, 0.18f, 0.14f, 0.16f, 0.15f, 0.09f }; break;
                    case GenreProfile::RockIndieLive:       g6 = { 0.19f, 0.20f, 0.18f, 0.18f, 0.16f, 0.09f }; break;
                    case GenreProfile::CinematicOrchestral: g6 = { 0.21f, 0.22f, 0.19f, 0.16f, 0.13f, 0.09f }; break;
                    default:                                g6 = { 0.20f, 0.21f, 0.18f, 0.16f, 0.14f, 0.08f }; break;
                }
                static constexpr float kBand6Pos[6] = { 2.0f, 6.0f, 10.5f, 14.5f, 18.5f, 22.0f };
                t24Sum = 0.0;
                for (int b = 0; b < kNumBands24; ++b)
                {
                    const float bf = static_cast<float>(b);
                    float val = g6[5];
                    if (bf <= kBand6Pos[0])
                        val = g6[0];
                    else if (bf >= kBand6Pos[5])
                        val = g6[5];
                    else
                    {
                        for (int k = 0; k < 5; ++k)
                        {
                            if (bf >= kBand6Pos[k] && bf <= kBand6Pos[k + 1])
                            {
                                const float frac = (bf - kBand6Pos[k]) / (kBand6Pos[k + 1] - kBand6Pos[k]);
                                val = g6[k] + frac * (g6[k + 1] - g6[k]);
                                break;
                            }
                        }
                    }
                    target24[static_cast<size_t>(b)] = val * 0.25f;
                    t24Sum += target24[static_cast<size_t>(b)];
                }
                use24Proj = (t24Sum > 0.05);
            }
            if (use24Proj && t24Sum > 1e-6)
            {
                const float invT = static_cast<float>(1.0 / t24Sum);
                for (auto& v : target24)
                    v *= invT;
            }

            const float projStrength = masterSettings.hasReferenceTarget
                ? std::clamp(0.45f + 0.55f * masterSettings.refMatchAmount, 0.25f, 1.0f)
                : 0.55f;

            for (int simPass = 0; simPass < 3; ++simPass)
            {
                float sumPowL = 0.0f, sumPowR = 0.0f;
                float kickSubPow = 0.0f, bassSubPow = 0.0f;
                std::array<float, 4> stemPow {}; // 0=Drums, 1=Bass, 2=Synths/FX, 3=Vocals
                std::array<double, kNumBands24> sumBandPow24 {};
                int simActiveCount = 0;

                for (size_t di = 0; di < directives.size(); ++di)
                {
                    const auto& t = songTracks[dirToSongIdx[di]];
                    const auto& d = directives[di];
                    if (!t.isActive || t.rmsDb <= -52.0f)
                        continue;
                    ++simActiveCount;

                    const float gainLin = std::pow(10.0f, std::clamp(d.assignedGainDb, -12.0f, 12.0f) / 20.0f);
                    const float effRms = t.rmsLinear * gainLin;
                    const float powTrack = effRms * effRms * avgCoOccPerDir[di];

                    const auto sg = getRoleProfile(t.role).stemGroup;
                    if (sg == StemGroup::Drums) stemPow[0] += powTrack;
                    else if (sg == StemGroup::Bass) stemPow[1] += powTrack;
                    else if (sg == StemGroup::Vocals) stemPow[3] += powTrack;
                    else if (sg != StemGroup::Master) stemPow[2] += powTrack;

                    const float angle = (std::clamp(d.assignedPan, -1.0f, 1.0f) + 1.0f) * 0.5f * 1.5707963f;
                    const float gL = std::cos(angle);
                    const float gR = std::sin(angle);
                    sumPowL += powTrack * gL * gL;
                    sumPowR += powTrack * gR * gR;

                    const float subShare = std::clamp(t.bandEnergies[0] + 0.6f * t.bandEnergies[1], 0.0f, 1.0f);
                    const float subEqGain = std::pow(10.0f, 0.5f * (d.assignedEq6Db[0] + 0.5f * d.assignedEq6Db[1]) / 20.0f);
                    const float lowPow = powTrack * subShare * subEqGain * subEqGain;
                    if (isDrumAnchorRole(t.role))
                        kickSubPow += lowPow;
                    else if (isBassFamilyRole(t.role))
                        bassSubPow += lowPow;

                    for (int b24 = 0; b24 < kNumBands24; ++b24)
                    {
                        const float bGainLin = std::pow(10.0f, std::clamp(d.assignedUnmask24Db[b24], -6.0f, 3.0f) / 20.0f);
                        sumBandPow24[static_cast<size_t>(b24)] += static_cast<double>(powTrack * t.bands24[static_cast<size_t>(b24)] * bGainLin * bGainLin);
                    }
                }

                // 4a. Correct L/R stereo power asymmetry by trimming heavy-side non-hero tracks
                const float totLRPow = sumPowL + sumPowR;
                if (totLRPow > 1e-6f)
                {
                    const float lrSkew = (sumPowR - sumPowL) / totLRPow;
                    if (std::abs(lrSkew) > 0.12f)
                    {
                        const float heavySign = (lrSkew > 0.0f) ? 1.0f : -1.0f;
                        const float skewTrimDb = std::clamp((std::abs(lrSkew) - 0.12f) * 1.8f, 0.0f, 0.85f);
                        for (auto& d : directives)
                        {
                            if (d.assignedPan * heavySign > 0.18f && d.assignedPriority >= 2 && d.assignedGainDb > -5.5f)
                                d.assignedGainDb = std::clamp(d.assignedGainDb - skewTrimDb, -16.5f, 12.0f);
                        }
                    }
                }

                // 4b. Low-End Kick vs Sub/Bass Balance Trim
                if (masterSettings.lowEndLockEnabled && kickSubPow > 1e-6f && bassSubPow > 1e-6f)
                {
                    const float ratioDb = 10.0f * std::log10(bassSubPow / kickSubPow);
                    if (ratioDb > 2.2f)
                    {
                        const float subTrim = std::clamp((ratioDb - 1.8f) * 0.38f, 0.15f, 1.2f);
                        for (size_t di = 0; di < directives.size(); ++di)
                        {
                            const auto role = songTracks[dirToSongIdx[di]].role;
                            if (isBassFamilyRole(role))
                                directives[di].assignedGainDb = std::clamp(directives[di].assignedGainDb - subTrim, -10.5f, 10.5f);
                        }
                    }
                }

                // 4c. Summed Master Bus Ceiling Trim for Hot / High-Track-Count Mixes
                const float avgMasterPow = 0.5f * totLRPow;
                const float simMasterDb = (avgMasterPow > 1e-9f) ? (10.0f * std::log10(avgMasterPow)) : -60.0f;
                const float headroomCeilDb = masterSettings.mixHeadroomEnabled ? -5.5f : -2.5f;
                if (simActiveCount >= 8 && simMasterDb > headroomCeilDb)
                {
                    const float trimDb = std::clamp((simMasterDb - headroomCeilDb) * 0.45f, 0.15f, 2.0f);
                    for (auto& d : directives)
                    {
                        const float priScale = (d.assignedPriority == 1) ? 0.65f : 1.0f;
                        d.assignedGainDb = std::clamp(d.assignedGainDb - trimDb * priScale, -10.5f, 10.5f);
                    }
                }

                // 4c-2. v52.0 4-Stem-Group Macro Balancing (Drums / Bass / Synths / Vocals)
                if (simPass < 2)
                {
                    if (stemPow[3] > 1e-6f && stemPow[2] > 1e-6f)
                    {
                        const float voxVsSynthDb = 10.0f * std::log10(stemPow[3] / stemPow[2]);
                        if (voxVsSynthDb < -2.5f)
                        {
                            for (size_t di = 0; di < directives.size(); ++di)
                            {
                                const auto sg = getRoleProfile(songTracks[dirToSongIdx[di]].role).stemGroup;
                                if (sg == StemGroup::Vocals)
                                    directives[di].assignedGainDb = std::clamp(directives[di].assignedGainDb + 0.45f, -16.5f, 12.0f);
                                else if ((sg == StemGroup::Synths || sg == StemGroup::FX)
                                         && directives[di].assignedPriority >= 2
                                         && directives[di].assignedGainDb > -5.5f)
                                    directives[di].assignedGainDb = std::clamp(directives[di].assignedGainDb - 0.35f, -16.5f, 12.0f);
                            }
                        }
                    }
                    if (stemPow[0] > 1e-6f && stemPow[2] > 1e-6f)
                    {
                        const float synthVsDrumDb = 10.0f * std::log10(stemPow[2] / stemPow[0]);
                        if (synthVsDrumDb > 3.5f)
                        {
                            for (size_t di = 0; di < directives.size(); ++di)
                            {
                                const auto sg = getRoleProfile(songTracks[dirToSongIdx[di]].role).stemGroup;
                                if ((sg == StemGroup::Synths || sg == StemGroup::FX)
                                    && directives[di].assignedPriority >= 2
                                    && directives[di].assignedGainDb > -5.5f)
                                    directives[di].assignedGainDb = std::clamp(directives[di].assignedGainDb - 0.40f, -16.5f, 12.0f);
                            }
                        }
                    }
                    if (masterSettings.hasRefStemBalance)
                    {
                        const double pInstr = std::max(1.0e-6, static_cast<double>(stemPow[0] + stemPow[1] + stemPow[2] + stemPow[4]));
                        if (stemPow[3] > 1e-6f)
                        {
                            const float curVoxDb = static_cast<float>(10.0 * std::log10(static_cast<double>(stemPow[3]) / pInstr));
                            const float voxNudge = std::clamp((masterSettings.refVocalVsInstrDb - curVoxDb) * 0.30f, -0.8f, 0.8f);
                            for (size_t di = 0; di < directives.size(); ++di)
                                if (getRoleProfile(songTracks[dirToSongIdx[di]].role).stemGroup == StemGroup::Vocals)
                                    directives[di].assignedGainDb = std::clamp(directives[di].assignedGainDb + voxNudge, -16.5f, 14.0f);
                        }
                        if (stemPow[0] > 1e-6f && stemPow[1] > 1e-6f)
                        {
                            const float curBassDb = 10.0f * std::log10(stemPow[1] / stemPow[0]);
                            const float bassNudge = std::clamp((masterSettings.refBassVsDrumsDb - curBassDb) * 0.25f, -0.6f, 0.6f);
                            for (size_t di = 0; di < directives.size(); ++di)
                                if (getRoleProfile(songTracks[dirToSongIdx[di]].role).stemGroup == StemGroup::Bass)
                                    directives[di].assignedGainDb = std::clamp(directives[di].assignedGainDb + bassNudge, -16.5f, 14.0f);
                        }
                    }
                }

                // 4c-3. v55.0 Closed-Loop Vocal / Hero 1.5-4 kHz Presence Guard
                if (simPass < 2)
                {
                    double heroPresPow = 0.0, backPresPow = 0.0;
                    for (size_t di = 0; di < directives.size(); ++di)
                    {
                        const auto& t = songTracks[dirToSongIdx[di]];
                        const auto& d = directives[di];
                        if (!t.isActive || t.rmsDb <= -52.0f)
                            continue;
                        const float gainLin = std::pow(10.0f, std::clamp(d.assignedGainDb, -12.0f, 12.0f) / 20.0f);
                        const float powTrack = t.rmsLinear * t.rmsLinear * gainLin * gainLin * avgCoOccPerDir[di];
                        const float presFrac = t.bands24[18] + t.bands24[19] + t.bands24[20];
                        if (isLeadFocusRole(t.role) || t.userPriority == 1)
                            heroPresPow += static_cast<double>(powTrack * presFrac);
                        else if (!isDrumAnchorRole(t.role) && !isBassFamilyRole(t.role))
                            backPresPow += static_cast<double>(powTrack * presFrac);
                    }
                    if (heroPresPow > 1e-7 && backPresPow > heroPresPow * 1.35)
                    {
                        for (size_t di = 0; di < directives.size(); ++di)
                        {
                            const auto& t = songTracks[dirToSongIdx[di]];
                            auto& d = directives[di];
                            if (!t.isActive || isLeadFocusRole(t.role) || isDrumAnchorRole(t.role) || isBassFamilyRole(t.role) || t.userPriority == 1)
                                continue;
                            for (int b24 = 18; b24 <= 20; ++b24)
                                d.assignedUnmask24Db[b24] = std::clamp(d.assignedUnmask24Db[b24] - 0.55f, -5.5f, 1.8f);
                        }
                    }
                }

                // 4c-4. v56.0 Closed-Loop Mono-Compatibility Sum Audit (200 Hz - 2 kHz phase cancellation guard)
                if (simPass < 2)
                {
                    double stereoMidPow = 0.0, monoMidPow = 0.0;
                    for (size_t di = 0; di < directives.size(); ++di)
                    {
                        const auto& t = songTracks[dirToSongIdx[di]];
                        const auto& d = directives[di];
                        if (!t.isActive || t.rmsDb <= -52.0f)
                            continue;
                        const float gainLin = std::pow(10.0f, std::clamp(d.assignedGainDb, -12.0f, 12.0f) / 20.0f);
                        const float powTrack = t.rmsLinear * t.rmsLinear * gainLin * gainLin * avgCoOccPerDir[di];
                        float midFrac = 0.0f;
                        for (int b = 9; b <= 19; ++b) midFrac += t.bands24[static_cast<size_t>(b)];
                        const float pMid = powTrack * std::max(0.01f, midFrac);
                        const float wScale = std::clamp(d.widthAmount * 0.015f, 0.25f, 1.5f);
                        const float effCorr = std::clamp(t.band3Corr[1] / std::max(0.6f, wScale), -0.95f, 1.0f);
                        stereoMidPow += static_cast<double>(pMid);
                        monoMidPow   += static_cast<double>(pMid * 0.5f * (1.0f + effCorr));
                    }
                    if (stereoMidPow > 1e-6 && (monoMidPow / stereoMidPow) < 0.56)
                    {
                        for (size_t di = 0; di < directives.size(); ++di)
                        {
                            const auto& t = songTracks[dirToSongIdx[di]];
                            auto& d = directives[di];
                            if (t.isActive && t.band3Corr[1] < 0.35f && d.assignedPriority >= 2)
                                d.widthAmount = std::max(25.0f, d.widthAmount * 0.85f);
                        }
                    }
                }

                // 4d. v51.0 Proactive 24-Band Reference / Genre Spectral Projection across Mix Contributors
                if (use24Proj && simPass < 2)
                {
                    double totB24Pow = 0.0;
                    for (double vp : sumBandPow24)
                        totB24Pow += vp;
                    if (totB24Pow > 1e-9)
                    {
                        for (int b24 = 2; b24 < kNumBands24 - 1; ++b24) // Skip subsonic <25Hz & ultrasonic >16kHz
                        {
                            const float actualFrac = static_cast<float>(sumBandPow24[static_cast<size_t>(b24)] / totB24Pow);
                            const float wantFrac = target24[static_cast<size_t>(b24)];
                            if (wantFrac <= 1e-4f || actualFrac <= 1e-5f)
                                continue;
                            const float diff = wantFrac - actualFrac;
                            if (std::abs(diff) < 0.010f)
                                continue;

                            const float stepDb = std::clamp(diff * 12.0f * projStrength, -0.55f, 0.35f);
                            for (size_t di = 0; di < directives.size(); ++di)
                            {
                                const auto& t = songTracks[dirToSongIdx[di]];
                                auto& d = directives[di];
                                if (!t.isActive || t.rmsDb <= -52.0f)
                                    continue;
                                if (stepDb < 0.0f && (isDrumAnchorRole(t.role) || t.userPriority == 1))
                                    continue; // Never carve hero/anchor tracks purely for broadband contour
                                if (t.bands24[static_cast<size_t>(b24)] < 0.04f)
                                    continue;
                                const float wContrib = std::clamp(t.bands24[static_cast<size_t>(b24)] / std::max(0.04f, actualFrac), 0.25f, 1.0f);
                                const float nextU = d.assignedUnmask24Db[b24] + stepDb * wContrib;
                                d.assignedUnmask24Db[b24] = std::clamp(nextU, -5.5f, 1.8f);
                            }
                        }
                    }
                }
            }
        }

        // 4e. Joint Constrained Coordinate-Descent Refinement (L/R balance + mid-band pan separation)
        if (directives.size() >= 3)
        {
            std::vector<float> baseGain(directives.size(), 0.0f);
            std::vector<float> basePan(directives.size(), 0.0f);
            for (size_t di = 0; di < directives.size(); ++di)
            {
                baseGain[di] = directives[di].assignedGainDb;
                basePan[di] = directives[di].assignedPan;
            }

            constexpr int kCoordIters = 6;
            for (int iter = 0; iter < kCoordIters; ++iter)
            {
                float sumL = 0.0f, sumR = 0.0f;
                float sumHiL = 0.0f, sumHiR = 0.0f;
                float sumMidL = 0.0f, sumMidR = 0.0f;
                for (size_t di = 0; di < directives.size(); ++di)
                {
                    const auto& t = songTracks[dirToSongIdx[di]];
                    if (!t.isActive || t.rmsDb <= -52.0f)
                        continue;
                    const float gLin = std::pow(10.0f, std::clamp(directives[di].assignedGainDb, -12.0f, 12.0f) / 20.0f);
                    const float p = t.rmsLinear * t.rmsLinear * gLin * gLin * avgCoOccPerDir[di];
                    const float ang = (std::clamp(directives[di].assignedPan, -1.0f, 1.0f) + 1.0f) * 0.5f * 1.5707963f;
                    const float pL = p * std::cos(ang) * std::cos(ang);
                    const float pR = p * std::sin(ang) * std::sin(ang);
                    const float hiF = t.bandEnergies[5] + t.bandEnergies[6] + t.bandEnergies[7];
                    const float midF = t.bandEnergies[2] + t.bandEnergies[3] + t.bandEnergies[4];
                    sumL += pL;     sumR += pR;
                    sumHiL += pL * hiF;   sumHiR += pR * hiF;
                    sumMidL += pL * midF; sumMidR += pR * midF;
                }
                const float totLR = sumL + sumR;
                const float lrSkew = (totLR > 1e-6f) ? ((sumR - sumL) / totLR) : 0.0f;
                const float totHi = sumHiL + sumHiR;
                const float hiSkew = (totHi > 1e-6f) ? ((sumHiR - sumHiL) / totHi) : 0.0f;
                const float totMid = sumMidL + sumMidR;
                const float midSkew = (totMid > 1e-6f) ? ((sumMidR - sumMidL) / totMid) : 0.0f;

                for (size_t di = 0; di < directives.size(); ++di)
                {
                    const auto& t = songTracks[dirToSongIdx[di]];
                    auto& d = directives[di];
                    if (!t.isActive || isDrumAnchorRole(t.role) || isBassFamilyRole(t.role)
                        || isLeadFocusRole(t.role) || isGroupBusRole(t.role))
                        continue;

                    const float maxPan = effectiveMaxPanForTrack(t, masterSettings.spread);
                    float panGrad = 0.0f;
                    for (size_t dj = 0; dj < directives.size(); ++dj)
                    {
                        if (di == dj) continue;
                        const auto& tj = songTracks[dirToSongIdx[dj]];
                        if (!tj.isActive || isDrumAnchorRole(tj.role) || isBassFamilyRole(tj.role))
                            continue;
                        const float diff = d.assignedPan - directives[dj].assignedPan;
                        if (std::abs(diff) < 0.28f)
                        {
                            const float sign = (diff >= 0.0f) ? 1.0f : -1.0f;
                            panGrad += sign * (0.28f - std::abs(diff)) * 0.22f;
                        }
                    }
                    const float selfHiF = t.bandEnergies[5] + t.bandEnergies[6] + t.bandEnergies[7];
                    const float selfMidF = t.bandEnergies[2] + t.bandEnergies[3] + t.bandEnergies[4];
                    const float specSkewWeight = (t.stereoCorrelation > 0.15f) ? 1.0f : 0.0f;
                    panGrad -= 0.35f * (d.assignedPan - basePan[di]);
                    panGrad -= 0.12f * lrSkew
                             + specSkewWeight * (0.06f * hiSkew * selfHiF + 0.04f * midSkew * selfMidF);
                    d.assignedPan = std::clamp(d.assignedPan + 0.35f * panGrad, -maxPan, maxPan);

                    const float gainPull = -0.35f * (d.assignedGainDb - baseGain[di])
                                         - 0.25f * lrSkew * d.assignedPan;
                    d.assignedGainDb = std::clamp(d.assignedGainDb + 0.35f * gainPull, -16.5f, 12.0f);
                }
            }
        }

        // 4f. Per-role personal mix taste nudges & section-aware Breakdown reference EQ trims
        for (size_t di = 0; di < directives.size(); ++di)
        {
            auto& d = directives[di];
            const auto& t = songTracks[dirToSongIdx[di]];
            const size_t rIdx = static_cast<size_t>(std::clamp(static_cast<int>(t.role), 0, static_cast<int>(InstrumentRole::Count) - 1));
            const auto& rn = masterSettings.tasteRoleNudges[rIdx];
            if (rn.observationCount >= 2)
            {
                d.assignedGainDb = std::clamp(d.assignedGainDb + rn.gainDb, -10.5f, 10.5f);
                d.widthAmount = std::clamp(d.widthAmount * rn.widthScale, 0.0f, 100.0f);
                d.assignedEq6Db[5] = std::clamp(d.assignedEq6Db[5] + rn.brightnessDb, -6.0f, 6.0f);
            }

            if (masterSettings.hasReferenceTarget && masterSettings.hasBreakdownReference)
            {
                static constexpr std::array<int, 6> kBand24Idx = { 4, 10, 14, 17, 20, 22 };
                for (size_t eqi = 0; eqi < 6; ++eqi)
                {
                    const size_t b24 = static_cast<size_t>(kBand24Idx[eqi]);
                    const float dropE = std::max(1e-5f, masterSettings.refBands24[b24]);
                    const float brkE = std::max(1e-5f, masterSettings.refBreakdownBands24[b24]);
                    const float deltaDb = 10.0f * std::log10(brkE / dropE);
                    const float secTrim = std::clamp(0.30f * masterSettings.refMatchAmount * deltaDb, -1.5f, 1.5f);
                    d.sectionEq6TrimDb[1][eqi] = std::clamp(d.sectionEq6TrimDb[1][eqi] + secTrim, -4.0f, 4.0f);
                }
            }
        }

        // 4g. Optional ONNX Multi-Track Mix Regressor refinement
        if (masterSettings.mixRegressor != nullptr && masterSettings.mixRegressor->isModelLoaded() && !directives.empty())
        {
            const auto mixCtx = buildMixContextFeatures(songTracks);
            for (size_t di = 0; di < directives.size(); ++di)
            {
                auto& d = directives[di];
                const auto& t = songTracks[dirToSongIdx[di]];
                if (!t.isActive || isDrumAnchorRole(t.role) || isBassFamilyRole(t.role) || isGroupBusRole(t.role))
                    continue;
                const auto tf = snapshotToAudioFeatures(t);
                const auto pred = masterSettings.mixRegressor->predict(tf, mixCtx);
                if (pred.valid)
                {
                    d.assignedGainDb = std::clamp(d.assignedGainDb + 0.45f * pred.gainDeltaDb, -10.5f, 10.5f);
                    const float maxPan = effectiveMaxPanForTrack(t, masterSettings.spread);
                    d.assignedPan = std::clamp(d.assignedPan + 0.45f * pred.panDelta, -maxPan, maxPan);
                    for (size_t eqi = 0; eqi < 6; ++eqi)
                        d.assignedEq6Db[eqi] = std::clamp(d.assignedEq6Db[eqi] + 0.45f * pred.eq6DeltaDb[eqi], -6.0f, 6.0f);
                }
            }
        }

        for (size_t di = 0; di < directives.size(); ++di)
        {
            auto& directive = directives[di];
            const size_t idx = dirToSongIdx[di];
            const auto& track = songTracks[idx];
            if (idx < masterSettings.sectionStats.size() && masterSettings.sectionStats[idx].activeFrames > 0)
            {
                const float durationScale = std::clamp(
                    masterSettings.sectionStats[idx].activeFrames / 75.0f, 0.25f, 1.0f);
                const float roleScale = std::clamp((track.roleConfidence - 0.25f) / 0.55f, 0.25f, 1.0f);
                const float strength = std::min(durationScale, roleScale);
                directive.assignedGainDb *= strength;
                directive.assignedPan = track.currentPan + strength * (directive.assignedPan - track.currentPan);
                for (float& db : directive.assignedEq6Db)
                    db *= strength;
                for (float& db : directive.assignedUnmask24Db)
                    db *= strength;
                for (float& db : directive.assignedMasking24Db)
                    db *= strength;
                for (float& db : directive.sectionGainTrimDb)
                    db *= strength;
                directive.assignedCompMix *= strength;
                directive.assignedCompMakeupDb *= strength;
                directive.aiCompAmount *= strength;
                directive.saturationAmount *= strength;
                directive.airLift *= strength;
                if (directive.assignedHpfHz > 24.0f)
                    directive.assignedHpfHz = 24.0f + strength * (directive.assignedHpfHz - 24.0f);
            }
            if (masterSettings.allowFloatStemHeadroom
                && std::isfinite(track.rmsDb) && track.rmsDb < -18.0f && track.dynamicRangePlr > 10.0f
                && track.stereoCorrelation > 0.25f
                && std::isfinite(track.maxTruePeakDbTp) && track.maxTruePeakDbTp > -70.0f)
            {
                directive.assignedGainDb = std::min(directive.assignedGainDb, 6.0f - track.maxTruePeakDbTp);
            }
            else
            {
                limitAutoMixGainForPeak(directive, track);
            }
        }
        return directives;
    }

    // v25.2: 1-Click Intelligent Auto-EQ for Mix Placement across every linked track (preserves existing pans/faders/comp)
    std::vector<SharedTrackDirective> computeAutoEqPlacementDirectives(std::vector<MixTrackSnapshot> tracks,
                                                                       const SolverSettings& baseSettings)
    {
        std::vector<SharedTrackDirective> directives;
        if (tracks.empty())
            return directives;

        SolverSettings eqCfg = baseSettings;
        eqCfg.autoEqPlacementEnabled = true;
        eqCfg.aiEqAmount = std::max(eqCfg.aiEqAmount, 0.75f);
        eqCfg.unmaskAmount = std::max(eqCfg.unmaskAmount, 0.65f);
        eqCfg.autoHpfEnabled = true;

        for (const auto& t : tracks)
        {
            if (t.role == InstrumentRole::MasterBus || t.instanceId == 0 || !t.isActive || t.rmsDb <= -52.0f)
                continue;
            const auto sol = solve(tracks, t.instanceId, eqCfg);
            SharedTrackDirective d;
            d.valid = 1;
            d.eqOnly = 1;
            d.targetInstanceId = t.instanceId;
            d.assignedRole = static_cast<int32_t>(t.role);
            d.aiEqAmount = eqCfg.aiEqAmount * 100.0f;
            d.unmaskAmount = eqCfg.unmaskAmount * 100.0f;
            const bool isAnchor = (t.role == InstrumentRole::Kick || t.role == InstrumentRole::Sub808 || t.role == InstrumentRole::DrumLoop);
            d.deHarshAmount = (t.resonanceSeverity > 0.35f) ? 78.0f : (isAnchor ? 15.0f : 45.0f);
            d.autoHpf = 1;
            for (size_t k = 0; k < 6; ++k)
                d.assignedEq6Db[k] = sol.aiEq6Db[k];
            directives.push_back(d);
        }
        return directives;
    }

    // v25.3: 1-Click Automatic Anti-Overlap Gain Leveling across all linked tracks (preserves pans/EQ/comp)
    std::vector<SharedTrackDirective> computeAutoGainLevelDirectives(std::vector<MixTrackSnapshot> tracks,
                                                                     const SolverSettings& baseSettings)
    {
        std::vector<SharedTrackDirective> directives;
        if (tracks.empty())
            return directives;

        SolverSettings gCfg = baseSettings;
        gCfg.autoGainAmount = std::max(gCfg.autoGainAmount, 0.85f);
        gCfg.antiOverlapGainEnabled = true;
        gCfg.mixHeadroomEnabled = true;

        for (const auto& t : tracks)
        {
            if (t.role == InstrumentRole::MasterBus || t.instanceId == 0 || !t.isActive || t.rmsDb <= -52.0f)
                continue;
            const auto sol = solve(tracks, t.instanceId, gCfg);
            SharedTrackDirective d;
            d.valid = 1;
            d.gainOnly = 1;
            d.targetInstanceId = t.instanceId;
            d.assignedRole = static_cast<int32_t>(t.role);
            d.assignedGainDb = sol.recommendedGainDb;
            d.autoGain = 1;
            directives.push_back(d);
        }
        return directives;
    }

    // v30.0: 1-Click Pro Clean Reset across all linked tracks (preserves Role, Priority & Pan)
    static std::vector<SharedTrackDirective> computeProCleanResetDirectives(const std::vector<MixTrackSnapshot>& tracks)
    {
        std::vector<SharedTrackDirective> directives;
        for (const auto& t : tracks)
        {
            if (t.instanceId == 0)
                continue;
            SharedTrackDirective d;
            d.valid = 1;
            d.eqOnly = 2; // 2 = Pro Clean Defaults Reset
            d.targetInstanceId = t.instanceId;
            d.assignedRole = static_cast<int32_t>(t.role);
            directives.push_back(d);
        }
        return directives;
    }

    // v26.2: Plain-English AutoMix Action Report summarizing every change made across all tracks
    static std::string buildAutoMixReport(const std::vector<MixTrackSnapshot>& tracks,
                                          const std::vector<SharedTrackDirective>& directives,
                                          const std::string& actionTitle,
                                          bool liveInstanceReport = true)
    {
        if (directives.empty())
            return "No tracks were linked when " + actionTitle + " ran.";

        auto findName = [&](uint64_t id) -> std::string {
            for (const auto& t : tracks)
                if (t.instanceId == id && !t.trackName.empty())
                    return t.trackName;
            return "Track #" + std::to_string(id);
        };
        auto fmt1 = [](float v) -> std::string {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.1f", v);
            return std::string(buf);
        };
        auto fmtSigned = [](float v) -> std::string {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%+.1f", v);
            return std::string(buf);
        };
        auto fmtPan = [](float p) -> std::string {
            const int pct = static_cast<int>(std::round(std::abs(p) * 100.0f));
            if (pct < 4) return "Center";
            return std::to_string(pct) + (p < 0.0f ? "% L" : "% R");
        };

        std::string r = actionTitle + " (" + std::to_string(directives.size()) + " tracks updated)\n";
        r += "------------------------------------------------------------\n";
        for (const auto& d : directives)
        {
            const auto role = static_cast<InstrumentRole>(d.assignedRole);
            const auto& rp = getRoleProfile(role);
            r += "* " + findName(d.targetInstanceId) + " [" + rp.name + "]";
            if (d.eqOnly != 0)
            {
                r += "\n   Placement EQ (65/160/400/1.2k/3.5k/9.5k Hz): ";
                for (int k = 0; k < 6; ++k)
                    r += (k > 0 ? ", " : "") + fmtSigned(d.assignedEq6Db[k]) + "dB";
                r += "\n   Auto-HPF: ON (pans, gains & compressors untouched)\n";
            }
            else if (d.gainOnly != 0)
            {
                r += "\n   Anti-Overlap Gain Trim: " + fmtSigned(d.assignedGainDb) + " dB (pans, EQ & comp untouched)\n";
            }
            else
            {
                const char* priName = (d.assignedPriority == 1) ? "Hero (Foreground)"
                                    : (d.assignedPriority == 3 ? "Support (Background)" : "Normal (Midground)");
                r += "  |  " + std::string(priName) + "\n";
                r += "   Pan: " + fmtPan(d.assignedPan)
                  +  "  |  Gain: " + fmtSigned(d.assignedGainDb) + " dB"
                  +  "  |  Width: " + std::to_string(static_cast<int>(std::round(d.widthAmount))) + "%"
                  +  "  |  Depth: " + std::to_string(static_cast<int>(std::round(d.depthAmount))) + "%\n";
                r += "   6-Band EQ: "
                  +  fmtSigned(d.assignedEq6Db[0]) + " / " + fmtSigned(d.assignedEq6Db[1]) + " / "
                  +  fmtSigned(d.assignedEq6Db[2]) + " / " + fmtSigned(d.assignedEq6Db[3]) + " / "
                  +  fmtSigned(d.assignedEq6Db[4]) + " / " + fmtSigned(d.assignedEq6Db[5]) + " dB\n";
                r += "   Comp: " + fmt1(d.assignedCompRatio) + ":1 @ " + fmt1(d.assignedCompThreshDb)
                  +  " dB (Atk " + fmt1(d.assignedCompAttackMs) + "ms, Rel " + fmt1(d.assignedCompReleaseMs) + "ms)\n";
            }
        }
        if (directives.front().staticMixLock != 0)
        {
            // Offline renders neither save to Documents nor enable the live room model.
            if (liveInstanceReport)
                r += "\nPsychoacoustic 3D Space (ITD + Head-Shadow + Early Reflections): Active\n"
                     "Live AutoMix disabled -> Static Mix locked & auto-saved to Documents\\SmartassVST.";
            else
                r += "\nStatic mix: live AutoMix is not used in offline renders.";
        }
        return r;
    }

private:
    static float perceptualLevelDb(const MixTrackSnapshot& t) noexcept
    {
        if (t.shortTermLufs > -55.0f && t.shortTermLufs < -0.5f)
            return 0.60f * t.shortTermLufs + 0.40f * t.rmsDb;
        return t.rmsDb;
    }

    static void buildMixDoctorAlerts(const std::vector<MixTrackSnapshot>& tracks,
                                     const SolverSettings& settings,
                                     SolverOutput& out)
    {
        out.mixDoctorAlerts.clear();
        out.mixDoctorFixes.clear();
        out.pairwiseClashes.clear();
        out.duplicateStems.clear();
        out.lowConfidenceRoles.clear();
        int health = 100;

        // 0-role. v81.0 Low-Confidence Role Guard & 1-Click Candidate Switcher
        for (const auto& t : tracks)
        {
            if (t.isActive && t.role != InstrumentRole::MasterBus && t.roleConfidence > 0.0f && t.roleConfidence < 0.55f)
            {
                const InstrumentRole alt = (t.role == InstrumentRole::DrumLoop) ? InstrumentRole::Percussion
                                         : (isBassFamilyRole(t.role) ? InstrumentRole::LeadSynth : InstrumentRole::PluckArp);
                out.lowConfidenceRoles.push_back({ t.trackName, t.instanceId, t.role, alt, t.roleConfidence });
                out.mixDoctorAlerts.push_back("Low role confidence (" + std::to_string(static_cast<int>(t.roleConfidence * 100.0f))
                                              + "%) on " + t.trackName + " — verify role");
            }
        }

        // 0a. v75.0 Duplicate-Stem & Unintended Double-Trigger Detector
        for (size_t i = 0; i < tracks.size(); ++i)
        {
            const auto& a = tracks[i];
            if (!a.isActive || a.role == InstrumentRole::MasterBus || a.rmsDb < -50.0f)
                continue;
            for (size_t j = i + 1; j < tracks.size(); ++j)
            {
                const auto& b = tracks[j];
                if (!b.isActive || b.role != a.role || b.rmsDb < -50.0f)
                    continue;
                if (std::abs(a.rmsDb - b.rmsDb) > 1.5f)
                    continue;
                double dot = 0.0, normA = 0.0, normB = 0.0;
                for (int band = 0; band < kNumBands24; ++band)
                {
                    const double va = a.bands24[static_cast<size_t>(band)];
                    const double vb = b.bands24[static_cast<size_t>(band)];
                    dot += va * vb;
                    normA += va * va;
                    normB += vb * vb;
                }
                const double denom = std::sqrt(normA * normB);
                if (denom > 1.0e-8)
                {
                    const float cosSim = static_cast<float>(dot / denom);
                    if (cosSim > 0.985f)
                    {
                        out.duplicateStems.push_back({ a.trackName, b.trackName, a.instanceId, b.instanceId, cosSim });
                        out.mixDoctorAlerts.push_back("Possible duplicate stem: " + a.trackName + " & " + b.trackName);
                    }
                }
            }
        }

        // 0. v72.0 Pairwise 24-Band Masking Matrix (top clashing track pairs for Heatmap & Solo Clash)
        for (size_t i = 0; i < tracks.size(); ++i)
        {
            const auto& a = tracks[i];
            if (!a.isActive || a.role == InstrumentRole::MasterBus || a.rmsDb < -55.0f)
                continue;
            for (size_t j = i + 1; j < tracks.size(); ++j)
            {
                const auto& b = tracks[j];
                if (!b.isActive || b.role == InstrumentRole::MasterBus || b.rmsDb < -55.0f)
                    continue;

                float peakOverlap = 0.0f;
                int peakBand = 12;
                float totalOverlap = 0.0f;
                for (int band = 4; band <= 22; ++band)
                {
                    const float eA = a.bands24[static_cast<size_t>(band)];
                    const float eB = b.bands24[static_cast<size_t>(band)];
                    const float ov = std::min(eA, eB);
                    totalOverlap += ov;
                    if (ov > peakOverlap)
                    {
                        peakOverlap = ov;
                        peakBand = band;
                    }
                }
                const float sev = std::clamp(totalOverlap * 1.45f + peakOverlap * 2.2f, 0.0f, 1.0f);
                if (sev > 0.24f)
                {
                    out.pairwiseClashes.push_back({
                        a.trackName, b.trackName, a.instanceId, b.instanceId,
                        kBand24CenterHz[static_cast<size_t>(peakBand)], sev
                    });
                }
            }
        }
        std::sort(out.pairwiseClashes.begin(), out.pairwiseClashes.end(),
                  [](const PairwiseClash& x, const PairwiseClash& y) { return x.severity > y.severity; });
        if (out.pairwiseClashes.size() > 6)
            out.pairwiseClashes.resize(6);

        // 1. Check out-of-phase tracks (broadband + 3-band low/mid <2kHz correlation!)
        for (const auto& t : tracks)
        {
            if (t.isActive && (t.stereoCorrelation < 0.05f || std::min(t.band3Corr[0], t.band3Corr[1]) < 0.05f))
            {
                if (!settings.phaseGuardEnabled)
                {
                    out.mixDoctorAlerts.push_back("Stereo clash on " + t.trackName + " — click Fix My Mix");
                    out.mixDoctorFixes.push_back({ "Stereo clash", t.trackName, t.instanceId, 1, 1.0f });
                    health -= 22;
                }
                else
                {
                    out.mixDoctorAlerts.push_back("OK: Phase guarded on " + t.trackName);
                    health -= 4;
                }
                break;
            }
        }

        // 2. Check harsh narrow resonances (plain-English beginner Mix Coach!)
        for (const auto& t : tracks)
        {
            if (t.isActive && t.resonanceSeverity > 0.45f)
            {
                const int hz = static_cast<int>(std::round(t.resonanceFreqHz));
                if (settings.deHarshAmount < 0.55f)
                {
                    out.mixDoctorAlerts.push_back("Harsh tone (" + std::to_string(hz) + " Hz) on " + t.trackName + " — click Fix My Mix");
                    out.mixDoctorFixes.push_back({ "Harsh resonance", t.trackName, t.instanceId, 2, static_cast<float>(hz) });
                    health -= 16;
                }
                else
                {
                    out.mixDoctorAlerts.push_back("OK: Taming " + std::to_string(hz) + " Hz on " + t.trackName);
                    health -= 3;
                }
                break;
            }
        }

        // 3. Check L/R energy skew
        if (std::abs(out.mixLRBalance) > 0.28f)
        {
            const int pct = static_cast<int>(std::round(std::abs(out.mixLRBalance) * 100.0f));
            out.mixDoctorAlerts.push_back(std::string("Mix leans ") + (out.mixLRBalance < 0.0f ? "Left (" : "Right (") + std::to_string(pct) + "%) — click Fix My Mix");
            out.mixDoctorFixes.push_back({ "L/R imbalance", "Mix Stage", 0ULL, 3, -out.mixLRBalance });
            health -= 18;
        }

        // 4. Check harmonic semitone clash between Bass/Sub and Lead
        for (size_t i = 0; i < tracks.size() && out.mixDoctorAlerts.size() < 3; ++i)
        {
            if (!tracks[i].isActive || tracks[i].midiNote < 0)
                continue;
            if (tracks[i].role != InstrumentRole::Sub808 && tracks[i].role != InstrumentRole::BassReese)
                continue;
            for (size_t j = 0; j < tracks.size(); ++j)
            {
                if (i == j || !tracks[j].isActive || tracks[j].midiNote < 0)
                    continue;
                if (tracks[j].role != InstrumentRole::VocalLead && tracks[j].role != InstrumentRole::SupersawChords)
                    continue;
                const int diff = std::abs((tracks[i].midiNote % 12) - (tracks[j].midiNote % 12));
                const int semi = std::min(diff, 12 - diff);
                if (semi == 1)
                {
                    if (settings.noteClashFixEnabled)
                    {
                        out.mixDoctorAlerts.push_back("OK: Auto-fixing note clash (" + midiNoteToName(tracks[i].midiNote)
                                                      + " vs " + midiNoteToName(tracks[j].midiNote) + ")");
                        health -= 2;
                    }
                    else
                    {
                        out.mixDoctorAlerts.push_back("Notes clash: " + tracks[i].trackName + " (" + midiNoteToName(tracks[i].midiNote)
                                                      + ") vs " + tracks[j].trackName + " (" + midiNoteToName(tracks[j].midiNote) + ") — click Fix My Mix");
                        health -= 14;
                    }
                    break;
                }
            }
        }

        // 5. Check residual spectral masking (plain-English beginner Mix Coach!)
        for (size_t i = 0; i < tracks.size() && out.mixDoctorAlerts.size() < 3; ++i)
        {
            if (tracks[i].isActive && tracks[i].role != InstrumentRole::MasterBus &&
                (tracks[i].bandEnergies[0] + tracks[i].bandEnergies[1]) > 0.35f && tracks[i].stereoCorrelation < 0.35f)
            {
                out.mixDoctorAlerts.push_back("Sub mono-fold risk on " + tracks[i].trackName + " (<150 Hz centered)");
            }
        }
        for (size_t i = 0; i < tracks.size() && out.mixDoctorAlerts.size() < 3; ++i)
        {
            if (tracks[i].isActive && tracks[i].role == InstrumentRole::MasterBus && tracks[i].band3Corr[0] < 0.70f)
            {
                out.mixDoctorAlerts.push_back("Master sub-bass (<200 Hz) stereo spread — check Bass Mono");
                break;
            }
        }
        if (out.maskingScore > 0.45f && settings.unmaskAmount < 0.65f && out.mixDoctorAlerts.size() < 3)
        {
            out.mixDoctorAlerts.push_back("Tracks fighting for space — click Fix My Mix");
            health -= 15;
        }

        out.mixHealthScore = std::clamp(health, 15, 100);

        if (out.mixDoctorAlerts.empty())
            out.mixDoctorAlerts.push_back("Studio mix healthy — balanced & radio-ready");
    }

    // v73.0 One-Click MixDoctorFixAction -> SharedTrackDirective executor + Solo-Clash helper
public:
    static std::vector<SharedTrackDirective> buildDirectivesFromMixDoctorFixes(
        const std::vector<MixTrackSnapshot>& tracks,
        const std::vector<MixDoctorFixAction>& fixes)
    {
        std::vector<SharedTrackDirective> directives;
        for (const auto& fix : fixes)
        {
            if (fix.targetInstanceId == 0)
                continue;
            SharedTrackDirective d;
            d.valid = 1;
            d.targetInstanceId = fix.targetInstanceId;
            for (const auto& t : tracks)
            {
                if (t.instanceId == fix.targetInstanceId)
                {
                    d.assignedRole = static_cast<int32_t>(t.role);
                    d.assignedPan = t.currentPan;
                    d.widthAmount = std::clamp(t.currentWidth * 50.0f, 0.0f, 100.0f);
                    d.assignedGainDb = t.autoGainDb;
                    break;
                }
            }
            if (fix.fixKind == 1) // PhaseGuard / Stereo clash -> tighten width toward mono-safe
            {
                d.widthAmount = std::min(d.widthAmount, 35.0f);
                d.assignedPhaseInvert = 1;
            }
            else if (fix.fixKind == 2) // Harsh resonance -> trigger EQ-only surgical polish
            {
                d.eqOnly = 1;
            }
            else if (fix.fixKind == 5) // MonoBass
            {
                d.widthAmount = 0.0f;
            }
            directives.push_back(d);
        }
        return directives;
    }

    static std::array<uint64_t, 2> getSoloClashInstanceIds(const PairwiseClash& clash) noexcept
    {
        return { clash.idA, clash.idB };
    }

    struct MaskingOverlaySummary
    {
        std::string topMaskerName;
        float peakCarveHz = 1000.0f;
        float peakCarveDb = 0.0f;
        std::array<float, kNumBands24> bandCarves24 {};
    };

    // v74.0 Builds a UI-ready 24-band masking overlay summary from the solver's carve profile & pairwise clashes
    static MaskingOverlaySummary buildMaskingOverlaySummary(const std::vector<MixTrackSnapshot>& tracks,
                                                            const SolverOutput& sol)
    {
        MaskingOverlaySummary ov;
        ov.bandCarves24 = sol.unmask24Db;
        float worstDip = 0.0f;
        int worstBand = 12;
        for (int b = 0; b < kNumBands24; ++b)
        {
            if (sol.unmask24Db[static_cast<size_t>(b)] < worstDip)
            {
                worstDip = sol.unmask24Db[static_cast<size_t>(b)];
                worstBand = b;
            }
        }
        ov.peakCarveDb = worstDip;
        ov.peakCarveHz = kBand24CenterHz[static_cast<size_t>(worstBand)];
        if (!sol.pairwiseClashes.empty())
            ov.topMaskerName = sol.pairwiseClashes[0].trackA + " vs " + sol.pairwiseClashes[0].trackB;
        else
        {
            for (const auto& t : tracks)
            {
                if (t.isActive && t.userPriority == 1 && !t.trackName.empty())
                {
                    ov.topMaskerName = t.trackName;
                    break;
                }
            }
        }
        return ov;
    }

    struct GenreFitScore
    {
        int score0to100 = 100;
        std::vector<std::string> recommendations;
    };

    // v75.0 Reference-Free Genre Target Curve Scorer
    static GenreFitScore scoreMixAgainstGenre(const std::vector<MixTrackSnapshot>& tracks,
                                              GenreProfile genre)
    {
        GenreFitScore res;
        const auto ctx = buildMixContextFeatures(tracks);
        const float subShare = ctx.bandEnergies[0] + ctx.bandEnergies[1];
        const float midShare = ctx.bandEnergies[3] + ctx.bandEnergies[4];
        const float airShare = ctx.bandEnergies[6] + ctx.bandEnergies[7];

        float targetSub = 0.28f, targetMid = 0.30f, targetAir = 0.14f;
        if (genre == GenreProfile::TechnoHouse || genre == GenreProfile::HipHop808Drill)
        {
            targetSub = 0.34f; targetMid = 0.26f; targetAir = 0.14f;
        }
        else if (genre == GenreProfile::RockIndieLive || genre == GenreProfile::CinematicOrchestral)
        {
            targetSub = 0.18f; targetMid = 0.36f; targetAir = 0.12f;
        }

        int penalty = 0;
        if (subShare < targetSub - 0.08f)
        {
            penalty += 15;
            res.recommendations.push_back("Sub-bass weight is below genre target; boost 40-90 Hz anchor.");
        }
        else if (subShare > targetSub + 0.12f)
        {
            penalty += 15;
            res.recommendations.push_back("Sub-bass exceeds genre target; tighten <100 Hz.");
        }
        if (midShare > targetMid + 0.12f)
        {
            penalty += 12;
            res.recommendations.push_back("Midrange density is crowded; increase unmasking.");
        }
        if (airShare < targetAir - 0.06f)
        {
            penalty += 10;
            res.recommendations.push_back("High-frequency air is recessed; add gentle >10 kHz sheen.");
        }
        res.score0to100 = std::clamp(100 - penalty, 10, 100);
        if (res.recommendations.empty())
            res.recommendations.push_back("Spectral balance fits the selected genre target.");
        return res;
    }

    struct GenrePreviewDelta
    {
        GenreProfile targetGenre = GenreProfile::TechnoHouse;
        float subWeightDeltaDb = 0.0f;
        float vocalForwardDeltaDb = 0.0f;
        float sidechainDelta = 0.0f;
        std::string summary;
    };

    // v77.0 1-Click Genre-Switch Preview without mutating active session settings
    static GenrePreviewDelta previewGenreSwitch(const std::vector<MixTrackSnapshot>& tracks,
                                                  GenreProfile fromGenre,
                                                  GenreProfile toGenre)
    {
        GenrePreviewDelta delta;
        delta.targetGenre = toGenre;
        const auto& fromCfg = getGenreSettings(fromGenre);
        const auto& toCfg = getGenreSettings(toGenre);
        delta.sidechainDelta = toCfg.sidechainBias - fromCfg.sidechainBias;
        const bool isSubHeavyTo = (toGenre == GenreProfile::TechnoHouse || toGenre == GenreProfile::HipHop808Drill || toGenre == GenreProfile::DnBDubstepTrap);
        const bool isSubHeavyFrom = (fromGenre == GenreProfile::TechnoHouse || fromGenre == GenreProfile::HipHop808Drill || fromGenre == GenreProfile::DnBDubstepTrap);
        delta.subWeightDeltaDb = (isSubHeavyTo ? 1.5f : -1.0f) - (isSubHeavyFrom ? 1.5f : -1.0f);
        const bool isVocalTo = (toGenre == GenreProfile::PopRnBVocal);
        const bool isVocalFrom = (fromGenre == GenreProfile::PopRnBVocal);
        delta.vocalForwardDeltaDb = (isVocalTo ? 1.8f : 0.0f) - (isVocalFrom ? 1.8f : 0.0f);
        (void) tracks;
        delta.summary = std::string("Preview ") + toCfg.name + ": Sub " + (delta.subWeightDeltaDb >= 0.0f ? "+" : "")
                      + std::to_string(static_cast<int>(std::round(delta.subWeightDeltaDb * 10.0f)) / 10)
                      + " dB, Vocal " + (delta.vocalForwardDeltaDb >= 0.0f ? "+" : "")
                      + std::to_string(static_cast<int>(std::round(delta.vocalForwardDeltaDb * 10.0f)) / 10) + " dB";
        return delta;
    }

    struct StemGroupMuteMask
    {
        std::vector<uint64_t> soloInstanceIds;
        std::vector<uint64_t> muteInstanceIds;
    };

    // v79.0 1-Click Stem-Family Solo/Mute Group Controller
    static StemGroupMuteMask buildStemGroupSoloPlan(const std::vector<MixTrackSnapshot>& tracks,
                                                    StemGroup targetGroup)
    {
        StemGroupMuteMask mask;
        for (const auto& t : tracks)
        {
            if (!t.isActive || t.role == InstrumentRole::MasterBus || t.instanceId == 0)
                continue;
            if (getRoleProfile(t.role).stemGroup == targetGroup)
                mask.soloInstanceIds.push_back(t.instanceId);
            else
                mask.muteInstanceIds.push_back(t.instanceId);
        }
        return mask;
    }

    struct MixIntentMorphProfile
    {
        float punchDelta = 0.0f;
        float warmthDelta = 0.0f;
        float deHarshDelta = 0.0f;
        float widthDelta = 0.0f;
    };

    // v82.0 Continuous Mix-Intent Morphing (0=Off, 1=MoreEnergy, 2=Warmer, 3=Cleaner, 4=Wider, 5=RadioReady)
    static MixIntentMorphProfile interpolateMixIntents(int intentA, int intentB, float blend01) noexcept
    {
        auto forIntent = [](int id) noexcept -> MixIntentMorphProfile {
            switch (id)
            {
                case 1:  return { 0.25f, 0.0f,  0.0f,  0.05f }; // MoreEnergy
                case 2:  return { 0.0f,  0.25f, 0.10f, 0.0f  }; // Warmer
                case 3:  return { 0.0f,  0.0f,  0.25f, 0.0f  }; // Cleaner
                case 4:  return { 0.0f,  0.0f,  0.0f,  0.25f }; // Wider
                case 5:  return { 0.18f, 0.10f, 0.18f, 0.12f }; // RadioReady
                default: return {};
            }
        };
        const auto a = forIntent(intentA);
        const auto b = forIntent(intentB);
        const float t = std::clamp(blend01, 0.0f, 1.0f);
        return {
            a.punchDelta + t * (b.punchDelta - a.punchDelta),
            a.warmthDelta + t * (b.warmthDelta - a.warmthDelta),
            a.deHarshDelta + t * (b.deHarshDelta - a.deHarshDelta),
            a.widthDelta + t * (b.widthDelta - a.widthDelta)
        };
    }
};

} // namespace aiautopan
