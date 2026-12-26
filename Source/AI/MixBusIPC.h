#pragma once

#include "AudioFeatures.h"
#include "SectionTimeline.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#endif

namespace aiautopan
{

inline constexpr uint8_t kTrackBlocksMasterDirectives = 1u << 3;
inline constexpr uint8_t kTrackLimitsDirectiveTargets = 1u << 4;
inline constexpr uint8_t kTrackExcludesDirectiveTargets = 1u << 5;
inline constexpr uint8_t kTrackPinsLiveTargets = 1u << 6;
inline constexpr uint8_t kTrackManualRole = 1u << 7;

struct SharedTrackSlot
{
    uint64_t instanceId = 0;
    int64_t lastHeartbeatMs = 0;
    char trackName[32] = {};
    float bandEnergies[kNumFreqBands] = {};
    float bands24[kNumBands24] = {}; // v28.0: 1/3-octave deep spectral profile
    float rmsLinear = 0.0f;
    float rmsDb = -90.0f;
    float centroidNorm = 0.5f;
    float flatness = 0.2f;
    float transientRatio = 0.2f;
    float stereoCorrelation = 1.0f;
    float band3Corr[3] = { 1.0f, 1.0f, 1.0f }; // v52.0: <200Hz, 200-2kHz, >2kHz L/R correlation
    float resonanceFreqHz = 3000.0f;
    float resonanceSeverity = 0.0f;
    float fundamentalHz = 0.0f;
    int32_t midiNote = -1;
    float lowBandPhaseSign = 1.0f;
    float shortTermLufs = -70.0f;
    float integratedLufs = -70.0f; // v59.0: Gated LUFS-I for Master makeup anchoring
    float loudnessRangeLu = 0.0f;
    float maxTruePeakDbTp = -90.0f;
    float analysisPeakDbTp = -90.0f;
    uint32_t analysisPeakEpoch = 0;
    float dynamicRangePlr = 12.0f;
    float spectralTiltDb = 0.0f;
    int32_t detectedRole = static_cast<int32_t>(InstrumentRole::PluckArp);
    float roleConfidence = 0.0f;
    float currentPan = 0.0f;
    float targetPan = 0.0f;
    float currentDepth = 0.0f;
    float currentWidth = 1.0f;
    float autoGainDb = 0.0f;
    uint8_t isActive = 0;
    uint8_t isLocked = 0;
    uint8_t phaseGuardActive = 0;
    int8_t userPriority = 0; // v20.0: 0=Auto, 1=Hero (+4), 2=Normal, 3=Support (-3)
    uint8_t soloActive = 0;  // v45.0: Per-track remote Solo
    uint8_t muteActive = 0;  // v45.0: Per-track remote Mute
    float kickSubWaveform[64] = {}; // v45.0: Downsampled <140Hz Kick sub-waveform for true cross-correlation phase solver
    float kickWaveSampleRate = 11025.0f;
    // v47.2 Live Per-Instance DSP Summary (states, sound redaction, and applied shaping)
    uint8_t aiBypassed = 0;
    uint8_t operatingMode = 0;
    uint8_t consoleFlavor = 0;
    uint8_t bassMonoEnabled = 1;
    uint8_t subOnlySc = 0;
    uint8_t phaseInverted = 0;
    float mixPct = 100.0f;
    float hpfHz = 0.0f;
    float buildupHpfHz = 0.0f;
    float bassMonoHz = 140.0f;
    float phaseDelayMs = 0.0f;
    float sidechainGrDb = 0.0f;
    float compGrDb = 0.0f;
    float surgicalDipDb = 0.0f;
    float surgicalDipHz = 0.0f;
    float mudDipDb = 0.0f;
    float inputTrimDb = 0.0f;
    float deHarshDb = 0.0f;
    float deEssPct = 0.0f;
    float eq6Db[6] = {};
    float airLiftDb = 0.0f;
    float ottPct = 0.0f;
    float satPct = 0.0f;
    float reverbPct = 0.0f;
    float delayPct = 0.0f;
    float doublerPct = 0.0f;
    float vocalRiderDb = 0.0f;
    float subBoostPct = 0.0f;
    float punchPct = 0.0f;
    uint8_t levelPanOnly = 0;
    float cleanerPct = 0.0f;
    float noteClashNotchDb = 0.0f;
    float noteClashHz = 0.0f;
    float unmaskMaxCutDb = 0.0f;
    float unmaskMaxCutHz = 0.0f;
    float masterMidCutDb = 0.0f;
    float masterSideAirDb = 0.0f;
    float masterMakeupDb = 0.0f;
    uint8_t channelFeaturesMask = 0; // bits 0-2: DSP features; 3-6: protections; 7: manual role
    uint8_t directiveLimitPreset = 0;
    uint8_t directiveExclusions = 0;
    uint8_t liveTargetPins = 0;
};

struct SharedTrackDirective
{
    uint64_t targetInstanceId = 0;
    float proposalStrengthPct = 100.0f; // 0=no change; 100=full staged target
    int32_t assignedRole = 0;
    int32_t assignedPriority = 0; // v26.0: 1=Hero (Foreground/Loud), 2=Normal (Midground), 3=Support (Background)
    float assignedPan = 0.0f;
    float assignedGainDb = 0.0f;
    float spread = 85.0f;
    float unmaskAmount = 55.0f;
    float sidechainAmount = 40.0f;
    float deHarshAmount = 45.0f;
    float deEssAmount = 45.0f;
    float ottAmount = 25.0f;
    float transientAmount = 35.0f;
    float saturationAmount = 25.0f;
    float subEnhance = 35.0f;
    float airLift = 35.0f;
    float depthAmount = 40.0f;
    float widthAmount = 50.0f;
    float delayAmount = 20.0f;
    float reverbAmount = 20.0f;
    float tightenAmount = 30.0f;
    float mudVacuum = 45.0f;
    float parallelPunch = 30.0f;
    float doublerAmount = 25.0f;
    float bassMonoFreq = 140.0f;
    float aiPolish = 75.0f;
    float aiEqAmount = 65.0f;   // v12.0: Intelligent AI 6-Band Pocket EQ [0..100]
    float aiCompAmount = 55.0f; // v12.0: Intelligent AI Adaptive Channel Compressor [0..100]
    float studioFinish = 70.0f; // v13.0: Pro Studio Analog Console + Pultec + Maag Air Shaper [0..100]
    int32_t studioFlavor = 0;   // v13.0: 0=AutoAI, 1=SSL, 2=Neve, 3=Tape, 4=Clean
    // v21.0: Exact Whole-Song Master-Shaped 6-Band EQ & Channel Compressor per track
    float assignedEq6Db[6] = {};
    float assignedCompThreshDb = -16.0f;
    float assignedCompRatio = 2.6f;
    float assignedCompAttackMs = 12.0f;
    float assignedCompReleaseMs = 80.0f;
    float assignedCompMakeupDb = 0.0f;
    float assignedCompMix = 0.55f;
    // v50.0: Locked 24-Band Surgical Pocket, Auto-HPF, Kick-Sub Phase Alignment & Pre/Post AutoMix Loudness Match
    float assignedUnmask24Db[kNumBands24] = {};
    float assignedMasking24Db[kNumBands24] = {};
    uint8_t hasSeparatedMasking24 = 0;
    float assignedHpfHz = 0.0f;
    float assignedPhaseDelayMs = 0.0f;
    float preAbMatchGainDb = 0.0f;
    // v51.0: Per-Section Whole-Song AutoMix Automation (0=Drop, 1=Breakdown, 2=Buildup) & Unified Mix Mode
    float sectionGainTrimDb[3] = {};
    float sectionDepthTrim[3] = {};
    float sectionWidthTrim[3] = {};
    float sectionEq6TrimDb[3][6] = {};
    float sectionCompThreshTrimDb[3] = {}; // v53.0: Per-section compressor threshold offset (dB)
    float sectionTailScale[3] = { 1.0f, 1.0f, 1.0f }; // v53.0: Per-section reverb/delay tail scale
    float sectionTransitionMs = -1.0f; // Negative leaves the receiver's transition setting unchanged.
    float sidechainReleaseMs = 0.0f;
    uint8_t hasSectionAutomation = 0;
    uint8_t mixStyleMode = 0;
    uint8_t assignedPhaseInvert = 0;
    uint8_t phaseGuard = 1;
    uint8_t autoHpf = 1;
    uint8_t autoGain = 1;
    uint8_t contrastSpace = 1;
    uint8_t vocalRider = 1;
    uint8_t valid = 0;
    uint8_t eqOnly = 0;        // v25.2: 1 = apply AI Placement EQ & HPF only (leave pan/gain/comp untouched)
    uint8_t gainOnly = 0;      // v25.3: 1 = apply Anti-Overlap Auto-Gain only (leave pan/EQ/comp untouched)
    uint8_t staticMixLock = 0; // v26.0: 1 = disable live AutoMix & lock static Pan/Gain/EQ/Comp in place
};

// v42.0: Remote All-Tracks Mixer command sent from any open plugin window to a specific linked track
struct RemoteTrackCommand
{
    uint64_t targetInstanceId = 0;
    uint32_t commandSeq = 0;
    float pan = 0.0f;           // [-1..+1]
    float gainTrimDb = 0.0f;    // [-12..+12 dB]
    int32_t roleOverride = -1;  // -1 = unchanged, 0 = Auto (AI), 1..N = specific Role
    int32_t userPriority = -1;  // -1 = unchanged, 0 = Auto, 1 = Hero, 2 = Normal, 3 = Support
    int32_t bypassed = -1;      // -1 = unchanged, 0 = AI Active, 1 = Raw/Bypassed
    uint8_t setPan = 0;
    uint8_t setGain = 0;
    uint8_t setDepth = 0;       // v45.0: 2D Radar Y-axis drag
    float depth = 0.0f;         // [0..1]
    uint8_t setWidth = 0;       // v45.0: Radar scroll-wheel width
    float width = 1.0f;         // [0..1.8]
    int32_t solo = -1;          // v45.0: -1 = unchanged, 0 = unsolo, 1 = solo
    int32_t mute = -1;          // v45.0: -1 = unchanged, 0 = unmute, 1 = mute
    uint8_t valid = 0;
};

enum class DirectiveReceipt : uint8_t
{
    Pending = 0,
    Accepted,
    AcceptedWithProtections,
    Blocked,
    Rejected,
    Unconfirmed
};

struct SharedDirectiveReceipt
{
    uint64_t targetInstanceId = 0;
    DirectiveReceipt result = DirectiveReceipt::Pending;
};

struct DirectiveDeliverySnapshot
{
    uint32_t epoch = 0;
    std::vector<SharedDirectiveReceipt> receipts;
    std::vector<uint64_t> liveInstances;
};

enum class HistoryReceipt : uint8_t { Pending = 0, Restored, NoSnapshot };

struct SharedHistoryReceipt
{
    uint64_t targetInstanceId = 0;
    char trackName[32] = {};
    HistoryReceipt result = HistoryReceipt::Pending;
};

enum class SectionTimelineReceipt : uint8_t { Pending = 0, Prepared, Disabled, Invalid };

struct SharedSectionTimelineReceipt
{
    uint64_t targetInstanceId = 0;
    char trackName[32] = {};
    SectionTimelineReceipt result = SectionTimelineReceipt::Pending;
};

struct SectionTimelineDeliverySnapshot
{
    uint32_t epoch = 0;
    std::vector<SharedSectionTimelineReceipt> receipts;
    std::vector<uint64_t> liveInstances;
};

struct HistoryDeliverySnapshot
{
    uint32_t epoch = 0;
    bool redo = false;
    std::vector<SharedHistoryReceipt> receipts;
    std::vector<uint64_t> liveInstances;
};

enum class ProposalHistoryReceipt : uint8_t { Pending = 0, Restored, NoProposal, Changed, Unconfirmed };

struct SharedProposalHistoryReceipt
{
    uint64_t targetInstanceId = 0;
    ProposalHistoryReceipt result = ProposalHistoryReceipt::Pending;
};

struct ProposalHistoryDeliverySnapshot
{
    uint32_t epoch = 0;
    uint32_t directiveEpoch = 0;
    bool redo = false;
    std::vector<SharedProposalHistoryReceipt> receipts;
    std::vector<uint64_t> liveInstances;
};

inline constexpr int kMaxGlobalParams = 96;

struct MasterConductorState
{
    uint32_t analysisPeakEpoch = 0;
    bool masterActive = false;
    int32_t globalGenre = 0;
    float globalSpread = 0.85f;
    float globalUnmask = 0.55f;
    float globalSidechain = 0.40f;

    // v9.0: Global Full-Mix Recall payload
    uint32_t mixRecallEpoch = 0;
    float recallPolish = 75.0f;
    float recallDepth = 40.0f;
    float recallWidth = 50.0f;
    float recallDeHarsh = 45.0f;
    float recallOtt = 25.0f;

    // v10.0: Master AI Per-Track Directive for THIS instance
    uint32_t directiveEpoch = 0;
    SharedTrackDirective myDirective {};

    // v42.0: Remote Per-Track Mixer command + Global Multi-Track Undo/Redo epochs
    RemoteTrackCommand myRemoteCmd {};
    uint32_t undoEpoch = 0;
    uint32_t redoEpoch = 0;
    uint32_t historyEpoch = 0;
    bool historyRedo = false;
    bool historyTargeted = false;
    uint32_t proposalHistoryEpoch = 0;
    uint32_t proposalHistoryDirectiveEpoch = 0;
    bool proposalHistoryRedo = false;
    bool proposalHistoryTargeted = false;
    uint32_t sectionTimelineEpoch = 0;
    SectionTimeline sectionTimeline {};

    // v50.0: Pre- vs Post-AutoMix Loudness-Matched A/B Audition Sync
    uint32_t autoMixAbEpoch = 0;
    bool autoMixAbShowPre = false;

    bool refLoaded = false;
    std::string refName;
    std::array<float, kNumFreqBands> refBands {};
    std::array<float, kNumBands24> refBands24 {};
    float refStereoWidth = 0.5f;
    float refLufs = -9.5f;
    float refPlr = 7.5f;
    int32_t globalStudioVibe = 0;
    int32_t globalStudioRoom = 1; // v22.0: 0=Tight Booth, 1=Warm Live Room, 2=Wide Concert Hall
};

struct SharedMixBusState
{
    uint32_t magic = 0;
    uint32_t version = 20;
    uint32_t optimizeEpoch = 0;
    uint32_t autoFixEpoch = 0;
    uint32_t mixRecallEpoch = 0;
    uint32_t directiveEpoch = 0;
    uint32_t analysisPeakEpoch = 0;
    uint32_t undoEpoch = 0;
    uint32_t redoEpoch = 0;
    uint32_t historyEpoch = 0;
    uint8_t historyRedo = 0;
    uint32_t proposalHistoryEpoch = 0;
    uint32_t proposalHistoryDirectiveEpoch = 0;
    uint8_t proposalHistoryRedo = 0;
    uint32_t sectionTimelineEpoch = 0;
    SectionTimeline sectionTimeline {};
    uint32_t autoMixAbEpoch = 0;
    uint8_t autoMixAbShowPre = 0;
    float recallPolish = 75.0f;
    float recallDepth = 40.0f;
    float recallWidth = 50.0f;
    float recallDeHarsh = 45.0f;
    float recallOtt = 25.0f;

    // Lock-free real-time sidechain bus (written & read directly on audio thread)
    std::atomic<float> liveKickEnv { 0.0f };
    std::atomic<int64_t> liveKickTimeMs { 0 };
    std::atomic<float> liveLeadEnv { 0.0f };
    std::atomic<int64_t> liveLeadTimeMs { 0 };
    std::atomic<float> liveSnareEnv { 0.0f };
    std::atomic<int64_t> liveSnareTimeMs { 0 };
    std::atomic<float> liveBassEnv { 0.0f };
    std::atomic<int64_t> liveBassTimeMs { 0 };

    // v46.0: Lock-free 8-band real-time priority spectral sidechain bus (polyphonic per-band ownership)
    std::atomic<float> liveSpecEnv[kNumBands24] {};
    std::atomic<int64_t> liveSpecTimeMs[kNumBands24] {};
    std::atomic<uint64_t> liveSpecOwnerId[kNumBands24] {};
    std::atomic<int32_t> liveSpecOwnerPri[kNumBands24] {};

    // Master Bus Conductor & Reference Track Target (synced on timer thread)
    int64_t masterHeartbeatMs = 0;
    int32_t globalGenre = 0;
    float globalSpread = 0.85f;
    float globalUnmask = 0.55f;
    float globalSidechain = 0.40f;

    uint8_t refLoaded = 0;
    uint8_t pad[3] = {};
    char refName[48] = {};
    float refBands[kNumFreqBands] = {};
    float refBands24[kNumBands24] = {};
    float refStereoWidth = 0.5f;
    float refLufs = -9.5f;
    float refPlr = 7.5f;
    int32_t globalStudioVibe = 0;
    int32_t globalStudioRoom = 1;

    SharedTrackSlot slots[kMaxMixTracks] = {};
    SharedTrackDirective directives[kMaxMixTracks] = {};
    SharedDirectiveReceipt directiveReceipts[kMaxMixTracks] = {};
    SharedHistoryReceipt historyReceipts[kMaxMixTracks] = {};
    SharedSectionTimelineReceipt sectionTimelineReceipts[kMaxMixTracks] = {};
    SharedProposalHistoryReceipt proposalHistoryReceipts[kMaxMixTracks] = {};
    RemoteTrackCommand remoteCommands[kMaxMixTracks] = {};

    // v25.0 / v51.1: Global-parameter mirror (a change on any instance is mirrored instantaneously)
    uint32_t globalParamEpoch = 0;
    uint32_t globalParamSeq[kMaxGlobalParams] = {};
    float globalParamVal[kMaxGlobalParams] = {};
};

struct MixTrackSnapshot
{
    uint64_t instanceId = 0;
    std::string trackName;
    std::array<float, kNumFreqBands> bandEnergies {};
    std::array<float, kNumBands24> bands24 {};
    float rmsLinear = 0.0f;
    float rmsDb = -90.0f;
    float centroidNorm = 0.5f;
    float flatness = 0.2f;
    float transientRatio = 0.2f;
    float stereoCorrelation = 1.0f;
    std::array<float, 3> band3Corr = { 1.0f, 1.0f, 1.0f };
    float resonanceFreqHz = 3000.0f;
    float resonanceSeverity = 0.0f;
    float fundamentalHz = 0.0f;
    int midiNote = -1;
    float lowBandPhaseSign = 1.0f;
    float shortTermLufs = -70.0f;
    float integratedLufs = -70.0f;
    float loudnessRangeLu = 0.0f;
    float maxTruePeakDbTp = -90.0f;
    float analysisPeakDbTp = -90.0f;
    uint32_t analysisPeakEpoch = 0;
    bool analysisPeakFromFallback = false;
    float dynamicRangePlr = 12.0f;
    float spectralTiltDb = 0.0f;
    InstrumentRole role = InstrumentRole::PluckArp;
    float roleConfidence = 0.0f;
    float currentPan = 0.0f;
    float targetPan = 0.0f;
    float currentDepth = 0.0f;
    float currentWidth = 1.0f;
    float autoGainDb = 0.0f;
    bool isActive = false;
    bool isLocked = false;
    bool phaseGuardActive = false;
    int userPriority = 0; // v20.0: 0=Auto, 1=Hero, 2=Normal, 3=Support
    bool soloActive = false;
    bool muteActive = false;
    std::array<float, 64> kickSubWaveform {};
    float kickWaveSampleRate = 11025.0f;
    // v47.2 Live Per-Instance DSP Summary (states, sound redaction, and applied shaping)
    bool aiBypassed = false;
    int operatingMode = 0;
    int consoleFlavor = 0;
    bool bassMonoEnabled = true;
    bool subOnlySc = false;
    bool phaseInverted = false;
    float mixPct = 100.0f;
    float hpfHz = 0.0f;
    float buildupHpfHz = 0.0f;
    float bassMonoHz = 140.0f;
    float phaseDelayMs = 0.0f;
    float sidechainGrDb = 0.0f;
    float compGrDb = 0.0f;
    float surgicalDipDb = 0.0f;
    float surgicalDipHz = 0.0f;
    float mudDipDb = 0.0f;
    float inputTrimDb = 0.0f;
    float deHarshDb = 0.0f;
    float deEssPct = 0.0f;
    std::array<float, 6> eq6Db {};
    float airLiftDb = 0.0f;
    float ottPct = 0.0f;
    float satPct = 0.0f;
    float reverbPct = 0.0f;
    float delayPct = 0.0f;
    float doublerPct = 0.0f;
    float vocalRiderDb = 0.0f;
    float subBoostPct = 0.0f;
    float punchPct = 0.0f;
    bool levelPanOnly = false;
    float cleanerPct = 0.0f;
    float noteClashNotchDb = 0.0f;
    float noteClashHz = 0.0f;
    float unmaskMaxCutDb = 0.0f;
    float unmaskMaxCutHz = 0.0f;
    float masterMidCutDb = 0.0f;
    float masterSideAirDb = 0.0f;
    float masterMakeupDb = 0.0f;
    uint8_t channelFeaturesMask = 0; // bits 0-2: DSP features; 3-6: protections; 7: manual role
    uint8_t directiveLimitPreset = 0;
    uint8_t directiveExclusions = 0;
    uint8_t liveTargetPins = 0;
};

/**
 * Inter-instance communication hub (v4) linking up to 100 DAW tracks,
 * including lock-free Kick/Lead sidechain bus, Master Bus Conductor global
 * controls, and shared Reference Track tonal target.
 */
class MixBusIPC
{
public:
    static constexpr uint32_t kMagic = 0x4149504Eu; // "AIPN"
    static constexpr uint32_t kVersion = 45;
    static constexpr int64_t kStaleTimeoutMs = 2500;
    static constexpr int64_t kSidechainDecayMs = 220;
    static constexpr int64_t kSpectralDecayMs = 150;

    explicit MixBusIPC(uint32_t customScopePid = 0)
    {
        initSharedMemory(customScopePid);
    }

    ~MixBusIPC()
    {
        shutdownSharedMemory();
    }

    MixBusIPC(const MixBusIPC&) = delete;
    MixBusIPC& operator=(const MixBusIPC&) = delete;

    bool hasLockIssue() const noexcept { return lockIssue.load(std::memory_order_relaxed); }

    struct PeerVersionMismatchInfo
    {
        bool found = false;
        uint32_t detectedProtocolVersion = 0;
        bool oppositeEditionDetected = false;
    };

    // Non-realtime diagnostic probe: detects Smartass VST instances in the same host process
    // running an incompatible shared-bus protocol version or the opposite edition (Full vs Demo).
    PeerVersionMismatchInfo detectPeerVersionMismatch() const noexcept
    {
        PeerVersionMismatchInfo info;
#if defined(_WIN32)
        const uint32_t scopePid = activeScopePid != 0 ? activeScopePid : static_cast<uint32_t>(GetCurrentProcessId());
        const std::string pidSuffix = "_PID_" + std::to_string(scopePid);
#if defined(SMARTASS_DEMO_VERSION) && SMARTASS_DEMO_VERSION
        const std::string selfPrefix = "Local\\AIAutoPanVST_Demo_MixBus_v";
        const std::string otherPrefix = "Local\\AIAutoPanVST_MixBus_v";
#else
        const std::string selfPrefix = "Local\\AIAutoPanVST_MixBus_v";
        const std::string otherPrefix = "Local\\AIAutoPanVST_Demo_MixBus_v";
#endif
        // Check opposite edition at current protocol version first
        {
            const std::string otherSameVer = otherPrefix + std::to_string(kVersion) + pidSuffix;
            if (HANDLE h = OpenFileMappingA(FILE_MAP_READ, FALSE, otherSameVer.c_str()); h != nullptr)
            {
                CloseHandle(h);
                info.found = true;
                info.detectedProtocolVersion = kVersion;
                info.oppositeEditionDetected = true;
                return info;
            }
        }
        // Check adjacent protocol versions (kVersion-15..kVersion+5 excluding kVersion) in same host process
        for (uint32_t ver = (kVersion > 15 ? kVersion - 15 : 1); ver <= kVersion + 5; ++ver)
        {
            if (ver == kVersion)
                continue;
            const std::string probeSelf = selfPrefix + std::to_string(ver) + pidSuffix;
            if (HANDLE h = OpenFileMappingA(FILE_MAP_READ, FALSE, probeSelf.c_str()); h != nullptr)
            {
                CloseHandle(h);
                info.found = true;
                info.detectedProtocolVersion = ver;
                return info;
            }
            const std::string probeOther = otherPrefix + std::to_string(ver) + pidSuffix;
            if (HANDLE h = OpenFileMappingA(FILE_MAP_READ, FALSE, probeOther.c_str()); h != nullptr)
            {
                CloseHandle(h);
                info.found = true;
                info.detectedProtocolVersion = ver;
                info.oppositeEditionDetected = true;
                return info;
            }
        }
#endif
        return info;
    }

    // Lock-free, safe on audio thread
    void publishSidechainEnvelope(bool isKick, bool isLead, float envLinear) noexcept
    {
        SharedMixBusState* state = getStatePtr();
        if (state == nullptr || state->magic != kMagic)
            return;

        const int64_t nowMs = currentEpochMs();
        const float clamped = std::clamp(envLinear, 0.0f, 1.5f);

        if (isKick)
        {
            const float prev = state->liveKickEnv.load(std::memory_order_relaxed);
            const int64_t prevT = state->liveKickTimeMs.load(std::memory_order_relaxed);
            if (clamped >= prev || (nowMs - prevT) > 15)
            {
                state->liveKickEnv.store(clamped, std::memory_order_relaxed);
                state->liveKickTimeMs.store(nowMs, std::memory_order_relaxed);
            }
        }
        if (isLead)
        {
            const float prev = state->liveLeadEnv.load(std::memory_order_relaxed);
            const int64_t prevT = state->liveLeadTimeMs.load(std::memory_order_relaxed);
            if (clamped >= prev || (nowMs - prevT) > 20)
            {
                state->liveLeadEnv.store(clamped, std::memory_order_relaxed);
                state->liveLeadTimeMs.store(nowMs, std::memory_order_relaxed);
            }
        }
    }

    // v54.0: Lock-free Snare/Clap & Bass envelope publisher (audio thread safe)
    void publishSnareBassEnvelope(bool isSnare, bool isBass, float envLinear) noexcept
    {
        SharedMixBusState* state = getStatePtr();
        if (state == nullptr || state->magic != kMagic)
            return;

        const int64_t nowMs = currentEpochMs();
        const float clamped = std::clamp(envLinear, 0.0f, 1.5f);

        if (isSnare)
        {
            const float prev = state->liveSnareEnv.load(std::memory_order_relaxed);
            const int64_t prevT = state->liveSnareTimeMs.load(std::memory_order_relaxed);
            if (clamped >= prev || (nowMs - prevT) > 12)
            {
                state->liveSnareEnv.store(clamped, std::memory_order_relaxed);
                state->liveSnareTimeMs.store(nowMs, std::memory_order_relaxed);
            }
        }
        if (isBass)
        {
            const float prev = state->liveBassEnv.load(std::memory_order_relaxed);
            const int64_t prevT = state->liveBassTimeMs.load(std::memory_order_relaxed);
            if (clamped >= prev || (nowMs - prevT) > 18)
            {
                state->liveBassEnv.store(clamped, std::memory_order_relaxed);
                state->liveBassTimeMs.store(nowMs, std::memory_order_relaxed);
            }
        }
    }

    // Lock-free, safe on audio thread
    void readSidechainEnvelopes(float& outKickEnv, float& outLeadEnv) const noexcept
    {
        outKickEnv = 0.0f;
        outLeadEnv = 0.0f;

        const SharedMixBusState* state = getStatePtr();
        if (state == nullptr || state->magic != kMagic)
            return;

        const int64_t nowMs = currentEpochMs();

        const int64_t kickAge = nowMs - state->liveKickTimeMs.load(std::memory_order_relaxed);
        if (kickAge >= 0 && kickAge < kSidechainDecayMs)
        {
            const float decay = 1.0f - static_cast<float>(kickAge) / static_cast<float>(kSidechainDecayMs);
            outKickEnv = state->liveKickEnv.load(std::memory_order_relaxed) * decay;
        }

        const int64_t leadAge = nowMs - state->liveLeadTimeMs.load(std::memory_order_relaxed);
        if (leadAge >= 0 && leadAge < kSidechainDecayMs * 2)
        {
            const float decay = 1.0f - static_cast<float>(leadAge) / static_cast<float>(kSidechainDecayMs * 2);
            outLeadEnv = state->liveLeadEnv.load(std::memory_order_relaxed) * decay;
        }
    }

    // v54.0: Lock-free Snare/Clap & Bass envelope reader (audio thread safe)
    void readSnareBassEnvelopes(float& outSnareEnv, float& outBassEnv) const noexcept
    {
        outSnareEnv = 0.0f;
        outBassEnv = 0.0f;
        const SharedMixBusState* state = getStatePtr();
        if (state == nullptr || state->magic != kMagic)
            return;

        const int64_t nowMs = currentEpochMs();
        const int64_t snareAge = nowMs - state->liveSnareTimeMs.load(std::memory_order_relaxed);
        if (snareAge >= 0 && snareAge < kSidechainDecayMs)
        {
            const float decay = 1.0f - static_cast<float>(snareAge) / static_cast<float>(kSidechainDecayMs);
            outSnareEnv = state->liveSnareEnv.load(std::memory_order_relaxed) * decay;
        }

        const int64_t bassAge = nowMs - state->liveBassTimeMs.load(std::memory_order_relaxed);
        if (bassAge >= 0 && bassAge < kSidechainDecayMs * 2)
        {
            const float decay = 1.0f - static_cast<float>(bassAge) / static_cast<float>(kSidechainDecayMs * 2);
            outBassEnv = state->liveBassEnv.load(std::memory_order_relaxed) * decay;
        }
    }

    static constexpr int broadBandFor24(int b24) noexcept
    {
        if (b24 <= 3)  return 0;
        if (b24 <= 8)  return 1;
        if (b24 <= 12) return 2;
        if (b24 <= 16) return 3;
        if (b24 <= 20) return 4;
        if (b24 == 21) return 5;
        if (b24 == 22) return 6;
        return 7;
    }

    // v47.0: Lock-free 24-band (1/3-octave) real-time priority spectral sidechain publisher (audio thread safe)
    void publishSpectralSidechain24(uint64_t selfId,
                                    int32_t selfPriority,
                                    const std::array<float, kNumBands24>& bandEnv24Linear) noexcept
    {
        if (selfId == 0)
            return;
        SharedMixBusState* state = getStatePtr();
        if (state == nullptr || state->magic != kMagic || state->version != kVersion)
            return;

        const int64_t nowMs = currentEpochMs();
        for (size_t b = 0; b < static_cast<size_t>(kNumBands24); ++b)
        {
            const float val = std::clamp(bandEnv24Linear[b], 0.0f, 1.5f);
            if (val <= 0.008f)
                continue;

            const uint64_t curOwner = state->liveSpecOwnerId[b].load(std::memory_order_relaxed);
            const int32_t curPri    = state->liveSpecOwnerPri[b].load(std::memory_order_relaxed);
            const float curEnv      = state->liveSpecEnv[b].load(std::memory_order_relaxed);
            const int64_t curT      = state->liveSpecTimeMs[b].load(std::memory_order_relaxed);

            const bool expired      = (nowMs - curT) > 18;
            const bool isSameOwner  = (curOwner == selfId);
            const bool higherPri    = (selfPriority > curPri) && (val > 0.015f);
            const bool strongerSame = (selfPriority == curPri) && (val >= curEnv * 0.90f);

            if (expired || isSameOwner || higherPri || strongerSame)
            {
                state->liveSpecOwnerId[b].store(selfId, std::memory_order_relaxed);
                state->liveSpecOwnerPri[b].store(selfPriority, std::memory_order_relaxed);
                state->liveSpecEnv[b].store(val, std::memory_order_relaxed);
                state->liveSpecTimeMs[b].store(nowMs, std::memory_order_relaxed);
            }
        }
    }

    // v47.0: Lock-free 24-band (1/3-octave) spectral masker reader (only exposes colliding bands owned by higher-priority tracks)
    void readSpectralSidechain24(uint64_t selfId,
                                 int32_t selfPriority,
                                 std::array<float, kNumBands24>& outMaskEnv24) const noexcept
    {
        outMaskEnv24.fill(0.0f);
        const SharedMixBusState* state = getStatePtr();
        if (state == nullptr || state->magic != kMagic || state->version != kVersion)
            return;

        const int64_t nowMs = currentEpochMs();
        for (size_t b = 0; b < static_cast<size_t>(kNumBands24); ++b)
        {
            const int64_t age = nowMs - state->liveSpecTimeMs[b].load(std::memory_order_relaxed);
            if (age < 0 || age >= kSpectralDecayMs)
                continue;

            const uint64_t ownerId = state->liveSpecOwnerId[b].load(std::memory_order_relaxed);
            const int32_t ownerPri = state->liveSpecOwnerPri[b].load(std::memory_order_relaxed);
            const bool otherWins = (ownerId != 0 && ownerId != selfId)
                                && (ownerPri > selfPriority || (ownerPri == selfPriority && ownerId < selfId));
            if (otherWins)
            {
                const float decay = 1.0f - static_cast<float>(age) / static_cast<float>(kSpectralDecayMs);
                outMaskEnv24[b] = state->liveSpecEnv[b].load(std::memory_order_relaxed) * decay;
            }
        }
    }

    // Backwards-compatible 8-band spectral masker publisher wrapper
    void publishSpectralSidechain(uint64_t selfId,
                                  int32_t selfPriority,
                                  const std::array<float, kNumFreqBands>& bandEnvLinear) noexcept
    {
        std::array<float, kNumBands24> env24 {};
        for (int b24 = 0; b24 < kNumBands24; ++b24)
            env24[static_cast<size_t>(b24)] = bandEnvLinear[static_cast<size_t>(broadBandFor24(b24))];
        publishSpectralSidechain24(selfId, selfPriority, env24);
    }

    // Backwards-compatible 8-band spectral masker reader wrapper
    void readSpectralSidechain(uint64_t selfId,
                               int32_t selfPriority,
                               std::array<float, kNumFreqBands>& outMaskEnv) const noexcept
    {
        outMaskEnv.fill(0.0f);
        std::array<float, kNumBands24> env24 {};
        readSpectralSidechain24(selfId, selfPriority, env24);
        for (int b24 = 0; b24 < kNumBands24; ++b24)
        {
            const size_t b8 = static_cast<size_t>(broadBandFor24(b24));
            outMaskEnv[b8] = std::max(outMaskEnv[b8], env24[static_cast<size_t>(b24)]);
        }
    }

    // Publish Reference Track target to all linked instances (timer/UI thread)
    void publishReferenceTarget(const std::string& name,
                                const std::array<float, kNumFreqBands>& bands,
                                float avgWidth,
                                bool loaded,
                                float refLufs = -9.5f,
                                float refPlr = 7.5f,
                                const std::array<float, kNumBands24>& bands24 = {})
    {
        if (!lockBus())
            return;
        SharedMixBusState* state = getStatePtr();
        if (state != nullptr)
        {
            ensureInitialized(state);
            state->refLoaded = loaded ? 1 : 0;
            std::memset(state->refName, 0, sizeof(state->refName));
            const size_t copyLen = std::min(name.size(), sizeof(state->refName) - 1);
            if (copyLen > 0)
                std::memcpy(state->refName, name.data(), copyLen);
            for (int b = 0; b < kNumFreqBands; ++b)
                state->refBands[b] = bands[static_cast<size_t>(b)];
            for (int b24 = 0; b24 < kNumBands24; ++b24)
                state->refBands24[b24] = bands24[static_cast<size_t>(b24)];
            state->refStereoWidth = avgWidth;
            state->refLufs = refLufs;
            state->refPlr = refPlr;
        }
        unlockBus();
    }

    // v25.0: Exchange global parameter changes between all linked instances (timer/UI thread).
    // - Local edits (cur != lastLocal) are published to the shared mirror.
    // - Remote edits (shared seq != seen) are returned via outApply/applyFlag for the caller to apply.
    // firstCall only records the current baseline, so loading a project never overwrites other instances.
    bool exchangeGlobalParams(int n, const float* cur, float* lastLocal, uint32_t* seen,
                              float* outApply, bool* applyFlag, bool firstCall,
                              bool* outPublishedAny = nullptr)
    {
        bool anyPublished = false;
        if (outPublishedAny != nullptr)
            *outPublishedAny = false;
        std::fill_n(applyFlag, std::min(n, kMaxGlobalParams), false);
        if (!lockBus())
            return false;
        SharedMixBusState* state = getStatePtr();
        if (state != nullptr)
        {
            ensureInitialized(state);
            const int count = std::min(n, kMaxGlobalParams);
            for (int i = 0; i < count; ++i)
            {
                applyFlag[i] = false;
                if (firstCall)
                {
                    seen[i] = state->globalParamSeq[i];
                    lastLocal[i] = cur[i];
                    continue;
                }
                if (std::abs(cur[i] - lastLocal[i]) > 1.0e-4f)
                {
                    state->globalParamVal[i] = cur[i];
                    state->globalParamSeq[i] += 1;
                    state->globalParamEpoch += 1;
                    seen[i] = state->globalParamSeq[i];
                    lastLocal[i] = cur[i];
                    anyPublished = true;
                }
                else if (state->globalParamSeq[i] != seen[i])
                {
                    seen[i] = state->globalParamSeq[i];
                    if (state->globalParamSeq[i] > 0 && std::abs(state->globalParamVal[i] - cur[i]) > 1.0e-4f)
                    {
                        outApply[i] = state->globalParamVal[i];
                        applyFlag[i] = true;
                    }
                }
            }
        }
        unlockBus();
        if (outPublishedAny != nullptr)
            *outPublishedAny = anyPublished;
        return true;
    }

    // Publish Master Bus Conductor globals (timer thread)
    void publishMasterConductor(int32_t genre, float spread, float unmask, float sidechain, int32_t vibe = 0, int32_t room = 1)
    {
        if (!lockBus())
            return;
        SharedMixBusState* state = getStatePtr();
        if (state != nullptr)
        {
            ensureInitialized(state);
            state->masterHeartbeatMs = currentEpochMs();
            state->globalGenre = genre;
            state->globalSpread = spread;
            state->globalUnmask = unmask;
            state->globalSidechain = sidechain;
            state->globalStudioVibe = vibe;
            state->globalStudioRoom = room;
        }
        unlockBus();
    }

    // v9.0: Broadcast a Full-Mix Preset Recall across all linked DAW channels
    void broadcastGlobalMixRecall(int32_t genre, float spread, float unmask, float sidechain,
                                  float polish, float depth, float width, float deHarsh, float ott)
    {
        if (!lockBus())
            return;
        SharedMixBusState* state = getStatePtr();
        if (state != nullptr)
        {
            ensureInitialized(state);
            state->globalGenre = genre;
            state->globalSpread = spread;
            state->globalUnmask = unmask;
            state->globalSidechain = sidechain;
            state->recallPolish = polish;
            state->recallDepth = depth;
            state->recallWidth = width;
            state->recallDeHarsh = deHarsh;
            state->recallOtt = ott;
            state->mixRecallEpoch += 1;
            state->optimizeEpoch += 1;
        }
        unlockBus();
    }

    // v10.0: Master Bus publishes tailored per-track settings (gain + pan + every DSP knob) for all linked tracks
    bool publishPerTrackDirectives(const std::vector<SharedTrackDirective>& newDirectives,
                                   bool resetAutoMixAb = false, uint32_t* publishedEpoch = nullptr)
    {
        if (newDirectives.size() > kMaxMixTracks)
            return false;
        if (!lockBus())
            return false;
        SharedMixBusState* state = getStatePtr();
        bool published = false;
        if (state != nullptr)
        {
            ensureInitialized(state);
            std::memset(state->directives, 0, sizeof(state->directives));
            std::memset(state->directiveReceipts, 0, sizeof(state->directiveReceipts));
            const size_t count = std::min<size_t>(newDirectives.size(), kMaxMixTracks);
            for (size_t i = 0; i < count; ++i)
            {
                state->directives[i] = newDirectives[i];
                state->directiveReceipts[i].targetInstanceId = newDirectives[i].targetInstanceId;
            }
            if (resetAutoMixAb)
            {
                state->autoMixAbShowPre = 0;
                state->autoMixAbEpoch += 1;
            }
            state->directiveEpoch += 1;
            if (state->directiveEpoch == 0)
                state->directiveEpoch = 1;
            state->optimizeEpoch += 1;
            if (publishedEpoch != nullptr)
                *publishedEpoch = state->directiveEpoch;
            published = true;
        }
        unlockBus();
        return published;
    }

    bool acknowledgeDirective(uint32_t epoch, uint64_t instanceId, DirectiveReceipt result)
    {
        if (epoch == 0 || instanceId == 0
            || (result != DirectiveReceipt::Accepted && result != DirectiveReceipt::AcceptedWithProtections
                && result != DirectiveReceipt::Blocked && result != DirectiveReceipt::Rejected)
            || !lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        if (state->directiveEpoch == epoch)
        {
            for (auto& receipt : state->directiveReceipts)
                if (receipt.targetInstanceId == instanceId && receipt.result == DirectiveReceipt::Pending)
                {
                    receipt.result = result;
                    break;
                }
        }
        unlockBus();
        return true;
    }

    bool stopWaitingForDirectiveDelivery(uint32_t epoch)
    {
        if (epoch == 0 || !lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        bool changed = false;
        if (state->directiveEpoch == epoch)
        {
            for (size_t i = 0; i < kMaxMixTracks; ++i)
            {
                auto& receipt = state->directiveReceipts[i];
                if (receipt.targetInstanceId != 0 && receipt.result == DirectiveReceipt::Pending)
                {
                    receipt.result = DirectiveReceipt::Unconfirmed;
                    state->directives[i].valid = 0;
                    changed = true;
                }
            }
        }
        unlockBus();
        return changed;
    }

    bool snapshotDirectiveDelivery(DirectiveDeliverySnapshot& out)
    {
        DirectiveDeliverySnapshot snapshot;
        snapshot.receipts.reserve(kMaxMixTracks);
        snapshot.liveInstances.reserve(kMaxMixTracks);
        if (!lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        snapshot.epoch = state->directiveEpoch;
        const auto now = currentEpochMs();
        for (const auto& receipt : state->directiveReceipts)
            if (receipt.targetInstanceId != 0)
                snapshot.receipts.push_back(receipt);
        for (const auto& slot : state->slots)
            if (slot.instanceId != 0 && slot.lastHeartbeatMs > 0
                && now - slot.lastHeartbeatMs < kStaleTimeoutMs)
                snapshot.liveInstances.push_back(slot.instanceId);
        unlockBus();
        out = std::move(snapshot);
        return true;
    }

    // v42.0: Publish a remote per-track mixer adjustment (Gain, Pan, Role, Priority, or Bypass) to any linked channel
    void publishRemoteTrackCommand(const RemoteTrackCommand& cmd)
    {
        if (cmd.targetInstanceId == 0)
            return;

        if (!lockBus())
            return;
        SharedMixBusState* state = getStatePtr();
        if (state != nullptr)
        {
            ensureInitialized(state);
            int slotIdx = -1;
            int freeIdx = -1;
            int oldestIdx = 0;
            for (int i = 0; i < kMaxMixTracks; ++i)
            {
                if (state->remoteCommands[i].valid != 0 && state->remoteCommands[i].targetInstanceId == cmd.targetInstanceId)
                {
                    slotIdx = i;
                    break;
                }
                if (freeIdx < 0 && state->remoteCommands[i].valid == 0)
                    freeIdx = i;
                if (state->remoteCommands[i].commandSeq < state->remoteCommands[oldestIdx].commandSeq)
                    oldestIdx = i;
            }
            const int writeIdx = (slotIdx >= 0) ? slotIdx : ((freeIdx >= 0) ? freeIdx : oldestIdx);
            uint32_t nextSeq = (slotIdx >= 0) ? (state->remoteCommands[slotIdx].commandSeq + 1) : 1;
            if (nextSeq == 0)
                nextSeq = 1;
            RemoteTrackCommand stored = cmd;
            stored.commandSeq = nextSeq;
            stored.valid = 1;
            state->remoteCommands[writeIdx] = stored;
            state->optimizeEpoch += 1;
        }
        unlockBus();
    }

    // v42.0: Broadcast global multi-track Undo / Redo across all linked channels in this DAW process
    bool broadcastUndo(uint32_t* sentEpoch = nullptr, uint64_t initiatorId = 0,
                       uint32_t* historyEpoch = nullptr)
    {
        return broadcastHistory(false, sentEpoch, initiatorId, historyEpoch);
    }

    bool broadcastRedo(uint32_t* sentEpoch = nullptr, uint64_t initiatorId = 0,
                       uint32_t* historyEpoch = nullptr)
    {
        return broadcastHistory(true, sentEpoch, initiatorId, historyEpoch);
    }

    bool broadcastHistory(bool redo, uint32_t* sentEpoch, uint64_t initiatorId,
                          uint32_t* historyEpoch)
    {
        if (!lockBus())
            return false;
        SharedMixBusState* state = getStatePtr();
        if (state != nullptr)
        {
            ensureInitialized(state);
            const auto now = currentEpochMs();
            size_t count = 0;
            bool initiatorPresent = initiatorId == 0;
            for (const auto& slot : state->slots)
            {
                if (slot.instanceId != 0 && slot.lastHeartbeatMs > 0
                    && now - slot.lastHeartbeatMs < kStaleTimeoutMs)
                {
                    ++count;
                    initiatorPresent = initiatorPresent || slot.instanceId == initiatorId;
                }
            }
            if (!initiatorPresent && count >= kMaxMixTracks)
            {
                unlockBus();
                return false;
            }
            std::memset(state->historyReceipts, 0, sizeof(state->historyReceipts));
            count = 0;
            for (const auto& slot : state->slots)
                if (slot.instanceId != 0 && slot.lastHeartbeatMs > 0
                    && now - slot.lastHeartbeatMs < kStaleTimeoutMs)
                {
                    auto& receipt = state->historyReceipts[count++];
                    receipt.targetInstanceId = slot.instanceId;
                    std::memcpy(receipt.trackName, slot.trackName, sizeof(receipt.trackName));
                    receipt.trackName[sizeof(receipt.trackName) - 1] = '\0';
                }
            if (!initiatorPresent)
                state->historyReceipts[count].targetInstanceId = initiatorId;
            state->historyEpoch += 1;
            if (state->historyEpoch == 0)
                state->historyEpoch = 1;
            state->historyRedo = redo ? 1 : 0;
            auto& actionEpoch = redo ? state->redoEpoch : state->undoEpoch;
            actionEpoch += 1;
            state->optimizeEpoch += 1;
            if (sentEpoch != nullptr)
                *sentEpoch = actionEpoch;
            if (historyEpoch != nullptr)
                *historyEpoch = state->historyEpoch;
        }
        unlockBus();
        return state != nullptr;
    }

    bool acknowledgeHistory(uint32_t epoch, uint64_t instanceId, HistoryReceipt result)
    {
        if (epoch == 0 || instanceId == 0 || result == HistoryReceipt::Pending || !lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        if (state->historyEpoch == epoch)
            for (auto& receipt : state->historyReceipts)
                if (receipt.targetInstanceId == instanceId)
                {
                    receipt.result = result;
                    break;
                }
        unlockBus();
        return true;
    }

    bool snapshotHistoryDelivery(HistoryDeliverySnapshot& out)
    {
        HistoryDeliverySnapshot snapshot;
        snapshot.receipts.reserve(kMaxMixTracks);
        snapshot.liveInstances.reserve(kMaxMixTracks);
        if (!lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        snapshot.epoch = state->historyEpoch;
        snapshot.redo = state->historyRedo != 0;
        const auto now = currentEpochMs();
        for (const auto& receipt : state->historyReceipts)
            if (receipt.targetInstanceId != 0)
                snapshot.receipts.push_back(receipt);
        for (const auto& slot : state->slots)
            if (slot.instanceId != 0 && slot.lastHeartbeatMs > 0
                && now - slot.lastHeartbeatMs < kStaleTimeoutMs)
                snapshot.liveInstances.push_back(slot.instanceId);
        unlockBus();
        out = std::move(snapshot);
        return true;
    }

    bool broadcastProposalHistory(uint32_t directiveEpoch, bool redo, uint32_t* sentEpoch = nullptr)
    {
        if (directiveEpoch == 0 || !lockBus())
            return false;
        auto* state = getStatePtr();
        if (state == nullptr)
        {
            unlockBus();
            return false;
        }
        ensureInitialized(state);
        std::array<SharedProposalHistoryReceipt, kMaxMixTracks> targets {};
        size_t count = 0;
        bool allowed = state->directiveEpoch == directiveEpoch;
        if (state->proposalHistoryEpoch != 0)
            for (const auto& receipt : state->proposalHistoryReceipts)
                if (receipt.targetInstanceId != 0 && receipt.result == ProposalHistoryReceipt::Pending)
                    allowed = false;
        const bool previousForProposal = state->proposalHistoryDirectiveEpoch == directiveEpoch;
        if (allowed && previousForProposal)
        {
            allowed = (state->proposalHistoryRedo != 0) != redo;
            for (const auto& receipt : state->proposalHistoryReceipts)
            {
                if (receipt.targetInstanceId == 0)
                    continue;
                if (receipt.result == ProposalHistoryReceipt::Pending)
                    allowed = false;
                else if (receipt.result == ProposalHistoryReceipt::Restored)
                    targets[count++].targetInstanceId = receipt.targetInstanceId;
            }
        }
        else if (allowed && !redo)
        {
            for (const auto& receipt : state->directiveReceipts)
            {
                if (receipt.targetInstanceId == 0)
                    continue;
                if (receipt.result == DirectiveReceipt::Pending)
                    allowed = false;
                else if (receipt.result == DirectiveReceipt::Accepted
                         || receipt.result == DirectiveReceipt::AcceptedWithProtections)
                    targets[count++].targetInstanceId = receipt.targetInstanceId;
            }
        }
        else
            allowed = false;
        if (!allowed || count == 0)
        {
            unlockBus();
            return false;
        }
        std::copy(targets.begin(), targets.end(), std::begin(state->proposalHistoryReceipts));
        state->proposalHistoryDirectiveEpoch = directiveEpoch;
        state->proposalHistoryRedo = redo ? 1 : 0;
        if (++state->proposalHistoryEpoch == 0)
            ++state->proposalHistoryEpoch;
        ++state->optimizeEpoch;
        if (sentEpoch != nullptr)
            *sentEpoch = state->proposalHistoryEpoch;
        unlockBus();
        return true;
    }

    bool acknowledgeProposalHistory(uint32_t epoch, uint64_t instanceId, ProposalHistoryReceipt result)
    {
        if (epoch == 0 || instanceId == 0
            || (result != ProposalHistoryReceipt::Restored && result != ProposalHistoryReceipt::NoProposal
                && result != ProposalHistoryReceipt::Changed) || !lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        if (state->proposalHistoryEpoch == epoch)
            for (auto& receipt : state->proposalHistoryReceipts)
                if (receipt.targetInstanceId == instanceId && receipt.result == ProposalHistoryReceipt::Pending)
                {
                    receipt.result = result;
                    break;
                }
        unlockBus();
        return true;
    }

    bool stopWaitingForProposalHistory(uint32_t epoch)
    {
        if (epoch == 0 || !lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        bool changed = false;
        if (state->proposalHistoryEpoch == epoch)
            for (auto& receipt : state->proposalHistoryReceipts)
                if (receipt.targetInstanceId != 0 && receipt.result == ProposalHistoryReceipt::Pending)
                {
                    receipt.result = ProposalHistoryReceipt::Unconfirmed;
                    changed = true;
                }
        unlockBus();
        return changed;
    }

    bool snapshotProposalHistoryDelivery(ProposalHistoryDeliverySnapshot& out)
    {
        ProposalHistoryDeliverySnapshot snapshot;
        snapshot.receipts.reserve(kMaxMixTracks);
        snapshot.liveInstances.reserve(kMaxMixTracks);
        if (!lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        snapshot.epoch = state->proposalHistoryEpoch;
        snapshot.directiveEpoch = state->proposalHistoryDirectiveEpoch;
        snapshot.redo = state->proposalHistoryRedo != 0;
        const auto now = currentEpochMs();
        for (const auto& receipt : state->proposalHistoryReceipts)
            if (receipt.targetInstanceId != 0)
                snapshot.receipts.push_back(receipt);
        for (const auto& slot : state->slots)
            if (slot.instanceId != 0 && slot.lastHeartbeatMs > 0
                && now - slot.lastHeartbeatMs < kStaleTimeoutMs)
                snapshot.liveInstances.push_back(slot.instanceId);
        unlockBus();
        out = std::move(snapshot);
        return true;
    }

    bool publishSectionTimeline(const SectionTimeline& timeline, uint32_t* publishedEpoch = nullptr)
    {
        if (!isValidSectionTimeline(timeline) || !lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        state->sectionTimeline = timeline;
        if (++state->sectionTimelineEpoch == 0)
            ++state->sectionTimelineEpoch;
        std::fill(std::begin(state->sectionTimelineReceipts), std::end(state->sectionTimelineReceipts),
                  SharedSectionTimelineReceipt {});
        const auto now = currentEpochMs();
        size_t index = 0;
        for (const auto& slot : state->slots)
            if (slot.instanceId != 0 && slot.lastHeartbeatMs > 0
                && now - slot.lastHeartbeatMs < kStaleTimeoutMs)
            {
                auto& receipt = state->sectionTimelineReceipts[index++];
                receipt.targetInstanceId = slot.instanceId;
                std::memcpy(receipt.trackName, slot.trackName, sizeof(receipt.trackName));
            }
        if (publishedEpoch != nullptr)
            *publishedEpoch = state->sectionTimelineEpoch;
        ++state->optimizeEpoch;
        unlockBus();
        return true;
    }

    bool acknowledgeSectionTimeline(uint32_t epoch, uint64_t instanceId, SectionTimelineReceipt result)
    {
        if (epoch == 0 || instanceId == 0 || result == SectionTimelineReceipt::Pending || !lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        if (state->sectionTimelineEpoch == epoch)
            for (auto& receipt : state->sectionTimelineReceipts)
                if (receipt.targetInstanceId == instanceId && receipt.result == SectionTimelineReceipt::Pending)
                {
                    receipt.result = result;
                    break;
                }
        unlockBus();
        return true;
    }

    bool snapshotSectionTimelineDelivery(SectionTimelineDeliverySnapshot& out)
    {
        SectionTimelineDeliverySnapshot snapshot;
        snapshot.receipts.reserve(kMaxMixTracks);
        snapshot.liveInstances.reserve(kMaxMixTracks);
        if (!lockBus())
            return false;
        auto* state = getStatePtr();
        ensureInitialized(state);
        snapshot.epoch = state->sectionTimelineEpoch;
        const auto now = currentEpochMs();
        for (const auto& receipt : state->sectionTimelineReceipts)
            if (receipt.targetInstanceId != 0)
                snapshot.receipts.push_back(receipt);
        for (const auto& slot : state->slots)
            if (slot.instanceId != 0 && slot.lastHeartbeatMs > 0
                && now - slot.lastHeartbeatMs < kStaleTimeoutMs)
                snapshot.liveInstances.push_back(slot.instanceId);
        unlockBus();
        out = std::move(snapshot);
        return true;
    }

    // v50.0: Broadcast Pre- vs Post-AutoMix A/B Audition toggle across all linked tracks
    void publishAutoMixAB(bool showPre)
    {
        if (!lockBus())
            return;
        SharedMixBusState* state = getStatePtr();
        if (state != nullptr)
        {
            ensureInitialized(state);
            state->autoMixAbShowPre = showPre ? 1 : 0;
            state->autoMixAbEpoch += 1;
        }
        unlockBus();
    }

    uint32_t beginAnalysisPeakCapture()
    {
        if (!lockBus())
            return 0;
        auto* state = getStatePtr();
        uint32_t epoch = 0;
        if (state != nullptr)
        {
            ensureInitialized(state);
            if (++state->analysisPeakEpoch == 0)
                ++state->analysisPeakEpoch;
            epoch = state->analysisPeakEpoch;
        }
        unlockBus();
        return epoch;
    }

    // Sync self slot, collect all live tracks, and read Master Conductor / Reference state
    std::vector<MixTrackSnapshot> syncAndSnapshot(const MixTrackSnapshot& self,
                                                  bool triggerReoptimize,
                                                  bool triggerAutoFix,
                                                  uint32_t& outEpoch,
                                                  uint32_t& outAutoFixEpoch,
                                                  MasterConductorState& outMaster,
                                                  bool* outSuccess = nullptr)
    {
        std::vector<MixTrackSnapshot> snapshot;
        snapshot.reserve(kMaxMixTracks);

        const int64_t nowMs = currentEpochMs();

        if (outSuccess != nullptr)
            *outSuccess = false;
        if (!lockBus())
            return snapshot;
        SharedMixBusState* state = getStatePtr();
        if (state != nullptr)
        {
            ensureInitialized(state);

            if (triggerReoptimize)
                state->optimizeEpoch += 1;
            if (triggerAutoFix)
                state->autoFixEpoch += 1;

            outEpoch = state->optimizeEpoch;
            outAutoFixEpoch = state->autoFixEpoch;

            // Read Master Conductor + Reference state
            outMaster.masterActive = (state->masterHeartbeatMs > 0 && (nowMs - state->masterHeartbeatMs) < kStaleTimeoutMs);
            outMaster.analysisPeakEpoch = state->analysisPeakEpoch;
            outMaster.globalGenre = state->globalGenre;
            outMaster.globalSpread = state->globalSpread;
            outMaster.globalUnmask = state->globalUnmask;
            outMaster.globalSidechain = state->globalSidechain;
            outMaster.mixRecallEpoch = state->mixRecallEpoch;
            outMaster.recallPolish = state->recallPolish;
            outMaster.recallDepth = state->recallDepth;
            outMaster.recallWidth = state->recallWidth;
            outMaster.recallDeHarsh = state->recallDeHarsh;
            outMaster.recallOtt = state->recallOtt;
            outMaster.directiveEpoch = state->directiveEpoch;
            outMaster.undoEpoch = state->undoEpoch;
            outMaster.redoEpoch = state->redoEpoch;
            outMaster.historyEpoch = state->historyEpoch;
            outMaster.historyRedo = state->historyRedo != 0;
            outMaster.proposalHistoryEpoch = state->proposalHistoryEpoch;
            outMaster.proposalHistoryDirectiveEpoch = state->proposalHistoryDirectiveEpoch;
            outMaster.proposalHistoryRedo = state->proposalHistoryRedo != 0;
            outMaster.proposalHistoryTargeted = false;
            for (const auto& receipt : state->proposalHistoryReceipts)
                if (receipt.targetInstanceId == self.instanceId && receipt.result == ProposalHistoryReceipt::Pending)
                {
                    outMaster.proposalHistoryTargeted = true;
                    break;
                }
            outMaster.sectionTimelineEpoch = state->sectionTimelineEpoch;
            outMaster.sectionTimeline = state->sectionTimeline;
            outMaster.historyTargeted = false;
            for (const auto& receipt : state->historyReceipts)
                if (receipt.targetInstanceId == self.instanceId)
                {
                    outMaster.historyTargeted = true;
                    break;
                }
            outMaster.autoMixAbEpoch = state->autoMixAbEpoch;
            outMaster.autoMixAbShowPre = (state->autoMixAbShowPre != 0);
            outMaster.myDirective = SharedTrackDirective{};
            for (int i = 0; i < kMaxMixTracks; ++i)
            {
                if (state->directives[i].valid != 0 && state->directives[i].targetInstanceId == self.instanceId)
                {
                    outMaster.myDirective = state->directives[i];
                    break;
                }
            }
            outMaster.myRemoteCmd = RemoteTrackCommand{};
            for (int i = 0; i < kMaxMixTracks; ++i)
            {
                if (state->remoteCommands[i].valid != 0 && state->remoteCommands[i].targetInstanceId == self.instanceId)
                {
                    outMaster.myRemoteCmd = state->remoteCommands[i];
                    break;
                }
            }
            outMaster.refLoaded = (state->refLoaded != 0);
            outMaster.refName = std::string(state->refName, strnlen(state->refName, sizeof(state->refName)));
            for (int b = 0; b < kNumFreqBands; ++b)
                outMaster.refBands[static_cast<size_t>(b)] = state->refBands[b];
            for (int b24 = 0; b24 < kNumBands24; ++b24)
                outMaster.refBands24[static_cast<size_t>(b24)] = state->refBands24[b24];
            outMaster.refStereoWidth = state->refStereoWidth;
            outMaster.refLufs = state->refLufs;
            outMaster.refPlr = state->refPlr;
            outMaster.globalStudioVibe = state->globalStudioVibe;
            outMaster.globalStudioRoom = state->globalStudioRoom;

            int selfIdx = -1;
            int freeIdx = -1;
            for (int i = 0; i < kMaxMixTracks; ++i)
            {
                auto& s = state->slots[i];
                if (s.instanceId == self.instanceId && self.instanceId != 0)
                {
                    selfIdx = i;
                    break;
                }
                if (freeIdx < 0 && (s.instanceId == 0 || (nowMs - s.lastHeartbeatMs) > kStaleTimeoutMs))
                {
                    freeIdx = i;
                }
            }

            const int writeIdx = (selfIdx >= 0) ? selfIdx : freeIdx;
            if (writeIdx >= 0 && self.instanceId != 0)
            {
                auto& s = state->slots[writeIdx];
                if (selfIdx < 0 && s.instanceId != 0 && s.instanceId != self.instanceId)
                    clearInstanceRemoteCommands(state, s.instanceId);
                s.instanceId = self.instanceId;
                s.lastHeartbeatMs = nowMs;
                std::memset(s.trackName, 0, sizeof(s.trackName));
                const size_t copyLen = std::min(self.trackName.size(), sizeof(s.trackName) - 1);
                if (copyLen > 0)
                    std::memcpy(s.trackName, self.trackName.data(), copyLen);
                for (int b = 0; b < kNumFreqBands; ++b)
                    s.bandEnergies[b] = self.bandEnergies[static_cast<size_t>(b)];
                for (int b = 0; b < kNumBands24; ++b)
                    s.bands24[b] = self.bands24[static_cast<size_t>(b)];
                s.rmsLinear = self.rmsLinear;
                s.rmsDb = self.rmsDb;
                s.centroidNorm = self.centroidNorm;
                s.flatness = self.flatness;
                s.transientRatio = self.transientRatio;
                s.stereoCorrelation = self.stereoCorrelation;
                for (int k = 0; k < 3; ++k)
                    s.band3Corr[k] = self.band3Corr[static_cast<size_t>(k)];
                s.resonanceFreqHz = self.resonanceFreqHz;
                s.resonanceSeverity = self.resonanceSeverity;
                s.fundamentalHz = self.fundamentalHz;
                s.midiNote = static_cast<int32_t>(self.midiNote);
                s.lowBandPhaseSign = self.lowBandPhaseSign;
                s.shortTermLufs = self.shortTermLufs;
                s.integratedLufs = self.integratedLufs;
                s.loudnessRangeLu = self.loudnessRangeLu;
                s.maxTruePeakDbTp = self.maxTruePeakDbTp;
                s.analysisPeakDbTp = self.analysisPeakDbTp;
                s.analysisPeakEpoch = self.analysisPeakEpoch;
                s.dynamicRangePlr = self.dynamicRangePlr;
                s.spectralTiltDb = self.spectralTiltDb;
                s.detectedRole = static_cast<int32_t>(self.role);
                s.roleConfidence = self.roleConfidence;
                s.currentPan = self.currentPan;
                s.targetPan = self.targetPan;
                s.currentDepth = self.currentDepth;
                s.currentWidth = self.currentWidth;
                s.autoGainDb = self.autoGainDb;
                s.isActive = self.isActive ? 1 : 0;
                s.isLocked = self.isLocked ? 1 : 0;
                s.phaseGuardActive = self.phaseGuardActive ? 1 : 0;
                s.userPriority = static_cast<int8_t>(std::clamp(self.userPriority, 0, 3));
                s.soloActive = self.soloActive ? 1 : 0;
                s.muteActive = self.muteActive ? 1 : 0;
                for (int k = 0; k < 64; ++k)
                    s.kickSubWaveform[k] = self.kickSubWaveform[static_cast<size_t>(k)];
                s.kickWaveSampleRate = self.kickWaveSampleRate;
                s.aiBypassed = self.aiBypassed ? 1 : 0;
                s.operatingMode = static_cast<uint8_t>(std::clamp(self.operatingMode, 0, 2));
                s.consoleFlavor = static_cast<uint8_t>(std::clamp(self.consoleFlavor, 0, 4));
                s.bassMonoEnabled = self.bassMonoEnabled ? 1 : 0;
                s.subOnlySc = self.subOnlySc ? 1 : 0;
                s.phaseInverted = self.phaseInverted ? 1 : 0;
                s.mixPct = self.mixPct;
                s.hpfHz = self.hpfHz;
                s.buildupHpfHz = self.buildupHpfHz;
                s.bassMonoHz = self.bassMonoHz;
                s.phaseDelayMs = self.phaseDelayMs;
                s.sidechainGrDb = self.sidechainGrDb;
                s.compGrDb = self.compGrDb;
                s.surgicalDipDb = self.surgicalDipDb;
                s.surgicalDipHz = self.surgicalDipHz;
                s.mudDipDb = self.mudDipDb;
                s.inputTrimDb = self.inputTrimDb;
                s.deHarshDb = self.deHarshDb;
                s.deEssPct = self.deEssPct;
                for (int k = 0; k < 6; ++k)
                    s.eq6Db[k] = self.eq6Db[static_cast<size_t>(k)];
                s.airLiftDb = self.airLiftDb;
                s.ottPct = self.ottPct;
                s.satPct = self.satPct;
                s.reverbPct = self.reverbPct;
                s.delayPct = self.delayPct;
                s.doublerPct = self.doublerPct;
                s.vocalRiderDb = self.vocalRiderDb;
                s.subBoostPct = self.subBoostPct;
                s.punchPct = self.punchPct;
                s.levelPanOnly = self.levelPanOnly ? 1 : 0;
                s.cleanerPct = self.cleanerPct;
                s.noteClashNotchDb = self.noteClashNotchDb;
                s.noteClashHz = self.noteClashHz;
                s.unmaskMaxCutDb = self.unmaskMaxCutDb;
                s.unmaskMaxCutHz = self.unmaskMaxCutHz;
                s.masterMidCutDb = self.masterMidCutDb;
                s.masterSideAirDb = self.masterSideAirDb;
                s.masterMakeupDb = self.masterMakeupDb;
                s.channelFeaturesMask = self.channelFeaturesMask;
                s.directiveLimitPreset = self.directiveLimitPreset;
                s.directiveExclusions = self.directiveExclusions;
                s.liveTargetPins = self.liveTargetPins;
            }

            for (int i = 0; i < kMaxMixTracks; ++i)
            {
                auto& s = state->slots[i];
                if (s.instanceId == 0)
                    continue;
                if ((nowMs - s.lastHeartbeatMs) > kStaleTimeoutMs)
                {
                    clearInstanceRemoteCommands(state, s.instanceId);
                    s.instanceId = 0;
                    continue;
                }

                MixTrackSnapshot snap;
                snap.instanceId = s.instanceId;
                snap.trackName = std::string(s.trackName, strnlen(s.trackName, sizeof(s.trackName)));
                for (int b = 0; b < kNumFreqBands; ++b)
                    snap.bandEnergies[static_cast<size_t>(b)] = s.bandEnergies[b];
                for (int b = 0; b < kNumBands24; ++b)
                    snap.bands24[static_cast<size_t>(b)] = s.bands24[b];
                snap.rmsLinear = s.rmsLinear;
                snap.rmsDb = s.rmsDb;
                snap.centroidNorm = s.centroidNorm;
                snap.flatness = s.flatness;
                snap.transientRatio = s.transientRatio;
                snap.stereoCorrelation = s.stereoCorrelation;
                for (int k = 0; k < 3; ++k)
                    snap.band3Corr[k] = s.band3Corr[k];
                snap.resonanceFreqHz = s.resonanceFreqHz;
                snap.resonanceSeverity = s.resonanceSeverity;
                snap.fundamentalHz = s.fundamentalHz;
                snap.midiNote = static_cast<int>(s.midiNote);
                snap.lowBandPhaseSign = s.lowBandPhaseSign;
                snap.shortTermLufs = s.shortTermLufs;
                snap.integratedLufs = s.integratedLufs;
                snap.loudnessRangeLu = s.loudnessRangeLu;
                snap.maxTruePeakDbTp = s.maxTruePeakDbTp;
                snap.analysisPeakDbTp = s.analysisPeakDbTp;
                snap.analysisPeakEpoch = s.analysisPeakEpoch;
                snap.dynamicRangePlr = s.dynamicRangePlr;
                snap.spectralTiltDb = s.spectralTiltDb;
                snap.role = static_cast<InstrumentRole>(s.detectedRole);
                snap.roleConfidence = s.roleConfidence;
                snap.currentPan = s.currentPan;
                snap.targetPan = s.targetPan;
                snap.currentDepth = s.currentDepth;
                snap.currentWidth = s.currentWidth;
                snap.autoGainDb = s.autoGainDb;
                snap.isActive = (s.isActive != 0);
                snap.isLocked = (s.isLocked != 0);
                snap.phaseGuardActive = (s.phaseGuardActive != 0);
                snap.userPriority = static_cast<int>(s.userPriority);
                snap.soloActive = (s.soloActive != 0);
                snap.muteActive = (s.muteActive != 0);
                for (int k = 0; k < 64; ++k)
                    snap.kickSubWaveform[static_cast<size_t>(k)] = s.kickSubWaveform[k];
                snap.kickWaveSampleRate = (s.kickWaveSampleRate > 1000.0f) ? s.kickWaveSampleRate : 11025.0f;
                snap.aiBypassed = (s.aiBypassed != 0);
                snap.operatingMode = static_cast<int>(s.operatingMode);
                snap.consoleFlavor = static_cast<int>(s.consoleFlavor);
                snap.bassMonoEnabled = (s.bassMonoEnabled != 0);
                snap.subOnlySc = (s.subOnlySc != 0);
                snap.phaseInverted = (s.phaseInverted != 0);
                snap.mixPct = s.mixPct;
                snap.hpfHz = s.hpfHz;
                snap.buildupHpfHz = s.buildupHpfHz;
                snap.bassMonoHz = s.bassMonoHz;
                snap.phaseDelayMs = s.phaseDelayMs;
                snap.sidechainGrDb = s.sidechainGrDb;
                snap.compGrDb = s.compGrDb;
                snap.surgicalDipDb = s.surgicalDipDb;
                snap.surgicalDipHz = s.surgicalDipHz;
                snap.mudDipDb = s.mudDipDb;
                snap.inputTrimDb = s.inputTrimDb;
                snap.deHarshDb = s.deHarshDb;
                snap.deEssPct = s.deEssPct;
                for (int k = 0; k < 6; ++k)
                    snap.eq6Db[static_cast<size_t>(k)] = s.eq6Db[k];
                snap.airLiftDb = s.airLiftDb;
                snap.ottPct = s.ottPct;
                snap.satPct = s.satPct;
                snap.reverbPct = s.reverbPct;
                snap.delayPct = s.delayPct;
                snap.doublerPct = s.doublerPct;
                snap.vocalRiderDb = s.vocalRiderDb;
                snap.subBoostPct = s.subBoostPct;
                snap.punchPct = s.punchPct;
                snap.levelPanOnly = (s.levelPanOnly != 0);
                snap.cleanerPct = s.cleanerPct;
                snap.noteClashNotchDb = s.noteClashNotchDb;
                snap.noteClashHz = s.noteClashHz;
                snap.unmaskMaxCutDb = s.unmaskMaxCutDb;
                snap.unmaskMaxCutHz = s.unmaskMaxCutHz;
                snap.masterMidCutDb = s.masterMidCutDb;
                snap.masterSideAirDb = s.masterSideAirDb;
                snap.masterMakeupDb = s.masterMakeupDb;
                snap.channelFeaturesMask = s.channelFeaturesMask;
                snap.directiveLimitPreset = s.directiveLimitPreset;
                snap.directiveExclusions = s.directiveExclusions;
                snap.liveTargetPins = s.liveTargetPins;
                snapshot.push_back(std::move(snap));
            }
        }
        unlockBus();
        if (outSuccess != nullptr)
            *outSuccess = true;

        return snapshot;
    }

    void unregisterInstance(uint64_t instanceId)
    {
        if (instanceId == 0)
            return;

        if (!lockBus())
            return;
        SharedMixBusState* state = getStatePtr();
        if (state != nullptr && state->magic == kMagic)
        {
            for (int i = 0; i < kMaxMixTracks; ++i)
            {
                if (state->slots[i].instanceId == instanceId)
                {
                    state->slots[i].instanceId = 0;
                    break;
                }
            }
            clearInstanceRemoteCommands(state, instanceId);
            for (int b = 0; b < kNumBands24; ++b)
            {
                if (state->liveSpecOwnerId[b].load(std::memory_order_relaxed) == instanceId)
                {
                    state->liveSpecOwnerId[b].store(0, std::memory_order_relaxed);
                    state->liveSpecOwnerPri[b].store(0, std::memory_order_relaxed);
                    state->liveSpecEnv[b].store(0.0f, std::memory_order_relaxed);
                    state->liveSpecTimeMs[b].store(0, std::memory_order_relaxed);
                }
            }
        }
        unlockBus();
    }

private:
    static void clearInstanceRemoteCommands(SharedMixBusState* state, uint64_t goneId) noexcept
    {
        if (state == nullptr || goneId == 0)
            return;
        for (int k = 0; k < kMaxMixTracks; ++k)
        {
            if (state->remoteCommands[k].targetInstanceId == goneId)
            {
                state->remoteCommands[k].valid = 0;
                state->remoteCommands[k].targetInstanceId = 0;
            }
        }
    }

    static void ensureInitialized(SharedMixBusState* state) noexcept
    {
        if (state->magic != kMagic || state->version != kVersion)
        {
            std::memset(state, 0, sizeof(SharedMixBusState));
            state->magic = kMagic;
            state->version = kVersion;
            state->optimizeEpoch = 1;
            state->globalSpread = 0.85f;
            state->globalUnmask = 0.55f;
            state->globalSidechain = 0.40f;
        }
    }

    static int64_t currentEpochMs() noexcept
    {
        using namespace std::chrono;
        return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
    }

    static SharedMixBusState& fallbackState()
    {
        static SharedMixBusState s;
        return s;
    }

    static std::mutex& fallbackMutex()
    {
        static std::mutex m;
        return m;
    }

    void initSharedMemory(uint32_t customScopePid = 0)
    {
#if defined(_WIN32)
        const uint32_t scopePid = (customScopePid != 0) ? customScopePid : static_cast<uint32_t>(GetCurrentProcessId());
        activeScopePid = scopePid;
        const std::string pidSuffix = "_PID_" + std::to_string(scopePid);
#if defined(SMARTASS_DEMO_VERSION) && SMARTASS_DEMO_VERSION
        const std::string mutexName = "Local\\AIAutoPanVST_Demo_MixBus_Mutex_v45" + pidSuffix;
        const std::string mapName   = "Local\\AIAutoPanVST_Demo_MixBus_v45" + pidSuffix;
        const std::string poisonName = "Local\\AIAutoPanVST_Demo_MixBus_Poison_v45" + pidSuffix;
#else
        const std::string mutexName = "Local\\AIAutoPanVST_MixBus_Mutex_v45" + pidSuffix;
        const std::string mapName   = "Local\\AIAutoPanVST_MixBus_v45" + pidSuffix;
        const std::string poisonName = "Local\\AIAutoPanVST_MixBus_Poison_v45" + pidSuffix;
#endif
        poisonHandle = CreateEventA(nullptr, TRUE, FALSE, poisonName.c_str());
        mutexHandle = CreateMutexA(nullptr, FALSE, mutexName.c_str());
        mapHandle = CreateFileMappingA(
            INVALID_HANDLE_VALUE,
            nullptr,
            PAGE_READWRITE,
            0,
            static_cast<DWORD>(sizeof(SharedMixBusState)),
            mapName.c_str());

        if (mapHandle != nullptr)
        {
            mappedView = static_cast<SharedMixBusState*>(
                MapViewOfFile(mapHandle, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(SharedMixBusState)));
        }
#endif
        if (!lockBus())
            return;
        SharedMixBusState* st = getStatePtr();
        if (st != nullptr)
            ensureInitialized(st);
        unlockBus();
    }

    void shutdownSharedMemory()
    {
#if defined(_WIN32)
        if (mappedView != nullptr)
        {
            UnmapViewOfFile(mappedView);
            mappedView = nullptr;
        }
        if (mapHandle != nullptr)
        {
            CloseHandle(mapHandle);
            mapHandle = nullptr;
        }
        if (mutexHandle != nullptr)
        {
            CloseHandle(mutexHandle);
            mutexHandle = nullptr;
        }
        if (poisonHandle != nullptr)
        {
            CloseHandle(poisonHandle);
            poisonHandle = nullptr;
        }
#endif
    }

    bool lockBus()
    {
#if defined(_WIN32)
        if (mutexHandle != nullptr && mappedView != nullptr && poisonHandle != nullptr)
        {
            const auto result = WaitForSingleObject(mutexHandle, 15);
            if (result == WAIT_OBJECT_0)
            {
                if (WaitForSingleObject(poisonHandle, 0) == WAIT_TIMEOUT)
                    return true;
                ReleaseMutex(mutexHandle);
            }
            else if (result == WAIT_ABANDONED)
            {
                SetEvent(poisonHandle);
                ReleaseMutex(mutexHandle);
            }
            lockIssue.store(true, std::memory_order_relaxed);
            return false;
        }
        lockIssue.store(true, std::memory_order_relaxed);
        return false;
#else
        fallbackMutex().lock();
        return true;
#endif
    }

    std::atomic<bool> lockIssue { false };

    void unlockBus()
    {
#if defined(_WIN32)
        if (mutexHandle != nullptr)
        {
            ReleaseMutex(mutexHandle);
            return;
        }
#endif
        fallbackMutex().unlock();
    }

    SharedMixBusState* getStatePtr() noexcept
    {
#if defined(_WIN32)
        if (mappedView != nullptr)
            return mappedView;
#endif
        return &fallbackState();
    }

    const SharedMixBusState* getStatePtr() const noexcept
    {
#if defined(_WIN32)
        if (mappedView != nullptr)
            return mappedView;
#endif
        return &fallbackState();
    }

#if defined(_WIN32)
    HANDLE mutexHandle = nullptr;
    HANDLE poisonHandle = nullptr;
    HANDLE mapHandle = nullptr;
    SharedMixBusState* mappedView = nullptr;
    uint32_t activeScopePid = 0;
#endif
};

} // namespace aiautopan
