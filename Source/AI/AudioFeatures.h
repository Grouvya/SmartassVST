#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>

namespace aiautopan
{

constexpr int kNumFreqBands = 8;
constexpr int kMaxMixTracks = 100;

enum class InstrumentRole : int
{
    Sub808 = 0,
    Kick = 1,
    BassReese = 2,
    VocalLead = 3,
    SnareClap = 4,
    PluckArp = 5,
    SupersawChords = 6,
    HiHatPerc = 7,
    PadFXRiser = 8,
    PianoKeys = 9,
    Guitar = 10,
    StringsBrass = 11,
    DrumLoop = 12,
    DrumBus = 13,
    BassBus = 14,
    SynthBus = 15,
    VocalBus = 16,
    FXBus = 17,
    MasterBus = 18,
    AcousticGuitar = 19,
    ElectricBass = 20,
    BackingVocals = 21,
    LeadSynth = 22,
    Percussion = 23,
    BrassHorns = 24,
    ChoirEnsemble = 25,
    OrganRhodes = 26,
    ElectricGuitar = 27,
    StringsSolo = 28,
    Toms808Tom = 29,
    SubBassSynth = 30,
    CymbalsCrash = 31,
    FluteWoodwinds = 32,
    HarpPlucked = 33,
    FoleyAmbience = 34,
    ArpSequence = 35,
    BackgroundNoise = 36,
    Count = 37
};

enum class MixSection : int
{
    Idle = 0,
    Breakdown = 1,
    Buildup = 2,
    Drop = 3
};

inline const char* getMixSectionName(MixSection s) noexcept
{
    switch (s)
    {
        case MixSection::Breakdown: return "BREAKDOWN";
        case MixSection::Buildup:   return "BUILDUP";
        case MixSection::Drop:      return "DROP";
        default:                    return "IDLE";
    }
}

enum class LoudnessTarget : int
{
    ClubPA = 0,      // -7.0 LUFS
    SoundCloud = 1,  // -11.0 LUFS
    Streaming = 2,   // -14.0 LUFS
    OnlineVideo = 3, // -16.0 LUFS; general web-video starting point
    Broadcast = 4,   // -23.0 LUFS; EBU R128 / ITU-R BS.1770 broadcast
    VinylMaster = 5, // -9.0 LUFS; vinyl-safe master with tight low-end mono
    Count = 6
};

inline const char* getMixIntentName(int intent) noexcept
{
    switch (intent)
    {
        case 1: return "More Energy";
        case 2: return "Warmer";
        case 3: return "Cleaner";
        case 4: return "Wider";
        case 5: return "Radio-Ready";
        default: return "Balanced";
    }
}

enum class TranslationMonitor : int
{
    StudioFlat = 0,
    ClubPA = 1,
    PhoneSpeaker = 2,
    CarStereo = 3,
    Earbuds = 4,
    Count = 5
};

enum class StemGroup : int
{
    Drums = 0,
    Bass = 1,
    Synths = 2,
    Vocals = 3,
    FX = 4,
    Master = 5,
    Count = 6
};

inline const char* getStemGroupName(StemGroup g) noexcept
{
    switch (g)
    {
        case StemGroup::Drums:  return "DRUMS";
        case StemGroup::Bass:   return "BASS";
        case StemGroup::Synths: return "SYNTH";
        case StemGroup::Vocals: return "VOCAL";
        case StemGroup::FX:     return "FX";
        case StemGroup::Master: return "MSTR";
        default:                return "SYNTH";
    }
}

enum class LimiterCharacter : int
{
    Punch = 0,
    Transparent = 1,
    ClubClip = 2,
    Count = 3
};

enum class GroovePumpMode : int
{
    Off = 0,
    Club1_4 = 1,
    Offbeat1_8 = 2,
    TranceGate = 3,
    Count = 4
};

enum class StudioConsoleFlavor : int
{
    AutoAI = 0,
    SSLPunch = 1,
    NeveWarm = 2,
    StuderTape = 3,
    CleanModern = 4,
    Count = 5
};

inline const char* getStudioFlavorName(StudioConsoleFlavor f) noexcept
{
    switch (f)
    {
        case StudioConsoleFlavor::SSLPunch:    return "SSL 4000G";
        case StudioConsoleFlavor::NeveWarm:    return "NEVE 1073";
        case StudioConsoleFlavor::StuderTape:  return "STUDER TAPE";
        case StudioConsoleFlavor::CleanModern: return "CLEAN MODERN";
        default:                               return "STUDIO AUTO";
    }
}

enum class StudioVibe : int
{
    BalancedStudio = 0,
    FestivalPunch = 1,
    RadioVocal = 2,
    WarmAnalog = 3,
    WideDreamy = 4,
    Count = 5
};

inline const char* getStudioVibeName(StudioVibe v) noexcept
{
    switch (v)
    {
        case StudioVibe::FestivalPunch: return "Festival Punch";
        case StudioVibe::RadioVocal:    return "Radio Vocal";
        case StudioVibe::WarmAnalog:    return "Warm Analog";
        case StudioVibe::WideDreamy:    return "Wide & Dreamy";
        default:                        return "Balanced Studio";
    }
}

inline float getLoudnessTargetLufs(LoudnessTarget t) noexcept
{
    switch (t)
    {
        case LoudnessTarget::ClubPA:      return -7.0f;
        case LoudnessTarget::SoundCloud:  return -11.0f;
        case LoudnessTarget::Streaming:   return -14.0f;
        case LoudnessTarget::OnlineVideo: return -16.0f;
        case LoudnessTarget::Broadcast:   return -23.0f;
        case LoudnessTarget::VinylMaster: return -9.0f;
        default:                          return -11.0f;
    }
}

inline float getLoudnessTargetTruePeakDbTp(LoudnessTarget t) noexcept
{
    switch (t)
    {
        case LoudnessTarget::ClubPA:      return -0.8f;
        case LoudnessTarget::SoundCloud:  return -1.0f;
        case LoudnessTarget::Streaming:   return -1.0f;
        case LoudnessTarget::OnlineVideo: return -1.0f;
        case LoudnessTarget::Broadcast:   return -1.0f;
        case LoudnessTarget::VinylMaster: return -1.0f;
        default:                          return -1.0f;
    }
}

inline std::string midiNoteToName(int midiNote)
{
    if (midiNote < 0 || midiNote > 127)
        return "--";
    static constexpr const char* kNames[12] = {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
    };
    const int pc = midiNote % 12;
    const int oct = (midiNote / 12) - 1;
    return std::string(kNames[pc]) + std::to_string(oct);
}

enum class GenreProfile : int
{
    TechnoHouse = 0,
    MelodicEDM = 1,
    DnBDubstepTrap = 2,
    SynthwaveAmbient = 3,
    PopRnBVocal = 4,
    HipHop808Drill = 5,
    RockIndieLive = 6,
    CinematicOrchestral = 7,
    Count = 8
};

struct GenreSettings
{
    const char* name;
    float spreadBias;
    float centerLockBias;
    float defaultBassMonoHz;
    float unmaskBias;
    float sidechainBias;
    float depthBias;
    float widthBias;
    float motionBias;
};

inline constexpr std::array<GenreSettings, static_cast<size_t>(GenreProfile::Count)> kGenreSettings = {{
    { "Techno / House",         0.92f, 1.15f, 150.0f, 1.00f, 1.05f, 0.80f, 0.95f, 0.85f },
    { "Melodic EDM / Trance",   1.08f, 1.00f, 135.0f, 1.10f, 1.15f, 1.15f, 1.18f, 1.10f },
    { "DnB / Dubstep / Trap",   0.96f, 1.25f, 145.0f, 1.25f, 1.30f, 0.75f, 1.05f, 0.80f },
    { "Synthwave / Ambient",    1.12f, 0.85f, 110.0f, 0.85f, 0.65f, 1.35f, 1.25f, 1.25f },
    { "Pop / R&B / Vocal",      1.02f, 1.10f, 125.0f, 1.18f, 0.78f, 0.92f, 1.12f, 0.45f },
    { "Hip-Hop / 808 / Drill",  0.94f, 1.28f, 140.0f, 1.22f, 1.12f, 0.72f, 1.04f, 0.35f },
    { "Rock / Indie / Live",    1.06f, 0.96f, 105.0f, 1.05f, 0.55f, 0.88f, 1.15f, 0.20f },
    { "Cinematic / Orchestral", 1.16f, 0.82f,  95.0f, 0.92f, 0.45f, 1.42f, 1.30f, 0.55f }
}};

inline const GenreSettings& getGenreSettings(GenreProfile g) noexcept
{
    auto idx = static_cast<int>(g);
    if (idx < 0 || idx >= static_cast<int>(GenreProfile::Count))
        idx = 0;
    return kGenreSettings[static_cast<size_t>(idx)];
}

struct RoleProfile
{
    const char* name;
    const char* shortName;
    float centerAnchor;
    float maxPan;
    float motionScale;
    int priority;
    float targetWidth;
    float targetDepth;
    float targetRelDb;
    float kickDuckScale;
    float leadDuckScale;
    float transientBias;
    float saturationStyle;
    float delayScale;     // AI Ducking Delay allowance [0..1]
    float tightenScale;   // AI Surgical Expander / Tail Tightener allowance [0..1]
    float deEssScale;     // AI Smart De-Esser allowance [0..1]
    float ottScale;       // AI 3-Band OTT Multiband Dynamics allowance [0..1]
    float reverbScale;    // AI Ducking Hall Reverb allowance [0..1]
    float defaultHpfHz;   // AI Dynamic High-Pass rumble floor (Hz)
    float highWidthBoost; // Extra airy high-band (>2.5kHz) M/S width multiplier
    StemGroup stemGroup;  // Logical stem family
    uint32_t argbColor;
};

inline constexpr std::array<RoleProfile, static_cast<size_t>(InstrumentRole::Count)> kRoleProfiles = {{
    // Name                 Short   Anchor MaxPan Mot   Pri  Width Depth RelDb  KickDk LeadDk Tran   Sat   Dly   Tight DeEss OTT   Verb  HPF    HiW   Stem              Color
    { "Sub / 808",         "SUB",   0.99f, 0.03f, 0.00f,  9, 0.15f, 0.00f, -1.0f, 0.85f, 0.00f,  0.15f, 0.0f, 0.00f, 0.35f, 0.00f, 0.35f, 0.00f,  26.0f, 0.40f, StemGroup::Bass,   0xFFFF4D6Du },
    { "Kick",              "KICK",  0.99f, 0.03f, 0.00f, 10, 0.15f, 0.00f,  0.0f, 0.00f, 0.00f,  0.85f, 1.0f, 0.00f, 0.85f, 0.00f, 0.25f, 0.00f,  28.0f, 0.50f, StemGroup::Drums,  0xFFFF7A3Du },
    { "Bass / Reese",      "BASS",  0.74f, 0.24f, 0.12f,  6, 0.85f, 0.14f, -3.0f, 0.78f, 0.18f,  0.20f, 0.0f, 0.05f, 0.40f, 0.10f, 0.75f, 0.05f,  34.0f, 1.15f, StemGroup::Bass,   0xFFFB923Cu },
    { "Vocal / Lead",      "LEAD",  0.86f, 0.18f, 0.15f,  9, 0.78f, 0.05f, -1.0f, 0.10f, 0.00f,  0.25f, 2.0f, 0.85f, 0.25f, 0.95f, 0.85f, 0.85f,  95.0f, 1.25f, StemGroup::Vocals, 0xFFFACC15u },
    { "Snare / Clap",      "CLAP",  0.64f, 0.30f, 0.18f,  7, 0.90f, 0.12f, -2.0f, 0.00f, 0.05f,  0.75f, 1.0f, 0.55f, 0.90f, 0.30f, 0.65f, 0.65f, 110.0f, 1.20f, StemGroup::Drums,  0xFF10B981u },
    { "Pluck / Arp",       "ARP",   0.10f, 0.92f, 0.90f,  5, 1.15f, 0.30f, -5.5f, 0.45f, 0.45f,  0.60f, 2.0f, 0.95f, 0.75f, 0.35f, 0.75f, 0.70f, 130.0f, 1.28f, StemGroup::Synths, 0xFF22D3EEu },
    { "Supersaw / Chords", "CHORD", 0.15f, 0.86f, 0.55f,  4, 1.35f, 0.42f, -4.5f, 0.75f, 0.60f, -0.35f, 1.0f, 0.25f, 0.20f, 0.45f, 1.00f, 0.60f, 120.0f, 1.32f, StemGroup::Synths, 0xFF818CF8u },
    { "Hi-Hat / Perc",     "HAT",   0.08f, 0.94f, 0.78f,  3, 1.22f, 0.34f, -7.5f, 0.20f, 0.15f, -0.25f, 2.0f, 0.30f, 0.80f, 0.90f, 0.50f, 0.25f, 240.0f, 1.35f, StemGroup::Drums,  0xFFE879F9u },
    { "Pad / FX / Riser",  "FX",    0.16f, 0.88f, 1.00f,  2, 1.48f, 0.78f, -8.5f, 0.80f, 0.70f, -0.50f, 2.0f, 0.45f, 0.00f, 0.30f, 0.70f, 0.95f, 110.0f, 1.35f, StemGroup::FX,     0xFF2DD4BFu },
    { "Piano / Keys",      "PIANO", 0.24f, 0.72f, 0.30f,  6, 1.18f, 0.26f, -4.5f, 0.35f, 0.50f,  0.25f, 1.0f, 0.40f, 0.15f, 0.25f, 0.55f, 0.72f,  75.0f, 1.22f, StemGroup::Synths, 0xFFFDE047u },
    { "Guitar (Elec/Acou)","GTR",   0.18f, 0.82f, 0.35f,  6, 1.24f, 0.22f, -4.0f, 0.35f, 0.55f,  0.40f, 1.0f, 0.50f, 0.35f, 0.40f, 0.65f, 0.55f,  95.0f, 1.24f, StemGroup::Synths, 0xFFFB923Cu },
    { "Strings / Brass",   "STRG",  0.14f, 0.85f, 0.45f,  4, 1.38f, 0.48f, -6.0f, 0.45f, 0.65f, -0.25f, 1.0f, 0.25f, 0.05f, 0.30f, 0.50f, 0.88f, 110.0f, 1.32f, StemGroup::FX,     0xFFC084FCu },
    { "Drum Loop (Full)",  "DRML",  0.78f, 0.08f, 0.00f,  9, 1.04f, 0.04f, +0.5f, 0.00f, 0.00f,  0.55f, 1.0f, 0.05f, 0.45f, 0.20f, 0.45f, 0.15f,  28.0f, 1.18f, StemGroup::Drums,  0xFFF97316u },
    { "Drum Bus",          "DBUS",  0.88f, 0.06f, 0.00f, 10, 1.02f, 0.02f, +0.5f, 0.00f, 0.00f,  0.40f, 1.0f, 0.00f, 0.25f, 0.15f, 0.35f, 0.10f,  26.0f, 1.12f, StemGroup::Drums,  0xFFFB923Cu },
    { "Bass Bus",          "BBUS",  0.90f, 0.08f, 0.00f,  9, 0.65f, 0.05f, -1.5f, 0.72f, 0.05f,  0.15f, 0.0f, 0.00f, 0.30f, 0.00f, 0.40f, 0.00f,  28.0f, 0.85f, StemGroup::Bass,   0xFFF43F5Eu },
    { "Synth Bus",         "SBUS",  0.22f, 0.68f, 0.20f,  5, 1.24f, 0.32f, -4.5f, 0.55f, 0.45f,  0.05f, 1.0f, 0.20f, 0.15f, 0.30f, 0.55f, 0.40f, 105.0f, 1.26f, StemGroup::Synths, 0xFF6366F1u },
    { "Vocal Bus",         "VBUS",  0.85f, 0.12f, 0.05f,  9, 0.92f, 0.08f, -0.5f, 0.10f, 0.00f,  0.20f, 2.0f, 0.55f, 0.20f, 0.75f, 0.60f, 0.60f,  90.0f, 1.22f, StemGroup::Vocals, 0xFFEAB308u },
    { "FX Bus",            "XBUS",  0.15f, 0.85f, 0.35f,  2, 1.42f, 0.68f, -7.5f, 0.70f, 0.60f, -0.35f, 2.0f, 0.35f, 0.00f, 0.25f, 0.45f, 0.80f, 115.0f, 1.32f, StemGroup::FX,     0xFF14B8A6u },
    { "Master Bus",        "MSTR",  1.00f, 0.00f, 0.00f, 11, 1.00f, 0.00f,  0.0f, 0.00f, 0.00f,  0.10f, 1.0f, 0.00f, 0.00f, 0.25f, 0.35f, 0.00f,  26.0f, 1.05f, StemGroup::Master, 0xFF38BDF8u },
    { "Acoustic Guitar",   "AGTR",  0.22f, 0.76f, 0.25f,  6, 1.20f, 0.24f, -4.2f, 0.30f, 0.55f,  0.45f, 1.0f, 0.35f, 0.25f, 0.35f, 0.50f, 0.55f,  85.0f, 1.24f, StemGroup::Synths, 0xFFF59E0Bu },
    { "Bass Guitar / Live","EBAS",  0.84f, 0.14f, 0.05f,  8, 0.55f, 0.08f, -2.0f, 0.65f, 0.10f,  0.30f, 0.0f, 0.00f, 0.35f, 0.05f, 0.55f, 0.05f,  35.0f, 0.90f, StemGroup::Bass,   0xFFEA580Cu },
    { "Backing Vocals",    "BVOC",  0.20f, 0.74f, 0.20f,  5, 1.32f, 0.38f, -5.0f, 0.20f, 0.65f, -0.10f, 2.0f, 0.40f, 0.20f, 0.80f, 0.60f, 0.75f, 115.0f, 1.30f, StemGroup::Vocals, 0xFFFACC15u },
    { "Lead Synth / Solo", "LSYN",  0.58f, 0.42f, 0.35f,  7, 1.12f, 0.16f, -3.0f, 0.35f, 0.35f,  0.40f, 1.0f, 0.55f, 0.35f, 0.35f, 0.65f, 0.50f, 100.0f, 1.25f, StemGroup::Synths, 0xFF38BDF8u },
    { "Percussion / Toms", "PERC",  0.14f, 0.88f, 0.65f,  4, 1.18f, 0.28f, -6.0f, 0.15f, 0.20f,  0.55f, 1.0f, 0.25f, 0.75f, 0.45f, 0.45f, 0.35f, 130.0f, 1.28f, StemGroup::Drums,  0xFFD946EFu },
    { "Brass / Horns",     "BRSS",  0.24f, 0.75f, 0.20f,  6, 1.22f, 0.30f, -4.0f, 0.30f, 0.55f,  0.35f, 1.0f, 0.30f, 0.20f, 0.30f, 0.55f, 0.65f, 110.0f, 1.22f, StemGroup::FX,     0xFFFBBF24u },
    { "Choir / Vocal Pad", "CHOR",  0.12f, 0.88f, 0.30f,  3, 1.40f, 0.52f, -6.5f, 0.55f, 0.70f, -0.35f, 2.0f, 0.35f, 0.05f, 0.55f, 0.65f, 0.88f, 120.0f, 1.35f, StemGroup::Vocals, 0xFFA855F7u },
    { "Organ / Rhodes EP", "EPNO",  0.28f, 0.68f, 0.25f,  5, 1.16f, 0.28f, -4.5f, 0.40f, 0.50f,  0.15f, 0.0f, 0.40f, 0.15f, 0.20f, 0.50f, 0.60f,  65.0f, 1.20f, StemGroup::Synths, 0xFF34D399u },
    { "Electric Guitar",   "EGTR",  0.20f, 0.84f, 0.28f,  6, 1.20f, 0.22f, -3.8f, 0.35f, 0.55f,  0.45f, 1.0f, 0.45f, 0.30f, 0.45f, 0.70f, 0.50f,  95.0f, 1.22f, StemGroup::Synths, 0xFFEF4444u },
    { "Solo Strings",      "VSTR",  0.32f, 0.65f, 0.22f,  6, 1.24f, 0.36f, -4.2f, 0.25f, 0.55f, -0.15f, 1.0f, 0.30f, 0.10f, 0.35f, 0.45f, 0.78f,  90.0f, 1.28f, StemGroup::FX,     0xFFC084FCu },
    { "Toms / 808 Tom",    "TOMS",  0.18f, 0.82f, 0.40f,  5, 1.05f, 0.18f, -4.5f, 0.05f, 0.15f,  0.65f, 1.0f, 0.15f, 0.75f, 0.10f, 0.50f, 0.40f,  55.0f, 1.12f, StemGroup::Drums,  0xFFF97316u },
    { "Acid / 303 Bass",   "ACID",  0.65f, 0.32f, 0.20f,  6, 0.88f, 0.16f, -3.2f, 0.70f, 0.25f,  0.45f, 1.0f, 0.20f, 0.45f, 0.30f, 0.65f, 0.15f,  32.0f, 1.10f, StemGroup::Bass,   0xFF84CC16u },
    { "Cymbals / Crash",   "CYMB",  0.08f, 0.92f, 0.45f,  3, 1.38f, 0.48f, -7.8f, 0.20f, 0.25f, -0.20f, 2.0f, 0.20f, 0.25f, 0.85f, 0.40f, 0.60f, 350.0f, 1.38f, StemGroup::Drums,  0xFF38BDF8u },
    { "Flute / Woodwinds", "WOOD",  0.34f, 0.62f, 0.25f,  6, 1.14f, 0.30f, -4.4f, 0.20f, 0.50f,  0.05f, 2.0f, 0.40f, 0.15f, 0.55f, 0.45f, 0.72f, 180.0f, 1.24f, StemGroup::FX,     0xFF2DD4BFu },
    { "Harp / Plucked",    "HARP",  0.16f, 0.84f, 0.55f,  5, 1.26f, 0.42f, -5.2f, 0.35f, 0.55f,  0.50f, 2.0f, 0.65f, 0.30f, 0.35f, 0.50f, 0.82f, 130.0f, 1.30f, StemGroup::Synths, 0xFFFDE047u },
    { "Foley / Ambience",  "FOLY",  0.08f, 0.94f, 0.75f,  2, 1.46f, 0.82f, -9.0f, 0.60f, 0.75f, -0.30f, 2.0f, 0.40f, 0.10f, 0.35f, 0.35f, 0.92f, 160.0f, 1.36f, StemGroup::FX,     0xFF94A3B8u },
    { "Modular Sequence",  "SEQN",  0.12f, 0.90f, 0.85f,  5, 1.18f, 0.28f, -5.0f, 0.50f, 0.45f,  0.60f, 1.0f, 0.75f, 0.75f, 0.35f, 0.70f, 0.45f, 115.0f, 1.28f, StemGroup::Synths, 0xFF06B6D4u },
    { "Background Noise",  "NOIS",  0.10f, 0.90f, 0.45f,  1, 1.44f, 0.85f,-12.0f, 0.65f, 0.80f, -0.45f, 2.0f, 0.15f, 0.00f, 0.65f, 0.20f, 0.55f, 140.0f, 1.35f, StemGroup::FX,     0xFF64748Bu }
}};

inline const RoleProfile& getRoleProfile(InstrumentRole role) noexcept
{
    auto idx = static_cast<int>(role);
    if (idx < 0 || idx >= static_cast<int>(InstrumentRole::Count))
        idx = static_cast<int>(InstrumentRole::PluckArp);
    return kRoleProfiles[static_cast<size_t>(idx)];
}

// v50.0 Canonical 36-Role Group & Family Helpers
inline bool isGroupBusRole(InstrumentRole r) noexcept
{
    return r == InstrumentRole::DrumBus || r == InstrumentRole::BassBus ||
           r == InstrumentRole::SynthBus || r == InstrumentRole::VocalBus ||
           r == InstrumentRole::FXBus;
}

inline InstrumentRole getParentBusForStemGroup(StemGroup g) noexcept
{
    switch (g)
    {
        case StemGroup::Drums:  return InstrumentRole::DrumBus;
        case StemGroup::Bass:   return InstrumentRole::BassBus;
        case StemGroup::Synths: return InstrumentRole::SynthBus;
        case StemGroup::Vocals: return InstrumentRole::VocalBus;
        case StemGroup::FX:     return InstrumentRole::FXBus;
        default:                return InstrumentRole::MasterBus;
    }
}

inline bool isDrumAnchorRole(InstrumentRole r) noexcept
{
    return r == InstrumentRole::Kick || r == InstrumentRole::Sub808 ||
           r == InstrumentRole::DrumLoop || r == InstrumentRole::DrumBus;
}

inline bool isBassFamilyRole(InstrumentRole r) noexcept
{
    return r == InstrumentRole::Sub808 || r == InstrumentRole::BassReese ||
           r == InstrumentRole::ElectricBass || r == InstrumentRole::SubBassSynth ||
           r == InstrumentRole::BassBus || r == InstrumentRole::Kick ||
           r == InstrumentRole::DrumLoop;
}

inline bool isLeadFocusRole(InstrumentRole r) noexcept
{
    return r == InstrumentRole::VocalLead || r == InstrumentRole::VocalBus ||
           r == InstrumentRole::LeadSynth;
}

inline bool isBrightTopRole(InstrumentRole r) noexcept
{
    return r == InstrumentRole::HiHatPerc || r == InstrumentRole::CymbalsCrash ||
           r == InstrumentRole::VocalLead || r == InstrumentRole::VocalBus ||
           r == InstrumentRole::BackingVocals;
}

inline bool isMelodicHeroCandidate(InstrumentRole r) noexcept
{
    return r == InstrumentRole::VocalLead || r == InstrumentRole::LeadSynth ||
           r == InstrumentRole::PluckArp || r == InstrumentRole::SupersawChords ||
           r == InstrumentRole::PianoKeys || r == InstrumentRole::Guitar ||
           r == InstrumentRole::AcousticGuitar || r == InstrumentRole::ElectricGuitar ||
           r == InstrumentRole::BrassHorns || r == InstrumentRole::StringsSolo ||
           r == InstrumentRole::FluteWoodwinds || r == InstrumentRole::OrganRhodes;
}

inline constexpr int kNumBands24 = 24; // 1/3-octave spectral bands (25 Hz .. 16 kHz)
inline constexpr std::array<float, kNumBands24> kBand24CenterHz = {
    25.0f,   31.5f,   39.5f,   50.0f,   63.0f,   79.0f,   100.0f,  126.0f,
    158.0f,  200.0f,  251.0f,  316.0f,  398.0f,  501.0f,  631.0f,  794.0f,
    1000.0f, 1259.0f, 1585.0f, 1995.0f, 2661.0f, 3981.0f, 6683.0f, 11940.0f
};

struct AudioFeatures
{
    std::array<float, kNumFreqBands> bandEnergies = { 0.125f, 0.125f, 0.125f, 0.125f,
                                                      0.125f, 0.125f, 0.125f, 0.125f };
    std::array<float, kNumBands24> bands24 {}; // v28.0: 1/3-octave deep spectral profile
    float rmsLinear = 0.0f;
    float rmsDb = -90.0f;
    float shortTermLufs = -70.0f;    // K-weighted momentary/short-term LUFS
    float integratedLufs = -70.0f;   // v43.0: ITU-R BS.1770-4 dual-gated Integrated LUFS (LUFS-I)
    float loudnessRangeLu = 0.0f;    // v44.0: EBU R128 / Tech 3342 Loudness Range (LRA, 10th..95th percentile LU)
    float truePeakDbTp = -90.0f;     // v43.0: 4x ITU-R BS.1770-4 Inter-Sample True-Peak (dBTP)
    float maxTruePeakDbTp = -90.0f;  // v43.0: Held maximum True-Peak (dBTP)
    float dynamicRangePlr = 12.0f;   // Peak-to-Loudness Ratio (dB)
    float spectralTiltDb = 0.0f;     // v27.0: High (1.2-12kHz) vs Low (80-500Hz) tonal slope (dB)
    float centroidNorm = 0.5f;
    float flatness = 0.2f;
    float transientRatio = 0.2f;
    float stereoCorrelation = 1.0f;
    std::array<float, 3> band3Corr = { 1.0f, 1.0f, 1.0f }; // v52.0: <200Hz, 200-2kHz, >2kHz L/R correlation
    float resonanceFreqHz = 3000.0f;
    float resonanceSeverity = 0.0f;
    float fundamentalHz = 0.0f;      // Dominant pitched fundamental (32..1000 Hz)
    int midiNote = -1;               // Nearest MIDI note (-1 if unpitched)
    float lowBandPhaseSign = 1.0f;   // Low-frequency polarity signature for Kick/Sub alignment
    float lowPulseRatio = 0.0f;      // Peak/mean hop RMS of low-dominant audio over ~1 s (0 = no evidence yet)
    bool isActive = false;
};

struct ClassificationResult
{
    InstrumentRole role = InstrumentRole::PluckArp;
    float confidence = 0.0f;
    float margin = 0.0f; // Winning probability minus the runner-up's; small means the call is a toss-up.
    std::array<float, static_cast<size_t>(InstrumentRole::Count)> probabilities {};

    bool isAmbiguous(float minConfidence = 0.50f, float minMargin = 0.15f) const noexcept
    {
        return confidence < minConfidence || margin < minMargin;
    }
};

struct RoleTasteNudge
{
    float gainDb = 0.0f;         // [-2.0 .. +2.0 dB]
    float widthScale = 1.0f;     // [0.85 .. 1.15]
    float brightnessDb = 0.0f;   // [-1.5 .. +1.5 dB]
    int observationCount = 0;
};

} // namespace aiautopan
