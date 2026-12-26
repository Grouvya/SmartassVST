#pragma once

#include "AudioFeatures.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace aiautopan
{

struct SongKeyConsensus
{
    bool valid = false;
    int rootPitchClass = -1; // 0 = C, 1 = C#, ..., 11 = B
    float confidence = 0.0f; // [0..1]
};

// Aggregates pitch-class votes across all active tonal tracks to estimate the song's
// consensus root key. Bass/Sub and harmonic instruments carry higher voting weight.
template <typename TrackRange>
inline SongKeyConsensus estimateSongKeyConsensus(const TrackRange& tracks) noexcept
{
    std::array<float, 12> votes {};
    float totalWeight = 0.0f;

    for (const auto& t : tracks)
    {
        if (!t.isActive || t.midiNote < 24 || t.midiNote > 108 || !std::isfinite(t.rmsDb) || t.rmsDb <= -48.0f)
            continue;
        float roleWeight = 0.0f;
        switch (t.role)
        {
            case InstrumentRole::Sub808:
            case InstrumentRole::BassReese:
            case InstrumentRole::ElectricBass:
            case InstrumentRole::SubBassSynth:
                roleWeight = 2.4f;
                break;
            case InstrumentRole::PianoKeys:
            case InstrumentRole::OrganRhodes:
            case InstrumentRole::SupersawChords:
            case InstrumentRole::Guitar:
            case InstrumentRole::ElectricGuitar:
            case InstrumentRole::AcousticGuitar:
                roleWeight = 1.6f;
                break;
            case InstrumentRole::VocalLead:
            case InstrumentRole::LeadSynth:
            case InstrumentRole::PluckArp:
            case InstrumentRole::StringsBrass:
                roleWeight = 1.1f;
                break;
            default:
                roleWeight = 0.0f;
                break;
        }
        if (roleWeight <= 0.0f)
            continue;

        const int pc = ((t.midiNote % 12) + 12) % 12;
        const float levelScale = std::clamp((t.rmsDb + 48.0f) / 36.0f, 0.2f, 1.0f);
        const float safeConf = std::isfinite(t.roleConfidence) ? std::clamp(t.roleConfidence, 0.35f, 1.0f) : 0.5f;
        const float w = roleWeight * levelScale * safeConf;
        votes[static_cast<size_t>(pc)] += w;
        // Fifth (pc - 7) reinforces the tonic gently
        votes[static_cast<size_t>((pc + 5) % 12)] += w * 0.22f;
        totalWeight += w;
    }

    SongKeyConsensus out;
    if (totalWeight < 1.2f)
        return out;

    int bestPc = 0;
    float bestVote = 0.0f;
    float secondVote = 0.0f;
    for (int pc = 0; pc < 12; ++pc)
    {
        const float v = votes[static_cast<size_t>(pc)];
        if (v > bestVote)
        {
            secondVote = bestVote;
            bestVote = v;
            bestPc = pc;
        }
        else if (v > secondVote)
        {
            secondVote = v;
        }
    }

    const float dominance = (bestVote > 1e-5f) ? std::clamp((bestVote - secondVote) / bestVote, 0.0f, 1.0f) : 0.0f;
    const float share = std::clamp(bestVote / std::max(1e-5f, totalWeight), 0.0f, 1.0f);
    out.confidence = std::clamp(0.55f * share + 0.45f * dominance, 0.0f, 1.0f);
    if (out.confidence >= 0.32f)
    {
        out.valid = true;
        out.rootPitchClass = bestPc;
    }
    return out;
}

// Returns true if freqHz lies within +/-3.5% of the consensus key's tonic or fifth
// across audible musical octaves, so resonance dipping preserves core musical tones.
inline bool isHarmonicProtectedHz(float freqHz, const SongKeyConsensus& key) noexcept
{
    if (!key.valid || key.rootPitchClass < 0 || !std::isfinite(freqHz) || freqHz < 35.0f || freqHz > 4200.0f)
        return false;
    const float midiFloat = 69.0f + 12.0f * std::log2(freqHz / 440.0f);
    const int nearestMidi = static_cast<int>(std::llround(midiFloat));
    const float semitoneErr = std::abs(midiFloat - static_cast<float>(nearestMidi));
    if (semitoneErr > 0.55f)
        return false;
    const int pc = ((nearestMidi % 12) + 12) % 12;
    const int interval = (pc - key.rootPitchClass + 12) % 12;
    return (interval == 0 || interval == 7); // Tonic (octave) or Perfect Fifth
}

inline std::string formatSongKeyAndTempoSummary(const SongKeyConsensus& key, float bpm)
{
    static constexpr const char* kPitchNames[12] = {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
    };
    const std::string keyStr = (key.valid && key.rootPitchClass >= 0 && key.rootPitchClass < 12)
        ? std::string(kPitchNames[key.rootPitchClass])
        : std::string("--");
    const int roundedBpm = (std::isfinite(bpm) && bpm >= 40.0f && bpm <= 240.0f)
        ? static_cast<int>(std::llround(bpm))
        : 0;
    return "Key: " + keyStr + " | BPM: " + (roundedBpm > 0 ? std::to_string(roundedBpm) : std::string("--"));
}

} // namespace aiautopan
