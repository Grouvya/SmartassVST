#pragma once

#include "AudioFeatures.h"
#include <juce_core/juce_core.h>
#include <algorithm>
#include <array>
#include <cmath>

namespace aiautopan
{

struct GenreTasteNudge
{
    float vocalBalanceDb = 0.0f; // [-1.5 .. +1.5 dB]
    float bassWeightDb = 0.0f;   // [-1.5 .. +1.5 dB]
    float brightnessDb = 0.0f;   // [-1.5 .. +1.5 dB]
    float widthScale = 1.0f;     // [0.90 .. 1.10]
    int observationCount = 0;
};

// Lightweight 100% offline local store for cross-session user mix taste preferences per genre & role.
// Bounded strictly to gentle nudges so it personalizes proposals without violating safety limits.
class PersonalMixTasteStore
{
public:
    static constexpr int kGenreCount = static_cast<int>(GenreProfile::Count);
    static constexpr int kRoleCount = static_cast<int>(InstrumentRole::Count);

    void recordPreference(GenreProfile genre,
                          float vocalDeltaDb,
                          float bassDeltaDb,
                          float brightDeltaDb,
                          float widthRatio) noexcept
    {
        const int idx = std::clamp(static_cast<int>(genre), 0, kGenreCount - 1);
        auto& g = genres[static_cast<size_t>(idx)];
        constexpr float alpha = 0.20f;
        if (std::isfinite(vocalDeltaDb))
            g.vocalBalanceDb = std::clamp(g.vocalBalanceDb + alpha * std::clamp(vocalDeltaDb, -1.5f, 1.5f), -1.5f, 1.5f);
        if (std::isfinite(bassDeltaDb))
            g.bassWeightDb = std::clamp(g.bassWeightDb + alpha * std::clamp(bassDeltaDb, -1.5f, 1.5f), -1.5f, 1.5f);
        if (std::isfinite(brightDeltaDb))
            g.brightnessDb = std::clamp(g.brightnessDb + alpha * std::clamp(brightDeltaDb, -1.5f, 1.5f), -1.5f, 1.5f);
        if (std::isfinite(widthRatio) && widthRatio > 0.5f && widthRatio < 1.5f)
            g.widthScale = std::clamp(g.widthScale + alpha * (widthRatio - g.widthScale), 0.90f, 1.10f);
        ++g.observationCount;
    }

    GenreTasteNudge getNudge(GenreProfile genre) const noexcept
    {
        const int idx = std::clamp(static_cast<int>(genre), 0, kGenreCount - 1);
        const auto& g = genres[static_cast<size_t>(idx)];
        if (g.observationCount < 2)
            return {};
        return g;
    }

    struct AbCalibrationPair
    {
        GenreTasteNudge warmA { 0.35f, 0.85f, -0.65f, 0.96f, 1 };
        GenreTasteNudge brightB { 0.65f, -0.25f, 0.85f, 1.06f, 1 };
    };

    static AbCalibrationPair getAbCalibrationPair() noexcept { return {}; }

    /** Records an interactive A/B taste choice, updates PersonalMixTasteStore, saves it, and appends CSV feedback. */
    bool recordAbCalibrationChoice(GenreProfile genre,
                                   bool choseWarmA,
                                   const std::array<float, 36>& mixFeatures,
                                   const std::array<float, 8>& baseTargets,
                                   const juce::File& tasteFile = defaultFile(),
                                   const juce::File& csvFile = defaultFeedbackCsvFile())
    {
        const auto pair = getAbCalibrationPair();
        const auto& win = choseWarmA ? pair.warmA : pair.brightB;
        recordPreference(genre, win.vocalBalanceDb, win.bassWeightDb, win.brightnessDb, win.widthScale);
        std::array<float, 8> adj = baseTargets;
        // Nudge width (index 1) and brightness/saturation (indices 3, 4) gently toward winner
        adj[1] = std::clamp(adj[1] * win.widthScale, 0.0f, 1.5f);
        adj[3] = std::clamp(adj[3] + win.brightnessDb * 0.15f, -1.0f, 1.0f);
        adj[4] = std::clamp(adj[4] + (choseWarmA ? 0.10f : -0.05f), 0.0f, 1.0f);
        const bool savedTaste = saveToFile(tasteFile);
        const bool savedCsv = appendTrainingFeedbackCsv(mixFeatures, adj, csvFile);
        return savedTaste && savedCsv;
    }

    void recordRoleOverride(GenreProfile genre,
                            InstrumentRole role,
                            float gainDeltaDb,
                            float widthRatio,
                            float brightnessDeltaDb) noexcept
    {
        const int gIdx = std::clamp(static_cast<int>(genre), 0, kGenreCount - 1);
        const int rIdx = std::clamp(static_cast<int>(role), 0, kRoleCount - 1);
        auto& rt = roleNudges[static_cast<size_t>(gIdx)][static_cast<size_t>(rIdx)];
        constexpr float alpha = 0.25f;
        if (std::isfinite(gainDeltaDb))
            rt.gainDb = std::clamp(rt.gainDb + alpha * std::clamp(gainDeltaDb, -2.0f, 2.0f), -2.0f, 2.0f);
        if (std::isfinite(widthRatio) && widthRatio > 0.5f && widthRatio < 1.5f)
            rt.widthScale = std::clamp(rt.widthScale + alpha * (widthRatio - rt.widthScale), 0.85f, 1.15f);
        if (std::isfinite(brightnessDeltaDb))
            rt.brightnessDb = std::clamp(rt.brightnessDb + alpha * std::clamp(brightnessDeltaDb, -1.5f, 1.5f), -1.5f, 1.5f);
        ++rt.observationCount;
    }

    RoleTasteNudge getRoleNudge(GenreProfile genre, InstrumentRole role) const noexcept
    {
        const int gIdx = std::clamp(static_cast<int>(genre), 0, kGenreCount - 1);
        const int rIdx = std::clamp(static_cast<int>(role), 0, kRoleCount - 1);
        const auto& rt = roleNudges[static_cast<size_t>(gIdx)][static_cast<size_t>(rIdx)];
        if (rt.observationCount < 2)
            return {};
        return rt;
    }

    void clear() noexcept
    {
        genres.fill({});
        for (auto& arr : roleNudges)
            arr.fill({});
    }

    static juce::File defaultFile()
    {
        return juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
            .getChildFile("SmartassVST")
            .getChildFile("PersonalMixTaste.txt");
    }

    static juce::File defaultFeedbackCsvFile()
    {
        return juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
            .getChildFile("SmartassVST")
            .getChildFile("mix_feedback.csv");
    }

    /** Appends one 36+8 training row for Tools/train_mix_regressor.py (--dataset). */
    static bool appendTrainingFeedbackCsv(const std::array<float, 36>& features,
                                          const std::array<float, 8>& targets,
                                          const juce::File& file = defaultFeedbackCsvFile())
    {
        const auto parent = file.getParentDirectory();
        if (!parent.exists() && !parent.createDirectory().wasOk())
            return false;
        juce::String row;
        for (size_t i = 0; i < 36; ++i)
        {
            if (!std::isfinite(features[i])) return false;
            row << juce::String(features[i], 5) << ",";
        }
        for (size_t i = 0; i < 8; ++i)
        {
            if (!std::isfinite(targets[i])) return false;
            row << juce::String(targets[i], 5) << (i + 1 < 8 ? "," : "\n");
        }
        return file.appendText(row);
    }

    /** Validates, removes NaN/Inf/out-of-range outliers, and caps mix_feedback.csv rows before ONNX retraining. */
    static int curateTrainingFeedbackCsv(const juce::File& csvFile = defaultFeedbackCsvFile(),
                                         int maxRows = 500)
    {
        if (!csvFile.existsAsFile() || maxRows <= 0)
            return 0;
        juce::StringArray lines;
        csvFile.readLines(lines);
        juce::StringArray kept;
        for (const auto& raw : lines)
        {
            const auto line = raw.trim();
            if (line.isEmpty() || line.startsWithChar('#'))
                continue;
            const auto tokens = juce::StringArray::fromTokens(line, ",", "");
            if (tokens.size() != 44)
                continue;
            bool valid = true;
            for (int i = 0; i < 44; ++i)
            {
                const float v = tokens[i].getFloatValue();
                if (!std::isfinite(v) || v < -20.0f || v > 20.0f)
                {
                    valid = false;
                    break;
                }
            }
            if (valid)
                kept.add(line);
        }
        if (kept.size() > maxRows)
            kept.removeRange(0, kept.size() - maxRows);
        juce::String outText;
        for (const auto& k : kept)
            outText << k << "\n";
        csvFile.replaceWithText(outText);
        return kept.size();
    }

    bool saveToFile(const juce::File& file = defaultFile()) const
    {
        const auto parent = file.getParentDirectory();
        if (!parent.exists() && !parent.createDirectory().wasOk())
            return false;
        juce::String text;
        text << "# Smartass VST Personal Mix Taste Profile v1\n";
        for (int i = 0; i < kGenreCount; ++i)
        {
            const auto& g = genres[static_cast<size_t>(i)];
            if (g.observationCount <= 0)
                continue;
            text << i << "," << g.observationCount << ","
                 << juce::String(g.vocalBalanceDb, 3) << ","
                 << juce::String(g.bassWeightDb, 3) << ","
                 << juce::String(g.brightnessDb, 3) << ","
                 << juce::String(g.widthScale, 3) << "\n";
        }
        for (int gi = 0; gi < kGenreCount; ++gi)
        {
            for (int ri = 0; ri < kRoleCount; ++ri)
            {
                const auto& rt = roleNudges[static_cast<size_t>(gi)][static_cast<size_t>(ri)];
                if (rt.observationCount <= 0)
                    continue;
                text << "R," << gi << "," << ri << "," << rt.observationCount << ","
                     << juce::String(rt.gainDb, 3) << ","
                     << juce::String(rt.widthScale, 3) << ","
                     << juce::String(rt.brightnessDb, 3) << "\n";
            }
        }
        return file.replaceWithText(text);
    }

    bool loadFromFile(const juce::File& file = defaultFile())
    {
        clear();
        if (!file.existsAsFile())
            return false;
        for (const auto& rawLine : juce::StringArray::fromLines(file.loadFileAsString()))
        {
            const auto line = rawLine.trim();
            if (line.isEmpty() || line.startsWithChar('#'))
                continue;
            const auto tokens = juce::StringArray::fromTokens(line, ",", "");
            if (tokens.size() >= 7 && tokens[0] == "R")
            {
                const int gi = tokens[1].getIntValue();
                const int ri = tokens[2].getIntValue();
                if (gi >= 0 && gi < kGenreCount && ri >= 0 && ri < kRoleCount)
                {
                    auto& rt = roleNudges[static_cast<size_t>(gi)][static_cast<size_t>(ri)];
                    rt.observationCount = std::max(0, tokens[3].getIntValue());
                    rt.gainDb = std::clamp(tokens[4].getFloatValue(), -2.0f, 2.0f);
                    rt.widthScale = std::clamp(tokens[5].getFloatValue(), 0.85f, 1.15f);
                    rt.brightnessDb = std::clamp(tokens[6].getFloatValue(), -1.5f, 1.5f);
                }
                continue;
            }
            if (tokens.size() < 6)
                continue;
            const int idx = tokens[0].getIntValue();
            if (idx < 0 || idx >= kGenreCount)
                continue;
            auto& g = genres[static_cast<size_t>(idx)];
            g.observationCount = std::max(0, tokens[1].getIntValue());
            g.vocalBalanceDb = std::clamp(tokens[2].getFloatValue(), -1.5f, 1.5f);
            g.bassWeightDb = std::clamp(tokens[3].getFloatValue(), -1.5f, 1.5f);
            g.brightnessDb = std::clamp(tokens[4].getFloatValue(), -1.5f, 1.5f);
            g.widthScale = std::clamp(tokens[5].getFloatValue(), 0.90f, 1.10f);
        }
        return true;
    }

private:
    std::array<GenreTasteNudge, kGenreCount> genres {};
    std::array<std::array<RoleTasteNudge, kRoleCount>, kGenreCount> roleNudges {};
};

struct MixSnapshotEntry
{
    std::string name;
    float vocalBalanceDb = 0.0f;
    float bassWeightDb = 0.0f;
    float brightnessDb = 0.0f;
    float widthScale = 1.0f;
    float lufsOffsetDb = 0.0f; // Loudness-matched trim
};

// Loudness-matched A/B/C mix snapshot vault with plain-English diff summary.
class MixSnapshotVault
{
public:
    void saveSnapshot(const MixSnapshotEntry& entry)
    {
        for (auto& s : snapshots)
        {
            if (s.name == entry.name)
            {
                s = entry;
                return;
            }
        }
        snapshots.push_back(entry);
    }

    const MixSnapshotEntry* getSnapshot(const std::string& name) const noexcept
    {
        for (const auto& s : snapshots)
            if (s.name == name)
                return &s;
        return nullptr;
    }

    size_t count() const noexcept { return snapshots.size(); }

    static std::string diffSnapshots(const MixSnapshotEntry& a, const MixSnapshotEntry& b)
    {
        juce::String d;
        if (std::abs(b.vocalBalanceDb - a.vocalBalanceDb) >= 0.1f)
            d << "Vocal " << juce::String(b.vocalBalanceDb - a.vocalBalanceDb, 1) << " dB; ";
        if (std::abs(b.bassWeightDb - a.bassWeightDb) >= 0.1f)
            d << "Bass " << juce::String(b.bassWeightDb - a.bassWeightDb, 1) << " dB; ";
        if (std::abs(b.brightnessDb - a.brightnessDb) >= 0.1f)
            d << "Air " << juce::String(b.brightnessDb - a.brightnessDb, 1) << " dB; ";
        if (std::abs(b.widthScale - a.widthScale) >= 0.02f)
            d << "Width " << juce::String((b.widthScale - a.widthScale) * 100.0f, 0) << "%";
        return d.trim().toStdString();
    }

private:
    std::vector<MixSnapshotEntry> snapshots;
};

// Loudness-matched Blind A/B/X mix verifier that removes loudness bias and logs preference.
struct BlindAbxSession
{
    bool isOptionXMixed = true;
    float loudnessMatchTrimDb = 0.0f; // Trim applied to Mixed so X and Y match within 0.1 LU

    static BlindAbxSession startSession(uint32_t seed, float mixedLufs, float dryLufs) noexcept
    {
        BlindAbxSession s;
        s.isOptionXMixed = ((seed % 2u) == 0u);
        if (std::isfinite(mixedLufs) && std::isfinite(dryLufs))
            s.loudnessMatchTrimDb = std::clamp(dryLufs - mixedLufs, -12.0f, 12.0f);
        return s;
    }

    bool submitChoice(bool choseX, PersonalMixTasteStore& store, GenreProfile genre) const noexcept
    {
        const bool preferredMixed = (choseX == isOptionXMixed);
        if (preferredMixed)
            store.recordPreference(genre, 0.3f, 0.2f, 0.2f, 1.02f);
        else
            store.recordPreference(genre, -0.15f, -0.1f, -0.15f, 0.98f);
        return preferredMixed;
    }
};

struct MixHistoryEntry
{
    std::string label;
    MixSnapshotEntry state;
};

// Undoable AI Mix History Stack for applied directives, Mix Doctor fixes, and NLP prompts.
class MixHistoryStack
{
public:
    void pushState(const std::string& label, const MixSnapshotEntry& state)
    {
        history.push_back({ label, state });
    }

    bool canUndo() const noexcept { return history.size() >= 2; }

    bool undo(MixSnapshotEntry& outPrevious)
    {
        if (!canUndo())
            return false;
        history.pop_back();
        outPrevious = history.back().state;
        return true;
    }

    size_t count() const noexcept { return history.size(); }

private:
    std::vector<MixHistoryEntry> history;
};

} // namespace aiautopan
