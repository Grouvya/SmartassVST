#pragma once

#include "AudioFeatures.h"
#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>
#include <vector>

namespace aiautopan
{

struct RoleClauseDirective
{
    InstrumentRole role = InstrumentRole::VocalLead;
    float gainDeltaDb = 0.0f;
    float widthDelta = 0.0f;
    float unmaskDelta = 0.0f;
    float deHarshDelta = 0.0f;
    std::string summary;
};

struct ParsedMixDirective
{
    bool matchedAny = false;
    int mixIntentOverride = -1; // -1 = unchanged, 0..5 = Balanced/MoreEnergy/Warmer/Cleaner/Wider/RadioReady
    MixSection targetSection = MixSection::Idle;
    bool hasFocusRole = false;
    InstrumentRole focusRole = InstrumentRole::VocalLead;
    float focusGainDeltaDb = 0.0f;    // [-4.0 .. +4.0 dB]
    float focusWidthDelta = 0.0f;     // [-0.35 .. +0.35]
    float vocalForwardDeltaDb = 0.0f; // [-3.0 .. +3.0 dB]
    float lowEndWeightDeltaDb = 0.0f; // [-3.0 .. +3.0 dB]
    float unmaskDelta = 0.0f;         // [-0.25 .. +0.30]
    float deHarshDelta = 0.0f;        // [-0.20 .. +0.35]
    float saturationDelta = 0.0f;     // [-0.20 .. +0.30]
    float widthDelta = 0.0f;          // [-0.25 .. +0.25]
    bool analogConsoleHint = false;
    bool cleanModernHint = false;
    std::vector<RoleClauseDirective> clauses;
    std::string diffSummary;
    std::vector<std::string> reasons;
};

// Deterministic offline natural-language mix prompt parser.
// Maps producer instructions (e.g., "make the vocal cut through the drop",
// "tighten the 808 mud", "wider synths, warmer master") into bounded solver deltas.
inline ParsedMixDirective parseNaturalLanguageMixPrompt(std::string_view prompt)
{
    ParsedMixDirective out;
    if (prompt.empty())
        return out;

    std::string lower;
    lower.reserve(prompt.size());
    for (unsigned char ch : prompt)
        lower.push_back(static_cast<char>(std::tolower(ch)));

    const auto containsAny = [&](std::initializer_list<std::string_view> words) {
        for (const auto w : words)
        {
            if (lower.find(w) != std::string::npos)
                return true;
        }
        return false;
    };

    // Section targeting
    if (containsAny({ "drop", "chorus", "hook" }))
    {
        out.targetSection = MixSection::Drop;
        out.reasons.push_back("Target section: Drop / Chorus.");
    }
    else if (containsAny({ "breakdown", "verse", "intro", "bridge" }))
    {
        out.targetSection = MixSection::Breakdown;
        out.reasons.push_back("Target section: Breakdown / Verse.");
    }
    else if (containsAny({ "buildup", "build", "riser" }))
    {
        out.targetSection = MixSection::Buildup;
        out.reasons.push_back("Target section: Buildup.");
    }

    // Role focus detection (prefer the earliest role mentioned in the prompt)
    {
        size_t bestPos = std::string::npos;
        const auto checkRole = [&](std::initializer_list<std::string_view> words, InstrumentRole role) {
            for (const auto w : words)
            {
                const size_t pos = lower.find(w);
                if (pos != std::string::npos && pos < bestPos)
                {
                    bestPos = pos;
                    out.hasFocusRole = true;
                    out.focusRole = role;
                }
            }
        };
        checkRole({ "backing", "bgv", "harmony" }, InstrumentRole::BackingVocals);
        if (bestPos == std::string::npos)
            checkRole({ "vocal", "vox", "voice", "singer", "lead" }, InstrumentRole::VocalLead);
        checkRole({ "808", "sub", "bass" }, InstrumentRole::Sub808);
        checkRole({ "snare", "clap" }, InstrumentRole::SnareClap);
        checkRole({ "hat", "hihat", "cymbal" }, InstrumentRole::HiHatPerc);
        checkRole({ "kick", "drum" }, InstrumentRole::Kick);
        checkRole({ "guitar", "gtr" }, InstrumentRole::Guitar);
        checkRole({ "piano", "keys" }, InstrumentRole::PianoKeys);
        checkRole({ "synth", "chord", "supersaw", "pad" }, InstrumentRole::SupersawChords);
    }

    // Actionable mix intents
    if (containsAny({ "quieter", "turn down", "pull back", "too loud", "softer", "back off", "tuck" }))
    {
        out.matchedAny = true;
        out.focusGainDeltaDb -= 1.4f;
        if (out.hasFocusRole && out.focusRole == InstrumentRole::VocalLead)
            out.vocalForwardDeltaDb -= 1.2f;
        out.reasons.push_back("Pulled back focus track level (-1.4 dB).");
    }
    else if (containsAny({ "cut through", "forward", "louder", "bring out", "up front", "present" }))
    {
        out.matchedAny = true;
        if (out.hasFocusRole && out.focusRole == InstrumentRole::VocalLead)
        {
            out.vocalForwardDeltaDb = 1.8f;
            out.unmaskDelta += 0.15f;
            out.focusGainDeltaDb += 1.2f;
            out.reasons.push_back("Boosted vocal-forward balance (+1.8 dB) and unmasking (+15%).");
        }
        else
        {
            out.focusGainDeltaDb += 1.4f;
            out.unmaskDelta += 0.12f;
            out.reasons.push_back("Lifted focus track presence (+1.4 dB) and unmasking (+12%).");
        }
    }

    if (containsAny({ "less bass", "too much bass", "too much sub", "thin out bass" }))
    {
        out.matchedAny = true;
        out.lowEndWeightDeltaDb -= 1.0f;
        out.reasons.push_back("Reduced low-end weight (-1.0 dB).");
    }
    else if (containsAny({ "more bass", "heavier sub", "thicker low end", "more sub" }))
    {
        out.matchedAny = true;
        out.lowEndWeightDeltaDb += 1.0f;
        out.reasons.push_back("Boosted low-end weight (+1.0 dB).");
    }

    if (containsAny({ "mud", "muddy", "tighten", "clean", "cleaner", "boxy", "boomy" }))
    {
        out.matchedAny = true;
        out.mixIntentOverride = 3; // Cleaner
        out.unmaskDelta += 0.18f;
        out.lowEndWeightDeltaDb -= 0.8f;
        out.cleanModernHint = true;
        out.reasons.push_back("Applied Cleaner intent: increased unmasking and tightened low-mid mud.");
    }

    if (containsAny({ "warm", "warmer", "analog", "vintage", "tape", "harsh", "less harsh", "tame" }))
    {
        out.matchedAny = true;
        out.mixIntentOverride = 2; // Warmer
        out.deHarshDelta += 0.22f;
        out.saturationDelta += 0.12f;
        out.analogConsoleHint = true;
        out.reasons.push_back("Applied Warmer intent: increased de-harshing (+22%) and analog warmth.");
    }

    if (containsAny({ "narrow", "narrower", "less wide", "less stereo", "mono" }))
    {
        out.matchedAny = true;
        out.widthDelta -= 0.18f;
        out.focusWidthDelta -= 0.20f;
        out.reasons.push_back("Narrowed stereo stage (-18% width).");
    }
    else if (containsAny({ "wide", "wider", "width", "spacious", "huge", "stereo" }))
    {
        out.matchedAny = true;
        if (out.mixIntentOverride < 0)
            out.mixIntentOverride = 4; // Wider
        out.widthDelta += 0.18f;
        out.focusWidthDelta += 0.20f;
        out.reasons.push_back("Widened stereo stage (+18% width).");
    }

    if (containsAny({ "punch", "punchy", "energy", "energetic", "hit harder", "slam" }))
    {
        out.matchedAny = true;
        if (out.mixIntentOverride < 0)
            out.mixIntentOverride = 1; // More Energy
        out.lowEndWeightDeltaDb += 0.9f;
        out.reasons.push_back("Applied More Energy intent: reinforced low-end punch (+0.9 dB).");
    }

    if (containsAny({ "radio", "polished", "commercial", "ready" }))
    {
        out.matchedAny = true;
        if (out.mixIntentOverride < 0)
            out.mixIntentOverride = 5; // Radio-Ready
        out.vocalForwardDeltaDb += 0.8f;
        out.reasons.push_back("Applied Radio-Ready intent.");
    }

    if (!out.matchedAny && (out.hasFocusRole || out.targetSection != MixSection::Idle))
        out.matchedAny = true;

    out.focusGainDeltaDb = std::clamp(out.focusGainDeltaDb, -4.0f, 4.0f);
    out.focusWidthDelta = std::clamp(out.focusWidthDelta, -0.35f, 0.35f);
    out.vocalForwardDeltaDb = std::clamp(out.vocalForwardDeltaDb, -3.0f, 3.0f);
    out.lowEndWeightDeltaDb = std::clamp(out.lowEndWeightDeltaDb, -3.0f, 3.0f);
    out.unmaskDelta = std::clamp(out.unmaskDelta, -0.25f, 0.30f);
    out.deHarshDelta = std::clamp(out.deHarshDelta, -0.20f, 0.35f);
    out.saturationDelta = std::clamp(out.saturationDelta, -0.20f, 0.30f);
    out.widthDelta = std::clamp(out.widthDelta, -0.25f, 0.25f);
    return out;
}

// Multi-clause natural-language mix assistant ("punchier snare, tuck the pads, and warm up the master").
// Splits prompt into clauses, parses per-role directives + global deltas, and builds an undoable diff summary.
inline ParsedMixDirective parseMultiClauseMixPrompt(std::string_view prompt)
{
    ParsedMixDirective agg;
    if (prompt.empty())
        return agg;

    std::string norm(prompt);
    auto replaceToken = [&](std::string_view from, std::string_view to) {
        size_t pos = 0;
        while ((pos = norm.find(from, pos)) != std::string::npos)
        {
            norm.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replaceToken(" and ", "|");
    replaceToken(" then ", "|");
    replaceToken(",", "|");
    replaceToken(";", "|");

    std::vector<std::string_view> parts;
    size_t start = 0;
    while (start <= norm.size())
    {
        const size_t sep = norm.find('|', start);
        const size_t end = (sep == std::string::npos) ? norm.size() : sep;
        if (end > start)
            parts.emplace_back(norm.data() + start, end - start);
        if (sep == std::string::npos)
            break;
        start = sep + 1;
    }

    for (const auto part : parts)
    {
        const auto sub = parseNaturalLanguageMixPrompt(part);
        if (!sub.matchedAny)
            continue;
        agg.matchedAny = true;
        if (sub.mixIntentOverride >= 0)
            agg.mixIntentOverride = sub.mixIntentOverride;
        if (sub.targetSection != MixSection::Idle)
            agg.targetSection = sub.targetSection;
        if (sub.hasFocusRole)
        {
            if (!agg.hasFocusRole)
            {
                agg.hasFocusRole = true;
                agg.focusRole = sub.focusRole;
            }
            agg.clauses.push_back({
                sub.focusRole, sub.focusGainDeltaDb, sub.focusWidthDelta,
                sub.unmaskDelta, sub.deHarshDelta,
                std::string(part)
            });
        }
        agg.focusGainDeltaDb = std::clamp(agg.focusGainDeltaDb + sub.focusGainDeltaDb, -4.0f, 4.0f);
        agg.focusWidthDelta = std::clamp(agg.focusWidthDelta + sub.focusWidthDelta, -0.35f, 0.35f);
        agg.vocalForwardDeltaDb = std::clamp(agg.vocalForwardDeltaDb + sub.vocalForwardDeltaDb, -3.0f, 3.0f);
        agg.lowEndWeightDeltaDb = std::clamp(agg.lowEndWeightDeltaDb + sub.lowEndWeightDeltaDb, -3.0f, 3.0f);
        agg.unmaskDelta = std::clamp(agg.unmaskDelta + sub.unmaskDelta, -0.25f, 0.30f);
        agg.deHarshDelta = std::clamp(agg.deHarshDelta + sub.deHarshDelta, -0.20f, 0.35f);
        agg.saturationDelta = std::clamp(agg.saturationDelta + sub.saturationDelta, -0.20f, 0.30f);
        agg.widthDelta = std::clamp(agg.widthDelta + sub.widthDelta, -0.25f, 0.25f);
        agg.analogConsoleHint = agg.analogConsoleHint || sub.analogConsoleHint;
        agg.cleanModernHint = agg.cleanModernHint || sub.cleanModernHint;
        for (const auto& r : sub.reasons)
            agg.reasons.push_back(r);
    }

    if (!agg.reasons.empty())
    {
        for (size_t i = 0; i < agg.reasons.size(); ++i)
        {
            if (i > 0) agg.diffSummary += " ";
            agg.diffSummary += agg.reasons[i];
        }
    }
    return agg;
}

// Multi-turn conversational refinement session for iterative natural-language mix edits.
// Supports follow-ups like "less aggressive", "more", "undo", and section overrides.
class NaturalLanguageMixSession
{
public:
    ParsedMixDirective applyTurn(std::string_view prompt)
    {
        std::string lower;
        lower.reserve(prompt.size());
        for (unsigned char ch : prompt)
            lower.push_back(static_cast<char>(std::tolower(ch)));

        const auto hasAny = [&](std::initializer_list<std::string_view> words) {
            for (const auto w : words)
                if (lower.find(w) != std::string::npos)
                    return true;
            return false;
        };

        if (hasAny({ "undo", "revert", "back", "cancel last" }))
        {
            if (!history.empty())
                history.pop_back();
            ParsedMixDirective out = history.empty() ? ParsedMixDirective{} : history.back();
            out.matchedAny = true;
            out.diffSummary = history.empty()
                ? "Reverted all conversational mix edits."
                : ("Reverted last edit -> " + out.diffSummary);
            return out;
        }

        if (hasAny({ "reset all", "clear edits" }))
        {
            history.clear();
            ParsedMixDirective out;
            out.matchedAny = true;
            out.diffSummary = "Cleared conversational mix history.";
            return out;
        }

        ParsedMixDirective turn = parseMultiClauseMixPrompt(prompt);
        const bool scaleDown = hasAny({ "less", "softer", "half", "subtle", "gentle", "pull back", "dial back" });
        const bool scaleUp = hasAny({ "more", "stronger", "push", "extra", "harder" });

        if (!turn.matchedAny && !history.empty() && (scaleDown || scaleUp))
        {
            turn = history.back();
            const float factor = scaleDown ? 0.55f : 1.35f;
            turn.focusGainDeltaDb = std::clamp(turn.focusGainDeltaDb * factor, -4.0f, 4.0f);
            turn.focusWidthDelta = std::clamp(turn.focusWidthDelta * factor, -0.35f, 0.35f);
            turn.vocalForwardDeltaDb = std::clamp(turn.vocalForwardDeltaDb * factor, -3.0f, 3.0f);
            turn.lowEndWeightDeltaDb = std::clamp(turn.lowEndWeightDeltaDb * factor, -3.0f, 3.0f);
            turn.unmaskDelta = std::clamp(turn.unmaskDelta * factor, -0.25f, 0.30f);
            turn.deHarshDelta = std::clamp(turn.deHarshDelta * factor, -0.20f, 0.35f);
            turn.saturationDelta = std::clamp(turn.saturationDelta * factor, -0.20f, 0.30f);
            turn.widthDelta = std::clamp(turn.widthDelta * factor, -0.25f, 0.25f);
            for (auto& c : turn.clauses)
            {
                c.gainDeltaDb = std::clamp(c.gainDeltaDb * factor, -4.0f, 4.0f);
                c.widthDelta = std::clamp(c.widthDelta * factor, -0.35f, 0.35f);
                c.unmaskDelta = std::clamp(c.unmaskDelta * factor, -0.25f, 0.30f);
                c.deHarshDelta = std::clamp(c.deHarshDelta * factor, -0.20f, 0.35f);
            }
            turn.diffSummary = std::string(scaleDown ? "Dialed back previous edit (0.55x): "
                                                     : "Amplified previous edit (1.35x): ")
                             + turn.diffSummary;
            history.push_back(turn);
            return turn;
        }

        if (turn.matchedAny)
        {
            if (!history.empty() && turn.targetSection == MixSection::Idle)
                turn.targetSection = history.back().targetSection;
            history.push_back(turn);
        }
        return turn;
    }

    size_t getTurnCount() const noexcept { return history.size(); }
    void clear() noexcept { history.clear(); }

private:
    std::vector<ParsedMixDirective> history;
};

} // namespace aiautopan
