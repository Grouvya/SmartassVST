#pragma once

#include "MixBusIPC.h"
#include <algorithm>
#include <cmath>
#include <optional>

namespace aiautopan
{

inline constexpr uint8_t excludeDirectiveGain = 1u << 0;
inline constexpr uint8_t excludeDirectivePan = 1u << 1;
inline constexpr uint8_t excludeDirectiveEq = 1u << 2;
inline constexpr uint8_t excludeDirectiveCompressor = 1u << 3;
inline constexpr uint8_t allDirectiveTargetExclusions = 0x0f;

// These constrain specified incoming directive targets, not the processed audio.
inline std::optional<SharedTrackDirective> limitDirectiveTargets(const SharedTrackDirective& incoming, int preset)
{
    if (preset <= 0)
        return incoming;
    const float gainLimit = preset == 1 ? 6.0f : 3.0f;
    const float panLimit = preset == 1 ? 0.75f : 0.5f;
    const float eqLimit = preset == 1 ? 6.0f : 3.0f;
    const float ratioLimit = preset == 1 ? 4.0f : 2.0f;
    auto result = incoming;
    if (result.eqOnly == 2 && result.gainOnly == 0)
        return result;
    if (result.gainOnly != 0 || result.eqOnly == 0)
    {
        if (!std::isfinite(result.assignedGainDb))
            return std::nullopt;
        result.assignedGainDb = std::clamp(result.assignedGainDb, -gainLimit, gainLimit);
        if (result.gainOnly != 0)
            return result;
        if (!std::isfinite(result.assignedPan) || !std::isfinite(result.assignedCompRatio))
            return std::nullopt;
        result.assignedPan = std::clamp(result.assignedPan, -panLimit, panLimit);
        result.assignedCompRatio = std::clamp(result.assignedCompRatio, 1.0f, ratioLimit);
    }

    for (auto& value : result.assignedEq6Db)
    {
        if (!std::isfinite(value))
            return std::nullopt;
        value = std::clamp(value, -eqLimit, eqLimit);
    }
    if (result.eqOnly != 0)
        return result;

    for (auto* values : { result.assignedUnmask24Db, result.assignedMasking24Db })
        for (int band = 0; band < kNumBands24; ++band)
        {
            if (!std::isfinite(values[band]))
                return std::nullopt;
            values[band] = std::clamp(values[band], -eqLimit, eqLimit);
        }
    if (result.hasSectionAutomation != 0)
        for (int section = 0; section < 3; ++section)
        {
            if (!std::isfinite(result.sectionGainTrimDb[section]))
                return std::nullopt;
            result.sectionGainTrimDb[section] = std::clamp(result.sectionGainTrimDb[section],
                -gainLimit - result.assignedGainDb, gainLimit - result.assignedGainDb);
            for (int band = 0; band < 6; ++band)
            {
                auto& trim = result.sectionEq6TrimDb[section][band];
                if (!std::isfinite(trim))
                    return std::nullopt;
                trim = std::clamp(trim, -eqLimit - result.assignedEq6Db[band],
                                  eqLimit - result.assignedEq6Db[band]);
            }
        }
    return result;
}

}
