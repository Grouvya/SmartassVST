#pragma once

#include <algorithm>
#include <cmath>

namespace aiautopan
{

enum class SectionCoverage { NotObserved, Limited, Sufficient };
enum class ProposalEvidence { Unavailable, Limited, Moderate, Stronger };

inline ProposalEvidence assessProposalEvidence(int activeFrames, float roleScore) noexcept
{
    if (activeFrames <= 0 || !std::isfinite(roleScore) || roleScore < 0.0f || roleScore > 1.0f)
        return ProposalEvidence::Unavailable;
    if (activeFrames < 75 || roleScore < 0.5f)
        return ProposalEvidence::Limited;
    return roleScore < 0.8f ? ProposalEvidence::Moderate : ProposalEvidence::Stronger;
}

inline SectionCoverage classifySectionCoverage(int activeFrames, int sectionFrames) noexcept
{
    if (sectionFrames <= 0)
        return SectionCoverage::NotObserved;
    if (sectionFrames < 50 || activeFrames <= 0
        || static_cast<float>(sectionFrames) / static_cast<float>(activeFrames) < 0.05f)
        return SectionCoverage::Limited;
    return SectionCoverage::Sufficient;
}

}
