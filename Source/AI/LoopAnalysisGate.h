#pragma once

#include <algorithm>
#include <cmath>

namespace aiautopan
{

class LoopAnalysisGate
{
public:
    enum class State { Waiting, Collecting, Complete, Aborted };

    LoopAnalysisGate(double startPpq, double endPpq) : start(startPpq), end(endPpq) {}

    State update(bool playing, bool positionValid, double ppq, bool loopValid,
                 double loopStart, double loopEnd, double maxAdvancePpq) noexcept
    {
        if (state == State::Complete || state == State::Aborted)
            return state;
        if (!loopValid || std::abs(loopStart - start) > 1.0e-6 || std::abs(loopEnd - end) > 1.0e-6)
            return state = State::Aborted;
        if (!playing)
        {
            if (sawPlayback)
                state = State::Aborted;
            return state;
        }
        if (!positionValid || !std::isfinite(ppq))
            return state = State::Aborted;
        sawPlayback = true;
        const double margin = (end - start) * 0.25;
        const bool inside = ppq >= start && ppq < end;
        if (!inside)
        {
            if (state == State::Collecting)
                return state = State::Aborted;
            havePrevious = false;
            return state;
        }
        if (havePrevious && ppq < previous)
        {
            if (previous < end - margin || ppq > start + margin
                || end - previous + ppq - start > maxAdvancePpq)
                return state = State::Aborted;
            state = state == State::Waiting ? State::Collecting : State::Complete;
        }
        else if (havePrevious && ppq - previous > maxAdvancePpq)
            return state = State::Aborted;
        previous = ppq;
        havePrevious = true;
        return state;
    }

private:
    double start;
    double end;
    double previous = 0.0;
    State state = State::Waiting;
    bool havePrevious = false;
    bool sawPlayback = false;
};

}
