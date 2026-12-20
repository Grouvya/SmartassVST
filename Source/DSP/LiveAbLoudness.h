#pragma once

#include "SpectralAnalyzer.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>

namespace aiautopan
{

class LiveAbLoudness
{
public:
    enum class State { Idle, Starting, Capturing, Finishing };
    enum class Error { None, Interrupted, InsufficientAudio };
    enum class PassageComparison { NotMeasured, Unavailable, Discontinuous, Different, Similar };
    enum class SettingsComparison { NotMeasured, Unavailable, Changed, NoChangeObserved };

    void prepare(double newSampleRate)
    {
        sampleRate = newSampleRate > 8000.0 ? newSampleRate : 44100.0;
        positionToleranceSamples.store(static_cast<int64_t>(sampleRate * 0.25), std::memory_order_relaxed);
        meter.reset(sampleRate);
        smoothedGain = 1.0f;
        clear();
    }

    bool start(bool pre) noexcept
    {
        if (state.load(std::memory_order_acquire) != State::Idle)
            return false;
        const int side = pre ? 0 : 1;
        requestedSide.store(side, std::memory_order_relaxed);
        measuredEpoch[static_cast<size_t>(side)].store(0, std::memory_order_release);
        enabledEpoch.store(0, std::memory_order_release);
        error.store(Error::None, std::memory_order_relaxed);
        State expected = State::Idle;
        return state.compare_exchange_strong(expected, State::Starting, std::memory_order_release);
    }

    bool finish() noexcept
    {
        State expected = State::Capturing;
        return state.compare_exchange_strong(expected, State::Finishing, std::memory_order_acq_rel);
    }

    void cancel() noexcept
    {
        auto current = state.load(std::memory_order_acquire);
        while (current == State::Starting || current == State::Capturing)
            if (state.compare_exchange_weak(current, State::Idle, std::memory_order_acq_rel))
                return;
    }

    void clear() noexcept
    {
        epoch.fetch_add(1, std::memory_order_acq_rel);
        enabledEpoch.store(0, std::memory_order_release);
        state.store(State::Idle, std::memory_order_release);
        error.store(Error::None, std::memory_order_relaxed);
    }

    State getState() const noexcept { return state.load(std::memory_order_acquire); }
    Error takeError() noexcept { return error.exchange(Error::None, std::memory_order_acq_rel); }
    bool isEnabled() const noexcept
    {
        const auto current = epoch.load(std::memory_order_acquire);
        return enabledEpoch.load(std::memory_order_acquire) == current;
    }

    bool getMeasurement(bool pre, float& lufs) const noexcept
    {
        const auto side = static_cast<size_t>(pre ? 0 : 1);
        const auto currentEpoch = epoch.load(std::memory_order_acquire);
        if (measuredEpoch[side].load(std::memory_order_acquire) != currentEpoch)
            return false;
        lufs = measuredLufs[side].load(std::memory_order_relaxed);
        return std::isfinite(lufs) && epoch.load(std::memory_order_acquire) == currentEpoch;
    }

    bool setEnabled(bool shouldEnable) noexcept
    {
        const auto currentEpoch = epoch.load(std::memory_order_acquire);
        float pre = 0.0f, post = 0.0f;
        if (shouldEnable && (getState() != State::Idle || !getMeasurement(true, pre)
                             || !getMeasurement(false, post) || std::abs(pre - post) > 12.0f
                             || currentEpoch != epoch.load(std::memory_order_acquire)))
            return false;
        enabledEpoch.store(shouldEnable ? currentEpoch : 0, std::memory_order_release);
        return true;
    }

    bool canEnable() const noexcept
    {
        float pre = 0.0f, post = 0.0f;
        return getState() == State::Idle && getMeasurement(true, pre) && getMeasurement(false, post)
            && std::abs(pre - post) <= 12.0f;
    }

    PassageComparison comparePassages() const noexcept
    {
        const auto current = epoch.load(std::memory_order_acquire);
        if (measuredEpoch[0].load(std::memory_order_acquire) != current
            || measuredEpoch[1].load(std::memory_order_acquire) != current)
            return PassageComparison::NotMeasured;
        const auto status0 = measuredPositionStatus[0].load(std::memory_order_relaxed);
        const auto status1 = measuredPositionStatus[1].load(std::memory_order_relaxed);
        const auto first0 = measuredPositionStart[0].load(std::memory_order_relaxed);
        const auto first1 = measuredPositionStart[1].load(std::memory_order_relaxed);
        const auto end0 = measuredPositionEnd[0].load(std::memory_order_relaxed);
        const auto end1 = measuredPositionEnd[1].load(std::memory_order_relaxed);
        if (measuredEpoch[0].load(std::memory_order_acquire) != current
            || measuredEpoch[1].load(std::memory_order_acquire) != current
            || epoch.load(std::memory_order_acquire) != current)
            return PassageComparison::NotMeasured;
        if (status0 == PositionStatus::Unavailable || status1 == PositionStatus::Unavailable)
            return PassageComparison::Unavailable;
        if (status0 == PositionStatus::Discontinuous || status1 == PositionStatus::Discontinuous)
            return PassageComparison::Discontinuous;
        const auto tolerance = static_cast<uint64_t>(positionToleranceSamples.load(std::memory_order_relaxed));
        const auto withinTolerance = [tolerance](int64_t a, int64_t b) {
            const auto distance = a >= b ? static_cast<uint64_t>(a) - static_cast<uint64_t>(b)
                                         : static_cast<uint64_t>(b) - static_cast<uint64_t>(a);
            return distance <= tolerance;
        };
        return withinTolerance(first0, first1) && withinTolerance(end0, end1)
            ? PassageComparison::Similar : PassageComparison::Different;
    }

    bool needsSettingsObservation() const noexcept
    {
        const auto current = epoch.load(std::memory_order_acquire);
        return state.load(std::memory_order_acquire) != State::Idle
            || measuredEpoch[0].load(std::memory_order_acquire) == current
            || measuredEpoch[1].load(std::memory_order_acquire) == current;
    }

    void observeSettings(bool pre, uint64_t fingerprint) noexcept
    {
        const auto side = static_cast<size_t>(pre ? 0 : 1);
        audioSettingsFingerprint = fingerprint;
        audioSettingsObserved = true;
        observedSettings[side].store(fingerprint, std::memory_order_relaxed);
        observedSettingsEpoch[side].store(epoch.load(std::memory_order_acquire), std::memory_order_release);
    }

    SettingsComparison compareSettings() const noexcept
    {
        const auto current = epoch.load(std::memory_order_acquire);
        bool anyMeasured = false;
        bool unavailable = false;
        bool changed = false;
        for (size_t side = 0; side < 2; ++side)
        {
            if (measuredEpoch[side].load(std::memory_order_acquire) != current)
                continue;
            anyMeasured = true;
            if (!measuredSettingsKnown[side].load(std::memory_order_relaxed)
                || observedSettingsEpoch[side].load(std::memory_order_acquire) != current)
            {
                unavailable = true;
                continue;
            }
            if (!measuredSettingsStable[side].load(std::memory_order_relaxed)
                || measuredSettings[side].load(std::memory_order_relaxed)
                    != observedSettings[side].load(std::memory_order_relaxed))
                changed = true;
        }
        if (epoch.load(std::memory_order_acquire) != current)
            return SettingsComparison::NotMeasured;
        if (!anyMeasured)
            return SettingsComparison::NotMeasured;
        if (changed)
            return SettingsComparison::Changed;
        return unavailable ? SettingsComparison::Unavailable : SettingsComparison::NoChangeObserved;
    }

    void beforeGuards(float* left, float* right, int samples, bool pre, bool eligible) noexcept
    {
        const int side = pre ? 0 : 1;
        auto current = state.load(std::memory_order_acquire);
        if (current == State::Starting)
        {
            captureEpoch = epoch.load(std::memory_order_acquire);
            captureSide = requestedSide.load(std::memory_order_relaxed);
            capturedSamples = 0;
            activeSamples = 0;
            activitySamples = 0;
            activitySumSquares = 0.0;
            capturePositionStatus = PositionStatus::Valid;
            captureHasPosition = false;
            captureSettingsKnown = true;
            captureHasSettings = false;
            captureSettingsStable = true;
            meter.reset(sampleRate);
            State expected = State::Starting;
            if (state.compare_exchange_strong(expected, State::Capturing, std::memory_order_acq_rel))
                current = State::Capturing;
        }
        if ((current == State::Capturing || current == State::Finishing)
            && (!eligible || side != captureSide || captureEpoch != epoch.load(std::memory_order_acquire)))
        {
            State expected = current;
            if (state.compare_exchange_strong(expected, State::Idle, std::memory_order_acq_rel))
                error.store(Error::Interrupted, std::memory_order_release);
            current = State::Idle;
        }
        if (current == State::Finishing)
        {
            const float lufs = meter.getAudioThreadFeatures().integratedLufs;
            const bool valid = capturedSamples >= static_cast<int64_t>(sampleRate * 3.0)
                            && activeSamples >= static_cast<int64_t>(sampleRate * 3.0)
                            && std::isfinite(lufs) && lufs > -65.0f;
            if (valid && captureEpoch == epoch.load(std::memory_order_acquire))
            {
                measuredPositionStatus[static_cast<size_t>(side)].store(
                    captureHasPosition ? capturePositionStatus : PositionStatus::Unavailable,
                    std::memory_order_relaxed);
                measuredPositionStart[static_cast<size_t>(side)].store(capturePositionStart, std::memory_order_relaxed);
                measuredPositionEnd[static_cast<size_t>(side)].store(capturePositionEnd, std::memory_order_relaxed);
                measuredSettings[static_cast<size_t>(side)].store(captureSettingsFingerprint, std::memory_order_relaxed);
                measuredSettingsKnown[static_cast<size_t>(side)].store(captureSettingsKnown && captureHasSettings,
                                                                        std::memory_order_relaxed);
                measuredSettingsStable[static_cast<size_t>(side)].store(captureSettingsStable, std::memory_order_relaxed);
                measuredLufs[static_cast<size_t>(side)].store(lufs, std::memory_order_relaxed);
                measuredEpoch[static_cast<size_t>(side)].store(captureEpoch, std::memory_order_release);
            }
            State expected = State::Finishing;
            if (state.compare_exchange_strong(expected, State::Idle, std::memory_order_acq_rel))
            {
                if (!valid)
                    error.store(Error::InsufficientAudio, std::memory_order_release);
            }
        }
        float targetGain = 1.0f;
        float preLufs = 0.0f, postLufs = 0.0f;
        if (eligible && isEnabled() && getMeasurement(true, preLufs) && getMeasurement(false, postLufs))
        {
            const float selected = pre ? preLufs : postLufs;
            targetGain = std::pow(10.0f, (std::min(preLufs, postLufs) - selected) / 20.0f);
        }
        if (!eligible)
            smoothedGain = 1.0f;
        if (targetGain == 1.0f && smoothedGain == 1.0f)
            return;
        const float coefficient = static_cast<float>(1.0 - std::exp(-1.0 / (0.05 * sampleRate)));
        for (int i = 0; i < samples; ++i)
        {
            smoothedGain += coefficient * (targetGain - smoothedGain);
            left[i] *= smoothedGain;
            right[i] *= smoothedGain;
        }
    }

    void afterGuards(const float* left, const float* right, int samples,
                     int64_t position = 0, bool hasPosition = false) noexcept
    {
        if (state.load(std::memory_order_acquire) == State::Capturing && smoothedGain >= 0.999f)
        {
            for (int i = 0; i < samples; ++i)
                if (!std::isfinite(left[i]) || !std::isfinite(right[i]))
                {
                    State expected = State::Capturing;
                    if (state.compare_exchange_strong(expected, State::Idle, std::memory_order_acq_rel))
                        error.store(Error::Interrupted, std::memory_order_release);
                    audioSettingsObserved = false;
                    return;
                }
            if (!hasPosition || samples < 0 || position > std::numeric_limits<int64_t>::max() - samples)
                capturePositionStatus = PositionStatus::Unavailable;
            else if (capturePositionStatus != PositionStatus::Unavailable)
            {
                if (!captureHasPosition)
                    capturePositionStart = position;
                else if (position != capturePositionEnd)
                    capturePositionStatus = PositionStatus::Discontinuous;
                capturePositionEnd = position + samples;
                captureHasPosition = true;
            }
            if (!audioSettingsObserved)
                captureSettingsKnown = false;
            else if (!captureHasSettings)
            {
                captureSettingsFingerprint = audioSettingsFingerprint;
                captureHasSettings = true;
            }
            else if (captureSettingsFingerprint != audioSettingsFingerprint)
                captureSettingsStable = false;
            const int activityWindow = std::max(1, static_cast<int>(sampleRate * 0.1));
            for (int i = 0; i < samples; ++i)
            {
                const double l = left[i], r = right[i];
                activitySumSquares += 0.5 * (l * l + r * r);
                if (++activitySamples >= activityWindow)
                {
                    if (activitySumSquares / activitySamples > activityThresholdPower)
                        activeSamples += activitySamples;
                    activitySamples = 0;
                    activitySumSquares = 0.0;
                }
            }
            meter.pushBlock(left, right, samples);
            capturedSamples += samples;
        }
        audioSettingsObserved = false;
    }

private:
    enum class PositionStatus : uint8_t { Unavailable, Valid, Discontinuous };
    static constexpr double activityThresholdPower = 3.162277660168379e-7; // -65 dBFS RMS
    SpectralAnalyzer meter;
    double sampleRate = 44100.0;
    float smoothedGain = 1.0f;
    int captureSide = 0;
    int64_t capturedSamples = 0;
    int64_t activeSamples = 0;
    int activitySamples = 0;
    double activitySumSquares = 0.0;
    uint64_t captureEpoch = 0;
    PositionStatus capturePositionStatus = PositionStatus::Unavailable;
    bool captureHasPosition = false;
    int64_t capturePositionStart = 0;
    int64_t capturePositionEnd = 0;
    uint64_t audioSettingsFingerprint = 0;
    bool audioSettingsObserved = false;
    uint64_t captureSettingsFingerprint = 0;
    bool captureHasSettings = false;
    bool captureSettingsKnown = false;
    bool captureSettingsStable = false;
    std::atomic<uint64_t> epoch { 1 };
    std::array<std::atomic<uint64_t>, 2> measuredEpoch {};
    std::array<std::atomic<float>, 2> measuredLufs {};
    std::array<std::atomic<PositionStatus>, 2> measuredPositionStatus {};
    std::array<std::atomic<int64_t>, 2> measuredPositionStart {};
    std::array<std::atomic<int64_t>, 2> measuredPositionEnd {};
    std::atomic<int64_t> positionToleranceSamples { 11025 };
    std::array<std::atomic<uint64_t>, 2> observedSettings {};
    std::array<std::atomic<uint64_t>, 2> observedSettingsEpoch {};
    std::array<std::atomic<uint64_t>, 2> measuredSettings {};
    std::array<std::atomic<bool>, 2> measuredSettingsKnown {};
    std::array<std::atomic<bool>, 2> measuredSettingsStable {};
    std::atomic<int> requestedSide { 0 };
    std::atomic<State> state { State::Idle };
    std::atomic<Error> error { Error::None };
    std::atomic<uint64_t> enabledEpoch { 0 };
};

}
