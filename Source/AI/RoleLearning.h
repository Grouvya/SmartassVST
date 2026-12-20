#pragma once

#include "AudioFeatures.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace aiautopan
{

/**
 * Local, user-owned memory of role corrections. Each entry pairs the classifier's feature
 * vector with the role the user chose, so similar-sounding material is nudged toward that role
 * the next time it is analysed. Nothing is uploaded: the store only serialises to a text file.
 */
class RoleCorrectionStore
{
public:
    static constexpr int kFeatureDim = 12;
    static constexpr int kLearnableRoles = 13; // The classifier's output classes.
    static constexpr size_t kMaxSamples = 128;
    static constexpr size_t kMaxPerRole = 24;

    using FeatureVector = std::array<float, kFeatureDim>;

    struct Sample
    {
        FeatureVector features {};
        int role = 0;
    };

    static bool isLearnableRole(int role) noexcept
    {
        return role >= 0 && role < kLearnableRoles;
    }

    static bool isFinite(const FeatureVector& features) noexcept
    {
        for (const float value : features)
            if (!std::isfinite(value))
                return false;
        return true;
    }

    // Returns false for non-finite features or roles the classifier cannot output.
    bool add(const FeatureVector& features, int role)
    {
        if (!isLearnableRole(role) || !isFinite(features))
            return false;

        FeatureVector clamped = features;
        for (float& value : clamped)
            value = std::clamp(value, 0.0f, 1.0f);

        // A repeat correction of the same sound replaces the earlier one instead of piling up.
        for (auto& sample : samples)
        {
            if (distanceSq(sample.features, clamped) < kDuplicateDistanceSq)
            {
                sample.features = clamped;
                sample.role = role;
                moveToBack(&sample - samples.data());
                return true;
            }
        }

        samples.push_back({ clamped, role });
        enforceLimits(role);
        return true;
    }

    void clear() noexcept { samples.clear(); }
    size_t size() const noexcept { return samples.size(); }
    bool empty() const noexcept { return samples.empty(); }
    const std::vector<Sample>& getSamples() const noexcept { return samples; }

    size_t countForRole(int role) const noexcept
    {
        return static_cast<size_t>(std::count_if(samples.begin(), samples.end(),
            [role](const Sample& sample) { return sample.role == role; }));
    }

    // Adds a bounded per-role logit bonus. `weights` are the classifier's feature weights so the
    // similarity measure matches how prototypes are compared.
    void accumulateLogitBonus(const FeatureVector& features,
                              const FeatureVector& weights,
                              std::array<float, kLearnableRoles>& bonus) const noexcept
    {
        if (samples.empty() || !isFinite(features))
            return;

        std::array<float, kLearnableRoles> kernelSum {};
        for (const auto& sample : samples)
        {
            float distance = 0.0f;
            for (size_t i = 0; i < features.size(); ++i)
            {
                const float delta = features[i] - sample.features[i];
                distance += weights[i] * delta * delta;
            }
            kernelSum[static_cast<size_t>(sample.role)] += std::exp(-distance / (2.0f * kLearnSigmaSq));
        }
        for (size_t role = 0; role < kernelSum.size(); ++role)
            bonus[role] += std::min(kMaxBonus, kBonusPerKernel * kernelSum[role]);
    }

    std::string serialize() const
    {
        std::ostringstream text;
        text.imbue(std::locale::classic());
        text.precision(5);
        text << std::fixed << "SmartassRoleCorrections v1\n";
        for (const auto& sample : samples)
        {
            text << sample.role;
            for (const float value : sample.features)
                text << ' ' << value;
            text << '\n';
        }
        return text.str();
    }

    // Parsing is strict about shape and lenient about count: bad lines are skipped, never trusted.
    static RoleCorrectionStore parse(std::string_view text)
    {
        RoleCorrectionStore store;
        size_t position = 0;
        bool headerSeen = false;
        while (position < text.size())
        {
            size_t end = text.find('\n', position);
            if (end == std::string_view::npos)
                end = text.size();
            auto line = text.substr(position, end - position);
            position = end + 1;
            while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
                line.remove_suffix(1);
            if (line.empty())
                continue;
            if (!headerSeen)
            {
                if (line != "SmartassRoleCorrections v1")
                    return store;
                headerSeen = true;
                continue;
            }

            int role = 0;
            FeatureVector features {};
            if (parseLine(line, role, features))
                store.add(features, role);
        }
        return store;
    }

private:
    static constexpr float kDuplicateDistanceSq = 0.0004f;
    static constexpr float kLearnSigmaSq = 0.06f;
    static constexpr float kBonusPerKernel = 2.5f;
    static constexpr float kMaxBonus = 5.0f;

    std::vector<Sample> samples;

    static float distanceSq(const FeatureVector& a, const FeatureVector& b) noexcept
    {
        float sum = 0.0f;
        for (size_t i = 0; i < a.size(); ++i)
            sum += (a[i] - b[i]) * (a[i] - b[i]);
        return sum;
    }

    void moveToBack(std::ptrdiff_t index)
    {
        if (index < 0 || static_cast<size_t>(index) + 1 >= samples.size())
            return;
        std::rotate(samples.begin() + index, samples.begin() + index + 1, samples.end());
    }

    void enforceLimits(int role)
    {
        while (countForRole(role) > kMaxPerRole)
        {
            const auto oldest = std::find_if(samples.begin(), samples.end(),
                [role](const Sample& sample) { return sample.role == role; });
            samples.erase(oldest);
        }
        while (samples.size() > kMaxSamples)
            samples.erase(samples.begin());
    }

    static bool parseLine(std::string_view line, int& role, FeatureVector& features)
    {
        std::istringstream stream{ std::string(line) };
        stream.imbue(std::locale::classic());
        if (!(stream >> role))
            return false;
        for (float& value : features)
            if (!(stream >> value))
                return false;
        stream >> std::ws;
        return stream.eof();
    }
};

} // namespace aiautopan
