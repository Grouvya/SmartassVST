#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace aiautopan
{

class BypassDelay
{
public:
    void prepare(int maximumDelay)
    {
        const int clampedMax = std::max(0, maximumDelay);
        history.assign(static_cast<size_t>(clampedMax) + 1, {});
        writePosition = 0;
    }

    void process(float* left, float* right, int samples, int delay, bool replace) noexcept
    {
        const auto capacity = history.size();
        if (left == nullptr || right == nullptr || samples <= 0 || capacity == 0)
            return;
        const size_t clampedDelay = std::min(static_cast<size_t>(std::max(0, delay)), capacity - 1);
        for (int i = 0; i < samples; ++i)
        {
            history[writePosition] = { left[i], right[i] };
            const auto readPosition = (writePosition + capacity - clampedDelay) % capacity;
            if (replace)
            {
                left[i] = history[readPosition][0];
                right[i] = history[readPosition][1];
            }
            writePosition = (writePosition + 1) % capacity;
        }
    }

private:
    std::vector<std::array<float, 2>> history;
    size_t writePosition = 0;
};

}
