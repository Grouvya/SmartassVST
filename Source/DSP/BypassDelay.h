#pragma once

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
        history.assign(static_cast<size_t>(maximumDelay) + 1, {});
        writePosition = 0;
    }

    void process(float* left, float* right, int samples, int delay, bool replace) noexcept
    {
        const auto capacity = history.size();
        for (int i = 0; i < samples; ++i)
        {
            history[writePosition] = { left[i], right[i] };
            const auto readPosition = (writePosition + capacity - static_cast<size_t>(delay)) % capacity;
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
