#include "AI/LicenseManager.h"
#include "AI/RenderVerification.h"

#include <juce_audio_utils/juce_audio_utils.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main()
{
    std::mt19937 random(0x5A17u);

    for (size_t length = 0; length < 128; ++length)
    {
        const std::string truncated = "SMRT1-" + std::string(length, 'A');
        const auto token = aiautopan::LicenseManager::extractKeyToken(truncated);
        const auto decoded = aiautopan::LicenseManager::verifyKeyString(truncated);
        if (token.size() > 113 || decoded.valid)
        {
            std::cerr << "License parser accepted or over-expanded truncated input.\n";
            return 1;
        }
    }

    for (int iteration = 0; iteration < 128; ++iteration)
    {
        const size_t length = static_cast<size_t>(random() % 256u);
        std::string bytes(length, '\0');
        for (auto& ch : bytes)
            ch = static_cast<char>(random() & 0xFFu);

        const std::string keyInput = (iteration % 2 == 0 ? "SMRT1-" : "") + bytes;
        const auto token = aiautopan::LicenseManager::extractKeyToken(keyInput);
        const auto decoded = aiautopan::LicenseManager::verifyKeyString(keyInput);
        if (token.size() > 113 || decoded.valid)
        {
            std::cerr << "License parser accepted or over-expanded randomized input.\n";
            return 1;
        }
    }

    juce::ScopedJuceInitialiser_GUI juceInitialiser;
    juce::TemporaryFile fuzzFile(".wav");
    for (int iteration = 0; iteration < 64; ++iteration)
    {
        const size_t length = static_cast<size_t>(random() % 1025u);
        std::vector<uint8_t> bytes(length);
        for (auto& byte : bytes)
            byte = static_cast<uint8_t>(random() & 0xFFu);

        if (length >= 4 && iteration % 2 == 0)
        {
            bytes[0] = 'R';
            bytes[1] = 'I';
            bytes[2] = 'F';
            bytes[3] = 'F';
        }

        {
            juce::FileOutputStream output(fuzzFile.getFile());
            if (!output.openedOk()
                || (!bytes.empty() && !output.write(bytes.data(), bytes.size())))
            {
                std::cerr << "Could not write temporary parser-fuzz input.\n";
                return 1;
            }
            output.flush();
            if (output.getStatus().failed())
            {
                std::cerr << "Could not finalize temporary parser-fuzz input.\n";
                return 1;
            }
        }

        const auto result = aiautopan::RenderVerificationAnalyzer::analyzeFile(
            fuzzFile.getFile(), -14.0f, false, -1.0f);
        if (result.valid)
        {
            std::cerr << "Randomized truncated audio input unexpectedly parsed as a valid render.\n";
            return 1;
        }
    }

    if (!fuzzFile.deleteTemporaryFile())
    {
        std::cerr << "Could not remove temporary parser-fuzz input.\n";
        return 1;
    }

    std::cout << "Bounded license and audio parser fuzz checks passed\n";
    return 0;
}
