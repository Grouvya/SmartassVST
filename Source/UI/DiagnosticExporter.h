#pragma once

#include <juce_core/juce_core.h>
#include <juce_audio_processors/juce_audio_processors.h>
#include "../AI/MixBusIPC.h"

namespace aiautopan::ui
{

inline juce::String buildDiagnosticBundleText(const juce::String& pluginName,
                                              const juce::String& pluginVersion,
                                              juce::AudioProcessor::WrapperType wrapperType,
                                              double sampleRate,
                                              int blockSize,
                                              const juce::String& sessionDiagnostics,
                                              const juce::String& mismatchWarning)
{
    juce::String out;
    out << "============================================================\n"
        << pluginName << " Diagnostic Report\n"
        << "============================================================\n"
        << "Generated UTC : " << juce::Time::getCurrentTime().toISO8601(true) << "\n"
        << "Plugin Version: " << pluginVersion << "\n"
        << "IPC Protocol  : v" << static_cast<int>(aiautopan::MixBusIPC::kVersion) << "\n"
        << "Wrapper Type  : " << juce::AudioProcessor::getWrapperTypeDescription(wrapperType) << "\n"
        << "Host SampleRt : " << juce::String(sampleRate, 1) << " Hz\n"
        << "Host BlockSize: " << blockSize << " samples\n"
        << "OS            : " << juce::SystemStats::getOperatingSystemName()
        << (juce::SystemStats::isOperatingSystem64Bit() ? " (64-bit)" : " (32-bit)") << "\n"
        << "CPU           : " << juce::SystemStats::getCpuModel()
        << " (" << juce::SystemStats::getNumCpus() << " logical cores)\n";

    if (mismatchWarning.isNotEmpty())
        out << "Link Warning  : " << mismatchWarning << "\n";

    out << "\n--- Session Diagnostics ---\n"
        << sessionDiagnostics << "\n\n"
        << "(No audio data, stems, or license secrets are included in this report.)\n";
    return out;
}

inline void launchReleasesUpdateCheck()
{
    static constexpr const char* kReleasesUrl = "https://github.com/Grouvya/SmartassVST/releases";
    const juce::URL url(kReleasesUrl);
    if (url.getScheme() == "https" && url.getDomain().equalsIgnoreCase("github.com"))
        url.launchInDefaultBrowser();
}

} // namespace aiautopan::ui
