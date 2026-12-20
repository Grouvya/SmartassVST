#include <juce_audio_utils/juce_audio_utils.h>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace
{

class TestPlayHead final : public juce::AudioPlayHead
{
public:
    juce::Optional<PositionInfo> getPosition() const override { return position; }
    PositionInfo position;
};

juce::AudioProcessorParameter* findParameter(juce::AudioPluginInstance& plugin, const juce::String& name)
{
    for (auto* parameter : plugin.getParameters())
        if (parameter->getName(128) == name)
            return parameter;
    return nullptr;
}

bool processBlock(juce::AudioPluginInstance& plugin, int samples = 256)
{
    juce::AudioBuffer<float> audio(2, samples);
    for (int channel = 0; channel < 2; ++channel)
        for (int sample = 0; sample < audio.getNumSamples(); ++sample)
            audio.setSample(channel, sample, 0.1f * std::sin(0.1f * static_cast<float>(sample)));
    juce::MidiBuffer midi;
    plugin.processBlock(audio, midi);
    for (int channel = 0; channel < 2; ++channel)
        for (int sample = 0; sample < audio.getNumSamples(); ++sample)
            if (!std::isfinite(audio.getSample(channel, sample)))
            {
                std::cerr << "Hosted audio output was not finite.\n";
                return false;
            }
    return true;
}

}

int main(int argc, char* argv[])
{
    if (argc != 2)
    {
        std::cerr << "Pass the VST3 bundle path.\n";
        return 1;
    }
    juce::ScopedJuceInitialiser_GUI gui;
    juce::AudioPluginFormatManager formats;
    auto vst3 = std::make_unique<juce::VST3PluginFormat>();
    auto* format = vst3.get();
    formats.addFormat(vst3.release());
    juce::OwnedArray<juce::PluginDescription> descriptions;
    format->findAllTypesForFile(descriptions, juce::File(argv[1]).getFullPathName());
    if (descriptions.size() != 1)
    {
        std::cerr << "Could not discover exactly one VST3 plugin.\n";
        return 1;
    }
    juce::String error;
    auto original = formats.createPluginInstance(*descriptions[0], 48000.0, 256, error);
    if (!original)
    {
        std::cerr << "Could not create plugin: " << error << '\n';
        return 1;
    }
    auto* mode = findParameter(*original, "AI Mode");
    auto* pan = findParameter(*original, "Manual Pan");
    auto* lookahead = findParameter(*original, "3ms Lookahead Dynamics");
    auto* economy = findParameter(*original, "Economy Background Analysis");
    auto* sectionTime = findParameter(*original, "Section Transition Time");
    auto* sectionScene = findParameter(*original, "Section Scene Selection");
    if (!mode || !pan || !lookahead || !economy || !sectionTime || !sectionScene)
    {
        std::cerr << "Required host parameters were not exposed.\n";
        return 1;
    }
    mode->setValueNotifyingHost(1.0f);
    pan->setValueNotifyingHost(0.675f);
    lookahead->setValueNotifyingHost(1.0f);
    economy->setValueNotifyingHost(1.0f);
    sectionTime->setValueNotifyingHost(0.5f);
    sectionScene->setValueNotifyingHost(2.0f / 3.0f);
    original->prepareToPlay(48000.0, 256);
    {
        std::unique_ptr<juce::AudioProcessorEditor> editor(original->createEditor());
        if (!editor || editor->getWidth() <= 0 || editor->getHeight() <= 0)
        {
            std::cerr << "Hosted editor could not be created.\n";
            return 1;
        }
    }
    if (!processBlock(*original))
        return 1;
    const int latency = original->getLatencySamples();
    juce::MemoryBlock state;
    original->getStateInformation(state);
    auto restored = formats.createPluginInstance(*descriptions[0], 48000.0, 256, error);
    if (!restored || state.isEmpty())
    {
        std::cerr << "Could not create the restored plugin: " << error << '\n';
        return 1;
    }
    restored->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    restored->prepareToPlay(48000.0, 256);
    auto* restoredPan = findParameter(*restored, "Manual Pan");
    auto* restoredMode = findParameter(*restored, "AI Mode");
    auto* restoredLookahead = findParameter(*restored, "3ms Lookahead Dynamics");
    auto* restoredEconomy = findParameter(*restored, "Economy Background Analysis");
    auto* restoredSectionTime = findParameter(*restored, "Section Transition Time");
    auto* restoredSectionScene = findParameter(*restored, "Section Scene Selection");
    if (!restoredPan || !restoredMode || !restoredLookahead || !restoredEconomy || !restoredSectionTime
        || !restoredSectionScene || !processBlock(*restored)
        || std::abs(restoredPan->getValue() - 0.675f) > 0.01f
        || restoredMode->getValue() < 0.99f || restoredLookahead->getValue() < 0.99f
        || restoredEconomy->getValue() < 0.99f
        || std::abs(restoredSectionTime->getValue() - 0.5f) > 0.001f
        || std::abs(restoredSectionScene->getValue() - 2.0f / 3.0f) > 0.001f
        || latency <= 0 || restored->getLatencySamples() != latency)
    {
        std::cerr << "Hosted state, parameter or latency roundtrip failed.\n";
        return 1;
    }
    restoredPan->setValueNotifyingHost(0.25f);
    restoredEconomy->setValueNotifyingHost(0.0f);
    restoredSectionScene->setValueNotifyingHost(1.0f);
    if (!processBlock(*restored) || std::abs(restoredPan->getValue() - 0.25f) > 0.01f
        || restoredEconomy->getValue() > 0.01f || restoredSectionScene->getValue() < 0.99f)
    {
        std::cerr << "Hosted parameter automation failed.\n";
        return 1;
    }
    {
        juce::AudioBuffer<float> silent(2, 256);
        juce::MidiBuffer midi;
        for (int i = 0; i < 2; ++i)
        {
            silent.clear();
            original->processBlock(silent, midi);
        }
        silent.clear();
        silent.setSample(0, 0, 0.5f);
        silent.setSample(1, 0, -0.25f);
        original->processBlockBypassed(silent, midi);
        for (int i = 0; i < silent.getNumSamples(); ++i)
        {
            const float expectedL = i == latency ? 0.5f : 0.0f;
            const float expectedR = i == latency ? -0.25f : 0.0f;
            if (std::abs(silent.getSample(0, i) - expectedL) > 1.0e-6f
                || std::abs(silent.getSample(1, i) - expectedR) > 1.0e-6f)
            {
                std::cerr << "Hosted bypass did not preserve the reported latency.\n";
                return 1;
            }
        }
        {
            juce::MidiBuffer midi;
            juce::AudioBuffer<float> silence(2, 256);
            for (int i = 0; i < (latency / 256) + 2; ++i)
            {
                silence.clear();
                original->processBlock(silence, midi);
            }
            const int beforeSwitch = std::min(17, latency);
            juce::AudioBuffer<float> pulse(2, beforeSwitch);
            pulse.clear();
            pulse.setSample(0, 0, 0.5f);
            pulse.setSample(1, 0, -0.25f);
            original->processBlock(pulse, midi);
            juce::AudioBuffer<float> bypassed(2, latency + 1);
            bypassed.clear();
            original->processBlockBypassed(bypassed, midi);
            for (int i = 0; i < bypassed.getNumSamples(); ++i)
            {
                const float expectedL = i == latency - beforeSwitch ? 0.5f : 0.0f;
                const float expectedR = i == latency - beforeSwitch ? -0.25f : 0.0f;
                if (std::abs(bypassed.getSample(0, i) - expectedL) > 1.0e-6f
                    || std::abs(bypassed.getSample(1, i) - expectedR) > 1.0e-6f)
                {
                    std::cerr << "Hosted bypass transition lost the delayed input history.\n";
                    return 1;
                }
            }
        }
    }
    for (const int blockSize : { 1, 31, 128, 256 })
        if (!processBlock(*restored, blockSize))
            return 1;
    restoredLookahead->setValueNotifyingHost(0.0f);
    if (!processBlock(*restored) || restored->getLatencySamples() >= latency)
    {
        std::cerr << "Hosted lookahead latency did not update after automation.\n";
        return 1;
    }
    restored->releaseResources();
    restored->setNonRealtime(true);
    restored->prepareToPlay(48000.0, 256);
    TestPlayHead playHead;
    playHead.position.setBpm(120.0);
    playHead.position.setIsPlaying(true);
    playHead.position.setIsLooping(true);
    playHead.position.setLoopPoints(juce::AudioPlayHead::LoopPoints { 0.0, 4.0 });
    restored->setPlayHead(&playHead);
    for (const double ppq : { 3.9, 0.0, 0.25, 2.0 })
    {
        playHead.position.setPpqPosition(ppq);
        playHead.position.setTimeInSamples(static_cast<int64_t>(ppq * 24000.0));
        if (!processBlock(*restored, 128))
            return 1;
    }
    playHead.position.setIsPlaying(false);
    if (!processBlock(*restored))
        return 1;
    restored->setPlayHead(nullptr);
    for (const int blockSize : { 31, 128, 256 })
        if (!processBlock(*restored, blockSize))
            return 1;
    for (const double sampleRate : { 44100.0, 96000.0 })
    {
        restored->releaseResources();
        restored->setNonRealtime(false);
        restored->prepareToPlay(sampleRate, 256);
        if (!processBlock(*restored, 128))
            return 1;
    }
    original->releaseResources();
    restored->releaseResources();
    std::cout << "Hosted VST3 roundtrip passed.\n";
    return 0;
}
