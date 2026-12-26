#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include "../AI/OfflineBatchStemRenderer.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

namespace aiautopan::ui
{

// Lightweight pre-render modal for Standalone drag-and-drop batch stem mixing.
// Inspects file headers (sample rate, channels, duration), highlights alignment/rate mismatches,
// lets users exclude stems, and configures format, individual stems, variants, and tail padding.
class BatchStemInspectorDialog : public juce::Component,
                                 private juce::ListBoxModel
{
public:
    struct StemItem
    {
        juce::File file;
        juce::String summary;
        double sampleRate = 0.0;
        double durationSec = 0.0;
        int channels = 0;
        bool valid = false;
        bool included = true;
    };

    struct LaunchConfig
    {
        std::vector<juce::File> selectedStems;
        BatchOutputFormat format = BatchOutputFormat::Wav24;
        bool exportIndividualStems = false;
        bool exportMixVariants = false;
        bool exportJsonReport = false;
        bool auditionCodecPreview = false;
        float exportTailSeconds = 0.0f;
        std::string neuralStemModelPath;
    };

    using ConfirmCallback = std::function<void(LaunchConfig)>;

    struct InitialOptions
    {
        int formatId = 1;
        bool exportStems = false;
        bool exportVariants = false;
        bool tailPadding = false;
        bool codecPreview = false;
        bool exportJson = false;
    };

    BatchStemInspectorDialog(const std::vector<juce::File>& inputFiles,
                             ConfirmCallback onConfirmFn,
                             const std::string& initialNeuralStemModelPath = {},
                             InitialOptions initialOpts = {})
        : onConfirm(std::move(onConfirmFn)),
          selectedModelPath(initialNeuralStemModelPath)
    {
        juce::AudioFormatManager fm;
        fm.registerBasicFormats();

        double firstRate = 0.0;
        double minDur = 1e12;
        double maxDur = 0.0;
        bool rateMismatch = false;

        items.reserve(inputFiles.size());
        for (const auto& f : inputFiles)
        {
            StemItem item;
            item.file = f;
            std::unique_ptr<juce::AudioFormatReader> reader(fm.createReaderFor(f));
            if (reader != nullptr && reader->sampleRate >= 8000.0 && reader->lengthInSamples > 0
                && reader->numChannels >= 1 && reader->numChannels <= 2)
            {
                item.valid = true;
                item.sampleRate = reader->sampleRate;
                item.durationSec = static_cast<double>(reader->lengthInSamples) / reader->sampleRate;
                item.channels = static_cast<int>(reader->numChannels);
                if (firstRate <= 0.0) firstRate = item.sampleRate;
                else if (std::abs(item.sampleRate - firstRate) > 1.0) rateMismatch = true;
                minDur = std::min(minDur, item.durationSec);
                maxDur = std::max(maxDur, item.durationSec);
                item.summary = f.getFileName() + "  [" + juce::String(item.channels == 1 ? "Mono" : "Stereo")
                    + ", " + juce::String(static_cast<int>(std::llround(item.sampleRate))) + " Hz, "
                    + juce::String(item.durationSec, 1) + "s]";
            }
            else
            {
                item.valid = false;
                item.included = false;
                item.summary = f.getFileName() + "  [UNSUPPORTED / UNREADABLE]";
            }
            items.push_back(std::move(item));
        }

        if (rateMismatch)
            warnings.add("Mixed sample rates detected (stems will be resampled automatically).");
        if (maxDur > 0.0 && minDur < 1e11 && (maxDur - minDur) > 0.15)
            warnings.add("Stem lengths differ by " + juce::String(maxDur - minDur, 2) + " s (shorter stems zero-padded).");

        listBox.setModel(this);
        listBox.setRowHeight(24);
        listBox.setColour(juce::ListBox::backgroundColourId, juce::Colour(0xFF0A0F1A));
        addAndMakeVisible(listBox);

        formatBox.addItem("24-Bit WAV (TPDF Dither + LUFS Target)", 1);
        formatBox.addItem("16-Bit CD WAV (TPDF Dither + LUFS Target)", 2);
        formatBox.addItem("32-Bit IEEE Float WAV (Lossless Archive)", 3);
        formatBox.addItem("24-Bit Lossless FLAC (TPDF Dither + LUFS Target)", 4);
        formatBox.setSelectedId(std::clamp(initialOpts.formatId, 1, 4), juce::dontSendNotification);
        addAndMakeVisible(formatBox);

        exportStemsToggle.setButtonText("Export Individual AI-Mixed Stems");
        exportStemsToggle.setToggleState(initialOpts.exportStems, juce::dontSendNotification);
        addAndMakeVisible(exportStemsToggle);

        exportVariantsToggle.setButtonText("Export Variants (Inst / Vox+ / Acap)");
        exportVariantsToggle.setToggleState(initialOpts.exportVariants, juce::dontSendNotification);
        addAndMakeVisible(exportVariantsToggle);

        tailPaddingToggle.setButtonText("+2s Reverb/Delay Tail Padding");
        tailPaddingToggle.setToggleState(initialOpts.tailPadding, juce::dontSendNotification);
        addAndMakeVisible(tailPaddingToggle);

        codecPreviewToggle.setButtonText("Check Streaming Codec Headroom");
        codecPreviewToggle.setToggleState(initialOpts.codecPreview, juce::dontSendNotification);
        addAndMakeVisible(codecPreviewToggle);

        exportJsonToggle.setButtonText("Export QC Report (.json)");
        exportJsonToggle.setToggleState(initialOpts.exportJson, juce::dontSendNotification);
        addAndMakeVisible(exportJsonToggle);

        if (!selectedModelPath.empty())
        {
            const juce::File initModel(selectedModelPath);
            if (initModel.existsAsFile())
                modelBtn.setButtonText("ONNX: " + initModel.getFileName().substring(0, 12));
            else
                selectedModelPath.clear();
        }
        if (selectedModelPath.empty())
            modelBtn.setButtonText("ONNX Model...");
        modelBtn.setTooltip("Optional: choose a 4-stem ONNX model (.onnx) for single-file neural stem separation.");
        modelBtn.onClick = [this]() {
            modelChooser = std::make_unique<juce::FileChooser>(
                "Select 4-Stem ONNX Model (.onnx)",
                juce::File::getSpecialLocation(juce::File::userDocumentsDirectory),
                "*.onnx");
            juce::Component::SafePointer<BatchStemInspectorDialog> safeThis(this);
            modelChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                [safeThis](const juce::FileChooser& fc) {
                    if (safeThis == nullptr)
                        return;
                    const auto f = fc.getResult();
                    if (f.existsAsFile())
                    {
                        safeThis->selectedModelPath = f.getFullPathName().toStdString();
                        safeThis->modelBtn.setButtonText("ONNX: " + f.getFileName().substring(0, 12));
                    }
                });
        };
        addAndMakeVisible(modelBtn);

        renderBtn.setButtonText("Render Master...");
        renderBtn.onClick = [this]() {
            LaunchConfig cfg;
            for (const auto& it : items)
                if (it.valid && it.included)
                    cfg.selectedStems.push_back(it.file);
            if (cfg.selectedStems.empty())
                return;
            const int fmtId = formatBox.getSelectedId();
            if (fmtId == 2)      cfg.format = BatchOutputFormat::Wav16;
            else if (fmtId == 3) cfg.format = BatchOutputFormat::Wav32Float;
            else if (fmtId == 4) cfg.format = BatchOutputFormat::Flac24;
            else                 cfg.format = BatchOutputFormat::Wav24;
            cfg.exportIndividualStems = exportStemsToggle.getToggleState();
            cfg.exportMixVariants = exportVariantsToggle.getToggleState();
            cfg.exportJsonReport = exportJsonToggle.getToggleState();
            cfg.auditionCodecPreview = codecPreviewToggle.getToggleState();
            cfg.exportTailSeconds = tailPaddingToggle.getToggleState() ? 2.0f : 0.0f;
            cfg.neuralStemModelPath = selectedModelPath;

            auto cb = onConfirm;
            if (auto* dw = findParentComponentOfClass<juce::DialogWindow>())
                dw->exitModalState(1);
            if (cb)
                cb(std::move(cfg));
        };
        addAndMakeVisible(renderBtn);

        cancelBtn.setButtonText("Cancel");
        cancelBtn.onClick = [this]() {
            if (auto* dw = findParentComponentOfClass<juce::DialogWindow>())
                dw->exitModalState(0);
        };
        addAndMakeVisible(cancelBtn);

        setSize(580, 420);
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xFF0F172A));
        auto area = getLocalBounds().reduced(14);
        g.setColour(juce::Colour(0xFF60CDFF));
        g.setFont(juce::FontOptions(15.0f, juce::Font::bold));
        g.drawText("PRE-RENDER STEM INSPECTOR (" + juce::String(static_cast<int>(items.size())) + " FILES)",
                   area.removeFromTop(22), juce::Justification::centredLeft);

        g.setColour(juce::Colour(0xFFAEB8C4));
        g.setFont(juce::FontOptions(11.0f));
        g.drawText("Click any row to toggle Include/Exclude before offline AI mixing and mastering.",
                   area.removeFromTop(18), juce::Justification::centredLeft);

        if (!warnings.isEmpty())
        {
            g.setColour(juce::Colour(0xFFF59E0B));
            g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
            g.drawText("Note: " + warnings.joinIntoString("  |  "),
                       area.removeFromTop(20), juce::Justification::centredLeft, true);
        }
        else if (items.size() == 1 && !selectedModelPath.empty())
        {
            g.setColour(juce::Colour(0xFF10B981));
            g.setFont(juce::FontOptions(11.0f, juce::Font::bold));
            g.drawText("Neural 4-Stem Separation Active (1 stereo mix -> 4 AI stems)",
                       area.removeFromTop(20), juce::Justification::centredLeft, true);
        }
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced(14);
        area.removeFromTop((warnings.isEmpty() && !(items.size() == 1 && !selectedModelPath.empty())) ? 46 : 66);

        auto bottomBtns = area.removeFromBottom(30);
        renderBtn.setBounds(bottomBtns.removeFromRight(140));
        bottomBtns.removeFromRight(8);
        cancelBtn.setBounds(bottomBtns.removeFromRight(90));
        bottomBtns.removeFromRight(8);
        modelBtn.setBounds(bottomBtns.removeFromLeft(130));
        bottomBtns.removeFromLeft(8);
        exportJsonToggle.setBounds(bottomBtns.removeFromLeft(175));

        area.removeFromBottom(8);
        auto optsRow2 = area.removeFromBottom(24);
        exportStemsToggle.setBounds(optsRow2.removeFromLeft(220));
        tailPaddingToggle.setBounds(optsRow2.removeFromLeft(185));
        codecPreviewToggle.setBounds(optsRow2);

        area.removeFromBottom(4);
        auto optsRow1 = area.removeFromBottom(26);
        formatBox.setBounds(optsRow1.removeFromLeft(280));
        optsRow1.removeFromLeft(10);
        exportVariantsToggle.setBounds(optsRow1);

        area.removeFromBottom(8);
        listBox.setBounds(area);
    }

private:
    int getNumRows() override { return static_cast<int>(items.size()); }

    void paintListBoxItem(int row, juce::Graphics& g, int width, int height, bool selected) override
    {
        if (row < 0 || row >= static_cast<int>(items.size()))
            return;
        const auto& it = items[static_cast<size_t>(row)];
        g.fillAll(selected ? juce::Colour(0xFF1E293B) : (row % 2 == 0 ? juce::Colour(0xFF0C1220) : juce::Colour(0xFF101829)));
        g.setColour(!it.valid ? juce::Colour(0xFFF43F5E) : (it.included ? juce::Colour(0xFF10B981) : juce::Colour(0xFF64748B)));
        g.setFont(juce::FontOptions(11.5f, juce::Font::bold));
        g.drawText(it.included ? "[x]" : "[ ]", 8, 0, 26, height, juce::Justification::centredLeft);
        g.setColour(!it.valid ? juce::Colour(0xFFF43F5E) : (it.included ? juce::Colour(0xFFF4F7FA) : juce::Colour(0xFF64748B)));
        g.setFont(juce::FontOptions(11.5f));
        g.drawText(it.summary, 36, 0, width - 44, height, juce::Justification::centredLeft, true);
    }

    void listBoxItemClicked(int row, const juce::MouseEvent&) override
    {
        if (row < 0 || row >= static_cast<int>(items.size()))
            return;
        auto& it = items[static_cast<size_t>(row)];
        if (it.valid)
        {
            it.included = !it.included;
            listBox.repaintRow(row);
        }
    }

    std::vector<StemItem> items;
    juce::StringArray warnings;
    ConfirmCallback onConfirm;
    juce::ListBox listBox;
    juce::ComboBox formatBox;
    juce::ToggleButton exportStemsToggle;
    juce::ToggleButton exportVariantsToggle;
    juce::ToggleButton tailPaddingToggle;
    juce::ToggleButton codecPreviewToggle;
    juce::ToggleButton exportJsonToggle;
    juce::TextButton modelBtn;
    juce::TextButton renderBtn;
    juce::TextButton cancelBtn;
    std::string selectedModelPath;
    std::unique_ptr<juce::FileChooser> modelChooser;
};

} // namespace aiautopan::ui
