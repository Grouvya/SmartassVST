#include "AI/BatchReportJson.h"
#include "AI/OfflineBatchStemRenderer.h"
#include <juce_audio_utils/juce_audio_utils.h>

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

namespace
{

void printUsage()
{
    std::cout
        << "SmartassBatchCLI --analyze <stem-folder> --target <club|soundcloud|streaming|video> "
           "--out <master-file> [--format <wav24|wav16|wav32|flac24>] [--export-stems]\n"
           "   or: SmartassBatchCLI --input <stem-file> [--input <stem-file> ...] "
           "--target <target> --out <master-file>\n"
           "Options:\n"
           "  --genre <techno|edm|dnb|synthwave|pop|hiphop|rock|cinematic>  Genre profile (default pop)\n"
           "  --closed-loop <0-3>      Measure-and-correct renders (default 1; 0 renders once)\n"
           "  --report <file.json>     Write loudness, stereo, role and per-stem decision details as JSON\n"
           "  --learned-roles <file>   Apply role corrections saved by the plugin\n"
           "  --no-normalize           Skip exact loudness normalization\n"
           "The command analyzes and mixes the selected stems, then writes the master render.\n";
}

bool parseGenre(const juce::String& text, aiautopan::GenreProfile& genre)
{
    const auto value = text.toLowerCase();
    if (value == "techno" || value == "house")
        genre = aiautopan::GenreProfile::TechnoHouse;
    else if (value == "edm" || value == "trance")
        genre = aiautopan::GenreProfile::MelodicEDM;
    else if (value == "dnb" || value == "dubstep" || value == "trap")
        genre = aiautopan::GenreProfile::DnBDubstepTrap;
    else if (value == "synthwave" || value == "ambient")
        genre = aiautopan::GenreProfile::SynthwaveAmbient;
    else if (value == "pop" || value == "rnb")
        genre = aiautopan::GenreProfile::PopRnBVocal;
    else if (value == "hiphop" || value == "drill")
        genre = aiautopan::GenreProfile::HipHop808Drill;
    else if (value == "rock" || value == "indie")
        genre = aiautopan::GenreProfile::RockIndieLive;
    else if (value == "cinematic" || value == "orchestral")
        genre = aiautopan::GenreProfile::CinematicOrchestral;
    else
        return false;
    return true;
}

bool parseTarget(const juce::String& text, aiautopan::LoudnessTarget& target)
{
    const auto value = text.toLowerCase();
    if (value == "club")
        target = aiautopan::LoudnessTarget::ClubPA;
    else if (value == "soundcloud")
        target = aiautopan::LoudnessTarget::SoundCloud;
    else if (value == "streaming")
        target = aiautopan::LoudnessTarget::Streaming;
    else if (value == "video")
        target = aiautopan::LoudnessTarget::OnlineVideo;
    else
        return false;
    return true;
}

bool parseFormat(const juce::String& text, aiautopan::BatchOutputFormat& format)
{
    const auto value = text.toLowerCase();
    if (value == "wav24")
        format = aiautopan::BatchOutputFormat::Wav24;
    else if (value == "wav16")
        format = aiautopan::BatchOutputFormat::Wav16;
    else if (value == "wav32")
        format = aiautopan::BatchOutputFormat::Wav32Float;
    else if (value == "flac24")
        format = aiautopan::BatchOutputFormat::Flac24;
    else
        return false;
    return true;
}

bool isAudioFile(const juce::File& file)
{
    const auto extension = file.getFileExtension().toLowerCase();
    return extension == ".wav" || extension == ".aif" || extension == ".aiff"
        || extension == ".flac" || extension == ".mp3";
}

}

int main(int argc, char* argv[])
{
    std::vector<juce::File> inputFiles;
    juce::File outputFile;
    juce::File reportFile;
    bool hasOutputFile = false;
    bool hasReportFile = false;
    aiautopan::BatchRenderOptions options;
    options.genre = aiautopan::GenreProfile::PopRnBVocal;
    options.closedLoopPasses = 1;

    for (int i = 1; i < argc; ++i)
    {
        const auto argument = juce::String::fromUTF8(argv[i]);
        const auto readValue = [&]() -> juce::String {
            if (i + 1 >= argc)
                return {};
            return juce::String::fromUTF8(argv[++i]);
        };

        if (argument == "--help" || argument == "-h")
        {
            printUsage();
            return 0;
        }
        if (argument == "--input")
        {
            const auto path = readValue();
            if (path.isEmpty())
            {
                std::cerr << "Missing path after --input.\n";
                return 2;
            }
            inputFiles.emplace_back(path);
        }
        else if (argument == "--analyze" || argument == "--folder")
        {
            const auto path = readValue();
            const juce::File folder(path);
            if (path.isEmpty() || !folder.isDirectory())
            {
                std::cerr << "The stem folder does not exist: " << path << "\n";
                return 2;
            }
            juce::Array<juce::File> children;
            folder.findChildFiles(children, juce::File::findFiles, false);
            for (const auto& file : children)
                if (isAudioFile(file))
                    inputFiles.push_back(file);
        }
        else if (argument == "--out")
        {
            const auto path = readValue();
            if (path.isEmpty())
            {
                std::cerr << "Missing path after --out.\n";
                return 2;
            }
            outputFile = juce::File(path);
            hasOutputFile = true;
        }
        else if (argument == "--target")
        {
            if (!parseTarget(readValue(), options.loudnessTarget))
            {
                std::cerr << "Invalid target; use club, soundcloud, streaming, or video.\n";
                return 2;
            }
        }
        else if (argument == "--format")
        {
            if (!parseFormat(readValue(), options.format))
            {
                std::cerr << "Invalid format; use wav24, wav16, wav32, or flac24.\n";
                return 2;
            }
        }
        else if (argument == "--export-stems")
            options.exportIndividualStems = true;
        else if (argument == "--no-normalize")
            options.normalizeExactLufs = false;
        else if (argument == "--genre")
        {
            if (!parseGenre(readValue(), options.genre))
            {
                std::cerr << "Invalid genre; use techno, edm, dnb, synthwave, pop, hiphop, rock, or cinematic.\n";
                return 2;
            }
        }
        else if (argument == "--closed-loop")
        {
            const auto text = readValue();
            if (text.isEmpty() || !text.containsOnly("0123456789") || text.length() > 1 || text.getIntValue() > 3)
            {
                std::cerr << "Invalid --closed-loop value; use 0, 1, 2, or 3.\n";
                return 2;
            }
            options.closedLoopPasses = text.getIntValue();
        }
        else if (argument == "--report")
        {
            const auto path = readValue();
            if (path.isEmpty())
            {
                std::cerr << "Missing path after --report.\n";
                return 2;
            }
            reportFile = juce::File(path);
            hasReportFile = true;
        }
        else if (argument == "--learned-roles")
        {
            const auto path = readValue();
            const juce::File file(path);
            if (path.isEmpty() || !file.existsAsFile() || file.getSize() > 256 * 1024)
            {
                std::cerr << "The learned-roles file is missing or larger than 256 KB: " << path << "\n";
                return 2;
            }
            options.learnedRoles = std::make_shared<const aiautopan::RoleCorrectionStore>(
                aiautopan::RoleCorrectionStore::parse(file.loadFileAsString().toStdString()));
        }
        else
        {
            std::cerr << "Unknown option: " << argument << "\n";
            printUsage();
            return 2;
        }
    }

    if (inputFiles.empty() || !hasOutputFile)
    {
        printUsage();
        return 2;
    }

    std::sort(inputFiles.begin(), inputFiles.end(), [](const juce::File& left, const juce::File& right) {
        return left.getFullPathName().compareIgnoreCase(right.getFullPathName()) < 0;
    });

    if (hasReportFile)
    {
        const bool collides = reportFile == outputFile
            || std::find(inputFiles.begin(), inputFiles.end(), reportFile) != inputFiles.end();
        if (collides)
        {
            std::cerr << "The report file must not be an input stem or the master output.\n";
            return 2;
        }
    }

    juce::ScopedJuceInitialiser_GUI juceInitialiser;
    const auto result = aiautopan::OfflineBatchStemRenderer::renderStemsBatch(inputFiles, outputFile, options);
    if (!result.summaryReport.empty())
        std::cout << result.summaryReport << '\n';
    if (!result.success)
        return result.cancelled ? 3 : 1;

    std::cout << "Master: " << outputFile.getFullPathName() << '\n'
              << "Integrated loudness: " << result.masterIntegratedLufs << " LUFS-I\n"
              << "True peak: " << result.masterMaxTruePeakDbTp << " dBTP\n";
    if (result.closedLoopRenders > 0)
    {
        std::cout << "Closed loop: " << result.closedLoopRenders << " measured render(s), "
                  << (result.appliedCorrection.needed ? "correction applied" : "baseline kept") << '\n';
        for (const auto& reason : result.appliedCorrection.reasons)
            std::cout << "  - " << reason << '\n';
    }

    if (hasReportFile)
    {
        const auto json = aiautopan::buildBatchReportJson(result, inputFiles, outputFile, options);
        if (!reportFile.getParentDirectory().createDirectory() || !reportFile.replaceWithText(json))
        {
            std::cerr << "Could not write the report: " << reportFile.getFullPathName() << '\n';
            return 4;
        }
        std::cout << "Report: " << reportFile.getFullPathName() << '\n';
    }
    return 0;
}
