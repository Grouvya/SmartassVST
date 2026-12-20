#pragma once

#include <juce_core/juce_core.h>
#include "LicenseManager.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace aiautopan
{

struct DemoTrialStatus
{
    bool demoModeActive = false;
    bool expired = false;
    bool unlockedByLicense = false;
    int daysRemaining = 14;
    int64_t firstRunEpochSec = 0;
    int64_t elapsedSec = 0;
};

class DemoTrialManager
{
public:
    static constexpr int kTrialDays = 14;
    static constexpr int64_t kSecondsPerDay = 86400LL;
    static constexpr int64_t kTrialDurationSec = static_cast<int64_t>(kTrialDays) * kSecondsPerDay;
    static constexpr int64_t kClockRollbackToleranceSec = 3600LL; // 1 hour DST / NTP tolerance

    static juce::File getDefaultTrialFile()
    {
        return juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
            .getChildFile("Grouvya")
            .getChildFile("SmartassVST")
            .getChildFile("demo_trial.dat");
    }

    static DemoTrialStatus checkAndUpdate()
    {
#if defined(SMARTASS_DEMO_VERSION) && SMARTASS_DEMO_VERSION
        if (LicenseManager::hasValidActivatedLicense())
        {
            DemoTrialStatus st;
            st.demoModeActive = false;
            st.expired = false;
            st.unlockedByLicense = true;
            st.daysRemaining = kTrialDays;
            return st;
        }
        const int64_t nowSec = juce::Time::getCurrentTime().toMilliseconds() / 1000LL;
        return evaluate(getDefaultTrialFile(), nowSec, true);
#else
        DemoTrialStatus st;
        st.demoModeActive = false;
        st.expired = false;
        st.daysRemaining = kTrialDays;
        return st;
#endif
    }

    static DemoTrialStatus evaluate(const juce::File& stateFile, int64_t nowEpochSec, bool useRegistry)
    {
        DemoTrialStatus status;
        status.demoModeActive = true;

        if (nowEpochSec <= 0)
            nowEpochSec = 1;

        TrialRecord rec {};
        bool haveRecord = readFromFile(stateFile, rec);

#if JUCE_WINDOWS
        if (useRegistry)
        {
            TrialRecord regRec {};
            if (readFromRegistry(regRec))
            {
                if (!haveRecord)
                {
                    rec = regRec;
                    haveRecord = true;
                }
                else
                {
                    // Merge dual anchors conservatively so deleting one cannot reset the trial
                    if (regRec.firstRunSec > 0 && (rec.firstRunSec <= 0 || regRec.firstRunSec < rec.firstRunSec))
                        rec.firstRunSec = regRec.firstRunSec;
                    if (regRec.lastSeenSec > rec.lastSeenSec)
                        rec.lastSeenSec = regRec.lastSeenSec;
                    if (regRec.expired != 0)
                        rec.expired = 1;
                }
            }
        }
#else
        juce::ignoreUnused(useRegistry);
#endif

        if (!haveRecord || rec.firstRunSec <= 0)
        {
            rec.magic = kMagic;
            rec.firstRunSec = nowEpochSec;
            rec.lastSeenSec = nowEpochSec;
            rec.expired = 0;
        }
        else
        {
            // Detect significant backward clock tampering (> 1 hour behind last seen timestamp)
            if (nowEpochSec + kClockRollbackToleranceSec < rec.lastSeenSec)
                rec.expired = 1;

            if (nowEpochSec > rec.lastSeenSec)
                rec.lastSeenSec = nowEpochSec;
        }

        const int64_t highWaterNow = std::max(nowEpochSec, rec.lastSeenSec);
        const int64_t elapsed = std::max<int64_t>(0, highWaterNow - rec.firstRunSec);

        if (elapsed >= kTrialDurationSec)
            rec.expired = 1;

        rec.magic = kMagic;
        rec.checksum = computeChecksum(rec);

        writeToFile(stateFile, rec);
#if JUCE_WINDOWS
        if (useRegistry)
            writeToRegistry(rec);
#endif

        status.firstRunEpochSec = rec.firstRunSec;
        status.elapsedSec = elapsed;
        status.expired = (rec.expired != 0);
        if (status.expired)
        {
            status.daysRemaining = 0;
        }
        else
        {
            const int64_t remSec = std::max<int64_t>(0, kTrialDurationSec - elapsed);
            status.daysRemaining = std::clamp(
                static_cast<int>((remSec + kSecondsPerDay - 1) / kSecondsPerDay),
                1,
                kTrialDays);
        }

        return status;
    }

private:
    static constexpr uint32_t kMagic = 0x534D5254U; // 'SMRT'
    static constexpr uint64_t kObfuscateKey = 0xA7C6D91C5E3B4F29ULL;

    struct TrialRecord
    {
        uint32_t magic = kMagic;
        uint32_t expired = 0;
        int64_t firstRunSec = 0;
        int64_t lastSeenSec = 0;
        uint64_t checksum = 0;
    };

    static uint64_t computeChecksum(const TrialRecord& r) noexcept
    {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(static_cast<uint64_t>(r.magic));
        mix(static_cast<uint64_t>(r.expired));
        mix(static_cast<uint64_t>(r.firstRunSec));
        mix(static_cast<uint64_t>(r.lastSeenSec));
        mix(kObfuscateKey);
        return h;
    }

    static bool decodeRecord(const juce::MemoryBlock& mb, TrialRecord& out) noexcept
    {
        if (mb.getSize() != sizeof(TrialRecord))
            return false;
        TrialRecord raw {};
        std::memcpy(&raw, mb.getData(), sizeof(TrialRecord));
        raw.firstRunSec ^= static_cast<int64_t>(kObfuscateKey);
        raw.lastSeenSec ^= static_cast<int64_t>(kObfuscateKey ^ 0x55AA55AA55AA55AAULL);
        if (raw.magic != kMagic)
            return false;
        if (computeChecksum(raw) != raw.checksum)
            return false;
        out = raw;
        return true;
    }

    static juce::MemoryBlock encodeRecord(const TrialRecord& r)
    {
        TrialRecord enc = r;
        enc.checksum = computeChecksum(r);
        enc.firstRunSec ^= static_cast<int64_t>(kObfuscateKey);
        enc.lastSeenSec ^= static_cast<int64_t>(kObfuscateKey ^ 0x55AA55AA55AA55AAULL);
        return juce::MemoryBlock(&enc, sizeof(TrialRecord));
    }

    static bool readFromFile(const juce::File& file, TrialRecord& out)
    {
        if (!file.existsAsFile())
            return false;
        juce::MemoryBlock mb;
        if (!file.loadFileAsData(mb))
            return false;
        return decodeRecord(mb, out);
    }

    static void writeToFile(const juce::File& file, const TrialRecord& rec)
    {
        const auto parent = file.getParentDirectory();
        if (!parent.exists())
            parent.createDirectory();
        const auto mb = encodeRecord(rec);
        file.replaceWithData(mb.getData(), mb.getSize());
    }

#if JUCE_WINDOWS
    static juce::String getRegistryValuePath()
    {
        return "HKEY_CURRENT_USER\\Software\\Grouvya\\SmartassVST\\DemoToken";
    }

    static bool readFromRegistry(TrialRecord& out)
    {
        const auto b64 = juce::WindowsRegistry::getValue(getRegistryValuePath(), {});
        if (b64.isEmpty())
            return false;
        juce::MemoryBlock mb;
        if (!mb.fromBase64Encoding(b64))
            return false;
        return decodeRecord(mb, out);
    }

    static void writeToRegistry(const TrialRecord& rec)
    {
        const auto mb = encodeRecord(rec);
        juce::WindowsRegistry::setValue(getRegistryValuePath(), mb.toBase64Encoding());
    }
#endif
};

} // namespace aiautopan
