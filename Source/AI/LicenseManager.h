#pragma once

#include "Ed25519Crypto.h"
#include <juce_core/juce_core.h>

#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>

namespace aiautopan
{

class LicenseManager
{
public:
    static constexpr size_t kPayloadBytes = 16;
    static constexpr size_t kSignatureBytes = 64;
    static constexpr size_t kTokenBinaryBytes = kPayloadBytes + kSignatureBytes; // 80 bytes

    // Official Grouvya! Ed25519 32-byte Public Key (private seed exists ONLY in Tools/SmartassKeygen.cpp)
    static constexpr std::array<uint8_t, 32> kOfficialPublicKey = {
        0xA2, 0xC6, 0x64, 0x55, 0x8B, 0x7E, 0xF8, 0x43,
        0xD3, 0xDC, 0xD5, 0xBB, 0x4D, 0x0D, 0xB0, 0xC0,
        0x9E, 0xD4, 0x6B, 0x27, 0x5B, 0x0E, 0x9C, 0xB4,
        0x84, 0x57, 0x40, 0xE6, 0xB2, 0x59, 0xE7, 0xCE
    };

    struct DecodedLicense
    {
        bool valid = false;
        uint8_t edition = 0;
        uint8_t versionMajor = 0;
        uint16_t serialSeq = 0;
        uint64_t customerHash = 0;
    };

    static uint64_t hashCustomerIdentity(const std::string& rawIdentity) noexcept
    {
        std::string norm;
        norm.reserve(rawIdentity.size());
        for (unsigned char ch : rawIdentity)
        {
            if (!std::isspace(ch))
                norm.push_back(static_cast<char>(std::tolower(ch)));
        }
        if (norm.empty())
            return 0ULL;

        uint64_t h = 14695981039346656037ULL;
        for (unsigned char ch : norm)
        {
            h ^= static_cast<uint64_t>(ch);
            h *= 1099511628211ULL;
        }
        return h;
    }

    static void buildPayload(uint8_t outPayload[kPayloadBytes],
                             uint8_t edition,
                             uint8_t versionMajor,
                             uint16_t serialSeq,
                             uint64_t customerHash) noexcept
    {
        outPayload[0] = 'S';
        outPayload[1] = 'M';
        outPayload[2] = '4';
        outPayload[3] = '2';
        outPayload[4] = edition;
        outPayload[5] = versionMajor;
        outPayload[6] = static_cast<uint8_t>(serialSeq & 0xFFU);
        outPayload[7] = static_cast<uint8_t>((serialSeq >> 8) & 0xFFU);
        for (int i = 0; i < 8; ++i)
            outPayload[8 + i] = static_cast<uint8_t>((customerHash >> (8 * i)) & 0xFFULL);
    }

    static std::string createSignedKeyWithSecret(const uint8_t secretKey[64],
                                                 const std::string& customerEmail = "",
                                                 uint16_t serialSeq = 1,
                                                 uint8_t edition = 1)
    {
        uint8_t bin[kTokenBinaryBytes] {};
        buildPayload(bin, edition, 42, serialSeq, hashCustomerIdentity(customerEmail));
        ed25519::signDetached(bin + kPayloadBytes, bin, kPayloadBytes, secretKey);
        return "SMRT1-" + encodeBase64Url(bin, kTokenBinaryBytes);
    }

    static std::string extractKeyToken(const std::string& rawKey)
    {
        const std::string prefix = "SMRT1-";
        // Find case-insensitive "SMRT1-" anywhere inside pasted text (handles JSON, quotes, headers, email body)
        size_t startPos = std::string::npos;
        for (size_t i = 0; i + prefix.size() <= rawKey.size(); ++i)
        {
            bool match = true;
            for (size_t j = 0; j < prefix.size(); ++j)
            {
                if (std::toupper(static_cast<unsigned char>(rawKey[i + j])) != prefix[j])
                {
                    match = false;
                    break;
                }
            }
            if (match)
            {
                startPos = i;
                break;
            }
        }
        if (startPos == std::string::npos)
            return {};

        auto isB64Char = [](unsigned char c) noexcept {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
                || c == '-' || c == '_' || c == '+' || c == '/' || c == '=';
        };

        std::string token = prefix;
        token.reserve(prefix.size() + 112);
        for (size_t i = startPos + prefix.size(); i < rawKey.size(); ++i)
        {
            const unsigned char ch = static_cast<unsigned char>(rawKey[i]);
            if (std::isspace(ch))
                continue; // Tolerate line-wrapping or pasted spaces inside the key
            if (!isB64Char(ch))
                break; // Stop cleanly at trailing quote, comma, brace, etc.
            token.push_back(static_cast<char>(ch));
            if (token.size() >= prefix.size() + 107)
                break;
        }
        return token;
    }

    static DecodedLicense verifyKeyString(const std::string& rawKey,
                                          const uint8_t publicKey[32] = kOfficialPublicKey.data()) noexcept
    {
        DecodedLicense res;
        const std::string cleaned = extractKeyToken(rawKey);

        const std::string prefix = "SMRT1-";
        if (cleaned.size() <= prefix.size())
            return res;

        std::array<uint8_t, kTokenBinaryBytes> bin {};
        if (!decodeBase64Url(cleaned.substr(prefix.size()), bin.data(), kTokenBinaryBytes))
            return res;

        if (bin[0] != 'S' || bin[1] != 'M' || bin[2] != '4' || bin[3] != '2')
            return res;
        if (bin[4] == 0)
            return res;

        if (!ed25519::verifyDetached(bin.data() + kPayloadBytes, bin.data(), kPayloadBytes, publicKey))
            return res;

        res.valid = true;
        res.edition = bin[4];
        res.versionMajor = bin[5];
        res.serialSeq = static_cast<uint16_t>(bin[6]) | (static_cast<uint16_t>(bin[7]) << 8);
        uint64_t h = 0;
        for (int i = 0; i < 8; ++i)
            h |= (static_cast<uint64_t>(bin[8 + i]) << (8 * i));
        res.customerHash = h;
        return res;
    }

    static juce::File getDefaultLicenseFile()
    {
        return juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
            .getChildFile("Grouvya")
            .getChildFile("SmartassVST")
            .getChildFile("license.key");
    }

    static bool activateAndPersistKey(const juce::String& keyText)
    {
        const std::string token = extractKeyToken(keyText.toStdString());
        const auto dec = verifyKeyString(token);
        if (!dec.valid)
            return false;

        const juce::String canonicalKey(token);
        const auto licFile = getDefaultLicenseFile();
        const auto parent = licFile.getParentDirectory();
        if (!parent.exists())
            parent.createDirectory();
        licFile.replaceWithText(canonicalKey);

#if JUCE_WINDOWS
        juce::WindowsRegistry::setValue("HKEY_CURRENT_USER\\Software\\Grouvya\\SmartassVST\\LicenseKey", canonicalKey);
#endif
        return true;
    }

    static bool hasValidActivatedLicense()
    {
        const auto licFile = getDefaultLicenseFile();
        if (licFile.existsAsFile())
        {
            const auto txt = licFile.loadFileAsString().trim();
            if (verifyKeyString(txt.toStdString()).valid)
                return true;
        }
#if JUCE_WINDOWS
        const auto regTxt = juce::WindowsRegistry::getValue(
            "HKEY_CURRENT_USER\\Software\\Grouvya\\SmartassVST\\LicenseKey", {}).trim();
        if (regTxt.isNotEmpty() && verifyKeyString(regTxt.toStdString()).valid)
            return true;
#endif
        return false;
    }

    static std::string encodeBase64Url(const uint8_t* data, size_t len)
    {
        static constexpr const char kAlphabet[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        std::string out;
        out.reserve(((len + 2) / 3) * 4);
        for (size_t i = 0; i < len; i += 3)
        {
            const uint32_t b0 = data[i];
            const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0U;
            const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0U;
            const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;

            out.push_back(kAlphabet[(triple >> 18) & 0x3FU]);
            out.push_back(kAlphabet[(triple >> 12) & 0x3FU]);
            if (i + 1 < len)
                out.push_back(kAlphabet[(triple >> 6) & 0x3FU]);
            if (i + 2 < len)
                out.push_back(kAlphabet[triple & 0x3FU]);
        }
        return out;
    }

    static bool decodeBase64Url(const std::string& str, uint8_t* outData, size_t expectedLen) noexcept
    {
        auto valOf = [](unsigned char c) noexcept -> int {
            if (c >= 'A' && c <= 'Z') return c - 'A';
            if (c >= 'a' && c <= 'z') return c - 'a' + 26;
            if (c >= '0' && c <= '9') return c - '0' + 52;
            if (c == '-' || c == '+') return 62;
            if (c == '_' || c == '/') return 63;
            return -1;
        };

        std::vector<uint8_t> decoded;
        decoded.reserve((str.size() * 3) / 4 + 3);
        uint32_t buf = 0;
        int bits = 0;
        for (unsigned char c : str)
        {
            if (c == '=')
                break;
            const int v = valOf(c);
            if (v < 0)
                return false;
            buf = (buf << 6) | static_cast<uint32_t>(v);
            bits += 6;
            if (bits >= 8)
            {
                bits -= 8;
                decoded.push_back(static_cast<uint8_t>((buf >> bits) & 0xFFU));
            }
        }
        if (decoded.size() != expectedLen)
            return false;
        std::memcpy(outData, decoded.data(), expectedLen);
        return true;
    }
};

} // namespace aiautopan
