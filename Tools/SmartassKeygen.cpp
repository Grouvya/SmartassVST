// Grouvya! Private Offline Ed25519 License Key Generator for Smartass VST
// NOTE: Keep this tool private (never shipped in the public installer).
// Usage:
//   SmartassKeygen.exe                                      (Interactive Mode + Auto-Clipboard Copy)
//   SmartassKeygen.exe --email buyer@example.com --serial 1001 [--copy]
//   SmartassKeygen.exe --email buyer@example.com --serial 1001 --json
//   SmartassKeygen.exe --batch orders.csv --out issued_keys.csv
//   SmartassKeygen.exe --verify "SMRT1-..."
//   SmartassKeygen.exe --print-pubkey

#include "../Source/AI/Ed25519Crypto.h"
#include "../Source/AI/LicenseManager.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#endif

namespace
{
// Grouvya! master 32-byte Ed25519 private signing seed (NEVER compiled into the VST3 / Standalone binaries)
constexpr std::array<uint8_t, 32> kGrouvyaPrivateSeed = {
    0x47, 0x52, 0x4F, 0x55, 0x56, 0x59, 0x41, 0x21,
    0xEA, 0x91, 0x3C, 0x74, 0xB8, 0x2D, 0x6F, 0x05,
    0x53, 0x4D, 0x41, 0x52, 0x54, 0x41, 0x53, 0x53,
    0x9C, 0x42, 0xE7, 0x19, 0x83, 0x5A, 0xD0, 0x6B
};

std::string trimStr(std::string s)
{
    if (s.size() >= 3 &&
        static_cast<unsigned char>(s[0]) == 0xEF &&
        static_cast<unsigned char>(s[1]) == 0xBB &&
        static_cast<unsigned char>(s[2]) == 0xBF)
    {
        s.erase(0, 3); // Strip Windows UTF-8 BOM
    }
    const auto first = s.find_first_not_of(" \t\r\n\"");
    if (first == std::string::npos)
        return {};
    const auto last = s.find_last_not_of(" \t\r\n\"");
    return s.substr(first, last - first + 1);
}

std::string jsonEscape(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s)
    {
        if (c == '"' || c == '\\') out.push_back('\\');
        if (c >= 0x20) out.push_back(c);
    }
    return out;
}

bool copyToClipboard(const std::string& text)
{
#if defined(_WIN32)
    if (!OpenClipboard(nullptr))
        return false;
    EmptyClipboard();
    HGLOBAL hg = GlobalAlloc(GMEM_MOVEABLE, text.size() + 1);
    if (hg == nullptr)
    {
        CloseClipboard();
        return false;
    }
    if (void* ptr = GlobalLock(hg))
    {
        std::memcpy(ptr, text.c_str(), text.size() + 1);
        GlobalUnlock(hg);
    }
    SetClipboardData(CF_TEXT, hg);
    CloseClipboard();
    return true;
#else
    (void)text;
    return false;
#endif
}

bool runBatchCsv(const uint8_t secKey[64], const std::string& batchCsvPath, const std::string& outCsvPath, uint16_t startSerial)
{
    std::ifstream inFile(batchCsvPath);
    if (!inFile.is_open())
    {
        std::cerr << "ERROR: Could not open batch CSV file: " << batchCsvPath << "\n";
        return false;
    }

    std::ofstream outFile;
    if (!outCsvPath.empty())
    {
        outFile.open(outCsvPath, std::ios::trunc);
        if (!outFile.is_open())
        {
            std::cerr << "ERROR: Could not open output CSV file: " << outCsvPath << "\n";
            return false;
        }
    }
    std::ostream& out = outCsvPath.empty() ? std::cout : outFile;
    out << "email,serial,license_key\n";

    std::string line;
    uint16_t autoSeq = startSerial;
    int generatedCount = 0;
    while (std::getline(inFile, line))
    {
        const std::string cleanLine = trimStr(line);
        if (cleanLine.empty() || cleanLine[0] == '#')
            continue;

        char delim = ',';
        if (cleanLine.find(',') == std::string::npos)
        {
            if (cleanLine.find(';') != std::string::npos) delim = ';';
            else if (cleanLine.find('\t') != std::string::npos) delim = '\t';
        }

        std::stringstream ss(cleanLine);
        std::string colEmail, colSerial;
        std::getline(ss, colEmail, delim);
        std::getline(ss, colSerial, delim);
        colEmail = trimStr(colEmail);
        colSerial = trimStr(colSerial);
        if (colEmail == "email" && (colSerial == "serial" || colSerial.empty()))
            continue; // skip CSV header row

        uint16_t rowSerial = autoSeq++;
        if (!colSerial.empty())
        {
            const int parsed = std::atoi(colSerial.c_str());
            if (parsed > 0)
                rowSerial = static_cast<uint16_t>(std::clamp(parsed, 1, 65535));
        }

        const std::string key = aiautopan::LicenseManager::createSignedKeyWithSecret(secKey, colEmail, rowSerial, 1);
        if (!aiautopan::LicenseManager::verifyKeyString(key).valid)
        {
            std::cerr << "ERROR: Verification failed for row: " << colEmail << "\n";
            return false;
        }
        out << colEmail << "," << rowSerial << "," << key << "\n";
        ++generatedCount;
    }

    if (!outCsvPath.empty())
        std::cout << "Generated " << generatedCount << " signed license keys -> " << outCsvPath << "\n";
    return true;
}

void printUsage()
{
    std::cout << "Grouvya! Smartass VST Offline Ed25519 Keygen CLI\n"
              << "Usage:\n"
              << "  SmartassKeygen.exe                                      (Interactive + Auto-Clipboard Copy)\n"
              << "  SmartassKeygen.exe --email buyer@example.com --serial 1 [--copy] [--json]\n"
              << "  SmartassKeygen.exe --batch orders.csv --out issued_keys.csv\n"
              << "  SmartassKeygen.exe --verify \"SMRT1-...\"\n"
              << "  SmartassKeygen.exe --print-pubkey\n";
}

void runInteractiveConsole(const uint8_t pubKey[32], const uint8_t secKey[64])
{
    uint16_t nextSerial = 1;
    for (;;)
    {
        std::cout << "\n==================================================================\n"
                  << "  Grouvya! Smartass VST Offline Ed25519 License Key Generator\n"
                  << "==================================================================\n"
                  << "  [1] Generate Key (Custom Email + Serial #) & Copy to Clipboard\n"
                  << "  [2] Quick Universal Key (No Email Lock) & Copy to Clipboard\n"
                  << "  [3] Verify / Inspect a SMRT1-... License Key\n"
                  << "  [4] Batch Generate from CSV File\n"
                  << "  [Q] Exit\n"
                  << "Choose option [1]: ";

        std::string choice;
        if (!std::getline(std::cin, choice))
            break;
        choice = trimStr(choice);
        if (choice == "q" || choice == "Q" || choice == "quit" || choice == "exit")
            break;

        if (choice == "3")
        {
            std::cout << "Paste SMRT1-... key (or full block): ";
            std::string raw;
            std::getline(std::cin, raw);
            const auto dec = aiautopan::LicenseManager::verifyKeyString(raw, pubKey);
            const auto off = aiautopan::LicenseManager::verifyKeyString(raw);
            if (dec.valid && off.valid)
            {
                std::cout << "RESULT: VALID LICENSE KEY!\n"
                          << "  Serial #      : " << dec.serialSeq << "\n"
                          << "  Edition       : " << static_cast<int>(dec.edition) << " (v" << static_cast<int>(dec.versionMajor) << ")\n"
                          << "  Customer Hash : " << std::hex << dec.customerHash << std::dec << (dec.customerHash == 0 ? " (Universal)" : "") << "\n";
            }
            else
            {
                std::cout << "RESULT: INVALID OR CORRUPTED LICENSE KEY.\n";
            }
            continue;
        }

        if (choice == "4")
        {
            std::cout << "Input CSV path (email,serial): ";
            std::string inCsv;
            std::getline(std::cin, inCsv);
            inCsv = trimStr(inCsv);
            if (inCsv.empty()) continue;
            std::cout << "Output CSV path [issued_keys.csv]: ";
            std::string outCsv;
            std::getline(std::cin, outCsv);
            outCsv = trimStr(outCsv);
            if (outCsv.empty()) outCsv = "issued_keys.csv";
            runBatchCsv(secKey, inCsv, outCsv, nextSerial);
            continue;
        }

        std::string email;
        uint16_t serial = nextSerial;
        if (choice != "2")
        {
            std::cout << "Customer Email (leave empty for Universal key): ";
            std::getline(std::cin, email);
            email = trimStr(email);

            std::cout << "Serial # [" << serial << "]: ";
            std::string serStr;
            std::getline(std::cin, serStr);
            serStr = trimStr(serStr);
            if (!serStr.empty())
            {
                const int parsed = std::atoi(serStr.c_str());
                if (parsed > 0)
                    serial = static_cast<uint16_t>(std::clamp(parsed, 1, 65535));
            }
        }

        const std::string key = aiautopan::LicenseManager::createSignedKeyWithSecret(secKey, email, serial, 1);
        const bool verified = aiautopan::LicenseManager::verifyKeyString(key, pubKey).valid
                           && aiautopan::LicenseManager::verifyKeyString(key).valid;
        const bool copied = copyToClipboard(key);
        nextSerial = static_cast<uint16_t>(std::min<int>(65535, static_cast<int>(serial) + 1));

        std::cout << "\nCustomer : " << (email.empty() ? "(Universal Single-User)" : email) << "\n"
                  << "Serial # : " << serial << "\n"
                  << "Verify   : " << (verified ? "PASS" : "FAIL")
                  << " | Clipboard: " << (copied ? "COPIED!" : "Manual copy below") << "\n\n"
                  << key << "\n";
    }
}
} // namespace

int main(int argc, char* argv[])
{
    uint8_t pubKey[32] {};
    uint8_t secKey[64] {};
    aiautopan::ed25519::keypairFromSeed(pubKey, secKey, kGrouvyaPrivateSeed.data());

    if (argc <= 1)
    {
        runInteractiveConsole(pubKey, secKey);
        return 0;
    }

    std::string email;
    std::string batchCsvPath;
    std::string outCsvPath;
    std::string verifyKey;
    uint16_t serial = 1;
    bool printPub = false;
    bool jsonMode = false;
    bool copyClip = false;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h" || arg == "/?")
        {
            printUsage();
            return 0;
        }
        else if (arg == "--print-pubkey")
            printPub = true;
        else if (arg == "--json")
            jsonMode = true;
        else if (arg == "--copy")
            copyClip = true;
        else if (arg == "--email" && i + 1 < argc)
            email = argv[++i];
        else if (arg == "--serial" && i + 1 < argc)
            serial = static_cast<uint16_t>(std::clamp(std::atoi(argv[++i]), 1, 65535));
        else if (arg == "--batch" && i + 1 < argc)
            batchCsvPath = argv[++i];
        else if (arg == "--out" && i + 1 < argc)
            outCsvPath = argv[++i];
        else if (arg == "--verify" && i + 1 < argc)
            verifyKey = argv[++i];
    }

    if (printPub)
    {
        std::printf("static constexpr std::array<uint8_t, 32> kOfficialPublicKey = {\n    ");
        for (int i = 0; i < 32; ++i)
        {
            std::printf("0x%02X%s", pubKey[i], (i == 31) ? "\n};\n" : ((i % 8 == 7) ? ",\n    " : ", "));
        }
        return 0;
    }

    if (!verifyKey.empty())
    {
        const auto dec = aiautopan::LicenseManager::verifyKeyString(verifyKey, pubKey);
        const auto off = aiautopan::LicenseManager::verifyKeyString(verifyKey);
        const bool ok = dec.valid && off.valid;
        std::cout << (ok ? "VALID" : "INVALID")
                  << " | Serial=" << dec.serialSeq
                  << " | Edition=" << static_cast<int>(dec.edition)
                  << " | CustomerHash=0x" << std::hex << dec.customerHash << std::dec << "\n";
        return ok ? 0 : 1;
    }

    if (!batchCsvPath.empty())
        return runBatchCsv(secKey, batchCsvPath, outCsvPath, serial) ? 0 : 1;

    const std::string key = aiautopan::LicenseManager::createSignedKeyWithSecret(secKey, email, serial, 1);
    const auto verified = aiautopan::LicenseManager::verifyKeyString(key, pubKey);
    const auto verifiedOfficial = aiautopan::LicenseManager::verifyKeyString(key);
    const bool ok = verified.valid && verifiedOfficial.valid;
    if (ok && copyClip)
        copyToClipboard(key);

    if (jsonMode)
    {
        std::cout << "{\"email\":\"" << jsonEscape(email)
                  << "\",\"serial\":" << serial
                  << ",\"edition\":1"
                  << ",\"valid\":" << (ok ? "true" : "false")
                  << ",\"key\":\"" << key << "\"}\n";
        return ok ? 0 : 1;
    }

    std::cout << "=== Grouvya! Smartass VST Offline Ed25519 License Generator ===\n";
    std::cout << "Customer : " << (email.empty() ? "(Universal Single-User)" : email) << "\n";
    std::cout << "Serial # : " << serial << "\n";
    std::cout << "Self-Chk : " << (verified.valid ? "PASS" : "FAIL")
              << " | Embedded-PubKey-Match: " << (verifiedOfficial.valid ? "YES" : "NO") << "\n\n";
    std::cout << key << "\n";

    return ok ? 0 : 1;
}
