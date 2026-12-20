// Grouvya! Native Win32 Offline Ed25519 License Keygen GUI for Smartass VST
// Private tool for Grouvya! (never bundled in public installers)

#if defined(_WIN32)
#ifndef NOMINMAX
  #define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "../Source/AI/Ed25519Crypto.h"
#include "../Source/AI/LicenseManager.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <string>

namespace
{
constexpr std::array<uint8_t, 32> kGrouvyaPrivateSeed = {
    0x47, 0x52, 0x4F, 0x55, 0x56, 0x59, 0x41, 0x21,
    0xEA, 0x91, 0x3C, 0x74, 0xB8, 0x2D, 0x6F, 0x05,
    0x53, 0x4D, 0x41, 0x52, 0x54, 0x41, 0x53, 0x53,
    0x9C, 0x42, 0xE7, 0x19, 0x83, 0x5A, 0xD0, 0x6B
};

enum CtrlIds
{
    ID_EDIT_EMAIL = 101,
    ID_EDIT_SERIAL = 102,
    ID_EDIT_KEY = 103,
    ID_BTN_GEN = 104,
    ID_BTN_COPY = 105,
    ID_BTN_VERIFY = 106,
    ID_BTN_ACTIVATE_PC = 107,
    ID_STATIC_STATUS = 108
};

uint8_t gPubKey[32] {};
uint8_t gSecKey[64] {};
HWND gEmailEdit = nullptr;
HWND gSerialEdit = nullptr;
HWND gKeyEdit = nullptr;
HWND gStatusLbl = nullptr;
HFONT gFont = nullptr;

std::string getCtrlText(HWND h)
{
    const int len = GetWindowTextLengthA(h);
    std::string s(static_cast<size_t>(std::max(0, len)), '\0');
    if (len > 0)
        GetWindowTextA(h, s.data(), len + 1);
    return s;
}

void copyTextToClipboard(HWND owner, const std::string& text)
{
    if (!OpenClipboard(owner))
        return;
    EmptyClipboard();
    HGLOBAL hg = GlobalAlloc(GMEM_MOVEABLE, text.size() + 1);
    if (hg != nullptr)
    {
        if (void* p = GlobalLock(hg))
        {
            std::memcpy(p, text.c_str(), text.size() + 1);
            GlobalUnlock(hg);
        }
        SetClipboardData(CF_TEXT, hg);
    }
    CloseClipboard();
}

void generateAndFillKey(HWND hwnd)
{
    const std::string email = getCtrlText(gEmailEdit);
    const std::string serStr = getCtrlText(gSerialEdit);
    const uint16_t serial = static_cast<uint16_t>(std::clamp(std::atoi(serStr.c_str()), 1, 65535));

    const std::string key = aiautopan::LicenseManager::createSignedKeyWithSecret(gSecKey, email, serial, 1);
    const bool ok = aiautopan::LicenseManager::verifyKeyString(key, gPubKey).valid
                 && aiautopan::LicenseManager::verifyKeyString(key).valid;

    SetWindowTextA(gKeyEdit, key.c_str());
    copyTextToClipboard(hwnd, key);
    const std::string msg = ok
        ? ("Signed key #" + std::to_string(serial) + " generated, verified & COPIED to clipboard!")
        : "Signature verification error!";
    SetWindowTextA(gStatusLbl, msg.c_str());
}

LRESULT CALLBACK KeygenWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    switch (msg)
    {
        case WM_CREATE:
        {
            gFont = CreateFontA(18, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                                DEFAULT_PITCH | FF_SWISS, "Segoe UI");

            auto mk = [&](const char* cls, const char* txt, DWORD style, int x, int y, int w, int h, int id) -> HWND {
                HWND c = CreateWindowExA((std::strcmp(cls, "EDIT") == 0) ? WS_EX_CLIENTEDGE : 0,
                                         cls, txt, WS_CHILD | WS_VISIBLE | style,
                                         x, y, w, h, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                                         nullptr, nullptr);
                SendMessageA(c, WM_SETFONT, reinterpret_cast<WPARAM>(gFont), TRUE);
                return c;
            };

            mk("STATIC", "Grouvya! Smartass VST Offline Ed25519 License Keygen", 0, 20, 14, 540, 24, 0);
            mk("STATIC", "Customer Email (optional - leave blank for Universal Key):", 0, 20, 48, 390, 20, 0);
            gEmailEdit = mk("EDIT", "", ES_AUTOHSCROLL | WS_TABSTOP, 20, 70, 390, 26, ID_EDIT_EMAIL);

            mk("STATIC", "Serial #:", 0, 424, 48, 130, 20, 0);
            gSerialEdit = mk("EDIT", "1", ES_AUTOHSCROLL | ES_NUMBER | WS_TABSTOP, 424, 70, 136, 26, ID_EDIT_SERIAL);

            mk("STATIC", "Signed License Key (SMRT1-...):", 0, 20, 110, 360, 20, 0);
            gKeyEdit = mk("EDIT", "", ES_AUTOHSCROLL | WS_TABSTOP, 20, 132, 540, 28, ID_EDIT_KEY);

            mk("BUTTON", "Generate && Copy Key", BS_DEFPUSHBUTTON | WS_TABSTOP, 20, 174, 150, 34, ID_BTN_GEN);
            mk("BUTTON", "Copy Key", WS_TABSTOP, 180, 174, 100, 34, ID_BTN_COPY);
            mk("BUTTON", "Verify Key", WS_TABSTOP, 290, 174, 110, 34, ID_BTN_VERIFY);
            mk("BUTTON", "Activate This PC", WS_TABSTOP, 410, 174, 150, 34, ID_BTN_ACTIVATE_PC);

            gStatusLbl = mk("STATIC", "Ready. Click 'Generate & Copy Key' to create a signed SMRT1 key.", 0, 20, 222, 540, 24, ID_STATIC_STATUS);
            generateAndFillKey(hwnd);
            return 0;
        }
        case WM_COMMAND:
        {
            const int id = LOWORD(wp);
            if (id == ID_BTN_GEN)
            {
                generateAndFillKey(hwnd);
            }
            else if (id == ID_BTN_COPY)
            {
                const std::string k = getCtrlText(gKeyEdit);
                copyTextToClipboard(hwnd, k);
                SetWindowTextA(gStatusLbl, "Copied key to Windows Clipboard!");
            }
            else if (id == ID_BTN_VERIFY)
            {
                const std::string k = getCtrlText(gKeyEdit);
                const auto dec = aiautopan::LicenseManager::verifyKeyString(k, gPubKey);
                const auto off = aiautopan::LicenseManager::verifyKeyString(k);
                const std::string st = (dec.valid && off.valid)
                    ? ("VALID! Serial #" + std::to_string(dec.serialSeq) + " | Edition v" + std::to_string(dec.versionMajor))
                    : "INVALID license key or signature mismatch!";
                SetWindowTextA(gStatusLbl, st.c_str());
            }
            else if (id == ID_BTN_ACTIVATE_PC)
            {
                const std::string k = getCtrlText(gKeyEdit);
                const bool act = aiautopan::LicenseManager::activateAndPersistKey(juce::String(k));
                SetWindowTextA(gStatusLbl, act
                    ? "License key verified and ACTIVATED for Smartass VST Demo on this PC!"
                    : "Cannot activate: invalid key!");
            }
            return 0;
        }
        case WM_DESTROY:
            if (gFont != nullptr) DeleteObject(gFont);
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}
} // namespace

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE, LPSTR, int nShow)
{
    aiautopan::ed25519::keypairFromSeed(gPubKey, gSecKey, kGrouvyaPrivateSeed.data());

    WNDCLASSA wc {};
    wc.lpfnWndProc = KeygenWndProc;
    wc.hInstance = hInst;
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = "SmartassKeygenGUIWnd";
    RegisterClassA(&wc);

    HWND hwnd = CreateWindowExA(0, wc.lpszClassName, "Grouvya! Smartass VST License Keygen",
                                WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
                                CW_USEDEFAULT, CW_USEDEFAULT, 596, 296,
                                nullptr, nullptr, hInst, nullptr);
    ShowWindow(hwnd, nShow);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessageA(&msg, nullptr, 0, 0) > 0)
    {
        if (!IsDialogMessageA(hwnd, &msg))
        {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
    }
    return 0;
}
#else
int main() { return 0; }
#endif
