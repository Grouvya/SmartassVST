#pragma once

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
  #include <filesystem>
#endif

namespace aiautopan
{

/** Ensures onnxruntime.dll is loaded from the plugin/executable's own directory before any delay-loaded Ort call. */
inline bool ensureOnnxRuntimeDllLoaded() noexcept
{
#if defined(SMARTASS_ENABLE_ONNXRUNTIME) && SMARTASS_ENABLE_ONNXRUNTIME && defined(_WIN32)
    if (GetModuleHandleW(L"onnxruntime.dll") != nullptr)
        return true;

    HMODULE selfMod = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&ensureOnnxRuntimeDllLoaded), &selfMod)
        && selfMod != nullptr)
    {
        wchar_t modPath[MAX_PATH] = {};
        const DWORD len = GetModuleFileNameW(selfMod, modPath, MAX_PATH);
        if (len > 0 && len < MAX_PATH)
        {
            std::error_code ec;
            const auto dllPath = std::filesystem::path(modPath).parent_path() / L"onnxruntime.dll";
            if (std::filesystem::exists(dllPath, ec))
            {
                if (LoadLibraryW(dllPath.c_str()) != nullptr)
                    return true;
            }
        }
    }
    return LoadLibraryW(L"onnxruntime.dll") != nullptr;
#else
    return true;
#endif
}

} // namespace aiautopan
