#include "backendSelection.h"
#include <windows.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

namespace {
    using editor::Backend;
    namespace fs = std::filesystem;

#ifdef VOXEL_HAS_CUDA
    // The CUDA editor imports GPU resources from DXGI adapter 0 into CUDA
    // device 0. Both must identify the same hardware for interop to work.
    bool compatibleDriver(HMODULE driver) {
        const auto init = reinterpret_cast<int (WINAPI*)(unsigned)>(GetProcAddress(driver, "cuInit"));
        const auto getDevice = reinterpret_cast<int (WINAPI*)(int*, int)>(GetProcAddress(driver, "cuDeviceGet"));
        const auto getLuid = reinterpret_cast<int (WINAPI*)(char*, unsigned*, int)>(GetProcAddress(driver, "cuDeviceGetLuid"));
        int device = -1;
        LUID luid{};
        unsigned mask = 0;
        if (!init || !getDevice || !getLuid || init(0) || getDevice(&device, 0) ||
            getLuid(reinterpret_cast<char*>(&luid), &mask, device)) return false;

        Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        DXGI_ADAPTER_DESC1 desc{};
        return SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) &&
               SUCCEEDED(factory->EnumAdapters1(0, &adapter)) &&
               SUCCEEDED(adapter->GetDesc1(&desc)) &&
               std::memcmp(&desc.AdapterLuid, &luid, sizeof(luid)) == 0;
    }

    bool cudaAvailable(const fs::path& dir) {
        std::error_code ec;
        if (!fs::is_regular_file(dir / L"EditorCuda.exe", ec)) return false;
        for (const auto* ptx : { L"mc.ptx", L"csg_eval.ptx", L"composite.ptx", L"render.ptx" })
            if (!fs::is_regular_file(dir / L"shaders" / ptx, ec)) return false;
        HMODULE driver = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!driver) return false;
        const bool compatible = compatibleDriver(driver);
        FreeLibrary(driver);
        return compatible;
    }

#else
    bool cudaAvailable(const fs::path&) { return false; }
#endif

    DWORD launch(const fs::path& app, const std::wstring& args) {
        std::wstring command = L"\"" + app.wstring() + L"\" " + args;
        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        PROCESS_INFORMATION process{};
        if (!CreateProcessW(app.c_str(), command.data(), nullptr, nullptr, FALSE, 0,
                            nullptr, nullptr, &startup, &process)) return GetLastError();
        CloseHandle(process.hThread);
        WaitForSingleObject(process.hProcess, INFINITE);
        DWORD result = 1;
        GetExitCodeProcess(process.hProcess, &result);
        CloseHandle(process.hProcess);
        return result;
    }
}

int wmain(int argc, wchar_t** argv) {
    auto requested = Backend::Auto;
    std::wstring args;
    for (int i = 1; i < argc; ++i) {
        const std::wstring_view arg = argv[i];
        if (arg == L"--backend" || arg.substr(0, 10) == L"--backend=") {
            const auto value = arg == L"--backend"
                ? (++i < argc ? std::wstring_view(argv[i]) : std::wstring_view{})
                : arg.substr(10);
            const auto parsed = editor::parseBackend(value);
            if (!parsed) {
                std::fprintf(stderr, "Expected --backend auto|cuda|dx12\n");
                return 2;
            }
            requested = *parsed;
            continue;
        }
        // Quote each argument for the child process, including a trailing backslash
        // in a content directory and any embedded quotes in a camera JSON.
        args += L" \"";
        size_t slashes = 0;
        for (const wchar_t c : arg) {
            if (c == L'\\') { ++slashes; continue; }
            args.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
            slashes = 0;
            args += c;
        }
        args.append(2 * slashes, L'\\');
        args += L'"';
    }

    wchar_t path[32768];
    const DWORD size = GetModuleFileNameW(nullptr, path, ARRAYSIZE(path));
    if (!size || size >= ARRAYSIZE(path)) return 1;
    const auto dir = fs::path(path).parent_path();
    const auto chosen = editor::selectBackend(requested, requested != Backend::DX12 && cudaAvailable(dir));
    if (!chosen) {
        std::fprintf(stderr, "CUDA unavailable. Check EditorCuda.exe, NVIDIA driver and DXGI adapter.\n");
        return 3;
    }
    const bool cuda = *chosen == Backend::CUDA;
    std::fprintf(stderr, "[Backend] %s%s\n", cuda ? "CUDA" : "DX12 Compute",
                 requested == Backend::Auto ? " (Auto)" : " (forced)");
    // Avoid a blocking Windows loader dialog when the optional editor lacks a DLL.
    SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS);
    DWORD status = launch(dir / (cuda ? L"EditorCuda.exe" : L"EditorDx12.exe"), args);
    if (editor::retryNative(requested, *chosen, status)) {
        std::fprintf(stderr, "[Backend] CUDA startup failed (0x%08lx), retrying DX12 Compute\n", status);
        status = launch(dir / L"EditorDx12.exe", args);
    }
    if (status) std::fprintf(stderr, "Editor failed with code 0x%08lx\n", status);
    return static_cast<int>(status);
}
