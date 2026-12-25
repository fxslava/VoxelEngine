#pragma once

#include <optional>
#include <string_view>

namespace editor {
    enum class Backend { Auto, CUDA, DX12 };

    // Distinguish a failed boot from an application error after the scene is live.
    inline constexpr int kCudaBootFailed = 71;
    inline constexpr unsigned kDllNotFound = 0xc0000135u; // STATUS_DLL_NOT_FOUND
    inline constexpr unsigned kModuleNotFound = 126u;     // ERROR_MOD_NOT_FOUND

    inline bool retryNative(Backend requested, Backend chosen, unsigned status) {
        return requested == Backend::Auto && chosen == Backend::CUDA &&
               (status == kCudaBootFailed || status == kDllNotFound ||
                status == kModuleNotFound);
    }

    inline std::optional<Backend> parseBackend(std::wstring_view value) {
        if (value == L"auto") return Backend::Auto;
        if (value == L"cuda") return Backend::CUDA;
        if (value == L"dx12" || value == L"dx12-compute") return Backend::DX12;
        return std::nullopt;
    }

    inline std::optional<Backend> selectBackend(Backend requested, bool cudaReady) {
        if (requested == Backend::CUDA && !cudaReady) return std::nullopt;
        if (requested == Backend::DX12 || !cudaReady) return Backend::DX12;
        return Backend::CUDA;
    }
}
