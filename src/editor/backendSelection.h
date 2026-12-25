#pragma once

#include <optional>
#include <string_view>

namespace editor {
    enum class Backend { Auto, CUDA, DX12 };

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
