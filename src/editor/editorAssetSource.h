#pragma once
#include "core/iAssetSource.h"

#include <fstream>

namespace editor {

    // Minimal IAssetSource: reads a file off disk and nothing else.
    //
    // rhi::PipelineManager needs one of these to fetch HLSL source. AssetManager
    // would also satisfy the interface -- and EditorRenderer does own one now --
    // but it cannot be the one used here: AssetManager needs a stagingManager,
    // stagingManager needs a PipelineManager to compile its mip shader, and
    // PipelineManager needs an IAssetSource. Breaking that cycle is what this
    // type is for, and IAssetSource is deliberately one method wide so it can.
    class EditorAssetSource final : public core::IAssetSource {
    public:
        std::vector<uint8_t> readRawBytesSync(const std::wstring& path) override {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file) return {};

            const std::streamsize size = file.tellg();
            if (size <= 0) return {};

            file.seekg(0, std::ios::beg);

            std::vector<uint8_t> bytes(static_cast<size_t>(size));
            if (!file.read(reinterpret_cast<char*>(bytes.data()), size)) return {};

            return bytes;
        }
    };
}
