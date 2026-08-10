#pragma once
#include "core/iAssetSource.h"

#include <fstream>

namespace editor {

    // Minimal IAssetSource: reads a file off disk and nothing else.
    //
    // rhi::PipelineManager needs one of these to fetch HLSL source, and the
    // editor needs a PipelineManager to build its grid PSO. AssetManager would
    // satisfy the interface, but it drags in cgltf, stb and the voxelizer -- a
    // heavy dependency for a shell that compiles a single shader. IAssetSource
    // is deliberately one method wide so this substitution is possible.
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
