#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace core {

    // Narrow read-only view of the asset system, owned by engine_core.
    //
    // Exists so that engine_rhi can load shader sources without depending on
    // engine_renderer's AssetManager. AssetManager pulls in the voxelizer, cgltf and
    // stb, which would otherwise create the cycle
    //   engine_rhi -> assets -> engine_compute -> engine_rhi.
    // Keep this interface minimal: it is a seam, not a general asset API.
    class IAssetSource {
    public:
        virtual ~IAssetSource() = default;

        // Reads a file synchronously. Returns an empty vector if the path cannot be
        // opened -- callers are expected to treat empty as failure, not to throw.
        virtual std::vector<uint8_t> readRawBytesSync(const std::wstring& path) = 0;
    };

} // namespace core
