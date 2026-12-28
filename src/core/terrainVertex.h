#pragma once

#include "core/graphicsOptions.h"
#include <cstdint>
#include <limits>

namespace core {
    // One immutable format for the DX12 mesh pair, compute PSOs and all
    // terrain graphics PSOs. Asset meshes retain their existing vertex ABI.
    constexpr bool validTerrainVertexBytes(unsigned bytes) {
        return bytes == 60 || bytes == 48 || bytes == 32 || bytes == 24 || bytes == 16;
    }

    inline unsigned terrainVertexBytes(bool integratedProfile = false) {
        const auto bytes = graphicsOption("ISOLITH_VERTEX_BYTES", integratedProfile ? 24u : 60u, 16, 60);
        if (!validTerrainVertexBytes(bytes))
            throw std::invalid_argument("ISOLITH_VERTEX_BYTES must be 16, 24, 32, 48 or 60");
        return bytes;
    }

    inline bool terrainEqualDetail() {
        static const bool equal = graphicsOption("ISOLITH_VERTEX_EQUAL_DETAIL", 1, 0, 1) != 0;
        return equal;
    }

    inline unsigned terrainVertexCapacity(unsigned pairMiB, unsigned buffers, unsigned stride) {
        // D3D12_VERTEX_BUFFER_VIEW::SizeInBytes is a UINT. A full 8 GiB
        // pair would exceed the per-view limit by one byte at stride 16/32.
        const auto half = (uint64_t(pairMiB) << 20) / buffers;
        constexpr auto maxView = (std::numeric_limits<unsigned>::max)();
        const auto bytes = half > maxView ? maxView : half;
        return unsigned(bytes / (terrainEqualDetail() ? 60u : stride));
    }
}
