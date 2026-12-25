#pragma once

#include "core/pageIdFeedback.h"
#include <cstdint>
#include <DirectXMath.h>

namespace compute::svo {
    static constexpr uint32_t SVO_PAGE_EMPTY    = 0xFFFFFFFF;

    static constexpr uint32_t SVO_PAGE_SOLID    = 0xFFFFFFFE;

    static constexpr uint32_t SVO_PAGE_FALLBACK = 0xFFFFFFFD;

    static constexpr uint32_t SVO_PAGE_COMPRESSED = 0xFFFFFFFC;

    static constexpr uint32_t SVO_PAGE_L2_AVAILABLE = 0xFFFFFFFB;

    static constexpr uint32_t SVO_PAGE_FIRST_SENTINEL = SVO_PAGE_L2_AVAILABLE;

    inline constexpr bool svoPageIsResident(uint32_t state) {
        return state < SVO_PAGE_FIRST_SENTINEL;
    }

    inline constexpr bool svoPageIsSentinel(uint32_t state) {
        return state >= SVO_PAGE_FIRST_SENTINEL;
    }

    inline constexpr bool svoPageIsPending(uint32_t state) {
        return state == SVO_PAGE_COMPRESSED || state == SVO_PAGE_L2_AVAILABLE;
    }

    static_assert(SVO_PAGE_EMPTY      == 0xFFFFFFFFu, "device mirror in svo_page_state.cuh must agree");
    static_assert(SVO_PAGE_SOLID      == 0xFFFFFFFEu, "device mirror in svo_page_state.cuh must agree");
    static_assert(SVO_PAGE_FALLBACK   == 0xFFFFFFFDu, "device mirror in svo_page_state.cuh must agree");
    static_assert(SVO_PAGE_COMPRESSED == 0xFFFFFFFCu, "device mirror in svo_page_state.cuh must agree");
    static_assert(SVO_PAGE_L2_AVAILABLE == 0xFFFFFFFBu, "device mirror in svo_page_state.cuh must agree");
    static_assert(svoPageIsResident(0u) && svoPageIsResident(SVO_PAGE_L2_AVAILABLE - 1u),
                  "a physical page index must read as resident");
    static_assert(svoPageIsSentinel(SVO_PAGE_L2_AVAILABLE) && svoPageIsSentinel(SVO_PAGE_COMPRESSED)
                  && svoPageIsSentinel(SVO_PAGE_EMPTY),
                  "every sentinel must read as a sentinel");
    static_assert(svoPageIsPending(SVO_PAGE_COMPRESSED) && svoPageIsPending(SVO_PAGE_L2_AVAILABLE)
                  && !svoPageIsPending(SVO_PAGE_EMPTY) && !svoPageIsPending(SVO_PAGE_SOLID)
                  && !svoPageIsPending(SVO_PAGE_FALLBACK),
                  "pending is exactly the 'exists but not readable' states");

    static constexpr uint32_t SVO_MAX_LODS = 11;

    static constexpr uint32_t SVO_LEGACY_LODS = 3;

    static constexpr uint32_t SVO_LOD_DIM[SVO_LEGACY_LODS] = { 32, 16, 8 };

    inline constexpr uint32_t getLodPageBytes(uint32_t lod) {
        return (lod < SVO_LEGACY_LODS)
             ? SVO_LOD_DIM[lod] * SVO_LOD_DIM[lod] * SVO_LOD_DIM[lod]
             : 0u;
    }

    static_assert(SVO_LEGACY_LODS <= SVO_MAX_LODS,
                  "the legacy mip chain is a prefix of the cascade chain, never longer than it");

    static_assert(SVO_MAX_LODS <= core::kPageIdMaxCascades,
                  "a cascade past this aliases onto kPageIdNone -- the far field would "
                  "report itself as sky and never be requested");

    static_assert(SVO_MAX_LODS <= core::kPageIdPaletteCascades,
                  "core::kPageIdCascadeColour needs a row for every cascade -- and so does "
                  "kCascadeColour in src/shaders/debug_view.hlsl, which mirrors it");

    inline constexpr uint32_t getLegacyLodDim(uint32_t lod) {
        return (lod < SVO_LEGACY_LODS) ? SVO_LOD_DIM[lod] : 0u;
    }

    static constexpr uint32_t SVO_PAGE_DIM    = SVO_LOD_DIM[0];
    static constexpr uint32_t SVO_PAGE_VOXELS = getLodPageBytes(0);
    static constexpr uint32_t SVO_PAGE_BYTES  = getLodPageBytes(0);

    struct SvoWorldConfig {
        DirectX::XMFLOAT3 worldMin;
        DirectX::XMFLOAT3 worldMax;
        uint32_t gridX;
        uint32_t gridY;
        uint32_t gridZ;

        uint32_t coarseReservePages = 4096;

        float getSizeX() const { return worldMax.x - worldMin.x; }
        float getSizeY() const { return worldMax.y - worldMin.y; }
        float getSizeZ() const { return worldMax.z - worldMin.z; }

        float getVoxelSizeX() const { return getSizeX() / (gridX * SVO_PAGE_DIM); }
        float getVoxelSizeY() const { return getSizeY() / (gridY * SVO_PAGE_DIM); }
        float getVoxelSizeZ() const { return getSizeZ() / (gridZ * SVO_PAGE_DIM); }
    };
}
