#pragma once

#include "compute/svo/svoWorldConfig.h"

#include <cstddef>
#include <cstdint>

namespace compute::svo {
    inline constexpr uint32_t coarseGroupSpan(uint32_t lod) {
        return 1u << lod;
    }

    // Vista demand and the decoded density window use cascade units.
    // Size the sector-aligned window for the box plus meshing neighbors.
    // Place it from the camera coordinate and the actual window dimension.
    inline constexpr uint32_t kClipHalfExtentUnits = 4;

    // The minimum half-extent spans two units for the next cascade's alignment.
    inline constexpr uint32_t kClipMinHalfExtentUnits = 2;

    // The origin and width must be sector-aligned to cover entire 4x4x4 sectors.
    // sectorSpace.h checks this constant against the storage layout.
    inline constexpr int32_t kClipSectorAlign = 4;

    // Allow one neighbor on either side for boundary and gradient samples.
    inline constexpr uint32_t kClipMesherHaloUnits = 1;

    // Round toward negative infinity. C++ division truncates toward zero.
    inline int32_t clipFloorTo(int32_t v, int32_t m) {
        if (m <= 1) return v;
        const int32_t q = (v >= 0) ? (v / m) : -(((-v) + m - 1) / m);
        return q * m;
    }

    // Compute the low corner in cascade units. Sector alignment moves the
    // origin down by 0 to 3 units. Adding half the alignment before snapping
    // places the camera at offsets {6, 7, 8, 9} for dim 16, symmetric about 7.5.
    // A one-chunk step forward advances the origin by zero or one sector.
    inline int32_t cascadeWindowOrigin(int32_t cameraChunk, uint32_t lod, uint32_t dim) {
        const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));

        // Floor before division to map negative chunk coordinates correctly.
        const int32_t unit = clipFloorTo(cameraChunk, span) / span;

        const int32_t centred = unit - static_cast<int32_t>(dim) / 2 + kClipSectorAlign / 2;
        return clipFloorTo(centred, kClipSectorAlign);
    }

    // Include the box, outward rounding on each face, both halo units and
    // the maximum sector snap. At half-extent 4 this is 8 + 2 + 2 + 3 = 15,
    // rounded up to 16. The decoded pool costs dim^3 * 32 KiB per cascade
    // after applying the world extent cap.
    inline constexpr uint32_t cascadeWindowMinDim(uint32_t halfExtentUnits) {
        const uint32_t align  = static_cast<uint32_t>(kClipSectorAlign);
        const uint32_t needed = 2u * halfExtentUnits          // the box
                              + 2u                            // its outward rounding
                              + 2u * kClipMesherHaloUnits     // the mesher's halo
                              + (align - 1u);                 // the worst sector snap
        return ((needed + align - 1u) / align) * align;
    }

    static_assert(cascadeWindowMinDim(kClipHalfExtentUnits) == 16u,
                  "16 is the number every VRAM figure in these comments is quoted against");
    static_assert(cascadeWindowMinDim(kClipMinHalfExtentUnits) == 12u, "");

    inline constexpr uint32_t coarseGroupChunks(uint32_t lod) {
        return coarseGroupSpan(lod) * coarseGroupSpan(lod) * coarseGroupSpan(lod);
    }

    inline constexpr uint32_t kCoarsePageDim = SVO_PAGE_DIM;

    inline constexpr uint32_t kCoarsePageBytes = SVO_PAGE_VOXELS;

    static_assert(kCoarsePageBytes == 32768u,
                  "an arena slot, a codec data block and a packet chunk are all this constant");

    inline constexpr float coarseWorldStep(float baseVoxelSize, uint32_t lod) {
        return baseVoxelSize * static_cast<float>(coarseGroupSpan(lod));
    }

    inline constexpr float coarsePageWorldSpan(float baseVoxelSize, uint32_t lod) {
        return coarseWorldStep(baseVoxelSize, lod) * static_cast<float>(kCoarsePageDim);
    }

    struct CoarseGrid {
        uint32_t x = 0, y = 0, z = 0;

        size_t cells() const {
            return static_cast<size_t>(x) * static_cast<size_t>(y) * static_cast<size_t>(z);
        }
    };

    CoarseGrid coarseGridFor(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod);

    // Cap the requested width by the widest world axis in cascade units,
    // rounded up to a sector. Unknown extents keep the requested dimension.
    inline uint32_t cascadeWindowDim(uint32_t requested, uint32_t worldGridX,
                                     uint32_t worldGridY, uint32_t worldGridZ,
                                     uint32_t lod) {
        if (worldGridX == 0 || worldGridY == 0 || worldGridZ == 0) return requested;

        const CoarseGrid grid = coarseGridFor(worldGridX, worldGridY, worldGridZ, lod);
        const uint32_t widest = grid.x > grid.y ? (grid.x > grid.z ? grid.x : grid.z)
                                                : (grid.y > grid.z ? grid.y : grid.z);
        if (widest == 0) return static_cast<uint32_t>(kClipSectorAlign);

        const uint32_t align = static_cast<uint32_t>(kClipSectorAlign);
        const uint32_t whole = ((widest + align - 1u) / align) * align;

        const uint32_t capped = requested < whole ? requested : whole;
        return capped < align ? align : capped;
    }

    // Clamp to sector-aligned bounds on known axes. A zero world extent
    // leaves the camera-derived origin unchanged.
    inline int32_t cascadeWindowOriginClamped(int32_t cameraChunk, uint32_t lod, uint32_t dim,
                                              uint32_t worldUnitsAxis) {
        const int32_t raw = cascadeWindowOrigin(cameraChunk, lod, dim);
        if (worldUnitsAxis == 0) return raw;

        const int32_t highest = clipFloorTo(
            (int32_t)worldUnitsAxis - (int32_t)dim > 0 ? (int32_t)worldUnitsAxis - (int32_t)dim : 0,
            kClipSectorAlign);

        const int32_t low = raw < 0 ? 0 : raw;
        return low > highest ? highest : low;
    }


    struct GroupRef {
        uint32_t gx = 0, gy = 0, gz = 0;
        uint32_t index = UINT32_MAX;
        bool valid = false;
    };

    GroupRef coarseGroupOf(int32_t cx, int32_t cy, int32_t cz, uint32_t lod,
                           uint32_t gridX, uint32_t gridY, uint32_t gridZ);

    struct GroupAnchor {
        int32_t cx = 0, cy = 0, cz = 0;
        bool valid = false;
    };

    GroupAnchor coarseGroupAnchor(uint32_t groupIndex, uint32_t lod,
                                  uint32_t gridX, uint32_t gridY, uint32_t gridZ);

    size_t coarseTableCells(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod);

    struct CoarseVoxelGrid {
        uint32_t x = 0, y = 0, z = 0;
    };

    CoarseVoxelGrid coarseVoxelGrid(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod);

    struct CoarseSample {
        uint32_t groupIndex = UINT32_MAX;
        uint32_t lx = 0, ly = 0, lz = 0;

        uint32_t localIndex = 0;

        bool valid = false;
    };

    CoarseSample coarseSampleAt(int32_t vx, int32_t vy, int32_t vz, uint32_t lod,
                                uint32_t gridX, uint32_t gridY, uint32_t gridZ);

    struct CoarseFillLaunch {
        uint32_t pageDim = kCoarsePageDim;

        float voxelStep = 0.0f;

        int32_t gx = 0, gy = 0, gz = 0;

        bool valid = false;
    };

    CoarseFillLaunch coarseFillFor(uint32_t groupIndex, uint32_t lod,
                                   uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                                   float baseVoxelSize);

    inline float coarsePageWorldOrigin(float worldMinAxis, int32_t groupAxis,
                                       float baseVoxelSize, uint32_t lod) {
        return worldMinAxis + static_cast<float>(groupAxis)
                            * static_cast<float>(kCoarsePageDim)
                            * coarseWorldStep(baseVoxelSize, lod);
    }

    inline constexpr size_t coarsePoolBytes(size_t pages) {
        return pages * static_cast<size_t>(kCoarsePageBytes);
    }

    void coarsePoolComparison(uint32_t slots, size_t& outShared, size_t& outSeparate,
                              uint32_t cascades = SVO_MAX_LODS);

}
