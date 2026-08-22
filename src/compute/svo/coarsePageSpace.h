#pragma once

#include "compute/svo/svoManager.h"

#include <cstddef>
#include <cstdint>

namespace compute::svo {
    inline constexpr uint32_t coarseGroupSpan(uint32_t lod) {
        return 1u << lod;
    }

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
