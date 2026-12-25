#pragma once

#include "compute/svo/rockModifier.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoWorldConfig.h"

#include <cstdint>

namespace compute::svo {
    struct PageBox {
        uint32_t minX = 0, minY = 0, minZ = 0;
        uint32_t maxX = 0, maxY = 0, maxZ = 0;
        bool empty = true;

        uint64_t count() const {
            return empty ? 0 : uint64_t(maxX - minX + 1) * (maxY - minY + 1)
                                                         * (maxZ - minZ + 1);
        }

        bool contains(uint32_t x, uint32_t y, uint32_t z) const {
            return !empty && x >= minX && x <= maxX
                          && y >= minY && y <= maxY
                          && z >= minZ && z <= maxZ;
        }
    };

    struct VoxelizeFootprint {
        PageBox box[SVO_MAX_LODS];

        bool valid = false;

        uint64_t totalPages() const {
            uint64_t total = 0;
            for (const PageBox& b : box) total += b.count();
            return total;
        }
    };

    bool computeVoxelizeFootprint(const SvoWorldConfig& config, uint32_t maxLod,
                                  const WorldBounds& bounds, VoxelizeFootprint& out);

    struct PageCoord {
        uint32_t x = 0, y = 0, z = 0;
        bool valid = false;
    };

    uint32_t pageIndexIn(const SectorSpace& space, uint32_t x, uint32_t y, uint32_t z);

    PageCoord pageCoordIn(const SectorSpace& space, uint32_t pageIndex);

    float voxelizeStep(const SvoWorldConfig& config, uint32_t lod);

    float voxelizePageSpan(const SvoWorldConfig& config, uint32_t lod);

    DirectX::XMFLOAT3 voxelizePageOrigin(const SvoWorldConfig& config, uint32_t lod,
                                     const PageCoord& coord);

    WorldBounds pageBoxWorldBounds(const SvoWorldConfig& config, uint32_t lod,
                                   const PageBox& box);

}
