#pragma once

#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"
#include "scene/sceneComponents.h"

#include <cstdint>
#include <vector>

namespace compute::svo {
    struct BakeRect {
        int32_t minX = 0, minZ = 0;
        int32_t maxX = 0, maxZ = 0;

        bool isEmpty() const { return maxX <= minX || maxZ <= minZ; }

        uint32_t width()  const { return isEmpty() ? 0u : static_cast<uint32_t>(maxX - minX); }
        uint32_t height() const { return isEmpty() ? 0u : static_cast<uint32_t>(maxZ - minZ); }

        uint64_t count() const {
            return static_cast<uint64_t>(width()) * static_cast<uint64_t>(height());
        }

        bool contains(int32_t x, int32_t z) const {
            return x >= minX && x < maxX && z >= minZ && z < maxZ;
        }

        void unionWith(const BakeRect& other) {
            if (other.isEmpty()) return;
            if (isEmpty()) { *this = other; return; }
            minX = (other.minX < minX) ? other.minX : minX;
            minZ = (other.minZ < minZ) ? other.minZ : minZ;
            maxX = (other.maxX > maxX) ? other.maxX : maxX;
            maxZ = (other.maxZ > maxZ) ? other.maxZ : maxZ;
        }

        void clipToCanvas(uint32_t resolution) {
            const int32_t res = static_cast<int32_t>(resolution);
            if (minX < 0)   minX = 0;
            if (minZ < 0)   minZ = 0;
            if (maxX > res) maxX = res;
            if (maxZ > res) maxZ = res;
        }

        void dilate(int32_t texels) {
            if (isEmpty()) return;
            minX -= texels; minZ -= texels;
            maxX += texels; maxZ += texels;
        }
    };

    struct ChunkBounds {
        int32_t minCx = 1, minCy = 1, minCz = 1;
        int32_t maxCx = 0, maxCy = 0, maxCz = 0;

        bool isEmpty() const {
            return minCx > maxCx || minCy > maxCy || minCz > maxCz;
        }

        bool contains(int32_t cx, int32_t cy, int32_t cz) const {
            return cx >= minCx && cx <= maxCx
                && cy >= minCy && cy <= maxCy
                && cz >= minCz && cz <= maxCz;
        }

        bool containsColumn(int32_t cx, int32_t cz) const {
            return !isEmpty()
                && cx >= minCx && cx <= maxCx
                && cz >= minCz && cz <= maxCz;
        }

        uint64_t count() const {
            if (isEmpty()) return 0;
            return static_cast<uint64_t>(maxCx - minCx + 1)
                 * static_cast<uint64_t>(maxCy - minCy + 1)
                 * static_cast<uint64_t>(maxCz - minCz + 1);
        }
    };

    WorldBounds heightmapWorldBounds(const core::VoxelHeightmapComponent& heightmap);

    BakeRect collectHeightmapBakeRect(const SvoWorldConfig& config,
                                      uint32_t canvasResolution,
                                      const core::VoxelHeightmapComponent& heightmap);

    void bakeRectToWorld(const SvoWorldConfig& config,
                         uint32_t canvasResolution,
                         const BakeRect& rect,
                         float* outMinX, float* outMinZ,
                         float* outStepX, float* outStepZ);

    ChunkBounds collectPromotionBounds(const SvoWorldConfig& config,
                                       const WorldBounds& bounds);

    bool enumerateChunkBounds(const SvoWorldConfig& config,
                              const ChunkBounds& bounds,
                              std::vector<ChunkRef>& outChunks,
                              uint64_t limit);

}
