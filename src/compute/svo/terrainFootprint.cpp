#include "compute/svo/terrainFootprint.h"

#include <algorithm>
#include <cmath>

namespace compute::svo {

WorldBounds heightmapWorldBounds(const core::VoxelHeightmapComponent& heightmap) {
    WorldBounds bounds;   // default-constructed is empty

    const DirectX::XMFLOAT3& lo = heightmap.footprintMin;
    const DirectX::XMFLOAT3& hi = heightmap.footprintMax;

    // NaN-safe: written as a positive test so a NaN in any component fails it
    // and yields the empty box, rather than passing a `!(a > b)` and producing a
    // range that spans the world.
    const bool ordered = (hi.x > lo.x) && (hi.y > lo.y) && (hi.z > lo.z);
    if (!ordered) return bounds;

    bounds.min = lo;
    bounds.max = hi;
    return bounds;
}

BakeRect collectHeightmapBakeRect(const SvoWorldConfig& config,
                                  uint32_t canvasResolution,
                                  const core::VoxelHeightmapComponent& heightmap) {
    BakeRect rect;   // default-constructed is empty

    if (canvasResolution == 0) return rect;

    const WorldBounds world = heightmapWorldBounds(heightmap);
    if (world.isEmpty()) return rect;

    const float sizeX = config.getSizeX();
    const float sizeZ = config.getSizeZ();
    if (!(sizeX > 0.0f) || !(sizeZ > 0.0f)) return rect;

    // Entirely outside the world in X or Z. Tested on the WORLD coordinates
    // rather than on the converted indices, because both edges of an outside
    // footprint clamp onto the same boundary texel and would claim one texel it
    // does not touch.
    const float worldMaxX = config.worldMin.x + sizeX;
    const float worldMaxZ = config.worldMin.z + sizeZ;
    if (world.max.x < config.worldMin.x || world.min.x > worldMaxX ||
        world.max.z < config.worldMin.z || world.min.z > worldMaxZ) {
        return rect;
    }

    const float texelsPerMetreX = static_cast<float>(canvasResolution) / sizeX;
    const float texelsPerMetreZ = static_cast<float>(canvasResolution) / sizeZ;

    // Outward rounding: floor the low edge, ceil the high one. A texel the
    // footprint touches at all must be written, because a texel written by
    // nobody keeps whatever was underneath -- which is the seam.
    rect.minX = static_cast<int32_t>(std::floor((world.min.x - config.worldMin.x) * texelsPerMetreX));
    rect.minZ = static_cast<int32_t>(std::floor((world.min.z - config.worldMin.z) * texelsPerMetreZ));
    rect.maxX = static_cast<int32_t>(std::ceil ((world.max.x - config.worldMin.x) * texelsPerMetreX));
    rect.maxZ = static_cast<int32_t>(std::ceil ((world.max.z - config.worldMin.z) * texelsPerMetreZ));

    rect.clipToCanvas(canvasResolution);

    // Clipping can collapse a rect that straddled the edge by less than a texel.
    // isEmpty() reports that correctly, so there is nothing to repair here --
    // but do not "fix" it into a one-texel rect: a footprint that covers no
    // whole texel composites nothing, which is the honest answer.
    return rect;
}

void bakeRectToWorld(const SvoWorldConfig& config,
                     uint32_t canvasResolution,
                     const BakeRect& rect,
                     float* outMinX, float* outMinZ,
                     float* outStepX, float* outStepZ) {
    const float step = (canvasResolution > 0) ? 1.0f / static_cast<float>(canvasResolution) : 0.0f;

    const float stepX = config.getSizeX() * step;
    const float stepZ = config.getSizeZ() * step;

    // Texel CENTRES, not corners. The canvas is a sampled field and every
    // consumer -- the bake, the tile mesh, the collision probe -- reads it with
    // a filtered fetch that is centred. Handing out corner coordinates here
    // shifts the whole terrain by half a texel against the geometry that samples
    // it, which at an 8192 canvas over a 4 km world is 24 cm of drift that only
    // shows up as terrain not quite meeting the objects placed on it.
    if (outMinX)  *outMinX  = config.worldMin.x + (static_cast<float>(rect.minX) + 0.5f) * stepX;
    if (outMinZ)  *outMinZ  = config.worldMin.z + (static_cast<float>(rect.minZ) + 0.5f) * stepZ;
    if (outStepX) *outStepX = stepX;
    if (outStepZ) *outStepZ = stepZ;
}

ChunkBounds collectPromotionBounds(const SvoWorldConfig& config,
                                   const WorldBounds& world) {
    ChunkBounds chunks;   // default-constructed is empty

    if (world.isEmpty()) return chunks;

    const float chunkX = config.getVoxelSizeX() * SVO_PAGE_DIM;
    const float chunkY = config.getVoxelSizeY() * SVO_PAGE_DIM;
    const float chunkZ = config.getVoxelSizeZ() * SVO_PAGE_DIM;
    if (!(chunkX > 0.0f) || !(chunkY > 0.0f) || !(chunkZ > 0.0f)) return chunks;

    const int32_t gridX = static_cast<int32_t>(config.gridX);
    const int32_t gridY = static_cast<int32_t>(config.gridY);
    const int32_t gridZ = static_cast<int32_t>(config.gridZ);
    if (gridX <= 0 || gridY <= 0 || gridZ <= 0) return chunks;

    // floor for the low edge and floor for the high edge, both, rather than
    // floor/ceil: the high edge names the chunk the max coordinate falls INSIDE,
    // and the range is inclusive. Using ceil here would claim one chunk too many
    // on every axis whenever the AABB landed exactly on a boundary -- three
    // extra slabs of PAGES, which is the resource this whole rework exists to
    // stop spending.
    auto lowIndex = [](float w, float worldMin, float chunkSize) {
        return static_cast<int32_t>(std::floor((w - worldMin) / chunkSize));
    };

    int32_t minCx = lowIndex(world.min.x, config.worldMin.x, chunkX);
    int32_t minCy = lowIndex(world.min.y, config.worldMin.y, chunkY);
    int32_t minCz = lowIndex(world.min.z, config.worldMin.z, chunkZ);

    int32_t maxCx = lowIndex(world.max.x, config.worldMin.x, chunkX);
    int32_t maxCy = lowIndex(world.max.y, config.worldMin.y, chunkY);
    int32_t maxCz = lowIndex(world.max.z, config.worldMin.z, chunkZ);

    // Clamped to the grid AFTER the conversion, so an AABB that hangs off the
    // edge is trimmed rather than rejected.
    minCx = std::clamp(minCx, 0, gridX - 1);
    minCy = std::clamp(minCy, 0, gridY - 1);
    minCz = std::clamp(minCz, 0, gridZ - 1);
    maxCx = std::clamp(maxCx, 0, gridX - 1);
    maxCy = std::clamp(maxCy, 0, gridY - 1);
    maxCz = std::clamp(maxCz, 0, gridZ - 1);

    // An AABB entirely outside the grid clamps both edges onto the same boundary
    // chunk, which would claim one chunk it does not touch. Detect it from the
    // ORIGINAL world bounds rather than from the clamped indices.
    const float worldMaxX = config.worldMin.x + gridX * chunkX;
    const float worldMaxY = config.worldMin.y + gridY * chunkY;
    const float worldMaxZ = config.worldMin.z + gridZ * chunkZ;

    if (world.max.x < config.worldMin.x || world.min.x > worldMaxX ||
        world.max.y < config.worldMin.y || world.min.y > worldMaxY ||
        world.max.z < config.worldMin.z || world.min.z > worldMaxZ) {
        return chunks;   // still empty
    }

    chunks.minCx = minCx; chunks.minCy = minCy; chunks.minCz = minCz;
    chunks.maxCx = maxCx; chunks.maxCy = maxCy; chunks.maxCz = maxCz;
    return chunks;
}

bool enumerateChunkBounds(const SvoWorldConfig& config,
                          const ChunkBounds& bounds,
                          std::vector<ChunkRef>& outChunks,
                          uint64_t limit) {
    outChunks.clear();
    if (bounds.isEmpty()) return true;
    if (bounds.count() > limit) return false;

    const int32_t gridX = static_cast<int32_t>(config.gridX);
    const int32_t gridZ = static_cast<int32_t>(config.gridZ);

    outChunks.reserve(static_cast<size_t>(bounds.count()));

    // Y-major, then Z, then X -- the page table's own order, so the list comes
    // out sorted by macroIdx and needs no second pass to satisfy the
    // sorted-unique contract every consumer relies on.
    for (int32_t cy = bounds.minCy; cy <= bounds.maxCy; ++cy) {
        for (int32_t cz = bounds.minCz; cz <= bounds.maxCz; ++cz) {
            for (int32_t cx = bounds.minCx; cx <= bounds.maxCx; ++cx) {
                ChunkRef ref{};
                ref.cx = cx; ref.cy = cy; ref.cz = cz;
                ref.macroIdx = static_cast<uint32_t>(cy) * gridX * gridZ
                             + static_cast<uint32_t>(cz) * gridX
                             + static_cast<uint32_t>(cx);
                outChunks.push_back(ref);
            }
        }
    }

    return true;
}

} // namespace compute::svo
