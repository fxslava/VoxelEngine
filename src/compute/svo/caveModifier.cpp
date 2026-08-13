#include "compute/svo/caveModifier.h"

#include "core/logger.h"

#include <cmath>

using namespace DirectX;

namespace compute::svo {

WorldBounds caveWorldBounds(const core::VoxelCaveComponent& cave,
                            const core::transform& xf) {
    return ellipsoidWorldBounds(cave.radius, cave.centreOffset, xf);
}

ChunkBounds cavePromotionBounds(const SvoWorldConfig& config,
                                const core::VoxelCaveComponent& cave,
                                const core::transform& xf) {
    WorldBounds bounds = caveWorldBounds(cave, xf);
    if (bounds.isEmpty()) return ChunkBounds{};

    // One voxel of dilation per side, matching collectOverlappedChunks()
    // exactly. It is the Marching Cubes stencil rather than slack: a cell owns
    // the eight corners at (x..x+1, y..y+1, z..z+1), so a surface sitting on a
    // chunk's last voxel plane is reconstructed from densities one voxel into
    // the NEXT chunk. For an additive shape the consequence of missing that is a
    // seam; for a void it is a wall sealing the tunnel at the chunk boundary.
    const float voxelSize = config.getVoxelSizeX();
    if (voxelSize > 0.0f) {
        bounds.min.x -= voxelSize; bounds.min.y -= voxelSize; bounds.min.z -= voxelSize;
        bounds.max.x += voxelSize; bounds.max.y += voxelSize; bounds.max.z += voxelSize;
    }

    return collectPromotionBounds(config, bounds);
}

uint32_t collectCaveChunks(const SvoWorldConfig& config,
                           const core::VoxelCaveComponent& cave,
                           const core::transform& xf,
                           std::vector<ChunkRef>& outChunks,
                           uint64_t limit) {
    const ChunkBounds promotion = cavePromotionBounds(config, cave, xf);
    if (promotion.isEmpty()) return 0;

    // Appended to, not cleared -- the same contract collectOverlappedChunks()
    // has, so several modifiers can accumulate into one list before it is
    // de-duplicated. enumerateChunkBounds() clears its output, so it fills a
    // scratch list which is then appended.
    std::vector<ChunkRef> enumerated;
    if (!enumerateChunkBounds(config, promotion, enumerated, limit)) {
        // REFUSED, not truncated. A cave whose promotion set exceeds the limit
        // would materialise thousands of pages and exhaust the pool, taking
        // every other modifier in the scene down with it. Half-promoting is
        // worse than not promoting: the half that succeeded is a cave with a
        // solid wall across it, which looks like a meshing bug rather than like
        // the authoring mistake it is.
        LOG_WARN("[CaveModifier] Cave promotion set is {} chunks, over the {} limit; "
                 "the cave is ignored. Reduce its radius or the world's chunk size.",
                 promotion.count(), limit);
        return 0;
    }

    outChunks.insert(outChunks.end(), enumerated.begin(), enumerated.end());
    return static_cast<uint32_t>(enumerated.size());
}

} // namespace compute::svo
