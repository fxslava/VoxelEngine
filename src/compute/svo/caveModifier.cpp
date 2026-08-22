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

    std::vector<ChunkRef> enumerated;
    if (!enumerateChunkBounds(config, promotion, enumerated, limit)) {
        LOG_WARN("[CaveModifier] Cave promotion set is {} chunks, over the {} limit; "
                 "the cave is ignored. Reduce its radius or the world's chunk size.",
                 promotion.count(), limit);
        return 0;
    }

    outChunks.insert(outChunks.end(), enumerated.begin(), enumerated.end());
    return static_cast<uint32_t>(enumerated.size());
}

}
