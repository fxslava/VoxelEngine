#pragma once

#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/terrainFootprint.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <cstdint>
#include <vector>

namespace compute::svo {
    WorldBounds caveWorldBounds(const core::VoxelCaveComponent& cave,
                                const core::transform& xf);

    ChunkBounds cavePromotionBounds(const SvoWorldConfig& config,
                                     const core::VoxelCaveComponent& cave,
                                     const core::transform& xf);

    uint32_t collectCaveChunks(const SvoWorldConfig& config,
                               const core::VoxelCaveComponent& cave,
                               const core::transform& xf,
                               std::vector<ChunkRef>& outChunks,
                               uint64_t limit = 4096);

}
