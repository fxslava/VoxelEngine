#pragma once

#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <cstdint>
#include <vector>

namespace compute::svo {
    WorldBounds sphereWorldBounds(const core::VoxelSphereComponent& sphere,
                                  const core::transform& xf);

    uint32_t collectSphereChunks(const SvoWorldConfig& config,
                                 const core::VoxelSphereComponent& sphere,
                                 const core::transform& xf,
                                 std::vector<ChunkRef>& outChunks);

}
