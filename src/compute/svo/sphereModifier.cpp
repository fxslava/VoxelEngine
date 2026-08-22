#include "compute/svo/sphereModifier.h"

#include <cmath>

using namespace DirectX;

namespace compute::svo {
WorldBounds sphereWorldBounds(const core::VoxelSphereComponent& sphere,
                              const core::transform& xf) {
    return ellipsoidWorldBounds(sphere.radius, sphere.centreOffset, xf);
}

uint32_t collectSphereChunks(const SvoWorldConfig& config,
                             const core::VoxelSphereComponent& sphere,
                             const core::transform& xf,
                             std::vector<ChunkRef>& outChunks) {
    return collectOverlappedChunks(config, sphereWorldBounds(sphere, xf), outChunks);
}

}
