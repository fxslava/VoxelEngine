#include "compute/svo/sphereModifier.h"

#include <cmath>

using namespace DirectX;

namespace compute::svo {

// ============================================================================
// BOUNDS
// ============================================================================
WorldBounds sphereWorldBounds(const core::VoxelSphereComponent& sphere,
                              const core::transform& xf) {
    // The reach is `radius` and nothing else -- that is the whole point of this
    // shape. Contrast rockWorldBounds(), where the noise and the warp both push
    // the surface past it, so the bound there is conservative rather than tight.
    //
    // The ellipsoid support and the local-centre transform now live in
    // ellipsoidWorldBounds(), shared with the subtractive cave; see the note
    // above it in rockModifier.cpp for why a second copy was the wrong shape.
    return ellipsoidWorldBounds(sphere.radius, sphere.centreOffset, xf);
}

uint32_t collectSphereChunks(const SvoWorldConfig& config,
                             const core::VoxelSphereComponent& sphere,
                             const core::transform& xf,
                             std::vector<ChunkRef>& outChunks) {
    return collectOverlappedChunks(config, sphereWorldBounds(sphere, xf), outChunks);
}

} // namespace compute::svo
