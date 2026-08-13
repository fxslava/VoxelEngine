#include "compute/svo/sphereModifier.h"

#include <cmath>

using namespace DirectX;

namespace compute::svo {

// ============================================================================
// BOUNDS
// ============================================================================
WorldBounds sphereWorldBounds(const core::VoxelSphereComponent& sphere,
                              const core::transform& xf) {
    WorldBounds bounds;

    const float radius = std::fabs(sphere.radius);
    if (!(radius > 0.0f)) {
        return bounds; // empty; also catches NaN, which would poison the grid math
    }

    // The reach, in local metres. Just the radius -- that is the whole point of
    // this shape. Contrast rockWorldBounds(), where the noise and the warp both
    // push the surface past it.
    const float reach = radius;

    // The base sphere becomes an ellipsoid under a non-uniform scale.
    const float semi[3] = {
        reach * std::fabs(xf.scale.x),
        reach * std::fabs(xf.scale.y),
        reach * std::fabs(xf.scale.z),
    };

    // The centre is authored in LOCAL space, so it goes through the full matrix
    // -- scale, rotation and translation. xf.position + centreOffset would be
    // the same thing only for an unrotated, unscaled entity, and would drift
    // apart from where the kernel actually puts the surface for every other one.
    const XMMATRIX localToWorld = xf.getMatrix();
    const XMVECTOR localCentre  = XMVectorSet(sphere.centreOffset.x,
                                              sphere.centreOffset.y,
                                              sphere.centreOffset.z, 1.0f);
    XMFLOAT3 worldCentre;
    XMStoreFloat3(&worldCentre, XMVector3Transform(localCentre, localToWorld));

    // Rotation only, built the same way core::transform::getMatrix() builds it,
    // so the box can never disagree with the orientation the sphere is sampled
    // at. See rockWorldBounds() for the row-vector convention.
    XMFLOAT4X4 r;
    XMStoreFloat4x4(&r, XMMatrixRotationRollPitchYaw(xf.rotation.x,
                                                     xf.rotation.y,
                                                     xf.rotation.z));

    const float centre[3] = { worldCentre.x, worldCentre.y, worldCentre.z };
    float lo[3], hi[3];

    for (int axis = 0; axis < 3; ++axis) {
        const float e0 = semi[0] * r.m[0][axis];
        const float e1 = semi[1] * r.m[1][axis];
        const float e2 = semi[2] * r.m[2][axis];

        const float extent = std::sqrt(e0 * e0 + e1 * e1 + e2 * e2);
        lo[axis] = centre[axis] - extent;
        hi[axis] = centre[axis] + extent;
    }

    bounds.min = { lo[0], lo[1], lo[2] };
    bounds.max = { hi[0], hi[1], hi[2] };
    return bounds;
}

uint32_t collectSphereChunks(const SvoWorldConfig& config,
                             const core::VoxelSphereComponent& sphere,
                             const core::transform& xf,
                             std::vector<ChunkRef>& outChunks) {
    return collectOverlappedChunks(config, sphereWorldBounds(sphere, xf), outChunks);
}

} // namespace compute::svo
