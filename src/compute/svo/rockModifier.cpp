#include "compute/svo/rockModifier.h"

#include <algorithm>
#include <cmath>

using namespace DirectX;

namespace compute::svo {

namespace {

    /// Floor division of a world offset into a chunk index, valid for negative
    /// offsets. std::floor before the cast matters: truncation would map both
    /// -0.5 and +0.5 to chunk 0 and make the chunk left of the origin
    /// unreachable, so a rock straddling the world's minimum corner would write
    /// half of itself into the wrong column.
    inline int32_t floorDiv(float offset, float cellSize) {
        return static_cast<int32_t>(std::floor(offset / cellSize));
    }

} // namespace

// ============================================================================
// BOUNDS
// ============================================================================
WorldBounds rockWorldBounds(const core::VoxelRockComponent& rock,
                            const core::transform& xf) {
    WorldBounds bounds;

    const float radius = std::fabs(rock.radius);
    if (!(radius > 0.0f)) {
        return bounds; // empty; also catches NaN, which would poison the grid math
    }

    // How far the field can possibly reach from the centre, in local metres.
    // See the header for why this is not simply `radius`.
    const float reach = radius * (1.0f + std::fabs(rock.ridgeAmplitude))
                      + std::fabs(rock.warpStrength);

    // The base sphere becomes an ellipsoid under a non-uniform scale.
    const float semi[3] = {
        reach * std::fabs(xf.scale.x),
        reach * std::fabs(xf.scale.y),
        reach * std::fabs(xf.scale.z),
    };

    // Rotation only. Built from the Euler triple by the same call
    // core::transform::getMatrix() uses, so the box can never disagree with the
    // orientation the object is actually drawn and sampled at.
    XMFLOAT4X4 r;
    XMStoreFloat4x4(&r, XMMatrixRotationRollPitchYaw(xf.rotation.x,
                                                     xf.rotation.y,
                                                     xf.rotation.z));

    // DirectXMath is row-vector: a local point (x,y,z) maps to
    // x*row0 + y*row1 + z*row2, so the world-axis support of the ellipsoid is
    // taken down the columns.
    const float centre[3] = { xf.position.x, xf.position.y, xf.position.z };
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

// ============================================================================
// THE SHARED ELLIPSOID
//
// Extracted from sphereWorldBounds() when the subtractive cave was added. It is
// shared rather than copied for the same reason density_csg.cuh is: the two
// shapes are the same ellipsoid under a transform, and a second copy would
// drift on precisely the two subtleties documented in the header -- the local
// centre going through the full matrix, and the Cauchy-Schwarz support. Both
// are silent when wrong. The cave version would put the promotion set somewhere
// slightly different from the void it is promoting for, which reads as a cave
// that carves through the edge of a chunk nobody allocated.
// ============================================================================
WorldBounds ellipsoidWorldBounds(float radius,
                                 const XMFLOAT3& centreOffset,
                                 const core::transform& xf) {
    WorldBounds bounds;

    const float reach = std::fabs(radius);
    if (!(reach > 0.0f)) {
        return bounds; // empty; also catches NaN, which would poison the grid math
    }

    const float semi[3] = {
        reach * std::fabs(xf.scale.x),
        reach * std::fabs(xf.scale.y),
        reach * std::fabs(xf.scale.z),
    };

    const XMMATRIX localToWorld = xf.getMatrix();
    const XMVECTOR localCentre  = XMVectorSet(centreOffset.x, centreOffset.y,
                                              centreOffset.z, 1.0f);
    XMFLOAT3 worldCentre;
    XMStoreFloat3(&worldCentre, XMVector3Transform(localCentre, localToWorld));

    // Rotation only, built the same way core::transform::getMatrix() builds it,
    // so the box can never disagree with the orientation the shape is sampled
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

// ============================================================================
// CHUNK INTERSECTION
// ============================================================================
uint32_t collectOverlappedChunks(const SvoWorldConfig& config,
                                 const WorldBounds& bounds,
                                 std::vector<ChunkRef>& outChunks) {
    if (bounds.isEmpty()) return 0;

    const uint32_t gridX = config.gridX, gridY = config.gridY, gridZ = config.gridZ;
    if (gridX == 0 || gridY == 0 || gridZ == 0) return 0;

    if (!(config.getSizeX() > 0.0f)) return 0;

    // The world layout is UNIFORM in the voxel size derived from X, on all three
    // axes, because that is what actually places the geometry: the mesh is drawn
    // through VoxelRenderManager::getWorldMatrix(), which scales by
    // getVoxelSizeX() in x, y and z alike and translates by worldMin.
    //
    // So a chunk spans 32 * voxelSizeX metres per axis, and deriving the Y span
    // from getSizeY()/gridY instead -- the arithmetically obvious reading --
    // disagrees with where the voxels are drawn wherever the config is not
    // isotropic. It is not isotropic in the shipping world (2000/(128*32) =
    // 0.488 m against 300/(20*32) = 0.469 m), so that reading would place a rock
    // in the correct column and the wrong chunk vertically, and the edit would
    // land in a chunk the player can see nothing happen in.
    const float voxelSize = config.getVoxelSizeX();
    if (!(voxelSize > 0.0f)) return 0;

    const float chunkExtent = voxelSize * static_cast<float>(SVO_PAGE_DIM);
    const float chunkSize[3] = { chunkExtent, chunkExtent, chunkExtent };

    // One voxel of dilation per side -- the Marching Cubes stencil, not slack.
    const float margin[3] = { voxelSize, voxelSize, voxelSize };

    const float worldMin[3] = { config.worldMin.x, config.worldMin.y, config.worldMin.z };
    const float boundsMin[3] = { bounds.min.x, bounds.min.y, bounds.min.z };
    const float boundsMax[3] = { bounds.max.x, bounds.max.y, bounds.max.z };
    const uint32_t gridDim[3] = { gridX, gridY, gridZ };

    int32_t lo[3], hi[3];

    for (int axis = 0; axis < 3; ++axis) {
        int32_t first = floorDiv(boundsMin[axis] - margin[axis] - worldMin[axis], chunkSize[axis]);
        int32_t last  = floorDiv(boundsMax[axis] + margin[axis] - worldMin[axis], chunkSize[axis]);

        // Reject rather than clamp: a rock entirely outside the world must
        // produce nothing, not a flattened slab against the nearest face.
        if (last < 0 || first >= static_cast<int32_t>(gridDim[axis])) return 0;

        lo[axis] = std::max(first, 0);
        hi[axis] = std::min(last, static_cast<int32_t>(gridDim[axis]) - 1);
    }

    const size_t before = outChunks.size();
    const size_t span = static_cast<size_t>(hi[0] - lo[0] + 1)
                      * static_cast<size_t>(hi[1] - lo[1] + 1)
                      * static_cast<size_t>(hi[2] - lo[2] + 1);
    outChunks.reserve(before + span);

    // Y-major, then Z, then X -- the page table's own order, so a sweep of this
    // list walks the table linearly instead of striding across it.
    for (int32_t cy = lo[1]; cy <= hi[1]; ++cy) {
        for (int32_t cz = lo[2]; cz <= hi[2]; ++cz) {
            for (int32_t cx = lo[0]; cx <= hi[0]; ++cx) {
                ChunkRef ref;
                ref.cx = cx;
                ref.cy = cy;
                ref.cz = cz;
                ref.macroIdx = static_cast<uint32_t>(cy) * gridX * gridZ
                             + static_cast<uint32_t>(cz) * gridX
                             + static_cast<uint32_t>(cx);
                outChunks.push_back(ref);
            }
        }
    }

    return static_cast<uint32_t>(outChunks.size() - before);
}

uint32_t collectRockChunks(const SvoWorldConfig& config,
                           const core::VoxelRockComponent& rock,
                           const core::transform& xf,
                           std::vector<ChunkRef>& outChunks) {
    return collectOverlappedChunks(config, rockWorldBounds(rock, xf), outChunks);
}

} // namespace compute::svo
