#include "compute/svo/svoRayPicker.h"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace DirectX;

namespace compute::svo {
    namespace {
        constexpr float kEpsilon = 1e-6f;

        // Nudge off the boundary before flooring. A ray that enters exactly on a chunk
        // face floors into the cell it is leaving, which shows up as a duplicated first
        // hit and a t-range of zero length.
        constexpr float kSurfaceNudge = 1e-4f;
    }

    ChunkGridSpace chunkGridSpaceOf(const SvoWorldConfig& config) {
        ChunkGridSpace space;
        space.worldMin = config.worldMin;

        // getVoxelSizeX(), on every axis. See the note in the header.
        space.voxelSize      = config.getVoxelSizeX();
        space.chunkWorldSize = space.voxelSize * static_cast<float>(SVO_PAGE_DIM);

        space.gridX = config.gridX;
        space.gridY = config.gridY;
        space.gridZ = config.gridZ;
        return space;
    }

    bool rayFromNdc(const XMMATRIX& view, const XMMATRIX& projection,
                    float ndcX, float ndcY, PickRay& out) {
        XMVECTOR determinant{};
        const XMMATRIX invViewProj =
            XMMatrixInverse(&determinant, XMMatrixMultiply(view, projection));

        if (XMVectorGetX(XMVectorAbs(determinant)) < 1e-12f) return false;

        const XMVECTOR nearPoint =
            XMVector3TransformCoord(XMVectorSet(ndcX, ndcY, 0.0f, 1.0f), invViewProj);
        const XMVECTOR farPoint =
            XMVector3TransformCoord(XMVectorSet(ndcX, ndcY, 1.0f, 1.0f), invViewProj);

        const XMVECTOR direction = XMVectorSubtract(farPoint, nearPoint);
        if (XMVectorGetX(XMVector3LengthSq(direction)) < kEpsilon) return false;

        XMStoreFloat3(&out.origin, nearPoint);
        XMStoreFloat3(&out.direction, XMVector3Normalize(direction));
        return true;
    }

    bool clipRayToGrid(const ChunkGridSpace& space, const PickRay& ray,
                       float& tNear, float& tFar) {
        const XMFLOAT3 boxMin = space.worldMin;
        const XMFLOAT3 boxMax = space.worldMaxCovered();

        const float origin[3]    = { ray.origin.x, ray.origin.y, ray.origin.z };
        const float direction[3] = { ray.direction.x, ray.direction.y, ray.direction.z };
        const float lo[3]        = { boxMin.x, boxMin.y, boxMin.z };
        const float hi[3]        = { boxMax.x, boxMax.y, boxMax.z };

        float enter = 0.0f;
        float exit  = std::numeric_limits<float>::max();

        for (int axis = 0; axis < 3; ++axis) {
            if (std::fabs(direction[axis]) < kEpsilon) {
                // Parallel to this slab: either inside it for the whole ray or never.
                if (origin[axis] < lo[axis] || origin[axis] > hi[axis]) return false;
                continue;
            }

            const float inverse = 1.0f / direction[axis];
            float t0 = (lo[axis] - origin[axis]) * inverse;
            float t1 = (hi[axis] - origin[axis]) * inverse;
            if (t0 > t1) std::swap(t0, t1);

            enter = std::max(enter, t0);
            exit  = std::min(exit, t1);
            if (enter > exit) return false;
        }

        if (exit < 0.0f) return false;

        tNear = enter;
        tFar  = exit;
        return true;
    }

    uint32_t marchChunks(const ChunkGridSpace& space, const PickRay& ray,
                         float tMax, uint32_t maxHits, std::vector<RayChunkHit>& out) {
        out.clear();

        if (space.gridX == 0 || space.gridY == 0 || space.gridZ == 0) return 0;
        if (!(space.chunkWorldSize > 0.0f)) return 0;

        PickRay normalised = ray;
        {
            const XMVECTOR d = XMLoadFloat3(&ray.direction);
            if (XMVectorGetX(XMVector3LengthSq(d)) < kEpsilon) return 0;
            XMStoreFloat3(&normalised.direction, XMVector3Normalize(d));
        }

        float tNear = 0.0f, tFar = 0.0f;
        if (!clipRayToGrid(space, normalised, tNear, tFar)) return 0;

        tFar = std::min(tFar, tMax);
        if (tFar <= tNear) return 0;

        const float origin[3]    = { normalised.origin.x, normalised.origin.y, normalised.origin.z };
        const float direction[3] = { normalised.direction.x, normalised.direction.y,
                                     normalised.direction.z };
        const float worldMin[3]  = { space.worldMin.x, space.worldMin.y, space.worldMin.z };
        const uint32_t extent[3] = { space.gridX, space.gridY, space.gridZ };

        const float cell = space.chunkWorldSize;

        // Seed the DDA at the entry point, nudged inward so a ray entering on a face does
        // not floor into the cell outside the grid.
        const float seedT = tNear + kSurfaceNudge;

        int32_t voxel[3];
        int32_t step[3];
        float   tMaxAxis[3];
        float   tDelta[3];

        for (int axis = 0; axis < 3; ++axis) {
            const float position = origin[axis] + direction[axis] * seedT;
            const float local    = (position - worldMin[axis]) / cell;

            int32_t index = static_cast<int32_t>(std::floor(local));
            index = std::clamp(index, 0, static_cast<int32_t>(extent[axis]) - 1);
            voxel[axis] = index;

            if (std::fabs(direction[axis]) < kEpsilon) {
                step[axis]     = 0;
                tMaxAxis[axis] = std::numeric_limits<float>::max();
                tDelta[axis]   = std::numeric_limits<float>::max();
                continue;
            }

            step[axis] = (direction[axis] > 0.0f) ? 1 : -1;

            const float boundary = worldMin[axis]
                                 + cell * static_cast<float>(voxel[axis] + (step[axis] > 0 ? 1 : 0));

            tMaxAxis[axis] = (boundary - origin[axis]) / direction[axis];
            tDelta[axis]   = cell / std::fabs(direction[axis]);
        }

        float t = tNear;
        uint32_t visited = 0;

        // Bounded by the grid's own diagonal in cells; a ray cannot cross more than that,
        // and a bound means a denormal direction cannot spin here forever.
        const uint32_t cellCap = space.gridX + space.gridY + space.gridZ + 3u;

        while (visited < cellCap) {
            if (!space.contains(voxel[0], voxel[1], voxel[2])) break;

            // The nearest axis crossing is where this cell ends.
            int nextAxis = 0;
            if (tMaxAxis[1] < tMaxAxis[nextAxis]) nextAxis = 1;
            if (tMaxAxis[2] < tMaxAxis[nextAxis]) nextAxis = 2;

            const float exit = std::min(tMaxAxis[nextAxis], tFar);

            RayChunkHit hit;
            hit.cx = voxel[0];
            hit.cy = voxel[1];
            hit.cz = voxel[2];
            hit.macroIdx = space.macroIndex(voxel[0], voxel[1], voxel[2]);
            hit.tEnter = std::max(t, tNear);
            hit.tExit  = exit;

            if (out.size() < maxHits) out.push_back(hit);
            ++visited;

            if (exit >= tFar) break;

            t = tMaxAxis[nextAxis];
            tMaxAxis[nextAxis] += tDelta[nextAxis];
            voxel[nextAxis]    += step[nextAxis];

            if (step[nextAxis] == 0) break;
        }

        return visited;
    }

}
