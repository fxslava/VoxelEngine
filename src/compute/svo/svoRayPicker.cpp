#include "compute/svo/svoRayPicker.h"

#include "compute/svo/coarsePageSpace.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

using namespace DirectX;

namespace compute::svo {
    namespace {
        constexpr float kEpsilon = 1e-6f;

        // Nudge off the boundary before flooring. A ray that enters exactly on a chunk
        // face floors into the cell it is leaving, which shows up as a duplicated first
        // hit and a t-range of zero length.
        constexpr float kSurfaceNudge = 1e-4f;
    }

    const char* cascadeFlagLegend() {
        return "cascade flags L<lod>/u<unit>[dSReo:verts] -- "
               "d density page resident | S a mesh run is stored | R that run resolves "
               "(drawable now) | e MESHED EMPTY: measured air, not missing | "
               "o INSIDE the vista's drawn set (not 'outside')";
    }

    std::string formatCascades(const RayPickChunkReport& report) {
        std::string out;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            const RayPickChunkReport::Cascade& c = report.cascade[lod];
            if (!c.groupStoredRun && !c.densityResident && !c.meshedEmpty) continue;

            if (!out.empty()) out += ' ';
            out += "L" + std::to_string(lod) + "/u" + std::to_string(c.unitIdx) + "[";
            out += c.densityResident  ? 'd' : '-';
            out += c.groupStoredRun   ? 'S' : '-';
            out += c.groupResolvedRun ? 'R' : '-';
            out += c.meshedEmpty      ? 'e' : '-';
            out += c.vistaOccupied    ? 'o' : '-';
            if (c.groupVertices > 0) out += ":" + std::to_string(c.groupVertices);
            out += "]";
        }
        return out;
    }

    UnitGridSpace unitGridSpaceOf(const SvoWorldConfig& config, uint32_t lod) {
        UnitGridSpace space;
        space.chunks = chunkGridSpaceOf(config);
        space.lod    = (lod < SVO_MAX_LODS) ? lod : SVO_MAX_LODS - 1u;

        space.spanChunks = coarseGroupSpan(space.lod);
        space.worldSize  = space.chunks.chunkWorldSize * static_cast<float>(space.spanChunks);

        // ceilDiv, matching coarseGridFor -- a grid that does not divide evenly still has
        // a partial group on the far edge, and the cursor has to be able to reach it.
        const auto ceilDiv = [](uint32_t value, uint32_t by) {
            return (by == 0) ? 0u : (value + by - 1u) / by;
        };
        space.gx = ceilDiv(space.chunks.gridX, space.spanChunks);
        space.gy = ceilDiv(space.chunks.gridY, space.spanChunks);
        space.gz = ceilDiv(space.chunks.gridZ, space.spanChunks);
        return space;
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

        // Which face the walk came in through. The first cell is entered by whichever slab
        // the clip landed on -- or by nothing at all when the camera is already inside it,
        // which is the normal case for the chunk under the eye.
        uint8_t enterAxis = 3;
        int8_t  enterSign = 0;

        const auto pointAt = [&](float at) {
            return XMFLOAT3(origin[0] + direction[0] * at,
                            origin[1] + direction[1] * at,
                            origin[2] + direction[2] * at);
        };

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

            hit.aabbMin = space.chunkMin(voxel[0], voxel[1], voxel[2]);
            hit.aabbMax = XMFLOAT3(hit.aabbMin.x + cell,
                                   hit.aabbMin.y + cell,
                                   hit.aabbMin.z + cell);

            hit.enterPoint = pointAt(hit.tEnter);
            hit.exitPoint  = pointAt(hit.tExit);
            hit.enterAxis  = enterAxis;
            hit.enterSign  = enterSign;

            if (out.size() < maxHits) out.push_back(hit);
            ++visited;

            if (exit >= tFar) break;

            t = tMaxAxis[nextAxis];
            tMaxAxis[nextAxis] += tDelta[nextAxis];
            voxel[nextAxis]    += step[nextAxis];

            if (step[nextAxis] == 0) break;

            // The face just crossed is the face the NEXT cell is entered through, seen
            // from that cell -- so a ray stepping +X enters its neighbour by the -X face.
            enterAxis = static_cast<uint8_t>(nextAxis);
            enterSign = static_cast<int8_t>(step[nextAxis]);
        }

        return visited;
    }

}
