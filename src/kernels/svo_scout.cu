#include "kernels/svo_page_state.cuh"
#include "kernels/svo_sampler.cuh"

#include <cuda_runtime.h>
#include <stdint.h>

#define SCOUT_PAGEID_CHUNK_BITS 28u
#define SCOUT_PAGEID_CHUNK_MASK ((1u << SCOUT_PAGEID_CHUNK_BITS) - 1u)
#define SCOUT_PAGEID_NONE       0xFFFFFFFFu

#define SCOUT_HASH_SLOTS 8192u
#define SCOUT_MAX_UNIQUE 4096u
#define SCOUT_MAX_PROBES 32u

#define SCOUT_MAX_CASCADES 16u

struct ScoutCascade {
    const uint32_t* pageTable;
    const uint8_t*  pool;

    uint32_t gridX, gridY, gridZ;

    uint32_t pageDim;

    float voxelX, voxelY, voxelZ;

    float voxelMin;
};

static_assert(sizeof(ScoutCascade) == 48, "host ScoutCascadeGpu in svoScout.cpp must agree");

struct ScoutParams {
    float ox, oy, oz;
    float fx, fy, fz;
    float rx, ry, rz;
    float ux, uy, uz;

    uint32_t tilesX, tilesY;

    float coneSlope;

    float tMin, tMax;

    float worldMinX, worldMinY, worldMinZ;
    float worldMaxX, worldMaxY, worldMaxZ;

    uint32_t cascadeCount;

    uint32_t maxSteps;

    uint32_t solidThreshold;

    uint32_t maxHolesPerRay;
};

#define SCOUT_TILE_NONE     0u
#define SCOUT_TILE_RESIDENT 1u
#define SCOUT_TILE_SOLID    2u
#define SCOUT_TILE_SPIKE    3u
#define SCOUT_TILE_FALLBACK 4u
#define SCOUT_TILE_EXHAUSTED 5u

__device__ __forceinline__ uint32_t scoutTile(uint32_t outcome, uint32_t holes, uint32_t lod) {
    return (outcome << 28) | ((holes & 0xFFFFFu) << 8) | (lod & 0xFFu);
}

__device__ __forceinline__ uint32_t scoutHash(uint32_t value) {
    value = (value ^ 61u) ^ (value >> 16);
    value += value << 3;
    value ^= value >> 4;
    value *= 0x27D4EB2Du;
    value ^= value >> 15;
    return value;
}

__device__ __forceinline__ void scoutEmit(uint32_t packed, uint32_t* table, uint32_t* outList) {
    uint32_t slot = scoutHash(packed) & (SCOUT_HASH_SLOTS - 1u);

    for (uint32_t probe = 0; probe < SCOUT_MAX_PROBES; ++probe) {
        const uint32_t previous = atomicCAS(&table[slot], SCOUT_PAGEID_NONE, packed);

        if (previous == packed) return;

        if (previous == SCOUT_PAGEID_NONE) {
            const uint32_t at = atomicAdd(&outList[0], 1u);
            if (at < SCOUT_MAX_UNIQUE) outList[1u + at] = packed;
            return;
        }

        slot = (slot + 1u) & (SCOUT_HASH_SLOTS - 1u);
    }

}

__device__ __forceinline__ uint32_t scoutIdealLod(const ScoutCascade* cascades,
                                                  uint32_t count, float coneRadius) {
    uint32_t coarsestLive = 0u;
    bool haveLive = false;

    for (uint32_t lod = 0; lod < count; ++lod) {
        if (cascades[lod].pageTable == nullptr) continue;

        coarsestLive = lod;
        haveLive = true;

        if (cascades[lod].voxelMin >= coneRadius) return lod;
    }

    return haveLive ? coarsestLive : 0u;
}

__device__ __forceinline__ bool scoutLocate(const ScoutCascade& c,
                                            float px, float py, float pz,
                                            float worldMinX, float worldMinY, float worldMinZ,
                                            uint32_t& outPage, uint32_t& outVoxelIndex) {
    const float vfx = floorf((px - worldMinX) / c.voxelX);
    const float vfy = floorf((py - worldMinY) / c.voxelY);
    const float vfz = floorf((pz - worldMinZ) / c.voxelZ);

    if (vfx < 0.0f || vfy < 0.0f || vfz < 0.0f) return false;

    const uint32_t vx = (uint32_t)vfx;
    const uint32_t vy = (uint32_t)vfy;
    const uint32_t vz = (uint32_t)vfz;

    const uint32_t gx = vx / c.pageDim;
    const uint32_t gy = vy / c.pageDim;
    const uint32_t gz = vz / c.pageDim;

    if (gx >= c.gridX || gy >= c.gridY || gz >= c.gridZ) return false;

    outPage = gy * c.gridX * c.gridZ + gz * c.gridX + gx;

    const uint32_t lx = vx % c.pageDim;
    const uint32_t ly = vy % c.pageDim;
    const uint32_t lz = vz % c.pageDim;
    outVoxelIndex = ly * c.pageDim * c.pageDim + lz * c.pageDim + lx;
    return true;
}

__device__ __forceinline__ bool scoutClipToWorld(const ScoutParams& p,
                                                 float dx, float dy, float dz,
                                                 float& tEnter, float& tExit) {
    tEnter = p.tMin;
    tExit  = p.tMax;

    const float o[3] = { p.ox, p.oy, p.oz };
    const float d[3] = { dx, dy, dz };
    const float lo[3] = { p.worldMinX, p.worldMinY, p.worldMinZ };
    const float hi[3] = { p.worldMaxX, p.worldMaxY, p.worldMaxZ };

    for (int axis = 0; axis < 3; ++axis) {
        if (fabsf(d[axis]) < 1e-8f) {
            if (o[axis] < lo[axis] || o[axis] > hi[axis]) return false;
            continue;
        }

        const float inv = 1.0f / d[axis];
        float t0 = (lo[axis] - o[axis]) * inv;
        float t1 = (hi[axis] - o[axis]) * inv;
        if (t0 > t1) { const float swap = t0; t0 = t1; t1 = swap; }

        tEnter = fmaxf(tEnter, t0);
        tExit  = fminf(tExit,  t1);
        if (tEnter > tExit) return false;
    }
    return true;
}

static_assert(sizeof(ScoutParams) == 108, "host ScoutParamsGpu in svoScout.cpp must agree");

extern "C" __global__ void svo_scout_kernel(ScoutParams params,
                                            const ScoutCascade* __restrict__ cascades,
                                            uint32_t* __restrict__ hashTable,
                                            uint32_t* __restrict__ outList,
                                            uint32_t* __restrict__ outTiles) {
    const uint32_t tx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= params.tilesX || ty >= params.tilesY) return;

    const uint32_t tile = ty * params.tilesX + tx;

    if (outTiles) outTiles[tile] = scoutTile(SCOUT_TILE_NONE, 0u, 0u);

    if (params.cascadeCount == 0u) return;

    const float ndcX = (2.0f * ((float)tx + 0.5f) / (float)params.tilesX) - 1.0f;
    const float ndcY = 1.0f - (2.0f * ((float)ty + 0.5f) / (float)params.tilesY);

    float dx = params.fx + ndcX * params.rx + ndcY * params.ux;
    float dy = params.fy + ndcX * params.ry + ndcY * params.uy;
    float dz = params.fz + ndcX * params.rz + ndcY * params.uz;

    const float len = sqrtf(dx * dx + dy * dy + dz * dz);
    if (!(len > 1e-8f)) return;
    dx /= len; dy /= len; dz /= len;

    float t = params.tMin;
    float tExit = params.tMax;
    if (!scoutClipToWorld(params, dx, dy, dz, t, tExit)) return;

    t = fmaxf(t, params.tMin);

    uint32_t emitted = 0;

    uint32_t lastLod = 0;

    uint32_t sawFallback = 0;

#define SCOUT_RECORD(outcome)     do { if (outTiles) outTiles[tile] =         scoutTile(emitted ? SCOUT_TILE_SPIKE : (outcome), emitted, lastLod); } while (0)

    uint32_t step = 0;
    for (; step < params.maxSteps && t < tExit; ++step) {
        const float px = params.ox + dx * t;
        const float py = params.oy + dy * t;
        const float pz = params.oz + dz * t;

        const float coneRadius = params.coneSlope * t;
        const uint32_t lod = scoutIdealLod(cascades, params.cascadeCount, coneRadius);
        const ScoutCascade& c = cascades[lod];

        if (c.pageTable == nullptr) { SCOUT_RECORD(SCOUT_TILE_NONE); return; }

        const float pageSpan = c.voxelMin * (float)c.pageDim;

        uint32_t page = 0, voxel = 0;
        if (!scoutLocate(c, px, py, pz, params.worldMinX, params.worldMinY, params.worldMinZ,
                         page, voxel)) {
            t += fmaxf(pageSpan, 1e-3f);
            continue;
        }

        const uint32_t state = c.pageTable[page];

        if (state == SVO_PAGE_FALLBACK) sawFallback = 1u;

        if (state == SVO_PAGE_EMPTY || state == SVO_PAGE_FALLBACK) {
            t += fmaxf(pageSpan, 1e-3f);
            continue;
        }

        if (svoPageIsPending(state)) {
            lastLod = lod;
            scoutEmit((lod << SCOUT_PAGEID_CHUNK_BITS) | (page & SCOUT_PAGEID_CHUNK_MASK),
                      hashTable, outList);

            if (++emitted >= params.maxHolesPerRay) { SCOUT_RECORD(SCOUT_TILE_SPIKE); return; }

            t += fmaxf(pageSpan, 1e-3f);
            continue;
        }

        if (state == SVO_PAGE_SOLID) { lastLod = lod; SCOUT_RECORD(SCOUT_TILE_SOLID); return; }

        if (!svoPageIsResident(state)) { SCOUT_RECORD(SCOUT_TILE_NONE); return; }

        const size_t offset = (size_t)state * ((size_t)c.pageDim * c.pageDim * c.pageDim)
                            + (size_t)voxel;

        if ((uint32_t)c.pool[offset] >= params.solidThreshold) {
            lastLod = lod;
            SCOUT_RECORD(SCOUT_TILE_RESIDENT);
            return;
        }

        t += fmaxf(c.voxelMin, 1e-3f);
    }

    const bool outOfSteps = step >= params.maxSteps;
    const uint32_t ending = !outOfSteps  ? SCOUT_TILE_NONE
                          : sawFallback  ? SCOUT_TILE_FALLBACK
                                         : SCOUT_TILE_EXHAUSTED;
    SCOUT_RECORD(ending);

#undef SCOUT_RECORD
}

extern "C" __global__ void svo_scout_clear_kernel(uint32_t* __restrict__ hashTable,
                                                  uint32_t* __restrict__ outList) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < SCOUT_HASH_SLOTS) hashTable[i] = SCOUT_PAGEID_NONE;

    if (i == 0u) outList[0] = 0u;
}
