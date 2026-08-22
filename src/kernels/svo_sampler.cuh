
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#include "svo_page_state.cuh"

__device__ __forceinline__ uint8_t getVoxelDensityLOD(
    int gx, int gy, int gz,
    const uint32_t* pageTable,
    const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lodDim)
{
    if (gx < 0 || gy < 0 || gz < 0) return 0;

    uint32_t cx = (uint32_t)gx / lodDim;
    uint32_t cy = (uint32_t)gy / lodDim;
    uint32_t cz = (uint32_t)gz / lodDim;

    if (cx >= gridX || cy >= gridY || cz >= gridZ) return 0;

    size_t macroIdx = (size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx;
    uint32_t pageState = pageTable[macroIdx];

    if (svoPageIsSentinel(pageState)) return svoSentinelDensity(pageState);

    uint32_t lx = (uint32_t)gx % lodDim;
    uint32_t ly = (uint32_t)gy % lodDim;
    uint32_t lz = (uint32_t)gz % lodDim;

    size_t voxelOffset = (size_t)pageState * (lodDim * lodDim * lodDim) +
                         (size_t)ly * (lodDim * lodDim) +
                         (size_t)lz * lodDim + lx;

    return lodPool[voxelOffset];
}

struct SvoParentCascade {
    const uint32_t* pageTable;
    const uint8_t*  pool;
    uint32_t gridX, gridY, gridZ;
    uint32_t pageDim;
    uint32_t shift;
};

static_assert(sizeof(SvoParentCascade) == 40, "host mirror in svoManager.cpp must agree");

#define SVO_MAX_PLUG_DEPTH 2u

__device__ __forceinline__ uint8_t svoPlugDensity(
    int gx, int gy, int gz,
    uint32_t baseState,
    const SvoParentCascade* parents, uint32_t parentCount)
{
    for (uint32_t i = 0; i < parentCount; ++i) {
        const SvoParentCascade p = parents[i];
        if (p.pageTable == nullptr || p.pool == nullptr || p.pageDim == 0) continue;

        if (p.shift > SVO_MAX_PLUG_DEPTH) break;

        const uint32_t vx = (uint32_t)gx >> p.shift;
        const uint32_t vy = (uint32_t)gy >> p.shift;
        const uint32_t vz = (uint32_t)gz >> p.shift;

        const uint32_t px = vx / p.pageDim, py = vy / p.pageDim, pz = vz / p.pageDim;
        if (px >= p.gridX || py >= p.gridY || pz >= p.gridZ) continue;

        const uint32_t state = p.pageTable[(size_t)py * p.gridX * p.gridZ
                                         + (size_t)pz * p.gridX + px];

        if (svoPageIsResident(state)) {
            const uint32_t lx = vx % p.pageDim, ly = vy % p.pageDim, lz = vz % p.pageDim;
            const size_t offset = (size_t)state * ((size_t)p.pageDim * p.pageDim * p.pageDim)
                                + (size_t)ly * p.pageDim * p.pageDim
                                + (size_t)lz * p.pageDim + lx;
            return p.pool[offset];
        }

        if (state == SVO_PAGE_SOLID) return (uint8_t)255;
        if (state == SVO_PAGE_EMPTY) return (uint8_t)0;

    }

    return svoSentinelDensity(baseState);
}

__device__ __forceinline__ uint8_t getVoxelDensityPlugged(
    int gx, int gy, int gz,
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lodDim,
    const SvoParentCascade* parents, uint32_t parentCount)
{
    if (gx < 0 || gy < 0 || gz < 0) return 0;

    const uint32_t cx = (uint32_t)gx / lodDim;
    const uint32_t cy = (uint32_t)gy / lodDim;
    const uint32_t cz = (uint32_t)gz / lodDim;
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return 0;

    const size_t macroIdx = (size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx;
    const uint32_t pageState = pageTable[macroIdx];

    if (svoPageIsSentinel(pageState)) {
        if (parents != nullptr && parentCount > 0 && svoPageIsPending(pageState)) {
            return svoPlugDensity(gx, gy, gz, pageState, parents, parentCount);
        }
        return svoSentinelDensity(pageState);
    }

    const uint32_t lx = (uint32_t)gx % lodDim;
    const uint32_t ly = (uint32_t)gy % lodDim;
    const uint32_t lz = (uint32_t)gz % lodDim;

    const size_t voxelOffset = (size_t)pageState * (lodDim * lodDim * lodDim)
                             + (size_t)ly * (lodDim * lodDim)
                             + (size_t)lz * lodDim + lx;
    return lodPool[voxelOffset];
}

__device__ __forceinline__ bool svoChunkHasPlug(
    uint32_t cx, uint32_t cy, uint32_t cz,
    const uint32_t* pageTable, uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    uint32_t lodDim,
    const SvoParentCascade* parents, uint32_t parentCount)
{
    if (parents == nullptr || parentCount == 0) return false;
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return false;

    const uint32_t state = pageTable[(size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx];
    if (!svoPageIsPending(state)) return false;

    const int gx = (int)(cx * lodDim);
    const int gy = (int)(cy * lodDim);
    const int gz = (int)(cz * lodDim);

    for (uint32_t i = 0; i < parentCount; ++i) {
        const SvoParentCascade p = parents[i];
        if (p.pageTable == nullptr || p.pool == nullptr || p.pageDim == 0) continue;

        if (p.shift > SVO_MAX_PLUG_DEPTH) break;

        const uint32_t px = ((uint32_t)gx >> p.shift) / p.pageDim;
        const uint32_t py = ((uint32_t)gy >> p.shift) / p.pageDim;
        const uint32_t pz = ((uint32_t)gz >> p.shift) / p.pageDim;
        if (px >= p.gridX || py >= p.gridY || pz >= p.gridZ) continue;

        const uint32_t ps = p.pageTable[(size_t)py * p.gridX * p.gridZ
                                      + (size_t)pz * p.gridX + px];

        if (svoPageIsResident(ps)) return true;
        if (ps == SVO_PAGE_SOLID || ps == SVO_PAGE_EMPTY) return false;
    }
    return false;
}
