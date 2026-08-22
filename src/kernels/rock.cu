#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

#include "density_csg.cuh"

struct alignas(16) ChunkParams {
    uint16_t cx, cy, cz, _pad;
    uint32_t pageIndex;
    uint32_t _pad2;
};

struct alignas(16) RockGpuParams {
    float worldToLocal[12];

    float radius;
    float ridgeAmplitude;
    float noiseFrequency;
    float warpStrength;
    float blendRadius;
    float lipschitz;
    float bandMetres;

    uint32_t octaves;
    uint32_t seed;
    uint32_t blendMode;
    uint32_t _pad[2];
};

#include "rock_sdf.cuh"

__device__ __forceinline__ float rockSdfLocal(float px, float py, float pz,
                                              const RockGpuParams& p) {
    return rockSdfLocal(px, py, pz, p.radius, p.ridgeAmplitude,
                        p.noiseFrequency, p.warpStrength, p.octaves, p.seed);
}

extern "C" __global__ void rock_apply_kernel(
    const ChunkParams* __restrict__ chunkList,
    uint32_t chunkCount,
    uint8_t* pool,
    uint32_t lodDim,
    float worldMinX, float worldMinY, float worldMinZ,
    float voxelSize,
    RockGpuParams params)
{
    const uint32_t chunkIdx = blockIdx.x;
    if (chunkIdx >= chunkCount) return;

    __shared__ ChunkParams s_chunk;
    if (threadIdx.x == 0u && threadIdx.y == 0u) {
        s_chunk = chunkList[chunkIdx];
    }
    __syncthreads();

    if (s_chunk.pageIndex == 0xFFFFFFFFu) return;

    const uint32_t lx = threadIdx.x;
    const uint32_t lz = threadIdx.y;
    if (lx >= lodDim || lz >= lodDim) return;

    const uint32_t pageVoxels = lodDim * lodDim * lodDim;
    uint8_t* chunkBase = pool + (size_t)s_chunk.pageIndex * pageVoxels;

    const uint32_t gx = (uint32_t)s_chunk.cx * lodDim + lx;
    const uint32_t gz = (uint32_t)s_chunk.cz * lodDim + lz;

    const float wx = worldMinX + (float)gx * voxelSize;
    const float wz = worldMinZ + (float)gz * voxelSize;

    const float bandReach = densityCsgReach(params.blendMode, params.bandMetres, params.blendRadius);
    const float reach = params.radius * (1.0f + fabsf(params.ridgeAmplitude))
                      + fabsf(params.warpStrength);
    const float skipRadius = reach + (bandReach / fmaxf(params.lipschitz, 1e-6f));

    const bool visitAll = densityCsgVisitsWholeChunk(params.blendMode);

    const float* m = params.worldToLocal;

    for (uint32_t ly = 0u; ly < lodDim; ++ly) {
        const uint32_t gy = (uint32_t)s_chunk.cy * lodDim + ly;
        const float wy = worldMinY + (float)gy * voxelSize;

        const float px = m[0] * wx + m[1] * wy + m[2]  * wz + m[3];
        const float py = m[4] * wx + m[5] * wy + m[6]  * wz + m[7];
        const float pz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];

        const float lenSq = px * px + py * py + pz * pz;
        if (!visitAll && lenSq > skipRadius * skipRadius) continue;

        const float dLocal = rockSdfLocal(px, py, pz, params);
        const float dWorld = dLocal * params.lipschitz;

        if (!visitAll && dWorld > bandReach) continue;

        uint8_t* addr = chunkBase + ly * (lodDim * lodDim) + lz * lodDim + lx;
        densityAtomicCsgU8(addr, dWorld, params.blendMode,
                           params.blendRadius, params.bandMetres);
    }
}
