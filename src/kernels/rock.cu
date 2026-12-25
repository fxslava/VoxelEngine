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

// One thread owns one density byte. Coordinates use the same integer sample
// lattice as the CSG kernels, including the first voxel across a chunk edge.
extern "C" __global__ void brush_density_kernel(
    uint8_t* page, uint32_t* changed, uint32_t op, uint32_t cx, uint32_t cy, uint32_t cz,
    float minX, float minY, float minZ, float step, float band,
    float x, float y, float z, float radius, float strength,
    float nx, float ny, float nz, float planeOffset,
    const uint8_t* original, const uint8_t* adjacent, uint32_t outside, uint32_t prior,
    const uint8_t* faceX, const uint8_t* faceZ, const uint8_t* faceY, uint8_t* pending)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32768u) return;
    const float wx = minX + float(cx * 32u + (i & 31u)) * step;
    const float wy = minY + float(cy * 32u + (i >> 10u)) * step;
    const float wz = minZ + float(cz * 32u + ((i >> 5u) & 31u)) * step;
    const float dx = wx - x, dy = wy - y, dz = wz - z;
    const float d = sqrtf(dx * dx + dy * dy + dz * dz) - radius;
    const uint8_t before = page[i];
    uint8_t after;
    if (op == 2u) {
        const uint32_t local[3] = {i & 31u, (i >> 5) & 31u, i >> 10};
        const uint32_t offset[3] = {i >> 5, (i >> 10) * 32 + local[0], i & 1023u};
        const uint8_t* faces[3] = {faceX, faceZ, faceY};
        // Save the original positive faces even for voxels outside the sphere.
        // On retry these bytes are overwritten, never consumed until commit.
        #pragma unroll
        for (unsigned axis = 0; axis < 3; ++axis)
            if (local[axis] == 31) pending[axis * 1024 + offset[axis]] = before;
        if (d > 0) return;

        uint32_t sum = 2 * before;
        #pragma unroll
        for (unsigned axis = 0; axis < 3; ++axis) {
            const unsigned stride = 1u << (5 * axis);
            const unsigned side = 2 * axis;
            if (local[axis] > 0) sum += original[i - stride];
            else if (outside & (1u << side)) sum += before;
            else if (prior & (1u << side)) sum += faces[axis][offset[axis]];
            else sum += adjacent[side * 32768 + i + 31 * stride];
            if (local[axis] < 31) sum += original[i + stride];
            else if (outside & (2u << side)) sum += before;
            else sum += adjacent[(side + 1) * 32768 + i - 31 * stride];
        }
        after = uint8_t((sum + 4) >> 3);
    } else if (op == 3u) {
        if (d > 0) return;
        after = densityQuantise(nx * wx + ny * wy + nz * wz - planeOffset, band);
    } else {
        if (d > band) return;
        after = densityCsgCombine(before, d, op, 0.0f, band);
    }
    page[i] = uint8_t(float(before) + strength * (float(after) - float(before)) + 0.5f);
    if (page[i] != before) atomicExch(changed, 1u);
}
