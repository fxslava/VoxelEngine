#include <cuda_runtime.h>
#include <device_functions.h>
#include <device_launch_parameters.h>

__device__ unsigned int murmur_hash(unsigned int k) {
    k ^= k >> 16;
    k *= 0x85ebca6b;
    k ^= k >> 13;
    k *= 0xc2b2ae35;
    k ^= k >> 16;
    return k;
}

struct RngState {
    unsigned int state;
};

__device__ RngState init_rng(unsigned int index, unsigned int frameSeed) {
    RngState rng;
    rng.state = murmur_hash(murmur_hash(frameSeed) + index);
    return rng;
}

__device__ unsigned int rand_pcg(RngState& rng) {
    unsigned int old_state = rng.state;

    rng.state = old_state * 747796405u + 2891336453u;

    unsigned int word = ((old_state >> ((old_state >> 28u) + 4u)) ^ old_state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ float random_float(RngState& rng) {
    return (float)rand_pcg(rng) / (float)0xFFFFFFFFu;
}

__device__ float random_range(RngState& rng, float minVal, float maxVal) {
    return minVal + random_float(rng) * (maxVal - minVal);
}

extern "C" __global__ void emit_particles_kernel(
    float4* positions,
    float4* velocities,
    unsigned int* compactedCount,
    unsigned int spawnCount,
    unsigned int maxParticles,
    float3 areaMin,
    float3 areaMax,
    float baseLife,
    unsigned int frameSeed)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= maxParticles) return;

    unsigned int startOffset = compactedCount ? *compactedCount : 0;
    unsigned int endOffset = startOffset + spawnCount;

    if (tid < startOffset) {
        return;
    }
    else if (tid >= endOffset) {
        positions[tid].w = 0.0f;
        return;
    }

    RngState rng = init_rng(tid, frameSeed);

    float x = random_range(rng, areaMin.x, areaMax.x);
    float y = random_range(rng, areaMin.y, areaMax.y);
    float z = random_range(rng, areaMin.z, areaMax.z);

    float life = baseLife + random_range(rng, -1.0f, 1.0f);
    positions[tid] = make_float4(x, y, z, life);

    float vx = random_range(rng, -2.0f, 2.0f);
    float vy = random_range(rng, -2.0f, 2.0f);
    float vz = random_range(rng, -2.0f, 2.0f);
    velocities[tid] = make_float4(vx, vy, vz, 1.0f);
}
