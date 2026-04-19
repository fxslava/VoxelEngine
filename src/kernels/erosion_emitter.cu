#include <cuda_runtime.h>

__device__ unsigned int murmur_hash(unsigned int k) {
    k ^= k >> 16; k *= 0x85ebca6b; k ^= k >> 13; k *= 0xc2b2ae35; k ^= k >> 16;
    return k;
}

struct RngState { unsigned int state; };

__device__ RngState init_rng(unsigned int index, unsigned int frameSeed) {
    RngState rng; rng.state = murmur_hash(murmur_hash(frameSeed) + index); return rng;
}

__device__ unsigned int rand_pcg(RngState& rng) {
    unsigned int old_state = rng.state;
    rng.state = old_state * 747796405u + 2891336453u;
    unsigned int word = ((old_state >> ((old_state >> 28u) + 4u)) ^ old_state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ float random_float(RngState& rng) { return (float)rand_pcg(rng) / (float)0xFFFFFFFFu; }
__device__ float random_range(RngState& rng, float minVal, float maxVal) { return minVal + random_float(rng) * (maxVal - minVal); }

extern "C" __global__ void emit_erosion_drops_kernel(
    float4* positions, float4* velocities, unsigned int* compactedCount,
    unsigned int spawnCount, unsigned int maxParticles,
    float3 aabbMin, float3 aabbMax, float initialWaterVolume,      
    unsigned int frameSeed, cudaTextureObject_t heightmap) 
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= maxParticles) return;

    unsigned int startOffset = compactedCount ? *compactedCount : 0; 
    unsigned int endOffset = startOffset + spawnCount;

    if (tid < startOffset) return; 
    if (tid >= endOffset) { positions[tid].w = 0.0f; return; }

    RngState rng = init_rng(tid, frameSeed); 
    float x = random_range(rng, aabbMin.x, aabbMax.x);
    float z = random_range(rng, aabbMin.z, aabbMax.z);
    
    float u = (x - aabbMin.x) / (aabbMax.x - aabbMin.x);
    float v = (z - aabbMin.z) / (aabbMax.z - aabbMin.z);

    float h = tex2DLod<float>(heightmap, u, v, 0.0f);
    float terrainScaleY = aabbMax.y - aabbMin.y;
    float y = aabbMin.y + (h * terrainScaleY) + 0.05f;

    positions[tid] = make_float4(x, y, z, initialWaterVolume);
    velocities[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); // Нет скорости, нет осадка
}