#include <cuda_runtime.h>
#include <device_functions.h>
#include <device_launch_parameters.h>

__device__ unsigned int pcg_hash(unsigned int input) {
    unsigned int state = input * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ float random_float(unsigned int& seed) {
    seed = pcg_hash(seed);
    return (float)seed / (float)0xFFFFFFFFu;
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
    if (tid >= spawnCount) return;

    unsigned int startOffset = compactedCount ? *compactedCount : 0; 
    unsigned int index = startOffset + tid;

    if (index >= maxParticles) return;

    unsigned int seed = pcg_hash(tid ^ frameSeed);

    float x = areaMin.x + random_float(seed) * (areaMax.x - areaMin.x);
    float y = areaMin.y + random_float(seed) * (areaMax.y - areaMin.y);
    float z = areaMin.z + random_float(seed) * (areaMax.z - areaMin.z);
    
    float life = baseLife + (random_float(seed) * 2.0f - 1.0f); 

    positions[index]  = make_float4(x, y, z, life);
    velocities[index] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
}