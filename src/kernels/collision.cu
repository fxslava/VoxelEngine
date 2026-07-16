#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// Helper for normalizing a 3D vector
__device__ float3 normalize_vec(float3 v) {
    float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len > 1e-6f) {
        v.x /= len;
        v.y /= len;
        v.z /= len;
    }
    return v;
}

extern "C" __global__ void collide_heightmap_kernel(
    float4* positions,
    float4* velocities,
    cudaTextureObject_t heightmap, 
    unsigned int count,
    float3 aabbMin,       
    float3 aabbMax,       
    float heightScale,    
    float bounce,         
    float friction)       
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    float4 pos = positions[tid];
    
    // Ignore dead particles
    if (pos.w <= 0.0f) return;

    // 1. AABB Check
    if (pos.x < aabbMin.x || pos.x > aabbMax.x ||
        pos.z < aabbMin.z || pos.z > aabbMax.z) 
    {
        return; 
    }

    // 2. Convert X, Z into texture UVs [0.0, 1.0]
    float u = (pos.x - aabbMin.x) / (aabbMax.x - aabbMin.x);
    float v = (pos.z - aabbMin.z) / (aabbMax.z - aabbMin.z);

    // IMPORTANT: use tex2DLod for sampling from a compute context
    float h = tex2DLod<float>(heightmap, u, v, 0.0f);
    float terrainScaleY = aabbMax.y - aabbMin.y;
    float terrainY = aabbMin.y + (h * terrainScaleY);

    // 4. Collision check
    if (pos.y <= terrainY) {
        float4 vel = velocities[tid];

        // --- NORMAL COMPUTATION (Finite Differences) ---
        float eps = 0.001f; // Offset for sampling the neighbors
        
        float hL = tex2DLod<float>(heightmap, u - eps, v, 0.0f);
        float hR = tex2DLod<float>(heightmap, u + eps, v, 0.0f);
        float hD = tex2DLod<float>(heightmap, u, v - eps, 0.0f);
        float hU = tex2DLod<float>(heightmap, u, v + eps, 0.0f);

        // Height gradient (X and Z derivatives, accounting for world scale)
        float dHdx = ((hR - hL) / (2.0f * eps)) * terrainScaleY / (aabbMax.x - aabbMin.x);
        float dHdz = ((hU - hD) / (2.0f * eps)) * terrainScaleY / (aabbMax.z - aabbMin.z);

        // Normal vector: N = (-dHdx, 1.0, -dHdz)
        float3 normal = make_float3(-dHdx, 1.0f, -dHdz);
        normal = normalize_vec(normal);
        // ------------------------------------------------

        // --- VELOCITY REDIRECTION (Sliding / Deflection) ---
        float3 vel3 = make_float3(vel.x, vel.y, vel.z);
        
        // Project the velocity onto the normal (dot product)
        float dotVN = vel3.x * normal.x + vel3.y * normal.y + vel3.z * normal.z;

        // If the particle is flying "into" the slope
        if (dotVN < 0.0f) {
            // 1. Subtract the velocity component pointing straight into the ground.
            // Only the tangential velocity (along the slope) remains
            vel3.x -= normal.x * dotVN;
            vel3.y -= normal.y * dotVN;
            vel3.z -= normal.z * dotVN;

            // 2. Add a bounce off the normal (if bounce > 0)
            vel3.x -= normal.x * dotVN * bounce;
            vel3.y -= normal.y * dotVN * bounce;
            vel3.z -= normal.z * dotVN * bounce;

            // 3. Apply friction to the resulting velocity
            vel.x = vel3.x * friction;
            vel.y = vel3.y * friction;
            vel.z = vel3.z * friction;
        }
        // ------------------------------------------------

        // Push the particle up to the surface so it doesn't get stuck
        pos.y = terrainY + 0.05f;

        // Write back in-place
        positions[tid] = pos;
        velocities[tid] = vel;
    }
}