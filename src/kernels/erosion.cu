#include <cuda_runtime.h>
#include <math_constants.h>

// KERNEL 1: Particle simulation and delta accumulation
extern "C" __global__ void erosion_step_kernel(
    float4* positions, float4* velocities, 
    cudaTextureObject_t heightmapTex,   // Read the height from here
    float* heightmapDeltas,             // [NEW] Write changes here via atomicAdd!
    unsigned int mapWidth, unsigned int mapHeight, 
    unsigned int count, float3 aabbMin, float3 aabbMax, float dt,
    float friction, float inertia, float capacityFactor, 
    float dissolveRate, float depositionRate, float evaporationRate)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    float4 pos = positions[tid];
    if (pos.w <= 0.0f) return; 

    if (pos.x < aabbMin.x || pos.x > aabbMax.x || pos.z < aabbMin.z || pos.z > aabbMax.z) {
        pos.w = 0.0f; 
        positions[tid] = pos;
        return;
    }

    float4 vel = velocities[tid];
    float scaleX = aabbMax.x - aabbMin.x;
    float scaleZ = aabbMax.z - aabbMin.z;
    float scaleY = aabbMax.y - aabbMin.y;

    float u = (pos.x - aabbMin.x) / scaleX;
    float v = (pos.z - aabbMin.z) / scaleZ;

    // --- [FIX 1]: Wide gradient ---
    // We used to look at the adjacent 1 pixel (1.0f).
    // Now we "feel out" the terrain 2-3 pixels away.
    // This keeps a droplet from getting stuck in a narrow micro-crevice and makes channels wider!
    float lookahead = 2.0f; 
    float epsU = lookahead / (float)mapWidth; 
    float epsV = lookahead / (float)mapHeight;

    float h  = tex2DLod<float>(heightmapTex, u, v, 0.0f);
    float hL = tex2DLod<float>(heightmapTex, u - epsU, v, 0.0f);
    float hR = tex2DLod<float>(heightmapTex, u + epsU, v, 0.0f);
    float hD = tex2DLod<float>(heightmapTex, u, v - epsV, 0.0f);
    float hU = tex2DLod<float>(heightmapTex, u, v + epsV, 0.0f);

    float dHdx = (hR - hL) * scaleY / (2.0f * epsU * scaleX);
    float dHdz = (hU - hD) * scaleY / (2.0f * epsV * scaleZ);

    float max_gradient = 2.0f;
    dHdx = max(min(dHdx, max_gradient), -max_gradient);
    dHdz = max(min(dHdz, max_gradient), -max_gradient);

    // Direction vector based on inertia
    float dirX = vel.x * inertia - dHdx * (1.0f - inertia);
    float dirZ = vel.z * inertia - dHdz * (1.0f - inertia);

    // --- [FIX 2]: Turbulence (channel meandering) ---
    // Fast hash to generate a random number right in the kernel without stored state
    unsigned int seed = tid ^ __float_as_uint(pos.x) ^ __float_as_uint(pos.z);
    seed ^= seed >> 16;
    seed *= 0x85ebca6b;
    seed ^= seed >> 13;
    seed *= 0xc2b2ae35;
    seed ^= seed >> 16;
    
    // Get noise in the range -1.0 to 1.0
    float jitterX = ((float)(seed & 0xFFFF) / 65535.0f) * 2.0f - 1.0f;
    float jitterZ = ((float)(seed >> 16) / 65535.0f) * 2.0f - 1.0f;

    // Mix noise into the flow direction.
    // The higher the turbulence, the harder the water slams the banks, eroding them sideways!
    float turbulence = 1.0f; 
    dirX += jitterX * turbulence;
    dirZ += jitterZ * turbulence;
    // ----------------------------------------------------
    
    float len = sqrtf(dirX * dirX + dirZ * dirZ);
    if (len > 0.0001f) { dirX /= len; dirZ /= len; } 
    else { dirX = 0.0f; dirZ = 0.0f; }

    if (len < 0.01f) {
        evaporationRate *= 50.0f; 
    }

    float max_speed = 10.0f; 
    float speed = min(len * 50.0f, max_speed);

    pos.x += dirX * speed * dt; 
    pos.z += dirZ * speed * dt;
    pos.y = aabbMin.y + (h * scaleY);

    // --- EROSION AND DEPOSITION ---
    float slope = sqrtf(dHdx * dHdx + dHdz * dHdz);
    
    // [FIX 1]: Remove the artificial slope minimum.
    // On a flat bottom (slope == 0) water no longer has the power to dig!
    float capacity = slope * speed * pos.w * capacityFactor;
    
    // [FIX 2]: The "puddle effect" (sediment shielding)
    // If a droplet has nearly stopped (stuck in a pit), it instantly
    // loses its ability to erode soil (even if it still had velocity).
    if (len < 0.05f) {
        capacity = 0.0f; 
    }

    float sediment = vel.w;
    float height_change = 0.0f; 
    float maxDigPerDrop = 0.0005f; 

    if (sediment < capacity) {
        // Dissolve soil (erosion)
        float amount = min((capacity - sediment) * dissolveRate * dt, h);
        amount = min(amount, maxDigPerDrop); 
        height_change = -amount; 
        sediment += amount;
    } else {
        // Drop soil (deposition)
        float amount = (sediment - capacity) * depositionRate * dt;
        
        // [FIX 3]: Forced sediment release in pits.
        // If we're in a pit, give ALL the sediment back to the terrain to heal the hole.
        if (len < 0.05f) {
            amount = sediment; 
        }
        
        // Allow depositing material faster than digging,
        // so pits silt up effectively.
        amount = min(amount, maxDigPerDrop * 5.0f); 
        height_change = amount;  
        sediment -= amount;
    }

    // 1. Compute the exact grid coordinates in pixels (float)
    float px_float = u * mapWidth;
    float py_float = v * mapHeight;

    // 2. Compute the base (top-left) pixel indices of the cell
    int px_int = (int)floorf(px_float);
    int py_int = (int)floorf(py_float);

    // 3. Compute the fractional part (the nodeX and nodeY from the screenshot)
    float fx = px_float - px_int;
    float fy = py_float - py_int;

    // 4. Guard all 4 neighbors against map-boundary overruns
    int px0 = max(0, min(px_int, (int)mapWidth - 1));
    int py0 = max(0, min(py_int, (int)mapHeight - 1));
    int px1 = max(0, min(px_int + 1, (int)mapWidth - 1));
    int py1 = max(0, min(py_int + 1, (int)mapHeight - 1));

    // 5. Compute the bilinear weights
    float w00 = (1.0f - fx) * (1.0f - fy); // Top-left
    float w10 = fx * (1.0f - fy);          // Top-right
    float w01 = (1.0f - fx) * fy;          // Bottom-left
    float w11 = fx * fy;                   // Bottom-right

    // 6. Atomically distribute the delta (both erosion and sediment) across the 4 pixels!
    atomicAdd(&heightmapDeltas[py0 * mapWidth + px0], height_change * w00);
    atomicAdd(&heightmapDeltas[py0 * mapWidth + px1], height_change * w10);
    atomicAdd(&heightmapDeltas[py1 * mapWidth + px0], height_change * w01);
    atomicAdd(&heightmapDeltas[py1 * mapWidth + px1], height_change * w11);

    // Finalization
    pos.w = max(pos.w - evaporationRate * dt, 0.0f);
    vel.x = dirX; vel.z = dirZ; vel.w = sediment;

    positions[tid] = pos;
    velocities[tid] = vel;
}

// KERNEL 2: Applying the SMOOTHED deltas to the surface
extern "C" __global__ void apply_erosion_deltas_kernel(
    cudaSurfaceObject_t heightmapSurf,
    float* heightmapDeltas,
    unsigned int mapWidth, unsigned int mapHeight)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= mapWidth || y >= mapHeight) return;

    // --- DELTA SMOOTHING (3x3 Gaussian-like filter) ---
    float smoothedDelta = 0.0f;
    float weightSum = 0.0f;

    // 3x3 filter weights: center = 4, edges = 2, corners = 1
    const float weights[3][3] = {
        {1.0f, 2.0f, 1.0f},
        {2.0f, 4.0f, 2.0f},
        {1.0f, 2.0f, 1.0f}
    };

    // Gather deltas from the neighbors (guarded against map-boundary overruns)
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = max(0, min((int)x + dx, (int)mapWidth - 1));
            int ny = max(0, min((int)y + dy, (int)mapHeight - 1));
            
            float w = weights[dy + 1][dx + 1];
            smoothedDelta += heightmapDeltas[ny * mapWidth + nx] * w;
            weightSum += w;
        }
    }
    
    // Normalize the delta
    smoothedDelta /= weightSum;

    // If this pixel (or its neighbors) had changes
    if (abs(smoothedDelta) > 0.000001f) {
        
        // The limit is still needed for extreme cases, but it can be softer now!
        // 0.01f is roughly 3 meters per frame
        float maxDeltaPerFrame = 0.01f; 
        smoothedDelta = max(min(smoothedDelta, maxDeltaPerFrame), -maxDeltaPerFrame);

        float h;
        surf2Dread(&h, heightmapSurf, x * sizeof(float), y);
        
        h = max(h + smoothedDelta, 0.0f); // Guard against digging below zero
        
        surf2Dwrite(h, heightmapSurf, x * sizeof(float), y);
    }
}