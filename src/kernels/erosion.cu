#include <cuda_runtime.h>
#include <math_constants.h>

extern "C" __global__ void erosion_step_kernel(
    float4* positions, float4* velocities, cudaSurfaceObject_t heightmapSurface,
    unsigned int count, float3 aabbMin, float3 aabbMax, float dt,
    float friction, float inertia, float capacityFactor, 
    float dissolveRate, float depositionRate, float evaporationRate)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    float4 pos = positions[tid];
    if (pos.w <= 0.0f) return; 

    // Проверка границ
    if (pos.x < aabbMin.x || pos.x > aabbMax.x || pos.z < aabbMin.z || pos.z > aabbMax.z) {
        pos.w = 0.0f; // Убиваем каплю, если вытекла за карту
        positions[tid] = pos;
        return;
    }

    float4 vel = velocities[tid];
    float scaleX = aabbMax.x - aabbMin.x;
    float scaleZ = aabbMax.z - aabbMin.z;
    float scaleY = aabbMax.y - aabbMin.y;

    float u = (pos.x - aabbMin.x) / scaleX;
    float v = (pos.z - aabbMin.z) / scaleZ;

    float epsU = 1.0f / 1024.0f; // Желательно передавать разрешение карты как uniform
    float epsV = 1.0f / 1024.0f;

    float h, hL, hR, hD, hU;
    surf2Dread(&h,  heightmapSurface, u * sizeof(float), v);
    surf2Dread(&hL, heightmapSurface, (u - epsU) * sizeof(float), v);
    surf2Dread(&hR, heightmapSurface, (u + epsU) * sizeof(float), v);
    surf2Dread(&hD, heightmapSurface, u * sizeof(float), v - epsV);
    surf2Dread(&hU, heightmapSurface, u * sizeof(float), v + epsV);

    // Градиент высоты (Наклон)
    float dHdx = (hR - hL) * scaleY / (2.0f * epsU * scaleX);
    float dHdz = (hU - hD) * scaleY / (2.0f * epsV * scaleZ);

    // Новое направление скорости
    float dirX = vel.x * inertia - dHdx * (1.0f - inertia);
    float dirZ = vel.z * inertia - dHdz * (1.0f - inertia);
    
    float len = sqrtf(dirX * dirX + dirZ * dirZ);
    if (len > 0.0001f) { dirX /= len; dirZ /= len; }

    pos.x += dirX * dt * 50.0f; // Умножаем на базовую скорость потока
    pos.z += dirZ * dt * 50.0f;

    // Обновление Y (прилипаем к земле)
    pos.y = aabbMin.y + h * scaleY;

    // --- ЭРОЗИЯ ---
    float speed = len;
    float slope = sqrtf(dHdx * dHdx + dHdz * dHdz);
    float capacity = max(slope, 0.05f) * speed * pos.w * capacityFactor;
    float sediment = vel.w;

    if (sediment < capacity) {
        float amount = min((capacity - sediment) * dissolveRate * dt, h); // Не копаем ниже 0
        h -= amount;
        sediment += amount;
    } else {
        float amount = (sediment - capacity) * depositionRate * dt;
        h += amount;
        sediment -= amount;
    }

    surf2Dwrite(h, heightmapSurface, u * sizeof(float), v);

    pos.w -= evaporationRate * dt;
    vel.x = dirX; vel.z = dirZ; vel.w = sediment;

    positions[tid] = pos;
    velocities[tid] = vel;
}