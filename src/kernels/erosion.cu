#include <cuda_runtime.h>
#include <math_constants.h>

extern "C" __global__ void erosion_step_kernel(
    float4* positions, float4* velocities, 
    cudaTextureObject_t heightmapTex,   // Для удобного чтения (как в collision.cu)
    cudaSurfaceObject_t heightmapSurf,  // Для точной записи
    unsigned int mapWidth, unsigned int mapHeight, // Нужны для перевода UV в пиксели
    unsigned int count, float3 aabbMin, float3 aabbMax, float dt,
    float friction, float inertia, float capacityFactor, 
    float dissolveRate, float depositionRate, float evaporationRate)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    float4 pos = positions[tid];
    if (pos.w <= 0.0f) return; 

    // Если капля вытекла за карту — мгновенно убиваем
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

    // --- Читаем высоту и соседей через ТЕКСТУРУ (с билинейной фильтрацией) ---
    float epsU = 1.0f / (float)mapWidth; 
    float epsV = 1.0f / (float)mapHeight;

    float h  = tex2DLod<float>(heightmapTex, u, v, 0.0f);
    float hL = tex2DLod<float>(heightmapTex, u - epsU, v, 0.0f);
    float hR = tex2DLod<float>(heightmapTex, u + epsU, v, 0.0f);
    float hD = tex2DLod<float>(heightmapTex, u, v - epsV, 0.0f);
    float hU = tex2DLod<float>(heightmapTex, u, v + epsV, 0.0f);

    // Градиент высоты (Наклон)
    float dHdx = (hR - hL) * scaleY / (2.0f * epsU * scaleX);
    float dHdz = (hU - hD) * scaleY / (2.0f * epsV * scaleZ);

    // Вектор направления на основе инерции и градиента
    float dirX = vel.x * inertia - dHdx * (1.0f - inertia);
    float dirZ = vel.z * inertia - dHdz * (1.0f - inertia);
    
    // len - это фактическая сила уклона + остаточная инерция
    float len = sqrtf(dirX * dirX + dirZ * dirZ);
    if (len > 0.0001f) { 
        dirX /= len; 
        dirZ /= len; 
    } else {
        dirX = 0.0f;
        dirZ = 0.0f;
    }

    // --- ФИЗИЧЕСКИЕ КОРРЕКТИРОВКИ ДВИЖЕНИЯ ---

    // 1. Оптимизация "Мертвых зон" (Озера/Ямы)
    if (len < 0.01f) {
        evaporationRate *= 50.0f; // Ускоряем испарение, чтобы капля быстро умерла и отдала грунт
    }

    // 2. Ограничение максимальной скорости (Terminal Velocity)
    // Защита симуляции от "водопадов" и бесконечного градиента
    float max_speed = 10.0f; 
    float speed = min(len * 50.0f, max_speed);

    pos.x += dirX * speed * dt; 
    pos.z += dirZ * speed * dt;

    // Ставим каплю точно на ландшафт
    pos.y = aabbMin.y + (h * scaleY);

    // --- ЭРОЗИЯ И ОСАЖДЕНИЕ ---
    float slope = sqrtf(dHdx * dHdx + dHdz * dHdz);
    
    // Вместимость осадка честно зависит от скорости (которая падает в ямах или ограничена на водопадах)
    float capacity = max(slope, 0.05f) * speed * pos.w * capacityFactor;
    float sediment = vel.w;

    if (sediment < capacity) {
        // Растворяем грунт (Эрозия). Запрещаем копать ниже h=0
        float amount = min((capacity - sediment) * dissolveRate * dt, h);
        h -= amount;
        sediment += amount;
    } else {
        // Уронить грунт (Осаждение)
        float amount = (sediment - capacity) * depositionRate * dt;
        h += amount;
        sediment -= amount;
    }

    // --- ЗАПИСЬ ЧЕРЕЗ ПОВЕРХНОСТЬ ---
    // Переводим UV [0, 1] в точные индексы пикселей!
    int px = max(0, min((int)(u * mapWidth), (int)mapWidth - 1));
    int py = max(0, min((int)(v * mapHeight), (int)mapHeight - 1));
    
    // Пишем: X в байтах (px * 4), Y в индексах (py)
    surf2Dwrite(h, heightmapSurf, px * sizeof(float), py);

    // Финализация: испаряем воду и сохраняем параметры
    pos.w = max(pos.w - evaporationRate * dt, 0.0f);
    vel.x = dirX; 
    vel.z = dirZ; 
    vel.w = sediment;

    positions[tid] = pos;
    velocities[tid] = vel;
}