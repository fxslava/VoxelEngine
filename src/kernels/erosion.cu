#include <cuda_runtime.h>
#include <math_constants.h>

// ЯДРО 1: Симуляция частиц и накопление дельт
extern "C" __global__ void erosion_step_kernel(
    float4* positions, float4* velocities, 
    cudaTextureObject_t heightmapTex,   // Читаем высоту отсюда
    float* heightmapDeltas,             // [NEW] Пишем изменения сюда через atomicAdd!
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

    // --- [НОВЫЙ ФИКС]: Лимит вертикальной скорости (Градиента) ---
    // Ограничиваем максимальный воспринимаемый уклон. 
    // Значение 2.0 соответствует очень крутому склону (~63 градуса). 
    // Всё, что круче, считается "свободным падением", где эрозионная сила стены больше не растет.
    float max_gradient = 2.0f;
    dHdx = max(min(dHdx, max_gradient), -max_gradient);
    dHdz = max(min(dHdz, max_gradient), -max_gradient);
    // -------------------------------------------------------------

    // Вектор направления на основе инерции и сглаженного градиента
    float dirX = vel.x * inertia - dHdx * (1.0f - inertia);
    float dirZ = vel.z * inertia - dHdz * (1.0f - inertia);
    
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

    // --- ЭРОЗИЯ И ОСАЖДЕНИЕ ---
    float slope = sqrtf(dHdx * dHdx + dHdz * dHdz);
    
    // [ФИКС 1]: Убираем искусственный минимум уклона. 
    // На плоском дне (slope == 0) вода больше не имеет силы копать!
    float capacity = slope * speed * pos.w * capacityFactor;
    
    // [ФИКС 2]: "Эффект лужи" (Sediment Shielding)
    // Если капля практически остановилась (застряла в яме), она мгновенно 
    // теряет способность размывать грунт (даже если у нее была скорость).
    if (len < 0.05f) {
        capacity = 0.0f; 
    }

    float sediment = vel.w;
    float height_change = 0.0f; 
    float maxDigPerDrop = 0.0005f; 

    if (sediment < capacity) {
        // Растворяем грунт (Эрозия)
        float amount = min((capacity - sediment) * dissolveRate * dt, h);
        amount = min(amount, maxDigPerDrop); 
        height_change = -amount; 
        sediment += amount;
    } else {
        // Уронить грунт (Осаждение)
        float amount = (sediment - capacity) * depositionRate * dt;
        
        // [ФИКС 3]: Форсированный сброс осадка в ямах.
        // Если мы в яме, отдаем ВЕСЬ грунт ландшафту, чтобы залечить дыру.
        if (len < 0.05f) {
            amount = sediment; 
        }
        
        // Разрешаем намывать породу (осаждать) быстрее, чем копать, 
        // чтобы ямы эффективно "заиливались".
        amount = min(amount, maxDigPerDrop * 5.0f); 
        height_change = amount;  
        sediment -= amount;
    }

    // Атомарная запись дельты в буфер
    int px = max(0, min((int)(u * mapWidth), (int)mapWidth - 1));
    int py = max(0, min((int)(v * mapHeight), (int)mapHeight - 1));
    atomicAdd(&heightmapDeltas[py * mapWidth + px], height_change);

    pos.w = max(pos.w - evaporationRate * dt, 0.0f);
    vel.x = dirX; vel.z = dirZ; vel.w = sediment;

    positions[tid] = pos;
    velocities[tid] = vel;
}

// ЯДРО 2: Применение СГЛАЖЕННЫХ дельт к поверхности
extern "C" __global__ void apply_erosion_deltas_kernel(
    cudaSurfaceObject_t heightmapSurf,
    float* heightmapDeltas,
    unsigned int mapWidth, unsigned int mapHeight)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= mapWidth || y >= mapHeight) return;

    // --- СГЛАЖИВАНИЕ ДЕЛЬТ (3x3 Gaussian-подобный фильтр) ---
    float smoothedDelta = 0.0f;
    float weightSum = 0.0f;

    // Веса для 3x3 фильтра: Центр = 4, Края = 2, Углы = 1
    const float weights[3][3] = {
        {1.0f, 2.0f, 1.0f},
        {2.0f, 4.0f, 2.0f},
        {1.0f, 2.0f, 1.0f}
    };

    // Собираем дельты с соседей (с защитой от выхода за границы карты)
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = max(0, min((int)x + dx, (int)mapWidth - 1));
            int ny = max(0, min((int)y + dy, (int)mapHeight - 1));
            
            float w = weights[dy + 1][dx + 1];
            smoothedDelta += heightmapDeltas[ny * mapWidth + nx] * w;
            weightSum += w;
        }
    }
    
    // Нормализуем дельту
    smoothedDelta /= weightSum;

    // Если в этом пикселе (или у соседей) были изменения
    if (abs(smoothedDelta) > 0.000001f) {
        
        // Лимит всё еще нужен для экстремальных случаев, но теперь его можно сделать мягче!
        // 0.01f - это ~3 метра за кадр
        float maxDeltaPerFrame = 0.01f; 
        smoothedDelta = max(min(smoothedDelta, maxDeltaPerFrame), -maxDeltaPerFrame);

        float h;
        surf2Dread(&h, heightmapSurf, x * sizeof(float), y);
        
        h = max(h + smoothedDelta, 0.0f); // Защита от копания ниже нуля
        
        surf2Dwrite(h, heightmapSurf, x * sizeof(float), y);
    }
}