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

    // --- [ФИКС 1]: Широкий градиент ---
    // Раньше мы смотрели на соседний 1 пиксель (1.0f). 
    // Теперь мы "ощупываем" рельеф на расстоянии 2-3 пикселей. 
    // Это не даст капле застрять в узкой микро-щели и заставит русло быть шире!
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

    // Вектор направления на основе инерции
    float dirX = vel.x * inertia - dHdx * (1.0f - inertia);
    float dirZ = vel.z * inertia - dHdz * (1.0f - inertia);

    // --- [ФИКС 2]: Турбулентность (Извилистость русла) ---
    // Быстрый хэш для генерации случайного числа прямо в ядре без сохранения стейта
    unsigned int seed = tid ^ __float_as_uint(pos.x) ^ __float_as_uint(pos.z);
    seed ^= seed >> 16;
    seed *= 0x85ebca6b;
    seed ^= seed >> 13;
    seed *= 0xc2b2ae35;
    seed ^= seed >> 16;
    
    // Получаем шум от -1.0 до 1.0
    float jitterX = ((float)(seed & 0xFFFF) / 65535.0f) * 2.0f - 1.0f;
    float jitterZ = ((float)(seed >> 16) / 65535.0f) * 2.0f - 1.0f;

    // Подмешиваем шум в направление потока. 
    // Чем выше turbulence, тем сильнее вода будет биться о берега, размывая их вширь!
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

    // 1. Находим точные координаты на сетке в пикселях (float)
    float px_float = u * mapWidth;
    float py_float = v * mapHeight;

    // 2. Находим индексы базового (верхнего левого) пикселя ячейки
    int px_int = (int)floorf(px_float);
    int py_int = (int)floorf(py_float);

    // 3. Находим дробную часть (те самые nodeX и nodeY со скриншота)
    float fx = px_float - px_int;
    float fy = py_float - py_int;

    // 4. Защита от выхода за границы карты для всех 4 соседей
    int px0 = max(0, min(px_int, (int)mapWidth - 1));
    int py0 = max(0, min(py_int, (int)mapHeight - 1));
    int px1 = max(0, min(px_int + 1, (int)mapWidth - 1));
    int py1 = max(0, min(py_int + 1, (int)mapHeight - 1));

    // 5. Вычисляем билинейные веса
    float w00 = (1.0f - fx) * (1.0f - fy); // Верхний левый
    float w10 = fx * (1.0f - fy);          // Верхний правый
    float w01 = (1.0f - fx) * fy;          // Нижний левый
    float w11 = fx * fy;                   // Нижний правый

    // 6. Атомарно распределяем дельту (и эрозию, и осадок) по 4 пикселям!
    atomicAdd(&heightmapDeltas[py0 * mapWidth + px0], height_change * w00);
    atomicAdd(&heightmapDeltas[py0 * mapWidth + px1], height_change * w10);
    atomicAdd(&heightmapDeltas[py1 * mapWidth + px0], height_change * w01);
    atomicAdd(&heightmapDeltas[py1 * mapWidth + px1], height_change * w11);

    // Финализация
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