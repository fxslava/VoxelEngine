#include <cuda_runtime.h>
#include <device_launch_parameters.h>

extern "C" __global__ void collide_heightmap_kernel(
    float4* positions,
    float4* velocities,
    cudaTextureObject_t heightmap, // В Driver API CUtexObject и cudaTextureObject_t совместимы
    unsigned int count,
    float3 aabbMin,       // Мировые координаты (X_min, Base_Y, Z_min)
    float3 aabbMax,       // Мировые координаты (X_max, Max_Y, Z_max)
    float heightScale,    // Максимальная высота горы
    float bounce,         // Коэффициент отскока (0.0 - прилипает, 1.0 - прыгает как мячик)
    float friction)       // Трение (замедление по X и Z при касании)
{
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    float4 pos = positions[tid];
    
    // Игнорируем мертвые частицы
    if (pos.w <= 0.0f) return;

    // 1. Проверяем, находится ли частица над нашей горой (AABB Check)
    if (pos.x < aabbMin.x || pos.x > aabbMax.x ||
        pos.z < aabbMin.z || pos.z > aabbMax.z) 
    {
        return; // Вне зоны коллизии горы
    }

    // 2. Переводим мировые X, Z в текстурные UV координаты [0.0, 1.0]
    float u = (pos.x - aabbMin.x) / (aabbMax.x - aabbMin.x);
    // Внимание: часто в 3D Z-ось инвертирована относительно V текстуры. 
    // Если коллизия "перевернута", замени на: float v = 1.0f - ((pos.z - aabbMin.z) / (aabbMax.z - aabbMin.z));
    float v = (pos.z - aabbMin.z) / (aabbMax.z - aabbMin.z);

    // 3. Сэмплим высоту ландшафта (0.0 - 1.0) и переводим в мировые метры
    float h = tex2D<float>(heightmap, u, v);
    float terrainY = aabbMin.y + (h * heightScale);

    // 4. Проверяем столкновение
    if (pos.y <= terrainY) {
        float4 vel = velocities[tid];

        // Выталкиваем частицу на поверхность (чуть выше, чтобы не застряла)
        pos.y = terrainY + 0.05f;

        // Отражаем вектор скорости по Y
        vel.y = -vel.y * bounce;

        // Применяем трение по X и Z (чтобы искры не скользили бесконечно)
        vel.x *= friction;
        vel.z *= friction;

        // [Опционально] Если скорость слишком маленькая — убиваем частицу
        // if (abs(vel.y) < 0.2f && (abs(vel.x) + abs(vel.z) < 0.2f)) pos.w = 0.0f;

        // Записываем обратно (In-Place модификация Front буфера)
        positions[tid] = pos;
        velocities[tid] = vel;
    }
}