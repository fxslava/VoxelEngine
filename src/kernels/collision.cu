#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// Вспомогательная функция для нормализации 3D вектора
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
    
    // Игнорируем мертвые частицы
    if (pos.w <= 0.0f) return;

    // 1. AABB Check
    if (pos.x < aabbMin.x || pos.x > aabbMax.x ||
        pos.z < aabbMin.z || pos.z > aabbMax.z) 
    {
        return; 
    }

    // 2. Переводим X, Z в текстурные UV [0.0, 1.0]
    float u = (pos.x - aabbMin.x) / (aabbMax.x - aabbMin.x);
    float v = 1.0f - (pos.z - aabbMin.z) / (aabbMax.z - aabbMin.z);

    // ВАЖНО: Используем tex2DLod для выборки из Compute Shader
    float h = tex2DLod<float>(heightmap, u, v, 0.0f);
    float terrainScaleY = aabbMax.y - aabbMin.y;
    float terrainY = aabbMin.y + (h * terrainScaleY);

    // 4. Проверяем столкновение
    if (pos.y <= terrainY) {
        float4 vel = velocities[tid];

        // --- ВЫЧИСЛЕНИЕ НОРМАЛИ (Finite Differences) ---
        float eps = 0.001f; // Смещение для сэмплинга соседей
        
        float hL = tex2DLod<float>(heightmap, u - eps, v, 0.0f);
        float hR = tex2DLod<float>(heightmap, u + eps, v, 0.0f);
        float hD = tex2DLod<float>(heightmap, u, v - eps, 0.0f);
        float hU = tex2DLod<float>(heightmap, u, v + eps, 0.0f);

        // Градиент высоты (производные по X и Z с учетом мирового масштаба)
        float dHdx = ((hR - hL) / (2.0f * eps)) * terrainScaleY / (aabbMax.x - aabbMin.x);
        
        // Z инвертирован относительно V, поэтому производная по Z имеет знак минус
        float dHdz = ((hU - hD) / (2.0f * eps)) * terrainScaleY / -(aabbMax.z - aabbMin.z);

        // Вектор нормали: N = (-dHdx, 1.0, -dHdz)
        float3 normal = make_float3(-dHdx, 1.0f, -dHdz);
        normal = normalize_vec(normal);
        // ------------------------------------------------

        // --- ПЕРЕНАПРАВЛЕНИЕ СКОРОСТИ (Sliding / Deflection) ---
        float3 vel3 = make_float3(vel.x, vel.y, vel.z);
        
        // Находим проекцию скорости на нормаль (dot product)
        float dotVN = vel3.x * normal.x + vel3.y * normal.y + vel3.z * normal.z;

        // Если частица летит "внутрь" склона
        if (dotVN < 0.0f) {
            // 1. Вычитаем из скорости ту часть, что направлена прямо в землю.
            // Остается только касательная скорость (вдоль склона)
            vel3.x -= normal.x * dotVN;
            vel3.y -= normal.y * dotVN;
            vel3.z -= normal.z * dotVN;

            // 2. Добавляем отскок от нормали (если bounce > 0)
            vel3.x -= normal.x * dotVN * bounce;
            vel3.y -= normal.y * dotVN * bounce;
            vel3.z -= normal.z * dotVN * bounce;

            // 3. Применяем силу трения к итоговой скорости
            vel.x = vel3.x * friction;
            vel.y = vel3.y * friction;
            vel.z = vel3.z * friction;
        }
        // ------------------------------------------------

        // Выталкиваем частицу на поверхность, чтобы не застряла
        pos.y = terrainY + 0.05f;

        // Записываем обратно In-Place
        positions[tid] = pos;
        velocities[tid] = vel;
    }
}