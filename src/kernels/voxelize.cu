#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

struct alignas(16) ChunkParams {
    uint16_t cx, cy, cz, _pad;
    uint64_t outDensity;
};

// ---------------------------------------------------------------------------
// Kernel 1: analyze_mark_kernel
// Теперь работает ИСКЛЮЧИТЕЛЬНО в целочисленном воксельном пространстве.
// ---------------------------------------------------------------------------
// 0 = Empty, 1 = Surface (Needs Voxelization), 2 = Solid
extern "C" __global__ void analyze_mark_kernel(
    CUsurfObject minMaxSurf,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    uint32_t minMaxWidth, uint32_t minMaxHeight,
    float maxVoxelY, 
    uint8_t* isActive)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t cz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return;

    uint32_t idx = (cy * gridX * gridZ) + (cz * gridX) + cx;

    if (cx >= minMaxWidth || cz >= minMaxHeight) {
        isActive[idx] = 0;
        return;
    }

    float4 result = surf2Dread<float4>(minMaxSurf, cx * sizeof(float4), cz);
    
    uint32_t vmin = (uint32_t)(result.x * maxVoxelY); 
    uint32_t vmax = (uint32_t)(result.y * maxVoxelY) + 1;

    uint32_t chunkMinY = cy * 32;
    uint32_t chunkMaxY = chunkMinY + 31;

    // Логика состояний
    if (chunkMinY > vmax) {
        isActive[idx] = 0; // Воздух
    } else if (chunkMaxY < vmin) {
        isActive[idx] = 2; // Монолит (глубоко под землей)
    } else {
        // Чанк пересекает рельеф. Решаем, кто будет его рендерить.
        if (result.z > 0.5f || result.w > 0.5f) {
            isActive[idx] = 1; // Вокселизация (сложный рельеф, арки, обрывы)
        } else {
            isActive[idx] = 3; // Фолбак (гладкий рельеф, рисуем картой высот)
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: analyze_compact_kernel
// Теперь это просто элементарный Scatter. (В будущем легко меняется на CUB).
// ---------------------------------------------------------------------------
extern "C" __global__ void analyze_compact_kernel(
    uint32_t        gridX, uint32_t gridY, uint32_t gridZ,
    const uint8_t* isActive,
    uint32_t* chunkCount,
    ChunkParams* chunkList,
    uint32_t        maxChunks
)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t cz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return;

    uint32_t idx = (cy * gridX * gridZ) + (cz * gridX) + cx;
    if (isActive[idx] == 1) {
        uint32_t slot = atomicAdd(chunkCount, 1u);

        if (slot < maxChunks) {
            ChunkParams p;
            // Явный каст гасит варнинги компилятора
            p.cx = (uint16_t)cx; 
            p.cy = (uint16_t)cy; 
            p.cz = (uint16_t)cz; 
            p._pad = 0;
            p.outDensity = 0; 
            chunkList[slot] = p;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: voxelize_chunk_kernel
// Избавлен от world-координат. Максимально прямолинейная адресация.
// ---------------------------------------------------------------------------
extern "C" __global__ void voxelize_chunk_kernel(
    CUtexObject        heightmap,
    uint32_t           heightmapWidth, 
    uint32_t           heightmapHeight,
    float              maxVoxelY,
    const ChunkParams* chunkList, // Вектор активных чанков
    uint32_t           chunkCount // Количество активных чанков
)
{
    uint32_t chunkIdx = blockIdx.x;
    if (chunkIdx >= chunkCount) return;

    __shared__ ChunkParams s_chunk;

    // Первый поток блока грузит 16 байт. 
    // Благодаря alignas(16) компилятор сгенерирует ОДНУ инструкцию чтения!
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        s_chunk = chunkList[chunkIdx];
    }
    __syncthreads();

    if (s_chunk.outDensity == 0) return;

    // Дальше все потоки читают cx, cy, cz прямо из s_chunk!
    uint32_t lx = threadIdx.x;
    uint32_t lz = threadIdx.y;

    // Дальше идет твоя идеальная целочисленная логика из предыдущего шага
    uint32_t globalX = s_chunk.cx * 32 + lx;
    uint32_t globalZ = s_chunk.cz * 32 + lz;

    float u = (globalX + 0.5f) / (float)heightmapWidth;
    float v = (globalZ + 0.5f) / (float)heightmapHeight;

    float rawH = tex2DLod<float>(heightmap, u, v, 0.0f);
    float absoluteVoxelY = rawH * maxVoxelY;

    float localH = absoluteVoxelY - (float)(s_chunk.cy * 32);

    if (localH < 0.0f) localH = 0.0f;
    if (localH > 32.0f) localH = 32.0f;

    int   solidTop = (int)localH;
    float frac     = localH - (float)solidTop;

    // Восстанавливаем типизированный указатель из uint64_t
    uint8_t* outDensityPtr = (uint8_t*)s_chunk.outDensity;

    for (uint32_t y = 0; y < 32u; ++y) {
        uint8_t density = 0u;
        if ((int)y < solidTop) {
            density = 255u;
        } else if ((int)y == solidTop && frac > 0.0f) {
            density = (uint8_t)(frac * 255.0f + 0.5f);
        }
        
        // Пишем через нормальный указатель
        outDensityPtr[y * 1024u + lz * 32u + lx] = density;
    }
}
