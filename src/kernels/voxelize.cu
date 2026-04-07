#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <device_functions.h> // Для спокойствия IntelliSense

// ---------------------------------------------------------------------------
// Kernel 1: analyze_mark_kernel
// Определяет, какие чанки (cx, cz) пересекаются с картой высот в Y-диапазоне.
// Один поток на чанк (cx, cz).
// ---------------------------------------------------------------------------
extern "C" __global__ void analyze_mark_kernel(
    CUtexObject heightmap,
    float       worldMinX,
    float       worldMinZ,
    float       worldTotalX,    // полный X-размер мира
    float       worldTotalZ,
    float       heightmapMaxY,
    uint32_t    gridX,
    uint32_t    gridZ,
    float       chunkMinY,
    float       chunkSizeY,
    uint8_t*    isActive         // [gridX * gridZ], выходной scratch
)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cz = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= gridX || cz >= gridZ) return;

    float chunkSizeX = worldTotalX / (float)gridX;
    float chunkSizeZ = worldTotalZ / (float)gridZ;

    // Сэмплируем центр чанка
    float worldX = worldMinX + ((float)cx + 0.5f) * chunkSizeX;
    float worldZ = worldMinZ + ((float)cz + 0.5f) * chunkSizeZ;

    float u = worldX / worldTotalX;
    float v = worldZ / worldTotalZ;

    float h = tex2D<float>(heightmap, u, v) * heightmapMaxY;

    // Чанк активен если высота рельефа попадает в его Y-диапазон
    uint8_t active = (h >= chunkMinY && h < chunkMinY + chunkSizeY) ? 1u : 0u;
    isActive[cz * gridX + cx] = active;
}

// ---------------------------------------------------------------------------
// Kernel 2: analyze_expand_diagonal_kernel
// Устраняет диагональные просветы на стыках страниц:
// если активны диагональные соседи (cx+1,cz+1) или (cx-1,cz+1),
// но не оба аксиальных — атомарно активируем недостающих.
// Один поток на чанк (cx, cz). Читает isActive из kernel 1.
// ---------------------------------------------------------------------------
extern "C" __global__ void analyze_expand_diagonal_kernel(
    uint32_t gridX,
    uint32_t gridZ,
    uint8_t* isActive            // [gridX * gridZ], read+write
)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cz = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= gridX || cz >= gridZ) return;

    uint8_t self = isActive[cz * gridX + cx];
    if (!self) return;

    // Проверяем 4 диагонали. Для каждой: если диагональный активен,
    // но ни один из двух аксиальных — выставляем оба аксиальных.
    // dx/dz — направления диагонали
    const int dx[4] = { 1,  1, -1, -1};
    const int dz[4] = { 1, -1,  1, -1};

    for (int i = 0; i < 4; ++i) {
        int ax = (int)cx + dx[i];
        int az = (int)cz + dz[i];
        if (ax < 0 || ax >= (int)gridX || az < 0 || az >= (int)gridZ) continue;

        uint8_t diag = isActive[az * gridX + ax];
        if (!diag) continue;

        // Аксиальные соседи между (cx,cz) и (ax,az)
        int nx1 = ax, nz1 = (int)cz; // сосед по X
        int nx2 = (int)cx, nz2 = az; // сосед по Z

        uint8_t a1 = (nx1 >= 0 && nx1 < (int)gridX) ? isActive[nz1 * gridX + nx1] : 1u;
        uint8_t a2 = (nz2 >= 0 && nz2 < (int)gridZ) ? isActive[nz2 * gridX + nx2] : 1u;

        if (!a1 && !a2) {
            // Оба аксиальных пусты — заполняем оба (atomicOr защищает от race)
            atomicOr((uint32_t*)&isActive[(nz1 * gridX + nx1) & ~3u],
                     (uint32_t)1u << (((nz1 * gridX + nx1) & 3u) * 8u));
            atomicOr((uint32_t*)&isActive[(nz2 * gridX + nx2) & ~3u],
                     (uint32_t)1u << (((nz2 * gridX + nx2) & 3u) * 8u));
        }
    }
}

// ---------------------------------------------------------------------------
// Вспомогательная структура — зеркало VoxelizeChunkParams из voxelizeContracts.h.
// Дублируется здесь чтобы не тянуть C++-заголовок в .cu.
// Должна совпадать с VoxelizeChunkParams побайтово.
// ---------------------------------------------------------------------------
struct ChunkParams {
    float    worldMinX, worldMinZ;
    float    worldSizeX, worldSizeZ;
    float    texScaleX, texScaleZ;
    float    heightmapMaxY;
    float    chunkMinY, chunkSizeY;
    uint64_t outDensity;     // CUdeviceptr → uint8_t[32768], layout [Y][Z][X]
    int32_t  cx, cy, cz;
    int32_t  _pad;
};

// ---------------------------------------------------------------------------
// Kernel 3: analyze_compact_kernel
// Собирает список активных чанков в chunkList (prefix через atomicAdd).
// Один поток на чанк (cx, cz).
// ---------------------------------------------------------------------------
extern "C" __global__ void analyze_compact_kernel(
    uint32_t     gridX,
    uint32_t     gridZ,
    float        worldMinX,
    float        worldMinZ,
    float        worldTotalX,
    float        worldTotalZ,
    float        heightmapMaxY,
    float        chunkMinY,
    float        chunkSizeY,
    uint32_t     chunkY,
    const uint8_t* isActive,     // [gridX * gridZ], read-only
    uint32_t*    chunkCount,     // атомик-счётчик
    ChunkParams* chunkList       // выходной список
)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cz = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= gridX || cz >= gridZ) return;

    if (!isActive[cz * gridX + cx]) return;

    uint32_t slot = atomicAdd(chunkCount, 1u);

    float chunkSzX = worldTotalX / (float)gridX;
    float chunkSzZ = worldTotalZ / (float)gridZ;

    ChunkParams p;
    p.worldMinX    = worldMinX + (float)cx * chunkSzX;
    p.worldMinZ    = worldMinZ + (float)cz * chunkSzZ;
    p.worldSizeX   = chunkSzX;
    p.worldSizeZ   = chunkSzZ;
    p.texScaleX    = 1.0f / worldTotalX;
    p.texScaleZ    = 1.0f / worldTotalZ;
    p.heightmapMaxY = heightmapMaxY;
    p.chunkMinY    = chunkMinY;
    p.chunkSizeY   = chunkSizeY;
    p.outDensity   = 0; // заполняется на CPU после allocPage
    p.cx           = (int32_t)cx;
    p.cy           = (int32_t)chunkY;
    p.cz           = (int32_t)cz;
    p._pad         = 0;

    chunkList[slot] = p;
}

// ---------------------------------------------------------------------------
// Kernel 4: voxelize_chunk_kernel
// Вокселизует один чанк 32×32×32 из карты высот.
// Один блок 32×32 = 1024 потоков. threadIdx.x = X-колонка, threadIdx.y = Z-колонка.
// Для каждой (lx, lz) колонки пишет 32 байта плотности по оси Y.
// Layout [Y][Z][X]: addr = y * 1024 + lz * 32 + lx — полностью coalesced.
// Solid fill (0..localTopY) предотвращает диагональные просветы внутри страницы.
// Граничный воксель получает частичную плотность пропорционально доле перекрытия.
// ---------------------------------------------------------------------------
extern "C" __global__ void voxelize_chunk_kernel(
    CUtexObject  heightmap,
    float        worldMinX,
    float        worldMinZ,
    float        worldSizeX,     // размер чанка по X в мировых единицах
    float        worldSizeZ,
    float        texScaleX,      // 1.0 / worldTotalX
    float        texScaleZ,
    float        heightmapMaxY,
    float        chunkMinY,
    float        chunkSizeY,
    uint8_t*     outDensity      // [32768] = PageHandle::gpuData, layout [Y][Z][X]
)
{
    uint32_t lx = threadIdx.x; // 0..31
    uint32_t lz = threadIdx.y; // 0..31

    // Центр колонки в мировых координатах
    float worldX = worldMinX + ((float)lx + 0.5f) * worldSizeX * (1.0f / 32.0f);
    float worldZ = worldMinZ + ((float)lz + 0.5f) * worldSizeZ * (1.0f / 32.0f);

    float u = worldX * texScaleX;
    float v = worldZ * texScaleZ;

    float h = tex2D<float>(heightmap, u, v) * heightmapMaxY;

    // Высота в локальных вокселях [0..32]: 0.0 = chunkMinY, 32.0 = chunkMinY+chunkSizeY
    float localH = (chunkSizeY > 0.0f)
        ? ((h - chunkMinY) / chunkSizeY * 32.0f)
        : -1.0f;

    if (localH < 0.0f) localH = 0.0f;
    if (localH > 32.0f) localH = 32.0f;

    int   solidTop  = (int)localH;        // последний полностью заполненный воксель (exclusive)
    float frac      = localH - (float)solidTop; // доля граничного вокселя [0..1)

    // Запись 32 байт для этой (lx, lz) колонки: layout [Y][Z][X]
    // Все потоки в warpe пишут соседние адреса → coalesced writes
    for (uint32_t y = 0; y < 32u; ++y) {
        uint8_t density;
        if ((int)y < solidTop) {
            density = 255u;
        } else if ((int)y == solidTop && frac > 0.0f) {
            density = (uint8_t)(frac * 255.0f + 0.5f);
        } else {
            density = 0u;
        }
        outDensity[y * 1024u + lz * 32u + lx] = density;
    }
}
