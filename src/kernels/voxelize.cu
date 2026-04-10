#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <device_functions.h> // Для спокойствия IntelliSense

// ---------------------------------------------------------------------------
// Kernel 1: analyze_mark_kernel (UPDATED)
// Определяет, какие чанки (cx, cy, cz) пересекаются с картой высот.
// Использует консервативную мипмапу для гарантированного обнаружения всей геометрии.
// Один поток на чанк (cx, cy, cz).
// ---------------------------------------------------------------------------
extern "C" __global__ void analyze_mark_kernel(
    CUsurfObject  minMaxSurf,
    float         worldMinY, float worldMaxY,
    float         chunkWorldSize,
    uint32_t      width, uint32_t height,
    int32_t       gridX, int32_t gridY, int32_t gridZ,
    int32_t       cx_min, int32_t cy_min, int32_t cz_min,
    int32_t       cx_max, int32_t cy_max, int32_t cz_max,
    uint8_t* isActive
)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t cz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return;

    // 1. Идеальный маппинг UV: Индекс чанка * 32 текселя + 16 (смещение в центр)
    if (cx >= width || cz >= height) return;

    // 2. Сэмплим мипмапу (уже гарантированно нужного уровня)
    float4 result = surf2Dread<float4>(minMaxSurf, cx * sizeof(float4), cz);
    
    // 3. Переводим нормализованную высоту [0..1] в мировые метры
    float hmin = result.x * (worldMaxY - worldMinY); 
    float hmax = result.y * (worldMaxY - worldMinY);

    // 4. Границы текущего чанка по высоте (Y)
    float chunkMinY = cy * chunkWorldSize;
    float chunkMaxY = chunkMinY + chunkWorldSize;

    // 5. Записываем результат (1 если есть пересечение, 0 если нет)
    uint8_t active = ((hmax >= chunkMinY && hmin <= chunkMaxY) && (result.z > 0.5f || result.w > 0.5f)) ? 1u : 0u;
    
    uint32_t idx = (cy * gridX * gridZ) + (cz * gridX) + cx;
    isActive[idx] = active;
}

// ---------------------------------------------------------------------------
// Kernel 2: analyze_expand_diagonal_kernel
// Устраняет диагональные просветы на стыках страниц:
// если активны диагональные соседи (cx+1,cz+1) или (cx-1,cz+1),
// но не оба аксиальных — атомарно активируем недостающих.
// Один поток на чанк (cx, cz). Читает isActive из kernel 1.
// ---------------------------------------------------------------------------
extern "C" __global__ void analyze_expand_diagonal_kernel(
    uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    uint8_t* isActive // [gridX * gridY * gridZ]
)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t cz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return;

    uint32_t myIdx = (cy * gridX * gridZ) + (cz * gridX) + cx;
    if (!isActive[myIdx]) return;

    // Смещения для проверки 3-х плоскостей: XZ, XY, YZ
    // (Игнорируем угловые диагонали 3D куба, так как устранение плоских диагоналей уже закроет дыры)
    const int dx[12] = { 1,  1, -1, -1,   1,  1, -1, -1,   0,  0,  0,  0 };
    const int dy[12] = { 0,  0,  0,  0,   1, -1,  1, -1,   1,  1, -1, -1 };
    const int dz[12] = { 1, -1,  1, -1,   0,  0,  0,  0,   1, -1,  1, -1 };

    for (int i = 0; i < 12; ++i) {
        int ax = (int)cx + dx[i];
        int ay = (int)cy + dy[i];
        int az = (int)cz + dz[i];

        // Проверка границ 3D сетки
        if (ax < 0 || ax >= (int)gridX || 
            ay < 0 || ay >= (int)gridY || 
            az < 0 || az >= (int)gridZ) continue;

        uint32_t diagIdx = (ay * gridX * gridZ) + (az * gridX) + ax;
        if (!isActive[diagIdx]) continue;

        // Определяем общие аксиальные соседние чанки
        int nx1 = (int)cx, ny1 = (int)cy, nz1 = (int)cz;
        int nx2 = ax, ny2 = ay, nz2 = az;

        // Распределяем координаты в зависимости от текущей плоскости
        if (dy[i] == 0) { nx1 = ax; nz2 = az; } // Плоскость XZ
        else if (dz[i] == 0) { nx1 = ax; ny2 = ay; } // Плоскость XY
        else if (dx[i] == 0) { ny1 = ay; nz2 = az; } // Плоскость YZ

        uint32_t idx1 = (ny1 * gridX * gridZ) + (nz1 * gridX) + nx1;
        uint32_t idx2 = (ny2 * gridX * gridZ) + (nz2 * gridX) + nx2;

        if (!isActive[idx1] && !isActive[idx2]) {
            // Заполняем оба аксиальных соседа для создания "мостика"
            isActive[idx1] = 1;
            isActive[idx2] = 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Вспомогательная структура — зеркало VoxelizeChunkParams из voxelizeContracts.h.
// Дублируется здесь чтобы не тянуть C++-заголовок в .cu.
// Должна совпадать с VoxelizeChunkParams побайтово.
// ---------------------------------------------------------------------------
struct ChunkParams {
    float    worldMinX;
    float    worldMinY;
    float    worldMinZ;
    float    worldSizeX;
    float    worldSizeZ;
    float    texScaleX;
    float    texScaleZ;
    float    heightmapMaxY;
    float    chunkMinY;
    float    chunkSizeY;
    uint64_t outDensity;
    int32_t  cx, cy, cz;
    int32_t  _pad;
};

// ---------------------------------------------------------------------------
// Kernel 3: analyze_compact_kernel (UPDATED for 3D grid)
// Собирает список активных чанков в chunkList (prefix через atomicAdd).
// Один поток на чанк (cx, cy, cz).
// ---------------------------------------------------------------------------
extern "C" __global__ void analyze_compact_kernel(
    uint32_t        gridX, uint32_t gridY, uint32_t gridZ,
    float           worldMinX, float worldMinY, float worldMinZ,
    float           chunkWorldSize,
    float           heightmapMaxY,
    uint32_t        heightmapWidth, uint32_t heightmapHeight,
    int32_t         cx_min, int32_t cy_min, int32_t cz_min,
    const uint8_t*  isActive,     // [gridX * gridY * gridZ], read-only
    uint32_t*       chunkCount,   // атомик-счётчик
    ChunkParams*    chunkList,    // выходной список
    uint32_t        maxChunks
)
{
    int32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t cy = blockIdx.y * blockDim.y + threadIdx.y;
    int32_t cz = blockIdx.z * blockDim.z + threadIdx.z;
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return;

    // Проверяем активность в 3D индексе
    uint32_t idx = (cy * gridX * gridZ) + (cz * gridX) + cx;
    if (!isActive[idx]) return;

    uint32_t slot = atomicAdd(chunkCount, 1u);

    // [ИСПРАВЛЕНИЕ] Возвращена обязательная защита от переполнения памяти!
    if (slot >= maxChunks) return;

    // Мировые координаты чанка
    float absWorldMinX = worldMinX + (cx_min + cx) * chunkWorldSize;
    float absWorldMinY = worldMinY + (cy_min + cy) * chunkWorldSize;
    float absWorldMinZ = worldMinZ + (cz_min + cz) * chunkWorldSize;

    // Вычисляем масштабы текстуры (нормированные координаты)
    float texScaleX = 1.0f / (float)heightmapWidth;
    float texScaleZ = 1.0f / (float)heightmapHeight;

    // Полное и точное заполнение структуры
    ChunkParams p;
    p.worldMinX     = absWorldMinX;
    p.worldMinY     = worldMinY;      // Глобальный worldMinY (базовая высота горы для voxelize_chunk_kernel)
    p.worldMinZ     = absWorldMinZ;
    p.worldSizeX    = chunkWorldSize;
    p.worldSizeZ    = chunkWorldSize;
    p.texScaleX     = texScaleX;
    p.texScaleZ     = texScaleZ;
    p.heightmapMaxY = heightmapMaxY;
    p.chunkMinY     = absWorldMinY;   // Локальный Y-старт самого чанка
    p.chunkSizeY    = chunkWorldSize;
    p.outDensity    = 0;              // Заполняется на CPU после allocPage
    p.cx            = (int32_t)(cx_min + cx);
    p.cy            = (int32_t)(cy_min + cy);
    p.cz            = (int32_t)(cz_min + cz);
    p._pad          = 0;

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
    float        worldMinY,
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

    float rawH = tex2DLod<float>(heightmap, u, v, 0.0f);
    float h = worldMinY + (rawH * (heightmapMaxY - worldMinY));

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
