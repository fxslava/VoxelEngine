#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// Параметры вокселизации одного чанка 32×32×32.
// Генерируется аналитическим ядром, хранится в GPU-буфере, читается на CPU,
// затем используется для формирования динамического CUgraph.
struct VoxelizeChunkParams {
    float       worldMinX;      // мировые координаты AABB чанка по XZ
    float       worldMinZ;
    float       worldSizeX;     // размер чанка в мировых единицах по X
    float       worldSizeZ;
    float       texScaleX;      // world → UV: u = worldX * texScaleX
    float       texScaleZ;
    float       heightmapMaxY;  // масштаб высоты карты
    float       chunkMinY;      // Y-начало чанка в мировых единицах
    float       chunkSizeY;     // Y-размер чанка в мировых единицах
    CUdeviceptr outDensity;     // PageHandle::gpuData (uint8_t[32768]), заполняется CPU перед launch
    int32_t     cx, cy, cz;     // координаты страницы для SvoManager
    int32_t     _pad;           // выравнивание до 64 байт
};

static_assert(sizeof(VoxelizeChunkParams) == 64, "VoxelizeChunkParams must be 64 bytes");

} // namespace compute::svo
