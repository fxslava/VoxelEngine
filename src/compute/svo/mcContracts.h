#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// Параметры одного чанка для обоих MC-ядер (count и generate).
// Загружается на GPU одним HtoD-копированием перед построением графа.
// Layout: 64 байта (2×CUdeviceptr + 8 float + 3 int + 2 uint + 2 pad).
struct McChunkParams {
    CUdeviceptr density;      // uint8_t[32768], layout [Y][Z][X] из PageHandle::gpuData
    CUdeviceptr outVertices;  // renderer::vertex[] в глобальном буфере вершин
    CUdeviceptr outIndices;   // uint32_t[] в глобальном буфере индексов

    float worldOriginX;       // мировые координаты минимального угла чанка
    float worldOriginY;
    float worldOriginZ;
    float voxelSize;          // размер одного вокселя в мировых единицах

    int32_t  cx, cy, cz;     // координаты чанка (для отладки)
    uint32_t vertexOffset;    // смещение в глобальном vertex-буфере (штук)
    uint32_t indexOffset;     // смещение в глобальном index-буфере (штук)
    uint32_t _pad[2];
};
static_assert(sizeof(McChunkParams) == 64, "McChunkParams must be 64 bytes");

// Результат mc_count_kernel для одного чанка: число вершин и индексов.
// Хранится как uint2-совместимая структура для плоского DtoH-копирования.
struct McChunkCount {
    uint32_t vertexCount;
    uint32_t indexCount;
};
static_assert(sizeof(McChunkCount) == 8, "McChunkCount must be 8 bytes");

// Итоговые GPU-буферы и размеры после генерации меша.
// Возвращается из SvoManager::getMeshResult().
struct MeshResult {
    CUdeviceptr vertices;     // renderer::vertex[] на GPU
    CUdeviceptr indices;      // uint32_t[] на GPU
    uint32_t    vertexCount;
    uint32_t    indexCount;
    uint32_t    chunkCount;
};

} // namespace compute::svo
