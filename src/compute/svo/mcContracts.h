#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// Структура аргументов для косвенной отрисовки (Indirect Draw).
// Строго соответствует 16-байтному D3D12_DRAW_ARGUMENTS.
struct McDrawIndirectArgs {
    uint32_t VertexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartVertexLocation;
    uint32_t StartInstanceLocation;
};

// Итоговые GPU-буферы и размеры после генерации меша.
struct MeshResult {
    CUdeviceptr vertices;     // renderer::vertex[] на GPU
    CUdeviceptr indices;      // uint32_t[] на GPU
    uint32_t    vertexCount;  // Общее количество сгенерированных вершин
    uint32_t    indexCount;   // Общее количество сгенерированных индексов
    uint32_t    shellCount;   // Количество вокселей-оболочек, сформировавших меш
};

} // namespace compute::svo