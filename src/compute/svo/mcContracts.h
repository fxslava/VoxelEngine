#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// Для классического DrawInstanced (16 байт)
struct McDrawIndirectArgs {
    uint32_t VertexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartVertexLocation;
    uint32_t StartInstanceLocation;
};

// [NEW] Для DrawIndexedInstanced (20 байт) - используется нашим мешем!
struct McDrawIndexedIndirectArgs {
    uint32_t IndexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartIndexLocation;
    int32_t  BaseVertexLocation;
    uint32_t StartInstanceLocation;
};

// Итоговые GPU-буферы и размеры после генерации меша.
struct MeshResult {
    CUdeviceptr vertices;     // renderer::vertex[] на GPU
    CUdeviceptr indices;      // uint32_t[] на GPU
    CUdeviceptr indirectArgs; // [NEW] McDrawIndexedIndirectArgs на GPU
    uint32_t    vertexCount;
    uint32_t    indexCount;
    uint32_t    shellCount;
};

} // namespace compute::svo