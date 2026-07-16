#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// For classic DrawInstanced (16 bytes)
struct McDrawIndirectArgs {
    uint32_t VertexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartVertexLocation;
    uint32_t StartInstanceLocation;
};

// [NEW] For DrawIndexedInstanced (20 bytes) — used by our mesh!
struct McDrawIndexedIndirectArgs {
    uint32_t IndexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartIndexLocation;
    int32_t  BaseVertexLocation;
    uint32_t StartInstanceLocation;
};

// Final GPU buffers and sizes after mesh generation.
struct MeshResult {
    CUdeviceptr vertices;     // renderer::vertex[] on the GPU
    CUdeviceptr indices;      // uint32_t[] on the GPU
    CUdeviceptr indirectArgs; // [NEW] McDrawIndexedIndirectArgs on the GPU
    uint32_t    vertexCount;
    uint32_t    indexCount;
    uint32_t    shellCount;
};

} // namespace compute::svo