#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute::svo {
struct McDrawIndirectArgs {
    uint32_t VertexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartVertexLocation;
    uint32_t StartInstanceLocation;
};

struct McDrawIndexedIndirectArgs {
    uint32_t IndexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartIndexLocation;
    int32_t  BaseVertexLocation;
    uint32_t StartInstanceLocation;
};

struct alignas(8) McChunkRequest {
    uint16_t cx, cy, cz;
    uint16_t lod;
};
static_assert(sizeof(McChunkRequest) == 8, "McChunkRequest layout mismatch - must match the kernels");

struct McGeometryEstimate {
    uint32_t activeCells      = 0;
    uint32_t requiredVertices = 0;
};

struct MeshResult {
    CUdeviceptr vertices;
    CUdeviceptr indices;
    CUdeviceptr indirectArgs;
    uint32_t    vertexCount;
    uint32_t    indexCount;
    uint32_t    shellCount;
};

}
