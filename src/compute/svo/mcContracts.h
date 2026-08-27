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

// One cascade's sampling state, uploaded once per batch so a single launch can span every
// cascade in it. Without this table the pageTable/pool/dim would have to be kernel arguments,
// which is what forced the mesh loop to split into one launch per contiguous LOD run.
struct McLodSampling {
    CUdeviceptr pageTable = 0;
    CUdeviceptr pool      = 0;
    CUdeviceptr parents   = 0;
    uint32_t gridX = 0, gridY = 0, gridZ = 0;
    uint32_t dim = 0;
    uint32_t parentCount = 0;
};
static_assert(sizeof(McLodSampling) == 48, "McLodSampling layout mismatch - must match the kernels");

// One chunk's slice of a batched mesh pass. `cellBase`/`cellCapacity` name its half-open
// range in the shared cell arena; the ranges never overlap, so the count, the scan and the
// generate can all run once over the concatenation of them.
struct McBatchChunk {
    CUdeviceptr writeVertices = 0;
    uint32_t    writeCapacity = 0;
    uint32_t    cellBase      = 0;
    uint32_t    cellCapacity  = 0;
    uint16_t    cx = 0, cy = 0, cz = 0, lod = 0;
};
static_assert(sizeof(McBatchChunk) == 32, "McBatchChunk layout mismatch - must match the kernels");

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
