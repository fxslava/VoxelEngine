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

// One macro-chunk asking for smooth geometry this frame, at a specific LOD.
// The request list is what drives both the budget pre-pass and the cell
// extraction, so a chunk is meshed at exactly the LOD recorded here -- the
// distance bands only propose it, the VRAM governor disposes.
// Mirror of McChunkRequest in src/kernels/mc.cu and src/kernels/render.cu.
struct alignas(8) McChunkRequest {
    uint16_t cx, cy, cz;
    uint16_t lod;
};
static_assert(sizeof(McChunkRequest) == 8, "McChunkRequest layout mismatch - must match the kernels");

// Result of the per-cell-list estimation pre-pass (mc_count_active_cells_kernel).
struct McGeometryEstimate {
    uint32_t activeCells      = 0; ///< Cells that actually cross the isosurface.
    uint32_t requiredVertices = 0; ///< Vertices the generation pass would emit.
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