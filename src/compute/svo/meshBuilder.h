#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// Now returns only the number of generated elements
struct RawMeshResult {
    uint32_t vertexCount;  
    uint32_t indexCount;   
};

class MeshBuilder {
public:
    // No longer allocates vertex memory during initialization.
    // maxMcCells sizes the per-cell scratch arrays and therefore hard-caps how many
    // cells generateMesh() will process. It must match the capacity of the MC cell
    // buffer that gets passed in, or the mesh is silently truncated.
    bool initialize(CudaManager* cuda, uint32_t maxMcCells);
    void destroy();

    // The universal method takes the OUTPUT buffers as arguments!
    RawMeshResult generateMesh(
        CUdeviceptr voxelInstances, uint32_t instanceCount,
        CUdeviceptr outVertices, CUdeviceptr outIndices, uint32_t maxOutVertices, // [NEW] Where to write the result
        svo::SvoManager* svo, uint32_t lod = 0, CUstream stream = 0
    );

private:
    CudaManager* m_cuda = nullptr;
    uint32_t m_maxMcCells = 0;

    // --- Scratch GPU buffers for the algorithms (owned by MeshBuilder) ---
    CUdeviceptr m_dVertexCounts   = 0;
    CUdeviceptr m_dVertexOffsets  = 0;
    CUdeviceptr m_dCubTempStorage = 0;
};

} // namespace compute::svo