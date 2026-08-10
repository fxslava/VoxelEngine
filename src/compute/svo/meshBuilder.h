#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/mcContracts.h"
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

    // Cost of a cell list without meshing it: how many of those cells actually
    // cross the isosurface and how many vertices they will produce. Cheap
    // relative to generateMesh() -- eight density reads and a warp reduction per
    // cell, no prefix scan and no per-vertex writes.
    //
    // Exists so the caller can reserve an exact vertex range up front instead of
    // reserving the worst case (15 per cell) and discovering the real figure only
    // after generateMesh() has already written into the buffer. The count is
    // exact, not heuristic: it shares its cell classification with the counting
    // pass (see mcCubeIndex/mcVertexCount in mc.cu).
    //
    // Synchronises @p stream to deliver the result to the host.
    McGeometryEstimate estimateGeometry(
        CUdeviceptr voxelInstances, uint32_t instanceCount,
        svo::SvoManager* svo, uint32_t lod = 0, CUstream stream = 0
    );

    // Same measurement, left on the device. outCounts must have room for two
    // uint32 (active cells, vertices) and is zeroed by this call. For callers
    // that batch several LODs behind a single synchronisation.
    void estimateGeometryAsync(
        CUdeviceptr voxelInstances, uint32_t instanceCount,
        CUdeviceptr outCounts,
        svo::SvoManager* svo, uint32_t lod, CUstream stream
    );

private:
    CudaManager* m_cuda = nullptr;
    uint32_t m_maxMcCells = 0;

    // --- Scratch GPU buffers for the algorithms (owned by MeshBuilder) ---
    CUdeviceptr m_dVertexCounts   = 0;
    CUdeviceptr m_dVertexOffsets  = 0;
    CUdeviceptr m_dCubTempStorage = 0;
    CUdeviceptr m_dEstimateCounts = 0; // 2 x uint32 for estimateGeometry()
};

} // namespace compute::svo