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

    /**
     * @brief generateMesh() with no readback, no index output and no
     *        synchronisation whatsoever.
     *
     * What the asynchronous bake pipeline uses. The difference from
     * generateMesh() is not an optimisation detail -- it is the whole point:
     * generateMesh() has to stop the stream to learn how many vertices the scan
     * produced, and a pipeline that stalls once per chunk per LOD is not a
     * pipeline. Here the caller already knows the figure, because the estimate
     * pre-pass measured it with the same cell classification the counting pass
     * uses (see estimateGeometry()), so there is nothing left to wait for.
     *
     * @param cellCount        Cells in @p voxelInstances. Must be the count the
     *                         estimate reported for this chunk and LOD.
     * @param maxOutVertices   Capacity of @p outVertices, in vertices. The
     *                         generation kernel bounds-checks every write
     *                         against it, so an under-estimate truncates rather
     *                         than corrupting the neighbouring block.
     *
     * No index buffer is written: blocks are drawn non-indexed. See
     * mc_shell_generate_kernel.
     */
    /// @param sampling which table, pool, grid and page stride this cascade is
    ///        read through. Passed rather than derived from (svo, lod) because
    ///        under the uniform-page migration a coarse cascade is a DIFFERENT
    ///        index space -- its own table, over a grid measured in groups --
    ///        and the cell list handed in was extracted in that space. Deriving
    ///        it here would let the extraction and the meshing disagree about
    ///        which grid a cell's coordinates are in, which is real geometry in
    ///        the wrong place rather than a refusal. See SvoManager::samplingFor().
    void generateMeshAsync(
        CUdeviceptr voxelInstances, uint32_t cellCount,
        CUdeviceptr outVertices, uint32_t maxOutVertices,
        const svo::SvoManager::LodSampling& sampling, CUstream stream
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