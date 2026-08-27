#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/mcContracts.h"
#include "compute/svo/svoManager.h"
#include <cuda.h>
#include <cstdint>

namespace compute::svo {
struct RawMeshResult {
    uint32_t vertexCount;
    uint32_t indexCount;
};

class MeshBuilder {
public:
    // `maxBatchCells` sizes the count/scan arrays for generateBatchAsync; leaving it at 0
    // gives a builder that can only do the per-chunk path.
    bool initialize(CudaManager* cuda, uint32_t maxMcCells, uint32_t maxBatchCells = 0);
    void destroy();

    RawMeshResult generateMesh(
        CUdeviceptr voxelInstances, uint32_t instanceCount,
        CUdeviceptr outVertices, CUdeviceptr outIndices, uint32_t maxOutVertices,
        svo::SvoManager* svo, uint32_t lod = 0, CUstream stream = 0
    );

    McGeometryEstimate estimateGeometry(
        CUdeviceptr voxelInstances, uint32_t instanceCount,
        svo::SvoManager* svo, uint32_t lod = 0, CUstream stream = 0
    );

    void estimateGeometryAsync(
        CUdeviceptr voxelInstances, uint32_t instanceCount,
        CUdeviceptr outCounts,
        svo::SvoManager* svo, uint32_t lod, CUstream stream
    );

    void generateMeshAsync(
        CUdeviceptr voxelInstances, uint32_t cellCount,
        CUdeviceptr outVertices, uint32_t maxOutVertices,
        const svo::SvoManager::LodSampling& sampling, CUstream stream
    );

    // One count, one scan and one generate over the concatenation of every chunk's cells.
    // Each chunk writes into its own block at its own capacity, named by the McBatchChunk
    // table, so nothing here is shared between chunks except the scratch it reads.
    // Returns the number of launches issued, which is what the mesh stats count.
    uint64_t generateBatchAsync(
        CUdeviceptr cells, uint32_t totalCells,
        CUdeviceptr cellBase, CUdeviceptr cellCounts,
        CUdeviceptr chunks, uint32_t chunkCount,
        CUdeviceptr samplings, CUstream stream
    );

    uint32_t batchCellCapacity() const { return m_maxBatchCells; }

private:
    CudaManager* m_cuda = nullptr;
    uint32_t m_maxMcCells = 0;
    uint32_t m_maxBatchCells = 0;

    CUdeviceptr m_dVertexCounts   = 0;
    CUdeviceptr m_dVertexOffsets  = 0;
    CUdeviceptr m_dCubTempStorage = 0;
    CUdeviceptr m_dEstimateCounts = 0;
};

}
