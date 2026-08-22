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
    bool initialize(CudaManager* cuda, uint32_t maxMcCells);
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

private:
    CudaManager* m_cuda = nullptr;
    uint32_t m_maxMcCells = 0;

    CUdeviceptr m_dVertexCounts   = 0;
    CUdeviceptr m_dVertexOffsets  = 0;
    CUdeviceptr m_dCubTempStorage = 0;
    CUdeviceptr m_dEstimateCounts = 0;
};

}
