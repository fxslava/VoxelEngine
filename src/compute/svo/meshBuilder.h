#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/mcContracts.h"
#include "voxelRenderManager.h"
#include <cuda.h>

namespace compute::svo {

class MeshBuilder {
public:
    bool initialize(CudaManager* cuda, uint32_t maxShellVoxels);
    void destroy();

    // Генерация меша на основе данных из VoxelRenderManager
    bool generateMesh(render::VoxelRenderManager* renderManager, svo::SvoManager* svo, uint32_t lod = 0);

    const MeshResult& getMeshResult() const { return m_lastResult; }

private:
    CudaManager* m_cuda = nullptr;

    uint32_t m_maxShellVoxels = 0;
    uint32_t m_maxVertices    = 0;

    // --- Scratch GPU-буферы ---
    CUdeviceptr m_dVertexCounts   = 0;
    CUdeviceptr m_dVertexOffsets  = 0;
    CUdeviceptr m_dCubTempStorage = 0;

    // --- Output GPU-буферы ---
    CUdeviceptr m_gpuVertices = 0;
    CUdeviceptr m_gpuIndices  = 0;

    MeshResult m_lastResult{};
};

} // namespace compute::svo