#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// Теперь возвращаем только количество сгенерированных элементов
struct RawMeshResult {
    uint32_t vertexCount;  
    uint32_t indexCount;   
};

class MeshBuilder {
public:
    // Больше не нужно выделять память под вершины внутри инициализации
    bool initialize(CudaManager* cuda, uint32_t maxShellVoxels);
    void destroy();

    // Универсальный метод принимает ВЫХОДНЫЕ буферы как аргументы!
    RawMeshResult generateMesh(
        CUdeviceptr voxelInstances, uint32_t instanceCount,
        CUdeviceptr outVertices, CUdeviceptr outIndices, uint32_t maxOutVertices, // [NEW] Куда писать результат
        svo::SvoManager* svo, uint32_t lod = 0, CUstream stream = 0
    );

private:
    CudaManager* m_cuda = nullptr;
    uint32_t m_maxShellVoxels = 0;

    // --- Scratch GPU-буферы для алгоритмов (ими управляет MeshBuilder) ---
    CUdeviceptr m_dVertexCounts   = 0;
    CUdeviceptr m_dVertexOffsets  = 0;
    CUdeviceptr m_dCubTempStorage = 0;
};

} // namespace compute::svo