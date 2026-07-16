#include "meshBuilder.h"
#include "compute/cuda/cudaAlgorithm.h"
#include "core/logger.h"

static constexpr size_t kVertexSize = 60u; // Size of the McVertex struct

namespace compute::svo {

bool MeshBuilder::initialize(CudaManager* cuda, uint32_t maxShellVoxels) {
    m_cuda = cuda;
    m_maxShellVoxels = maxShellVoxels;

    m_cuda->warmupCache({
        "shaders/mc.ptx|mc_shell_count_kernel",
        "shaders/mc.ptx|mc_shell_generate_kernel"
    });

    CUDA_CHECK(cuMemAlloc(&m_dVertexCounts,   maxShellVoxels * sizeof(uint32_t)));
    CUDA_CHECK(cuMemAlloc(&m_dVertexOffsets,  maxShellVoxels * sizeof(uint32_t)));
    CUDA_CHECK(cuMemAlloc(&m_dCubTempStorage, 2 * 1024 * 1024)); 

    return true;
}

void MeshBuilder::destroy() {
    if (m_dVertexCounts)   { cuMemFree(m_dVertexCounts);   m_dVertexCounts = 0; }
	if (m_dVertexOffsets)  { cuMemFree(m_dVertexOffsets);  m_dVertexOffsets = 0; }
	if (m_dCubTempStorage) { cuMemFree(m_dCubTempStorage); m_dCubTempStorage = 0; }
}

RawMeshResult MeshBuilder::generateMesh(
    CUdeviceptr voxelInstances, uint32_t instanceCount,
    CUdeviceptr outVertices, CUdeviceptr outIndices, uint32_t maxOutVertices, // [NEW]
    svo::SvoManager* svo, uint32_t lod, CUstream stream) 
{
    if (instanceCount == 0 || lod >= svo::SVO_MAX_LODS) return { 0, 0 };

    if (instanceCount > m_maxShellVoxels) instanceCount = m_maxShellVoxels;

    CUstream execStream = stream ? stream : m_cuda->getAsyncStream();

    uint32_t gridX = svo->getGridX();
    uint32_t gridY = svo->getGridY();
    uint32_t gridZ = svo->getGridZ();
    CUdeviceptr pageTable = svo->getPageTable();
    CUdeviceptr lodPool = svo->getVoxelPool(lod);
    auto worldConfig = svo->getWorldConfig();
    int lodDim      = svo::SVO_LOD_DIM[lod];

    uint32_t blockSize = 256;
    uint32_t gridDimX = (instanceCount + blockSize - 1) / blockSize;

    // ==========================================================
    // PASS 1: Vertex counting
    // ==========================================================
    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_shell_count_kernel",
        gridDimX, 1, 1,  blockSize, 1, 1,  execStream,
        voxelInstances, instanceCount,
        pageTable, lodPool,
        gridX, gridY, gridZ, lodDim,
        m_dVertexCounts
    );

    // ==========================================================
    // PASS 2: Exclusive prefix scan
    // ==========================================================
    compute::algo::exclusiveScan(
        m_cuda, execStream, 
        m_dVertexCounts, m_dVertexOffsets, instanceCount, 
        m_dCubTempStorage
    );

    // ==========================================================
    // SYNC: read back the total number of generated vertices
    // ==========================================================
    uint32_t lastOffset = 0, lastCount = 0;
    cuMemcpyDtoHAsync(&lastOffset, m_dVertexOffsets + (instanceCount - 1) * sizeof(uint32_t), sizeof(uint32_t), execStream);
    cuMemcpyDtoHAsync(&lastCount,  m_dVertexCounts  + (instanceCount - 1) * sizeof(uint32_t), sizeof(uint32_t), execStream);
    cuStreamSynchronize(execStream); 

    uint32_t totalVertices = lastOffset + lastCount;
    if (totalVertices == 0) return { 0, 0 };

    if (totalVertices > maxOutVertices) {
        LOG_WARN("[MeshBuilder] Vertex limit exceeded. Expected %u, limit %u.", totalVertices, maxOutVertices);
        totalVertices = maxOutVertices; 
    }

    // ==========================================================
    // PASS 3: Mesh generation
    // ==========================================================
    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_shell_generate_kernel",
        gridDimX, 1, 1,  blockSize, 1, 1,  execStream,
        voxelInstances, instanceCount,
        m_dVertexOffsets, pageTable, lodPool,
        gridX, gridY, gridZ, lodDim,
        outVertices, outIndices, maxOutVertices
    );

    // Return the raw result. The caller (renderer or exporter)
    // decides what to do with it (wrap in DX12 arguments or save to .obj).
    return { totalVertices, totalVertices };
}

} // namespace compute::svo