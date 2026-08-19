#include "meshBuilder.h"
#include "compute/cuda/cudaAlgorithm.h"
#include "core/logger.h"
#include <algorithm>

static constexpr size_t kVertexSize = 60u; // Size of the McVertex struct

namespace compute::svo {

bool MeshBuilder::initialize(CudaManager* cuda, uint32_t maxMcCells) {
    m_cuda = cuda;
    m_maxMcCells = maxMcCells;

    m_cuda->warmupCache({
        "shaders/mc.ptx|mc_shell_count_kernel",
        "shaders/mc.ptx|mc_shell_generate_kernel",
        "shaders/mc.ptx|mc_count_active_cells_kernel"
    });

    CUDA_CHECK(cuMemAlloc(&m_dVertexCounts,   maxMcCells * sizeof(uint32_t)));
    CUDA_CHECK(cuMemAlloc(&m_dVertexOffsets,  maxMcCells * sizeof(uint32_t)));
    CUDA_CHECK(cuMemAlloc(&m_dCubTempStorage, 2 * 1024 * 1024));
    CUDA_CHECK(cuMemAlloc(&m_dEstimateCounts, 2 * sizeof(uint32_t)));

    return true;
}

void MeshBuilder::destroy() {
    if (m_dVertexCounts)   { cuMemFree(m_dVertexCounts);   m_dVertexCounts = 0; }
	if (m_dVertexOffsets)  { cuMemFree(m_dVertexOffsets);  m_dVertexOffsets = 0; }
	if (m_dCubTempStorage) { cuMemFree(m_dCubTempStorage); m_dCubTempStorage = 0; }
	if (m_dEstimateCounts) { cuMemFree(m_dEstimateCounts); m_dEstimateCounts = 0; }
}

void MeshBuilder::estimateGeometryAsync(
    CUdeviceptr voxelInstances, uint32_t instanceCount,
    CUdeviceptr outCounts,
    svo::SvoManager* svo, uint32_t lod, CUstream stream)
{
    if (!outCounts) return;
    CUDA_CHECK(cuMemsetD32Async(outCounts, 0, 2, stream));

    if (instanceCount == 0 || !svo || lod >= svo::SVO_MAX_LODS) return;

    // Block size must stay a multiple of the warp width: the kernel reduces with
    // a full-mask __shfl_down_sync and a partial warp would read dead lanes.
    constexpr uint32_t kBlockSize = 256;

    // Capped grid + grid-stride loop in the kernel: the launch shape is then
    // independent of the cell count, which keeps the atomic traffic (one pair per
    // warp) bounded no matter how large the list gets.
    const uint32_t neededBlocks = (instanceCount + kBlockSize - 1) / kBlockSize;
    const uint32_t gridDimX = std::min(neededBlocks, 1024u);

    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_count_active_cells_kernel",
        gridDimX, 1, 1,  kBlockSize, 1, 1,  stream,
        voxelInstances, instanceCount,
        svo->getPageTable(), svo->getVoxelPool(lod),
        svo->getGridX(), svo->getGridY(), svo->getGridZ(), svo::getLegacyLodDim(lod),
        outCounts
    );
}

McGeometryEstimate MeshBuilder::estimateGeometry(
    CUdeviceptr voxelInstances, uint32_t instanceCount,
    svo::SvoManager* svo, uint32_t lod, CUstream stream)
{
    CUstream execStream = stream ? stream : m_cuda->getAsyncStream();

    estimateGeometryAsync(voxelInstances, instanceCount, m_dEstimateCounts, svo, lod, execStream);

    uint32_t counts[2] = { 0, 0 };
    cuMemcpyDtoHAsync(counts, m_dEstimateCounts, sizeof(counts), execStream);
    cuStreamSynchronize(execStream);

    return { counts[0], counts[1] };
}

void MeshBuilder::generateMeshAsync(
    CUdeviceptr voxelInstances, uint32_t cellCount,
    CUdeviceptr outVertices, uint32_t maxOutVertices,
    const svo::SvoManager::LodSampling& sampling, CUstream stream)
{
    if (cellCount == 0 || maxOutVertices == 0) return;
    if (!sampling.pageTable || !sampling.pool || sampling.dim == 0) return;
    if (cellCount > m_maxMcCells) cellCount = m_maxMcCells;

    const uint32_t blockSize = 256;
    const uint32_t gridDimX  = (cellCount + blockSize - 1) / blockSize;
    const int lodDim = static_cast<int>(sampling.dim);

    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_shell_count_kernel",
        gridDimX, 1, 1,  blockSize, 1, 1,  stream,
        voxelInstances, cellCount,
        sampling.pageTable, sampling.pool,
        sampling.gridX, sampling.gridY, sampling.gridZ, lodDim,
        m_dVertexCounts
    );

    compute::algo::exclusiveScan(m_cuda, stream, m_dVertexCounts, m_dVertexOffsets, cellCount, m_dCubTempStorage);

    // Null index buffer: the cache's blocks are drawn with DrawInstanced.
    const CUdeviceptr noIndices = 0;
    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_shell_generate_kernel",
        gridDimX, 1, 1,  blockSize, 1, 1,  stream,
        voxelInstances, cellCount,
        m_dVertexOffsets, sampling.pageTable, sampling.pool,
        sampling.gridX, sampling.gridY, sampling.gridZ, lodDim,
        outVertices, noIndices, maxOutVertices
    );
}

RawMeshResult MeshBuilder::generateMesh(
    CUdeviceptr voxelInstances, uint32_t instanceCount,
    CUdeviceptr outVertices, CUdeviceptr outIndices, uint32_t maxOutVertices, // [NEW]
    svo::SvoManager* svo, uint32_t lod, CUstream stream) 
{
    if (instanceCount == 0 || lod >= svo::SVO_MAX_LODS) return { 0, 0 };

    if (instanceCount > m_maxMcCells) instanceCount = m_maxMcCells;

    CUstream execStream = stream ? stream : m_cuda->getAsyncStream();

    uint32_t gridX = svo->getGridX();
    uint32_t gridY = svo->getGridY();
    uint32_t gridZ = svo->getGridZ();
    CUdeviceptr pageTable = svo->getPageTable();
    CUdeviceptr lodPool = svo->getVoxelPool(lod);
    auto worldConfig = svo->getWorldConfig();
    int lodDim      = static_cast<int>(svo::getLegacyLodDim(lod));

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