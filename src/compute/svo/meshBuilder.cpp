#include "meshBuilder.h"
#include "compute/cuda/cudaAlgorithm.h"
#include "core/logger.h"
#include <algorithm>

static constexpr size_t kVertexSize = 60u;

namespace compute::svo {
bool MeshBuilder::initialize(CudaManager* cuda, uint32_t maxMcCells, uint32_t maxBatchCells) {
    m_cuda = cuda;
    m_maxMcCells = maxMcCells;
    m_maxBatchCells = maxBatchCells;

    m_cuda->warmupCache({
        "shaders/mc.ptx|mc_shell_count_kernel",
        "shaders/mc.ptx|mc_shell_generate_kernel",
        "shaders/mc.ptx|mc_count_active_cells_kernel",
        "shaders/mc.ptx|mc_batch_count_kernel",
        "shaders/mc.ptx|mc_batch_generate_kernel"
    });

    // The scan arrays are indexed by CELL, and the batched pass concatenates every chunk's
    // cells into one array -- so they are sized by the arena, not by the largest chunk.
    const uint32_t scanCells = std::max(maxMcCells, maxBatchCells);

    const size_t tempBytes = std::max<size_t>(
        2 * 1024 * 1024, compute::algo::exclusiveScanTempBytes(scanCells));

    CUDA_CHECK(cuMemAlloc(&m_dVertexCounts,   (size_t)scanCells * sizeof(uint32_t)));
    CUDA_CHECK(cuMemAlloc(&m_dVertexOffsets,  (size_t)scanCells * sizeof(uint32_t)));
    CUDA_CHECK(cuMemAlloc(&m_dCubTempStorage, tempBytes));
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

    constexpr uint32_t kBlockSize = 256;

    const uint32_t neededBlocks = (instanceCount + kBlockSize - 1) / kBlockSize;
    const uint32_t gridDimX = std::min(neededBlocks, 1024u);

    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_count_active_cells_kernel",
        gridDimX, 1, 1,  kBlockSize, 1, 1,  stream,
        voxelInstances, instanceCount,
        svo->getPageTable(), svo->getVoxelPool(lod),
        svo->getGridX(), svo->getGridY(), svo->getGridZ(), svo::getLegacyLodDim(lod),
        outCounts,

        (CUdeviceptr)0, 0u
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
        m_dVertexCounts,

        sampling.parents, sampling.parentCount
    );

    compute::algo::exclusiveScan(m_cuda, stream, m_dVertexCounts, m_dVertexOffsets, cellCount, m_dCubTempStorage);

    const CUdeviceptr noIndices = 0;
    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_shell_generate_kernel",
        gridDimX, 1, 1,  blockSize, 1, 1,  stream,
        voxelInstances, cellCount,
        m_dVertexOffsets, sampling.pageTable, sampling.pool,
        sampling.gridX, sampling.gridY, sampling.gridZ, lodDim,
        outVertices, noIndices, maxOutVertices,
        sampling.parents, sampling.parentCount
    );
}

uint64_t MeshBuilder::generateBatchAsync(
    CUdeviceptr cells, uint32_t totalCells,
    CUdeviceptr cellBase, CUdeviceptr cellCounts,
    CUdeviceptr chunks, uint32_t chunkCount,
    CUdeviceptr samplings, CUstream stream)
{
    if (totalCells == 0 || chunkCount == 0) return 0;
    if (!cells || !cellBase || !cellCounts || !chunks || !samplings) return 0;

    // The caller packs the arena and must not hand over more than it was sized for; scanning
    // past m_dVertexCounts would corrupt whatever allocation follows it.
    if (totalCells > m_maxBatchCells) {
        LOG_WARN("[MeshBuilder] A batch of {} cells does not fit the {}-cell arena; skipped.",
                 totalCells, m_maxBatchCells);
        return 0;
    }

    constexpr uint32_t kBlockSize = 256;
    const uint32_t gridDimX = (totalCells + kBlockSize - 1) / kBlockSize;

    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_batch_count_kernel",
        gridDimX, 1, 1,  kBlockSize, 1, 1,  stream,
        cells, cellBase, cellCounts, chunks, samplings,
        chunkCount, totalCells,
        m_dVertexCounts
    );

    compute::algo::exclusiveScan(m_cuda, stream, m_dVertexCounts, m_dVertexOffsets,
                                 totalCells, m_dCubTempStorage);

    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_batch_generate_kernel",
        gridDimX, 1, 1,  kBlockSize, 1, 1,  stream,
        cells, m_dVertexOffsets, cellBase, cellCounts, chunks, samplings,
        chunkCount, totalCells
    );

    return 2 + compute::algo::exclusiveScanLaunchCount(totalCells);
}

RawMeshResult MeshBuilder::generateMesh(
    CUdeviceptr voxelInstances, uint32_t instanceCount,
    CUdeviceptr outVertices, CUdeviceptr outIndices, uint32_t maxOutVertices,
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

    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_shell_count_kernel",
        gridDimX, 1, 1,  blockSize, 1, 1,  execStream,
        voxelInstances, instanceCount,
        pageTable, lodPool,
        gridX, gridY, gridZ, lodDim,
        m_dVertexCounts,

        (CUdeviceptr)0, 0u
    );

    compute::algo::exclusiveScan(
        m_cuda, execStream,
        m_dVertexCounts, m_dVertexOffsets, instanceCount,
        m_dCubTempStorage
    );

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

    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_shell_generate_kernel",
        gridDimX, 1, 1,  blockSize, 1, 1,  execStream,
        voxelInstances, instanceCount,
        m_dVertexOffsets, pageTable, lodPool,
        gridX, gridY, gridZ, lodDim,
        outVertices, outIndices, maxOutVertices,
        (CUdeviceptr)0, 0u
    );

    return { totalVertices, totalVertices };
}

}
