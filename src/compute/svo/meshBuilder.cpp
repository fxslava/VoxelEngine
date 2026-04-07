#include "compute/svo/meshBuilder.h"
#include <iostream>
#include <cassert>
#include <cstddef>

// sizeof(renderer::vertex) = 3×4 + 4×4 + 2×4 + 3×4 + 3×4 = 60 байт
static constexpr size_t kVertexSize = 60u;

namespace compute::svo {

bool MeshBuilder::initialize(
    CudaManager* cuda,
    uint32_t     maxChunks,
    uint32_t     maxVertsPerChunk,
    uint32_t     maxIndicesPerChunk)
{
    m_cuda              = cuda;
    m_maxChunks         = maxChunks;
    m_maxVertsPerChunk  = maxVertsPerChunk;
    m_maxIndicesPerChunk = maxIndicesPerChunk;

    m_module = cuda->loadFatbin("shaders/mc.ptx");
    if (!m_module) {
        std::cerr << "[MeshBuilder] Failed to load mc.ptx\n";
        return false;
    }

    m_countKernel    = cuda->getKernel(m_module, "mc_count_kernel");
    m_generateKernel = cuda->getKernel(m_module, "mc_generate_kernel");
    if (!m_countKernel || !m_generateKernel) {
        std::cerr << "[MeshBuilder] Failed to find kernels in mc.ptx\n";
        return false;
    }

    // Scratch-буферы
    if (cuMemAlloc(&m_gpuCounts,        (size_t)maxChunks * sizeof(McChunkCount))  != CUDA_SUCCESS ||
        cuMemAlloc(&m_gpuMcParams,      (size_t)maxChunks * sizeof(McChunkParams)) != CUDA_SUCCESS ||
        cuMemAlloc(&m_gpuChunkCounters, (size_t)maxChunks * sizeof(uint32_t))      != CUDA_SUCCESS)
    {
        std::cerr << "[MeshBuilder] Failed to allocate scratch buffers\n";
        return false;
    }

    // Output-буферы (глобальный vertex/index pool)
    size_t vbSize = (size_t)maxChunks * maxVertsPerChunk   * kVertexSize;
    size_t ibSize = (size_t)maxChunks * maxIndicesPerChunk * sizeof(uint32_t);
    if (cuMemAlloc(&m_gpuVertices, vbSize) != CUDA_SUCCESS ||
        cuMemAlloc(&m_gpuIndices,  ibSize) != CUDA_SUCCESS)
    {
        std::cerr << "[MeshBuilder] Failed to allocate vertex/index buffers\n";
        return false;
    }

    m_cpuCounts.resize(maxChunks);
    m_vertexOffsets.resize(maxChunks);
    m_indexOffsets.resize(maxChunks);

    return true;
}

void MeshBuilder::destroy() {
    destroyGraph();
    if (m_gpuVertices)      { cuMemFree(m_gpuVertices);      m_gpuVertices      = 0; }
    if (m_gpuIndices)       { cuMemFree(m_gpuIndices);       m_gpuIndices       = 0; }
    if (m_gpuCounts)        { cuMemFree(m_gpuCounts);        m_gpuCounts        = 0; }
    if (m_gpuMcParams)      { cuMemFree(m_gpuMcParams);      m_gpuMcParams      = 0; }
    if (m_gpuChunkCounters) { cuMemFree(m_gpuChunkCounters); m_gpuChunkCounters = 0; }
    m_module = nullptr;
}

void MeshBuilder::destroyGraph() {
    m_nodes.clear(); // ноды должны умереть до уничтожения графа
    if (m_execGraph) { cuGraphExecDestroy(m_execGraph); m_execGraph = nullptr; }
    if (m_graph)     { cuGraphDestroy(m_graph);         m_graph     = nullptr; }
}

// ---------------------------------------------------------------------------
bool MeshBuilder::generateMesh(const std::vector<PageHandle*>& dirtyPages, float voxelSize)
{
    if (dirtyPages.empty()) return false;

    uint32_t chunkCount = static_cast<uint32_t>(dirtyPages.size());
    if (chunkCount > m_maxChunks) {
        std::cerr << "[MeshBuilder] chunkCount " << chunkCount
                  << " exceeds maxChunks " << m_maxChunks << "\n";
        chunkCount = m_maxChunks;
    }

    // Строим CPU-массив McChunkParams (vertexOffset/indexOffset пока 0)
    std::vector<McChunkParams> cpuParams(chunkCount);
    for (uint32_t i = 0; i < chunkCount; ++i) {
        const PageHandle* page = dirtyPages[i];
        McChunkParams& p = cpuParams[i];
        p.density      = page->gpuData;
        p.outVertices  = m_gpuVertices;
        p.outIndices   = m_gpuIndices;
        p.worldOriginX = (float)page->cx * (float)SVO_PAGE_DIM * voxelSize;
        p.worldOriginY = (float)page->cy * (float)SVO_PAGE_DIM * voxelSize;
        p.worldOriginZ = (float)page->cz * (float)SVO_PAGE_DIM * voxelSize;
        p.voxelSize    = voxelSize;
        p.cx           = page->cx;
        p.cy           = page->cy;
        p.cz           = page->cz;
        p.vertexOffset = 0;
        p.indexOffset  = 0;
        p._pad[0] = 0; p._pad[1] = 0;
    }

    // Фаза 1: count-pass
    if (!runCountPass(cpuParams, chunkCount)) return false;

    // Фаза 2: CPU prefix scan
    uint32_t totalVerts = 0, totalIndices = 0;
    prefixScan(chunkCount, totalVerts, totalIndices);

    if (totalVerts == 0) return false; // нечего генерировать

    // Заполняем offsets в CPU params
    for (uint32_t i = 0; i < chunkCount; ++i) {
        cpuParams[i].vertexOffset = m_vertexOffsets[i];
        cpuParams[i].indexOffset  = m_indexOffsets[i];
    }

    // Фаза 3: build + launch static graph
    return buildAndLaunchGraph(cpuParams, chunkCount, totalVerts, totalIndices);
}

// ---------------------------------------------------------------------------
bool MeshBuilder::runCountPass(
    const std::vector<McChunkParams>& cpuParams,
    uint32_t                          chunkCount)
{
    CUstream stream = m_cuda->getMainStream();

    // Обнуляем McChunkCount[N] одним cuMemsetD32
    // sizeof(McChunkCount) = 8 = 2 × uint32_t, обнуляем как пары uint32_t
    cuMemsetD32(m_gpuCounts, 0u, (size_t)chunkCount * 2u);

    for (uint32_t i = 0; i < chunkCount; ++i) {
        CUdeviceptr densityPtr    = cpuParams[i].density;
        CUdeviceptr vertCountPtr  = m_gpuCounts + i * sizeof(McChunkCount)
                                    + offsetof(McChunkCount, vertexCount);
        CUdeviceptr idxCountPtr   = m_gpuCounts + i * sizeof(McChunkCount)
                                    + offsetof(McChunkCount, indexCount);

        void* args[] = { &densityPtr, &vertCountPtr, &idxCountPtr };
        CUresult res = cuLaunchKernel(
            m_countKernel,
            4, 4, 4,   // gridDim
            8, 8, 8,   // blockDim
            0, stream,
            args, nullptr);

        if (res != CUDA_SUCCESS) {
            const char* name = nullptr;
            cuGetErrorName(res, &name);
            std::cerr << "[MeshBuilder] mc_count_kernel launch failed (chunk " << i
                      << "): " << (name ? name : "unknown") << "\n";
            return false;
        }
    }

    cuStreamSynchronize(stream);

    // DtoH: читаем McChunkCount[N]
    cuMemcpyDtoH(m_cpuCounts.data(), m_gpuCounts,
                 (size_t)chunkCount * sizeof(McChunkCount));
    return true;
}

// ---------------------------------------------------------------------------
void MeshBuilder::prefixScan(
    uint32_t  chunkCount,
    uint32_t& totalVerts,
    uint32_t& totalIndices)
{
    uint32_t vOff = 0, iOff = 0;
    for (uint32_t i = 0; i < chunkCount; ++i) {
        m_vertexOffsets[i] = vOff;
        m_indexOffsets[i]  = iOff;

        // Клемпим счёт до максимума чанка (защита от плохих данных)
        uint32_t vc = m_cpuCounts[i].vertexCount;
        uint32_t ic = m_cpuCounts[i].indexCount;
        if (vc > m_maxVertsPerChunk)   vc = m_maxVertsPerChunk;
        if (ic > m_maxIndicesPerChunk) ic = m_maxIndicesPerChunk;

        vOff += vc;
        iOff += ic;
    }
    totalVerts   = vOff;
    totalIndices = iOff;
}

// ---------------------------------------------------------------------------
bool MeshBuilder::buildAndLaunchGraph(
    const std::vector<McChunkParams>& params,
    uint32_t                          chunkCount,
    uint32_t                          totalVerts,
    uint32_t                          totalIndices)
{
    CUstream stream = m_cuda->getMainStream();

    // Уничтожаем предыдущий граф (если был)
    destroyGraph();

    // Загружаем McChunkParams на GPU
    cuMemcpyHtoD(m_gpuMcParams, params.data(),
                 (size_t)chunkCount * sizeof(McChunkParams));

    // Обнуляем per-chunk счётчики
    cuMemsetD32(m_gpuChunkCounters, 0u, (size_t)chunkCount);

    // Создаём CUgraph
    CUresult res = cuGraphCreate(&m_graph, 0);
    if (res != CUDA_SUCCESS) {
        std::cerr << "[MeshBuilder] cuGraphCreate failed\n";
        return false;
    }

    m_nodes.resize(chunkCount);
    std::vector<CUgraphNode> allGenNodes;
    allGenNodes.reserve(chunkCount);

    for (uint32_t i = 0; i < chunkCount; ++i) {
        if (m_cpuCounts[i].vertexCount == 0) continue; // пустой чанк — пропускаем

        m_nodes[i] = std::make_unique<MarchingCubesNode>();
        m_nodes[i]->setKernelDirect(m_generateKernel);
        m_nodes[i]->setGpuParamsPtr(m_gpuMcParams + (size_t)i * sizeof(McChunkParams));
        m_nodes[i]->setPerChunkCounters(m_gpuChunkCounters);

        CUgraphNode node = m_nodes[i]->buildStandaloneNode(m_graph, {}, i);
        if (node) allGenNodes.push_back(node);
    }

    // EmptyBarrier — точка синхронизации для всех нод генерации
    if (!allGenNodes.empty()) {
        CUgraphNode barrierNode = nullptr;
        cuGraphAddEmptyNode(&barrierNode, m_graph,
                            allGenNodes.data(), allGenNodes.size());
    }

    // Инстанцируем граф
    res = cuGraphInstantiate(&m_execGraph, m_graph, 0);
    if (res != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(res, &name);
        std::cerr << "[MeshBuilder] cuGraphInstantiate failed: "
                  << (name ? name : "unknown") << "\n";
        destroyGraph();
        return false;
    }

    // Запускаем
    cuGraphLaunch(m_execGraph, stream);
    cuStreamSynchronize(stream);

    m_lastResult.vertices    = m_gpuVertices;
    m_lastResult.indices     = m_gpuIndices;
    m_lastResult.vertexCount = totalVerts;
    m_lastResult.indexCount  = totalIndices;
    m_lastResult.chunkCount  = chunkCount;

    return true;
}

// ---------------------------------------------------------------------------
void MeshBuilder::relaunch() {
    if (!m_execGraph) return;
    cuGraphLaunch(m_execGraph, m_cuda->getMainStream());
}

} // namespace compute::svo
