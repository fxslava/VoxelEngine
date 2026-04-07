#include "compute/svo/voxelizer.h"
#include "compute/graph/nodes/VoxelizationNode.h"
#include "core/dxHelper.h"
#include <iostream>
#include <thread>
#include <vector>
#include <memory>
#include <cuda.h>

namespace compute::svo {

// ---------------------------------------------------------------------------
// Внутренняя структура для обмена ChunkParams между GPU и CPU.
// Дублирует ChunkParams из voxelize.cu — без зависимости от .cu файла.
// Должна совпадать с VoxelizeChunkParams побайтово.
// ---------------------------------------------------------------------------
static_assert(sizeof(VoxelizeChunkParams) == 64,
    "VoxelizeChunkParams layout mismatch — check voxelizeContracts.h");

bool Voxelizer::initialize(CudaManager* cuda, SvoManager* svo, uint32_t maxChunks) {
    m_cuda      = cuda;
    m_svo       = svo;
    m_maxChunks = maxChunks;

    m_module = cuda->loadFatbin("shaders/voxelize.ptx");
    if (!m_module) {
        std::cerr << "[Voxelizer] Failed to load voxelize.ptx\n";
        return false;
    }

    m_analyzeMarkKernel    = cuda->getKernel(m_module, "analyze_mark_kernel");
    m_analyzeExpandKernel  = cuda->getKernel(m_module, "analyze_expand_diagonal_kernel");
    m_analyzeCompactKernel = cuda->getKernel(m_module, "analyze_compact_kernel");
    m_voxelizeKernel       = cuda->getKernel(m_module, "voxelize_chunk_kernel");

    if (!m_analyzeMarkKernel || !m_analyzeExpandKernel ||
        !m_analyzeCompactKernel || !m_voxelizeKernel)
    {
        std::cerr << "[Voxelizer] Failed to find one or more kernels in voxelize.ptx\n";
        return false;
    }

    // Scratch buffers: isActive выровнен до кратного 4 (для atomicOr в expand)
    size_t isActiveSize = ((size_t)maxChunks + 3u) & ~3u;
    cuMemAlloc(&m_isActiveBuf,   isActiveSize);
    cuMemAlloc(&m_chunkCountBuf, sizeof(uint32_t));
    cuMemAlloc(&m_chunkListBuf,  (size_t)maxChunks * sizeof(VoxelizeChunkParams));

    return true;
}

void Voxelizer::destroy() {
    if (m_isActiveBuf)   { cuMemFree(m_isActiveBuf);   m_isActiveBuf   = 0; }
    if (m_chunkCountBuf) { cuMemFree(m_chunkCountBuf); m_chunkCountBuf = 0; }
    if (m_chunkListBuf)  { cuMemFree(m_chunkListBuf);  m_chunkListBuf  = 0; }
    m_module = nullptr;
}

void Voxelizer::voxelizeHeightmap(
    CUtexObject           tex,
    const VoxelizeOptions& opts,
    std::function<void()>  onComplete)
{
    std::thread([this, tex, opts, cb = std::move(onComplete)]() {
        voxelizeHeightmapSync(tex, opts, cb);
    }).detach();
}

void Voxelizer::voxelizeHeightmapSync(
    CUtexObject            tex,
    VoxelizeOptions        opts,
    std::function<void()>  onComplete)
{
    // Worker thread: нужно явно установить CUDA-контекст
    cuCtxSetCurrent(m_cuda->getContext());
    CUstream stream = m_cuda->getMainStream();

    float worldTotalX = opts.worldMaxX - opts.worldMinX;
    float worldTotalZ = opts.worldMaxZ - opts.worldMinZ;
    float worldTotalY = opts.worldMaxY - opts.worldMinY;

    // Y-диапазон одного чанка: один Y-слой = весь диапазон / 32 вокселей.
    // chunkY=0 → нижний слой [worldMinY .. worldMinY + chunkSizeY)
    float chunkSizeY = worldTotalY; // пока один Y-слой = весь мир по Y
    float chunkMinY  = opts.worldMinY + (float)opts.chunkY * chunkSizeY;

    // -----------------------------------------------------------------------
    // 1. Analyze phase — 3 прямых cuLaunchKernel (не граф, результат неизвестен заранее)
    // -----------------------------------------------------------------------
    cuMemsetD8(m_isActiveBuf,   0, ((size_t)opts.gridX * opts.gridZ + 3u) & ~3u);
    cuMemsetD32(m_chunkCountBuf, 0, 1);

    DirectX::XMINT3 block2d(16, 16, 1);
    DirectX::XMINT3 grid2d((opts.gridX + 15u) / 16u, (opts.gridZ + 15u) / 16u, 1u);

    // --- analyze_mark_kernel ---
    {
        void* args[] = {
            &tex,
            &opts.worldMinX, &opts.worldMinZ,
            &worldTotalX,    &worldTotalZ,
            &opts.worldMaxY,
            &opts.gridX,     &opts.gridZ,
            &chunkMinY,      &chunkSizeY,
            &m_isActiveBuf
        };
        cuLaunchKernel(m_analyzeMarkKernel,
            grid2d.x, grid2d.y, 1,
            block2d.x, block2d.y, 1,
            0, stream, args, nullptr);
    }

    // --- analyze_expand_diagonal_kernel ---
    {
        void* args[] = {
            &opts.gridX, &opts.gridZ,
            &m_isActiveBuf
        };
        cuLaunchKernel(m_analyzeExpandKernel,
            grid2d.x, grid2d.y, 1,
            block2d.x, block2d.y, 1,
            0, stream, args, nullptr);
    }

    // --- analyze_compact_kernel ---
    {
        uint32_t chunkYu = opts.chunkY;
        void* args[] = {
            &opts.gridX,      &opts.gridZ,
            &opts.worldMinX,  &opts.worldMinZ,
            &worldTotalX,     &worldTotalZ,
            &opts.worldMaxY,
            &chunkMinY,       &chunkSizeY,
            &chunkYu,
            &m_isActiveBuf,
            &m_chunkCountBuf,
            &m_chunkListBuf
        };
        cuLaunchKernel(m_analyzeCompactKernel,
            grid2d.x, grid2d.y, 1,
            block2d.x, block2d.y, 1,
            0, stream, args, nullptr);
    }

    cuStreamSynchronize(stream);

    // -----------------------------------------------------------------------
    // 2. CPU читает chunkCount и список чанков
    // -----------------------------------------------------------------------
    uint32_t chunkCount = 0;
    cuMemcpyDtoH(&chunkCount, m_chunkCountBuf, sizeof(uint32_t));

    if (chunkCount == 0) {
        if (onComplete) onComplete();
        return;
    }

    if (chunkCount > m_maxChunks) {
        std::cerr << "[Voxelizer] chunkCount " << chunkCount
                  << " exceeds maxChunks " << m_maxChunks << "\n";
        chunkCount = m_maxChunks;
    }

    std::vector<VoxelizeChunkParams> chunks(chunkCount);
    cuMemcpyDtoH(chunks.data(), m_chunkListBuf,
                 chunkCount * sizeof(VoxelizeChunkParams));

    // -----------------------------------------------------------------------
    // 3. Выделяем PageHandle для каждого чанка и заполняем outDensity
    // -----------------------------------------------------------------------
    for (auto& p : chunks) {
        PageHandle* page = m_svo->getPage(p.cx, p.cy, p.cz);
        if (!page)
            page = m_svo->allocPage(p.cx, p.cy, p.cz);

        if (page)
            p.outDensity = page->gpuData;
        else
            p.outDensity = 0; // OOM — пропускаем, ядро запишет в nullptr (безопасно пропустить)
    }

    // -----------------------------------------------------------------------
    // 4. Динамически строим CUgraph: N нод вокселизации + EmptyBarrier
    // -----------------------------------------------------------------------
    buildAndLaunchGraph(chunks, tex);

    // -----------------------------------------------------------------------
    // 5. Помечаем страницы как dirty
    // -----------------------------------------------------------------------
    for (auto& p : chunks) {
        PageHandle* page = m_svo->getPage(p.cx, p.cy, p.cz);
        if (page) page->isDirty = true;
    }

    if (onComplete) onComplete();
}

void Voxelizer::buildAndLaunchGraph(
    const std::vector<VoxelizeChunkParams>& chunks,
    CUtexObject                              tex)
{
    CUstream stream = m_cuda->getMainStream();

    CUgraph graph = nullptr;
    cuGraphCreate(&graph, 0);

    // Создаём по одной ноде на чанк — все параллельны (нет зависимостей друг от друга)
    std::vector<CUgraphNode>               allVoxelNodes;
    std::vector<compute::VoxelizationNode> nodes(chunks.size());
    allVoxelNodes.reserve(chunks.size());

    // initialize без loadFatbin — ядро уже загружено в Voxelizer
    // Передаём kernel напрямую через VoxelizationNode::setKernelDirect
    for (size_t i = 0; i < chunks.size(); ++i) {
        auto& chunk = chunks[i];
        if (!chunk.outDensity) continue; // OOM — пропускаем

        nodes[i].setKernelDirect(m_voxelizeKernel);
        nodes[i].setHeightmapTexture(tex);

        CUgraphNode node = nodes[i].buildStandaloneNode(graph, {}, chunk);
        if (node) allVoxelNodes.push_back(node);
    }

    // EmptyBarrier — точка синхронизации для будущих графов компрессии.
    // Упирается во все ноды вокселизации.
    CUgraphNode barrierNode = nullptr;
    if (!allVoxelNodes.empty()) {
        cuGraphAddEmptyNode(&barrierNode, graph,
            allVoxelNodes.data(), allVoxelNodes.size());
    }

    CUgraphExec execGraph = nullptr;
    CUresult res = cuGraphInstantiate(&execGraph, graph, 0);
    if (res != CUDA_SUCCESS) {
        const char* errName = nullptr;
        cuGetErrorName(res, &errName);
        std::cerr << "[Voxelizer] cuGraphInstantiate failed: "
                  << (errName ? errName : "unknown") << "\n";
    } else {
        cuGraphLaunch(execGraph, stream);
        cuStreamSynchronize(stream);
        cuGraphExecDestroy(execGraph);
    }

    cuGraphDestroy(graph);
}

} // namespace compute::svo
