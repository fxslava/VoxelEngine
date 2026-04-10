#include "compute/svo/voxelizer.h"
#include "compute/cuda/pyramidBuilder.h"
#include "compute/graph/nodes/VoxelizationNode.h"
#include "compute/debug/dumpIntermediateBuffers.h"
#include "compute/cudaHelper.h" // <--- Наш новый обработчик ошибок и логгер
#include "core/dxHelper.h"
#include <thread>
#include <vector>
#include <fstream>
#include <memory>
#include <cuda.h>
#include <cmath>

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

        LOG_INFO("Initializing Voxelizer (maxChunks: {})", maxChunks);

        // Load voxelize module
        m_module = cuda->loadFatbin("shaders/voxelize.ptx");
        if (!m_module) {
            LOG_ERROR("Failed to load voxelize.ptx");
            return false;
        }

        m_pyramidModule = cuda->loadFatbin("shaders/pyramid.ptx");
        if (!m_pyramidModule) {
            LOG_ERROR("Failed to load pyramid.ptx");
            return false;
        }

        m_analyzeMarkKernel    = cuda->getKernel(m_module, "analyze_mark_kernel");
        m_analyzeExpandKernel  = cuda->getKernel(m_module, "analyze_expand_diagonal_kernel");
        m_analyzeCompactKernel = cuda->getKernel(m_module, "analyze_compact_kernel");
        m_voxelizeKernel       = cuda->getKernel(m_module, "voxelize_chunk_kernel");

        if (!m_analyzeMarkKernel || !m_analyzeExpandKernel ||
            !m_analyzeCompactKernel || !m_voxelizeKernel)
        {
            LOG_ERROR("Failed to find one or more kernels in voxelize.ptx");
            return false;
        }

        // Scratch buffers: isActive выровнен до кратного 4 (для atomicOr в expand)
        size_t isActiveSize = ((size_t)maxChunks + 3u) & ~3u;
        CUDA_CHECK(cuMemAlloc(&m_isActiveBuf,   isActiveSize));
        CUDA_CHECK(cuMemAlloc(&m_chunkCountBuf, sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_chunkListBuf,  (size_t)maxChunks * sizeof(VoxelizeChunkParams)));

        LOG_INFO("Voxelizer initialized successfully");
        return true;
    }

    void Voxelizer::destroy() {
        LOG_INFO("Destroying Voxelizer resources");
        if (m_isActiveBuf)   { CUDA_CHECK(cuMemFree(m_isActiveBuf));   m_isActiveBuf   = 0; }
        if (m_chunkCountBuf) { CUDA_CHECK(cuMemFree(m_chunkCountBuf)); m_chunkCountBuf = 0; }
        if (m_chunkListBuf)  { CUDA_CHECK(cuMemFree(m_chunkListBuf));  m_chunkListBuf  = 0; }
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
        LOG_INFO("--- Starting Heightmap Voxelization ---");

        // Worker thread: нужно явно установить CUDA-контекст
        CUDA_CHECK(cuCtxSetCurrent(m_cuda->getContext()));
        CUstream stream = m_cuda->getAsyncStream();

        // -----------------------------------------------------------------------
        // 0. Build conservative min/max mipmap pyramid from heightmap
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 0: Building combined Height/Curvature pyramid (Scale: 500.0)...");
        auto mipmapResult = buildPyramid(tex, opts.heightmapWidth - 1, opts.heightmapHeight - 1, m_pyramidModule, stream, cuda::PyramidType::CombinedHeightCurvature, 500.0f);

        // -----------------------------------------------------------------------
        // 1. Calculate 3D chunk grid based on voxel size
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 1: Calculating 3D chunk grid boundaries...");
        float chunkWorldSize = 32.0f * (opts.worldMaxX - opts.worldMinX) / opts.heightmapWidth;

        int32_t cx_min = static_cast<int32_t>(floor((opts.worldMinX) / chunkWorldSize));
        int32_t cy_min = static_cast<int32_t>(floor((opts.worldMinY) / chunkWorldSize));
        int32_t cz_min = static_cast<int32_t>(floor((opts.worldMinZ) / chunkWorldSize));
        int32_t cx_max = static_cast<int32_t>(ceil((opts.worldMaxX) / chunkWorldSize));
        int32_t cy_max = static_cast<int32_t>(ceil((opts.worldMaxY) / chunkWorldSize));
        int32_t cz_max = static_cast<int32_t>(ceil((opts.worldMaxZ) / chunkWorldSize));

        uint32_t gridX = cx_max - cx_min;
        uint32_t gridY = cy_max - cy_min;
        uint32_t gridZ = cz_max - cz_min;

        uint32_t totalChunks = gridX * gridY * gridZ;
        LOG_INFO("Grid dimensions: {}x{}x{} (Total chunks evaluated: {})", gridX, gridY, gridZ, totalChunks);

        // Safety check
        if (totalChunks > m_maxChunks) {
            LOG_CRITICAL("OOM! totalChunks ({}) exceeds maxChunks ({}). Aborting voxelization.", totalChunks, m_maxChunks);
            mipmapResult.cleanup();
            if (onComplete) onComplete();
            return; // ПРЕРЫВАЕМ РАБОТУ, ИНАЧЕ БУДЕТ КРАШ GPU
        }

        // -----------------------------------------------------------------------
        // 2. Analyze phase — 3D analyze_mark_kernel
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 2: Launching Analyze phase (Mark, Expand, Compact)...");
        size_t isActiveSizeBytes = ((size_t)totalChunks + 3u) & ~3u;
        CUDA_CHECK(cuMemsetD8(m_isActiveBuf, 0, isActiveSizeBytes));
        CUDA_CHECK(cuMemsetD32(m_chunkCountBuf, 0, 1));

        DirectX::XMINT3 block3d(8, 8, 8);  // 64 threads per block
        DirectX::XMINT3 grid3d(
            (gridX + block3d.x - 1) / block3d.x,
            (gridY + block3d.y - 1) / block3d.y,
            (gridZ + block3d.z - 1) / block3d.z
        );

        // --- Вычисляем нужный уровень мипмапы на CPU с проверкой границ ---
        if (mipmapResult.numLevels == 0) {
            LOG_ERROR("MinMax mipmap has 0 levels. Aborting voxelization.");
            if (onComplete) onComplete();
            return;
        }

        // Select appropriate mipmap level (clamped to valid range)
        uint32_t mipLevel = std::max(0u, std::min(5u, mipmapResult.numLevels - 1u));

        if (mipLevel >= mipmapResult.surfaces.size()) {
            LOG_WARN("Requested mipmap level {} is out of range [0, {}). Using level 0.", mipLevel, mipmapResult.surfaces.size());
            mipLevel = 0;
        }

        CUsurfObject selectedMinMaxSurface = mipmapResult.surfaces[mipLevel];
        uint32_t minMaxWidth = mipmapResult.widths[mipLevel];
        uint32_t minMaxHeight = mipmapResult.heights[mipLevel];
        LOG_INFO("Selected conservative mipmap level: {} ({}x{})", mipLevel, minMaxWidth, minMaxHeight);

        // --- analyze_mark_kernel with mipmap ---
        {
            void* args[] = {
                &selectedMinMaxSurface, 
                &opts.worldMinY,
                &opts.worldMaxY,
                &chunkWorldSize,
                &minMaxWidth, &minMaxHeight,
                &gridX, &gridY, &gridZ,
                &cx_min, &cy_min, &cz_min,
                &cx_max, &cy_max, &cz_max,
                &m_isActiveBuf
            };
            CUDA_CHECK(cuLaunchKernel(m_analyzeMarkKernel,
                grid3d.x, grid3d.y, grid3d.z,
                block3d.x, block3d.y, block3d.z,
                0, stream, args, nullptr));
        }
        CUDA_CHECK(cuStreamSynchronize(stream));

        // --- analyze_expand_diagonal_kernel (3D version) ---
        {
            void* args[] = {
                &gridX, &gridY, &gridZ,
                &m_isActiveBuf
            };
            
            CUDA_CHECK(cuLaunchKernel(m_analyzeExpandKernel,
                grid3d.x, grid3d.y, grid3d.z,
                block3d.x, block3d.y, block3d.z,
                0, stream, args, nullptr));
        }
        CUDA_CHECK(cuStreamSynchronize(stream));

        // --- analyze_compact_kernel (3D version) ---
        {
            void* args[] = {
                &gridX, &gridY, &gridZ,
                &opts.worldMinX, &opts.worldMinY, &opts.worldMinZ,
                &chunkWorldSize,
                &opts.worldMaxY,  
                &opts.heightmapWidth, &opts.heightmapHeight,
                &cx_min, &cy_min, &cz_min,
                &m_isActiveBuf,
                &m_chunkCountBuf,
                &m_chunkListBuf,
                &m_maxChunks
            };
            CUDA_CHECK(cuLaunchKernel(m_analyzeCompactKernel,
                grid3d.x, grid3d.y, grid3d.z,
                block3d.x, block3d.y, block3d.z,
                0, stream, args, nullptr));
        }

        // Проверяем статус потока перед тем как идти дальше
        CUresult res = cuStreamSynchronize(stream);
        if (res != CUDA_SUCCESS) {
            CUDA_CHECK(res); // Прогоняем через макрос для красивого лога
            LOG_CRITICAL("Analyze phase failed during synchronization. Aborting.");
            mipmapResult.cleanup();
            if (onComplete) onComplete();
            return;
        }
        mipmapResult.cleanup();

        // -----------------------------------------------------------------------
        // 3. CPU читает chunkCount и список чанков
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 3: Reading extracted chunk list to CPU...");
        uint32_t chunkCount = 0;
        CUDA_CHECK(cuMemcpyDtoH(&chunkCount, m_chunkCountBuf, sizeof(uint32_t)));

        if (chunkCount == 0) {
            LOG_INFO("No active geometry found in heightmap. Voxelization aborted gracefully.");
            if (onComplete) onComplete();
            return;
        }

        if (chunkCount > m_svo->getMaxPages()) {
            LOG_ERROR("Active chunk count ({}) exceeds maximum SVO pages ({}).", chunkCount, m_svo->getMaxPages());
            if (onComplete) onComplete();
            return;
        }

        LOG_INFO("Active chunks to process: {}", chunkCount);

        std::vector<VoxelizeChunkParams> chunks(chunkCount);
        CUDA_CHECK(cuMemcpyDtoH(chunks.data(), m_chunkListBuf, chunkCount * sizeof(VoxelizeChunkParams)));

        // -----------------------------------------------------------------------
        // 4. Выделяем PageHandle для каждого чанка и заполняем outDensity
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 4: Requesting memory pages from SVO Manager...");
        for (auto& p : chunks) {
            PageHandle* page = m_svo->getPage(p.cx, p.cy, p.cz);
            if (!page)
                page = m_svo->allocPage(p.cx, p.cy, p.cz);

            if (page)
                p.outDensity = page->gpuData;
            else
                p.outDensity = 0; // OOM — пропускаем
        }

        // -----------------------------------------------------------------------
        // 5. Динамически строим CUgraph: N нод вокселизации + EmptyBarrier
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 5: Building and Executing dynamic CUgraph...");
        buildAndLaunchGraph(chunks, tex);

        // -----------------------------------------------------------------------
        // 6. Помечаем страницы как dirty
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 6: Updating dirty flags in SVO...");
        for (auto& p : chunks) {
            PageHandle* page = m_svo->getPage(p.cx, p.cy, p.cz);
            if (page) page->isDirty = true;
        }

        LOG_INFO("--- Voxelization successfully completed ---");
        if (onComplete) onComplete();
    }

    void Voxelizer::buildAndLaunchGraph(
        const std::vector<VoxelizeChunkParams>& chunks,
        CUtexObject                              tex)
    {
        CUstream stream = m_cuda->getAsyncStream();

        CUgraph graph = nullptr;
        CUDA_CHECK(cuGraphCreate(&graph, 0));

        // Создаём по одной ноде на чанк — все параллельны
        std::vector<CUgraphNode>               allVoxelNodes;
        std::vector<compute::VoxelizationNode> nodes(chunks.size());
        allVoxelNodes.reserve(chunks.size());

        for (size_t i = 0; i < chunks.size(); ++i) {
            auto& chunk = chunks[i];
            if (!chunk.outDensity) continue; // OOM — пропускаем

            nodes[i].setKernelDirect(m_voxelizeKernel);
            nodes[i].setHeightmapTexture(tex);

            CUgraphNode node = nodes[i].buildStandaloneNode(graph, {}, chunk);
            if (node) allVoxelNodes.push_back(node);
        }

        // EmptyBarrier — точка синхронизации для будущих графов компрессии.
        CUgraphNode barrierNode = nullptr;
        if (!allVoxelNodes.empty()) {
            CUDA_CHECK(cuGraphAddEmptyNode(&barrierNode, graph,
                allVoxelNodes.data(), allVoxelNodes.size()));
        }

        CUgraphExec execGraph = nullptr;
        CUresult res = cuGraphInstantiate(&execGraph, graph, 0);
        if (res != CUDA_SUCCESS) {
            CUDA_CHECK(res); // Логируем детали ошибки
            LOG_ERROR("cuGraphInstantiate failed. Cannot launch voxelization graph.");
        } else {
            CUDA_CHECK(cuGraphLaunch(execGraph, stream));
            CUDA_CHECK(cuStreamSynchronize(stream));
            CUDA_CHECK(cuGraphExecDestroy(execGraph));
        }

        CUDA_CHECK(cuGraphDestroy(graph));
    }

} // namespace compute::svo