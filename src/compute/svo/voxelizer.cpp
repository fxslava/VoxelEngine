#include "compute/svo/voxelizer.h"
#include "compute/cuda/pyramidBuilder.h"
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
    static_assert(sizeof(VoxelizeChunkParams) == 16,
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
        // 1. Calculate 3D chunk grid based purely on voxel/texel sizes
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 1: Calculating discrete 3D chunk grid...");
        
        // Размер одного вокселя в метрах (по X и Z)
        float voxelSize = (opts.worldMaxX - opts.worldMinX) / (float)opts.heightmapWidth;
        
        // Сколько всего вокселей поместится в высоту нашего мира
        float worldHeight = opts.worldMaxY - opts.worldMinY;
        float maxVoxelY = worldHeight / voxelSize;

        // Размеры сетки в чанках (каждый чанк = 32x32x32 вокселя)
        uint32_t gridX = (opts.heightmapWidth + 31) / 32;
        uint32_t gridZ = (opts.heightmapHeight + 31) / 32;
        uint32_t gridY = (uint32_t)ceilf(maxVoxelY / 32.0f);

        uint32_t totalChunks = gridX * gridY * gridZ;
        LOG_INFO("Discrete Grid: {}x{}x{} (Total: {}). MaxVoxelY: {:.1f}", gridX, gridY, gridZ, totalChunks, maxVoxelY);

        if (totalChunks > m_maxChunks) {
            LOG_CRITICAL("OOM! totalChunks ({}) exceeds maxChunks ({}).", totalChunks, m_maxChunks);
            mipmapResult.cleanup();
            if (onComplete) onComplete();
            return;
        }

        // -----------------------------------------------------------------------
        // 2. Analyze phase
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 2: Launching Analyze phase (Mark, Expand, Compact)...");

        size_t isActiveSizeBytes = ((size_t)totalChunks + 3u) & ~3u;
        CUDA_CHECK(cuMemsetD8(m_isActiveBuf, 0, isActiveSizeBytes));
        CUDA_CHECK(cuMemsetD32(m_chunkCountBuf, 0, 1));

        DirectX::XMINT3 block3d(8, 8, 8);
        DirectX::XMINT3 grid3d((gridX + 7)/8, (gridY + 7)/8, (gridZ + 7)/8);

        uint32_t mipLevel = std::max(0u, std::min(5u, mipmapResult.numLevels - 1u));
        CUsurfObject selectedMinMaxSurface = mipmapResult.surfaces[mipLevel];
        uint32_t minMaxWidth = mipmapResult.widths[mipLevel];
        uint32_t minMaxHeight = mipmapResult.heights[mipLevel];

        // --- Mark Kernel ---
        m_cuda->launchKernel(m_analyzeMarkKernel, 
            grid3d.x, grid3d.y, grid3d.z, block3d.x, block3d.y, block3d.z, stream,
            selectedMinMaxSurface, gridX, gridY, gridZ, minMaxWidth, minMaxHeight, maxVoxelY, m_isActiveBuf);
        
        CUDA_CHECK(cuStreamSynchronize(stream));

        // --- Expand Kernel ---
        m_cuda->launchKernel(m_analyzeExpandKernel, 
            grid3d.x, grid3d.y, grid3d.z, block3d.x, block3d.y, block3d.z, stream,
            gridX, gridY, gridZ, m_isActiveBuf);
        
        CUDA_CHECK(cuStreamSynchronize(stream));

        // --- Compact Kernel ---
        m_cuda->launchKernel(m_analyzeCompactKernel, 
            grid3d.x, grid3d.y, grid3d.z, block3d.x, block3d.y, block3d.z, stream,
            gridX, gridY, gridZ, m_isActiveBuf, m_chunkCountBuf, m_chunkListBuf, m_maxChunks);
        
        CUDA_CHECK(cuStreamSynchronize(stream));

        cuda::dumpIsActiveToBMPSlices(m_isActiveBuf, gridX, gridY, gridZ, "slize");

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
        // 4. Выделяем PageHandle для каждого чанка и заполняем outDensity на CPU
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 4: Requesting memory pages from SVO Manager...");
        for (auto& p : chunks) {
            PageHandle* page = m_svo->getPage(p.cx, p.cy, p.cz);
            if (!page) page = m_svo->allocPage(p.cx, p.cy, p.cz);

            if (page) {
                p.outDensity = page->gpuData;
                page->isDirty = true; // Сразу помечаем как dirty
            } else {
                p.outDensity = 0; // OOM
            }
        }

        // -----------------------------------------------------------------------
        // 5. Загружаем обновленный список обратно в GPU
        // -----------------------------------------------------------------------
        CUDA_CHECK(cuMemcpyHtoDAsync(m_chunkListBuf, chunks.data(), chunkCount * sizeof(VoxelizeChunkParams), stream));

        // -----------------------------------------------------------------------
        // 6. Запускаем вокселизацию ОДНИМ вызовом ядра!
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 5: Launching massively parallel voxelization kernel...");
        
        // gridX = chunkCount (каждый блок берет один чанк)
        // blockX = 32, blockY = 32 (каждый поток берет одну колонку в чанке)
        m_cuda->launchKernel(m_voxelizeKernel, 
            chunkCount, 1, 1,    // Grid
            32, 32, 1,           // Block
            stream,              // Stream
            tex, opts.heightmapWidth, opts.heightmapHeight, maxVoxelY, 
            m_chunkListBuf, chunkCount
        );

        CUDA_CHECK(cuStreamSynchronize(stream));
        
        LOG_INFO("--- Voxelization successfully completed ---");
        if (onComplete) onComplete();
    }
} // namespace compute::svo