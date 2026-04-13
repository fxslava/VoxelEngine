#include "compute/svo/voxelizer.h"
#include "compute/cuda/pyramidBuilder.h"
#include "compute/debug/dumpIntermediateBuffers.h"
#include "compute/cudaHelper.h" 
#include "core/dxHelper.h"
#include <thread>
#include <vector>
#include <fstream>
#include <memory>
#include <cuda.h>
#include <cmath>

namespace compute::svo {
    // ---------------------------------------------------------------------------
    // Internal structure to exchange ChunkParams between GPU and CPU.
    // Duplicates ChunkParams from voxelize.cu — without depending on the .cu file.
    // Must match VoxelizeChunkParams byte-for-byte.
    // ---------------------------------------------------------------------------
    static_assert(sizeof(VoxelizeChunkParams) == 16,
        "VoxelizeChunkParams layout mismatch — check voxelizeContracts.h");

    bool Voxelizer::initialize(CudaManager* cuda, SvoManager* svo, uint32_t maxChunks) {
        m_cuda      = cuda;
        m_svo       = svo;
        m_maxChunks = maxChunks;

        LOG_INFO("Initializing Voxelizer (maxChunks: {})", maxChunks);

        // 1. Warm up the kernel cache (loads .ptx files and caches CUfunctions)
        m_cuda->warmupCache({
            "shaders/voxelize.ptx|analyze_mark_kernel",
            "shaders/voxelize.ptx|analyze_expand_diagonal_kernel",
            "shaders/voxelize.ptx|analyze_compact_kernel",
            "shaders/voxelize.ptx|voxelize_chunk_kernel"
        });

        // Scratch buffers: isActive aligned to a multiple of 4 (for potential atomic ops)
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

        // Worker thread: must explicitly set the CUDA context
        CUDA_CHECK(cuCtxSetCurrent(m_cuda->getContext()));
        CUstream stream = m_cuda->getAsyncStream();

        // -----------------------------------------------------------------------
        // 0. Build conservative min/max mipmap pyramid from heightmap
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 0: Building combined Height/Curvature pyramid (Scale: 500.0)...");
        // Note: pyramidBuilder still expects a CUmodule, so we load it here from cache
        CUmodule pyramidModule = m_cuda->loadFatbin("shaders/pyramid.ptx");
        auto mipmapResult = buildPyramid(tex, opts.heightmapWidth - 1, opts.heightmapHeight - 1, pyramidModule, stream, cuda::PyramidType::CombinedHeightCurvature, 1000.0f);

        // -----------------------------------------------------------------------
        // 1. Calculate discrete 3D chunk grid
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 1: Calculating discrete 3D chunk grid...");
        
        // Size of one voxel in meters (along X and Z)
        float voxelSize = (opts.worldMaxX - opts.worldMinX) / (float)opts.heightmapWidth;
        
        // Total number of voxels that fit in the height of our world
        float worldHeight = opts.worldMaxY - opts.worldMinY;
        float maxVoxelY = worldHeight / voxelSize;

        // Grid dimensions in chunks (each chunk = 32x32x32 voxels)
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
        CUDA_CHECK(cuMemsetD8Async(m_isActiveBuf, 0, isActiveSizeBytes, stream));
        CUDA_CHECK(cuMemsetD32Async(m_chunkCountBuf, 0, 1, stream));

        DirectX::XMINT3 block3d(8, 8, 8);
        DirectX::XMINT3 grid3d((gridX + 7)/8, (gridY + 7)/8, (gridZ + 7)/8);

        uint32_t mipLevel = std::max(0u, std::min(5u, mipmapResult.numLevels - 1u));
        CUsurfObject selectedMinMaxSurface = mipmapResult.surfaces[mipLevel];
        uint32_t minMaxWidth = mipmapResult.widths[mipLevel];
        uint32_t minMaxHeight = mipmapResult.heights[mipLevel];

        // --- Mark Kernel ---
        m_cuda->launchKernel("shaders/voxelize.ptx|analyze_mark_kernel", 
            grid3d.x, grid3d.y, grid3d.z, block3d.x, block3d.y, block3d.z, stream,
            selectedMinMaxSurface, gridX, gridY, gridZ, minMaxWidth, minMaxHeight, maxVoxelY, m_isActiveBuf);
        
        // --- Compact Kernel ---
        m_cuda->launchKernel("shaders/voxelize.ptx|analyze_compact_kernel", 
            grid3d.x, grid3d.y, grid3d.z, block3d.x, block3d.y, block3d.z, stream,
            gridX, gridY, gridZ, m_isActiveBuf, m_chunkCountBuf, m_chunkListBuf, m_maxChunks);
        
        CUDA_CHECK(cuStreamSynchronize(stream));

        //cuda::dumpIsActiveToBMPSlices(m_isActiveBuf, gridX, gridY, gridZ, "slice");

        // -----------------------------------------------------------------------
        // 3. CPU reads active states and chunk list
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 3: Reading extracted chunk list to CPU...");

        uint32_t chunkCount = 0;
        CUDA_CHECK(cuMemcpyDtoH(&chunkCount, m_chunkCountBuf, sizeof(uint32_t)));

        if (chunkCount == 0) {
            LOG_INFO("No active geometry found in heightmap. Voxelization aborted gracefully.");
            mipmapResult.cleanup();
            if (onComplete) onComplete();
            return;
        }

        if (chunkCount > m_svo->getMaxPages()) {
            LOG_ERROR("Active chunk count ({}) exceeds maximum SVO pages ({}).", chunkCount, m_svo->getMaxPages());
            mipmapResult.cleanup();
            if (onComplete) onComplete();
            return;
        }

        LOG_INFO("Active chunks to process: {}", chunkCount);

        std::vector<VoxelizeChunkParams> chunks(chunkCount);
        CUDA_CHECK(cuMemcpyDtoH(chunks.data(), m_chunkListBuf, chunkCount * sizeof(VoxelizeChunkParams)));

        std::vector<uint8_t> hostIsActive(totalChunks);
        CUDA_CHECK(cuMemcpyDtoH(hostIsActive.data(), m_isActiveBuf, totalChunks * sizeof(uint8_t)));

        // -----------------------------------------------------------------------
        // 4. Update SVO Manager (Allocate Surface & Mark Solid)
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 4: Updating SVO Page Table...");
        
        // 4.1. Размечаем монолиты (Тратит 0 байт VRAM!)
        for (uint32_t cy = 0; cy < gridY; ++cy) {
            for (uint32_t cz = 0; cz < gridZ; ++cz) {
                for (uint32_t cx = 0; cx < gridX; ++cx) {
                    uint32_t idx = (cy * gridX * gridZ) + (cz * gridX) + cx;
                    if (hostIsActive[idx] == 2) m_svo->markPageSolid(cx, cy, cz);
					if (hostIsActive[idx] == 3) m_svo->markPageFallback(cx, cy, cz);
                }
            }
        }

        // 4.2. Выделяем реальную память под пограничные чанки
        for (auto& p : chunks) {
            PageHandle* page = m_svo->getPage(p.cx, p.cy, p.cz);
            if (!page) page = m_svo->allocPage(p.cx, p.cy, p.cz);

            if (page) {
                p.outDensity = page->gpuData;
                page->isDirty = true;
            } else {
                p.outDensity = 0; // OOM
            }
        }

        // -----------------------------------------------------------------------
        // 5. Upload the updated list back to the GPU
        // -----------------------------------------------------------------------
        m_svo->flushTableToGPU(stream);
        CUDA_CHECK(cuMemcpyHtoDAsync(m_chunkListBuf, chunks.data(), chunkCount * sizeof(VoxelizeChunkParams), stream));

        // -----------------------------------------------------------------------
        // 6. Launch voxelization with a SINGLE kernel call!
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 5: Launching massively parallel voxelization kernel...");
        
        // gridX = chunkCount (each block handles one chunk)
        // blockX = 32, blockY = 32 (each thread handles one column in the chunk)
        m_cuda->launchKernel("shaders/voxelize.ptx|voxelize_chunk_kernel", 
            chunkCount, 1, 1,    // Grid
            32, 32, 1,           // Block
            stream,              // Stream
            tex, opts.heightmapWidth, opts.heightmapHeight, maxVoxelY, 
            m_chunkListBuf, chunkCount
        );

        CUDA_CHECK(cuStreamSynchronize(stream));

		// Выведет карту мира на высоте 1120 вокселей (верхушки гор)
    	//cuda::dumpVoxelLayerToBMP(m_svo, 1120, "world_layer_1120.bmp");
        
        // Cleanup intermediate resources
        mipmapResult.cleanup();

        LOG_INFO("--- Voxelization successfully completed ---");
        if (onComplete) onComplete();
    }
} // namespace compute::svo