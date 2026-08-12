#include "compute/svo/voxelizer.h"
#include "compute/cuda/pyramidBuilder.h"
#include "compute/debug/dumpIntermediateBuffers.h"
#include "compute/cudaHelper.h" 
#include "rhi/dxHelper.h"
#include <thread>
#include <vector>
#include <fstream>
#include <memory>
#include <cuda.h>
#include <cmath>
#include <algorithm>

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
            "shaders/voxelize.ptx|analyze_compact_kernel",
            "shaders/voxelize.ptx|voxelize_chunk_kernel",
            "shaders/svo.ptx|generate_brick_mip_kernel"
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

    bool Voxelizer::rebuildChunksFromHeightmap(CUdeviceptr dChunkList, uint32_t chunkCount, CUstream stream) {
        if (!m_terrainSource.valid || chunkCount == 0) return false;

        // Identical launch shape to the bulk path in voxelizeHeightmapSync: one
        // block per chunk, a 32x32 thread sheet walking the column in y.
        m_cuda->launchKernel("shaders/voxelize.ptx|voxelize_chunk_kernel",
            chunkCount, 1, 1,
            32, 32, 1,
            stream,
            m_terrainSource.tex,
            m_terrainSource.width, m_terrainSource.height,
            m_terrainSource.maxVoxelY,
            dChunkList, chunkCount,
            m_svo->getVoxelPool(0)
        );

        return true;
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
        auto mipmapResult = buildPyramid(tex, opts.heightmapWidth - 1, opts.heightmapHeight - 1, pyramidModule, stream, cuda::PyramidType::CombinedHeightCurvature, 500.0f); // disable voxelization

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

        // Clamp to the SVO page table: chunks beyond it can never be rendered
        // (the page table lookup won't see them); allocating them leaks the pool.
        const uint32_t svoGridX = m_svo->getGridX(), svoGridY = m_svo->getGridY(), svoGridZ = m_svo->getGridZ();
        if (gridX > svoGridX || gridY > svoGridY || gridZ > svoGridZ) {
            LOG_WARN("Voxelizer grid {}x{}x{} exceeds SVO page table {}x{}x{} — clamping edge chunks.",
                     gridX, gridY, gridZ, svoGridX, svoGridY, svoGridZ);
            gridX = std::min(gridX, svoGridX);
            gridY = std::min(gridY, svoGridY);
            gridZ = std::min(gridZ, svoGridZ);
        }

        uint32_t totalChunks = gridX * gridY * gridZ;
        LOG_INFO("Discrete Grid: {}x{}x{} (Total: {}). MaxVoxelY: {:.1f}", gridX, gridY, gridZ, totalChunks, maxVoxelY);

        // Record the source before the early-outs below: a later per-chunk
        // rebuild needs these numbers even if this particular run bails out.
        m_terrainSource.tex       = tex;
        m_terrainSource.width     = opts.heightmapWidth;
        m_terrainSource.height    = opts.heightmapHeight;
        m_terrainSource.maxVoxelY = maxVoxelY;
        m_terrainSource.valid     = true;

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
        
        for (uint32_t cy = 0; cy < gridY; ++cy) {
            for (uint32_t cz = 0; cz < gridZ; ++cz) {
                for (uint32_t cx = 0; cx < gridX; ++cx) {
                    uint32_t idx = (cy * gridX * gridZ) + (cz * gridX) + cx;
                    if (hostIsActive[idx] == 2) m_svo->markPageSolid(cx, cy, cz);
					if (hostIsActive[idx] == 3) m_svo->markPageFallback(cx, cy, cz);
                }
            }
        }

        for (auto& p : chunks) {
            PageHandle* page = m_svo->getPage(p.cx, p.cy, p.cz);
            if (!page) page = m_svo->allocPage(p.cx, p.cy, p.cz);

            if (page) {
                p.pageIndex = page->pageIndex; // CHANGED: store the index
                page->isDirty = true;
            } else {
                p.pageIndex = 0xFFFFFFFF; // Allocation failure
            }
        }

        m_svo->flushTableToGPU(stream);
        CUDA_CHECK(cuMemcpyHtoDAsync(m_chunkListBuf, chunks.data(), chunkCount * sizeof(VoxelizeChunkParams), stream));

        // -----------------------------------------------------------------------
        // 5. Launch voxelization (LOD 0)
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 5: Voxelizing LOD 0 (32x32x32)...");
        
        m_cuda->launchKernel("shaders/voxelize.ptx|voxelize_chunk_kernel", 
            chunkCount, 1, 1,    
            32, 32, 1,           
            stream,              
            tex, opts.heightmapWidth, opts.heightmapHeight, maxVoxelY, 
            m_chunkListBuf, chunkCount,
            m_svo->getVoxelPool(0) // ADDED: pass the LOD 0 pool
        );

        // -----------------------------------------------------------------------
        // 6. Generate Brick-level MIPs
        // -----------------------------------------------------------------------
        LOG_INFO("Stage 6: Generating Brick-level MIPs...");
        
        // LOD 0 -> LOD 1 (16x16x16)
        // Block grid: chunkCount. Block size: 16x16x4 = 1024 threads (CUDA maximum)
        // Since 16*16*16 = 4096 threads won't fit in a block,
        // the kernel in svo.cu uses a 3D size (16x16x16) - do we launch it as 16x16x16?
        // No, the block limit is 1024. Launch a 16x16x1 block with an inner loop, or an 8x8x8 block.
        // The kernel in svo.cu is written for a 3D thread grid: lx = threadIdx.x, ly = threadIdx.y, lz = threadIdx.z
        
        // For LOD 1 (target size 16): launch a 16x8x8 block = 1024 threads
        m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            chunkCount, 1, 1,
            16, 8, 8, // 1024 threads
            stream,
            m_chunkListBuf, chunkCount,
            m_svo->getVoxelPool(0), m_svo->getVoxelPool(1), 16u
        );

        // LOD 1 -> LOD 2 (8x8x8)
        // For LOD 2 (target size 8): launch an 8x8x8 block = 512 threads
        m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            chunkCount, 1, 1,
            8, 8, 8, // 512 threads
            stream,
            m_chunkListBuf, chunkCount,
            m_svo->getVoxelPool(1), m_svo->getVoxelPool(2), 8u
        );

        CUDA_CHECK(cuStreamSynchronize(stream));

		// Prints the world map at voxel height 1120 (mountain tops)
    	//cuda::dumpVoxelLayerToBMP(m_svo, 1120, "world_layer_LOD0.bmp");
        //cuda::dumpVoxelLayerToBMP(m_svo, 560, "world_layer_LOD1.bmp", 1);
        //cuda::dumpVoxelLayerToBMP(m_svo, 280, "world_layer_LOD3.bmp", 2);
        
        // Cleanup intermediate resources
        mipmapResult.cleanup();

        LOG_INFO("--- Voxelization successfully completed ---");
        if (onComplete) onComplete();
    }
} // namespace compute::svo