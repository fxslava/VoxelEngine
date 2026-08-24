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
    static_assert(sizeof(VoxelizeChunkParams) == 16,
        "VoxelizeChunkParams layout mismatch — check voxelizeContracts.h");

    bool Voxelizer::initialize(CudaManager* cuda, SvoManager* svo, uint32_t maxChunks) {
        m_cuda      = cuda;
        m_svo       = svo;
        m_maxChunks = maxChunks;

        LOG_INFO("Initializing Voxelizer (maxChunks: {})", maxChunks);

        m_cuda->warmupCache({
            "shaders/voxelize.ptx|analyze_mark_kernel",
            "shaders/voxelize.ptx|analyze_compact_kernel",
            "shaders/voxelize.ptx|voxelize_chunk_kernel",
            "shaders/svo.ptx|generate_brick_mip_kernel"
        });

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
        // Heightmaps are forbidden engine-wide. This is the last path by which one could
        // still become voxels -- the .r32 import -- and it refuses for the same reason the
        // TerrainCanvas does: a heightfield has no CPU-side bound, so a world holding one
        // cannot be culled against its AST, and the vista's sparse rule stops being exact.
        (void)tex;
        (void)opts;
        LOG_WARN("[Voxelizer] Refused a heightmap: the engine builds terrain from the CSG "
                 "tree alone. See ARCHITECTURE_ROADMAP.md, \"the heightmap purge\".");
        if (onComplete) onComplete();
        return;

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

        CUDA_CHECK(cuCtxSetCurrent(m_cuda->getContext()));
        CUstream stream = m_cuda->getAsyncStream();

        LOG_INFO("Stage 0: Building combined Height/Curvature pyramid (Scale: 500.0)...");

        CUmodule pyramidModule = m_cuda->loadFatbin("shaders/pyramid.ptx");
        auto mipmapResult = buildPyramid(tex, opts.heightmapWidth - 1, opts.heightmapHeight - 1, pyramidModule, stream, cuda::PyramidType::CombinedHeightCurvature, 500.0f);

        LOG_INFO("Stage 1: Calculating discrete 3D chunk grid...");

        float voxelSize = (opts.worldMaxX - opts.worldMinX) / (float)opts.heightmapWidth;

        float worldHeight = opts.worldMaxY - opts.worldMinY;
        float maxVoxelY = worldHeight / voxelSize;

        uint32_t gridX = (opts.heightmapWidth + 31) / 32;
        uint32_t gridZ = (opts.heightmapHeight + 31) / 32;
        uint32_t gridY = (uint32_t)ceilf(maxVoxelY / 32.0f);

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

        m_cuda->launchKernel("shaders/voxelize.ptx|analyze_mark_kernel",
            grid3d.x, grid3d.y, grid3d.z, block3d.x, block3d.y, block3d.z, stream,
            selectedMinMaxSurface, gridX, gridY, gridZ, minMaxWidth, minMaxHeight, maxVoxelY, m_isActiveBuf);

        m_cuda->launchKernel("shaders/voxelize.ptx|analyze_compact_kernel",
            grid3d.x, grid3d.y, grid3d.z, block3d.x, block3d.y, block3d.z, stream,
            gridX, gridY, gridZ, m_isActiveBuf, m_chunkCountBuf, m_chunkListBuf, m_maxChunks);

        CUDA_CHECK(cuStreamSynchronize(stream));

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
                p.pageIndex = page->pageIndex;
                page->isDirty = true;
            } else {
                p.pageIndex = 0xFFFFFFFF;
            }
        }

        m_svo->flushTableToGPU(stream);
        CUDA_CHECK(cuMemcpyHtoDAsync(m_chunkListBuf, chunks.data(), chunkCount * sizeof(VoxelizeChunkParams), stream));

        LOG_INFO("Stage 5: Voxelizing LOD 0 (32x32x32)...");

        m_cuda->launchKernel("shaders/voxelize.ptx|voxelize_chunk_kernel",
            chunkCount, 1, 1,
            32, 32, 1,
            stream,
            tex, opts.heightmapWidth, opts.heightmapHeight, maxVoxelY,
            m_chunkListBuf, chunkCount,
            m_svo->getVoxelPool(0)
        );

        LOG_INFO("Stage 6: Generating Brick-level MIPs...");

        m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            chunkCount, 1, 1,
            16, 8, 8,
            stream,
            m_chunkListBuf, chunkCount,
            m_svo->getVoxelPool(0), m_svo->getVoxelPool(1), 16u
        );

        m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            chunkCount, 1, 1,
            8, 8, 8,
            stream,
            m_chunkListBuf, chunkCount,
            m_svo->getVoxelPool(1), m_svo->getVoxelPool(2), 8u
        );

        CUDA_CHECK(cuStreamSynchronize(stream));

        mipmapResult.cleanup();

        LOG_INFO("--- Voxelization successfully completed ---");
        if (onComplete) onComplete();
    }
}
