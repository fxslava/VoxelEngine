#include "compute/svo/svoManager.h"
#include "compute/svo/meshBuilder.h"
#include "core/logger.h"

namespace compute::svo {

    SvoManager::SvoManager() = default;
    SvoManager::~SvoManager()
    {
	    LOG_INFO("SVO Manager destroyed");
    }

    bool SvoManager::initialize(CudaManager* cuda, uint32_t maxPages, const SvoWorldConfig& config) {
        m_cuda = cuda;
        m_config = config;
        m_maxPages = maxPages;
        m_nextFreePageIndex = 0; // Start from index zero
        m_gridX = config.gridX; m_gridY = config.gridY; m_gridZ = config.gridZ;
        m_tableSizeBytes = (size_t)m_gridX * m_gridY * m_gridZ * sizeof(uint32_t);

        m_cuda->warmupCache({ "shaders/svo.ptx|update_page_table_kernel" });

        // 1. Allocate voxel pools for every LOD level
        for (uint32_t i = 0; i < SVO_MAX_LODS; ++i) {
            m_lodCapacities[i] = (size_t)m_maxPages * getLodPageBytes(i);
            CUDA_CHECK(cuMemAlloc(&m_lodPools[i], m_lodCapacities[i]));
            CUDA_CHECK(cuMemsetD8(m_lodPools[i], 0, m_lodCapacities[i]));
        }

        // 2. Page table (ONE shared across all LODs)
        CUDA_CHECK(cuMemAlloc(&m_devicePageTable, m_tableSizeBytes));
        CUDA_CHECK(cuMemsetD32(m_devicePageTable, 0xFFFFFFFF, m_tableSizeBytes / sizeof(uint32_t)));

        // 3. Page table (CPU shadow copy)
        CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_hostPageTable), m_tableSizeBytes));
        std::fill_n(m_hostPageTable, m_gridX * m_gridY * m_gridZ, 0xFFFFFFFF);

        // 4. Command queue
        CUDA_CHECK(cuMemAlloc(&m_deviceUpdateQueue, m_maxUpdates * sizeof(PageUpdateCmd)));
        m_updateQueue.reserve(m_maxUpdates);

        LOG_INFO("[SvoManager] Initialized with Grid {}x{}x{} (Table Size: {:.2f} MB)", 
                 m_gridX, m_gridY, m_gridZ, m_tableSizeBytes / (1024.0 * 1024.0));
        return true;
    }

    void SvoManager::destroy() {
        for (uint32_t i = 0; i < SVO_MAX_LODS; ++i) {
            if (m_lodPools[i]) { cuMemFree(m_lodPools[i]); m_lodPools[i] = 0; }
        }
        if (m_devicePageTable)   { cuMemFree(m_devicePageTable);   m_devicePageTable = 0; }
        if (m_hostPageTable)     { cuMemFreeHost(m_hostPageTable); m_hostPageTable = nullptr; }
        if (m_deviceUpdateQueue) { cuMemFree(m_deviceUpdateQueue); m_deviceUpdateQueue = 0; }
        
        m_nextFreePageIndex = 0;
        m_pages.clear();
        m_freePages.clear();
    }

    PageHandle* SvoManager::allocPage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);

        uint64_t key = encodeKey(cx, cy, cz);

        auto it = m_pages.find(key);
        if (it != m_pages.end())
            return &it->second;

        // Don't allocate chunks outside the page table: such a page could never be found
        // during lookup — an invisible pool leak (see the 129-vs-128 voxelizer grid).
        if (cx < 0 || cx >= (int)m_gridX || cy < 0 || cy >= (int)m_gridY || cz < 0 || cz >= (int)m_gridZ) {
            LOG_WARN("[SvoManager] allocPage rejected: chunk ({}, {}, {}) is outside page table grid {}x{}x{}",
                     cx, cy, cz, m_gridX, m_gridY, m_gridZ);
            return nullptr;
        }

        // Reuse before growing. Without the free list this was a pure bump
        // allocator and a long editing session exhausted the pool with pages
        // whose chunks had been empty for minutes.
        uint32_t pageIndex;
        if (!m_freePages.empty()) {
            pageIndex = m_freePages.back();
            m_freePages.pop_back();
        } else if (m_nextFreePageIndex < m_maxPages) {
            pageIndex = m_nextFreePageIndex++;
        } else {
            LOG_ERROR("[SvoManager] Out of pool memory at chunk ({}, {}, {}): all {} pages are in use",
                      cx, cy, cz, m_maxPages);
            return nullptr;
        }

        // Asynchronously clear this page's memory in ALL LOD pools
        for (uint32_t i = 0; i < SVO_MAX_LODS; ++i) {
            CUdeviceptr ptr = m_lodPools[i] + (size_t)pageIndex * getLodPageBytes(i);
            cuMemsetD8Async(ptr, 0, getLodPageBytes(i), m_cuda->getAsyncStream());
        }

        PageHandle page{};
        page.pageIndex = pageIndex; // Store only the index
        page.cx = cx; page.cy = cy; page.cz = cz;
        page.isDirty = false;

        auto [ins, ok] = m_pages.emplace(key, page);

        // --- Hybrid update ---
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            
            m_hostPageTable[macroIdx] = pageIndex;
            ++m_tableVersion;

            if (m_updateQueue.size() < m_maxUpdates) {
                m_updateQueue.push_back({ macroIdx, pageIndex });
            }
        }

        return &ins->second;
    }

    void SvoManager::flushTableToGPU(CUstream stream) {
        std::lock_guard<std::mutex> lk(m_mutex);
        if (m_tableSizeBytes == 0) return;
        CUDA_CHECK(cuMemcpyHtoDAsync(m_devicePageTable, m_hostPageTable, m_tableSizeBytes, stream));
        m_updateQueue.clear(); 
    }

    void SvoManager::flushUpdatesToGPU(CUstream stream) {
        std::lock_guard<std::mutex> lk(m_mutex);
        uint32_t count = static_cast<uint32_t>(m_updateQueue.size());
        
        if (count == 0) return;

        size_t bytes = count * sizeof(PageUpdateCmd);
        CUDA_CHECK(cuMemcpyHtoDAsync(m_deviceUpdateQueue, m_updateQueue.data(), bytes, stream));

        uint32_t gridX = (count + 255) / 256;
        m_cuda->launchKernel(
            "shaders/svo.ptx|update_page_table_kernel",
            gridX, 1, 1,  256, 1, 1,  stream,
            m_devicePageTable, m_deviceUpdateQueue, count
        );

        m_updateQueue.clear();
    }

    PageHandle* SvoManager::getPage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);
        auto it = m_pages.find(encodeKey(cx, cy, cz));
        return (it != m_pages.end()) ? &it->second : nullptr;
    }

    bool SvoManager::freePage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);

        const uint64_t key = encodeKey(cx, cy, cz);
        auto it = m_pages.find(key);
        if (it == m_pages.end()) return false;

        const uint32_t pageIndex = it->second.pageIndex;
        m_pages.erase(it);
        m_freePages.push_back(pageIndex);

        // The page's memory is NOT cleared here. allocPage() zeroes every page
        // it hands out, in all three LOD pools, so a reused index arrives clean
        // either way -- and doing it there rather than here means the cost is
        // paid by the chunk that is about to be written rather than added to the
        // edit that happened to empty a chunk.
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            const uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            m_hostPageTable[macroIdx] = SVO_PAGE_EMPTY;
            ++m_tableVersion;

            if (m_updateQueue.size() < m_maxUpdates) {
                m_updateQueue.push_back({ macroIdx, SVO_PAGE_EMPTY });
            }
        }

        return true;
    }

    uint32_t SvoManager::retirePage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);

        const uint64_t key = encodeKey(cx, cy, cz);
        auto it = m_pages.find(key);
        if (it == m_pages.end()) return UINT32_MAX;

        const uint32_t pageIndex = it->second.pageIndex;
        m_pages.erase(it);

        // Note what is NOT here: m_freePages.push_back(). The index is orphaned
        // on purpose -- the caller holds it until nothing in flight can still be
        // reading it, then hands it back through releasePageIndex().
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            const uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            m_hostPageTable[macroIdx] = SVO_PAGE_EMPTY;
            ++m_tableVersion;

            if (m_updateQueue.size() < m_maxUpdates) {
                m_updateQueue.push_back({ macroIdx, SVO_PAGE_EMPTY });
            }
        }

        return pageIndex;
    }

    void SvoManager::releasePageIndex(uint32_t pageIndex) {
        std::lock_guard<std::mutex> lk(m_mutex);

        // A clearAll() between the retire and the release rewinds the allocator,
        // and an index handed back into a free list that has already been
        // emptied would be given out twice.
        if (pageIndex >= m_nextFreePageIndex) return;

        m_freePages.push_back(pageIndex);
    }

    uint32_t SvoManager::pagesInUse() const {
        std::lock_guard<std::mutex> lk(m_mutex);
        return m_nextFreePageIndex - static_cast<uint32_t>(m_freePages.size());
    }

    bool SvoManager::pageExists(int32_t cx, int32_t cy, int32_t cz) const {
        std::lock_guard<std::mutex> lk(m_mutex);
        return m_pages.count(encodeKey(cx, cy, cz)) != 0;
    }

    uint32_t SvoManager::pageCount() const {
        std::lock_guard<std::mutex> lk(m_mutex);
        return static_cast<uint32_t>(m_pages.size());
    }

    void SvoManager::clearPage(uint32_t pageIndex, uint32_t lod, CUstream stream) const {
        if (lod >= SVO_MAX_LODS || !m_lodPools[lod]) return;

        // A page-table STATE (0xFFFFFFFE and friends) arriving here as an index
        // would land the memset gigabytes past the pool. The states are all near
        // UINT32_MAX and m_maxPages is in the thousands, so this rejects them
        // along with any genuine overflow.
        if (pageIndex >= m_maxPages) {
            LOG_WARN("[SvoManager] clearPage rejected: page index {} is outside the pool of {}",
                     pageIndex, m_maxPages);
            return;
        }

        const size_t bytes = getLodPageBytes(lod);
        CUDA_CHECK(cuMemsetD8Async(m_lodPools[lod] + (size_t)pageIndex * bytes, 0, bytes, stream));
    }

    void SvoManager::clearAll(CUstream stream) {
        std::lock_guard<std::mutex> lk(m_mutex);

        // 1. The density itself. Whole pools rather than the pages that happen to
        //    be live: a page freed by a previous clearAll and handed out again by
        //    allocPage() is zeroed on allocation anyway, but a page that was
        //    never in m_pages -- one leaked by an earlier failure -- would keep
        //    its density and reappear the moment its index was reused.
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (m_lodPools[lod]) {
                CUDA_CHECK(cuMemsetD8Async(m_lodPools[lod], 0, m_lodCapacities[lod], stream));
            }
        }

        // 2. The indirection. Both copies, and the device one directly rather
        //    than through the update queue: the queue is a delta and there is no
        //    delta that expresses "all of it".
        if (m_devicePageTable && m_tableSizeBytes) {
            CUDA_CHECK(cuMemsetD32Async(m_devicePageTable, SVO_PAGE_EMPTY,
                                        m_tableSizeBytes / sizeof(uint32_t), stream));
        }
        if (m_hostPageTable) {
            std::fill_n(m_hostPageTable, (size_t)m_gridX * m_gridY * m_gridZ, SVO_PAGE_EMPTY);
        }

        // 3. Queued updates describe pages that no longer exist. Flushing them
        //    after this would write live indices back into a table that has just
        //    been emptied -- the exact ghost this function exists to remove.
        m_updateQueue.clear();

        // 4. Reclaim the pool. This is the only place m_nextFreePageIndex ever
        //    goes down.
        m_pages.clear();
        m_freePages.clear();
        m_nextFreePageIndex = 0;

        // Consumers cache work derived from the table's topology against this,
        // and the topology has just changed as much as it can.
        ++m_tableVersion;

        LOG_INFO("[SvoManager] Voxel storage cleared: {} LOD pools zeroed, page table reset to EMPTY, "
                 "page pool rewound to 0 of {}.", SVO_MAX_LODS, m_maxPages);
    }

    void SvoManager::markPageSolid(int32_t cx, int32_t cy, int32_t cz) const {
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            m_hostPageTable[macroIdx] = SVO_PAGE_SOLID;
            ++m_tableVersion;
        }
    }

    void SvoManager::markPageFallback(int32_t cx, int32_t cy, int32_t cz) const {
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            m_hostPageTable[macroIdx] = SVO_PAGE_FALLBACK;
            ++m_tableVersion;
        }
    }

    // ===========================================================================
    // Global Terrain Canvas (Fallback System)
    // ===========================================================================

    void SvoManager::setGlobalFallback(CUtexObject texObject, CUsurfObject surfObject, uint32_t srvIdx, float heightScale) {
    std::lock_guard<std::mutex> lk(m_mutex);
    
    // If the old surface was created by us it should be cleaned up (in our case the Scene owns that)
    m_globalTexture = texObject;
    m_globalSurface = surfObject;
    m_globalSrvIdx = srvIdx;
    m_globalHeightScale = heightScale;
    
    LOG_INFO("[SvoManager] Global terrain resources mapped (SRV: {}, Scale: {}, Surface: {})", 
             srvIdx, heightScale, (void*)surfObject);
}

    bool SvoManager::initGlobalCanvas(renderer::renderTargetManager* /*rtManager*/, uint32_t /*resolution*/) {
        // Groundwork for the future:
        // 1. Create a DX12 texture via rtManager (R32_FLOAT format, UAV flag)
        // 2. Import it via m_cuda->importDx12Surface(...)
        // 3. Store m_globalSurface, m_globalTexture and m_globalSrvIdx
        
        LOG_WARN("[SvoManager] initGlobalCanvas is not fully implemented yet.");
        return false;
    }

    void SvoManager::bakeHeightmap(CUtexObject localHeightmap, const DirectX::XMFLOAT3& localMin, const DirectX::XMFLOAT3& localMax, CUstream stream) {
        if (!m_globalSurface) {
            LOG_ERROR("[SvoManager] Cannot bake heightmap: Global Canvas Surface is not initialized!");
            return;
        }

        // The resolution will come from m_globalHeightmap's properties in the future
        uint32_t canvasRes = 8192; 
        
        uint32_t blockX = 16;
        uint32_t blockY = 16;
        uint32_t gridX = (canvasRes + blockX - 1) / blockX;
        uint32_t gridY = (canvasRes + blockY - 1) / blockY;

        m_cuda->launchKernel(
            "shaders/svo.ptx|bake_local_to_global_kernel",
            gridX, gridY, 1,  blockX, blockY, 1,  stream,
            m_globalSurface, 
            localHeightmap,
            m_config.getSizeX(), m_config.getSizeZ(), // globalWorldSizeX, globalWorldSizeZ
            localMin.x, localMin.z,                   // localMinX, localMinZ
            localMax.x, localMax.z,                   // localMaxX, localMaxZ
            canvasRes
        );

        LOG_INFO("[SvoManager] Dispatched heightmap bake to Global Canvas.");
    }

} // namespace compute::svo