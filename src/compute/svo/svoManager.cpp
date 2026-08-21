#include "compute/svo/svoManager.h"
#include "compute/memory/unifiedPagePool.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/terrainCanvas.h"
#include "compute/svo/terrainFootprint.h"
#include "core/logger.h"

#include <algorithm>
#include <cmath>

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

        // Pure arithmetic over the chunk grid, so it is free and unconditional:
        // samplingFor() can then answer for a dormant cascade without a branch
        // per field. See initializeCoarseCascade() for the part that costs VRAM.
        computeCoarseGrids();

        // 1. Allocate the LEGACY per-chunk mip pools. Three, not SVO_MAX_LODS:
        //    a deep cascade's page lives in its own coarse pool and is brought
        //    up by initializeCoarseCascade() on demand.
        // ── THE ONE DENSITY ALLOCATION ──────────────────────────────────────
        //
        // LOD0 and every coarse cascade now draw 32 KiB pages from a single
        // region instead of from twelve independently sized ones. m_lodPools[0]
        // and m_coarsePool[lod] become cached copies of its base, which is what
        // keeps every `base + index * 32768` call site correct without an edit.
        m_unifiedPool = std::make_unique<memory::UnifiedPagePool>();

        const uint32_t unifiedPages = m_maxPages + m_config.coarseReservePages;
        if (!m_unifiedPool->initialize(unifiedPages)) {
            LOG_ERROR("[SvoManager] the unified page pool ({} pages) could not be allocated.",
                      unifiedPages);
            return false;
        }

        // LOD0 CLAIMS ITS BLOCK FIRST. See m_lod0Reserve: a LOD0 page index also
        // indexes the two legacy mip pools, which are sized for maxPages, so an
        // index past maxPages would address those out of bounds.
        m_lod0Reserve.reserve(m_maxPages);
        for (uint32_t i = 0; i < m_maxPages; ++i) {
            const uint32_t page = m_unifiedPool->acquire(0);
            if (page == memory::kInvalidPage) {
                LOG_ERROR("[SvoManager] the unified pool ran out at LOD0 page {} of {}.",
                          i, m_maxPages);
                return false;
            }
            if (page >= m_maxPages) {
                LOG_ERROR("[SvoManager] LOD0 page {} is past maxPages {}; it cannot address the "
                          "legacy mip pools. The pool was drawn from before LOD0 claimed it.",
                          page, m_maxPages);
                return false;
            }
            m_lod0Reserve.push_back(page);
        }
        // Handed out from the back, so reservePageIndex() issues ascending and a
        // memory dump still matches a bring-up's page census.
        std::reverse(m_lod0Reserve.begin(), m_lod0Reserve.end());

        m_lodPools[0]      = m_unifiedPool->base();
        m_lodCapacities[0] = (size_t)m_maxPages * getLodPageBytes(0);

        // The LEGACY PER-CHUNK MIPS keep their own pools, and must: they are
        // 4096 and 512 bytes a page, so a uniform 32 KiB pool would waste 8x and
        // 64x on them. They are indexed by the same page index as LOD0.
        for (uint32_t i = 1; i < SVO_LEGACY_LODS; ++i) {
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
        // Before the pools: the canvas holds CUDA mappings of DX12 textures and
        // its teardown talks to the driver, which is a thing to do while the
        // context is still whole.
        if (m_canvas) {
            m_canvas->destroy();
            m_canvas.reset();
        }
        m_globalTexture = 0;
        m_globalSurface = 0;
        m_globalSrvIdx  = 0;

        for (uint32_t i = 0; i < SVO_LEGACY_LODS; ++i) {
            // i == 0 is the unified pool's base and is NOT ours to free.
            if (i > 0 && m_lodPools[i]) { cuMemFree(m_lodPools[i]); m_lodPools[i] = 0; }
        }

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (m_dParentChain[lod])      { cuMemFree(m_dParentChain[lod]);           m_dParentChain[lod] = 0; }
            m_parentChainCount[lod] = 0;
            m_coarsePool[lod] = 0;   // a cached copy of the unified pool's base
            m_coarseReserve[lod].clear();
            if (m_coarseDeviceTable[lod]) { cuMemFree(m_coarseDeviceTable[lod]);       m_coarseDeviceTable[lod] = 0; }
            if (m_coarseHostTable[lod])   { cuMemFreeHost(m_coarseHostTable[lod]);     m_coarseHostTable[lod] = nullptr; }
            m_coarseTableCells[lod] = 0;
            m_coarsePageCount[lod]  = 0;
            m_coarseNextPage[lod]   = 0;
            m_coarseDirtyBegin[lod] = SIZE_MAX;
            m_coarseDirtyEnd[lod]   = 0;
        }

        if (m_devicePageTable)   { cuMemFree(m_devicePageTable);   m_devicePageTable = 0; }
        if (m_hostPageTable)     { cuMemFreeHost(m_hostPageTable); m_hostPageTable = nullptr; }
        if (m_deviceUpdateQueue) { cuMemFree(m_deviceUpdateQueue); m_deviceUpdateQueue = 0; }
        
        m_nextFreePageIndex = 0;
        m_pages.clear();
        m_freePages.clear();
        m_lod0Reserve.clear();
        m_lodPools[0] = 0;
        if (m_unifiedPool) { m_unifiedPool->destroy(); m_unifiedPool.reset(); }
        m_poolArenaOwned = false;
    }

    PageHandle* SvoManager::allocPage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);

        uint64_t key = encodeKey(cx, cy, cz);

        auto it = m_pages.find(key);
        if (it != m_pages.end())
            return &it->second;

        // A page an arena slot may already own. See isPoolArenaOwned(): every
        // caller of this has a paged path it should have taken instead, and
        // reaching here means one of them did not. Loud, because the corruption
        // it prevents is not attributable to this call site from anywhere.
        if (m_poolArenaOwned) {
            LOG_ERROR("[SvoManager] allocPage({}, {}, {}) refused: the page pool belongs to a "
                      "density arena. Route this through DensityPager::makeResident().",
                      cx, cy, cz);
            return nullptr;
        }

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

        // Asynchronously clear this page's memory in every legacy mip pool
        for (uint32_t i = 0; i < SVO_LEGACY_LODS; ++i) {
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
            markTableEntryDirty(macroIdx);
            noteChunkGainedDensity(macroIdx);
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

        // ONLY WHAT CHANGED. See the note on m_dirtyBegin: the pager flushes once
        // per chunk made resident, and a whole-table copy there costs 1.3 MiB of
        // PCIe traffic to move four bytes. The range is deliberately a single
        // span rather than a set -- a run of chunks made resident together is
        // contiguous in macro order most of the time, and a span costs two size_t
        // against a set's allocation per entry.
        if (m_dirtyBegin >= m_dirtyEnd) {
            m_updateQueue.clear();
            return;
        }

        const size_t offsetBytes = m_dirtyBegin * sizeof(uint32_t);
        const size_t spanBytes   = (m_dirtyEnd - m_dirtyBegin) * sizeof(uint32_t);
        CUDA_CHECK(cuMemcpyHtoDAsync(m_devicePageTable + offsetBytes,
                                     m_hostPageTable + m_dirtyBegin, spanBytes, stream));

        // Cleared AFTER the copy is issued, not after it lands: the source is
        // pinned host memory nobody else writes, and the next write to the table
        // re-dirties its own entry regardless of whether this copy has completed.
        m_dirtyBegin = SIZE_MAX;
        m_dirtyEnd   = 0;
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

        // Under an arena this would hand back a page a SLOT holds for life, and
        // would write EMPTY over a table entry that should read COMPRESSED --
        // which tells every later pass there was never anything there, so
        // nothing ever asks for the chunk back. See isPoolArenaOwned().
        if (m_poolArenaOwned) {
            LOG_ERROR("[SvoManager] freePage({}, {}, {}) refused: the page pool belongs to a "
                      "density arena, which reclaims by eviction and not by chunk.", cx, cy, cz);
            return false;
        }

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
            markTableEntryDirty(macroIdx);
            ++m_tableVersion;

            if (m_updateQueue.size() < m_maxUpdates) {
                m_updateQueue.push_back({ macroIdx, SVO_PAGE_EMPTY });
            }
        }

        return true;
    }

    uint32_t SvoManager::retirePage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);

        // Same reasoning as freePage(): an arena slot's page is never retired,
        // which is precisely why the pager has no early-reuse delay list.
        if (m_poolArenaOwned) {
            LOG_ERROR("[SvoManager] retirePage({}, {}, {}) refused: the page pool belongs to a "
                      "density arena.", cx, cy, cz);
            return UINT32_MAX;
        }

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
            markTableEntryDirty(macroIdx);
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

    void SvoManager::collectResidentChunks(std::vector<PageHandle>& out) const {
        std::lock_guard<std::mutex> lk(m_mutex);

        out.clear();
        out.reserve(m_pages.size());
        for (const auto& [key, page] : m_pages) out.push_back(page);

        // Sorted by macro index, because every consumer of a chunk list in this
        // subsystem relies on that ordering for its merge-based overlap tests --
        // and m_pages is an unordered_map, whose iteration order is neither
        // sorted nor stable across insertions.
        std::sort(out.begin(), out.end(), [this](const PageHandle& a, const PageHandle& b) {
            const uint32_t ia = (a.cy * m_gridX * m_gridZ) + (a.cz * m_gridX) + a.cx;
            const uint32_t ib = (b.cy * m_gridX * m_gridZ) + (b.cz * m_gridX) + b.cx;
            return ia < ib;
        });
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
        if (lod >= SVO_LEGACY_LODS || !m_lodPools[lod]) return;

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
        for (uint32_t lod = 0; lod < SVO_LEGACY_LODS; ++lod) {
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

            // Both copies now say EMPTY, so the next flush has nothing it MUST
            // do -- but the range is widened rather than cleared, deliberately.
            // The memset above is queued on `stream` and the flush may be issued
            // on another, and "these two agree so the copy is redundant" is a
            // claim about two asynchronous writes to the same memory. One
            // redundant 1.3 MiB copy on a path that has just zeroed every pool
            // in the world is not a cost worth reasoning about.
            markWholeTableDirty();
        }

        // 2b. The coarse cascades, on the same terms. Their tables go back to
        //     COMPRESSED rather than EMPTY -- see initializeCoarseCascade() for
        //     why that is the correct resting state for a group whose density
        //     exists as an evaluation nobody has run yet -- and their pools are
        //     rewound, which is the coarse half of step 4 below.
        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            if (!m_coarsePool[lod]) continue;

            CUDA_CHECK(cuMemsetD8Async(m_coarsePool[lod], 0,
                                       static_cast<size_t>(m_coarsePageCount[lod]) * kCoarsePageBytes,
                                       stream));
            CUDA_CHECK(cuMemsetD32Async(m_coarseDeviceTable[lod], SVO_PAGE_COMPRESSED,
                                        m_coarseTableCells[lod], stream));
            std::fill_n(m_coarseHostTable[lod], m_coarseTableCells[lod], SVO_PAGE_COMPRESSED);

            // ⚠️ m_coarseNextPage IS DELIBERATELY NOT REWOUND. A CoarsePager
            //    slot owns its coarse page for the session, exactly as a
            //    DensityPager slot owns its fine one, and clearVoxelWorld()
            //    keeps both (it calls resetResidency(), which drops the
            //    chunk->slot statements and keeps the slots). Rewinding the
            //    bump allocator here would let a later reserve hand out a page
            //    a live slot is still writing into -- two groups sharing 32 KiB,
            //    which is one group's geometry standing in another's place.
            m_coarseDirtyBegin[lod] = 0;
            m_coarseDirtyEnd[lod]   = m_coarseTableCells[lod];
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

        // Every queued index describes a chunk of a world that no longer exists,
        // and there is no delta that says "all of it is gone" -- so the queue is
        // dropped and a rescan is owed instead. See drainChunksWithNewDensity().
        m_newDensity.clear();
        m_newDensityResync = true;

        LOG_INFO("[SvoManager] Voxel storage cleared: {} legacy mip pools and {} coarse cascades "
                 "zeroed, page table reset to EMPTY, page pool rewound to 0 of {}.",
                 SVO_LEGACY_LODS, SVO_MAX_LODS - 1, m_maxPages);
    }

    void SvoManager::markPageSolid(int32_t cx, int32_t cy, int32_t cz) const {
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            m_hostPageTable[macroIdx] = SVO_PAGE_SOLID;
            markTableEntryDirty(macroIdx);
            noteChunkGainedDensity(macroIdx);
            ++m_tableVersion;
        }
    }

    void SvoManager::markPageFallback(int32_t cx, int32_t cy, int32_t cz) const {
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            m_hostPageTable[macroIdx] = SVO_PAGE_FALLBACK;
            markTableEntryDirty(macroIdx);
            ++m_tableVersion;
        }
    }

    uint32_t SvoManager::reservePageIndex(CUstream stream) {
        // Taking the pool. From here on the chunk-owns-a-page allocator is
        // refused rather than merely unused -- see isPoolArenaOwned().
        m_poolArenaOwned = true;

        // Out of the block LOD0 claimed at bring-up, rather than out of a bump
        // counter: the index has to be one the unified pool agrees LOD0 holds.
        uint32_t pageIndex;
        if (!m_freePages.empty()) {
            pageIndex = m_freePages.back();
            m_freePages.pop_back();
        } else if (!m_lod0Reserve.empty()) {
            pageIndex = m_lod0Reserve.back();
            m_lod0Reserve.pop_back();
        } else {
            LOG_ERROR("[SvoManager] reservePageIndex: all {} LOD0 pages are in use.", m_maxPages);
            return UINT32_MAX;
        }

        // Zeroed in every LOD, exactly as allocPage() does. The decoder writes
        // only the voxels it reconstructs, so a page handed over with anything
        // but zeros in it keeps the previous contents wherever the new chunk is
        // air.
        for (uint32_t i = 0; i < SVO_LEGACY_LODS; ++i) {
            CUdeviceptr ptr = m_lodPools[i] + (size_t)pageIndex * getLodPageBytes(i);
            cuMemsetD8Async(ptr, 0, getLodPageBytes(i), stream);
        }
        return pageIndex;
    }

    // ══════════════════════════════════════════════════════════════════════
    // THE COARSE CASCADES
    // ══════════════════════════════════════════════════════════════════════

    void SvoManager::computeCoarseGrids() {
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            // Through coarseGroupSpan()/coarseGridFor() rather than by an open-
            // coded shift, because the ceil division is the part with a silent
            // wrong answer: a 129-chunk axis at LOD2 needs 33 groups and
            // flooring loses the world's maximum corner entirely. That module
            // owns the arithmetic and has the test for it.
            const CoarseGrid grid = coarseGridFor(m_gridX, m_gridY, m_gridZ, lod);
            m_coarseGrid[lod][0] = grid.x;
            m_coarseGrid[lod][1] = grid.y;
            m_coarseGrid[lod][2] = grid.z;
            m_coarseDirtyBegin[lod] = SIZE_MAX;
            m_coarseDirtyEnd[lod]   = 0;
        }
    }

    bool SvoManager::initializeCoarseCascade(uint32_t lod, uint32_t pageCount) {
        if (lod == 0 || lod >= SVO_MAX_LODS) {
            LOG_ERROR("[SvoManager] initializeCoarseCascade({}): only cascades 1..{} are coarse.",
                      lod, SVO_MAX_LODS - 1);
            return false;
        }
        if (m_coarsePool[lod]) return true;      // already up; idempotent
        if (pageCount == 0) {
            LOG_ERROR("[SvoManager] initializeCoarseCascade({}): a pool of zero pages is not a mode.", lod);
            return false;
        }

        const size_t cells = coarseTableCells(m_gridX, m_gridY, m_gridZ, lod);
        if (cells == 0) return false;

        // Never more pages than there are groups: past that the surplus can
        // never be addressed, and it is 32 KiB each. A small world therefore
        // ends up FULLY resident at the coarse cascades for free, which is the
        // right answer and is not the same thing as sizing for full residency.
        if (static_cast<size_t>(pageCount) > cells) {
            pageCount = static_cast<uint32_t>(cells);
        }

        m_coarseTableCells[lod] = cells;
        m_coarsePageCount[lod]  = pageCount;
        m_coarseNextPage[lod]   = 0;

        const size_t tableBytes = cells * sizeof(uint32_t);

        // ── PAGES FROM THE UNIFIED POOL, NOT A REGION OF THIS CASCADE'S OWN ──
        //
        // Taken up front and held for the cascade's life, exactly as the old
        // dedicated allocation was: CoarsePager hands every page to a slot at
        // bring-up and never gives one back. Short is not a mode -- a cascade
        // that cannot get its full count is refused here and disabled by the
        // caller, because a slot with no page fills nowhere.
        if (!m_unifiedPool || !m_unifiedPool->isReady()) {
            LOG_ERROR("[SvoManager] initializeCoarseCascade({}): the unified pool is not up.", lod);
            return false;
        }

        m_coarseReserve[lod].clear();
        m_coarseReserve[lod].reserve(pageCount);
        for (uint32_t i = 0; i < pageCount; ++i) {
            const uint32_t page = m_unifiedPool->acquire(lod);
            if (page == memory::kInvalidPage) {
                LOG_ERROR("[SvoManager] initializeCoarseCascade({}): the unified pool had {} of "
                          "{} pages. Raise SvoWorldConfig::coarseReservePages.",
                          lod, i, pageCount);
                for (uint32_t held : m_coarseReserve[lod]) m_unifiedPool->release(held);
                m_coarseReserve[lod].clear();
                return false;
            }
            m_coarseReserve[lod].push_back(page);
        }
        std::reverse(m_coarseReserve[lod].begin(), m_coarseReserve[lod].end());

        m_coarsePool[lod] = m_unifiedPool->base();

        CUDA_CHECK(cuMemAlloc(&m_coarseDeviceTable[lod], tableBytes));
        CUDA_CHECK(cuMemsetD32(m_coarseDeviceTable[lod], SVO_PAGE_COMPRESSED, cells));

        CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_coarseHostTable[lod]), tableBytes));
        std::fill_n(m_coarseHostTable[lod], cells, SVO_PAGE_COMPRESSED);

        // ⚠️ COMPRESSED, NOT EMPTY, and the difference is the whole cascade.
        // EMPTY is "there is nothing here and there never was", which makes the
        // sampler answer air and makes nothing ever ask for the group. Every
        // coarse group's density exists -- it is the CSG stack evaluated at the
        // cascade's step -- it has simply never been produced. That is exactly
        // what COMPRESSED means, and it is what lets residency stay demand-based
        // instead of needing a separate "not yet built" state.

        m_coarseDirtyBegin[lod] = SIZE_MAX;
        m_coarseDirtyEnd[lod]   = 0;

        LOG_INFO("[SvoManager] Coarse cascade {} up: {}x{}x{} groups ({} cells, {:.2f} MB table), "
                 "{} pages ({:.2f} MB of the unified pool), {} chunks per page",
                 lod, m_coarseGrid[lod][0], m_coarseGrid[lod][1], m_coarseGrid[lod][2],
                 cells, tableBytes / (1024.0 * 1024.0),
                 pageCount,
                 (static_cast<size_t>(pageCount) * kCoarsePageBytes) / (1024.0 * 1024.0),
                 coarseGroupChunks(lod));
        return true;
    }

    SvoManager::LodSampling SvoManager::samplingFor(uint32_t lod) const {
        LodSampling s;
        if (lod >= SVO_MAX_LODS) return s;

        // THE LEGACY LAYOUT, and it is the answer for LOD0 always and for a
        // dormant coarse cascade. Both read the shared table and the parallel
        // per-chunk mip pool at SVO_LOD_DIM[lod] -- which is what every consumer
        // did before the migration, so a build that has not brought the coarse
        // pager up is byte-for-byte unchanged.
        //
        // ⚠️ ONLY FOR THE CASCADES THAT HAVE ONE. Past SVO_LEGACY_LODS there is
        // no per-chunk mip page to fall back to: cascades 3..10 exist ONLY as
        // coarse groups, so a dormant one has no representation at all and the
        // honest answer is the zeroed struct -- pool 0, dim 0. Every consumer
        // already skips a cascade whose pool is null (the bake pipeline tests
        // m_sampling[lod].pool before it schedules), and the alternative here
        // was reading SVO_LOD_DIM eight entries past its end.
        if (!coarseCascadeReady(lod)) {
            if (lod >= SVO_LEGACY_LODS) return s;

            s.pageTable = m_devicePageTable;
            s.pool      = m_lodPools[lod];
            s.gridX     = m_gridX;
            s.gridY     = m_gridY;
            s.gridZ     = m_gridZ;
            s.dim       = SVO_LOD_DIM[lod];
            s.coarse    = false;
            s.parents      = m_dParentChain[lod];
            s.parentCount  = m_parentChainCount[lod];
            return s;
        }

        s.pageTable = m_coarseDeviceTable[lod];
        s.pool      = m_coarsePool[lod];
        s.gridX     = m_coarseGrid[lod][0];
        s.gridY     = m_coarseGrid[lod][1];
        s.gridZ     = m_coarseGrid[lod][2];
        s.dim       = kCoarsePageDim;
        s.coarse    = true;
        s.parents      = m_dParentChain[lod];
        s.parentCount  = m_parentChainCount[lod];
        return s;
    }

    // ══════════════════ RULE 4's PLUG CHAINS ══════════════════
    //
    // For each base cascade, the cascades above it, in ascending order, on the
    // device. The mesher walks one of these when a sample lands in a chunk whose
    // page is not readable; see svo_sampler.cuh.
    //
    // ⚠️ ASCENDING, AND THE ORDER IS THE POLICY. The walk stops at the FIRST
    // entry that answers, so ascending means "the finest ancestor that can" --
    // which is the whole of rule 4's quality argument. Descending would plug
    // every hole with the coarsest thing in the world.
    void SvoManager::refreshParentChains(CUstream stream) {
        // ⚠️ MIRRORS SvoParentCascade IN svo_sampler.cuh, FIELD FOR FIELD.
        // Two compilers, no shared declaration -- the same situation the page
        // states are in. The size assert on both sides is the one cross-check
        // available, and a field reordered on one side is a kernel reading a
        // grid dimension as a pointer.
        struct ParentGpu {
            CUdeviceptr pageTable;
            CUdeviceptr pool;
            uint32_t gridX, gridY, gridZ;
            uint32_t pageDim;
            uint32_t shift;
        };
        static_assert(sizeof(ParentGpu) == 40, "device SvoParentCascade in svo_sampler.cuh must agree");

        for (uint32_t base = 0; base < SVO_MAX_LODS; ++base) {
            ParentGpu chain[SVO_MAX_LODS] = {};
            uint32_t count = 0;

            for (uint32_t lod = base + 1; lod < SVO_MAX_LODS; ++lod) {
                // ⚠️ ONLY A CASCADE WITH A TABLE OF ITS OWN. A dormant coarse
                // cascade's samplingFor() hands back a second VIEW of cascade 0
                // -- the shared chunk table at a legacy mip stride -- so
                // marching it would have the plug walk ask cascade 0 whether
                // cascade 0 is resident, get "no" (that is why we are here), and
                // report the FINE chunk's state as an ancestor's. The same trap
                // the scout fell into and paid for in §0.17.5.
                if (!coarseCascadeReady(lod)) continue;

                ParentGpu& p = chain[count++];
                p.pageTable = m_coarseDeviceTable[lod];
                p.pool      = m_coarsePool[lod];
                p.gridX     = m_coarseGrid[lod][0];
                p.gridY     = m_coarseGrid[lod][1];
                p.gridZ     = m_coarseGrid[lod][2];
                p.pageDim   = kCoarsePageDim;

                // Relative, not absolute: a voxel of cascade l is 2^l base-world
                // voxels, so a coordinate at cascade `base` maps to l by
                // `>> (l - base)`. A coarse bake job (base 2, say) therefore uses
                // the same walk as a fine one with no special case.
                p.shift     = lod - base;
            }

            m_parentChainCount[base] = count;
            if (count == 0) continue;

            if (m_dParentChain[base] == 0) {
                if (cuMemAlloc(&m_dParentChain[base], sizeof(ParentGpu) * SVO_MAX_LODS) != CUDA_SUCCESS) {
                    LOG_WARN("[SvoManager] Could not take the plug chain for cascade {}; a chunk "
                             "whose density is missing will mesh to nothing there rather than "
                             "being filled from its parent.", base);
                    m_dParentChain[base] = 0;
                    m_parentChainCount[base] = 0;
                    continue;
                }
            }

            CUDA_CHECK(cuMemcpyHtoDAsync(m_dParentChain[base], chain,
                                         sizeof(ParentGpu) * count, stream));
        }
    }

    uint32_t SvoManager::reserveCoarsePageIndex(uint32_t lod, CUstream stream) {
        if (!coarseCascadeReady(lod)) return UINT32_MAX;
        if (m_coarseReserve[lod].empty()) {
            LOG_ERROR("[SvoManager] reserveCoarsePageIndex({}): all {} pages are in use.",
                      lod, m_coarsePageCount[lod]);
            return UINT32_MAX;
        }

        const uint32_t pageIndex = m_coarseReserve[lod].back();
        m_coarseReserve[lod].pop_back();
        ++m_coarseNextPage[lod];

        // One pool, one page size, one memset -- against reservePageIndex()'s
        // loop over three pools of three different strides. That simplification
        // is the uniform page, showing up in the smallest possible place.
        cuMemsetD8Async(m_coarsePool[lod] + static_cast<size_t>(pageIndex) * kCoarsePageBytes,
                        0, kCoarsePageBytes, stream);
        return pageIndex;
    }

    bool SvoManager::setCoarsePageIndex(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex) {
        if (!coarseCascadeReady(lod)) return false;
        if (groupIndex >= m_coarseTableCells[lod]) return false;

        // ⚠️ AGAINST THE POOL'S OWNERSHIP, NOT AGAINST A PER-CASCADE COUNT. Page
        // indices are global now, so `< m_coarsePageCount[lod]` would reject
        // every legitimate page above the first few and accept another cascade's.
        // Asking the pool who holds it tests the thing that actually matters.
        if (!svoPageIsResident(pageIndex) ||
            !m_unifiedPool || m_unifiedPool->ownerOf(pageIndex) != lod) {
            LOG_ERROR("[SvoManager] setCoarsePageIndex(lod {}, group {}) refused: page {} is not "
                      "held by that cascade (owner {}).",
                      lod, groupIndex, pageIndex,
                      m_unifiedPool ? m_unifiedPool->ownerOf(pageIndex) : 0xFFu);
            return false;
        }

        m_coarseHostTable[lod][groupIndex] = pageIndex;
        markCoarseEntryDirty(lod, groupIndex);
        return true;
    }

    void SvoManager::markCoarsePageCompressed(uint32_t lod, uint32_t groupIndex) {
        if (!coarseCascadeReady(lod)) return;
        if (groupIndex >= m_coarseTableCells[lod]) return;

        m_coarseHostTable[lod][groupIndex] = SVO_PAGE_COMPRESSED;
        markCoarseEntryDirty(lod, groupIndex);
    }

    uint32_t SvoManager::coarsePageState(uint32_t lod, uint32_t groupIndex) const {
        if (!coarseCascadeReady(lod)) return SVO_PAGE_EMPTY;
        if (groupIndex >= m_coarseTableCells[lod]) return SVO_PAGE_EMPTY;
        return m_coarseHostTable[lod][groupIndex];
    }

    void SvoManager::flushCoarseTableToGPU(uint32_t lod, CUstream stream) {
        if (!coarseCascadeReady(lod)) return;
        if (m_coarseDirtyBegin[lod] >= m_coarseDirtyEnd[lod]) return;

        const size_t offsetBytes = m_coarseDirtyBegin[lod] * sizeof(uint32_t);
        const size_t spanBytes   = (m_coarseDirtyEnd[lod] - m_coarseDirtyBegin[lod]) * sizeof(uint32_t);
        CUDA_CHECK(cuMemcpyHtoDAsync(m_coarseDeviceTable[lod] + offsetBytes,
                                     m_coarseHostTable[lod] + m_coarseDirtyBegin[lod],
                                     spanBytes, stream));

        m_coarseDirtyBegin[lod] = SIZE_MAX;
        m_coarseDirtyEnd[lod]   = 0;
    }

    void SvoManager::clearCoarsePage(uint32_t lod, uint32_t pageIndex, CUstream stream) const {
        if (lod == 0 || lod >= SVO_MAX_LODS || !m_coarsePool[lod]) return;
        // The pool's ownership, not a per-cascade count: indices are global.
        if (!m_unifiedPool || m_unifiedPool->ownerOf(pageIndex) != lod) return;

        cuMemsetD8Async(m_coarsePool[lod] + static_cast<size_t>(pageIndex) * kCoarsePageBytes,
                        0, kCoarsePageBytes, stream);
    }

    void SvoManager::announceChunkMeshable(int32_t cx, int32_t cy, int32_t cz) const {
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            // No markTableEntryDirty and no ++m_tableVersion: this says something
            // about what the consumer still owes, not about what the table holds.
            noteChunkGainedDensity((cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx);
        }
    }

    bool SvoManager::setPageIndexForChunk(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex,
                                          bool announceNewDensity) {
        if (cx < 0 || cx >= (int)m_gridX || cy < 0 || cy >= (int)m_gridY || cz < 0 || cz >= (int)m_gridZ) {
            return false;
        }
        // A sentinel written here would be indistinguishable from a page index
        // to the sampler, which resolves it against the pool. Reject rather than
        // trust: the bound is the only thing separating the two spaces.
        if (!svoPageIsResident(pageIndex) || pageIndex >= m_maxPages) {
            LOG_ERROR("[SvoManager] setPageIndexForChunk({}, {}, {}) refused: {} is not a "
                      "valid page index (pool holds {}).", cx, cy, cz, pageIndex, m_maxPages);
            return false;
        }

        const uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
        const uint32_t previous = m_hostPageTable[macroIdx];
        m_hostPageTable[macroIdx] = pageIndex;
        markTableEntryDirty(macroIdx);

        // ══ COMING BACK FROM COMPRESSED IS A RETURN, NOT A GAIN ══════════════
        //
        // The pager's fault-in is announced because with the streamer routed
        // through the pager this is the ONLY signal that a newly streamed chunk
        // exists -- the chunk was unmeshable a moment ago and is meshable now.
        //
        // ⚠️ EXCEPT WHEN IT WAS COMPRESSED, and that exception is the other half
        // of the asymmetry markPageCompressed() already implements. COMPRESSED
        // means "real density exists for this chunk and it is elsewhere", so a
        // page arriving over it is that same density coming home: decoded from
        // its own bitstream, or regenerated byte for byte (which is what
        // RegeneratedEditTest asserts). Its cached geometry is still correct and
        // re-baking it produces identical vertices. Anything that genuinely
        // CHANGES such a chunk -- an edit -- invalidates it through the edit
        // callback, which is a different path entirely.
        //
        // Announcing it anyway is not one wasted lookup. The consumer
        // (VoxelRenderManager::primeCacheFromNewDensity) expands each
        // announcement into the chunk's eight-neighbour halo at every cascade,
        // so a full arena's ordinary churn manufactures thousands of dirty
        // chunk-LOD pairs per frame out of density that did not change. Measured
        // on assets/scenes/Untitled.scene: ~200 announcements a frame, and a
        // backlog that climbed past 247,000 chunks with the camera standing
        // still. THIS IS WHAT §0.8.4's non-converging far field actually was,
        // and it is the same shape as shift 17's air-re-baking treadmill: work
        // proportional to the arena's churn rather than to what the world did.
        // ⚠️ ...AND NEITHER IS A PAGE TAKEN PURELY SO A NEIGHBOUR CAN READ ACROSS
        // IT. announceNewDensity is ANDed with the COMPRESSED test rather than
        // replacing it, so the two exemptions are independent: one says "this
        // density is not new", the other says "nobody asked to SEE this chunk".
        // A boundary sample is usually both, and each on its own is sufficient.
        // See SvoManager::announceChunkMeshable() for the half that puts the
        // announcement back when somebody does ask.
        if (announceNewDensity && previous != SVO_PAGE_COMPRESSED) noteChunkGainedDensity(macroIdx);
        ++m_tableVersion;

        if (m_updateQueue.size() < m_maxUpdates) {
            m_updateQueue.push_back({ macroIdx, pageIndex });
        }
        return true;
    }

    bool SvoManager::drainChunksWithNewDensity(std::vector<uint32_t>& out) {
        std::lock_guard<std::mutex> lk(m_mutex);

        out.clear();
        out.swap(m_newDensity);

        const bool resync = m_newDensityResync;
        m_newDensityResync = false;
        return resync;
    }

    void SvoManager::markPageCompressed(int32_t cx, int32_t cy, int32_t cz) const {
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            m_hostPageTable[macroIdx] = SVO_PAGE_COMPRESSED;
            markTableEntryDirty(macroIdx);
            ++m_tableVersion;
        }
    }

    // ════════════════════════════════════════
    // TOPOLOGY STAMPING -- THE DISCOVERY HALF, WHICH IS NOT THE EVICTION HALF
    //
    // markPageCompressed() above writes unconditionally because its caller owns
    // the cell it is writing. These two do not: they are called by a pass that
    // has just read a layer's directory and knows what the LAYER covers while
    // knowing nothing at all about what the page table currently holds for those
    // cells. The guards are therefore the whole substance of the functions.
    // ════════════════════════════════════════

    bool SvoManager::stampPageTopology(int32_t cx, int32_t cy, int32_t cz, uint32_t state) const {
        // Refused rather than clamped. A stamp is a claim about a specific cell;
        // a caller whose arithmetic put it outside the grid has a different bug
        // and silently moving the claim to the nearest legal cell would hide it.
        if (cx < 0 || cx >= (int)m_gridX || cy < 0 || cy >= (int)m_gridY ||
            cz < 0 || cz >= (int)m_gridZ) {
            return false;
        }

        // Only a PENDING state. This entry point exists to say "geometry is here
        // and not readable"; letting it write SOLID would make it a second,
        // unguarded markPageSolid(), and letting it write a pool index would let
        // a discovery pass hand out arena slots.
        if (!svoPageIsPending(state)) return false;

        const uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;

        // EMPTY, OR FALLBACK. Everything else is somebody's claim about THIS
        // chunk: a pool index is the arena's, SOLID is the voxelizer's, and
        // COMPRESSED is the evictor's.
        //
        // ⚠️ FALLBACK IS THE ONE THAT MATTERS IN THE SHIPPING ENGINE, and
        // leaving it out made this function a no-op there. initGlobalCanvas()
        // marks every cell of every column FALLBACK, so a world with a terrain
        // canvas has no EMPTY cells for a stamp to find -- measured on
        // `Big_Vox.scene`, where all 9,427 fine cells came back "already
        // claimed" and the near field stayed invisible.
        //
        // And it is not somebody's claim about this chunk anyway: it is the
        // canvas's blanket statement that the COLUMN has no 3D density, made
        // before the layer was opened. See the header.
        const uint32_t previous = m_hostPageTable[macroIdx];
        if (previous != SVO_PAGE_EMPTY && previous != SVO_PAGE_FALLBACK) return false;

        m_hostPageTable[macroIdx] = state;
        markTableEntryDirty(macroIdx);
        ++m_tableVersion;

        // ⚠️ NO noteChunkGainedDensity(). That queue drives the geometry
        // cache's priming scan, which expands each entry into its neighbourhood
        // at every cascade -- and a stamp is not density ARRIVING, it is density
        // being ANNOUNCED. Announcing a whole layer's footprint here would
        // manufacture a bake backlog the size of the layer before a single byte
        // had been read, which is precisely the treadmill setPageIndexForChunk()
        // documents at length. The announcement happens where it always did:
        // when the page actually becomes resident.
        return true;
    }

    bool SvoManager::stampCoarseTopology(uint32_t lod, uint32_t groupIndex, uint32_t state) {
        if (!coarseCascadeReady(lod)) return false;
        if (groupIndex >= m_coarseTableCells[lod]) return false;
        if (!svoPageIsPending(state)) return false;

        const uint32_t previous = m_coarseHostTable[lod][groupIndex];

        // A live page is the coarse arena's; leave it alone. Its contents may be
        // stale, but that is invalidateFills()' business and not a table write.
        if (svoPageIsResident(previous)) return false;

        // ⚠️ COMPRESSED IS RE-STAMPABLE HERE AND IS NOT AT THE FINE CASCADE,
        // and the asymmetry is deliberate. A coarse table initialises to
        // COMPRESSED everywhere, which asserts "the CSG stack can produce this
        // group" -- true of a procedural world, and a lie about a group whose
        // only geometry is a frozen layer's. Left uncorrected, the fill asks the
        // CSG, gets air, publishes the group resident-and-empty, and the far
        // field is blank forever with every counter reading normal.
        //
        // The reverse is refused: L2_AVAILABLE is a stronger statement (there
        // are BYTES) and nothing may quietly weaken it back to COMPRESSED.
        if (previous == SVO_PAGE_L2_AVAILABLE && state != SVO_PAGE_L2_AVAILABLE) return false;
        if (previous == state) return false;
        if (previous != SVO_PAGE_COMPRESSED && previous != SVO_PAGE_EMPTY) return false;

        m_coarseHostTable[lod][groupIndex] = state;
        markCoarseEntryDirty(lod, groupIndex);
        return true;
    }

    // ===========================================================================
    // Global Terrain Canvas (Fallback System)
    // ===========================================================================

    bool SvoManager::initGlobalCanvas(renderer::renderTargetManager* rtManager, uint32_t resolution) {
        if (!m_cuda || !rtManager) {
            LOG_ERROR("[SvoManager] initGlobalCanvas needs CUDA and a render-target manager");
            return false;
        }

        if (resolution == 0) resolution = kDefaultCanvasResolution;

        auto canvas = std::make_unique<TerrainCanvas>();
        if (!canvas->initialize(m_cuda, rtManager, m_config, resolution)) {
            LOG_ERROR("[SvoManager] Global canvas init failed; the world stays 3D-only "
                      "and the 2.5D fallback will draw nothing.");
            return false;
        }

        // Fill it once from whatever stack is registered. An empty stack gives a
        // canvas cleared to the world floor, which is a flat plane rather than
        // the uninitialised garbage a freshly created DX12 texture holds -- and
        // a flat plane is a thing a user can see and reason about.
        canvas->recompositeAll(m_cuda->getMainStream());

        // Published through the pre-existing accessors rather than through new
        // ones, so every consumer of the fallback -- the tile renderer, particle
        // collision, the erosion sim -- picks the canvas up without knowing it
        // changed. They were all reading zero handles before this.
        {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_globalTexture = canvas->heightTexture();
            m_globalSurface = canvas->heightSurface();
            m_globalSrvIdx  = canvas->heightSrv();

            // ONE, and it is not a placeholder. The old fallback was a
            // normalised 0..1 heightfield whose metres lived in this scalar, so
            // every consumer multiplied by it. Canvas texels ARE world Y in
            // metres -- the compositing stack's Add/Sub/Max/Min only mean
            // anything in a common absolute unit -- so the multiply has to
            // become the identity rather than be removed at each of the four
            // call sites, one of which is a shader.
            //
            // voxel_tile.hlsl no longer reads it at all and offsets by
            // worldMin.y instead; this keeps the remaining CPU-side consumers
            // (particle collision, the erosion sim) arithmetically correct
            // until they are moved onto the same convention.
            m_globalHeightScale = 1.0f;
        }

        m_canvas = std::move(canvas);

        // ---- Make it visible -------------------------------------------------
        // FALLBACK is the page-table state the 2.5D tile path draws from, and a
        // table full of EMPTY draws nothing however good the canvas is. Marking
        // the columns here rather than leaving it to a later pass is what turns
        // "the canvas exists" into "there is ground under the camera".
        //
        // The whole column is marked, not just the surface chunk: the tile
        // kernel scans a column for FALLBACK and mark/suppress is a per-column
        // decision, so a partially marked column is a column whose tile appears
        // and disappears with the streaming radius.
        //
        // Promotion takes columns back OUT of this state by allocating pages
        // into them; it is not this function's business.
        for (uint32_t cz = 0; cz < m_gridZ; ++cz) {
            for (uint32_t cx = 0; cx < m_gridX; ++cx) {
                for (uint32_t cy = 0; cy < m_gridY; ++cy) {
                    markPageFallback((int32_t)cx, (int32_t)cy, (int32_t)cz);
                }
            }
        }
        flushTableToGPU(m_cuda->getMainStream());

        LOG_INFO("[SvoManager] Global canvas up at {}x{}; {} columns marked FALLBACK.",
                 resolution, resolution, m_gridX * m_gridZ);
        return true;
    }

    void SvoManager::bakeHeightmap(CUtexObject localHeightmap, const DirectX::XMFLOAT3& localMin, const DirectX::XMFLOAT3& localMax, CUstream stream) {
        if (!m_globalSurface || !m_canvas) {
            LOG_ERROR("[SvoManager] Cannot bake heightmap: the global canvas is not initialised");
            return;
        }

        const uint32_t canvasRes = m_canvas->resolution();

        // ---- The dispatch is the PATCH, not the canvas -----------------------
        // This used to launch (canvasRes/16)^2 blocks unconditionally: 67.1
        // million threads at an 8192 canvas to bake a patch that might be 200 m
        // across, every one of them outside it doing two divides to find out.
        const float texelsPerMetreX = (float)canvasRes / m_config.getSizeX();
        const float texelsPerMetreZ = (float)canvasRes / m_config.getSizeZ();

        BakeRect rect;
        rect.minX = (int32_t)std::floor((localMin.x - m_config.worldMin.x) * texelsPerMetreX);
        rect.minZ = (int32_t)std::floor((localMin.z - m_config.worldMin.z) * texelsPerMetreZ);
        rect.maxX = (int32_t)std::ceil ((localMax.x - m_config.worldMin.x) * texelsPerMetreX);
        rect.maxZ = (int32_t)std::ceil ((localMax.z - m_config.worldMin.z) * texelsPerMetreZ);
        rect.clipToCanvas(canvasRes);

        if (rect.isEmpty()) {
            LOG_WARN("[SvoManager] Heightmap patch lies entirely outside the world; nothing baked.");
            return;
        }

        // Through bakeRectToWorld() rather than recomputed here: the kernel
        // resolves a texel back to world metres and the two ends of that affine
        // have to be one definition, or terrain drifts half a texel against the
        // geometry standing on it.
        float worldMinX = 0.0f, worldMinZ = 0.0f, stepX = 0.0f, stepZ = 0.0f;
        bakeRectToWorld(m_config, canvasRes, rect, &worldMinX, &worldMinZ, &stepX, &stepZ);

        const uint32_t blockX = 16;
        const uint32_t blockY = 16;
        const uint32_t gridX = (rect.width()  + blockX - 1) / blockX;
        const uint32_t gridY = (rect.height() + blockY - 1) / blockY;

        m_cuda->launchKernel(
            "shaders/svo.ptx|bake_local_to_global_kernel",
            gridX, gridY, 1,  blockX, blockY, 1,  stream,
            m_globalSurface,
            localHeightmap,
            (uint32_t)rect.minX, (uint32_t)rect.minZ,
            rect.width(), rect.height(),
            worldMinX, worldMinZ, stepX, stepZ,
            localMin.x, localMin.z,
            localMax.x, localMax.z,
            canvasRes
        );

        LOG_INFO("[SvoManager] Baked a heightmap patch into {}x{} texels ({:.2f}% of the canvas).",
                 rect.width(), rect.height(),
                 100.0 * (double)rect.count() / ((double)canvasRes * canvasRes));
    }

} // namespace compute::svo