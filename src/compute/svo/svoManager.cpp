#include "compute/svo/wave41Trace.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/cudaTransferTrace.h"
#include "compute/memory/unifiedPagePool.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/terrainCanvas.h"
#include "compute/svo/terrainFootprint.h"
#include "core/logger.h"

#include <algorithm>
#include <cmath>

namespace compute::svo {
    static void tracePhysicalMapping(uint32_t lod, uint32_t index, uint32_t before, uint32_t after) {
        if (before == after || (!svoPageIsResident(before) && !svoPageIsResident(after))) return;
        // Flat table indices stay in their cascade namespace, including the
        // full unsigned page state for transitions to a sentinel.
        tracePage("physicalMapping",{lod,int(index),0,0},before,after);
    }
    SvoManager::SvoManager() = default;
    SvoManager::~SvoManager()
    {
	    LOG_INFO("SVO Manager destroyed");
    }

    bool SvoManager::initialize(CudaManager* cuda, uint32_t maxPages, const SvoWorldConfig& config) {
        m_cuda = cuda;
        m_config = config;
        m_maxPages = maxPages;
        m_nextFreePageIndex = 0;
        m_gridX = config.gridX; m_gridY = config.gridY; m_gridZ = config.gridZ;
        m_tableSizeBytes = (size_t)m_gridX * m_gridY * m_gridZ * sizeof(uint32_t);

        computeCoarseGrids();

        m_unifiedPool = std::make_unique<memory::UnifiedPagePool>();

        const uint32_t unifiedPages = m_maxPages + m_config.coarseReservePages;
        if (!m_unifiedPool->initialize(unifiedPages)) {
            LOG_ERROR("[SvoManager] the unified page pool ({} pages) could not be allocated.",
                      unifiedPages);
            return false;
        }

        m_poolPages = unifiedPages;

        m_lodPools[0]      = m_unifiedPool->base();
        m_lodCapacities[0] = (size_t)m_poolPages * getLodPageBytes(0);

        for (uint32_t i = 1; i < SVO_LEGACY_LODS; ++i) {
            m_lodCapacities[i] = (size_t)m_poolPages * getLodPageBytes(i);
            CUDA_CHECK(cuMemAlloc(&m_lodPools[i], m_lodCapacities[i]));
            CUDA_CHECK(cuMemsetD8(m_lodPools[i], 0, m_lodCapacities[i]));
        }

        size_t mipBytes = 0;
        for (uint32_t i = 1; i < SVO_LEGACY_LODS; ++i) mipBytes += m_lodCapacities[i];
        LOG_INFO("[SvoManager] Legacy mip chain spans the whole unified pool: {} pages, "
                 "{:.1f} MB. It is indexed by page index, so it must cover every page the "
                 "pool can hand out -- not just the {} LOD0 claims.",
                 m_poolPages, mipBytes / (1024.0 * 1024.0), m_maxPages);

        for (uint32_t b = 0; b < 2; ++b) {
            CUDA_CHECK(cuMemAlloc(&m_devicePageTable[b], m_tableSizeBytes));
            CUDA_CHECK(cuMemsetD32(m_devicePageTable[b], 0xFFFFFFFF,
                                   m_tableSizeBytes / sizeof(uint32_t)));
        }
        m_tableFront = 0;

        CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_hostPageTable), m_tableSizeBytes));
        std::fill_n(m_hostPageTable, m_gridX * m_gridY * m_gridZ, 0xFFFFFFFF);

        LOG_INFO("[SvoManager] Initialized with Grid {}x{}x{} (fine page table {:.3f} MB x2 "
                 "buffers = {:.3f} MB device, {:.3f} MB pinned host)",
                 m_gridX, m_gridY, m_gridZ,
                 m_tableSizeBytes / (1024.0 * 1024.0),
                 (2.0 * m_tableSizeBytes) / (1024.0 * 1024.0),
                 m_tableSizeBytes / (1024.0 * 1024.0));
        return true;
    }

    void SvoManager::destroy() {
        if (m_canvas) {
            m_canvas->destroy();
            m_canvas.reset();
        }
        m_globalTexture = 0;
        m_globalSurface = 0;
        m_globalSrvIdx  = 0;

        for (uint32_t i = 0; i < SVO_LEGACY_LODS; ++i) {
            if (i > 0 && m_lodPools[i]) { cuMemFree(m_lodPools[i]); m_lodPools[i] = 0; }
        }

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (m_dParentChain[lod])      { cuMemFree(m_dParentChain[lod]);           m_dParentChain[lod] = 0; }
            m_parentChainCount[lod] = 0;
            m_coarsePool[lod] = 0;
            for (uint32_t b = 0; b < 2; ++b) {
                if (m_coarseDeviceTable[lod][b]) {
                    cuMemFree(m_coarseDeviceTable[lod][b]);
                    m_coarseDeviceTable[lod][b] = 0;
                }
                m_coarseDirtyBegin[lod][b] = SIZE_MAX;
                m_coarseDirtyEnd[lod][b]   = 0;
            }
            if (m_coarseHostTable[lod])   { cuMemFreeHost(m_coarseHostTable[lod]);     m_coarseHostTable[lod] = nullptr; }
            m_coarseTableCells[lod] = 0;
            m_coarsePageCount[lod]  = 0;
            m_coarseNextPage[lod]   = 0;
        }

        for (uint32_t b = 0; b < 2; ++b) {
            if (m_devicePageTable[b]) { cuMemFree(m_devicePageTable[b]); m_devicePageTable[b] = 0; }
        }
        m_tableFront = 0;
        if (m_hostPageTable)     { cuMemFreeHost(m_hostPageTable); m_hostPageTable = nullptr; }

        m_nextFreePageIndex = 0;
        m_pages.clear();
        m_freePages.clear();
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

        if (m_poolArenaOwned) {
            LOG_ERROR("[SvoManager] allocPage({}, {}, {}) refused: the page pool belongs to a "
                      "density arena. Route this through DensityPager::makeResident().",
                      cx, cy, cz);
            return nullptr;
        }

        if (cx < 0 || cx >= (int)m_gridX || cy < 0 || cy >= (int)m_gridY || cz < 0 || cz >= (int)m_gridZ) {
            LOG_WARN("[SvoManager] allocPage rejected: chunk ({}, {}, {}) is outside page table grid {}x{}x{}",
                     cx, cy, cz, m_gridX, m_gridY, m_gridZ);
            return nullptr;
        }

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

        clearMipChain(pageIndex, m_cuda->getAsyncStream());

        PageHandle page{};
        page.pageIndex = pageIndex;
        page.cx = cx; page.cy = cy; page.cz = cz;
        page.isDirty = false;

        auto [ins, ok] = m_pages.emplace(key, page);

        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;

            if (wave41Tracing()) tracePhysicalMapping(0,macroIdx,m_hostPageTable[macroIdx],pageIndex);
            m_hostPageTable[macroIdx] = pageIndex;
            markTableEntryDirty(macroIdx);
            noteChunkGainedDensity(macroIdx);
            ++m_tableVersion;
        }

        return &ins->second;
    }

    void SvoManager::flushTableToGPU(CUstream stream) {
        std::lock_guard<std::mutex> lk(m_mutex);
        if (m_tableSizeBytes == 0) return;

        const uint32_t back = m_tableFront ^ 1u;
        if (m_dirtyBegin[back] >= m_dirtyEnd[back]) return;

        const size_t offsetBytes = m_dirtyBegin[back] * sizeof(uint32_t);
        const size_t spanBytes   = (m_dirtyEnd[back] - m_dirtyBegin[back]) * sizeof(uint32_t);
        CUDA_CHECK(traffic::h2d(traffic::Table, 301, m_devicePageTable[back] + offsetBytes,
                                     m_hostPageTable + m_dirtyBegin[back], spanBytes, stream));

        m_dirtyBegin[back] = SIZE_MAX;
        m_dirtyEnd[back]   = 0;
    }

    void SvoManager::flipPageTables(CUstream stream) {
        flushTableToGPU(stream);
        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) flushCoarseTableToGPU(lod, stream);

        {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_tableFront ^= 1u;
        }

        flushTableToGPU(stream);
        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) flushCoarseTableToGPU(lod, stream);
    }

    SvoManager::PageTableVram SvoManager::pageTableVram() const {
        PageTableVram v;
        v.fineBytesPerBuffer = m_tableSizeBytes;
        v.hostPinnedBytes    = m_tableSizeBytes;

        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            if (!m_coarseDeviceTable[lod][0]) continue;

            const size_t bytes = m_coarseTableCells[lod] * sizeof(uint32_t);
            v.coarseBytesPerBuffer[lod] = bytes;
            v.coarseBytesPerBufferTotal += bytes;
            v.hostPinnedBytes           += bytes;
            ++v.coarseCascades;
        }

        v.deviceBytesPerBuffer = v.fineBytesPerBuffer + v.coarseBytesPerBufferTotal;
        v.deviceBytesTotal     = v.deviceBytesPerBuffer * v.buffers;
        return v;
    }

    PageHandle* SvoManager::getPage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);
        auto it = m_pages.find(encodeKey(cx, cy, cz));
        return (it != m_pages.end()) ? &it->second : nullptr;
    }

    bool SvoManager::freePage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);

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

        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            const uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            if (wave41Tracing()) tracePhysicalMapping(0,macroIdx,m_hostPageTable[macroIdx],SVO_PAGE_EMPTY);
            m_hostPageTable[macroIdx] = SVO_PAGE_EMPTY;
            markTableEntryDirty(macroIdx);
            ++m_tableVersion;
        }

        return true;
    }

    uint32_t SvoManager::retirePage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);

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

        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            const uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            if (wave41Tracing()) tracePhysicalMapping(0,macroIdx,m_hostPageTable[macroIdx],SVO_PAGE_EMPTY);
            m_hostPageTable[macroIdx] = SVO_PAGE_EMPTY;
            markTableEntryDirty(macroIdx);
            ++m_tableVersion;
        }

        return pageIndex;
    }

    void SvoManager::releasePageIndex(uint32_t pageIndex) {
        std::lock_guard<std::mutex> lk(m_mutex);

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

    bool SvoManager::mipSlice(uint32_t lod, uint32_t pageIndex,
                              CUdeviceptr& outPtr, size_t& outBytes) const {
        outPtr = 0;
        outBytes = 0;

        if (lod >= SVO_LEGACY_LODS || !m_lodPools[lod]) return false;

        if (pageIndex >= m_poolPages) {
            LOG_ERROR("[SvoManager] page index {} is outside the mip chain's {} pages. The mip "
                      "pools are indexed by page index, so this would read or write past them.",
                      pageIndex, m_poolPages);
            return false;
        }

        outBytes = getLodPageBytes(lod);
        outPtr   = m_lodPools[lod] + (size_t)pageIndex * outBytes;
        return true;
    }

    void SvoManager::clearMipChain(uint32_t pageIndex, CUstream stream) const {
        for (uint32_t lod = 0; lod < SVO_LEGACY_LODS; ++lod) {
            CUdeviceptr ptr = 0;
            size_t      bytes = 0;
            if (!mipSlice(lod, pageIndex, ptr, bytes)) continue;
            cuMemsetD8Async(ptr, 0, bytes, stream);
        }
    }

    void SvoManager::clearPage(uint32_t pageIndex, uint32_t lod, CUstream stream) const {
        CUdeviceptr ptr = 0;
        size_t      bytes = 0;
        if (!mipSlice(lod, pageIndex, ptr, bytes)) return;

        CUDA_CHECK(cuMemsetD8Async(ptr, 0, bytes, stream));
    }

    void SvoManager::clearAll(CUstream stream) {
        std::lock_guard<std::mutex> lk(m_mutex);

        for (uint32_t lod = 0; lod < SVO_LEGACY_LODS; ++lod) {
            if (m_lodPools[lod]) {
                CUDA_CHECK(cuMemsetD8Async(m_lodPools[lod], 0, m_lodCapacities[lod], stream));
            }
        }

        for (uint32_t b = 0; b < 2 && m_tableSizeBytes; ++b) {
            if (!m_devicePageTable[b]) continue;
            CUDA_CHECK(cuMemsetD32Async(m_devicePageTable[b], SVO_PAGE_EMPTY,
                                        m_tableSizeBytes / sizeof(uint32_t), stream));
        }
        if (m_hostPageTable) {
            std::fill_n(m_hostPageTable, (size_t)m_gridX * m_gridY * m_gridZ, SVO_PAGE_EMPTY);

            markWholeTableDirty();
        }

        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            if (!m_coarsePool[lod]) continue;

            // Coarse cascades alias m_lodPools[0], already cleared at its
            // physical capacity above. Their virtual grid can be larger.
            for (uint32_t b = 0; b < 2; ++b) {
                CUDA_CHECK(cuMemsetD32Async(m_coarseDeviceTable[lod][b], SVO_PAGE_COMPRESSED,
                                            m_coarseTableCells[lod], stream));
                m_coarseDirtyBegin[lod][b] = SIZE_MAX;
                m_coarseDirtyEnd[lod][b]   = 0;
            }
            std::fill_n(m_coarseHostTable[lod], m_coarseTableCells[lod], SVO_PAGE_COMPRESSED);
        }

        m_pages.clear();
        m_freePages.clear();
        m_nextFreePageIndex = 0;

        ++m_tableVersion;

        m_newDensity.clear();
        m_newDensityResync = true;

        LOG_INFO("[SvoManager] Voxel storage cleared: {} legacy mip pools and {} coarse cascades "
                 "zeroed, page table reset to EMPTY, page pool rewound to 0 of {}.",
                 SVO_LEGACY_LODS, SVO_MAX_LODS - 1, m_maxPages);
    }

    void SvoManager::markPageSolid(int32_t cx, int32_t cy, int32_t cz) const {
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            if (wave41Tracing()) tracePhysicalMapping(0,macroIdx,m_hostPageTable[macroIdx],SVO_PAGE_SOLID);
            m_hostPageTable[macroIdx] = SVO_PAGE_SOLID;
            markTableEntryDirty(macroIdx);
            noteChunkGainedDensity(macroIdx);
            ++m_tableVersion;
        }
    }

    void SvoManager::markPageFallback(int32_t cx, int32_t cy, int32_t cz) const {
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            if (wave41Tracing()) tracePhysicalMapping(0,macroIdx,m_hostPageTable[macroIdx],SVO_PAGE_FALLBACK);
            m_hostPageTable[macroIdx] = SVO_PAGE_FALLBACK;
            markTableEntryDirty(macroIdx);
            ++m_tableVersion;
        }
    }

    uint32_t SvoManager::reservePageIndex(CUstream stream) {
        m_poolArenaOwned = true;

        uint32_t pageIndex;
        if (!m_freePages.empty()) {
            pageIndex = m_freePages.back();
            m_freePages.pop_back();
        } else {
            pageIndex = m_unifiedPool ? m_unifiedPool->acquire(0) : memory::kInvalidPage;
            if (pageIndex == memory::kInvalidPage) {
                LOG_ERROR("[SvoManager] reservePageIndex: the unified pool has no free page; "
                          "every one of its {} is held.", m_poolPages);
                return UINT32_MAX;
            }
        }

        clearMipChain(pageIndex, stream);
        return pageIndex;
    }

    void SvoManager::computeCoarseGrids() {
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            const CoarseGrid grid = coarseGridFor(m_gridX, m_gridY, m_gridZ, lod);
            m_coarseGrid[lod][0] = grid.x;
            m_coarseGrid[lod][1] = grid.y;
            m_coarseGrid[lod][2] = grid.z;
            for (uint32_t b = 0; b < 2; ++b) {
                m_coarseDirtyBegin[lod][b] = SIZE_MAX;
                m_coarseDirtyEnd[lod][b]   = 0;
            }
        }
    }

    bool SvoManager::initializeCoarseCascade(uint32_t lod) {
        if (lod == 0 || lod >= SVO_MAX_LODS) {
            LOG_ERROR("[SvoManager] initializeCoarseCascade({}): only cascades 1..{} are coarse.",
                      lod, SVO_MAX_LODS - 1);
            return false;
        }
        if (m_coarsePool[lod]) return true;

        const size_t cells = coarseTableCells(m_gridX, m_gridY, m_gridZ, lod);
        if (cells == 0) return false;

        const uint32_t pageCount = static_cast<uint32_t>(cells);

        m_coarseTableCells[lod] = cells;
        m_coarsePageCount[lod]  = pageCount;
        m_coarseNextPage[lod]   = 0;

        const size_t tableBytes = cells * sizeof(uint32_t);

        if (!m_unifiedPool || !m_unifiedPool->isReady()) {
            LOG_ERROR("[SvoManager] initializeCoarseCascade({}): the unified pool is not up.", lod);
            return false;
        }

        m_coarsePool[lod] = m_unifiedPool->base();

        for (uint32_t b = 0; b < 2; ++b) {
            CUDA_CHECK(cuMemAlloc(&m_coarseDeviceTable[lod][b], tableBytes));
            CUDA_CHECK(cuMemsetD32(m_coarseDeviceTable[lod][b], SVO_PAGE_COMPRESSED, cells));
            m_coarseDirtyBegin[lod][b] = SIZE_MAX;
            m_coarseDirtyEnd[lod][b]   = 0;
        }

        CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_coarseHostTable[lod]), tableBytes));
        std::fill_n(m_coarseHostTable[lod], cells, SVO_PAGE_COMPRESSED);

        LOG_INFO("[SvoManager] Coarse cascade {} up: {}x{}x{} groups ({} cells, {:.2f} MB table x2), "
                 "at most {} pages ({:.2f} MB of the unified pool if every group were resident), "
                 "{} chunks per page",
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

        if (!coarseCascadeReady(lod)) {
            if (lod >= SVO_LEGACY_LODS) return s;

            s.pageTable = m_devicePageTable[m_tableFront];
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

        s.pageTable = m_coarseDeviceTable[lod][m_tableFront];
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

    void SvoManager::refreshParentChains(CUstream stream) {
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
                if (!coarseCascadeReady(lod)) continue;

                ParentGpu& p = chain[count++];
                p.pageTable = m_coarseDeviceTable[lod][m_tableFront];
                p.pool      = m_coarsePool[lod];
                p.gridX     = m_coarseGrid[lod][0];
                p.gridY     = m_coarseGrid[lod][1];
                p.gridZ     = m_coarseGrid[lod][2];
                p.pageDim   = kCoarsePageDim;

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

            CUDA_CHECK(traffic::h2d(traffic::Table, 302, m_dParentChain[base], chain,
                                         sizeof(ParentGpu) * count, stream));
        }
    }

    uint32_t SvoManager::reserveCoarsePageIndex(uint32_t lod, CUstream stream) {
        if (!coarseCascadeReady(lod)) return UINT32_MAX;

        const uint32_t pageIndex = m_unifiedPool ? m_unifiedPool->acquire(lod)
                                                 : memory::kInvalidPage;
        if (pageIndex == memory::kInvalidPage) {
            LOG_ERROR("[SvoManager] reserveCoarsePageIndex({}): the unified pool has no free "
                      "page; every one of its {} is held.", lod, m_poolPages);
            return UINT32_MAX;
        }
        ++m_coarseNextPage[lod];

        cuMemsetD8Async(m_coarsePool[lod] + static_cast<size_t>(pageIndex) * kCoarsePageBytes,
                        0, kCoarsePageBytes, stream);
        return pageIndex;
    }

    bool SvoManager::setCoarsePageIndex(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex) {
        if (!coarseCascadeReady(lod)) return false;
        if (groupIndex >= m_coarseTableCells[lod]) return false;

        if (!svoPageIsResident(pageIndex) ||
            !m_unifiedPool || m_unifiedPool->ownerOf(pageIndex) != lod) {
            LOG_ERROR("[SvoManager] setCoarsePageIndex(lod {}, group {}) refused: page {} is not "
                      "held by that cascade (owner {}).",
                      lod, groupIndex, pageIndex,
                      m_unifiedPool ? m_unifiedPool->ownerOf(pageIndex) : 0xFFu);
            return false;
        }

        if (wave41Tracing()) tracePhysicalMapping(lod,groupIndex,m_coarseHostTable[lod][groupIndex],pageIndex);
        m_coarseHostTable[lod][groupIndex] = pageIndex;
        markCoarseEntryDirty(lod, groupIndex);
        return true;
    }

    void SvoManager::markCoarsePageCompressed(uint32_t lod, uint32_t groupIndex) {
        if (!coarseCascadeReady(lod)) return;
        if (groupIndex >= m_coarseTableCells[lod]) return;

        if (wave41Tracing()) tracePhysicalMapping(lod,groupIndex,m_coarseHostTable[lod][groupIndex],SVO_PAGE_COMPRESSED);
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

        const uint32_t back = m_tableFront ^ 1u;
        if (m_coarseDirtyBegin[lod][back] >= m_coarseDirtyEnd[lod][back]) return;

        const size_t first     = m_coarseDirtyBegin[lod][back];
        const size_t offsetBytes = first * sizeof(uint32_t);
        const size_t spanBytes   = (m_coarseDirtyEnd[lod][back] - first) * sizeof(uint32_t);
        CUDA_CHECK(traffic::h2d(traffic::Table, 303, m_coarseDeviceTable[lod][back] + offsetBytes,
                                     m_coarseHostTable[lod] + first,
                                     spanBytes, stream));

        m_coarseDirtyBegin[lod][back] = SIZE_MAX;
        m_coarseDirtyEnd[lod][back]   = 0;
    }

    void SvoManager::clearCoarsePage(uint32_t lod, uint32_t pageIndex, CUstream stream) const {
        if (lod == 0 || lod >= SVO_MAX_LODS || !m_coarsePool[lod]) return;

        if (!m_unifiedPool || m_unifiedPool->ownerOf(pageIndex) != lod) return;

        cuMemsetD8Async(m_coarsePool[lod] + static_cast<size_t>(pageIndex) * kCoarsePageBytes,
                        0, kCoarsePageBytes, stream);
    }

    void SvoManager::announceChunkMeshable(int32_t cx, int32_t cy, int32_t cz) const {
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            noteChunkGainedDensity((cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx);
        }
    }

    bool SvoManager::setPageIndexForChunk(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex,
                                          bool announceNewDensity) {
        if (cx < 0 || cx >= (int)m_gridX || cy < 0 || cy >= (int)m_gridY || cz < 0 || cz >= (int)m_gridZ) {
            return false;
        }

        if (!svoPageIsResident(pageIndex) || pageIndex >= m_poolPages ||
            (m_poolArenaOwned && (!m_unifiedPool || m_unifiedPool->ownerOf(pageIndex) != 0))) {
            LOG_ERROR("[SvoManager] setPageIndexForChunk({}, {}, {}) refused: {} is not a "
                      "valid page index (pool holds {}).", cx, cy, cz, pageIndex, m_poolPages);
            return false;
        }

        const uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
        const uint32_t previous = m_hostPageTable[macroIdx];
        if (wave41Tracing()) tracePhysicalMapping(0,macroIdx,m_hostPageTable[macroIdx],pageIndex);
        m_hostPageTable[macroIdx] = pageIndex;
        markTableEntryDirty(macroIdx);

        if (announceNewDensity && previous != SVO_PAGE_COMPRESSED) noteChunkGainedDensity(macroIdx);
        ++m_tableVersion;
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
            if (wave41Tracing()) tracePhysicalMapping(0,macroIdx,m_hostPageTable[macroIdx],SVO_PAGE_COMPRESSED);
            m_hostPageTable[macroIdx] = SVO_PAGE_COMPRESSED;
            markTableEntryDirty(macroIdx);
            ++m_tableVersion;
        }
    }

    bool SvoManager::stampPageTopology(int32_t cx, int32_t cy, int32_t cz, uint32_t state) const {
        if (cx < 0 || cx >= (int)m_gridX || cy < 0 || cy >= (int)m_gridY ||
            cz < 0 || cz >= (int)m_gridZ) {
            return false;
        }

        if (!svoPageIsPending(state)) return false;

        const uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;

        const uint32_t previous = m_hostPageTable[macroIdx];
        if (previous != SVO_PAGE_EMPTY && previous != SVO_PAGE_FALLBACK) return false;

        if (wave41Tracing()) tracePhysicalMapping(0,macroIdx,m_hostPageTable[macroIdx],state);
        m_hostPageTable[macroIdx] = state;
        markTableEntryDirty(macroIdx);
        ++m_tableVersion;

        return true;
    }

    SvoManager::TopologyAudit SvoManager::auditTopologyConservatism() const {
        TopologyAudit audit;
        if (!m_hostPageTable || m_gridX == 0 || m_gridY == 0 || m_gridZ == 0) return audit;

        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            if (coarseCascadeReady(lod)) ++audit.cascadesWalked;
        }

        for (uint32_t cy = 0; cy < m_gridY; ++cy) {
            for (uint32_t cz = 0; cz < m_gridZ; ++cz) {
                for (uint32_t cx = 0; cx < m_gridX; ++cx) {
                    const uint32_t macroIdx = cy * m_gridX * m_gridZ + cz * m_gridX + cx;
                    if (m_hostPageTable[macroIdx] == SVO_PAGE_EMPTY) continue;

                    ++audit.chunksNonEmpty;

                    for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
                        if (!coarseCascadeReady(lod)) continue;

                        const GroupRef group = coarseGroupOf((int32_t)cx, (int32_t)cy, (int32_t)cz,
                                                             lod, m_gridX, m_gridY, m_gridZ);
                        if (!group.valid) continue;

                        if (m_coarseHostTable[lod][group.index] != SVO_PAGE_EMPTY) continue;

                        ++audit.violations;
                        if (audit.firstViolationLod == SVO_MAX_LODS) {
                            audit.firstViolationLod   = lod;
                            audit.firstViolationChunk = macroIdx;
                        }
                    }
                }
            }
        }

        return audit;
    }

    bool SvoManager::stampCoarseTopology(uint32_t lod, uint32_t groupIndex, uint32_t state) {
        if (!coarseCascadeReady(lod)) return false;
        if (groupIndex >= m_coarseTableCells[lod]) return false;
        if (!svoPageIsPending(state)) return false;

        const uint32_t previous = m_coarseHostTable[lod][groupIndex];

        if (svoPageIsResident(previous)) return false;

        if (previous == SVO_PAGE_L2_AVAILABLE && state != SVO_PAGE_L2_AVAILABLE) return false;
        if (previous == state) return false;
        if (previous != SVO_PAGE_COMPRESSED && previous != SVO_PAGE_EMPTY) return false;

        if (wave41Tracing()) tracePhysicalMapping(lod,groupIndex,m_coarseHostTable[lod][groupIndex],state);
        m_coarseHostTable[lod][groupIndex] = state;
        markCoarseEntryDirty(lod, groupIndex);
        return true;
    }

    bool SvoManager::revokePageEntry(uint32_t lod, uint32_t unitIndex, uint32_t state) {
        if (!svoPageIsPending(state)) {
            LOG_ERROR("[SvoManager] revokePageEntry(lod {}, unit {}) refused state {:#x}: an "
                      "evicted entry must become COMPRESSED or L2_AVAILABLE. EMPTY is "
                      "authoritative 'nothing here' and would read as sky.",
                      lod, unitIndex, state);
            return false;
        }

        if (lod == 0) {
            const size_t cells = (size_t)m_gridX * m_gridY * m_gridZ;
            if (unitIndex >= cells || !m_hostPageTable) return false;

            if (!svoPageIsResident(m_hostPageTable[unitIndex])) return false;

            if (wave41Tracing()) tracePhysicalMapping(0,unitIndex,m_hostPageTable[unitIndex],state);
            m_hostPageTable[unitIndex] = state;
            markTableEntryDirty(unitIndex);
            ++m_tableVersion;
            return true;
        }

        if (!coarseCascadeReady(lod)) return false;
        if (unitIndex >= m_coarseTableCells[lod]) return false;

        if (!svoPageIsResident(m_coarseHostTable[lod][unitIndex])) return false;

        if (wave41Tracing()) tracePhysicalMapping(lod,unitIndex,m_coarseHostTable[lod][unitIndex],state);
        m_coarseHostTable[lod][unitIndex] = state;
        markCoarseEntryDirty(lod, unitIndex);
        ++m_tableVersion;
        return true;
    }

    bool SvoManager::initGlobalCanvas(renderer::renderTargetManager* rtManager, uint32_t resolution) {
        (void)rtManager;
        (void)resolution;

        // Heightmaps are off. A TerrainCanvas is a GPU texture that no CPU-side bound
        // describes, so a world containing one cannot be culled against its AST -- and the
        // vista's sparse rule is only worth having if it is exact. The engine is CSG/AST
        // only, and this is the one place that could have brought a heightfield back.
        LOG_WARN("[SvoManager] The terrain canvas is disabled. Density comes from the CSG "
                 "tree and durable layers alone, which is what lets the vista cull empty "
                 "space exactly rather than conservatively.");
        return false;
    }

}
