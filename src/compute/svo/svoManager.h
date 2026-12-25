#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/mcContracts.h"

#include "compute/svo/svoWorldConfig.h"
#include <cuda.h>
#include <cstdint>
#include <DirectXMath.h>
#include <unordered_map>
#include <mutex>
#include <vector>
#include <memory>

namespace compute::memory { class UnifiedPagePool; }

#include "rhi/resources/gpuTexture.h"

namespace renderer {
    class renderTargetManager;
}

namespace compute::svo {
    class MeshBuilder;

    class TerrainCanvas;

    struct PageHandle {
        uint32_t    pageIndex = 0;
        int32_t     cx = 0, cy = 0, cz = 0;
        bool        isDirty = false;
    };

    class SvoManager {
    public:
        SvoManager();
        ~SvoManager();

        bool initialize(CudaManager* cuda, uint32_t maxPages, const SvoWorldConfig& config);

        void destroy();

		float getGlobalHeightScale() const { return m_globalHeightScale; }

        bool initGlobalCanvas(renderer::renderTargetManager* rtManager, uint32_t resolution);

        TerrainCanvas* getTerrainCanvas() const { return m_canvas.get(); }


        CUtexObject getGlobalHeightmapCuda() const { return m_globalTexture; }
        CUsurfObject getGlobalHeightmapSurface() const { return m_globalSurface; }

        uint32_t    getGlobalHeightmapSrv() const { return m_globalSrvIdx; }

        PageHandle* allocPage(int32_t cx, int32_t cy, int32_t cz);

        PageHandle* getPage(int32_t cx, int32_t cy, int32_t cz);

        bool freePage(int32_t cx, int32_t cy, int32_t cz);

        uint32_t pagesInUse() const;

        void collectResidentChunks(std::vector<PageHandle>& out) const;

        uint32_t retirePage(int32_t cx, int32_t cy, int32_t cz);

        void releasePageIndex(uint32_t pageIndex);

        void markPageSolid(int32_t cx, int32_t cy, int32_t cz) const;

        void markPageFallback(int32_t cx, int32_t cy, int32_t cz) const;

        void markPageCompressed(int32_t cx, int32_t cy, int32_t cz) const;

        bool stampPageTopology(int32_t cx, int32_t cy, int32_t cz, uint32_t state) const;

        // Rule: a node that holds anything makes every cascade above it read non-empty.
        // EMPTY is a licence to draw nothing, so a parent that says EMPTY over a child
        // that has geometry is a hole waiting for the first camera far enough away to ask
        // for the parent instead of the child.
        //
        // The coarse tables satisfy this by CONSTRUCTION rather than by maintenance: they
        // are born SVO_PAGE_COMPRESSED and no path writes EMPTY into them, so no parent can
        // ever be less conservative than its children. This audit is what holds that
        // property down, and it is why there is no ancestor-stamping pass to go wrong.
        struct TopologyAudit {
            uint32_t chunksNonEmpty = 0;
            uint32_t cascadesWalked = 0;

            // A (chunk, cascade) pair where the chunk is non-empty and its group is not.
            uint32_t violations = 0;

            uint32_t firstViolationLod   = SVO_MAX_LODS;
            uint32_t firstViolationChunk = UINT32_MAX;

            bool conservative() const { return violations == 0; }
        };

        // Walks LOD0 and checks the closure above. O(chunks * cascades) and host-only:
        // this is an assertion for tests and for a diagnostics dump, not a per-frame cost.
        TopologyAudit auditTopologyConservatism() const;

        uint32_t reservePageIndex(CUstream stream);

        memory::UnifiedPagePool* unifiedPool() const { return m_unifiedPool.get(); }

        bool isPoolArenaOwned() const { return m_poolArenaOwned; }

        void setPoolArenaOwned(bool owned) { m_poolArenaOwned = owned; }

        bool setPageIndexForChunk(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex,
                                  bool announceNewDensity = true);

        void announceChunkMeshable(int32_t cx, int32_t cy, int32_t cz) const;

        void clearPage(uint32_t pageIndex, uint32_t lod, CUstream stream) const;

        void clearAll(CUstream stream);

        void flushTableToGPU(CUstream stream);

        void flipPageTables(CUstream stream);

        CUdeviceptr getPageTable() const { return m_devicePageTable[m_tableFront]; }
        const uint32_t* getHostPageTable() const { return m_hostPageTable; }

        struct PageTableVram {
            size_t fineBytesPerBuffer = 0;
            size_t coarseBytesPerBuffer[SVO_MAX_LODS] = { 0 };
            size_t coarseBytesPerBufferTotal = 0;

            size_t deviceBytesPerBuffer = 0;
            size_t deviceBytesTotal     = 0;

            size_t hostPinnedBytes = 0;

            uint32_t buffers        = 2;
            uint32_t coarseCascades = 0;
        };

        PageTableVram pageTableVram() const;

        bool initializeCoarseCascade(uint32_t lod);

        bool coarseCascadeReady(uint32_t lod) const {
            return lod > 0 && lod < SVO_MAX_LODS && m_coarsePool[lod] != 0;
        }

        CUdeviceptr getCoarsePageTable(uint32_t lod) const {
            return (lod < SVO_MAX_LODS) ? m_coarseDeviceTable[lod][m_tableFront] : 0;
        }

        CUdeviceptr getCoarsePool(uint32_t lod) const {
            return (lod < SVO_MAX_LODS) ? m_coarsePool[lod] : 0;
        }

        uint32_t getCoarseGridX(uint32_t lod) const { return dimOf(lod, 0); }
        uint32_t getCoarseGridY(uint32_t lod) const { return dimOf(lod, 1); }
        uint32_t getCoarseGridZ(uint32_t lod) const { return dimOf(lod, 2); }

        uint32_t getCoarsePageCount(uint32_t lod) const {
            return (lod < SVO_MAX_LODS) ? m_coarsePageCount[lod] : 0;
        }

        struct LodSampling {
            CUdeviceptr pageTable = 0;
            CUdeviceptr pool      = 0;
            uint32_t gridX = 0, gridY = 0, gridZ = 0;

            uint32_t dim = 0;

            bool coarse = false;

            CUdeviceptr parents = 0;
            uint32_t    parentCount = 0;
        };

        LodSampling samplingFor(uint32_t lod) const;

        void refreshParentChains(CUstream stream);

        uint32_t reserveCoarsePageIndex(uint32_t lod, CUstream stream);

        bool setCoarsePageIndex(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex);

        void markCoarsePageCompressed(uint32_t lod, uint32_t groupIndex);

        bool stampCoarseTopology(uint32_t lod, uint32_t groupIndex, uint32_t state);

        bool revokePageEntry(uint32_t lod, uint32_t unitIndex, uint32_t state);

        uint32_t unitGridX(uint32_t lod) const { return lod == 0 ? m_gridX : dimOf(lod, 0); }
        uint32_t unitGridY(uint32_t lod) const { return lod == 0 ? m_gridY : dimOf(lod, 1); }
        uint32_t unitGridZ(uint32_t lod) const { return lod == 0 ? m_gridZ : dimOf(lod, 2); }

        void flushCoarseTableToGPU(uint32_t lod, CUstream stream);

        void clearCoarsePage(uint32_t lod, uint32_t pageIndex, CUstream stream) const;

        uint32_t coarsePageState(uint32_t lod, uint32_t groupIndex) const;

        uint64_t getTableVersion() const { return m_tableVersion; }

        bool drainChunksWithNewDensity(std::vector<uint32_t>& out);

        void requestDensityRescan() {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_newDensity.clear();
            m_newDensityResync = true;
        }

        CUdeviceptr getVoxelPool(uint32_t lod = 0) const { return (lod < SVO_LEGACY_LODS) ? m_lodPools[lod] : 0; }

        uint32_t mipCapacityPages() const { return m_poolPages; }

        uint32_t getMaxPages() const { return m_maxPages; }
        bool pageExists(int32_t cx, int32_t cy, int32_t cz) const;
        uint32_t pageCount() const;

        const SvoWorldConfig& getWorldConfig() const { return m_config; }
        uint32_t getGridX() const { return m_gridX; }
        uint32_t getGridY() const { return m_gridY; }
        uint32_t getGridZ() const { return m_gridZ; }

    private:
        static uint64_t encodeKey(int32_t cx, int32_t cy, int32_t cz) {
            return ((uint64_t)(cx & 0x1FFFFF))
                 | ((uint64_t)(cy & 0x1FFFFF) << 21)
                 | ((uint64_t)(cz & 0x1FFFFF) << 42);
        }

    private:
        CudaManager* m_cuda    = nullptr;
        SvoWorldConfig m_config;

        CUdeviceptr  m_lodPools[SVO_LEGACY_LODS] = { 0 };
        size_t       m_lodCapacities[SVO_LEGACY_LODS] = { 0 };

        uint32_t     m_poolPages = 0;

        bool mipSlice(uint32_t lod, uint32_t pageIndex,
                      CUdeviceptr& outPtr, size_t& outBytes) const;

        void clearMipChain(uint32_t pageIndex, CUstream stream) const;

        uint32_t     m_nextFreePageIndex = 0;
        uint32_t     m_maxPages = 128 * 128;

        std::vector<uint32_t> m_freePages;

        uint32_t* m_hostPageTable   = nullptr;

        CUdeviceptr m_devicePageTable[2] = { 0, 0 };

        uint32_t m_tableFront = 0;

        uint32_t     m_gridX = 0, m_gridY = 0, m_gridZ = 0;
        size_t       m_tableSizeBytes  = 0;

        mutable uint64_t m_tableVersion = 0;

        mutable size_t m_dirtyBegin[2] = { SIZE_MAX, SIZE_MAX };
        mutable size_t m_dirtyEnd[2]   = { 0, 0 };

        bool m_poolArenaOwned = false;

        uint32_t    m_coarseGrid[SVO_MAX_LODS][3] = {};
        uint32_t*   m_coarseHostTable[SVO_MAX_LODS]      = { nullptr };
        CUdeviceptr m_coarseDeviceTable[SVO_MAX_LODS][2] = { { 0 } };
        size_t      m_coarseTableCells[SVO_MAX_LODS]  = { 0 };
        CUdeviceptr m_coarsePool[SVO_MAX_LODS]        = { 0 };
        uint32_t    m_coarsePageCount[SVO_MAX_LODS]   = { 0 };
        uint32_t    m_coarseNextPage[SVO_MAX_LODS]    = { 0 };

        std::unique_ptr<memory::UnifiedPagePool> m_unifiedPool;

        CUdeviceptr m_dParentChain[SVO_MAX_LODS]      = { 0 };
        uint32_t    m_parentChainCount[SVO_MAX_LODS]  = { 0 };

        mutable size_t m_coarseDirtyBegin[SVO_MAX_LODS][2] = {};
        mutable size_t m_coarseDirtyEnd[SVO_MAX_LODS][2]   = {};

        uint32_t dimOf(uint32_t lod, uint32_t axis) const {
            return (lod < SVO_MAX_LODS) ? m_coarseGrid[lod][axis] : 0;
        }

        void computeCoarseGrids();

        void markCoarseEntryDirty(uint32_t lod, size_t cell) const {
            for (uint32_t b = 0; b < 2; ++b) {
                if (cell < m_coarseDirtyBegin[lod][b]) m_coarseDirtyBegin[lod][b] = cell;
                if (cell + 1 > m_coarseDirtyEnd[lod][b]) m_coarseDirtyEnd[lod][b] = cell + 1;
            }
        }

        void markTableEntryDirty(size_t macroIdx) const {
            for (uint32_t b = 0; b < 2; ++b) {
                if (macroIdx < m_dirtyBegin[b]) m_dirtyBegin[b] = macroIdx;
                if (macroIdx + 1 > m_dirtyEnd[b]) m_dirtyEnd[b] = macroIdx + 1;
            }
        }

        void markWholeTableDirty() const {
            for (uint32_t b = 0; b < 2; ++b) {
                m_dirtyBegin[b] = 0;
                m_dirtyEnd[b]   = (size_t)m_gridX * m_gridY * m_gridZ;
            }
        }

        static constexpr size_t kMaxNewDensityQueued = 65536;

        mutable std::vector<uint32_t> m_newDensity;

        mutable bool m_newDensityResync = false;

        void noteChunkGainedDensity(uint32_t macroIdx) const {
            if (m_newDensityResync) return;
            if (m_newDensity.size() >= kMaxNewDensityQueued) {
                m_newDensity.clear();
                m_newDensityResync = true;
                return;
            }
            m_newDensity.push_back(macroIdx);
        }

        std::unique_ptr<TerrainCanvas> m_canvas;
        float m_globalHeightScale = 0.0f;
        rhi::gpuTexture* m_globalHeightmap = nullptr;
        CUexternalMemory m_extMemHeightmap = nullptr;
        CUmipmappedArray m_mipArrayHeightmap = nullptr;
        CUsurfObject     m_globalSurface = 0;
        CUtexObject      m_globalTexture = 0;
        uint32_t         m_globalSrvIdx = 0;


        std::unordered_map<uint64_t, PageHandle> m_pages;
        mutable std::mutex m_mutex;
    };

}
