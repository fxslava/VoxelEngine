#pragma once

#include "compute/cuda/cudaGpuProfiler.h"
#include "compute/cudaManager.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/streaming/toroidalTable.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace compute::svo {
    // Window-to-arena device pointers returned by both pagers. Order the copy
    // before publishing the destination to readers. A host slot assignment
    // can precede completion of the copy.
    struct DeferredPageCopy {
        CUdeviceptr src = 0;
        CUdeviceptr dst = 0;

        bool pending() const { return src != 0 && dst != 0; }
    };

    struct ToroidalPageCacheConfig {
        uint32_t cascades = SVO_MAX_LODS;

        // Dimension in cascade units. The window origin and width must align to
        // kSectorEdge so every covered sector fits. cascadeWindowMinDim includes
        // the mesh halo and the worst sector snap.
        uint32_t pageCubeDim = cascadeWindowMinDim(kClipHalfExtentUnits);

        // World dimensions in base chunks. Unknown extents use the full cube.
        uint32_t worldGridX = 0, worldGridY = 0, worldGridZ = 0;
    };

    struct ToroidalPageCacheStats {
        uint64_t hits   = 0;
        uint64_t misses = 0;

        // A sparse sector can supply fewer than kPagesPerSector pages.
        uint64_t sectorsFilled = 0;
        uint64_t pagesFilled   = 0;

        // Slots dropped during origin shifts.
        uint64_t windowDrops = 0;

        uint64_t originShifts = 0;
    };

    // Per-cascade windows of decoded density. Streaming fills the cubes.
    // Pagers look up a page by its coordinates in cascade units.
    class ToroidalPageCache {
    public:
        bool initialize(CudaManager* cuda, const ToroidalPageCacheConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_pool != 0; }

        // Reader release is separate from the streamer's availability event.
        // Record immediately after the final DtoD copy, before meshing.
        void releaseRead(CUstream reader);
        void beforeOverwrite(CUstream writer);
        uint32_t cascades() const { return m_cascades; }

        // Window dimensions can shrink with the cascade's world extent.
        uint32_t pageCubeDim(uint32_t lod) const {
            return lod < m_cascades ? m_dim[lod] : 0u;
        }
        uint32_t pageCubeDim() const { return m_config.pageCubeDim; }

        // Largest allocated dimension across cascades.
        uint32_t maxPageCubeDim() const { return m_maxDim; }

        CUdeviceptr poolBase() const { return m_pool; }

        size_t vramBytes() const { return (size_t)m_slotTotal * SVO_PAGE_VOXELS; }

        const compute::streaming::ToroidalTable* cube(uint32_t lod) const {
            return lod < m_cascades ? &m_cube[lod] : nullptr;
        }

        // The sector table also tracks sparse and absent sectors. A missing
        // page alone cannot tell the streamer whether a sector was processed.
        const compute::streaming::ToroidalTable* sectorCube(uint32_t lod) const {
            return lod < m_cascades ? &m_sectorCube[lod] : nullptr;
        }

        // Zero indicates an unavailable page. Use findChunk to classify misses.
        CUdeviceptr find(uint32_t lod, int32_t cx, int32_t cy, int32_t cz) const;

        bool holds(uint32_t lod, int32_t cx, int32_t cy, int32_t cz) const;

        // Page supplies the source address. Hole means an unbound cell inside
        // the window, including unwritten cells in sparse sectors. Outside means
        // the coordinate is uncovered or the requested cascade is unavailable.
        enum class WindowResidency : uint8_t { Page = 0, Hole, Outside };

        WindowResidency findChunk(uint32_t lod, int32_t cx, int32_t cy, int32_t cz,
                                  CUdeviceptr& outSource) const;

        // Move in cascade units, snapping to sector boundaries and clamping
        // each axis with known world extent.
        uint32_t setOrigin(uint32_t lod, int32_t ox, int32_t oy, int32_t oz);

        // Visit unanswered sectors in the current window.
        template <class OnSector>
        uint32_t forEachDirtySector(uint32_t lod, OnSector&& fn) const {
            if (lod >= m_cascades) return 0;
            return m_sectorCube[lod].forEachHole(
                [&](uint32_t, int32_t sx, int32_t sy, int32_t sz) { fn(sx, sy, sz); });
        }

        // Supply destination indices in ascending order of set occupancy bits,
        // matching the packed order required by SectorDecodeRequest.
        bool claimSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                         uint64_t occupancy, std::vector<uint32_t>& outPageIndices);

        // Rollback for a failed decode. Clear both page and sector bindings.
        void releaseSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                           uint64_t occupancy);

        // Mark a known absent sector answered without creating page bindings.
        void markSectorAbsent(uint32_t lod, int32_t sx, int32_t sy, int32_t sz);

        bool sectorAnswered(uint32_t lod, int32_t sx, int32_t sy, int32_t sz) const {
            return lod < m_cascades && m_sectorCube[lod].holds(sx, sy, sz);
        }

        void noteFilled(uint32_t sectors, uint32_t pages) {
            m_stats.sectorsFilled += sectors;
            m_stats.pagesFilled   += pages;
        }

        void invalidate();

        const ToroidalPageCacheStats& stats() const { return m_stats; }

    private:
        // Cascades share a flat page pool. Their varying dimensions require
        // an explicit base offset per cascade.
        uint32_t pageIndexOf(uint32_t lod, uint32_t slot) const {
            return m_slotBase[lod] + slot;
        }

        // How wide this cascade's window has to be: the requested dimension, capped at the
        // world rounded up to a whole number of sectors, floored at one sector.
        uint32_t dimFor(uint32_t lod) const;

        CudaManager* m_cuda = nullptr;
        CUdeviceptr  m_pool = 0;

        CUevent m_readsDone = nullptr;
        bool m_hasReaders = false;
        ToroidalPageCacheConfig m_config;
        mutable ToroidalPageCacheStats  m_stats;

        uint32_t m_cascades = 0;
        uint32_t m_maxDim   = 0;
        uint32_t m_slotTotal = 0;

        std::vector<uint32_t> m_dim;        // units per axis, per cascade
        std::vector<uint32_t> m_slotBase;   // first flat page index of each cascade

        // Track processed sectors independently of individual page occupancy.
        std::vector<compute::streaming::ToroidalTable> m_cube;
        std::vector<compute::streaming::ToroidalTable> m_sectorCube;
    };

    struct VoxelLayerCacheConfig {
        // Capacity in individual pages. Sector siblings need separate demand.
        uint32_t slotCount = kPagesPerSector * 32;   // 32 sectors, 64 MiB

        // Separate byte budget for compressed containers. Decoded pages use slotCount.
        size_t gpuBitstreamCacheBytes = 64ull * 1024 * 1024;
    };

    struct VoxelLayerCacheStats {
        uint64_t hits = 0;
        uint64_t decodes = 0;
        uint64_t pagesUnpacked = 0;
        uint64_t evictions = 0;
        uint64_t misses = 0;
        uint64_t refusals = 0;

        uint64_t sectorFaults = 0;

        uint64_t bitstreamHits = 0;
        uint64_t bitstreamUploads = 0;
        uint64_t bitstreamUploadedBytes = 0;
        uint64_t chunksSkipped = 0;
    };

    class VoxelLayerCache {
    public:
        bool initialize(CudaManager* cuda, SectorBitstreamStore* store,
                        const SectorSpace* space,
                        const VoxelLayerCacheConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_pool != 0; }

        CUdeviceptr acquire(uint32_t macroIdx, CUstream stream);

        // Borrow the geometry profiler for decode work on the compositor's stream.
        void setGpuProfiler(CudaGpuProfiler* profiler) { m_gpuProfiler = profiler; }

        void setSectorFaultHandler(std::function<bool(uint32_t lod, uint32_t sectorIndex)> fn) {
            m_onSectorMiss = std::move(fn);
        }

        bool pin(uint32_t macroIdx)   { return m_arena.pin(macroIdx); }
        bool unpin(uint32_t macroIdx) { return m_arena.unpin(macroIdx); }

        void tick() { m_arena.tick(); }

        void invalidate();

        const DensityArena& arena() const { return m_arena; }

        // Read these counters directly from the decoder.
        VoxelLayerCacheStats stats() const;

        const GpuBitstreamCache& bitstreams() const { return m_bitstreams; }

        // RAW layers bypass the compressed cache.
        bool bypassesBitstreamCache() const { return m_bypassesBitstreams; }

        size_t vramBytes() const {
            return (size_t)m_slotPages.size() * SVO_PAGE_VOXELS + m_bitstreams.capacityBytes();
        }

    private:
        CUdeviceptr faultInSector(uint32_t macroIdx, uint32_t slot, CUstream stream);

        CUdeviceptr pageAddress(uint32_t slot) const {
            return m_pool + (size_t)slot * SVO_PAGE_VOXELS;
        }

        CudaManager*          m_cuda  = nullptr;
        SectorBitstreamStore* m_store = nullptr;
        const SectorSpace*    m_space = nullptr;

        VoxelLayerCacheConfig m_config;
        VoxelLayerCacheStats  m_stats;

        std::function<bool(uint32_t, uint32_t)> m_onSectorMiss;

        CudaGpuProfiler* m_gpuProfiler = nullptr;

        // Layer decode slots are private to the layer. Scan for free slots first,
        // then for evictable occupants in round-robin order.
        class RoundRobinSlots final : public IArenaResidency {
        public:
            void attach(DensityArena* arena, uint32_t slots) {
                m_arena = arena;
                m_slots = slots;
                m_cursor = 0;
                m_occupied.assign(slots, 0u);
            }

            uint32_t chooseSlot(uint32_t) override;

            void onBound(uint32_t, uint32_t slot) override {
                if (slot < m_occupied.size()) m_occupied[slot] = 1u;
            }
            void onUnbound(uint32_t, uint32_t slot) override {
                if (slot < m_occupied.size()) m_occupied[slot] = 0u;
            }

        private:
            DensityArena* m_arena = nullptr;
            uint32_t      m_slots = 0;
            uint32_t      m_cursor = 0;
            std::vector<uint8_t> m_occupied;
        };

        RoundRobinSlots m_slotPolicy;

        DensityArena m_arena;
        SectorDecoder m_decoder;

        // Optional compressed-container cache. RAW layers allocate no ring.
        GpuBitstreamCache m_bitstreams;

        bool m_bypassesBitstreams = false;

        CUdeviceptr m_pool = 0;

        std::vector<uint32_t> m_slotPages;

        std::vector<uint32_t> m_faultPages;
    };

}
