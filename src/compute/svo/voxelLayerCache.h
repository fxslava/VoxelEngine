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
    struct ToroidalPageCacheConfig {
        uint32_t cascades = SVO_MAX_LODS;

        // ⚠️ IN CHUNKS PER AXIS, AND IT MUST BE A MULTIPLE OF kSectorEdge.
        //
        // A decode is a whole SECTOR -- 4x4x4 chunks -- so the 64 destinations have to be
        // an aligned 4^3 block of the torus, and they are exactly that when the dimension
        // divides by 4 and the origin is snapped to 4. Anything else scatters one sector's
        // chunks across the wrap and the decode writes half of them into whatever the
        // opposite face of the cube was holding.
        //
        // 8 is 2 sectors an axis: 512 slots, 16 MiB of VRAM per cascade, 176 MiB over the
        // eleven. Each cascade covers twice the world extent of the one below, so the
        // eleventh reaches 8 * 2^10 = 8192 chunks -- past any world this engine bakes.
        uint32_t pageCubeDim = 8;
    };

    struct ToroidalPageCacheStats {
        uint64_t hits   = 0;
        uint64_t misses = 0;

        // Sectors decoded into the cube, and the pages that came with them. A decode is
        // always 64 pages wide, so pagesFilled / sectorsFilled well under 64 means the
        // bake wrote sparse containers rather than that anything is wrong.
        uint64_t sectorsFilled = 0;
        uint64_t pagesFilled   = 0;

        // Slots the window shifted out from under. The ONLY eviction this cache has:
        // there is no LRU, no age, and no capacity pressure -- a page leaves because the
        // camera left, and for no other reason.
        uint64_t windowDrops = 0;

        uint64_t originShifts = 0;
    };

    // THE UNCOMPRESSED HALF OF THE STREAMING CACHE: 11 nested toroidal cubes of DECODED
    // 32 KiB pages, one cube per cascade, addressed by chunk coordinate.
    //
    // This is what makeResident() reads, and reading it is three modulos and a compare.
    // There is no fault path here at all -- a miss is a miss, and it is StreamingManager's
    // job to have filled the cell before the pager asked. That inversion is the point: the
    // old cache faulted, which meant the geometry tick could find itself doing a file read,
    // a CSG evaluation and a mip build inside what was nominally a lookup.
    //
    // NOT the same object as VoxelLayerCache below it. That one is per-layer, round-robin
    // and demand-faulted, and it is still what the AUTHORING path uses -- an in-memory
    // layer being voxelized has no window and no camera. This one belongs to the streamer.
    class ToroidalPageCache {
    public:
        bool initialize(CudaManager* cuda, const ToroidalPageCacheConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_pool != 0; }

        uint32_t cascades() const { return m_cascades; }
        uint32_t pageCubeDim() const { return m_config.pageCubeDim; }
        CUdeviceptr poolBase() const { return m_pool; }

        size_t vramBytes() const {
            return (size_t)m_cascades * m_slotsPerCascade * SVO_PAGE_VOXELS;
        }

        const compute::streaming::ToroidalTable* cube(uint32_t lod) const {
            return lod < m_cascades ? &m_cube[lod] : nullptr;
        }

        // THE O(1) LOOKUP. 0 means "not resident", which the caller must read as a hole and
        // never as empty space -- those are different answers and collapsing them has cost
        // this engine a hole and a re-request loop before.
        CUdeviceptr find(uint32_t lod, int32_t cx, int32_t cy, int32_t cz) const;

        bool holds(uint32_t lod, int32_t cx, int32_t cy, int32_t cz) const;

        // Move the window, in CHUNK coordinates at that cascade. The origin is snapped down
        // to a sector boundary so a covered sector is wholly covered.
        uint32_t setOrigin(uint32_t lod, int32_t ox, int32_t oy, int32_t oz);

        // Enumerate the SECTORS the window covers that nothing has answered for yet: the
        // dirty zone, in the granularity the disk is read in. fn(sx, sy, sz).
        template <class OnSector>
        uint32_t forEachDirtySector(uint32_t lod, OnSector&& fn) const {
            if (lod >= m_cascades) return 0;
            return m_sectorCube[lod].forEachHole(
                [&](uint32_t, int32_t sx, int32_t sy, int32_t sz) { fn(sx, sy, sz); });
        }

        // Claim the slots one sector decodes into. `occupancy` is the container's own slot
        // mask; the output is dense over its SET bits in ascending slot order, which is
        // exactly the order SectorDecodeRequest::pageIndices is indexed in.
        bool claimSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                         uint64_t occupancy, std::vector<uint32_t>& outPageIndices);

        // Everything the claim bound, unbound again. For a decode that was queued and then
        // failed: leaving the slots bound would report density that never arrived.
        void releaseSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                           uint64_t occupancy);

        // THE BAKE WROTE NOTHING HERE, and that is an answer rather than a failure. The
        // sector cell is claimed with no pages behind it, so the dirty sweep stops
        // proposing it -- without this, an absent sector is re-requested every tick for as
        // long as the window covers it, which is the shape the old queue's `absent`
        // counter existed to make visible.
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
        // The decoder addresses the whole pool with one flat page index, so a cascade's
        // slots are a contiguous run of it.
        uint32_t pageIndexOf(uint32_t lod, uint32_t slot) const {
            return lod * m_slotsPerCascade + slot;
        }

        CudaManager* m_cuda = nullptr;
        CUdeviceptr  m_pool = 0;

        ToroidalPageCacheConfig m_config;
        mutable ToroidalPageCacheStats  m_stats;

        uint32_t m_cascades = 0;
        uint32_t m_slotsPerCascade = 0;

        // TWO GRANULARITIES, AND BOTH ARE NEEDED. The chunk cube is what makeResident()
        // reads. The sector cube is what the streamer sweeps: a sparse container may hold
        // no chunk at its own corner, so "has this sector been answered" cannot be asked of
        // the chunk cube without re-reading an absent sector forever.
        std::vector<compute::streaming::ToroidalTable> m_cube;
        std::vector<compute::streaming::ToroidalTable> m_sectorCube;
    };

    struct VoxelLayerCacheConfig {
        // ⚠️ MUST BE SEVERAL WHOLE SECTORS, AND 64 WAS ONE.
        //
        // faultInSector() decodes an ENTIRE sector -- kPagesPerSector == 64 pages -- for a
        // caller that asked for one of them, betting that the neighbours will be wanted
        // soon. With 64 slots that bet could never pay: each fault filled the cache exactly
        // and evicted the whole of the previous one, so 64 pages were decoded and ~1 used,
        // over and over. Measured on voxelized_rebake.scene: 731 hits against 2110
        // evictions, 4253 acquires at 0.638 ms each, 22.6 ms a frame -- which was the whole
        // of Phase 3.
        //
        // Sized in SECTORS for that reason. A slot is SVO_PAGE_VOXELS (32 KiB), so this is
        // sectors * 64 * 32 KiB of VRAM.
        // 32 is the knee, measured on voxelized_rebake.scene (frame / acquire avg):
        //   1 sector  2 MiB  49.5 ms / 0.638 ms   <- one sector's decode evicts the last
        //   16        32     41.3   / 0.237
        //   32        64     37.8   / 0.167
        //   64       128     37.6   / 0.076
        // Past 32 the acquire keeps getting cheaper but the FRAME does not -- 0.2 ms for
        // another 64 MiB -- because something else has become the bound.
        uint32_t slotCount = kPagesPerSector * 32;   // 32 sectors, 64 MiB

        // VRAM held for COMPRESSED containers, which is a different currency: a decoded
        // sector is 2 MiB of pages, the container it came from is ~700 KiB. 64 MiB is
        // roughly 90 sectors, comfortably past the 32 the unpack cache above can hold
        // decoded -- so a container is still resident whenever any of its pages might be
        // wanted again, which is the only window in which keeping it pays.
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

        // What the container never had to cross the bus for, and what the GPU was told not
        // to bother decoding.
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

        // The GPU Compute lane, for the decode dispatch. Handed in rather than reached for,
        // the same as PingPongMeshCache: the profiler belongs to the geometry manager, and
        // the decode runs on whatever stream the compositor passes down.
        void setGpuProfiler(CudaGpuProfiler* profiler) { m_gpuProfiler = profiler; }

        void setSectorFaultHandler(std::function<bool(uint32_t lod, uint32_t sectorIndex)> fn) {
            m_onSectorMiss = std::move(fn);
        }

        bool pin(uint32_t macroIdx)   { return m_arena.pin(macroIdx); }
        bool unpin(uint32_t macroIdx) { return m_arena.unpin(macroIdx); }

        void tick() { m_arena.tick(); }

        void invalidate();

        const DensityArena& arena() const { return m_arena; }

        // Filled in from the decoder's own counters at read time, so the two cannot drift.
        VoxelLayerCacheStats stats() const;

        const GpuBitstreamCache& bitstreams() const { return m_bitstreams; }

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

        // The layer caches keep a round-robin of their own, permanently. They are
        // not the render cache: a layer slot holds decoded bitstream pages that
        // nothing outside this class can name, so there is no global ledger to
        // plan against and no cascade order to obey. The arena chooses no slot on
        // its own -- this is the smallest policy that can be handed one.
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

        // Compressed containers, resident in VRAM. The decoder pulls its input from here,
        // so a sector faulted twice is uploaded once -- and so a DirectStorage read has
        // somewhere to land that no consumer has to be told about.
        GpuBitstreamCache m_bitstreams;

        CUdeviceptr m_pool = 0;

        std::vector<uint32_t> m_slotPages;

        std::vector<uint32_t> m_faultSlots;
        std::vector<uint32_t> m_faultPages;
        std::vector<uint32_t> m_faultMacros;
    };

}
