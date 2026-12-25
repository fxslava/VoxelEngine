#pragma once

#include "compute/cuda/voxelDecoder.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cudaManager.h"
#include "compute/svo/bitstreamStore.h"
#include "compute/svo/cascadePageOwner.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/coordinatorResidency.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/renderPageUploads.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/voxelLayerCache.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    class VoxelLayerRegistry;
    class HostBitstreamStore final : public IBitstreamStore {
    public:
        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) override;
        const std::vector<uint8_t>* get(uint32_t macroIdx) const override;
        bool has(uint32_t macroIdx) const override;
        size_t totalBytes() const override { return m_bytes; }
        void clear() override { m_streams.clear(); m_bytes = 0; }
        size_t count() const { return m_streams.size(); }

    private:
        std::unordered_map<uint32_t, std::vector<uint8_t>> m_streams;
        size_t m_bytes = 0;
    };

    enum class ResidencyStatus : uint8_t {
        AlreadyResident = 0,
        Decoded,
        Cleared,
        Regenerated,
        ArenaFull,
        Invalid,

        // THE STREAMED ANSWER FOR "NOT HERE YET", and it is not a failure. The toroidal
        // window covers this chunk but nothing has filled it: the read is in flight, or the
        // bake wrote nothing there. Phase 3 must treat it as a HOLE and draw the coarser
        // ancestor -- never as empty space, and never as a reason to refuse the batch.
        Missing,
    };

    const char* toString(ResidencyStatus status);

    struct DensityPagerStats {
        uint64_t decodes = 0;
        uint64_t clears  = 0;
        uint64_t regenerations = 0;
        uint64_t encodes = 0;
        uint64_t encodeFailures = 0;
        uint64_t evictions = 0;
        uint64_t arenaFull = 0;

        uint64_t discards = 0;

        uint64_t visibilityRequests = 0;

        uint64_t sectorEncodes = 0;
        uint64_t sectorChunks  = 0;

        uint64_t sectorFaultIns   = 0;
        uint64_t sectorPrefetched = 0;

        uint64_t sectorPartials = 0;

        uint64_t forcedEvictions = 0;
        size_t   storedBytes = 0;

        uint64_t boundarySampleFaults = 0;

        uint64_t deferredAnnouncements = 0;

        // The streamed path. `streamHits` is a 32 KiB VRAM-to-VRAM copy out of the toroidal
        // cube; `streamMisses` is a hole reported to Phase 3. Neither touches the disk, the
        // CSG evaluator or the mip kernel -- if `decodes` and `regenerations` are climbing
        // in a streamed world, something is still falling through to the legacy path.
        uint64_t streamHits   = 0;
        uint64_t streamMisses = 0;

        // ⚠️ THE MISSES NO DISK BANDWIDTH REACHES, split out of streamMisses above. The
        // unit is not merely unfilled -- it is outside LOD0's window entirely, so it is
        // unreachable rather than late and a caller that keeps asking burns a request every
        // tick forever. CoarsePagerStats has carried this counter since the window was
        // sized to the vista's box; LOD0 could not tell the two apart at all until
        // ToroidalPageCache::findChunk made the distinction one answer instead of two
        // lookups. A step CHANGE here is the signal, not the floor -- the mesher's halo
        // sits one unit outside every unit being baked by design.
        uint64_t streamOutside = 0;

        // Misses the composer answered rather than reporting as holes: an edit, a banked
        // sector, or live CSG outside every baked footprint. In a fully baked world this
        // should be 0 -- a number that climbs there means the window is being second-
        // guessed, and the per-frame CSG cost is back.
        uint64_t composerFallbacks = 0;
    };

    struct DensityInvalidation {
        uint32_t macroIdx = UINT32_MAX;

        bool inWorld      = false;
        bool droppedPage  = false;
        bool erasedSector = false;
    };

    class DensityPager {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo,
                        const DensityArenaConfig& config = {},
                        IBitstreamStore* store = nullptr);
        void destroy();

        bool isReady() const { return m_cuda != nullptr; }

        using Regenerator = std::function<bool(int32_t cx, int32_t cy, int32_t cz,
                                               uint32_t pageIndex, CUstream stream)>;

        void setRegenerator(Regenerator regenerator);

        bool allowsDiscard() const { return static_cast<bool>(m_regenerate); }

        void setLayerRegistry(VoxelLayerRegistry* layers) { m_layers = layers; }
        // A live procedural base or overlapping layers require ordered composition.
        void setProceduralCoverage(std::function<bool()> fn) { m_hasProcedural = std::move(fn); }
        void setProvider(VoxelDataProvider* provider) { m_provider = provider; }
        VoxelDataProvider* provider() const { return m_provider; }
        const RenderUploadStats& uploadStats() const { return m_uploads.stats(); }

        enum class ResidencyPurpose : uint8_t {
            Requested = 0,
            BoundarySample,
        };

        ResidencyStatus makeResident(int32_t cx, int32_t cy, int32_t cz,
                                     uint32_t& outPageIndex, CUstream stream,
                                     ResidencyPurpose purpose = ResidencyPurpose::Requested);

        // ---- THE DEFERRED FORM, FOR A CALLER WITH HUNDREDS OF THEM --------------------
        //
        // Identical bookkeeping to makeResident() on the streamed path -- the same arena
        // acquire, the same eviction accounting, the same page-table write and the same
        // announce. A provider upload uses the explicit consumer stream. Toroidal copies
        // remain deferred, with one table flush per affected cascade.

        // ⚠️ THE PAGE IS NOT READABLE WHEN THIS RETURNS. The caller owes the returned copy
        // to copy_pages_batched_kernel and owes SvoManager a flushTableToGPU, in that order
        // and on the stream the consumer will read from, before anything samples the page.
        // VirtualGeometryManager::dispatchResidencyBatch() is the one caller and it does
        // both. The immediate form remains available for standalone visibility consumers.
        //
        // Why this exists: the streamed pagers decode nothing, so a grant IS a copy and a
        // table write. Issuing them one at a time spends a driver launch and a page-table
        // upload per neighbour of per chunk, which at 64 chunks x 11 neighbours is the
        // whole of the residency phase's CPU cost and none of its GPU work.
        enum class BatchedResidency : uint8_t {
            // Already in the arena and already filled. Nothing is owed.
            AlreadyResident = 0,

            // A slot was taken and the page table written; `outCopy` is owed.
            Deferred,

            // A hole. The window covers this chunk and the bytes have not landed, or it
            // does not cover it at all -- either way no slot was taken and nothing is owed.
            Missing,

            // ⚠️ NOT A HOLE. The window is not authoritative here (no baked coverage, or a
            // RAW layer on path B), so the composer is the only source and it needs a
            // stream. The caller must fall back to makeResident() for this chunk; batching
            // cannot swallow a CSG evaluation.
            NeedsComposer,
            Uploaded, // provider upload already ordered on the consumer stream
            Pending,  // authoritative bytes unavailable, withhold this mesh

            ArenaFull,
            Invalid,
        };

        BatchedResidency makeResidentBatched(int32_t cx, int32_t cy, int32_t cz,
                                             uint32_t& outPageIndex,
                                             DeferredPageCopy& outCopy,
                                             ResidencyPurpose purpose
                                                 = ResidencyPurpose::Requested,
                                             CUstream consumer = nullptr);

        bool slotIsGhostNeighbour(uint32_t slot) const {
            return slot < m_slotOwesAnnounce.size() && m_slotOwesAnnounce[slot] != 0;
        }

        bool pin(int32_t cx, int32_t cy, int32_t cz);
        bool unpin(int32_t cx, int32_t cy, int32_t cz);

        void notePageVisibility(const uint32_t* packedIds, uint32_t count);

        struct VisibilityResidencyConfig {
            bool enabled = true;

            uint32_t maxRequestsPerTick = 192;
        };

        void setVisibilityResidency(const VisibilityResidencyConfig& config) {
            m_visibility = config;
        }
        const VisibilityResidencyConfig& visibilityResidency() const { return m_visibility; }

        uint32_t takeVisibilityRequests(std::vector<uint32_t>& outMacroIdx, uint32_t max);

        uint32_t pendingVisibilityRequests() const {
            return static_cast<uint32_t>(m_visibleWanted.size());
        }

        const uint32_t* visibleByLod() const { return m_visibleByLod; }

        const std::vector<uint32_t>& lastVisiblePacked() const { return m_lastVisiblePacked; }

        DensityInvalidation invalidateChunk(int32_t cx, int32_t cy, int32_t cz);

        bool writeDurableChunk(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex,
                               CUstream stream);

        void update(CUstream stream);

        void resetResidency();

        const DensityArena& arena() const { return m_arena; }
        const DensityPagerStats& stats() const { return m_stats; }
        IBitstreamStore* store() const { return m_store; }

        void setStore(IBitstreamStore* store) { m_store = store ? store : &m_ownedStore; }

        void setSectorStore(SectorBitstreamStore* store, const CascadeSectorSpace* space) {
            m_sectorStore = (store && space) ? store : nullptr;
            m_sectorSpace = (store && space) ? space : nullptr;
        }

        SectorBitstreamStore* sectorStore() const { return m_sectorStore; }

        // WHERE THE COMPRESSED CONTAINERS LIVE IN VRAM. Injected rather than owned: this
        // pager reads the same SectorBitstreamStore the coarse pager does, and a container
        // is named by makeSectorKey(lod, sector), so one ring over both cascades has one
        // budget to tune and one place to invalidate. Optional -- without it the decoder
        // falls back to its own transfer buffer and re-uploads a sector on every fault,
        // which is slower and not wrong.
        //
        // The stream is not named here on purpose. SectorDecoder uploads on whatever stream
        // it is decoding on, so the copy is ordered ahead of the kernel that reads it by
        // construction; the cross-stream case -- this pager is driven from the geometry
        // frame AND from the voxel streamer's own tick -- is what the cache's `lastRead`
        // tombstones fence, and it shows up as GpuBitstreamCacheStats::crossStreamFences.
        void setBitstreamCache(GpuBitstreamCache* cache) {
            m_bitstreams = cache;
            m_decoder.setBitstreamCache(cache);
        }
        GpuBitstreamCache* bitstreamCache() const { return m_bitstreams; }

        // The decoder's own counters are the honest source for hits/uploads/chunks skipped,
        // so they are read through rather than mirrored into DensityPagerStats where the
        // two could drift.
        const SectorDecoder& decoder() const { return m_decoder; }

        bool encodeSectorNow(const SectorEncodeRequest& request, CUstream stream,
                             SectorBitstreamStore* destination = nullptr);

        const SectorEncoder& sectorEncoder() const { return m_encoder; }

        uint32_t pageForSlot(uint32_t slot) const {
            return slot < m_arena.config().slotCount ? slot : UINT32_MAX;
        }

        const CoordinatorResidencyStats& residencyStats() const {
            return m_residencyPolicy.stats();
        }

        void setPageManager(GlobalPageManager* pages) { m_pages = pages; }
        GlobalPageManager* pageManager() const { return m_pages; }


        // WHERE BAKED DENSITY LIVES. Read FIRST, and on a hit nothing else runs: no file
        // read, no CSG evaluation, no mip build, no sector fault.
        //
        // ⚠️ Unlike CoarsePager, this is not the only source at LOD0. A bake cannot contain
        // two things -- a live CSG tree, and an edit made since the bake -- so the composer
        // chain below survives as the fallback. What decides between them is
        // setBakedCoverage(), NOT the presence of a cache.
        void setToroidalCache(ToroidalPageCache* cache) { m_toroidal = cache; }
        ToroidalPageCache* toroidalCache() const { return m_toroidal; }

        bool streamed() const { return m_toroidal != nullptr && m_toroidal->isReady(); }

        // IS THIS CHUNK INSIDE A BAKED LAYER'S FOOTPRINT?
        //
        // The one question that keeps the composer from undoing the shift. Inside a baked
        // footprint the window is AUTHORITATIVE: a miss there means the read has not landed
        // yet, and the answer is a hole the traversal covers with a coarser ancestor.
        // Rebuilding the chunk from CSG instead would be correct and would also reinstate
        // the per-frame regeneration cost the toroidal window exists to delete -- measured
        // at a 49 ms camera-move spike before the shift.
        //
        // Outside a baked footprint there is no window to wait for and the composer is the
        // only source, so it runs. Unset, every miss falls through to the composer, which
        // is the right default for a world with no layers at all.
        void setBakedCoverage(std::function<bool(int32_t, int32_t, int32_t)> fn) {
            m_bakedCoverage = std::move(fn);
        }

        void setCoarseKeyed(bool coarseKeyed) { m_coarseKeyed = coarseKeyed; }
        bool coarseKeyed() const { return m_coarseKeyed; }

    private:
        uint32_t macroIndex(int32_t cx, int32_t cy, int32_t cz) const {
            return static_cast<uint32_t>((size_t)cy * m_gridX * m_gridZ + (size_t)cz * m_gridX + cx);
        }
        bool inGrid(int32_t cx, int32_t cy, int32_t cz) const {
            return cx >= 0 && cy >= 0 && cz >= 0 &&
                   cx < (int32_t)m_gridX && cy < (int32_t)m_gridY && cz < (int32_t)m_gridZ;
        }
        void macroToCoord(uint32_t macroIdx, int32_t& cx, int32_t& cy, int32_t& cz) const;

        uint32_t sectorKeyOfChunk(uint32_t macroIdx) const {
            return m_sectorSpace ? m_sectorSpace->keyFor(0, macroIdx)
                                 : makeSectorKey(0, macroIdx & (kMaxSectorsPerCascade - 1u));
        }

        uint32_t slotOfChunk(uint32_t macroIdx) const {
            return m_sectorSpace ? m_sectorSpace->slotFor(0, macroIdx) : 0u;
        }

        // The O(1) half of makeResident(): the window lookup and the copy. Returns Missing
        // when the window does not hold the chunk, and never does any work to change that.
        ResidencyStatus makeResidentStreamed(int32_t cx, int32_t cy, int32_t cz,
                                             uint32_t macroIdx, uint32_t& outPageIndex,
                                             CUstream stream, ResidencyPurpose purpose);

        // The composer half: durable edit, then banked sector, then CSG + layer blend, and
        // a cleared page if none of them has anything. Reached only when the window cannot
        // answer AND is not authoritative here.
        //
        ResidencyStatus makeResidentComposed(int32_t cx, int32_t cy, int32_t cz,
                                             uint32_t macroIdx, uint32_t& outPageIndex,
                                             CUstream stream, ResidencyPurpose purpose);

        bool decodeInto(uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        bool faultInSector(uint32_t macroIdx, uint32_t slot, uint32_t pageIndex,
                           CUstream stream);

        ResidencyStatus uploadEdit(int32_t cx, int32_t cy, int32_t cz,
                                    uint32_t& page, CUstream stream, ResidencyPurpose purpose,
                                    uint64_t revision, bool batched);
        bool needsComposition(int32_t x, int32_t y, int32_t z) const;
        bool layersReady(int32_t x, int32_t y, int32_t z);
        VoxelLayerRegistry* m_layers = nullptr;
        std::function<bool()> m_hasProcedural;
        VoxelDataProvider* m_provider = nullptr;
        RenderPageUploads m_uploads;
        std::vector<uint64_t> m_slotRevision;
        std::vector<uint8_t> m_stale;
        Regenerator m_regenerate;

        void regenerateMips(uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        void regenerateMipsBatch(const uint32_t* pageIndices, uint32_t count, CUstream stream);

        void syncEvictionStats() {
            m_stats.evictions = m_residencyPolicy.stats().evictions;
            m_stats.discards  = m_residencyPolicy.stats().discards;
        }

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        SectorEncoder m_encoder;
        SectorDecoder m_decoder;

        DensityArena m_arena;

        CoordinatorResidency m_residencyPolicy;

        GlobalPageManager*                 m_pages = nullptr;
        std::unique_ptr<GlobalPageManager> m_ownedPages;

        DensityPagerStats m_stats;

        IBitstreamStore* m_store = nullptr;
        HostBitstreamStore m_ownedStore;

        SectorBitstreamStore* m_sectorStore = nullptr;
        const CascadeSectorSpace* m_sectorSpace = nullptr;

        GpuBitstreamCache* m_bitstreams = nullptr;

        ToroidalPageCache* m_toroidal = nullptr;

        std::function<bool(int32_t, int32_t, int32_t)> m_bakedCoverage;

        std::vector<uint8_t> m_slotOwesAnnounce;

        CUdeviceptr m_dMipChunk = 0;
        std::vector<RockChunkParams> m_mipParams;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        bool m_coarseKeyed = false;

        VisibilityResidencyConfig m_visibility;

        std::vector<uint32_t> m_visibleWanted;

        uint32_t m_visibleByLod[SVO_MAX_LODS] = {};

        std::vector<uint32_t> m_lastVisiblePacked;
    };

}
