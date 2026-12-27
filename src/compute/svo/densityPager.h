#pragma once
#include <algorithm>

#include "compute/cuda/voxelDecoder.h"
#include "compute/cudaManager.h"
#include "compute/svo/bitstreamStore.h"
#include "compute/svo/cascadePageOwner.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/coordinatorResidency.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/renderPageUploads.h"
#include "compute/svo/cudaTerrain.h"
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

        // No usable page this call. This also covers pending uploads and composition.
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

        size_t   storedBytes = 0;

        uint64_t boundarySampleFaults = 0;

        uint64_t deferredAnnouncements = 0;

        // Window copies (including deferred ones) and unsuccessful window lookups.
        uint64_t streamHits   = 0;
        uint64_t streamMisses = 0;

        // Subset of misses outside the current LOD0 window.
        uint64_t streamOutside = 0;

        // Completed decodes or regenerations in makeResidentComposed.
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

        // Applied after a decoded source, a sculpt override or a regenerated
        // frozen stack has received all of its virtual terrain rows.
        void setLiveComposer(Regenerator composer) { m_composeLive = std::move(composer); }

        bool allowsDiscard() const { return static_cast<bool>(m_regenerate); }

        void setLayerRegistry(VoxelLayerRegistry* layers) { m_layers = layers; }
        // A live procedural base or overlapping layers require ordered composition.
        void setProceduralCoverage(std::function<bool(int32_t, int32_t, int32_t)> fn) { m_hasProcedural = std::move(fn); }
        void setProvider(VoxelDataProvider* provider) { m_provider = provider; }
        VoxelDataProvider* provider() const { return m_provider; }
        const CudaTerrainStats& terrainStats() const { return m_terrain.stats(); }
        const RenderUploadStats& uploadStats() const { return m_uploads.stats(); }

        enum class ResidencyPurpose : uint8_t {
            Requested = 0,
            BoundarySample,
        };

        ResidencyStatus makeResident(int32_t cx, int32_t cy, int32_t cz,
                                     uint32_t& outPageIndex, CUstream stream,
                                     ResidencyPurpose purpose = ResidencyPurpose::Requested);

        // For Deferred, enqueue outCopy and release the window read on the consumer
        // stream. For both Deferred and Uploaded, flush the fine table on that
        // stream before sampling. The host mapping can precede device readiness.
        enum class BatchedResidency : uint8_t {
            // An existing fill can be reused in stream order.
            AlreadyResident = 0,

            // The host table names a slot that still requires outCopy.
            Deferred,

            // No source page returned for this window lookup.
            Missing,

            // Resolve via makeResident on the consumer stream after deferred copies.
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

        void notePageVisibility(const uint32_t* packedIds, uint32_t count, bool selected = true);
        void selectFine(uint32_t macro) { m_arena.noteVisible(macro); }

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

        // Invalidate only held physical slots. No world walk, release or allocation.
        void invalidateAllFills() { std::fill(m_stale.begin(), m_stale.end(), 1); }
        DensityInvalidation invalidateChunk(int32_t cx, int32_t cy, int32_t cz);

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

        // Optional shared compressed-sector cache. Keys include the cascade.
        // Decode uses the upload stream. The cache fences cross-stream reuse
        // against the previous reader.
        void setBitstreamCache(GpuBitstreamCache* cache) {
            m_bitstreams = cache;
            m_decoder.setBitstreamCache(cache);
        }
        GpuBitstreamCache* bitstreamCache() const { return m_bitstreams; }

        // Read upload and hit counters from the decoder.
        const SectorDecoder& decoder() const { return m_decoder; }

        uint32_t pageForSlot(uint32_t slot) const {
            return slot < m_arena.config().slotCount ? slot : UINT32_MAX;
        }

        const CoordinatorResidencyStats& residencyStats() const {
            return m_residencyPolicy.stats();
        }

        void setPageManager(GlobalPageManager* pages) { m_pages = pages; }
        GlobalPageManager* pageManager() const { return m_pages; }


        // Optional toroidal source for pages without edits or composition dependencies.
        void setToroidalCache(ToroidalPageCache* cache) { m_toroidal = cache; }
        ToroidalPageCache* toroidalCache() const { return m_toroidal; }

        bool streamed() const { return m_toroidal != nullptr && m_toroidal->isReady(); }

        // On a window miss, baked coverage prevents procedural fallback inside
        // the footprint. Batched callers distinguish pending stored data from holes.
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
        // Reuse a current slot or copy a page from the window.
        ResidencyStatus makeResidentStreamed(int32_t cx, int32_t cy, int32_t cz,
                                             uint32_t macroIdx, uint32_t& outPageIndex,
                                             CUstream stream, ResidencyPurpose purpose);

        // Try a stored packet, then a sector, then regeneration. Apply any terrain
        // revision to the resulting page before publishing it.
        ResidencyStatus makeResidentComposed(int32_t cx, int32_t cy, int32_t cz,
                                             uint32_t macroIdx, uint32_t& outPageIndex,
                                             CUstream stream, ResidencyPurpose purpose, uint64_t terrain);

        bool decodeInto(uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        bool faultInSector(uint32_t macroIdx, uint32_t slot, uint32_t pageIndex,
                           CUstream stream);

        ResidencyStatus uploadEdit(int32_t cx, int32_t cy, int32_t cz,
                                    uint32_t& page, CUstream stream, ResidencyPurpose purpose,
                                    uint64_t revision, uint64_t terrain, bool batched);
        bool needsComposition(int32_t x, int32_t y, int32_t z) const;
        bool layersReady(int32_t x, int32_t y, int32_t z);
        VoxelLayerRegistry* m_layers = nullptr;
        std::function<bool(int32_t, int32_t, int32_t)> m_hasProcedural;
        VoxelDataProvider* m_provider = nullptr;
        RenderPageUploads m_uploads;
        CudaTerrain<> m_terrain;
        std::vector<uint64_t> m_slotRevision;
        std::vector<uint8_t> m_stale;
        Regenerator m_regenerate;
        Regenerator m_composeLive;

        void regenerateMips(uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        void regenerateMipsBatch(const uint32_t* pageIndices, uint32_t count, CUstream stream);

        void syncEvictionStats() {
            m_stats.evictions = m_residencyPolicy.stats().evictions;
            m_stats.discards  = m_residencyPolicy.stats().discards;
        }

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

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
