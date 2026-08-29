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
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace compute::svo {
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

        enum class ResidencyMode : uint8_t {
            NonBlocking,

            Forced
        };

        enum class ResidencyPurpose : uint8_t {
            Requested = 0,
            BoundarySample,
        };

        ResidencyStatus makeResident(int32_t cx, int32_t cy, int32_t cz,
                                     uint32_t& outPageIndex, CUstream stream,
                                     ResidencyMode mode = ResidencyMode::NonBlocking,
                                     ResidencyPurpose purpose = ResidencyPurpose::Requested);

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

        bool decodeInto(uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        bool faultInSector(uint32_t macroIdx, uint32_t slot, uint32_t pageIndex,
                           CUstream stream);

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

        std::vector<uint8_t> m_slotOwesAnnounce;

        CUdeviceptr m_dMipChunk = 0;
        std::vector<RockChunkParams> m_mipParams;

        std::vector<uint32_t> m_faultSlots;
        std::vector<uint32_t> m_faultPages;
        std::vector<uint32_t> m_faultMacros;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        bool m_coarseKeyed = false;

        VisibilityResidencyConfig m_visibility;

        std::vector<uint32_t> m_visibleWanted;

        uint32_t m_visibleByLod[SVO_MAX_LODS] = {};

        std::vector<uint32_t> m_lastVisiblePacked;
    };

}
