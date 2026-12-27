#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgEvaluator.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/globalPageManager.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/renderPageUploads.h"
#include "compute/svo/cudaTerrain.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/voxelLayerCache.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    class VoxelLayerRegistry;

    struct CoarsePagerConfig {
        uint32_t cascadeCount = SVO_MAX_LODS;
    };

    struct CoarsePagerStats {
        uint64_t fills[SVO_MAX_LODS]      = { 0 };

        uint64_t decodes[SVO_MAX_LODS]    = { 0 };

        uint64_t hits[SVO_MAX_LODS]       = { 0 };

        uint64_t evictions[SVO_MAX_LODS]  = { 0 };

        uint64_t arenaFull[SVO_MAX_LODS]  = { 0 };

        uint64_t refills[SVO_MAX_LODS]    = { 0 };

        uint64_t layerBlends[SVO_MAX_LODS] = { 0 };

        // CSG groups subdivided to fit the program budget and their piece counts.
        uint64_t subdivided[SVO_MAX_LODS]  = { 0 };
        uint64_t pieces[SVO_MAX_LODS]      = { 0 };

        // Pieces still over budget at a single voxel: approximate density, not missing.
        uint64_t truncated[SVO_MAX_LODS]   = { 0 };

        // Requests deferred while a required layer sector is unavailable.
        uint64_t sectorWaits[SVO_MAX_LODS] = { 0 };

        // Toroidal window results. A deferred hit also counts as a fill or refill.
        uint64_t streamHits[SVO_MAX_LODS]   = { 0 };
        uint64_t streamMisses[SVO_MAX_LODS] = { 0 };

        // Subset of misses outside the current window, including any halo overhang.
        uint64_t streamOutside[SVO_MAX_LODS] = { 0 };
    };

    enum class CoarseResidency : uint8_t {
        AlreadyResident = 0,
        Filled,
        Refilled,
        ArenaFull,
        Invalid,

        // Immediate callers receive Missing for both absent and pending data.
        Missing,
    };

    const char* toString(CoarseResidency status);

    class CoarsePager {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo,
                        const CoarsePagerConfig& config = {});
        void destroy();

        void setProvider(VoxelDataProvider* provider) { m_provider = provider; }
        const CudaTerrainStats& terrainStats() const { return m_terrain.stats(); }
        const RenderUploadStats& uploadStats() const { return m_uploads.stats(); }

        void setCsgTree(const entt::registry& registry, const CsgTreeContext& context);

        const CsgTree& csgTree() const { return m_csg.tree(); }

        bool isReady() const {
            return m_cuda != nullptr && m_svo != nullptr && m_pages != nullptr;
        }

        bool handles(uint32_t lod) const {
            return lod > 0 && lod < m_config.cascadeCount && lod < SVO_MAX_LODS
                && m_svo != nullptr && m_svo->coarseCascadeReady(lod);
        }

        CoarseResidency makeResident(uint32_t lod, uint32_t groupIndex,
                                     uint32_t& outPageIndex, CUstream stream);

        // For Deferred, queue outCopy and release the window read on the consumer
        // stream. For both Deferred and Uploaded, flush the coarse table on that
        // stream before sampling. The host mapping can precede device readiness.
        enum class BatchedCoarseResidency : uint8_t {
            AlreadyResident = 0,
            Uploaded,       // provider upload or composition queued on the consumer stream
            Pending,        // authoritative bytes unavailable, withhold this mesh
            Deferred,       // host mapping updated, outCopy still required
            Missing,        // no window copy returned
            ArenaFull,
            Invalid,
        };

        BatchedCoarseResidency makeResidentBatched(uint32_t lod, uint32_t groupIndex,
                                                   uint32_t& outPageIndex,
                                                   DeferredPageCopy& outCopy,
                                                   CUstream consumer = nullptr);

        bool pin(uint32_t lod, uint32_t groupIndex);
        bool unpin(uint32_t lod, uint32_t groupIndex);

        void invalidateFills();

        // Invalidate the fill stamp for a single granted group.
        bool invalidateGroupFill(uint32_t lod, uint32_t groupIndex);

        uint64_t fillGeneration() const { return m_fillGeneration; }

        void setSectorStore(SectorBitstreamStore* store, const CascadeSectorSpace* space) {
            m_sectorStore = (store && space) ? store : nullptr;
            m_sectorSpace = (store && space) ? space : nullptr;
        }

        // Fallback for groups without authored density. The window contains already
        // filtered group-sized pages, indexed by this cascade's exact coordinates.
        void setToroidalCache(ToroidalPageCache* cache) { m_toroidal = cache; }
        ToroidalPageCache* toroidalCache() const { return m_toroidal; }

        void setLayerRegistry(VoxelLayerRegistry* layers) { m_layers = layers; }

        // Optional shared compressed-sector cache. Sector keys include the cascade.
        void setBitstreamCache(GpuBitstreamCache* cache) {
            m_bitstreams = cache;
            m_decoder.setBitstreamCache(cache);
        }
        GpuBitstreamCache* bitstreamCache() const { return m_bitstreams; }

        const SectorDecoder& decoder() const { return m_decoder; }

        void setPageManager(GlobalPageManager* pages) { m_pages = pages; }
        GlobalPageManager* pageManager() const { return m_pages; }

        void resetResidency();

        const CoarsePagerStats& stats() const { return m_stats; }

        uint32_t residentPages(uint32_t lod) const;
        // Virtual group count. All cascades draw from the shared physical pool.
        uint32_t addressableGroups(uint32_t lod) const;
        uint32_t pinnedPages(uint32_t lod) const;

        void collectSlots(uint32_t lod, std::vector<DensityArena::SlotView>& out) const;

    private:
        PageKey keyOfGroup(uint32_t lod, uint32_t groupIndex) const;

        // The procedural evaluator integrates at this cascade's voxel scale.
        // Overlapping groups blend the exact stored layer pages after preflight.
        bool fillGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex, CUstream stream);

        bool decodeGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex, CUstream stream);

        // One decode's worth of "which chunk, out of which container, into which page",
        // resolved against the container's OWN header rather than a store's index of it.
        struct ContainerSlice {
            const uint8_t* bytes = nullptr;
            size_t   byteCount = 0;
            uint64_t chunkMask = 0;       // exactly one bit, at the wanted chunk's TOC index
            uint32_t containerChunks = 0;
            bool     valid = false;
        };

        // Resolve a group's chunk within its packed sector container.
        static ContainerSlice sliceOf(const SectorBitstreamStore& store,
                                      const CascadeSectorSpace& space,
                                      uint32_t lod, uint32_t groupIndex,
                                      uint32_t& outSectorIndex);

        // Disambiguate overlapping sector keys by assigning distinct layer tags.
        // The high half of the key selects the source store.
        uint32_t layerStoreTag(uint64_t uuid);

        std::unordered_map<uint64_t, uint32_t> m_layerTags;
        uint64_t m_registryGeneration = 0;
        uint32_t m_nextLayerTag = 1;

        // An unavailable covering sector sets outWaiting. Do not mark the page
        // current until all required blends are complete.
        uint32_t blendLayersInto(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex,
                                 CUstream stream, bool& outWaiting);

        VoxelLayerRegistry* m_layers = nullptr;

        CUdeviceptr m_dLayerScratch = 0;

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        SectorBitstreamStore* m_sectorStore = nullptr;
        const CascadeSectorSpace* m_sectorSpace = nullptr;

        SectorDecoder m_decoder;

        GpuBitstreamCache* m_bitstreams = nullptr;

        ToroidalPageCache* m_toroidal = nullptr;

        CsgEvaluator m_csg;

        uint64_t m_treeVersion = 0;

        CoarsePagerConfig m_config;
        CoarsePagerStats  m_stats;

        GlobalPageManager* m_pages = nullptr;

        std::vector<uint64_t> m_pageFillGen;
        std::vector<uint64_t> m_pageRevision;
        RenderPageUploads m_uploads;
        CudaTerrain<> m_terrain;
        VoxelDataProvider* m_provider = nullptr;

        mutable std::vector<PageKey> m_residentScratch;

        uint64_t m_fillGeneration = 1;

        std::vector<RockChunkParams> m_fillParams;
        std::vector<ChunkRef>        m_fillRefs;
    };

}
