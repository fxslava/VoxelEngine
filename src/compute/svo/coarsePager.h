#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgEvaluator.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/globalPageManager.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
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
    };

    enum class CoarseResidency : uint8_t {
        AlreadyResident = 0,
        Filled,
        Refilled,
        ArenaFull,
        Invalid,
    };

    const char* toString(CoarseResidency status);

    class CoarsePager {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo,
                        const CoarsePagerConfig& config = {});
        void destroy();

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

        bool pin(uint32_t lod, uint32_t groupIndex);
        bool unpin(uint32_t lod, uint32_t groupIndex);

        void invalidateFills();

        uint64_t fillGeneration() const { return m_fillGeneration; }

        void setSectorStore(SectorBitstreamStore* store, const CascadeSectorSpace* space) {
            m_sectorStore = (store && space) ? store : nullptr;
            m_sectorSpace = (store && space) ? space : nullptr;
        }

        void setLayerRegistry(VoxelLayerRegistry* layers) { m_layers = layers; }

        void setPageManager(GlobalPageManager* pages) { m_pages = pages; }
        GlobalPageManager* pageManager() const { return m_pages; }

        void resetResidency();

        const CoarsePagerStats& stats() const { return m_stats; }

        uint32_t residentPages(uint32_t lod) const;
        // How many groups this cascade HAS, which is an address space and not a limit.
        // It was called pageCeiling(), and the editor drew it as the denominator of a
        // progress bar -- so a cascade with four groups in the whole world read as 4/4
        // full at the moment it was completely and healthily resident.
        uint32_t addressableGroups(uint32_t lod) const;
        uint32_t pinnedPages(uint32_t lod) const;

        void collectSlots(uint32_t lod, std::vector<DensityArena::SlotView>& out) const;

    private:
        PageKey keyOfGroup(uint32_t lod, uint32_t groupIndex) const;

        bool fillGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex, CUstream stream);

        bool decodeGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex, CUstream stream);

        uint32_t blendLayersInto(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex,
                                 CUstream stream);

        VoxelLayerRegistry* m_layers = nullptr;

        CUdeviceptr m_dLayerScratch = 0;

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        SectorBitstreamStore* m_sectorStore = nullptr;
        const CascadeSectorSpace* m_sectorSpace = nullptr;

        SectorDecoder m_decoder;

        std::vector<uint8_t> m_decodeScratch;

        CsgEvaluator m_csg;

        uint64_t m_treeVersion = 0;

        CoarsePagerConfig m_config;
        CoarsePagerStats  m_stats;

        GlobalPageManager* m_pages = nullptr;

        std::vector<uint64_t> m_pageFillGen;

        mutable std::vector<PageKey> m_residentScratch;

        static constexpr uint64_t kVoxelizedFillGen = UINT64_MAX;

        uint64_t m_fillGeneration = 1;

        std::vector<RockChunkParams> m_fillParams;
        std::vector<ChunkRef>        m_fillRefs;
    };

}
