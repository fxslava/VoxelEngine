#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace compute::svo {
    struct VoxelLayerCacheConfig {
        uint32_t slotCount = 64;
    };

    struct VoxelLayerCacheStats {
        uint64_t hits = 0;
        uint64_t decodes = 0;
        uint64_t pagesUnpacked = 0;
        uint64_t evictions = 0;
        uint64_t misses = 0;
        uint64_t refusals = 0;

        uint64_t sectorFaults = 0;
    };

    class VoxelLayerCache {
    public:
        bool initialize(CudaManager* cuda, SectorBitstreamStore* store,
                        const SectorSpace* space,
                        const VoxelLayerCacheConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_pool != 0; }

        CUdeviceptr acquire(uint32_t macroIdx, CUstream stream);

        void setSectorFaultHandler(std::function<bool(uint32_t lod, uint32_t sectorIndex)> fn) {
            m_onSectorMiss = std::move(fn);
        }

        bool pin(uint32_t macroIdx)   { return m_arena.pin(macroIdx); }
        bool unpin(uint32_t macroIdx) { return m_arena.unpin(macroIdx); }

        void tick() { m_arena.tick(); }

        void invalidate();

        const DensityArena& arena() const { return m_arena; }
        const VoxelLayerCacheStats& stats() const { return m_stats; }

        size_t vramBytes() const { return (size_t)m_slotPages.size() * SVO_PAGE_VOXELS; }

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

        CUdeviceptr m_pool = 0;

        std::vector<uint32_t> m_slotPages;

        std::vector<uint32_t> m_faultSlots;
        std::vector<uint32_t> m_faultPages;
        std::vector<uint32_t> m_faultMacros;
        std::vector<uint8_t>  m_faultContainer;
    };

}
