#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"

#include "compute/svo/svoScout.h"

#include <DirectXMath.h>
#include <cstdint>
#include <deque>
#include <unordered_set>
#include <vector>

namespace compute::svo {
    class RockModifierSystem;
    class DensityPager;
    class VoxelLayerRegistry;

    enum class StreamTarget : uint8_t {
        BitstreamL2 = 0,
        DensityL1,
    };

    struct VoxelStreamingConfig {
        float loadRadius = 512.0f;

        StreamTarget target = StreamTarget::BitstreamL2;

        bool scoutEnabled = true;

        uint32_t scoutBudgetDivisor = 4;

        uint32_t maxSectorReadsPerTick = 8;

        float evictRadius = 640.0f;

        uint32_t maxChunkOpsPerTick = 48;

        float primingStartRadius = 96.0f;

        float primingGrowthPerTick = 64.0f;

        uint32_t maxDesiredChunks = 0;

        uint32_t pageReuseDelayTicks = 4;

        bool enabled = true;
    };

    struct VoxelStreamingStats {
        uint32_t residentChunks = 0;
        uint32_t desiredChunks  = 0;
        uint32_t pendingLoads   = 0;
        uint32_t pendingEvicts  = 0;
        uint32_t loadedThisTick = 0;
        uint32_t evictedThisTick = 0;
        uint32_t retiredHeld    = 0;

        uint32_t deferredThisTick = 0;

        float activeLoadRadius = 0.0f;

        uint32_t desiredChunksCapped = 0;

        uint32_t sectorsRequested = 0;
        uint32_t sectorsFaulted   = 0;

        uint32_t sectorsAlreadyResident = 0;

        uint32_t scoutRequested = 0;
        uint32_t scoutLoaded    = 0;

        uint32_t visibleRequested = 0;
        uint32_t visibleLoaded    = 0;
    };

    class VoxelStreamer {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, RockModifierSystem* modifiers);
        void destroy();

        void setConfig(const VoxelStreamingConfig& config) { m_config = config; }
        const VoxelStreamingConfig& config() const { return m_config; }

        void setDensityPager(DensityPager* pager) { m_pager = pager; }
        DensityPager* densityPager() const { return m_pager; }

        void setLayerRegistry(VoxelLayerRegistry* layers) { m_layers = layers; }
        VoxelLayerRegistry* layerRegistry() const { return m_layers; }

        bool bringUpScout(const SvoScoutConfig& config = {});

        bool attachScoutTileBuffer(renderer::renderTargetManager* rtManager) {
            return m_scout.attachTileBuffer(rtManager);
        }

        rhi::gpuBuffer* scoutTileBuffer() const { return m_scout.tileBuffer(); }
        uint32_t scoutTilesX() const { return m_scout.tilesX(); }
        uint32_t scoutTilesY() const { return m_scout.tilesY(); }

        void setScoutView(const ScoutView& view) { m_scoutView = view; }

        uint32_t takeCoarseScoutRequests(std::vector<SvoScout::CoarseRequest>& out) {
            return m_scout.takeCoarseRequests(out);
        }

        const SvoScoutStats& scoutStats() const { return m_scout.stats(); }

        bool readbackScoutTiles(std::vector<uint32_t>& out,
                                uint32_t& tilesX, uint32_t& tilesY) const {
            return m_scout.readbackTiles(out, tilesX, tilesY);
        }
        bool scoutReady() const { return m_scout.isReady(); }

        void update(const DirectX::XMFLOAT3& cameraWorldPos);

        void reset();

        const VoxelStreamingStats& stats() const { return m_stats; }

        void fenceAgainst(CUstream target);

    private:
        void rebuildDesiredSet(int32_t camCx, int32_t camCy, int32_t camCz);

        size_t desiredChunkCap() const;

        uint32_t loadChunks(uint32_t budget);

        uint32_t loadChunksPaged(std::vector<ChunkRef>& queue, uint32_t budget);

        uint32_t streamSectorsL2(uint32_t budget);

        void rebuildScoutQueue();

        void rebuildVisibleQueue();

        uint32_t evictChunks(uint32_t budget);

        void drainRetired();

        bool ensureChunkCapacity(uint32_t count);

        bool isChunkResident(uint32_t macroIdx) const;

        CudaManager*        m_cuda      = nullptr;
        SvoManager*         m_svo       = nullptr;
        RockModifierSystem* m_modifiers = nullptr;

        DensityPager*       m_pager     = nullptr;

        VoxelLayerRegistry* m_layers    = nullptr;

        VoxelStreamingConfig m_config;
        VoxelStreamingStats  m_stats;

        CUstream m_stream = nullptr;

        CUevent m_pageClearEvent = nullptr;

        CUevent m_tickDoneEvent = nullptr;

        std::unordered_set<uint32_t> m_resident;
        std::unordered_set<uint32_t> m_desired;

        std::vector<ChunkRef> m_loadQueue;
        std::vector<ChunkRef> m_evictQueue;

        std::vector<ChunkRef> m_scoutQueue;
        std::vector<uint32_t> m_scoutScratch;

        std::vector<ChunkRef> m_visibleQueue;
        std::vector<uint32_t> m_visibleScratch;

        SvoScout  m_scout;
        ScoutView m_scoutView;

        std::vector<ChunkRef>        m_tickChunks;
        std::vector<RockChunkParams> m_tickParams;

        std::vector<ChunkRef>        m_pinnedThisTick;
        CUdeviceptr m_dChunkList = 0;
        uint32_t    m_capacity   = 0;

        struct RetiredPage {
            uint32_t pageIndex;
            uint64_t releaseTick;
        };
        std::deque<RetiredPage> m_retired;

        uint64_t m_tick = 0;

        float m_activeLoadRadius = 0.0f;

        int32_t m_lastCamCx = INT32_MIN;
        int32_t m_lastCamCy = INT32_MIN;
        int32_t m_lastCamCz = INT32_MIN;

        bool m_warnedPoolExhausted = false;
    };

}
