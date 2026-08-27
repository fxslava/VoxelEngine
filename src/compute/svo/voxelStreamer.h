#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/sectorStreamQueue.h"
#include "compute/svo/svoManager.h"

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

        // The radial prefetch's share of a tick's chunk budget, as a divisor. The rest
        // goes to what PageID feedback actually asked for. The radial set is the vista's
        // paradigm at chunk granularity -- a sphere around the camera filtered to what
        // the AST and the durable layers say is non-empty -- so a camera that spins finds
        // its geometry already queued.
        uint32_t prefetchBudgetDivisor = 4;

        // Queued (low-priority) sector reads a tick may drain.
        uint32_t maxSectorReadsPerTick = 8;

        // Reads the render path may take INLINE in a tick, when a fill discovers a layer
        // sector it needs is not in L2. Deliberately much larger than the prefetch budget:
        // a demand read is something on screen, and deferring one costs a cascade of
        // detail rather than a moment of latency. It is a ceiling on a burst, not a rate.
        uint32_t maxDemandReadsPerTick = 64;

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

        // What the shared ticket queue did this tick, mirrored here so one heartbeat line
        // can show the pull and the push together.
        uint32_t queuedDemand   = 0;
        uint32_t queuedPrefetch = 0;
        uint32_t readsThisTick  = 0;

        uint32_t prefetchRequested = 0;
        uint32_t prefetchLoaded    = 0;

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

        // The one path off disk for a layer sector. The streamer SERVICES it -- it is not
        // the only thing that fills it, and deliberately so: the render path files demand
        // tickets from wherever it discovers a miss, and the radial sweep below only adds
        // low-priority guesses.
        void setStreamQueue(SectorStreamQueue* queue) { m_streamQueue = queue; }
        SectorStreamQueue* streamQueue() const { return m_streamQueue; }

        void update(const DirectX::XMFLOAT3& cameraWorldPos);

        void reset();

        const VoxelStreamingStats& stats() const { return m_stats; }

        void fenceAgainst(CUstream target);

    private:
        void rebuildDesiredSet(int32_t camCx, int32_t camCy, int32_t camCz);

        size_t desiredChunkCap() const;

        uint32_t loadChunks(uint32_t budget);

        uint32_t loadChunksPaged(std::vector<ChunkRef>& queue, uint32_t budget);

        // File low-priority tickets for the radial chunk set at LOD0, and for the cascades
        // above around the camera. Guesses, all of them -- they take whatever read budget
        // the demand queue leaves.
        uint32_t queuePrefetchL2(uint32_t maxScan);

        void queueCoarsePrefetch(int32_t camCx, int32_t camCy, int32_t camCz);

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

        SectorStreamQueue*  m_streamQueue = nullptr;

        VoxelStreamingConfig m_config;
        VoxelStreamingStats  m_stats;

        CUstream m_stream = nullptr;

        CUevent m_pageClearEvent = nullptr;

        CUevent m_tickDoneEvent = nullptr;

        std::unordered_set<uint32_t> m_resident;
        std::unordered_set<uint32_t> m_desired;

        std::vector<ChunkRef> m_loadQueue;
        std::vector<ChunkRef> m_evictQueue;

        std::vector<ChunkRef> m_visibleQueue;
        std::vector<uint32_t> m_visibleScratch;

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
