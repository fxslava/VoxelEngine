#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/coarsePager.h"
#include "compute/svo/globalPageManager.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/pingPongMeshCache.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"

#include <array>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compute::svo {
    struct VoxelBakeConfig {
        uint32_t maxChunksPerJob = 32;

        uint32_t maxJobsInFlight = 16;

        uint32_t maxMeshingDispatchesPerTick = 4;

        uint64_t updateCpuBudgetMicros = 4000;

        float nearFieldRadius = 0.0f;

        uint32_t maxCellsPerChunk = 32768;

        uint32_t lodMask = (1u << SVO_MAX_LODS) - 1u;
    };

    static_assert(SVO_MAX_LODS <= 16,
                  "an owed-LOD mask is a uint16_t -- widen BakeJob::lodMask and m_dirty together");

    struct VoxelBakeStats {
        uint32_t dirtyChunks     = 0;
        uint32_t jobsInFlight    = 0;
        uint64_t jobsCompleted   = 0;
        uint64_t chunksBaked     = 0;
        uint64_t chunksSuperseded = 0;
        uint64_t allocFailures   = 0;
        uint64_t haloChunks      = 0;

        uint32_t dirtyLodPairs   = 0;

        uint32_t nearFieldChunks = 0;

        uint32_t schedulingLod   = 0;

        uint64_t bakedAtLod[SVO_MAX_LODS] = {0};

        uint64_t meshingDispatches = 0;
        uint64_t updateTicks       = 0;

        uint64_t updateCpuMicros     = 0;
        uint64_t updateCpuMicrosPeak = 0;

        uint64_t dispatchCpuMicros = 0;
        uint64_t selectCpuMicros   = 0;

        uint64_t retireCpuMicros = 0;
        uint64_t buildCpuMicros  = 0;

        uint64_t residencyRequests = 0;
        uint64_t residencyAcquires = 0;
    };

    class VoxelBakePipeline {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, render::PingPongMeshCache* cache,
                        render::MeshResolution* resolution, const VoxelBakeConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_resolution != nullptr; }

    private:
        void promoteThisTick();

    public:
        void setConfig(const VoxelBakeConfig& config) {
            const uint32_t jobs = m_config.maxJobsInFlight;
            const uint32_t perJob = m_config.maxChunksPerJob;
            m_config = config;
            if (isReady()) { m_config.maxJobsInFlight = jobs; m_config.maxChunksPerJob = perJob; }

            refreshSampling();
        }
        const VoxelBakeConfig& config() const { return m_config; }

        CUstream stream() const { return m_stream; }

        void setMaxJobsInFlight(uint32_t jobs);

        void setNearFieldRadius(float radius) { m_config.nearFieldRadius = radius; }

        void setViewerPosition(float x, float y, float z) {
            m_viewerX = x; m_viewerY = y; m_viewerZ = z;
            m_hasViewer = true;
        }

        void setPageManager(GlobalPageManager* pages) { m_pages = pages; }
        GlobalPageManager* pageManager() const { return m_pages; }

        void setDensityPager(DensityPager* pager) {
            m_pager = pager;
            if (pager && !m_pages) m_pages = pager->pageManager();
        }
        DensityPager* densityPager() const { return m_pager; }

        void setCoarsePager(CoarsePager* pager) {
            m_coarsePager = pager;
            if (pager && !m_pages) m_pages = pager->pageManager();
            refreshSampling();
        }
        CoarsePager* coarsePager() const { return m_coarsePager; }

        bool consumeArenaWasFull() {
            const bool was = m_arenaWasFull;
            m_arenaWasFull = false;
            return was;
        }

        void invalidate(const std::vector<ChunkRef>& footprint);

        void invalidateChunk(int32_t cx, int32_t cy, int32_t cz);

        bool requestUnit(uint32_t lod, uint32_t unitIndex);

        void invalidateAll();

        bool isChunkQueued(uint32_t macroIdx) const {
            const auto it = m_dirty.find(macroIdx);
            return it != m_dirty.end() && it->second != 0;
        }

        uint64_t generationOf(uint32_t macroIdx) const {
            const auto it = m_generation.find(macroIdx);
            return it == m_generation.end() ? 0 : it->second;
        }

        bool isChunkInFlight(uint32_t macroIdx) const {
            for (const BakeJob& job : m_jobs) {
                for (const JobChunk& chunk : job.chunks) {
                    if (chunk.macroIdx == macroIdx) return true;
                }
            }
            return false;
        }

        void update(uint64_t frameFenceValue, uint64_t completedFenceValue);

        void drain();

        const VoxelBakeStats& stats() const { return m_stats; }

    private:
        enum class Stage : uint8_t { Estimating, Meshing };

        struct JobChunk {
            uint32_t macroIdx = 0;
            uint32_t cx = 0, cy = 0, cz = 0;

            uint16_t pluggedMask = 0;

            uint32_t unitIdx = 0;
            uint32_t ux = 0, uy = 0, uz = 0;

            uint64_t generation = 0;
            uint32_t cells[SVO_MAX_LODS]    = {0};
            uint32_t vertices[SVO_MAX_LODS] = {0};

            render::PendingMesh pending[SVO_MAX_LODS];
        };

        bool unitDensityReadable(uint32_t lod, const JobChunk& chunk) const;

        struct BakeJob {
            uint64_t id = 0;
            Stage    stage = Stage::Estimating;
            std::vector<JobChunk> chunks;

            uint16_t lodMask = 0;

            std::vector<uint32_t> pinnedMacros;

            CUevent evtStage = nullptr;

            uint32_t slot = 0;
        };

        struct JobSlot {
            CUdeviceptr dRequests  = 0;
            CUdeviceptr dCells     = 0;
            CUdeviceptr dVertices  = 0;
            CUdeviceptr dCellArgs  = 0;
            CUdeviceptr dCellList  = 0;
            CUevent     event      = nullptr;
            bool        inUse      = false;

            std::vector<uint32_t> hostCells;
            std::vector<uint32_t> hostVertices;

        };

        void expandHalo(int32_t cx, int32_t cy, int32_t cz);

        void allocateJobSlot(JobSlot& slot);
        void freeJobSlot(JobSlot& slot);
        void resizeJobSlots(uint32_t count);

        void warnIfArenaCannotFeedTheQueue() const;

        bool acquireResidency(BakeJob& job, const JobChunk& chunk);

        void releaseResidency(BakeJob& job);

        void releasePins(std::vector<uint32_t>& pinned, size_t from, uint32_t lod);

        void gatherResidencyNeighbourhood(const JobChunk& chunk,
                                          std::vector<std::array<int32_t, 3>>& out) const;
        bool dispatchEstimate(BakeJob& job);
        void dispatchMeshing(BakeJob& job);

        bool meshEnabled() const;

        void finish(BakeJob& job, uint64_t frameFenceValue);
        void releaseSlot(uint32_t slot);

        uint32_t macroIndex(int32_t cx, int32_t cy, int32_t cz) const {
            return static_cast<uint32_t>((size_t)cy * m_gridX * m_gridZ + (size_t)cz * m_gridX + cx);
        }
        bool inGrid(int32_t cx, int32_t cy, int32_t cz) const {
            return cx >= 0 && cy >= 0 && cz >= 0 &&
                   cx < (int32_t)m_gridX && cy < (int32_t)m_gridY && cz < (int32_t)m_gridZ;
        }

        bool inUnitGrid(uint32_t lod, int32_t x, int32_t y, int32_t z) const {
            const SvoManager::LodSampling& s = m_sampling[lod];
            return x >= 0 && y >= 0 && z >= 0 &&
                   x < (int32_t)s.gridX && y < (int32_t)s.gridY && z < (int32_t)s.gridZ;
        }

        uint32_t unitIndex(uint32_t lod, int32_t x, int32_t y, int32_t z) const {
            const SvoManager::LodSampling& s = m_sampling[lod];
            return static_cast<uint32_t>((size_t)y * s.gridX * s.gridZ + (size_t)z * s.gridX + x);
        }

        bool coarseAt(uint32_t lod) const {
            return m_sampling[lod].coarse && m_coarsePager && m_coarsePager->handles(lod);
        }

        void resolveUnit(JobChunk& chunk, uint32_t lod) const;

        void refreshSampling();

        uint32_t m_liveLodMask = 0;

        bool bakeableAt(uint32_t lod) const {
            return lod < SVO_MAX_LODS && (m_liveLodMask & (1u << lod)) != 0;
        }

        CudaManager*            m_cuda  = nullptr;
        SvoManager*             m_svo   = nullptr;

        render::PingPongMeshCache* m_ping       = nullptr;
        render::MeshResolution*    m_resolution = nullptr;

        std::vector<uint32_t> m_dispatchedSlots;

        std::vector<render::ReleasedRun> m_released;

        GlobalPageManager* m_pages = nullptr;

        DensityPager* m_pager = nullptr;

        CoarsePager* m_coarsePager = nullptr;

        SvoManager::LodSampling m_sampling[SVO_MAX_LODS];

        bool m_arenaWasFull = false;

        float m_viewerX = 0.0f, m_viewerY = 0.0f, m_viewerZ = 0.0f;
        bool  m_hasViewer = false;

        struct ScheduleEntry {
            uint32_t macroIdx = 0;
            uint32_t lod      = 0;
            float    distSq   = 0.0f;

            bool     inNearField = false;

            int32_t  cx = 0, cy = 0, cz = 0;
        };

        std::vector<ScheduleEntry> m_scheduleOrder;

        std::vector<uint8_t> m_scheduleTaken;

        void selectScheduleOrder(uint32_t count);

        static uint32_t coarsestOwed(uint16_t owedMask) {
            for (uint32_t lod = SVO_MAX_LODS; lod-- > 0; ) {
                if (owedMask & (1u << lod)) return lod;
            }
            return SVO_MAX_LODS;
        }

        void requeue(uint32_t macroIdx, uint32_t lod) {
            m_dirty[macroIdx] |= static_cast<uint16_t>(1u << lod);
        }

        MeshBuilder m_mesher;

        VoxelBakeConfig m_config;
        VoxelBakeStats  m_stats;

        CUstream m_stream = nullptr;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        std::unordered_map<uint32_t, uint64_t> m_generation;

        std::unordered_map<uint32_t, uint16_t> m_dirty;

        std::deque<BakeJob> m_jobs;
        std::vector<JobSlot> m_slots;

        std::vector<uint64_t> m_residencyStamp;
        uint64_t              m_residencyEpoch = 1;

        std::vector<std::array<int32_t, 3>> m_residencyScratch;

        uint64_t m_nextJobId = 1;
    };

}
