#pragma once

#include "compute/cuda/cudaGpuProfiler.h"
#include "compute/cudaManager.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/adaptiveResidency.h"
#include "compute/svo/cudaCacheCapacity.h"
#include "compute/svo/coarsePager.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/geometryTrace.h"
#include "compute/svo/globalPageManager.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/pingPongMeshCache.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/virtualGeometryFrame.h"
#include "compute/svo/terrainStore.h"
#include "compute/svo/vistaManager.h"
#include "compute/svo/vistaRenderManager.h"

#include <array>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compute::svo {
    struct VirtualGeometryConfig {
        uint32_t maxChunksPerBatch = 64;

        uint32_t maxCellsPerChunk = 32768;

        // Capacity in cells per mesh wave, clamped to at least one full chunk.
        uint32_t maxBatchCells = 2u * 1024u * 1024u;

        // Zero disables the chunk count limit. The cell arena still bounds each wave.
        uint32_t maxChunksPerWave = 32;

        uint32_t lodMask = (1u << SVO_MAX_LODS) - 1u;

        // Collect per-key bake history and batch outcomes for diagnostics.
        bool traceHoles = false;
    };

    // One batched chunk's history, kept only while `traceHoles` is on.
    struct BakeJournalEntry {
        uint32_t batched          = 0;
        uint32_t residencyRefused = 0;
        uint32_t evicted          = 0;
        uint32_t allocFailed      = 0;
        uint32_t withheld         = 0;
        uint32_t published        = 0;
        uint32_t measuredEmpty    = 0;

        // Removals by the vertex budget sweep. Its ceiling can be below physical capacity.
        uint32_t budgetEvicted    = 0;

        uint32_t lastCells    = 0;
        uint32_t lastVertices = 0;

        bool plugged = false;
    };

    // Compare interior samples with the GPU estimate, including its boundary reads.
    // Quantization clamps 127 - (distance / band) * 127. Inverting the maximum
    // sample estimates the nearest sampled distance within the band.
    struct UnitDensityProbe {
        bool valid = false;

        uint32_t lod     = 0;
        int32_t  ux = 0, uy = 0, uz = 0;
        uint32_t unitIdx = 0;
        int32_t  anchorCx = 0, anchorCy = 0, anchorCz = 0;

        float originWorld[3] = { 0.0f, 0.0f, 0.0f };
        float voxelStep  = 0.0f;
        float spanMetres = 0.0f;
        float bandMetres = 0.0f;

        bool     coarse         = false;
        bool     residentBefore = false;
        bool     residentAfter  = false;

        // Before/after retained for diagnostic clients. A probe cannot change residency.
        uint32_t pageStateBefore = 0;
        uint32_t pageState = 0;
        uint32_t pageIndex = UINT32_MAX;
        bool     pageRead  = false;

        uint32_t samples = 0;
        uint8_t  minDensity = 255;
        uint8_t  maxDensity = 0;
        double   meanDensity = 0.0;

        // The mesher's own test is `d > 127`, so 127 exactly counts as outside.
        uint32_t aboveIso       = 0;
        uint32_t atIso          = 0;
        uint32_t saturatedEmpty = 0;
        uint32_t saturatedSolid = 0;

        int32_t maxAt[3] = { -1, -1, -1 };

        // Page-local bounds of samples above the isovalue, or all -1 if empty.
        int32_t occupiedMin[3] = { -1, -1, -1 };
        int32_t occupiedMax[3] = { -1, -1, -1 };

        // (127 - maxDensity) / 127 * band. Zero once anything is above the isovalue.
        float nearestSurfaceMetres = 0.0f;

        // Answered on the page's own interior lattice, where no neighbour is involved.
        uint32_t interiorEdges    = 0;
        uint32_t crossingEdges    = 0;
        uint32_t interiorCells    = 0;
        uint32_t crossingCells    = 0;

        // Single-unit GPU estimate including samples across the positive faces.
        bool     kernelRan      = false;
        uint32_t kernelCells    = 0;
        uint32_t kernelVertices = 0;
    };

    // Snapshot of demand, scheduled work and bake history for one unit and LOD.
    struct UnitQueueStatus {
        bool valid = false;

        bool needed     = false;
        bool adding     = false;
        bool refreshing = false;
        bool evicting   = false;
        bool batching   = false;
        bool guaranteed = false;

        bool measuredEmpty = false;

        float distSq = 0.0f;

        bool             journalKnown = false;
        BakeJournalEntry journal;
    };

    struct VirtualGeometryStats {
        uint32_t neededChunks = 0;
        uint32_t additions    = 0;
        uint32_t refreshes    = 0;
        uint64_t refreshed = 0, refreshSlotChecks = 0, refreshSlotChanges = 0, refreshDeferred = 0;
        uint32_t evictions    = 0;
        uint32_t matched      = 0;

        MatchBound bound = MatchBound::Additions;

        uint32_t requestedChunks = 0;
        uint32_t schedulingLod   = SVO_MAX_LODS;

        uint64_t chunksBaked   = 0;
        uint64_t chunksEvicted = 0;

        // Runs removed by the vertex budget sweep, counted separately from evictOne.
        uint64_t chunksBudgetEvicted = 0;
        uint64_t chunksEmpty   = 0;
        uint64_t allocFailures = 0;
        uint64_t haloChunks = 0; // L0 cells sharing the positive sample boundary
        uint64_t gradientHaloChunks = 0; // reverse low-face taps
        uint64_t cascadeHaloChunks = 0; // all coarser levels

        uint64_t bakedAtLod[SVO_MAX_LODS] = {0};

        uint64_t meshingDispatches = 0;
        uint64_t updateTicks       = 0;

        // Counts each wave's memset and extract plus the launches reported by the mesher.
        uint64_t meshLaunches      = 0;

        // Waves issued and peak cells in one wave. Empty batches can issue no waves.
        uint64_t meshWaves         = 0;
        uint64_t meshWaveCells     = 0;
        uint64_t meshIssueMicros   = 0;
        uint64_t meshIssuePeakMicros = 0;

        // Elapsed time sampled from a completed pair of CUDA events.
        uint64_t meshGpuMicros      = 0;
        uint64_t meshGpuMicrosPeak  = 0;
        uint64_t meshGpuMicrosTotal = 0;

        // Workload associated with the longest sampled interval.
        uint64_t meshGpuPeakChunks  = 0;
        uint64_t meshGpuPeakCells   = 0;

        // Chunks submitted to mesh waves.
        uint64_t meshedChunks      = 0;

        uint64_t updateCpuMicros     = 0;
        uint64_t updateCpuMicrosPeak = 0;
        uint64_t estimateWaitMicros  = 0; // retained for telemetry compatibility
        uint64_t estimateDeferredFrames = 0;
        uint64_t estimateDiscardedChunks = 0;

        uint64_t phase1CpuMicros = 0;
        uint64_t phase2CpuMicros = 0;
        uint64_t phase3CpuMicros = 0;
        uint64_t phase4CpuMicros = 0;

        uint64_t residencyRequests = 0;
        uint64_t residencyAcquires = 0;
        uint64_t residencyRefusals = 0;

        // Deferred copies include the per-page fallback. Only kernel dispatches
        // increment residencyDispatches. Provider uploads use a separate path.
        uint64_t residencyPagesCopied = 0;
        uint64_t residencyDispatches  = 0;

        // Explicit per-cascade flush calls made by dispatchResidencyBatch.
        uint64_t residencyTableFlushes = 0;

        // Fine-page composer attempts, including refusals.
        uint64_t residencyComposed = 0;

        // Chunks admitted to the estimate batch before validation and promotion.
        uint64_t batchedChunks = 0;

        // Paired victims withheld during admission, validation or reservation.
        uint64_t evictionsWithheld = 0;

        // Nonempty estimates without a published replacement. Keep any existing run.
        uint64_t publishesWithheld = 0;

        uint32_t densityNeeded   = 0;
        uint32_t densityResident = 0;

        uint32_t vistaChunks   = 0;
        uint32_t feedbackChunks = 0;

        // Plug requests accepted by the non-adaptive demand filter.
        uint32_t plugChunks = 0;
    };

    class VirtualGeometryManager final : public IGeometryLedger, public IGeometryPhaseSink {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, render::PingPongMeshCache* cache,
                        render::MeshResolution* resolution, const VirtualGeometryConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_resolution != nullptr; }

        void setConfig(const VirtualGeometryConfig& config);
        const VirtualGeometryConfig& config() const { return m_config; }

        CUstream stream() const { return m_stream; }

        // Order the consumer after geometry work on the private nonblocking stream.
        // Call before draw extraction and signaling graphics.
        void fenceInto(CUstream consumer);

        void setFocalPixels(float pixels) { m_focalPixels = pixels; }

        void setViewerPosition(float x, float y, float z, bool feedbackCamera = false) {
            // The editor schedules its first Vista before projection feedback.
            // A standalone pager may supply a position just for queue ordering.
            m_feedbackCamera = feedbackCamera;
            const bool cut = m_hasViewer && m_svo && AdaptiveResidency::cameraCut(
                x-m_viewerX,y-m_viewerY,z-m_viewerZ,m_svo->getWorldConfig().getVoxelSizeX(),
                m_vista.config().halfExtentUnits);
            m_viewerX = x; m_viewerY = y; m_viewerZ = z;
            m_hasViewer = true;
            m_vista.setProvider(m_pager ? m_pager->provider() : nullptr);
            int32_t ox = 0, oy = 0, oz = 0, nx = 0, ny = 0, nz = 0;
            const bool known = m_vista.cameraChunk(ox, oy, oz);
            m_vista.update(x, y, z);
            if (known && m_vista.cameraChunk(nx, ny, nz) && (ox != nx || oy != ny || oz != nz)) {
                m_vistaRender.clear();
                // Crossing a cell boundary during a continuous flight must
                // not discard a valid cover. A camera cut starts a new sweep.
                if (cut) {
                    m_visibleScratch.clear();
                    m_adaptive.reset();
                    ++m_feedbackEpoch;
                    m_pendingMinimum = 0;
                    m_minimumLod = 0;
                    m_vista.setLiveLodMask(m_liveLodMask);
                    m_vista.update(x, y, z);
                }
            }
        }

        void setPageManager(GlobalPageManager* pages) { m_pages = pages; }
        GlobalPageManager* pageManager() const { return m_pages; }

        void setDensityPager(DensityPager* pager) {
            m_pager = pager;
            m_vista.setProvider(pager ? pager->provider() : nullptr);
            if (pager && !m_pages) m_pages = pager->pageManager();
        }
        DensityPager* densityPager() const { return m_pager; }

        void setCoarsePager(CoarsePager* pager) {
            m_coarsePager = pager;
            if (pager && !m_pages) m_pages = pager->pageManager();
            refreshSampling();
        }
        CoarsePager* coarsePager() const { return m_coarsePager; }

        void submitVisible(const uint32_t* packedPageIds, uint32_t count);

        VistaManager&       vista()     { return m_vista; }
        const VistaManager& vistaView() const { return m_vista; }

        render::VistaRenderManager&       vistaRender()     { return m_vistaRender; }
        const render::VistaRenderManager& vistaRenderView() const { return m_vistaRender; }

        // Diagnostic count of primitives whose solid bounds intersect a box.
        // Rendering uses the configured Vista occupancy test.
        using AstProbeFn = std::function<uint32_t(const WorldBounds&)>;

        void setAstProbe(AstProbeFn fn) { m_astProbe = std::move(fn); }

        uint32_t astPrimitivesIn(const WorldBounds& box) const {
            return m_astProbe ? m_astProbe(box) : 0u;
        }
        bool hasAstProbe() const { return static_cast<bool>(m_astProbe); }

        // Build the Vista draw list. Non-adaptive demand includes missing units
        // from the resulting plug requests on the next buildNeeded call.
        void buildVistaRenderList(float camVoxX, float camVoxY, float camVoxZ,
                                  const float* lodMinDist, const float* lodMaxDist);

        void setVistaOccupancy(VistaManager::OccupancyFn fn);

        // Override the traversal's box adapter with an occupancy lookup by LOD and
        // unit index. The Vista sweep keeps the box callback.
        void setVistaUnitOccupancy(render::VistaRenderManager::UnitOccupancyFn fn);

        // CUDA profiler shared by work submitted to this stream.
        CudaGpuProfiler* gpuProfiler() { return &m_gpuProfiler; }

        // Invalidate prior feedback on a scene reset, camera cut or feedback toggle.
        uint64_t feedbackEpoch() const { return m_feedbackEpoch; }
        void setFeedbackEnabled(bool enabled) {
            if (enabled != m_feedbackEnabled) { m_adaptive.reset(); ++m_feedbackEpoch; }
            m_feedbackEnabled = enabled;
            if (!enabled) m_visibleScratch.clear();
        }
        bool feedbackEnabled() const { return m_feedbackEnabled; }

        void setVistaEnabled(bool enabled) {
            if (m_vistaEnabled == enabled) return;
            m_vistaEnabled = enabled;
            m_vistaRender.clear();
            m_vista.invalidate();
        }
        bool vistaEnabled() const { return m_vistaEnabled; }

        void invalidate(const std::vector<ChunkRef>& footprint);

        void invalidateChunk(int32_t cx, int32_t cy, int32_t cz);

        void invalidateAll();
        // Lifecycle only, after the world owner has drained the previous scene.
        void resetWorld();

        void update();

        void drain();

        // Correlate traversal holes with demand, occupancy and bake history.
        uint32_t auditHoles(uint32_t maxReported = 24) const;

        // Check the separate draw walk over resident records.
        void auditDrawHoles(uint32_t maxReported = 24) const;

        const std::unordered_map<PageKey, BakeJournalEntry>& journal() const { return m_journal; }

        // Capture current queues and batch outcomes. Outcomes require traceHoles.
        void fillTrace(GeometryTraceFrame& out) const;

        // Debug-only readback. An absent unit reports missing without a fault.
        bool probeUnit(uint32_t lod, int32_t ux, int32_t uy, int32_t uz,
                       UnitDensityProbe& out);

        // Resolve diagnostic status by unit anchor and cascade.
        UnitQueueStatus queueStatusOf(uint32_t lod, int32_t ux, int32_t uy, int32_t uz) const;

        // Record a render-side budget removal and reevaluate the coverage floor.
        void noteBudgetEviction(uint32_t macroIdx, uint32_t lod);
        const std::unordered_set<PageKey>* cameraDemand() const {
            return adaptiveTraversal() ? &m_neededSeen : nullptr;
        }

        const std::unordered_set<PageKey>& priorityAnchors() const { return m_priorityAnchors; }
        void traceDrawCommands(uint32_t lod, uint32_t count) const;

        const VirtualGeometryStats& stats() const { return m_stats; }

        bool isResident(PageKey key) const override;
        bool needsRefresh(PageKey key) const override;

        void collectResidentPages(std::vector<ResidentPageView>& out) const override;

        void applyOperations(const std::vector<GeometryOperation>& ops) override;

        void meshOperations(const std::vector<GeometryOperation>& ops) override;

        void flipTables() override;

    private:
        struct BatchChunk {
            PageKey  key      = kInvalidPageKey;
            uint32_t macroIdx = 0;
            uint32_t lod      = 0;
            uint32_t cx = 0, cy = 0, cz = 0;

            uint32_t unitIdx = 0;
            uint32_t ux = 0, uy = 0, uz = 0;

            bool plugged = false;

            uint32_t cells    = 0;
            uint32_t vertices = 0;

            // Retain the generation sampled for the estimate. An intervening edit
            // must not stamp an older result with the new generation.
            uint64_t generation = 0;
            uint64_t contentRevision = 0;

            std::array<uint32_t, 11> slots{};
            GeometryOperation match;
            render::PendingMesh pending;
        };

        void buildNeeded();
        uint64_t contentRevision(PageKey key, const TerrainStore::PreviewFrame* frame=nullptr) const;
        std::shared_ptr<const TerrainStore::PreviewFrame> m_refreshFrame;
        bool changedSinceBake(PageKey key) const;
        std::unordered_map<PageKey, uint64_t> m_bakedRevisions;
        std::unordered_set<PageKey> m_densityPending;

        void collectFreeSlots();

        // Resize the shared pinned block. Return false on allocation failure.
        bool resizePinnedBatch(uint32_t entries);

        void dispatchEstimate();

        void finishEstimate();

        // Issue one packed wave. Both the cell arena and chunk limit can split a batch.
        void flushMeshWave();

        uint32_t cellArenaCells() const;

        void uploadLodSampling();

        void publishBatch();

        void evictOne(const GeometryOperation& op);

        void buildDensityNeeded();
        void traceMesh(const char* event, PageKey key, uint64_t revision) const;
        uint64_t bakedRevision(PageKey key) const;
        bool checkRefreshSlots(BatchChunk& chunk, bool snapshot);
        // Request descriptors only. No change to cell, density, scratch or vertex pools.
        uint32_t requestCapacity() const {
            return m_config.maxChunksPerBatch + std::min(8u, m_config.maxChunksPerBatch);
        }

        // The halo contains a 2x2x2 corner block and three low-face neighbors.
        // A grant may update the host table before the window copy has run.
        // Queue deferred copies and composition on m_stream before table publication
        // and estimation. Provider uploads may already be queued during admission.
        static constexpr uint32_t kResidencyNeighbours = 11;

        struct ResidencyGrant {
            DeferredPageCopy copy;
            uint32_t         lod = 0;
        };

        bool fillResidency(const BatchChunk& chunk);

        // Issue everything accumulated, then clear it. Safe to call with nothing pending.
        void dispatchResidencyBatch();

        bool ensureResidencyBatchCapacity(uint32_t pairs);

        void releaseResidencyBatch();

        void gatherResidencyNeighbourhood(const BatchChunk& chunk,
                                          std::vector<std::array<int32_t, 3>>& out) const;

        void resolveUnit(BatchChunk& chunk) const;

        bool unitDensityReadable(const BatchChunk& chunk) const;

        void expandHalo(int32_t cx, int32_t cy, int32_t cz);


    public:
        // Sparse per-chunk and LOD invalidations share a global generation floor.
        // An empty result is reusable only for the generation it measured.
        uint64_t generationOf(uint32_t macroIdx, uint32_t lod = 0) const {
            const auto it = m_chunkGeneration.find((uint64_t(lod) << 32) | macroIdx);
            const uint64_t own = (it == m_chunkGeneration.end()) ? 0ull : it->second;
            return own > m_generationEpoch ? own : m_generationEpoch;
        }

    private:
        std::unordered_map<uint64_t, uint64_t> m_chunkGeneration;
        uint64_t m_generationCounter = 0;
        uint64_t m_generationEpoch   = 0;

        void allocateBatchBuffers();
        void resizeBatchBuffers();
        void freeBatchBuffers();

        void noteJournal(PageKey key, const std::function<void(BakeJournalEntry&)>& fn);

        void refreshSampling();

        bool meshEnabled() const;

        void warnIfArenaCannotFeedTheBatch() const;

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

        bool bakeableAt(uint32_t lod) const {
            return lod < SVO_MAX_LODS && (m_liveLodMask & (1u << lod)) != 0;
        }

        uint32_t finestBakeableLod() const {
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (bakeableAt(lod)) return lod;
            }
            return SVO_MAX_LODS;
        }

        void chunkOf(uint32_t macroIdx, uint32_t& cx, uint32_t& cy, uint32_t& cz) const {
            cy = macroIdx / (m_gridX * m_gridZ);
            const uint32_t rem = macroIdx % (m_gridX * m_gridZ);
            cz = rem / m_gridX;
            cx = rem % m_gridX;
        }

        float distSqTo(uint32_t cx, uint32_t cy, uint32_t cz) const;

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        render::PingPongMeshCache* m_ping       = nullptr;
        render::MeshResolution*    m_resolution = nullptr;

        GlobalPageManager* m_pages       = nullptr;
        DensityPager*      m_pager       = nullptr;
        CoarsePager*       m_coarsePager = nullptr;

        MeshBuilder m_mesher;

        VirtualGeometryConfig m_config;
        VirtualGeometryStats  m_stats;

        VirtualGeometryFrame m_frame;

        // Reconcile the coverage floor after budget removals, persistent
        // supply starvation or recovery. Keep the hardware mask intact.
        void reconcileMeshPressure();
        void selectFeedbackSplits();
        bool adaptiveTraversal() const {
            return AdaptiveResidency::enabled() && (m_feedbackCamera || m_focalPixels > 0) && m_hasViewer &&
                m_vistaEnabled && m_feedbackEnabled && m_vistaRender.isReady() &&
                m_vistaRender.mode() == render::VistaRenderMode::SeamlessResidency;
        }
        void selectAdaptiveSplits(float x, float y, float z);
        AdaptiveResidency m_adaptive;
        std::vector<NeededChunk> m_leaves, m_frontier;
        std::unordered_set<PageKey> m_selected;
        std::unordered_set<PageKey> m_priorityAnchors;
        uint64_t m_interestWatermark = 0;
        float m_focalPixels = 0;
        uint64_t m_feedbackEpoch = 1;
        unsigned m_starvedFrames = 0;
        std::unordered_set<PageKey> m_feedbackSplits;
        uint32_t m_minimumLod = 0;
        uint32_t m_pendingMinimum = 0;
        VistaManager m_vista;
        bool         m_vistaEnabled    = true;
        bool         m_feedbackEnabled = true;

        AstProbeFn   m_astProbe;

        render::VistaRenderManager m_vistaRender;

        std::unordered_set<PageKey> m_neededSeen;

        CUstream m_stream = nullptr;
        CUevent  m_residencyCopied = nullptr;
        CUevent  m_estimateDone = nullptr;
        bool     m_estimateInFlight = false;

        // Open and close each zone on the stream whose work it measures.
        CudaGpuProfiler m_gpuProfiler;

        // Poll the mesh timing pair before recording the next batch.
        CUevent  m_meshBegin = nullptr;
        CUevent  m_meshEnd   = nullptr;
        CUevent  m_frameDone    = nullptr;

        CUdeviceptr m_dRequests = 0;
        CUdeviceptr m_dCells    = 0;
        CUdeviceptr m_dVertices = 0;
        CUdeviceptr m_dCellList = 0;

        // Extraction writes m_dCellCounts. Both count and generate kernels use
        // these limits to avoid stale cells beyond the filled portions.
        CUdeviceptr m_dBatchChunks = 0;
        CUdeviceptr m_dCellBase    = 0;
        CUdeviceptr m_dCellCounts  = 0;
        CUdeviceptr m_dLodSampling = 0;

        uint32_t m_cellArenaCells = 0;

        std::vector<McBatchChunk> m_batchChunks;
        // Diagnostic metadata only. The existing estimate and mesh events
        // establish completion without introducing a device wait.
        struct Submission {
            VoxelChunkKey key;
            uint32_t slot;
            uint64_t revision;
            bool refresh;
        };
        std::vector<Submission> m_waveTrace, m_meshTrace;
        void traceCompletedMesh();
        std::vector<uint32_t>     m_cellBase;

        // Retain the previous batch's workload until sampling its event pair.
        uint32_t m_prevBatchChunks = 0;
        uint32_t m_prevBatchCells  = 0;

        // One pinned block holds requests, both count arrays and LOD sampling.
        // The host must leave this storage untouched through the asynchronous estimate.
        uint8_t*        m_pinnedBatch    = nullptr;
        McChunkRequest* m_hostRequests   = nullptr;
        uint32_t*       m_hostCells      = nullptr;
        uint32_t*       m_hostVertices   = nullptr;

        McLodSampling*  m_hostSampling   = nullptr;

        uint32_t        m_batchCapacity  = 0;

        SvoManager::LodSampling m_sampling[SVO_MAX_LODS];
        uint32_t                m_liveLodMask = 0;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        float m_viewerX = 0.0f, m_viewerY = 0.0f, m_viewerZ = 0.0f;
        bool  m_hasViewer = false, m_feedbackCamera = false;

        std::unordered_set<PageKey> m_emptyPairs;

        std::unordered_map<PageKey, BakeJournalEntry> m_journal;

        std::vector<TraceBatched> m_batchOutcome;

        std::vector<NeededChunk>       m_needed;
        std::vector<uint32_t>          m_freeSlots;
        std::vector<BatchChunk>        m_batch;
        std::vector<GeometryOperation> m_committed;
        std::vector<render::ReleasedRun> m_released;

        struct VisibleUnit {
            uint32_t macroIdx = 0;
            uint32_t lod      = 0;
        };
        std::vector<VisibleUnit> m_visibleScratch;
        std::vector<std::array<int32_t, 3>> m_residencyScratch;

        // The deferred batch. `m_residencyGrants` is the accumulation; the two buffers are
        // the pinned staging and the device array copy_pages_batched_kernel reads.
        std::vector<ResidencyGrant> m_residencyGrants;

        // Fine-page composition requests to process after deferred copies.
        std::vector<std::array<int32_t, 3>> m_residencyComposePending;

        // One bit per cascade whose page table this frame dirtied. Bit 0 is LOD0's fine
        // table; bits 1.. are the coarse cascades'.
        uint32_t m_residencyTablesDirty = 0;

        // Optional copy kernel. Null selects stream-ordered per-page copies.
        CUfunction m_kCopyPagesBatched = nullptr;

        void*       m_pinnedResidencyPairs = nullptr;
        CUdeviceptr m_dResidencyPairs      = 0;
        uint32_t    m_residencyPairCapacity = 0;

        std::unordered_map<uint32_t, render::PendingResolution> m_publishing;
        std::vector<uint32_t>                                  m_publishOrder;

        std::unordered_map<PageKey, VistaDemand> m_densityPriorities;
        std::vector<PageKey>       m_densityNeeded;
        std::vector<PageOperation> m_densityOps;
        std::unordered_set<PageKey> m_densitySeen;
        std::unordered_set<PageKey> m_densityFilled;

        uint32_t m_nextSlotId = 1;
    };

}
