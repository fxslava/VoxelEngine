#pragma once

#include "compute/cuda/cudaGpuProfiler.h"
#include "compute/cudaManager.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/adaptiveResidency.h"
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
    inline constexpr uint64_t kMeshGovernorPercent = 85;
    struct VirtualGeometryConfig {
        uint32_t maxChunksPerBatch = 64;

        uint32_t maxCellsPerChunk = 32768;

        // Cells the shared arena can hold at once, and so the largest concatenation one
        // extract/count/scan/generate quartet can cover. A batch that wants more is meshed
        // in successive waves rather than growing the allocation; it must be at least
        // maxCellsPerChunk or the largest single chunk could never be placed.
        uint32_t maxBatchCells = 2u * 1024u * 1024u;

        // Chunks one wave may cover; 0 means no cap. Purely empirical, and NOT monotonic --
        // measured on CraterLandscape (900 frames, total GPU / worst batch):
        //   uncapped 195 ms / 83 ms, 64 -> 114 / 80, 32 -> 38 / 2.0, 16 -> 128 / 80.
        // 32 reproduced across three runs and the others across two, so the dip is real, but
        // its mechanism is not established -- a wider or narrower wave costing 3x more than
        // this one wants a profiler, not another guess. Treat the value as tuned for one card
        // and re-measure before trusting it on another.
        uint32_t maxChunksPerWave = 32;

        uint32_t lodMask = (1u << SVO_MAX_LODS) - 1u;

        // Records what happened to every chunk that entered a batch, so a hole can be asked
        // what the estimate said and whether its publish was withheld. Feeds the trace.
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

        // Runs the CAPACITY SWEEP took, which never went through the coordinator. Counted
        // apart from `evicted` because the two have different causes and only one of them
        // is visible in the eviction queue: a unit that is published over and over with
        // `evicted 0` is being swept out of a full pool, and without this counter that
        // shows up as a run vanishing with nothing to blame. It can no longer mean "the
        // camera moved" -- distance deletes nothing now, so a nonzero count here is real
        // memory pressure and nothing else.
        uint32_t budgetEvicted    = 0;

        uint32_t lastCells    = 0;
        uint32_t lastVertices = 0;

        bool plugged = false;
    };

    // One unit fed to the mesher on its own, with the density the mesher reads dumped
    // beside the answer it gave.
    //
    // THE POINT IS THE ARITHMETIC, not the vertex count. Density is a quantised BAND
    // around the surface -- densityQuantise() maps a signed distance d to
    // 127 - (d/band)*127, clamped -- so a page whose largest sample is under 127 has no
    // matter in it AND says how far away the surface got: (127 - max)/127 * band metres.
    // That distinguishes "the mesher is broken" from "the surface passes between two
    // samples of this cascade", which no vertex count can.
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

        // Bounding box of the samples that ARE inside matter, in page-local sample
        // indices. Where in the page the rock is, without a picture -- which is what says
        // how much clear space sits between a full page and an empty neighbour. All -1
        // when nothing is above the isovalue.
        int32_t occupiedMin[3] = { -1, -1, -1 };
        int32_t occupiedMax[3] = { -1, -1, -1 };

        // (127 - maxDensity) / 127 * band. Zero once anything is above the isovalue.
        float nearestSurfaceMetres = 0.0f;

        // Answered on the page's own interior lattice, where no neighbour is involved.
        uint32_t interiorEdges    = 0;
        uint32_t crossingEdges    = 0;
        uint32_t interiorCells    = 0;
        uint32_t crossingCells    = 0;

        // The engine's answer for the same unit, from the same kernel the bake runs --
        // which also reads the +1 plane out of the three neighbouring pages.
        bool     kernelRan      = false;
        uint32_t kernelCells    = 0;
        uint32_t kernelVertices = 0;
    };

    // What the queues think of one (unit, cascade) at this instant. "No run" and "no run
    // AND nobody has asked for one" are different defects: the first is latency, the
    // second is a stall, and a stored-mask bitmask shows them as the same zero.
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

        // Runs the capacity sweep took. Not coordinator evictions: nothing asked for the
        // slot, the pool was simply full.
        uint64_t chunksBudgetEvicted = 0;
        uint64_t chunksEmpty   = 0;
        uint64_t allocFailures = 0;
        uint64_t haloChunks = 0; // L0 cells sharing the positive sample boundary
        uint64_t gradientHaloChunks = 0; // reverse low-face taps
        uint64_t cascadeHaloChunks = 0; // all coarser levels

        uint64_t bakedAtLod[SVO_MAX_LODS] = {0};

        uint64_t meshingDispatches = 0;
        uint64_t updateTicks       = 0;

        // What one batch actually costs to ISSUE. A wave is a counts memset, one cell
        // extract over every chunk, then one count / scan / generate over the concatenation
        // of their cells -- so `meshLaunches` grows with the number of WAVES, and the
        // scan's own recursion is counted rather than assumed.
        uint64_t meshLaunches      = 0;

        // Quartets actually issued, and the largest concatenation one of them covered. A
        // batch splits into several waves when it outgrows either maxChunksPerWave or the
        // shared arena, so waves >= dispatches always and the gap is what the caps cost.
        uint64_t meshWaves         = 0;
        uint64_t meshWaveCells     = 0;
        uint64_t meshIssueMicros   = 0;
        uint64_t meshIssuePeakMicros = 0;

        // GPU time the mesh pass itself took, sampled one batch late. The extract gives the
        // device one block per chunk in a single launch and the count/scan/generate span the
        // whole concatenated cell list, so this measures occupancy over the batch rather
        // than the sum of n chunks meshed one at a time.
        uint64_t meshGpuMicros      = 0;
        uint64_t meshGpuMicrosPeak  = 0;
        uint64_t meshGpuMicrosTotal = 0;

        // What the worst batch was actually made of. Without these the peak is a number with
        // no shape, and a batch that is slow because it is BIG cannot be told from one that
        // is slow because every chunk in it is expensive.
        uint64_t meshGpuPeakChunks  = 0;
        uint64_t meshGpuPeakCells   = 0;

        // Chunks the mesh loop actually launched for, i.e. those with cells to march.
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

        // ---- what the batched residency dispatch collapsed --------------------------
        //
        // `residencyPagesCopied` is the frame's granted pages and `residencyDispatches` is
        // the number of kernel launches that moved them. The ratio IS the optimisation:
        // one launch for the whole frame instead of one cuMemcpyDtoDAsync per grant.
        // A dispatch count that tracks the page count means something is falling through
        // to the immediate path -- the composer, most likely.
        uint64_t residencyPagesCopied = 0;
        uint64_t residencyDispatches  = 0;

        // Table uploads the frame issued, against the grants that dirtied them. Each pager
        // used to flush per grant; now it is at most one per cascade touched.
        uint64_t residencyTableFlushes = 0;

        // Grants the window could not answer and the composer had to, which is path B and
        // the unbaked world. These are NOT batched -- a CSG evaluation needs a stream --
        // so in a fully baked scene this should be 0 and a number that climbs here is the
        // per-frame CSG cost coming back.
        uint64_t residencyComposed = 0;

        // Chunks that entered a Phase 4 batch. Every eviction is one half of a committed
        // operation, so chunksEvicted <= batchedChunks is an invariant and not a tendency.
        uint64_t batchedChunks = 0;

        // Evictions the frame proposed and Phase 3 did not carry out, because the addition
        // they were funding could not run. Growth here is deferred work, not lost work.
        uint64_t evictionsWithheld = 0;

        // Meshes the pool refused, whose records were left holding the geometry they
        // already had rather than being told the chunk is empty.
        uint64_t publishesWithheld = 0;

        uint32_t densityNeeded   = 0;
        uint32_t densityResident = 0;

        uint32_t vistaChunks   = 0;
        uint32_t feedbackChunks = 0;

        // Mode A's plugs, folded into the needed set by the same want() filter as the
        // other two ways in.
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

        // Meshing and compaction run on a private CU_STREAM_NON_BLOCKING stream, so nothing
        // is ordered against them by default -- not the extraction that builds the draw
        // list, and not the fence the graphics queue waits on. This is what puts them back
        // in the chain: `consumer` will not begin until this frame's Phase 4 has landed.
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

        // A SHARPER occupancy answer than the one the vista culls with, for diagnostics
        // only. setVistaOccupancy binds a hull test over the whole CSG tree; this counts
        // the individual primitives whose solid bounds reach a box. Nothing in the frame
        // reads it -- a second oracle the traversal trusted is how two cascades come to
        // disagree about the same volume.
        using AstProbeFn = std::function<uint32_t(const WorldBounds&)>;

        void setAstProbe(AstProbeFn fn) { m_astProbe = std::move(fn); }

        uint32_t astPrimitivesIn(const WorldBounds& box) const {
            return m_astProbe ? m_astProbe(box) : 0u;
        }
        bool hasAstProbe() const { return static_cast<bool>(m_astProbe); }

        // Builds the draw list top-down from the vista's own units. Called from the render
        // side, which is where the camera bands live; the plugs it produces are folded into
        // the NEXT buildNeeded(), so a hole reported here is asked for rather than merely
        // counted.
        void buildVistaRenderList(float camVoxX, float camVoxY, float camVoxZ,
                                  const float* lodMinDist, const float* lodMaxDist);

        void setVistaOccupancy(VistaManager::OccupancyFn fn);

        // The render traversal's occupancy, in the address IT holds -- a cascade and a unit
        // index -- rather than as a world box.
        //
        // setVistaOccupancy() adapts the box form for it by rebuilding the unit's bounds on
        // every call, which is fine for a hull test and wasteful for an index whose key IS
        // the unit. Installing this replaces that adapter. The vista keeps the box form:
        // its own sweep walks unit COORDINATES it has not turned into indices yet.
        void setVistaUnitOccupancy(render::VistaRenderManager::UnitOccupancyFn fn);

        // The GPU Compute lane's block for this stream. Shared with anything else that
        // submits here -- the mesh cache's compaction, and the layer caches' decodes -- so
        // their zones land on one timeline rather than three.
        CudaGpuProfiler* gpuProfiler() { return &m_gpuProfiler; }

        // Debug isolation. With feedback off the vista is the only thing driving the
        // cache, which is what makes the shells' rotation invariance and their empty-space
        // culling visible rather than merely asserted.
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

        // Every hole the last render-list build found, cross-examined against the AST
        // oracle, the measured-empty set, the addition queue and the bake journal. Returns
        // the number of lines it logged.
        uint32_t auditHoles(uint32_t maxReported = 24) const;

        // The other hole domain: the per-record draw walk, which visits everything resident
        // rather than only what the vista named. The two counts are not the same number.
        void auditDrawHoles(uint32_t maxReported = 24) const;

        const std::unordered_map<PageKey, BakeJournalEntry>& journal() const { return m_journal; }

        // The record half of the record/replay harness: this frame's needed set, both
        // queues, and what Phase 4 actually did with each chunk it batched. Only populated
        // while `traceHoles` is on, because the batch outcomes are accumulated there.
        void fillTrace(GeometryTraceFrame& out) const;

        // Debug-only readback. An absent unit reports missing without a fault.
        bool probeUnit(uint32_t lod, int32_t ux, int32_t uy, int32_t uz,
                       UnitDensityProbe& out);

        // Read-only, cheap, and keyed the way everything else is: the unit's anchor chunk
        // plus its cascade.
        UnitQueueStatus queueStatusOf(uint32_t lod, int32_t ux, int32_t uy, int32_t uz) const;

        // Told by the render side when the capacity sweep takes a run. The sweep lives
        // outside this class and keeps no history of its own, so without being told, a run
        // swept out of a full pool is indistinguishable here from one that was never baked.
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

            // The chunk's generation WHEN THE BAKE WAS BATCHED, not when it is published.
            // Estimate and mesh are at least a tick apart, so an edit can land in between;
            // stamping the publish-time generation would file "measured empty" against
            // content the estimate never saw.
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

        // Sizes the pinned block that carries one batch's requests up and its two counts
        // back. Returns false if the host memory could not be page-locked.
        bool resizePinnedBatch(uint32_t entries);

        void dispatchEstimate();

        void finishEstimate();

        // Meshes everything currently packed into the cell arena and empties it. Called once
        // per batch in the common case, and again per wave whenever a batch's estimates do
        // not all fit at once.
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

        // ---- THE DEFERRED RESIDENCY BATCH ---------------------------------------------
        //
        // Phase 3 grants residency for every chunk in the batch AND for the ten-unit halo
        // around each of them, which at the shipping batch size is up to 704 grants in one
        // frame. On the streamed path a grant is not a decode -- it is a 32 KiB copy out of
        // the toroidal window and one page-table entry -- so issuing them as they are
        // decided spends a driver launch and a table upload per grant on work the hardware
        // finishes in microseconds.
        //
        // So nothing is issued during the commit loop. Grants accumulate here, GROUPED BY
        // OPERATION AND BY CASCADE, and dispatchResidencyBatch() issues each group once:
        //
        //   Unpack   -- the window copy. One HtoD of the pair array, one launch of
        //               copy_pages_batched_kernel for every cascade at once (a page is
        //               32 KiB whatever cascade it belongs to, and both ends are absolute
        //               device pointers, so there is nothing to split on).
        //   Table    -- one flushTableToGPU plus one flushCoarseTableToGPU per cascade
        //               touched, in place of one per grant. The dirty range is per cascade
        //               and unions across the batch, so this is a pure collapse.
        //   Compose  -- the CSG path. NOT batched: it needs a stream and it is per chunk.
        //               Collected so it runs after the unpacks rather than interleaved,
        //               and counted so a baked scene that starts paying for it is visible.
        //
        // ⚠️ ORDERING IS THE WHOLE CORRECTNESS ARGUMENT. Between a grant and the dispatch
        // the page table names a page whose bytes are still the previous occupant's. The
        // dispatch runs at the end of applyOperations(), on m_stream, which is the same
        // stream Phase 4 meshes on and is ordered ahead of it -- so no consumer can observe
        // the gap. Anything that wants to read a page SOONER than that must use the
        // immediate makeResident() instead. Diagnostic probes only inspect current slots.
        // THE HALO gatherResidencyNeighbourhood() ASKS FOR: the 2x2x2 corner block plus the
        // three low faces. It sizes the batch's worst case, so it is spelled once here and
        // the gather is asserted against it rather than the two drifting apart.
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
        // A chunk's content version. It advances every time the chunk is invalidated, and
        // it is what stops a "baked to nothing" memo answering for content it never saw --
        // MeshResolution::isKnownEmptyAt compares against it.
        //
        // Sparse on purpose: only chunks that have actually been invalidated carry an
        // entry, and the epoch covers invalidateAll() without touching 300k of them.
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

        // A capacity eviction of a camera dependency indicates the active
        // coverage itself no longer fits. Regroup complete siblings at
        // the next live level, keeping the original hardware mask intact.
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

        // The GPU Compute lane's zones, on THIS stream. It lives here rather than beside
        // the frame loop because the geometry stream is the one the mesher runs on, and a
        // zone has to open and close on the stream whose work it is measuring.
        CudaGpuProfiler m_gpuProfiler;

        // Around the per-chunk mesh loop, so the audit has the GPU side of it and not just
        // the CPU cost of naming the launches. Read one batch late, the way the compaction
        // timing is: the pair this batch records has certainly not landed yet.
        CUevent  m_meshBegin = nullptr;
        CUevent  m_meshEnd   = nullptr;
        CUevent  m_frameDone    = nullptr;

        CUdeviceptr m_dRequests = 0;
        CUdeviceptr m_dCells    = 0;
        CUdeviceptr m_dVertices = 0;
        CUdeviceptr m_dCellList = 0;

        // The batched mesh pass's tables. `m_dCellCounts` is the only one the GPU writes:
        // the extract reports how much of each slice it actually filled, and the count and
        // generate read it back to know where each slice ends.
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

        // The batch the GPU timing about to be read belongs to. The pair is sampled one
        // batch late, so its composition has to be carried forward to be attributed.
        uint32_t m_prevBatchChunks = 0;
        uint32_t m_prevBatchCells  = 0;

        // ⚠️ PAGE-LOCKED, AND THIS IS THE WHOLE OF WHAT dispatchEstimate() COST.
        //
        // cuMemcpyDtoHAsync into an ordinary std::vector is not asynchronous at all: a
        // PAGEABLE destination forces the driver to finish the copy before it returns,
        // which means draining every operation already queued on the stream ahead of it.
        // Measured on voxelized_rebake.scene, that drain was 23.81 ms of a 23.84 ms
        // dispatchEstimate() -- while the kernel launches it was blamed on cost 0.007 ms
        // for all of them together.
        //
        // One allocation, three views: the requests going up, and the two counts coming
        // back. `m_batchCapacity` is what m_hostCells.size() used to answer.
        uint8_t*        m_pinnedBatch    = nullptr;
        McChunkRequest* m_hostRequests   = nullptr;
        uint32_t*       m_hostCells      = nullptr;
        uint32_t*       m_hostVertices   = nullptr;

        // The sampling table rides in the same pinned block for the same reason. It used to
        // be uploaded from a stack array, which was harmless where it sat -- after the wait,
        // with the stream already drained -- and is not harmless now that the estimate reads
        // the table and the upload happens with a full stream in front of it. A PAGEABLE
        // source makes cuMemcpyHtoDAsync synchronise the stream before it even starts.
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

        // Chunks the window could not answer, held for the composer pass after the
        // unpacks. Coordinates rather than keys, because makeResident() takes coordinates.
        std::vector<std::array<int32_t, 3>> m_residencyComposePending;

        // One bit per cascade whose page table this frame dirtied. Bit 0 is LOD0's fine
        // table; bits 1.. are the coarse cascades'.
        uint32_t m_residencyTablesDirty = 0;

        // Resolved once at bring-up. Null means the deployed svo.ptx predates the kernel,
        // which the dispatch survives by copying one page at a time -- see the note where
        // it is resolved for why it must never be looked up by name at the call site.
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
