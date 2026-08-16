/**
 * @file voxelBakePipeline.h
 * @brief Turns "this chunk changed" into cached geometry, asynchronously.
 *
 * The replacement for re-meshing the visible world every frame. An edit calls
 * invalidate(); this expands the footprint by the mesh dependency halo,
 * coalesces it against whatever is already queued or in flight, and drives the
 * measure -> allocate -> mesh -> publish chain on its own CUDA streams. update()
 * issues work and polls events. It never calls cuStreamSynchronize, and the
 * editor thread never waits on the device.
 *
 * WHAT IT DOES AND DOES NOT OWN
 *
 * It owns MESHING. Density is still written synchronously by RockModifierSystem
 * before invalidate() is called, and the pool is still fully resident. That
 * split is deliberate and is step 3 of the migration in
 * docs/virtualVoxelPaging/design.md: with the density path unchanged, the worst
 * a bug here can produce is a STALE mesh -- visible, reproducible and harmless
 * -- rather than corrupt density. Moving the CSG onto the bake streams and the
 * density into a transient arena is step 4 and comes with the codec.
 *
 * ── THE THREE RULES ──────────────────────────────────────────────────────────
 *
 * 1. THE DEPENDENCY HALO. extract_mc_cells_lod_kernel evaluates cells at
 *    gx..gx+1, gy..gy+1, gz..gz+1, so a cell owned by chunk C reads density out
 *    of C+X, C+Y and C+Z. Editing chunk N therefore invalidates the mesh of N
 *    *and of its seven negative-direction neighbours* -- N-x, N-y, N-z, N-xy,
 *    N-xz, N-yz, N-xyz. Skipping them leaves a one-voxel band of stale surface
 *    along every edit boundary, which looks exactly like a mesher precision bug
 *    and is not one. See expandHalo().
 *
 * 2. COALESCING. A gizmo drag calls apply() every frame. Without coalescing, two
 *    seconds of dragging queues 120 bakes of the same chunks and the queue never
 *    drains. Dirty chunks accumulate in a SET, at most kMaxJobsInFlight jobs
 *    exist at once, and each chunk carries a generation counter: a job whose
 *    chunk generation no longer matches the table's is discarded on completion
 *    rather than published. The bake rate then self-throttles to whatever the
 *    GPU can sustain, and the user gets continuous feedback at that rate instead
 *    of a frozen viewport followed by one late update.
 *
 * 3. STALE BEATS EMPTY. An invalidated chunk keeps drawing its old geometry
 *    until the replacement is published. One frame of slightly wrong surface is
 *    not noticeable; one frame of hole is.
 *
 * ── ...AND RULE 4, WHICH IS ABOUT ORDER RATHER THAN CORRECTNESS ──────────────
 *
 * 4. COARSE BEFORE FINE, THEN NEAR BEFORE FAR -- BUT ONLY OUTSIDE THE NEAR
 *    FIELD. The queue is drained by LOD DESCENDING and by distance second, so
 *    that the whole world gets a cheap LOD2 shell before anything is refined.
 *    That is the right global order and it starves the chunks under the
 *    camera: a streamed world produces tens of thousands of distant LOD2 pairs
 *    and every one of them outranks the LOD0 upgrade of the chunk you are
 *    standing on. So rule 4 is BOUNDED BY DISTANCE -- inside
 *    VoxelBakeConfig::nearFieldRadius, being near beats being coarse. See
 *    selectScheduleOrder() for both halves and for why a quota was not the
 *    answer.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelMeshCache.h"

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compute::svo {

    struct VoxelBakeConfig {
        /// Chunks one job may carry. A large edit is split across several jobs
        /// and therefore across several frames, which is what keeps a
        /// thousand-chunk footprint from becoming one enormous launch burst.
        uint32_t maxChunksPerJob = 32;

        /// Jobs that may be outstanding at once, and therefore -- multiplied by
        /// maxChunksPerJob -- the pipeline's throughput. Set from
        /// core::VoxelMemoryBudget::maxInFlightBakes, which is where the reason
        /// the default is no longer 2 is written down; changeable while the
        /// pipeline is up through setMaxJobsInFlight().
        uint32_t maxJobsInFlight = 16;

        // ======================================================================
        // THE NEAR FIELD: WHERE DISTANCE OUTRANKS COARSENESS
        //
        // Radius in WORLD UNITS around the viewer inside which rule 4 is
        // inverted -- see selectScheduleOrder(). Zero, the default, keeps the
        // strict coarse-first order this had before the near field existed,
        // which is also what a caller with no camera gets.
        //
        // The render manager sets it from the outer edge of the LOD1 band, so
        // "near field" means exactly "the chunks the distance bands want drawn
        // at LOD0 or LOD1" rather than a second, independently-tuned radius that
        // could disagree with the bands and starve the very chunks it exists to
        // favour.
        // ======================================================================
        float nearFieldRadius = 0.0f;

        /// Cells one job may extract, per chunk per LOD. Sized from the measured
        /// worst case (~19k vertices at LOD0, roughly 6.4k cells) with headroom.
        uint32_t maxCellsPerChunk = 32768;

        /// Bake every LOD, or only the ones a chunk is likely to be drawn at.
        /// All three is the correct default -- LOD1 and LOD2 together cost 31%
        /// of LOD0 (measured), so the saving from skipping them is small and the
        /// cost of not having them is a chunk that vanishes when the camera
        /// pulls back.
        uint32_t lodMask = 0x7;
    };

    struct VoxelBakeStats {
        uint32_t dirtyChunks     = 0;  ///< Waiting to be scheduled.
        uint32_t jobsInFlight    = 0;
        uint64_t jobsCompleted   = 0;
        uint64_t chunksBaked     = 0;
        uint64_t chunksSuperseded = 0; ///< Baked, then thrown away as stale. High is fine during a drag.
        uint64_t allocFailures   = 0;  ///< Pool full; the governor owes an eviction.
        uint64_t haloChunks      = 0;  ///< Chunks pulled in by rule 1 rather than edited directly.

        /// (chunk, LOD) pairs still owed a bake. `dirtyChunks` counts CHUNKS, so
        /// a chunk owing all three LODs is one there and three here. The two
        /// together are what says whether the backlog is wide (many chunks) or
        /// deep (few chunks, every LOD), which decide different things.
        uint32_t dirtyLodPairs   = 0;

        /// Chunks in the backlog that are inside nearFieldRadius, and therefore
        /// scheduled ahead of every distant pair whatever cascade they owe.
        /// Counted once per chunk (at its coarsest owed cascade), so it is
        /// directly comparable with `dirtyChunks` and not with `dirtyLodPairs`.
        ///
        /// THE NUMBER THAT SAYS WHETHER THE NEAR FIELD IS THE BOTTLENECK. It
        /// falling to zero while `dirtyChunks` stays in the tens of thousands is
        /// the healthy steady state: everything the camera can see at LOD0/LOD1
        /// is baked and the rest is background. It staying high while the camera
        /// is still is the opposite, and means the near field alone outruns the
        /// queue -- raise maxInFlightBakes, not the radius.
        uint32_t nearFieldChunks = 0;

        /// The LOD the scheduler is currently draining, or SVO_MAX_LODS when
        /// there is nothing queued. Coarse-first means this counts DOWN over a
        /// session: 2 while the low-res world is built, then 1, then 0. Watching
        /// it stick at 2 is what "the coarse pass cannot finish" looks like.
        uint32_t schedulingLod   = 0;

        /// Chunk-LOD pairs published this session by the coarse-first pass at
        /// each LOD. Purely diagnostic, and the cheapest answer to "did the
        /// baseline actually get built or is the world just close to the camera".
        uint64_t bakedAtLod[SVO_MAX_LODS] = {0};
    };

    class VoxelBakePipeline {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, render::VoxelMeshCache* cache,
                        const VoxelBakeConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_cache != nullptr; }

        /// ⚠️ NOT A WAY TO CHANGE maxJobsInFlight OR maxChunksPerJob once
        /// initialize() has run: both size per-slot device scratch that is
        /// allocated there. Use setMaxJobsInFlight() for the first; the second
        /// needs a rebuild. The fields a running pipeline may take from here are
        /// the policy ones -- lodMask and nearFieldRadius.
        void setConfig(const VoxelBakeConfig& config) {
            const uint32_t jobs = m_config.maxJobsInFlight;
            const uint32_t perJob = m_config.maxChunksPerJob;
            m_config = config;
            if (isReady()) { m_config.maxJobsInFlight = jobs; m_config.maxChunksPerJob = perJob; }
        }
        const VoxelBakeConfig& config() const { return m_config; }

        /**
         * @brief Changes the queue depth on a running pipeline.
         *
         * THE ONE KNOB THAT DECIDES HOW FAST A BACKLOG CLEARS, and it is a
         * setting rather than a constant because the right value is a property
         * of the card: throughput is this times maxChunksPerJob chunk-LOD pairs
         * resident in the pipeline, and a job takes at least two ticks.
         *
         * COSTS ONE SYNCHRONOUS DRAIN. Growing the slot vector moves every
         * JobSlot and shrinking it destroys the ones outstanding jobs are
         * indexing, so this waits for the device rather than reasoning about
         * which of the two it is doing. Fine for a settings apply; never call it
         * per frame.
         */
        void setMaxJobsInFlight(uint32_t jobs);

        /// See VoxelBakeConfig::nearFieldRadius. Safe every frame -- it is read
        /// by the scheduler's comparator and touches nothing allocated.
        void setNearFieldRadius(float radius) { m_config.nearFieldRadius = radius; }

        /**
         * @brief Opt into paging density through the arena instead of assuming
         *        the whole world is resident.
         *
         * NULL BY DEFAULT, AND THAT IS THE SHIPPING PATH FOR NOW. With no pager
         * this class behaves exactly as it did: density is whatever the pool
         * already holds, and nothing is decoded or evicted. Passing one turns on
         * step 4 of docs/virtualVoxelPaging/design.md for the bake path only.
         *
         * ── THE RESIDENCY SET IS BIGGER THAN THE JOB, AND IN THE OTHER
         *    DIRECTION FROM THE HALO ────────────────────────────────────────
         *
         * These are two different neighbourhoods and confusing them produces a
         * seam that looks like a mesher precision bug:
         *
         *   * THE HALO (rule 1, expandHalo) is about which meshes are INVALID
         *     when chunk N changes -- N and its seven NEGATIVE neighbours,
         *     because their cells sample forwards into N.
         *
         *   * THE RESIDENCY SET is about which density a job READS. Meshing
         *     chunk N samples gx..gx+1, so it reads N and its seven POSITIVE
         *     neighbours. Every one of those must be in the arena, or
         *     getVoxelDensityLOD() answers 0 for a compressed chunk and the
         *     surface closes off along that face.
         *
         * So a job of k chunks needs up to 8k slots. `maxChunksPerJob * 8` must
         * fit in the arena; initialize() warns when it does not, because the
         * symptom otherwise is jobs that quietly never schedule.
         */
        /**
         * @brief Where the camera is, so the backlog is drained nearest first.
         *
         * ══ WHY THE ORDER MATTERS MORE THAN THE RATE ═══════════════════════
         *
         * The dirty set is an unordered_set, and the scheduler used to take
         * `*m_dirty.begin()` -- which is HASH ORDER, i.e. arbitrary. That was
         * harmless while the backlog was a few hundred chunks from one edit and
         * drained inside a second. It stops being harmless the moment the
         * backlog outruns the bake: a world streaming in produces tens of
         * thousands of dirty chunks against a throughput of maxJobsInFlight *
         * maxChunksPerJob per tick, and in hash order the chunk under the
         * camera is no likelier to be baked than one a kilometre behind it.
         *
         * What the user sees is the near geometry appearing in speckles over
         * many seconds while distant chunks nobody is looking at are meshed at
         * full detail. The throughput is fine; the order is what is wrong.
         *
         * Nearest-first fixes that and is also self-limiting in the right
         * direction: the near shell seals first, and the chunks behind it stop
         * mattering as fast because they are occluded. Set once per frame from
         * the same eye position the extraction and the streamer use, so all
         * three agree about where the viewer is.
         *
         * Unset -- the default -- leaves the old arbitrary order rather than
         * silently sorting against the origin, which for a world centred
         * anywhere else would be worse than not sorting at all.
         */
        void setViewerPosition(float x, float y, float z) {
            m_viewerX = x; m_viewerY = y; m_viewerZ = z;
            m_hasViewer = true;
        }

        /// ⚠️ THE PAGER MUST OUTLIVE THIS OBJECT. destroy() drains its in-flight
        /// jobs, and finishing a job releases the residency pins it took --
        /// through the pager. Destroying the pager first therefore unpins
        /// against freed memory; see the ordering note in
        /// SimulationEngine::destroy(), which is where that was found.
        void setDensityPager(DensityPager* pager) { m_pager = pager; }
        DensityPager* densityPager() const { return m_pager; }

        /// True if an acquire was refused since this was last called, and CLEARS
        /// the flag. Consume-on-read because it is a one-shot signal to whoever
        /// drives the pager's tick: pressure skips the encode debounce, which is
        /// the difference between recovering in one tick and stalling until the
        /// debounce happens to expire. See the note where the tick used to live.
        bool consumeArenaWasFull() {
            const bool was = m_arenaWasFull;
            m_arenaWasFull = false;
            return was;
        }

        /**
         * @brief Marks an edit's footprint for re-meshing, halo included.
         *
         * Cheap and safe to call every frame of a drag -- that is the case it is
         * built for. Does not touch the device.
         */
        void invalidate(const std::vector<ChunkRef>& footprint);

        /// One chunk, same rules. Grid coordinates, not a macro index, because
        /// the halo is computed in grid space.
        void invalidateChunk(int32_t cx, int32_t cy, int32_t cz);

        /// Everything currently cached, for a world wipe or a grid change.
        void invalidateAll();

        /// True when @p macroIdx still owes a bake at any LOD.
        ///
        /// For a caller deciding whether to ANNOUNCE a chunk, not for one
        /// deciding whether to draw it. invalidate() bumps the generation and so
        /// supersedes work already in flight (rule 2) -- which is right for an
        /// edit and wrong for "this chunk was faulted back into an arena slot",
        /// where the density is identical and the bake underway is still valid.
        /// See VoxelRenderManager::primeCacheFromNewDensity().
        bool isChunkQueued(uint32_t macroIdx) const {
            const auto it = m_dirty.find(macroIdx);
            return it != m_dirty.end() && it->second != 0;
        }

        /// What the generation counter says for @p macroIdx right now -- zero
        /// for a chunk nothing has ever invalidated.
        ///
        /// For a caller that wants to ask "is what I know about this chunk still
        /// current", which is a different question from "is it queued": a bake's
        /// result is valid exactly while the generation it captured still
        /// matches. See VoxelMeshCache::isKnownEmptyAt().
        uint64_t generationOf(uint32_t macroIdx) const {
            const auto it = m_generation.find(macroIdx);
            return it == m_generation.end() ? 0 : it->second;
        }

        /// True when some job in flight is carrying @p macroIdx. Same caller and
        /// the same reason, one stage later: a chunk between dispatch and
        /// publication is out of the dirty map and still not owed announcing.
        bool isChunkInFlight(uint32_t macroIdx) const {
            for (const BakeJob& job : m_jobs) {
                for (const JobChunk& chunk : job.chunks) {
                    if (chunk.macroIdx == macroIdx) return true;
                }
            }
            return false;
        }

        /**
         * @brief One tick. Poll completions, publish what is ready, dispatch new
         *        work. Call at the top of the frame, before the render graph is
         *        built -- publication has to happen at a defined point or a draw
         *        can name a block that was freed a moment ago.
         *
         * @param frameFenceValue     The value D3D12 will signal for the frame
         *                            being recorded now. Blocks retired this tick
         *                            are held until it completes.
         * @param completedFenceValue What D3D12 has already signalled.
         */
        void update(uint64_t frameFenceValue, uint64_t completedFenceValue);

        /// Blocks until nothing is in flight. Only for teardown and world wipes;
        /// the frame path must never call it.
        void drain();

        const VoxelBakeStats& stats() const { return m_stats; }

    private:
        enum class Stage : uint8_t { Estimating, Meshing };

        struct JobChunk {
            uint32_t macroIdx = 0;
            uint32_t cx = 0, cy = 0, cz = 0;
            uint64_t generation = 0;      ///< What the table said when the job was built.
            /// Every chunk this job pinned on this chunk's behalf -- itself plus
            /// whichever of its positive neighbours exist. Held so finish() can
            /// release exactly what it took, including on the error paths: a pin
            /// leaked here is a slot the arena can never reuse.
            std::vector<uint32_t> pinnedMacros;
            uint32_t cells[SVO_MAX_LODS]    = {0};
            uint32_t vertices[SVO_MAX_LODS] = {0};
            memory::MeshBlockAlloc block[SVO_MAX_LODS];

            /// The Cubes representation, measured and allocated alongside the
            /// mesh. Zero everywhere when the cache has no shell pool.
            uint32_t shellInstances[SVO_MAX_LODS] = {0};
            memory::MeshBlockAlloc shellBlock[SVO_MAX_LODS];
        };

        struct BakeJob {
            uint64_t id = 0;
            Stage    stage = Stage::Estimating;
            std::vector<JobChunk> chunks;

            /// The LODs this job measures, meshes and publishes. Under the
            /// coarse-first scheduler this is a SINGLE BIT and every chunk in
            /// the job shares it -- a job is one pass of one cascade over a
            /// handful of chunks, not a chunk's whole LOD pyramid.
            ///
            /// It is a mask rather than an index so that everything downstream
            /// keeps the `for (lod) if (mask & bit)` shape it already had, and
            /// so a future scheduler that wants to fuse two LODs into one job
            /// costs nothing here.
            uint8_t lodMask = 0;

            CUevent evtStage = nullptr;  ///< Completion of whatever the current stage issued.

            /// Device scratch, owned by the job slot rather than the job, so a
            /// steady stream of edits does not allocate.
            uint32_t slot = 0;
        };

        /// Per-slot device scratch. One set per job in flight.
        struct JobSlot {
            CUdeviceptr dRequests  = 0;  ///< McChunkRequest[maxChunksPerJob * SVO_MAX_LODS]
            CUdeviceptr dCells     = 0;  ///< uint32[...] active cells, per (chunk, lod)
            CUdeviceptr dVertices  = 0;  ///< uint32[...] vertices, per (chunk, lod)
            CUdeviceptr dCellArgs  = 0;  ///< 4 uint32 per (chunk, lod): a DrawIndirectArgs the extractor counts into
            CUdeviceptr dCellList  = 0;  ///< ShellInstance[maxCellsPerChunk] -- one chunk-LOD at a time
            CUevent     event      = nullptr;
            bool        inUse      = false;

            std::vector<uint32_t> hostCells;
            std::vector<uint32_t> hostVertices;

            // ── The Cubes stage ───────────────────────────────────────────────
            /// Column bitfields, for EVERY LOD at once: kShellColumnsAllLods per
            /// chunk. All three LODs are kept rather than one buffer reused,
            /// because the marks are produced in the measure stage and consumed
            /// in the pack stage, and a shared buffer would have LOD2 overwrite
            /// the LOD0 marks between them.
            CUdeviceptr dShellMarks   = 0;
            CUdeviceptr dShellOffsets = 0;  ///< Scan of the above, chunk-local.
            CUdeviceptr dShellScanTmp = 0;  ///< exclusiveScanTempBytes(maxColumnsPerChunk)
            CUdeviceptr dShellCounts  = 0;  ///< uint32 per (chunk, LOD)
            CUdeviceptr dShellChunks  = 0;  ///< uint32 macroIdx per chunk, for the kernels
            CUdeviceptr dShellOne     = 0;  ///< A device-resident 1, for the per-chunk pack
            CUdeviceptr dShellJobCount = 0; ///< This job's chunk count, for the batched mark
            CUdeviceptr dShellArgs    = 0;  ///< A DrawIndirectArgs the pack atomicMaxes into and we ignore

            std::vector<uint32_t> hostShellCounts;
        };

        void expandHalo(int32_t cx, int32_t cy, int32_t cz);

        /// Device scratch for one job slot. Paired, and both are called from
        /// resizeJobSlots() rather than from initialize()/destroy() directly so
        /// that the queue depth can move while the pipeline is up.
        void allocateJobSlot(JobSlot& slot);
        void freeJobSlot(JobSlot& slot);
        void resizeJobSlots(uint32_t count);

        /// Says out loud when the queue depth has outrun the arena, which is
        /// otherwise silent: acquires are refused, pairs stay owed, and the
        /// pipeline looks merely busy. Re-issued on every depth change.
        void warnIfArenaCannotFeedTheQueue() const;

        /// Makes @p chunk and its positive neighbours resident and pins them.
        /// @return false if the arena refused, in which case NOTHING is left
        ///         pinned -- a partial pin would strand slots for a job that is
        ///         never going to run.
        bool acquireResidency(JobChunk& chunk);
        void releaseResidency(JobChunk& chunk);
        bool dispatchEstimate(BakeJob& job);
        void dispatchMeshing(BakeJob& job);

        /// True when the cache was given a Cubes pool. The whole shell stage is
        /// gated on this rather than on a config flag: a pool of zero instances
        /// is already the complete statement of "do not cache cubes", and a
        /// second knob could only disagree with it.
        bool cubesEnabled() const;

        /// The same statement for the other representation, and the reason the
        /// two are symmetric: the engine allocates exactly one of the pools, so
        /// in a running session one of these is always false. Everything
        /// Marching Cubes -- MeshBuilder, the per-slot cell scratch, the
        /// estimate launches, the extraction and the meshing -- hangs off it.
        bool meshEnabled() const;

        /// Marks + counts one job's shell columns, for every LOD in the mask.
        /// Issued on m_stream inside the measure stage.
        void dispatchShellCount(BakeJob& job);

        /// Scans and packs one (chunk, LOD)'s marks into its allocated block.
        void dispatchShellPack(BakeJob& job, uint32_t chunkIndex, uint32_t lod);
        void finish(BakeJob& job, uint64_t frameFenceValue);
        void releaseSlot(uint32_t slot);

        uint32_t macroIndex(int32_t cx, int32_t cy, int32_t cz) const {
            return static_cast<uint32_t>((size_t)cy * m_gridX * m_gridZ + (size_t)cz * m_gridX + cx);
        }
        bool inGrid(int32_t cx, int32_t cy, int32_t cz) const {
            return cx >= 0 && cy >= 0 && cz >= 0 &&
                   cx < (int32_t)m_gridX && cy < (int32_t)m_gridY && cz < (int32_t)m_gridZ;
        }

        CudaManager*            m_cuda  = nullptr;
        SvoManager*             m_svo   = nullptr;
        render::VoxelMeshCache* m_cache = nullptr;

        /// Optional. Null means "the world is resident", which is how this class
        /// has always behaved. See setDensityPager().
        DensityPager* m_pager = nullptr;

        /// Set when an acquire was refused this tick, so the next update() runs
        /// its encodes without waiting for the debounce.
        bool m_arenaWasFull = false;

        /// The eye, for the nearest-first drain. See setViewerPosition().
        float m_viewerX = 0.0f, m_viewerY = 0.0f, m_viewerZ = 0.0f;
        bool  m_hasViewer = false;

        /// One entry of the tick's selection: which chunk, at which LOD, and
        /// whether it is inside the near field -- the term that OUTRANKS the
        /// cascade. See selectScheduleOrder().
        struct ScheduleEntry {
            uint32_t macroIdx = 0;
            uint32_t lod      = 0;
            float    distSq   = 0.0f;

            /// ⚠️ NOT `near`. That is a legacy macro out of minwindef.h -- it
            /// expands to nothing and the declaration becomes a syntax error
            /// several headers away from anything that mentions Windows.
            bool     inNearField = false;
        };

        /// This tick's selection out of m_dirty, coarsest LOD first and nearest
        /// first within a LOD. A member so the per-tick selection does not
        /// allocate; it holds at most maxJobsInFlight * maxChunksPerJob entries
        /// however large the backlog.
        std::vector<ScheduleEntry> m_scheduleOrder;

        /// Fills m_scheduleOrder with the @p count best (chunk, LOD) pairs owed
        /// a bake, by the compound key of rule 4. Without a viewer position the
        /// LOD half of the key still applies and the distance half degenerates
        /// to the set's own order.
        void selectScheduleOrder(uint32_t count);

        /// The coarsest LOD @p owedMask still owes, or SVO_MAX_LODS if nothing.
        /// SVO_LOD_DIM runs 32/16/8, so a HIGHER index is a COARSER cascade and
        /// "coarsest first" is "highest set bit first".
        ///
        /// ⚠️ THIS, NOT THE COMPARATOR, IS WHAT MAKES THE DRAIN COARSE-FIRST.
        /// Offering only the coarsest owed cascade of each chunk is what stops
        /// one chunk filling a tick's whole selection with its own pyramid; the
        /// comparator's LOD term then only breaks ties between chunks at
        /// different stages. Inverting this alone turns the world back into the
        /// five-chunks-of-sixty-four state StarvedMeshPoolTest measures --
        /// inverting the comparator alone changes nothing, which is how the
        /// first version of that test was found to be vacuous.
        static uint32_t coarsestOwed(uint8_t owedMask) {
            for (uint32_t lod = SVO_MAX_LODS; lod-- > 0; ) {
                if (owedMask & (1u << lod)) return lod;
            }
            return SVO_MAX_LODS;
        }

        /// Puts @p lod back in the owed mask of @p macroIdx. For every path that
        /// takes a bit out of m_dirty and then cannot spend it.
        void requeue(uint32_t macroIdx, uint32_t lod) {
            m_dirty[macroIdx] |= static_cast<uint8_t>(1u << lod);
        }

        // ⚠️ dirtyLodPairs and schedulingLod are counted by selectScheduleOrder()
        // and nowhere else, because it is the one function that already walks
        // the whole backlog. Counting them in invalidate() instead would make
        // the prime scan -- which invalidates chunk by chunk -- quadratic in the
        // size of the dirty set, on a path that already runs every frame.

        /// The pipeline's own mesher. NOT the render manager's: MeshBuilder holds
        /// one set of count/scan scratch buffers, and two callers on two streams
        /// would interleave inside them.
        MeshBuilder m_mesher;

        VoxelBakeConfig m_config;
        VoxelBakeStats  m_stats;

        /// Dispatch and completion both live here. One stream, because the
        /// stages are strictly ordered anyway and a second would only add
        /// synchronisation without adding overlap.
        CUstream m_stream = nullptr;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        /// macroIdx -> generation. Bumped on every invalidate; a job publishes
        /// only if the value it captured still matches. This is rule 2.
        std::unordered_map<uint32_t, uint64_t> m_generation;

        /// ══ THE BACKLOG: macroIdx -> THE LODS IT STILL OWES ══════════════════
        ///
        /// A map, not a set, and that is rule 4's data structure. The unit of
        /// work used to be a chunk; it is now a (chunk, LOD) pair, because "bake
        /// every chunk's LOD2 before any chunk's LOD1" is not expressible over a
        /// queue whose entries are chunks -- a chunk entry commits to all three
        /// cascades at once, and the coarse pass would then cost the same as the
        /// fine one and finish no sooner.
        ///
        /// Still a map rather than a queue for rule 2's reason unchanged:
        /// re-dirtying a chunk that is already waiting ORs its bits rather than
        /// enqueueing it twice.
        ///
        /// An entry is erased when its mask reaches zero, so `size()` remains
        /// "chunks owed a bake" exactly as it did.
        std::unordered_map<uint32_t, uint8_t> m_dirty;

        std::deque<BakeJob> m_jobs;
        std::vector<JobSlot> m_slots;

        uint64_t m_nextJobId = 1;
    };

} // namespace compute::svo
