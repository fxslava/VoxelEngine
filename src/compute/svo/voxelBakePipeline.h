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
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/coarsePager.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/pingPongMeshCache.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelMeshCache.h"

#include <array>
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

        // ══ THE PER-TICK CPU BUDGET -- FRAME PACING, NOT THROUGHPUT ═════════
        //
        // maxJobsInFlight says how much work may be RESIDENT in the pipeline;
        // these say how much of it ONE TICK may ISSUE. Conflating the two is
        // what dropped the editor to ~14 FPS, and the measurement that found it
        // is worth keeping because the answer was not where anyone looked:
        //
        //     retire 128 us | dispatch 5 us | select 1112 us | build 25855 us
        //
        // The stage advance shift 18 uncapped costs FIVE MICROSECONDS. The
        // job-BUILDING loop -- which runs acquireResidency(), eleven arena
        // acquires per chunk, each able to fault a chunk in through the pager --
        // costs twenty-five MILLISECONDS. So the budget is around the whole
        // tick, and the number that made the difference was the one nobody had
        // instrumented.
        //
        // See update() for why every loop always does at least one item, and
        // why this is wall clock rather than a job count.

        /// Jobs that may move from measuring to meshing in one tick. A ceiling
        /// on the ceiling: the time budget below is what usually binds.
        uint32_t maxMeshingDispatchesPerTick = 4;

        /// Microseconds one tick of update() may spend, across all four of its
        /// phases. 4 ms of a 16 ms frame, leaving the extraction, the draw and
        /// the editor their share. Generous enough to fit several jobs on a fast
        /// machine, small enough that a slow one degrades to the historical
        /// one-job-per-tick rather than to a stutter.
        uint64_t updateCpuBudgetMicros = 4000;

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

        /// Bake every cascade, or only the ones a chunk is likely to be drawn
        /// at. All of them is the correct default -- LOD1 and LOD2 together cost
        /// 31% of LOD0 (measured) and every cascade past that is 8x cheaper than
        /// the one before it, so the saving from skipping them is small and the
        /// cost of not having them is a chunk that vanishes when the camera
        /// pulls back.
        ///
        /// ⚠️ THE DEFAULT IS DERIVED FROM SVO_MAX_LODS AND NOT WRITTEN AS 0x7.
        /// It was 0x7 while there were three cascades, and a literal here is how
        /// eight new cascades would come up permanently unbaked with nothing
        /// reporting it -- the far field would simply never appear, which reads
        /// as a streaming bug rather than as a mask.
        uint32_t lodMask = (1u << SVO_MAX_LODS) - 1u;
    };

    /// Every owed-LOD mask in this file is a uint16_t (BakeJob::lodMask and
    /// m_dirty's value). Sixteen cascades fit; a seventeenth silently truncates
    /// to "nothing owed", which presents as a far field that never meshes.
    static_assert(SVO_MAX_LODS <= 16,
                  "an owed-LOD mask is a uint16_t -- widen BakeJob::lodMask and m_dirty together");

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

        // ══ THE STAGE ADVANCES, WHICH ARE WHAT maxJobsInFlight ACTUALLY BUYS ══
        //
        // A job takes two stages -- measure, then mesh -- and until shift 18
        // update() advanced exactly ONE of them per tick, because it dispatched
        // the front job's meshing and then broke out of the loop. So the depth
        // setting sized the scratch, sized the residency pressure, and bought no
        // throughput whatever: one job left the pipeline per tick at 2 jobs and
        // one job left it per tick at 64.
        //
        // This counts the Estimating -> Meshing transitions. Against
        // `updateTicks` it is the number that says whether raising the depth is
        // doing anything: at 1.0 the pipeline is still serialised, and it should
        // rise towards the depth while there is a backlog.
        uint64_t meshingDispatches = 0;
        uint64_t updateTicks       = 0;

        // ══ WHAT update() COSTS THE CALLING THREAD, IN MICROSECONDS ══════════
        //
        // ⚠️ THIS IS A FRAME-TIME NUMBER AND IT BELONGS HERE RATHER THAN IN A
        // PROFILER, because the cost is not the GPU's. update() ISSUES the
        // work: per chunk-LOD pair it does a host-to-device copy, a memset, a
        // cell-extraction launch and a MeshBuilder dispatch, each of which is a
        // driver call from the editor thread. The GPU may be idle throughout.
        //
        // Shift 18 uncapped how many jobs may advance per tick (see
        // meshingDispatches) and that multiplied this by the queue depth -- 32
        // jobs of 32 chunks is ~1,000 pairs and several thousand driver calls
        // inside one tick. `peak` rather than only `last` because the shape of
        // the problem is a spike: most ticks advance nothing and one advances
        // everything, which averages to something reassuring and stutters.
        uint64_t updateCpuMicros     = 0;   ///< the last tick
        uint64_t updateCpuMicrosPeak = 0;   ///< the worst since the last reset

        /// Of the above, the part spent ISSUING meshing (pass 2), and the part
        /// spent CHOOSING what to bake next. Split because they scale with
        /// different things and only one of them is bounded by a setting:
        /// dispatch cost is per job advanced, selection cost is one pass over
        /// the whole backlog -- so a backlog of 190,000 makes the second grow
        /// while the first stays flat, which is exactly what a single total
        /// cannot tell you.
        uint64_t dispatchCpuMicros = 0;
        uint64_t selectCpuMicros   = 0;

        /// ...and the remaining two phases, so the four SUM to updateCpuMicros
        /// and nothing hides in the difference. `retire` is pass 1, publishing
        /// finished jobs into the cache; `build` is the scheduling loop, which
        /// pays acquireResidency() for every chunk of every new job -- 11 arena
        /// acquires per chunk, which is the phase that scales with
        /// maxChunksPerJob rather than with the backlog or the queue depth.
        uint64_t retireCpuMicros = 0;
        uint64_t buildCpuMicros  = 0;

        // ══ WHAT THE PER-JOB RESIDENCY SET IS SAVING, AS A RATIO ═════════════
        //
        // `residencyRequests` counts every in-grid chunk a job's chunks asked
        // to have resident -- eleven per chunk, which is what the pipeline
        // actually issued before the set existed. `residencyAcquires` counts
        // the ones that were not already pinned by an earlier chunk of the SAME
        // job, i.e. the makeResident() calls really made.
        //
        // requests/acquires is therefore the collapse factor, and it is the
        // number to read when buildCpuMicros moves: near 1.0 means the job's
        // chunks are scattered across the world and share no neighbours (which
        // is what a tiny backlog looks like), and it should sit near 5 on a
        // full cascade sweep, where a job is a compact block of one shell.
        uint64_t residencyRequests = 0;
        uint64_t residencyAcquires = 0;
    };

    class VoxelBakePipeline {
    public:
        /// The legacy store: MeshBlockAllocator size classes behind a fence. The
        /// resolution layer is the cache's own.
        bool initialize(CudaManager* cuda, SvoManager* svo, render::VoxelMeshCache* cache,
                        const VoxelBakeConfig& config = {});

        /**
         * @brief The single-tick store: reserve scratch, mesh into it, promote.
         *
         * ESTIMATE ALLOCATES NOTHING and MESH RESERVES AND WRITES IN THE SAME
         * TICK, because the scratch is rewound by beginFrame() -- geometry that
         * is not promoted in the tick that wrote it is overwritten by the next
         * tick's bakes. tick() is what enforces that: beginFrame() before the
         * dispatch pass, promoteScratch() after it, on the same stream, so the
         * copy is ordered behind every Marching Cubes launch it moves.
         *
         * @param resolution the record table. NOT owned, and separate from the
         *        store on purpose: it outlives a compaction and a buffer swap.
         */
        bool initialize(CudaManager* cuda, SvoManager* svo, render::PingPongMeshCache* cache,
                        render::MeshResolution* resolution, const VoxelBakeConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_resolution != nullptr; }

    private:
        /// Everything the two initialize() overloads share, after each has said
        /// which store it is on.
        bool bringUp(CudaManager* cuda, SvoManager* svo, const VoxelBakeConfig& config);

        /// PHASE 3. Promotes the tick's scratch and moves the completion events
        /// behind the copy. A no-op on the legacy store.
        void promoteThisTick();

    public:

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

            // lodMask is one of the fields this can change, and m_liveLodMask is
            // derived from it. Leaving the derived copy stale would let a caller
            // widen the mask and have nothing happen -- or narrow it and have
            // the bake keep scheduling what it was told to stop.
            refreshSampling();
        }
        const VoxelBakeConfig& config() const { return m_config; }

        /// The bake's own low-priority stream. Exposed for tests that need to
        /// know a stage has actually landed before asserting on what update()
        /// does with it -- the engine never synchronises on this, and the
        /// discipline that it must not is why nothing else asks for it.
        CUstream stream() const { return m_stream; }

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

        /**
         * @brief Opt into the uniform-page coarse cascades.
         *
         * ══ WHAT CHANGES, AND WHAT DELIBERATELY DOES NOT ═════════════════════
         *
         * With a coarse pager the UNIT OF WORK at cascades 1 and 2 stops being a
         * chunk and becomes a GROUP -- 2x2x2 chunks at LOD1, 4x4x4 at LOD2 --
         * which is the whole prize: 64x fewer LOD2 bakes and 64x fewer LOD2
         * draws for the same coverage.
         *
         * What does NOT change is the bookkeeping's index space. `m_dirty`,
         * `m_generation` and VoxelMeshCache's records stay keyed by MACRO INDEX,
         * and a coarse cascade's bit is only ever set on a group's ANCHOR CHUNK.
         * So a group is named, throughout this class, by the chunk at its
         * minimum corner, and only the arguments handed to kernels and to the
         * residency pager move into group space -- see JobChunk::ux.
         *
         * That is what keeps the migration from rippling through publish(),
         * buildDrawLists() and the generation map, which §0.10.6 named as the
         * bulk of the work and the place a half-migration would strand the
         * engine. The ripple turned out to be avoidable: "only anchors owe
         * coarse cascades" is the same statement as "the unit is a group", and
         * it is expressible in the data structures that already exist.
         *
         * ⚠️ THE PAGER MUST OUTLIVE THIS OBJECT, exactly as the density pager
         * must: destroy() drains in-flight jobs, and finishing a coarse job
         * releases its group pins through this.
         */
        void setCoarsePager(CoarsePager* pager) {
            m_coarsePager = pager;
            refreshSampling();
        }
        CoarsePager* coarsePager() const { return m_coarsePager; }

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

        /**
         * @brief Asks for one cascade's UNIT to be baked -- a chunk at cascade
         *        0, a GROUP at any other.
         *
         * ══ WHY THIS EXISTS, AND WHY IT IS NOT invalidate() ═════════════════
         *
         * Everything else that fills the dirty set is an INVALIDATION: the world
         * changed here, so whatever was baked is now wrong. This is a REQUEST:
         * nothing changed, somebody would simply like to be able to see it. The
         * scout raymarcher is that somebody -- it reports the first page along
         * each ray that exists and is not resident, and a coarse one of those is
         * a group nothing has ever asked for (svoScout.h).
         *
         * The difference is visible in what the two do to the generation
         * counter. invalidate() BUMPS it, which supersedes any job already
         * carrying the chunk -- correct when the density under it moved, and
         * actively harmful here: a scout request arriving while the group is
         * mid-bake would throw that bake away and ask for it again, every tick,
         * for as long as the camera kept looking at it. So this leaves the
         * generation alone and only adds the owed bit.
         *
         * ⚠️ AND IT IS A NO-OP FOR A CASCADE THAT IS ALREADY BAKED, because the
         * owed bit is cleared when the bake publishes. A request for something
         * already in the cache costs one hash lookup, which is what lets the
         * scout re-report the same page every tick without cost until it lands.
         *
         * @param lod   the cascade. Refused when it is not currently bakeable
         *              (no page table, or masked out) -- see bakeableAt().
         * @param unitIndex a MACRO CHUNK index at cascade 0, and an index into
         *              that cascade's own GROUP table otherwise. The two index
         *              spaces are not interchangeable and this is the boundary
         *              where the caller's is turned into the anchor chunk the
         *              dirty set is keyed by.
         * @return true when the unit was marked or was already owed.
         */
        bool requestUnit(uint32_t lod, uint32_t unitIndex);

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
            // ── THE RECORD'S IDENTITY: always CHUNK space ────────────────────
            //
            // What m_dirty, m_generation and VoxelMeshCache are keyed by. At a
            // coarse cascade this is the group's ANCHOR chunk -- the chunk at
            // its minimum corner -- which is how a group is named everywhere
            // outside a kernel argument list.
            uint32_t macroIdx = 0;
            uint32_t cx = 0, cy = 0, cz = 0;

            /// Bit l set means this unit's OWN density was not readable when
            /// cascade l was extracted, so the mesher plugged it from a coarser
            /// ancestor (rule 4, mc.cu). Recorded here and carried into the
            /// cache's record, where the debug view reads it.
            ///
            /// ⚠️ SAMPLED ON THE HOST, FROM THE SAME SHADOW TABLE THE KERNEL
            /// READS. The alternative is a per-chunk flag written by the kernel
            /// and read back, which is a device-to-host round trip per chunk per
            /// cascade for a diagnostic. The page tables' host shadow is
            /// authoritative and free -- the pager writes it before it flushes
            /// -- so the two cannot disagree about a chunk the bake is not
            /// concurrently making resident, and the bake is single-threaded.
            uint16_t pluggedMask = 0;

            // ── THE UNIT'S IDENTITY: the CASCADE's own space ─────────────────
            //
            // What the kernels and the residency pager are given. Equal to the
            // chunk fields above at LOD0 and at any cascade whose coarse pager
            // is dormant; the GROUP index and coordinates otherwise.
            //
            // ⚠️ THESE ARE NOT INTERCHANGEABLE AND THE COMPILER CANNOT TELL
            // THEM APART -- both are a uint32 and a coordinate triple. Handing
            // a kernel `cx` at a coarse cascade would multiply an anchor chunk
            // coordinate (which is group * span) by 32 and place the page
            // `span` times too far from the origin: at LOD2 group 0 is right,
            // group 1 is three pages out, and the error grows with distance.
            // That reads exactly like a broken LOD transition. coarseFillFor()
            // documents the same trap on the fill side.
            uint32_t unitIdx = 0;
            uint32_t ux = 0, uy = 0, uz = 0;

            uint64_t generation = 0;      ///< What the table said when the job was built.
            uint32_t cells[SVO_MAX_LODS]    = {0};
            uint32_t vertices[SVO_MAX_LODS] = {0};
            memory::MeshBlockAlloc block[SVO_MAX_LODS];

            /// The single-tick store's reservation: a handle plus the scratch
            /// address the mesher writes to. Populated instead of `block` when
            /// the pipeline was brought up on a PingPongMeshCache.
            render::PendingMesh pending[SVO_MAX_LODS];

            /// The Cubes representation, measured and allocated alongside the
            /// mesh. Zero everywhere when the cache has no shell pool.
            uint32_t shellInstances[SVO_MAX_LODS] = {0};
            memory::MeshBlockAlloc shellBlock[SVO_MAX_LODS];
        };

        /// True when the unit's OWN density was a pool index at extraction time
        /// -- i.e. the mesher read it rather than plugging it from an ancestor.
        bool unitDensityReadable(uint32_t lod, const JobChunk& chunk) const;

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
            /// uint16_t rather than uint8_t: at eleven cascades a bit for
            /// LOD10 does not fit in a byte, and the truncation is silent --
            /// `1u << 8` narrowed to uint8_t is 0, i.e. a job that owes nothing
            /// and is retired without baking anything.
            uint16_t lodMask = 0;

            // ══ THE JOB'S RESIDENCY SET, DEDUPLICATED ════════════════════════
            //
            // Every chunk this job holds ONE pin on: the UNION over its chunks
            // of each one's own residency neighbourhood (itself plus whichever
            // of its positive neighbours exist, plus the three backward faces
            // when the Cubes stage is on). Held so finish() gives back exactly
            // what the job took, including on every error path -- a pin leaked
            // here is a slot the arena can never reuse.
            //
            // ⚠️ THIS USED TO BE PER CHUNK, AND THAT WAS THE PIPELINE'S DOMINANT
            // CPU COST. A job's chunks are chosen by distance out of one
            // cascade, so they are neighbours of each other and their eleven
            // neighbourhoods overlap almost completely: measured, a 32-chunk
            // job asked for ~350 residencies naming ~60 distinct chunks. Each
            // duplicate was a full makeResident() -- a hash lookup, an arena
            // acquire, and, on a miss, a decode or a CSG re-evaluation and a
            // page-table flush. Shift 18 measured the phase that pays for this
            // at 25.9 ms per tick against 5 us for the phase everyone suspected
            // (SESSION_HANDOFF 0.9.10).
            //
            // The union is taken INCREMENTALLY as chunks are added rather than
            // as a pre-pass over the chosen chunk list, and that is deliberate:
            // a pre-pass has nothing to give back when the arena refuses partway
            // through the union, so it can only drop the whole job. Building
            // incrementally keeps the existing failure semantics exactly --
            // the chunk that could not be made resident is requeued, the job
            // runs with the chunks it already has, and the arena gets its
            // encodes drained before the next tick asks again.
            std::vector<uint32_t> pinnedMacros;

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

        /// Makes @p chunk and its positive neighbours resident and pins them
        /// INTO @p job's shared residency set -- anything a previous chunk of
        /// the same job already pinned costs nothing here.
        ///
        /// @return false if the arena refused, in which case this chunk's
        ///         contribution is rolled back exactly: whatever it added to
        ///         the job's set is unpinned and forgotten, and whatever
        ///         earlier chunks added is untouched, because those chunks are
        ///         still going to run.
        bool acquireResidency(BakeJob& job, const JobChunk& chunk);

        /// Gives back every pin in @p job's residency set. Job-scoped, because
        /// the set is: a chunk shared by two of the job's chunks is pinned once
        /// and must be unpinned once.
        void releaseResidency(BakeJob& job);

        /// Unpins @p pinned from index @p from onwards and truncates it there.
        /// The one place a pin is given back, so the rollback inside
        /// acquireResidency() and the release at the end of a job cannot
        /// disagree about what a pin is.
        ///
        /// @param lod which cascade the stored indices belong to, and therefore
        ///        whether they are macro indices or GROUP indices and which
        ///        pager owns them. See the definition -- confusing the two
        ///        unpins a stranger and leaks the real pin, silently.
        void releasePins(std::vector<uint32_t>& pinned, size_t from, uint32_t lod);

        /// Appends the chunks whose density meshing @p chunk reads -- the
        /// forward eight, plus the three backward faces the Cubes stage marks.
        /// Split out of acquireResidency() so the neighbourhood is stated in
        /// one place and the deduplication in another.
        void gatherResidencyNeighbourhood(const JobChunk& chunk,
                                          std::vector<std::array<int32_t, 3>>& out) const;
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

        // ── The same two questions, asked of a CASCADE's own grid ────────────
        //
        // Identical to the pair above whenever the cascade is not coarse, which
        // is what makes every call site read the same either way. Spelled in
        // terms of m_sampling rather than re-deriving the group grid, so the
        // bounds a residency walk is checked against are by construction the
        // ones the sampler will use.

        bool inUnitGrid(uint32_t lod, int32_t x, int32_t y, int32_t z) const {
            const SvoManager::LodSampling& s = m_sampling[lod];
            return x >= 0 && y >= 0 && z >= 0 &&
                   x < (int32_t)s.gridX && y < (int32_t)s.gridY && z < (int32_t)s.gridZ;
        }

        uint32_t unitIndex(uint32_t lod, int32_t x, int32_t y, int32_t z) const {
            const SvoManager::LodSampling& s = m_sampling[lod];
            return static_cast<uint32_t>((size_t)y * s.gridX * s.gridZ + (size_t)z * s.gridX + x);
        }

        /// True when @p lod's unit of work is a GROUP rather than a chunk.
        bool coarseAt(uint32_t lod) const {
            return m_sampling[lod].coarse && m_coarsePager && m_coarsePager->handles(lod);
        }

        /// Fills a JobChunk's unit fields from its record fields. One place, so
        /// the chunk->group mapping cannot be spelled two ways.
        void resolveUnit(JobChunk& chunk, uint32_t lod) const;

        /// Re-reads every cascade's sampling parameters from the SvoManager,
        /// and recomputes m_liveLodMask from them. Called by initialize() and by
        /// setCoarsePager(), which are the only two moments the answer can
        /// change.
        void refreshSampling();

        // ══ ⚠️ THE CASCADES THAT CAN ACTUALLY BE BAKED, WHICH IS NOT lodMask ══
        //
        // `VoxelBakeConfig::lodMask` is PERMISSION -- which cascades the caller
        // is willing to pay for. Whether a cascade can be baked at all is a
        // different question: a coarse cascade that was never brought up has no
        // page table and no pool, and past SVO_LEGACY_LODS there is no
        // per-chunk mip page to fall back to either. samplingFor() answers such
        // a cascade with a zeroed struct.
        //
        // Scheduling one anyway launches the mesher against pool address 0 with
        // a stride of 0, which is a CUDA_ERROR_ILLEGAL_ADDRESS -- and CUDA
        // context errors are sticky, so the first faulting launch takes down
        // every subsequent call in the process. The symptom is a wall of
        // "error 700" from code nowhere near the bake.
        //
        // This is the AND of the two, recomputed whenever the sampling is, and
        // it is what every scheduling decision below consults. lodMask itself is
        // only read here.
        uint32_t m_liveLodMask = 0;

        /// True when @p lod may be scheduled: permitted by the config AND
        /// backed by a readable page table and pool. The one sanctioned test.
        bool bakeableAt(uint32_t lod) const {
            return lod < SVO_MAX_LODS && (m_liveLodMask & (1u << lod)) != 0;
        }

        CudaManager*            m_cuda  = nullptr;
        SvoManager*             m_svo   = nullptr;

        /// Exactly one of these two is set. m_cache is the legacy fenced pool;
        /// m_ping is the single-tick scratch-and-promote store. m_resolution is
        /// the record table either way -- the cache's own, or the caller's.
        render::VoxelMeshCache*    m_cache      = nullptr;
        render::PingPongMeshCache* m_ping       = nullptr;
        render::MeshResolution*    m_resolution = nullptr;

        /// Slots that entered Meshing THIS tick. Their completion events are
        /// re-recorded after promoteScratch(), so a record cannot be published
        /// while the copy that moved its vertices is still in flight.
        std::vector<uint32_t> m_dispatchedSlots;

        /// Reused by every publication so finish() allocates nothing.
        std::vector<render::ReleasedRun> m_released;

        /// Optional. Null means "the world is resident", which is how this class
        /// has always behaved. See setDensityPager().
        DensityPager* m_pager = nullptr;

        /// Optional. Null means the coarse cascades are per-chunk mip pages off
        /// the shared table -- the pre-migration engine. See setCoarsePager().
        CoarsePager* m_coarsePager = nullptr;

        /// Which table, which pool, which grid and which stride each cascade is
        /// sampled through. Cached because acquireResidency() consults it eleven
        /// times per chunk of every job, which is the phase shift 18 measured at
        /// 25.9 ms per tick.
        SvoManager::LodSampling m_sampling[SVO_MAX_LODS];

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

            /// The chunk's grid coordinates, resolved once during the selection
            /// pass instead of by three divisions at every point that wants
            /// them. The locality fill (see m_scheduleTaken) compares these for
            /// every remaining candidate on every chunk of every job, which is
            /// the one consumer that made recomputing them worth avoiding.
            int32_t  cx = 0, cy = 0, cz = 0;
        };

        /// This tick's selection out of m_dirty, coarsest LOD first and nearest
        /// first within a LOD. A member so the per-tick selection does not
        /// allocate; it holds at most maxJobsInFlight * maxChunksPerJob entries
        /// however large the backlog.
        std::vector<ScheduleEntry> m_scheduleOrder;

        // ====================================================================
        // ⚠️ A JOB IS FILLED BY LOCALITY, NOT BY RANK -- AND WITHOUT THIS THE
        //    PER-JOB RESIDENCY SET SAVES ALMOST NOTHING.
        //
        // The set (m_residencyStamp) collapses a job's residency requests to
        // the DISTINCT chunks it reads. How much that collapses is entirely a
        // property of the job's SHAPE: two chunks adjacent along an axis share
        // four of their eight forward neighbours, two chunks at opposite ends
        // of a distance shell share none. So a set over a job of arbitrary
        // chunks is a hash table that never hits.
        //
        // Consuming m_scheduleOrder in rank order produced exactly that. The
        // ordering key is (near field, cascade, distance from the eye), and
        // equal-distance chunks lie on a SPHERE around the camera -- so
        // consecutive entries are typically neighbours in distance and far
        // apart in space. Measured on the 4x4x4 paged fixture: 332 acquires for
        // 366 requests, a 9% collapse, which is within noise of not having the
        // set at all.
        //
        // So a job takes its SEED in rank order -- which is what preserves rule
        // 4, the near-field term, and coarse-before-fine, all of which are
        // statements about which work is done NEXT -- and then fills the rest of
        // its chunks with whichever of the tick's REMAINING selection lie
        // nearest the seed in chunk space. Every chunk it takes was already
        // going to be dispatched this tick; only the partition into jobs
        // changes.
        //
        // Entries are therefore no longer consumed in order, so "already taken"
        // stops being expressible as an index and becomes a flag. Parallel to
        // m_scheduleOrder and refilled with it.
        // ====================================================================
        std::vector<uint8_t> m_scheduleTaken;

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
        static uint32_t coarsestOwed(uint16_t owedMask) {
            for (uint32_t lod = SVO_MAX_LODS; lod-- > 0; ) {
                if (owedMask & (1u << lod)) return lod;
            }
            return SVO_MAX_LODS;
        }

        /// Puts @p lod back in the owed mask of @p macroIdx. For every path that
        /// takes a bit out of m_dirty and then cannot spend it.
        void requeue(uint32_t macroIdx, uint32_t lod) {
            m_dirty[macroIdx] |= static_cast<uint16_t>(1u << lod);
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
        /// ⚠️ THE VALUE IS A uint16_t BECAUSE THERE ARE ELEVEN CASCADES. A
        /// uint8_t held the owed-LOD mask for three; past the eighth every
        /// `|= 1 << lod` narrows to zero, so the deep cascades would read as
        /// "nothing owed" the instant they were marked. The static_assert
        /// beside VoxelBakeConfig::lodMask is what stops that recurring.
        std::unordered_map<uint32_t, uint16_t> m_dirty;

        std::deque<BakeJob> m_jobs;
        std::vector<JobSlot> m_slots;

        // ══ THE PER-JOB RESIDENCY SET'S MEMBERSHIP TEST ══════════════════════
        //
        // macroIdx -> the epoch of the job that last pinned it. One entry per
        // chunk in the grid (1.3 MiB at the editor's 327,680), allocated once
        // at initialize(), so deduplicating a job's residency set costs one
        // load and one compare per request and never allocates.
        //
        // ⚠️ THE EPOCH STARTS AT 1 AND ZERO IS "NOBODY", for the same reason
        // DensityArena::kFirstTick exists: the vector is value-initialised to
        // zero, so an epoch of zero would read as though the very first job had
        // already pinned the whole world.
        std::vector<uint64_t> m_residencyStamp;
        uint64_t              m_residencyEpoch = 1;

        /// Scratch for gatherResidencyNeighbourhood(), so the eleven-entry list
        /// is not reallocated per chunk of per job. A member and not a static:
        /// nothing here is thread-safe and pretending otherwise invites it.
        std::vector<std::array<int32_t, 3>> m_residencyScratch;

        uint64_t m_nextJobId = 1;
    };

} // namespace compute::svo
