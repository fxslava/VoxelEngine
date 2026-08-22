/**
 * @file voxelStreamer.h
 * @brief Keeps a window of the voxel world resident around the camera.
 *
 * WHY THERE HAS TO BE ONE
 *
 * The page pool is finite and the world is not. At the editor's defaults the
 * grid is 128x20x128 = 327,680 macro-chunks and the pool holds 32,768 pages, so
 * at most a tenth of the world can have memory behind it at any moment. Before
 * this existed nothing chose which tenth: pages were handed out in whatever
 * order edits arrived and never came back, so a large world simply ran out and
 * the chunks that lost the race were invisible with no indication why.
 *
 * This chooses. Chunks within `loadRadius` of the camera are materialised and
 * stamped from the placement registry; chunks beyond `evictRadius` are handed
 * back. What is resident is therefore a function of where the camera is, and
 * the pool is sized by the radius rather than by the scene.
 *
 * WHAT MAKES IT NOT STUTTER
 *
 * Three separate things, and all three are needed -- dropping any one of them
 * puts a hitch back into the camera:
 *
 *   1. THE DESIRED SET IS NOT RECOMPUTED PER FRAME. It is a function of which
 *      macro-chunk the camera is in, so it is rebuilt only when the camera
 *      crosses a chunk boundary. Flying down the middle of a chunk costs one
 *      integer comparison per frame.
 *
 *   2. WORK IS BUDGETED PER TICK. At most `maxChunkOpsPerTick` chunks are
 *      materialised or evicted in one update(), however far the camera moved.
 *      A teleport across the world therefore streams in over several frames
 *      instead of allocating 30,000 pages inside one.
 *
 *   3. NOTHING SYNCHRONISES. Every kernel goes on a dedicated streaming stream,
 *      page materialisation is ordered against the allocator's zeroing memsets
 *      with a CUDA event rather than a cuStreamSynchronize, and eviction defers
 *      the reuse of a page index by a fixed number of ticks instead of waiting
 *      for the GPU to confirm it is done. update() issues work and returns; it
 *      never blocks on the device.
 *
 * WHAT IT DOES NOT DO
 *
 * It does not read the voxel codec. VoxelDecoder can reconstruct a chunk from a
 * CA bitstream, but nothing in the engine produces one -- there is no bake step
 * and no on-disk format -- so the only source of truth for what is in a chunk is
 * the placement registry, and stamping from it is what loadChunks() does. Wiring
 * the decoder in additionally needs page indirection in
 * mega_cellular_decoder_kernel_256 (it writes to blockIdx.x * 32768, not to a
 * page index), a fix for the XZ transpose between the codec's voxel order and
 * the pool's, and a per-call stream. See the audit notes in that kernel.
 *
 * ══ WITH A PAGER ATTACHED THIS BECOMES A PREFETCHER ══════════════════════════
 *
 * The paragraph above describes the streamer that OWNS pages. It cannot own them
 * once `DensityPager` exists, and the reason is not a layering preference: the
 * arena reserves one SvoManager page per slot at startup and holds it for life,
 * so `allocPage()` here would hand out a page some slot is already using. Two
 * allocators over one pool is the shape of bug that surfaces as another chunk's
 * geometry, minutes later, in a chunk nothing was authored in.
 *
 * So under a pager, setDensityPager() changes what this type IS:
 *
 *   | | detached (the historical behaviour) | attached |
 *   |---|---|---|
 *   | a chunk comes in | allocPage() + stamp placements | makeResident(), and the PAGER fills it |
 *   | a chunk goes out | retirePage() past evictRadius   | **nothing** -- the arena evicts, by capacity |
 *   | who is resident   | m_resident, this type's own record | the arena, which this only mirrors |
 *
 * THE SECOND ROW IS THE ONE THAT IS A BEHAVIOUR CHANGE AND NOT PLUMBING.
 * Distance-based eviction is a *guess* that a far chunk is not needed, and it is
 * exactly the class of guess this shift was asked to remove: a chunk that has
 * drifted past evictRadius but that nothing else needs the room for should stay
 * resident, because throwing it away costs a decode or a re-evaluation to get
 * back and buys a free slot nobody wanted. Under the pager, capacity is the only
 * thing that evicts anything, and what it evicts is the coldest chunk rather
 * than the furthest one -- see DensityArena's lastSeenFrame.
 *
 * What survives is the useful half: the load radius, the per-tick budget, and
 * the fact that the desired set is only recomputed on a boundary crossing. Those
 * decide what is *asked for* and how fast, which is prefetching, and prefetching
 * is what a streamer is for once it is not also an allocator.
 *
 * == AND THE PREFETCHER NOW AIMS AT L2, NOT AT L1 =============================
 *
 * The radius was still asking for UNCOMPRESSED density, which is the most
 * expensive tier in the engine and the one with the least reason to be sized by
 * a distance. A sphere of radius 512 m is tens of thousands of chunks; each is
 * 32,768 bytes of L1 and each is meshed on arrival. Nothing in that pipeline
 * knows whether a single pixel of it is on screen.
 *
 *   | | before | now |
 *   |---|---|---|
 *   | radius streaming targets | L1 `DensityArena` (32 KiB a chunk) | L2 sectors (~2 KiB a chunk, 64 chunks a read) |
 *   | what fills L1            | this, by distance                  | `PageIdFeedback`, by pixel |
 *   | what meshes              | whatever this made resident        | whatever gained density, i.e. what is visible |
 *
 * A sector is 4x4x4 chunks, so the same sphere costs a few hundred READS rather
 * than tens of thousands of residency requests, and each read is compressed. The
 * source is the layer's `.voxel` (voxelLayerFile.h) and the destination is its
 * `BitstreamArena`, which is allowed to forget -- so the residency is bounded by
 * a budget instead of by how far the user has flown.
 *
 * ⚠️ CHUNKS NO LAYER COVERS COST NOTHING HERE, AND THAT IS CORRECT RATHER THAN A
 * GAP. Procedural density has no compressed form to fault in: shift 21 measured
 * banking it and it returned 7 decodes out of 7,669 (§0.12.10). Its "L2" is the
 * CSG stack, which is already resident, and its fault-in is a kernel. So for a
 * purely procedural world this path does nothing at all and the world is served
 * entirely by the two drivers below.
 *
 * == ⚠️ THE SCOUT PASS, AND WHAT IT REPLACED ==================================
 *
 * `PageIdFeedbackPass` derives its requests from the G-BUFFER: it reads the
 * world position of visible surfaces and turns each into a chunk id (see
 * pageid_feedback.hlsl). So it can only ever ask for chunks that are ALREADY
 * being drawn -- and if nothing is drawn, nothing is asked for, nothing becomes
 * resident, nothing is meshed, and nothing is drawn. A screen-space-only L1 is
 * a fixed point at "empty world", and the engine would come up black with every
 * counter reading zero and nothing obviously broken.
 *
 * Shift 23 broke that fixed point with `l1BootstrapRadius`: a small shell of
 * LOD0 chunks around the camera, served into L1 by distance so that SOMETHING
 * was standing there for the raster feedback to see.
 *
 * ⚠️ IT IS GONE, AND IT WENT BECAUSE IT COULD NOT REACH THE FAR FIELD. Whatever
 * a metre radius names, it names FINE chunks near the viewer -- and the thing a
 * camera looking two kilometres down a valley needs is not more LOD0 at its
 * feet, it is one LOD6 page out there. A radius large enough to reach that is a
 * radius that fills the arena; a radius small enough to be affordable never
 * arrives. The shell also sized itself differently in every world, because a
 * metre radius names a chunk count that depends on the grid (measured at 534
 * chunks in one world and ~110 in another, for the same 96 m).
 *
 * `SvoScout` answers the same question by ASKING THE CAMERA: one ray per 8x8
 * pixels, marched through the cascade chain, reporting the first page along each
 * ray that exists and is not resident -- at the cascade the ray cone justifies.
 * Its output is bounded by the SCREEN rather than by the world, it reaches as
 * far as the chain goes, and it needs no G-buffer, which is the property the
 * shell was bought for. See svoScout.h and src/kernels/svo_scout.cu.
 *
 * This type serves the scout's CASCADE-0 requests, which are macro chunks and
 * are exactly the population the shell used to name. The deeper ones are groups
 * and belong to the coarse pager and the bake -- takeCoarseRequests() hands
 * them out, and the tick that owns both drains them.
 *
 * == ⚠️ AND THE SCREEN'S OWN REQUESTS ARE SERVED HERE TOO, NOT IN THE PAGER ===
 *
 * `DensityPager` receives the readback and knows exactly which chunks the frame
 * wanted and does not have. The obvious thing is for it to fault them in itself.
 * That was written, and it produced a **CUDA_ERROR_ILLEGAL_ADDRESS** on
 * `Big.scene` within a few hundred frames.
 *
 * A fault-in that has to rebuild a chunk runs the regenerator, which reaches
 * `CsgEvaluator::evaluateChunks()` -- and that reuses ONE device program buffer
 * and ONE device chunk list across every group, on the argument (its own
 * comment) that "every copy and every launch is on `stream`, and a stream
 * serialises". True, and true PER STREAM. The bake, this streamer and the edit
 * path were already three drivers; a fourth on the async stream means one
 * stream's upload into those buffers can land inside another stream's kernel,
 * and `ensureProgramCapacity()` can free and reallocate a buffer a queued launch
 * already names.
 *
 * So the pager HANDS OUT its pending set (`takeVisibilityRequests()`) and this
 * type faults them in -- on the stream it already owns, inside the pin scope it
 * already has, from the tick it already runs. The feedback becomes another
 * SOURCE of what to ask for, which is what a prefetcher is for.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"
// By value: the streamer owns the scout outright, because serving what the
// scout finds has to happen on this type's stream. See bringUpScout().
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

    /// What the radius actually asks for. See the table in this file's header.
    enum class StreamTarget : uint8_t {
        /// The default. Radius requests fault COMPRESSED 4x4x4 sectors into each
        /// covering layer's bitstream cache, and L1 is left to the feedback.
        BitstreamL2 = 0,

        /// The pre-shift-23 behaviour: the radius asks for uncompressed L1
        /// residency directly. Kept because the two configurations fail in
        /// completely different ways -- an empty world under L2 targeting means
        /// the feedback loop is not closing, and being able to rule that in or
        /// out without a rebuild is worth one branch.
        DensityL1,
    };

    struct VoxelStreamingConfig {
        /// Chunks whose centre is within this many metres of the camera are
        /// made resident.
        float loadRadius = 512.0f;

        /// See StreamTarget. Only consulted when a pager is attached -- with no
        /// pager this type still owns pages and there is no L2 to aim at.
        StreamTarget target = StreamTarget::BitstreamL2;

        // ══ THE SCOUT'S SHARE OF THE TICK -- READ THE HEADER FIRST ══════════
        //
        // The scout replaces `l1BootstrapRadius` and `l1BootstrapMaxChunks`,
        // which are gone. Those were a radius and a count because a distance
        // shell has no natural size; this one has no radius to tune at all --
        // its extent is the view frustum and its detail is the ray cone. What is
        // left to bound is how much of a tick's budget goes to serving it.
        //
        // ⚠️ ZERO TURNS THE SCOUT OFF, and that is a supported configuration for
        // exactly the reason `StreamTarget::DensityL1` is one: the raster
        // feedback and the scout fail in completely different ways, and being
        // able to rule one out without a rebuild is worth a branch. With both
        // off the world comes up empty -- which is the fixed point the header
        // describes, and is a diagnosis rather than a bug.
        bool scoutEnabled = true;

        /// Share of `maxChunkOpsPerTick` reserved for the scout's cascade-0
        /// requests, as a divisor. 4 is a quarter.
        ///
        /// ⚠️ RESERVED, NOT ALLOCATED: whatever the scout does not spend rolls
        /// into the screen's queue on the same tick, exactly as the evict budget
        /// rolls into loading. What the reservation buys is that a screen full
        /// of requests can never starve the pass that finds the things the
        /// screen cannot see -- which is the same starvation argument the shell
        /// made, and the only part of it that survived.
        uint32_t scoutBudgetDivisor = 4;

        /// Sector READS per tick for the L2 target. A separate budget from
        /// `maxChunkOpsPerTick` because it is a separate resource: that one
        /// bounds arena slots and kernel launches, this one bounds disk I/O, and
        /// a tick that spends its whole allowance on L1 residency must not
        /// thereby stop the radius prefetching. Each read carries up to 64
        /// chunks, so 8 is ~512 chunks of world per tick.
        uint32_t maxSectorReadsPerTick = 8;

        /// ...and are evicted once they pass this. Strictly greater than
        /// loadRadius: with one radius, a camera hovering exactly on the
        /// boundary would load and evict the same chunk on alternate frames
        /// forever, which is the most expensive thing a streamer can do.
        float evictRadius = 640.0f;

        /// Ceiling on chunks materialised or evicted in one update(). The
        /// budget is what turns a teleport into a few frames of streaming
        /// rather than one frame of stall.
        uint32_t maxChunkOpsPerTick = 48;

        // ══ THE PRIMING RAMP -- WHY THE PER-TICK BUDGET WAS NOT ENOUGH ═══════
        //
        // maxChunkOpsPerTick bounds how fast the queue is SERVED. It says
        // nothing about how big the queue is allowed to get, and at the
        // editor's defaults the first rebuildDesiredSet() enumerated a sphere
        // of radius 33 chunks -- tens of thousands of candidates, filtered,
        // sorted and queued inside ONE update(), on tick zero, before a single
        // frame had been drawn. Every one of those then reached the bake as a
        // chunk-LOD pair, which is the ~60,000-entry backlog shift 17 measured
        // and could not explain from the bake's side, because it was not the
        // bake's doing.
        //
        // So the radius itself RAMPS. The desired set is built at
        // m_activeLoadRadius, which starts here and grows only once the
        // outstanding queue has drained and the arena is not refusing -- so the
        // near field is complete before anything asks for the next shell, the
        // O(r^3) enumeration is paid in slices, and a world too big for the
        // arena stops growing instead of thrashing.

        /// Radius the ramp starts at, in metres. Big enough to cover the chunk
        /// the camera is in and its immediate neighbours, so the first tick
        /// still produces something to look at.
        float primingStartRadius = 96.0f;

        /// Metres the active radius grows by, per tick that the queue is empty.
        /// It is a distance rather than a chunk count because loadRadius is,
        /// and two units for one quantity is how they drift apart.
        float primingGrowthPerTick = 64.0f;

        /// Hard ceiling on how many chunks may be DESIRED at once, whatever the
        /// radius implies. Zero means "derive it", which under a pager is a
        /// fraction of the arena's slot count -- see VoxelStreamer's
        /// desiredChunkCap(). Asking for more chunks than the arena can hold is
        /// not a slow load, it is a treadmill: every chunk at the back of the
        /// queue evicts one from the front, and the next boundary crossing asks
        /// for all of them again.
        uint32_t maxDesiredChunks = 0;

        /// Ticks a retired page index is held before it may be handed out
        /// again. Must exceed the number of frames of GPU work that can be in
        /// flight: extraction launched two frames ago still holds the index, and
        /// reusing it early means the new chunk's zeroing memset lands inside
        /// that read. Four is the swapchain's two slots plus margin.
        ///
        /// DEAD UNDER A PAGER, and not by oversight: an arena slot's page is
        /// never retired at all, so there is no index whose reuse could be
        /// early. That is the whole reason the pager reserves pages for life
        /// rather than churning them -- see densityPager.h.
        uint32_t pageReuseDelayTicks = 4;

        bool enabled = true;
    };

    /// What the last tick did. For the World Settings readout -- streaming is
    /// invisible when it works, so there has to be some way to see it working.
    struct VoxelStreamingStats {
        uint32_t residentChunks = 0;
        uint32_t desiredChunks  = 0;
        uint32_t pendingLoads   = 0;
        uint32_t pendingEvicts  = 0;
        uint32_t loadedThisTick = 0;
        uint32_t evictedThisTick = 0;
        uint32_t retiredHeld    = 0;  ///< indices waiting out pageReuseDelayTicks

        /// Loads the pager refused this tick because the arena was full. Not an
        /// error: the chunks stay in the queue and are asked for again. A figure
        /// that stays high means the arena is smaller than the load radius wants,
        /// which is a budget to raise rather than a bug to fix.
        uint32_t deferredThisTick = 0;

        /// The radius the desired set is currently built at, which is <= the
        /// configured loadRadius while the ramp is still growing. Watching this
        /// stick below the setting is what "the arena cannot hold the load
        /// radius" looks like from outside -- and is the honest reading, since
        /// the ramp stops rather than thrashing.
        float activeLoadRadius = 0.0f;

        /// Chunks the cap dropped from the desired set on the last rebuild. Non
        /// zero means the radius is asking for more than the arena can hold and
        /// the streamer is deliberately not asking for the surplus.
        uint32_t desiredChunksCapped = 0;

        // ══ THE L2 HALF ═════════════════════════════════════════════════════

        /// Sector residency requests made this tick, and how many of those had
        /// to go to disk. The first is what the radius asked for; the second is
        /// what it COST, and the two differ by however much of the working set
        /// L2 was already holding -- which is the whole reason the tier exists.
        uint32_t sectorsRequested = 0;
        uint32_t sectorsFaulted   = 0;

        /// Queue entries the L2 pass retired without a read, because their sector
        /// was already resident. A sector covers 64 chunks, so this is normally
        /// ~63x `sectorsFaulted` and a run where it is not means the queue is
        /// arriving in an order that defeats the batching.
        uint32_t sectorsAlreadyResident = 0;

        /// Cascade-0 pages the SCOUT asked for this tick, and how many of those
        /// gained density. The cold-start and fast-rotation driver -- what the
        /// bootstrap shell used to be, measured rather than assumed.
        ///
        /// ⚠️ THE COARSE HALF IS NOT COUNTED HERE and cannot be: those requests
        /// are groups and are served by the bake, not by this type. See
        /// SvoScoutStats::foundByLod for where the scout's attention actually
        /// went, which is the reading that says whether the deep cascades are
        /// being reached at all.
        uint32_t scoutRequested = 0;
        uint32_t scoutLoaded    = 0;

        /// Chunks the SCREEN asked for this tick, and how many of those gained
        /// density. The primary L1 fill rate as of shift 24 -- everything else
        /// is the shell and the edit path. The two differing persistently means
        /// the arena is refusing, which is `deferredThisTick`.
        uint32_t visibleRequested = 0;
        uint32_t visibleLoaded    = 0;
    };

    class VoxelStreamer {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, RockModifierSystem* modifiers);
        void destroy();

        void setConfig(const VoxelStreamingConfig& config) { m_config = config; }
        const VoxelStreamingConfig& config() const { return m_config; }

        /**
         * @brief Hands page ownership to the arena, and with it this type's job.
         *
         * ⚠️ THIS IS NOT AN OPTIONAL EXTRA CALL -- IT IS THE SWITCH BETWEEN TWO
         * DIFFERENT TYPES. See the table in this file's header. With a pager
         * attached nothing here allocates, retires or frees a page, and nothing
         * here evicts anything; the streamer only decides what to ASK for and
         * how fast. Passing null restores the historical behaviour exactly.
         *
         * It must be set before the first update() that could load anything.
         * Switching mid-session would leave pages this type allocated inside a
         * pool the arena believes it owns entirely, which is the half-migrated
         * page table the design notes warn is unrecoverable.
         */
        void setDensityPager(DensityPager* pager) { m_pager = pager; }
        DensityPager* densityPager() const { return m_pager; }

        /**
         * @brief The layers whose sectors the radius faults in.
         *
         * WITHOUT THIS, L2 TARGETING IS A NO-OP -- and correctly so: there is
         * nothing to fault. A purely procedural world has no compressed density
         * anywhere (see the header), so a streamer with no registry attached
         * spends its budget confirming that and the world is served by the
         * scout and the screen-space feedback alone.
         *
         * Null is the historical configuration and is what every existing test
         * runs in.
         */
        void setLayerRegistry(VoxelLayerRegistry* layers) { m_layers = layers; }
        VoxelLayerRegistry* layerRegistry() const { return m_layers; }

        // ══ THE SCOUT -- SEE THE SECTION IN THIS FILE'S HEADER ══════════════
        //
        // Owned here rather than beside the pager, because what it produces has
        // to be SERVED, and serving a cascade-0 request means a residency
        // acquire and a CSG re-evaluation on this type's stream. Shift 23 paid
        // a session for the alternative: `CsgEvaluator` reuses one program
        // buffer and one chunk list, which is safe per STREAM, and a fourth
        // driver on the async stream was a CUDA_ERROR_ILLEGAL_ADDRESS on
        // `Big.scene` within a few hundred frames.
        //
        // ⚠️ THE VIEW IS PUSHED IN RATHER THAN DERIVED. update() is handed a
        // camera POSITION and nothing else, and the march needs an orientation
        // and a field of view. Giving this type a camera would make it depend
        // on the frame's framing; taking a basis before the tick keeps it a
        // parameter, and keeps the scout marching the same view the frame is
        // about to draw rather than the previous one.
        bool bringUpScout(const SvoScoutConfig& config = {});

        /// Gives the scout a D3D12-shared buffer to record what each ray found,
        /// for the Spike debug view. Optional; see SvoScout::attachTileBuffer().
        bool attachScoutTileBuffer(renderer::renderTargetManager* rtManager) {
            return m_scout.attachTileBuffer(rtManager);
        }

        /// The scout's per-ray buffer and the grid it last wrote. Null / zero
        /// until something attaches one and the scout dispatches.
        rhi::gpuBuffer* scoutTileBuffer() const { return m_scout.tileBuffer(); }
        uint32_t scoutTilesX() const { return m_scout.tilesX(); }
        uint32_t scoutTilesY() const { return m_scout.tilesY(); }

        void setScoutView(const ScoutView& view) { m_scoutView = view; }

        /// Cascade-1-and-deeper requests the scout found and this type does not
        /// serve: they are GROUP indices into a coarse cascade's own table, and
        /// making one resident is CoarsePager's job while turning it into
        /// geometry is the bake's. Drained by whoever owns both.
        ///
        /// ⚠️ NOT SERVED HERE, AND NOT FOR WANT OF A POINTER. A coarse fill runs
        /// the CSG evaluator on the pager's own stream; issuing it from this
        /// tick would be the same fourth-driver hazard in a new place.
        uint32_t takeCoarseScoutRequests(std::vector<SvoScout::CoarseRequest>& out) {
            return m_scout.takeCoarseRequests(out);
        }

        const SvoScoutStats& scoutStats() const { return m_scout.stats(); }

        /// The last march's per-ray records, copied to the host. Blocking; for
        /// the diagnostic dump only. See SvoScout::readbackTiles().
        bool readbackScoutTiles(std::vector<uint32_t>& out,
                                uint32_t& tilesX, uint32_t& tilesY) const {
            return m_scout.readbackTiles(out, tilesX, tilesY);
        }
        bool scoutReady() const { return m_scout.isReady(); }

        /**
         * @brief One streaming tick. Call once per frame with the camera's world
         *        position, outside the recorded frame.
         *
         * Never blocks on the GPU and never allocates more than the tick budget
         * allows. Cheap enough to call unconditionally: when the camera has not
         * changed macro-chunk and no work is queued, it returns after a handful
         * of integer comparisons.
         */
        void update(const DirectX::XMFLOAT3& cameraWorldPos);

        /**
         * @brief Drops all streaming state without touching the world.
         *
         * For a wipe or a grid change, both of which invalidate every macro
         * index this holds. The pages themselves are the SVO's to release --
         * this only forgets that it was tracking them.
         */
        void reset();

        const VoxelStreamingStats& stats() const { return m_stats; }

        /**
         * @brief Makes @p target wait until everything this streamer has queued
         *        has finished.
         *
         * The edit path has to call this before it writes. Both write the same
         * pages, and the two run on different streams: an edit is synchronous
         * within its own frame, but a tick issued LAST frame was not waited on
         * by anybody and can still be running when this frame's edit dispatches.
         * The two interleaving in one page is torn density -- a chunk that is
         * half stamped by the streamer and half by the gizmo.
         *
         * Device-side: it records an event and queues a wait. The CPU does not
         * block, so this costs the edit nothing when the streamer is idle.
         */
        void fenceAgainst(CUstream target);

    private:
        /// Recomputes m_desired from the camera's macro-chunk. Only called when
        /// that chunk changes, or when the priming ramp widens; see the header
        /// comment and VoxelStreamingConfig::primingStartRadius.
        void rebuildDesiredSet(int32_t camCx, int32_t camCy, int32_t camCz);

        /// The most chunks the desired set may hold. See maxDesiredChunks.
        size_t desiredChunkCap() const;

        /// Materialises and stamps up to `budget` chunks from m_loadQueue.
        /// Returns how many it did.
        uint32_t loadChunks(uint32_t budget);

        /// The pager-attached half of loadChunks(). Split out rather than
        /// branched inside, because the two share only the queue: one allocates
        /// pages and stamps every chunk, the other asks for residency and stamps
        /// only the chunks the pager left empty.
        ///
        /// Takes its queue by reference because there are now three: the radius
        /// queue (only under DensityL1 targeting), the screen's and the
        /// scout's.
        uint32_t loadChunksPaged(std::vector<ChunkRef>& queue, uint32_t budget);

        /**
         * @brief Faults each queued chunk's SECTOR into every layer that covers
         *        it. The L2 target's whole implementation.
         *
         * ⚠️ THE BUDGET IS COUNTED IN READS, NOT IN QUEUE ENTRIES, and that is
         * the difference between this and every other path here. A sector holds
         * 64 chunks, so 64 consecutive queue entries normally cost ONE read and
         * 63 hash lookups -- budgeting by entries would mean spending a whole
         * tick's allowance to fault a single sector. The scan is still bounded
         * (`budget * kPagesPerSector` entries) so an entirely-resident queue
         * cannot turn one tick into a walk of the whole sphere.
         */
        uint32_t streamSectorsL2(uint32_t budget);

        /// Turns the scout's cascade-0 requests into ChunkRefs. Rebuilt every
        /// tick for the reason rebuildVisibleQueue() is: a request the scout
        /// found is a statement about where the camera is NOW, and the scout
        /// itself holds anything this tick's budget could not take.
        void rebuildScoutQueue();

        /// Pulls this tick's screen-space requests out of the pager and turns
        /// them into ChunkRefs. Rebuilt EVERY tick rather than accumulated: the
        /// pending set is what the last readback says is visible and missing, so
        /// carrying yesterday's would have the streamer chasing a view the camera
        /// has already left.
        void rebuildVisibleQueue();

        /// Retires up to `budget` chunks from m_evictQueue.
        uint32_t evictChunks(uint32_t budget);

        /// Hands back page indices whose hold has expired.
        void drainRetired();

        bool ensureChunkCapacity(uint32_t count);

        /// Whether the chunk has density behind it right now. Under a pager the
        /// arena is the authority and m_resident is only a mirror -- the arena
        /// can drop a chunk for capacity at any time, and a streamer that
        /// believed its own copy would never ask for it back.
        bool isChunkResident(uint32_t macroIdx) const;

        CudaManager*        m_cuda      = nullptr;
        SvoManager*         m_svo       = nullptr;
        RockModifierSystem* m_modifiers = nullptr;

        /// Optional. See setDensityPager() -- and note that its presence changes
        /// eviction from "past evictRadius" to "never", not merely where pages
        /// come from.
        DensityPager*       m_pager     = nullptr;

        /// Optional. See setLayerRegistry() -- null means there is no compressed
        /// density in this world and the L2 target has nothing to do.
        VoxelLayerRegistry* m_layers    = nullptr;

        VoxelStreamingConfig m_config;
        VoxelStreamingStats  m_stats;

        /// The streaming stream. Separate from both the main stream (edits) and
        /// the async stream (extraction) so a large load cannot delay either --
        /// the whole design rests on this work being off the critical path.
        CUstream m_stream = nullptr;

        /// Records the allocator's zeroing memsets on the async stream so the
        /// streaming stream can wait on them without the CPU waiting on anything.
        CUevent m_pageClearEvent = nullptr;

        /// Recorded on the streaming stream so other streams can order
        /// themselves after this streamer's work. See fenceAgainst().
        CUevent m_tickDoneEvent = nullptr;

        /// Macro index -> resident. The authoritative record of what this type
        /// has made real, as distinct from what SvoManager happens to hold: an
        /// edit outside the radius can still materialise a page, and evicting
        /// one this did not load would delete an edit the user just made.
        std::unordered_set<uint32_t> m_resident;
        std::unordered_set<uint32_t> m_desired;

        std::vector<ChunkRef> m_loadQueue;
        std::vector<ChunkRef> m_evictQueue;

        /// The scout's cascade-0 requests, as chunks. A SEPARATE queue rather
        /// than the head of the load queue, because the two are served
        /// differently (residency against sector faults) and because the scout
        /// must not be starved by a load queue that is thousands of entries
        /// long -- which is exactly what sharing one queue would do on the tick
        /// after a teleport. Same argument the bootstrap shell made, and the
        /// only part of it that survived the shell.
        std::vector<ChunkRef> m_scoutQueue;
        std::vector<uint32_t> m_scoutScratch;

        /// This tick's screen-space requests. A third queue rather than a merge
        /// into either of the others, because it has a different lifetime: the
        /// desired set survives until the camera crosses a chunk boundary, the
        /// shell survives with it, and this is discarded and rebuilt every tick.
        std::vector<ChunkRef> m_visibleQueue;
        std::vector<uint32_t> m_visibleScratch;

        /// The ray march, and the view it is marched from. The view is set by
        /// the frame that knows the camera's orientation; a default-constructed
        /// one is invalid() and the scout skips its dispatch, which is what an
        /// owner that never calls setScoutView() gets.
        SvoScout  m_scout;
        ScoutView m_scoutView;

        /// Host and device scratch for one tick's chunk list.
        std::vector<ChunkRef>        m_tickChunks;
        std::vector<RockChunkParams> m_tickParams;

        /// Arena pins this tick holds. Not the same list as m_tickChunks: a
        /// chunk the pager decoded or regenerated is pinned (nothing may take
        /// its slot while the tick still names it) but is not stamped, so it is
        /// in this and not in that. See loadChunksPaged().
        std::vector<ChunkRef>        m_pinnedThisTick;
        CUdeviceptr m_dChunkList = 0;
        uint32_t    m_capacity   = 0;

        struct RetiredPage {
            uint32_t pageIndex;
            uint64_t releaseTick;
        };
        std::deque<RetiredPage> m_retired;

        uint64_t m_tick = 0;

        /// The radius the desired set is currently built at. Grows towards
        /// m_config.loadRadius as the queue drains -- see the ramp note on
        /// VoxelStreamingConfig::primingStartRadius. Zero means "not started",
        /// which the first update() turns into primingStartRadius.
        ///
        /// ⚠️ NOT RESET BY A BOUNDARY CROSSING. Restarting the ramp every time
        /// the camera steps into the next chunk would mean a walking camera
        /// never got past the first shell -- the ramp is about the COLD START,
        /// and once the world around the camera is streaming there is nothing
        /// left for it to protect.
        float m_activeLoadRadius = 0.0f;

        /// The camera's macro-chunk last tick. INT32_MIN means "no tick yet", so
        /// the first update() always rebuilds.
        int32_t m_lastCamCx = INT32_MIN;
        int32_t m_lastCamCy = INT32_MIN;
        int32_t m_lastCamCz = INT32_MIN;

        bool m_warnedPoolExhausted = false;
    };

} // namespace compute::svo
