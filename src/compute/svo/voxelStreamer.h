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
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"

#include <DirectXMath.h>
#include <cstdint>
#include <deque>
#include <unordered_set>
#include <vector>

namespace compute::svo {

    class RockModifierSystem;
    class DensityPager;

    struct VoxelStreamingConfig {
        /// Chunks whose centre is within this many metres of the camera are
        /// made resident.
        float loadRadius = 512.0f;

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
        uint32_t loadChunksPaged(uint32_t budget);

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
