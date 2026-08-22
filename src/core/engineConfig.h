/**
 * @file engineConfig.h
 * @brief Settings that belong to the INSTALLATION rather than to the scene.
 *
 * WHY THIS IS NOT IN THE .scene FILE
 *
 * `GlobalVoxelSettings` already carries a mesh-cache number, and it is a
 * different kind of number. The scene's `meshCacheBudgetMB` is a QUALITY policy:
 * how much geometry this world is meant to keep standing by, authored once and
 * shipped with the world so it looks the same on every machine. What lives here
 * is a HARDWARE policy: how much VRAM the pool on THIS card may occupy. A scene
 * authored on a 24 GB card must not come up asking a 6 GB card for the same
 * pool, which is exactly what happens when the two are the same field.
 *
 * So the split is: the scene says what the world wants, the config says what the
 * machine can give, and the pool is sized by the config.
 *
 * WHY IT IS A FILE OF ITS OWN AND NOT A DebugVariable
 *
 * `DebugRegistry` has had loadConfig/saveConfig since long before this and
 * nothing calls either, which is a hint rather than an accident: it persists
 * EVERY registered variable, so wiring it up would silently make every `r_`
 * diagnostic toggle survive a restart. A diagnostic that outlives the session it
 * was set in is how a developer spends an afternoon debugging a switch they
 * flipped last week. This file persists exactly what is meant to persist.
 *
 * NO DEVICE, NO ImGui, NO ENGINE HEADERS. Plain data and a JSON round trip, so
 * the test binary can hold it to its clamping rules without a GPU.
 */

#pragma once

#include <cstdint>
#include <string>

namespace core {

    // ==========================================================================
    // THE VOXEL RENDERER'S VRAM POOLS
    //
    // THREE NUMBERS, TWO DIFFERENT KINDS OF POOL, and the difference is the one
    // thing to get right before touching any of them:
    //
    //   meshPoolMB / cubesPoolMB size the PERSISTENT GEOMETRY CACHE -- geometry
    //     baked once per edit and kept. EXACTLY ONE of them is allocated at a
    //     time: the engine caches the representation it draws and nothing else,
    //     because a Marching Cubes vertex is 60 bytes against a Cubes instance's
    //     8 and holding both meant a world of triangles resident for a session
    //     that never draws one. Which one exists follows VoxelRenderMode, and
    //     switching it reallocates -- VoxelRenderManager::rebuildGeometryCache().
    //
    //   smoothPoolMB sizes the PER-FRAME SMOOTH MESH POOL -- the buffers
    //     extractSmoothMesh() re-meshes into every frame and the ones a
    //     SmoothMesh scene is actually DRAWN from. It is not a cache and it is
    //     not the cache's pool.
    //
    // ⚠️ IF THE QUESTION IS "WHY DID A LARGE SPHERE NOT RENDER", THE ANSWER IS
    // smoothPoolMB. VramBudgetManager coarsens and then culls chunks to stay
    // inside it, so a sphere past the ceiling loses its far chunks first and
    // looks partially meshed rather than looking like an error. The cache pools
    // decide how much geometry is kept BETWEEN frames and, until the mesh draw
    // path reads from the cache, do not decide what appears at all.
    //
    // Both cache numbers are kept even though only one is live, because the
    // other is what the user set the last time they were in that mode.
    // Collapsing them would make a Cubes budget silently become a mesh budget on
    // the next mode switch, and 64 MB of cubes is a comfortable session where 64
    // MB of triangles is about thirty chunks.
    // ==========================================================================
    struct VoxelMemoryBudget {
        /// Cached Marching Cubes vertices, in MiB. 60 bytes per vertex and
        /// ~10,000 vertices for a chunk across all three LODs, so roughly 1.7
        /// fully-detailed chunks per MB.
        ///
        /// ══ 384 RATHER THAN 512, AND THE NUMBER IS MEASURED RATHER THAN CHOSEN ══
        ///
        /// This pool holds geometry for chunks that HAVE DENSITY, and as of shift
        /// 23 a chunk only has density because a pixel asked for it (see
        /// `densityArenaSlots` below and voxelStreamer.h). So the population it
        /// has to cover stopped being "everything inside the load radius" and
        /// became "everything on screen, plus a margin for the camera moving",
        /// which is a smaller number.
        ///
        /// ⚠️ BUT NOT AS MUCH SMALLER AS THE ARENA'S, AND 256 WAS MEASURED TOO
        /// SMALL. A/B on `Untitled.scene`, 900 frames, one build, three runs:
        ///
        ///   | meshPoolMB | cached chunks | draw cmds L0/L1/L2 | allocFail |
        ///   |---|---|---|---|
        ///   | 512 (before) | 749 | 211 / 115 / 0 | 0 |
        ///   | 256          | 577 | 118 / 112 / 7 | **194** |
        ///   | 384          | 749 | 290 /  96 / 0 | 0 |
        ///
        /// The 256 row is what running out looks like: 194 refused block
        /// allocations, a third of the cached geometry gone, and seven chunks
        /// falling back to a LOD2 draw because their LOD0 mesh could not be
        /// stored. Frame time is 20.00 ms in all three -- the cost is picture,
        /// not milliseconds, which is exactly the kind of regression a frame
        /// counter does not show.
        ///
        /// At the 592 KiB per surface chunk measured by `MeshCacheSizing*` (all
        /// three LODs, 60 B a vertex), 384 MiB is ~660 chunks. The scene wants
        /// 749 and fits because not every cached chunk carries all three LODs.
        ///
        /// ⚠️ IF GEOMETRY VISIBLY POPS IN AND OUT WHILE THE CAMERA PANS, THIS IS
        /// THE NUMBER -- not the density arena, and `allocFail` in the editor's
        /// bake heartbeat is how to tell. The two run out with different
        /// symptoms: an exhausted mesh pool drops the geometry of chunks whose
        /// density is still resident, so the world coarsens where it was
        /// detailed a moment ago; an exhausted arena defers the fault-in, so the
        /// world arrives late instead of leaving.
        ///
        /// ══ 1024 AS OF SHIFT 31, AND THE 384 ROW IS WHY ════════════════════
        ///
        /// The table above is `Untitled.scene`. `Big.scene` is a much larger CSG
        /// tree and 384 was measured too small for it. Same build, 900 frames,
        /// this number the only difference:
        ///
        ///   | meshPoolMB | cached chunks | exact | allocFail | HOLES |
        ///   |---|---|---|---|---|
        ///   | 384        |   771 | 660 | 2,326 | 97 (12.6%) |
        ///   | 1024       | 2,115 | 880 |   697 | 109 (11.0%) |
        ///
        /// Cached geometry nearly TRIPLES and refused blocks fall 70%.
        ///
        /// ⚠️ AND THE HOLES DO NOT FOLLOW, WHICH IS THE RESULT WORTH KEEPING.
        /// At 1024 the bake drains to `dirty 0 chunks` with `allocFail` flat at
        /// +0, and 109 units still draw nothing. A hole is a cached RECORD with
        /// no block at any cascade (MeshResolution::noteHole), so those records
        /// lost their blocks under cold-start pressure and nothing re-requests
        /// them -- deliberately, because re-requesting every frame is the
        /// treadmill noteHole() documents. Holes are therefore NOT capacity-
        /// bound and will not be fixed by making this number larger again.
        ///
        /// ⚠️ AND THE SHIPPED DEFAULT STAYS 384 ANYWAY -- 1024 BELONGS IN THE
        /// CONFIG FILE, NOT HERE. smoothPoolFloorFor(1024) is 256, which is
        /// exactly smoothPoolMB's default, so shipping 1024 would leave the
        /// frame pool set by the CLAMP rather than authored -- the one thing
        /// `EngineConfig.TheShippedPairingIsLeftExactlyAsAuthored` exists to
        /// forbid, and raising smoothPoolMB to dodge it would move a number
        /// that was measured. A gibibyte of mesh pool is also a per-card
        /// decision, which is what engineConfig.json is for; the repo's own
        /// copy already carries `"meshPoolMB": 1024`.
        uint32_t meshPoolMB = 384;

        /// Cached Cubes instances, in MiB. 8 bytes each -- seven and a half
        /// times cheaper -- which is why the default is a fraction of the above
        /// and still covers far more chunks. Halved alongside it for the same
        /// reason, and still covering several thousand chunks.
        uint32_t cubesPoolMB = 32;

        /// The per-frame smooth mesh pool, in MiB. Vertices and indices
        /// together: mc.cu emits one 4-byte index per 60-byte vertex, so a
        /// vertex costs 64 bytes here rather than 60.
        ///
        /// 256 rather than the 60 MiB this used to be fixed at in the source
        /// (maxMcCells * 15 vertices). That figure was chosen when it was
        /// reserved PER LOD and was never revisited after the pool became
        /// shared; it is what a large sphere runs out of.
        ///
        /// ⚠️ AND IT IS NOT ALLOWED TO SIT ARBITRARILY FAR BELOW meshPoolMB --
        /// see smoothPoolFloorFor() above, which clamp() enforces. A frame pool
        /// far smaller than the cache behind it does not degrade gracefully; it
        /// coarsens LOD0 out of the frame entirely.
        uint32_t smoothPoolMB = 256;

        // ======================================================================
        // THE DENSITY ARENA -- THE FOURTH POOL, AND THE ONLY ONE MEASURED IN
        // CHUNKS RATHER THAN MEGABYTES
        //
        // Slots, not MiB, because the unit that matters is a CHUNK: a slot holds
        // exactly one 32^3 LOD0 page (32,768 bytes) and every consumer of the
        // arena reasons in chunks -- a bake job needs 11 slots per chunk it
        // meshes, an edit needs one per chunk it writes. Expressing it in MiB
        // would mean every call site dividing by 32,768 to get back the number it
        // actually cares about.
        //
        // ⚠️ THIS IS ALSO THE SIZE OF THE WHOLE PAGE POOL. With the pager on,
        // SvoManager is initialised with exactly this many pages instead of
        // 32,768 -- that trade is the entire point of the paging work, and it is
        // where the 1.14 GiB goes. 2048 slots is 64 MiB of LOD0 plus its mips.
        //
        // Sized by the largest working set the pipeline can ask for at once, NOT
        // by the world:
        //   * a bake job of k chunks pins 11k (the mesh's 8 forward neighbours
        //     plus the 3 backward face ones the shell marking reads);
        //   * an edit pins one pass's worth, and passes are as large as the
        //     arena allows -- an edit bigger than this is applied in several,
        //     which costs launches and loses nothing;
        //   * the streamer asks for its per-tick budget and defers the rest.
        // Too small shows up as `deferredThisTick` staying non-zero and as
        // chunks streaming in visibly slowly; too large simply spends VRAM.
        //
        // ⚠️ 8192 RATHER THAN THE 2048 THIS SHIPPED WITH FOR ONE DAY, and the
        // reason is measured rather than cautious. At 2048 an ordinary scene
        // viewed from a distance had every resident chunk on screen at once:
        // the arena was full of its own working set, so every acquire evicted
        // something the next frame immediately asked for. The working set lock
        // (densityArena.h) makes that DEGRADE instead of thrash, but degrading
        // is not the answer to "the default is too small" -- it is the answer
        // to "this particular view is too big".
        //
        // 8192 slots is 256 MiB of LOD0 and ~300 MiB with the mips, against the
        // 1.19 GiB the unpaged pool cost. Still a 4x reclaim, and now with room
        // for a camera that can see a long way. Raise it further if
        // `workingSetRefusals` climbs during ordinary navigation; that counter
        // exists precisely so this number can be set from evidence.
        //
        // ══ ⚠️ 2048 AS OF SHIFT 23, AND THE REASON IS NOT THAT 8192 WAS WRONG ══
        //
        // 8192 was sized for the population the RADIUS STREAMER asked for: every
        // chunk inside a 512 m sphere, tens of thousands of them, of which the
        // arena held whatever fraction it could. That population is gone. The
        // radius now faults COMPRESSED sectors into L2 (voxelStreamer.h) and the
        // only things that put uncompressed density in this arena are:
        //
        //     the screen              PageIdFeedback, capped at 4,096 unique
        //                             (chunk, cascade) requests a frame by
        //                             pageIdFeedback.h -- and only the LOD0 ones
        //                             take a slot here
        //     the bootstrap shell     ~110 chunks around the camera
        //     an edit                 one pass's worth
        //     a bake's halo           11 slots per chunk it is meshing, pinned
        //
        // 2048 slots is 64 MiB of LOD0 and ~75 MiB with the mips. Against a
        // frame's real LOD0 request count -- a few hundred at the editor's bands
        // -- that is several times the visible set, which is the margin the
        // camera needs and not a working set.
        //
        // ⚠️ MEASURED, NOT REASONED. A/B on `Untitled.scene`, 900 frames, one
        // build:
        //
        //   | | 8192 slots | 2048 slots |
        //   |---|---|---|
        //   | frame | 20.00 ms | 20.00 ms |
        //   | bake backlog | dirty 0, drained | dirty 0, drained |
        //   | bakes L0/L1/L2 | 3277 / 506 / 81 | **identical** |
        //   | arena | 4016 of 8192 used | 2048 of 2048 used |
        //   | acquire refusals | 0 | **2**, over 900 frames |
        //   | victim walk | 0.0 slots (never searched) | 19.3 slots avg |
        //
        // The bake counts being IDENTICAL is the reading that matters: shrinking
        // the arena by 4x changed nothing about what the world meshes, because
        // what the world meshes is no longer a function of the arena's size. Two
        // refusals in 900 frames is the whole cost.
        //
        // The victim walk is the honest other side: it was never exercised at
        // 8192 on this scene (§0.12.10 said as much) and now runs ~20 nodes per
        // search. That is 20 nodes of an intrusive list, not 20 slots of a scan,
        // and it is what a cache that is actually full looks like.
        //
        // ⚠️ THE BAKE IS WHAT THIS COLLIDES WITH FIRST, NOT THE CAMERA. N jobs of
        // k chunks pin up to 11*N*k slots, so `maxInFlightBakes` * 32 * 11 must
        // stay under this or acquires are refused and jobs deferred --
        // VoxelBakePipeline::initialize() warns with both numbers. At the default
        // 16 that is 5,632 against 2,048, so the pipeline WILL defer under a
        // heavy backlog; deferral is graceful (nothing is lost, the pair stays
        // owed) and is the trade this shift is making. Watch `deferredThisTick`
        // and `workingSetRefusals` together: the first rising while the second
        // does not is the bake queueing, which is fine, and both rising is an
        // arena genuinely too small for what is on screen.
        uint32_t densityArenaSlots = 2048;

        // ======================================================================
        // BAKE THROUGHPUT -- HOW MANY MESHING JOBS MAY BE OUTSTANDING AT ONCE
        //
        // ⚠️ A THROUGHPUT NUMBER IN A BUDGET STRUCT, DELIBERATELY. It is here
        // for the same reason the arena's slot count is: it is a HARDWARE
        // policy, it is bought with VRAM, and it belongs to the installation
        // rather than to the scene. A job in flight owns a scratch slot
        // (~450 KiB of device memory) and, while it runs, PINS up to 11 arena
        // slots per chunk it carries. Raising this spends both.
        //
        // ── WHY THE DEFAULT WAS 2 AND WHY THAT WAS TOO LOW ──────────────────
        //
        // 2 was chosen as "one for the GPU, one for the CPU to be filling", the
        // classic double-buffer argument, and it is right for latency and wrong
        // for a BACKLOG. A job takes at least two ticks (estimate, then mesh),
        // so 2 jobs of 32 chunks is roughly 32 chunk-LOD pairs published per
        // frame. Against the ~48,000-pair backlog a streamed-in world produces
        // that is around 25 seconds of clearing at 60 Hz, during which the mesh
        // pool sits nearly empty -- the GPU is not the limit, the queue depth
        // is.
        //
        // THROUGHPUT IS maxInFlightBakes * maxChunksPerJob (32, in
        // VoxelBakeConfig), so 16 here is ~512 chunk-LOD pairs resident in the
        // pipeline and the same backlog clears in a couple of seconds.
        //
        // ⚠️ THE CEILING THAT MATTERS IS NOT THIS ONE, IT IS THE ARENA. With
        // the pager on, N jobs of k chunks can pin up to 11*N*k slots at once.
        // At 32 jobs of 32 chunks that is 11,264 against a default 8,192-slot
        // arena, so acquires start being refused and jobs are DEFERRED -- which
        // is graceful (nothing is lost, the pair stays owed) but means raising
        // this past the arena buys nothing. VoxelBakePipeline::initialize()
        // warns with both numbers when the product exceeds the arena.
        uint32_t maxInFlightBakes = 16;

        /// Whether density is paged at all. False keeps the pre-shift-15
        /// behaviour byte for byte: SvoManager takes its full page pool, no
        /// arena exists, and the streamer owns pages as it always did.
        ///
        /// Here rather than compiled out because the two configurations have
        /// genuinely different failure modes and a user hitting one needs to be
        /// able to rule the other in or out without a rebuild.
        bool densityPagingEnabled = true;

        // ======================================================================
        // THE COARSE CASCADES -- PAGES THAT COVER MORE WORLD
        //
        // Non-zero gives cascade 1 and cascade 2 their own page tables and their
        // own pools of uniform 32^3 pages, each covering a 2x2x2 or 4x4x4 CHUNK
        // GROUP -- 64 m and 128 m of world against LOD0's 32 m. The steps are
        // unchanged (1 m / 2 m / 4 m, which is what the engine already had);
        // what changes is that one coarse page, one bake and one draw now cover
        // 8 or 64 chunks instead of one.
        //
        // ⚠️ THESE ARE A RESIDENCY, NOT A CAPACITY, and the distinction is the
        // whole reason the migration is affordable. Full LOD1 residency over the
        // editor's 128x20x128 grid is 64x10x64 groups = 1.28 GiB, which is more
        // than the entire paging reclaim. Groups page in on demand exactly as
        // chunks do, and because a coarse page is CSG re-evaluated rather than
        // decoded, a coarse slot is always evictable -- there is no dirty page,
        // no encode and no bitstream at these cascades.
        //
        // 2,048 + 1,024 pages is 96 MiB, and it buys 16,384 chunks of LOD1
        // coverage and 65,536 of LOD2. Read against densityArenaSlots' 8,192
        // chunks for 256 MiB: the far field is nearly free, which is the point.
        //
        // Zero on a cascade leaves it on the PRE-MIGRATION layout where one
        // exists -- a per-chunk 16^3 or 8^3 mip page off the shared page table
        // -- and simply dormant past LOD2, which has never had a per-chunk
        // representation. All zero is byte-for-byte the engine before the
        // migration, which is what makes this a setting rather than a rewrite.
        //
        // Ignored unless densityPagingEnabled: coarse groups page against a
        // world whose fine cascade is paged, and bringing them up over a fully
        // resident pool is the half-migrated page table two shifts have warned
        // is the one state nothing else can proceed from.
        //
        // ══ ⚠️ ELEVEN CASCADES AS OF SHIFT 24, AND THE SHALLOW CHAIN IS WHAT
        //    RAN THE POOLS OUT ═══════════════════════════════════════════════
        //
        // At three cascades the coarsest page covers 4x4x4 chunks -- 128 m --
        // so `Big.scene`'s distant mountains were still being meshed at a
        // resolution nothing on screen could resolve. The result was total
        // exhaustion of BOTH pools at once: `allocFail 2102` and
        // `Arena: 2048/2048 slots used`. The budgets were not too small; there
        // was nothing cheap enough for the far field to fall back TO.
        //
        // The schedule below halves the page count per level while each page
        // covers 8x more world, so coverage grows 4x per level for half the
        // memory:
        //
        //   | cascade | pages | chunks covered | world span of one page | pool  |
        //   |---------|-------|----------------|------------------------|-------|
        //   | 1       |  2048 |         16,384 |    64 m                | 64 MiB|
        //   | 2       |  1024 |         65,536 |   128 m                | 32 MiB|
        //   | 3       |   512 |        262,144 |   256 m                | 16 MiB|
        //   | 4       |   256 |      1,048,576 |   512 m                |  8 MiB|
        //   | 5       |   128 |      4,194,304 |     1 km               |  4 MiB|
        //   | 6..10   |  <=64 |   the whole world, several times over   | <4 MiB|
        //
        // ⚠️ AND IT IS SELF-LIMITING, WHICH IS WHY THE TAIL IS NOT WASTE.
        // SvoManager::initializeCoarseCascade() clamps a cascade's pool to its
        // GROUP COUNT, and a deep cascade over a real world has almost no
        // groups: on the editor's 128x20x128 grid cascade 5 is 4x1x4 = 16
        // groups and cascades 7..10 are one group each. The whole chain costs
        // ~117 MiB there against the 96 MiB the three-cascade chain cost -- 21
        // MiB to make the far field free.
        //
        // Index 0 is unused and must stay zero: LOD0 is the fine cascade and
        // belongs to the density arena, not here.
        // ======================================================================

        /// Cascades the chain addresses. ⚠️ MUST EQUAL compute::svo::SVO_MAX_LODS,
        /// which is asserted in simulationEngine.cpp -- this header is
        /// engine_core and may not include the SVO's.
        static constexpr uint32_t kCascades = 11;

        uint32_t coarsePages[kCascades] = {
            0,     // LOD0 -- the fine cascade. Not one of these.
            2048,  // LOD1   2x2x2 chunks,   64 m a page
            1024,  // LOD2   4x4x4,         128 m
            512,   // LOD3   8x8x8,         256 m
            256,   // LOD4   16^3,          512 m
            128,   // LOD5   32^3,            1 km
            64,    // LOD6   64^3,            2 km
            32,    // LOD7   128^3,           4 km
            16,    // LOD8   256^3,           8 km
            8,     // LOD9   512^3,          16 km
            8,     // LOD10  1024^3,         32 km -- one page is most worlds
        };

        bool operator==(const VoxelMemoryBudget& other) const {
            for (uint32_t lod = 0; lod < kCascades; ++lod) {
                if (coarsePages[lod] != other.coarsePages[lod]) return false;
            }
            return meshPoolMB   == other.meshPoolMB
                && cubesPoolMB  == other.cubesPoolMB
                && smoothPoolMB == other.smoothPoolMB
                && densityArenaSlots == other.densityArenaSlots
                && maxInFlightBakes == other.maxInFlightBakes
                && densityPagingEnabled == other.densityPagingEnabled;
        }
        bool operator!=(const VoxelMemoryBudget& other) const { return !(*this == other); }

        /// True when any cascade is asked for. The gate SimulationEngine uses,
        /// spelled once rather than as a chain of `|| coarsePagesLodN > 0`
        /// that a new cascade would have to be added to.
        bool anyCoarseCascade() const {
            for (uint32_t lod = 1; lod < kCascades; ++lod) {
                if (coarsePages[lod] > 0) return true;
            }
            return false;
        }
    };

    /// The floor is a real chunk, not a token: below about 8 MiB the mesh pool
    /// cannot hold the LOD0 block of a handful of surface chunks and the bake
    /// spends the session evicting what it just wrote. The ceiling is a sanity
    /// bound on a hand-edited file, not a claim about any card.
    inline constexpr uint32_t kVoxelPoolMinMB = 8;
    inline constexpr uint32_t kVoxelPoolMaxMB = 16384;

    // ==========================================================================
    // ⚠️ THE ONE COUPLING BETWEEN THE TWO KINDS OF POOL, AND WHY THERE HAD TO BE
    // ONE
    //
    // The header above is at pains to say that the cache pools and the per-frame
    // smooth pool are DIFFERENT KINDS OF NUMBER, and that is still true: one
    // decides how much geometry is kept between frames, the other decides how
    // much a single frame may contain. Nothing about raising the first implies
    // raising the second.
    //
    // What it does imply is a CEILING ON THE RATIO, and that is what was missing.
    // Because the two are independent and both hand-editable, an installation
    // can end up asking for a 1024 MiB cache behind a 32 MiB frame -- which is
    // not a compromise between two settings, it is one setting silently deciding
    // the other:
    //
    //     Engine config loaded: cache 1024 MB mesh ... smooth pool 32 MB
    //     Smooth geometry over budget: 2344182 vertices requested, 522377 granted
    //     Per-LOD grant: 0 / 277877 / 244500
    //
    // ⚠️ READ THE LAST LINE. LOD0 WAS GRANTED NOTHING. VramBudgetManager is doing
    // exactly what it is specified to do -- coarsen farthest-first until the
    // frame fits -- but a frame that has to shed 78% of its vertices coarsens
    // EVERY chunk off LOD0, including the ones under the camera. The engine bakes
    // LOD0, fills the cache with it, and then draws none of it. On screen that is
    // holes and scrambled LODs; in the counters it is a cache working perfectly.
    //
    // So the floor below is not a second opinion about how big the frame pool
    // should be. It is the statement that a frame pool a quarter the size of the
    // cache behind it cannot draw what that cache is holding, whatever the user
    // typed. The divisor is calibrated rather than picked: at the shipped
    // meshPoolMB of 384 it yields 96, which is BELOW the shipped smoothPoolMB of
    // 256 and therefore changes nothing about a default installation -- and at
    // the 1024 MiB cache above it yields exactly the 256 that was measured.
    //
    // Proportional, deliberately, so a genuinely small card is not dragged
    // upward: a 64 MiB cache floors the frame pool at 16 MiB, which is what
    // somebody running that configuration meant.
    // ==========================================================================
    inline constexpr uint32_t kSmoothPoolCacheDivisor = 4;

    /// The smallest per-frame smooth pool that can draw what a @p meshPoolMB
    /// cache holds. See above; this is a floor, never a target.
    inline constexpr uint32_t smoothPoolFloorFor(uint32_t meshPoolMB) {
        const uint32_t floorMB = meshPoolMB / kSmoothPoolCacheDivisor;
        return (floorMB < kVoxelPoolMinMB) ? kVoxelPoolMinMB
             : (floorMB > kVoxelPoolMaxMB) ? kVoxelPoolMaxMB
             : floorMB;
    }

    /// The bake reads 11 chunks per chunk it meshes, so an arena below that
    /// cannot serve even a one-chunk job and every bake is deferred forever --
    /// which presents as a world that never meshes, not as a bad setting.
    inline constexpr uint32_t kDensityArenaMinSlots = 16;

    /// Where an arena stops being one. 32,768 slots is the entire page pool the
    /// paging work exists to stop allocating, so asking for it is asking for the
    /// old behaviour with extra bookkeeping -- use densityPagingEnabled instead.
    inline constexpr uint32_t kDensityArenaMaxSlots = 32768;

    /// One job in flight is a legal, if slow, pipeline -- the CPU and the GPU
    /// simply stop overlapping. Zero is not: the scheduler's dispatch loop is
    /// `while (jobs.size() < maxInFlightBakes)`, so zero is a bake pipeline that
    /// runs, reports no error and never meshes anything.
    inline constexpr uint32_t kBakeInFlightMin = 1;

    /// Where more jobs stop buying throughput and start buying only scratch. At
    /// 64 jobs of 32 chunks the residency demand is 22,528 arena slots against a
    /// 32,768-slot ceiling, so this is already past the point where the arena
    /// rather than the queue is the limit on every sane configuration.
    inline constexpr uint32_t kBakeInFlightMax = 64;

    /// Where a coarse pool stops being a cache. 32,768 pages is 1 GiB at either
    /// cascade, which is past the full LOD2 residency of the editor's world and
    /// well past the point where the coarse cascades cost more than the fine one
    /// they exist to relieve. SvoManager clamps to the actual group count on top
    /// of this; the bound here is what stops a hand-edited file from asking for
    /// the allocation in the first place.
    inline constexpr uint32_t kCoarsePagesMax = 32768;

    // ==========================================================================
    // THE CONFIG FILE
    //
    // Missing is not an error and never has been: a first run has no file, and
    // the defaults above ARE the shipping configuration. load() returning false
    // means "there was nothing to read", which the caller is expected to ignore.
    // A file that exists but is malformed is treated the same way, deliberately
    // -- refusing to start because a settings file has a stray comma is a worse
    // outcome than starting at the defaults and overwriting it on the next save.
    // ==========================================================================
    struct EngineConfig {
        VoxelMemoryBudget voxelMemory;

        /// Where the editor keeps it: beside the executable's working
        /// directory, next to imgui.ini and editorLayout.ini, which are the two
        /// other files with exactly this lifetime.
        static const char* defaultPath() { return "engineConfig.json"; }

        /// @return false when the file is absent or unreadable, in which case
        ///         this object is left exactly as it was.
        bool load(const std::string& path);

        /// @return false when the file could not be opened for writing.
        bool save(const std::string& path) const;

        /// Forces every field back inside its documented range. Applied on load
        /// AND before save, so a hand-edited 0 cannot reach the allocator and a
        /// value clamped on the way in does not silently un-clamp on the way
        /// out.
        void clamp();
    };

} // namespace core
