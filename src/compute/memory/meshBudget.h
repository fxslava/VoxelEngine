/**
 * @file meshBudget.h
 * @brief What the mesh cache should give back, and in what order.
 *
 * Pure policy over plain numbers: no device, no allocator, no records. The same
 * split meshBlockAllocator.h makes and for the same reason -- the decision of
 * WHAT to drop is where the behaviour lives, and it is the part worth testing
 * exhaustively on a machine with no GPU (tests/suites/test_mesh_budget.cpp).
 * MeshResolution::enforceBudget() is then a loop that carries the plan out.
 *
 * ============================================================================
 * TWO MECHANISMS THAT ARE NOT INTERCHANGEABLE
 * ============================================================================
 *
 * The RINGS are a quality policy and run unconditionally. A chunk 900 m away
 * has no business holding LOD0 geometry however much room there is, because
 * nothing on screen can resolve it and the vertices are pure waste.
 *
 * The BUDGET is a hard ceiling and runs only when the rings alone did not get
 * there. It is the mechanism that must never fail to converge, because the
 * alternative -- an acquire() that returns invalid -- is a chunk that bakes
 * nothing and a visible hole.
 *
 * They are applied in that order, which matters: demoting first means the
 * eviction stage sees the smallest footprint the quality policy allows, so it
 * evicts fewer whole chunks than it would have.
 *
 * ⚠️ AND DEMOTION NEVER TAKES A CHUNK'S LAST BLOCK, at any chain depth. That
 * was implicit while there were three cascades and had to be made explicit at
 * eleven -- see the guard in planMeshBudget()'s stage 1.
 *
 * ============================================================================
 * THE ORDER WITHIN EVICTION, AND WHY IT IS NOT SIMPLY "FURTHEST FIRST"
 * ============================================================================
 *
 * Furthest-first over WHOLE CHUNKS would take a distant chunk's LOD2 -- 500-odd
 * vertices and the only thing keeping a hole out of the horizon -- before
 * touching a mid-range chunk's LOD0, which is thirty times the memory for a
 * refinement nobody is close enough to see. So eviction runs in two passes:
 *
 *   1. furthest-first, surrender LOD0 blocks. Cheap: the chunk still draws.
 *   2. still over? furthest-first, evict entire chunks. Expensive: a hole,
 *      which is why it is last and why the pass before it exists.
 *
 * @see docs/virtualVoxelPaging/design.md for the measured per-chunk costs.
 */

#pragma once

#include "compute/svo/svoManager.h"

#include <cstdint>
#include <vector>

namespace compute::memory {

    /// Where the LOD rings fall, and how much geometry may be resident at once.
    ///
    /// DISTANCES ARE IN WHATEVER UNIT THE CANDIDATES USE. The planner never
    /// converts; the caller supplies both in one unit and is responsible for it
    /// being the same one. MeshResolution works in LOD0 voxels, matching
    /// buildDrawLists(), so the editor converts its authored metres once.
    struct MeshBudgetRings {
        // ══ ONE EDGE PER CASCADE, AND THE LAST ONE IS NOT AN EDGE ═══════════
        //
        // Past lodMaxDistance[l] a chunk keeps no block at cascade l. So the
        // table is the same shape as the draw's own band table
        // (VoxelRenderExtractionConfig::lodMaxDist) and means the same thing --
        // deliberately, because a chunk demoted here to a cascade the draw does
        // not select is geometry that is resident and invisible.
        //
        // ⚠️ TWO NAMED FIELDS BECAME AN ARRAY WHEN THE CHAIN REACHED ELEVEN.
        // `lod0MaxDistance` / `lod1MaxDistance` carried three cascades because
        // the third had nowhere coarser to go; with eleven, a fixed pair would
        // demote everything past 512 units to LOD2 and leave the eight cascades
        // that exist to be cheaper than LOD2 permanently unused. The whole
        // point of the deep chain is that the far field keeps getting cheaper,
        // and that is a ring per cascade or it is nothing.
        //
        // The coarsest cascade has no outer ring: it is the fallback, and a
        // chunk past every edge keeps it. Its entry is therefore ignored, and
        // makeCascadeRings() leaves it effectively infinite so a reader who
        // does look at it is not misled.
        float lodMaxDistance[svo::SVO_MAX_LODS] = {};


        /// Hard ceiling on resident geometry, in vertices. Zero means no
        /// ceiling, which leaves the rings running on their own -- a legitimate
        /// configuration for a world small enough to fit whole.
        uint64_t budgetVertices = 0;
    };

    /**
     * @brief Rings that double outward from two authored edges.
     *
     * The scene authors two numbers -- where LOD0 stops and where LOD1 stops
     * (core::GlobalVoxelSettings) -- and the rest of the chain is DERIVED by
     * doubling, because a cascade's voxel is twice the previous one's and the
     * distance at which it stops being resolvable doubles with it. Deriving
     * rather than authoring eleven numbers is what keeps a deeper chain from
     * being a scene-format change, and what keeps the rings in step with
     * VoxelRenderExtractionConfig's bands, which double for the same reason.
     *
     * @param lod0Max where cascade 0 stops, in the caller's units.
     * @param lod1Max where cascade 1 stops. Raised to @p lod0Max if it is
     *        below it: a band of negative width would put every chunk past
     *        lod0Max straight into cascade 2, skipping one for no reason a
     *        reader of the scene file could see.
     */
    MeshBudgetRings makeCascadeRings(float lod0Max, float lod1Max, uint64_t budgetVertices);

    /// One resident chunk, as the planner needs to see it.
    struct MeshBudgetCandidate {
        uint32_t macroIdx = 0;

        /// Distance from the camera to the chunk's centre.
        float distance = 0.0f;

        /// Vertices held at each LOD; 0 where no block is cached. Read rather
        /// than assumed, because a chunk that has been demoted once already has
        /// holes in this array and must not be charged for them twice.
        uint32_t lodVertices[svo::SVO_MAX_LODS] = {};

        /// RULE A. True when this chunk appeared in the frame's PageID request
        /// buffer. Everything else is INVISIBLE and is surrendered first.
        ///
        /// Defaults to false, which is the safe direction for a caller that does
        /// not supply visibility: the planner then behaves as it did before the
        /// rule existed -- furthest-first over one population -- rather than
        /// treating the whole cache as on screen and refusing to free anything.
        bool visible = false;

        /// ══ WHICH CASCADES THIS CHUNK MAY ACTUALLY DRAW AT ═══════════════
        ///
        /// Bit l set means a block at cascade l is THIS CHUNK'S to issue. Under
        /// a coarse grid that is not every cascade it holds: a group's block is
        /// drawn once, by the group's ANCHOR, so a non-anchor member holding a
        /// LOD1 block cannot draw it and is covered by the anchor's instead.
        ///
        /// ⚠️ DEMOTION READS THIS AND NOTHING ELSE. "Stop one short of the
        /// coarsest block the chunk holds" was written for a per-chunk world and
        /// silently became wrong under group coverage: it would demote a chunk
        /// out of cascade 0, leave it holding only coarse blocks that belong to
        /// its group's anchor, and the chunk then draws NOTHING -- a hole made
        /// by the stage documented never to make one. Measured at +14 holes on
        /// Big.scene before this existed.
        ///
        /// All-ones is the default and is the pre-migration world, where every
        /// cascade is per chunk and every block a chunk holds is its own.
        uint16_t drawableMask = static_cast<uint16_t>((1u << svo::SVO_MAX_LODS) - 1u);
    };

    /// One block to hand back.
    struct MeshBudgetDrop {
        uint32_t macroIdx = 0;
        uint32_t lod      = 0;

        /// True when the drop is the LAST block that chunk had, so carrying it
        /// out means erasing the record rather than clearing one slot. Computed
        /// here rather than re-derived by the caller: the planner is the only
        /// thing that knows the whole plan, and a caller that decided per drop
        /// would leave an empty record behind whenever the last two blocks of a
        /// chunk were dropped by different passes.
        bool evictsChunk = false;
    };

    struct MeshBudgetPlan {
        std::vector<MeshBudgetDrop> drops;

        uint64_t verticesBefore = 0;
        uint64_t verticesFreed  = 0;

        /// What would be resident after the plan is carried out.
        uint64_t verticesAfter = 0;

        /// How many drops came from each stage. Surfaced because the two mean
        /// very different things to a user staring at a stutter: demotions are
        /// the system working as intended, evictions are the budget being too
        /// small for the streaming radius.
        uint32_t demotions = 0;
        uint32_t evictions = 0;

        /// Evictions that took an INVISIBLE chunk's block, and ones that had to
        /// reach into the visible set because the invisible population was
        /// already exhausted. The second climbing is the signal that the budget
        /// is smaller than what the camera can actually see -- the condition
        /// under which no eviction order is a good one.
        uint32_t invisibleEvictions = 0;
        uint32_t visibleEvictions   = 0;

        /// False when even evicting everything would not fit -- which can only
        /// happen with a budget smaller than a single chunk's LOD2 block, and is
        /// worth reporting rather than looping forever.
        bool withinBudget = true;
    };

    /**
     * @brief The blocks that should be released, given where the camera is.
     *
     * @param candidates Every chunk with cached geometry. Not modified, and not
     *                   required to be in any order -- the planner sorts its own
     *                   working copy, so the caller's map iteration order (which
     *                   is an implementation detail of an unordered_map) cannot
     *                   leak into which chunks survive.
     */
    MeshBudgetPlan planMeshBudget(const std::vector<MeshBudgetCandidate>& candidates,
                                  const MeshBudgetRings& rings);

    /**
     * @brief The FINEST cascade a chunk at @p distance is allowed to keep --
     *        i.e. every cascade below it is surrendered.
     *
     * Returns SVO_MAX_LODS only for a non-finite distance, which is a chunk
     * whose position is garbage and which keeps nothing at all. A finite
     * distance past every ring returns the coarsest cascade, because that one
     * is the world's fallback and dropping it is a hole.
     *
     * Exposed because the bake pipeline wants the same answer when deciding
     * which LODs to produce in the first place -- baking a LOD0 block that the
     * governor will drop on the same frame is the one thing worse than not
     * baking it.
     */
    uint32_t finestPermittedLod(float distance, const MeshBudgetRings& rings);

} // namespace compute::memory
