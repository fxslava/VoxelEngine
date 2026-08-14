/**
 * @file meshBudget.h
 * @brief What the mesh cache should give back, and in what order.
 *
 * Pure policy over plain numbers: no device, no allocator, no records. The same
 * split meshBlockAllocator.h makes and for the same reason -- the decision of
 * WHAT to drop is where the behaviour lives, and it is the part worth testing
 * exhaustively on a machine with no GPU (tests/suites/test_mesh_budget.cpp).
 * VoxelMeshCache::enforceBudget() is then a loop that carries the plan out.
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
    /// being the same one. VoxelMeshCache works in LOD0 voxels, matching
    /// buildDrawLists(), so the editor converts its authored metres once.
    struct MeshBudgetRings {
        /// Past this a chunk keeps no LOD0 block.
        float lod0MaxDistance = 256.0f;

        /// ...and past this, no LOD1 either: LOD2 only.
        float lod1MaxDistance = 512.0f;

        /// Hard ceiling on resident geometry, in vertices. Zero means no
        /// ceiling, which leaves the rings running on their own -- a legitimate
        /// configuration for a world small enough to fit whole.
        uint64_t budgetVertices = 0;
    };

    /// One resident chunk, as the planner needs to see it.
    struct MeshBudgetCandidate {
        uint32_t macroIdx = 0;

        /// Distance from the camera to the chunk's centre.
        float distance = 0.0f;

        /// Vertices held at each LOD; 0 where no block is cached. Read rather
        /// than assumed, because a chunk that has been demoted once already has
        /// holes in this array and must not be charged for them twice.
        uint32_t lodVertices[svo::SVO_MAX_LODS] = {};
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
     * @brief The coarsest LOD a chunk at @p distance is allowed to keep, or
     *        SVO_MAX_LODS when it is past every ring.
     *
     * Exposed because the bake pipeline wants the same answer when deciding
     * which LODs to produce in the first place -- baking a LOD0 block that the
     * governor will drop on the same frame is the one thing worse than not
     * baking it.
     */
    uint32_t finestPermittedLod(float distance, const MeshBudgetRings& rings);

} // namespace compute::memory
