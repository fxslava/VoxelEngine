#include "compute/memory/meshBudget.h"

#include <algorithm>
#include <cmath>

namespace compute::memory {

namespace {

    /// Working state for one chunk while the plan is being built. `remaining`
    /// starts as the candidate's blocks and is cleared as drops are emitted, so
    /// the two passes cannot both charge for the same block -- which is the bug
    /// that makes a governor free half of what it thinks it has and then loop.
    struct Working {
        uint32_t macroIdx = 0;
        float    distance = 0.0f;
        uint32_t remaining[svo::SVO_MAX_LODS] = {};

        uint32_t liveBlocks() const {
            uint32_t count = 0;
            for (const uint32_t vertices : remaining) if (vertices != 0) ++count;
            return count;
        }
    };

} // namespace

uint32_t finestPermittedLod(float distance, const MeshBudgetRings& rings) {
    // A non-finite distance means a chunk whose position is garbage. Treated as
    // infinitely far rather than as zero: the failure mode of "too coarse" is a
    // blurry chunk, and of "too fine" is a pool that never converges.
    if (!std::isfinite(distance)) return svo::SVO_MAX_LODS;

    if (distance <= rings.lod0MaxDistance) return 0;
    if (distance <= rings.lod1MaxDistance) return 1;

    // Everything beyond the second ring keeps LOD2 and nothing finer. There is
    // deliberately no third ring: what lies past LOD2 is the streaming radius's
    // business, and a chunk that should not be resident at all is not a
    // question the mesh budget can answer -- it does not know whether the
    // density behind it is still paged in.
    return 2;
}

MeshBudgetPlan planMeshBudget(const std::vector<MeshBudgetCandidate>& candidates,
                              const MeshBudgetRings& rings) {
    MeshBudgetPlan plan;

    std::vector<Working> working;
    working.reserve(candidates.size());

    for (const MeshBudgetCandidate& candidate : candidates) {
        Working entry;
        entry.macroIdx = candidate.macroIdx;
        entry.distance = candidate.distance;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            entry.remaining[lod] = candidate.lodVertices[lod];
            plan.verticesBefore += candidate.lodVertices[lod];
        }

        if (entry.liveBlocks() != 0) working.push_back(entry);
    }

    // Furthest first, ties broken on the macro index. The tie-break is not
    // cosmetic: `candidates` is built by walking an unordered_map, so without it
    // two chunks at the same distance would be evicted in whichever order the
    // hash table happened to be in, and a world would degrade differently
    // between two runs of the same camera path.
    std::sort(working.begin(), working.end(), [](const Working& a, const Working& b) {
        if (a.distance != b.distance) return a.distance > b.distance;
        return a.macroIdx < b.macroIdx;
    });

    uint64_t live = plan.verticesBefore;

    // Emits one drop and keeps every running total in step. Every release in
    // this function goes through here -- the alternative is four places that
    // each have to remember to decrement `live`, and the one that forgets makes
    // the governor stop early while still over budget.
    const auto release = [&](Working& chunk, uint32_t lod, bool demotion) {
        const uint32_t vertices = chunk.remaining[lod];
        if (vertices == 0) return;

        chunk.remaining[lod] = 0;

        MeshBudgetDrop drop;
        drop.macroIdx    = chunk.macroIdx;
        drop.lod         = lod;
        drop.evictsChunk = (chunk.liveBlocks() == 0);

        plan.drops.push_back(drop);
        plan.verticesFreed += vertices;
        live -= vertices;

        if (demotion) ++plan.demotions;
        else          ++plan.evictions;
    };

    // ------------------------------------------------------------------------
    // STAGE 1 -- the rings. Unconditional, and independent of the budget.
    //
    // A chunk past lod0MaxDistance surrenders its LOD0 block whether or not
    // there is room for it, because the vertices buy nothing at that distance.
    // Running this before the ceiling is what keeps stage 2 from evicting whole
    // chunks that would have fitted once they were coarsened.
    // ------------------------------------------------------------------------
    for (Working& chunk : working) {
        const uint32_t finest = finestPermittedLod(chunk.distance, rings);

        for (uint32_t lod = 0; lod < finest && lod < svo::SVO_MAX_LODS; ++lod) {
            release(chunk, lod, /*demotion*/ true);
        }
    }

    const bool unlimited = (rings.budgetVertices == 0);
    if (unlimited || live <= rings.budgetVertices) {
        plan.verticesAfter = live;
        plan.withinBudget  = true;
        return plan;
    }

    // ------------------------------------------------------------------------
    // STAGE 2a -- surrender LOD0 blocks, furthest first.
    //
    // The cheap half of eviction: the chunk keeps drawing, one LOD coarser.
    // Thirty times the memory of a LOD2 block for a refinement that is, by
    // construction, on the far side of everything the camera is looking at.
    // ------------------------------------------------------------------------
    for (Working& chunk : working) {
        if (live <= rings.budgetVertices) break;
        release(chunk, 0, /*demotion*/ false);
    }

    // ------------------------------------------------------------------------
    // STAGE 2b -- ...then LOD1, still furthest first.
    // ------------------------------------------------------------------------
    for (Working& chunk : working) {
        if (live <= rings.budgetVertices) break;
        release(chunk, 1, /*demotion*/ false);
    }

    // ------------------------------------------------------------------------
    // STAGE 2c -- whole chunks. A hole in the world, so it is last.
    // ------------------------------------------------------------------------
    for (Working& chunk : working) {
        if (live <= rings.budgetVertices) break;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            release(chunk, lod, /*demotion*/ false);
        }
    }

    plan.verticesAfter = live;

    // Only reachable with a budget below one chunk's coarsest block, i.e. a
    // configuration no slider can reach. Reported rather than looped on: the
    // caller's response is to log and carry on with an empty cache, not to try
    // harder.
    plan.withinBudget = (live <= rings.budgetVertices);
    return plan;
}

} // namespace compute::memory
