#include "compute/memory/meshBudget.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace compute::memory {

namespace {

    /// Working state for one chunk while the plan is being built. `remaining`
    /// starts as the candidate's blocks and is cleared as drops are emitted, so
    /// the two passes cannot both charge for the same block -- which is the bug
    /// that makes a governor free half of what it thinks it has and then loop.
    struct Working {
        uint32_t macroIdx = 0;
        float    distance = 0.0f;
        bool     visible  = false;
        uint16_t drawable = 0;
        uint32_t remaining[svo::SVO_MAX_LODS] = {};

        uint32_t liveBlocks() const {
            uint32_t count = 0;
            for (const uint32_t vertices : remaining) if (vertices != 0) ++count;
            return count;
        }

        /// The blocks this chunk could actually issue. What demotion must not
        /// take the last of -- see MeshBudgetCandidate::drawableMask.
        uint32_t drawableBlocks() const {
            uint32_t count = 0;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (remaining[lod] != 0 && (drawable & (1u << lod))) ++count;
            }
            return count;
        }
    };

} // namespace

MeshBudgetRings makeCascadeRings(float lod0Max, float lod1Max, uint64_t budgetVertices) {
    MeshBudgetRings rings;
    rings.budgetVertices = budgetVertices;

    rings.lodMaxDistance[0] = lod0Max;
    if (svo::SVO_MAX_LODS > 1) rings.lodMaxDistance[1] = std::max(lod1Max, lod0Max);

    for (uint32_t lod = 2; lod < svo::SVO_MAX_LODS; ++lod) {
        rings.lodMaxDistance[lod] = rings.lodMaxDistance[lod - 1] * 2.0f;
    }

    // The coarsest cascade is the fallback and has no outer ring. Its entry is
    // never consulted by finestPermittedLod(), which stops one short; it is set
    // beyond anything a world can produce so that a reader who does look at it
    // reads "never dropped" rather than a number that looks like a limit.
    if (svo::SVO_MAX_LODS > 0) {
        rings.lodMaxDistance[svo::SVO_MAX_LODS - 1] = std::numeric_limits<float>::max();
    }
    return rings;
}

uint32_t finestPermittedLod(float distance, const MeshBudgetRings& rings) {
    // A non-finite distance means a chunk whose position is garbage. Treated as
    // infinitely far rather than as zero: the failure mode of "too coarse" is a
    // blurry chunk, and of "too fine" is a pool that never converges. This is
    // the ONE case that returns SVO_MAX_LODS, i.e. "keep nothing".
    if (!std::isfinite(distance)) return svo::SVO_MAX_LODS;

    // The last cascade is deliberately not tested. It is the world's fallback:
    // a chunk past every ring keeps it, because the alternative to a 500-vertex
    // block out there is a hole in the horizon. What lies past it is the
    // streaming radius's business, and whether the density behind it is still
    // paged in is not a question the mesh budget can answer.
    for (uint32_t lod = 0; lod + 1 < svo::SVO_MAX_LODS; ++lod) {
        if (distance <= rings.lodMaxDistance[lod]) return lod;
    }

    return svo::SVO_MAX_LODS - 1;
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
        entry.visible  = candidate.visible;
        entry.drawable = candidate.drawableMask;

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

        if (demotion) {
            ++plan.demotions;
        } else {
            ++plan.evictions;
            if (chunk.visible) ++plan.visibleEvictions;
            else               ++plan.invisibleEvictions;
        }
    };

    // ------------------------------------------------------------------------
    // STAGE 1 -- the rings. Unconditional, and independent of the budget.
    //
    // A chunk past lodMaxDistance[0] surrenders its LOD0 block whether or not
    // there is room for it, because the vertices buy nothing at that distance.
    // Running this before the ceiling is what keeps stage 2 from evicting whole
    // chunks that would have fitted once they were coarsened.
    // ------------------------------------------------------------------------
    for (Working& chunk : working) {
        const uint32_t finest = finestPermittedLod(chunk.distance, rings);

        for (uint32_t lod = 0; lod < finest && lod < svo::SVO_MAX_LODS; ++lod) {
            // ⚠️ NEVER THE LAST BLOCK. Demotion is a QUALITY policy and its
            // stated invariant is that it cannot produce a hole -- only the
            // ceiling below is allowed to evict, and only after the rings have
            // shrunk everything they can.
            //
            // The guard was implicit while there were three cascades: the
            // deepest ring could demand at most cascade 2, and a chunk holding
            // any blocks at all held that one. With eleven, a chunk 5,000 units
            // away is permitted cascade 5 and typically holds nothing past
            // cascade 2 -- the region out there is drawn from its GROUP's block,
            // which belongs to the group's anchor chunk and not to this one. So
            // the loop would walk straight past every block the chunk owns and
            // evict it outright, in the stage that is documented never to.
            //
            // Stopping one short leaves the chunk drawn at the coarsest cascade
            // it actually has, which is exactly the pre-deep-chain behaviour and
            // is the direction that keeps a horizon rather than a hole.
            // DRAWABLE, not merely live. A chunk left holding only blocks
            // that belong to its group's anchor draws nothing at all, which is
            // the hole this stage is documented never to produce.
            if (chunk.drawableBlocks() <= 1) break;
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
    // STAGE 2 -- THE VISIBILITY HIERARCHY.
    //
    // Rule A: a chunk absent from this frame's PageID request buffer is
    // INVISIBLE. Rule B: invisible chunks are surrendered before any visible one
    // is touched. Rule C: within the invisible population the order is strictly
    // by resolution -- every invisible LOD0 block goes before any invisible LOD1
    // block, and so on out to the coarsest cascade.
    //
    // The LOD loop is the OUTER one, which is what makes Rule C a rule rather
    // than a preference: iterating chunks outermost would take one chunk's whole
    // chain before touching the next chunk's LOD0, which is furthest-first
    // eviction wearing a hierarchy's clothes.
    //
    // Within one (visibility, cascade) bucket the order is still furthest-first,
    // from the sort above. That is a tie-break and not a fourth rule: it decides
    // only which of two equally-eligible blocks goes first.
    //
    // ⚠️ AND THE LOOP RUNS TO SVO_MAX_LODS, NOT TO 2. The stages this replaced
    // surrendered LOD0 and LOD1 by name and then went straight to evicting whole
    // chunks -- so on an eleven-deep chain every block from LOD2 outward was
    // skipped by the cheap pass and could only be freed by the pass that makes
    // holes. Same family of bug as a log line that sums three cascades.
    // ------------------------------------------------------------------------
    // ══ HARD LOD PRIORITY: THE CASCADE IS THE OUTER KEY ═════════════════════
    //
    // Every run at cascade l is surrendered -- invisible first, then visible --
    // before a single run at l+1 is considered. Coverage is not merely preferred
    // over detail, it is IMMUNE while any detail remains, because the two fail in
    // different currencies: losing a LOD0 run is one blurry close-up that a
    // coarser cascade still covers, losing a LOD1 group run is a hole under every
    // chunk of that group at once.
    //
    // ⚠️ RULE A IS THE INNER KEY, NOT THE OUTER ONE, AND THAT INVERSION IS THE
    // BUG THIS REPLACES. A visibility-major sweep surrenders an INVISIBLE LOD1
    // group run before it touches VISIBLE LOD0 detail -- measured on Big.scene at
    // an 85% ceiling: 767 LOD0 runs taken AND 25 LOD1 group runs with detail
    // still resident. test_mesh_eviction_governor.cpp pins the ordering; the
    // visible/invisible split inside a cascade is still RULE A and still first.
    const auto sweepCascade = [&](uint32_t lod) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool visible = (pass != 0);
            for (Working& chunk : working) {
                if (live <= rings.budgetVertices) return;
                if (chunk.visible != visible) continue;
                release(chunk, lod, /*demotion*/ false);
            }
        }
    };

    for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
        if (live <= rings.budgetVertices) break;
        sweepCascade(lod);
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
