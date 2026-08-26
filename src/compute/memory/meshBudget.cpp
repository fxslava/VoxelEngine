#include "compute/memory/meshBudget.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace compute::memory {
namespace {
    struct Working {
        uint32_t macroIdx = 0;
        float    distance = 0.0f;
        bool     visible  = false;
        uint16_t drawable = 0;
        uint32_t remaining[svo::SVO_MAX_LODS] = {};

        // Per cascade, to the centre of the unit that cascade's run covers.
        float lodDistance[svo::SVO_MAX_LODS] = {};

        uint32_t liveBlocks() const {
            uint32_t count = 0;
            for (const uint32_t vertices : remaining) if (vertices != 0) ++count;
            return count;
        }

        uint32_t drawableBlocks() const {
            uint32_t count = 0;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (remaining[lod] != 0 && (drawable & (1u << lod))) ++count;
            }
            return count;
        }
    };

}

MeshBudgetRings makeCascadeRings(const float* lodMaxDist, uint64_t budgetVertices) {
    MeshBudgetRings rings;
    rings.budgetVertices = budgetVertices;

    if (lodMaxDist == nullptr) return rings;

    // Copied, not derived. These are the same numbers desiredLodFor() compares against, so
    // the governor and the traversal now answer "which cascade belongs at this distance"
    // from one table instead of two.
    float previous = 0.0f;
    for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
        // Monotonic by construction: a band that went backwards would make a coarser
        // cascade the finest permitted somewhere, and finestPermittedLod would answer with
        // whichever ring it met first.
        previous = std::max(lodMaxDist[lod], previous);
        rings.lodMaxDistance[lod] = previous;
    }

    // The last cascade is the far field and has no outer edge; a finite one there means a
    // volume beyond it is permitted NO cascade at all.
    if (svo::SVO_MAX_LODS > 0) {
        rings.lodMaxDistance[svo::SVO_MAX_LODS - 1] = std::numeric_limits<float>::max();
    }
    return rings;
}

uint32_t finestPermittedLod(float distance, const MeshBudgetRings& rings) {
    if (!std::isfinite(distance)) return svo::SVO_MAX_LODS;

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
            entry.remaining[lod]    = candidate.lodVertices[lod];
            entry.lodDistance[lod]  = candidate.lodDistance[lod];
            plan.verticesBefore    += candidate.lodVertices[lod];
        }

        if (entry.liveBlocks() != 0) working.push_back(entry);
    }

    std::sort(working.begin(), working.end(), [](const Working& a, const Working& b) {
        if (a.distance != b.distance) return a.distance > b.distance;
        return a.macroIdx < b.macroIdx;
    });

    uint64_t live = plan.verticesBefore;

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

    // DEMOTION, cascade by cascade, each judged at its own unit's centre.
    //
    // The old form asked finestPermittedLod() once per RECORD and dropped everything finer
    // than the answer. That is the same rule -- the rings increase, so a cascade is
    // permitted exactly when its own distance is inside its own ring -- but it fed one
    // distance to eleven questions, and that distance was the L0 one.
    for (Working& chunk : working) {
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (chunk.remaining[lod] == 0) continue;
            if (chunk.drawableBlocks() <= 1) break;

            const float distance = chunk.lodDistance[lod];
            if (!std::isfinite(distance)) continue;
            if (distance <= rings.lodMaxDistance[lod]) continue;

            release(chunk, lod,  true);
        }
    }

    const bool unlimited = (rings.budgetVertices == 0);
    if (unlimited || live <= rings.budgetVertices) {
        plan.verticesAfter = live;
        plan.withinBudget  = true;
        return plan;
    }

    const auto sweepCascade = [&](uint32_t lod) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool visible = (pass != 0);
            for (Working& chunk : working) {
                if (live <= rings.budgetVertices) return;
                if (chunk.visible != visible) continue;
                release(chunk, lod,  false);
            }
        }
    };

    for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
        if (live <= rings.budgetVertices) break;
        sweepCascade(lod);
    }

    plan.verticesAfter = live;

    plan.withinBudget = (live <= rings.budgetVertices);
    return plan;
}

}
