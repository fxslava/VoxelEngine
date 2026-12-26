#include "compute/memory/meshBudget.h"

#include <algorithm>

namespace compute::memory {
namespace {
    struct Working {
        uint32_t macroIdx = 0;
        float    distance = 0.0f;
        uint64_t lastUsed = 0;
        bool     visible  = false;
        uint16_t demanded = 0, covered = 0;
        uint32_t remaining[svo::SVO_MAX_LODS] = {};

        uint32_t liveBlocks() const {
            uint32_t count = 0;
            for (const uint32_t vertices : remaining) if (vertices != 0) ++count;
            return count;
        }
    };

}

MeshBudgetPlan planMeshBudget(const std::vector<MeshBudgetCandidate>& candidates,
                              const MeshBudgetCeiling& ceiling) {
    MeshBudgetPlan plan;

    std::vector<Working> working;
    working.reserve(candidates.size());

    for (const MeshBudgetCandidate& candidate : candidates) {
        Working entry;
        entry.macroIdx = candidate.macroIdx;
        entry.distance = candidate.distance;
        entry.lastUsed = candidate.lastUsedTick;
        entry.visible  = candidate.visible;
        entry.demanded = candidate.demanded;
        entry.covered = candidate.covered;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            entry.remaining[lod] = candidate.lodVertices[lod];
            plan.verticesBefore += candidate.lodVertices[lod];
        }

        if (entry.liveBlocks() != 0) working.push_back(entry);
    }

    uint64_t live = plan.verticesBefore;

    // THE ONLY EXIT THAT MATTERS. Inside the ceiling nothing is released -- not a run whose
    // unit has drifted behind the bands, not a run the camera has turned its back on. This
    // early return is the architectural ruling, written where it cannot be argued with: a
    // record that is not costing room is not a candidate for anything.
    const bool unlimited = (ceiling.budgetVertices == 0);
    if (unlimited || live <= ceiling.budgetVertices) {
        plan.verticesAfter = live;
        plan.withinBudget  = true;
        return plan;
    }

    // LEAST RECENTLY DRAWN FIRST. `lastUsedTick` is stamped by the draw walk, so the head
    // of this order is whatever has been off the screen longest; distance only separates
    // records that were last drawn on the same frame, and macroIdx makes the order total so
    // two runs of the same input plan the same drops.
    std::sort(working.begin(), working.end(), [](const Working& a, const Working& b) {
        if (a.lastUsed != b.lastUsed) return a.lastUsed < b.lastUsed;
        if (a.distance != b.distance) return a.distance > b.distance;
        return a.macroIdx < b.macroIdx;
    });

    const auto release = [&](Working& chunk, uint32_t lod) {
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

        ++plan.evictions;
        if (chunk.visible) ++plan.visibleEvictions;
        else               ++plan.invisibleEvictions;
    };

    const auto sweepCascade = [&](uint32_t lod) {
        if (ceiling.adaptive) {
            // A raw PageID may name a requested child whose drawn parent
            // received no ID. Respect the complete camera dependency set.
            // Fine-first means a valid coarser run survives this sweep.
            const auto tier = [lod](const Working& c) {
                if (!(c.demanded & (1u<<lod))) return 0;
                return (c.covered & (1u<<lod)) ? 1 : 2;
            };
            std::sort(working.begin(),working.end(),[&](const Working& a,const Working& b) {
                if (tier(a)!=tier(b)) return tier(a)<tier(b);
                if (a.visible!=b.visible) return !a.visible;
                if (a.lastUsed!=b.lastUsed) return a.lastUsed<b.lastUsed;
                // Within one cascade focal length, pitch and vertex stride
                // cancel. Maximise reclaimed bytes / projected voxel error.
                const float floor = float(16u<<lod);
                const auto va = std::max(floor,a.distance)*a.remaining[lod];
                const auto vb = std::max(floor,b.distance)*b.remaining[lod];
                return va!=vb ? va>vb : a.macroIdx<b.macroIdx;
            });
            for (auto& chunk : working) {
                if (live <= ceiling.budgetVertices) return;
                // This is a soft headroom target inside a fixed-size pool.
                // A failed target is preferable to discarding the last cover.
                if (tier(chunk)<2) release(chunk,lod);
            }
            return;
        }
        for (int pass = 0; pass < 2; ++pass) {
            const bool visible = (pass != 0);
            for (Working& chunk : working) {
                if (live <= ceiling.budgetVertices) return;
                if (chunk.visible != visible) continue;
                release(chunk, lod);
            }
        }
    };

    // Finest cascade first, across every chunk, before any coarser one is touched: an L0
    // block nobody can see is 7,700 vertices, and the coarse block under it is the thing
    // that keeps the horizon drawn while the finer one is re-baked.
    for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
        if (live <= ceiling.budgetVertices) break;
        sweepCascade(lod);
    }

    plan.verticesAfter = live;

    plan.withinBudget = (live <= ceiling.budgetVertices);
    return plan;
}

}
