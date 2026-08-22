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

MeshBudgetRings makeCascadeRings(float lod0Max, float lod1Max, uint64_t budgetVertices) {
    MeshBudgetRings rings;
    rings.budgetVertices = budgetVertices;

    rings.lodMaxDistance[0] = lod0Max;
    if (svo::SVO_MAX_LODS > 1) rings.lodMaxDistance[1] = std::max(lod1Max, lod0Max);

    for (uint32_t lod = 2; lod < svo::SVO_MAX_LODS; ++lod) {
        rings.lodMaxDistance[lod] = rings.lodMaxDistance[lod - 1] * 2.0f;
    }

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
            entry.remaining[lod] = candidate.lodVertices[lod];
            plan.verticesBefore += candidate.lodVertices[lod];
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

    for (Working& chunk : working) {
        const uint32_t finest = finestPermittedLod(chunk.distance, rings);

        for (uint32_t lod = 0; lod < finest && lod < svo::SVO_MAX_LODS; ++lod) {
            if (chunk.drawableBlocks() <= 1) break;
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
