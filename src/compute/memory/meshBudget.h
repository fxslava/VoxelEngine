#pragma once

#include "compute/svo/svoManager.h"

#include <cstdint>
#include <vector>

namespace compute::memory {
    // CAPACITY, AND NOTHING ELSE. There used to be a ring table here -- one outer distance
    // per cascade, copied from the engine's own bands -- and a pass that dropped any run
    // whose unit had fallen outside its cascade's ring. That was the treadmill: a chunk the
    // bands still wanted at L1 was published, demoted, re-requested and re-baked while the
    // pool it lived in was nowhere near full. The bands decide what is REQUESTED; only
    // running out of room decides what is DELETED, and this struct is the whole of that
    // decision.
    struct MeshBudgetCeiling {
        // Zero means unlimited, which is what a caller with no pool yet reports.
        uint64_t budgetVertices = 0;
        bool adaptive = false;
    };

    struct MeshBudgetCandidate {
        uint32_t macroIdx = 0;

        // Tiebreak only, and only once the pool is genuinely over its ceiling. Nothing is
        // released on account of this number alone.
        float distance = 0.0f;

        // WHEN THIS RECORD LAST CONTRIBUTED TO A DRAWN FRAME, in MeshResolution's own draw
        // epochs. This is the LRU key: the coldest records are swept first. Left at zero, a
        // record reads as never drawn and is swept before anything that has been -- the
        // safe direction for a caller that has not filled it in, because a record that has
        // never been drawn is the one nobody is looking at.
        uint64_t lastUsedTick = 0;

        uint32_t lodVertices[svo::SVO_MAX_LODS] = {};

        bool visible = false;
        // Anchor-local cascade masks. A measured empty or stale ancestor
        // is deliberately not a replacement for a visible run.
        uint16_t demanded = 0, covered = 0;
        uint16_t selectedMask = 0;
        uint64_t selectedAt[svo::SVO_MAX_LODS]{};
        bool perRun = false;
    };

    struct MeshBudgetDrop {
        uint32_t macroIdx = 0;
        uint32_t lod      = 0;

        bool evictsChunk = false;
    };

    struct MeshBudgetPlan {
        std::vector<MeshBudgetDrop> drops;

        uint64_t verticesBefore = 0;
        uint64_t verticesFreed  = 0;

        uint64_t verticesAfter = 0;

        uint32_t evictions = 0;

        uint32_t invisibleEvictions = 0;
        uint32_t visibleEvictions   = 0;

        bool withinBudget = true;
    };

    // Releases nothing at all while the pool is inside its ceiling, whatever the camera is
    // doing. Over the ceiling, it sweeps coldest-first and finest-cascade-first until the
    // ceiling is met, reaching into the visible set at a cascade only once the invisible
    // population at that cascade is exhausted.
    MeshBudgetPlan planMeshBudget(const std::vector<MeshBudgetCandidate>& candidates,
                                  const MeshBudgetCeiling& ceiling);

}
