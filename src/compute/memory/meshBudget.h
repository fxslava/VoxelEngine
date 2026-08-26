#pragma once

#include "compute/svo/svoManager.h"

#include <cstdint>
#include <vector>

namespace compute::memory {
    struct MeshBudgetRings {
        float lodMaxDistance[svo::SVO_MAX_LODS] = {};

        uint64_t budgetVertices = 0;
    };

    // Built from the ENGINE'S OWN BANDS, all eleven of them. It used to take two
    // distances and synthesise the rest by doubling, which agrees with the real bands only
    // as long as the config happens to double -- a second way for the governor and the
    // traversal to disagree about the same volume.
    MeshBudgetRings makeCascadeRings(const float* lodMaxDist, uint64_t budgetVertices);

    struct MeshBudgetCandidate {
        uint32_t macroIdx = 0;

        // Ordering only: which records are swept first when the pool is over budget.
        float distance = 0.0f;

        // THE DISTANCE THE BANDS WOULD MEASURE, per cascade: from the camera to the centre
        // of the UNIT this record holds a run for at that cascade. A unit at L spans 2^L
        // chunks, so its centre is 2^L * 16 voxels past its anchor -- and a governor that
        // measured every cascade from the anchor chunk centre (the L0 answer) judged a
        // coarse unit by a point up to hundreds of voxels off its middle.
        //
        // Left at zero, every cascade reads as maximally close and nothing is demoted,
        // which is the safe direction for a caller that has not filled it in.
        float lodDistance[svo::SVO_MAX_LODS] = {};

        uint32_t lodVertices[svo::SVO_MAX_LODS] = {};

        bool visible = false;

        uint16_t drawableMask = static_cast<uint16_t>((1u << svo::SVO_MAX_LODS) - 1u);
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

        uint32_t demotions = 0;
        uint32_t evictions = 0;

        uint32_t invisibleEvictions = 0;
        uint32_t visibleEvictions   = 0;

        bool withinBudget = true;
    };

    MeshBudgetPlan planMeshBudget(const std::vector<MeshBudgetCandidate>& candidates,
                                  const MeshBudgetRings& rings);

    // The finest cascade a volume at this distance may keep. planMeshBudget no longer
    // calls it -- it asks each cascade about its OWN distance, which is the same rule
    // stated per cascade -- but the two must keep agreeing, and this is where that rule is
    // written down and asserted.
    uint32_t finestPermittedLod(float distance, const MeshBudgetRings& rings);

}
