#pragma once

#include "compute/svo/svoManager.h"

#include <cstdint>
#include <vector>

namespace compute::memory {
    struct MeshBudgetRings {
        float lodMaxDistance[svo::SVO_MAX_LODS] = {};

        uint64_t budgetVertices = 0;
    };

    MeshBudgetRings makeCascadeRings(float lod0Max, float lod1Max, uint64_t budgetVertices);

    struct MeshBudgetCandidate {
        uint32_t macroIdx = 0;

        float distance = 0.0f;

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

    uint32_t finestPermittedLod(float distance, const MeshBudgetRings& rings);

}
