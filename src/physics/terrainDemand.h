#pragma once

#include "physics/voxelCollisionBridge.h"
#include <array>
#include <vector>

namespace physics {
    struct DemandGrid {
        Double3 low, high; // authored bounds, metres
        double pitch = 0; // L0 cubic sample step
    };

    struct DemandBody {
        Double3 centre, velocity, halfExtent; // world AABB, velocity in m/s
    };

    struct DemandPolicy {
        double readySeconds = 0.1; // caller supplies measured end-to-end delay
        double marginSeconds = 0.05;
        double reach = 1600;
        bool nested = true; // false selects the L4 through L10 baseline
        std::array<double, 4> radii{5, 10, 20, 40}; // inclusive L0..3 distances in metres
        size_t maxPages = 512;
        // Exact candidate keys that need one further split for topology.
        // At most 512 hints. Ignored in baseline mode and outside the plan.
        std::vector<ChunkKey> refine;
        // A nonzero prediction radius selects fixed L0 driving coverage.
        // reach bounds omnidirectional preparation. Only the braking corridor
        // extends beyond it, capped by prediction even for vertical motion.
        double prediction = 0;
        double detail = 16;
    };

    struct DemandPage {
        ChunkKey key;
        double distance; // nearest distance to any conservative swept body AABB
    };

    struct TerrainDemand {
        enum class Status { Complete, Exhausted, Invalid };
        Status status = Status::Invalid;
        std::vector<DemandPage> pages;
        size_t nodesTested = 0;
    };

    uint32_t terrainDemandLod(double distance, const DemandPolicy& policy = {});
    bool terrainPageBounds(const DemandGrid& grid, ChunkKey key, Double3& low, Double3& high);

    // Independent sparse leaves, nearest sweeps first. Exhaustion leaves unknown
    // regions, which must be guarded by the caller until coverage is installed.
    TerrainDemand planTerrainDemand(const DemandGrid& grid, const std::vector<DemandBody>& bodies,
                                   const DemandPolicy& policy = {});
}
