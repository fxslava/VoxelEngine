#pragma once

#include "physics/voxelCollisionBridge.h"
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
        uint32_t contactLod = 4; // 4 = baseline. 2 and 3 opt in to fine contacts.
        double contactRadius = 16;
        size_t maxPages = 512;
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

    uint32_t terrainDemandLod(double distance);
    bool terrainPageBounds(const DemandGrid& grid, ChunkKey key, Double3& low, Double3& high);

    // Independent sparse leaves, nearest sweeps first. Exhaustion leaves unknown
    // regions, which must be guarded by the caller until coverage is installed.
    TerrainDemand planTerrainDemand(const DemandGrid& grid, const std::vector<DemandBody>& bodies,
                                   const DemandPolicy& policy = {});
}
