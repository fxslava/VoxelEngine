#pragma once

#include "physics/voxelCollisionBridge.h"
#include <array>
#include "compute/svo/terrainAuthoring.h"

namespace compute::svo { class VoxelDataProvider; }

namespace editor {
    // Includes all positive halo owners. Recheck under TerrainStore::holdPublication()
    // before installing the result. The caller also owns scene/grid identity.
    uint64_t collisionRevision(compute::svo::VoxelDataProvider& provider, physics::ChunkKey key);

    // Optional final-density snapshot for live modeling pages. Hold the provider alive for the entire worker call.
    // Returns XZY samples in cascade units. Discard output on failure.
    bool collisionSamples(compute::svo::VoxelDataProvider& provider, physics::ChunkKey key,
                          uint64_t expectedRevision, std::array<uint8_t, 33*33*33>& density,
                          const compute::svo::TerrainSampler& composed = {});

    // Worker-only diagnostic. Child bits are X=1, Y=2, Z=4. False includes
    // inconclusive or unavailable samples and never establishes safe coverage.
    bool collisionTopologyLoss(compute::svo::VoxelDataProvider& provider, physics::ChunkKey key,
                               const std::array<uint8_t, 33*33*33>& density, unsigned childIndex);

    bool collisionTopologyLoss(const std::array<uint8_t, 33*33*33>& parent,
                               const std::array<uint8_t, 33*33*33>& child,
                               unsigned childIndex, float childPitch);
}
