#pragma once
#include "compute/svo/voxelDataProvider.h"
#include <entt/fwd.hpp>
#include <functional>

struct ID3D12Device;
namespace compute::svo { class CsgTree; }

namespace dxcompute {
    // Capture on the scene thread. Run on a single authoring worker.
    // Caller keeps the scene provider alive and checks its generation
    // when accepting the ray hit or committing a stroke.
    using TerrainSampler = std::function<bool(compute::svo::VoxelChunkKey, uint8_t*)>;
    TerrainSampler captureSampler(ID3D12Device*, const entt::registry&,
                                  compute::svo::VoxelDataProvider*, bool includeTerrain = true,
                                  bool includeProcedural = true, const compute::svo::CsgTree* bakeTree = nullptr);
}
