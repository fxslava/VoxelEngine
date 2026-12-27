#pragma once
#include "compute/svo/voxelDataProvider.h"
#include <entt/fwd.hpp>
#include <functional>
#include <memory>

struct ID3D12Device;
namespace compute::svo { class CsgTree; }

namespace dxcompute {
    // One lazily created compute queue per world. Every captured revision
    // still owns its own command recording, fence, upload and readback.
    class SamplerQueue;
    std::shared_ptr<SamplerQueue> makeSamplerQueue();

    // Capture on the scene thread. Run on a single authoring worker.
    // Caller keeps the scene provider alive and checks its generation
    // when accepting the ray hit or committing a stroke.
    using TerrainSampler = std::function<bool(compute::svo::VoxelChunkKey, uint8_t*)>;
    TerrainSampler captureSampler(const std::shared_ptr<SamplerQueue>&, ID3D12Device*, const entt::registry&,
                                  compute::svo::VoxelDataProvider*, bool includeTerrain = true,
                                  bool includeProcedural = true, const compute::svo::CsgTree* bakeTree = nullptr);
    // Standalone tools without an editor world own a private queue.
    inline TerrainSampler captureSampler(ID3D12Device* device, const entt::registry& scene,
                                         compute::svo::VoxelDataProvider* provider, bool terrain = true,
                                         bool procedural = true, const compute::svo::CsgTree* tree = nullptr) {
        return captureSampler(makeSamplerQueue(),device,scene,provider,terrain,procedural,tree);
    }
}
