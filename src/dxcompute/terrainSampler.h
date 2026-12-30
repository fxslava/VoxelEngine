#pragma once
#include "compute/svo/voxelDataProvider.h"
#include <entt/fwd.hpp>
#include <array>
#include <functional>
#include <memory>

struct ID3D12Device;
struct ID3D12CommandQueue;
namespace compute::svo { class CsgTree; }

namespace dxcompute {
    // One lazily created compute queue per world. Every captured revision
    // still owns its own command recording, fence, upload and readback.
    class SamplerQueue;
    std::shared_ptr<SamplerQueue> makeSamplerQueue();
    // Borrow the underlying compute queue. Caller retains the owner or AddRefs
    // the queue. No allocator, fence or writable buffer is shared.
    ID3D12CommandQueue* submissionQueue(SamplerQueue& owner, ID3D12Device* device);

    // Capture on the scene thread. Run on a single authoring worker.
    // Caller keeps the scene provider alive and checks its generation
    // when accepting the ray hit or committing a stroke.
    using TerrainSampler = std::function<bool(compute::svo::VoxelChunkKey, uint8_t*)>;
    TerrainSampler captureSampler(const std::shared_ptr<SamplerQueue>&, ID3D12Device*, const entt::registry&,
                                  compute::svo::VoxelDataProvider*, bool includeTerrain = true,
                                  bool includeProcedural = true, const compute::svo::CsgTree* bakeTree = nullptr);
    // Contact needs the same positive X, Z and Y owners as the renderer.
    // Keep this separate from TerrainSampler to prevent a 33^3 write to an
    // authoring caller's 32^3 buffer. Capture on the scene thread. Run serially
    // on collision workers while retaining the provider and checking revisions.
    using HaloSampler = std::function<bool(compute::svo::VoxelChunkKey, std::array<uint8_t,33*33*33>&)>;
    HaloSampler captureHaloSampler(const std::shared_ptr<SamplerQueue>&, ID3D12Device*,
                                   const entt::registry&, compute::svo::VoxelDataProvider*,
                                   const compute::svo::CsgTree* model = nullptr);
    using BakeCheck = std::function<bool(compute::svo::VoxelChunkKey,const uint8_t*)>;
    BakeCheck captureBakeCheck(const std::shared_ptr<SamplerQueue>&, ID3D12Device*,
                               const entt::registry&, compute::svo::VoxelDataProvider*,
                               const compute::svo::CsgTree& remaining);
    // Standalone tools without an editor world own a private queue.
    inline TerrainSampler captureSampler(ID3D12Device* device, const entt::registry& scene,
                                         compute::svo::VoxelDataProvider* provider, bool terrain = true,
                                         bool procedural = true, const compute::svo::CsgTree* tree = nullptr) {
        return captureSampler(makeSamplerQueue(),device,scene,provider,terrain,procedural,tree);
    }
}
