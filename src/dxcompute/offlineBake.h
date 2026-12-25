#pragma once
#include "core/asyncProgress.h"
#include "compute/svo/voxelizeFootprint.h"
#include "dxcompute/density.h"
#include <atomic>

namespace dxcompute {
    // All inputs are snapshots. The worker has no route to a render ledger,
    // command list, mutable scene or authoring transaction.
    struct BakeInput {
        compute::svo::CsgTree tree;
        compute::svo::SvoWorldConfig world;
        compute::svo::VoxelizeFootprint footprint;
        core::ProceduralLayerComponent blend;
        compute::svo::VoxelStorageMode storage = compute::svo::VoxelStorageMode::Raw;
        uint64_t source = 0, target = 0, signature = 0;
        bool capture(const entt::registry& scene, uint64_t layer);
        bool matches(const entt::registry& scene) const;
    };

    std::shared_ptr<LayerAsset> bakeLayer(ID3D12Device* device, BakeInput input,
        const std::atomic<bool>& cancel, core::AsyncProgress& progress);
}
