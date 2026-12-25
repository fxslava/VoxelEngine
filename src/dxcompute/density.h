#pragma once

#include "compute/svo/csgTree.h"
#include "dxcompute/rawLayer.h"
#include <d3d12.h>
#include <wrl/client.h>

namespace dxcompute {
    class Density {
    public:
        void initialize(ID3D12Device* device, const std::filesystem::path& scene);

        // The frame owner has fenced reuse of the upload slot, and transitions
        // density from UAV to the mesher's SRV after this pass.
        void record(ID3D12GraphicsCommandList* list, const std::vector<Page>& batch,
                    unsigned frameIndex, ID3D12Resource* density);

        const compute::svo::SvoWorldConfig& config() const { return config_; }
        const core::GlobalVoxelSettings& settings() const { return settings_; }
        compute::svo::WorldBounds bounds() const { return bounds_; }
        bool occupied(const Page& page) const;

    private:
        entt::registry registry_;
        compute::svo::CsgTree tree_;
        core::GlobalVoxelSettings settings_{};
        compute::svo::SvoWorldConfig config_{};
        compute::svo::WorldBounds live_, bounds_;
        std::vector<std::unique_ptr<RawLayer>> layers_;
        Microsoft::WRL::ComPtr<ID3D12Device> device_;
        Microsoft::WRL::ComPtr<ID3D12RootSignature> root_;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline_;
        Microsoft::WRL::ComPtr<ID3D12Resource> uploads_[3];
    };
}
