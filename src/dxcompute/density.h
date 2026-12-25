#pragma once

#include "compute/svo/csgSpatialIndex.h"
#include "dxcompute/rawLayer.h"
#include <d3d12.h>
#include <wrl/client.h>

namespace dxcompute {
    class Density {
    public:
        void initialize(ID3D12Device* device, const std::filesystem::path& scene);

        // Live editing consumes the editor's registry. Nothing here owns entities,
        // schedules pages or invalidates residency directly.
        static constexpr unsigned MaxPrimitives = 32, MaxNodes = 128;
        static std::string unsupportedReason(const entt::registry& scene);
        void initialize(ID3D12Device* device, const entt::registry& scene);
        compute::svo::WorldBounds refresh(const entt::registry& scene);

        // The caller fences reuse of the upload slot, then orders this UAV
        // before the mesher reads it on the compute queue.
        void record(ID3D12GraphicsCommandList* list, const std::vector<Page>& batch,
                    unsigned frameIndex, ID3D12Resource* density);

        const compute::svo::SvoWorldConfig& config() const { return config_; }
        const core::GlobalVoxelSettings& settings() const { return settings_; }
        compute::svo::WorldBounds bounds() const { return bounds_; }
        bool occupied(const Page& page) const;

    private:
        void createPipeline(ID3D12Device* device, bool editable);
        void rebuildIndex();

        entt::registry registry_;
        compute::svo::CsgTree tree_;
        compute::svo::CsgSpatialIndex spatial_;
        std::string lastError_;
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
