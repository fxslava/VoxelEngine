#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"
#include "compute/svo/voxelRenderManager.h"

namespace renderer {
    class DebugViewPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;

        compute::render::VoxelRenderManager* voxelManager = nullptr;

    public:
        explicit DebugViewPass(compute::render::VoxelRenderManager* vManager = nullptr)
            : iRenderPass("DebugViewPass"), voxelManager(vManager) {}

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { pso.Reset(); }

        bool isEnabled(const RenderContext& ctx) const override;
    };
}
