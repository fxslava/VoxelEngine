#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"
#include "scene/components.h"

namespace renderer {
    class GeometryPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> classicPSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> bindlessPSO;

        // The same two pipelines with FillMode WIREFRAME. Built up front rather
        // than on first use: creating a PSO stalls, and the first frame after
        // the user picks Wireframe is exactly the frame that must not hitch.
        // They cost two objects in the cache and nothing at all if unused.
        Microsoft::WRL::ComPtr<ID3D12PipelineState> classicWireframePSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> bindlessWireframePSO;

        ID3D12RootSignature* rootSignature = nullptr;

    public:
        GeometryPass() : iRenderPass("GeometryPass") {}

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override;
    };
}