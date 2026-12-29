#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"
#include "scene/components.h"

namespace renderer {
    class GeometryPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> classicPSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> bindlessPSO;

        Microsoft::WRL::ComPtr<ID3D12PipelineState> classicWireframePSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> bindlessWireframePSO;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> clearOwnerDepth;

        ID3D12RootSignature* rootSignature = nullptr;

    public:
        GeometryPass() : iRenderPass("GeometryPass") {}

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override;
    };
}
