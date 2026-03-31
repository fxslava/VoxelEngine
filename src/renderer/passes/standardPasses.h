#pragma once
#include "renderer/passes/iRenderPass.h"
#include "core/components.h"

namespace renderer {
    class ComputeTessellationPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> computeTessPSO;
        ID3D12RootSignature* globalRootSignature = nullptr;
    public:
        ComputeTessellationPass() : iRenderPass("ComputeTessellation") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, shaderCache* shaders) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { computeTessPSO.Reset(); }
    };

    class OutputPass : public iRenderPass {
    public:
        OutputPass() : iRenderPass("OutputPass") {}
        void initialize(graphicsDevice*, ID3D12RootSignature*, shaderCache*) override {}
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override {}
    };
}