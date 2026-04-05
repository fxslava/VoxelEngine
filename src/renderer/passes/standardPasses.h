#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"
#include "scene/components.h"

namespace renderer {
    class ComputeTessellationPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> computeTessPSO;
        ID3D12RootSignature* globalRootSignature = nullptr;
    public:
        ComputeTessellationPass() : iRenderPass("ComputeTessellation") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { computeTessPSO.Reset(); }
    };

    class LightingPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;
        rhi::bindlessIndex pointLightsSrv;
    public:
        LightingPass() : iRenderPass("LightingPass") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { pso.Reset(); }
    };

    class TransparentPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;

    public:
        TransparentPass() : iRenderPass("TransparentPass") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { pso.Reset(); }
    };

    class TAAPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;
    public:
        TAAPass() : iRenderPass("TAAPass") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override {}
        bool isEnabled() const override;
    };

    class OutputPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;
    public:
        OutputPass() : iRenderPass("OutputPass") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override {}
    };
}