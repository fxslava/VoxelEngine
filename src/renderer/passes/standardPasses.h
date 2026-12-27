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

    class MaterialPass;
    class LightingPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;
        rhi::bindlessIndex pointLightsSrv;
        std::shared_ptr<MaterialPass> terrain;
    public:
        std::shared_ptr<class TerrainLighting> lighting;
        LightingPass() : iRenderPass("LightingPass") {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { pso.Reset(); terrain.reset(); }

        bool isEnabled(const RenderContext& ctx) const override;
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

        bool isEnabled(const RenderContext& ctx) const override;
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

        bool isEnabled(const RenderContext& ctx) const override;
    };

    enum class OutputTarget {
        SwapChain,
        Offscreen
    };

    class OutputPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;
        OutputTarget outputTarget = OutputTarget::SwapChain;
    public:
        explicit OutputPass(OutputTarget target = OutputTarget::SwapChain)
            : iRenderPass("OutputPass"), outputTarget(target) {}
        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override {}
    };
}
