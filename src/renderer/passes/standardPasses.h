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

        /// Off for the G-buffer debug modes: DebugViewPass writes SceneColor in
        /// those, and running both would just have one overwrite the other.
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

        /// Off for the G-buffer debug modes, for the same reason GridPass is:
        /// additive particles blended into a buffer that holds raw normals or
        /// roughness would corrupt the channel being inspected.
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

        /// Off for the G-buffer debug modes as well as when the user disables
        /// it. Those modes want the raw channel, and resolving one against a
        /// history accumulated from lit frames would smear it.
        bool isEnabled(const RenderContext& ctx) const override;
    };

    // Where the tonemapped image ends up, and therefore what has to happen to it
    // afterwards.
    //
    //   SwapChain  -- the shipping runtime. Tonemap into the back buffer, draw
    //                 the UI over it, and leave it in PRESENT.
    //   Offscreen  -- a host application that composes its own frame. Tonemap and
    //                 stop, leaving the target in PIXEL_SHADER_RESOURCE so it can
    //                 be sampled. The editor uses this to put the runtime's own
    //                 image inside its Viewport panel; drawing ImGui here would
    //                 paint the editor's entire UI into that panel, and setting
    //                 PRESENT would name a resource that is not a back buffer.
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