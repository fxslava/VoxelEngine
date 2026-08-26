#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"

namespace renderer {
    // The 3D SVO cursor's wireframe, drawn as real geometry into SceneColor.
    //
    // TWO PIPELINE STATES, ONE SHADER. They differ only in DepthFunc: LESS_EQUAL lets the
    // scene occlude the far edges of the box, ALWAYS paints it over everything. Which one
    // runs is the editor's Depth Test checkbox, and it is a state swap rather than a
    // shader branch because that is the only thing the toggle actually means.
    class CursorBoxPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> depthTestedPso;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> alwaysPso;
        ID3D12RootSignature* globalRootSignature = nullptr;

    public:
        CursorBoxPass() : iRenderPass("CursorBoxPass") {}

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS,
                        rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { depthTestedPso.Reset(); alwaysPso.Reset(); }
        bool isEnabled(const RenderContext& ctx) const override;
    };
}
