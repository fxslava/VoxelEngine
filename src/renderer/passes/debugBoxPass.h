#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"

namespace renderer {
    // BATCHED WORLD-SPACE DEBUG BOXES, for views that need hundreds of them at once.
    //
    // CursorBoxPass and this one share a technique and not a purpose. That one draws ONE
    // box from a constant buffer, which is exactly right for a cursor; this one draws an
    // array, because the thing it exists for -- eleven nested toroidal clip windows and
    // every populated cell inside them -- is only legible when all of it is on screen
    // together. Splitting them keeps the cursor's hot path free of a loop it never needs.
    //
    // FOUR PIPELINE STATES, ONE SHADER: {stroked, filled} x {depth-tested, always}. The
    // depth pair is the editor's Depth Test toggle, and it is a state swap rather than a
    // shader branch because that is the only thing the toggle means. The stroke/fill pair
    // differ in topology and blend, and both read the same box array.
    class DebugBoxPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> wireDepthTestedPso;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> wireAlwaysPso;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> solidDepthTestedPso;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> solidAlwaysPso;
        ID3D12RootSignature* globalRootSignature = nullptr;

    public:
        DebugBoxPass() : iRenderPass("DebugBoxPass") {}

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS,
                        rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override {
            wireDepthTestedPso.Reset();
            wireAlwaysPso.Reset();
            solidDepthTestedPso.Reset();
            solidAlwaysPso.Reset();
        }
        bool isEnabled(const RenderContext& ctx) const override;
    };
}
