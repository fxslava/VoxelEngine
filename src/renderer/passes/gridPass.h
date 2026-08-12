#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"

namespace renderer {

    // ==========================================================================
    // EDITOR GRID PASS
    //
    // Sits between the deferred lighting resolve and the transparent pass:
    //
    //   Geometry -> Voxels -> Lighting -> [Grid] -> Transparent -> TAA -> Output
    //
    // That position is what the pass needs, not a preference. It has to be after
    // Lighting because SceneColor does not exist before it, and after the two
    // geometry passes because it depends on a complete MainDepth to be occluded
    // by. Being before Transparent lets particles draw over the grid, which is
    // the correct ordering for an overlay that belongs to the world.
    //
    // One full-screen triangle, no vertex buffer, no index buffer. Occlusion is
    // the hardware depth test against MainDepth -- the shader writes SV_Depth for
    // the plane it hit -- so the pass reads no G-Buffer texture at all.
    // ==========================================================================
    class GridPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;

    public:
        GridPass() : iRenderPass("GridPass") {}

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { pso.Reset(); }
        bool isEnabled(const RenderContext& ctx) const override;
    };
}
