#pragma once
#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"
#include "compute/svo/voxelRenderManager.h"

namespace renderer {

    // ==========================================================================
    // G-BUFFER DEBUG VIEW
    //
    // Writes SceneColor from a single G-buffer channel instead of shading it.
    // This is the pass behind the viewport's Albedo, Normals, Roughness,
    // Metallic and Depth view modes.
    //
    // It stands in for LightingPass rather than running alongside it. Both
    // create and write the texture named "SceneColor", so only one of the two
    // may be in the graph on any given frame -- isEnabled() on each is what
    // guarantees that, and the two predicates are exact complements over
    // isGBufferDebugMode(). Everything downstream is unchanged and unaware:
    // the tonemap reads SceneColor exactly as it always does, which is what
    // lets a debug view still land in the Viewport panel.
    //
    // The passes that would otherwise composite *into* SceneColor -- the grid
    // and the transparents -- switch themselves off for these modes too, since
    // blending editor furniture into a buffer holding raw normals would corrupt
    // the channel being inspected. TAA likewise: resolving a raw channel
    // against a history of lit frames would smear it.
    // ==========================================================================
    class DebugViewPass : public iRenderPass {
    private:
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        ID3D12RootSignature* globalRootSignature = nullptr;

        /// Optional, and only for the PageId mode. Needed because the buffer
        /// that mode reads is created by PageIdFeedbackPass, which does not run
        /// unconditionally -- and renderGraph::getBuffer() THROWS on a name no
        /// pass declared. So the condition has to be asked before the resource
        /// is requested, and the only thing that knows it is the voxel manager.
        compute::render::VoxelRenderManager* voxelManager = nullptr;

    public:
        explicit DebugViewPass(compute::render::VoxelRenderManager* vManager = nullptr)
            : iRenderPass("DebugViewPass"), voxelManager(vManager) {}

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override { pso.Reset(); }

        /// The exact complement of LightingPass::isEnabled().
        bool isEnabled(const RenderContext& ctx) const override;
    };
}
