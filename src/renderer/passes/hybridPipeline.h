#pragma once
#include "renderer/passes/iRenderPipeline.h"
#include "renderer/passes/debugViewPass.h"
#include "renderer/passes/geometryPass.h"
#include "renderer/passes/standardPasses.h"
#include "renderer/passes/indirectVoxelPass.h"
#include "renderer/passes/pageIdFeedbackPass.h"
#include "renderer/passes/gridPass.h"

namespace renderer {

    // ==========================================================================
    // HYBRID PIPELINE
    //
    // The deferred composition, and the only one. Both applications run it: the
    // game presents it to the swap chain, the editor hands it to the Viewport
    // panel as a texture, and that difference is the single constructor argument
    // below rather than a second copy of the list.
    //
    // WHY THIS IS ONE TYPE AND NOT TWO
    //
    // It was two. EditorPipeline lived on the editor side and repeated this list
    // pass for pass, on the argument that no engine target may include an editor
    // header and the runtime has no business knowing the editor's composition
    // exists. The first half of that is a real constraint; the second half does
    // not follow from it, and the copy cost what a copy always costs -- the
    // debug view pass was added to one of them a week before the other, and for
    // that week the viewport's G-buffer modes resolved to black while the game's
    // worked.
    //
    // Nothing about parameterising it crosses the wall. OutputTarget is an
    // engine enum declared next to the pass that reads it; "where does the final
    // image go" is a rendering question that a renderer is entitled to be asked.
    // What would cross the wall is this file knowing what a Viewport panel is,
    // and it does not.
    //
    // So a pass added here is now in both applications by construction, which is
    // the property the duplicate could never have.
    // ==========================================================================
    class HybridPipeline : public iRenderPipeline {
    public:
        /// Defaults to the swap chain, so the game's composition root is
        /// unchanged and the offscreen case has to be asked for explicitly.
        explicit HybridPipeline(OutputTarget target = OutputTarget::SwapChain)
            : outputTarget(target) {}

        void buildPipeline(compute::render::VoxelRenderManager* vManager) override {
            passes.push_back(std::make_unique<ComputeTessellationPass>());
            passes.push_back(std::make_unique<GeometryPass>());

            // A null manager leaves the pass permanently disabled (isEnabled()
            // tests it), which is the correct behaviour on a machine with no
            // CUDA -- and is how the editor draws on one.
            passes.push_back(std::make_unique<IndirectVoxelPass>(vManager));

            // Immediately after the last pass that writes the G-buffer, because
            // that is what it reads: which macro-chunks contributed a pixel this
            // frame. It has to be before the lighting resolve only in the weak
            // sense that GBuffer_WorldPos is still in a state the graph will
            // transition for a compute read -- but putting it here also keeps it
            // adjacent to the voxel draw it is asking about, which is where a
            // reader will look for it. Disabled unless a pager is listening.
            passes.push_back(std::make_unique<PageIdFeedbackPass>(vManager));

            // Exactly one of these two resolves SceneColor on any given frame:
            // the lighting pass normally, the debug view for the G-buffer
            // modes. Both are listed and each one's isEnabled() excludes the
            // other, so the choice is made per frame without rebuilding the
            // pipeline. Both sit here, immediately after the geometry passes
            // that fill the G-buffer they read.
            passes.push_back(std::make_unique<LightingPass>());
            // The manager, for the PageId view mode only -- see DebugViewPass's
            // voxelManager member. Null in a build with no voxel world, which
            // simply makes that one mode draw its "nothing to show" colour.
            passes.push_back(std::make_unique<DebugViewPass>(vManager));
            // After the lighting resolve (SceneColor has to exist) and before the
            // transparent pass, so particles composite over the grid.
            passes.push_back(std::make_unique<GridPass>());
            passes.push_back(std::make_unique<TransparentPass>());
            passes.push_back(std::make_unique<TAAPass>());

            passes.push_back(std::make_unique<OutputPass>(outputTarget));
        }

    private:
        OutputTarget outputTarget = OutputTarget::SwapChain;
    };
}
