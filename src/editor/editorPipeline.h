#pragma once
#include "renderer/passes/geometryPass.h"
#include "renderer/passes/gridPass.h"
#include "renderer/passes/iRenderPipeline.h"
#include "renderer/passes/indirectVoxelPass.h"
#include "renderer/passes/standardPasses.h"

namespace editor {

    // ==========================================================================
    // EDITOR PIPELINE
    //
    // The runtime's HybridPipeline, pass for pass and in the same order, with one
    // difference: the output goes to the Viewport's offscreen target instead of
    // the swap chain.
    //
    // It is a separate type rather than a flag on HybridPipeline because it lives
    // on the editor side of the dependency wall -- no engine target may include an
    // editor header, and the runtime has no business knowing this composition
    // exists. It owns no passes of its own and no rendering logic: every element
    // below is the engine's, constructed here and nothing more. If a pass is added
    // to HybridPipeline it has to be added here too, and that duplication is the
    // deliberate price of the two applications not sharing a composition root.
    //
    // The consequence worth stating plainly: the editor viewport now draws with
    // the shipping deferred path. The voxel world appears there because
    // IndirectVoxelPass is in this list -- discrete cubes and the Marching Cubes
    // surface both, selected by r_voxelSmoothMesh exactly as in the game -- and
    // not because the editor knows anything about voxels.
    // ==========================================================================
    class EditorPipeline final : public renderer::iRenderPipeline {
    public:
        void buildPipeline(compute::render::VoxelRenderManager* vManager) override {
            passes.push_back(std::make_unique<renderer::ComputeTessellationPass>());
            passes.push_back(std::make_unique<renderer::GeometryPass>());

            // The whole point of the migration. A null manager leaves the pass
            // permanently disabled (isEnabled() tests it), which is the correct
            // behaviour on a machine with no CUDA.
            passes.push_back(std::make_unique<renderer::IndirectVoxelPass>(vManager));

            passes.push_back(std::make_unique<renderer::LightingPass>());
            passes.push_back(std::make_unique<renderer::GridPass>());
            passes.push_back(std::make_unique<renderer::TransparentPass>());
            passes.push_back(std::make_unique<renderer::TAAPass>());

            passes.push_back(std::make_unique<renderer::OutputPass>(
                renderer::OutputTarget::Offscreen));
        }
    };
}
