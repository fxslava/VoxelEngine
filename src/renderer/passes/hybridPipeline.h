#pragma once
#include "renderer/passes/iRenderPipeline.h"
#include "renderer/passes/debugViewPass.h"
#include "renderer/passes/geometryPass.h"
#include "renderer/passes/standardPasses.h"
#include "renderer/passes/indirectVoxelPass.h"
#include "renderer/passes/pageIdFeedbackPass.h"
#include "renderer/passes/gridPass.h"
#include "renderer/passes/cursorBoxPass.h"

namespace renderer {
    class HybridPipeline : public iRenderPipeline {
    public:
        explicit HybridPipeline(OutputTarget target = OutputTarget::SwapChain)
            : outputTarget(target) {}

        void buildPipeline(compute::render::VoxelRenderManager* vManager) override {
            passes.push_back(std::make_unique<ComputeTessellationPass>());
            passes.push_back(std::make_unique<GeometryPass>());

            passes.push_back(std::make_unique<IndirectVoxelPass>(vManager));

            passes.push_back(std::make_unique<PageIdFeedbackPass>(vManager));

            passes.push_back(std::make_unique<LightingPass>());

            passes.push_back(std::make_unique<DebugViewPass>(vManager));

            passes.push_back(std::make_unique<GridPass>());
            passes.push_back(std::make_unique<CursorBoxPass>());
            passes.push_back(std::make_unique<TransparentPass>());
            passes.push_back(std::make_unique<TAAPass>());

            passes.push_back(std::make_unique<OutputPass>(outputTarget));
        }

    private:
        OutputTarget outputTarget = OutputTarget::SwapChain;
    };
}
