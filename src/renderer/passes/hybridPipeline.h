#pragma once
#include "renderer/passes/iRenderPipeline.h"
#include "renderer/passes/geometryPass.h"
#include "renderer/passes/standardPasses.h"
#include "renderer/passes/indirectVoxelPass.h"
#include "renderer/passes/gridPass.h"

namespace renderer {
    class HybridPipeline : public iRenderPipeline {
    public:
        void buildPipeline(compute::render::VoxelRenderManager* vManager) override {
            passes.push_back(std::make_unique<ComputeTessellationPass>());
            passes.push_back(std::make_unique<GeometryPass>());
            passes.push_back(std::make_unique<IndirectVoxelPass>(vManager));
            passes.push_back(std::make_unique<LightingPass>());
            // After the lighting resolve (SceneColor has to exist) and before the
            // transparent pass, so particles composite over the grid.
            passes.push_back(std::make_unique<GridPass>());
            passes.push_back(std::make_unique<TransparentPass>());
            passes.push_back(std::make_unique<TAAPass>());
            passes.push_back(std::make_unique<OutputPass>());
        }
    };
}