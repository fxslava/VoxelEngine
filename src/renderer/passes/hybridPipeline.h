#pragma once
#include "renderer/passes/iRenderPipeline.h"
#include "renderer/passes/geometryPass.h"
#include "renderer/passes/standardPasses.h"

namespace renderer {
    class HybridPipeline : public iRenderPipeline {
    public:
        void buildPipeline() override {
            passes.push_back(std::make_unique<ComputeTessellationPass>());
            passes.push_back(std::make_unique<GeometryPass>());
            passes.push_back(std::make_unique<LightingPass>());
            passes.push_back(std::make_unique<TransparentPass>());
            passes.push_back(std::make_unique<TAAPass>());
            passes.push_back(std::make_unique<OutputPass>());
        }
    };
}