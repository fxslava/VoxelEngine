#pragma once
#include "renderer/passes/iRenderPipeline.h"
#include "renderer/passes/debugViewPass.h"
#include "renderer/passes/geometryPass.h"
#include "renderer/passes/standardPasses.h"
#include "renderer/passes/indirectVoxelPass.h"
#include "renderer/passes/pageIdFeedbackPass.h"
#ifndef VOXEL_DX12_ONLY
#include "renderer/passes/worldPosProbePass.h"
#endif
#include "renderer/passes/gridPass.h"
#include "renderer/passes/cursorBoxPass.h"
#include "renderer/passes/debugBoxPass.h"

namespace renderer {
    class HybridPipeline : public iRenderPipeline {
    public:
        explicit HybridPipeline(OutputTarget target = OutputTarget::SwapChain)
            : outputTarget(target) {}

        void buildPipeline(compute::render::VoxelRenderManager* vManager) override {
            passes.push_back(std::make_unique<ComputeTessellationPass>());
            passes.push_back(std::make_unique<GeometryPass>());

            auto voxelPass = std::make_unique<IndirectVoxelPass>(vManager);
            auto lightingPass = std::make_unique<LightingPass>();
            lightingPass->lighting = voxelPass->lighting;
            passes.push_back(std::move(voxelPass));

            passes.push_back(std::make_unique<PageIdFeedbackPass>(vManager));
#ifndef VOXEL_DX12_ONLY

            // After the geometry pass has written GBuffer_WorldPos and before anything
            // aliases it. It reads one texel and only when asked, so its cost on a frame
            // nobody clicked on is a branch.
            passes.push_back(std::make_unique<WorldPosProbePass>(vManager));
#endif

            auto output=std::make_unique<OutputPass>(outputTarget);
#ifdef VOXEL_DX12_ONLY
            output->terrainView=lightingPass->terrainView;
            output->vegetation=lightingPass->vegetation=std::make_shared<VegetationPipeline>();
            if (vManager) lightingPass->materialVista=&vManager->materialVista;
#endif
            passes.push_back(std::move(lightingPass));

            passes.push_back(std::make_unique<DebugViewPass>(vManager));

            passes.push_back(std::make_unique<GridPass>());
            passes.push_back(std::make_unique<CursorBoxPass>());
            passes.push_back(std::make_unique<DebugBoxPass>());
            passes.push_back(std::make_unique<TransparentPass>());
            passes.push_back(std::make_unique<TAAPass>());

            passes.push_back(std::move(output));
        }

    private:
        OutputTarget outputTarget = OutputTarget::SwapChain;
    };
}
