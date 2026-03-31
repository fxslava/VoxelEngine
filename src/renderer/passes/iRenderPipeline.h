#pragma once
#include <vector>
#include <memory>
#include "renderer/passes/iRenderPass.h"
#include "renderer/passes/renderContext.h"
#include "renderer/graph/renderGraph.h"

namespace renderer {
    class iRenderPipeline {
    protected:
        std::vector<std::unique_ptr<iRenderPass>> passes;

    public:
        virtual ~iRenderPipeline() = default;

        virtual void buildPipeline() = 0;

        virtual void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
            for (auto& pass : passes) {
                pass->initialize(device, globalRS, pManager);
            }
        }

        virtual void addToGraph(renderGraph& graph, const RenderContext& ctx) {
            for (auto& pass : passes) {
                pass->addToGraph(graph, ctx);
            }
        }

        virtual void destroy() {
            for (auto& pass : passes) {
                pass->destroy();
            }
            passes.clear();
        }
    };
}