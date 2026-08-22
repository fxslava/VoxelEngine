#pragma once
#include "rhi/device/graphicsDevice.h"
#include "renderer/graph/renderGraph.h"
#include "renderer/passes/renderContext.h"
#include "rhi/pipeline/pipelineManager.h"
#include <d3d12.h>
#include <string>

namespace renderer {
    class iRenderPass {
    protected:
        std::string passName;

    public:
        iRenderPass(const std::string& name) : passName(name) {}
        virtual ~iRenderPass() = default;

        const std::string& getName() const { return passName; }

        virtual void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) = 0;

        virtual void addToGraph(renderGraph& graph, const RenderContext& ctx) = 0;

        virtual void destroy() = 0;

        virtual bool isEnabled(const RenderContext& ctx) const { (void)ctx; return true; }
    };
}
