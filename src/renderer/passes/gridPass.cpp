#include "renderer/passes/gridPass.h"
#include "core/debugVariable.h"
#include "core/logger.h"
#include "core/renderContracts.h"

static core::DebugVariable g_gridEnabled("r_editorGrid", true, "Draw the infinite editor grid");

namespace renderer {
    void GridPass::initialize(graphicsDevice* , ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;

        const std::wstring path = core::getAssetFullPath(L"shaders/grid.hlsl");

        const std::vector<rhi::ShaderMacro> depthVariant = { { L"GRID_WRITE_DEPTH", L"1" } };

        pso = pManager->getGraphicsPSO("EditorGridPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", depthVariant },
            {},
            { DXGI_FORMAT_R16G16B16A16_FLOAT },
            DXGI_FORMAT_D32_FLOAT,
            rhi::RenderStateDesc::AlphaBlendDepthRead()
        );

        LOG_INFO("GridPass initialized (analytic grid, depth-tested overlay).");
    }

    bool GridPass::isEnabled(const RenderContext& ctx) const {
        return g_gridEnabled.asBool() && !isGBufferDebugMode(ctx.viewMode);
    }

    void GridPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        if (!ctx.grid.enabled) return;

        struct GridGraphData {
            rgResourceHandle sceneColor;
            rgResourceHandle depth;
        };

        graph.addPass<GridGraphData>("Editor_Grid_Pass",
            [&](rgBuilder& builder, GridGraphData& data) {
                data.sceneColor = builder.getTexture("SceneColor");
                builder.writeRenderTarget(data.sceneColor, false);

                data.depth = builder.getTexture("MainDepth");
                builder.readDepthStencil(data.depth);
            },
            [this, ctx](const GridGraphData& , rgExecutionContext& , d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(globalRootSignature);

                const D3D12_VIEWPORT viewport = {
                    0.0f, 0.0f,
                    static_cast<float>(ctx.renderWidth), static_cast<float>(ctx.renderHeight),
                    0.0f, 1.0f
                };
                const D3D12_RECT scissor = {
                    0, 0,
                    static_cast<LONG>(ctx.renderWidth), static_cast<LONG>(ctx.renderHeight)
                };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &viewport);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &scissor);

                cmdList.setPipelineState(pso.Get());
                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                const GridData gridData = makeGridData(ctx.grid, ctx.viewMatrix, ctx.projMatrix);
                ctx.bindSceneData(cmdList, gridData);

                PushConstants constants = {};
                cmdList.pushGraphicsConstants(constants);

                cmdList.drawInstanced(3, 1, 0, 0);
            }
        );
    }
}
