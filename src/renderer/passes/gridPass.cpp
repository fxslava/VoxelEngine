#include "renderer/passes/gridPass.h"
#include "core/debugVariable.h"
#include "core/logger.h"
#include "core/renderContracts.h"

// DX12App has no editor UI, so this is the only handle it has on the grid.
// EditorApp drives the same pass through RenderContext::grid instead; both have
// to agree before the pass is recorded.
static core::DebugVariable g_gridEnabled("r_editorGrid", true, "Draw the infinite editor grid");

namespace renderer {

    void GridPass::initialize(graphicsDevice* /*device*/, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;

        const std::wstring path = core::getAssetFullPath(L"shaders/grid.hlsl");

        // MainDepth is bound here, so this variant writes SV_Depth for the
        // hardware occlusion test. See the note in grid.hlsl.
        const std::vector<rhi::ShaderMacro> depthVariant = { { L"GRID_WRITE_DEPTH", L"1" } };

        pso = pManager->getGraphicsPSO("EditorGridPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", depthVariant },
            {},                                     // no input layout: SV_VertexID only
            { DXGI_FORMAT_R16G16B16A16_FLOAT },     // blends into the HDR SceneColor
            DXGI_FORMAT_D32_FLOAT,
            rhi::RenderStateDesc::AlphaBlendDepthRead()
        );

        LOG_INFO("GridPass initialized (analytic grid, depth-tested overlay).");
    }

    bool GridPass::isEnabled(const RenderContext& ctx) const {
        // The grid is a lighting-space overlay: it blends into SceneColor and
        // reads MainDepth. In a G-buffer debug mode SceneColor holds a raw
        // channel -- a normal, a roughness value -- and blending editor
        // furniture into it would corrupt the very thing being inspected.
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
                // Draw on top of the lit image; false = load, do not clear.
                data.sceneColor = builder.getTexture("SceneColor");
                builder.writeRenderTarget(data.sceneColor, false);

                // Bound purely so the hardware can reject grid pixels behind
                // geometry. The PSO writes no depth.
                data.depth = builder.getTexture("MainDepth");
                builder.readDepthStencil(data.depth);
            },
            [this, ctx](const GridGraphData& /*data*/, rgExecutionContext& /*rgCtx*/, d3d12CommandList& cmdList) {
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

                // The grid must not inherit the jittered projection: TAA's jitter
                // would shift the plane intersection by a sub-pixel amount every
                // frame, which the analytic coverage would faithfully reproduce as
                // crawling lines. Use the clean matrices.
                const GridData gridData = makeGridData(ctx.grid, ctx.viewMatrix, ctx.projMatrix);
                ctx.bindSceneData(cmdList, gridData);   // b1

                PushConstants constants = {};
                cmdList.pushGraphicsConstants(constants);

                cmdList.drawInstanced(3, 1, 0, 0);
            }
        );
    }
}
