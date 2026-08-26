#include "renderer/passes/cursorBoxPass.h"
#include "core/logger.h"
#include "core/renderContracts.h"

namespace renderer {
    namespace {
        // Twelve edges, six vertices each: every edge is a quad expanded perpendicular to
        // itself in screen space, which is how a line gets a width without a line PSO.
        constexpr uint32_t kEdgeVertices = 12u * 6u;

        // The dark under-stroke and the bright stroke on top of it.
        constexpr uint32_t kStrokes = 2u;

        rhi::RenderStateDesc alphaBlendDepthAlways() {
            rhi::RenderStateDesc desc = rhi::RenderStateDesc::AlphaBlendDepthRead();
            desc.depthStencil.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
            return desc;
        }
    }

    void CursorBoxPass::initialize(graphicsDevice*, ID3D12RootSignature* globalRS,
                                   rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;

        const std::wstring path = core::getAssetFullPath(L"shaders/cursor_box.hlsl");

        // The depth STATE differs; the depth TARGET does not. Both states keep the DSV
        // bound and neither writes to it -- a cursor that wrote depth would occlude the
        // scene drawn after it.
        depthTestedPso = pManager->getGraphicsPSO("EditorCursorBoxDepthTestedPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {},
            { DXGI_FORMAT_R16G16B16A16_FLOAT },
            DXGI_FORMAT_D32_FLOAT,
            rhi::RenderStateDesc::AlphaBlendDepthRead()
        );

        alwaysPso = pManager->getGraphicsPSO("EditorCursorBoxAlwaysPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {},
            { DXGI_FORMAT_R16G16B16A16_FLOAT },
            DXGI_FORMAT_D32_FLOAT,
            alphaBlendDepthAlways()
        );

        LOG_INFO("CursorBoxPass initialized (wireframe cursor, LESS_EQUAL and ALWAYS states).");
    }

    bool CursorBoxPass::isEnabled(const RenderContext& ctx) const {
        return ctx.cursor.enabled;
    }

    void CursorBoxPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        if (!ctx.cursor.enabled) return;

        struct CursorGraphData {
            rgResourceHandle sceneColor;
            rgResourceHandle depth;
        };

        graph.addPass<CursorGraphData>("Editor_Cursor_Box_Pass",
            [&](rgBuilder& builder, CursorGraphData& data) {
                data.sceneColor = builder.getTexture("SceneColor");
                builder.writeRenderTarget(data.sceneColor, false);

                data.depth = builder.getTexture("MainDepth");
                builder.readDepthStencil(data.depth);
            },
            [this, ctx](const CursorGraphData&, rgExecutionContext&, d3d12CommandList& cmdList) {
                ID3D12PipelineState* pso = ctx.cursor.depthTest ? depthTestedPso.Get()
                                                                : alwaysPso.Get();
                if (!pso) return;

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

                cmdList.setPipelineState(pso);
                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                const CursorBoxData boxData = makeCursorBoxData(
                    ctx.cursor, ctx.viewMatrix, ctx.projMatrix,
                    ctx.renderWidth, ctx.renderHeight);
                ctx.bindSceneData(cmdList, boxData);

                PushConstants constants = {};
                cmdList.pushGraphicsConstants(constants);

                cmdList.drawInstanced(kEdgeVertices, kStrokes, 0, 0);
            }
        );
    }
}
