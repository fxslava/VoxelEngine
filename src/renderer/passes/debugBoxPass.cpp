#include "renderer/passes/debugBoxPass.h"
#include "core/logger.h"
#include "core/renderContracts.h"

#include <algorithm>

namespace renderer {
    namespace {
        // Twelve edges, six vertices each: every edge is a quad expanded perpendicular to
        // itself in screen space, which is how a line gets a width without a line PSO.
        constexpr uint32_t kEdgeVertices = 12u * 6u;

        // Six faces, two triangles each.
        constexpr uint32_t kFaceVertices = 36u;

        // Instance 2n is the dark under-stroke, 2n+1 the bright stroke on top of it.
        constexpr uint32_t kStrokesPerBox = 2u;

        rhi::RenderStateDesc alphaBlendDepthAlways() {
            rhi::RenderStateDesc desc = rhi::RenderStateDesc::AlphaBlendDepthRead();
            desc.depthStencil.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
            return desc;
        }

        // NO CULLING for the fills. A debug cube is routinely viewed from inside -- the
        // camera sits in the middle of its own clip window by construction -- and a
        // back-face-culled cube seen from within is an invisible cube.
        rhi::RenderStateDesc solidState(bool depthTested) {
            rhi::RenderStateDesc desc = depthTested ? rhi::RenderStateDesc::AlphaBlendDepthRead()
                                                    : alphaBlendDepthAlways();
            desc.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
            return desc;
        }

        // Packs the editor's two box lists into the one array the shader indexes: wires
        // first, fills after, because the shader addresses the fills as an offset rather
        // than through a second upload of the same geometry.
        //
        // Returns how many of each actually fitted. Silently dropping the tail is the right
        // failure for a debug view -- refusing to draw anything because the 1025th box did
        // not fit would hide the 1024 that did.
        void packBoxes(const DebugBoxSettings& settings, DebugBoxData& out,
                       uint32_t& outWires, uint32_t& outSolids) {
            const uint32_t wires = std::min<uint32_t>(
                static_cast<uint32_t>(settings.wireframe.size()), kMaxDebugBoxes);
            const uint32_t solids = std::min<uint32_t>(
                static_cast<uint32_t>(settings.solid.size()), kMaxDebugBoxes - wires);

            uint32_t at = 0;
            const auto emit = [&](const DebugBox& box) {
                out.boxes[at * kDebugBoxFloat4s + 0] =
                    DirectX::XMFLOAT4(box.min.x, box.min.y, box.min.z, 0.0f);
                out.boxes[at * kDebugBoxFloat4s + 1] =
                    DirectX::XMFLOAT4(box.max.x, box.max.y, box.max.z, 0.0f);
                out.boxes[at * kDebugBoxFloat4s + 2] = box.color;
                ++at;
            };

            for (uint32_t i = 0; i < wires; ++i)  emit(settings.wireframe[i]);
            for (uint32_t i = 0; i < solids; ++i) emit(settings.solid[i]);

            outWires  = wires;
            outSolids = solids;
        }
    }

    void DebugBoxPass::initialize(graphicsDevice*, ID3D12RootSignature* globalRS,
                                  rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;

        const std::wstring path = core::getAssetFullPath(L"shaders/debug_boxes.hlsl");

        // The depth STATE differs; the depth TARGET does not. Every state keeps the DSV
        // bound and none of them writes to it -- a debug box that wrote depth would occlude
        // the scene drawn after it.
        wireDepthTestedPso = pManager->getGraphicsPSO("EditorDebugBoxWireDepthTestedPSO",
            { path, L"VSWire", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {},
            { DXGI_FORMAT_R16G16B16A16_FLOAT },
            DXGI_FORMAT_D32_FLOAT,
            rhi::RenderStateDesc::AlphaBlendDepthRead()
        );

        wireAlwaysPso = pManager->getGraphicsPSO("EditorDebugBoxWireAlwaysPSO",
            { path, L"VSWire", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {},
            { DXGI_FORMAT_R16G16B16A16_FLOAT },
            DXGI_FORMAT_D32_FLOAT,
            alphaBlendDepthAlways()
        );

        solidDepthTestedPso = pManager->getGraphicsPSO("EditorDebugBoxSolidDepthTestedPSO",
            { path, L"VSSolid", L"vs_6_2", {} },
            { path, L"PSMain",  L"ps_6_2", {} },
            {},
            { DXGI_FORMAT_R16G16B16A16_FLOAT },
            DXGI_FORMAT_D32_FLOAT,
            solidState(true)
        );

        solidAlwaysPso = pManager->getGraphicsPSO("EditorDebugBoxSolidAlwaysPSO",
            { path, L"VSSolid", L"vs_6_2", {} },
            { path, L"PSMain",  L"ps_6_2", {} },
            {},
            { DXGI_FORMAT_R16G16B16A16_FLOAT },
            DXGI_FORMAT_D32_FLOAT,
            solidState(false)
        );

        LOG_INFO("DebugBoxPass initialized (instanced world-space boxes, up to {} per frame, "
                 "stroked and filled, LESS_EQUAL and ALWAYS states).", kMaxDebugBoxes);
    }

    bool DebugBoxPass::isEnabled(const RenderContext& ctx) const {
        return ctx.debugBoxes.enabled && !ctx.debugBoxes.empty();
    }

    void DebugBoxPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        if (!isEnabled(ctx)) return;

        struct DebugBoxGraphData {
            rgResourceHandle sceneColor;
            rgResourceHandle depth;
        };

        graph.addPass<DebugBoxGraphData>("Editor_Debug_Box_Pass",
            [&](rgBuilder& builder, DebugBoxGraphData& data) {
                data.sceneColor = builder.getTexture("SceneColor");
                builder.writeRenderTarget(data.sceneColor, false);

                data.depth = builder.getTexture("MainDepth");
                builder.readDepthStencil(data.depth);
            },
            [this, ctx](const DebugBoxGraphData&, rgExecutionContext&,
                        d3d12CommandList& cmdList) {
                const bool tested = ctx.debugBoxes.depthTest;

                ID3D12PipelineState* wirePso  = tested ? wireDepthTestedPso.Get()
                                                       : wireAlwaysPso.Get();
                ID3D12PipelineState* solidPso = tested ? solidDepthTestedPso.Get()
                                                       : solidAlwaysPso.Get();
                if (!wirePso || !solidPso) return;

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

                DebugBoxData data = {};
                data.viewProj = DirectX::XMMatrixTranspose(
                    DirectX::XMMatrixMultiply(ctx.viewMatrix, ctx.projMatrix));
                data.params = DirectX::XMFLOAT4(ctx.debugBoxes.thickness * 0.5f,
                                                static_cast<float>(ctx.renderWidth),
                                                static_cast<float>(ctx.renderHeight),
                                                0.0f);

                uint32_t wires = 0, solids = 0;
                packBoxes(ctx.debugBoxes, data, wires, solids);
                data.counts = DirectX::XMFLOAT4(static_cast<float>(wires),
                                                static_cast<float>(solids), 0.0f, 0.0f);

                // ONE UPLOAD, TWO DRAWS. The array holds both lists, so the fills cost a
                // draw call and not a second copy of a 48 KiB constant buffer.
                ctx.bindSceneData(cmdList, data);

                PushConstants constants = {};
                cmdList.pushGraphicsConstants(constants);

                // FILLS FIRST. They are translucent and the strokes are what has to stay
                // readable, so the strokes are blended over them rather than under.
                if (solids > 0) {
                    cmdList.setPipelineState(solidPso);
                    cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    cmdList.drawInstanced(kFaceVertices, solids, 0, 0);
                }

                if (wires > 0) {
                    cmdList.setPipelineState(wirePso);
                    cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    cmdList.drawInstanced(kEdgeVertices, wires * kStrokesPerBox, 0, 0);
                }
            }
        );
    }
}
