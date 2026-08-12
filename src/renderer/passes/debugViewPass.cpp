#include "renderer/passes/debugViewPass.h"
#include "core/renderContracts.h"

namespace renderer {

    void DebugViewPass::initialize(graphicsDevice* /*device*/, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        std::wstring path = core::getAssetFullPath(L"shaders/debug_view.hlsl");

        // Same signature as the lighting resolve it replaces: a full-screen
        // triangle into the HDR SceneColor target, with no depth buffer bound.
        // The depth buffer is *read* by this pass, as a texture -- binding it as
        // a DSV at the same time would be a read/write hazard on one resource.
        pso = pManager->getGraphicsPSO("DebugViewPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {},
            { DXGI_FORMAT_R16G16B16A16_FLOAT },
            DXGI_FORMAT_UNKNOWN,
            rhi::RenderStateDesc::NoDepth()
        );
    }

    bool DebugViewPass::isEnabled(const RenderContext& ctx) const {
        return isGBufferDebugMode(ctx.viewMode);
    }

    void DebugViewPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct DebugGraphData {
            rgResourceHandle albedo;
            rgResourceHandle normal;
            rgResourceHandle emissive;
            rgResourceHandle depth;
            rgResourceHandle sceneColor;
        };

        graph.addPass<DebugGraphData>("DebugView_Pass",
            [&](rgBuilder& builder, DebugGraphData& data) {
                data.albedo   = builder.getTexture("GBuffer_Albedo");
                data.normal   = builder.getTexture("GBuffer_Normal");
                data.emissive = builder.getTexture("GBuffer_Emissive");

                // The hardware depth buffer, sampled rather than tested. The
                // graph turns this into a DEPTH_WRITE -> PIXEL_SHADER_RESOURCE
                // barrier; GeometryPass re-imports it at whatever state it is
                // actually in next frame, so leaving it readable here is safe.
                data.depth = builder.getTexture("MainDepth");

                // Created here, not fetched: LightingPass is switched off for
                // these modes, so nothing else has declared SceneColor this
                // frame. The description has to match the one LightingPass uses
                // or the tonemap downstream would find a differently formatted
                // texture under the same name.
                textureDesc sceneDesc = textureDesc::renderTarget(
                    ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 0, 0, 1);
                data.sceneColor = builder.createTexture("SceneColor", sceneDesc);

                builder.read(data.albedo);
                builder.read(data.normal);
                builder.read(data.emissive);
                builder.read(data.depth);

                builder.writeRenderTarget(data.sceneColor);
            },
            [this, ctx](const DebugGraphData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(globalRootSignature);
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());

                D3D12_VIEWPORT renderVP = { 0.0f, 0.0f, (float)ctx.renderWidth, (float)ctx.renderHeight, 0.0f, 1.0f };
                D3D12_RECT renderRect = { 0, 0, (LONG)ctx.renderWidth, (LONG)ctx.renderHeight };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &renderVP);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &renderRect);

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                cmdList.setPipelineState(pso.Get());

                DebugViewData debugData = {};
                debugData.albedoTexIdx     = rgCtx.getSrvIndex(data.albedo);
                debugData.normalTexIdx     = rgCtx.getSrvIndex(data.normal);
                debugData.emissiveAoTexIdx = rgCtx.getSrvIndex(data.emissive);
                debugData.depthTexIdx      = rgCtx.getSrvIndex(data.depth);
                debugData.mode             = static_cast<uint32_t>(ctx.viewMode);

                // The unjittered projection: the depth being linearised was
                // written with the jittered one, but the jitter is a sub-pixel
                // translation in x and y only -- it never touches _33 or _43,
                // which are the two terms the inversion uses.
                debugData.projZ = DirectX::XMVectorGetZ(ctx.projMatrix.r[2]);
                debugData.projW = DirectX::XMVectorGetZ(ctx.projMatrix.r[3]);
                extractPerspectivePlanes(ctx.projMatrix, debugData.nearZ, debugData.farZ);

                // b3, the slot LightingData would occupy. Safe precisely because
                // this pass runs only when the lighting pass does not.
                ctx.bindLightingData(cmdList, debugData);

                cmdList.drawInstanced(3, 1, 0, 0);
            }
        );
    }
}
