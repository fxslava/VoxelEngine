#include "renderer/passes/debugViewPass.h"
#include "core/renderContracts.h"

namespace renderer {
    void DebugViewPass::initialize(graphicsDevice* , ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        std::wstring path = core::getAssetFullPath(L"shaders/debug_view.hlsl");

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

            rgResourceHandle pageIds;

            rgResourceHandle spikeTiles;
        };

        const bool wantsPageIds = isPageFeedbackMode(ctx.viewMode)
                               && voxelManager != nullptr
                               && voxelManager->isDataReady()
                               && voxelManager->wantsPageVisibility();

        const uint32_t tilesX = (ctx.renderWidth  + 7) / 8;
        const uint32_t tilesY = (ctx.renderHeight + 7) / 8;

        uint32_t spikeX = 0, spikeY = 0;
        rhi::gpuBuffer* spikeBuf = nullptr;

        if (isScoutFeedbackMode(ctx.viewMode) && voxelManager
            && voxelManager->isDataReady()) {
            spikeBuf = voxelManager->scoutTileBuffer();
            voxelManager->scoutTileGrid(spikeX, spikeY);
        }

        const bool wantsSpike = spikeBuf != nullptr && spikeX > 0 && spikeY > 0;

        graph.addPass<DebugGraphData>("DebugView_Pass",
            [&](rgBuilder& builder, DebugGraphData& data) {
                data.albedo   = builder.getTexture("GBuffer_Albedo");
                data.normal   = builder.getTexture("GBuffer_Normal");
                data.emissive = builder.getTexture("GBuffer_Emissive");

                data.depth = builder.getTexture("MainDepth");

                textureDesc sceneDesc = textureDesc::renderTarget(
                    ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 0, 0, 1);
                data.sceneColor = builder.createTexture("SceneColor", sceneDesc);

                builder.read(data.albedo);
                builder.read(data.normal);
                builder.read(data.emissive);
                builder.read(data.depth);

                if (wantsPageIds) {
                    data.pageIds = builder.getBuffer("PageIdFeedback");

                    builder.writeCompute(data.pageIds);
                }

                if (wantsSpike) {
                    data.spikeTiles = builder.importResource("SvoScoutSpikeTiles",
                                                             spikeBuf, spikeBuf->getState());

                    builder.writeCompute(data.spikeTiles);
                }

                builder.writeRenderTarget(data.sceneColor);
            },
            [this, ctx, wantsPageIds, tilesX, tilesY, wantsSpike, spikeX, spikeY](const DebugGraphData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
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

                debugData.maxLod = compute::svo::SVO_MAX_LODS;

                debugData.projZ = DirectX::XMVectorGetZ(ctx.projMatrix.r[2]);
                debugData.projW = DirectX::XMVectorGetZ(ctx.projMatrix.r[3]);
                extractPerspectivePlanes(ctx.projMatrix, debugData.nearZ, debugData.farZ);

                if (wantsPageIds) {
                    debugData.pageIdBufferIdx = rgCtx.getUavIndex(data.pageIds);
                    debugData.pageIdTiles     = tilesX | (tilesY << 16);
                }

                if (wantsSpike) {
                    debugData.spikeBufferIdx = rgCtx.getUavIndex(data.spikeTiles);
                    debugData.spikeTiles     = spikeX | (spikeY << 16);
                }

                ctx.bindLightingData(cmdList, debugData);

                cmdList.drawInstanced(3, 1, 0, 0);
            }
        );
    }
}
