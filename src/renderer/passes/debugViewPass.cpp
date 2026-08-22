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

            /// Only valid when wantsPageIds below is true.
            rgResourceHandle pageIds;

            /// Only valid when wantsSpike below is true.
            rgResourceHandle spikeTiles;
        };

        // ⚠️ RESOLVED ONCE, HERE, AND NOT IN EITHER LAMBDA. The setup lambda
        // must not ask the graph for a buffer no pass declared -- getBuffer()
        // throws -- and the execute lambda must not read a handle the setup did
        // not declare. Both branch on this one answer, computed before either
        // runs, which is the same discipline IndirectVoxelPass applies to
        // hasCachedMesh().
        const bool wantsPageIds = isPageFeedbackMode(ctx.viewMode)
                               && voxelManager != nullptr
                               && voxelManager->isDataReady()
                               && voxelManager->wantsPageVisibility();

        const uint32_t tilesX = (ctx.renderWidth  + 7) / 8;
        const uint32_t tilesY = (ctx.renderHeight + 7) / 8;

        // The SCOUT's grid, which is its own and not the viewport's. Resolved
        // here beside wantsPageIds for the same reason: both lambdas branch on
        // it and neither may be the one that decides.
        uint32_t spikeX = 0, spikeY = 0;
        rhi::gpuBuffer* spikeBuf = nullptr;

        if (isScoutFeedbackMode(ctx.viewMode) && voxelManager
            && voxelManager->isDataReady()) {
            spikeBuf = voxelManager->scoutTileBuffer();
            voxelManager->scoutTileGrid(spikeX, spikeY);
        }

        // A buffer with no grid is a scout that has not dispatched into it yet,
        // which the shader must read as unavailable rather than as tile zero.
        const bool wantsSpike = spikeBuf != nullptr && spikeX > 0 && spikeY > 0;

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

                if (wantsPageIds) {
                    data.pageIds = builder.getBuffer("PageIdFeedback");

                    // writeCompute rather than read: the buffer is left in
                    // UNORDERED_ACCESS by the dispatch that produced it, and
                    // this pass reads it AS a UAV from the pixel shader. Asking
                    // for a shader-resource read would transition a resource the
                    // graph hands straight back to the same UAV next frame, for
                    // a view this shader does not use. What is actually needed
                    // here is the UAV barrier, and this is how the graph is told
                    // to insert one.
                    builder.writeCompute(data.pageIds);
                }

                if (wantsSpike) {
                    // IMPORTED, not fetched: this buffer belongs to the scout
                    // and is written by CUDA through a shared handle, so no pass
                    // in this graph declares it. Same shape as
                    // IndirectVoxelPass importing the mesh command buffers.
                    data.spikeTiles = builder.importResource("SvoScoutSpikeTiles",
                                                             spikeBuf, spikeBuf->getState());

                    // writeCompute for the same reason the PageID buffer uses
                    // it: the shader reads it through RWUintBuffers[], so what
                    // is wanted is the UAV barrier and not a transition to a
                    // shader-resource state nothing will read it in.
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

                // The chain depth the shader's cascade ramps normalise to. The
                // compile-time maximum rather than the live count: the coarse
                // cascades come up asynchronously, and a ramp that re-scaled as
                // they did would change what a colour means mid-session.
                debugData.maxLod = compute::svo::SVO_MAX_LODS;

                // The unjittered projection: the depth being linearised was
                // written with the jittered one, but the jitter is a sub-pixel
                // translation in x and y only -- it never touches _33 or _43,
                // which are the two terms the inversion uses.
                debugData.projZ = DirectX::XMVectorGetZ(ctx.projMatrix.r[2]);
                debugData.projW = DirectX::XMVectorGetZ(ctx.projMatrix.r[3]);
                extractPerspectivePlanes(ctx.projMatrix, debugData.nearZ, debugData.farZ);

                // Zero tiles is the shader's "the feedback pass did not run", so
                // leaving these at zero when the mode is unavailable is the
                // signal rather than an omission -- it draws dark blue instead
                // of indexing a buffer that is not bound.
                if (wantsPageIds) {
                    debugData.pageIdBufferIdx = rgCtx.getUavIndex(data.pageIds);
                    debugData.pageIdTiles     = tilesX | (tilesY << 16);
                }

                // Zero tiles is the shader's "the scout did not run", exactly as
                // above -- so leaving these at zero IS the signal.
                if (wantsSpike) {
                    debugData.spikeBufferIdx = rgCtx.getUavIndex(data.spikeTiles);
                    debugData.spikeTiles     = spikeX | (spikeY << 16);
                }

                // b3, the slot LightingData would occupy. Safe precisely because
                // this pass runs only when the lighting pass does not.
                ctx.bindLightingData(cmdList, debugData);

                cmdList.drawInstanced(3, 1, 0, 0);
            }
        );
    }
}
