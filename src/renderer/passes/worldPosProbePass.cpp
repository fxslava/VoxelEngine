#include "renderer/passes/worldPosProbePass.h"

#include "core/logger.h"
#include "core/pageIdFeedback.h"

namespace renderer {
    WorldPosProbePass::WorldPosProbePass(compute::render::VoxelRenderManager* voxelRenderer)
        : iRenderPass("WorldPosProbePass"), voxelManager(voxelRenderer) {}

    bool WorldPosProbePass::isEnabled(const RenderContext& ctx) const {
        // NOT gated on isDataReady() or on page visibility. A click on empty sky, or on a
        // scene whose caches are still cold, has a correct answer -- "the rasterizer saw
        // nothing here" -- and refusing to run is how that becomes a silent no-op instead.
        // The only thing that makes this pass pointless is nobody having asked.
        return voxelManager != nullptr
            && (ctx.worldPosProbe.active || servedId != 0);
    }

    void WorldPosProbePass::initialize(graphicsDevice* device, ID3D12RootSignature*,
                                       rhi::PipelineManager*) {
        gfxDevice = device;

        // No PSO and no shader: this pass is a copy. Anything that needed a dispatch here
        // would be recomputing what the geometry pass already wrote.
        LOG_INFO("[WorldPosProbe] initialized (1 texel of GBuffer_WorldPos per request, "
                 "{}-byte aligned readback).", kProbeBytes);
    }

    void WorldPosProbePass::destroy() {
        readbackRing.clear();
        ringPrimed.clear();
        ringId.clear();
        ringPixelX.clear();
        ringPixelY.clear();
    }

    bool WorldPosProbePass::ensureReadback(graphicsDevice* device, uint32_t frameCount) {
        if (readbackRing.size() == frameCount) return true;

        readbackRing.clear();
        readbackRing.resize(frameCount);
        ringPrimed.assign(frameCount, false);
        ringId.assign(frameCount, 0);
        ringPixelX.assign(frameCount, 0);
        ringPixelY.assign(frameCount, 0);

        for (uint32_t i = 0; i < frameCount; ++i) {
            readbackRing[i] = std::make_unique<rhi::gpuBuffer>();

            if (!readbackRing[i]->create(device->getAllocator(), kProbeBytes,
                                         D3D12_HEAP_TYPE_READBACK,
                                         D3D12_RESOURCE_STATE_COPY_DEST)) {
                LOG_WARN("[WorldPosProbe] could not allocate readback slot {} ({} bytes); "
                         "the 3D cursor will fall back to the ray. Nothing else uses this.",
                         i, kProbeBytes);
                readbackRing.clear();
                return false;
            }
            readbackRing[i]->setName("WorldPosProbeReadback_" + std::to_string(i));
        }
        return true;
    }

    void WorldPosProbePass::drainReadback(uint32_t index) {
        if (index >= readbackRing.size() || !ringPrimed[index]) return;

        ringPrimed[index] = false;

        const float* mapped =
            static_cast<const float*>(readbackRing[index]->mapForRead(kProbeBytes));
        if (!mapped) return;

        const float x = mapped[0];
        const float y = mapped[1];
        const float z = mapped[2];
        const float w = mapped[3];
        readbackRing[index]->unmapAfterRead();

        WorldPosProbeResult result;
        result.valid  = true;
        result.id     = ringId[index];
        result.pixelX = ringPixelX[index];
        result.pixelY = ringPixelY[index];
        result.world  = DirectX::XMFLOAT3(x, y, z);

        // The alpha IS the sky bit, and it is the only one there is. See
        // core::kWorldPosNoGeometry -- the target clears to 0.0 and every writer stamps
        // 1.0, so this test is the same one shaders/pageid_feedback.hlsl makes.
        result.isGeometry = (w > core::kWorldPosNoGeometry);

        voxelManager->submitWorldPosProbe(result);
    }

    void WorldPosProbePass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        const uint32_t frameCount = ctx.device->getSettings().frameCount;
        if (!ensureReadback(ctx.device, frameCount)) return;

        const uint32_t slot = ctx.frameIndex % frameCount;

        // DRAIN BEFORE PRIMING, and drain the slot we are about to overwrite. By the time
        // frameIndex comes back around to this slot the renderer has already fenced it, so
        // the map is of a copy that has certainly landed and never blocks.
        drainReadback(slot);

        const WorldPosProbeRequest request = ctx.worldPosProbe;
        if (!request.active) return;
        if (request.id == servedId) return;

        if (request.pixelX >= ctx.renderWidth || request.pixelY >= ctx.renderHeight) {
            LOG_WARN("[WorldPosProbe] pixel ({}, {}) is outside the {}x{} target; ignoring "
                     "the probe.", request.pixelX, request.pixelY,
                     ctx.renderWidth, ctx.renderHeight);
            servedId = request.id;
            return;
        }

        servedId = request.id;

        struct ProbeData {
            rgResourceHandle worldPos;
        };

        graph.addPass<ProbeData>("WorldPos_Probe",
            [&](rgBuilder& builder, ProbeData& data) {
                data.worldPos = builder.getTexture("GBuffer_WorldPos");
                builder.readCopySrc(data.worldPos);
            },
            [this, request, slot](const ProbeData& data, rgExecutionContext& rgCtx,
                                  d3d12CommandList& cmdList) {
                gpuResource* source = rgCtx.getResource(data.worldPos);
                if (!source || slot >= readbackRing.size()) return;

                // A 1x1x1 box at the picked pixel. CopyTextureRegion takes the source box
                // in texels and lands it at offset 0 of the destination footprint, so the
                // four floats the CPU wants are the first sixteen bytes of the slot.
                D3D12_BOX box = {};
                box.left   = request.pixelX;
                box.top    = request.pixelY;
                box.front  = 0;
                box.right  = request.pixelX + 1;
                box.bottom = request.pixelY + 1;
                box.back   = 1;

                D3D12_TEXTURE_COPY_LOCATION src = {};
                src.pResource        = source->getNative();
                src.Type             = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                src.SubresourceIndex = 0;

                D3D12_TEXTURE_COPY_LOCATION dst = {};
                dst.pResource = readbackRing[slot]->getNative();
                dst.Type      = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                dst.PlacedFootprint.Offset             = 0;
                dst.PlacedFootprint.Footprint.Format   = DXGI_FORMAT_R32G32B32A32_FLOAT;
                dst.PlacedFootprint.Footprint.Width    = 1;
                dst.PlacedFootprint.Footprint.Height   = 1;
                dst.PlacedFootprint.Footprint.Depth    = 1;
                dst.PlacedFootprint.Footprint.RowPitch =
                    static_cast<UINT>(kProbeBytes);

                cmdList.getGraphicsCommandList()->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);

                ringPrimed[slot] = true;
                ringId[slot]     = request.id;
                ringPixelX[slot] = request.pixelX;
                ringPixelY[slot] = request.pixelY;
            });
    }
}
