#include "renderer/passes/pageIdFeedbackPass.h"

#include "core/logger.h"
#include "core/renderContracts.h"

#include <algorithm>

namespace renderer {

    PageIdFeedbackPass::PageIdFeedbackPass(compute::render::VoxelRenderManager* voxelRenderer)
        : iRenderPass("PageIdFeedbackPass"), voxelManager(voxelRenderer) {}

    bool PageIdFeedbackPass::isEnabled(const RenderContext& /*ctx*/) const {
        // Off entirely when nothing is listening. The readback is cheap but it is
        // not free, and a build with no pager attached would pay for a heatmap
        // nothing reads -- see VoxelRenderManager::wantsPageVisibility().
        return voxelManager != nullptr && voxelManager->isDataReady()
            && voxelManager->wantsPageVisibility();
    }

    void PageIdFeedbackPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS,
                                        rhi::PipelineManager* pManager) {
        rootSignature = globalRS;
        gfxDevice     = device;

        const std::wstring path = core::getAssetFullPath(L"shaders/pageid_feedback.hlsl");
        pso = pManager->getComputePSO("PageIdFeedbackPSO", { path, L"CSMain", L"cs_6_2", {} });

        LOG_INFO("PageIdFeedbackPass initialized ({}x{} downsample).", kTileSize, kTileSize);
    }

    // =======================================================================
    // HALTON
    //
    // The radical inverse of `index` in `base`. Two coprime bases give a
    // low-discrepancy 2D sequence -- successive points spread out rather than
    // clustering, which is the whole reason not to use a random offset here: a
    // random pair leaves gaps and repeats, and this sequence has to have covered
    // every pixel of the tile within a second or two of wall time.
    //
    // index is bumped by one so that index 0 does not yield (0, 0) and sample
    // the tile's corner on the very first frame -- the one frame most likely to
    // be the only one a chunk gets before something decides about it.
    // =======================================================================
    float PageIdFeedbackPass::halton(uint32_t index, uint32_t base) {
        float result = 0.0f;
        float f = 1.0f;
        uint32_t i = index + 1u;
        while (i > 0u) {
            f /= static_cast<float>(base);
            result += f * static_cast<float>(i % base);
            i /= base;
        }
        return result;
    }

    bool PageIdFeedbackPass::ensureReadback(graphicsDevice* device, uint32_t tiles, uint32_t frameCount) {
        if (readbackRing.size() == frameCount && readbackCapacity >= tiles) return true;

        // Rebuilt wholesale rather than grown in place. This runs on a viewport
        // resize, which already destroys and recreates every G-buffer target, and
        // the ring's contents are a frame of stale visibility that is worth
        // nothing -- there is no migration to get right.
        readbackRing.clear();
        readbackRing.resize(frameCount);
        ringTileCount.assign(frameCount, 0u);
        ringPrimed.assign(frameCount, false);
        readbackCapacity = tiles;

        const size_t bytes = static_cast<size_t>(tiles) * sizeof(uint32_t);
        for (uint32_t i = 0; i < frameCount; ++i) {
            readbackRing[i] = std::make_unique<rhi::gpuBuffer>();

            // COPY_DEST and never anything else: a resource on the READBACK heap
            // is required to stay in that state for its whole life, which is also
            // why it is not imported into the graph. The graph transitions what
            // it is told about, and there is no legal transition to make.
            if (!readbackRing[i]->create(device->getAllocator(), bytes,
                                         D3D12_HEAP_TYPE_READBACK,
                                         D3D12_RESOURCE_STATE_COPY_DEST)) {
                LOG_ERROR("[PageIdFeedback] could not allocate readback slot {} ({} bytes); "
                          "page visibility will not be tracked.", i, bytes);
                readbackRing.clear();
                readbackCapacity = 0;
                return false;
            }
            readbackRing[i]->setName("PageIdReadback_" + std::to_string(i));
        }
        return true;
    }

    void PageIdFeedbackPass::drainReadback(uint32_t index, uint32_t tiles) {
        if (index >= readbackRing.size() || !ringPrimed[index] || tiles == 0) return;

        const size_t bytes = static_cast<size_t>(tiles) * sizeof(uint32_t);
        const uint32_t* mapped = static_cast<const uint32_t*>(readbackRing[index]->mapForRead(bytes));
        if (!mapped) return;

        scratchIds.assign(mapped, mapped + tiles);
        readbackRing[index]->unmapAfterRead();

        // Handed over raw, sentinels included. Sorting or de-duplicating here
        // would be the same work the arena has to do anyway against its own
        // residency map, and it is the arena that knows which of these ids it is
        // actually holding -- the overwhelming majority of a frame's tiles name
        // chunks nothing has ever paged in.
        voxelManager->submitPageVisibility(scratchIds.data(), tiles);
    }

    void PageIdFeedbackPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        const uint32_t tilesX = (ctx.renderWidth  + kTileSize - 1) / kTileSize;
        const uint32_t tilesY = (ctx.renderHeight + kTileSize - 1) / kTileSize;
        const uint32_t tiles  = tilesX * tilesY;
        if (tiles == 0) return;

        const uint32_t frameCount = ctx.device->getSettings().frameCount;
        if (!ensureReadback(ctx.device, tiles, frameCount)) return;

        const uint32_t slot = ctx.frameIndex % frameCount;

        // ⚠️ BEFORE the dispatch that overwrites it, and on the CPU rather than
        // in the pass body. This slot holds what was written frameCount frames
        // ago; the renderer waited on that frame's fence before it let anything
        // record into this slot, so the bytes are there and no wait is needed.
        // Draining it after the copy below would read this frame's dispatch,
        // which has not run.
        drainReadback(slot, ringTileCount[slot]);

        ringTileCount[slot] = tiles;

        struct FeedbackData {
            rgResourceHandle worldPos;
            rgResourceHandle pageIds;
        };

        graph.addPass<FeedbackData>("PageId_Feedback",
            [&](rgBuilder& builder, FeedbackData& data) {
                data.worldPos = builder.getTexture("GBuffer_WorldPos");

                bufferDesc desc = bufferDesc::structured(tiles, sizeof(uint32_t), /*uav*/ true);
                data.pageIds = builder.createBuffer("PageIdFeedback", desc);

                builder.readCompute(data.worldPos);
                builder.writeCompute(data.pageIds);
            },
            [this, ctx, tilesX, tilesY, tiles, slot](const FeedbackData& data,
                                                     rgExecutionContext& rgCtx,
                                                     d3d12CommandList& cmdList) {
                cmdList.setPipelineState(pso.Get());
                cmdList.setComputeRootSignature(rootSignature);
                cmdList.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());

                // b4. The shader needs the grid, the origin and the voxel size to
                // turn a world position into a macro index, and all four already
                // live in this block -- the same one IndirectVoxelPass binds for
                // the draw.
                auto config = voxelManager->getWorldConfig();
                VoxelWorldData voxelData = {};
                voxelData.gridDimensionsX = config.gridX;
                voxelData.gridDimensionsY = config.gridY;
                voxelData.gridDimensionsZ = config.gridZ;
                voxelData.voxelPageSize   = compute::svo::SVO_PAGE_DIM;
                voxelData.worldMin        = config.worldMin;
                voxelData.voxelSize       = config.getVoxelSizeX();
                ctx.bindComputeVoxelWorldData(cmdList, voxelData);

                // The tile-local sample point. absoluteFrameCount rather than
                // frameIndex: the latter cycles over the swap chain's two or
                // three slots, which would give the sequence a period of three
                // and defeat the whole point of using one.
                const uint32_t jx = std::min<uint32_t>(
                    kTileSize - 1, static_cast<uint32_t>(halton(static_cast<uint32_t>(ctx.absoluteFrameCount), 2) * kTileSize));
                const uint32_t jy = std::min<uint32_t>(
                    kTileSize - 1, static_cast<uint32_t>(halton(static_cast<uint32_t>(ctx.absoluteFrameCount), 3) * kTileSize));

                PushConstants constants = {};
                constants.vbIdx      = rgCtx.getSrvIndex(data.worldPos);
                constants.chunkId    = rgCtx.getUavIndex(data.pageIds);
                constants.materialId = jx | (jy << 16);
                constants.extraData  = tilesX | (tilesY << 16);
                cmdList.getGraphicsCommandList()->SetComputeRoot32BitConstants(
                    0, sizeof(PushConstants) / 4, &constants, 0);

                // One thread per tile, 8x8 tiles per group.
                cmdList.dispatch((tilesX + 7) / 8, (tilesY + 7) / 8, 1);

                // ==========================================================
                // AND STRAIGHT INTO THE READBACK SLOT.
                //
                // Done here rather than in a second graph pass because the
                // destination is on the READBACK heap and can never leave
                // COPY_DEST -- there is nothing for the graph to schedule. The
                // SOURCE does need a barrier, and the graph does not know about
                // a copy issued from inside a compute pass, so it is spelled
                // out: UAV -> COPY_SOURCE and back, leaving the resource in the
                // state the graph believes it to be in.
                // ==========================================================
                gpuResource* src = rgCtx.getResource(data.pageIds);
                if (!src || slot >= readbackRing.size()) return;

                D3D12_RESOURCE_BARRIER toCopy = {};
                toCopy.Type  = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                toCopy.Transition.pResource   = src->getNative();
                toCopy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                toCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                toCopy.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
                cmdList.getGraphicsCommandList()->ResourceBarrier(1, &toCopy);

                cmdList.getGraphicsCommandList()->CopyBufferRegion(
                    readbackRing[slot]->getNative(), 0,
                    src->getNative(), 0,
                    static_cast<UINT64>(tiles) * sizeof(uint32_t));

                std::swap(toCopy.Transition.StateBefore, toCopy.Transition.StateAfter);
                cmdList.getGraphicsCommandList()->ResourceBarrier(1, &toCopy);

                ringPrimed[slot] = true;
            }
        );
    }

    void PageIdFeedbackPass::destroy() {
        pso.Reset();
        readbackRing.clear();
        ringTileCount.clear();
        ringPrimed.clear();
        readbackCapacity = 0;
        LOG_INFO("PageIdFeedbackPass destroyed.");
    }

}
