#include "renderer/passes/pageIdFeedbackPass.h"

#include "core/logger.h"
#include "core/pageIdFeedback.h"
#include "core/renderContracts.h"

#include <algorithm>
#include <chrono>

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
        pso           = pManager->getComputePSO("PageIdFeedbackPSO",      { path, L"CSMain",       L"cs_6_2", {} });
        dedupClearPso = pManager->getComputePSO("PageIdDedupClearPSO",    { path, L"CSDedupClear", L"cs_6_2", {} });
        dedupPso      = pManager->getComputePSO("PageIdDedupPSO",         { path, L"CSDedup",      L"cs_6_2", {} });

        LOG_INFO("PageIdFeedbackPass initialized ({}x{} downsample, deduplicated to at most {} "
                 "unique (chunk, LOD) requests per frame).",
                 kTileSize, kTileSize, core::kPageIdMaxUnique);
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

    bool PageIdFeedbackPass::ensureReadback(graphicsDevice* device, uint32_t frameCount) {
        const uint32_t uints = core::kPageIdUniqueBufferUints;
        if (readbackRing.size() == frameCount && readbackCapacity >= uints) return true;

        // Rebuilt wholesale rather than grown in place. This runs on a viewport
        // resize, which already destroys and recreates every G-buffer target, and
        // the ring's contents are a frame of stale visibility that is worth
        // nothing -- there is no migration to get right.
        //
        // ⚠️ AND IT NO LONGER DEPENDS ON THE VIEWPORT AT ALL. The slot holds the
        // COMPACT list the dedup pass produced, which is a fixed 16 KiB whatever
        // the resolution -- so the per-slot tile count that used to have to be
        // remembered alongside it (a slot written before a resize held a
        // different number of entries than this frame's) is gone with it. That
        // was a real hazard: reading a stale slot with the new count walked off
        // the end of the meaningful data.
        readbackRing.clear();
        readbackRing.resize(frameCount);
        ringPrimed.assign(frameCount, false);
        readbackCapacity = uints;

        const size_t bytes = static_cast<size_t>(uints) * sizeof(uint32_t);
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

    void PageIdFeedbackPass::drainReadback(uint32_t index) {
        if (index >= readbackRing.size() || !ringPrimed[index]) return;

        // ══ MEASURED, BECAUSE "IS THE READBACK STALLING" IS A REAL QUESTION ══
        //
        // This is the one place in the feedback path where the CPU touches
        // memory the GPU writes, so it is the one place a stall could hide. It
        // cannot stall by construction -- the slot being read is the one about
        // to be OVERWRITTEN, whose fence the renderer waited on before it let
        // anything record into it, and gpuBuffer::mapForRead() is a plain Map()
        // with a read range and no wait. But "cannot by construction" is an
        // argument, and a number is a fact. Reported through the pass's own
        // counter so a heartbeat can print it beside the bake's.
        const auto drainStart = std::chrono::steady_clock::now();
        struct ScopedDrainTimer {
            uint64_t& out;
            uint64_t& peak;
            std::chrono::steady_clock::time_point start;
            ~ScopedDrainTimer() {
                out = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count());
                peak = (out > peak) ? out : peak;
            }
        } drainTimer{ lastDrainMicros, peakDrainMicros, drainStart };

        const size_t bytes = static_cast<size_t>(core::kPageIdUniqueBufferUints) * sizeof(uint32_t);
        const uint32_t* mapped = static_cast<const uint32_t*>(readbackRing[index]->mapForRead(bytes));
        if (!mapped) return;

        // [0] is how many unique pairs the frame WANTED, which can exceed what
        // the list holds -- the dedup shader counts before it bounds, precisely
        // so this can tell "the buffer is too small" from "the frame was quiet".
        const uint32_t wanted = mapped[0];
        const uint32_t kept   = std::min(wanted, core::kPageIdMaxUnique);

        scratchIds.assign(mapped + 1, mapped + 1 + kept);
        readbackRing[index]->unmapAfterRead();

        if (wanted > core::kPageIdMaxUnique && !warnedOverflow) {
            warnedOverflow = true;
            LOG_WARN("[PageIdFeedback] a frame named {} unique (chunk, LOD) requests against a "
                     "{}-entry list; the surplus is dropped. Chunks that are not reported are "
                     "merely not refreshed, so this degrades the eviction ranking rather than "
                     "breaking it -- but raise core::kPageIdMaxUnique if it persists.",
                     wanted, core::kPageIdMaxUnique);
        }

        // ══ WHAT THE CPU RECEIVES IS NOW A SET, NOT A FRAME OF PIXELS ════════
        //
        // This used to hand over the raw per-tile buffer, sentinels included, on
        // the grounds that de-duplicating here would be the same work the arena
        // does anyway against its residency map. That was true and it was the
        // wrong place to stop: the arena's map is a hash lookup per entry, and
        // at 1080p there are 32,400 entries a frame naming a few thousand
        // distinct chunks. The GPU can collapse them for the cost of one atomic
        // per tile, in parallel, before the copy -- which also cuts the copy
        // from 127 KiB to 16 KiB.
        //
        // Sentinels are gone too: the dedup pass never inserts kPageIdNone, so
        // the sky no longer takes up most of the list.
        voxelManager->submitPageVisibility(scratchIds.data(), kept);

        // Self-contained rather than plumbed out to the editor's heartbeat: the
        // question this answers ("is the readback stalling") is asked about this
        // pass and nothing else, and a hook through the voxel manager for one
        // diagnostic would outlive the question. Every 300 drains is roughly
        // once every five seconds.
        if ((++drainCount % 300u) == 0u) {
            LOG_INFO("[PageIdFeedback] drain {} us (peak {} us) for {} unique requests -- "
                     "the map is of a slot the renderer already fenced, so this should be "
                     "microseconds and flat",
                     lastDrainMicros, peakDrainMicros, kept);
        }
    }

    void PageIdFeedbackPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        const uint32_t tilesX = (ctx.renderWidth  + kTileSize - 1) / kTileSize;
        const uint32_t tilesY = (ctx.renderHeight + kTileSize - 1) / kTileSize;
        const uint32_t tiles  = tilesX * tilesY;
        if (tiles == 0) return;

        const uint32_t frameCount = ctx.device->getSettings().frameCount;
        if (!ensureReadback(ctx.device, frameCount)) return;

        const uint32_t slot = ctx.frameIndex % frameCount;

        // ⚠️ BEFORE the dispatch that overwrites it, and on the CPU rather than
        // in the pass body. This slot holds what was written frameCount frames
        // ago; the renderer waited on that frame's fence before it let anything
        // record into this slot, so the bytes are there and no wait is needed.
        // Draining it after the copy below would read this frame's dispatch,
        // which has not run.
        drainReadback(slot);

        struct FeedbackData {
            rgResourceHandle worldPos;
            rgResourceHandle pageIds;
            rgResourceHandle hashTable;
            rgResourceHandle unique;
        };

        graph.addPass<FeedbackData>("PageId_Feedback",
            [&](rgBuilder& builder, FeedbackData& data) {
                data.worldPos = builder.getTexture("GBuffer_WorldPos");

                bufferDesc desc = bufferDesc::structured(tiles, sizeof(uint32_t), /*uav*/ true);
                data.pageIds = builder.createBuffer("PageIdFeedback", desc);

                // The probe table and the compact list. Both are fixed size --
                // they are a property of the packing, not of the viewport -- and
                // both are transient: nothing outside this pass reads them
                // except the debug view, which imports the same handles.
                data.hashTable = builder.createBuffer("PageIdDedupTable",
                    bufferDesc::structured(core::kPageIdHashSlots, sizeof(uint32_t), /*uav*/ true));
                data.unique = builder.createBuffer("PageIdUnique",
                    bufferDesc::structured(core::kPageIdUniqueBufferUints, sizeof(uint32_t), /*uav*/ true));

                builder.readCompute(data.worldPos);
                builder.writeCompute(data.pageIds);
                builder.writeCompute(data.hashTable);
                builder.writeCompute(data.unique);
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

                // ...and the camera and the band table, which is what lets the
                // shader report a CASCADE as well as a chunk. Read from the
                // voxel manager rather than from ctx: these have to be the SAME
                // camera and the SAME bands extractRenderData() grouped the draw
                // lists with, or the LOD reported here is for a different
                // instant than the LOD on screen and the loop measures its own
                // latency. See VoxelRenderManager::PageFeedbackBands.
                const compute::render::PageFeedbackBands& bands = voxelManager->pageFeedbackBands();
                voxelData.cameraPos = bands.cameraPos;

                // Every cascade, not three named ones. The copy is bounded by
                // the SMALLER of the two lengths on purpose: the cbuffer's
                // table is rounded up to whole float4 rows and the engine's is
                // exactly SVO_MAX_LODS, so neither is allowed to size the loop
                // on its own. Whatever is left over stays zero, which the
                // shader reads as "the table ends here".
                constexpr size_t kRows = sizeof(voxelData.lodMaxWorld) / sizeof(float);
                const size_t bandCount = std::min<size_t>(kRows, compute::svo::SVO_MAX_LODS);
                for (size_t lod = 0; lod < bandCount; ++lod) {
                    voxelData.lodMaxWorld[lod] = bands.lodMaxWorld[lod];
                }

                // Which cascades index their page table by GROUP. Published with
                // the bands and for the same reason: the identity this pass
                // reports has to be the one the pager it feeds is keyed by, and
                // the two disagreeing marks an unrelated region of the world
                // visible rather than failing.
                voxelData.coarseCascadeMask = bands.coarseCascadeMask;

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
                // THE DEDUPLICATION -- THREE DISPATCHES, ONE PASS
                //
                // In one graph pass rather than three because the graph's unit
                // of synchronisation is a pass and these three are strictly
                // ordered against each other on the same resources: it would
                // schedule exactly this, with more bookkeeping. The barriers
                // between them are therefore spelled out.
                //
                // ⚠️ A UAV BARRIER, NOT A TRANSITION. Every buffer here stays in
                // UNORDERED_ACCESS throughout; what has to be waited for is the
                // WRITES, and a transition barrier between two identical states
                // is a no-op the debug layer will happily let past.
                // ==========================================================
                gpuResource* hashRes   = rgCtx.getResource(data.hashTable);
                gpuResource* uniqueRes = rgCtx.getResource(data.unique);
                gpuResource* tileRes   = rgCtx.getResource(data.pageIds);
                if (!hashRes || !uniqueRes || !tileRes) return;

                auto uavBarrier = [&cmdList](gpuResource* a, gpuResource* b) {
                    D3D12_RESOURCE_BARRIER barriers[2] = {};
                    barriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                    barriers[0].UAV.pResource = a->getNative();
                    barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                    barriers[1].UAV.pResource = b->getNative();
                    cmdList.getGraphicsCommandList()->ResourceBarrier(2, barriers);
                };

                PushConstants dedupConstants = {};
                dedupConstants.vbIdx      = rgCtx.getUavIndex(data.pageIds);
                dedupConstants.chunkId    = rgCtx.getUavIndex(data.hashTable);
                dedupConstants.materialId = rgCtx.getUavIndex(data.unique);
                dedupConstants.extraData  = tiles;

                uavBarrier(tileRes, uniqueRes);   // the feedback dispatch's writes

                cmdList.setPipelineState(dedupClearPso.Get());
                cmdList.getGraphicsCommandList()->SetComputeRoot32BitConstants(
                    0, sizeof(PushConstants) / 4, &dedupConstants, 0);
                cmdList.dispatch((core::kPageIdHashSlots + 63) / 64, 1, 1);

                uavBarrier(hashRes, uniqueRes);   // ...and the clear's

                cmdList.setPipelineState(dedupPso.Get());
                cmdList.getGraphicsCommandList()->SetComputeRoot32BitConstants(
                    0, sizeof(PushConstants) / 4, &dedupConstants, 0);
                cmdList.dispatch((tiles + 63) / 64, 1, 1);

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
                //
                // It is the COMPACT LIST that is copied now, not the per-tile
                // buffer: a fixed 16 KiB whatever the viewport, against 127 KiB
                // of mostly duplicates at 1080p.
                // ==========================================================
                gpuResource* src = uniqueRes;
                if (slot >= readbackRing.size()) return;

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
                    static_cast<UINT64>(core::kPageIdUniqueBufferUints) * sizeof(uint32_t));

                std::swap(toCopy.Transition.StateBefore, toCopy.Transition.StateAfter);
                cmdList.getGraphicsCommandList()->ResourceBarrier(1, &toCopy);

                ringPrimed[slot] = true;
            }
        );
    }

    void PageIdFeedbackPass::destroy() {
        pso.Reset();
        dedupClearPso.Reset();
        dedupPso.Reset();
        readbackRing.clear();
        ringPrimed.clear();
        readbackCapacity = 0;
        LOG_INFO("PageIdFeedbackPass destroyed.");
    }

}
