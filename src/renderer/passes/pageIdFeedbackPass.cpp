#include "core/vgTrace.h"
#include "renderer/passes/pageIdFeedbackPass.h"
#include "renderer/passes/iRenderPipeline.h"

#include "core/logger.h"
#include "core/pageIdFeedback.h"
#include "core/renderContracts.h"
#ifdef VOXEL_DX12_ONLY
#include "dxcompute/sectionClip.h"
#endif

#include <algorithm>
#include <chrono>

namespace renderer {
    PageIdFeedbackPass::PageIdFeedbackPass(compute::render::VoxelRenderManager* voxelRenderer)
        : iRenderPass("PageIdFeedbackPass"), voxelManager(voxelRenderer) {}

    bool PageIdFeedbackPass::isEnabled(const RenderContext& ) const {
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

        if (rasterLodPath()) {
            if (!rasterTrace.open())
                LOG_ERROR("[RasterLOD] Failed to open trace {}", rasterLodPath());
            rasterPso = pManager->getComputePSO("RasterLodTracePSO", {path, L"CSRastLod", L"cs_6_2", {}});
        }

        LOG_INFO("PageIdFeedbackPass initialized ({}x{} downsample, deduplicated to at most {} "
                 "unique (chunk, LOD) requests per frame).",
                 kTileSize, kTileSize, core::kPageIdMaxUnique);
    }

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

        readbackRing.clear();
        readbackRing.resize(frameCount);
        ringPrimed.assign(frameCount, false);
        epochs.assign(frameCount, 0);
        readbackCapacity = uints;

        const size_t bytes = static_cast<size_t>(uints) * sizeof(uint32_t);
        for (uint32_t i = 0; i < frameCount; ++i) {
            readbackRing[i] = std::make_unique<rhi::gpuBuffer>();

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

    bool PageIdFeedbackPass::ensureTileReadback(graphicsDevice* device, uint32_t frameCount,
                                                uint32_t tiles) {
        if (tileRing.size() == frameCount && tileCapacity >= tiles) return true;

        tileRing.clear();
        tilePrimed.assign(frameCount, false);
        tileRingX.assign(frameCount, 0);
        tileRingY.assign(frameCount, 0);
        tileRingW.assign(frameCount, 0);
        tileRingH.assign(frameCount, 0);
        tileRing.resize(frameCount);
        if (rasterPso) rasterSources.resize(frameCount);
        tileCapacity = tiles;

        const size_t bytes = static_cast<size_t>(tiles) * sizeof(uint32_t);
        for (uint32_t i = 0; i < frameCount; ++i) {
            tileRing[i] = std::make_unique<rhi::gpuBuffer>();
            if (!tileRing[i]->create(device->getAllocator(), bytes,
                                     D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)) {
                LOG_WARN("[PageIdFeedback] could not allocate the tile readback slot {} ({} "
                         "bytes); the screen-space picker will have no data. The feedback "
                         "loop itself is unaffected.", i, bytes);
                tileRing.clear();
                tileCapacity = 0;
                return false;
            }
            tileRing[i]->setName("PageIdTileReadback_" + std::to_string(i));
        }
        return true;
    }

    void PageIdFeedbackPass::drainTileReadback(uint32_t index, bool current) {
        if (index >= tileRing.size() || !tilePrimed[index]) return;

        const uint32_t tilesX = tileRingX[index];
        const uint32_t tilesY = tileRingY[index];
        const uint32_t tiles  = tilesX * tilesY;
        if (tiles == 0) return;

        const size_t words = tiles + (rasterPso ? size_t(tilesX) * tileRingH[index] + 4 : 0u);
        const size_t bytes = words * sizeof(uint32_t);
        const uint32_t* mapped = static_cast<const uint32_t*>(tileRing[index]->mapForRead(bytes));
        if (!mapped) return;

        if (rasterPso) rasterTrace.record(rasterSources[index], mapped + tiles);
#ifndef VOXEL_DX12_ONLY
        if (current) scratchTiles.assign(mapped, mapped + tiles);
#else
        (void)current;
#endif
        tileRing[index]->unmapAfterRead();

#ifndef VOXEL_DX12_ONLY
        if (current)
            voxelManager->submitPageIdTiles(scratchTiles.data(), tilesX, tilesY, kTileSize,
                                            tileRingW[index], tileRingH[index]);
#endif
    }

    void PageIdFeedbackPass::drainReadback(uint32_t index) {
        if (index >= readbackRing.size() || !ringPrimed[index]) return;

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

        voxelManager->submitPageVisibility(scratchIds.data(), kept);

        if ((++drainCount % 300u) == 0u) {
            LOG_INFO("[PageIdFeedback] drain {} us (peak {} us) for {} unique requests -- "
                     "the map is of a slot the renderer already fenced, so this should be "
                     "microseconds and flat",
                     lastDrainMicros, peakDrainMicros, kept);
        }
    }

    void PageIdFeedbackPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        vgtrace::Scope prepare("Prepare PageID");
        const core::FeedbackGrid grid{ctx.renderWidth,ctx.renderHeight,kTileSize};
        if (!grid.valid()) return;
        // A -> B -> A can reuse the same ring slot. Invalidate *all*
        // observations, even when B fits the existing allocation.
        if (viewportPixels != grid.packedPixels()) {
            viewportPixels = grid.packedPixels();
            std::fill(ringPrimed.begin(),ringPrimed.end(),false);
            std::fill(tilePrimed.begin(),tilePrimed.end(),false);
        }
        // This projection belongs to the same viewport as the PageIDs.
        // Consume it on the next camera sweep, without a GPU readback.
        const float focal = .5f * ctx.renderHeight * DirectX::XMVectorGetY(ctx.projMatrix.r[1]);
#ifdef VOXEL_DX12_ONLY
        voxelManager->focalPixels = focal;
#else
        voxelManager->geometry()->setFocalPixels(focal);
#endif
        const uint32_t tilesX = grid.columns(), tilesY = grid.rows();
        const uint32_t tiles = grid.area();

        const uint32_t frameCount = ctx.device->getSettings().frameCount;
        if (!ensureReadback(ctx.device, frameCount)) return;

        const uint32_t slot = ctx.frameIndex % frameCount;

        // Never import a delayed read from a retired grid or camera cut.
        const bool current = epochs[slot] == voxelManager->feedbackEpoch();
        if (vgtrace::stream()) producingFrames.resize(frameCount);
        if (current) {
            vgtrace::Scope drain("Read PageID",vgtrace::stream() ? producingFrames[slot] : 0);
            drainReadback(slot);
        }
        const uint32_t words = grid.pageWords(rasterPso.Get() != nullptr);
#ifdef VOXEL_DX12_ONLY
        const bool captureTiles = rasterPso.Get() != nullptr;
#else
        const bool captureTiles = true;
#endif
        if (captureTiles && ensureTileReadback(ctx.device, frameCount, words) && (current || rasterPso))
            drainTileReadback(slot, current);

        struct FeedbackData {
            rgResourceHandle worldPos;
            rgResourceHandle pageIds;
            rgResourceHandle hashTable;
            rgResourceHandle unique;
        };

        graph.addPass<FeedbackData>("PageId_Feedback",
            [&](rgBuilder& builder, FeedbackData& data) {
                data.worldPos = builder.getTexture("GBuffer_WorldPos");

                bufferDesc desc = bufferDesc::structured(words, sizeof(uint32_t),  true);
                data.pageIds = builder.createBuffer("PageIdFeedback", desc);

                data.hashTable = builder.createBuffer("PageIdDedupTable",
                    bufferDesc::structured(core::kPageIdHashSlots, sizeof(uint32_t),  true));
                data.unique = builder.createBuffer("PageIdUnique",
                    bufferDesc::structured(core::kPageIdUniqueBufferUints, sizeof(uint32_t),  true));

                builder.readCompute(data.worldPos);
                builder.writeCompute(data.pageIds);
                builder.writeCompute(data.hashTable);
                builder.writeCompute(data.unique);
            },
            [this, ctx, grid, tilesX, tilesY, tiles, words, slot](const FeedbackData& data,
                                                     rgExecutionContext& rgCtx,
                                                     d3d12CommandList& cmdList) {
                vgtrace::Scope record("Record PageID");
                cmdList.setPipelineState(pso.Get());
                cmdList.setComputeRootSignature(rootSignature);
                cmdList.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());

                auto config = voxelManager->getWorldConfig();
                VoxelWorldData voxelData = {};
                voxelData.gridDimensionsX = config.gridX;
                voxelData.gridDimensionsY = config.gridY;
                voxelData.gridDimensionsZ = config.gridZ;
                voxelData.voxelPageSize   = compute::svo::SVO_PAGE_DIM;
                voxelData.worldMin        = config.worldMin;
                voxelData.voxelSize       = config.getVoxelSizeX();

                const compute::render::PageFeedbackBands& bands = voxelManager->pageFeedbackBands();
                voxelData.cameraPos = bands.cameraPos;

                constexpr size_t kRows = sizeof(voxelData.lodMaxWorld) / sizeof(float);
                const size_t bandCount = std::min<size_t>(kRows, compute::svo::SVO_MAX_LODS);
                for (size_t lod = 0; lod < bandCount; ++lod) {
                    voxelData.lodMaxWorld[lod] = bands.lodMaxWorld[lod];
                }

                voxelData.coarseCascadeMask = bands.coarseCascadeMask;
#ifdef VOXEL_DX12_ONLY
                voxelData.sectionClip = dxcompute::sectionClip();
                const dxcompute::BoxClip box(core::fields::overlay().box);
                voxelData.isolationLo = box.lo;
                voxelData.isolationHi = box.hi;
#endif

                ctx.bindComputeVoxelWorldData(cmdList, voxelData);

                const uint32_t jx = std::min<uint32_t>(
                    kTileSize - 1, static_cast<uint32_t>(halton(static_cast<uint32_t>(ctx.absoluteFrameCount), 2) * kTileSize));
                const uint32_t jy = std::min<uint32_t>(
                    kTileSize - 1, static_cast<uint32_t>(halton(static_cast<uint32_t>(ctx.absoluteFrameCount), 3) * kTileSize));

                PushConstants constants = {};
                constants.vbIdx      = rgCtx.getSrvIndex(data.worldPos);
                constants.chunkId    = rgCtx.getUavIndex(data.pageIds);
                constants.materialId = jx | (jy << 16);
                constants.extraData  = grid.packedPixels();
                cmdList.getGraphicsCommandList()->SetComputeRoot32BitConstants(
                    0, sizeof(PushConstants) / 4, &constants, 0);

                cmdList.dispatch(grid.groupsX(), grid.groupsY(), 1);

                if (rasterPso) {
                    // Independent, disjoint writes. The existing UAV barrier below
                    // orders both dispatches before deduplication and readback.
                    constants.materialId = tiles;
                    constants.extraData = ctx.renderWidth | (ctx.renderHeight << 16);
                    cmdList.setPipelineState(rasterPso.Get());
                    cmdList.getGraphicsCommandList()->SetComputeRoot32BitConstants(
                        0, sizeof(PushConstants) / 4, &constants, 0);
                    cmdList.dispatch((tilesX + 7) / 8, (ctx.renderHeight + 7) / 8, 1);
                }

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
                    vgtrace::barriers(cmdList.getGraphicsCommandList(),2, barriers);
                };

                PushConstants dedupConstants = {};
                dedupConstants.vbIdx      = rgCtx.getUavIndex(data.pageIds);
                dedupConstants.chunkId    = rgCtx.getUavIndex(data.hashTable);
                dedupConstants.materialId = rgCtx.getUavIndex(data.unique);
                dedupConstants.extraData  = tiles;

                uavBarrier(tileRes, uniqueRes);

                cmdList.setPipelineState(dedupClearPso.Get());
                cmdList.getGraphicsCommandList()->SetComputeRoot32BitConstants(
                    0, sizeof(PushConstants) / 4, &dedupConstants, 0);
                cmdList.dispatch((core::kPageIdHashSlots + 63) / 64, 1, 1);

                uavBarrier(hashRes, uniqueRes);

                cmdList.setPipelineState(dedupPso.Get());
                cmdList.getGraphicsCommandList()->SetComputeRoot32BitConstants(
                    0, sizeof(PushConstants) / 4, &dedupConstants, 0);
                const uint32_t groups = (tiles + 63) / 64;
                cmdList.dispatch(std::min(65535u, groups), (groups + 65534u) / 65535u, 1);

                gpuResource* src = uniqueRes;
                if (slot >= readbackRing.size()) return;

                D3D12_RESOURCE_BARRIER toCopy = {};
                toCopy.Type  = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                toCopy.Transition.pResource   = src->getNative();
                toCopy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                toCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                toCopy.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
                vgtrace::barriers(cmdList.getGraphicsCommandList(),1, &toCopy);

                cmdList.getGraphicsCommandList()->CopyBufferRegion(
                    readbackRing[slot]->getNative(), 0,
                    src->getNative(), 0,
                    static_cast<UINT64>(core::kPageIdUniqueBufferUints) * sizeof(uint32_t));

                std::swap(toCopy.Transition.StateBefore, toCopy.Transition.StateAfter);
                vgtrace::barriers(cmdList.getGraphicsCommandList(),1, &toCopy);

                ringPrimed[slot] = true;
                epochs[slot] = voxelManager->feedbackEpoch();
                if (vgtrace::stream()) producingFrames[slot]=ctx.absoluteFrameCount;

                if (slot < tileRing.size() && tileCapacity >= words) {
                    D3D12_RESOURCE_BARRIER tileToCopy = toCopy;
                    tileToCopy.Transition.pResource   = tileRes->getNative();
                    tileToCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                    tileToCopy.Transition.StateAfter  = D3D12_RESOURCE_STATE_COPY_SOURCE;
                    vgtrace::barriers(cmdList.getGraphicsCommandList(),1, &tileToCopy);

                    cmdList.getGraphicsCommandList()->CopyBufferRegion(
                        tileRing[slot]->getNative(), 0,
                        tileRes->getNative(), 0,
                        static_cast<UINT64>(words) * sizeof(uint32_t));

                    std::swap(tileToCopy.Transition.StateBefore, tileToCopy.Transition.StateAfter);
                    vgtrace::barriers(cmdList.getGraphicsCommandList(),1, &tileToCopy);

                    if (rasterPso) {
                        auto& source = rasterSources[slot];
                        source.frame = ctx.absoluteFrameCount;
                        source.epoch = epochs[slot];
                        source.width = ctx.renderWidth;
                        source.height = ctx.renderHeight;
                        source.phase = g_taaEnabled.asBool() ? uint32_t(source.frame % 16) : 16u;
                        static_assert(sizeof(ctx.viewMatrix) == 16 * sizeof(float));
                        std::memcpy(source.camera.data(), &ctx.viewMatrix, sizeof(ctx.viewMatrix));
                        std::memcpy(source.camera.data()+16, &ctx.projMatrix, sizeof(ctx.projMatrix));
                    }
                    tilePrimed[slot] = true;
                    tileRingX[slot]  = tilesX;
                    tileRingY[slot]  = tilesY;
                    tileRingW[slot]  = ctx.renderWidth;
                    tileRingH[slot]  = ctx.renderHeight;
                }
            }
        );
    }

    void PageIdFeedbackPass::destroy() {
        pso.Reset();
        rasterPso.Reset();
        rasterSources.clear();
        dedupClearPso.Reset();
        dedupPso.Reset();
        readbackRing.clear();
        ringPrimed.clear();
        readbackCapacity = 0;
        tileRing.clear();
        tilePrimed.clear();
        tileRingX.clear();
        tileRingY.clear();
        tileRingW.clear();
        tileRingH.clear();
        tileCapacity = 0;
        LOG_INFO("PageIdFeedbackPass destroyed.");
    }

}
