

#include <gtest/gtest.h>

#include "compute/memory/meshBlockAllocator.h"
#include "compute/svo/voxelBakePipeline.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/meshResolution.h"
#include "compute/svo/pingPongMeshCache.h"
#include "core/renderContracts.h"
#include "support/headless_gpu.h"
#include "support/mc_test_scene.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace {
}

using compute::memory::MeshBlockAlloc;
using compute::memory::MeshBlockAllocator;

TEST(MeshBlockAllocator, ClassTableIsStrictlyIncreasingAndCovers) {
    const auto& classes = MeshBlockAllocator::sizeClasses();
    ASSERT_EQ(classes.size(), MeshBlockAllocator::kClassCount);

    for (size_t i = 1; i < classes.size(); ++i) {
        EXPECT_GT(classes[i], classes[i - 1]) << "class table must be strictly increasing at " << i;

        EXPECT_LE(static_cast<double>(classes[i]) / classes[i - 1], 1.34)
            << "gap between class " << (i - 1) << " and " << i << " is too wide";
    }
}

TEST(MeshBlockAllocator, RoundsUpToTheFirstClassThatFits) {
    EXPECT_EQ(MeshBlockAllocator::classCapacity(MeshBlockAllocator::classIndexFor(1)), 64u);
    EXPECT_EQ(MeshBlockAllocator::classCapacity(MeshBlockAllocator::classIndexFor(64)), 64u);
    EXPECT_EQ(MeshBlockAllocator::classCapacity(MeshBlockAllocator::classIndexFor(65)), 80u);
    EXPECT_EQ(MeshBlockAllocator::classCapacity(MeshBlockAllocator::classIndexFor(7716)), 8192u);

    EXPECT_EQ(MeshBlockAllocator::classIndexFor(0), MeshBlockAllocator::kNoClass);
    EXPECT_EQ(MeshBlockAllocator::classIndexFor(131073), MeshBlockAllocator::kNoClass);
}

TEST(MeshBlockAllocator, BlocksDoNotOverlap) {
    MeshBlockAllocator allocator;
    allocator.initialize(1 << 20);

    std::vector<MeshBlockAlloc> blocks;
    for (uint32_t i = 0; i < 200; ++i) {
        blocks.push_back(allocator.allocate(50 + (i * 137) % 9000));
        ASSERT_TRUE(blocks.back().valid()) << "allocation " << i << " failed with a fresh pool";
    }

    for (size_t a = 0; a < blocks.size(); ++a) {
        for (size_t b = a + 1; b < blocks.size(); ++b) {
            const uint32_t aStart = blocks[a].firstVertex, aEnd = aStart + blocks[a].capacity;
            const uint32_t bStart = blocks[b].firstVertex, bEnd = bStart + blocks[b].capacity;
            ASSERT_TRUE(aEnd <= bStart || bEnd <= aStart)
                << "blocks " << a << " and " << b << " overlap";
        }
    }
}

TEST(MeshBlockAllocator, FreeingReturnsCapacityAndReusesIt) {
    MeshBlockAllocator allocator;
    allocator.initialize(1 << 16);

    const MeshBlockAlloc first = allocator.allocate(1000);
    ASSERT_TRUE(first.valid());
    const uint32_t offset = first.firstVertex;

    allocator.free(first);
    EXPECT_EQ(allocator.stats().liveBlocks, 0u);
    EXPECT_EQ(allocator.stats().liveVertices, 0u);
    EXPECT_EQ(allocator.stats().reservedVertices, 0u);

    const MeshBlockAlloc second = allocator.allocate(1000);
    EXPECT_EQ(second.firstVertex, offset) << "a recycled block of the right class must be preferred over the tail";
}

TEST(MeshBlockAllocator, AccountingIsLeakFreeAcrossChurn) {
    MeshBlockAllocator allocator;
    allocator.initialize(1 << 20);

    std::vector<MeshBlockAlloc> live;
    for (uint32_t round = 0; round < 40; ++round) {
        for (uint32_t i = 0; i < 20; ++i) {
            MeshBlockAlloc block = allocator.allocate(100 + (round * 31 + i * 617) % 12000);
            if (block.valid()) live.push_back(block);
        }

        for (uint32_t i = 0; i < 10 && !live.empty(); ++i) {
            allocator.free(live.front());
            live.erase(live.begin());
        }
    }

    for (const MeshBlockAlloc& block : live) allocator.free(block);
    live.clear();

    const auto& stats = allocator.stats();
    EXPECT_EQ(stats.liveBlocks, 0u);
    EXPECT_EQ(stats.liveVertices, 0u);
    EXPECT_EQ(stats.reservedVertices, 0u);

    EXPECT_EQ(stats.freeListVertices + stats.tailVertices, stats.poolVertices)
        << "capacity went missing: the pool leaks across allocate/free cycles";
}

TEST(MeshBlockAllocator, ExhaustedPoolFailsRatherThanOverlapping) {
    MeshBlockAllocator allocator;
    allocator.initialize(4096);

    std::vector<MeshBlockAlloc> blocks;
    while (true) {
        MeshBlockAlloc block = allocator.allocate(1000);
        if (!block.valid()) break;
        blocks.push_back(block);
        ASSERT_LE(block.firstVertex + block.capacity, 4096u) << "allocation ran past the end of the pool";
    }

    EXPECT_EQ(blocks.size(), 4u);
    EXPECT_GT(allocator.stats().failedRequests, 0u);
}

TEST(MeshBlockAllocator, FallsBackToALargerClassWhenTheTailIsGone) {
    MeshBlockAllocator allocator;
    allocator.initialize(2048);

    const MeshBlockAlloc large = allocator.allocate(2048);
    ASSERT_TRUE(large.valid());
    allocator.free(large);

    const MeshBlockAlloc tiny = allocator.allocate(100);
    ASSERT_TRUE(tiny.valid());
    EXPECT_EQ(tiny.capacity, 2048u);
    EXPECT_EQ(tiny.vertexCount, 100u);

    allocator.free(tiny);
    const MeshBlockAlloc again = allocator.allocate(2000);
    EXPECT_TRUE(again.valid()) << "the large block was returned to the wrong free list";
}

namespace {
    compute::render::MeshRun fakeRun(uint32_t vertices) {
        compute::render::MeshRun run;
        run.firstVertex = 0;
        run.vertexCount = vertices;
        run.capacity    = vertices;
        return run;
    }

    compute::render::PendingResolution emptyPending(uint32_t macroIdx, uint64_t generation) {
        compute::render::PendingResolution pending;
        pending.macroIdx   = macroIdx;
        pending.generation = generation;
        pending.lodMask    = 0x7;
        return pending;
    }

    void publishInto(compute::render::MeshResolution& resolution,
                     const compute::render::PendingResolution& pending) {
        std::vector<compute::render::ReleasedRun> released;
        resolution.publish(pending, released);
    }
}

TEST(MeshCacheEmptyMemo, AChunkThatBakedToNothingIsRememberedAtItsGeneration) {
    compute::render::MeshResolution resolution;
    publishInto(resolution, emptyPending(42, 7));

    EXPECT_EQ(resolution.find(42), nullptr);
    EXPECT_EQ(resolution.residentChunks(), 0u);

    EXPECT_TRUE(resolution.isKnownEmptyAt(42, 7));
    EXPECT_EQ(resolution.knownEmptyChunks(), 1u);
}

TEST(MeshCacheEmptyMemo, TheMemoDoesNotAnswerForALaterGeneration) {
    compute::render::MeshResolution resolution;
    publishInto(resolution, emptyPending(42, 7));

    EXPECT_TRUE(resolution.isKnownEmptyAt(42, 7));
    EXPECT_FALSE(resolution.isKnownEmptyAt(42, 8))
        << "the memo answered for a generation it was not taken at, so an edited chunk "
           "would never be re-baked";
    EXPECT_FALSE(resolution.isKnownEmptyAt(43, 7)) << "a chunk nothing has baked reads as known-empty";
}

TEST(MeshCacheEmptyMemo, PublishingGeometryRetractsTheMemo) {
    compute::render::MeshResolution resolution;
    publishInto(resolution, emptyPending(42, 7));
    ASSERT_TRUE(resolution.isKnownEmptyAt(42, 7));

    compute::render::PendingResolution grown = emptyPending(42, 8);
    grown.lod[0] = fakeRun(1200);
    publishInto(resolution, grown);

    EXPECT_NE(resolution.find(42), nullptr);
    EXPECT_FALSE(resolution.isKnownEmptyAt(42, 8));
    EXPECT_FALSE(resolution.isKnownEmptyAt(42, 7))
        << "a stale memo survived the bake that disproved it";
    EXPECT_EQ(resolution.knownEmptyChunks(), 0u);
}

TEST(MeshCacheEmptyMemo, EvictingAndClearingBothDropTheMemo) {
    compute::render::MeshResolution resolution;
    publishInto(resolution, emptyPending(42, 7));
    publishInto(resolution, emptyPending(43, 7));
    ASSERT_EQ(resolution.knownEmptyChunks(), 2u);

    std::vector<compute::render::ReleasedRun> released;
    resolution.evict(42, released);
    EXPECT_FALSE(resolution.isKnownEmptyAt(42, 7));
    EXPECT_TRUE(resolution.isKnownEmptyAt(43, 7)) << "evicting one chunk dropped another's memo";

    resolution.clear();
    EXPECT_EQ(resolution.knownEmptyChunks(), 0u);
}

namespace {
constexpr uint32_t kGrid = 4;
constexpr uint32_t kDim  = 32;

uint8_t densityAt(uint32_t wx, uint32_t wy, uint32_t wz) {
    const float cx = kGrid * kDim * 0.5f;
    const float dx = wx - cx, dy = wy - cx, dz = wz - cx;
    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    return mc_test_scene::encodeDensity(40.0f - dist);
}

}

class VoxelBakePipelineTest : public test_gpu::HeadlessGraphicsTest {
protected:
    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;
    compute::render::PingPongMeshCache cache;
    compute::render::MeshResolution     resolution;
    compute::svo::VoxelBakePipeline pipeline;
    CUdeviceptr dMipChunkList = 0;

    virtual uint32_t chooseCapacity() const { return 1 << 20; }

    void SetUp() override {
        test_gpu::HeadlessGraphicsTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        cuda = new CudaManager();
        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device.";
        }

        compute::svo::SvoWorldConfig config{};
        config.worldMin = { 0.0f, 0.0f, 0.0f };
        config.worldMax = { (float)(kGrid * kDim), (float)(kGrid * kDim), (float)(kGrid * kDim) };
        config.gridX = config.gridY = config.gridZ = kGrid;
        ASSERT_TRUE(svo.initialize(cuda, kGrid * kGrid * kGrid, config));

        CUstream stream = cuda->getAsyncStream();
        std::vector<uint8_t> page((size_t)kDim * kDim * kDim);
        std::vector<compute::svo::RockChunkParams> chunkList;

        for (uint32_t cy = 0; cy < kGrid; ++cy) {
            for (uint32_t cz = 0; cz < kGrid; ++cz) {
                for (uint32_t cx = 0; cx < kGrid; ++cx) {
                    for (uint32_t ly = 0; ly < kDim; ++ly)
                        for (uint32_t lz = 0; lz < kDim; ++lz)
                            for (uint32_t lx = 0; lx < kDim; ++lx)
                                page[mc_test_scene::voxelIndex(lx, ly, lz)] =
                                    densityAt(cx * kDim + lx, cy * kDim + ly, cz * kDim + lz);

                    compute::svo::PageHandle* handle = svo.allocPage(cx, cy, cz);
                    ASSERT_NE(handle, nullptr);
                    const CUdeviceptr dst = svo.getVoxelPool(0) +
                        (size_t)handle->pageIndex * compute::svo::getLodPageBytes(0);
                    ASSERT_EQ(cuMemcpyHtoDAsync(dst, page.data(), page.size(), stream), CUDA_SUCCESS);

                    chunkList.push_back({ (uint16_t)cx, (uint16_t)cy, (uint16_t)cz, 0u, handle->pageIndex, 0u });
                }
            }
        }
        svo.flushTableToGPU(stream);

        const uint32_t count = (uint32_t)chunkList.size();
        const uint32_t listBytes = count * (uint32_t)sizeof(compute::svo::RockChunkParams);
        ASSERT_EQ(cuMemAlloc(&dMipChunkList, listBytes), CUDA_SUCCESS);
        ASSERT_EQ(cuMemcpyHtoDAsync(dMipChunkList, chunkList.data(), listBytes, stream), CUDA_SUCCESS);

        cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            count, 1, 1,  16, 8, 8,  stream,
            dMipChunkList, count, svo.getVoxelPool(0), svo.getVoxelPool(1), 16u);
        cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            count, 1, 1,  8, 8, 8,  stream,
            dMipChunkList, count, svo.getVoxelPool(1), svo.getVoxelPool(2), 8u);

        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        compute::render::PingPongMeshCacheConfig storeConfig;
        storeConfig.bufferVertices = chooseCapacity();
        storeConfig.scratchMB      = 16;
        if (!cache.initialize(cuda, &targets, storeConfig)) {
            GTEST_SKIP() << "SKIPPED: the mesh pool could not be shared with CUDA on this adapter.";
        }

        compute::svo::VoxelBakeConfig bakeConfig;
        bakeConfig.maxChunksPerJob = 8;
        bakeConfig.maxJobsInFlight = 2;
        resolution.setRunSource(&cache);
        ASSERT_TRUE(pipeline.initialize(cuda, &svo, &cache, &resolution, bakeConfig));
    }

    void TearDown() override {
        if (cuda) {
            if (dMipChunkList) { cuMemFree(dMipChunkList); dMipChunkList = 0; }
            pipeline.destroy();
            cache.destroy();
            svo.destroy();
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
        test_gpu::HeadlessGraphicsTest::TearDown();
    }

    uint32_t pumpUntilIdle(uint32_t timeoutMs = 5000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        uint64_t frame = 1;
        uint32_t ticks = 0;

        while (std::chrono::steady_clock::now() < deadline) {
            pipeline.update(frame, frame - 1);
            ++frame;
            ++ticks;
            if (pipeline.stats().dirtyChunks == 0 && pipeline.stats().jobsInFlight == 0) return ticks;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return 0;
    }

    uint32_t pumpUntilIdleAt(uint64_t frameFence, uint64_t completedFence, uint32_t timeoutMs = 5000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        uint32_t ticks = 0;

        while (std::chrono::steady_clock::now() < deadline) {
            pipeline.update(frameFence, completedFence);
            ++ticks;
            if (pipeline.stats().dirtyChunks == 0 && pipeline.stats().jobsInFlight == 0) return ticks;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return 0;
    }
};

TEST_F(VoxelBakePipelineTest, ChunksInOneJobGetTheirOwnBlocks) {
    pipeline.invalidateChunk(2, 2, 2);
    ASSERT_GT(pumpUntilIdle(), 0u);

    struct Seen { uint32_t macroIdx; uint32_t first; uint32_t count; };
    std::vector<Seen> blocks;

    for (uint32_t cy = 1; cy <= 2; ++cy) {
        for (uint32_t cz = 1; cz <= 2; ++cz) {
            for (uint32_t cx = 1; cx <= 2; ++cx) {
                const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;
                const compute::render::ResolutionRecord* record = resolution.find(macroIdx);
                if (!record || !record->lod[0].valid()) continue;

                const compute::render::MeshRun run = resolution.resolveRun(record->lod[0]);
                if (!run.valid()) continue;

                blocks.push_back({ macroIdx, run.firstVertex, run.vertexCount });
            }
        }
    }

    ASSERT_GE(blocks.size(), 2u) << "need at least two chunks with cubes to prove separation";

    for (size_t i = 0; i < blocks.size(); ++i) {
        for (size_t j = i + 1; j < blocks.size(); ++j) {
            const bool disjoint = blocks[i].first + blocks[i].count <= blocks[j].first ||
                                  blocks[j].first + blocks[j].count <= blocks[i].first;
            EXPECT_TRUE(disjoint) << "blocks for macro " << blocks[i].macroIdx
                                  << " and " << blocks[j].macroIdx << " overlap in the shell pool";
        }
    }
}

TEST_F(VoxelBakePipelineTest, ChunksWithNoResidentPageBakeToNothing) {
    const uint32_t cx = 1, cy = 1, cz = 1;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    svo.markPageCompressed((int32_t)cx, (int32_t)cy, (int32_t)cz);
    svo.flushTableToGPU(cuda->getAsyncStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS);

    pipeline.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
    ASSERT_GT(pumpUntilIdle(), 0u) << "the bake never drained -- a launch probably faulted";

    EXPECT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS)
        << "the CUDA context faulted while baking a non-resident chunk";

    const compute::render::ResolutionRecord* record = resolution.find(macroIdx);
    if (record) {
        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
            if (!record->lod[lod].valid()) continue;
            EXPECT_NE(record->fallbackMask & (1u << lod), 0u)
                << "LOD" << lod << ": geometry cached for a chunk with no resident page, "
                   "and not reported as a plug";
        }
    }
}

TEST_F(VoxelBakePipelineTest, InvalidationPullsInTheSevenNegativeNeighbours) {
    pipeline.invalidateChunk(2, 2, 2);
    EXPECT_EQ(pipeline.stats().dirtyChunks, 8u);
    EXPECT_EQ(pipeline.stats().haloChunks, 7u);
}

TEST_F(VoxelBakePipelineTest, HaloIsClippedAtTheGridBoundary) {
    pipeline.invalidateChunk(0, 0, 0);
    EXPECT_EQ(pipeline.stats().dirtyChunks, 1u) << "a corner chunk has no negative neighbours inside the grid";
}

TEST_F(VoxelBakePipelineTest, TheFirstTickDoesNotBlockForTheBake) {
    pipeline.invalidateChunk(2, 2, 2);

    pipeline.update( 1,  0);
    EXPECT_EQ(pipeline.stats().jobsInFlight, 1u);
    EXPECT_EQ(pipeline.stats().chunksBaked, 0u) << "the bake completed inside update() -- it is not asynchronous";

    const uint32_t ticks = pumpUntilIdle();
    EXPECT_GT(ticks, 0u) << "the pipeline never drained";
    EXPECT_GT(pipeline.stats().chunksBaked, 0u);
    EXPECT_GT(resolution.residentChunks(), 0u);
}

TEST_F(VoxelBakePipelineTest, ManyJobsAdvanceInOneTickRatherThanOne) {
    pipeline.setMaxJobsInFlight(8);

    compute::svo::VoxelBakeConfig config = pipeline.config();
    config.updateCpuBudgetMicros       = 10ull * 1000ull * 1000ull;
    config.maxMeshingDispatchesPerTick = 64;
    pipeline.setConfig(config);

    pipeline.invalidateAll();

    pipeline.update(1, 0);
    const uint32_t inFlight = pipeline.stats().jobsInFlight;
    ASSERT_GT(inFlight, 1u) << "the fixture did not queue enough work to have anything to advance";

    ASSERT_EQ(cuStreamSynchronize(pipeline.stream()), CUDA_SUCCESS);

    const uint64_t before = pipeline.stats().meshingDispatches;
    pipeline.update(2, 1);
    const uint64_t advanced = pipeline.stats().meshingDispatches - before;

    EXPECT_GT(advanced, 1u)
        << "only " << advanced << " of " << inFlight << " ready jobs advanced from measuring to "
           "meshing in one tick. The pipeline is serialised at one job per tick and the queue "
           "depth is buying residency pressure and nothing else";

    pumpUntilIdle();
    EXPECT_GT(pipeline.stats().chunksBaked, 0u) << "the deeper queue never published anything";
}

TEST_F(VoxelBakePipelineTest, ThePerTickCapHoldsBackTheStageAdvance) {
    pipeline.setMaxJobsInFlight(8);

    compute::svo::VoxelBakeConfig config = pipeline.config();
    config.updateCpuBudgetMicros       = 10ull * 1000ull * 1000ull;
    config.maxMeshingDispatchesPerTick = 1;
    pipeline.setConfig(config);

    pipeline.invalidateAll();
    pipeline.update(1, 0);
    ASSERT_GT(pipeline.stats().jobsInFlight, 1u) << "nothing was queued to hold back";
    ASSERT_EQ(cuStreamSynchronize(pipeline.stream()), CUDA_SUCCESS);

    const uint64_t before = pipeline.stats().meshingDispatches;
    pipeline.update(2, 1);
    EXPECT_EQ(pipeline.stats().meshingDispatches - before, 1u)
        << "the per-tick cap did not bound the stage advance, so a deep queue can still "
           "spend an unbounded amount of CPU inside one frame";

    pumpUntilIdle();
    EXPECT_GT(pipeline.stats().chunksBaked, 0u) << "the capped pipeline never published anything";
    EXPECT_EQ(pipeline.stats().dirtyChunks, 0u);
}

TEST_F(VoxelBakePipelineTest, RepeatedInvalidationCoalescesRatherThanQueueing) {
    for (uint32_t frame = 0; frame < 60; ++frame) {
        pipeline.invalidateChunk(2, 2, 2);
        pipeline.update(frame + 1, frame);
        ASSERT_LE(pipeline.stats().jobsInFlight, 2u) << "jobs accumulated during a simulated drag";
    }

    EXPECT_GT(pipeline.stats().chunksSuperseded, 0u)
        << "no job was superseded during 60 frames of re-invalidation -- coalescing is not engaging";

    pumpUntilIdle();
    EXPECT_GT(pipeline.stats().chunksBaked, 0u) << "the drag never converged to a published bake";
    EXPECT_EQ(pipeline.stats().dirtyChunks, 0u);
}

TEST_F(VoxelBakePipelineTest, PublishedBlocksMatchTheMeshersOwnCount) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    ASSERT_GT(resolution.residentChunks(), 0u);

    compute::svo::MeshBuilder reference;
    ASSERT_TRUE(reference.initialize(cuda, 32768));

    uint32_t checked = 0;
    for (uint32_t cy = 0; cy < kGrid && checked < 4; ++cy) {
        for (uint32_t cz = 0; cz < kGrid && checked < 4; ++cz) {
            for (uint32_t cx = 0; cx < kGrid && checked < 4; ++cx) {
                const uint32_t macroIdx = cy * kGrid * kGrid + cz * kGrid + cx;
                const compute::render::ResolutionRecord* record = resolution.find(macroIdx);
                if (!record || !record->lod[0].valid()) continue;

                CUdeviceptr dRequest = 0, dArgs = 0, dCells = 0;
                ASSERT_EQ(cuMemAlloc(&dRequest, sizeof(compute::svo::McChunkRequest)), CUDA_SUCCESS);
                ASSERT_EQ(cuMemAlloc(&dArgs, 4 * sizeof(uint32_t)), CUDA_SUCCESS);
                ASSERT_EQ(cuMemAlloc(&dCells, 32768 * sizeof(uint64_t)), CUDA_SUCCESS);

                const compute::svo::McChunkRequest request{
                    (uint16_t)cx, (uint16_t)cy, (uint16_t)cz, 0u };
                ASSERT_EQ(cuMemcpyHtoD(dRequest, &request, sizeof(request)), CUDA_SUCCESS);
                ASSERT_EQ(cuMemsetD32(dArgs, 0, 4), CUDA_SUCCESS);

                CUstream stream = cuda->getAsyncStream();
                cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
                    1, 1, 1,  16, 16, 1,  stream,
                    svo.getPageTable(), svo.getVoxelPool(0),
                    kGrid, kGrid, kGrid, 32,
                    dRequest, 0u, 1u,
                    dArgs, dCells, 32768u,

                    (CUdeviceptr)0, 0u);

                uint32_t cellCount = 0;
                ASSERT_EQ(cuMemcpyDtoHAsync(&cellCount, dArgs + sizeof(uint32_t), sizeof(uint32_t), stream), CUDA_SUCCESS);
                ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

                const compute::svo::McGeometryEstimate estimate =
                    reference.estimateGeometry(dCells, cellCount, &svo, 0, stream);

                EXPECT_EQ(record->lod[0].vertexCount, estimate.requiredVertices)
                    << "cached LOD0 block for chunk " << cx << "," << cy << "," << cz
                    << " disagrees with the mesher";
                EXPECT_GE(record->lod[0].capacity, record->lod[0].vertexCount)
                    << "block capacity is smaller than the geometry written into it";

                cuMemFree(dRequest);
                cuMemFree(dArgs);
                cuMemFree(dCells);
                ++checked;
            }
        }
    }

    reference.destroy();
    EXPECT_GT(checked, 0u) << "no resident chunk had LOD0 geometry to verify";
}

TEST_F(VoxelBakePipelineTest, AllThreeLodsAreBaked) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    uint32_t withLod[compute::svo::SVO_MAX_LODS] = {0};
    for (uint32_t macroIdx = 0; macroIdx < kGrid * kGrid * kGrid; ++macroIdx) {
        const compute::render::ResolutionRecord* record = resolution.find(macroIdx);
        if (!record) continue;
        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
            if (record->lod[lod].valid()) ++withLod[lod];
        }
    }

    EXPECT_GT(withLod[0], 0u);
    EXPECT_GT(withLod[1], 0u) << "LOD1 was never baked -- chunks will vanish at the first band change";
    EXPECT_GT(withLod[2], 0u) << "LOD2 was never baked";

    for (uint32_t lod = compute::svo::SVO_LEGACY_LODS; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        EXPECT_EQ(withLod[lod], 0u)
            << "LOD" << lod << " was baked, but this fixture never brought that cascade up";
    }
}

TEST_F(VoxelBakePipelineTest, AllocatingAPageAnnouncesTheChunk) {
    std::vector<uint32_t> drained;
    svo.drainChunksWithNewDensity(drained);

    const uint32_t macroIdx = (2u * kGrid * kGrid) + (1u * kGrid) + 3u;
    const compute::svo::PageHandle* handle = svo.getPage(3, 2, 1);
    ASSERT_NE(handle, nullptr);

    ASSERT_TRUE(svo.setPageIndexForChunk(3, 2, 1, handle->pageIndex));

    const bool resync = svo.drainChunksWithNewDensity(drained);
    EXPECT_FALSE(resync);
    EXPECT_NE(std::find(drained.begin(), drained.end(), macroIdx), drained.end())
        << "a chunk pointed at a page was not announced, so nothing would ever bake it";
}

TEST_F(VoxelBakePipelineTest, EvictingAChunkAnnouncesNothing) {
    std::vector<uint32_t> drained;
    svo.drainChunksWithNewDensity(drained);

    const uint64_t versionBefore = svo.getTableVersion();
    for (uint32_t cx = 0; cx < kGrid; ++cx) svo.markPageCompressed((int32_t)cx, 0, 0);

    EXPECT_GT(svo.getTableVersion(), versionBefore)
        << "the eviction did not touch the table at all, so this proves nothing";

    const bool resync = svo.drainChunksWithNewDensity(drained);
    EXPECT_FALSE(resync);
    EXPECT_TRUE(drained.empty())
        << drained.size() << " chunks were announced by evictions alone -- the priming scan "
           "would run on every frame the arena is under pressure";
}

TEST_F(VoxelBakePipelineTest, AChunkFaultingBackInAnnouncesNothing) {
    std::vector<uint32_t> drained;
    svo.drainChunksWithNewDensity(drained);

    std::vector<uint32_t> pages;
    for (uint32_t cx = 0; cx < kGrid; ++cx) {
        compute::svo::PageHandle* handle = svo.getPage((int32_t)cx, 0, 0);
        ASSERT_NE(handle, nullptr);
        pages.push_back(handle->pageIndex);
        svo.markPageCompressed((int32_t)cx, 0, 0);
    }
    svo.drainChunksWithNewDensity(drained);

    const uint64_t versionBefore = svo.getTableVersion();
    for (uint32_t cx = 0; cx < kGrid; ++cx) {
        ASSERT_TRUE(svo.setPageIndexForChunk((int32_t)cx, 0, 0, pages[cx]));
    }
    EXPECT_GT(svo.getTableVersion(), versionBefore)
        << "the fault-in did not touch the table at all, so this proves nothing";

    EXPECT_FALSE(svo.drainChunksWithNewDensity(drained));
    EXPECT_TRUE(drained.empty())
        << drained.size() << " chunks were announced by a fault-in from COMPRESSED. Each of "
           "those drags its halo into the bake queue at every cascade, so the backlog grows "
           "with the arena's churn rather than with what the world did";
}

TEST_F(VoxelBakePipelineTest, AChunkGainingDensityForTheFirstTimeIsStillAnnounced) {
    std::vector<uint32_t> drained;
    svo.drainChunksWithNewDensity(drained);

    compute::svo::PageHandle* handle = svo.getPage(0, 0, 0);
    ASSERT_NE(handle, nullptr);
    const uint32_t page = handle->pageIndex;

    svo.freePage(0, 0, 0);
    svo.drainChunksWithNewDensity(drained);

    ASSERT_TRUE(svo.setPageIndexForChunk(0, 0, 0, page));
    svo.drainChunksWithNewDensity(drained);
    EXPECT_EQ(drained.size(), 1u)
        << "a chunk that gained density where there was none was not announced, so nothing "
           "would ever bake it";
}

TEST_F(VoxelBakePipelineTest, AWorldWipeAsksForAFullRescan) {
    std::vector<uint32_t> drained;
    svo.drainChunksWithNewDensity(drained);

    svo.clearAll(cuda->getAsyncStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS);

    EXPECT_TRUE(svo.drainChunksWithNewDensity(drained));
    EXPECT_TRUE(drained.empty());

    EXPECT_FALSE(svo.drainChunksWithNewDensity(drained));
}

TEST_F(VoxelBakePipelineTest, AQueuedOrInFlightChunkIsRecognisedAsSuch) {
    const uint32_t cx = 2, cy = 2, cz = 2;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    EXPECT_FALSE(pipeline.isChunkQueued(macroIdx));
    EXPECT_FALSE(pipeline.isChunkInFlight(macroIdx));

    pipeline.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
    EXPECT_TRUE(pipeline.isChunkQueued(macroIdx)) << "an invalidated chunk is not owed a bake";

    pipeline.update(1, 0);
    EXPECT_TRUE(pipeline.isChunkQueued(macroIdx) || pipeline.isChunkInFlight(macroIdx))
        << "the chunk fell out of both the queue and the in-flight set while still unbaked";

    ASSERT_GT(pumpUntilIdle(), 0u);
    EXPECT_FALSE(pipeline.isChunkQueued(macroIdx));
    EXPECT_FALSE(pipeline.isChunkInFlight(macroIdx));
}

TEST_F(VoxelBakePipelineTest, CoarseLodsAreNeverBehindFineOnes) {
    pipeline.setViewerPosition(0.0f, 0.0f, 0.0f);
    pipeline.invalidateAll();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
    uint64_t frame = 1;
    uint32_t ticks = 0;
    bool drained = false;

    uint32_t firstTickAt[compute::svo::SVO_MAX_LODS] = { 0, 0, 0 };

    while (std::chrono::steady_clock::now() < deadline) {
        pipeline.update(frame, frame - 1);
        ++frame;
        ++ticks;

        const compute::svo::VoxelBakeStats& stats = pipeline.stats();
        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
            if (firstTickAt[lod] == 0 && stats.bakedAtLod[lod] > 0) firstTickAt[lod] = ticks;
        }

        ASSERT_GE(stats.bakedAtLod[2], stats.bakedAtLod[1])
            << "at tick " << ticks << ": LOD1 has outrun LOD2, so the coarse baseline is "
               "being built after the detail that was supposed to wait for it";
        ASSERT_GE(stats.bakedAtLod[1], stats.bakedAtLod[0])
            << "at tick " << ticks << ": LOD0 has outrun LOD1";

        if (stats.dirtyChunks == 0 && stats.jobsInFlight == 0) { drained = true; break; }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    ASSERT_TRUE(drained) << "the backlog never drained";

    EXPECT_GT(firstTickAt[0], 0u);
    EXPECT_LE(firstTickAt[2], firstTickAt[1]) << "LOD1 was published before LOD2";
    EXPECT_LE(firstTickAt[1], firstTickAt[0]) << "LOD0 was published before LOD1";

    const uint32_t chunks = kGrid * kGrid * kGrid;
    EXPECT_EQ(pipeline.stats().bakedAtLod[0], chunks);
    EXPECT_EQ(pipeline.stats().bakedAtLod[1], chunks);
    EXPECT_EQ(pipeline.stats().bakedAtLod[2], chunks);
}

namespace {
    constexpr uint32_t kNearCx = 1, kNearCy = 1, kNearCz = 1;
    constexpr uint32_t kNearMacro = (kNearCy * kGrid * kGrid) + (kNearCz * kGrid) + kNearCx;

    constexpr float kNearCentre = (kNearCx + 0.5f) * kDim;

    constexpr float kNearRadius = 16.0f;
}

TEST_F(VoxelBakePipelineTest, TheNearFieldIsBakedAheadOfTheDistantCoarsePass) {
    pipeline.setViewerPosition(kNearCentre, kNearCentre, kNearCentre);
    pipeline.setNearFieldRadius(kNearRadius);
    pipeline.invalidateAll();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
    uint64_t frame = 1;
    bool nearComplete = false;

    uint32_t otherChunksWithLod0 = 0;

    while (std::chrono::steady_clock::now() < deadline) {
        pipeline.update(frame, frame - 1);
        ++frame;

        const compute::render::ResolutionRecord* record = resolution.find(kNearMacro);
        if (record && record->lod[0].valid() && record->lod[1].valid() && record->lod[2].valid()) {
            for (const auto& [macroIdx, other] : resolution.records()) {
                if (macroIdx != kNearMacro && other.lod[0].valid()) ++otherChunksWithLod0;
            }
            nearComplete = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    ASSERT_TRUE(nearComplete)
        << "the chunk under the camera never reached all three cascades";
    EXPECT_EQ(otherChunksWithLod0, 0u)
        << otherChunksWithLod0 << " distant chunks were baked at LOD0 before the chunk at the "
           "camera finished, so the near field is not outranking the background";

    EXPECT_GT(pipeline.stats().dirtyLodPairs, 0u)
        << "the whole backlog drained before the near chunk completed; this world is too "
           "small for the ordering to be observable";
}

TEST_F(VoxelBakePipelineTest, WithNoNearFieldTheCoarsePassStillComesFirst) {
    pipeline.setViewerPosition(kNearCentre, kNearCentre, kNearCentre);
    pipeline.setNearFieldRadius(0.0f);
    pipeline.invalidateAll();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
    uint64_t frame = 1;
    bool sawLod0 = false;
    uint64_t coarseAtThatMoment = 0, midAtThatMoment = 0;

    while (std::chrono::steady_clock::now() < deadline) {
        pipeline.update(frame, frame - 1);
        ++frame;

        const compute::render::ResolutionRecord* record = resolution.find(kNearMacro);
        if (record && record->lod[0].valid()) {
            coarseAtThatMoment = pipeline.stats().bakedAtLod[2];
            midAtThatMoment    = pipeline.stats().bakedAtLod[1];
            sawLod0 = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    ASSERT_TRUE(sawLod0) << "the near chunk never got a LOD0 block at all";

    const uint64_t chunks = kGrid * kGrid * kGrid;
    EXPECT_EQ(coarseAtThatMoment, chunks)
        << "a LOD0 block existed while " << (chunks - coarseAtThatMoment)
        << " chunks still had no LOD2 pass -- the coarse-first order has been lost, not bounded";
    EXPECT_EQ(midAtThatMoment, chunks)
        << "a LOD0 block existed before every chunk had been through LOD1";
}

TEST_F(VoxelBakePipelineTest, AFinerPassKeepsTheCoarseBlocksItDidNotBake) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    uint32_t withAllThree = 0;
    for (const auto& [macroIdx, record] : resolution.records()) {
        (void)macroIdx;
        if (record.lod[0].valid() && record.lod[1].valid() && record.lod[2].valid()) ++withAllThree;

        for (uint32_t a = 0; a < compute::svo::SVO_MAX_LODS; ++a) {
            for (uint32_t b = a + 1; b < compute::svo::SVO_MAX_LODS; ++b) {
                if (!record.lod[a].valid() || !record.lod[b].valid()) continue;

                const compute::render::MeshRun runA = resolution.resolveRun(record.lod[a]);
                const compute::render::MeshRun runB = resolution.resolveRun(record.lod[b]);
                if (!runA.valid() || !runB.valid()) continue;

                EXPECT_NE(runA.firstVertex, runB.firstVertex)
                    << "chunk " << record.macroIdx << " has LOD" << a << " and LOD" << b
                    << " at the same buffer offset";
            }
        }
    }
    EXPECT_GT(withAllThree, 0u)
        << "no chunk ended up holding all three cascades, so the per-LOD publication "
           "is dropping what earlier passes produced";
}

static void buildAllDrawLists(compute::render::MeshResolution& resolution) {
    const float lodMin[compute::svo::SVO_MAX_LODS] = { 0.0f, 1.0e9f, 2.0e9f };
    const float lodMax[compute::svo::SVO_MAX_LODS] = { 1.0e9f, 2.0e9f, 3.0e9f };
    resolution.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax);
}

TEST_F(VoxelBakePipelineTest, MeshDrawItemsStayInsideThePool) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);
    ASSERT_GT(resolution.residentChunks(), 0u);

    buildAllDrawLists(resolution);

    uint32_t items = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        for (const compute::render::MeshDrawItem& item : resolution.drawList(lod)) {
            ++items;
            EXPECT_GT(item.vertexCount, 0u)
                << "an empty draw item costs a command and draws nothing";
            EXPECT_LE((uint64_t)item.firstVertex + item.vertexCount, (uint64_t)cache.capacityVertices())
                << "LOD" << lod << " draw item runs past the end of the vertex pool";
        }
    }
    EXPECT_GT(items, 0u) << "nothing was listed to draw, so the pass would render an empty world";
}

TEST_F(VoxelBakePipelineTest, EveryMeshDrawItemIsSomeRecordsBlock) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    buildAllDrawLists(resolution);

    std::set<std::pair<uint32_t, uint32_t>> published;
    for (const auto& [macroIdx, record] : resolution.records()) {
        for (const auto& block : record.lod) {
            if (!block.valid()) continue;
            const compute::render::MeshRun run = resolution.resolveRun(block);
            if (run.valid()) published.insert({ run.firstVertex, run.vertexCount });
        }
    }
    ASSERT_FALSE(published.empty());

    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        for (const compute::render::MeshDrawItem& item : resolution.drawList(lod)) {
            EXPECT_TRUE(published.count({ item.firstVertex, item.vertexCount }) > 0)
                << "LOD" << lod << " lists a block (" << item.firstVertex << "+"
                << item.vertexCount << ") that no record owns";
        }
    }
}

TEST_F(VoxelBakePipelineTest, AChunkIsListedAtOneLodOnly) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    const float lodMin[compute::svo::SVO_MAX_LODS] = {   0.0f,  60.0f, 120.0f };
    const float lodMax[compute::svo::SVO_MAX_LODS] = {  60.0f, 120.0f, 400.0f };
    resolution.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax);

    uint32_t populatedLods = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        if (!resolution.drawList(lod).empty()) ++populatedLods;
    }
    ASSERT_GT(populatedLods, 1u)
        << "the bands did not split the world across cascades, so this test would pass vacuously";

    std::map<uint32_t, uint32_t> timesDrawn;
    uint32_t total = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        for (const compute::render::MeshDrawItem& item : resolution.drawList(lod)) {
            ++timesDrawn[item.firstVertex];
            ++total;
        }
    }

    for (const auto& [firstVertex, count] : timesDrawn) {
        EXPECT_EQ(count, 1u) << "the block at " << firstVertex << " is drawn " << count
                             << " times, at more than one LOD and therefore at more than one scale";
    }

    EXPECT_LE(total, resolution.residentChunks())
        << "more draw items than cached chunks";
}

static void buildBandedDrawLists(compute::render::MeshResolution& resolution, float blendVoxels) {
    const float lodMin[compute::svo::SVO_MAX_LODS] = { 0.0f, 64.0f, 128.0f };
    const float lodMax[compute::svo::SVO_MAX_LODS] = { 64.0f, 128.0f, 1.0e9f };
    resolution.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, blendVoxels);
}

TEST_F(VoxelBakePipelineTest, WithNoBlendEveryDrawIsSolid) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    buildBandedDrawLists(resolution, 0.0f);

    uint32_t listed = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        listed += (uint32_t)resolution.drawList(lod).size();
        EXPECT_EQ(resolution.drawSolidCount(lod), resolution.drawList(lod).size())
            << "LOD" << lod << " has fading items with the blend switched off";
        EXPECT_EQ(resolution.drawFadeOutCount(lod), 0u);
        EXPECT_EQ(resolution.drawFadeInCount(lod), 0u);
    }
    EXPECT_GT(listed, 0u) << "nothing was listed, so this asserts nothing";
}

TEST_F(VoxelBakePipelineTest, EveryFadingDrawHasItsComplementaryPartner) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    buildBandedDrawLists(resolution, 20.0f);

    uint32_t fading = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        fading += resolution.drawFadeOutCount(lod);

        EXPECT_EQ(resolution.drawSolidCount(lod) + resolution.drawFadeOutCount(lod) + resolution.drawFadeInCount(lod),
                  resolution.drawList(lod).size())
            << "LOD" << lod << ": the three group counts do not partition the list, so the "
               "draw pass would issue overlapping or short ExecuteIndirects";

        const uint32_t partnerFadeIn = (lod + 1 < compute::svo::SVO_MAX_LODS)
                                     ? resolution.drawFadeInCount(lod + 1) : 0u;
        EXPECT_EQ(resolution.drawFadeOutCount(lod), partnerFadeIn)
            << "LOD" << lod << " has " << resolution.drawFadeOutCount(lod)
            << " draws clipping away pixels that " << partnerFadeIn
            << " draws at LOD" << (lod + 1) << " are supposed to be filling in";
    }

    EXPECT_EQ(resolution.drawFadeOutCount(compute::svo::SVO_MAX_LODS - 1), 0u);
    EXPECT_EQ(resolution.drawFadeInCount(0), 0u);

    EXPECT_GT(fading, 0u)
        << "no chunk was near a band edge, so the pairing was never exercised";
}

TEST_F(VoxelBakePipelineTest, DrawnVerticesMatchTheListedBlocks) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    buildAllDrawLists(resolution);

    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        uint64_t sum = 0;
        for (const compute::render::MeshDrawItem& item : resolution.drawList(lod)) sum += item.vertexCount;
        EXPECT_EQ(sum, (uint64_t)resolution.drawnVertices(lod)) << "LOD" << lod;
    }
}

class StarvedMeshPoolTest : public VoxelBakePipelineTest {
protected:
    uint32_t chooseCapacity() const override { return 24u * 1024u; }
};

TEST_F(StarvedMeshPoolTest, EveryChunkWithASurfaceGetsGeometryAtSomeLod) {
    pipeline.setViewerPosition(0.0f, 0.0f, 0.0f);
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(15000), 0u);

    uint32_t withGeometry = 0, withLod2 = 0, withLod0 = 0;
    for (const auto& [macroIdx, record] : resolution.records()) {
        (void)macroIdx;
        if (record.hasGeometry()) ++withGeometry;
        if (record.lod[2].valid()) ++withLod2;
        if (record.lod[0].valid()) ++withLod0;
    }

    EXPECT_GT(pipeline.stats().allocFailures, 0u)
        << "the pool was not actually starved (" << cache.capacityVertices()
        << " vertices held the world); this test proves nothing at this size";

    EXPECT_GT(withGeometry, 0u);
    EXPECT_EQ(withGeometry, withLod2)
        << "a chunk holds geometry but no LOD2 block: the coarse baseline is incomplete, "
           "which is what a hole in the distance looks like on screen";
    EXPECT_LT(withLod0, withLod2)
        << "every chunk got its LOD0 block, so the pool was never under pressure";
}

class ChunkBoundaryPaddingTest : public test_gpu::HeadlessGraphicsTest {
protected:
    static constexpr uint32_t kUniformGrid = 2;

    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;
    compute::render::PingPongMeshCache cache;
    compute::render::MeshResolution     resolution;
    compute::svo::VoxelBakePipeline pipeline;

    void SetUp() override {
        test_gpu::HeadlessGraphicsTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        cuda = new CudaManager();
        if (!cuda->initialize()) {
            delete cuda; cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device.";
        }

        compute::svo::SvoWorldConfig config{};
        config.worldMin = { 0.0f, 0.0f, 0.0f };
        config.worldMax = { (float)(kUniformGrid * kDim), (float)(kUniformGrid * kDim),
                            (float)(kUniformGrid * kDim) };
        config.gridX = config.gridY = config.gridZ = kUniformGrid;
        ASSERT_TRUE(svo.initialize(cuda, kUniformGrid * kUniformGrid * kUniformGrid, config));

        CUstream stream = cuda->getAsyncStream();

        for (uint32_t cy = 0; cy < kUniformGrid; ++cy) {
            for (uint32_t cz = 0; cz < kUniformGrid; ++cz) {
                for (uint32_t cx = 0; cx < kUniformGrid; ++cx) {
                    compute::svo::PageHandle* handle = svo.allocPage((int32_t)cx, (int32_t)cy, (int32_t)cz);
                    ASSERT_NE(handle, nullptr);
                    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                        const size_t bytes = compute::svo::getLodPageBytes(lod);
                        ASSERT_EQ(cuMemsetD8Async(svo.getVoxelPool(lod) + (size_t)handle->pageIndex * bytes,
                                                  255, bytes, stream), CUDA_SUCCESS);
                    }
                }
            }
        }
        svo.flushTableToGPU(stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        compute::render::PingPongMeshCacheConfig storeConfig;
        storeConfig.bufferVertices = 1u << 18;
        storeConfig.scratchMB      = 16;
        if (!cache.initialize(cuda, &targets, storeConfig)) {
            GTEST_SKIP() << "SKIPPED: the mesh pool could not be shared with CUDA on this adapter.";
        }
        compute::svo::VoxelBakeConfig bakeConfig;
        bakeConfig.maxChunksPerJob = 8;
        bakeConfig.maxJobsInFlight = 2;
        resolution.setRunSource(&cache);
        ASSERT_TRUE(pipeline.initialize(cuda, &svo, &cache, &resolution, bakeConfig));
    }

    void TearDown() override {
        if (cuda) {
            pipeline.destroy();
            cache.destroy();
            svo.destroy();
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
        test_gpu::HeadlessGraphicsTest::TearDown();
    }

    uint32_t bakeOriginAndCountVertices() {
        pipeline.invalidateChunk(0, 0, 0);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        uint64_t frame = 1;
        while (std::chrono::steady_clock::now() < deadline) {
            pipeline.update(frame, frame - 1);
            ++frame;
            if (pipeline.stats().dirtyChunks == 0 && pipeline.stats().jobsInFlight == 0) break;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }

        const compute::render::ResolutionRecord* record = resolution.find(0);
        if (!record) return 0;

        uint32_t vertices = 0;
        for (const auto& block : record->lod) {
            if (block.valid()) vertices += block.vertexCount;
        }
        return vertices;
    }
};

TEST_F(ChunkBoundaryPaddingTest, AUniformSolidFieldHasNoSurfaceAtAChunkBorder) {
    EXPECT_EQ(bakeOriginAndCountVertices(), 0u)
        << "geometry was produced inside a field with no isosurface in it, which means the "
           "cells on the chunk's upper faces did not read into the neighbouring chunk -- a "
           "wall on every chunk border in the world";
}

TEST_F(ChunkBoundaryPaddingTest, ANeighbourReadingAsAirIsWhatPutsAWallThere) {
    svo.markPageCompressed(1, 0, 0);
    svo.flushTableToGPU(cuda->getAsyncStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS);

    EXPECT_GT(bakeOriginAndCountVertices(), 0u)
        << "removing the neighbour changed nothing, so the test above is not measuring the "
           "cross-chunk read it claims to";
}

class VoxelBakePagedTest : public test_gpu::HeadlessGraphicsTest {
protected:
    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;
    compute::render::PingPongMeshCache cache;
    compute::render::MeshResolution     resolution;
    compute::svo::VoxelBakePipeline pipeline;
    compute::svo::DensityPager pager;
    compute::svo::SectorEncoder authoringEncoder;

    virtual uint32_t arenaSlots()   const { return 24; }

    virtual uint32_t chunksPerJob() const { return 2; }
    virtual uint32_t jobsInFlight() const { return 2; }

    void SetUp() override {
        test_gpu::HeadlessGraphicsTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        cuda = new CudaManager();
        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device.";
        }

        compute::svo::SvoWorldConfig config{};
        config.worldMin = { 0.0f, 0.0f, 0.0f };
        config.worldMax = { (float)(kGrid * kDim), (float)(kGrid * kDim), (float)(kGrid * kDim) };
        config.gridX = config.gridY = config.gridZ = kGrid;

        ASSERT_TRUE(svo.initialize(cuda, arenaSlots(), config));

        compute::svo::DensityArenaConfig arenaConfig;
        arenaConfig.slotCount = arenaSlots();
        ASSERT_TRUE(pager.initialize(cuda, &svo, arenaConfig));

        ASSERT_TRUE(authoringEncoder.initialize(cuda));

        ASSERT_NO_FATAL_FAILURE(authorWorldAsBitstreams());

        compute::render::PingPongMeshCacheConfig storeConfig;
        storeConfig.bufferVertices = 1u << 20;
        storeConfig.scratchMB      = 16;
        if (!cache.initialize(cuda, &targets, storeConfig)) {
            GTEST_SKIP() << "SKIPPED: the mesh pool could not be shared with CUDA on this adapter.";
        }

        compute::svo::VoxelBakeConfig bakeConfig;
        bakeConfig.maxChunksPerJob = chunksPerJob();
        bakeConfig.maxJobsInFlight = jobsInFlight();
        bakeConfig.lodMask = 0x1;
        resolution.setRunSource(&cache);
        ASSERT_TRUE(pipeline.initialize(cuda, &svo, &cache, &resolution, bakeConfig));
        pipeline.setDensityPager(&pager);
    }

    void authorWorldAsBitstreams() {
        CUstream stream = cuda->getMainStream();
        std::vector<uint8_t> page((size_t)kDim * kDim * kDim);

        for (uint32_t cy = 0; cy < kGrid; ++cy) {
            for (uint32_t cz = 0; cz < kGrid; ++cz) {
                for (uint32_t cx = 0; cx < kGrid; ++cx) {
                    for (uint32_t ly = 0; ly < kDim; ++ly)
                        for (uint32_t lz = 0; lz < kDim; ++lz)
                            for (uint32_t lx = 0; lx < kDim; ++lx)
                                page[mc_test_scene::voxelIndex(lx, ly, lz)] =
                                    densityAt(cx * kDim + lx, cy * kDim + ly, cz * kDim + lz);

                    const uint32_t macroIdx = (cy * kGrid + cz) * kGrid + cx;
                    ASSERT_NO_FATAL_FAILURE(bankChunk(macroIdx, page, stream));
                    svo.markPageCompressed((int32_t)cx, (int32_t)cy, (int32_t)cz);
                }
            }
        }

        pager.resetResidency();

        svo.flushTableToGPU(stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    void bankChunk(uint32_t macroIdx, const std::vector<uint8_t>& page, CUstream stream) {
        const CUdeviceptr scratch = svo.getVoxelPool(0);
        ASSERT_EQ(cuMemcpyHtoDAsync(scratch, page.data(), page.size(), stream), CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        compute::svo::SectorEncodeRequest request;
        request.poolBase    = scratch;
        request.lod         = 0;
        request.sectorIndex = 0;
        request.pageIndices = { 0u };
        request.occupancy   = 1ull;
        request.cls         = compute::svo::BitstreamClass::Durable;

        ASSERT_TRUE(authoringEncoder.begin(request, stream));
        ASSERT_EQ(authoringEncoder.drain(), compute::svo::SectorEncoder::Poll::Completed)
            << "the authoring encode failed for chunk " << macroIdx;

        pager.store()->put(macroIdx, authoringEncoder.container(),
                           authoringEncoder.containerBytes());
        authoringEncoder.finish();
    }

    void TearDown() override {
        if (cuda) {
            pipeline.destroy();
            cache.destroy();
            pager.destroy();
            svo.destroy();
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
        test_gpu::HeadlessGraphicsTest::TearDown();
    }

    uint32_t pumpUntilIdle(uint32_t timeoutMs = 15000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        uint64_t frame = 1;
        uint32_t ticks = 0;

        while (std::chrono::steady_clock::now() < deadline) {
            pipeline.update(frame, frame - 1);
            ++frame;
            ++ticks;
            if (pipeline.stats().dirtyChunks == 0 && pipeline.stats().jobsInFlight == 0) return ticks;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return 0;
    }

    uint32_t pageTableEntry(uint32_t cx, uint32_t cy, uint32_t cz) const {
        return svo.getHostPageTable()[cy * kGrid * kGrid + cz * kGrid + cx];
    }
};

TEST_F(VoxelBakePagedTest, AWorldLargerThanThePoolIsFullyAuthored) {
    EXPECT_EQ(pager.store()->has(0), true);

    uint32_t compressed = 0, resident = 0;
    for (uint32_t cy = 0; cy < kGrid; ++cy)
        for (uint32_t cz = 0; cz < kGrid; ++cz)
            for (uint32_t cx = 0; cx < kGrid; ++cx) {
                const uint32_t entry = pageTableEntry(cx, cy, cz);
                if (entry == compute::svo::SVO_PAGE_COMPRESSED) ++compressed;
                else if (compute::svo::svoPageIsResident(entry)) ++resident;
            }

    EXPECT_GT(compressed, 0u) << "nothing was evicted, so this fixture is not paging at all";
    EXPECT_LE(resident, arenaSlots()) << "more pages are live than the arena owns";
    EXPECT_EQ(compressed + resident, kGrid * kGrid * kGrid)
        << "every chunk must be either resident or compressed -- never EMPTY, which "
           "would mean its density was dropped rather than paged out";

    for (uint32_t macroIdx = 0; macroIdx < kGrid * kGrid * kGrid; ++macroIdx) {
        EXPECT_TRUE(pager.store()->has(macroIdx))
            << "chunk " << macroIdx << " has no durable bitstream. The world is larger than "
               "the arena, so a chunk the cache does not hold is only recoverable from the "
               "store -- and this is the whole of what authoring means now";
    }
}

TEST_F(VoxelBakePagedTest, BakingFromCompressedDensityMatchesTheMeshersOwnCount) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u) << "the paged pipeline never drained";

    ASSERT_GT(resolution.residentChunks(), 0u) << "no geometry was produced at all";

    EXPECT_GT(pager.stats().decodes, 0u)
        << "nothing was decoded, so this bake did not exercise the paged path";

    compute::svo::MeshBuilder reference;
    ASSERT_TRUE(reference.initialize(cuda, 32768));

    uint32_t checked = 0;
    for (uint32_t cy = 0; cy < kGrid && checked < 3; ++cy) {
        for (uint32_t cz = 0; cz < kGrid && checked < 3; ++cz) {
            for (uint32_t cx = 0; cx < kGrid && checked < 3; ++cx) {
                const uint32_t macroIdx = cy * kGrid * kGrid + cz * kGrid + cx;
                const compute::render::ResolutionRecord* record = resolution.find(macroIdx);
                if (!record || !record->lod[0].valid() || record->lod[0].vertexCount == 0) continue;

                for (int32_t dz = 0; dz <= 1; ++dz)
                    for (int32_t dy = 0; dy <= 1; ++dy)
                        for (int32_t dx = 0; dx <= 1; ++dx) {
                            const int32_t nx = (int32_t)cx + dx, ny = (int32_t)cy + dy, nz = (int32_t)cz + dz;
                            if (nx >= (int32_t)kGrid || ny >= (int32_t)kGrid || nz >= (int32_t)kGrid) continue;
                            uint32_t p = 0;
                            pager.makeResident(nx, ny, nz, p, cuda->getMainStream());
                            pager.pin(nx, ny, nz);
                        }
                svo.flushTableToGPU(cuda->getMainStream());
                ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

                CUdeviceptr dRequest = 0, dArgs = 0, dCells = 0;
                ASSERT_EQ(cuMemAlloc(&dRequest, sizeof(compute::svo::McChunkRequest)), CUDA_SUCCESS);
                ASSERT_EQ(cuMemAlloc(&dArgs, 4 * sizeof(uint32_t)), CUDA_SUCCESS);
                ASSERT_EQ(cuMemAlloc(&dCells, 32768 * sizeof(uint64_t)), CUDA_SUCCESS);

                const compute::svo::McChunkRequest request{
                    (uint16_t)cx, (uint16_t)cy, (uint16_t)cz, 0u };
                ASSERT_EQ(cuMemcpyHtoD(dRequest, &request, sizeof(request)), CUDA_SUCCESS);
                ASSERT_EQ(cuMemsetD32(dArgs, 0, 4), CUDA_SUCCESS);

                CUstream stream = cuda->getAsyncStream();
                cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
                    1, 1, 1,  16, 16, 1,  stream,
                    svo.getPageTable(), svo.getVoxelPool(0),
                    kGrid, kGrid, kGrid, 32,
                    dRequest, 0u, 1u,
                    dArgs, dCells, 32768u,

                    (CUdeviceptr)0, 0u);

                uint32_t cellCount = 0;
                ASSERT_EQ(cuMemcpyDtoHAsync(&cellCount, dArgs + sizeof(uint32_t), sizeof(uint32_t), stream), CUDA_SUCCESS);
                ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

                const compute::svo::McGeometryEstimate estimate =
                    reference.estimateGeometry(dCells, cellCount, &svo, 0, stream);

                EXPECT_EQ(record->lod[0].vertexCount, estimate.requiredVertices)
                    << "chunk " << cx << "," << cy << "," << cz
                    << " baked from compressed density disagrees with the mesher. A count "
                       "that is short usually means a positive neighbour was still "
                       "compressed when the job ran.";

                for (int32_t dz = 0; dz <= 1; ++dz)
                    for (int32_t dy = 0; dy <= 1; ++dy)
                        for (int32_t dx = 0; dx <= 1; ++dx) {
                            const int32_t nx = (int32_t)cx + dx, ny = (int32_t)cy + dy, nz = (int32_t)cz + dz;
                            if (nx >= (int32_t)kGrid || ny >= (int32_t)kGrid || nz >= (int32_t)kGrid) continue;
                            pager.unpin(nx, ny, nz);
                        }

                cuMemFree(dRequest);
                cuMemFree(dArgs);
                cuMemFree(dCells);
                ++checked;
            }
        }
    }

    reference.destroy();
    EXPECT_GT(checked, 0u) << "no chunk had LOD0 geometry to verify";
}

TEST_F(VoxelBakePagedTest, EveryInvalidatedChunkIsEventuallyBakedDespitePressure) {
    pipeline.invalidateAll();
    const uint32_t ticks = pumpUntilIdle();
    ASSERT_GT(ticks, 0u) << "the pipeline never drained -- a deferred job was probably lost";

    EXPECT_EQ(pipeline.stats().dirtyChunks, 0u) << "chunks were left owed a bake";
    EXPECT_EQ(pipeline.stats().jobsInFlight, 0u);

    EXPECT_GT(pipeline.stats().chunksBaked, 0u);
    EXPECT_GT(pager.stats().evictions, 0u) << "no pressure was exercised";
}

TEST_F(VoxelBakePagedTest, TheIdlePipelineHoldsNoPins) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    EXPECT_EQ(pager.arena().stats().pinnedSlots, 0u)
        << "the bake pipeline leaked pins; those slots are now unreclaimable";
}

TEST_F(VoxelBakePagedTest, AJobAsksTheArenaOnlyForPagesItHasNotAlreadyPinned) {
    pipeline.setViewerPosition(0.0f, 0.0f, 0.0f);

    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    const compute::svo::VoxelBakeStats& s = pipeline.stats();
    ASSERT_GT(s.residencyRequests, 100u) << "nothing was baked; this test proves nothing";

    EXPECT_LT(s.residencyAcquires, s.residencyRequests)
        << "every request reached the arena -- the per-job residency set is not deduplicating";

    EXPECT_LE((double)s.residencyAcquires, 0.85 * (double)s.residencyRequests)
        << "acquires " << s.residencyAcquires << " of " << s.residencyRequests
        << " requests -- the collapse is within noise of doing nothing";
}

TEST_F(VoxelBakePagedTest, ASharedNeighbourIsPinnedExactlyOncePerJob) {
    pipeline.setMaxJobsInFlight(1);

    pipeline.invalidateAll();
    pipeline.update(1, 0);

    ASSERT_GT(pager.arena().stats().pinnedSlots, 0u)
        << "no job was built; there is nothing to check";

    std::vector<uint32_t> resident;
    pager.arena().collectResident(resident);

    uint32_t pinned = 0;
    for (const uint32_t macroIdx : resident) {
        const uint32_t pins = pager.arena().pinCount(macroIdx);
        EXPECT_LE(pins, 1u) << "chunk " << macroIdx << " was pinned " << pins
                            << " times by one job -- the residency set let a duplicate through";
        pinned += pins ? 1u : 0u;
    }
    EXPECT_EQ(pinned, pager.arena().stats().pinnedSlots);

    ASSERT_GT(pumpUntilIdle(), 0u);
    EXPECT_EQ(pager.arena().stats().pinnedSlots, 0u);
}

class VoxelizedGeometryTest : public VoxelBakePagedTest {
protected:
    std::vector<uint32_t> primeFromAnnouncements() {
        std::vector<uint32_t> announced;
        svo.drainChunksWithNewDensity(announced);

        std::vector<uint32_t> queued;
        for (const uint32_t macroIdx : announced) {
            if (pipeline.isChunkQueued(macroIdx))   continue;
            if (pipeline.isChunkInFlight(macroIdx)) continue;

            const auto existing = resolution.records().find(macroIdx);
            if (existing != resolution.records().end() &&
                (existing->second.state == compute::render::ChunkMeshState::Resident ||
                 existing->second.state == compute::render::ChunkMeshState::Baking)) {
                continue;
            }
            if (resolution.isKnownEmptyAt(macroIdx, pipeline.generationOf(macroIdx))) continue;

            pipeline.invalidateChunk((int32_t)(macroIdx % kGrid),
                                     (int32_t)(macroIdx / (kGrid * kGrid)),
                                     (int32_t)((macroIdx / kGrid) % kGrid));
            queued.push_back(macroIdx);
        }
        return queued;
    }

    uint32_t findCompressedSurfaceChunk() const {
        for (uint32_t cy = 0; cy < kGrid; ++cy)
            for (uint32_t cz = 0; cz < kGrid; ++cz)
                for (uint32_t cx = 0; cx < kGrid; ++cx) {
                    if (pageTableEntry(cx, cy, cz) != compute::svo::SVO_PAGE_COMPRESSED) continue;

                    const float centre = kGrid * kDim * 0.5f;
                    const float dx = (cx + 0.5f) * kDim - centre;
                    const float dy = (cy + 0.5f) * kDim - centre;
                    const float dz = (cz + 0.5f) * kDim - centre;
                    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);

                    if (std::abs(dist - 40.0f) < (float)kDim * 0.5f) {
                        return cy * kGrid * kGrid + cz * kGrid + cx;
                    }
                }
        return UINT32_MAX;
    }

    static bool hasGeometry(const compute::render::ResolutionRecord* record) {
        if (!record) return false;
        for (const auto& block : record->lod) {
            if (block.valid() && block.vertexCount > 0) return true;
        }
        return false;
    }
};

TEST_F(VoxelizedGeometryTest, AChunkFaultedInFromItsBitstreamAsksToBeMeshed) {
    std::vector<uint32_t> ignored;
    svo.drainChunksWithNewDensity(ignored);

    const uint32_t macroIdx = findCompressedSurfaceChunk();
    ASSERT_NE(macroIdx, UINT32_MAX)
        << "no compressed chunk with surface in it -- the fixture is not paging, so "
           "this test would prove nothing";

    const int32_t cx = (int32_t)(macroIdx % kGrid);
    const int32_t cy = (int32_t)(macroIdx / (kGrid * kGrid));
    const int32_t cz = (int32_t)((macroIdx / kGrid) % kGrid);

    ASSERT_EQ(resolution.find(macroIdx), nullptr)
        << "the chunk already has cached geometry, so the announcement would be "
           "filtered and this test would pass without meaning anything";

    uint32_t pageIndex = UINT32_MAX;
    const compute::svo::ResidencyStatus st = pager.makeResident(
        cx, cy, cz, pageIndex, cuda->getMainStream(),
        compute::svo::DensityPager::ResidencyMode::Forced,
        compute::svo::DensityPager::ResidencyPurpose::Requested);
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    ASSERT_EQ(st, compute::svo::ResidencyStatus::Decoded)
        << "the chunk did not come back by a decode (" << compute::svo::toString(st)
        << "), so this is not the path under test";

    const std::vector<uint32_t> queued = primeFromAnnouncements();
    ASSERT_NE(std::find(queued.begin(), queued.end(), macroIdx), queued.end())
        << "chunk " << macroIdx << " came back from L2 with real density and was never "
           "announced as meshable. Its density is resident, its geometry is absent, and "
           "nothing in the engine has a reason to ask again -- which is the disconnect: a "
           "full density cache against an empty geometry cache";

    ASSERT_GT(pumpUntilIdle(), 0u) << "the bake never drained";

    const compute::render::ResolutionRecord* record = resolution.find(macroIdx);
    ASSERT_NE(record, nullptr) << "no record was published for the announced chunk";
    EXPECT_TRUE(hasGeometry(record))
        << "the chunk was baked and produced no blocks at all";
    EXPECT_GT(resolution.residentVertices(), 0u)
        << "the geometry cache still reports 0 vertices -- the Visual QA symptom exactly";
}

TEST_F(VoxelizedGeometryTest, ABoundarySampleFaultInStillAnnouncesNothing) {
    std::vector<uint32_t> ignored;
    svo.drainChunksWithNewDensity(ignored);

    const uint32_t macroIdx = findCompressedSurfaceChunk();
    ASSERT_NE(macroIdx, UINT32_MAX);

    const int32_t cx = (int32_t)(macroIdx % kGrid);
    const int32_t cy = (int32_t)(macroIdx / (kGrid * kGrid));
    const int32_t cz = (int32_t)((macroIdx / kGrid) % kGrid);

    uint32_t pageIndex = UINT32_MAX;
    const compute::svo::ResidencyStatus st = pager.makeResident(
        cx, cy, cz, pageIndex, cuda->getMainStream(),
        compute::svo::DensityPager::ResidencyMode::Forced,
        compute::svo::DensityPager::ResidencyPurpose::BoundarySample);
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
    ASSERT_EQ(st, compute::svo::ResidencyStatus::Decoded);

    std::vector<uint32_t> announced;
    svo.drainChunksWithNewDensity(announced);
    EXPECT_EQ(std::find(announced.begin(), announced.end(), macroIdx), announced.end())
        << "a boundary-sample fault-in announced its chunk. Every announcement expands "
           "into an eight-neighbour halo at every cascade, so this is the bake queue "
           "re-seeding itself out of its own progress";

    const compute::svo::ResidencyStatus again = pager.makeResident(
        cx, cy, cz, pageIndex, cuda->getMainStream(),
        compute::svo::DensityPager::ResidencyMode::Forced,
        compute::svo::DensityPager::ResidencyPurpose::Requested);
    ASSERT_EQ(again, compute::svo::ResidencyStatus::AlreadyResident);

    svo.drainChunksWithNewDensity(announced);
    EXPECT_NE(std::find(announced.begin(), announced.end(), macroIdx), announced.end())
        << "the deferred announcement was never paid, so this chunk holds density for "
           "the rest of the session and never grows a mesh";
}
