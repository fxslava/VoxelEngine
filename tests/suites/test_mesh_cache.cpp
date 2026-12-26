

#include <gtest/gtest.h>
#include <array>

#include "compute/memory/meshBlockAllocator.h"
#include "compute/svo/virtualGeometryManager.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/meshResolution.h"
#include "compute/svo/pingPongMeshCache.h"
#include "core/pageIdFeedback.h"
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

TEST(MeshCacheTemperature, OnlyCameraFeedbackHeatsAPublishedRun) {
    compute::render::MeshResolution resolution;
    auto pending = emptyPending(42, 0);
    pending.lod[0] = fakeRun(12);
    publishInto(resolution, pending);
    ASSERT_NE(resolution.find(42), nullptr);
    EXPECT_EQ(resolution.find(42)->lastUsedTick, 0u);
    std::array<float, compute::svo::SVO_MAX_LODS> minBands{}, maxBands{};
    maxBands.fill(10000.0f);
    resolution.buildDrawLists(0, 0, 0, minBands.data(), maxBands.data());
    EXPECT_EQ(resolution.find(42)->lastUsedTick, 0u);
    const uint32_t visible[] = {42};
    resolution.setVisibleChunks(visible, 1);
    const auto stamp = resolution.find(42)->lastUsedTick;
    EXPECT_GT(stamp, 0u);
    resolution.setVisibleChunks(nullptr, 0);
    resolution.markStale(42);
    publishInto(resolution, pending);
    EXPECT_EQ(resolution.find(42)->lastUsedTick, stamp);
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

class VirtualGeometryBakeTest : public test_gpu::HeadlessGraphicsTest {
protected:
    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;
    compute::render::PingPongMeshCache cache;
    compute::render::MeshResolution     resolution;
    compute::svo::VirtualGeometryManager geometry;
    CUdeviceptr dMipChunkList = 0;

    virtual uint32_t chooseCapacity() const { return 1 << 20; }

    virtual uint32_t chooseScratchMB() const { return 16; }

    virtual uint32_t chooseChunksPerBatch() const { return 16; }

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
        svo.flipPageTables(stream);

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
        storeConfig.scratchMB      = chooseScratchMB();
        if (!cache.initialize(cuda, &targets, storeConfig)) {
            GTEST_SKIP() << "SKIPPED: the mesh pool could not be shared with CUDA on this adapter.";
        }

        compute::svo::VirtualGeometryConfig geometryConfig;
        geometryConfig.maxChunksPerBatch = chooseChunksPerBatch();
        resolution.setRunSource(&cache);
        ASSERT_TRUE(geometry.initialize(cuda, &svo, &cache, &resolution, geometryConfig));
    }

    void TearDown() override {
        if (cuda) {
            if (dMipChunkList) { cuMemFree(dMipChunkList); dMipChunkList = 0; }
            geometry.destroy();
            cache.destroy();
            svo.destroy();
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
        test_gpu::HeadlessGraphicsTest::TearDown();
    }

    std::vector<uint32_t> pullSet;

    void pullWholeWorld(uint32_t lodMask = 0xFFFFFFFFu) {
        pullSet.clear();
        const size_t cells = (size_t)svo.getGridX() * svo.getGridY() * svo.getGridZ();
        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
            if ((lodMask & (1u << lod)) == 0) continue;
            for (size_t macroIdx = 0; macroIdx < cells; ++macroIdx) {
                pullSet.push_back(core::packPageId(static_cast<uint32_t>(macroIdx), lod));
            }
        }
    }

    void stopPulling() {
        pullSet.clear();
        geometry.submitVisible(nullptr, 0);
    }

    // A pull is per-frame: the visible set is what the GPU reported THIS frame, so a
    // loop that means to keep asking has to keep saying so.
    void tick() {
        if (!pullSet.empty()) {
            geometry.submitVisible(pullSet.data(), (uint32_t)pullSet.size());
        }
        geometry.update();
    }

    uint32_t pumpUntilIdle(uint32_t timeoutMs = 5000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        uint32_t ticks = 0;

        while (std::chrono::steady_clock::now() < deadline) {
            if (!pullSet.empty()) {
                geometry.submitVisible(pullSet.data(), (uint32_t)pullSet.size());
            }
            geometry.update();
            ++ticks;
            if (geometry.stats().matched == 0) {
                cuStreamSynchronize(geometry.stream());
                return ticks;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return 0;
    }

    void submitVisible(const std::vector<uint32_t>& macroIds, uint32_t lod) {
        std::vector<uint32_t> packed;
        packed.reserve(macroIds.size());
        for (const uint32_t macroIdx : macroIds) packed.push_back(core::packPageId(macroIdx, lod));
        geometry.submitVisible(packed.data(), (uint32_t)packed.size());
    }

    std::vector<uint32_t> residentMacros() const {
        std::vector<uint32_t> out;
        for (const auto& [macroIdx, record] : resolution.records()) out.push_back(macroIdx);
        return out;
    }

    size_t chunksWithGeometry() const {
        size_t count = 0;
        for (const auto& [macroIdx, record] : resolution.records()) {
            (void)macroIdx;
            if (record.hasGeometry()) ++count;
        }
        return count;
    }

    size_t chunksWithGeometryAt(uint32_t lod) const {
        size_t count = 0;
        for (const auto& [macroIdx, record] : resolution.records()) {
            (void)macroIdx;
            if (record.lod[lod].valid()) ++count;
        }
        return count;
    }
};

TEST_F(VirtualGeometryBakeTest, ChunksInOneJobGetTheirOwnBlocks) {
    geometry.invalidateChunk(2, 2, 2);
    pullWholeWorld();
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

TEST_F(VirtualGeometryBakeTest, ChunksWithNoResidentPageBakeToNothing) {
    const uint32_t cx = 1, cy = 1, cz = 1;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    svo.markPageCompressed((int32_t)cx, (int32_t)cy, (int32_t)cz);
    svo.flipPageTables(cuda->getAsyncStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS);

    geometry.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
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

TEST_F(VirtualGeometryBakeTest, InvalidationTouchesTheSevenNegativeNeighbours) {
    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(), 0u);
    stopPulling();

    geometry.invalidateChunk(2, 2, 2);

    EXPECT_EQ(geometry.stats().haloChunks, 7u);

    for (int32_t dz = -1; dz <= 0; ++dz) {
        for (int32_t dy = -1; dy <= 0; ++dy) {
            for (int32_t dx = -1; dx <= 0; ++dx) {
                EXPECT_FALSE(geometry.isResident(
                    compute::svo::makePageKey(2 + dx, 2 + dy, 2 + dz, 0)))
                    << "neighbour (" << dx << "," << dy << "," << dz << ") kept its residency; "
                       "its mesh samples the edited chunk across the seam and is now wrong";
            }
        }
    }

    geometry.update();
    EXPECT_EQ(geometry.stats().matched, 0u)
        << "the halo asked the cache for those eight chunks. An invalidation drops them; "
           "putting them back is the puller's job.";
}

TEST_F(VirtualGeometryBakeTest, HaloIsClippedAtTheGridBoundary) {
    geometry.invalidateChunk(0, 0, 0);
    EXPECT_EQ(geometry.stats().haloChunks, 0u)
        << "a corner chunk has no negative neighbours inside the grid";
}

TEST_F(VirtualGeometryBakeTest, ADragConvergesRatherThanAccumulating) {
    pullWholeWorld();

    for (uint32_t frame = 0; frame < 60; ++frame) {
        geometry.invalidateChunk(2, 2, 2);
        tick();
    }

    pumpUntilIdle();
    EXPECT_GT(geometry.stats().chunksBaked, 0u) << "the drag never converged to a published bake";
    EXPECT_TRUE(geometry.isResident(compute::svo::makePageKey(2, 2, 2, 0)))
        << "sixty invalidations of one chunk left it unbaked, so the work is accumulating "
           "rather than being re-derived from residency each frame";
}

TEST_F(VirtualGeometryBakeTest, TheBatchIsFinishedWhenTheTickReturns) {
    geometry.invalidateChunk(2, 2, 2);
    pullWholeWorld();

    tick();

    EXPECT_GT(geometry.stats().matched, 0u) << "the frame matched nothing to do";
    EXPECT_GT(geometry.stats().chunksBaked + geometry.stats().chunksEmpty, 0u)
        << "the tick returned with its own batch still unpublished -- estimate and mesh are "
           "not one in-frame chain, so something can supersede a batch mid-flight";
}

TEST_F(VirtualGeometryBakeTest, AResidentAndStillNeededChunkIsInNeitherQueue) {
    geometry.invalidateAll();
    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(), 0u);
    ASSERT_GT(resolution.residentChunks(), 0u);

    const std::vector<uint32_t> resident = residentMacros();

    std::vector<uint32_t> packed;
    for (uint32_t lod = 0; lod < 3u; ++lod) {
        for (const uint32_t macroIdx : resident) packed.push_back(core::packPageId(macroIdx, lod));
    }
    geometry.submitVisible(packed.data(), (uint32_t)packed.size());

    geometry.update();

    EXPECT_GT(geometry.stats().neededChunks, 0u) << "nothing was declared visible";
    EXPECT_EQ(geometry.stats().additions, 0u)
        << "a resident chunk was queued for addition";
    EXPECT_EQ(geometry.stats().evictions, 0u)
        << "a chunk that is resident AND still needed was queued for eviction -- the two "
           "queues overlap, and the blind zip can evict what it is about to mesh";
    EXPECT_EQ(geometry.stats().matched, 0u);
}

TEST_F(VirtualGeometryBakeTest, AVictimIsKeptWhenTheAdditionItWouldFundCannotRun) {
    geometry.invalidateAll();
    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(), 0u);

    const std::vector<uint32_t> resident = residentMacros();
    ASSERT_FALSE(resident.empty());

    compute::svo::PageKey victim = compute::svo::kInvalidPageKey;
    for (const uint32_t macroIdx : resident) {
        const compute::render::ResolutionRecord* record = resolution.find(macroIdx);
        if (!record) continue;
        for (uint32_t lod = 0; lod < 3u; ++lod) {
            if (!record->lod[lod].valid()) continue;
            victim = compute::svo::makePageKey((int32_t)record->cx, (int32_t)record->cy,
                                               (int32_t)record->cz, lod);
            break;
        }
        if (victim != compute::svo::kInvalidPageKey) break;
    }
    ASSERT_NE(victim, compute::svo::kInvalidPageKey) << "nothing resident to stand as a victim";
    ASSERT_TRUE(geometry.isResident(victim));

    // An operation is a pair, and this one's addition can never run: the chunk it names is
    // outside the world. The victim is only lawful to take as the price of the addition, so
    // with the addition gone there is nothing to pay for.
    std::vector<compute::svo::GeometryOperation> ops(1);
    ops[0].slot     = 0;
    ops[0].evictKey = victim;
    ops[0].addKey   = compute::svo::makePageKey((int32_t)kGrid + 4, 0, 0, 0);

    const uint64_t evictedBefore  = geometry.stats().chunksEvicted;
    const uint64_t withheldBefore = geometry.stats().evictionsWithheld;

    geometry.applyOperations(ops);

    EXPECT_EQ(geometry.stats().chunksEvicted, evictedBefore)
        << "the victim was surrendered for an addition that could never run -- a net loss of "
           "residency, and under standing pressure one per frame forever";
    EXPECT_EQ(geometry.stats().evictionsWithheld, withheldBefore + 1u);
    EXPECT_TRUE(geometry.isResident(victim));
}

TEST_F(VirtualGeometryBakeTest, NothingIsEvictedWithoutAnAdditionToFund) {
    geometry.invalidateAll();
    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(), 0u);
    ASSERT_GT(resolution.residentChunks(), 0u);

    stopPulling();

    const uint64_t evictedBefore = geometry.stats().chunksEvicted;
    const size_t   residentBefore = resolution.residentChunks();

    for (uint32_t i = 0; i < 8; ++i) geometry.update();

    EXPECT_GT(geometry.stats().evictions, 0u)
        << "with nothing visible every resident page is an eviction CANDIDATE; if the queue is "
           "empty this test is not measuring the demand-driven property it claims to";
    EXPECT_EQ(geometry.stats().chunksEvicted, evictedBefore)
        << "the cache evicted pages no addition had asked to fund";
    EXPECT_EQ(resolution.residentChunks(), residentBefore);
}

TEST_F(VirtualGeometryBakeTest, PublishedBlocksMatchTheMeshersOwnCount) {
    geometry.invalidateAll();
    pullWholeWorld();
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

TEST_F(VirtualGeometryBakeTest, AllThreeLodsAreBaked) {
    geometry.invalidateAll();
    pullWholeWorld();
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

TEST_F(VirtualGeometryBakeTest, AllocatingAPageAnnouncesTheChunk) {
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

TEST_F(VirtualGeometryBakeTest, EvictingAChunkAnnouncesNothing) {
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

TEST_F(VirtualGeometryBakeTest, AChunkFaultingBackInAnnouncesNothing) {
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

TEST_F(VirtualGeometryBakeTest, AChunkGainingDensityForTheFirstTimeIsStillAnnounced) {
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

TEST_F(VirtualGeometryBakeTest, AWorldWipeAsksForAFullRescan) {
    std::vector<uint32_t> drained;
    svo.drainChunksWithNewDensity(drained);

    svo.clearAll(cuda->getAsyncStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS);

    EXPECT_TRUE(svo.drainChunksWithNewDensity(drained));
    EXPECT_TRUE(drained.empty());

    EXPECT_FALSE(svo.drainChunksWithNewDensity(drained));
}

TEST_F(VirtualGeometryBakeTest, AnInvalidationMakesAChunkNonResidentAndAsksForNothing) {
    const uint32_t cx = 2, cy = 2, cz = 2;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(), 0u);
    ASSERT_NE(resolution.find(macroIdx), nullptr) << "nothing was baked; this test proves nothing";

    stopPulling();
    geometry.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);

    EXPECT_FALSE(geometry.isResident(compute::svo::makePageKey((int32_t)cx, (int32_t)cy,
                                                              (int32_t)cz, 0)))
        << "an invalidation must drop residency; that is the whole of what it does";

    geometry.update();
    EXPECT_EQ(geometry.stats().matched, 0u)
        << "an edit put a chunk back into the addition queue. Nothing but PageID feedback and "
           "the vista may do that -- an editor tool only invalidates.";

    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(), 0u);
    EXPECT_TRUE(geometry.isResident(compute::svo::makePageKey((int32_t)cx, (int32_t)cy,
                                                              (int32_t)cz, 0)))
        << "a pull did not bring the invalidated chunk back";
}

TEST_F(VirtualGeometryBakeTest, CoarseLodsAreNeverBehindFineOnes) {
    geometry.setViewerPosition(0.0f, 0.0f, 0.0f);
    geometry.invalidateAll();
    pullWholeWorld();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
    uint64_t frame = 1;
    uint32_t ticks = 0;
    bool drained = false;

    uint32_t firstTickAt[compute::svo::SVO_MAX_LODS] = { 0, 0, 0 };

    while (std::chrono::steady_clock::now() < deadline) {
        tick();
        ++ticks;

        const compute::svo::VirtualGeometryStats& stats = geometry.stats();
        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
            if (firstTickAt[lod] == 0 && stats.bakedAtLod[lod] > 0) firstTickAt[lod] = ticks;
        }

        ASSERT_GE(stats.bakedAtLod[2], stats.bakedAtLod[1])
            << "at tick " << ticks << ": LOD1 has outrun LOD2, so the coarse baseline is "
               "being built after the detail that was supposed to wait for it";
        ASSERT_GE(stats.bakedAtLod[1], stats.bakedAtLod[0])
            << "at tick " << ticks << ": LOD0 has outrun LOD1";

        if (stats.matched == 0) { drained = true; break; }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    ASSERT_TRUE(drained) << "the backlog never drained";

    EXPECT_GT(firstTickAt[0], 0u);
    EXPECT_LE(firstTickAt[2], firstTickAt[1]) << "LOD1 was published before LOD2";
    EXPECT_LE(firstTickAt[1], firstTickAt[0]) << "LOD0 was published before LOD1";

    const uint32_t chunks = kGrid * kGrid * kGrid;
    EXPECT_EQ(geometry.stats().bakedAtLod[0], chunks);
    EXPECT_EQ(geometry.stats().bakedAtLod[1], chunks);
    EXPECT_EQ(geometry.stats().bakedAtLod[2], chunks);
}

namespace {
    constexpr uint32_t kNearCx = 1, kNearCy = 1, kNearCz = 1;
    constexpr uint32_t kNearMacro = (kNearCy * kGrid * kGrid) + (kNearCz * kGrid) + kNearCx;

    constexpr float kNearCentre = (kNearCx + 0.5f) * kDim;

}

TEST_F(VirtualGeometryBakeTest, TheNearestChunkIsInTheFirstBatchOfItsCascade) {
    geometry.setViewerPosition(kNearCentre, kNearCentre, kNearCentre);
    geometry.invalidateAll();
    pullWholeWorld();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
    bool sawAnyLod0 = false;
    bool nearHadItToo = false;

    while (std::chrono::steady_clock::now() < deadline) {
        tick();

        for (const auto& [macroIdx, record] : resolution.records()) {
            if (record.lod[0].valid()) { sawAnyLod0 = true; break; }
        }

        if (sawAnyLod0) {
            const compute::render::ResolutionRecord* nearest = resolution.find(kNearMacro);
            nearHadItToo = nearest != nullptr && nearest->lod[0].valid();
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    ASSERT_TRUE(sawAnyLod0) << "nothing ever reached LOD0";
    EXPECT_TRUE(nearHadItToo)
        << "the first LOD0 batch went to chunks farther from the camera than the one under "
           "it, so the addition queue is not ordered nearest-first inside a cascade";

    EXPECT_GT(geometry.stats().requestedChunks, 0u)
        << "the whole backlog drained in one batch; this world is too small for the "
           "ordering to be observable";
}

TEST_F(VirtualGeometryBakeTest, WithNoNearFieldTheCoarsePassStillComesFirst) {
    geometry.setViewerPosition(kNearCentre, kNearCentre, kNearCentre);
    geometry.invalidateAll();
    pullWholeWorld();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
    bool sawLod0 = false;
    uint64_t coarseAtThatMoment = 0, midAtThatMoment = 0;

    while (std::chrono::steady_clock::now() < deadline) {
        tick();

        const compute::render::ResolutionRecord* record = resolution.find(kNearMacro);
        if (record && record->lod[0].valid()) {
            coarseAtThatMoment = geometry.stats().bakedAtLod[2];
            midAtThatMoment    = geometry.stats().bakedAtLod[1];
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

TEST_F(VirtualGeometryBakeTest, AFinerPassKeepsTheCoarseBlocksItDidNotBake) {
    geometry.invalidateAll();
    pullWholeWorld();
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

TEST_F(VirtualGeometryBakeTest, MeshDrawItemsStayInsideThePool) {
    geometry.invalidateAll();
    pullWholeWorld();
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

TEST_F(VirtualGeometryBakeTest, EveryMeshDrawItemIsSomeRecordsBlock) {
    geometry.invalidateAll();
    pullWholeWorld();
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

TEST_F(VirtualGeometryBakeTest, AChunkIsListedAtOneLodOnly) {
    geometry.invalidateAll();
    pullWholeWorld();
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

TEST_F(VirtualGeometryBakeTest, WithNoBlendEveryDrawIsSolid) {
    geometry.invalidateAll();
    pullWholeWorld();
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

TEST_F(VirtualGeometryBakeTest, EveryFadingDrawHasItsComplementaryPartner) {
    geometry.invalidateAll();
    pullWholeWorld();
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

TEST_F(VirtualGeometryBakeTest, DrawnVerticesMatchTheListedBlocks) {
    geometry.invalidateAll();
    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(), 0u);

    buildAllDrawLists(resolution);

    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        uint64_t sum = 0;
        for (const compute::render::MeshDrawItem& item : resolution.drawList(lod)) sum += item.vertexCount;
        EXPECT_EQ(sum, (uint64_t)resolution.drawnVertices(lod)) << "LOD" << lod;
    }
}

class StarvedMeshPoolTest : public VirtualGeometryBakeTest {
protected:
    uint32_t chooseCapacity() const override { return 24u * 1024u; }
};

TEST_F(StarvedMeshPoolTest, EveryChunkWithASurfaceGetsGeometryAtSomeLod) {
    geometry.setViewerPosition(0.0f, 0.0f, 0.0f);
    geometry.invalidateAll();
    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(15000), 0u);

    uint32_t withGeometry = 0, withLod2 = 0, withLod0 = 0;
    for (const auto& [macroIdx, record] : resolution.records()) {
        (void)macroIdx;
        if (record.hasGeometry()) ++withGeometry;
        if (record.lod[2].valid()) ++withLod2;
        if (record.lod[0].valid()) ++withLod0;
    }

    EXPECT_GT(geometry.stats().allocFailures, 0u)
        << "the pool was not actually starved (" << cache.capacityVertices()
        << " vertices held the world); this test proves nothing at this size";

    EXPECT_GT(withGeometry, 0u);
    EXPECT_EQ(withGeometry, withLod2)
        << "a chunk holds geometry but no LOD2 block: the coarse baseline is incomplete, "
           "which is what a hole in the distance looks like on screen";
    EXPECT_LT(withLod0, withLod2)
        << "every chunk got its LOD0 block, so the pool was never under pressure";
}

// A pool with room for the world and a staging area with room for two or three chunks of
// it, which is what makes appendMesh() refuse for a reason that has nothing to do with what
// is in the chunk. "No room for it this frame" and "nothing is there" arrive at publish()
// looking identical, and only one of them is an answer.
class StarvedScratchTest : public VirtualGeometryBakeTest {
protected:
    uint32_t chooseScratchMB() const override { return 1u; }

    // The whole world in one batch, against a staging area that holds a fraction of it.
    uint32_t chooseChunksPerBatch() const override { return 64u; }
};

TEST_F(StarvedScratchTest, AReBakeTheScratchRefusesLeavesTheOldGeometryStanding) {
    geometry.setViewerPosition(0.0f, 0.0f, 0.0f);
    geometry.invalidateAll();
    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(30000), 0u);

    const size_t lod0Before = chunksWithGeometryAt(0);
    ASSERT_GT(lod0Before, 0u) << "nothing baked at LOD0; this test proves nothing";

    const uint64_t refusedBefore = cache.stats().scratchRefusals;
    const uint64_t evictedBefore = geometry.stats().chunksEvicted;

    // Every record goes stale and the pull narrows to LOD0, so one batch asks for the whole
    // world's finest cascade at once -- far more than the staging area can take in a frame.
    // Nothing is EVICTED here: a stale record is not an eviction candidate, so a chunk that
    // loses its LOD0 block lost it to the refusal and to nothing else.
    geometry.invalidateAll();
    pullWholeWorld(0x1u);

    size_t low = lod0Before;
    for (uint32_t i = 0; i < 24; ++i) {
        tick();
        low = std::min(low, chunksWithGeometryAt(0));
    }
    cuStreamSynchronize(geometry.stream());

    ASSERT_GT(cache.stats().scratchRefusals, refusedBefore)
        << "the staging area refused nothing on the second pass, so this run does not "
           "exercise the refusal at all";
    ASSERT_EQ(geometry.stats().chunksEvicted, evictedBefore)
        << "something was evicted, so a drop below would not be attributable to the refusal";

    EXPECT_EQ(low, lod0Before)
        << "the count of chunks holding a LOD0 block fell to " << low << " from " << lod0Before
        << " -- a re-bake the pool refused was published as an answer, and the geometry the "
           "chunk was still drawing went with it";
}

class ChunkBoundaryPaddingTest : public test_gpu::HeadlessGraphicsTest {
protected:
    static constexpr uint32_t kUniformGrid = 2;

    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;
    compute::render::PingPongMeshCache cache;
    compute::render::MeshResolution     resolution;
    compute::svo::VirtualGeometryManager geometry;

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
        svo.flipPageTables(stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        compute::render::PingPongMeshCacheConfig storeConfig;
        storeConfig.bufferVertices = 1u << 18;
        storeConfig.scratchMB      = 16;
        if (!cache.initialize(cuda, &targets, storeConfig)) {
            GTEST_SKIP() << "SKIPPED: the mesh pool could not be shared with CUDA on this adapter.";
        }
        compute::svo::VirtualGeometryConfig geometryConfig;
        geometryConfig.maxChunksPerBatch = 16;
        resolution.setRunSource(&cache);
        ASSERT_TRUE(geometry.initialize(cuda, &svo, &cache, &resolution, geometryConfig));
    }

    void TearDown() override {
        if (cuda) {
            geometry.destroy();
            cache.destroy();
            svo.destroy();
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
        test_gpu::HeadlessGraphicsTest::TearDown();
    }

    uint32_t bakeOriginAndCountVertices() {
        geometry.invalidateChunk(0, 0, 0);

        const uint32_t pull = core::packPageId(0u, 0u);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        while (std::chrono::steady_clock::now() < deadline) {
            geometry.submitVisible(&pull, 1u);
            geometry.update();
            if (geometry.stats().matched == 0) break;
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
    svo.flipPageTables(cuda->getAsyncStream());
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
    compute::svo::VirtualGeometryManager geometry;
    compute::svo::DensityPager pager;
    compute::svo::SectorEncoder authoringEncoder;

    virtual uint32_t arenaSlots()   const { return 24; }

    virtual uint32_t chunksPerBatch() const { return 4; }

    virtual uint32_t meshCapacity() const { return 1u << 20; }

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
        config.coarseReservePages = 0;

        ASSERT_TRUE(svo.initialize(cuda, arenaSlots(), config));
        ASSERT_EQ(svo.unifiedPool()->pageCount(), arenaSlots())
            << "no ceilings remain, so the pool size is the only pressure this fixture has";

        compute::svo::DensityArenaConfig arenaConfig;
        arenaConfig.slotCount = arenaSlots();
        ASSERT_TRUE(pager.initialize(cuda, &svo, arenaConfig));

        ASSERT_TRUE(authoringEncoder.initialize(cuda));

        ASSERT_NO_FATAL_FAILURE(authorWorldAsBitstreams());

        compute::render::PingPongMeshCacheConfig storeConfig;
        storeConfig.bufferVertices = meshCapacity();
        storeConfig.scratchMB      = 16;
        if (!cache.initialize(cuda, &targets, storeConfig)) {
            GTEST_SKIP() << "SKIPPED: the mesh pool could not be shared with CUDA on this adapter.";
        }

        compute::svo::VirtualGeometryConfig geometryConfig;
        geometryConfig.maxChunksPerBatch = chunksPerBatch();
        geometryConfig.lodMask = 0x1;
        resolution.setRunSource(&cache);
        ASSERT_TRUE(geometry.initialize(cuda, &svo, &cache, &resolution, geometryConfig));
        geometry.setDensityPager(&pager);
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

        svo.flipPageTables(stream);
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
            geometry.destroy();
            cache.destroy();
            pager.destroy();
            svo.destroy();
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
        test_gpu::HeadlessGraphicsTest::TearDown();
    }

    std::vector<uint32_t> pullSet;

    void pullWholeWorld(uint32_t lodMask = 0xFFFFFFFFu) {
        pullSet.clear();
        const size_t cells = (size_t)svo.getGridX() * svo.getGridY() * svo.getGridZ();
        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
            if ((lodMask & (1u << lod)) == 0) continue;
            for (size_t macroIdx = 0; macroIdx < cells; ++macroIdx) {
                pullSet.push_back(core::packPageId(static_cast<uint32_t>(macroIdx), lod));
            }
        }
    }

    void stopPulling() {
        pullSet.clear();
        geometry.submitVisible(nullptr, 0);
    }

    // A pull is per-frame: the visible set is what the GPU reported THIS frame, so a
    // loop that means to keep asking has to keep saying so.
    void tick() {
        if (!pullSet.empty()) {
            geometry.submitVisible(pullSet.data(), (uint32_t)pullSet.size());
        }
        geometry.update();
    }

    uint32_t pumpUntilIdle(uint32_t timeoutMs = 15000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        uint32_t ticks = 0;

        while (std::chrono::steady_clock::now() < deadline) {
            if (!pullSet.empty()) {
                geometry.submitVisible(pullSet.data(), (uint32_t)pullSet.size());
            }
            geometry.update();
            ++ticks;
            if (geometry.stats().matched == 0) return ticks;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return 0;
    }

    uint32_t pageTableEntry(uint32_t cx, uint32_t cy, uint32_t cz) const {
        return svo.getHostPageTable()[cy * kGrid * kGrid + cz * kGrid + cx];
    }

    // Under a whole-world pull every resident chunk is still wanted, so the eviction queue
    // is empty by construction and the cache can only ever grow. A pull that MOVES is what
    // makes an addition and an eviction meet in the same operation.
    void pullHalf(bool second) {
        pullSet.clear();
        const size_t cells = (size_t)svo.getGridX() * svo.getGridY() * svo.getGridZ();
        const size_t begin = second ? cells / 2 : 0;
        const size_t end   = second ? cells : cells / 2;

        for (size_t macroIdx = begin; macroIdx < end; ++macroIdx) {
            pullSet.push_back(core::packPageId(static_cast<uint32_t>(macroIdx), 0u));
        }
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
    geometry.invalidateAll();
    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(), 0u) << "the paged geometry manager never drained";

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
                svo.flipPageTables(cuda->getMainStream());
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
    geometry.invalidateAll();
    pullWholeWorld();
    const uint32_t ticks = pumpUntilIdle();
    ASSERT_GT(ticks, 0u) << "the manager never drained -- a deferred addition was probably lost";

    EXPECT_EQ(geometry.stats().matched, 0u) << "chunks were left owed a mesh";

    EXPECT_GT(geometry.stats().chunksBaked, 0u);
    EXPECT_GT(pager.stats().evictions, 0u) << "no pressure was exercised";

    EXPECT_LE(geometry.stats().chunksEvicted, geometry.stats().batchedChunks)
        << "an eviction was carried out without the addition it was funding";
}

TEST_F(VoxelBakePagedTest, TheManagerTakesNoPinsAtAll) {
    geometry.invalidateAll();
    pullWholeWorld();
    ASSERT_GT(pumpUntilIdle(), 0u);
    ASSERT_GT(geometry.stats().chunksBaked, 0u) << "nothing baked; this test proves nothing";

    EXPECT_EQ(pager.arena().stats().pinnedSlots, 0u)
        << "a pin was taken. What keeps the boundary neighbourhood alive is Phase 1's density "
           "needed set filtering it out of the eviction queue, not a refcount held across time.";
}

TEST_F(VoxelBakePagedTest, TheDensityNeededSetCollapsesSharedNeighbours) {
    geometry.setViewerPosition(0.0f, 0.0f, 0.0f);

    geometry.invalidateAll();
    pullWholeWorld();

    // A whole-world pull against a 24-page pool never quiesces -- demand outruns the
    // pool for as long as the pull stands -- so this counts ticks rather than waiting
    // for an idle that is not coming.
    for (uint32_t i = 0; i < 64; ++i) tick();
    cuStreamSynchronize(geometry.stream());

    const compute::svo::VirtualGeometryStats& s = geometry.stats();
    ASSERT_GT(s.residencyRequests, 100u) << "nothing was baked; this test proves nothing";

    EXPECT_LT(s.residencyAcquires, s.residencyRequests)
        << "every neighbour reached the pager -- the frame's density set is not deduplicating";

    EXPECT_LE((double)s.residencyAcquires, 0.85 * (double)s.residencyRequests)
        << "acquires " << s.residencyAcquires << " of " << s.residencyRequests
        << " requests -- the collapse is within noise of doing nothing";
}

class VoxelizedGeometryTest : public VoxelBakePagedTest {
protected:
    std::vector<uint32_t> primeFromAnnouncements() {
        std::vector<uint32_t> announced;
        svo.drainChunksWithNewDensity(announced);

        std::vector<uint32_t> queued;
        for (const uint32_t macroIdx : announced) {
            const auto existing = resolution.records().find(macroIdx);
            if (existing != resolution.records().end() &&
                existing->second.state == compute::render::ChunkMeshState::Resident) {
                continue;
            }
            if (resolution.isKnownEmptyAt(macroIdx, 0)) continue;

            geometry.invalidateChunk((int32_t)(macroIdx % kGrid),
                                     (int32_t)(macroIdx / (kGrid * kGrid)),
                                     (int32_t)((macroIdx / kGrid) % kGrid));
            queued.push_back(macroIdx);
        }

        pullSet.clear();
        for (const uint32_t macroIdx : queued) {
            pullSet.push_back(core::packPageId(macroIdx, 0u));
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

TEST_F(VoxelizedGeometryTest, RetainedRefreshRejectsSupersededEstimateWithoutGrantsOrNewSlots) {
    geometry.setVistaEnabled(false);
    const auto macro = findCompressedSurfaceChunk();
    ASSERT_NE(macro, UINT32_MAX);
    const int32_t x = macro % kGrid, y = macro / (kGrid*kGrid), z = (macro/kGrid) % kGrid;
    const auto key = compute::svo::makePageKey(x,y,z,0);
    pullSet = {core::packPageId(macro,0)};
    ASSERT_GT(pumpUntilIdle(), 0u);
    ASSERT_TRUE(hasGeometry(resolution.find(macro)));
    auto* pages = pager.pageManager();
    const auto slot = pages->pageOf(key);
    ASSERT_NE(slot, compute::memory::kInvalidPage);
    const auto original = resolution.find(macro)->lod[0];
    const auto visibility = pages->coordinatorView().lastVisibleFrame(key);
    const auto before = pages->residencyStats();

    for (unsigned i = 0; i < 20; ++i) geometry.invalidateChunk(x,y,z);
    tick();
    EXPECT_EQ(geometry.stats().refreshes, 1u);
    EXPECT_EQ(geometry.stats().additions, 0u);
    EXPECT_EQ(geometry.stats().matched, 1u);
    ASSERT_EQ(cuStreamSynchronize(geometry.stream()), CUDA_SUCCESS);
    geometry.invalidateChunk(x,y,z);
    tick(); // The previous estimate completed but no longer owns this revision.
    EXPECT_EQ(geometry.stats().estimateDiscardedChunks, 1u);
    EXPECT_TRUE(cache.resolveRun(original).valid());
    EXPECT_EQ(geometry.stats().refreshed, 0u);
    ASSERT_GT(pumpUntilIdle(), 0u);
    ASSERT_TRUE(hasGeometry(resolution.find(macro)));
    EXPECT_EQ(resolution.find(macro)->lod[0].storageTag, original.storageTag);
    EXPECT_EQ(geometry.stats().refreshed, 1u);
    EXPECT_GT(geometry.stats().refreshSlotChecks, 0u);
    EXPECT_EQ(geometry.stats().refreshSlotChanges, 0u);
    EXPECT_EQ(pages->pageOf(key), slot);
    EXPECT_EQ(pages->coordinatorView().lastVisibleFrame(key), visibility);
    EXPECT_EQ(pages->residencyStats().requested, before.requested);
    EXPECT_EQ(pages->residencyStats().granted, before.granted);
    EXPECT_EQ(pages->residencyStats().fundedByEviction, before.fundedByEviction);
    EXPECT_EQ(pages->pinCount(key), 0u);
}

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

    {
        std::vector<compute::svo::PageOperation> ops;
        pager.pageManager()->planResidency(
            std::vector<compute::svo::PageKey>{ compute::svo::makePageKey(cx, cy, cz, 0) },
            UINT32_MAX, ops);
    }

    uint32_t pageIndex = UINT32_MAX;
    const compute::svo::ResidencyStatus st = pager.makeResident(
        cx, cy, cz, pageIndex, cuda->getMainStream(),
        compute::svo::DensityPager::ResidencyPurpose::BoundarySample);
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
    ASSERT_EQ(st, compute::svo::ResidencyStatus::Decoded)
        << "a boundary sample cannot allocate in any mode -- Phase 1 grants its page, and "
           "this test has to grant it the same way before it can exercise the fault";

    std::vector<uint32_t> announced;
    svo.drainChunksWithNewDensity(announced);
    EXPECT_EQ(std::find(announced.begin(), announced.end(), macroIdx), announced.end())
        << "a boundary-sample fault-in announced its chunk. Every announcement expands "
           "into an eight-neighbour halo at every cascade, so this is the bake queue "
           "re-seeding itself out of its own progress";

    const compute::svo::ResidencyStatus again = pager.makeResident(
        cx, cy, cz, pageIndex, cuda->getMainStream(),
        compute::svo::DensityPager::ResidencyPurpose::Requested);
    ASSERT_EQ(again, compute::svo::ResidencyStatus::AlreadyResident);

    svo.drainChunksWithNewDensity(announced);
    EXPECT_NE(std::find(announced.begin(), announced.end(), macroIdx), announced.end())
        << "the deferred announcement was never paid, so this chunk holds density for "
           "the rest of the session and never grows a mesh";
}

TEST(MeshCacheTemperature, RefreshingOneCascadeDoesNotCleanAnotherAtTheSameAnchor) {
    compute::render::MeshResolution resolution;
    auto pending = emptyPending(42, 0);
    pending.lod[0] = fakeRun(12);
    pending.lod[2] = fakeRun(36);
    publishInto(resolution, pending);
    resolution.markStale(42);
    ASSERT_EQ(resolution.find(42)->staleMask, 5u);
    pending.lodMask = 1u;
    publishInto(resolution, pending);
    EXPECT_EQ(resolution.find(42)->staleMask, 4u);
    EXPECT_EQ(resolution.find(42)->lastUsedTick, 0u);
    pending.lodMask = 4u;
    publishInto(resolution, pending);
    EXPECT_EQ(resolution.find(42)->staleMask, 0u);
}
