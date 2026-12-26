#include <gtest/gtest.h>

#include "compute/cudaManager.h"
#include "compute/svo/pingPongMeshCache.h"
#include "support/headless_gpu.h"

#include <vector>

using compute::render::kInvalidMeshHandle;
using compute::render::MeshResolution;
using compute::render::MeshRun;
using compute::render::MeshSlice;
using compute::render::PendingMesh;
using compute::render::PendingResolution;
using compute::render::PingPongMeshCache;
using compute::render::PingPongMeshCacheConfig;
using compute::render::PromoteResult;
using compute::render::ReleasedRun;
using compute::render::ResolutionRecord;

namespace {
    static_assert(PingPongMeshCache::kVertexStride % sizeof(uint32_t) == 0,
                  "the readback pattern indexes a vertex as whole words");

    constexpr uint32_t kWordsPerVertex = PingPongMeshCache::kVertexStride / sizeof(uint32_t);

    uint32_t patternWord(uint32_t tag, uint32_t wordIndex) { return (tag << 24) | wordIndex; }
}

class PingPongMeshCacheTest : public test_gpu::HeadlessGraphicsTest {
protected:
    CudaManager*      cuda   = nullptr;
    CUstream          stream = nullptr;
    PingPongMeshCache cache;

    void SetUp() override {
        test_gpu::HeadlessGraphicsTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        cuda = new CudaManager();
        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device.";
        }
        stream = cuda->getMainStream();
    }

    void TearDown() override {
        cache.destroy();
        if (cuda) {
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
        test_gpu::HeadlessGraphicsTest::TearDown();
    }

    [[nodiscard]] bool bringUp(uint32_t bufferMB = 1, uint32_t scratchMB = 1) {
        PingPongMeshCacheConfig config;
        config.bufferMB              = bufferMB;
        config.scratchMB             = scratchMB;
        config.maxMeshes = 64;
        return cache.initialize(cuda, &targets, config);
    }

    void fillScratch(const PendingMesh& mesh, uint32_t tag) {
        std::vector<uint32_t> words(static_cast<size_t>(mesh.vertexCount) * kWordsPerVertex);
        for (uint32_t k = 0; k < words.size(); ++k) words[k] = patternWord(tag, k);

        // On the cache's own stream, not the null one. A pageable cuMemcpyHtoD is
        // synchronous for the HOST but lands on the null stream, which a
        // CU_STREAM_NON_BLOCKING stream is not ordered against -- so the promote could read
        // scratch before the fill reached it. Latent for as long as the timing happened to
        // work; it stopped working when compaction started running every frame.
        ASSERT_EQ(cuMemcpyHtoDAsync(mesh.writeAddress, words.data(),
                                    words.size() * sizeof(uint32_t), stream),
                  CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    uint32_t bake(uint32_t macroIdx, uint32_t lod, uint32_t vertexCount, uint32_t tag) {
        return bakePending(macroIdx, lod, vertexCount, tag).handle;
    }

    PendingMesh bakePending(uint32_t macroIdx, uint32_t lod, uint32_t vertexCount, uint32_t tag) {
        const PendingMesh mesh = cache.appendMesh(macroIdx, lod, vertexCount);
        if (!mesh.valid()) return PendingMesh{};

        fillScratch(mesh, tag);
        return mesh;
    }

    std::vector<MeshSlice> readDeviceTable() {
        std::vector<MeshSlice> table(cache.config().maxMeshes);
        cuStreamSynchronize(stream);
        EXPECT_EQ(cuMemcpyDtoH(table.data(), cache.indirectionDevice(),
                               table.size() * sizeof(MeshSlice)),
                  CUDA_SUCCESS);
        return table;
    }

    std::vector<uint32_t> readActive(uint32_t firstVertex, uint32_t vertexCount) {
        std::vector<uint32_t> words(static_cast<size_t>(vertexCount) * kWordsPerVertex);
        cuStreamSynchronize(stream);
        EXPECT_EQ(cuMemcpyDtoH(words.data(),
                               cache.activeDevice() + static_cast<size_t>(firstVertex) *
                                                          PingPongMeshCache::kVertexStride,
                               words.size() * sizeof(uint32_t)),
                  CUDA_SUCCESS);
        return words;
    }

    void expectMeshOnDevice(uint32_t handle, uint32_t tag, uint32_t vertexCount) {
        const std::vector<MeshSlice> table = readDeviceTable();
        ASSERT_LT(handle, table.size());
        ASSERT_EQ(table[handle].vertexCount, vertexCount) << "tag " << tag;

        const std::vector<uint32_t> words = readActive(table[handle].firstVertex, vertexCount);

        size_t mismatches = 0;
        size_t firstBad   = 0;
        for (uint32_t k = 0; k < words.size(); ++k) {
            if (words[k] != patternWord(tag, k)) {
                if (mismatches == 0) firstBad = k;
                ++mismatches;
            }
        }
        EXPECT_EQ(mismatches, 0u)
            << "mesh tag " << tag << " at vertex " << table[handle].firstVertex << ": "
            << mismatches << " of " << words.size() << " words differ, first at word " << firstBad
            << " (read 0x" << std::hex << (mismatches ? words[firstBad] : 0u) << ")";
    }
};

TEST_F(PingPongMeshCacheTest, PromotedGeometryLandsWhereTheDeviceTableSaysItDoes) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    const uint32_t a = bake( 10,  0,  100,  1);
    const uint32_t b = bake(11, 0, 250, 2);
    const uint32_t c = bake(12, 0, 175, 3);
    ASSERT_NE(a, kInvalidMeshHandle);
    ASSERT_NE(b, kInvalidMeshHandle);
    ASSERT_NE(c, kInvalidMeshHandle);

    const PromoteResult result = cache.promoteScratch(stream);
    EXPECT_EQ(result.meshesPromoted, 3u);
    EXPECT_EQ(result.meshesRefused, 0u);
    EXPECT_EQ(result.verticesCopied, 525u);
    EXPECT_FALSE(result.compacted);

    expectMeshOnDevice(a, 1, 100);
    expectMeshOnDevice(b, 2, 250);
    expectMeshOnDevice(c, 3, 175);

    const std::vector<MeshSlice> table = readDeviceTable();
    EXPECT_EQ(table[a].firstVertex, 0u);
    EXPECT_EQ(table[b].firstVertex, 100u);
    EXPECT_EQ(table[c].firstVertex, 350u);

    EXPECT_EQ(cache.liveVertices(), 525u);
    EXPECT_EQ(cache.activeHead(), 525u);
    EXPECT_EQ(cache.stats().deadVertices, 0u);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, AMeshThatDoesNotFitIsRefusedAndTheOnesBeforeItSurvive) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    const uint32_t capacity = cache.capacityVertices();
    ASSERT_GT(capacity, 2000u);

    cache.beginFrame();
    const uint32_t big = bake(1, 0, capacity - 500, 7);
    ASSERT_NE(big, kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);

    cache.beginFrame();
    const uint32_t fits    = bake(2, 0, 400, 8);
    const uint32_t refused = bake(3, 0, 600, 9);
    ASSERT_NE(fits, kInvalidMeshHandle);
    ASSERT_NE(refused, kInvalidMeshHandle);

    const uint32_t headBefore = cache.activeHead();
    const PromoteResult result = cache.promoteScratch(stream);

    EXPECT_EQ(result.meshesPromoted, 1u);
    EXPECT_EQ(result.meshesRefused, 1u);
    EXPECT_TRUE(result.swapped)
        << "an overflowing promote no longer has a compaction to be refused: it always runs. "
           "What it did not do here is free any space, because nothing was dead -- so the "
           "oversized mesh is still refused.";
    EXPECT_EQ(cache.stats().promoteRefusals, 1u);

    expectMeshOnDevice(big, 7, capacity - 500);
    expectMeshOnDevice(fits, 8, 400);
    EXPECT_EQ(cache.activeHead(), headBefore + 400u);

    const std::vector<MeshSlice> table = readDeviceTable();
    EXPECT_EQ(table[refused].vertexCount, 0u);
    EXPECT_EQ(cache.handleOf(3, 0), kInvalidMeshHandle);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, ABakeLargerThanTheScratchIsRefusedRatherThanOverrunningIt) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    const PendingMesh tooBig = cache.appendMesh(1, 0, cache.capacityVertices() * 2);

    EXPECT_FALSE(tooBig.valid());
    EXPECT_EQ(tooBig.writeAddress, 0u) << "a refused reservation must not hand out an address";
    EXPECT_EQ(cache.stats().scratchRefusals, 1u);
    EXPECT_EQ(cache.handleOf(1, 0), kInvalidMeshHandle);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, AReBakeKeepsItsHandleAndItsOldGeometryUntilThePromotionLands) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    const uint32_t handle = bake(42, 2, 120, 5);
    ASSERT_NE(handle, kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);

    cache.beginFrame();
    const uint32_t again = bake(42, 2, 90, 6);
    EXPECT_EQ(again, handle) << "a re-bake of the same (macroIdx, lod) reuses its table slot";

    expectMeshOnDevice(handle, 5, 120);

    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);
    expectMeshOnDevice(handle, 6, 90);

    EXPECT_EQ(cache.liveVertices(), 90u);
    EXPECT_EQ(cache.stats().deadVertices, 120u) << "the replaced mesh is dead weight, not a hole";
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, InvalidationZeroesTheTableEntryAndLeavesTheVerticesUntouched) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    const uint32_t keep = bake(1, 0, 100, 1);
    const uint32_t kill = bake(2, 0, 150, 2);
    ASSERT_NE(keep, kInvalidMeshHandle);
    ASSERT_NE(kill, kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 2u);

    const MeshSlice doomed = readDeviceTable()[kill];
    const uint32_t headBefore = cache.activeHead();

    EXPECT_TRUE(cache.invalidateMesh(2, 0));
    EXPECT_FALSE(cache.invalidateMesh(2, 0)) << "a mesh cannot be retired twice";

    ASSERT_TRUE(cache.publishTable(stream));

    const std::vector<MeshSlice> table = readDeviceTable();
    EXPECT_EQ(table[kill].vertexCount, 0u);
    EXPECT_EQ(table[keep].vertexCount, 100u) << "its neighbour's entry must not move";

    const std::vector<uint32_t> words = readActive(doomed.firstVertex, doomed.vertexCount);
    size_t mismatches = 0;
    for (uint32_t k = 0; k < words.size(); ++k) {
        if (words[k] != patternWord(2, k)) ++mismatches;
    }
    EXPECT_EQ(mismatches, 0u) << "invalidation wrote to the geometry buffer";

    EXPECT_EQ(cache.activeHead(), headBefore) << "no bytes are recovered until a compaction";
    EXPECT_EQ(cache.liveVertices(), 100u);
    EXPECT_EQ(cache.stats().deadVertices, 150u);
    EXPECT_EQ(cache.handleOf(2, 0), kInvalidMeshHandle);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, InvalidatingAChunkRetiresEveryCascadeOfIt) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    ASSERT_NE(bake(77, 0, 100, 1), kInvalidMeshHandle);
    ASSERT_NE(bake(77, 1, 80, 2), kInvalidMeshHandle);
    ASSERT_NE(bake(77, 2, 60, 3), kInvalidMeshHandle);
    ASSERT_NE(bake(78, 0, 50, 4), kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 4u);

    EXPECT_EQ(cache.invalidateChunk(77), 3u);

    EXPECT_EQ(cache.handleOf(77, 0), kInvalidMeshHandle);
    EXPECT_EQ(cache.handleOf(77, 1), kInvalidMeshHandle);
    EXPECT_EQ(cache.handleOf(77, 2), kInvalidMeshHandle);
    EXPECT_NE(cache.handleOf(78, 0), kInvalidMeshHandle);

    EXPECT_EQ(cache.liveVertices(), 50u);
    EXPECT_EQ(cache.stats().deadVertices, 240u);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, CompactionMergesAdjacentSurvivorsSkipsTheDeadAndRewritesTheTable) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    const uint32_t a = bake(1, 0, 100, 1);
    const uint32_t b = bake(2, 0, 140, 2);
    const uint32_t c = bake(3, 0, 180, 3);
    const uint32_t d = bake(4, 0, 220, 4);
    const uint32_t e = bake(5, 0, 260, 5);
    const uint32_t f = bake(6, 0, 300, 6);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 6u);
    ASSERT_EQ(cache.activeHead(), 1200u);

    ASSERT_TRUE(cache.invalidateMesh(2, 0));
    ASSERT_TRUE(cache.invalidateMesh(5, 0));
    ASSERT_EQ(cache.liveVertices(), 800u);
    ASSERT_EQ(cache.stats().deadVertices, 400u);

    const renderer::gpuBuffer* before = cache.activeBuffer();
    const uint64_t blocksBefore = cache.stats().compactionBlocks;

    ASSERT_TRUE(cache.compactAndSwap(stream));

    EXPECT_EQ(cache.stats().compactionBlocks - blocksBefore, 4u)
        << "the scan is over the surviving blocks, one entry each -- not over coalesced runs";
    EXPECT_EQ(cache.stats().compactions, 1u);

    EXPECT_NE(cache.activeBuffer(), before) << "compaction must publish the buffer it wrote";
    EXPECT_EQ(cache.activeHead(), 800u) << "the dead weight is gone, not merely unreferenced";
    EXPECT_EQ(cache.liveVertices(), 800u);
    EXPECT_EQ(cache.stats().deadVertices, 0u);

    const std::vector<MeshSlice> table = readDeviceTable();
    EXPECT_EQ(table[a].firstVertex, 0u);
    EXPECT_EQ(table[c].firstVertex, 100u);
    EXPECT_EQ(table[d].firstVertex, 280u);
    EXPECT_EQ(table[f].firstVertex, 500u);

    expectMeshOnDevice(a, 1, 100);
    expectMeshOnDevice(c, 3, 180);
    expectMeshOnDevice(d, 4, 220);
    expectMeshOnDevice(f, 6, 300);

    EXPECT_EQ(table[b].vertexCount, 0u);
    EXPECT_EQ(table[e].vertexCount, 0u);

    EXPECT_EQ(cache.handleOf(1, 0), a);
    EXPECT_EQ(cache.handleOf(3, 0), c);
    EXPECT_EQ(cache.handleOf(4, 0), d);
    EXPECT_EQ(cache.handleOf(6, 0), f);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, GeometrySurvivesTwoCompactionsAndTheBufferRoundTrip) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    const uint32_t keep = bake(1, 0, 200, 1);
    const uint32_t dieA = bake(2, 0, 300, 2);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 2u);
    ASSERT_TRUE(cache.invalidateMesh(2, 0));

    ASSERT_TRUE(cache.compactAndSwap(stream));
    expectMeshOnDevice(keep, 1, 200);

    cache.beginFrame();
    const uint32_t dieB = bake(3, 0, 150, 3);
    ASSERT_NE(dieB, kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);
    ASSERT_TRUE(cache.invalidateMesh(3, 0));

    ASSERT_TRUE(cache.compactAndSwap(stream));

    expectMeshOnDevice(keep, 1, 200);
    EXPECT_EQ(cache.activeHead(), 200u);
    EXPECT_EQ(cache.stats().compactions, 2u);
    EXPECT_TRUE(cache.validate());

    (void)dieA;
    (void)dieB;
}

TEST_F(PingPongMeshCacheTest, ASwapInsideTheWindowIsRefusedRatherThanPerformed) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    const uint32_t keep = bake(1, 0, 200, 1);
    ASSERT_NE(bake(2, 0, 300, 2), kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 2u);
    ASSERT_TRUE(cache.invalidateMesh(2, 0));

    ASSERT_TRUE(cache.compactAndSwap(stream));

    cache.beginFrame();
    ASSERT_NE(bake(3, 0, 120, 3), kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);
    ASSERT_TRUE(cache.invalidateMesh(3, 0));

    const renderer::gpuBuffer* active = cache.activeBuffer();
    const uint32_t head = cache.activeHead();

    EXPECT_TRUE(cache.compactAndSwap(stream));
    EXPECT_NE(cache.activeBuffer(), active)
        << "a compaction was deferred. There is no window any more: it runs every frame, "
           "because a compaction that sometimes does not run is a scheduling variable that "
           "has to be reasoned about on every frame it skips.";
    EXPECT_LT(cache.activeHead(), head) << "the dead block was carried across the swap";
    EXPECT_EQ(cache.stats().compactions, 2u);

    expectMeshOnDevice(keep, 1, 200);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, CompactingWithNothingDeadStillRunsAndStillSwaps) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    const uint32_t handle = bake(1, 0, 200, 1);
    ASSERT_NE(handle, kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);

    const renderer::gpuBuffer* active = cache.activeBuffer();

    EXPECT_TRUE(cache.compactAndSwap(stream));
    EXPECT_NE(cache.activeBuffer(), active)
        << "the buffers must swap on every frame, so the caller never has to ask which one "
           "it is looking at";
    EXPECT_EQ(cache.activeHead(), 200u) << "a live block was dropped by a no-op compaction";
    EXPECT_EQ(cache.stats().compactions, 1u);

    expectMeshOnDevice(handle, 1, 200);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, AnEmptyCacheCompactsToNothingRatherThanRefusing) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    ASSERT_NE(bake(1, 0, 400, 1), kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);
    ASSERT_TRUE(cache.invalidateMesh(1, 0));

    EXPECT_TRUE(cache.compactAndSwap(stream));
    EXPECT_EQ(cache.activeHead(), 0u);
    EXPECT_EQ(cache.liveVertices(), 0u);
    EXPECT_EQ(cache.stats().deadVertices, 0u);
    EXPECT_EQ(cache.stats().compactionSkips, 1u)
        << "a frame with nothing alive still swaps, and is counted apart from the frames "
           "that actually moved something";
    EXPECT_TRUE(cache.validate());
}

// --- Slot lifecycle: a recycled handle is not the mesh that used to live in it ---
//
// The cache addresses geometry by a handle into a pool that recycles, and a resolution
// record keeps that handle for as long as it holds the chunk. Evicting A and admitting B
// hands B the same handle, so resolving A through the handle alone reads B's vertices --
// B's geometry drawn a second time, at A's place in the draw list. Every published run
// therefore carries the (chunk, cascade) key it was handed out for, and resolution checks it.

TEST_F(PingPongMeshCacheTest, ARecycledSlotNeverResolvesThroughTheRecordThatOwnedItBefore) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    constexpr uint32_t kCoordA = 100;
    constexpr uint32_t kCoordB = 200;

    cache.beginFrame();
    const PendingMesh pendingA = bakePending(kCoordA, 0, 128, 1);
    ASSERT_TRUE(pendingA.valid());
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);

    const uint32_t slot    = pendingA.handle;
    const MeshRun  storedA = cache.publishedRun(pendingA, kCoordA, 0);
    ASSERT_TRUE(storedA.valid());
    ASSERT_TRUE(cache.resolveRun(storedA).valid());

    ASSERT_TRUE(cache.invalidateMesh(kCoordA, 0));
    EXPECT_FALSE(cache.resolveRun(storedA).valid())
        << "an evicted run must stop resolving the moment its slot is retired";

    cache.beginFrame();
    const PendingMesh pendingB = bakePending(kCoordB, 0, 96, 2);
    ASSERT_TRUE(pendingB.valid());
    ASSERT_EQ(pendingB.handle, slot)
        << "the pool did not recycle the slot, so this run proves nothing about aliasing";
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);

    const MeshRun storedB = cache.publishedRun(pendingB, kCoordB, 0);
    ASSERT_TRUE(storedB.valid());

    EXPECT_FALSE(cache.resolveRun(storedA).valid())
        << "coordinate A resolved through a slot that now belongs to coordinate B -- this is "
           "the phantom: B's vertices, drawn a second time at A's place in the list";

    const MeshRun liveB = cache.resolveRun(storedB);
    ASSERT_TRUE(liveB.valid());
    EXPECT_EQ(liveB.vertexCount, 96u);
    EXPECT_EQ(cache.handleOf(kCoordB, 0), slot);
    EXPECT_EQ(cache.handleOf(kCoordA, 0), kInvalidMeshHandle);

    expectMeshOnDevice(slot, 2, 96);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, TheResolutionRecordOfAnEvictedChunkResolvesToNothing) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    MeshResolution resolution;
    resolution.setRunSource(&cache);

    constexpr uint32_t kCoordA = 7;
    constexpr uint32_t kCoordB = 9;

    cache.beginFrame();
    const PendingMesh pendingA = bakePending(kCoordA, 0, 200, 1);
    ASSERT_TRUE(pendingA.valid());
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);

    PendingResolution publishA;
    publishA.macroIdx = kCoordA;
    publishA.cx       = kCoordA;
    publishA.lodMask  = 1u;
    publishA.lod[0]   = cache.publishedRun(pendingA, kCoordA, 0);

    std::vector<ReleasedRun> released;
    resolution.publish(publishA, released);

    const ResolutionRecord* recordA = resolution.find(kCoordA);
    ASSERT_NE(recordA, nullptr);
    ASSERT_TRUE(resolution.resolveRun(recordA->lod[0]).valid());

    // A copy of exactly what the draw walk reads. The eviction below clears the record, so
    // this stands in for any reference that outlives it: a draw entry already chosen, a
    // cascade walk that already picked its anchor, a record a later publish did not touch.
    const MeshRun  strandedA = recordA->lod[0];
    const uint32_t slot      = strandedA.storageTag;

    released.clear();
    resolution.evict(kCoordA, released);
    ASSERT_EQ(released.size(), 1u);
    ASSERT_TRUE(cache.releaseRun(released[0].macroIdx, released[0].lod, released[0].run.storageTag));

    cache.beginFrame();
    const PendingMesh pendingB = bakePending(kCoordB, 0, 150, 2);
    ASSERT_TRUE(pendingB.valid());
    ASSERT_EQ(pendingB.handle, slot) << "the pool did not recycle the slot";
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);

    PendingResolution publishB;
    publishB.macroIdx = kCoordB;
    publishB.cx       = kCoordB;
    publishB.lodMask  = 1u;
    publishB.lod[0]   = cache.publishedRun(pendingB, kCoordB, 0);

    released.clear();
    resolution.publish(publishB, released);
    EXPECT_TRUE(released.empty()) << "B never held a run of its own before now";

    EXPECT_EQ(resolution.find(kCoordA), nullptr);
    EXPECT_FALSE(resolution.resolveRun(strandedA).valid())
        << "a reference to the evicted chunk resolved to the chunk that took its slot";

    const ResolutionRecord* recordB = resolution.find(kCoordB);
    ASSERT_NE(recordB, nullptr);
    const MeshRun liveB = resolution.resolveRun(recordB->lod[0]);
    ASSERT_TRUE(liveB.valid());
    EXPECT_EQ(liveB.vertexCount, 150u);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, ReleasingAStaleRunCannotRetireTheMeshThatTookItsSlot) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    constexpr uint32_t kCoordA = 300;
    constexpr uint32_t kCoordB = 400;

    cache.beginFrame();
    const PendingMesh pendingA = bakePending(kCoordA, 0, 64, 1);
    ASSERT_TRUE(pendingA.valid());
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);

    const MeshRun  storedA = cache.publishedRun(pendingA, kCoordA, 0);
    const uint32_t slot    = storedA.storageTag;

    ASSERT_TRUE(cache.invalidateMesh(kCoordA, 0));

    cache.beginFrame();
    const PendingMesh pendingB = bakePending(kCoordB, 0, 64, 2);
    ASSERT_TRUE(pendingB.valid());
    ASSERT_EQ(pendingB.handle, slot);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);

    EXPECT_FALSE(cache.releaseRun(kCoordA, 0, storedA.storageTag))
        << "a late release for the evicted chunk must not retire the mesh that took the slot";

    EXPECT_EQ(cache.handleOf(kCoordB, 0), slot);
    EXPECT_TRUE(cache.resolveRun(cache.publishedRun(pendingB, kCoordB, 0)).valid());
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, RefusedRefreshCannotPublishThePreviousRunAsCurrent) {
    if (!bringUp()) GTEST_SKIP() << "CUDA interop unavailable";
    const auto count = cache.capacityVertices()/2 + 1;
    cache.beginFrame();
    const auto initial = bakePending(10,0,count,1);
    ASSERT_TRUE(initial.valid());
    // Fill the rest so a one-vertex growth really cannot fit even after
    // reclaiming the original. Same-size replacements now fit exactly.
    const auto neighbor = bake(11,0,cache.capacityVertices()-count,4);
    ASSERT_NE(neighbor,kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted,2u);
    auto live = cache.publishedRun(initial,10,0);
    ASSERT_TRUE(live.valid());

    cache.beginFrame();
    const auto refused = bakePending(10,0,count+1,2);
    ASSERT_EQ(refused.handle,initial.handle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesRefused,1u);
    EXPECT_FALSE(cache.publishedRun(refused,10,0).valid());
    EXPECT_TRUE(cache.resolveRun(live).valid());
    auto sameSize = refused;
    sameSize.vertexCount=count;
    EXPECT_FALSE(cache.publishedRun(sameSize,10,0).valid());
    expectMeshOnDevice(initial.handle,1,count);
    expectMeshOnDevice(neighbor,4,cache.capacityVertices()-count);

    for (unsigned size : {96u, 240u, 72u}) {
        cache.beginFrame();
        const auto update = bakePending(10,0,size,3);
        ASSERT_EQ(update.handle,initial.handle);
        ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted,1u);
        cache.compactAndSwap(stream);
        ASSERT_TRUE(cache.publishedRun(update,10,0).valid());
        EXPECT_FALSE(cache.publishedRun(initial,10,0).valid());
        expectMeshOnDevice(initial.handle,3,size);
        EXPECT_TRUE(cache.validate());
    }
}

TEST_F(PingPongMeshCacheTest, FullPoolReplacesInPlaceAndUsesShrinkCreditAcrossTheBatch) {
    if (!bringUp()) GTEST_SKIP() << "CUDA interop unavailable";
    const auto capacity = cache.capacityVertices();
    cache.beginFrame();
    const auto a = bakePending(1,0,300,1);
    const auto b = bakePending(2,0,500,2);
    const auto c = bakePending(3,0,capacity-800,3);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted,3u);

    cache.beginFrame();
    const auto equal = bakePending(1,0,300,4);
    ASSERT_EQ(equal.handle,a.handle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted,1u);
    EXPECT_FALSE(cache.publishedRun(a,1,0).valid());
    EXPECT_TRUE(cache.publishedRun(equal,1,0).valid());
    expectMeshOnDevice(a.handle,4,300);

    cache.beginFrame();
    const auto impossible = bakePending(4,0,301,5);
    const auto grow = bakePending(1,0,600,6);
    const auto shrink = bakePending(2,0,200,7);
    ASSERT_TRUE(impossible.valid());
    ASSERT_EQ(grow.handle,a.handle);
    ASSERT_EQ(shrink.handle,b.handle);
    const auto result = cache.promoteScratch(stream);
    EXPECT_EQ(result.meshesRefused,1u);
    EXPECT_EQ(result.meshesPromoted,2u);
    EXPECT_EQ(result.verticesCopied,800u);
    EXPECT_EQ(cache.handleOf(4,0),kInvalidMeshHandle);
    EXPECT_EQ(cache.liveVertices(),capacity);
    EXPECT_EQ(cache.activeHead(),capacity);
    EXPECT_TRUE(cache.validate());
    expectMeshOnDevice(a.handle,6,600);
    expectMeshOnDevice(b.handle,7,200);
    expectMeshOnDevice(c.handle,3,capacity-800);
    ASSERT_TRUE(cache.compactAndSwap(stream));
    expectMeshOnDevice(a.handle,6,600);
    expectMeshOnDevice(b.handle,7,200);
    expectMeshOnDevice(c.handle,3,capacity-800);
    EXPECT_TRUE(cache.validate());
}
