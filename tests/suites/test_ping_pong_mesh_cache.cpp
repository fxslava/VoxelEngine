#include <gtest/gtest.h>

#include "compute/cudaManager.h"
#include "compute/svo/pingPongMeshCache.h"
#include "support/headless_gpu.h"

#include <vector>

using compute::render::kInvalidMeshHandle;
using compute::render::MeshSlice;
using compute::render::PendingMesh;
using compute::render::PingPongMeshCache;
using compute::render::PingPongMeshCacheConfig;
using compute::render::PromoteResult;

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
        const PendingMesh mesh = cache.appendMesh(macroIdx, lod, vertexCount);
        if (!mesh.valid()) return kInvalidMeshHandle;

        fillScratch(mesh, tag);
        return mesh.handle;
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
