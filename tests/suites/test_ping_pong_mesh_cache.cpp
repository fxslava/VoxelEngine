/**
 * @file test_ping_pong_mesh_cache.cpp
 * @brief The geometry pool's device paths: promotion, invalidation, compaction.
 *
 * Needs BOTH a CUDA device and a D3D12 one -- the buffers are shared, so there
 * is no half of this class that can be checked without the interop. What is
 * under test is not the bookkeeping but the bytes: every assertion here reads
 * back the INDIRECTION TABLE THE GPU HOLDS and then the vertices that table
 * points at, because a compaction that updates the host mirror and mis-copies
 * the geometry is exactly the failure the design exists to prevent, and it
 * would look like correct accounting from the host.
 *
 * The vertex pattern carries its own address: word j of vertex i is
 * `(tag << 24) | (i * 15 + j)`. A run copied from the wrong SOURCE fails on the
 * tag, and one landing at the wrong OFFSET fails on the index, so neither can
 * pass by resembling the other.
 *
 * Reading a shared buffer synchronously is forbidden mid-frame; this suite
 * never renders and never submits a command list, so nothing is in flight and
 * the readbacks below are the safe case (the same one destroy() relies on).
 */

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

    /// Deliberately tiny: 1 MiB is 17,476 vertices, so the buffer can be filled
    /// and overrun by a test in one frame rather than by a synthetic workload.
    [[nodiscard]] bool bringUp(uint32_t bufferMB = 1, uint32_t scratchMB = 1) {
        PingPongMeshCacheConfig config;
        config.bufferMB              = bufferMB;
        config.scratchMB             = scratchMB;
        config.maxMeshes             = 64;
        config.minFramesBetweenSwaps = 3;
        return cache.initialize(cuda, &targets, config);
    }

    /// Ages the swap window past minFramesBetweenSwaps.
    void openSwapWindow() {
        for (uint32_t i = 0; i < cache.config().minFramesBetweenSwaps; ++i) cache.beginFrame();
    }

    void fillScratch(const PendingMesh& mesh, uint32_t tag) {
        std::vector<uint32_t> words(static_cast<size_t>(mesh.vertexCount) * kWordsPerVertex);
        for (uint32_t k = 0; k < words.size(); ++k) words[k] = patternWord(tag, k);

        ASSERT_EQ(cuMemcpyHtoD(mesh.writeAddress, words.data(), words.size() * sizeof(uint32_t)),
                  CUDA_SUCCESS);
    }

    /// Reserves scratch, writes the pattern, and reports the handle.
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

    /// The whole assertion, GPU-side: the table the device holds names a slice,
    /// and that slice contains this mesh's vertices and no other's.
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

// ============================================================================
// PROMOTION
// ============================================================================

TEST_F(PingPongMeshCacheTest, PromotedGeometryLandsWhereTheDeviceTableSaysItDoes) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    const uint32_t a = bake(/*macro*/ 10, /*lod*/ 0, /*vertices*/ 100, /*tag*/ 1);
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

    // One copy, so the three land contiguous and in append order.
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

    // Fill nearly the whole buffer, leaving less room than the next bake wants.
    // Nothing is dead, so compaction has nothing to gain and cannot rescue it.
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
    EXPECT_FALSE(result.swapped) << "there was nothing dead to compact, so no swap was available";
    EXPECT_EQ(cache.stats().promoteRefusals, 1u);

    // The accepted prefix is intact and correctly placed...
    expectMeshOnDevice(big, 7, capacity - 500);
    expectMeshOnDevice(fits, 8, 400);
    EXPECT_EQ(cache.activeHead(), headBefore + 400u);

    // ...and the refused mesh is gone without a trace: no table entry, and the
    // handle it was minted for is back, not stranded.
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

    // Before the promotion the OLD mesh is still what the GPU would draw.
    expectMeshOnDevice(handle, 5, 120);

    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);
    expectMeshOnDevice(handle, 6, 90);

    EXPECT_EQ(cache.liveVertices(), 90u);
    EXPECT_EQ(cache.stats().deadVertices, 120u) << "the replaced mesh is dead weight, not a hole";
    EXPECT_TRUE(cache.validate());
}

// ============================================================================
// INVALIDATION
// ============================================================================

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

    // Invalidation does NOT publish: that is the caller's to do outside PHASE 3.
    ASSERT_TRUE(cache.publishTable(stream));

    // vertexCount == 0 IS the invalidation signal -- it retires the mesh without
    // touching the vertices an in-flight draw still points at.
    const std::vector<MeshSlice> table = readDeviceTable();
    EXPECT_EQ(table[kill].vertexCount, 0u);
    EXPECT_EQ(table[keep].vertexCount, 100u) << "its neighbour's entry must not move";

    // The bytes are still there, unmodified. This is the whole trade: O(1)
    // retirement that never writes the buffer a frame in flight is reading.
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
    ASSERT_NE(bake(78, 0, 50, 4), kInvalidMeshHandle);   // a different chunk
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

// ============================================================================
// COMPACTION -- the critical path
// ============================================================================

TEST_F(PingPongMeshCacheTest, CompactionMergesAdjacentSurvivorsSkipsTheDeadAndRewritesTheTable) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    // Six meshes, one frame, so they are laid down contiguously in this order.
    cache.beginFrame();
    const uint32_t a = bake(1, 0, 100, 1);
    const uint32_t b = bake(2, 0, 140, 2);
    const uint32_t c = bake(3, 0, 180, 3);
    const uint32_t d = bake(4, 0, 220, 4);
    const uint32_t e = bake(5, 0, 260, 5);
    const uint32_t f = bake(6, 0, 300, 6);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 6u);
    ASSERT_EQ(cache.activeHead(), 1200u);

    // Punch two holes. What is left is A | C D | F -- one isolated block, one
    // ADJACENT PAIR, and one more isolated block.
    ASSERT_TRUE(cache.invalidateMesh(2, 0));
    ASSERT_TRUE(cache.invalidateMesh(5, 0));
    ASSERT_EQ(cache.liveVertices(), 800u);
    ASSERT_EQ(cache.stats().deadVertices, 400u);

    const renderer::gpuBuffer* before = cache.activeBuffer();
    const uint64_t copiesBefore = cache.stats().compactionCopies;

    openSwapWindow();
    ASSERT_TRUE(cache.compactAndSwap(stream));

    // THE RUN MERGE: three copies, not four. C and D were already adjacent and
    // move as one, which is the property that keeps compaction off the critical
    // path.
    EXPECT_EQ(cache.stats().compactionCopies - copiesBefore, 3u);
    EXPECT_EQ(cache.stats().compactions, 1u);

    EXPECT_NE(cache.activeBuffer(), before) << "compaction must publish the buffer it wrote";
    EXPECT_EQ(cache.activeHead(), 800u) << "the dead weight is gone, not merely unreferenced";
    EXPECT_EQ(cache.liveVertices(), 800u);
    EXPECT_EQ(cache.stats().deadVertices, 0u);

    // Every survivor's bytes are in the NEW buffer at the offset the NEW table
    // names, and the survivors tile [0, head) with no gap and no overlap.
    const std::vector<MeshSlice> table = readDeviceTable();
    EXPECT_EQ(table[a].firstVertex, 0u);
    EXPECT_EQ(table[c].firstVertex, 100u);
    EXPECT_EQ(table[d].firstVertex, 280u);
    EXPECT_EQ(table[f].firstVertex, 500u);

    expectMeshOnDevice(a, 1, 100);
    expectMeshOnDevice(c, 3, 180);
    expectMeshOnDevice(d, 4, 220);
    expectMeshOnDevice(f, 6, 300);

    // The dead stay dead, and their slots were not recycled into a survivor.
    EXPECT_EQ(table[b].vertexCount, 0u);
    EXPECT_EQ(table[e].vertexCount, 0u);

    // A handle is stable across compaction -- the reason one table is rewritten
    // rather than every structure that has ever named a mesh.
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

    openSwapWindow();
    ASSERT_TRUE(cache.compactAndSwap(stream));
    expectMeshOnDevice(keep, 1, 200);

    // Second round trip: back into the buffer the first compaction vacated.
    cache.beginFrame();
    const uint32_t dieB = bake(3, 0, 150, 3);
    ASSERT_NE(dieB, kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);
    ASSERT_TRUE(cache.invalidateMesh(3, 0));

    openSwapWindow();
    ASSERT_TRUE(cache.compactAndSwap(stream));

    // Survives being moved twice, and back into the buffer it started in.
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

    openSwapWindow();
    ASSERT_TRUE(cache.compactAndSwap(stream));

    // Dead weight again, immediately -- but the buffer just vacated is still the
    // one the renderer was drawing, so this swap must not happen.
    cache.beginFrame();
    ASSERT_NE(bake(3, 0, 120, 3), kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);
    ASSERT_TRUE(cache.invalidateMesh(3, 0));

    const renderer::gpuBuffer* active = cache.activeBuffer();
    const uint32_t head = cache.activeHead();

    EXPECT_FALSE(cache.compactAndSwap(stream));
    EXPECT_EQ(cache.stats().swapsDeferred, 1u);
    EXPECT_EQ(cache.activeBuffer(), active) << "a deferred swap must change nothing";
    EXPECT_EQ(cache.activeHead(), head);
    EXPECT_EQ(cache.stats().compactions, 1u);

    expectMeshOnDevice(keep, 1, 200);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, CompactingWithNothingDeadIsRefusedWithoutDeferring) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    ASSERT_NE(bake(1, 0, 200, 1), kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);

    openSwapWindow();
    const renderer::gpuBuffer* active = cache.activeBuffer();

    EXPECT_FALSE(cache.compactAndSwap(stream)) << "nothing to gain";
    EXPECT_EQ(cache.stats().swapsDeferred, 0u) << "refused for having no dead weight, not for the window";
    EXPECT_EQ(cache.activeBuffer(), active);
    EXPECT_EQ(cache.stats().compactions, 0u);
    EXPECT_TRUE(cache.validate());
}

TEST_F(PingPongMeshCacheTest, ShouldCompactArmsOnDeadWeightAndOnAnIncomingBakeThatWillNotFit) {
    if (!bringUp()) GTEST_SKIP() << "SKIPPED: the geometry pool could not be shared with CUDA.";

    cache.beginFrame();
    ASSERT_NE(bake(1, 0, 1000, 1), kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);
    EXPECT_FALSE(cache.shouldCompact()) << "nothing is dead";

    // 400 of 1400 dead is under the 0.35 default...
    cache.beginFrame();
    ASSERT_NE(bake(2, 0, 400, 2), kInvalidMeshHandle);
    ASSERT_EQ(cache.promoteScratch(stream).meshesPromoted, 1u);
    ASSERT_TRUE(cache.invalidateMesh(2, 0));
    EXPECT_FALSE(cache.shouldCompact());

    // ...and 1400 of 1400 is over it.
    ASSERT_TRUE(cache.invalidateMesh(1, 0));
    EXPECT_TRUE(cache.shouldCompact());
}
