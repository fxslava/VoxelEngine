/**
 * @file test_mesh_cache.cpp
 * @brief The persistent mesh allocator, and the asynchronous bake pipeline
 *        driving it.
 *
 * Two suites, split by what they need:
 *
 *   MeshBlockAllocator -- pure bookkeeping, no device at all. The accounting
 *   invariants are what everything else rests on: a block that comes back to the
 *   wrong free list silently hands a short allocation to a later caller, and
 *   nothing downstream would notice until geometry from one chunk appeared
 *   inside another's draw.
 *
 *   VoxelBakePipeline -- needs both a CUDA device and a D3D12 one, because the
 *   pool is a shared buffer. Covers the three rules the pipeline exists to
 *   enforce: the dependency halo, generation-based coalescing, and never
 *   blocking the calling thread.
 */

#include <gtest/gtest.h>

#include "compute/memory/meshBlockAllocator.h"
#include "compute/svo/voxelBakePipeline.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/voxelMeshCache.h"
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
    /// Total order over shell instances, so two extractions of the same chunk
    /// can be compared as SETS.
    ///
    /// They have to be: extract_shell_voxels_lod_kernel assigns output slots
    /// with an unbounded atomicAdd, so its ORDER is whatever the scheduler did
    /// that run and is not stable between runs, let alone equal to the packed
    /// path's column-major order. Comparing element-wise would fail
    /// intermittently and look like a real bug.
    bool shellLess(const renderer::ShellInstance& a, const renderer::ShellInstance& b) {
        if (a.y != b.y) return a.y < b.y;
        if (a.z != b.z) return a.z < b.z;
        if (a.x != b.x) return a.x < b.x;
        return a.color565 < b.color565;
    }
    bool shellEqual(const renderer::ShellInstance& a, const renderer::ShellInstance& b) {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.color565 == b.color565;
    }
}

using compute::memory::MeshBlockAlloc;
using compute::memory::MeshBlockAllocator;

// ===========================================================================
// THE ALLOCATOR
// ===========================================================================

TEST(MeshBlockAllocator, ClassTableIsStrictlyIncreasingAndCovers) {
    const auto& classes = MeshBlockAllocator::sizeClasses();
    ASSERT_EQ(classes.size(), MeshBlockAllocator::kClassCount);

    for (size_t i = 1; i < classes.size(); ++i) {
        EXPECT_GT(classes[i], classes[i - 1]) << "class table must be strictly increasing at " << i;
        // Four steps per octave means no gap wider than 1.34x. A gap larger than
        // that is a typo in the progression, and it would show up as a jump in
        // internal fragmentation that the sizing test would blame on the scene.
        EXPECT_LE(static_cast<double>(classes[i]) / classes[i - 1], 1.34)
            << "gap between class " << (i - 1) << " and " << i << " is too wide";
    }
}

TEST(MeshBlockAllocator, RoundsUpToTheFirstClassThatFits) {
    EXPECT_EQ(MeshBlockAllocator::classCapacity(MeshBlockAllocator::classIndexFor(1)), 64u);
    EXPECT_EQ(MeshBlockAllocator::classCapacity(MeshBlockAllocator::classIndexFor(64)), 64u);
    EXPECT_EQ(MeshBlockAllocator::classCapacity(MeshBlockAllocator::classIndexFor(65)), 80u);
    EXPECT_EQ(MeshBlockAllocator::classCapacity(MeshBlockAllocator::classIndexFor(7716)), 8192u);

    // Zero is not a request, and anything past the table is a refusal rather
    // than a silent promotion to something that would not hold it.
    EXPECT_EQ(MeshBlockAllocator::classIndexFor(0), MeshBlockAllocator::kNoClass);
    EXPECT_EQ(MeshBlockAllocator::classIndexFor(131073), MeshBlockAllocator::kNoClass);
}

TEST(MeshBlockAllocator, BlocksDoNotOverlap) {
    MeshBlockAllocator allocator;
    allocator.initialize(1 << 20);

    std::vector<MeshBlockAlloc> blocks;
    for (uint32_t i = 0; i < 200; ++i) {
        // A spread that crosses several classes, so the tail is carved into
        // blocks of many different sizes.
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

    // Same class, so the exact block comes back rather than fresh tail.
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
        // Free half, oldest first -- the pattern an edit-heavy session produces.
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

    // Everything handed out is now either in a free list or still in the tail.
    EXPECT_EQ(stats.freeListVertices + stats.tailVertices, stats.poolVertices)
        << "capacity went missing: the pool leaks across allocate/free cycles";
}

TEST(MeshBlockAllocator, ExhaustedPoolFailsRatherThanOverlapping) {
    MeshBlockAllocator allocator;
    allocator.initialize(4096);

    std::vector<MeshBlockAlloc> blocks;
    while (true) {
        MeshBlockAlloc block = allocator.allocate(1000); // rounds to 1024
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

    // Consume the pool as one large block, then give it back.
    const MeshBlockAlloc large = allocator.allocate(2048);
    ASSERT_TRUE(large.valid());
    allocator.free(large);

    // The tail is exhausted and only a 2048 block is free. A small request must
    // be served out of it rather than failing -- at the cost of internal waste,
    // which is exactly the trade documented on allocate().
    const MeshBlockAlloc tiny = allocator.allocate(100);
    ASSERT_TRUE(tiny.valid());
    EXPECT_EQ(tiny.capacity, 2048u);
    EXPECT_EQ(tiny.vertexCount, 100u);

    // ...and it goes back to the list it came from, not to the 128 list.
    allocator.free(tiny);
    const MeshBlockAlloc again = allocator.allocate(2000);
    EXPECT_TRUE(again.valid()) << "the large block was returned to the wrong free list";
}

// ===========================================================================
// THE "IT BAKED TO NOTHING" MEMO
//
// Device-free: publish() is bookkeeping over two maps and touches no pool, so
// these run against a default-constructed cache.
//
// ══ WHAT THIS EXISTS TO STOP ═════════════════════════════════════════════════
//
// publish() erases the record of a chunk that produced no blocks, and that is
// right -- an empty record per chunk a modifier was ever dragged through is a
// leak. The consequence appears only with the pager on: "does the cache already
// hold this chunk" then answers NO for every air and every solid chunk in the
// world, forever, and that is exactly the question the priming pass asks about
// every chunk the arena faults back in. Measured on the editor's own scene:
// 45,656 LOD0 bakes over 5,000 frames for 653 chunks of geometry, with the
// backlog pinned at ~25,000 and never draining.
//
// So the erase stays and the FACT is remembered, keyed on the generation.
// ===========================================================================
namespace {
    /// A block that reads as real geometry. Only capacity is inspected --
    /// MeshBlockAlloc::valid() is `capacity > 0` -- so nothing here needs a pool.
    compute::memory::MeshBlockAlloc fakeBlock(uint32_t vertices) {
        compute::memory::MeshBlockAlloc block;
        block.firstVertex = 0;
        block.vertexCount = vertices;
        block.capacity    = vertices;
        return block;
    }

    compute::render::PendingChunkMesh emptyPending(uint32_t macroIdx, uint64_t generation) {
        compute::render::PendingChunkMesh pending;
        pending.macroIdx   = macroIdx;
        pending.generation = generation;
        pending.lodMask    = 0x7;
        return pending;
    }
}

TEST(MeshCacheEmptyMemo, AChunkThatBakedToNothingIsRememberedAtItsGeneration) {
    compute::render::VoxelMeshCache cache;
    cache.publish(emptyPending(42, 7), 1);

    // The record really is gone -- that half of the behaviour is unchanged and
    // the memo is not a way of keeping it.
    EXPECT_EQ(cache.find(42), nullptr);
    EXPECT_EQ(cache.residentChunks(), 0u);

    EXPECT_TRUE(cache.isKnownEmptyAt(42, 7));
    EXPECT_EQ(cache.knownEmptyChunks(), 1u);
}

// THE ONE THAT MAKES THE MEMO SAFE. An edit bumps the bake generation, so an
// answer given for an older one must not be believed: a chunk that was air and
// has become rock would otherwise never be queued again.
TEST(MeshCacheEmptyMemo, TheMemoDoesNotAnswerForALaterGeneration) {
    compute::render::VoxelMeshCache cache;
    cache.publish(emptyPending(42, 7), 1);

    EXPECT_TRUE(cache.isKnownEmptyAt(42, 7));
    EXPECT_FALSE(cache.isKnownEmptyAt(42, 8))
        << "the memo answered for a generation it was not taken at, so an edited chunk "
           "would never be re-baked";
    EXPECT_FALSE(cache.isKnownEmptyAt(43, 7)) << "a chunk nothing has baked reads as known-empty";
}

TEST(MeshCacheEmptyMemo, PublishingGeometryRetractsTheMemo) {
    compute::render::VoxelMeshCache cache;
    cache.publish(emptyPending(42, 7), 1);
    ASSERT_TRUE(cache.isKnownEmptyAt(42, 7));

    compute::render::PendingChunkMesh grown = emptyPending(42, 8);
    grown.lod[0] = fakeBlock(1200);
    cache.publish(grown, 2);

    EXPECT_NE(cache.find(42), nullptr);
    EXPECT_FALSE(cache.isKnownEmptyAt(42, 8));
    EXPECT_FALSE(cache.isKnownEmptyAt(42, 7))
        << "a stale memo survived the bake that disproved it";
    EXPECT_EQ(cache.knownEmptyChunks(), 0u);
}

// evict() and clear() are the two paths that say "the cache no longer speaks
// for this chunk". A memo left behind either one outlives the thing it
// describes and suppresses the priming that would bring the chunk back.
TEST(MeshCacheEmptyMemo, EvictingAndClearingBothDropTheMemo) {
    compute::render::VoxelMeshCache cache;
    cache.publish(emptyPending(42, 7), 1);
    cache.publish(emptyPending(43, 7), 1);
    ASSERT_EQ(cache.knownEmptyChunks(), 2u);

    cache.evict(42, 1);
    EXPECT_FALSE(cache.isKnownEmptyAt(42, 7));
    EXPECT_TRUE(cache.isKnownEmptyAt(43, 7)) << "evicting one chunk dropped another's memo";

    cache.clear();
    EXPECT_EQ(cache.knownEmptyChunks(), 0u);
}

// ===========================================================================
// THE BAKE PIPELINE
// ===========================================================================

namespace {

constexpr uint32_t kGrid = 4;   // 4x4x4 macro-chunks
constexpr uint32_t kDim  = 32;

/// A sphere of rock in the middle of the world, so several chunks have surface.
uint8_t densityAt(uint32_t wx, uint32_t wy, uint32_t wz) {
    const float cx = kGrid * kDim * 0.5f;
    const float dx = wx - cx, dy = wy - cx, dz = wz - cx;
    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    return mc_test_scene::encodeDensity(40.0f - dist);
}

} // namespace

class VoxelBakePipelineTest : public test_gpu::HeadlessGraphicsTest {
protected:
    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;
    compute::render::VoxelMeshCache cache;
    compute::svo::VoxelBakePipeline pipeline;
    CUdeviceptr dMipChunkList = 0;

    /// Pool sizes for this fixture's cache, in elements. Overridden by the
    /// exclusivity fixtures at the bottom of the file so they inherit the whole
    /// 64-chunk world, the mip generation and the pump helpers rather than
    /// re-deriving them -- a second copy of this SetUp is a second thing to get
    /// subtly wrong, and the fixture is the part these tests are NOT testing.
    virtual void choosePools(uint32_t& poolVertices, uint32_t& poolShellInstances) const {
        poolVertices       = 1 << 20;
        poolShellInstances = 1 << 20;
    }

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

        // LOD1 and LOD2 by the same box filter the edit path runs. Without this
        // the coarse pools stay zeroed and every coarse bake produces nothing --
        // which is a property of the fixture, not of the pipeline, and is exactly
        // the kind of thing an "AllThreeLodsAreBaked" test would otherwise blame
        // on the code under test.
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

        // A Cubes pool as well as the vertex pool, so this fixture exercises
        // BOTH representations the bake produces. 1<<20 instances is 8 MiB and
        // is far more than this 64-chunk scene can want -- the point here is
        // coverage, not pressure.
        //
        // Holding both is a TEST configuration and no longer the engine's: the
        // running engine allocates exactly the pool for the representation it
        // draws. Comparing the two against each other needs both at once, which
        // is why the option survives -- see the exclusivity fixtures below.
        uint32_t poolVertices = 0, poolShells = 0;
        choosePools(poolVertices, poolShells);
        if (!cache.initialize(cuda, &targets, poolVertices, poolShells)) {
            GTEST_SKIP() << "SKIPPED: the mesh pool could not be shared with CUDA on this adapter.";
        }

        compute::svo::VoxelBakeConfig bakeConfig;
        bakeConfig.maxChunksPerJob = 8;
        bakeConfig.maxJobsInFlight = 2;
        ASSERT_TRUE(pipeline.initialize(cuda, &svo, &cache, bakeConfig));
    }

    /// Reads a published shell block back out of the Cubes pool.
    std::vector<renderer::ShellInstance> readCachedShell(const compute::memory::MeshBlockAlloc& block) {
        std::vector<renderer::ShellInstance> out(block.vertexCount);
        if (out.empty()) return out;
        EXPECT_EQ(cuMemcpyDtoH(out.data(), cache.shellBlockAddress(block),
                               out.size() * sizeof(renderer::ShellInstance)), CUDA_SUCCESS);
        return out;
    }

    /// Runs the PER-FRAME extraction for exactly one chunk at one LOD -- the
    /// path the cached representation is replacing -- and returns what it
    /// produced.
    ///
    /// The distance band is opened to [0, inf) and the launch window is one
    /// chunk, so the only thing that decides the contents is the shell
    /// predicate itself. That is what makes this a fair reference rather than
    /// a second implementation.
    std::vector<renderer::ShellInstance> extractShellPerFrame(uint32_t cx, uint32_t cy, uint32_t cz, uint32_t lod) {
        // ⚠️ THE PER-FRAME PATH IS THREE CASCADES DEEP AND THE CHAIN IS ELEVEN.
        //
        // extract_shell_voxels_lod_kernel reads a PER-CHUNK MIP PAGE off the
        // shared page table, and only cascades 0..2 have one -- getVoxelPool()
        // answers 0 past that and SVO_LOD_DIM has no entry to read. Launching
        // anyway is a null pool with a garbage stride, i.e.
        // CUDA_ERROR_ILLEGAL_ADDRESS; and because CUDA context errors are
        // sticky, that one launch turns every later call in the PROCESS into
        // error 700, which is how a three-line loop takes out four ctest
        // entries with failures that point nowhere near it.
        //
        // Refused rather than clamped: "the per-frame reference for cascade 7"
        // is not a thing that exists, and answering with cascade 2's would make
        // the comparison below pass by comparing the wrong pair.
        EXPECT_LT(lod, compute::svo::SVO_LEGACY_LODS)
            << "the per-frame extraction has no representation at cascade " << lod;
        if (lod >= compute::svo::SVO_LEGACY_LODS) return {};

        const uint32_t lodDim = compute::svo::getLegacyLodDim(lod);
        const uint32_t maxOut = 1u << 16;

        CUdeviceptr dArgs = 0, dOut = 0;
        EXPECT_EQ(cuMemAlloc(&dArgs, 4 * sizeof(uint32_t)), CUDA_SUCCESS);
        EXPECT_EQ(cuMemAlloc(&dOut, (size_t)maxOut * sizeof(renderer::ShellInstance)), CUDA_SUCCESS);
        EXPECT_EQ(cuMemsetD32(dArgs, 0, 4), CUDA_SUCCESS);

        CUstream stream = cuda->getAsyncStream();
        const uint32_t block = (lodDim < 16) ? lodDim : 16;

        cuda->launchKernel("shaders/render.ptx|extract_shell_voxels_lod_kernel",
            1, 1, 1,  block, block, 1,  stream,
            svo.getPageTable(), svo.getVoxelPool(lod),
            kGrid, kGrid, kGrid, (int)lodDim,
            0.0f, 0.0f, 0.0f, 0.0f, 1.0e9f,
            cx, cy, cz,
            dArgs, dOut, maxOut);
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        uint32_t args[4] = {0};
        EXPECT_EQ(cuMemcpyDtoH(args, dArgs, sizeof(args)), CUDA_SUCCESS);

        std::vector<renderer::ShellInstance> out(std::min(args[1], maxOut));
        if (!out.empty()) {
            EXPECT_EQ(cuMemcpyDtoH(out.data(), dOut, out.size() * sizeof(renderer::ShellInstance)), CUDA_SUCCESS);
        }

        cuMemFree(dArgs);
        cuMemFree(dOut);
        return out;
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

    /// Ticks until nothing is queued or in flight, or the deadline passes.
    ///
    /// Deliberately NOT a cuStreamSynchronize: this is how the editor drives the
    /// pipeline, and a test that drained it differently would not be testing the
    /// path that ships. The sleep matters as much as the loop -- polling flat out
    /// burns through hundreds of ticks in well under a millisecond and would
    /// "prove" the pipeline never drains when all it did was outrun the GPU.
    ///
    /// @return ticks spent, or 0 if the deadline passed first.
    uint32_t pumpUntilIdle(uint32_t timeoutMs = 5000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        uint64_t frame = 1;
        uint32_t ticks = 0;

        while (std::chrono::steady_clock::now() < deadline) {
            // completedFence lags by one, as it does in a real frame.
            pipeline.update(frame, frame - 1);
            ++frame;
            ++ticks;
            if (pipeline.stats().dirtyChunks == 0 && pipeline.stats().jobsInFlight == 0) return ticks;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return 0;
    }

    /// The same, against a fixed pair of fence values -- for the tests that care
    /// about what the deferred-free queue is holding, where letting the completed
    /// fence advance would drain the queue out from under the assertion.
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

// ===========================================================================
// THE CUBES REPRESENTATION
//
// The one part of the R2 refactor a machine can check, and the reason it is
// worth checking FIRST: caching cubes forces the draw path to be rewritten at
// the same time, and that rewrite's correctness is "does the picture look
// right", which nothing here can answer. If the picture is wrong afterwards and
// these tests still pass, the bug is in the draw path and nowhere else.
//
// What they do NOT prove: the cached path reuses mark_shell_voxels_kernel, so
// the shell PREDICATE is the same code in both arms. These compare the
// plumbing around it -- the per-chunk marks base, the chunk-local scan, the
// block sizing and the block's base offset -- which is exactly where a
// representation change goes wrong.
// ===========================================================================

// The headline claim. A chunk's cached instances are the same SET the per-frame
// extraction produces for that chunk, at every LOD.
TEST_F(VoxelBakePipelineTest, CachedShellInstancesMatchThePerFrameExtraction) {
    const uint32_t cx = 2, cy = 2, cz = 2;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    pipeline.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
    ASSERT_GT(pumpUntilIdle(), 0u) << "the bake never drained";

    const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
    ASSERT_NE(record, nullptr) << "nothing was published for the edited chunk";

    // SVO_LEGACY_LODS, because the reference is the per-frame path and that path
    // exists for three cascades only -- see extractShellPerFrame(). The deep
    // cascades are checked separately below.
    bool checkedAnyLod = false;
    for (uint32_t lod = 0; lod < compute::svo::SVO_LEGACY_LODS; ++lod) {
        std::vector<renderer::ShellInstance> reference = extractShellPerFrame(cx, cy, cz, lod);

        // A chunk with no exposed faces at this LOD legitimately caches
        // nothing. Assert the two agree about that rather than skipping.
        if (reference.empty()) {
            EXPECT_FALSE(record->shell[lod].valid())
                << "LOD" << lod << ": nothing to extract, but a block was cached anyway";
            continue;
        }

        ASSERT_TRUE(record->shell[lod].valid()) << "LOD" << lod << ": the per-frame path found "
            << reference.size() << " shell voxels and the cache holds none";

        std::vector<renderer::ShellInstance> cached = readCachedShell(record->shell[lod]);

        ASSERT_EQ(cached.size(), reference.size()) << "LOD" << lod << ": instance count differs";

        std::sort(cached.begin(), cached.end(), shellLess);
        std::sort(reference.begin(), reference.end(), shellLess);

        for (size_t i = 0; i < cached.size(); ++i) {
            ASSERT_TRUE(shellEqual(cached[i], reference[i]))
                << "LOD" << lod << ", instance " << i << ": cached ("
                << cached[i].x << "," << cached[i].y << "," << cached[i].z << ") vs reference ("
                << reference[i].x << "," << reference[i].y << "," << reference[i].z << ")";
        }
        checkedAnyLod = true;
    }

    EXPECT_TRUE(checkedAnyLod) << "the scene produced no cubes at any LOD -- the test proved nothing";

    // ⚠️ AND NOTHING IS CACHED PAST THE LEGACY CASCADES, because this fixture
    // brings up no CoarsePager: cascades 3..10 have no page table and no pool,
    // so the bake must decline them rather than launch against a null one. That
    // is VoxelBakePipeline::bakeableAt(), asserted from outside -- a cached
    // block out here would mean the bake found something to read where there is
    // nothing, which is the fault this whole guard exists to prevent.
    for (uint32_t lod = compute::svo::SVO_LEGACY_LODS; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        EXPECT_FALSE(record->shell[lod].valid())
            << "LOD" << lod << " has no page table in this fixture, but a block was cached";
        EXPECT_FALSE(record->lod[lod].valid())
            << "LOD" << lod << " has no page table in this fixture, but a mesh was cached";
    }
}

// The instances are in GLOBAL voxel coordinates, and a chunk away from the
// origin is where that stops being invisible. A block whose contents were
// chunk-local would still match itself but would draw every chunk on top of
// chunk (0,0,0).
TEST_F(VoxelBakePipelineTest, CachedShellInstancesAreInGlobalCoordinates) {
    const uint32_t cx = 3, cy = 1, cz = 2;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    pipeline.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
    ASSERT_GT(pumpUntilIdle(), 0u);

    const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
    ASSERT_NE(record, nullptr);
    ASSERT_TRUE(record->shell[0].valid()) << "no LOD0 cubes cached for this chunk";

    const std::vector<renderer::ShellInstance> cached = readCachedShell(record->shell[0]);
    ASSERT_FALSE(cached.empty());

    for (const renderer::ShellInstance& inst : cached) {
        EXPECT_GE(inst.x, cx * kDim);  EXPECT_LT(inst.x, (cx + 1) * kDim);
        EXPECT_GE(inst.y, cy * kDim);  EXPECT_LT(inst.y, (cy + 1) * kDim);
        EXPECT_GE(inst.z, cz * kDim);  EXPECT_LT(inst.z, (cz + 1) * kDim);
    }
}

// Two chunks baked in one job must land in DIFFERENT blocks with the right
// contents in each. This is the failure the chunk-local scan exists to prevent:
// a job-relative scan puts both chunks' cubes at the start of the first block,
// which looks like one chunk drawing double and the other drawing nothing.
TEST_F(VoxelBakePipelineTest, ChunksInOneJobGetTheirOwnBlocks) {
    pipeline.invalidateChunk(2, 2, 2);   // pulls in its seven negative neighbours too
    ASSERT_GT(pumpUntilIdle(), 0u);

    struct Seen { uint32_t macroIdx; uint32_t first; uint32_t count; };
    std::vector<Seen> blocks;

    for (uint32_t cy = 1; cy <= 2; ++cy) {
        for (uint32_t cz = 1; cz <= 2; ++cz) {
            for (uint32_t cx = 1; cx <= 2; ++cx) {
                const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;
                const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
                if (!record || !record->shell[0].valid()) continue;

                blocks.push_back({ macroIdx, record->shell[0].firstVertex, record->shell[0].vertexCount });

                // ...and the contents are this chunk's, not a neighbour's.
                std::vector<renderer::ShellInstance> cached = readCachedShell(record->shell[0]);
                std::vector<renderer::ShellInstance> reference = extractShellPerFrame(cx, cy, cz, 0);
                std::sort(cached.begin(), cached.end(), shellLess);
                std::sort(reference.begin(), reference.end(), shellLess);
                ASSERT_EQ(cached.size(), reference.size()) << "chunk " << cx << "," << cy << "," << cz;
                for (size_t i = 0; i < cached.size(); ++i) {
                    ASSERT_TRUE(shellEqual(cached[i], reference[i]))
                        << "chunk " << cx << "," << cy << "," << cz << " instance " << i;
                }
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

// A chunk with no resident page must bake to nothing, not read one.
//
// THIS IS A REGRESSION TEST FOR A CRASH, and for the reason the crash was not
// caught here first: every chunk in this fixture has a page, so the bake had
// never been handed one without. mark_shell_voxels_kernel multiplies
// pageTable[macroIdx] by the page stride to find its chunk, which for a
// sentinel is an enormous offset and an illegal access that takes the whole
// CUDA context down. It was safe only because its previous sole caller --
// the per-frame graph -- filtered the list with svoPageIsResident() first.
//
// A job legitimately contains chunks with no density: the halo pulls in
// neighbours that were never authored, and an empty world has nothing else.
TEST_F(VoxelBakePipelineTest, ChunksWithNoResidentPageBakeToNothing) {
    const uint32_t cx = 1, cy = 1, cz = 1;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    // Take the page away without touching the density behind it: the page
    // table now says "not resident", which is exactly what the kernels see for
    // a chunk that was never authored.
    svo.markPageCompressed((int32_t)cx, (int32_t)cy, (int32_t)cz);
    svo.flushTableToGPU(cuda->getAsyncStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS);

    pipeline.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
    ASSERT_GT(pumpUntilIdle(), 0u) << "the bake never drained -- a launch probably faulted";

    // The device is still alive. Without the residency guard this is where the
    // illegal access surfaces, because every later CUDA call inherits it.
    EXPECT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS)
        << "the CUDA context faulted while baking a non-resident chunk";

    // ...and it cached no cubes for the chunk that has no density.
    const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
    if (record) {
        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
            EXPECT_FALSE(record->shell[lod].valid())
                << "LOD" << lod << ": cubes cached for a chunk with no resident page";
        }
    }
}

// Rule 1. An interior chunk drags in its seven negative-direction neighbours,
// because their cells sample forward into it.
TEST_F(VoxelBakePipelineTest, InvalidationPullsInTheSevenNegativeNeighbours) {
    pipeline.invalidateChunk(2, 2, 2);
    EXPECT_EQ(pipeline.stats().dirtyChunks, 8u);
    EXPECT_EQ(pipeline.stats().haloChunks, 7u);
}

// ...and the halo is clipped at the world edge rather than wrapping or
// addressing outside the grid.
TEST_F(VoxelBakePipelineTest, HaloIsClippedAtTheGridBoundary) {
    pipeline.invalidateChunk(0, 0, 0);
    EXPECT_EQ(pipeline.stats().dirtyChunks, 1u) << "a corner chunk has no negative neighbours inside the grid";
}

// The headline property: update() issues work and returns. If the first tick
// after an invalidation had already produced geometry, the pipeline would be
// synchronous and the editor would stall for it.
TEST_F(VoxelBakePipelineTest, TheFirstTickDoesNotBlockForTheBake) {
    pipeline.invalidateChunk(2, 2, 2);

    pipeline.update(/*frameFence*/ 1, /*completed*/ 0);
    EXPECT_EQ(pipeline.stats().jobsInFlight, 1u);
    EXPECT_EQ(pipeline.stats().chunksBaked, 0u) << "the bake completed inside update() -- it is not asynchronous";

    const uint32_t ticks = pumpUntilIdle();
    EXPECT_GT(ticks, 0u) << "the pipeline never drained";
    EXPECT_GT(pipeline.stats().chunksBaked, 0u);
    EXPECT_GT(cache.residentChunks(), 0u);
}

// Rule 2. A drag re-dirties the same chunks every frame. The dirty set must
// coalesce them rather than queue one job per call, and the work must still
// converge once the edits stop.
// ===========================================================================
// THE QUEUE DEPTH HAS TO BUY SOMETHING, AND UNTIL SHIFT 18 IT DID NOT
//
// A job takes two stages -- measure, then mesh -- and update() dispatched the
// FRONT job's meshing and then broke out of its loop. So exactly one job could
// advance per tick, whatever maxJobsInFlight said: raising the setting bought
// scratch and residency pressure (11 arena slots per chunk, held for longer)
// and not one extra chunk of geometry a second. That is the shape shift 17 saw
// when it pushed the knob to 64 and got a CPU choke rather than throughput.
//
// The claim is deliberately about ONE TICK rather than about a rate: a rate
// test would pass against a pipeline that simply had a faster GPU under it.
// ===========================================================================
TEST_F(VoxelBakePipelineTest, ManyJobsAdvanceInOneTickRatherThanOne) {
    pipeline.setMaxJobsInFlight(8);

    // ⚠️ THE PER-TICK CPU BUDGET IS RAISED, AND WITHOUT THIS THE TEST IS A
    // COIN FLIP. update()'s budget (§0.9.10) bounds how much ONE TICK may
    // issue, and the first tick of this fixture JIT-compiles kernels -- it
    // blows a 4 ms budget on the driver alone, builds one job instead of
    // eight, and the assertion below fails for a reason that has nothing to do
    // with what it is testing. The budget is frame pacing; this test is about
    // the SCHEDULER, so it is turned off rather than tuned around.
    compute::svo::VoxelBakeConfig config = pipeline.config();
    config.updateCpuBudgetMicros       = 10ull * 1000ull * 1000ull;   // 10 s, i.e. never
    config.maxMeshingDispatchesPerTick = 64;
    pipeline.setConfig(config);

    pipeline.invalidateAll();

    // Tick once to fill the pipeline, then let every estimate actually land.
    // Nothing can advance while the GPU is still measuring, so without this the
    // test would be asserting on the scheduler AND on timing at once.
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

// ...AND THE SAME KNOB HAS TO BE ABLE TO HOLD IT BACK, because "advance every
// ready job" is an unbounded amount of CPU inside one frame -- it dropped the
// editor to ~14 FPS on a real scene (§0.9.10 of the handoff). The cap is
// asserted rather than the time budget: a wall-clock assertion in a test is a
// measurement of the machine it runs on, and this claim is about the scheduler.
TEST_F(VoxelBakePipelineTest, ThePerTickCapHoldsBackTheStageAdvance) {
    pipeline.setMaxJobsInFlight(8);

    compute::svo::VoxelBakeConfig config = pipeline.config();
    config.updateCpuBudgetMicros       = 10ull * 1000ull * 1000ull;  // out of the way
    config.maxMeshingDispatchesPerTick = 1;                          // ...so only the cap binds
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

    // ...and the pipeline still drains: a cap that stalled it would be worse
    // than the unbounded version it replaced.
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

    // Every job launched during the drag measured a world that was re-dirtied
    // before it landed, so those chunks are discarded rather than published.
    // That is the mechanism, and it should have fired.
    EXPECT_GT(pipeline.stats().chunksSuperseded, 0u)
        << "no job was superseded during 60 frames of re-invalidation -- coalescing is not engaging";

    pumpUntilIdle();
    EXPECT_GT(pipeline.stats().chunksBaked, 0u) << "the drag never converged to a published bake";
    EXPECT_EQ(pipeline.stats().dirtyChunks, 0u);
}

// The geometry that lands in the cache has to be the geometry the mesher would
// have produced -- same chunk, same LOD, same vertex count.
TEST_F(VoxelBakePipelineTest, PublishedBlocksMatchTheMeshersOwnCount) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    ASSERT_GT(cache.residentChunks(), 0u);

    // Re-measure one resident chunk independently and compare.
    compute::svo::MeshBuilder reference;
    ASSERT_TRUE(reference.initialize(cuda, 32768));

    uint32_t checked = 0;
    for (uint32_t cy = 0; cy < kGrid && checked < 4; ++cy) {
        for (uint32_t cz = 0; cz < kGrid && checked < 4; ++cz) {
            for (uint32_t cx = 0; cx < kGrid && checked < 4; ++cx) {
                const uint32_t macroIdx = cy * kGrid * kGrid + cz * kGrid + cx;
                const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
                if (!record || !record->lod[0].valid()) continue;

                // Extract this chunk's LOD0 cells the way the render path does,
                // then count them with the mesher's own pre-pass.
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
                    // No plug chain: this fixture is about the extraction's own
                    // cell classification, and launchKernel() is variadic, so
                    // the two trailing arguments have to be spelled rather than
                    // left off.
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

// The coarser LODs must be cached too, or a chunk vanishes the moment the camera
// pulls back into the next distance band.
TEST_F(VoxelBakePipelineTest, AllThreeLodsAreBaked) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    uint32_t withLod[compute::svo::SVO_MAX_LODS] = {0};
    for (uint32_t macroIdx = 0; macroIdx < kGrid * kGrid * kGrid; ++macroIdx) {
        const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
        if (!record) continue;
        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
            if (record->lod[lod].valid()) ++withLod[lod];
        }
    }

    EXPECT_GT(withLod[0], 0u);
    EXPECT_GT(withLod[1], 0u) << "LOD1 was never baked -- chunks will vanish at the first band change";
    EXPECT_GT(withLod[2], 0u) << "LOD2 was never baked";

    // ⚠️ AND NOTHING PAST THEM, in a fixture with no CoarsePager. The bake's
    // permission mask is every cascade; what it can actually schedule is the
    // AND of that with "this cascade has a page table and a pool"
    // (VoxelBakePipeline::bakeableAt). Without the guard these would be baked
    // against a null pool -- which is an illegal address rather than a wrong
    // number, and takes the whole CUDA context with it.
    for (uint32_t lod = compute::svo::SVO_LEGACY_LODS; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        EXPECT_EQ(withLod[lod], 0u)
            << "LOD" << lod << " was baked, but this fixture never brought that cascade up";
    }
}

// ===========================================================================
// WHAT THE PRIMING SCAN IS DRIVEN BY
//
// VoxelRenderManager used to re-derive "which chunks can produce geometry" by
// walking the whole grid whenever SvoManager::getTableVersion() moved. Under a
// density arena the version moves dozens of times per FRAME -- every fault-in
// and every eviction -- so the scan ran every frame over millions of entries
// and re-invalidated every resident chunk each time.
//
// It is now driven by drainChunksWithNewDensity(). These tests pin the one
// property that makes that work, which is an ASYMMETRY and not a filter: a
// chunk gaining density is an event, and a chunk losing its arena slot is not.
// ===========================================================================

TEST_F(VoxelBakePipelineTest, AllocatingAPageAnnouncesTheChunk) {
    std::vector<uint32_t> drained;
    svo.drainChunksWithNewDensity(drained);   // the fixture's own 64 pages

    // Every page in this world already exists, so a fresh alloc is refused and
    // must announce nothing; re-pointing an existing chunk must announce it.
    const uint32_t macroIdx = (2u * kGrid * kGrid) + (1u * kGrid) + 3u;
    const compute::svo::PageHandle* handle = svo.getPage(3, 2, 1);
    ASSERT_NE(handle, nullptr);

    ASSERT_TRUE(svo.setPageIndexForChunk(3, 2, 1, handle->pageIndex));

    const bool resync = svo.drainChunksWithNewDensity(drained);
    EXPECT_FALSE(resync);
    EXPECT_NE(std::find(drained.begin(), drained.end(), macroIdx), drained.end())
        << "a chunk pointed at a page was not announced, so nothing would ever bake it";
}

// THE ONE THAT MATTERS. An arena evicting a chunk writes the page table and
// bumps the version; if it also announced the chunk, the consumer would be
// woken by ordinary arena churn -- which is what made the old scan run every
// frame in the first place.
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

// ...AND NEITHER DOES THE FAULT-IN THAT UNDOES IT, which is the half shift 16
// stated in prose and did not implement. A chunk evicted to COMPRESSED and
// decoded (or regenerated) back holds exactly the density it held before, so
// its cached geometry is still correct -- but setPageIndexForChunk() announced
// it unconditionally, and the consumer expands every announcement into an
// eight-neighbour halo at three cascades. On a real scene that manufactured
// ~200 announcements a frame out of nothing and drove the bake backlog past
// 247,000 chunks with the camera standing still.
TEST_F(VoxelBakePipelineTest, AChunkFaultingBackInAnnouncesNothing) {
    std::vector<uint32_t> drained;
    svo.drainChunksWithNewDensity(drained);

    // The page indices these chunks already hold, so the round trip puts each
    // one back exactly where it was -- which is what an arena slot does.
    std::vector<uint32_t> pages;
    for (uint32_t cx = 0; cx < kGrid; ++cx) {
        compute::svo::PageHandle* handle = svo.getPage((int32_t)cx, 0, 0);
        ASSERT_NE(handle, nullptr);
        pages.push_back(handle->pageIndex);
        svo.markPageCompressed((int32_t)cx, 0, 0);
    }
    svo.drainChunksWithNewDensity(drained);   // the eviction says nothing; already covered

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

// The other direction, and without it the test above passes against a build
// that announces NOTHING -- which would leave a streamed-in chunk with no
// geometry and no signal that it needs any.
TEST_F(VoxelBakePipelineTest, AChunkGainingDensityForTheFirstTimeIsStillAnnounced) {
    std::vector<uint32_t> drained;
    svo.drainChunksWithNewDensity(drained);

    compute::svo::PageHandle* handle = svo.getPage(0, 0, 0);
    ASSERT_NE(handle, nullptr);
    const uint32_t page = handle->pageIndex;

    // EMPTY, not COMPRESSED: "there was never anything here", which is the state
    // a chunk the pager has never held is in.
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

    // A delta cannot say "all of it is gone and the indices mean nothing now",
    // so the queue is dropped and the caller is told to look at everything.
    EXPECT_TRUE(svo.drainChunksWithNewDensity(drained));
    EXPECT_TRUE(drained.empty());

    // ...and the flag is one-shot. A rescan that stayed owed forever would put
    // the whole-grid walk back on every frame, which is the bug being removed.
    EXPECT_FALSE(svo.drainChunksWithNewDensity(drained));
}

// An announcement the bake has already acted on must not be acted on twice:
// invalidateChunk() bumps the generation, so re-announcing a chunk with a job
// in flight throws that job away. Under a full arena a chunk can be faulted in
// every few frames, and the result is geometry that is perpetually one tick
// from existing.
TEST_F(VoxelBakePipelineTest, AQueuedOrInFlightChunkIsRecognisedAsSuch) {
    const uint32_t cx = 2, cy = 2, cz = 2;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    EXPECT_FALSE(pipeline.isChunkQueued(macroIdx));
    EXPECT_FALSE(pipeline.isChunkInFlight(macroIdx));

    pipeline.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
    EXPECT_TRUE(pipeline.isChunkQueued(macroIdx)) << "an invalidated chunk is not owed a bake";

    // One tick moves it from the queue into a job. Between those two states the
    // chunk is in neither the dirty map nor the cache, which is exactly the
    // window a re-announcement would land in.
    pipeline.update(1, 0);
    EXPECT_TRUE(pipeline.isChunkQueued(macroIdx) || pipeline.isChunkInFlight(macroIdx))
        << "the chunk fell out of both the queue and the in-flight set while still unbaked";

    ASSERT_GT(pumpUntilIdle(), 0u);
    EXPECT_FALSE(pipeline.isChunkQueued(macroIdx));
    EXPECT_FALSE(pipeline.isChunkInFlight(macroIdx));
}

// ===========================================================================
// RULE 4 -- COARSE BEFORE FINE
//
// The scheduler's compound key. These do not test that the geometry is right --
// everything above already does -- they test the ORDER it arrives in, which is
// the whole of the fix for a world that came up full of holes.
// ===========================================================================

// The claim in its weakest form, and the one that holds at every instant:
// the number of coarse publications never falls behind the number of fine ones.
//
// ⚠️ ASSERTED EVERY TICK, not at the end. At the end it is trivially true --
// everything has been baked at every LOD -- and a scheduler that drained
// strictly finest-first would pass an end-state check just as happily.
//
// VERIFIED AGAINST THE INVERTED SCHEDULER, because the first version of this
// test was vacuous and did not look it: flipping the SELECTION COMPARATOR to
// finest-first left it passing, since the candidate set only ever holds each
// chunk's coarsest owed cascade and the comparator never sees a mixed one.
// Flipping coarsestOwed() -- which is the real mechanism -- fails it at tick 4.
TEST_F(VoxelBakePipelineTest, CoarseLodsAreNeverBehindFineOnes) {
    pipeline.setViewerPosition(0.0f, 0.0f, 0.0f);
    pipeline.invalidateAll();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
    uint64_t frame = 1;
    uint32_t ticks = 0;
    bool drained = false;

    // The tick at which the first publication of each LOD landed, so the
    // failure message says WHICH order it actually came in.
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

    // ...and the strong form, which only holds because the world is bigger than
    // one tick's selection window: the coarse pass was under way before the fine
    // one started at all.
    EXPECT_GT(firstTickAt[0], 0u);
    EXPECT_LE(firstTickAt[2], firstTickAt[1]) << "LOD1 was published before LOD2";
    EXPECT_LE(firstTickAt[1], firstTickAt[0]) << "LOD0 was published before LOD1";

    const uint32_t chunks = kGrid * kGrid * kGrid;
    EXPECT_EQ(pipeline.stats().bakedAtLod[0], chunks);
    EXPECT_EQ(pipeline.stats().bakedAtLod[1], chunks);
    EXPECT_EQ(pipeline.stats().bakedAtLod[2], chunks);
}

// ===========================================================================
// RULE 4, BOUNDED BY DISTANCE -- THE NEAR FIELD OUTRANKS THE COARSE PASS
//
// Coarse-first is the right GLOBAL order and it starves the chunk under the
// camera, because the backlog is not a fixed set that drains: a streaming world
// keeps adding distant chunks that owe LOD2, and every one of them outranks the
// LOD0 upgrade of the chunk you are standing on. Inside
// VoxelBakeConfig::nearFieldRadius the order is inverted.
//
// These two tests are a PAIR and only mean something together. The first states
// the new behaviour; the second runs the identical world with the radius at
// zero and shows the old order still holds there -- which is what says the
// first one is measuring the radius rather than measuring luck.
// ===========================================================================
namespace {
    /// The chunk this fixture's sphere passes through, and therefore one that
    /// really does produce geometry at every cascade. (0,0,0) does not: the
    /// sphere is radius 40 about the world centre, and that chunk's nearest
    /// corner is 55 units away -- it is solid air, publishes no block, and a
    /// test that put the camera there would assert on a chunk that can never
    /// satisfy it.
    constexpr uint32_t kNearCx = 1, kNearCy = 1, kNearCz = 1;
    constexpr uint32_t kNearMacro = (kNearCy * kGrid * kGrid) + (kNearCz * kGrid) + kNearCx;

    /// Its centre in world units, which is where the camera goes.
    constexpr float kNearCentre = (kNearCx + 0.5f) * kDim;   // 48

    /// Small enough that ONLY that chunk is in the near field: the next chunk
    /// centre along any axis is a full 32 units away.
    constexpr float kNearRadius = 16.0f;
}

// THE CLAIM: the chunk at the camera reaches full detail while sixty-three
// distant chunks have not had a single LOD0 bake between them.
TEST_F(VoxelBakePipelineTest, TheNearFieldIsBakedAheadOfTheDistantCoarsePass) {
    pipeline.setViewerPosition(kNearCentre, kNearCentre, kNearCentre);
    pipeline.setNearFieldRadius(kNearRadius);
    pipeline.invalidateAll();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
    uint64_t frame = 1;
    bool nearComplete = false;

    // Sampled AT THE MOMENT the near chunk completes, not at the end. At the end
    // everything has been baked at every cascade and any scheduler passes.
    uint32_t otherChunksWithLod0 = 0;

    while (std::chrono::steady_clock::now() < deadline) {
        pipeline.update(frame, frame - 1);
        ++frame;

        const compute::render::ChunkMeshRecord* record = cache.find(kNearMacro);
        if (record && record->lod[0].valid() && record->lod[1].valid() && record->lod[2].valid()) {
            for (const auto& [macroIdx, other] : cache.records()) {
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

    // ...and the background really was still owed, so this is a statement about
    // ORDER and not about a world that had already finished.
    EXPECT_GT(pipeline.stats().dirtyLodPairs, 0u)
        << "the whole backlog drained before the near chunk completed; this world is too "
           "small for the ordering to be observable";
}

// THE CONTRAST, and the reason the test above is not vacuous. Radius zero is
// the pre-shift-17 scheduler exactly: strict coarse-first, no distance tier. In
// it, the SAME chunk at the SAME camera position cannot reach LOD0 until every
// chunk in the world has been through both coarser cascades.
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

        const compute::render::ChunkMeshRecord* record = cache.find(kNearMacro);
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

// A chunk's LOD0 pass must not take the LOD2 block the coarse pass published.
//
// This is the one that would have made the whole scheduler pointless if it were
// missing: publish() replaced a record wholesale until the mask was added, so
// each finer pass would have dismantled the baseline the coarser one built.
TEST_F(VoxelBakePipelineTest, AFinerPassKeepsTheCoarseBlocksItDidNotBake) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    uint32_t withAllThree = 0;
    for (const auto& [macroIdx, record] : cache.records()) {
        (void)macroIdx;
        if (record.lod[0].valid() && record.lod[1].valid() && record.lod[2].valid()) ++withAllThree;

        // The blocks are three separate allocations out of one pool. Two LODs of
        // one chunk sharing an offset means one of the passes published over the
        // other's block rather than beside it.
        for (uint32_t a = 0; a < compute::svo::SVO_MAX_LODS; ++a) {
            for (uint32_t b = a + 1; b < compute::svo::SVO_MAX_LODS; ++b) {
                if (!record.lod[a].valid() || !record.lod[b].valid()) continue;
                EXPECT_NE(record.lod[a].firstVertex, record.lod[b].firstVertex)
                    << "chunk " << record.macroIdx << " has LOD" << a << " and LOD" << b
                    << " at the same pool offset";
            }
        }
    }
    EXPECT_GT(withAllThree, 0u)
        << "no chunk ended up holding all three cascades, so the per-LOD publication "
           "is dropping what earlier passes produced";
}

// ===========================================================================
// THE MESH DRAW LIST -- what the indirect commands are packed from
//
// buildDrawLists() has filled m_drawLists since the cache was written and
// nothing read them: the mesh half of the step-3 draw rewire never landed, so
// a SmoothMesh scene paid for a cache it did not draw from. Now
// VoxelRenderManager::buildCachedMeshCommands() turns each MeshDrawItem into a
// D3D12_DRAW_ARGUMENTS and IndirectVoxelPass issues one ExecuteIndirect per
// LOD over them.
//
// That packing is a straight field copy, so it is not where a bug will be.
// The list is. These tests assert the three properties the draw path assumes
// and cannot check for itself:
//
//   1. Every item names a range that lies INSIDE the pool. The commands are
//      consumed by the GPU with the whole pool bound as one vertex buffer and
//      StartVertexLocation reaching into it, so an item past the end is a read
//      of unrelated VRAM rendered as triangles -- not a crash.
//   2. Every item is some record's block, at its own vertex count. A list that
//      quietly drifted from the records would draw the right number of
//      triangles from the wrong offsets, which looks like a mesher bug.
//   3. A chunk appears at most ONCE across all three lists. Each LOD is drawn
//      under its own world matrix; a chunk in two lists is that chunk drawn
//      twice, at two scales, z-fighting with itself.
// ===========================================================================

// Bands wide enough that every chunk in this 64-chunk world lands in LOD0 --
// the case the draw path spends all its time in.
static void buildAllDrawLists(compute::render::VoxelMeshCache& cache) {
    const float lodMin[compute::svo::SVO_MAX_LODS] = { 0.0f, 1.0e9f, 2.0e9f };
    const float lodMax[compute::svo::SVO_MAX_LODS] = { 1.0e9f, 2.0e9f, 3.0e9f };
    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax);
}

TEST_F(VoxelBakePipelineTest, MeshDrawItemsStayInsideThePool) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);
    ASSERT_GT(cache.residentChunks(), 0u);

    buildAllDrawLists(cache);

    uint32_t items = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        for (const compute::render::MeshDrawItem& item : cache.drawList(lod)) {
            ++items;
            EXPECT_GT(item.vertexCount, 0u)
                << "an empty draw item costs a command and draws nothing";
            EXPECT_LE((uint64_t)item.firstVertex + item.vertexCount, (uint64_t)cache.poolVertices())
                << "LOD" << lod << " draw item runs past the end of the vertex pool";
        }
    }
    EXPECT_GT(items, 0u) << "nothing was listed to draw, so the pass would render an empty world";
}

TEST_F(VoxelBakePipelineTest, EveryMeshDrawItemIsSomeRecordsBlock) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    buildAllDrawLists(cache);

    // Every (firstVertex, vertexCount) pair a record actually holds. An item
    // that is not in here names memory no record owns -- which the allocator is
    // free to hand to the next bake while a command list still draws it.
    std::set<std::pair<uint32_t, uint32_t>> published;
    for (const auto& [macroIdx, record] : cache.records()) {
        for (const auto& block : record.lod) {
            if (block.valid()) published.insert({ block.firstVertex, block.vertexCount });
        }
    }
    ASSERT_FALSE(published.empty());

    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        for (const compute::render::MeshDrawItem& item : cache.drawList(lod)) {
            EXPECT_TRUE(published.count({ item.firstVertex, item.vertexCount }) > 0)
                << "LOD" << lod << " lists a block (" << item.firstVertex << "+"
                << item.vertexCount << ") that no record owns";
        }
    }
}

TEST_F(VoxelBakePipelineTest, AChunkIsListedAtOneLodOnly) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    // NARROW bands, not the wide ones the tests above use, and that is the
    // whole test. Chunk centres in this world sit at 16/48/80/112 LOD0 voxels
    // per axis, so from the origin they span roughly 28 to 194 -- these three
    // bands cut that range into three populated cascades. Under the wide bands
    // every chunk lands in LOD0 and "listed at one LOD only" is true because
    // there is only one list with anything in it, which proves nothing.
    const float lodMin[compute::svo::SVO_MAX_LODS] = {   0.0f,  60.0f, 120.0f };
    const float lodMax[compute::svo::SVO_MAX_LODS] = {  60.0f, 120.0f, 400.0f };
    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax);

    uint32_t populatedLods = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        if (!cache.drawList(lod).empty()) ++populatedLods;
    }
    ASSERT_GT(populatedLods, 1u)
        << "the bands did not split the world across cascades, so this test would pass vacuously";

    // Counted through the blocks rather than through chunk ids, because the
    // list carries no chunk id -- the pool offset IS the identity, which is
    // precisely why a duplicate would be invisible from the pass.
    std::map<uint32_t, uint32_t> timesDrawn;
    uint32_t total = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        for (const compute::render::MeshDrawItem& item : cache.drawList(lod)) {
            ++timesDrawn[item.firstVertex];
            ++total;
        }
    }

    for (const auto& [firstVertex, count] : timesDrawn) {
        EXPECT_EQ(count, 1u) << "the block at " << firstVertex << " is drawn " << count
                             << " times, at more than one LOD and therefore at more than one scale";
    }

    // ...and the total is bounded by the resident set: one chunk, one draw.
    EXPECT_LE(total, cache.residentChunks())
        << "more draw items than cached chunks";
}

// The counter the debug panel reports and the list it is derived from must
// agree. It is the only number that tells a running editor whether the cached
// mesh is doing anything at all.
// ===========================================================================
// THE DITHERED LOD CROSS-FADE -- the grouping, not the pixels
//
// PSMainMesh screen-doors between a chunk's two cached cascades over a band
// edge, and it can only do that safely if every clipped draw has a partner
// clipping the complementary pixels. That pairing is decided here, on the CPU,
// by buildDrawLists(); the shader half is a single comparison and its negation.
//
// So this is what there is to test, and it is the part that can be wrong: a
// FADING OUT item with no FADING IN partner is a chunk that thins out into a
// hole as the camera pulls back, which is worse than the pop it replaces.
// ===========================================================================

// Bands that split this 128-voxel world across all three cascades, so there are
// real chunks either side of each edge rather than one cascade holding
// everything -- the mistake AChunkIsListedAtOneLodOnly was written to avoid.
static void buildBandedDrawLists(compute::render::VoxelMeshCache& cache, float blendVoxels) {
    const float lodMin[compute::svo::SVO_MAX_LODS] = { 0.0f, 64.0f, 128.0f };
    const float lodMax[compute::svo::SVO_MAX_LODS] = { 64.0f, 128.0f, 1.0e9f };
    cache.buildDrawLists(0.0f, 0.0f, 0.0f, lodMin, lodMax, blendVoxels);
}

TEST_F(VoxelBakePipelineTest, WithNoBlendEveryDrawIsSolid) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    buildBandedDrawLists(cache, 0.0f);

    uint32_t listed = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        listed += (uint32_t)cache.drawList(lod).size();
        EXPECT_EQ(cache.drawSolidCount(lod), cache.drawList(lod).size())
            << "LOD" << lod << " has fading items with the blend switched off";
        EXPECT_EQ(cache.drawFadeOutCount(lod), 0u);
        EXPECT_EQ(cache.drawFadeInCount(lod), 0u);
    }
    EXPECT_GT(listed, 0u) << "nothing was listed, so this asserts nothing";
}

TEST_F(VoxelBakePipelineTest, EveryFadingDrawHasItsComplementaryPartner) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    // Wide enough to catch chunks on both edges of this small world.
    buildBandedDrawLists(cache, 20.0f);

    uint32_t fading = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        fading += cache.drawFadeOutCount(lod);

        EXPECT_EQ(cache.drawSolidCount(lod) + cache.drawFadeOutCount(lod) + cache.drawFadeInCount(lod),
                  cache.drawList(lod).size())
            << "LOD" << lod << ": the three group counts do not partition the list, so the "
               "draw pass would issue overlapping or short ExecuteIndirects";

        // THE PAIRING. A chunk fading out of LOD n fades into LOD n+1, one item
        // each, so the two counts are equal for every n.
        const uint32_t partnerFadeIn = (lod + 1 < compute::svo::SVO_MAX_LODS)
                                     ? cache.drawFadeInCount(lod + 1) : 0u;
        EXPECT_EQ(cache.drawFadeOutCount(lod), partnerFadeIn)
            << "LOD" << lod << " has " << cache.drawFadeOutCount(lod)
            << " draws clipping away pixels that " << partnerFadeIn
            << " draws at LOD" << (lod + 1) << " are supposed to be filling in";
    }

    // The coarsest cascade has nothing to fade out into, and the finest has
    // nothing fading into it.
    EXPECT_EQ(cache.drawFadeOutCount(compute::svo::SVO_MAX_LODS - 1), 0u);
    EXPECT_EQ(cache.drawFadeInCount(0), 0u);

    EXPECT_GT(fading, 0u)
        << "no chunk was near a band edge, so the pairing was never exercised";
}

TEST_F(VoxelBakePipelineTest, DrawnVerticesMatchTheListedBlocks) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    buildAllDrawLists(cache);

    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        uint64_t sum = 0;
        for (const compute::render::MeshDrawItem& item : cache.drawList(lod)) sum += item.vertexCount;
        EXPECT_EQ(sum, (uint64_t)cache.drawnVertices(lod)) << "LOD" << lod;
    }
}

// A freed block must not be reusable until D3D12 says it is done with the frame
// that could still be drawing it. This is the rule the whole publication
// protocol exists to enforce.
TEST_F(VoxelBakePipelineTest, RepublishingHoldsTheOldBlockUntilTheFencePasses) {
    pipeline.invalidateChunk(2, 2, 2);
    ASSERT_GT(pumpUntilIdle(), 0u);

    const compute::render::ChunkMeshRecord* record = cache.find(2 * kGrid * kGrid + 2 * kGrid + 2);
    ASSERT_NE(record, nullptr);
    ASSERT_TRUE(record->lod[0].valid());

    const uint64_t liveBefore = cache.allocatorStats().liveBlocks;

    // Bake it again against a frame fence D3D12 has not reached yet.
    pipeline.invalidateChunk(2, 2, 2);
    ASSERT_GT(pumpUntilIdleAt(/*frameFence*/ 1000, /*completed*/ 999), 0u);

    EXPECT_GT(cache.deferredBlocks(), 0u)
        << "the superseded blocks were freed immediately -- a command list could still be reading them";

    // Once the fence passes, they come back.
    cache.retire(1000);
    EXPECT_EQ(cache.deferredBlocks(), 0u);
    EXPECT_EQ(cache.allocatorStats().liveBlocks, liveBefore)
        << "re-baking a chunk changed the number of live blocks";
}

// ===========================================================================
// ONE REPRESENTATION AT A TIME
//
// The engine caches what it DRAWS and nothing else: a mesh pool in SmoothMesh
// mode, a Cubes pool in Cubes mode, never both. Holding both cost 480 MiB of
// triangles in a session that renders cubes, and -- worse -- made the mesh pool
// small enough that a large sphere had nowhere to allocate.
//
// What is worth asserting is not that the disabled pool is empty (it has no
// memory; of course it is) but that the bake STILL WORKS with it gone. Every
// stage of the pipeline was written when both pools always existed, so the
// failure mode being guarded against here is an unconditional launch against a
// buffer that is now a null device pointer -- which is a fault inside the
// driver, at a call site whose stack says nothing about pool sizing.
//
// Each fixture inherits the whole world above and changes exactly one thing.
// ===========================================================================

class MeshOnlyCacheTest : public VoxelBakePipelineTest {
protected:
    void choosePools(uint32_t& poolVertices, uint32_t& poolShellInstances) const override {
        poolVertices       = 1 << 20;
        poolShellInstances = 0;
    }
};

class CubesOnlyCacheTest : public VoxelBakePipelineTest {
protected:
    void choosePools(uint32_t& poolVertices, uint32_t& poolShellInstances) const override {
        poolVertices       = 0;
        poolShellInstances = 1 << 20;
    }
};

// ===========================================================================
// THE ANTI-HOLE CLAIM -- A POOL TOO SMALL FOR THE WORLD AT FULL DETAIL
//
// This is the fixture rule 4 exists for, and the one the old nearest-first
// scheduler failed. The pool holds the whole world at LOD2 several times over
// and nowhere near it at LOD0. Under a chunk-at-a-time scheduler the near
// chunks take every vertex in the pool at full detail and everything behind
// them gets NOTHING -- not coarse geometry, no geometry, a hole. Under
// coarse-first the baseline is laid down first and the fine passes spend
// whatever is left.
//
// 24k vertices: measured against this scene, the full LOD2 shell is a small
// fraction of that and the full LOD0 one is an order of magnitude past it.
//
// MEASURED AGAINST THE INVERTED SCHEDULER: with coarsestOwed() returning the
// FINEST owed cascade instead, 5 chunks out of 64 end up with any geometry at
// all and exactly 1 has a LOD2 block. That is the reported symptom -- a world
// full of holes -- reproduced in a fixture.
// ===========================================================================
class StarvedMeshPoolTest : public VoxelBakePipelineTest {
protected:
    void choosePools(uint32_t& poolVertices, uint32_t& poolShellInstances) const override {
        poolVertices       = 24u * 1024u;
        poolShellInstances = 0;
    }
};

TEST_F(StarvedMeshPoolTest, EveryChunkWithASurfaceGetsGeometryAtSomeLod) {
    pipeline.setViewerPosition(0.0f, 0.0f, 0.0f);
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(15000), 0u);

    // Which chunks CAN produce a surface at all. Taken from the coarsest
    // cascade's own answer rather than from the scene's geometry: a chunk that
    // is entirely solid or entirely air has no surface at any LOD and is not a
    // hole when it draws nothing.
    uint32_t withGeometry = 0, withLod2 = 0, withLod0 = 0;
    for (const auto& [macroIdx, record] : cache.records()) {
        (void)macroIdx;
        if (record.hasGeometry()) ++withGeometry;
        if (record.lod[2].valid()) ++withLod2;
        if (record.lod[0].valid()) ++withLod0;
    }

    // Vacuity guard, and the more important half of the test. If the pool were
    // large enough for everything, the assertion below would hold against ANY
    // scheduler and prove nothing.
    EXPECT_GT(pipeline.stats().allocFailures, 0u)
        << "the pool was not actually starved (" << cache.poolVertices()
        << " vertices held the world); this test proves nothing at this size";

    EXPECT_GT(withGeometry, 0u);
    EXPECT_EQ(withGeometry, withLod2)
        << "a chunk holds geometry but no LOD2 block: the coarse baseline is incomplete, "
           "which is what a hole in the distance looks like on screen";
    EXPECT_LT(withLod0, withLod2)
        << "every chunk got its LOD0 block, so the pool was never under pressure";
}

TEST_F(MeshOnlyCacheTest, BakesMeshesAndCachesNoCubes) {
    const uint32_t cx = 2, cy = 2, cz = 2;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    pipeline.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
    ASSERT_GT(pumpUntilIdle(), 0u) << "the bake never drained without a Cubes pool";

    const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
    ASSERT_NE(record, nullptr) << "nothing was published";

    bool anyMesh = false;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        anyMesh |= record->lod[lod].valid();
        EXPECT_FALSE(record->shell[lod].valid())
            << "LOD" << lod << ": a shell block was published out of a pool that does not exist";
    }
    EXPECT_TRUE(anyMesh) << "the mesh half stopped working when the Cubes pool was removed";
    EXPECT_EQ(cache.shellPoolInstances(), 0u);
}

TEST_F(CubesOnlyCacheTest, BakesCubesAndCachesNoMesh) {
    const uint32_t cx = 2, cy = 2, cz = 2;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    pipeline.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
    ASSERT_GT(pumpUntilIdle(), 0u) << "the bake never drained without a vertex pool";

    const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
    ASSERT_NE(record, nullptr) << "nothing was published";

    bool anyShell = false;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        anyShell |= record->shell[lod].valid();
        EXPECT_FALSE(record->lod[lod].valid())
            << "LOD" << lod << ": a mesh block was published out of a pool that does not exist";
    }
    EXPECT_TRUE(anyShell) << "the Cubes half stopped working when the vertex pool was removed";
    EXPECT_EQ(cache.poolVertices(), 0u);
}

// The instances are the SAME ones the both-pools fixture caches. Without this,
// "cubes still work" could be satisfied by a pipeline that quietly produced
// fewer of them -- and the per-frame oracle this compares against is the same
// one CachedShellInstancesMatchThePerFrameExtraction uses, so a regression here
// is attributable to the pool configuration and to nothing else.
TEST_F(CubesOnlyCacheTest, CubesAreUnchangedByTheMissingMeshPool) {
    const uint32_t cx = 2, cy = 2, cz = 2;
    const uint32_t macroIdx = (cy * kGrid * kGrid) + (cz * kGrid) + cx;

    pipeline.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
    ASSERT_GT(pumpUntilIdle(), 0u);

    const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
    ASSERT_NE(record, nullptr);

    // SVO_LEGACY_LODS, for the reason extractShellPerFrame() gives.
    bool checkedAnyLod = false;
    for (uint32_t lod = 0; lod < compute::svo::SVO_LEGACY_LODS; ++lod) {
        std::vector<renderer::ShellInstance> reference = extractShellPerFrame(cx, cy, cz, lod);
        if (reference.empty()) {
            EXPECT_FALSE(record->shell[lod].valid());
            continue;
        }
        ASSERT_TRUE(record->shell[lod].valid()) << "LOD" << lod;

        std::vector<renderer::ShellInstance> cached = readCachedShell(record->shell[lod]);
        ASSERT_EQ(cached.size(), reference.size()) << "LOD" << lod;

        std::sort(cached.begin(), cached.end(), shellLess);
        std::sort(reference.begin(), reference.end(), shellLess);
        for (size_t i = 0; i < cached.size(); ++i) {
            ASSERT_TRUE(shellEqual(cached[i], reference[i])) << "LOD" << lod << ", instance " << i;
        }
        checkedAnyLod = true;
    }
    EXPECT_TRUE(checkedAnyLod) << "the scene produced no cubes at any LOD -- the test proved nothing";
}

// ===========================================================================
// THE POOLS ARE HANDED BACK, NOT MERELY FORGOTTEN
//
// Switching the render mode re-creates the cache with the other pool, which
// means the previous one has to actually be released. It is a PERSISTENT buffer
// in the render target manager, looked up by name, and the manager's contract is
// that a persistent entry lives as long as the process -- so "stop asking for
// it" leaves half a gigabyte allocated under a name nobody looks up again.
//
// That leak is invisible from inside the cache: every one of its own counters
// reads zero, the treemap is empty, and the VRAM is gone anyway. It is only
// visible from the pool that owns the resource, which is what this asserts.
//
// No world and no bake here -- this is about resource lifetime alone.
// ===========================================================================

// ===========================================================================
// THE +1 VOXEL OVERLAP AT A CHUNK BORDER
//
// Marching Cubes evaluates the cell owned by voxel (gx, gy, gz) from the eight
// corners gx..gx+1, so the cells along a chunk's upper faces read one voxel INTO
// the next chunk. A mesher that could not do that would close every chunk off
// against its neighbours -- a solid wall on the shared plane, at every chunk
// border in the world.
//
// ── THERE IS NO PADDING BUFFER, AND THAT IS THE DESIGN ──────────────────────
//
// The obvious way to provide the overlap is to store 34^3 densities per 32^3
// chunk. This engine does not, and could not without changing the save format:
// an arena slot, a codec container's data block and a packet's chunk are all
// exactly 32768 bytes, and DensityArena's layout note turns on that number.
//
// It does not need to. getVoxelDensityLOD() (svo_sampler.cuh) takes GLOBAL
// voxel coordinates and resolves the chunk itself, so a read of gx+1 past a
// chunk's edge lands in the neighbour's page. And csg_eval_chunk_kernel
// evaluates density as a pure function of world position -- wx = worldMin +
// gx * voxelSize, with no chunk term at all -- so the two sides of a border
// agree exactly rather than approximately.
//
// The overlap is therefore a RESIDENCY requirement, not a storage one, which is
// what VoxelBakePipeline::acquireResidency() exists to satisfy: the eight
// chunks a job reads are N and its POSITIVE neighbours, not the halo's negative
// ones. These two tests are the claim and its discriminator.
// ===========================================================================
class ChunkBoundaryPaddingTest : public test_gpu::HeadlessGraphicsTest {
protected:
    static constexpr uint32_t kUniformGrid = 2;   // 2x2x2 chunks, all solid rock

    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;
    compute::render::VoxelMeshCache cache;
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

        // EVERY voxel of every chunk fully solid, at every LOD. A uniform field
        // has no isosurface anywhere, so a correct mesher produces nothing at
        // all -- which is what makes "nothing" a meaningful assertion.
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

        if (!cache.initialize(cuda, &targets, 1u << 18, 0)) {
            GTEST_SKIP() << "SKIPPED: the mesh pool could not be shared with CUDA on this adapter.";
        }
        compute::svo::VoxelBakeConfig bakeConfig;
        bakeConfig.maxChunksPerJob = 8;
        bakeConfig.maxJobsInFlight = 2;
        ASSERT_TRUE(pipeline.initialize(cuda, &svo, &cache, bakeConfig));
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

    /// Bakes the origin chunk and returns every vertex it published, across all
    /// three cascades.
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

        const compute::render::ChunkMeshRecord* record = cache.find(0);
        if (!record) return 0;

        uint32_t vertices = 0;
        for (const auto& block : record->lod) {
            if (block.valid()) vertices += block.vertexCount;
        }
        return vertices;
    }
};

// THE CLAIM. The origin chunk owns the cells gx = 0..31, and the one at gx = 31
// reads gx = 32 -- the first voxel of the chunk next door. With that neighbour
// resident and solid there is no density step anywhere the chunk can see, so it
// must bake to nothing.
//
// Note which chunk this is: at the origin, so none of its cells reach outside
// the world, where the sampler legitimately answers air.
TEST_F(ChunkBoundaryPaddingTest, AUniformSolidFieldHasNoSurfaceAtAChunkBorder) {
    EXPECT_EQ(bakeOriginAndCountVertices(), 0u)
        << "geometry was produced inside a field with no isosurface in it, which means the "
           "cells on the chunk's upper faces did not read into the neighbouring chunk -- a "
           "wall on every chunk border in the world";
}

// THE DISCRIMINATOR, without which the test above passes against a mesher that
// produces nothing at all. Take the +X neighbour away -- COMPRESSED, which the
// sampler answers as air -- and the same chunk must grow the wall.
//
// This is also the shape of the real failure: it is what the bake looks like
// when it meshes a chunk whose positive neighbours were not made resident,
// which is what acquireResidency() is for.
TEST_F(ChunkBoundaryPaddingTest, ANeighbourReadingAsAirIsWhatPutsAWallThere) {
    svo.markPageCompressed(1, 0, 0);
    svo.flushTableToGPU(cuda->getAsyncStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS);

    EXPECT_GT(bakeOriginAndCountVertices(), 0u)
        << "removing the neighbour changed nothing, so the test above is not measuring the "
           "cross-chunk read it claims to";
}

class CacheRebuildTest : public test_gpu::HeadlessGraphicsTest {
protected:
    CudaManager* cuda = nullptr;

    void SetUp() override {
        test_gpu::HeadlessGraphicsTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        cuda = new CudaManager();
        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device.";
        }
    }

    void TearDown() override {
        if (cuda) {
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
        test_gpu::HeadlessGraphicsTest::TearDown();
    }
};

TEST_F(CacheRebuildTest, SwitchingRepresentationsReleasesTheOtherPool) {
    const size_t pooledBefore = targets.getPooledBufferCount();

    compute::render::VoxelMeshCache cache;
    ASSERT_TRUE(cache.initialize(cuda, &targets, 1 << 18, 0));
    EXPECT_EQ(cache.shellPoolInstances(), 0u);
    const size_t pooledWithMesh = targets.getPooledBufferCount();
    EXPECT_EQ(pooledWithMesh, pooledBefore + 1) << "the mesh pool was not created";

    // The mode switch: same cache object, the other representation.
    cache.destroy();
    ASSERT_TRUE(cache.initialize(cuda, &targets, 0, 1 << 18));
    EXPECT_EQ(cache.poolVertices(), 0u);

    // ONE pool held, not two. Before releasePersistentBuffer() existed this was
    // two: the vertex pool stayed in the manager under its name, allocated and
    // unreachable, for the life of the process.
    EXPECT_EQ(targets.getPooledBufferCount(), pooledBefore + 1)
        << "the pool from the previous representation is still held";

    cache.destroy();
    EXPECT_EQ(targets.getPooledBufferCount(), pooledBefore)
        << "destroy() left a pool behind";

    targets.flushRetired(/*waitForGpu*/ true);
    EXPECT_EQ(targets.getRetiredCount(), size_t{ 0 });
}

TEST_F(CacheRebuildTest, ResizingTheSamePoolReplacesTheBuffer) {
    compute::render::VoxelMeshCache cache;
    ASSERT_TRUE(cache.initialize(cuda, &targets, 1 << 18, 0));

    rhi::gpuBuffer* before = cache.dxPool();
    ASSERT_NE(before, nullptr);
    const size_t pooled = targets.getPooledBufferCount();

    // What "apply a bigger budget" does: destroy, then build at the new size.
    cache.destroy();
    ASSERT_TRUE(cache.initialize(cuda, &targets, 1 << 19, 0));

    EXPECT_EQ(cache.poolVertices(), 1u << 19);
    EXPECT_NE(cache.dxPool(), before) << "the pool was resized without a new resource";
    EXPECT_EQ(cache.dxPool()->getSize(), size_t{ 1 << 19 } * compute::render::VoxelMeshCache::kVertexStride);
    EXPECT_EQ(targets.getPooledBufferCount(), pooled) << "the resize accumulated an entry";

    cache.destroy();
    targets.flushRetired(/*waitForGpu*/ true);
}

TEST_F(CacheRebuildTest, ACacheWithNeitherPoolIsRefused) {
    compute::render::VoxelMeshCache cache;
    EXPECT_FALSE(cache.initialize(cuda, &targets, 0, 0))
        << "a cache with no memory at all came up; every acquire would refuse and "
           "the bake would look merely slow";
    EXPECT_FALSE(cache.isReady());
}

// ===========================================================================
// THE BAKE PIPELINE WITH DENSITY PAGED THROUGH THE ARENA
//
// Everything above runs with the whole world resident, which is the world the
// pipeline was written for. This fixture runs the same pipeline against a pool
// that CANNOT hold the world: 24 arena slots for 64 chunks, with the other 40
// living only as compressed bitstreams and marked SVO_PAGE_COMPRESSED.
//
// This is the coverage gap shift 4 left open, and it is the interesting one,
// because the two halves are individually well tested and the failure mode is in
// the seam: a job that meshes a chunk whose positive neighbour is compressed
// reads air across that face and closes the surface off, which looks exactly
// like a mesher precision bug.
//
// LOD0 ONLY, deliberately. The decoder reconstructs 32^3 and nothing regenerates
// the mips of a decoded page yet (a known gap -- the mip kernel lives in
// RockModifierSystem). Baking LOD1/LOD2 here would assert against pools this
// fixture knowingly leaves stale, which would be testing the gap rather than the
// pipeline.
// ===========================================================================

class VoxelBakePagedTest : public test_gpu::HeadlessGraphicsTest {
protected:
    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;
    compute::render::VoxelMeshCache cache;
    compute::svo::VoxelBakePipeline pipeline;
    compute::svo::DensityPager pager;

    /// Smaller than the 64-chunk world on purpose: without eviction this would
    /// silently degrade into the fully-resident fixture above and prove nothing.
    ///
    /// Virtual so a subclass can ask for a world that is NOT under pressure --
    /// see PackedResidencyBakeTest, which is about how many acquires a job
    /// issues and would measure the arena's refusals instead if it inherited
    /// these.
    virtual uint32_t arenaSlots()   const { return 24; }

    /// A job of k chunks reads up to 8k chunks (itself plus positive
    /// neighbours), so 2 * 8 = 16 fits inside the arena with room to spare.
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

        // THE POOL IS THE ARENA. This is the whole point: 24 pages, not one per
        // chunk. Every page is reserved by the pager below, so allocPage() has
        // nothing left to give and the page table is driven entirely by paging.
        ASSERT_TRUE(svo.initialize(cuda, arenaSlots(), config));

        compute::svo::DensityArenaConfig arenaConfig;
        arenaConfig.slotCount = arenaSlots();
        arenaConfig.encodeDebounceTicks = 0;   // no gesture to wait out in a test
        arenaConfig.maxEncodesPerTick = 8;
        ASSERT_TRUE(pager.initialize(cuda, &svo, arenaConfig));

        ASSERT_NO_FATAL_FAILURE(authorWorldAsBitstreams());

        if (!cache.initialize(cuda, &targets, 1 << 20)) {
            GTEST_SKIP() << "SKIPPED: the mesh pool could not be shared with CUDA on this adapter.";
        }

        compute::svo::VoxelBakeConfig bakeConfig;
        bakeConfig.maxChunksPerJob = chunksPerJob();
        bakeConfig.maxJobsInFlight = jobsInFlight();
        bakeConfig.lodMask = 0x1;              // see the fixture note
        ASSERT_TRUE(pipeline.initialize(cuda, &svo, &cache, bakeConfig));
        pipeline.setDensityPager(&pager);
    }

    /// Writes the same sphere the resident fixture uses, but through the pager,
    /// so every chunk ends the setup as a bitstream rather than as a page.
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

                    uint32_t pageIndex = UINT32_MAX;
                    compute::svo::ResidencyStatus st =
                        pager.makeResident((int32_t)cx, (int32_t)cy, (int32_t)cz, pageIndex, stream);

                    // 24 slots and 64 chunks, so the arena fills during authoring.
                    // Draining the encodes is what makes room -- exactly the
                    // pressure path the editor will take.
                    if (st == compute::svo::ResidencyStatus::ArenaFull) {
                        pager.flushAllDirty(stream);
                        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
                        st = pager.makeResident((int32_t)cx, (int32_t)cy, (int32_t)cz, pageIndex, stream);
                    }
                    ASSERT_NE(st, compute::svo::ResidencyStatus::ArenaFull)
                        << "arena could not be drained at chunk " << cx << "," << cy << "," << cz;
                    ASSERT_NE(pageIndex, UINT32_MAX);

                    const CUdeviceptr dst = svo.getVoxelPool(0) +
                        (size_t)pageIndex * compute::svo::getLodPageBytes(0);
                    ASSERT_EQ(cuMemcpyHtoDAsync(dst, page.data(), page.size(), stream), CUDA_SUCCESS);
                    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
                    pager.markWritten((int32_t)cx, (int32_t)cy, (int32_t)cz);
                }
            }
        }

        // Everything that is still only in the arena gets a bitstream.
        pager.flushAllDirty(stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        svo.flushTableToGPU(stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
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

// The setup itself is the first assertion: a world that does not fit in the pool
// is nevertheless fully authored, with most of it compressed.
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

    EXPECT_GT(pager.stats().evictions, 0u);
    EXPECT_GT(pager.stats().encodes, 0u);
}

// THE HEADLINE. A bake driven entirely off compressed density produces the same
// geometry the mesher produces for the same chunk -- which is the claim the whole
// arena rests on.
TEST_F(VoxelBakePagedTest, BakingFromCompressedDensityMatchesTheMeshersOwnCount) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u) << "the paged pipeline never drained";

    ASSERT_GT(cache.residentChunks(), 0u) << "no geometry was produced at all";

    // Paging really happened, rather than the arena quietly holding everything.
    EXPECT_GT(pager.stats().decodes, 0u)
        << "nothing was decoded, so this bake did not exercise the paged path";

    compute::svo::MeshBuilder reference;
    ASSERT_TRUE(reference.initialize(cuda, 32768));

    uint32_t checked = 0;
    for (uint32_t cy = 0; cy < kGrid && checked < 3; ++cy) {
        for (uint32_t cz = 0; cz < kGrid && checked < 3; ++cz) {
            for (uint32_t cx = 0; cx < kGrid && checked < 3; ++cx) {
                const uint32_t macroIdx = cy * kGrid * kGrid + cz * kGrid + cx;
                const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
                if (!record || !record->lod[0].valid() || record->lod[0].vertexCount == 0) continue;

                // The reference pass reads the pool directly, so the chunk and
                // its positive neighbours have to be resident for it -- the same
                // precondition the bake has, asked for the same way.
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
                    // No plug chain: this fixture is about the extraction's own
                    // cell classification, and launchKernel() is variadic, so
                    // the two trailing arguments have to be spelled rather than
                    // left off.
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

// A job the arena cannot satisfy must be deferred, never dropped. The chunk goes
// back in the dirty set and the next tick -- after encodes have drained -- picks
// it up, which is what stops a full arena from silently losing bakes.
TEST_F(VoxelBakePagedTest, EveryInvalidatedChunkIsEventuallyBakedDespitePressure) {
    pipeline.invalidateAll();
    const uint32_t ticks = pumpUntilIdle();
    ASSERT_GT(ticks, 0u) << "the pipeline never drained -- a deferred job was probably lost";

    EXPECT_EQ(pipeline.stats().dirtyChunks, 0u) << "chunks were left owed a bake";
    EXPECT_EQ(pipeline.stats().jobsInFlight, 0u);

    // The arena is far smaller than the working set, so pressure is guaranteed;
    // this asserts the pipeline made progress through it rather than around it.
    EXPECT_GT(pipeline.stats().chunksBaked, 0u);
    EXPECT_GT(pager.stats().evictions, 0u) << "no pressure was exercised";
}

// Pins must not leak. Every job releases what it took on every exit path, so once
// the pipeline is idle the arena must hold no pins at all -- a leaked one is a
// slot the arena can never reuse, and the symptom is bakes that stop happening
// some minutes later.
TEST_F(VoxelBakePagedTest, TheIdlePipelineHoldsNoPins) {
    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    EXPECT_EQ(pager.arena().stats().pinnedSlots, 0u)
        << "the bake pipeline leaked pins; those slots are now unreclaimable";
}

// ══ THE PER-JOB RESIDENCY SET ═══════════════════════════════════════════════
//
// A job's chunks are neighbours of each other, so their residency
// neighbourhoods -- each chunk plus its positive neighbours -- overlap heavily.
// Before the set existed each chunk paid its own eleven makeResident() calls
// whatever its neighbours had already brought in, which SESSION_HANDOFF 0.9.10
// measured as the pipeline's dominant CPU cost.
//
// This asserts the collapse happened, and the ASSERT_GT on the request count is
// the vacuity guard: a pipeline that baked nothing would satisfy an equality
// between two zeros.
TEST_F(VoxelBakePagedTest, AJobAsksTheArenaOnlyForPagesItHasNotAlreadyPinned) {
    // ⚠️ THE VIEWER IS WHAT MAKES THIS TEST MEAN ANYTHING, and its absence is
    // how the first version of it came out at 332 acquires for 343 requests --
    // a 3% collapse that reads as "the deduplication barely works".
    //
    // Without a viewer position selectScheduleOrder()'s distance term
    // degenerates to the dirty map's HASH ORDER, so a job's two chunks are two
    // arbitrary chunks of the world and their neighbourhoods genuinely do not
    // overlap. The saving this change exists for comes from a job being a
    // COMPACT REGION.
    //
    // ══ ...AND A VIEWER WAS NOT ENOUGH EITHER. MEASURED, IN ORDER ═══════════
    //
    //   set only, jobs filled in rank order      332 / 366   (9%)
    //   + jobs filled by locality                310 / 367   (16%)
    //   + the selection over-sampled 2x          267 / 343   (22%)
    //
    // The middle row is the instructive one. Rank order off a DISTANCE SHELL
    // puts consecutive entries on a sphere around the eye, so "the next chunk"
    // is near in distance and far in space; filling by locality only helps once
    // the selection is bigger than what the tick can dispatch, because until
    // then there is nothing nearer to choose. Both halves are load-bearing and
    // either alone reads as a fix that barely works.
    //
    // The third row's REQUEST count is the other half of the result: 343 is
    // exactly the world's single-pass total (sum over 64 chunks of their
    // in-grid positive neighbours, = 7^3), so no chunk is being attempted
    // twice. Compact jobs fit the arena, and a job that fits is a job that does
    // not roll back and retry next tick.
    pipeline.setViewerPosition(0.0f, 0.0f, 0.0f);

    pipeline.invalidateAll();
    ASSERT_GT(pumpUntilIdle(), 0u);

    const compute::svo::VoxelBakeStats& s = pipeline.stats();
    ASSERT_GT(s.residencyRequests, 100u) << "nothing was baked; this test proves nothing";

    EXPECT_LT(s.residencyAcquires, s.residencyRequests)
        << "every request reached the arena -- the per-job residency set is not deduplicating";

    // Two chunks adjacent along an axis have residency neighbourhoods of eight
    // that overlap in four, so a job of two nearest-first chunks should collapse
    // 16 requests into about 12 -- 0.75, against the 0.78 measured. The bound is
    // 0.85 rather than 0.78 because the fixture's jobs are only TWO chunks wide
    // and a shell's last pair is not always adjacent; the editor, whose jobs are
    // 32 chunks, has far more room to pack and measures lower. A bound set at
    // the measurement would fail on a scheduler change that was not a regression
    // in this code, which is the failure mode that gets a test deleted.
    EXPECT_LE((double)s.residencyAcquires, 0.85 * (double)s.residencyRequests)
        << "acquires " << s.residencyAcquires << " of " << s.residencyRequests
        << " requests -- the collapse is within noise of doing nothing";
}

// ...and the half that says the deduplication is SOUND rather than merely
// smaller. A chunk two of a job's chunks both read must be pinned ONCE and
// unpinned once. Pinning it twice is what the old code did and is merely
// wasteful; pinning it once and unpinning it twice would drop a pin the job
// still needs, and the arena would then be free to evict density a meshing
// launch is reading -- geometry from another chunk, minutes later.
TEST_F(VoxelBakePagedTest, ASharedNeighbourIsPinnedExactlyOncePerJob) {
    // ONE job in flight, so every pin the arena is holding belongs to the same
    // job and a count above one can only mean the job took two.
    pipeline.setMaxJobsInFlight(1);

    pipeline.invalidateAll();
    pipeline.update(1, 0);   // builds exactly one job and dispatches its estimate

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

    // And the job still gives every one of them back.
    ASSERT_GT(pumpUntilIdle(), 0u);
    EXPECT_EQ(pager.arena().stats().pinnedSlots, 0u);
}

// ===========================================================================
// THE PIPELINE DISCONNECT: DENSITY WITH NO AST BEHIND IT
//
// Every test above this point reaches the bake through invalidateAll() or
// invalidateChunk() -- the test IS the thing that decides a chunk should be
// meshed. That proved the bake is already AST-free (this fixture has no CSG
// tree, no evaluator and no regenerator: its density comes out of bitstreams
// and nothing else), and it left the question that actually broke untested:
//
//     WHO TELLS THE BAKE, when nothing in the scene describes the chunk?
//
// In the shipping engine that is one chain, and after "Voxelize Procedural
// Layer" destroyed the primitives every link in it read "no AST" as "no world":
//
//     VoxelStreamer::rebuildDesiredSet
//       -> chunksCoveredByPlacements   filtered to CSG coverage. EMPTY.
//     DensityPager::makeResident
//       -> setPageIndexForChunk        a decode over COMPRESSED announced nothing
//     VoxelRenderManager::primeCacheFromNewDensity
//       -> invalidateChunk             never reached
//
// The symptom was a density cache reading 4,313 slots resident against a
// geometry cache reading 0 blocks and 0 bytes.
//
// These two cover the second link, which is the one that lives here. The first
// is VoxelStreamerTest::AChunkWithDensityAndNoCsgIsStillDesired in
// test_editor_rock_world.cpp, and the third is the filtering below, which is
// deliberately a copy of the render manager's rather than a call into it --
// see primeFromAnnouncements().
// ===========================================================================

class VoxelizedGeometryTest : public VoxelBakePagedTest {
protected:
    /// VoxelRenderManager::primeCacheFromNewDensity(), reproduced.
    ///
    /// A COPY AND NOT A CALL, because VoxelRenderManager needs a graphics device,
    /// a bindless registry and a render-target manager to exist at all -- and
    /// what is under test is the ANNOUNCEMENT, not the render manager. What this
    /// must not do is skip the four filters: they are the reason announcing more
    /// liberally is cheap, so a test that dropped them would prove the
    /// announcement arrives and quietly stop proving it is affordable.
    ///
    /// @return the macro indices it queued for baking.
    std::vector<uint32_t> primeFromAnnouncements() {
        std::vector<uint32_t> announced;
        svo.drainChunksWithNewDensity(announced);

        std::vector<uint32_t> queued;
        for (const uint32_t macroIdx : announced) {
            if (pipeline.isChunkQueued(macroIdx))   continue;
            if (pipeline.isChunkInFlight(macroIdx)) continue;

            const auto existing = cache.records().find(macroIdx);
            if (existing != cache.records().end() &&
                (existing->second.state == compute::render::ChunkMeshState::Resident ||
                 existing->second.state == compute::render::ChunkMeshState::Baking)) {
                continue;
            }
            if (cache.isKnownEmptyAt(macroIdx, pipeline.generationOf(macroIdx))) continue;

            pipeline.invalidateChunk((int32_t)(macroIdx % kGrid),
                                     (int32_t)(macroIdx / (kGrid * kGrid)),
                                     (int32_t)((macroIdx / kGrid) % kGrid));
            queued.push_back(macroIdx);
        }
        return queued;
    }

    /// A chunk the setup's arena pressure has already evicted, and that the
    /// sphere actually passes through -- an air chunk would bake to nothing and
    /// the geometry assertion would be vacuous.
    ///
    /// Returns UINT32_MAX if there is no such chunk, which every caller asserts
    /// on rather than skipping: it would mean the fixture stopped paging.
    uint32_t findCompressedSurfaceChunk() const {
        for (uint32_t cy = 0; cy < kGrid; ++cy)
            for (uint32_t cz = 0; cz < kGrid; ++cz)
                for (uint32_t cx = 0; cx < kGrid; ++cx) {
                    if (pageTableEntry(cx, cy, cz) != compute::svo::SVO_PAGE_COMPRESSED) continue;

                    // The sphere is centred on the world and has radius 40 in
                    // voxels; a chunk whose centre is within a chunk diagonal of
                    // the surface has cells that straddle the isosurface.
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

    static bool hasGeometry(const compute::render::ChunkMeshRecord* record) {
        if (!record) return false;
        for (const auto& block : record->lod) {
            if (block.valid() && block.vertexCount > 0) return true;
        }
        return false;
    }
};

// ===========================================================================
// THE DELIVERABLE
//
// A chunk with NO AST behind it -- no CSG tree, no evaluator, no regenerator,
// nothing in this fixture that could describe it except the bytes it was
// compressed into -- is faulted in, announces itself, and ends up holding a
// block in the geometry cache. Nothing in this test calls invalidateChunk() on
// the chunk by name; the announcement is the only thing that puts it there.
//
// ⚠️ THE FIRST ASSERTION IS THE ONE THAT USED TO FAIL, and it fails silently in
// the engine: a chunk arriving over SVO_PAGE_COMPRESSED is "coming home"
// (§0.9.4), which suppressed the announcement on the correct-in-1-of-2-cases
// reasoning that its cached geometry is still valid. It is not valid when there
// never was any, or when the budget governor dropped it -- and a voxelized
// chunk's only route back into a slot is precisely this decode.
// ===========================================================================
TEST_F(VoxelizedGeometryTest, AChunkFaultedInFromItsBitstreamAsksToBeMeshed) {
    // The setup's own announcements, cleared. Everything after this line is
    // caused by the fault-in.
    std::vector<uint32_t> ignored;
    svo.drainChunksWithNewDensity(ignored);

    const uint32_t macroIdx = findCompressedSurfaceChunk();
    ASSERT_NE(macroIdx, UINT32_MAX)
        << "no compressed chunk with surface in it -- the fixture is not paging, so "
           "this test would prove nothing";

    const int32_t cx = (int32_t)(macroIdx % kGrid);
    const int32_t cy = (int32_t)(macroIdx / (kGrid * kGrid));
    const int32_t cz = (int32_t)((macroIdx / kGrid) % kGrid);

    ASSERT_EQ(cache.find(macroIdx), nullptr)
        << "the chunk already has cached geometry, so the announcement would be "
           "filtered and this test would pass without meaning anything";

    // ── The fault-in, as the streamer's desired set makes it ────────────────
    uint32_t pageIndex = UINT32_MAX;
    const compute::svo::ResidencyStatus st = pager.makeResident(
        cx, cy, cz, pageIndex, cuda->getMainStream(),
        compute::svo::DensityPager::ResidencyMode::Forced,
        compute::svo::DensityPager::ResidencyPurpose::Requested);
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    ASSERT_EQ(st, compute::svo::ResidencyStatus::Decoded)
        << "the chunk did not come back by a decode (" << compute::svo::toString(st)
        << "), so this is not the path under test";

    // ── ...announces itself ─────────────────────────────────────────────────
    const std::vector<uint32_t> queued = primeFromAnnouncements();
    ASSERT_NE(std::find(queued.begin(), queued.end(), macroIdx), queued.end())
        << "chunk " << macroIdx << " came back from L2 with real density and was never "
           "announced as meshable. Its density is resident, its geometry is absent, and "
           "nothing in the engine has a reason to ask again -- which is the disconnect: a "
           "full density cache against an empty geometry cache";

    // ── ...and ends up with geometry ────────────────────────────────────────
    ASSERT_GT(pumpUntilIdle(), 0u) << "the bake never drained";

    const compute::render::ChunkMeshRecord* record = cache.find(macroIdx);
    ASSERT_NE(record, nullptr) << "no record was published for the announced chunk";
    EXPECT_TRUE(hasGeometry(record))
        << "the chunk was baked and produced no blocks at all";
    EXPECT_GT(cache.residentVertices(), 0u)
        << "the geometry cache still reports 0 vertices -- the Visual QA symptom exactly";
}

// The other direction, and without it the test above would pass against a build
// that announced EVERY fault-in unconditionally -- which is §0.10.1's spreading
// wavefront, the bug that took one shift to find and another to fix.
//
// A chunk taken purely so a neighbour's mesh can read across its boundary is not
// a chunk anybody asked to see. It must take its slot and announce NOTHING; the
// debt is left on the slot so that a later Requested acquire announces it late
// rather than never, which is the half asserted below it.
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

    // ...AND THE DEBT IS THERE. Suppressing the announcement without carrying the
    // debt is how this becomes holes in the world: the chunk is AlreadyResident
    // when its real owner asks, AlreadyResident writes no page-table entry, and
    // the announcement would then never happen at all.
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

