/**
 * @file test_mesh_cache_sizing.cpp
 * @brief Measures the per-chunk Marching Cubes vertex distribution, and with it
 *        the size-class table the persistent mesh cache allocates from.
 *
 * WHY THIS IS A TEST AND NOT A ONE-OFF SCRIPT
 *
 * The mesh cache (PingPongMeshCache) sub-allocates from one persistent vertex pool
 * using segregated free lists over a fixed table of size classes. That table is
 * a *measurement*, not a guess: too few classes and internal fragmentation eats
 * the pool, too many and the free lists stop being dense enough to reuse. The
 * numbers below are where the shipped table comes from, so they have to be
 * reproducible on demand and they have to fail loudly if the mesher's output
 * distribution ever moves under them.
 *
 * The scene is a multi-chunk heightfield with subtracted cave blobs -- not the
 * single page mc_test_scene.h builds. A single chunk cannot answer the question
 * this file exists to answer, which is about the SPREAD between chunks: what the
 * quiet ones cost, what the worst one costs, and how much of a power-of-two
 * bucket the median chunk wastes.
 *
 * Run it on its own with:
 *     CudaAlgoTests --gtest_filter=MeshCacheSizing*
 */

#include <gtest/gtest.h>

#include "compute/cudaManager.h"
#include "compute/svo/mcContracts.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/svoManager.h"
#include "support/mc_test_scene.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

using compute::svo::SVO_LOD_DIM;
using compute::svo::SVO_LEGACY_LODS;
using compute::svo::SVO_MAX_LODS;

// ⚠️ THIS SUITE MEASURES THE LEGACY PER-CHUNK MIP PYRAMID, WHICH IS THREE DEEP.
//
// mc_estimate_chunk_cost_kernel is handed a page table, a per-chunk mip pool
// and a stride -- the 32/16/8 chain. It is not the cascade chain: cascade 3 and
// deeper have no per-chunk page at all, so getVoxelPool() answers 0 and
// SVO_LOD_DIM has no entry. Launching there is a null pool with a zero stride,
// i.e. CUDA_ERROR_ILLEGAL_ADDRESS -- and context errors are sticky, so the
// first one turns every later call in the process into error 700.
//
// The mesh cache's size classes are derived from this pyramid, which is why the
// suite measures it and not the cascades.
constexpr uint32_t kMeasuredLods = SVO_LEGACY_LODS;

// ===========================================================================
// The scene
// ===========================================================================

constexpr uint32_t kGridX = 8;
constexpr uint32_t kGridY = 6;
constexpr uint32_t kGridZ = 8;
constexpr uint32_t kChunkCount = kGridX * kGridY * kGridZ; // 384
constexpr uint32_t kDim = 32;                              // LOD0 page edge

/// Terrain surface height in voxel units. Several octaves so the surface is not
/// separable -- a separable height makes every horizontal cell face unambiguous
/// and would flatter the vertex counts (see mc_test_scene.h for the same note).
float surfaceHeight(float x, float z) {
    return 74.0f
         + 22.0f * std::sin(0.0131f * x) * std::cos(0.0117f * z)
         + 11.0f * std::sin(0.0313f * x + 0.7f)
         +  8.0f * std::cos(0.0271f * z + 1.3f)
         +  4.0f * std::sin(0.0611f * x) * std::sin(0.0573f * z)
         +  1.8f * std::sin(0.1310f * x) * std::cos(0.1130f * z);
}

/// Periodic blobs, subtracted from the terrain. This is what puts INTERIOR
/// surface in the scene: a pure heightfield gives one sheet per column and would
/// under-report both the mean and, far more importantly, the tail.
float caveField(float x, float y, float z) {
    return std::sin(0.0770f * x) * std::sin(0.0830f * y + 0.4f) * std::sin(0.0710f * z + 0.9f);
}

/// Signed distance, positive inside rock, in voxel units.
float signedDistance(float x, float y, float z) {
    const float terrain = surfaceHeight(x, z) - y;
    const float cave    = (0.62f - caveField(x, y, z)) * 12.0f; // positive outside the void
    return std::min(terrain, cave);
}

struct ChunkFill {
    std::vector<uint8_t> densities;
    bool allSolid = true;
    bool allAir   = true;
};

ChunkFill buildChunk(uint32_t cx, uint32_t cy, uint32_t cz) {
    ChunkFill fill;
    fill.densities.resize(static_cast<size_t>(kDim) * kDim * kDim);

    for (uint32_t ly = 0; ly < kDim; ++ly) {
        for (uint32_t lz = 0; lz < kDim; ++lz) {
            for (uint32_t lx = 0; lx < kDim; ++lx) {
                const float wx = static_cast<float>(cx * kDim + lx);
                const float wy = static_cast<float>(cy * kDim + ly);
                const float wz = static_cast<float>(cz * kDim + lz);

                const uint8_t d = mc_test_scene::encodeDensity(signedDistance(wx, wy, wz));
                fill.densities[mc_test_scene::voxelIndex(static_cast<int>(lx),
                                                         static_cast<int>(ly),
                                                         static_cast<int>(lz))] = d;

                if (d > mc_test_scene::ISOVALUE) fill.allAir = false;
                else                             fill.allSolid = false;
            }
        }
    }
    return fill;
}

// ===========================================================================
// Statistics
// ===========================================================================

struct Distribution {
    uint32_t chunksWithGeometry = 0;
    uint64_t totalVertices      = 0;
    uint32_t mean   = 0;
    uint32_t median = 0;
    uint32_t p90    = 0;
    uint32_t p99    = 0;
    uint32_t max    = 0;
    uint32_t min    = 0;
};

Distribution summarise(std::vector<uint32_t> counts) {
    Distribution d;
    counts.erase(std::remove(counts.begin(), counts.end(), 0u), counts.end());
    if (counts.empty()) return d;

    std::sort(counts.begin(), counts.end());
    d.chunksWithGeometry = static_cast<uint32_t>(counts.size());
    d.totalVertices = std::accumulate(counts.begin(), counts.end(), uint64_t{0});
    d.mean   = static_cast<uint32_t>(d.totalVertices / counts.size());
    d.median = counts[counts.size() / 2];
    d.p90    = counts[static_cast<size_t>(counts.size() * 0.90)];
    d.p99    = counts[std::min(counts.size() - 1, static_cast<size_t>(counts.size() * 0.99))];
    d.min    = counts.front();
    d.max    = counts.back();
    return d;
}

/// Rounds up to the first class that fits; returns 0 when nothing does.
uint32_t roundToClass(uint32_t n, const std::vector<uint32_t>& classes) {
    for (uint32_t c : classes) if (n <= c) return c;
    return 0;
}

/// Bytes actually reserved / bytes asked for, over the whole scene.
double classOverhead(const std::vector<uint32_t>& counts, const std::vector<uint32_t>& classes) {
    uint64_t asked = 0, reserved = 0;
    for (uint32_t n : counts) {
        if (n == 0) continue;
        const uint32_t c = roundToClass(n, classes);
        EXPECT_NE(c, 0u) << "size-class table cannot serve a " << n << "-vertex block";
        asked += n;
        reserved += c;
    }
    return asked ? static_cast<double>(reserved) / static_cast<double>(asked) : 1.0;
}

// The candidate tables. Each doubles the class count of the one above it and
// buys back some of the internal waste; the measurement below is what decides
// how far down that trade is worth going.
const std::vector<uint32_t> kPow2Classes = {
    64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072
};
const std::vector<uint32_t> kHalfStepClasses = {
    64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072,
    4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072
};
/// 1.25x steps. Four classes per octave instead of one or two.
std::vector<uint32_t> makeQuarterStepClasses() {
    std::vector<uint32_t> classes;
    for (uint32_t octave = 64; octave <= 131072; octave *= 2) {
        for (uint32_t step = 0; step < 4; ++step) {
            const uint32_t c = octave + (octave / 4) * step;
            if (c <= 131072) classes.push_back(c);
        }
    }
    classes.push_back(131072);
    std::sort(classes.begin(), classes.end());
    classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
    return classes;
}

// ===========================================================================
// Fixture
// ===========================================================================

class MeshCacheSizingTest : public ::testing::Test {
protected:
    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;

    CUdeviceptr d_requests    = 0;
    CUdeviceptr d_activeCells = 0;
    CUdeviceptr d_vertices    = 0;
    CUdeviceptr d_chunkList   = 0;

    uint32_t residentChunks = 0;
    uint32_t solidChunks    = 0;
    uint32_t airChunks      = 0;

    void SetUp() override {
        cuda = new CudaManager();
        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device.";
        }

        compute::svo::SvoWorldConfig config{};
        config.worldMin = { 0.0f, 0.0f, 0.0f };
        config.worldMax = { static_cast<float>(kGridX * kDim),
                            static_cast<float>(kGridY * kDim),
                            static_cast<float>(kGridZ * kDim) };
        config.gridX = kGridX;
        config.gridY = kGridY;
        config.gridZ = kGridZ;

        ASSERT_TRUE(svo.initialize(cuda, kChunkCount, config));

        CUstream stream = cuda->getAsyncStream();
        std::vector<compute::svo::RockChunkParams> chunkList;

        for (uint32_t cy = 0; cy < kGridY; ++cy) {
            for (uint32_t cz = 0; cz < kGridZ; ++cz) {
                for (uint32_t cx = 0; cx < kGridX; ++cx) {
                    const ChunkFill fill = buildChunk(cx, cy, cz);

                    if (fill.allSolid) {
                        svo.markPageSolid(static_cast<int32_t>(cx), static_cast<int32_t>(cy), static_cast<int32_t>(cz));
                        ++solidChunks;
                        continue;
                    }
                    if (fill.allAir) { ++airChunks; continue; } // EMPTY is the default state

                    compute::svo::PageHandle* page = svo.allocPage(static_cast<int32_t>(cx),
                                                                  static_cast<int32_t>(cy),
                                                                  static_cast<int32_t>(cz));
                    ASSERT_NE(page, nullptr) << "page pool exhausted at chunk " << cx << "," << cy << "," << cz;

                    const CUdeviceptr dst = svo.getVoxelPool(0) +
                        static_cast<size_t>(page->pageIndex) * compute::svo::getLodPageBytes(0);
                    ASSERT_EQ(cuMemcpyHtoDAsync(dst, fill.densities.data(), fill.densities.size(), stream),
                              CUDA_SUCCESS);

                    chunkList.push_back({ static_cast<uint16_t>(cx), static_cast<uint16_t>(cy),
                                          static_cast<uint16_t>(cz), 0u, page->pageIndex, 0u });
                    ++residentChunks;
                }
            }
        }

        ASSERT_GT(residentChunks, 0u);
        svo.flushTableToGPU(stream);

        // LOD1/LOD2 by the same box filter the edit path uses, so the coarse
        // counts measured here are the ones the engine would actually cache.
        const uint32_t listBytes = static_cast<uint32_t>(chunkList.size() * sizeof(compute::svo::RockChunkParams));
        ASSERT_EQ(cuMemAlloc(&d_chunkList, listBytes), CUDA_SUCCESS);
        ASSERT_EQ(cuMemcpyHtoDAsync(d_chunkList, chunkList.data(), listBytes, stream), CUDA_SUCCESS);

        const uint32_t count = static_cast<uint32_t>(chunkList.size());
        cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            count, 1, 1,  16, 8, 8,  stream,
            d_chunkList, count, svo.getVoxelPool(0), svo.getVoxelPool(1), 16u);
        cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            count, 1, 1,  8, 8, 8,  stream,
            d_chunkList, count, svo.getVoxelPool(1), svo.getVoxelPool(2), 8u);

        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        ASSERT_EQ(cuMemAlloc(&d_requests, kChunkCount * sizeof(compute::svo::McChunkRequest)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&d_activeCells, kChunkCount * sizeof(uint32_t)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&d_vertices, kChunkCount * sizeof(uint32_t)), CUDA_SUCCESS);
    }

    void TearDown() override {
        if (!cuda) return;
        for (CUdeviceptr* p : { &d_requests, &d_activeCells, &d_vertices, &d_chunkList }) {
            if (*p) { cuMemFree(*p); *p = 0; }
        }
        svo.destroy();
        cuda->destroy();
        delete cuda;
        cuda = nullptr;
    }

    /// Exact per-chunk vertex counts at @p lod, for every chunk in the grid.
    std::vector<uint32_t> measureLod(uint32_t lod) {
        std::vector<compute::svo::McChunkRequest> requests;
        requests.reserve(kChunkCount);
        for (uint32_t cy = 0; cy < kGridY; ++cy)
            for (uint32_t cz = 0; cz < kGridZ; ++cz)
                for (uint32_t cx = 0; cx < kGridX; ++cx)
                    requests.push_back({ static_cast<uint16_t>(cx), static_cast<uint16_t>(cy),
                                         static_cast<uint16_t>(cz), static_cast<uint16_t>(lod) });

        CUstream stream = cuda->getAsyncStream();
        const uint32_t n = static_cast<uint32_t>(requests.size());
        const uint32_t lodDim = SVO_LOD_DIM[lod];
        const uint32_t block = (lodDim < 16) ? lodDim : 16;

        EXPECT_EQ(cuMemcpyHtoDAsync(d_requests, requests.data(),
                                    n * sizeof(compute::svo::McChunkRequest), stream), CUDA_SUCCESS);
        EXPECT_EQ(cuMemsetD32Async(d_activeCells, 0, n, stream), CUDA_SUCCESS);
        EXPECT_EQ(cuMemsetD32Async(d_vertices, 0, n, stream), CUDA_SUCCESS);

        cuda->launchKernel("shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
            n, 1, 1,  block, block, 1,  stream,
            d_requests, 0u, n,
            svo.getPageTable(), svo.getVoxelPool(lod),
            kGridX, kGridY, kGridZ, static_cast<int>(lodDim),
            d_activeCells, d_vertices,
            // No plug chain -- see the note on the fixture. launchKernel() is
            // variadic, so these cannot be omitted.
            (CUdeviceptr)0, 0u);

        std::vector<uint32_t> counts(n, 0);
        EXPECT_EQ(cuMemcpyDtoHAsync(counts.data(), d_vertices, n * sizeof(uint32_t), stream), CUDA_SUCCESS);
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        return counts;
    }
};

// ===========================================================================
// THE MEASUREMENT
// ===========================================================================

TEST_F(MeshCacheSizingTest, VertexDistributionAcrossLods) {
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n[ SCENE    ] " << kGridX << "x" << kGridY << "x" << kGridZ
              << " macro-chunks (" << kChunkCount << " total): "
              << residentChunks << " resident, " << solidChunks << " solid, "
              << airChunks << " air\n";

    std::vector<uint32_t> perLodCounts[kMeasuredLods];
    Distribution dist[kMeasuredLods];

    for (uint32_t lod = 0; lod < kMeasuredLods; ++lod) {
        perLodCounts[lod] = measureLod(lod);
        dist[lod] = summarise(perLodCounts[lod]);

        std::cout << "[ LOD" << lod << "     ] chunks with geometry: " << dist[lod].chunksWithGeometry
                  << " | total verts: " << dist[lod].totalVertices
                  << " | mean: " << dist[lod].mean
                  << " median: " << dist[lod].median
                  << " p90: " << dist[lod].p90
                  << " p99: " << dist[lod].p99
                  << " max: " << dist[lod].max
                  << " min: " << dist[lod].min << "\n";
    }

    ASSERT_GT(dist[0].chunksWithGeometry, 0u) << "the scene produced no geometry at all";

    // The mesh cache's own arithmetic, stated in bytes.
    constexpr uint64_t kVertexBytes = 60;
    const double lod1Ratio = static_cast<double>(dist[1].totalVertices) / static_cast<double>(dist[0].totalVertices);
    const double lod2Ratio = static_cast<double>(dist[2].totalVertices) / static_cast<double>(dist[0].totalVertices);

    std::cout << "[ LOD RATIO] LOD1/LOD0 = " << lod1Ratio
              << " (design assumption 0.25) | LOD2/LOD0 = " << lod2Ratio
              << " (design assumption 0.0625)\n";

    const std::vector<uint32_t> quarterStep = makeQuarterStepClasses();
    for (uint32_t lod = 0; lod < kMeasuredLods; ++lod) {
        const double pow2    = classOverhead(perLodCounts[lod], kPow2Classes);
        const double half    = classOverhead(perLodCounts[lod], kHalfStepClasses);
        const double quarter = classOverhead(perLodCounts[lod], quarterStep);
        std::cout << "[ CLASSES  ] LOD" << lod
                  << " overhead -- pow2 (" << kPow2Classes.size() << " classes): " << pow2
                  << "x | half-step (" << kHalfStepClasses.size() << "): " << half
                  << "x | quarter-step (" << quarterStep.size() << "): " << quarter << "x\n";
    }

    const uint64_t allLodVertices = dist[0].totalVertices + dist[1].totalVertices + dist[2].totalVertices;
    const double perChunkBytes = static_cast<double>(allLodVertices * kVertexBytes) / dist[0].chunksWithGeometry;

    std::cout << "[ SIZING   ] all-LOD bytes per surface chunk (exact): " << perChunkBytes
              << " B (" << perChunkBytes / 1024.0 << " KiB)\n"
              << "[ SIZING   ] cacheBytes = surfaceChunks * " << perChunkBytes / 1024.0
              << " KiB * classOverhead\n";

    // Regression guards. These are the properties the allocator's design leans
    // on, not the exact numbers -- those are printed above and move with the
    // scene. A failure here means the size-class table needs revisiting.
    EXPECT_LT(dist[1].totalVertices, dist[0].totalVertices) << "coarsening must reduce geometry";
    EXPECT_LT(dist[2].totalVertices, dist[1].totalVertices) << "coarsening must reduce geometry";
    EXPECT_LT(classOverhead(perLodCounts[0], kHalfStepClasses), 1.25)
        << "half-step classes waste more than a quarter of the pool at LOD0";
}

// The tail is what sizes the largest class. A single chunk that cannot be served
// is a chunk that cannot be cached at all, so the table's top must clear the
// worst case the mesher can produce -- and the worst case is not the mean.
TEST_F(MeshCacheSizingTest, LargestClassCoversTheWorstChunk) {
    for (uint32_t lod = 0; lod < kMeasuredLods; ++lod) {
        const Distribution d = summarise(measureLod(lod));
        if (d.chunksWithGeometry == 0) continue;

        EXPECT_LE(d.max, kPow2Classes.back())
            << "LOD" << lod << " produced a " << d.max
            << "-vertex chunk; the largest size class is " << kPow2Classes.back();

        // A 32^3 chunk holds 31^3 = 29,791 addressable cells, each worth at most
        // 15 vertices. Nothing may exceed that, and if it does the estimate
        // kernel and the mesher have drifted apart.
        const uint32_t dim = SVO_LOD_DIM[lod];
        const uint32_t ceiling = (dim - 1) * (dim - 1) * (dim - 1) * mc_test_scene::MAX_VERTS_PER_CELL;
        EXPECT_LE(d.max, ceiling) << "LOD" << lod << " exceeded the theoretical per-chunk maximum";
    }
}

} // namespace
