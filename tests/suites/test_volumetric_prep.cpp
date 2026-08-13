// Foundation for the Volume Seeds work: the maths the volumetric flood-fill will
// rest on, the GPU seed-discovery path that will feed it, and the synthetic
// topologies the codec has to survive once interiors stop being paid for
// per-voxel. No volumetric encode or decode exists yet -- these fix the
// contracts it will be built against.

#include "support/test_utils.h"
#include "support/z_fill.h"

#include <random>

using namespace test_utils;

// ===========================================================================
// 1. Z-AXIS CARRY-CHAIN FILL
//
// The volumetric decoder resolves an entire 32-voxel Z-column per wave step
// instead of one voxel, using the carry chain of a single ADD to propagate
// through a run of set bits and stop at the first zero. That replaces up to 32
// shift-and-mask iterations with four instructions -- but only if the identity
// actually holds at the word boundaries, which is exactly where a 32-deep
// column spends most of its time. This suite is the proof.
// ===========================================================================

namespace {

/// Ground truth: iterative 1D flood through @p valid, starting at bit @p seedBit.
/// Deliberately the dumbest correct implementation there is.
uint32_t naiveColumnFill(uint32_t valid, int seedBit) {
    if (((valid >> seedBit) & 1u) == 0u) return 0u; // seed off the valid set

    uint32_t filled = 1u << seedBit;
    for (;;) {
        uint32_t grown = filled | (((filled << 1) | (filled >> 1)) & valid);
        if (grown == filled) return filled;
        filled = grown;
    }
}

/// Every (valid, seedBit) pair a case can be reduced to, checked both ways.
void expectFillMatches(uint32_t valid, int seedBit, const char* what) {
    const uint32_t expected = naiveColumnFill(valid, seedBit);
    const uint32_t actual   = zfill::columnFill(valid, seedBit);

    ASSERT_EQ(expected, actual)
        << what << "\n  valid   = 0x" << std::hex << valid
        << "\n  seedBit = " << std::dec << seedBit
        << "\n  naive   = 0x" << std::hex << expected
        << "\n  carry   = 0x" << std::hex << actual << std::dec;
}

} // namespace

class ZFillIdentity : public ::testing::Test {};

// The named edge cases, spelled out so a failure names itself rather than
// arriving as one random word out of four million.
TEST_F(ZFillIdentity, EdgeCases) {
    expectFillMatches(0xFFFFFFFFu,  0, "all-ones, seed at bit 0 (ADD overflows out of the word)");
    expectFillMatches(0xFFFFFFFFu, 31, "all-ones, seed at bit 31");
    expectFillMatches(0xFFFFFFFFu, 16, "all-ones, seed mid-word");

    expectFillMatches(0x00000001u,  0, "single bit at 0");
    expectFillMatches(0x80000000u, 31, "single bit at 31");

    expectFillMatches(0x00000003u,  0, "two-bit run at the bottom, seeded low");
    expectFillMatches(0x00000003u,  1, "two-bit run at the bottom, seeded high");
    expectFillMatches(0xC0000000u, 31, "two-bit run at the top, seeded high");
    expectFillMatches(0xC0000000u, 30, "two-bit run at the top, seeded low");

    expectFillMatches(0x0000FFFFu, 15, "run ending exactly at the halfway bit");
    expectFillMatches(0xFFFF0000u, 16, "run starting exactly at the halfway bit");

    expectFillMatches(0xAAAAAAAAu,  1, "alternating bits, every run length 1");
    expectFillMatches(0x55555555u,  0, "alternating bits, opposite phase");

    // Seed sitting on a zero: no run to fill, both must agree on empty.
    expectFillMatches(0xFFFFFFFEu,  0, "seed on a clear bit at the bottom");
    expectFillMatches(0x7FFFFFFFu, 31, "seed on a clear bit at the top");
    expectFillMatches(0x00000000u, 12, "empty column");

    // Two runs separated by a single gap: the fill must not jump the gap.
    expectFillMatches(0x0000FEFFu,  0, "gap at bit 8, seeded below the gap");
    expectFillMatches(0x0000FEFFu,  9, "gap at bit 8, seeded above the gap");
}

// Every single contiguous run, at every position and length, seeded from every
// bit inside it. 32*33/2 runs x up to 32 seed positions -- small enough to be
// genuinely exhaustive rather than sampled.
TEST_F(ZFillIdentity, ExhaustiveOverAllSingleRuns) {
    for (int start = 0; start < 32; ++start) {
        for (int len = 1; start + len <= 32; ++len) {
            const uint32_t run = (len == 32)
                ? 0xFFFFFFFFu
                : (((1u << len) - 1u) << start);

            for (int seedBit = 0; seedBit < 32; ++seedBit) {
                ASSERT_NO_FATAL_FAILURE(
                    expectFillMatches(run, seedBit, "single contiguous run"));
            }
        }
    }
}

// Every pair of runs separated by at least one gap, seeded from every bit. This
// is the case that catches a carry chain running past the end of its own run.
TEST_F(ZFillIdentity, ExhaustiveOverAllTwoRunPatterns) {
    for (int aStart = 0; aStart < 32; ++aStart) {
        for (int aLen = 1; aStart + aLen < 32; ++aLen) {
            const uint32_t runA = ((1u << aLen) - 1u) << aStart;

            for (int bStart = aStart + aLen + 1; bStart < 32; ++bStart) {
                for (int bLen = 1; bStart + bLen <= 32; ++bLen) {
                    const uint32_t runB = (bLen == 32)
                        ? 0xFFFFFFFFu
                        : (((1u << bLen) - 1u) << bStart);
                    const uint32_t valid = runA | runB;

                    for (int seedBit = 0; seedBit < 32; ++seedBit) {
                        ASSERT_NO_FATAL_FAILURE(
                            expectFillMatches(valid, seedBit, "two runs with a gap"));
                    }
                }
            }
        }
    }
}

// Random words at several densities. Uniform-random alone would almost never
// produce a long run, which is the shape real voxel columns actually have, so
// bias the generator across the whole spectrum from sparse to nearly solid.
TEST_F(ZFillIdentity, ExhaustiveOverRandomWords) {
    constexpr int kWordsPerDensity = 250000;
    const double densities[] = { 0.05, 0.25, 0.50, 0.75, 0.95 };

    std::mt19937 rng(0xCAFEBABEu);
    std::uniform_int_distribution<int> bitPick(0, 31);

    uint64_t checked = 0;
    for (double density : densities) {
        std::bernoulli_distribution coin(density);

        for (int i = 0; i < kWordsPerDensity; ++i) {
            uint32_t valid = 0;
            for (int b = 0; b < 32; ++b) {
                if (coin(rng)) valid |= (1u << b);
            }

            // Two seeds per word: one arbitrary, one guaranteed to sit on a set
            // bit so the non-trivial path is exercised even at low density.
            const int seedAny = bitPick(rng);
            ASSERT_NO_FATAL_FAILURE(expectFillMatches(valid, seedAny, "random word, arbitrary seed"));
            ++checked;

            if (valid != 0) {
                int seedOn = bitPick(rng);
                while (((valid >> seedOn) & 1u) == 0u) seedOn = (seedOn + 1) & 31;
                ASSERT_NO_FATAL_FAILURE(expectFillMatches(valid, seedOn, "random word, seed on a set bit"));
                ++checked;
            }
        }
    }

    std::cout << "[ z-fill  ] " << checked << " random (column, seed) pairs matched the naive fill\n";
}

// The property the decoder will actually depend on: a fill launched from any bit
// of a run reproduces that entire run and nothing outside it, so two seeds inside
// one component are interchangeable. This is what makes over-seeding harmless.
TEST_F(ZFillIdentity, FillIsIdempotentAcrossSeedsInTheSameRun) {
    std::mt19937 rng(20260813u);
    std::bernoulli_distribution coin(0.6);

    for (int i = 0; i < 100000; ++i) {
        uint32_t valid = 0;
        for (int b = 0; b < 32; ++b) {
            if (coin(rng)) valid |= (1u << b);
        }
        if (valid == 0) continue;

        for (int seedBit = 0; seedBit < 32; ++seedBit) {
            if (((valid >> seedBit) & 1u) == 0u) continue;

            const uint32_t run = zfill::columnFill(valid, seedBit);
            ASSERT_NE(run, 0u);

            // Re-seeding anywhere inside the run yields the identical run.
            uint32_t remaining = run;
            while (remaining) {
                const int other = zfill::countrZero(remaining);
                remaining &= ~(1u << other);
                ASSERT_EQ(run, zfill::columnFill(valid, other))
                    << "seeds " << seedBit << " and " << other
                    << " in the same run disagreed for valid=0x" << std::hex << valid;
            }
        }
    }
}

// ===========================================================================
// 2. GPU SEED DISCOVERY
//
// The CCL seed finder had never run: nothing launched it, and the dispatch path
// could not have, because it asks for 64 KB of dynamic shared memory and
// launchKernel hardcoded zero. These cover the repaired path end to end --
// finder, compaction, and an encode driven entirely by GPU-discovered seeds.
// ===========================================================================

class GpuSeedDiscovery : public VoxelCodecTestBase {};

TEST_F(GpuSeedDiscovery, DeviceGrantsTheFindersSharedMemory) {
    // 32768 labels of uint16 -- past the 48 KB the driver hands out unasked.
    const uint32_t needed = compute::VoxelEncoder::VOXELS_PER_CHUNK * sizeof(uint16_t);
    EXPECT_GT(needed, compute::kDefaultDynamicSmemLimit)
        << "This test is meaningless if the finder fits inside the default limit.";
    EXPECT_GE(cuda->getMaxDynamicSmemBytes(), needed)
        << "Device cannot serve the seed finder's shared memory request.";
}

TEST_F(GpuSeedDiscovery, FindsSeedsAndReportsNoOverflow) {
    const uint32_t CHUNK_COUNT = 1;

    std::vector<uint8_t> densities;
    std::vector<uint16_t> unusedSeeds;
    generateHeightmapChunk(0, 0, densities, unusedSeeds);

    compute::VoxelEncoder encoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));

    CUdeviceptr d_densities = allocAndCopy(densities);
    ASSERT_TRUE(encoder.generateSeedsOnGpu(d_densities, CHUNK_COUNT));
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    // Every root found must have fitted, or the encode below is under-seeded.
    EXPECT_EQ(encoder.getSeedOverflowCount(CHUNK_COUNT), 0u);

    uint32_t seedCount = 0;
    cuMemcpyDtoH(&seedCount, encoder.getSeedCountsPtr(), sizeof(uint32_t));
    EXPECT_GT(seedCount, 0u) << "A heightmap chunk has solid voxels, so it has roots.";
    EXPECT_LE(seedCount, compute::VoxelEncoder::MAX_SEEDS_PER_CHUNK);

    // The compacted seeds must be real voxel indices, and every one of them must
    // land on solid geometry -- the finder only ever labels solid voxels.
    std::vector<uint16_t> seeds(seedCount);
    cuMemcpyDtoH(seeds.data(), encoder.getSeedBufferPtr(), seedCount * sizeof(uint16_t));
    for (uint16_t s : seeds) {
        ASSERT_LT(s, 32768u) << "Seed index outside the chunk.";
        EXPECT_GT(densities[s], 0u) << "Seed " << s << " sits on air.";
    }

    std::cout << "[ seeds   ] finder returned " << seedCount << " seeds for a heightmap chunk\n";
    cuMemFree(d_densities);
}

TEST_F(GpuSeedDiscovery, GpuSeededEncodeRoundTripsExactly) {
    const uint32_t CHUNK_COUNT = 1;
    const size_t TOTAL_VOXELS = 32768;

    std::vector<uint8_t> original;
    std::vector<uint16_t> unusedSeeds;
    generateHeightmapChunk(0, 0, original, unusedSeeds);

    compute::VoxelEncoder encoder;
    compute::VoxelDecoder decoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    ASSERT_TRUE(decoder.initialize(cuda));

    CUdeviceptr d_densities = allocAndCopy(original);

    // Seeds from the GPU rather than the host: the whole point of the repaired path.
    ASSERT_TRUE(encoder.generateSeedsOnGpu(d_densities, CHUNK_COUNT));
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT);

    EXPECT_EQ(encoder.getSeedOverflowCount(CHUNK_COUNT), 0u);
    EXPECT_EQ(encoder.getPayloadOverflowCount(CHUNK_COUNT), 0u);

    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);
    cuMemsetD8(d_out, 0, TOTAL_VOXELS);

    decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    std::vector<uint8_t> reconstructed = downloadFromGpu(d_out, TOTAL_VOXELS);
    expectVoxelsMatch(original, reconstructed, "GPU-seeded round trip");

    cuMemFree(d_densities);
    cuMemFree(d_out);
}

// A chunk of two disconnected bodies needs at least one seed in each, or the
// wave never reaches the second one. This is the under-seeding failure the
// finder's overflow counter exists to make visible.
TEST_F(GpuSeedDiscovery, SeparateBodiesEachGetSeeded) {
    const uint32_t CHUNK_COUNT = 1;
    const size_t TOTAL_VOXELS = 32768;

    std::vector<uint8_t> original;
    std::vector<uint16_t> unusedSeeds;
    generateDisjointInteriorsChunk(original, unusedSeeds);

    compute::VoxelEncoder encoder;
    compute::VoxelDecoder decoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    ASSERT_TRUE(decoder.initialize(cuda));

    CUdeviceptr d_densities = allocAndCopy(original);
    ASSERT_TRUE(encoder.generateSeedsOnGpu(d_densities, CHUNK_COUNT));
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT);
    EXPECT_EQ(encoder.getSeedOverflowCount(CHUNK_COUNT), 0u);

    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);
    cuMemsetD8(d_out, 0, TOTAL_VOXELS);
    decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    // If either body went unseeded it decodes as air, so an exact match is the
    // strongest statement of "both were reached".
    std::vector<uint8_t> reconstructed = downloadFromGpu(d_out, TOTAL_VOXELS);
    expectVoxelsMatch(original, reconstructed, "Both bodies seeded");

    cuMemFree(d_densities);
    cuMemFree(d_out);
}

// ===========================================================================
// 3. VOLUMETRIC TOPOLOGY FIXTURES
//
// Scaffolding for the Volume Seeds work. Each test pins the shell/interior
// split the volumetric encoder will act on and the behaviour today's codec
// already has to keep, so the upgrade has a fixed reference to move against.
// The volumetric encode and the Phase B decoder do not exist yet.
// ===========================================================================

class VolumetricTopology : public VoxelCodecTestBase {};

// The motivating case. A fully solid chunk is where the current codec is at its
// worst: one payload per voxel at two bytes each, against one byte raw.
TEST_F(VolumetricTopology, SolidChunkIsAllInteriorExceptItsFaces) {
    std::vector<uint8_t> densities;
    std::vector<uint16_t> seeds;
    generateSolidChunk(densities, seeds);

    const ChunkClassification c = classifyChunk(densities);

    EXPECT_EQ(c.solidCount, 32768u);
    // Interior is the 30x30x30 core; shell is the six faces of the cube.
    EXPECT_EQ(c.interiorCount, 27000u);
    EXPECT_EQ(c.shellCount, 5768u);
    EXPECT_EQ(c.interiorCount + c.shellCount, c.solidCount);

    // Homogeneous, so the whole interior collapses to one volume record.
    uint8_t lo = 0, hi = 0;
    interiorDensityRange(densities, c, lo, hi);
    EXPECT_EQ(lo, hi) << "A uniform solid must qualify for a single volume density.";

    // What it costs today, so the improvement is measurable rather than asserted.
    //   header 16 + TOC 20 + seed 2 + 32768 payloads x 2 bytes = 65574,
    // against 32768 bytes raw. The codec expands anything past 50% fill.
    std::vector<uint8_t> bitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(densities, {seeds}, 1, bitstream);
    EXPECT_EQ(bitstream.size(), 16u + 20u + 2u + 2u * 32768u)
        << "Current cost: 2 bytes per solid voxel.";

    // Shell-only target for the same chunk: header + TOC + one seed per shell
    // component + 2 bytes per shell voxel + one 4-byte volume record.
    const size_t shellOnlyTarget = 16 + 20 + 2 + 2 * static_cast<size_t>(c.shellCount) + 4;
    std::cout << "[ volumes ] solid chunk today: " << bitstream.size()
              << " B for 32768 raw (" << (32768.0 / bitstream.size()) << "x); "
              << "shell-only target: " << shellOnlyTarget
              << " B (" << (32768.0 / shellOnlyTarget) << "x)\n";
}

// The fallback case: a component whose voxels disagree on density cannot be
// represented by one volume record, so the encoder must keep coding it as shell.
TEST_F(VolumetricTopology, GradientBlockInteriorIsNotHomogeneous) {
    std::vector<uint8_t> densities;
    std::vector<uint16_t> seeds;
    generateGradientBlockChunk(densities, seeds);

    const ChunkClassification c = classifyChunk(densities);
    EXPECT_EQ(c.solidCount, 24u * 24u * 24u);
    EXPECT_EQ(c.interiorCount, 22u * 22u * 22u);
    EXPECT_GT(c.shellCount, 0u);

    uint8_t lo = 0, hi = 0;
    interiorDensityRange(densities, c, lo, hi);
    EXPECT_NE(lo, hi) << "This fixture exists to force the homogeneity fallback.";

    // Must still round-trip exactly under the current codec.
    std::vector<uint8_t> bitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(densities, {seeds}, 1, bitstream);

    compute::VoxelDecoder decoder;
    ASSERT_TRUE(decoder.initialize(cuda));
    CUdeviceptr d_bitstream = allocAndCopy(bitstream);
    CUdeviceptr d_out;
    cuMemAlloc(&d_out, 32768);
    cuMemsetD8(d_out, 0, 32768);
    decoder.decodeBatchAsync(d_bitstream, d_out, 1);
    cuStreamSynchronize(cuda->getMainStream());

    expectVoxelsMatch(densities, downloadFromGpu(d_out, 32768), "Gradient block");
    cuMemFree(d_bitstream);
    cuMemFree(d_out);
}

// The leak case. A sealed cavity must survive a round trip as air. Once the
// volumetric flood exists this is what stops it escaping the body it started in.
TEST_F(VolumetricTopology, HollowShellCavityStaysAir) {
    std::vector<uint8_t> densities;
    std::vector<uint16_t> seeds;
    generateHollowShellChunk(densities, seeds);

    const ChunkClassification c = classifyChunk(densities);
    // Outer box 24^3 minus a 12^3 cavity.
    EXPECT_EQ(c.solidCount, 24u * 24u * 24u - 12u * 12u * 12u);
    EXPECT_GT(c.interiorCount, 0u) << "The box walls are thick enough to have an interior.";

    // No interior voxel may sit adjacent to the cavity: the inner surface is shell,
    // which is exactly the barrier a flood has to stop at.
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            uint32_t m = c.interior[y][x];
            while (m) {
                const int z = zfill::countrZero(m);
                m &= ~(1u << z);
                const int nb[6][3] = {
                    {x + 1, y, z}, {x - 1, y, z}, {x, y + 1, z},
                    {x, y - 1, z}, {x, y, z + 1}, {x, y, z - 1}
                };
                for (auto& n : nb) {
                    ASSERT_GT(densities[voxelIndex(n[0], n[1], n[2])], 0u)
                        << "Interior voxel (" << x << "," << y << "," << z
                        << ") touches air -- the classifier is wrong.";
                }
            }
        }
    }

    compute::VoxelEncoder encoder;
    compute::VoxelDecoder decoder;
    ASSERT_TRUE(encoder.initialize(cuda, 1));
    ASSERT_TRUE(decoder.initialize(cuda));

    CUdeviceptr d_densities = allocAndCopy(densities);
    ASSERT_TRUE(encoder.generateSeedsOnGpu(d_densities, 1));
    encoder.executeKernelsForTest(d_densities, 1);

    CUdeviceptr d_out;
    cuMemAlloc(&d_out, 32768);
    cuMemsetD8(d_out, 0, 32768);
    decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_out, 1);
    cuStreamSynchronize(cuda->getMainStream());

    const std::vector<uint8_t> reconstructed = downloadFromGpu(d_out, 32768);
    expectVoxelsMatch(densities, reconstructed, "Hollow shell");

    // Stated separately from the whole-chunk compare so a leak names itself.
    for (int y = 10; y <= 21; ++y)
        for (int x = 10; x <= 21; ++x)
            for (int z = 10; z <= 21; ++z)
                ASSERT_EQ(reconstructed[voxelIndex(x, y, z)], 0u)
                    << "Cavity voxel (" << x << "," << y << "," << z << ") was filled.";

    cuMemFree(d_densities);
    cuMemFree(d_out);
}

// Two bodies, two densities: the volumetric encoder must emit one volume record
// per component rather than merging them into a single fill.
TEST_F(VolumetricTopology, DisjointInteriorsAreTwoDistinctComponents) {
    std::vector<uint8_t> densities;
    std::vector<uint16_t> seeds;
    generateDisjointInteriorsChunk(densities, seeds);

    const ChunkClassification c = classifyChunk(densities);
    EXPECT_EQ(c.solidCount, 2u * 12u * 12u * 12u);
    EXPECT_EQ(c.interiorCount, 2u * 10u * 10u * 10u);

    // The two interiors carry different densities, so the pair cannot collapse
    // into one record even though a naive min/max over the whole chunk would
    // suggest a range rather than two constants.
    uint8_t lo = 0, hi = 0;
    interiorDensityRange(densities, c, lo, hi);
    EXPECT_EQ(lo, 111u);
    EXPECT_EQ(hi, 222u);

    // Per-component, each interior IS homogeneous -- that is what makes two
    // records the right answer and one record the wrong one.
    auto rangeInCube = [&](int lo_, int hi_, uint8_t& mn, uint8_t& mx) {
        mn = 255; mx = 0;
        for (int y = lo_; y <= hi_; ++y)
            for (int x = lo_; x <= hi_; ++x)
                for (int z = lo_; z <= hi_; ++z) {
                    const uint32_t bit = 1u << z;
                    if (!(c.interior[y][x] & bit)) continue;
                    const uint8_t d = densities[voxelIndex(x, y, z)];
                    if (d < mn) mn = d;
                    if (d > mx) mx = d;
                }
    };

    uint8_t aMin = 0, aMax = 0, bMin = 0, bMax = 0;
    rangeInCube(2, 13, aMin, aMax);
    rangeInCube(18, 29, bMin, bMax);
    EXPECT_EQ(aMin, aMax);
    EXPECT_EQ(bMin, bMax);
    EXPECT_NE(aMin, bMin);
}
