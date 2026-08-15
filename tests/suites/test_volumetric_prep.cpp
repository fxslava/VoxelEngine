// Foundation for the Volume Seeds work: the maths the volumetric flood-fill will
// rest on, the GPU seed-discovery path that will feed it, and the synthetic
// topologies the codec has to survive once interiors stop being paid for
// per-voxel. No volumetric encode or decode exists yet -- these fix the
// contracts it will be built against.

#include "support/test_utils.h"
#include "support/z_fill.h"

#include "compute/streaming/packetContainer.h"
#include "compute/streaming/packetDecodePlan.h"

#include <algorithm>
#include <array>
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
    //   header + TOC 20 + seed 2 + 32768 payloads x 2 bytes,
    // against 32768 bytes raw. The codec expands anything past 50% fill.
    std::vector<uint8_t> bitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(densities, {seeds}, 1, bitstream);
    EXPECT_EQ(bitstream.size(), compute::kVoxelBitstreamHeaderSize + compute::kVoxelTOCEntrySize
                                + 2u + 2u * 32768u)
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

// ===========================================================================
// 4. VOLUMETRIC CODEC
//
// The upgrade itself, end to end: the encoder splits shell from interior and
// replaces each homogeneous interior component with one 4-byte record; the
// decoder rebuilds the shell first and only then floods the interiors, using the
// completed shell as its boundary. Every test here demands an exact round trip,
// because the whole point is that dropping 2 bytes per interior voxel is free.
// ===========================================================================

class VolumetricCodec : public VoxelCodecTestBase {
protected:
    compute::VoxelEncoder encoder;
    compute::VoxelDecoder decoder;
    CUdeviceptr d_densities = 0;
    CUdeviceptr d_out = 0;

    void TearDown() override {
        if (d_densities) cuMemFree(d_densities);
        if (d_out) cuMemFree(d_out);
        VoxelCodecTestBase::TearDown();
    }

    /// Encodes with Volume Seeds and decodes straight back. Leaves the stream in
    /// @p outStream so a test can inspect the TOC and the volume section.
    std::vector<uint8_t> roundTrip(const std::vector<uint8_t>& densities,
                                   uint32_t chunkCount,
                                   std::vector<uint8_t>& outStream) {
        EXPECT_TRUE(encoder.initialize(cuda, chunkCount));
        EXPECT_TRUE(decoder.initialize(cuda));

        d_densities = allocAndCopy(densities);
        EXPECT_TRUE(encoder.encodeVolumetric(d_densities, chunkCount));

        // Nothing here may be lossy: a dropped seed loses a shell component, and a
        // dropped record costs compression, so both are pinned at zero.
        EXPECT_EQ(encoder.getSeedOverflowCount(chunkCount), 0u);
        EXPECT_EQ(encoder.getPayloadOverflowCount(chunkCount), 0u);
        EXPECT_EQ(encoder.getVolumeOverflowCount(chunkCount), 0u);
        EXPECT_EQ(encoder.getCclFallbackCount(chunkCount), 0u)
            << "Interior labelling did not converge; the chunk fell back to pure CA.";

        outStream = downloadBitstream(encoder);

        const size_t total = static_cast<size_t>(chunkCount) * 32768;
        cuMemAlloc(&d_out, total);
        cuMemsetD8(d_out, 0, total);
        decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_out, chunkCount);
        cuStreamSynchronize(cuda->getMainStream());

        return downloadFromGpu(d_out, total);
    }
};

// The motivating case, and the one the whole upgrade is measured on: 32768 solid
// voxels cost 65574 bytes under the pure CA and must now cost under 12 KB.
TEST_F(VolumetricCodec, SolidChunkCollapsesToOneVolumeRecord) {
    std::vector<uint8_t> densities;
    std::vector<uint16_t> unusedSeeds;
    generateSolidChunk(densities, unusedSeeds);

    std::vector<uint8_t> stream;
    const std::vector<uint8_t> reconstructed = roundTrip(densities, 1, stream);

    const auto& toc = chunkTOC(stream, 0);
    EXPECT_EQ(toc.seedCount, 1u)       << "The shell of a solid cube is one component.";
    EXPECT_EQ(toc.payloadCount, 5768u) << "Only the six faces should still be paid for.";
    EXPECT_EQ(toc.chunkY, 1u)          << "The 30x30x30 core is one homogeneous component.";

    const auto records = readVolumeRecords(stream, 0);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0].density, 255u);
    EXPECT_EQ(records[0].flags, 0u);
    EXPECT_NE(records[0].voxelIndex & 0x8000u, 0u) << "Bit 15 marks a volume seed.";

    // header + TOC + seed 2 + 5768 shell payloads x 2 + one 4-byte record.
    EXPECT_EQ(stream.size(), compute::kVoxelBitstreamHeaderSize + compute::kVoxelTOCEntrySize
                             + 2u + 2u * 5768u + 4u);
    EXPECT_LT(stream.size(), 12u * 1024u);

    expectVoxelsMatch(densities, reconstructed, "Solid chunk, volumetric");

    std::cout << "[ volumes ] solid chunk: 65574 B -> " << stream.size() << " B ("
              << (32768.0 / stream.size()) << "x against raw, "
              << (65574.0 / stream.size()) << "x against the pure CA)\n";
}

// The leak case. The cavity is sealed, so the flood has to stop at the inner
// surface -- which exists in the stream only as shell voxels Phase A wrote.
TEST_F(VolumetricCodec, HollowShellFloodStopsAtTheCavity) {
    std::vector<uint8_t> densities;
    std::vector<uint16_t> unusedSeeds;
    generateHollowShellChunk(densities, unusedSeeds);

    std::vector<uint8_t> stream;
    const std::vector<uint8_t> reconstructed = roundTrip(densities, 1, stream);

    const auto& toc = chunkTOC(stream, 0);
    EXPECT_EQ(toc.chunkY, 1u) << "The wall's interior is one closed component.";
    EXPECT_GE(toc.seedCount, 2u)
        << "Outer and inner surfaces are disjoint shell components once the wall's "
           "interior is removed, so each needs its own seed.";

    const auto records = readVolumeRecords(stream, 0);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0].density, 180u);

    expectVoxelsMatch(densities, reconstructed, "Hollow shell, volumetric");

    // Stated separately from the whole-chunk compare so a leak names itself.
    for (int y = 10; y <= 21; ++y)
        for (int x = 10; x <= 21; ++x)
            for (int z = 10; z <= 21; ++z)
                ASSERT_EQ(reconstructed[voxelIndex(x, y, z)], 0u)
                    << "Cavity voxel (" << x << "," << y << "," << z
                    << ") was filled -- the flood escaped its component.";
}

// Two bodies at two densities: one record each, and neither flood may spill into
// the other's body or into the air between them.
TEST_F(VolumetricCodec, DisjointInteriorsGetOneRecordEach) {
    std::vector<uint8_t> densities;
    std::vector<uint16_t> unusedSeeds;
    generateDisjointInteriorsChunk(densities, unusedSeeds);

    std::vector<uint8_t> stream;
    const std::vector<uint8_t> reconstructed = roundTrip(densities, 1, stream);

    auto records = readVolumeRecords(stream, 0);
    ASSERT_EQ(records.size(), 2u) << "One record per interior component, not one for the pair.";

    std::sort(records.begin(), records.end(),
              [](const VolumeSeedRecord& a, const VolumeSeedRecord& b) { return a.density < b.density; });
    EXPECT_EQ(records[0].density, 111u);
    EXPECT_EQ(records[1].density, 222u);

    expectVoxelsMatch(densities, reconstructed, "Disjoint interiors, volumetric");
}

// The fallback. A component whose voxels disagree on density cannot be one
// record, so the encoder has to hand the whole interior back to the CA.
TEST_F(VolumetricCodec, GradientBlockFallsBackToShellCoding) {
    std::vector<uint8_t> densities;
    std::vector<uint16_t> unusedSeeds;
    generateGradientBlockChunk(densities, unusedSeeds);

    std::vector<uint8_t> stream;
    const std::vector<uint8_t> reconstructed = roundTrip(densities, 1, stream);

    const auto& toc = chunkTOC(stream, 0);
    EXPECT_EQ(toc.chunkY, 0u) << "No component of this block is homogeneous.";
    EXPECT_EQ(toc.chunkZ, 0u) << "No volume section, so no offset to point at one.";
    EXPECT_EQ(toc.payloadCount, 24u * 24u * 24u)
        << "Every solid voxel is back in the shell set, exactly as before the upgrade.";

    expectVoxelsMatch(densities, reconstructed, "Gradient block, volumetric");
}

// Thin terrain: almost no interior, so the volumetric path must neither help nor
// hurt. This is the shape the codec was designed for and must not regress.
TEST_F(VolumetricCodec, HeightmapTerrainRoundTripsExactly) {
    std::vector<uint8_t> densities;
    std::vector<uint16_t> unusedSeeds;
    generateHeightmapChunk(0, 0, densities, unusedSeeds);

    std::vector<uint8_t> stream;
    const std::vector<uint8_t> reconstructed = roundTrip(densities, 1, stream);

    expectVoxelsMatch(densities, reconstructed, "Heightmap, volumetric");

    std::cout << "[ volumes ] heightmap chunk: " << stream.size() << " B, "
              << chunkTOC(stream, 0).chunkY << " volume record(s), "
              << chunkTOC(stream, 0).payloadCount << " shell payloads\n";
}

// The renderer does not read the CA stream directly -- it reads the uint4 tile
// form. That transcoder runs the same two phases, so a volumetric stream has to
// survive the trip into the render format as well as into raw densities.
TEST_F(VolumetricCodec, TileTranscoderRebuildsFloodedInteriors) {
    std::vector<uint8_t> densities;
    std::vector<uint16_t> unusedSeeds;
    generateSolidChunk(densities, unusedSeeds);

    ASSERT_TRUE(encoder.initialize(cuda, 1));
    d_densities = allocAndCopy(densities);
    ASSERT_TRUE(encoder.encodeVolumetric(d_densities, 1));

    compute::VoxelTranscoderToUint4 transcoder;
    ASSERT_TRUE(transcoder.initialize(cuda, 1));
    transcoder.transcodeBatchAsync(encoder.getBitstreamBufferPtr(), 1);
    cuStreamSynchronize(cuda->getMainStream());

    const uint32_t size = transcoder.getCompactedSizeBytes();
    const std::vector<uint8_t> tiles = downloadFromGpu(transcoder.getBitstreamBufferPtr(), size);

    const auto& toc = chunkTOC(tiles, 0);
    EXPECT_EQ(toc.dataOffset % 16u, 0u) << "The uint4 masks need a 16-byte-aligned base.";
    ASSERT_EQ(toc.dataOffset, tiles.size() - ((4608u + 32768u + 15u) & ~15u))
        << "A solid chunk must carry one density for every voxel.";

    // Expand the tile form back to voxels: 256 threads' worth of 2x2 column
    // tiles, each with four column masks and one base offset into the densities.
    const uint8_t* chunkBase = tiles.data() + toc.dataOffset;
    const uint32_t* masks    = reinterpret_cast<const uint32_t*>(chunkBase);
    const uint16_t* offsets  = reinterpret_cast<const uint16_t*>(chunkBase + 4096);
    const uint8_t* dense     = chunkBase + 4608;

    std::vector<uint8_t> rebuilt(32768, 0);
    for (int t = 0; t < 256; ++t) {
        const int tileX = t % 16, tileY = t / 16;
        const int cx[4] = { tileX * 2, tileX * 2 + 1, tileX * 2,     tileX * 2 + 1 };
        const int cy[4] = { tileY * 2, tileY * 2,     tileY * 2 + 1, tileY * 2 + 1 };

        uint32_t cursor = offsets[t];
        for (int c = 0; c < 4; ++c) {
            uint32_t m = masks[t * 4 + c];
            while (m) {
                const int z = zfill::countrZero(m);
                m &= ~(1u << z);
                rebuilt[voxelIndex(cx[c], cy[c], z)] = dense[cursor++];
            }
        }
    }

    expectVoxelsMatch(densities, rebuilt, "Solid chunk through the tile transcoder");
}

// A batch mixes chunks whose volume sections are different sizes, which is what
// exercises the packer's offsets: a chunk's data has to start after the previous
// chunk's records, and its own section offset is relative to its own dataOffset.
TEST_F(VolumetricCodec, MixedBatchPacksEveryChunksVolumeSection) {
    const uint32_t CHUNK_COUNT = 3;
    std::vector<uint8_t> densities(CHUNK_COUNT * 32768, 0);
    std::vector<uint16_t> unusedSeeds;

    std::vector<uint8_t> solid, terrain, disjoint;
    generateSolidChunk(solid, unusedSeeds);
    generateHeightmapChunk(0, 0, terrain, unusedSeeds);
    generateDisjointInteriorsChunk(disjoint, unusedSeeds);

    std::copy(solid.begin(),    solid.end(),    densities.begin());
    std::copy(terrain.begin(),  terrain.end(),  densities.begin() + 32768);
    std::copy(disjoint.begin(), disjoint.end(), densities.begin() + 65536);

    std::vector<uint8_t> stream;
    const std::vector<uint8_t> reconstructed = roundTrip(densities, CHUNK_COUNT, stream);

    EXPECT_EQ(chunkTOC(stream, 0).chunkY, 1u);
    EXPECT_EQ(chunkTOC(stream, 2).chunkY, 2u);

    // Every section must land inside its own chunk's data, or a reader walking the
    // TOC would step into its neighbour.
    for (uint32_t c = 0; c < CHUNK_COUNT; ++c) {
        const auto& e = chunkTOC(stream, c);
        EXPECT_EQ(e.chunkZ, e.chunkY ? (2u * e.seedCount + 2u * e.payloadCount) : 0u)
            << "Chunk " << c << "'s volume section is not where the layout says.";
        EXPECT_LE(e.dataOffset + e.chunkZ + 4u * e.chunkY, stream.size());
    }

    expectVoxelsMatch(densities, reconstructed, "Mixed batch, volumetric");
}

// ===========================================================================
// 5. THE DECODER AS A DENSITY SOURCE
//
// What the codec needs before a bake job can page density in through it rather
// than restamping it from the CSG registry: a decode that can land in an
// arbitrary page instead of at chunkIdx * 32768, and a written-down answer to
// "whose axes are these bytes in".
//
// Both are documented in docs/virtualVoxelPaging/design.md 3.3 as the concrete
// blockers. These are the tests that keep the answers true.
// ===========================================================================

namespace {

/// The codec's split of a linear voxel index: y-major, then X, then Z.
/// Mirrors mega_cellular_decoder_kernel_256's seed loading exactly.
struct CodecCoord { uint32_t x, y, z; };
CodecCoord codecOrder(uint32_t linear) {
    return { (linear / 32u) % 32u, linear / 1024u, linear % 32u };
}

/// The page pool's split of the same index: y-major, then Z, then X.
/// Mirrors getVoxelDensityLOD in svo_sampler.cuh.
CodecCoord poolOrder(uint32_t linear) {
    return { linear % 32u, linear / 1024u, (linear / 32u) % 32u };
}

uint32_t poolLinear(uint32_t x, uint32_t y, uint32_t z) { return y * 1024u + z * 32u + x; }

/// The seed section of a chunk: seedCount uint16 words at the chunk's dataOffset.
std::vector<uint16_t> readSeeds(const std::vector<uint8_t>& stream, uint32_t chunkIdx) {
    const compute::VoxelChunkTOCEntry& e = chunkTOC(stream, chunkIdx);
    const uint16_t* words = reinterpret_cast<const uint16_t*>(stream.data() + e.dataOffset);
    return std::vector<uint16_t>(words, words + e.seedCount);
}

} // namespace

class CodecAxisConvention : public VolumetricCodec {};

// THE TRAP, STATED AS AN ASSERTION.
//
// The encoder records a seed as the voxel's linear index in the buffer it was
// given. The decoder splits that index as (y, x, z). The pool splits the same
// index as (y, z, x). So one linear index names two different voxels depending
// on who is reading, and the two differ by a transposition of X and Z.
//
// This is invisible to every round-trip test in this file, because the CA's
// 6-neighbourhood is symmetric under that relabelling -- which is exactly what
// makes it dangerous. It surfaces only when somebody reads a bitstream
// coordinate as a world coordinate.
TEST_F(CodecAxisConvention, SeedIndicesAreCodecOrderNotPoolOrder) {
    // Deliberately asymmetric in X and Z, so a transpose cannot hide.
    constexpr uint32_t VX = 3, VY = 5, VZ = 7;
    const uint32_t linear = poolLinear(VX, VY, VZ);

    std::vector<uint8_t> densities(32768, 0);
    densities[linear] = 255;   // one isolated voxel: one shell component, one seed

    std::vector<uint8_t> stream;
    const std::vector<uint8_t> reconstructed = roundTrip(densities, 1, stream);

    // 1. The encoder emits linear buffer indices, not coordinates. This is the
    //    empirical half -- everything below is arithmetic on top of it.
    const std::vector<uint16_t> seeds = readSeeds(stream, 0);
    ASSERT_EQ(seeds.size(), 1u) << "One isolated voxel is exactly one shell component.";
    EXPECT_EQ(seeds[0], linear)
        << "A seed is the voxel's linear index in the buffer the encoder was handed.";

    // 2. The same index, read by each side, names a different voxel.
    const CodecCoord asCodec = codecOrder(seeds[0]);
    const CodecCoord asPool  = poolOrder(seeds[0]);

    EXPECT_EQ(asPool.x, VX);
    EXPECT_EQ(asPool.y, VY);
    EXPECT_EQ(asPool.z, VZ);

    EXPECT_EQ(asCodec.y, VY) << "Y is the one axis the two conventions agree on.";
    EXPECT_EQ(asCodec.x, VZ) << "The codec's X is the pool's Z.";
    EXPECT_EQ(asCodec.z, VX) << "The codec's Z is the pool's X.";
    EXPECT_NE(asCodec.x, asCodec.z) << "The fixture must stay asymmetric to prove anything.";

    // 3. And yet the round trip is byte-exact, which is why no other test here
    //    can catch this. Scattering into the page pool inherits the caveat.
    expectVoxelsMatch(densities, reconstructed, "Single voxel, axis convention");
}

class DecoderScatter : public VoxelCodecTestBase {
protected:
    compute::VoxelEncoder encoder;
    compute::VoxelDecoder decoder;
    CUdeviceptr d_densities = 0, d_pool = 0, d_pageIndices = 0;

    void TearDown() override {
        if (d_densities)   cuMemFree(d_densities);
        if (d_pool)        cuMemFree(d_pool);
        if (d_pageIndices) cuMemFree(d_pageIndices);
        VoxelCodecTestBase::TearDown();
    }
};

// The blocker from design.md 3.3.1. Without this a decode can only ever write a
// dense run starting at page zero, so it cannot target the pages a streamer
// actually allocated -- which are whatever the free list handed out, in no
// order and not contiguous.
//
// The permutation below is deliberately neither identity nor a rotation, and it
// leaves holes: a decode that ignored the indices, or that scattered by block
// rather than by chunk, lands somewhere this notices.
TEST_F(DecoderScatter, ChunksLandInTheirPagesAndNowhereElse) {
    constexpr uint32_t CHUNK_COUNT = 3;
    constexpr uint32_t POOL_PAGES  = 8;
    const uint32_t pages[CHUNK_COUNT] = { 5, 0, 2 };

    std::vector<uint8_t> densities(CHUNK_COUNT * 32768, 0);
    std::vector<uint16_t> unusedSeeds;
    std::vector<uint8_t> solid, terrain, disjoint;
    generateSolidChunk(solid, unusedSeeds);
    generateHeightmapChunk(0, 0, terrain, unusedSeeds);
    generateDisjointInteriorsChunk(disjoint, unusedSeeds);
    std::copy(solid.begin(),    solid.end(),    densities.begin());
    std::copy(terrain.begin(),  terrain.end(),  densities.begin() + 32768);
    std::copy(disjoint.begin(), disjoint.end(), densities.begin() + 65536);

    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    ASSERT_TRUE(decoder.initialize(cuda));

    d_densities = allocAndCopy(densities);
    ASSERT_TRUE(encoder.encodeVolumetric(d_densities, CHUNK_COUNT));

    // A pool bigger than the batch, poisoned with a value that is neither a
    // plausible density nor zero, so an untouched page is distinguishable from
    // one that was cleared and from one that was written with air.
    const size_t poolBytes = static_cast<size_t>(POOL_PAGES) * 32768;
    ASSERT_EQ(cuMemAlloc(&d_pool, poolBytes), CUDA_SUCCESS);
    ASSERT_EQ(cuMemsetD8(d_pool, 0xCD, poolBytes), CUDA_SUCCESS);

    // THE DESTINATION PAGES ARE ZEROED AND THE OTHERS ARE NOT, AND THAT
    // ASYMMETRY IS THE POINT.
    //
    // The decoder writes only the voxels it reconstructs. Air is not written --
    // it is *absence*, and the reconstruction is complete only against a page
    // that was already zero. So a caller must clear a page before decoding into
    // it, exactly as SvoManager's allocator already does with its zeroing
    // memsets. Poisoning the destination pages instead makes this test fail on
    // every air voxel, which is how the contract was found.
    for (uint32_t c = 0; c < CHUNK_COUNT; ++c) {
        ASSERT_EQ(cuMemsetD8(d_pool + static_cast<size_t>(pages[c]) * 32768, 0, 32768),
                  CUDA_SUCCESS);
    }

    ASSERT_EQ(cuMemAlloc(&d_pageIndices, sizeof(pages)), CUDA_SUCCESS);
    ASSERT_EQ(cuMemcpyHtoD(d_pageIndices, pages, sizeof(pages)), CUDA_SUCCESS);

    decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_pool, CHUNK_COUNT,
                             d_pageIndices, cuda->getMainStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    const std::vector<uint8_t> pool = downloadFromGpu(d_pool, poolBytes);

    // Every chunk in its own page, byte for byte.
    for (uint32_t c = 0; c < CHUNK_COUNT; ++c) {
        const std::vector<uint8_t> got(pool.begin() + pages[c] * 32768,
                                       pool.begin() + (pages[c] + 1) * 32768);
        const std::vector<uint8_t> want(densities.begin() + c * 32768,
                                        densities.begin() + (c + 1) * 32768);
        expectVoxelsMatch(want, got, "Chunk " + std::to_string(c) +
                                     " scattered to page " + std::to_string(pages[c]));
    }

    // ...and nothing outside them touched. This is the half that catches a
    // decode that wrote the right bytes to the right page AND a dense copy
    // somewhere else as well.
    for (uint32_t p = 0; p < POOL_PAGES; ++p) {
        if (p == pages[0] || p == pages[1] || p == pages[2]) continue;
        for (size_t i = 0; i < 32768; ++i) {
            ASSERT_EQ(pool[p * 32768 + i], 0xCD)
                << "Page " << p << " was written at byte " << i
                << ", but no chunk was addressed to it.";
        }
    }
}

// A bake job owns its streams, so both halves of the codec have to accept one.
// An encoder or decoder pinned to the stream it was initialised with serialises
// every job against the editor's own work -- invisibly, as a frame-time
// regression that no test fails on.
//
// What this proves: the binding is real (activeStream() reports what was passed)
// and the whole round trip is correct with ONLY the caller's stream ever
// synchronised. What it does not prove is the absence of a stray
// cuStreamSynchronize on the default stream inside the encode; the waterfall
// suite's "non-blocking asserted from the side" trick is what covers that shape,
// and it needs latency injection this path has no hook for yet.
TEST_F(DecoderScatter, EncodeAndDecodeRunOnACallerSuppliedStream) {
    constexpr uint32_t CHUNK_COUNT = 2;

    std::vector<uint8_t> densities(CHUNK_COUNT * 32768, 0);
    std::vector<uint16_t> unusedSeeds;
    std::vector<uint8_t> solid, terrain;
    generateSolidChunk(solid, unusedSeeds);
    generateHeightmapChunk(0, 0, terrain, unusedSeeds);
    std::copy(solid.begin(),   solid.end(),   densities.begin());
    std::copy(terrain.begin(), terrain.end(), densities.begin() + 32768);

    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    ASSERT_TRUE(decoder.initialize(cuda));

    // Non-blocking, exactly as the bake pipeline's streams are: it must not
    // order itself against the legacy default stream.
    CUstream jobStream = nullptr;
    ASSERT_EQ(cuStreamCreate(&jobStream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);

    EXPECT_EQ(encoder.activeStream(), decoder.defaultStream())
        << "Before an encode names a stream, both sides sit on the main stream.";

    d_densities = allocAndCopy(densities);
    ASSERT_TRUE(encoder.encodeVolumetric(d_densities, CHUNK_COUNT, jobStream));
    EXPECT_EQ(encoder.activeStream(), jobStream) << "The encode did not take the stream.";

    const size_t total = static_cast<size_t>(CHUNK_COUNT) * 32768;
    ASSERT_EQ(cuMemAlloc(&d_pool, total), CUDA_SUCCESS);
    ASSERT_EQ(cuMemsetD8Async(d_pool, 0, total, jobStream), CUDA_SUCCESS);

    decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_pool, CHUNK_COUNT, 0, jobStream);

    // Only the job's stream is waited on. The encode, the clear and the decode
    // are all ordered by being on it, which is the property the bake chain needs.
    ASSERT_EQ(cuStreamSynchronize(jobStream), CUDA_SUCCESS);

    expectVoxelsMatch(densities, downloadFromGpu(d_pool, total), "Round trip on a job stream");

    cuStreamDestroy(jobStream);
}

// The dense path is what the arena and the benchmarks use, and it has to keep
// working unchanged when the indices are omitted -- the parameter is an
// addition, not a migration.
TEST_F(DecoderScatter, NullPageIndicesKeepTheDenseLayout) {
    constexpr uint32_t CHUNK_COUNT = 2;

    std::vector<uint8_t> densities(CHUNK_COUNT * 32768, 0);
    std::vector<uint16_t> unusedSeeds;
    std::vector<uint8_t> solid, terrain;
    generateSolidChunk(solid, unusedSeeds);
    generateHeightmapChunk(0, 0, terrain, unusedSeeds);
    std::copy(solid.begin(),   solid.end(),   densities.begin());
    std::copy(terrain.begin(), terrain.end(), densities.begin() + 32768);

    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    ASSERT_TRUE(decoder.initialize(cuda));

    d_densities = allocAndCopy(densities);
    ASSERT_TRUE(encoder.encodeVolumetric(d_densities, CHUNK_COUNT));

    const size_t total = static_cast<size_t>(CHUNK_COUNT) * 32768;
    ASSERT_EQ(cuMemAlloc(&d_pool, total), CUDA_SUCCESS);
    ASSERT_EQ(cuMemsetD8(d_pool, 0, total), CUDA_SUCCESS);

    decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_pool, CHUNK_COUNT);
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    expectVoxelsMatch(densities, downloadFromGpu(d_pool, total), "Dense decode, no indices");
}

// ===========================================================================
// THE MACRO-BLOCK ROUND TRIP
//
// The unit mismatch this exists to close: the pager encodes what is DIRTY -- an
// arbitrary handful of chunks -- while the waterfall stores and moves whole
// 4x4x4 packets. Bridging them means one container that carries k <= 64 chunks
// and says which 64th each one is, which is the occupancy word in the header
// (voxelCodec.h).
//
// Everything either side of that word already had tests. What did not was the
// join: encode a sparse set, let the CONTAINER say where its chunks belong, and
// have the plan built from the container rather than from something the caller
// remembered. So this test deliberately never passes the slot list to the
// decode side by hand -- it reads it back out of the encoded bytes.
//
// The occupancy is chosen so container index and slot number disagree at every
// entry. A prefix-shaped mask makes them coincide, which is exactly the case
// that would hide a bug here.
// ===========================================================================
TEST_F(DecoderScatter, ASparseMacroBlockRoundTripsThroughItsOwnOccupancyWord) {
    constexpr uint32_t CHUNK_COUNT = 3;
    constexpr uint32_t POOL_PAGES  = 8;

    // Slots 3, 17 and 62 of a 64-slot macro-block.
    const uint64_t occupancy = (1ull << 3) | (1ull << 17) | (1ull << 62);
    ASSERT_EQ(compute::voxelOccupancyCount(occupancy), CHUNK_COUNT);

    std::vector<uint8_t> densities(CHUNK_COUNT * 32768, 0);
    std::vector<uint16_t> unusedSeeds;
    std::vector<uint8_t> solid, terrain, disjoint;
    generateSolidChunk(solid, unusedSeeds);
    generateHeightmapChunk(0, 0, terrain, unusedSeeds);
    generateDisjointInteriorsChunk(disjoint, unusedSeeds);
    std::copy(solid.begin(),    solid.end(),    densities.begin());
    std::copy(terrain.begin(),  terrain.end(),  densities.begin() + 32768);
    std::copy(disjoint.begin(), disjoint.end(), densities.begin() + 65536);

    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    ASSERT_TRUE(decoder.initialize(cuda));

    d_densities = allocAndCopy(densities);
    ASSERT_TRUE(encoder.encodeVolumetric(d_densities, CHUNK_COUNT,
                                         /*stream*/ nullptr, occupancy));

    // --- The container describes itself ----------------------------------
    const uint32_t streamBytes = encoder.getCompressedSizeBytes();
    ASSERT_GT(streamBytes, compute::kVoxelBitstreamHeaderSize);
    const std::vector<uint8_t> container =
        downloadFromGpu(encoder.getBitstreamBufferPtr(), streamBytes);

    const auto* header = reinterpret_cast<const compute::VoxelBitstreamHeader*>(container.data());
    EXPECT_EQ(header->chunkCount, CHUNK_COUNT);
    EXPECT_EQ(compute::packetOccupancy(*header), occupancy)
        << "the packer did not carry the occupancy through, so this container cannot be "
           "decoded back to the right pages by anyone who did not already know the answer";

    // --- ...and the plan is built FROM it, not from a remembered list -----
    //
    // pageForSlot is indexed by SLOT. The pages are deliberately out of order
    // and leave holes, so a plan that returned slot numbers, or the array
    // unpermuted, lands somewhere the pool comparison below notices.
    std::array<uint32_t, compute::streaming::kChunksPerPacket> pageForSlot{};
    pageForSlot.fill(compute::streaming::kNoPage);
    pageForSlot[3]  = 5;
    pageForSlot[17] = 0;   // page 0 is a real page and must not read as "no page"
    pageForSlot[62] = 2;

    std::vector<uint32_t> plan;
    ASSERT_EQ(compute::streaming::buildPacketDecodePlan(
                  compute::packetOccupancy(*header), container.data(), container.size(),
                  pageForSlot.data(), plan),
              compute::streaming::DecodePlanStatus::Ok);
    ASSERT_EQ(plan.size(), CHUNK_COUNT);
    EXPECT_EQ(plan[0], 5u);
    EXPECT_EQ(plan[1], 0u);
    EXPECT_EQ(plan[2], 2u);

    // --- Decode through the plan and check where everything landed --------
    const size_t poolBytes = static_cast<size_t>(POOL_PAGES) * 32768;
    ASSERT_EQ(cuMemAlloc(&d_pool, poolBytes), CUDA_SUCCESS);
    ASSERT_EQ(cuMemsetD8(d_pool, 0xCD, poolBytes), CUDA_SUCCESS);
    for (uint32_t page : plan) {
        ASSERT_EQ(cuMemsetD8(d_pool + static_cast<size_t>(page) * 32768, 0, 32768), CUDA_SUCCESS);
    }

    ASSERT_EQ(cuMemAlloc(&d_pageIndices, plan.size() * sizeof(uint32_t)), CUDA_SUCCESS);
    ASSERT_EQ(cuMemcpyHtoD(d_pageIndices, plan.data(), plan.size() * sizeof(uint32_t)),
              CUDA_SUCCESS);

    decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_pool, CHUNK_COUNT,
                             d_pageIndices, cuda->getMainStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    const std::vector<uint8_t> pool = downloadFromGpu(d_pool, poolBytes);

    for (uint32_t c = 0; c < CHUNK_COUNT; ++c) {
        const uint32_t page = plan[c];
        const std::vector<uint8_t> got(pool.begin() + page * 32768,
                                       pool.begin() + (page + 1) * 32768);
        const std::vector<uint8_t> want(densities.begin() + c * 32768,
                                        densities.begin() + (c + 1) * 32768);
        expectVoxelsMatch(want, got, "Macro-block chunk " + std::to_string(c) +
                                     " -> page " + std::to_string(page));
    }

    for (uint32_t p = 0; p < POOL_PAGES; ++p) {
        if (std::find(plan.begin(), plan.end(), p) != plan.end()) continue;
        for (size_t i = 0; i < 32768; ++i) {
            ASSERT_EQ(pool[p * 32768 + i], 0xCD)
                << "Page " << p << " was written at byte " << i
                << ", but no slot of the macro-block was addressed to it.";
        }
    }
}

// A batch encoded without an occupancy argument must still describe itself, or
// every caller that predates macro-blocks produces containers the streaming
// tiers cannot plan a decode for.
TEST_F(DecoderScatter, ADenseBatchStillDeclaresItsOwnOccupancy) {
    constexpr uint32_t CHUNK_COUNT = 2;

    std::vector<uint8_t> densities(CHUNK_COUNT * 32768, 0);
    std::vector<uint16_t> unusedSeeds;
    std::vector<uint8_t> solid, terrain;
    generateSolidChunk(solid, unusedSeeds);
    generateHeightmapChunk(0, 0, terrain, unusedSeeds);
    std::copy(solid.begin(),   solid.end(),   densities.begin());
    std::copy(terrain.begin(), terrain.end(), densities.begin() + 32768);

    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    d_densities = allocAndCopy(densities);
    ASSERT_TRUE(encoder.encodeVolumetric(d_densities, CHUNK_COUNT));

    const std::vector<uint8_t> container =
        downloadFromGpu(encoder.getBitstreamBufferPtr(), encoder.getCompressedSizeBytes());
    const auto* header = reinterpret_cast<const compute::VoxelBitstreamHeader*>(container.data());

    EXPECT_EQ(compute::packetOccupancy(*header), compute::denseVoxelOccupancy(CHUNK_COUNT))
        << "an occupancy of zero is a legal empty container, so leaving it unset is "
           "indistinguishable from declaring the container empty";
}

// ===========================================================================
// THE SPLICE, AGAINST THE REAL PACKER
//
// packetContainer's own suite is device-free and builds its blocks by hand, so
// it proves the arithmetic and NOT the one assumption underneath it: that a
// chunk's block is exactly 2*seeds + 2*payloads + 4*volumes bytes, laid out as
// seeds, masks, densities, volumes. That is a claim about what
// pack_bitstream_kernel_optimized writes, and only a test with a device in it
// can check it.
//
// So this one takes a container the GPU produced, takes it apart by slot, puts
// it back together in the OPPOSITE order, and decodes the result. If the block
// length is wrong by even a byte, the reassembled container's later chunks are
// shifted and the density comes back as garbage rather than as a length error.
//
// Reversing the order matters: reassembling in the original order would produce
// byte-identical output from an offset calculation that is consistently wrong.
// ===========================================================================
TEST_F(DecoderScatter, ContainersSplicedByTheHostStillDecodeOnTheDevice) {
    constexpr uint32_t CHUNK_COUNT = 3;

    std::vector<uint8_t> densities(CHUNK_COUNT * 32768, 0);
    std::vector<uint16_t> unusedSeeds;
    std::vector<uint8_t> solid, terrain, disjoint;
    generateSolidChunk(solid, unusedSeeds);              // volume records
    generateHeightmapChunk(0, 0, terrain, unusedSeeds);  // shell only
    generateDisjointInteriorsChunk(disjoint, unusedSeeds);
    std::copy(solid.begin(),    solid.end(),    densities.begin());
    std::copy(terrain.begin(),  terrain.end(),  densities.begin() + 32768);
    std::copy(disjoint.begin(), disjoint.end(), densities.begin() + 65536);

    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    ASSERT_TRUE(decoder.initialize(cuda));

    // Slots chosen so container index and slot number disagree everywhere.
    const uint64_t occupancy = (1ull << 6) | (1ull << 29) | (1ull << 55);
    const uint32_t slots[CHUNK_COUNT] = { 6, 29, 55 };

    d_densities = allocAndCopy(densities);
    ASSERT_TRUE(encoder.encodeVolumetric(d_densities, CHUNK_COUNT, nullptr, occupancy));

    const std::vector<uint8_t> original =
        downloadFromGpu(encoder.getBitstreamBufferPtr(), encoder.getCompressedSizeBytes());

    // --- Apart, one slot at a time ---------------------------------------
    std::vector<std::vector<uint8_t>> singles(CHUNK_COUNT);
    for (uint32_t c = 0; c < CHUNK_COUNT; ++c) {
        ASSERT_EQ(compute::streaming::extractChunk(original.data(), original.size(),
                                                   slots[c], singles[c]),
                  compute::streaming::ContainerStatus::Ok)
            << "slot " << slots[c];
        EXPECT_EQ(compute::streaming::containerOccupancy(singles[c].data(), singles[c].size()),
                  1ull << slots[c]);
    }

    // --- ...and back together, LAST FIRST --------------------------------
    std::vector<uint8_t> rebuilt;
    for (uint32_t i = 0; i < CHUNK_COUNT; ++i) {
        const std::vector<uint8_t>& one = singles[CHUNK_COUNT - 1 - i];
        std::vector<uint8_t> merged;
        ASSERT_EQ(compute::streaming::mergeContainers(rebuilt.data(), rebuilt.size(),
                                                      one.data(), one.size(), merged),
                  compute::streaming::ContainerStatus::Ok);
        rebuilt.swap(merged);
    }

    // The splice is deterministic and the packer emits in slot order, so a
    // container taken apart and put back together should be exactly what came
    // off the device. This is a stronger claim than "it decodes" and it is free.
    EXPECT_EQ(rebuilt, original)
        << "the reassembled container differs from the one the packer produced";

    // --- And it decodes, which is the claim that survives if the above is
    //     ever legitimately relaxed (a padding change, say) ----------------
    const size_t total = static_cast<size_t>(CHUNK_COUNT) * 32768;
    ASSERT_EQ(cuMemAlloc(&d_pool, total), CUDA_SUCCESS);
    ASSERT_EQ(cuMemsetD8(d_pool, 0, total), CUDA_SUCCESS);

    CUdeviceptr d_rebuilt = 0;
    ASSERT_EQ(cuMemAlloc(&d_rebuilt, rebuilt.size()), CUDA_SUCCESS);
    ASSERT_EQ(cuMemcpyHtoD(d_rebuilt, rebuilt.data(), rebuilt.size()), CUDA_SUCCESS);

    decoder.decodeBatchAsync(d_rebuilt, d_pool, CHUNK_COUNT);
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    expectVoxelsMatch(densities, downloadFromGpu(d_pool, total), "Spliced container");
    cuMemFree(d_rebuilt);
}

// An occupancy whose population disagrees with the batch is refused rather than
// written. A container that got past this would pair chunks with other chunks'
// pages on every decode -- real geometry in the wrong cells of the world, with
// nothing anywhere reporting a fault, and by then the bytes are on disk.
TEST_F(DecoderScatter, AnOccupancyThatDisagreesWithTheBatchIsRefused) {
    constexpr uint32_t CHUNK_COUNT = 2;

    std::vector<uint8_t> densities(CHUNK_COUNT * 32768, 0);
    std::vector<uint16_t> unusedSeeds;
    std::vector<uint8_t> solid;
    generateSolidChunk(solid, unusedSeeds);
    std::copy(solid.begin(), solid.end(), densities.begin());

    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    d_densities = allocAndCopy(densities);

    const uint64_t threeBits = (1ull << 0) | (1ull << 1) | (1ull << 2);
    EXPECT_FALSE(encoder.encodeVolumetric(d_densities, CHUNK_COUNT, nullptr, threeBits));

    // ...and the same mask with the right population is accepted, so the refusal
    // above is about the disagreement and not about sparse masks in general.
    const uint64_t twoBits = (1ull << 0) | (1ull << 2);
    EXPECT_TRUE(encoder.encodeVolumetric(d_densities, CHUNK_COUNT, nullptr, twoBits));
}
