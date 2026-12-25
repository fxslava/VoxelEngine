#include "support/test_utils.h"

#include "compute/svo/bitstreamArena.h"
#include "densityPagerFixture.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/tieredBitstreamStore.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <unordered_map>
#include <vector>

using namespace test_utils;
using namespace compute::svo;

namespace {
    std::vector<uint8_t> blobFor(uint32_t seed, size_t bytes) {
        std::vector<uint8_t> out(bytes);
        for (size_t i = 0; i < bytes; ++i) {
            out[i] = static_cast<uint8_t>((i * 31u + seed * 7u + (i >> 8)) & 0xFF);
        }
        return out;
    }

    void putWarm(BitstreamArena& l2, uint32_t macroIdx, const std::vector<uint8_t>& b) {
        l2.put(macroIdx, b.data(), b.size(), BitstreamClass::Warm);
    }

    void putDurable(BitstreamArena& l2, uint32_t macroIdx, const std::vector<uint8_t>& b) {
        l2.put(macroIdx, b.data(), b.size(), BitstreamClass::Durable);
    }

}

class BitstreamArenaTest : public ::testing::Test {
protected:
    BitstreamArena l2;

    void bringUp(size_t budgetBytes = 8u * 256u * 1024u, size_t segmentBytes = 256u * 1024u) {
        BitstreamArenaConfig cfg;
        cfg.budgetBytes  = budgetBytes;
        cfg.segmentBytes = segmentBytes;
        l2.initialize(cfg);
    }

    void TearDown() override { l2.shutdown(); }
};

TEST_F(BitstreamArenaTest, AStoredBitstreamComesBackByteForByte) {
    bringUp();

    const std::vector<uint8_t> blob = blobFor(1, 2700);
    putWarm(l2, 42, blob);

    ASSERT_TRUE(l2.has(42));
    const std::vector<uint8_t>* got = l2.get(42);
    ASSERT_NE(got, nullptr);
    EXPECT_EQ(*got, blob) << "the pooled copy is not the bytes that went in";

    EXPECT_EQ(l2.totalBytes(), blob.size())
        << "totalBytes must report PAYLOAD bytes -- the pager reports it as storedBytes "
           "and tests compare it against the encoder's own figure";
    EXPECT_TRUE(l2.validate());
}

TEST_F(BitstreamArenaTest, AMissIsAnAnswerAndNotAFailure) {
    bringUp();

    EXPECT_EQ(l2.get(7), nullptr);
    EXPECT_FALSE(l2.has(7));
    EXPECT_EQ(l2.stats().misses, 1u);
    EXPECT_EQ(l2.stats().hits, 0u);
    EXPECT_TRUE(l2.validate());
}

TEST_F(BitstreamArenaTest, EntriesSharePooledBlocksInsteadOfHeapAllocations) {
    bringUp();

    for (uint32_t i = 0; i < 64; ++i) putWarm(l2, i, blobFor(i, 2700));

    const BitstreamArenaStats s = l2.stats();
    EXPECT_EQ(s.entries, 64u);
    EXPECT_EQ(s.heldBytes, 64u * 4096u) << "every entry should be in the 4 KiB class";
    EXPECT_EQ(s.pooledBytes, 256u * 1024u)
        << "64 blocks of one class is ONE segment; more than that means the pool is "
           "allocating per entry";
    EXPECT_EQ(s.storedBytes, 64u * 2700u);
    ASSERT_TRUE(l2.validate());

    const size_t pooledBefore = s.pooledBytes;
    l2.clear();
    EXPECT_EQ(l2.stats().entries, 0u);
    EXPECT_EQ(l2.stats().pooledBytes, pooledBefore)
        << "clear() must keep the segments -- see its contract";

    for (uint32_t i = 100; i < 164; ++i) putWarm(l2, i, blobFor(i, 2700));
    EXPECT_EQ(l2.stats().pooledBytes, pooledBefore)
        << "the refill allocated new segments instead of reusing the freed blocks";
    EXPECT_TRUE(l2.validate());
}

TEST_F(BitstreamArenaTest, TheSizeClassesSpanTheCodecsWorstCase) {
    EXPECT_EQ(BitstreamArena::sizeClassFor(1), 0u);
    EXPECT_EQ(BitstreamArena::sizeClassFor(512), 0u);
    EXPECT_EQ(BitstreamArena::sizeClassFor(513), 1u);
    EXPECT_EQ(BitstreamArena::sizeClassFor(2700), 3u);
    EXPECT_EQ(BitstreamArena::blockBytesFor(3), 4096u);

    const size_t oneChunkWorstCase = 24 + 20 + 2u * 32768u;
    EXPECT_NE(BitstreamArena::sizeClassFor(oneChunkWorstCase), UINT32_MAX);

    const size_t worstCase = 24 + size_t(kPagesPerSector) * 20
                                + size_t(kPagesPerSector) * 2u * 32768u;
    const uint32_t top = BitstreamArena::sizeClassFor(worstCase);
    ASSERT_NE(top, UINT32_MAX)
        << "a sector that does not compress at all must still fit a class";
    EXPECT_EQ(top, kBitstreamSizeClasses - 1);
    EXPECT_GE(BitstreamArena::blockBytesFor(top), worstCase);

    EXPECT_EQ(BitstreamArena::blockBytesFor(0), kBitstreamMinBlockBytes);

    EXPECT_EQ(BitstreamArena::sizeClassFor(kBitstreamMaxBlockBytes + 1), UINT32_MAX);
    EXPECT_EQ(BitstreamArena::sizeClassFor(0), UINT32_MAX);
}

TEST_F(BitstreamArenaTest, WarmEntriesAreDroppedToStayInsideTheBudget) {
    bringUp( 2u * 256u * 1024u);

    for (uint32_t i = 0; i < 200; ++i) putWarm(l2, i, blobFor(i, 2700));

    const BitstreamArenaStats s = l2.stats();
    EXPECT_GT(s.warmEvictions, 0u) << "200 entries into a 128-block budget dropped nothing";
    EXPECT_EQ(s.budgetOverruns, 0u)
        << "warm bytes must never overrun the budget -- there was always something to drop";
    EXPECT_LE(s.pooledBytes, l2.config().budgetBytes);
    EXPECT_EQ(s.entries, 128u) << "the arena should be exactly full of blocks it can reuse";
    EXPECT_TRUE(l2.validate()) << "a block was leaked or handed out twice under pressure";

    EXPECT_FALSE(l2.has(0))   << "the coldest entry survived while newer ones were dropped";
    EXPECT_TRUE(l2.has(199))  << "the most recently banked chunk was dropped";
}

TEST_F(BitstreamArenaTest, ADurableEntryIsNeverDroppedToMakeRoom) {
    bringUp( 256u * 1024u);

    for (uint32_t i = 0; i < 200; ++i) putDurable(l2, i, blobFor(i, 2700));

    const BitstreamArenaStats s = l2.stats();
    EXPECT_EQ(s.entries, 200u) << "a durable entry was dropped -- that is destroyed user work";
    EXPECT_EQ(s.warmEvictions, 0u);
    EXPECT_GT(s.budgetOverruns, 0u)
        << "the budget was honoured by losing data instead of being reported as exceeded";
    EXPECT_GT(s.pooledBytes, l2.config().budgetBytes)
        << "...and the pool must actually have grown past it";

    for (uint32_t i = 0; i < 200; ++i) {
        ASSERT_TRUE(l2.has(i)) << "durable chunk " << i << " was forgotten";
        const std::vector<uint8_t>* got = l2.get(i);
        ASSERT_NE(got, nullptr);
        ASSERT_EQ(*got, blobFor(i, 2700)) << "durable chunk " << i << " came back wrong";
    }
    EXPECT_TRUE(l2.validate());
}

TEST_F(BitstreamArenaTest, WarmBytesAreSpentBeforeDurableOnesUnderPressure) {
    bringUp( 256u * 1024u);

    putDurable(l2, 1000, blobFor(1000, 2700));
    putDurable(l2, 1001, blobFor(1001, 2700));
    for (uint32_t i = 0; i < 120; ++i) putWarm(l2, i, blobFor(i, 2700));

    EXPECT_TRUE(l2.has(1000)) << "a durable entry was evicted while warm ones remained";
    EXPECT_TRUE(l2.has(1001));
    EXPECT_GT(l2.stats().warmEvictions, 0u);
    EXPECT_EQ(l2.stats().durableEntries, 2u);
    EXPECT_EQ(*l2.get(1000), blobFor(1000, 2700));
    EXPECT_TRUE(l2.validate());
}

TEST_F(BitstreamArenaTest, AReadRefreshesHeatSoTheCacheKeepsWhatIsBeingUsed) {
    bringUp( 256u * 1024u);

    for (uint32_t i = 0; i < 64; ++i) putWarm(l2, i, blobFor(i, 2700));
    ASSERT_EQ(l2.stats().entries, 64u);

    ASSERT_NE(l2.get(0), nullptr);

    putWarm(l2, 500, blobFor(500, 2700));

    EXPECT_TRUE(l2.has(0)) << "the entry a fault-in had just used was dropped anyway";
    EXPECT_FALSE(l2.has(1)) << "...and the new coldest was not the victim";
    EXPECT_TRUE(l2.validate());
}

TEST_F(BitstreamArenaTest, ProbingDoesNotDisturbTheEvictionOrder) {
    bringUp( 256u * 1024u);

    for (uint32_t i = 0; i < 64; ++i) putWarm(l2, i, blobFor(i, 2700));
    for (uint32_t i = 0; i < 64; ++i) EXPECT_TRUE(l2.has(i));

    putWarm(l2, 500, blobFor(500, 2700));
    EXPECT_FALSE(l2.has(0)) << "has() moved the eviction order -- the victim changed";
    EXPECT_TRUE(l2.validate());
}

TEST_F(BitstreamArenaTest, ReplacingAnEntryReleasesItsOldBlock) {
    bringUp();

    putWarm(l2, 5, blobFor(5, 600));
    const size_t pooledAfterFirst = l2.stats().pooledBytes;
    ASSERT_EQ(l2.stats().heldBytes, 1024u);

    const std::vector<uint8_t> bigger = blobFor(9, 9000);
    putWarm(l2, 5, bigger);

    EXPECT_EQ(l2.stats().entries, 1u) << "the replacement became a second entry";
    EXPECT_EQ(l2.stats().replacements, 1u);
    EXPECT_EQ(l2.stats().heldBytes, 16u * 1024u) << "still charged for the old block";
    EXPECT_EQ(l2.stats().storedBytes, bigger.size());
    EXPECT_EQ(*l2.get(5), bigger);
    EXPECT_GE(l2.stats().pooledBytes, pooledAfterFirst);
    EXPECT_TRUE(l2.validate()) << "the old block is in neither an entry nor a free list";
}

TEST_F(BitstreamArenaTest, ThePlainPutIsDurableBecauseThatIsTheSafeDefault) {
    bringUp();

    const std::vector<uint8_t> blob = blobFor(3, 2700);
    IBitstreamStore& asSeam = l2;
    asSeam.put(3, blob.data(), blob.size());

    BitstreamClass cls = BitstreamClass::Warm;
    ASSERT_TRUE(l2.classOf(3, cls));
    EXPECT_EQ(cls, BitstreamClass::Durable)
        << "an unclassified put became forgettable -- silently, and for save-format bytes";
    EXPECT_EQ(l2.stats().durableEntries, 1u);
}

TEST_F(BitstreamArenaTest, AnOversizeContainerIsRefusedRatherThanTruncated) {
    bringUp();

    const std::vector<uint8_t> absurd = blobFor(1, kBitstreamMaxBlockBytes + 1);
    putWarm(l2, 11, absurd);

    EXPECT_FALSE(l2.has(11));
    EXPECT_EQ(l2.stats().oversizeRejects, 1u);
    EXPECT_EQ(l2.stats().entries, 0u);
    EXPECT_TRUE(l2.validate());
}

class TieredBitstreamStoreTest : public ::testing::Test {
protected:
    HostBitstreamStore durable;
    BitstreamArena     warm;
    TieredBitstreamStore tiered;

    void SetUp() override {
        BitstreamArenaConfig cfg;
        cfg.budgetBytes = 256u * 1024u;
        warm.initialize(cfg);
        ASSERT_TRUE(tiered.initialize(&durable, &warm));
    }

    void TearDown() override {
        tiered.shutdown();
        warm.shutdown();
    }
};

TEST_F(TieredBitstreamStoreTest, EachClassGoesToItsOwnTier) {
    const std::vector<uint8_t> sculpted = blobFor(1, 2700);
    const std::vector<uint8_t> banked   = blobFor(2, 2700);

    tiered.put(10, sculpted.data(), sculpted.size(), BitstreamClass::Durable);
    tiered.put(20, banked.data(),   banked.size(),   BitstreamClass::Warm);

    EXPECT_TRUE(durable.has(10)) << "a brush stroke did not reach the save tier";
    EXPECT_FALSE(warm.has(10))   << "...and it must not be in the forgettable one";
    EXPECT_TRUE(warm.has(20))    << "banked density did not reach the cache";
    EXPECT_FALSE(durable.has(20))
        << "reproducible density reached the SAVE -- the file now grows with how far the "
           "user flew, which is exactly what the source tagging prevents";

    EXPECT_EQ(*tiered.get(10), sculpted);
    EXPECT_EQ(*tiered.get(20), banked);
    EXPECT_EQ(tiered.totalBytes(), sculpted.size() + banked.size());
    EXPECT_EQ(tiered.stats().durablePuts, 1u);
    EXPECT_EQ(tiered.stats().warmPuts, 1u);
}

TEST_F(TieredBitstreamStoreTest, WarmPressureNeverTouchesTheSaveTier) {
    const std::vector<uint8_t> sculpted = blobFor(1, 2700);
    tiered.put(10, sculpted.data(), sculpted.size(), BitstreamClass::Durable);

    for (uint32_t i = 100; i < 400; ++i) {
        const std::vector<uint8_t> filler = blobFor(i, 2700);
        tiered.put(i, filler.data(), filler.size(), BitstreamClass::Warm);
    }
    ASSERT_GT(warm.stats().warmEvictions, 0u) << "the cache was never under pressure";

    EXPECT_TRUE(durable.has(10)) << "300 cache fills evicted a brush stroke";
    EXPECT_EQ(*tiered.get(10), sculpted);
    EXPECT_EQ(warm.stats().budgetOverruns, 0u)
        << "the cache overran its budget, which means durable bytes are in it";
    EXPECT_TRUE(warm.validate());
}

TEST_F(TieredBitstreamStoreTest, ASculptedChunkSupersedesItsBankedCopy) {
    const std::vector<uint8_t> beforeEdit = blobFor(1, 2700);
    const std::vector<uint8_t> afterEdit  = blobFor(99, 3100);

    tiered.put(7, beforeEdit.data(), beforeEdit.size(), BitstreamClass::Warm);
    ASSERT_TRUE(warm.has(7));

    tiered.put(7, afterEdit.data(), afterEdit.size(), BitstreamClass::Durable);

    EXPECT_FALSE(warm.has(7))
        << "the pre-edit container is still in the cache, holding budget and one read-order "
           "change away from being handed back instead of the stroke";
    EXPECT_EQ(tiered.stats().supersededWarm, 1u);
    EXPECT_TRUE(durable.has(7));

    ASSERT_NE(tiered.get(7), nullptr);
    EXPECT_EQ(*tiered.get(7), afterEdit) << "the fault-in got the density from before the edit";
    EXPECT_TRUE(warm.validate());
}

TEST_F(TieredBitstreamStoreTest, TheDurableTierIsReadFirst) {
    const std::vector<uint8_t> stale = blobFor(1, 2700);
    const std::vector<uint8_t> real  = blobFor(2, 2700);

    warm.put(5, stale.data(), stale.size(), BitstreamClass::Warm);
    durable.put(5, real.data(), real.size());

    ASSERT_TRUE(warm.has(5));
    ASSERT_TRUE(durable.has(5));

    EXPECT_EQ(*tiered.get(5), real) << "the warm copy outranked the save";
    EXPECT_EQ(tiered.stats().durableHits, 1u);
    EXPECT_EQ(tiered.stats().warmHits, 0u);
}

TEST_F(TieredBitstreamStoreTest, AMissInOneTierStillFindsTheOther) {
    const std::vector<uint8_t> banked = blobFor(3, 2700);
    tiered.put(30, banked.data(), banked.size(), BitstreamClass::Warm);

    ASSERT_FALSE(durable.has(30));
    EXPECT_EQ(*tiered.get(30), banked) << "a warm-only chunk was reported absent";
    EXPECT_EQ(tiered.stats().warmHits, 1u);

    EXPECT_EQ(tiered.get(31), nullptr) << "a chunk in neither tier must read as absent";
    EXPECT_EQ(tiered.stats().misses, 1u);
    EXPECT_EQ(tiered.stats().dropped, 0u);
}

TEST_F(TieredBitstreamStoreTest, WithNoWarmTierBankedBytesAreKeptRatherThanDropped) {
    TieredBitstreamStore durableOnly;
    ASSERT_TRUE(durableOnly.initialize(&durable, nullptr));

    const std::vector<uint8_t> banked = blobFor(4, 2700);
    durableOnly.put(40, banked.data(), banked.size(), BitstreamClass::Warm);

    EXPECT_TRUE(durable.has(40));
    EXPECT_EQ(durableOnly.stats().dropped, 0u);
    EXPECT_EQ(*durableOnly.get(40), banked);
    durableOnly.shutdown();
}

TEST_F(TieredBitstreamStoreTest, AStoreWithNoTiersAtAllIsRefused) {
    TieredBitstreamStore empty;
    EXPECT_FALSE(empty.initialize(nullptr, nullptr))
        << "every put would be dropped, and for a sculpted chunk that is lost work";
    EXPECT_FALSE(empty.isReady());
}

namespace {
    SvoWorldConfig tinyWorld() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { 128.0f, 128.0f, 128.0f };
        cfg.gridX = 4; cfg.gridY = 4; cfg.gridZ = 4;
        return cfg;
    }

    std::vector<uint8_t> patternedChunk(uint32_t seed) {
        std::vector<uint8_t> d(SVO_PAGE_VOXELS, 0);
        for (uint32_t y = 0; y < 32; ++y) {
            for (uint32_t z = 0; z < 32; ++z) {
                for (uint32_t x = 0; x < 32; ++x) {
                    const int dx = int(x) - int(8 + (seed % 5));
                    const int dy = int(y) - int(16);
                    const int dz = int(z) - int(20 - (seed % 7));
                    const bool solid = (dx * dx + dy * dy + dz * dz) < 90;
                    d[y * 1024 + z * 32 + x] = solid ? uint8_t(200 + (seed % 50)) : uint8_t(0);
                }
            }
        }
        return d;
    }

}

class ForcedEvictionTest : public VoxelCodecTestBase {
protected:
    SvoManager     svo;
    FixtureDensityPager pager;
    BitstreamArena l2;
    CUstream       stream = nullptr;

    CascadeSectorSpace   space;
    SectorBitstreamStore sectors;

    std::vector<uint32_t> regenerated;

    std::unordered_map<uint32_t, std::vector<uint8_t>> regenBytes;

    bool poisoned = false;

    static uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) {
        return uint32_t(cy) * 4 * 4 + uint32_t(cz) * 4 + uint32_t(cx);
    }

    static std::vector<uint8_t> proceduralFor(uint32_t macro) { return patternedChunk(100u + macro); }

    static std::vector<uint8_t> poisonBytes() {
        return std::vector<uint8_t>(SVO_PAGE_VOXELS, uint8_t(0x5A));
    }

    // `slots` used to be LOD0's per-cascade ceiling. With the ceilings gone, the only
    // thing that can exert page pressure is the size of the one pool.
    void bringUp(uint32_t slots = 2, size_t l2Budget = 8u * 256u * 1024u,
                 uint32_t prefetch = 1) {
        SvoWorldConfig world = tinyWorld();
        world.coarseReservePages = 0;

        ASSERT_TRUE(svo.initialize(cuda, slots, world));
        ASSERT_EQ(svo.unifiedPool()->pageCount(), slots)
            << "the pool is not the size this test asked for, so it exerts no pressure";

        BitstreamArenaConfig l2cfg;
        l2cfg.budgetBytes = l2Budget;
        l2.initialize(l2cfg);

        ASSERT_TRUE(space.initialize(4, 4, 4));
        ASSERT_TRUE(sectors.initialize(&l2, &space));

        DensityArenaConfig cfg;
        cfg.slotCount = slots;
        cfg.sectorPrefetchPages = prefetch;
        ASSERT_TRUE(pager.initialize(cuda, &svo, cfg, &l2));

        pager.setSectorStore(&sectors, &space);

        stream = cuda->getMainStream();
        installRegenerator();
    }

    void TearDown() override {
        pager.destroy();
        sectors.shutdown();
        l2.shutdown();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    void bankVoxelizedSector(const std::vector<std::array<int32_t, 3>>& chunks) {
        ASSERT_FALSE(chunks.empty());

        std::vector<std::pair<uint32_t, uint32_t>> bySlot;
        uint32_t sectorIndex = kInvalidSector;

        for (const std::array<int32_t, 3>& c : chunks) {
            const uint32_t macro = macroOf(c[0], c[1], c[2]);
            const uint32_t slot  = pager.arena().slotOf(macro);
            ASSERT_NE(slot, kInvalidSlot)
                << "chunk (" << c[0] << "," << c[1] << "," << c[2] << ") is not resident, so "
                   "there is no page to encode from";

            const uint32_t bit = space.slotFor(0, macro);
            if (sectorIndex == kInvalidSector) sectorIndex = space.cascade(0)->sectorOf(macro);
            ASSERT_EQ(space.cascade(0)->sectorOf(macro), sectorIndex)
                << "one encode covers one sector; these chunks are not in the same one";

            bySlot.emplace_back(bit, pager.pageForSlot(slot));
        }

        std::sort(bySlot.begin(), bySlot.end());

        SectorEncodeRequest request;
        request.poolBase    = svo.getVoxelPool(0);
        request.lod         = 0;
        request.sectorIndex = sectorIndex;
        request.cls         = BitstreamClass::Voxelized;

        for (const auto& entry : bySlot) {
            request.pageIndices.push_back(entry.second);
            request.occupancy |= (1ull << entry.first);
        }

        ASSERT_TRUE(pager.encodeSectorNow(request, stream));
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    bool sectorHolds(int32_t cx, int32_t cy, int32_t cz) const {
        return sectors.hasPage(0, macroOf(cx, cy, cz));
    }

    void installRegenerator() {
        pager.setRegenerator([this](int32_t cx, int32_t cy, int32_t cz,
                                    uint32_t pageIndex, CUstream s) {
            const uint32_t macro = macroOf(cx, cy, cz);
            regenerated.push_back(macro);

            std::vector<uint8_t>& bytes = regenBytes[macro];
            bytes = poisoned ? poisonBytes() : proceduralFor(macro);

            const CUdeviceptr dst = svo.getVoxelPool(0) + size_t(pageIndex) * SVO_PAGE_VOXELS;
            EXPECT_EQ(cuMemcpyHtoDAsync(dst, bytes.data(), bytes.size(), s), CUDA_SUCCESS);
            return true;
        });
    }

    void poison() { poisoned = true; }

    ResidencyStatus fault(int32_t cx, int32_t cy, int32_t cz, uint32_t& outPage) {
        const ResidencyStatus st = pager.makeResident(cx, cy, cz, outPage, stream);
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        return st;
    }

    std::vector<uint8_t> readPage(uint32_t page) {
        std::vector<uint8_t> out(SVO_PAGE_VOXELS);
        cuMemcpyDtoH(out.data(), svo.getVoxelPool(0) + size_t(page) * SVO_PAGE_VOXELS,
                     SVO_PAGE_VOXELS);
        return out;
    }

    uint32_t pageTableEntry(int32_t cx, int32_t cy, int32_t cz) const {
        return svo.getHostPageTable()[macroOf(cx, cy, cz)];
    }

    void forceOutChunkZero() {
        uint32_t page = UINT32_MAX;
        ASSERT_NE(fault(1, 0, 0, page), ResidencyStatus::ArenaFull);
        ASSERT_NE(fault(2, 0, 0, page), ResidencyStatus::ArenaFull);
        ASSERT_FALSE(pager.arena().isResident(0))
            << "the arena did not evict chunk 0 -- the pressure this test rests on was absent";
    }
};

TEST_F(ForcedEvictionTest, AVoxelizedChunkRoundTripsThroughL2ByteForByte) {
    bringUp();

    uint32_t first = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, first), ResidencyStatus::Regenerated);
    ASSERT_EQ(regenerated.size(), 1u);
    const std::vector<uint8_t> original = readPage(first);
    ASSERT_EQ(original, proceduralFor(0)) << "the fixture's own CSG did not land";

    bankVoxelizedSector({{0, 0, 0}});

    ASSERT_GT(pager.seedStats().sectorEncodes, 0u) << "the chunk was never banked";
    ASSERT_TRUE(sectorHolds(0, 0, 0)) << "...and nothing reached the L2 sector tier";
    EXPECT_TRUE(sectors.validate());

    EXPECT_EQ(sectors.occupancyOf(0, 0) & 1ull, 1ull) << "slot 0 of sector 0 is not set";
    EXPECT_TRUE(isSectorKey(makeSectorKey(0, 0)));
    EXPECT_FALSE(isSectorKey(0u)) << "macro index 0 reads as a sector key";
    EXPECT_FALSE(l2.has(0)) << "the bytes were filed under a CHUNK key, not a sector key";

    BitstreamClass cls = BitstreamClass::Warm;
    ASSERT_TRUE(l2.classOf(makeSectorKey(0, 0), cls));
    EXPECT_EQ(cls, BitstreamClass::Voxelized)
        << "voxelized bytes were filed as forgettable -- nothing can rebuild them";

    EXPECT_LT(l2.totalBytes(), size_t(SVO_PAGE_VOXELS))
        << "the 'compressed' container is no smaller than the raw page";
    EXPECT_EQ(pager.seedStats().sectorChunks, 1u);
    EXPECT_GT(l2.totalBytes(), 0u);
    EXPECT_TRUE(l2.validate());

    std::cout << "[  L2      ] sector 0 (1 chunk): " << SVO_PAGE_VOXELS << " B of density -> "
              << l2.totalBytes() << " B container ("
              << (100.0 * double(l2.totalBytes()) / double(SVO_PAGE_VOXELS))
              << "%), occupying a " << l2.stats().heldBytes << " B block\n";

    forceOutChunkZero();

    EXPECT_EQ(pageTableEntry(0, 0, 0), SVO_PAGE_L2_AVAILABLE)
        << "evicted density must be marked AWAY, not absent -- EMPTY tells every later "
           "pass there was never anything there and nothing ever asks for it back. These "
           "bytes reached L2 on the way out, so the entry says so rather than the weaker "
           "COMPRESSED: the next fault decodes them instead of hunting for them.";
    EXPECT_GT(pager.stats().evictions, 0u);
    EXPECT_TRUE(sectorHolds(0, 0, 0))
        << "the eviction dropped the bytes it was supposed to be keeping";

    poison();
    const size_t regensBefore = regenerated.size();
    const uint64_t decodesBefore = pager.stats().decodes;

    uint32_t back = UINT32_MAX;
    const ResidencyStatus st = fault(0, 0, 0, back);

    EXPECT_EQ(st, ResidencyStatus::Decoded) << "status: " << toString(st);
    EXPECT_EQ(regenerated.size(), regensBefore)
        << "the CSG kernel ran -- the recovery path did not bypass it";
    EXPECT_EQ(pager.stats().decodes, decodesBefore + 1u);
    EXPECT_TRUE(svoPageIsResident(pageTableEntry(0, 0, 0)));
    EXPECT_EQ(pageTableEntry(0, 0, 0), back);

    expectVoxelsMatch(original, readPage(back),
                      "Chunk 0 after L1 -> compress -> L2 -> evict -> decompress -> L1");
    EXPECT_NE(readPage(back), poisonBytes())
        << "the page holds the poison, so this came from the CSG path after all";
}

TEST_F(ForcedEvictionTest, AProceduralChunkIsDiscardedAndRebuiltInstead) {
    bringUp();

    uint32_t first = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, first), ResidencyStatus::Regenerated);
    const std::vector<uint8_t> original = readPage(first);

    EXPECT_EQ(pager.seedStats().sectorEncodes, 0u)
        << "the encoder ran on density the scene already describes exactly. §0.12.10 "
           "measured that returning 0.09%";
    EXPECT_EQ(pager.seedStats().encodes, 0u);
    EXPECT_FALSE(sectorHolds(0, 0, 0));

    forceOutChunkZero();

    poison();
    uint32_t back = UINT32_MAX;
    const ResidencyStatus st = fault(0, 0, 0, back);

    EXPECT_EQ(st, ResidencyStatus::Regenerated) << "status: " << toString(st);
    EXPECT_EQ(readPage(back), poisonBytes())
        << "the poison did not land, so the round-trip test's proof is vacuous";
    EXPECT_NE(readPage(back), original);
}

TEST_F(ForcedEvictionTest, ALostSectorFallsBackToTheCsgPathRatherThanToAir) {
    bringUp();

    uint32_t first = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, first), ResidencyStatus::Regenerated);
    bankVoxelizedSector({{0, 0, 0}});
    ASSERT_TRUE(sectorHolds(0, 0, 0));

    forceOutChunkZero();

    ASSERT_TRUE(sectors.erasePage(0, 0));
    ASSERT_FALSE(sectorHolds(0, 0, 0));

    const size_t regensBefore = regenerated.size();
    uint32_t back = UINT32_MAX;
    const ResidencyStatus st = fault(0, 0, 0, back);

    EXPECT_EQ(st, ResidencyStatus::Regenerated) << "status: " << toString(st);
    EXPECT_EQ(regenerated.size(), regensBefore + 1u);
    EXPECT_EQ(readPage(back), proceduralFor(0))
        << "a lost sector left the world holding the wrong density";
}

TEST_F(ForcedEvictionTest, OneEncodeCarriesAWholeSectorRatherThanOneChunk) {
    bringUp( 8,  8u * 256u * 1024u,  1);

    std::vector<std::array<int32_t, 3>> banked;
    for (int32_t x = 0; x < 4; ++x) {
        for (int32_t z = 0; z < 2; ++z) {
            uint32_t page = UINT32_MAX;
            ASSERT_NE(fault(x, 0, z, page), ResidencyStatus::ArenaFull);
            banked.push_back({x, 0, z});
        }
    }

    bankVoxelizedSector(banked);

    ASSERT_EQ(pager.seedStats().sectorEncodes, 1u)
        << "eight chunks of ONE sector took " << pager.seedStats().sectorEncodes
        << " encodes. At one encode a tick that is the shift-21 behaviour §0.12.10 "
           "measured losing to eviction by 100x";
    EXPECT_EQ(pager.seedStats().sectorChunks, 8u);

    EXPECT_EQ(l2.stats().entries, 1u);
    for (int32_t x = 0; x < 4; ++x) {
        for (int32_t z = 0; z < 2; ++z) {
            EXPECT_TRUE(sectorHolds(x, 0, z)) << "chunk (" << x << ",0," << z << ") is missing";
        }
    }
    EXPECT_TRUE(sectors.validate());

    std::cout << "[  L2      ] one encode carried " << pager.seedStats().sectorChunks
              << " chunks into " << l2.totalBytes() << " B ("
              << (l2.totalBytes() / double(pager.seedStats().sectorChunks))
              << " B/chunk against " << SVO_PAGE_VOXELS << " B raw)\n";
}

TEST_F(ForcedEvictionTest, AFullCacheDropsTheSiblingsItWasNotAskedFor) {
    bringUp( 8,  8u * 256u * 1024u,  kPagesPerSector);

    std::vector<std::vector<uint8_t>> originals;
    std::vector<std::array<int32_t, 3>> banked;
    for (int32_t x = 0; x < 4; ++x) {
        uint32_t page = UINT32_MAX;
        ASSERT_NE(fault(x, 0, 0, page), ResidencyStatus::ArenaFull);
        banked.push_back({x, 0, 0});
        originals.push_back(readPage(page));
    }
    bankVoxelizedSector(banked);
    ASSERT_EQ(pager.seedStats().sectorEncodes, 1u);

    for (int32_t y = 1; y <= 2; ++y) {
        for (int32_t x = 0; x < 4; ++x) {
            uint32_t page = UINT32_MAX;
            ASSERT_NE(fault(x, y, 0, page), ResidencyStatus::ArenaFull);
        }
    }
    for (int32_t x = 0; x < 4; ++x) {
        ASSERT_FALSE(pager.arena().isResident(macroOf(x, 0, 0)))
            << "chunk (" << x << ",0,0) was not evicted; the pressure this rests on was absent";
    }

    poison();
    const uint64_t faultsBefore = pager.stats().sectorFaultIns;

    uint32_t back = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, back), ResidencyStatus::Decoded);

    EXPECT_EQ(pager.stats().sectorFaultIns, faultsBefore + 1u);

    EXPECT_EQ(pager.stats().sectorPrefetched, 1u)
        << "a full cache accepted siblings nobody asked for, which is what made a "
           "fault-in able to overwrite its own density";

    for (int32_t x = 1; x < 4; ++x) {
        const uint32_t sibling = macroOf(x, 0, 0);
        if (!pager.arena().isResident(sibling)) continue;

        const uint32_t page = pager.pageForSlot(pager.arena().slotOf(sibling));
        expectVoxelsMatch(originals[size_t(x)], readPage(page),
                          "a sibling unpacked by the sector fault-in");
    }
    expectVoxelsMatch(originals[0], readPage(back), "the chunk the fault-in was for");
}

TEST_F(ForcedEvictionTest, ASculptedChunkGoesToTheSaveAndNotToTheSectorTier) {
    bringUp( 3,  256u * 1024u);

    uint32_t p0 = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, p0), ResidencyStatus::Regenerated);
    bankVoxelizedSector({{0, 0, 0}});

    uint32_t p1 = UINT32_MAX;
    ASSERT_NE(fault(1, 0, 0, p1), ResidencyStatus::ArenaFull);
    const std::vector<uint8_t> sculpted = patternedChunk(7);
    ASSERT_EQ(cuMemcpyHtoDAsync(svo.getVoxelPool(0) + size_t(p1) * SVO_PAGE_VOXELS,
                                sculpted.data(), sculpted.size(), stream), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    ASSERT_TRUE(pager.writeDurableChunk(1, 0, 0, p1, stream));
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_EQ(pager.seedStats().encodes, 2u) << "both chunks should have been encoded";

    BitstreamClass cls = BitstreamClass::Warm;
    ASSERT_TRUE(l2.classOf(makeSectorKey(0, 0), cls));
    EXPECT_EQ(cls, BitstreamClass::Voxelized);
    EXPECT_TRUE(sectorHolds(0, 0, 0));

    ASSERT_TRUE(l2.classOf(macroOf(1, 0, 0), cls));
    EXPECT_EQ(cls, BitstreamClass::Durable)
        << "a brush stroke was filed in the sector cache rather than the save";
    EXPECT_FALSE(sectorHolds(1, 0, 0))
        << "the stroke's chunk is still in the sector tier holding pre-stroke density";

    for (uint32_t i = 500; i < 800; ++i) {
        const std::vector<uint8_t> filler = blobFor(i, 2700);
        l2.put(i, filler.data(), filler.size(), BitstreamClass::Warm);
    }
    ASSERT_GT(l2.stats().warmEvictions, 0u) << "the store was never actually under pressure";
    ASSERT_TRUE(l2.has(macroOf(1, 0, 0))) << "the sculpted chunk was evicted from L2";
    ASSERT_TRUE(sectorHolds(0, 0, 0)) << "the voxelized sector was evicted from L2";

    poison();
    uint32_t page = UINT32_MAX;

    ASSERT_NE(fault(2, 0, 0, page), ResidencyStatus::ArenaFull);
    ASSERT_NE(fault(3, 0, 0, page), ResidencyStatus::ArenaFull);
    ASSERT_NE(fault(0, 1, 0, page), ResidencyStatus::ArenaFull);
    ASSERT_FALSE(pager.arena().isResident(macroOf(1, 0, 0)));

    uint32_t back = UINT32_MAX;
    const ResidencyStatus st = fault(1, 0, 0, back);
    EXPECT_EQ(st, ResidencyStatus::Decoded) << "status: " << toString(st);
    expectVoxelsMatch(sculpted, readPage(back), "the sculpted chunk after L2 pressure");
}

TEST_F(ForcedEvictionTest, LiveCsgDensityNeverEntersTheSave) {
    bringUp();

    uint32_t p0 = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, p0), ResidencyStatus::Regenerated);
    uint32_t p1 = UINT32_MAX;
    ASSERT_EQ(fault(1, 0, 0, p1), ResidencyStatus::Regenerated);

    forceOutChunkZero();

    EXPECT_EQ(pager.seedStats().encodes, 0u)
        << "reproducible density reached the save. Nothing writes on the way out any more -- "
           "an eviction is a pure drop, so a byte in the store had to be put there on purpose";
    EXPECT_EQ(l2.stats().durableEntries, 0u)
        << "the save path filed reproducible density as durable";
    EXPECT_EQ(l2.stats().entries, 0u);
}


// ===========================================================================
// RISK P5: the pagers used to bypass GpuBitstreamCache entirely.
//
// SectorDecoder has read its input from a VRAM-resident container since the ring was
// written, and VoxelLayerCache wired it up -- but DensityPager and CoarsePager never did.
// Every fault therefore re-uploaded a whole container through the decoder's pinned staging
// ring, and a sector faulted one page at a time paid that once per page.
//
// The two things worth asserting are opposites: the second fault must upload NOTHING, and
// a container whose bytes have changed must upload AGAIN.
// ===========================================================================
class PagerBitstreamCacheTest : public ForcedEvictionTest {
protected:
    GpuBitstreamCache ring;

    void attachRing(size_t bytes = 4ull * 1024 * 1024) {
        GpuBitstreamCacheConfig cfg;
        cfg.bytes = bytes;
        ASSERT_TRUE(ring.initialize(cuda, cfg));

        pager.setBitstreamCache(&ring);
        ASSERT_EQ(pager.decoder().bitstreamCache(), &ring)
            << "the pager took the pointer and did not pass it to the decoder, which is the "
               "only object that reads it";

        // The engine wires exactly this. Without it the ring's only defence against a
        // re-bake is a byte-length compare.
        GpuBitstreamCache* r = &ring;
        sectors.setBytesChangedCallback([r](uint32_t key) {
            r->invalidate(makeBitstreamCacheKey(kEngineSectorStoreTag, key));
        });
    }

    uint64_t cacheKeyOfSector(uint32_t sectorIndex) const {
        return makeBitstreamCacheKey(kEngineSectorStoreTag, makeSectorKey(0, sectorIndex));
    }

    bool ringHolds(uint32_t sectorIndex) const {
        size_t   bytes = 0;
        uint32_t chunks = 0;
        return ring.find(cacheKeyOfSector(sectorIndex), bytes, chunks) != 0;
    }

    // Faults the y=1 and y=2 planes, which is more chunks than the arena has slots, so
    // everything banked at y=0 is pushed out.
    void evictTheBankedRow() {
        for (int32_t y = 1; y <= 2; ++y) {
            for (int32_t x = 0; x < 4; ++x) {
                uint32_t page = UINT32_MAX;
                ASSERT_NE(fault(x, y, 0, page), ResidencyStatus::ArenaFull);
            }
        }
        for (int32_t x = 0; x < 4; ++x) {
            ASSERT_FALSE(pager.arena().isResident(macroOf(x, 0, 0)))
                << "chunk (" << x << ",0,0) is still resident; the pressure this rests on "
                   "was absent and the faults below would not be faults";
        }
    }

    void TearDown() override {
        // Detach BEFORE the ring goes, and let destroy() synchronise the context: a decode
        // still queued against these bytes would otherwise read freed VRAM.
        pager.setBitstreamCache(nullptr);
        sectors.setBytesChangedCallback(nullptr);
        ring.destroy();
        ForcedEvictionTest::TearDown();
    }
};

TEST_F(PagerBitstreamCacheTest, ASectorFaultedTwiceCrossesTheBusOnce) {
    // One page of prefetch, so each fault decodes exactly ONE chunk out of the shared
    // container -- which is the shape that used to re-upload the whole thing every time.
    bringUp(8, 8u * 256u * 1024u, 1);
    attachRing();

    std::vector<std::vector<uint8_t>> originals;
    std::vector<std::array<int32_t, 3>> banked;
    for (int32_t x = 0; x < 4; ++x) {
        uint32_t page = UINT32_MAX;
        ASSERT_NE(fault(x, 0, 0, page), ResidencyStatus::ArenaFull);
        banked.push_back({ x, 0, 0 });
        originals.push_back(readPage(page));
    }
    bankVoxelizedSector(banked);
    ASSERT_EQ(pager.seedStats().sectorEncodes, 1u) << "these four chunks are not one container";

    evictTheBankedRow();
    poison();

    EXPECT_FALSE(ringHolds(0)) << "nothing has been faulted yet";

    const uint64_t uploadsBefore = pager.decoder().uploads();
    const uint64_t hitsBefore    = pager.decoder().cacheHits();

    uint32_t first = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, first), ResidencyStatus::Decoded);

    EXPECT_EQ(pager.decoder().uploads(), uploadsBefore + 1u)
        << "the first fault has to put the container in VRAM somehow";
    EXPECT_EQ(pager.decoder().cacheHits(), hitsBefore)
        << "it cannot have hit a ring it had not written to yet";
    EXPECT_TRUE(ringHolds(0))
        << "the upload did not land in the ring, so it went through the decoder's own "
           "transfer buffer -- P5 is still open";

    expectVoxelsMatch(originals[0], readPage(first), "chunk 0, decoded from a cold ring");

    // ---- and now the sibling, out of the SAME container -------------------
    uint32_t second = UINT32_MAX;
    ASSERT_EQ(fault(1, 0, 0, second), ResidencyStatus::Decoded);

    EXPECT_EQ(pager.decoder().uploads(), uploadsBefore + 1u)
        << "the second fault re-uploaded a container already sitting in VRAM. This is the "
           "whole of P5: the decoder has read from a CUdeviceptr since the ring was written "
           "and the pager never gave it one";
    EXPECT_EQ(pager.decoder().cacheHits(), hitsBefore + 1u);

    // A HIT IS NOT A HOLE. The cheap failure mode here is a decode that skips the upload
    // and then reads the wrong offset, which costs nothing and produces air.
    expectVoxelsMatch(originals[1], readPage(second), "chunk 1, decoded from a ring hit");
    EXPECT_NE(readPage(second), poisonBytes())
        << "the page holds the fixture's poison, so this came back through the CSG path";

    const GpuBitstreamCacheStats stats = ring.snapshot();
    EXPECT_EQ(stats.uploads, 1u);
    EXPECT_EQ(stats.liveEntries, 1u);
    EXPECT_EQ(stats.refusals, 0u);

    std::cout << "[  P5      ] two faults into one sector: " << pager.decoder().uploads()
              << " upload(s), " << pager.decoder().cacheHits() << " hit(s), "
              << stats.uploadedBytes << " B across the bus\n";
}

TEST_F(PagerBitstreamCacheTest, ReBankingASectorInvalidatesWhatVramIsHolding) {
    bringUp(8, 8u * 256u * 1024u, 1);
    attachRing();

    std::vector<std::array<int32_t, 3>> banked;
    for (int32_t x = 0; x < 4; ++x) {
        uint32_t page = UINT32_MAX;
        ASSERT_NE(fault(x, 0, 0, page), ResidencyStatus::ArenaFull);
        banked.push_back({ x, 0, 0 });
    }
    bankVoxelizedSector(banked);

    evictTheBankedRow();

    uint32_t first = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, first), ResidencyStatus::Decoded);
    ASSERT_TRUE(ringHolds(0));
    const uint64_t uploadsAfterFirst = pager.decoder().uploads();

    // ---- rewrite chunk 0 and re-bank the sector under the same key --------
    const std::vector<uint8_t> rewritten = patternedChunk(77);
    ASSERT_EQ(cuMemcpyHtoDAsync(svo.getVoxelPool(0) + size_t(first) * SVO_PAGE_VOXELS,
                                rewritten.data(), rewritten.size(), stream), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    bankVoxelizedSector({ { 0, 0, 0 } });

    EXPECT_FALSE(ringHolds(0))
        << "the store rewrote sector 0 and the ring is still answering for it. The decoder's "
           "own guard is a byte-length compare, and a re-bake that happens to compress to "
           "the same length walks straight through it -- the result is last week's terrain "
           "decoded out of VRAM with nothing logged";

    // ---- and the next fault goes and gets the new bytes -------------------
    evictTheBankedRow();
    poison();

    uint32_t back = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, back), ResidencyStatus::Decoded);

    EXPECT_GT(pager.decoder().uploads(), uploadsAfterFirst)
        << "an invalidated key must cost a fresh upload, not a silent miss";

    expectVoxelsMatch(rewritten, readPage(back),
                      "chunk 0 after the sector was re-banked over itself");
}
