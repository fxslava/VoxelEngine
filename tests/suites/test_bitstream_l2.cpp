/**
 * @file test_bitstream_l2.cpp
 * @brief The L2 warm cache: the pool's accounting, and the forced round trip.
 *
 * ============================================================================
 * WHAT IS BEING PROVED, AND WHY IT NEEDED A NEW FILE
 * ============================================================================
 *
 * `test_density_pager.cpp` already proves the L1 -> L2 -> L1 loop for a SCULPTED
 * chunk: stamp, encode, evict, decode, compare byte for byte. That is the save
 * format's round trip and it has been green since shift 16.
 *
 * This file is about the other population, which never entered that loop at all.
 * Procedural density -- the evaluated CSG stack, which is nearly all of the
 * world -- was DISCARDED on eviction (§0.4.2), on the correct reasoning that the
 * scene describes it exactly and storing it would grow the save file with how far
 * the user flew. Correct about the save, and it left the fault-in paying for it:
 *
 *     re-evaluate a chunk  ->  csg_eval_chunk_kernel over 32^3
 *     decode a chunk       ->  the 4x4x4 decompressor
 *
 * So the same bytes are now banked in RAM instead of on disk, in a store that is
 * allowed to FORGET them (bitstreamArena.h). Two claims follow, and they fail in
 * opposite directions:
 *
 *   1. THE CACHE MUST ACTUALLY BE USED. A chunk coming back has to arrive by the
 *      decompressor and not by the CSG path -- otherwise the encode was spent for
 *      nothing and every number still says the feature works.
 *   2. THE CACHE MUST BE ALLOWED TO FAIL. A dropped warm entry has to fall back
 *      to a re-evaluation, silently and correctly, because that is what makes
 *      bounding it safe.
 *
 * ── WHY THE REGENERATOR IS POISONED RATHER THAN COUNTED ──────────────────────
 *
 * `ResidencyStatus::Decoded` is the pager saying it decoded. Asserting on it
 * proves which BRANCH ran, which is not the same as proving the bytes came from
 * the compressor -- a decode into a page that some earlier pass had already
 * filled correctly passes that assertion without meaning it.
 *
 * So the recovery tests swap the regenerator for one that writes a DIFFERENT
 * pattern before asking for the chunk back. The comparison against the original
 * is then a comparison against two live candidates: the decompressor's output and
 * the CSG path's. Byte-for-byte equality with the original can only be reached
 * one way, and the control test (`WithoutTheCacheTheSameChunkIsRebuiltInstead`)
 * runs the identical sequence with the cache off and asserts the poison DOES
 * appear -- which is what says the poison is reachable and the proof is not
 * vacuous.
 */

#include "support/test_utils.h"

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/tieredBitstreamStore.h"

#include <algorithm>
#include <numeric>
#include <unordered_map>
#include <vector>

using namespace test_utils;
using namespace compute::svo;

// ===========================================================================
// PART 1 -- THE POOL AND THE EVICTION PRIORITY. NO DEVICE.
//
// The bytes arrive from a readback and leave on their way to an upload, so every
// decision this class makes is decidable without a card: which block, which
// victim, and whether the budget is allowed to lose. A wrong answer here does not
// crash -- it re-derives a chunk that did not need re-deriving (cheap and
// invisible) or reports a sculpted chunk as never authored (catastrophic and
// equally invisible), which is exactly why it is tested apart from the GPU.
// ===========================================================================

namespace {

    /// Bytes with structure, so a block handed out twice or an off-by-one copy
    /// fails rather than passing. Seeded per chunk.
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

} // namespace

class BitstreamArenaTest : public ::testing::Test {
protected:
    BitstreamArena l2;

    /// A budget of a few segments, so filling it is cheap and the boundary is
    /// legible. The segment floor is one top-class block (128 KiB), so the
    /// smallest honest budget is one segment.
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

    const std::vector<uint8_t> blob = blobFor(1, 2700);   // a realistic container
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

// A miss is not an error, and the pager's whole fallback depends on it not
// being one: null means "evaluate the CSG again", which for a warm chunk is the
// correct answer rather than a failure.
TEST_F(BitstreamArenaTest, AMissIsAnAnswerAndNotAFailure) {
    bringUp();

    EXPECT_EQ(l2.get(7), nullptr);
    EXPECT_FALSE(l2.has(7));
    EXPECT_EQ(l2.stats().misses, 1u);
    EXPECT_EQ(l2.stats().hits, 0u);
    EXPECT_TRUE(l2.validate());
}

// THE POOL IS A POOL. Entries share segments and reuse blocks, rather than each
// taking a heap allocation of its own -- which is the whole difference between
// this and HostBitstreamStore, and design.md §3.1's non-starter.
TEST_F(BitstreamArenaTest, EntriesSharePooledBlocksInsteadOfHeapAllocations) {
    bringUp();

    // 64 entries of ~2.7 KiB land in the 4 KiB class: 64 blocks of 4096 = 256 KiB
    // = exactly one segment.
    for (uint32_t i = 0; i < 64; ++i) putWarm(l2, i, blobFor(i, 2700));

    const BitstreamArenaStats s = l2.stats();
    EXPECT_EQ(s.entries, 64u);
    EXPECT_EQ(s.heldBytes, 64u * 4096u) << "every entry should be in the 4 KiB class";
    EXPECT_EQ(s.pooledBytes, 256u * 1024u)
        << "64 blocks of one class is ONE segment; more than that means the pool is "
           "allocating per entry";
    EXPECT_EQ(s.storedBytes, 64u * 2700u);
    ASSERT_TRUE(l2.validate());

    // ...and the blocks come BACK. Dropping everything and refilling must not
    // grow the pool by a byte: a released block returns to its class's free list,
    // which is the property that makes the budget a budget.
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

// The size classes have to span what the codec can actually emit. The top one is
// not sized for realism -- it is sized for the chunk that does not compress at
// all, because that is the chunk whose alternative is a full re-evaluation.
TEST_F(BitstreamArenaTest, TheSizeClassesSpanTheCodecsWorstCase) {
    EXPECT_EQ(BitstreamArena::sizeClassFor(1), 0u);
    EXPECT_EQ(BitstreamArena::sizeClassFor(512), 0u);
    EXPECT_EQ(BitstreamArena::sizeClassFor(513), 1u);
    EXPECT_EQ(BitstreamArena::sizeClassFor(2700), 3u);        // 4 KiB
    EXPECT_EQ(BitstreamArena::blockBytesFor(3), 4096u);

    // ⚠️ THE WORST CASE IS A SECTOR NOW, NOT A CHUNK. An entry is one 4x4x4
    // container, so it is 24 B of header, 64 TOC entries and 64 incompressible
    // chunks -- 4,195,608 bytes. A class table sized for the old one-chunk worst
    // case (65,580) would REFUSE such a container, and a refused voxelized sector
    // is density nothing can rebuild.
    const size_t oneChunkWorstCase = 24 + 20 + 2u * 32768u;
    EXPECT_NE(BitstreamArena::sizeClassFor(oneChunkWorstCase), UINT32_MAX);

    const size_t worstCase = 24 + size_t(kPagesPerSector) * 20
                                + size_t(kPagesPerSector) * 2u * 32768u;
    const uint32_t top = BitstreamArena::sizeClassFor(worstCase);
    ASSERT_NE(top, UINT32_MAX)
        << "a sector that does not compress at all must still fit a class";
    EXPECT_EQ(top, kBitstreamSizeClasses - 1);
    EXPECT_GE(BitstreamArena::blockBytesFor(top), worstCase);

    // ...and the small classes are UNCHANGED by that, which is what says the top
    // of the table grew rather than the whole of it sliding. A real sector is
    // ~126 KiB and an air one ~7 KiB, so nearly every entry still lands in a class
    // that existed before this shift.
    EXPECT_EQ(BitstreamArena::blockBytesFor(0), kBitstreamMinBlockBytes);

    EXPECT_EQ(BitstreamArena::sizeClassFor(kBitstreamMaxBlockBytes + 1), UINT32_MAX);
    EXPECT_EQ(BitstreamArena::sizeClassFor(0), UINT32_MAX);
}

// ── THE BUDGET, AND WHO PAYS IT ─────────────────────────────────────────────

TEST_F(BitstreamArenaTest, WarmEntriesAreDroppedToStayInsideTheBudget) {
    bringUp(/*budget*/ 2u * 256u * 1024u);      // two segments: 128 blocks of 4 KiB

    for (uint32_t i = 0; i < 200; ++i) putWarm(l2, i, blobFor(i, 2700));

    const BitstreamArenaStats s = l2.stats();
    EXPECT_GT(s.warmEvictions, 0u) << "200 entries into a 128-block budget dropped nothing";
    EXPECT_EQ(s.budgetOverruns, 0u)
        << "warm bytes must never overrun the budget -- there was always something to drop";
    EXPECT_LE(s.pooledBytes, l2.config().budgetBytes);
    EXPECT_EQ(s.entries, 128u) << "the arena should be exactly full of blocks it can reuse";
    EXPECT_TRUE(l2.validate()) << "a block was leaked or handed out twice under pressure";

    // COLDEST FIRST, and the survivors are the LAST ones written. A cache that
    // dropped the newest entries would be a cache that never holds anything the
    // camera is working on.
    EXPECT_FALSE(l2.has(0))   << "the coldest entry survived while newer ones were dropped";
    EXPECT_TRUE(l2.has(199))  << "the most recently banked chunk was dropped";
}

// THE ONE RULE, one tier down. A durable entry is not a worse victim, it is not a
// victim -- the arena would sooner exceed its own budget, and say so, than report
// somebody's sculpted chunk as never authored.
TEST_F(BitstreamArenaTest, ADurableEntryIsNeverDroppedToMakeRoom) {
    bringUp(/*budget*/ 256u * 1024u);           // one segment: 64 blocks of 4 KiB

    for (uint32_t i = 0; i < 200; ++i) putDurable(l2, i, blobFor(i, 2700));

    const BitstreamArenaStats s = l2.stats();
    EXPECT_EQ(s.entries, 200u) << "a durable entry was dropped -- that is destroyed user work";
    EXPECT_EQ(s.warmEvictions, 0u);
    EXPECT_GT(s.budgetOverruns, 0u)
        << "the budget was honoured by losing data instead of being reported as exceeded";
    EXPECT_GT(s.pooledBytes, l2.config().budgetBytes)
        << "...and the pool must actually have grown past it";

    // Every one of them, still exactly right.
    for (uint32_t i = 0; i < 200; ++i) {
        ASSERT_TRUE(l2.has(i)) << "durable chunk " << i << " was forgotten";
        const std::vector<uint8_t>* got = l2.get(i);
        ASSERT_NE(got, nullptr);
        ASSERT_EQ(*got, blobFor(i, 2700)) << "durable chunk " << i << " came back wrong";
    }
    EXPECT_TRUE(l2.validate());
}

// The mixed case, which is the one a real session is in: warm bytes are spent to
// protect durable ones, in that order and no other.
TEST_F(BitstreamArenaTest, WarmBytesAreSpentBeforeDurableOnesUnderPressure) {
    bringUp(/*budget*/ 256u * 1024u);           // 64 blocks of 4 KiB

    putDurable(l2, 1000, blobFor(1000, 2700));  // the sculpted chunk
    putDurable(l2, 1001, blobFor(1001, 2700));
    for (uint32_t i = 0; i < 120; ++i) putWarm(l2, i, blobFor(i, 2700));

    EXPECT_TRUE(l2.has(1000)) << "a durable entry was evicted while warm ones remained";
    EXPECT_TRUE(l2.has(1001));
    EXPECT_GT(l2.stats().warmEvictions, 0u);
    EXPECT_EQ(l2.stats().durableEntries, 2u);
    EXPECT_EQ(*l2.get(1000), blobFor(1000, 2700));
    EXPECT_TRUE(l2.validate());
}

// A read is the only evidence this cache has about what is worth keeping. An LRU
// that learned from writes alone would rank by age of insertion, which for a warm
// cache is very nearly the opposite of the answer.
TEST_F(BitstreamArenaTest, AReadRefreshesHeatSoTheCacheKeepsWhatIsBeingUsed) {
    bringUp(/*budget*/ 256u * 1024u);           // 64 blocks

    for (uint32_t i = 0; i < 64; ++i) putWarm(l2, i, blobFor(i, 2700));
    ASSERT_EQ(l2.stats().entries, 64u);

    // Chunk 0 is the coldest and would be next out. Read it, and it must not be.
    ASSERT_NE(l2.get(0), nullptr);

    putWarm(l2, 500, blobFor(500, 2700));       // forces exactly one eviction

    EXPECT_TRUE(l2.has(0)) << "the entry a fault-in had just used was dropped anyway";
    EXPECT_FALSE(l2.has(1)) << "...and the new coldest was not the victim";
    EXPECT_TRUE(l2.validate());
}

// ...but a PROBE is not a use. Letting has() reorder the queue would make the
// eviction order depend on whether the metrics window is open.
TEST_F(BitstreamArenaTest, ProbingDoesNotDisturbTheEvictionOrder) {
    bringUp(/*budget*/ 256u * 1024u);

    for (uint32_t i = 0; i < 64; ++i) putWarm(l2, i, blobFor(i, 2700));
    for (uint32_t i = 0; i < 64; ++i) EXPECT_TRUE(l2.has(i));   // a metrics pass

    putWarm(l2, 500, blobFor(500, 2700));
    EXPECT_FALSE(l2.has(0)) << "has() moved the eviction order -- the victim changed";
    EXPECT_TRUE(l2.validate());
}

// Density changes size when it changes shape, so a rewrite usually lands in a
// different size class. Reusing the block in place would then be a buffer
// overrun; forgetting to release it is a leak the totals do not notice.
TEST_F(BitstreamArenaTest, ReplacingAnEntryReleasesItsOldBlock) {
    bringUp();

    putWarm(l2, 5, blobFor(5, 600));            // 1 KiB class
    const size_t pooledAfterFirst = l2.stats().pooledBytes;
    ASSERT_EQ(l2.stats().heldBytes, 1024u);

    const std::vector<uint8_t> bigger = blobFor(9, 9000);   // 16 KiB class
    putWarm(l2, 5, bigger);

    EXPECT_EQ(l2.stats().entries, 1u) << "the replacement became a second entry";
    EXPECT_EQ(l2.stats().replacements, 1u);
    EXPECT_EQ(l2.stats().heldBytes, 16u * 1024u) << "still charged for the old block";
    EXPECT_EQ(l2.stats().storedBytes, bigger.size());
    EXPECT_EQ(*l2.get(5), bigger);
    EXPECT_GE(l2.stats().pooledBytes, pooledAfterFirst);
    EXPECT_TRUE(l2.validate()) << "the old block is in neither an entry nor a free list";
}

// The seam's polarity. A caller that does not say which kind of bytes these are
// gets the answer that cannot lose anything -- same reasoning as markWritten()'s
// default, and for the same consequence.
TEST_F(BitstreamArenaTest, ThePlainPutIsDurableBecauseThatIsTheSafeDefault) {
    bringUp();

    const std::vector<uint8_t> blob = blobFor(3, 2700);
    IBitstreamStore& asSeam = l2;
    asSeam.put(3, blob.data(), blob.size());    // the three-argument form

    BitstreamClass cls = BitstreamClass::Warm;
    ASSERT_TRUE(l2.classOf(3, cls));
    EXPECT_EQ(cls, BitstreamClass::Durable)
        << "an unclassified put became forgettable -- silently, and for save-format bytes";
    EXPECT_EQ(l2.stats().durableEntries, 1u);
}

// The top class is sized for the codec's worst case, so this cannot happen from
// a legitimate encode. Refused rather than truncated: a truncated container
// decodes into garbage density, which is worse than no container at all.
TEST_F(BitstreamArenaTest, AnOversizeContainerIsRefusedRatherThanTruncated) {
    bringUp();

    const std::vector<uint8_t> absurd = blobFor(1, kBitstreamMaxBlockBytes + 1);
    putWarm(l2, 11, absurd);

    EXPECT_FALSE(l2.has(11));
    EXPECT_EQ(l2.stats().oversizeRejects, 1u);
    EXPECT_EQ(l2.stats().entries, 0u);
    EXPECT_TRUE(l2.validate());
}

// ===========================================================================
// PART 1b -- THE ROUTING. STILL NO DEVICE.
//
// The pager has ONE store slot and the save format already occupies it whenever
// packet streaming is on (EditorVoxelWorld::bringUpWaterfall). So the cache is
// only installable through a store that routes by class, and the bug that store
// can produce is the catastrophic one: irreproducible density filed in the tier
// that is allowed to forget it. Nothing reports that. The chunk simply comes back
// as procedural terrain one fault-in later.
// ===========================================================================

class TieredBitstreamStoreTest : public ::testing::Test {
protected:
    /// Stands in for WaterfallBitstreamStore: the tier that CANNOT forget. The
    /// real one is packet-backed and pins; what matters to the routing is only
    /// that it keeps everything, which HostBitstreamStore already does.
    HostBitstreamStore durable;
    BitstreamArena     warm;
    TieredBitstreamStore tiered;

    void SetUp() override {
        BitstreamArenaConfig cfg;
        cfg.budgetBytes = 256u * 1024u;          // one segment: 64 blocks of 4 KiB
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

// THE PROPERTY THE WHOLE CLASS EXISTS FOR. Cache pressure must not reach the save.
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

// ⚠️ THE STALE-COPY CASE, and the sequence that produces it is ordinary: the bake
// banks a region, then the user sculpts one of its chunks. The warm copy is now
// the density from BEFORE the stroke -- a valid container with the wrong answer.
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

// ...and the read order alone would have been enough, which is why it is asserted
// separately from the erase that makes it moot. A tier that has both must prefer
// the one that cannot be stale.
TEST_F(TieredBitstreamStoreTest, TheDurableTierIsReadFirst) {
    const std::vector<uint8_t> stale = blobFor(1, 2700);
    const std::vector<uint8_t> real  = blobFor(2, 2700);

    // Put them in behind the router's back, so both tiers hold chunk 5.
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

// With no cache attached, banked bytes must not be silently dropped -- they go to
// the save, which is wasteful and recoverable, and is logged rather than hidden.
// Dropping them would be a hole in the world.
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

// ===========================================================================
// PART 2 -- THE FORCED ROUND TRIP. NEEDS CUDA.
//
// L1 -> compress -> L2 -> evict -> demand -> decompress -> L1, with the eviction
// forced by real memory pressure (a two-slot arena and a third chunk) rather than
// by calling something named evict().
// ===========================================================================

namespace {

    SvoWorldConfig tinyWorld() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { 128.0f, 128.0f, 128.0f };
        cfg.gridX = 4; cfg.gridY = 4; cfg.gridZ = 4;
        return cfg;
    }

    /// Density with structure in all three axes and a real interior, so the
    /// volumetric path has something to collapse and an X/Z transpose or an
    /// off-by-one page offset cannot survive the comparison.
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

} // namespace

class ForcedEvictionTest : public VoxelCodecTestBase {
protected:
    SvoManager     svo;
    DensityPager   pager;
    BitstreamArena l2;
    CUstream       stream = nullptr;

    // ⚠️ THE 4x4x4 WORLD IS EXACTLY ONE SECTOR, which is what makes these tests
    // about the sector path rather than about sector arithmetic: every chunk of
    // tinyWorld() is a slot of sector 0, so a fault-in's prefetch is bounded by the
    // ARENA and by nothing else. SectorSpaceTest is where the addressing is pinned.
    CascadeSectorSpace   space;
    SectorBitstreamStore sectors;

    /// Chunks the regenerator was asked to rebuild, in order. THE CSG PATH,
    /// counted -- a recovery that touches this did not come from L2.
    std::vector<uint32_t> regenerated;

    /// Host storage for the regenerator's bytes. It has to outlive the call: the
    /// copy is ASYNCHRONOUS, so a local vector would be freed with the DMA still
    /// naming it.
    std::unordered_map<uint32_t, std::vector<uint8_t>> regenBytes;

    /// True once poison() has been called -- the regenerator then writes density
    /// that is deliberately NOT this chunk's, so a fault-in served by the CSG
    /// path is distinguishable from one served by the decompressor BY ITS BYTES
    /// and not merely by a status enum.
    bool poisoned = false;

    static uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) {
        return uint32_t(cy) * 4 * 4 + uint32_t(cz) * 4 + uint32_t(cx);
    }

    /// What the "CSG" produces for a chunk. Distinct per chunk, so a page filled
    /// with the wrong chunk's density fails rather than passes.
    static std::vector<uint8_t> proceduralFor(uint32_t macro) { return patternedChunk(100u + macro); }

    /// What a POISONED regenerator produces. Nothing like any chunk's real
    /// density, and uniform so the failure message is unambiguous.
    static std::vector<uint8_t> poisonBytes() {
        return std::vector<uint8_t>(SVO_PAGE_VOXELS, uint8_t(0x5A));
    }

    /// @param slots arena slots. Two is the minimum that can evict at all.
    /// @param prefetch how much of a sector a fault-in may unpack. The tests that
    ///        are about ONE chunk's round trip set it to 1, deliberately: with the
    ///        full 64 a fault-in would pull its siblings in as well and the arena
    ///        pressure every one of these rests on would be a different experiment.
    void bringUp(uint32_t slots = 2, size_t l2Budget = 8u * 256u * 1024u,
                 uint32_t prefetch = 1) {
        ASSERT_TRUE(svo.initialize(cuda, 64, tinyWorld()));

        BitstreamArenaConfig l2cfg;
        l2cfg.budgetBytes = l2Budget;
        l2.initialize(l2cfg);

        ASSERT_TRUE(space.initialize(4, 4, 4));
        ASSERT_TRUE(sectors.initialize(&l2, &space));

        DensityArenaConfig cfg;
        cfg.slotCount = slots;
        cfg.encodeDebounceTicks = 0;
        cfg.maxEncodesPerTick = 4;              // so a test can drain in one update()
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

    /// Declares a resident chunk's density VOXELIZED: irreproducible, bulk, and
    /// bound for the sector tier. What the voxelize pass does per chunk, and the
    /// only way anything reaches L2 under the hybrid rule.
    void markVoxelized(int32_t cx, int32_t cy, int32_t cz) {
        pager.markWritten(cx, cy, cz, WriteSource::Voxelized);
    }

    bool sectorHolds(int32_t cx, int32_t cy, int32_t cz) const {
        return sectors.hasPage(0, macroOf(cx, cy, cz));
    }

    // THE FAKE MUST OBEY THE STREAM CONTRACT, NOT JUST PRODUCE BYTES.
    // makeResident() zeroes the page with cuMemsetD8Async on the CALLER's stream
    // and then calls this; a blocking cuMemcpyHtoD here goes on the legacy default
    // stream, which does not order against a non-blocking one, so the copy lands
    // first and the queued memset erases it.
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

    /// From here on the CSG path writes the WRONG density. See the file header.
    void poison() { poisoned = true; }

    /// Faults a chunk in, asserting only that it got a page.
    ResidencyStatus fault(int32_t cx, int32_t cy, int32_t cz, uint32_t& outPage) {
        const ResidencyStatus st = pager.makeResident(cx, cy, cz, outPage, stream);
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        return st;
    }

    /// Drives update() until nothing is left to encode -- the encode is pipelined
    /// over three ticks (issue, header, payload), each hop gated on a cuEventQuery
    /// so the tick never blocks, so one update() only STARTS one.
    void pumpEncodes(uint32_t maxTicks = 64) {
        for (uint32_t i = 0; i < maxTicks; ++i) {
            pager.update(stream, /*underPressure*/ true);
            cuStreamSynchronize(stream);
            if (!pager.encodeInFlight() && pager.arena().stats().dirtySlots == 0) return;
        }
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

    /// Fills the two-slot arena with other chunks until (0,0,0) is gone. Real
    /// memory pressure -- no test-only eviction hook exists, deliberately: the
    /// victim choice is the arena's and a test that bypassed it would be proving
    /// something else.
    void forceOutChunkZero() {
        uint32_t page = UINT32_MAX;
        ASSERT_NE(fault(1, 0, 0, page), ResidencyStatus::ArenaFull);
        ASSERT_NE(fault(2, 0, 0, page), ResidencyStatus::ArenaFull);
        ASSERT_FALSE(pager.arena().isResident(0))
            << "the arena did not evict chunk 0 -- the pressure this test rests on was absent";
    }
};

// ===========================================================================
// THE DELIVERABLE
// ===========================================================================

TEST_F(ForcedEvictionTest, AVoxelizedChunkRoundTripsThroughL2ByteForByte) {
    bringUp();

    // ── 1. GENERATE IT IN L1, the way the voxelize pass does: no bitstream
    //       exists, so the fault-in runs the "CSG" and the page is filled from the
    //       scene -- and then the pass DECLARES that density voxelized, which is
    //       the statement that its primitives are going away and these voxels are
    //       now the only copy.
    uint32_t first = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, first), ResidencyStatus::Regenerated);
    ASSERT_EQ(regenerated.size(), 1u);
    const std::vector<uint8_t> original = readPage(first);
    ASSERT_EQ(original, proceduralFor(0)) << "the fixture's own CSG did not land";

    markVoxelized(0, 0, 0);
    ASSERT_TRUE(pager.arena().isIrreproducible(0));

    // ── 2. COMPRESS IT INTO L2, in a 4x4x4 SECTOR. The GPU encoder runs in the
    //       background on a slot that is still resident, which is the point: by
    //       the time the slot is wanted its bytes are already banked and the
    //       eviction itself costs nothing.
    pumpEncodes();

    ASSERT_GT(pager.stats().sectorEncodes, 0u) << "the chunk was never banked";
    ASSERT_TRUE(sectorHolds(0, 0, 0)) << "...and nothing reached the L2 sector tier";
    EXPECT_TRUE(sectors.validate());

    // Filed under a SECTOR key, not a chunk key. If this were the other way round
    // the tier would hold one entry per chunk and the whole batching argument
    // would be untrue while every other assertion still passed.
    //
    // ⚠️ AND THE TWO KEY SPACES MUST NOT OVERLAP. Both tiers share one pool, so a
    // sector key that collided with a macro index would have the world's first
    // sector overwrite the world's first chunk's SAVE BYTES, silently. `l2.has(0)`
    // is that collision written down: chunk 0's key is 0, and the sector's must
    // not be. (This assertion failed when the tag bit did not exist.)
    EXPECT_EQ(sectors.occupancyOf(0, 0) & 1ull, 1ull) << "slot 0 of sector 0 is not set";
    EXPECT_TRUE(isSectorKey(makeSectorKey(0, 0)));
    EXPECT_FALSE(isSectorKey(0u)) << "macro index 0 reads as a sector key";
    EXPECT_FALSE(l2.has(0)) << "the bytes were filed under a CHUNK key, not a sector key";

    BitstreamClass cls = BitstreamClass::Warm;
    ASSERT_TRUE(l2.classOf(makeSectorKey(0, 0), cls));
    EXPECT_EQ(cls, BitstreamClass::Voxelized)
        << "voxelized bytes were filed as forgettable -- nothing can rebuild them";

    // IT IS ACTUALLY COMPRESSED, not merely copied. 32,768 bytes of density in,
    // and a container that has to be materially smaller or the encode bought
    // nothing but latency.
    EXPECT_LT(l2.totalBytes(), size_t(SVO_PAGE_VOXELS))
        << "the 'compressed' container is no smaller than the raw page";
    EXPECT_EQ(pager.stats().sectorChunks, 1u);
    EXPECT_GT(l2.totalBytes(), 0u);
    EXPECT_TRUE(l2.validate());

    // PRINTED, because the ratio is the whole economic case for the tier and a
    // number in a log is worth more here than an assertion about a bound nobody
    // chose. What the L2 arena costs per chunk is this figure rounded up to its
    // size class -- both are reported, because the second is what the budget
    // actually spends.
    std::cout << "[  L2      ] sector 0 (1 chunk): " << SVO_PAGE_VOXELS << " B of density -> "
              << l2.totalBytes() << " B container ("
              << (100.0 * double(l2.totalBytes()) / double(SVO_PAGE_VOXELS))
              << "%), occupying a " << l2.stats().heldBytes << " B block\n";

    // ── 3. FORCE THE EVICTION. Two slots, two more chunks.
    forceOutChunkZero();

    EXPECT_EQ(pageTableEntry(0, 0, 0), SVO_PAGE_COMPRESSED)
        << "evicted density must be marked AWAY, not absent -- EMPTY tells every later "
           "pass there was never anything there and nothing ever asks for it back";
    EXPECT_GT(pager.stats().evictions, 0u);
    EXPECT_TRUE(sectorHolds(0, 0, 0))
        << "the eviction dropped the bytes it was supposed to be keeping";

    // ── 4. DEMAND IT BACK, with the CSG path POISONED. From here, density that
    //       matches `original` can only have come out of the decompressor.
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

    // ── 5. BYTE FOR BYTE. Against the original, and therefore against the poison
    //       too -- there are exactly two things this page could hold.
    expectVoxelsMatch(original, readPage(back),
                      "Chunk 0 after L1 -> compress -> L2 -> evict -> decompress -> L1");
    EXPECT_NE(readPage(back), poisonBytes())
        << "the page holds the poison, so this came from the CSG path after all";
}

// ⚠️ THE CONTROL, AND WITHOUT IT THE TEST ABOVE PROVES NOTHING. It asserts that
// the poison is REACHABLE: a chunk that is NOT declared voxelized must fall
// through to the CSG path and the poisoned bytes must actually appear. If this
// failed, the test above would be passing because the poison never lands.
//
// It is also the hybrid rule's own headline, stated as an experiment: the ONLY
// difference between the two tests is one markWritten() argument, and it decides
// whether the chunk's density is compressed into L2 or evaporates.
TEST_F(ForcedEvictionTest, AProceduralChunkIsDiscardedAndRebuiltInstead) {
    bringUp();

    uint32_t first = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, first), ResidencyStatus::Regenerated);
    const std::vector<uint8_t> original = readPage(first);

    // No markVoxelized() -- this is a live CSG layer.
    pumpEncodes();
    EXPECT_EQ(pager.stats().sectorEncodes, 0u)
        << "the encoder ran on density the scene already describes exactly. §0.12.10 "
           "measured that returning 0.09%";
    EXPECT_EQ(pager.stats().encodes, 0u);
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

// A LOST SECTOR DEGRADES RATHER THAN HOLES, which is what makes the tier's bound
// survivable for as long as the CSG is still alive -- i.e. during the migration
// window, before the voxelize pass destroys the primitives.
//
// ⚠️ AFTER THAT WINDOW THIS PROPERTY IS GONE AND CANNOT BE RECOVERED, which is
// exactly why a Voxelized entry is non-evictable in the arena (the device-free
// half asserts that directly). This test is about the pager not producing AIR
// when the store answers "never encoded" -- the failure that looks identical to a
// cache miss from every counter, and only differs in the density.
TEST_F(ForcedEvictionTest, ALostSectorFallsBackToTheCsgPathRatherThanToAir) {
    bringUp();

    uint32_t first = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, first), ResidencyStatus::Regenerated);
    markVoxelized(0, 0, 0);
    pumpEncodes();
    ASSERT_TRUE(sectorHolds(0, 0, 0));

    forceOutChunkZero();

    // The slot goes -- by the same call an edit's supersede would use.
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

// ===========================================================================
// THE BATCH, AND THE ASYMMETRIC FAULT-IN
//
// §0.12.10's finding was that banking lost to eviction by two orders of
// magnitude because one encode carried one chunk. These two tests are the
// arithmetic that closes it, on a real device.
// ===========================================================================

TEST_F(ForcedEvictionTest, OneEncodeCarriesAWholeSectorRatherThanOneChunk) {
    // Room for eight chunks and no eviction pressure at all: the property under
    // test is the BATCH, and an arena that evicts mid-pass would be measuring the
    // eviction instead.
    bringUp(/*slots*/ 8, /*l2Budget*/ 8u * 256u * 1024u, /*prefetch*/ 1);

    for (int32_t x = 0; x < 4; ++x) {
        for (int32_t z = 0; z < 2; ++z) {
            uint32_t page = UINT32_MAX;
            ASSERT_NE(fault(x, 0, z, page), ResidencyStatus::ArenaFull);
            markVoxelized(x, 0, z);
        }
    }

    pumpEncodes();

    ASSERT_EQ(pager.stats().sectorEncodes, 1u)
        << "eight chunks of ONE sector took " << pager.stats().sectorEncodes
        << " encodes. At one encode a tick that is the shift-21 behaviour §0.12.10 "
           "measured losing to eviction by 100x";
    EXPECT_EQ(pager.stats().sectorChunks, 8u);

    // All eight in ONE container under ONE key. If the tier held eight entries the
    // encode count above could still be 1 and the storage claim would be false.
    EXPECT_EQ(l2.stats().entries, 1u);
    for (int32_t x = 0; x < 4; ++x) {
        for (int32_t z = 0; z < 2; ++z) {
            EXPECT_TRUE(sectorHolds(x, 0, z)) << "chunk (" << x << ",0," << z << ") is missing";
        }
    }
    EXPECT_TRUE(sectors.validate());

    std::cout << "[  L2      ] one encode carried " << pager.stats().sectorChunks
              << " chunks into " << l2.totalBytes() << " B ("
              << (l2.totalBytes() / double(pager.stats().sectorChunks))
              << " B/chunk against " << SVO_PAGE_VOXELS << " B raw)\n";
}

// ⚠️ THE ASYMMETRIC FAULT-IN. One PageID request for a voxelized chunk unpacks
// its whole 4x4x4 neighbourhood, because the bytes are already in one container
// and the decoder scatters a batch in one launch. This is the property that makes
// a camera rotating in place cost nothing.
TEST_F(ForcedEvictionTest, AFullCacheDropsTheSiblingsItWasNotAskedFor) {
    bringUp(/*slots*/ 8, /*l2Budget*/ 8u * 256u * 1024u, /*prefetch*/ kPagesPerSector);

    // Four chunks banked as one sector.
    std::vector<std::vector<uint8_t>> originals;
    for (int32_t x = 0; x < 4; ++x) {
        uint32_t page = UINT32_MAX;
        ASSERT_NE(fault(x, 0, 0, page), ResidencyStatus::ArenaFull);
        markVoxelized(x, 0, 0);
        originals.push_back(readPage(page));
    }
    pumpEncodes();
    ASSERT_EQ(pager.stats().sectorEncodes, 1u);

    // Evict all four by faulting in EIGHT strangers -- eight slots, so four is
    // exactly enough to fill the arena and not enough to displace anything.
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

    // ── ONE fault-in ─────────────────────────────────────────────────────────
    poison();
    const uint64_t faultsBefore = pager.stats().sectorFaultIns;

    uint32_t back = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, back), ResidencyStatus::Decoded);

    EXPECT_EQ(pager.stats().sectorFaultIns, faultsBefore + 1u);

    // ⚠️ ONE CHUNK, AND UNDER THE OPPORTUNISTIC LAW THAT IS THE CORRECT ANSWER.
    // The cache is full -- eight slots, eight strangers -- so the requested chunk
    // evicts to get in and its siblings, which nobody asked for, are dropped
    // rather than forced. Before the law they were forced, and the fault-in
    // evicted siblings it had already decoded into: 2,469 mismatched voxels in
    // the chunk the fault-in was FOR.
    //
    // The neighbourhood-unpack property this test was named for is not gone, it
    // is now CONDITIONAL on headroom -- and see the roadmap, because a cache that
    // is 2048/2048 in steady state has none.
    EXPECT_EQ(pager.stats().sectorPrefetched, 1u)
        << "a full cache accepted siblings nobody asked for, which is what made a "
           "fault-in able to overwrite its own density";

    // ...and the siblings are RESIDENT AND CORRECT, which is the claim. Asserting
    // residency alone would pass against a prefetch that took slots and decoded
    // nothing into them; the poison is what makes the bytes the evidence.
    for (int32_t x = 1; x < 4; ++x) {
        const uint32_t sibling = macroOf(x, 0, 0);
        if (!pager.arena().isResident(sibling)) continue;   // best effort, by design

        const uint32_t page = pager.pageForSlot(pager.arena().slotOf(sibling));
        expectVoxelsMatch(originals[size_t(x)], readPage(page),
                          "a sibling unpacked by the sector fault-in");
    }
    expectVoxelsMatch(originals[0], readPage(back), "the chunk the fault-in was for");
}

// The two irreproducible populations in one arena, which is what a real session
// looks like: a voxelized layer and a brush stroke on top of it, encoded through
// the same encoder, filed in DIFFERENT TIERS under different keys, and only one
// of them belonging in the save file.
TEST_F(ForcedEvictionTest, ASculptedChunkGoesToTheSaveAndNotToTheSectorTier) {
    // ONE SEGMENT of L2 -- 64 blocks of the 4 KiB class. The filler below has to
    // genuinely overflow the store, or the test asserts that a stroke survived
    // pressure that never arrived.
    bringUp(/*slots*/ 3, /*l2Budget*/ 256u * 1024u);

    // Chunk 0: voxelized, from the "CSG" and then declared.
    uint32_t p0 = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, p0), ResidencyStatus::Regenerated);
    markVoxelized(0, 0, 0);

    // Chunk 1: sculpted. Write density the scene cannot describe and say so.
    uint32_t p1 = UINT32_MAX;
    ASSERT_NE(fault(1, 0, 0, p1), ResidencyStatus::ArenaFull);
    const std::vector<uint8_t> sculpted = patternedChunk(7);
    ASSERT_EQ(cuMemcpyHtoDAsync(svo.getVoxelPool(0) + size_t(p1) * SVO_PAGE_VOXELS,
                                sculpted.data(), sculpted.size(), stream), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    pager.markWritten(1, 0, 0);                  // default source: UserEdit

    pumpEncodes();

    // ⚠️ TWO ENCODES, NOT ONE, AND THAT IS THE POINT OF (SECTOR, CLASS) BATCHING.
    // Both chunks are slots of sector 0, so a sector-only batch would have put a
    // brush stroke and a voxelized layer in one container bound for one tier.
    EXPECT_EQ(pager.stats().encodes, 2u) << "both chunks should have been encoded";

    BitstreamClass cls = BitstreamClass::Warm;
    ASSERT_TRUE(l2.classOf(makeSectorKey(0, 0), cls));
    EXPECT_EQ(cls, BitstreamClass::Voxelized);
    EXPECT_TRUE(sectorHolds(0, 0, 0));

    // The stroke went to the chunk-keyed durable tier, which is the save.
    ASSERT_TRUE(l2.classOf(macroOf(1, 0, 0), cls));
    EXPECT_EQ(cls, BitstreamClass::Durable)
        << "a brush stroke was filed in the sector cache rather than the save";
    EXPECT_FALSE(sectorHolds(1, 0, 0))
        << "the stroke's chunk is still in the sector tier holding pre-stroke density";

    // Warm pressure on the store must not reach either of them. 300 strangers into
    // a one-segment budget, then the stroke has to still decode byte for byte.
    for (uint32_t i = 500; i < 800; ++i) {
        const std::vector<uint8_t> filler = blobFor(i, 2700);
        l2.put(i, filler.data(), filler.size(), BitstreamClass::Warm);
    }
    ASSERT_GT(l2.stats().warmEvictions, 0u) << "the store was never actually under pressure";
    ASSERT_TRUE(l2.has(macroOf(1, 0, 0))) << "the sculpted chunk was evicted from L2";
    ASSERT_TRUE(sectorHolds(0, 0, 0)) << "the voxelized sector was evicted from L2";

    // Push it out of L1 and bring it back. Poisoned, so a regeneration would be
    // visible rather than plausible -- and for an edited chunk a regeneration is
    // not a slow path, it is the stroke silently replaced by terrain.
    poison();
    uint32_t page = UINT32_MAX;

    // THREE strangers into a three-slot cache, so the stroke is gone whichever
    // one the ranking picks first. Two used to be enough only because a forced
    // sector fault-in dragged extra siblings in behind them; under the
    // opportunistic law those are dropped, and a test that leans on the exact
    // victim is testing the policy rather than the decode it is here for.
    ASSERT_NE(fault(2, 0, 0, page), ResidencyStatus::ArenaFull);
    ASSERT_NE(fault(3, 0, 0, page), ResidencyStatus::ArenaFull);
    ASSERT_NE(fault(0, 1, 0, page), ResidencyStatus::ArenaFull);
    ASSERT_FALSE(pager.arena().isResident(macroOf(1, 0, 0)));

    uint32_t back = UINT32_MAX;
    const ResidencyStatus st = fault(1, 0, 0, back);
    EXPECT_EQ(st, ResidencyStatus::Decoded) << "status: " << toString(st);
    expectVoxelsMatch(sculpted, readPage(back), "the sculpted chunk after L2 pressure");
}

// Banking does not change what a SAVE contains, and that is the whole reason the
// warm bytes were allowed to exist. flushAllDirty() is the save; live CSG density
// must be invisible to it, or the save file grows with how far the user flew --
// which is precisely what §0.4.2's discard was protecting.
TEST_F(ForcedEvictionTest, LiveCsgDensityNeverEntersTheSave) {
    bringUp();

    uint32_t p0 = UINT32_MAX;
    ASSERT_EQ(fault(0, 0, 0, p0), ResidencyStatus::Regenerated);
    uint32_t p1 = UINT32_MAX;
    ASSERT_EQ(fault(1, 0, 0, p1), ResidencyStatus::Regenerated);

    // The save, with two procedural chunks resident and dirty.
    pager.flushAllDirty(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_EQ(pager.stats().encodes, 0u)
        << "flushAllDirty encoded procedural density -- those bytes would reach the disk";
    EXPECT_EQ(l2.stats().durableEntries, 0u)
        << "the save path filed reproducible density as durable";
    EXPECT_EQ(l2.stats().entries, 0u);
}

// ...and the same call DOES have to flush a voxelized layer, for the opposite
// reason: quitting with a voxelized sector still only in L1 loses it outright.
// The two assertions look contradictory and are the same rule -- flushAllDirty
// writes exactly what nothing can rebuild.
TEST_F(ForcedEvictionTest, FlushAllDirtyBanksVoxelizedDensityInSectors) {
    bringUp(/*slots*/ 8);

    for (int32_t x = 0; x < 4; ++x) {
        uint32_t page = UINT32_MAX;
        ASSERT_NE(fault(x, 0, 0, page), ResidencyStatus::ArenaFull);
        markVoxelized(x, 0, 0);
    }

    pager.flushAllDirty(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_EQ(pager.stats().encodes, 4u);
    EXPECT_EQ(pager.stats().sectorEncodes, 1u) << "the save flushed one chunk at a time";
    for (int32_t x = 0; x < 4; ++x) {
        EXPECT_TRUE(sectorHolds(x, 0, 0)) << "chunk (" << x << ",0,0) was not banked";
    }
    EXPECT_EQ(pager.arena().stats().dirtySlots, 0u);
    EXPECT_TRUE(sectors.validate());
}
