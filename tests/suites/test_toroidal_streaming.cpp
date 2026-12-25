#include "support/test_utils.h"

#include "compute/streaming/toroidalTable.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/voxelLayerCache.h"

#include <algorithm>
#include <set>
#include <vector>

using compute::streaming::kInvalidToroidalSlot;
using compute::streaming::ToroidalTable;
using compute::streaming::toroidalCellKey;
using namespace compute::svo;

// ===========================================================================
// THE TABLE. No device, no allocation -- this is the addressing algebra, and if it is
// wrong every cache built on it hands back somebody else's density with a straight face.
// ===========================================================================
class ToroidalTableTest : public ::testing::Test {
protected:
    ToroidalTable table;

    void bringUp(uint32_t dim = 4) { ASSERT_TRUE(table.initialize(dim, dim, dim)); }
};

TEST_F(ToroidalTableTest, TheSlotOfACellIsItsModuloAndCellsADimensionApartShareIt) {
    bringUp(4);

    // The point of a torus: (0,0,0) and (4,0,0) are the SAME slot. That is what makes the
    // window movable without copying, and it is also exactly why the occupant has to be
    // recorded -- the slot index alone cannot tell the two apart.
    EXPECT_EQ(table.slotOf(0, 0, 0), table.slotOf(4, 0, 0));
    EXPECT_EQ(table.slotOf(1, 2, 3), table.slotOf(1 + 8, 2 - 4, 3 + 12));

    EXPECT_NE(table.slotOf(0, 0, 0), table.slotOf(1, 0, 0));
    EXPECT_NE(table.slotOf(0, 0, 0), table.slotOf(0, 1, 0));
    EXPECT_NE(table.slotOf(0, 0, 0), table.slotOf(0, 0, 1));
}

TEST_F(ToroidalTableTest, EveryCellInAWindowGetsItsOwnSlotAndTheyExhaustTheTable) {
    bringUp(4);
    table.setOrigin(-6, 12, -100);

    std::set<uint32_t> seen;
    for (int32_t y = 0; y < 4; ++y) {
        for (int32_t z = 0; z < 4; ++z) {
            for (int32_t x = 0; x < 4; ++x) {
                seen.insert(table.slotOf(table.originX() + x, table.originY() + y,
                                         table.originZ() + z));
            }
        }
    }

    // A collision here would mean two cells inside one window fighting over one slot, which
    // is a cache that cannot hold the thing it is centred on.
    EXPECT_EQ(seen.size(), table.slotCount())
        << "the window's cells did not map onto distinct slots at a negative origin";
}

TEST_F(ToroidalTableTest, ACellOutsideTheWindowIsNeverFoundEvenThoughItHasASlot) {
    bringUp(4);
    table.setOrigin(0, 0, 0);
    ASSERT_NE(table.bind(1, 1, 1), kInvalidToroidalSlot);

    EXPECT_TRUE(table.holds(1, 1, 1));

    // (5,1,1) wraps onto the same slot as (1,1,1). Answering for it would be the whole
    // failure mode of a modulo cache: geometry from four chunks away served as this one.
    EXPECT_EQ(table.slotOf(5, 1, 1), table.slotOf(1, 1, 1));
    EXPECT_FALSE(table.holds(5, 1, 1))
        << "a cell outside the window was answered from the slot it happens to wrap onto";
}

TEST_F(ToroidalTableTest, ShiftingTheOriginDropsExactlyTheCellsThatLeftAndKeepsTheRest) {
    bringUp(4);
    table.setOrigin(0, 0, 0);

    for (int32_t y = 0; y < 4; ++y)
        for (int32_t z = 0; z < 4; ++z)
            for (int32_t x = 0; x < 4; ++x) table.bind(x, y, z);

    ASSERT_EQ(table.filled(), 64u);

    std::vector<int32_t> droppedX;
    const uint32_t dropped = table.setOrigin(
        1, 0, 0, [&](uint32_t, uint64_t, int32_t cx, int32_t, int32_t) {
            droppedX.push_back(cx);
        });

    // One plane of 16, and it is the plane at x == 0. Nothing else moved, and in particular
    // nothing was copied -- the surviving 48 are in the slots they were always in.
    EXPECT_EQ(dropped, 16u);
    EXPECT_EQ(table.filled(), 48u);
    for (int32_t x : droppedX) EXPECT_EQ(x, 0) << "a cell still inside the window was dropped";

    EXPECT_FALSE(table.holds(0, 0, 0));
    EXPECT_TRUE(table.holds(1, 0, 0));
    EXPECT_TRUE(table.holds(3, 3, 3));
}

TEST_F(ToroidalTableTest, AShiftLargerThanTheWindowDropsEverything) {
    bringUp(4);
    table.setOrigin(0, 0, 0);
    for (int32_t x = 0; x < 4; ++x) table.bind(x, 0, 0);
    ASSERT_EQ(table.filled(), 4u);

    // A teleport, not a step. Nothing the old window held can be inside the new one, and a
    // plane-wise shift computation is exactly what gets this case wrong.
    EXPECT_EQ(table.setOrigin(400, 0, 0), 4u);
    EXPECT_EQ(table.filled(), 0u);
}

TEST_F(ToroidalTableTest, TheDirtyZoneIsEveryCoveredCellNothingHasFilled) {
    bringUp(4);
    table.setOrigin(0, 0, 0);

    uint32_t holes = table.forEachHole([](uint32_t, int32_t, int32_t, int32_t) {});
    EXPECT_EQ(holes, 64u) << "a fresh window is entirely dirty";

    for (int32_t y = 0; y < 4; ++y)
        for (int32_t z = 0; z < 4; ++z)
            for (int32_t x = 0; x < 4; ++x) table.bind(x, y, z);

    EXPECT_EQ(table.forEachHole([](uint32_t, int32_t, int32_t, int32_t) {}), 0u);

    table.setOrigin(1, 0, 0);

    // The shift exposed one plane, and the dirty zone is that plane and nothing else. This
    // is what the streamer reads its work list from, so an over-count here is 16 wasted
    // disk reads a step and an under-count is a hole that never fills.
    std::vector<int32_t> holeX;
    EXPECT_EQ(table.forEachHole([&](uint32_t, int32_t cx, int32_t, int32_t) {
        holeX.push_back(cx);
    }), 16u);
    for (int32_t x : holeX) EXPECT_EQ(x, 4);
}

TEST_F(ToroidalTableTest, ACellKeyRoundTripsThroughNegativeCoordinates) {
    int32_t x = 0, y = 0, z = 0;
    ToroidalTable::unpack(toroidalCellKey(-1, -70000, 123456), x, y, z);
    EXPECT_EQ(x, -1);
    EXPECT_EQ(y, -70000);
    EXPECT_EQ(z, 123456);

    // 0 is reserved for "empty", so no real cell may ever pack to it.
    EXPECT_NE(toroidalCellKey(0, 0, 0), 0ull);
}

// ===========================================================================
// THE UNCOMPRESSED CUBE. Needs a device for its pool, but everything asserted here is
// bookkeeping: which page index a sector's chunks land on, and what a shift drops.
// ===========================================================================
class ToroidalPageCacheTest : public test_utils::VoxelCodecTestBase {
protected:
    ToroidalPageCache pages;

    void bringUp(uint32_t cascades = 2, uint32_t dim = 8) {
        ToroidalPageCacheConfig config;
        config.cascades    = cascades;
        config.pageCubeDim = dim;
        ASSERT_TRUE(pages.initialize(cuda, config));
    }

    void TearDown() override {
        pages.destroy();
        VoxelCodecTestBase::TearDown();
    }
};

TEST_F(ToroidalPageCacheTest, ADimensionThatIsNotAWholeNumberOfSectorsIsRoundedDown) {
    ToroidalPageCacheConfig config;
    config.cascades    = 1;
    config.pageCubeDim = 10;              // 2.5 sectors an axis
    ASSERT_TRUE(pages.initialize(cuda, config));

    // 8, not 10. A sector has to land in an ALIGNED 4^3 block of the torus; at dim 10 the
    // block at sector 2 would straddle the wrap and half its chunks would be written into
    // the opposite face of the cube.
    EXPECT_EQ(pages.pageCubeDim(), 8u);
}

TEST_F(ToroidalPageCacheTest, ACascadeIsNeverGivenAWindowWiderThanItsWorld) {
    // A 64-chunk world is 2 units across at LOD5 and 1 at LOD6. A uniform 12^3 cube there
    // is 54 MiB apiece to hold a handful of occupied slots, which is what made a window
    // wide enough to contain the vista's box unaffordable in the first place.
    ToroidalPageCacheConfig config;
    config.cascades    = 8;
    config.pageCubeDim = 12;
    config.worldGridX  = 64;
    config.worldGridY  = 64;
    config.worldGridZ  = 64;
    ASSERT_TRUE(pages.initialize(cuda, config));

    EXPECT_EQ(pages.pageCubeDim(0), 12u);          // world 64 units, capped by the request
    EXPECT_EQ(pages.pageCubeDim(1), 12u);          // 32
    EXPECT_EQ(pages.pageCubeDim(2), 12u);          // 16
    EXPECT_EQ(pages.pageCubeDim(3), 8u);           // 8 units, rounded to whole sectors
    EXPECT_EQ(pages.pageCubeDim(4), 4u);           // 4
    EXPECT_EQ(pages.pageCubeDim(5), 4u);           // 2 -> one sector, the floor
    EXPECT_EQ(pages.pageCubeDim(7), 4u);           // 1 -> one sector

    EXPECT_EQ(pages.maxPageCubeDim(), 12u);

    // And the pool is the SUM of those, not cascades * max^3.
    size_t slots = 0;
    for (uint32_t lod = 0; lod < 8; ++lod) {
        const size_t d = pages.pageCubeDim(lod);
        slots += d * d * d;
    }
    EXPECT_EQ(pages.vramBytes(), slots * SVO_PAGE_VOXELS);
    EXPECT_LT(pages.vramBytes(), (size_t)8 * 12 * 12 * 12 * SVO_PAGE_VOXELS);
}

TEST_F(ToroidalPageCacheTest, ACascadeWindowAsWideAsItsWorldIsParkedOnTheWorldNotBesideIt) {
    ToroidalPageCacheConfig config;
    config.cascades    = 1;
    config.pageCubeDim = 8;
    config.worldGridX  = 8;
    config.worldGridY  = 8;
    config.worldGridZ  = 8;
    ASSERT_TRUE(pages.initialize(cuda, config));

    // The camera's half-extent puts the corner at -4. Unclamped the window would cover
    // [-4,4) -- four units of nothing and four of world -- and every sector under the half
    // that does not exist resolves as absent while half the world is never streamed.
    pages.setOrigin(0, -4, -4, -4);

    const compute::streaming::ToroidalTable* cube = pages.cube(0);
    ASSERT_NE(cube, nullptr);
    EXPECT_EQ(cube->originX(), 0);
    EXPECT_EQ(cube->originY(), 0);
    EXPECT_EQ(cube->originZ(), 0);
    EXPECT_TRUE(cube->covers(7, 7, 7));

    // And it does not run off the far side either.
    pages.setOrigin(0, 12, 12, 12);
    EXPECT_EQ(cube->originX(), 0) << "a window as wide as the world has exactly one place";
}

TEST_F(ToroidalPageCacheTest, ClaimingASectorHandsBackOnePageIndexPerOccupiedSlotInSlotOrder) {
    bringUp(1, 8);
    pages.setOrigin(0, 0, 0, 0);

    // Slots 0, 5 and 63: corner, an interior chunk, and the far corner.
    const uint64_t occupancy = (1ull << 0) | (1ull << 5) | (1ull << 63);

    std::vector<uint32_t> indices;
    ASSERT_TRUE(pages.claimSector(0, 0, 0, 0, occupancy, indices));
    ASSERT_EQ(indices.size(), 3u);

    // The container packs its chunks densely in ASCENDING SLOT ORDER and the decode kernel
    // ranks its own kept bit to find its destination, so entry i must be the i-th set bit.
    // Getting this backwards puts every chunk in the wrong page and nothing reports it.
    const CUdeviceptr base = pages.poolBase();
    EXPECT_EQ(pages.find(0, 0, 0, 0), base + (size_t)indices[0] * SVO_PAGE_VOXELS);

    // slot 5 is (x=1, z=1, y=0)
    EXPECT_EQ(pages.find(0, 1, 0, 1), base + (size_t)indices[1] * SVO_PAGE_VOXELS);

    // slot 63 is (x=3, z=3, y=3)
    EXPECT_EQ(pages.find(0, 3, 3, 3), base + (size_t)indices[2] * SVO_PAGE_VOXELS);

    // And nothing else in the sector was claimed: an unoccupied slot is not density.
    EXPECT_EQ(pages.find(0, 2, 0, 0), 0u)
        << "a chunk the container never held was reported resident";
}

TEST_F(ToroidalPageCacheTest, AClaimedSectorReleasedAgainLeavesNothingBehind) {
    bringUp(1, 8);
    pages.setOrigin(0, 0, 0, 0);

    const uint64_t occupancy = ~0ull;
    std::vector<uint32_t> indices;
    ASSERT_TRUE(pages.claimSector(0, 1, 0, 0, occupancy, indices));
    ASSERT_EQ(indices.size(), 64u);
    ASSERT_TRUE(pages.sectorAnswered(0, 1, 0, 0));

    // A decode that was claimed for and then failed. Leaving the slots bound would report
    // density that never arrived, which the mesher would measure as air.
    pages.releaseSector(0, 1, 0, 0, occupancy);

    EXPECT_FALSE(pages.sectorAnswered(0, 1, 0, 0));
    EXPECT_EQ(pages.find(0, 4, 0, 0), 0u);
    EXPECT_EQ(pages.find(0, 7, 3, 3), 0u);
}

TEST_F(ToroidalPageCacheTest, AnAbsentSectorIsAnsweredOnceAndStopsBeingProposed) {
    bringUp(1, 8);
    pages.setOrigin(0, 0, 0, 0);

    uint32_t before = pages.forEachDirtySector(0, [](int32_t, int32_t, int32_t) {});
    EXPECT_EQ(before, 8u) << "a fresh 8^3-chunk window is 2^3 sectors, all dirty";

    pages.markSectorAbsent(0, 0, 0, 0);

    // The bake wrote nothing there, and that is an ANSWER. Without it the sweep re-proposes
    // the same sector every tick for as long as the window covers it -- a queue that never
    // drains and a log that never stops.
    EXPECT_EQ(pages.forEachDirtySector(0, [](int32_t, int32_t, int32_t) {}), before - 1);
    EXPECT_EQ(pages.find(0, 0, 0, 0), 0u) << "absent must not mean resident";
}

TEST_F(ToroidalPageCacheTest, TheOriginSnapsToASectorSoACoveredSectorIsWhollyCovered) {
    bringUp(1, 8);

    // Asked for 3; a sector spans 4, so a window starting at 3 would half-cover the sector
    // at 0 and claimSector would have nowhere to put its low chunks.
    pages.setOrigin(0, 3, 3, 3);

    const compute::streaming::ToroidalTable* cube = pages.cube(0);
    ASSERT_NE(cube, nullptr);
    EXPECT_EQ(cube->originX() % (int32_t)kSectorEdge, 0);
    EXPECT_EQ(cube->originY() % (int32_t)kSectorEdge, 0);
    EXPECT_EQ(cube->originZ() % (int32_t)kSectorEdge, 0);

    std::vector<uint32_t> indices;
    EXPECT_TRUE(pages.claimSector(0, 0, 0, 0, ~0ull, indices));
    EXPECT_EQ(indices.size(), 64u);
}

TEST_F(ToroidalPageCacheTest, CascadesAreNestedSoOneOriginPerCascadeIsIndependent) {
    bringUp(2, 8);

    pages.setOrigin(0, 0, 0, 0);
    pages.setOrigin(1, 100, 0, 0);

    std::vector<uint32_t> indices;
    ASSERT_TRUE(pages.claimSector(0, 0, 0, 0, 1ull, indices));
    const uint32_t fine = indices[0];

    ASSERT_TRUE(pages.claimSector(1, 25, 0, 0, 1ull, indices));
    const uint32_t coarse = indices[0];

    // A cascade owns a contiguous run of the flat page index, so two cascades can never
    // hand out the same page -- which is what would happen if the cube were shared and only
    // the origin differed.
    EXPECT_NE(fine, coarse);
    EXPECT_NE(pages.find(0, 0, 0, 0), pages.find(1, 100, 0, 0));
    EXPECT_NE(pages.find(1, 100, 0, 0), 0u);

    // And cascade 1 knows nothing about cascade 0's cell, even though the coordinate is in
    // range for both tables.
    EXPECT_EQ(pages.find(1, 0, 0, 0), 0u);
}

// ===========================================================================
// THE COMPRESSED CUBE, and the double-buffered indirection over it.
// ===========================================================================
class SpatialBitstreamTest : public test_utils::VoxelCodecTestBase {
protected:
    GpuBitstreamCache cache;
    CUstream stream = nullptr;

    static constexpr size_t kRing = 1ull << 20;   // 1 MiB, so it wraps inside a test

    void bringUp(size_t compactionBudget = 64 * 1024) {
        GpuBitstreamCacheConfig config;
        config.bytes                 = kRing;
        config.cascades              = 2;
        config.sectorCubeDim         = 2;
        config.compactionBudgetBytes = compactionBudget;
        ASSERT_TRUE(cache.initialize(cuda, config));
        stream = cuda->getMainStream();
    }

    void TearDown() override {
        cache.destroy();
        VoxelCodecTestBase::TearDown();
    }

    struct Pinned {
        uint8_t* p = nullptr;
        explicit Pinned(size_t bytes) { cuMemAllocHost(reinterpret_cast<void**>(&p), bytes); }
        ~Pinned() { if (p) cuMemFreeHost(p); }
    };
};

TEST_F(SpatialBitstreamTest, ASectorBoundSpatiallyIsFoundByCellAndByKey) {
    bringUp();

    Pinned src(4096);
    ASSERT_NE(src.p, nullptr);

    const uint64_t key = makeBitstreamCacheKey(kEngineSectorStoreTag, makeSectorKey(0, 9));
    const CUdeviceptr at = cache.bindSector(0, 0, 0, 0, key, src.p, 4096, 12, stream);
    ASSERT_NE(at, 0u);

    size_t bytes = 0; uint32_t chunks = 0;
    EXPECT_EQ(cache.findSector(0, 0, 0, 0, bytes, chunks), at);
    EXPECT_EQ(bytes, 4096u);
    EXPECT_EQ(chunks, 12u);

    // Both indexes name the same bytes. They are not two caches: the key path is what a
    // re-bake invalidates through, and the spatial path is what the window reads.
    EXPECT_EQ(cache.find(key, bytes, chunks), at);
}

TEST_F(SpatialBitstreamTest, ACascadeCannotAnswerAnotherCascadesLookup) {
    bringUp();

    Pinned src(2048);
    ASSERT_NE(src.p, nullptr);

    ASSERT_NE(cache.bindSector(0, 1, 1, 1,
                               makeBitstreamCacheKey(kEngineSectorStoreTag, makeSectorKey(0, 1)),
                               src.p, 2048, 1, stream), 0u);

    size_t bytes = 0; uint32_t chunks = 0;
    EXPECT_NE(cache.findSector(0, 1, 1, 1, bytes, chunks), 0u);

    // Same cell coordinate, different cascade. Eleven nested windows over the same world
    // means this collision is the normal case, not a corner one.
    EXPECT_EQ(cache.findSector(1, 1, 1, 1, bytes, chunks), 0u);
}

TEST_F(SpatialBitstreamTest, ShiftingTheWindowUnbindsWhatLeftItAndNothingElse) {
    bringUp();

    Pinned src(1024);
    ASSERT_NE(src.p, nullptr);

    for (int32_t x = 0; x < 2; ++x) {
        ASSERT_NE(cache.bindSector(0, x, 0, 0,
                                   makeBitstreamCacheKey(kEngineSectorStoreTag,
                                                         makeSectorKey(0, (uint32_t)x)),
                                   src.p, 1024, 1, stream), 0u);
    }

    size_t bytes = 0; uint32_t chunks = 0;
    ASSERT_NE(cache.findSector(0, 0, 0, 0, bytes, chunks), 0u);
    ASSERT_NE(cache.findSector(0, 1, 0, 0, bytes, chunks), 0u);

    EXPECT_EQ(cache.setSectorOrigin(0, 1, 0, 0), 1u);

    EXPECT_EQ(cache.findSector(0, 0, 0, 0, bytes, chunks), 0u)
        << "a sector the window left was still answered for";
    EXPECT_NE(cache.findSector(0, 1, 0, 0, bytes, chunks), 0u)
        << "a sector still inside the window was dropped by the shift";
}

TEST_F(SpatialBitstreamTest, TheCursorLappingASectorTakesItsSpatialBindingWithIt) {
    bringUp();

    // Four entries of a third of the ring: the fourth laps the first. The ring reclaims by
    // POSITION, so a spatial entry left pointing into reclaimed bytes would decode whatever
    // landed there next -- terrain teleporting, with nothing logged.
    const size_t each = kRing / 3;
    Pinned src(each);
    ASSERT_NE(src.p, nullptr);

    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_NE(cache.bindSector(0, (int32_t)(i % 2), (int32_t)(i / 2), 0,
                                   makeBitstreamCacheKey(kEngineSectorStoreTag,
                                                         makeSectorKey(0, i)),
                                   src.p, each, 1, stream), 0u) << "bind " << i;
    }

    size_t bytes = 0; uint32_t chunks = 0;
    EXPECT_EQ(cache.findSector(0, 0, 0, 0, bytes, chunks), 0u)
        << "the ring lapped this container but the window still points at its bytes";
    EXPECT_NE(cache.findSector(0, 1, 1, 0, bytes, chunks), 0u);
}

TEST_F(SpatialBitstreamTest, InvalidatingAKeyAlsoTakesDownItsSpatialEntry) {
    bringUp();

    Pinned src(2048);
    ASSERT_NE(src.p, nullptr);

    const uint64_t key = makeBitstreamCacheKey(kEngineSectorStoreTag, makeSectorKey(0, 3));
    ASSERT_NE(cache.bindSector(0, 0, 1, 0, key, src.p, 2048, 4, stream), 0u);

    // A re-bake reaches the ring through the store's invalidation, which knows only the key.
    // If the spatial half survived it, the window would keep decoding last week's terrain.
    cache.invalidate(key);

    size_t bytes = 0; uint32_t chunks = 0;
    EXPECT_EQ(cache.find(key, bytes, chunks), 0u);
    EXPECT_EQ(cache.findSector(0, 0, 1, 0, bytes, chunks), 0u);
}

TEST_F(SpatialBitstreamTest, CompactionRelocatesAnAgeingEntryAndTheFlipIsWhatPublishesIt) {
    bringUp(/*compactionBudget*/ 128 * 1024);

    Pinned src(64 * 1024);
    ASSERT_NE(src.p, nullptr);

    const uint64_t key = makeBitstreamCacheKey(kEngineSectorStoreTag, makeSectorKey(0, 5));
    const CUdeviceptr first = cache.bindSector(0, 0, 0, 0, key, src.p, 64 * 1024, 8, stream);
    ASSERT_NE(first, 0u);

    // Age it into the rescue band by uploading past it. The band is
    // (capacity - 2*budget, capacity - budget] = (768 KiB, 896 KiB] here: old enough that
    // the cursor is about to lap it, young enough that a whole pass cannot reach it. The
    // entry's 64 KiB plus 24 * 32 KiB of filler puts the cursor at 832 KiB, so its age is
    // 832 KiB -- inside the band with a budget's clearance on either side. Too FEW fillers
    // and the pass finds nothing to rescue; too many and the entry is already past saving,
    // which is the miss this arithmetic exists to prevent in the engine.
    Pinned filler(32 * 1024);
    ASSERT_NE(filler.p, nullptr);
    for (uint32_t i = 0; i < 24; ++i) {
        ASSERT_NE(cache.upload(0x900 + i, filler.p, 32 * 1024, 1, stream), 0u) << "filler " << i;
    }

    size_t bytes = 0; uint32_t chunks = 0;
    const CUdeviceptr before = cache.findSector(0, 0, 0, 0, bytes, chunks);
    ASSERT_NE(before, 0u) << "the entry was lapped before it could be rescued; the band is wrong";

    ASSERT_TRUE(cache.beginCompaction(stream)) << "nothing was in the rescue band";
    EXPECT_TRUE(cache.compactionInFlight());

    // BEFORE THE FLIP the readers are still on the old offsets. That is the entire reason
    // the indirection is doubled: a decode already launched against `before` must not have
    // its input address changed underneath it.
    EXPECT_EQ(cache.findSector(0, 0, 0, 0, bytes, chunks), before)
        << "a compaction pass republished its offsets before the copies had landed";

    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    EXPECT_TRUE(cache.pollCompaction());
    EXPECT_FALSE(cache.compactionInFlight());

    const CUdeviceptr after = cache.findSector(0, 0, 0, 0, bytes, chunks);
    EXPECT_NE(after, 0u) << "the flip lost the entry it was rescuing";
    EXPECT_NE(after, before) << "the flip published the same offsets it started with";
    EXPECT_EQ(bytes, 64u * 1024);
    EXPECT_EQ(chunks, 8u);

    const GpuBitstreamCacheStats stats = cache.snapshot();
    EXPECT_EQ(stats.tableFlips, 1u);
    EXPECT_EQ(stats.relocatedEntries, 1u);
}

TEST_F(SpatialBitstreamTest, AnEmptyWindowHasNothingToCompactAndSaysSo) {
    bringUp();

    // Not an error and not a log line: the common case is a settled camera with a window
    // nowhere near the cursor, and a pass that fires anyway is pure copy bandwidth.
    EXPECT_FALSE(cache.beginCompaction(stream));
    EXPECT_FALSE(cache.compactionInFlight());
    EXPECT_FALSE(cache.pollCompaction());
}
