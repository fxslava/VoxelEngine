// Device-free: the UDC's sector allocator and the two radix keys that drive it.
//
// Everything here is bookkeeping, and bookkeeping is where this class can fail invisibly.
// A swap that reassigns one extra slot still draws a plausible world -- the wrong sector's
// density lands somewhere the camera is not looking, and the counters all read healthy. So
// what is asserted is the part a picture cannot check:
//
//   * INDEX STABILITY. A sector that is neither added nor evicted keeps its slot across
//     any number of swaps. This is the mesher's whole spatial mapping and it is the one
//     property the design exists to provide.
//   * THE TRUNK RULE, in both directions. Additions build LOD10 before LOD0 and near
//     before far; evictions trim far LOD0 before near, and the trunk last.
//   * PENDING IS NOT RESIDENT. A reassigned slot answers as a hole until its decode is
//     published -- reporting it either as the new sector or as the old one is wrong, and
//     the two failures look nothing alike from the outside.
//   * FREE BEFORE EVICT. A pool with room spends no eviction.

#include <gtest/gtest.h>

#include "compute/streaming/sectorIndexPool.h"
#include "compute/streaming/sectorStreamKeys.h"

#include <algorithm>
#include <set>
#include <vector>

using compute::streaming::additionKeyDistance;
using compute::streaming::additionKeyLod;
using compute::streaming::evictionKeyDistance;
using compute::streaming::evictionKeyLod;
using compute::streaming::kNoSectorSlot;
using compute::streaming::kStreamKeyDistMax;
using compute::streaming::kStreamKeyFineBits;
using compute::streaming::makeAdditionKey;
using compute::streaming::makeEvictionKey;
using compute::streaming::SectorCell;
using compute::streaming::sectorDistance;
using compute::streaming::SectorIndexPool;
using compute::streaming::SectorSlotState;
using compute::streaming::SectorSwapJob;
using compute::streaming::SectorSwapPlan;
using compute::streaming::streamDistanceFine;
using compute::streaming::streamDistanceRing;
using compute::streaming::streamKeyPayload;

namespace {
    constexpr uint32_t kCascades = 11;

    // Every chunk of the sector written. What a dense container declares, and what
    // most of these tests want -- the sparse case has a test of its own.
    constexpr uint64_t kFullSector = ~0ull;

    // The camera at the origin of every cascade, which is all these tests need: the key
    // functions take the camera's sector cell per cascade, and the distances below are
    // measured from it.
    struct CameraSectors {
        int32_t at[kCascades][3] = {};
    };

    // Build an addition queue the way the sweep will: one key per candidate, payload
    // indexing the cell array, then sorted ascending.
    std::vector<uint64_t> additionQueue(const std::vector<SectorCell>& cells,
                                        const CameraSectors& camera) {
        std::vector<uint64_t> keys;
        keys.reserve(cells.size());

        for (uint32_t i = 0; i < cells.size(); ++i) {
            const SectorCell& c = cells[i];
            const int32_t* cam = camera.at[c.lod];
            keys.push_back(makeAdditionKey(c.lod,
                                           sectorDistance(c.sx, c.sy, c.sz,
                                                          cam[0], cam[1], cam[2]),
                                           i));
        }
        std::sort(keys.begin(), keys.end());
        return keys;
    }

    SectorSwapPlan planOver(const std::vector<uint64_t>& additions,
                            const std::vector<SectorCell>& cells,
                            const std::vector<uint64_t>& evictions, uint32_t maxJobs) {
        SectorSwapPlan plan;
        plan.additionKeys  = additions.data();
        plan.additionCount = static_cast<uint32_t>(additions.size());
        plan.cells         = cells.data();
        plan.cellCount     = static_cast<uint32_t>(cells.size());
        plan.evictionKeys  = evictions.empty() ? nullptr : evictions.data();
        plan.evictionCount = static_cast<uint32_t>(evictions.size());
        plan.maxJobs       = maxJobs;
        return plan;
    }

    // Seat cells and publish every job, so the pool ends up fully resident.
    uint32_t seatAndPublish(SectorIndexPool& pool, const std::vector<SectorCell>& cells,
                            const CameraSectors& camera, uint32_t maxJobs) {
        const std::vector<uint64_t> keys = additionQueue(cells, camera);
        const std::vector<uint64_t> none;

        std::vector<SectorSwapJob> jobs;
        const uint32_t n = pool.planSwap(planOver(keys, cells, none, maxJobs), jobs);
        for (const SectorSwapJob& job : jobs) EXPECT_TRUE(pool.publish(job.slot, kFullSector));
        return n;
    }
}

// ---- the keys --------------------------------------------------------------------

TEST(SectorStreamKeys, AdditionsBuildTheTrunkBeforeTheLeaves) {
    // One sector at every cascade, all at the same distance. Sorted, the coarse ones must
    // come out first -- that is the whole "instant coarse horizon" behaviour.
    std::vector<uint64_t> keys;
    for (uint32_t lod = 0; lod < kCascades; ++lod) keys.push_back(makeAdditionKey(lod, 7, lod));
    std::sort(keys.begin(), keys.end());

    for (uint32_t i = 0; i < kCascades; ++i) {
        EXPECT_EQ(additionKeyLod(keys[i]), kCascades - 1u - i)
            << "position " << i << " should hold LOD " << (kCascades - 1u - i);
    }
}

TEST(SectorStreamKeys, AdditionsGoNearToFarWithinOneCascade) {
    std::vector<uint64_t> keys;
    for (uint32_t d = 0; d < 32; ++d) keys.push_back(makeAdditionKey(4, 100u - d, d));
    std::sort(keys.begin(), keys.end());

    uint32_t previous = 0;
    for (const uint64_t key : keys) {
        const uint32_t distance = additionKeyDistance(key);
        EXPECT_GE(distance, previous);
        previous = distance;
    }
    EXPECT_EQ(additionKeyDistance(keys.front()), 100u - 31u);
}

TEST(SectorStreamKeys, EvictionsTrimTheLeavesAndTheTrunkGoesLast) {
    std::vector<uint64_t> keys;
    for (uint32_t lod = 0; lod < kCascades; ++lod) keys.push_back(makeEvictionKey(lod, 7, lod));
    std::sort(keys.begin(), keys.end());

    for (uint32_t i = 0; i < kCascades; ++i) {
        EXPECT_EQ(evictionKeyLod(keys[i]), i) << "position " << i << " should hold LOD " << i;
    }
}

TEST(SectorStreamKeys, EvictionsGoFarToNearWithinOneCascade) {
    std::vector<uint64_t> keys;
    for (uint32_t d = 0; d < 32; ++d) keys.push_back(makeEvictionKey(0, d, d));
    std::sort(keys.begin(), keys.end());

    uint32_t previous = kStreamKeyDistMax;
    for (const uint64_t key : keys) {
        const uint32_t distance = evictionKeyDistance(key);
        EXPECT_LE(distance, previous);
        previous = distance;
    }
    EXPECT_EQ(evictionKeyDistance(keys.front()), 31u);
}

// THE ONE ORDERING THAT MATTERS MOST, stated as the pair of queues it comes from: the
// nearest LOD0 sector is the LAST thing the eviction queue offers below the trunk, and the
// furthest is the first.
TEST(SectorStreamKeys, TheFurthestLeafIsSacrificedBeforeTheNearestOne) {
    // Not `near`/`far`: <windows.h> still defines both as empty macros, so a local by
    // either name expands to nothing and the error names a type rather than the line.
    const uint64_t farLeaf  = makeEvictionKey(0, 900, 1);
    const uint64_t nearLeaf = makeEvictionKey(0, 3, 2);
    const uint64_t trunk    = makeEvictionKey(10, 900, 3);

    std::vector<uint64_t> keys{ nearLeaf, trunk, farLeaf };
    std::sort(keys.begin(), keys.end());

    EXPECT_EQ(streamKeyPayload(keys[0]), 1u) << "the furthest LOD0 sector goes first";
    EXPECT_EQ(streamKeyPayload(keys[1]), 2u) << "then the nearest LOD0 sector";
    EXPECT_EQ(streamKeyPayload(keys[2]), 3u) << "and the trunk is the last resort";
}

TEST(SectorStreamKeys, TheDistanceMetricIsRingFirstThenExact) {
    // Two sectors in the same Chebyshev shell: the one nearer in true distance sorts first.
    const uint32_t axis     = sectorDistance(3, 0, 0, 0, 0, 0);   // ring 3, sq 9
    const uint32_t diagonal = sectorDistance(3, 3, 0, 0, 0, 0);   // ring 3, sq 18

    EXPECT_EQ(streamDistanceRing(axis), 3u);
    EXPECT_EQ(streamDistanceRing(diagonal), 3u);
    EXPECT_LT(streamDistanceFine(axis), streamDistanceFine(diagonal));
    EXPECT_LT(axis, diagonal);

    // And a nearer shell always beats a further one, however the fine halves land.
    EXPECT_LT(sectorDistance(2, 2, 2, 0, 0, 0), sectorDistance(3, 0, 0, 0, 0, 0));
}

TEST(SectorStreamKeys, ANegativeCoordinateIsTheSameDistanceAsItsMirror) {
    // A camera that walks off the world origin is the case a truncating divide gets wrong
    // elsewhere in this engine; here it is an absolute value, and it has to be symmetric.
    EXPECT_EQ(sectorDistance(-5, 0, 0, 0, 0, 0), sectorDistance(5, 0, 0, 0, 0, 0));
    EXPECT_EQ(sectorDistance(-2, -3, -4, 1, 1, 1), sectorDistance(4, 5, 6, 1, 1, 1));
}

// ---- the pool --------------------------------------------------------------------

TEST(SectorIndexPoolTest, ASlotOwnsSixtyFourContiguousPages) {
    EXPECT_EQ(SectorIndexPool::basePageOf(0), 0u);
    EXPECT_EQ(SectorIndexPool::basePageOf(1), 64u);
    EXPECT_EQ(SectorIndexPool::basePageOf(7), 448u);

    // 2 MiB a slot, which is the number every VRAM budget for this cache is quoted against.
    EXPECT_EQ(SectorIndexPool::vramBytesFor(1), 64ull * 32768ull);
    EXPECT_EQ(SectorIndexPool::vramBytesFor(512), 1024ull * 1024ull * 1024ull);
}

TEST(SectorIndexPoolTest, AnEmptyPoolSeatsFromTheFreeListAndSpendsNoEviction) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 8));

    CameraSectors camera;
    const std::vector<SectorCell> cells{
        { 0, 0, 0, 0 }, { 0, 1, 0, 0 }, { 1, 0, 0, 0 },
    };

    std::vector<SectorSwapJob> jobs;
    const std::vector<uint64_t> none;
    const uint32_t n = pool.planSwap(
        planOver(additionQueue(cells, camera), cells, none, 16), jobs);

    EXPECT_EQ(n, 3u);
    EXPECT_EQ(pool.freeSlots(), 5u);
    EXPECT_EQ(pool.pendingSectors(), 3u);
    EXPECT_EQ(pool.residentSectors(), 0u);
    EXPECT_EQ(pool.stats().jobsFromEviction, 0u) << "a pool with room must evict nothing";

    for (const SectorSwapJob& job : jobs) EXPECT_TRUE(job.tookFromFreeList);
}

TEST(SectorIndexPoolTest, APendingSlotReadsAsAHoleUntilItIsPublished) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 4));

    CameraSectors camera;
    const std::vector<SectorCell> cells{ { 0, 2, 3, 4 } };

    std::vector<SectorSwapJob> jobs;
    const std::vector<uint64_t> none;
    ASSERT_EQ(pool.planSwap(planOver(additionQueue(cells, camera), cells, none, 4), jobs), 1u);

    // Bound, but not readable. The sweep must not re-propose it; the pager must call it a
    // hole. Those are two different questions and they have two different answers.
    EXPECT_EQ(pool.find(0, 2, 3, 4), kNoSectorSlot);
    EXPECT_FALSE(pool.holds(0, 2, 3, 4));
    EXPECT_TRUE(pool.claimed(0, 2, 3, 4));
    EXPECT_EQ(pool.stateOf(jobs[0].slot), SectorSlotState::Pending);

    ASSERT_TRUE(pool.publish(jobs[0].slot, kFullSector));
    EXPECT_EQ(pool.find(0, 2, 3, 4), jobs[0].slot);
    EXPECT_EQ(pool.residentSectors(), 1u);
    EXPECT_EQ(pool.pendingSectors(), 0u);
}

// EMPTY HAS THREE ANSWERS, and a sector slot is where two of them meet: the slot is
// allocated whole, 64 pages, but the container that filled it may have written six.
TEST(SectorIndexPoolTest, ASparseSectorTellsProvedEmptyApartFromNotHereYet) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 2));

    CameraSectors camera;
    const std::vector<SectorCell> cells{ { 0, 0, 0, 0 } };

    std::vector<SectorSwapJob> jobs;
    const std::vector<uint64_t> none;
    ASSERT_EQ(pool.planSwap(planOver(additionQueue(cells, camera), cells, none, 4), jobs), 1u);

    uint32_t page = 0;

    // Pending: EVERY chunk is a hole, including ones the container will never write. The
    // mask is not consulted because nothing has been written yet.
    EXPECT_EQ(pool.findChunk(0, 0, 0, 0, 5, page),
              SectorIndexPool::ChunkResidency::Hole);

    // The bake wrote chunks 0, 5 and 63 and nothing else.
    const uint64_t sparse = (1ull << 0) | (1ull << 5) | (1ull << 63);
    ASSERT_TRUE(pool.publish(jobs[0].slot, sparse));

    EXPECT_EQ(pool.findChunk(0, 0, 0, 0, 5, page),
              SectorIndexPool::ChunkResidency::Page);
    EXPECT_EQ(page, SectorIndexPool::basePageOf(jobs[0].slot) + 5u);

    EXPECT_EQ(pool.findChunk(0, 0, 0, 0, 63, page),
              SectorIndexPool::ChunkResidency::Page);
    EXPECT_EQ(page, SectorIndexPool::basePageOf(jobs[0].slot) + 63u);

    // PROVED EMPTY, not missing. Covering this with a coarser ancestor double-draws it and
    // re-requesting it waits on bytes that were never written.
    EXPECT_EQ(pool.findChunk(0, 0, 0, 0, 1, page),
              SectorIndexPool::ChunkResidency::Absent);
    EXPECT_EQ(page, UINT32_MAX) << "Absent must hand back no page at all";

    // A sector nobody has streamed is a HOLE, and that is the third answer.
    EXPECT_EQ(pool.findChunk(0, 4, 4, 4, 0, page),
              SectorIndexPool::ChunkResidency::Hole);

    EXPECT_EQ(pool.occupancyOf(jobs[0].slot), sparse);
}

TEST(SectorIndexPoolTest, AnAbandonedSlotGivesBackItsIndexAndForgetsItsCell) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 4));

    CameraSectors camera;
    const std::vector<SectorCell> cells{ { 0, 1, 1, 1 } };

    std::vector<SectorSwapJob> jobs;
    const std::vector<uint64_t> none;
    ASSERT_EQ(pool.planSwap(planOver(additionQueue(cells, camera), cells, none, 4), jobs), 1u);

    ASSERT_TRUE(pool.abandon(jobs[0].slot));

    // Both halves matter. The slot has to come back, and the cell has to become askable
    // again -- a refused decode that left the cell claimed would make it unrequestable for
    // as long as the window covered it.
    EXPECT_EQ(pool.freeSlots(), 4u);
    EXPECT_FALSE(pool.claimed(0, 1, 1, 1));
    EXPECT_EQ(pool.pendingSectors(), 0u);
}

// THE INVARIANT THE WHOLE DESIGN EXISTS FOR.
TEST(SectorIndexPoolTest, ASectorNeitherAddedNorEvictedKeepsItsIndex) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 6));

    CameraSectors camera;

    // Six resident sectors: two coarse ones near the camera, four LOD0 ones spread out.
    const std::vector<SectorCell> initial{
        { 5, 0, 0, 0 }, { 5, 1, 0, 0 },
        { 0, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 9, 0, 0 }, { 0, 12, 0, 0 },
    };
    ASSERT_EQ(seatAndPublish(pool, initial, camera, 16), 6u);
    ASSERT_EQ(pool.freeSlots(), 0u);

    // Remember where everything landed.
    std::vector<uint32_t> before;
    for (const SectorCell& c : initial) before.push_back(pool.find(c.lod, c.sx, c.sy, c.sz));

    // Now ask for two new sectors with a full pool. Eviction candidates: everything.
    const std::vector<SectorCell> wanted{ { 0, 2, 0, 0 }, { 0, 3, 0, 0 } };

    std::vector<uint64_t> evictions;
    pool.collectEvictionCandidates(camera.at, [](const SectorCell&) { return false; },
                                   evictions);
    std::sort(evictions.begin(), evictions.end());

    std::vector<SectorSwapJob> jobs;
    ASSERT_EQ(pool.planSwap(
        planOver(additionQueue(wanted, camera), wanted, evictions, 16), jobs), 2u);

    // The two furthest LOD0 sectors are what paid for it -- 12 then 9, in that order.
    ASSERT_EQ(jobs.size(), 2u);
    EXPECT_EQ(jobs[0].evicted.lod, 0u);
    EXPECT_EQ(jobs[0].evicted.sx, 12);
    EXPECT_EQ(jobs[1].evicted.sx, 9);

    // AND EVERYTHING ELSE IS EXACTLY WHERE IT WAS. Both coarse sectors, and the two near
    // LOD0 ones, still answer with the slot index they were given before the swap.
    for (size_t i = 0; i < initial.size(); ++i) {
        const SectorCell& c = initial[i];
        if (c.sx == 12 || c.sx == 9) continue;   // these two were the ones evicted
        EXPECT_EQ(pool.find(c.lod, c.sx, c.sy, c.sz), before[i])
            << "LOD " << c.lod << " sector " << c.sx << " moved";
    }
}

TEST(SectorIndexPoolTest, TheTrunkIsTheLastThingEvicted) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 4));

    CameraSectors camera;

    // One sector at LOD10 sitting far from the camera, three near LOD0 ones. The coarse
    // one is both the furthest AND the most protected: distance loses to cascade, which is
    // the whole of "MSB is LOD".
    const std::vector<SectorCell> initial{
        { 10, 40, 0, 0 }, { 0, 1, 0, 0 }, { 0, 2, 0, 0 }, { 0, 3, 0, 0 },
    };
    ASSERT_EQ(seatAndPublish(pool, initial, camera, 16), 4u);

    std::vector<uint64_t> evictions;
    pool.collectEvictionCandidates(camera.at, [](const SectorCell&) { return false; },
                                   evictions);
    std::sort(evictions.begin(), evictions.end());
    ASSERT_EQ(evictions.size(), 4u);

    // Three LOD0 sectors, far to near, and only then the trunk.
    EXPECT_EQ(evictionKeyLod(evictions[0]), 0u);
    EXPECT_EQ(evictionKeyLod(evictions[1]), 0u);
    EXPECT_EQ(evictionKeyLod(evictions[2]), 0u);
    EXPECT_EQ(evictionKeyLod(evictions[3]), 10u);

    SectorCell first{};
    ASSERT_TRUE(pool.cellOf(streamKeyPayload(evictions[0]), first));
    EXPECT_EQ(first.sx, 3) << "the furthest LOD0 sector is offered first";

    SectorCell last{};
    ASSERT_TRUE(pool.cellOf(streamKeyPayload(evictions[3]), last));
    EXPECT_EQ(last.lod, 10u) << "the trunk is offered last however far away it is";
}

TEST(SectorIndexPoolTest, AProtectedCellIsNeverOfferedForEviction) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 4));

    CameraSectors camera;
    const std::vector<SectorCell> initial{
        { 0, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 20, 0, 0 }, { 0, 21, 0, 0 },
    };
    ASSERT_EQ(seatAndPublish(pool, initial, camera, 16), 4u);

    // The predicate the streamer will actually pass: "the window still covers this". Here,
    // anything within 2 sectors of the camera. Without it, the two near sectors are
    // evicted and re-requested on the next sweep, forever -- which is the cycle this
    // parameter exists to prevent.
    std::vector<uint64_t> evictions;
    const uint32_t n = pool.collectEvictionCandidates(
        camera.at, [](const SectorCell& c) { return c.sx <= 2; }, evictions);

    EXPECT_EQ(n, 2u);
    for (const uint64_t key : evictions) {
        SectorCell cell{};
        ASSERT_TRUE(pool.cellOf(streamKeyPayload(key), cell));
        EXPECT_GT(cell.sx, 2) << "a covered cell was offered up";
    }
}

TEST(SectorIndexPoolTest, APendingSlotIsNeverAnEvictionCandidate) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 3));

    CameraSectors camera;
    const std::vector<SectorCell> cells{ { 0, 0, 0, 0 }, { 0, 5, 0, 0 }, { 0, 9, 0, 0 } };

    std::vector<SectorSwapJob> jobs;
    const std::vector<uint64_t> none;
    ASSERT_EQ(pool.planSwap(planOver(additionQueue(cells, camera), cells, none, 8), jobs), 3u);

    // All three are pending: their decodes are queued into those very pages. Handing one to
    // a second decode races two kernels into one 2 MiB region.
    std::vector<uint64_t> evictions;
    EXPECT_EQ(pool.collectEvictionCandidates(
                  camera.at, [](const SectorCell&) { return false; }, evictions), 0u);

    ASSERT_TRUE(pool.publish(jobs[1].slot, kFullSector));
    EXPECT_EQ(pool.collectEvictionCandidates(
                  camera.at, [](const SectorCell&) { return false; }, evictions), 1u);
}

TEST(SectorIndexPoolTest, ADuplicateAdditionCostsNoSlot) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 4));

    CameraSectors camera;
    const std::vector<SectorCell> cells{
        { 0, 1, 1, 1 }, { 0, 1, 1, 1 }, { 0, 1, 1, 1 }, { 0, 2, 2, 2 },
    };

    std::vector<SectorSwapJob> jobs;
    const std::vector<uint64_t> none;
    const uint32_t n = pool.planSwap(
        planOver(additionQueue(cells, camera), cells, none, 8), jobs);

    EXPECT_EQ(n, 2u) << "three keys naming one cell must seat it once";
    EXPECT_EQ(pool.freeSlots(), 2u);
    EXPECT_EQ(pool.stats().additionsAlreadyHeld, 2u);
}

TEST(SectorIndexPoolTest, TheJobCountNeverExceedsTheTicksBudget) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 64));

    CameraSectors camera;
    std::vector<SectorCell> cells;
    for (int32_t i = 0; i < 40; ++i) cells.push_back({ 0, i, 0, 0 });

    std::vector<SectorSwapJob> jobs;
    const std::vector<uint64_t> none;
    EXPECT_EQ(pool.planSwap(planOver(additionQueue(cells, camera), cells, none, 7), jobs), 7u);
    EXPECT_EQ(jobs.size(), 7u);
    EXPECT_EQ(pool.freeSlots(), 57u);
}

TEST(SectorIndexPoolTest, AStarvedAdditionSeatsNothingAndSaysSo) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 2));

    CameraSectors camera;
    const std::vector<SectorCell> initial{ { 0, 0, 0, 0 }, { 0, 1, 0, 0 } };
    ASSERT_EQ(seatAndPublish(pool, initial, camera, 8), 2u);

    // Full pool, and every resident cell protected: nothing may be evicted.
    std::vector<uint64_t> evictions;
    ASSERT_EQ(pool.collectEvictionCandidates(
                  camera.at, [](const SectorCell&) { return true; }, evictions), 0u);

    const std::vector<SectorCell> wanted{ { 0, 7, 0, 0 }, { 0, 8, 0, 0 } };
    std::vector<SectorSwapJob> jobs;
    EXPECT_EQ(pool.planSwap(
        planOver(additionQueue(wanted, camera), wanted, evictions, 8), jobs), 0u);

    EXPECT_EQ(pool.stats().additionsStarved, 2u);
    EXPECT_EQ(pool.residentSectors(), 2u) << "a starved swap must disturb nothing";
    EXPECT_NE(pool.find(0, 0, 0, 0), kNoSectorSlot);
    EXPECT_NE(pool.find(0, 1, 0, 0), kNoSectorSlot);
}

TEST(SectorIndexPoolTest, AStaleEvictionKeyIsSkippedRatherThanTrusted) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 2));

    CameraSectors camera;
    const std::vector<SectorCell> initial{ { 0, 0, 0, 0 }, { 0, 1, 0, 0 } };
    ASSERT_EQ(seatAndPublish(pool, initial, camera, 8), 2u);

    std::vector<uint64_t> evictions;
    pool.collectEvictionCandidates(camera.at, [](const SectorCell&) { return false; },
                                   evictions);
    std::sort(evictions.begin(), evictions.end());
    ASSERT_EQ(evictions.size(), 2u);

    // Something else released one of the two behind the queue's back. The swap must notice
    // rather than reassign a slot that is now free-listed and about to be handed out twice.
    ASSERT_TRUE(pool.release(0, 1, 0, 0));

    const std::vector<SectorCell> wanted{ { 0, 4, 0, 0 } };
    std::vector<SectorSwapJob> jobs;
    ASSERT_EQ(pool.planSwap(
        planOver(additionQueue(wanted, camera), wanted, evictions, 8), jobs), 1u);

    // Seated off the free list the release produced, so no eviction key was consumed at all
    // -- and the surviving sector is untouched.
    EXPECT_TRUE(jobs[0].tookFromFreeList);
    EXPECT_NE(pool.find(0, 0, 0, 0), kNoSectorSlot);
}

TEST(SectorIndexPoolTest, TwoCascadesMayHoldTheSameSectorCoordinate) {
    // The maps are split per cascade, and a coordinate means a different volume at each --
    // folding them onto one key would let LOD0's sector 3 answer LOD5's lookup, which is
    // the same class of failure the bitstream cache's store tag exists to prevent.
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 4));

    CameraSectors camera;
    const std::vector<SectorCell> cells{ { 0, 3, 3, 3 }, { 5, 3, 3, 3 } };
    ASSERT_EQ(seatAndPublish(pool, cells, camera, 8), 2u);

    const uint32_t fine   = pool.find(0, 3, 3, 3);
    const uint32_t coarse = pool.find(5, 3, 3, 3);

    EXPECT_NE(fine, kNoSectorSlot);
    EXPECT_NE(coarse, kNoSectorSlot);
    EXPECT_NE(fine, coarse);
}

TEST(SectorIndexPoolTest, ClearReturnsEverySlotAndForgetsEveryCell) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 4));

    CameraSectors camera;
    const std::vector<SectorCell> cells{ { 0, 0, 0, 0 }, { 1, 0, 0, 0 }, { 2, 0, 0, 0 } };
    ASSERT_EQ(seatAndPublish(pool, cells, camera, 8), 3u);

    pool.clear();

    EXPECT_EQ(pool.freeSlots(), 4u);
    EXPECT_EQ(pool.residentSectors(), 0u);
    EXPECT_EQ(pool.pendingSectors(), 0u);
    for (const SectorCell& c : cells) EXPECT_FALSE(pool.claimed(c.lod, c.sx, c.sy, c.sz));
}

// Every slot handed out is handed out ONCE. A double-issue is the failure that makes two
// sectors share 2 MiB, and it is invisible from any single lookup.
TEST(SectorIndexPoolTest, NoSlotIsEverIssuedTwiceAcrossManySwaps) {
    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, 16));

    CameraSectors camera;

    for (int32_t round = 0; round < 12; ++round) {
        std::vector<SectorCell> wanted;
        for (int32_t i = 0; i < 6; ++i) wanted.push_back({ 0, round * 6 + i, 0, 0 });

        std::vector<uint64_t> evictions;
        pool.collectEvictionCandidates(camera.at, [](const SectorCell&) { return false; },
                                       evictions);
        std::sort(evictions.begin(), evictions.end());

        std::vector<SectorSwapJob> jobs;
        pool.planSwap(planOver(additionQueue(wanted, camera), wanted, evictions, 6), jobs);

        std::set<uint32_t> issued;
        for (const SectorSwapJob& job : jobs) {
            EXPECT_TRUE(issued.insert(job.slot).second)
                << "slot " << job.slot << " was issued twice in round " << round;
            EXPECT_TRUE(pool.publish(job.slot, kFullSector));
        }

        // The map and the slot array cannot drift: every resident slot names a cell that
        // resolves back to it.
        std::vector<SectorIndexPool::SlotSnapshot> live;
        pool.snapshot(live);
        for (const SectorIndexPool::SlotSnapshot& s : live) {
            if (s.state != SectorSlotState::Resident) continue;
            EXPECT_EQ(pool.find(s.cell.lod, s.cell.sx, s.cell.sy, s.cell.sz), s.slot);
        }

        EXPECT_EQ(pool.residentSectors() + pool.pendingSectors() + pool.freeSlots(), 16u);
    }
}
