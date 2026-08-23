// Device-free: where a victim comes from, now that the ledger refuses to look
// for one. The coordinator holds pages and applies operations; this suite holds
// the PLANNER to the eviction order the geometry frame already obeys -- fine
// before coarse, least-recently-visible before recently-seen, never a page this
// plan needs, never a parent with resident children.
//
// These are the laws the arena LRU and the coordinator victim search used to
// carry between them. They live in one place now, over both currencies, and a
// drift here is a hole in the world or a page handed to two owners.

#include <gtest/gtest.h>

#include "compute/memory/unifiedPagePool.h"
#include "compute/svo/cascadeBudgetCoordinator.h"
#include "compute/svo/pageResidencyPlanner.h"

#include <unordered_set>
#include <vector>

using compute::memory::kInvalidPage;
using compute::memory::UnifiedPagePool;
using compute::svo::CascadeBudgetConfig;
using compute::svo::CascadeBudgetCoordinator;
using compute::svo::ICascadePageOwner;
using compute::svo::makePageKey;
using compute::svo::PageKey;
using compute::svo::pageKeyLod;
using compute::svo::PageOperation;
using compute::svo::PageResidencyPlanner;
using compute::svo::parentKeyOf;

namespace {
    class FakeOwner : public ICascadePageOwner {
    public:
        std::unordered_set<PageKey> pinned;
        std::vector<PageKey>        revoked;

        bool mayEvict(PageKey key) const override { return pinned.count(key) == 0; }
        void onPageRevoked(PageKey key, uint32_t) override { revoked.push_back(key); }
    };

    class PlannerTest : public ::testing::Test {
    protected:
        UnifiedPagePool          pool;
        CascadeBudgetCoordinator co;
        PageResidencyPlanner     planner;
        FakeOwner                owner[compute::svo::SVO_MAX_LODS];

        void bringUp(uint32_t pages, uint32_t maxLod = 4) {
            pool.adopt(0, pages);

            CascadeBudgetConfig config;
            config.maxLod = maxLod;
            co.initialize(&pool, config);

            for (uint32_t lod = 0; lod < maxLod; ++lod) co.setOwner(lod, &owner[lod]);
            planner.attach(&co);
        }

        static PageKey key(int32_t x, int32_t y, int32_t z, uint32_t lod) {
            return makePageKey(x, y, z, lod);
        }

        uint32_t makeResident(PageKey k) { return planner.acquireFor(k); }

        uint32_t residentTotal() const {
            uint32_t n = 0;
            for (uint32_t lod = 0; lod < co.maxLod(); ++lod) n += co.residentPages(lod);
            return n;
        }
    };
}

TEST_F(PlannerTest, AnAdditionWithHeadroomEvictsNothing) {
    bringUp(16);

    const PageKey leaf = key(0, 0, 0, 0);
    ASSERT_NE(makeResident(leaf), kInvalidPage);

    EXPECT_TRUE(co.isResident(leaf));
    EXPECT_EQ(planner.stats().fundedByEviction, 0u)
        << "a pool with free pages funded an addition by taking one from somebody";
    EXPECT_GT(planner.stats().fundedFree, 0u);
}

TEST_F(PlannerTest, ThePlanBringsInTheWholeAncestorChain) {
    bringUp(16);

    const PageKey leaf = key(4, 4, 4, 0);
    ASSERT_NE(makeResident(leaf), kInvalidPage);

    for (PageKey k = leaf; pageKeyLod(k) + 1u < co.maxLod(); k = parentKeyOf(k)) {
        EXPECT_TRUE(co.isResident(parentKeyOf(k)))
            << "LOD" << pageKeyLod(parentKeyOf(k)) << " ancestor is missing, so the leaf is an "
               "orphan and the pyramid has a hole above it";
    }
}

TEST_F(PlannerTest, TheLedgerRefusesAnOrphanRatherThanWalkingTheChainItself) {
    bringUp(16);

    std::vector<PageOperation> ops(1);
    ops[0].addKey = key(4, 4, 4, 0);

    EXPECT_EQ(co.applyOperations(ops), 0u);
    EXPECT_FALSE(ops[0].granted)
        << "the ledger completed an ancestor chain on its own -- planning is the planner's job "
           "and a passive ledger must refuse what it was not asked for";
    EXPECT_EQ(co.stats().orphanRefusals, 1u);
}

TEST_F(PlannerTest, AFullPoolFundsOneAdditionWithExactlyOneVictim) {
    bringUp(4, 1);

    for (int32_t i = 0; i < 4; ++i) ASSERT_NE(makeResident(key(i, 0, 0, 0)), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);
    ASSERT_EQ(residentTotal(), 4u);

    const uint64_t evictedBefore = planner.stats().fundedByEviction;

    ASSERT_NE(makeResident(key(9, 0, 0, 0)), kInvalidPage);

    EXPECT_EQ(residentTotal(), 4u) << "the pool grew, which it cannot";
    EXPECT_EQ(planner.stats().fundedByEviction, evictedBefore + 1u)
        << "one addition took more than one victim";
}

TEST_F(PlannerTest, TheLeastRecentlyVisiblePageIsTakenFirst) {
    bringUp(4, 1);

    const PageKey cold = key(0, 0, 0, 0);
    for (int32_t i = 0; i < 4; ++i) ASSERT_NE(makeResident(key(i, 0, 0, 0)), kInvalidPage);

    co.beginFrame();
    for (int32_t i = 1; i < 4; ++i) ASSERT_TRUE(co.noteVisible(key(i, 0, 0, 0)));

    ASSERT_NE(makeResident(key(9, 0, 0, 0)), kInvalidPage);

    EXPECT_FALSE(co.isResident(cold))
        << "the page nobody has looked at since an older frame survived, and one that was "
           "visible this frame was taken instead";
}

TEST_F(PlannerTest, DetailIsSurrenderedBeforeCoverage) {
    bringUp(3, 3);

    const PageKey leaf = key(0, 0, 0, 0);
    ASSERT_NE(makeResident(leaf), kInvalidPage);
    ASSERT_EQ(residentTotal(), 3u) << "the chain should have filled the pool exactly";
    ASSERT_EQ(pool.freePages(), 0u);

    ASSERT_NE(makeResident(key(8, 8, 8, 2)), kInvalidPage);

    EXPECT_FALSE(co.isResident(leaf))
        << "the finest page was not the first to go, so coverage is being sacrificed to detail";
}

TEST_F(PlannerTest, APageThisPlanNeedsIsNeverItsOwnVictim) {
    bringUp(4, 1);

    for (int32_t i = 0; i < 4; ++i) ASSERT_NE(makeResident(key(i, 0, 0, 0)), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    std::vector<PageKey> needed;
    for (int32_t i = 0; i < 4; ++i) needed.push_back(key(i, 0, 0, 0));
    needed.push_back(key(9, 0, 0, 0));

    std::vector<PageOperation> ops;
    planner.plan(needed, UINT32_MAX, ops);

    for (const PageOperation& op : ops) {
        if (!op.evicts()) continue;
        EXPECT_EQ(std::count(needed.begin(), needed.end(), op.evictKey), 0)
            << "the plan chose a victim it had just asked for -- the two queues overlap";
    }
}

TEST_F(PlannerTest, AParentWithResidentChildrenIsNeverAVictim) {
    bringUp(4, 2);

    const PageKey leaf   = key(0, 0, 0, 0);
    const PageKey parent = parentKeyOf(leaf);
    ASSERT_NE(makeResident(leaf), kInvalidPage);
    ASSERT_TRUE(co.isResident(parent));
    ASSERT_EQ(co.residentChildren(parent), 1u);

    for (int32_t i = 1; pool.freePages() > 0 && i < 64; ++i) makeResident(key(i, 0, 0, 1));
    ASSERT_EQ(pool.freePages(), 0u);

    makeResident(key(30, 30, 30, 1));

    EXPECT_TRUE(co.isResident(parent))
        << "a page with a resident child was evicted, which orphans the child and leaves the "
           "ancestor walk reading past a hole";
}

TEST_F(PlannerTest, APinnedPageIsRefusedByItsOwnerAndSurvives) {
    bringUp(4, 1);

    const PageKey pinned = key(0, 0, 0, 0);
    for (int32_t i = 0; i < 4; ++i) ASSERT_NE(makeResident(key(i, 0, 0, 0)), kInvalidPage);

    owner[0].pinned.insert(pinned);

    for (int32_t i = 9; i < 12; ++i) makeResident(key(i, 0, 0, 0));

    EXPECT_TRUE(co.isResident(pinned)) << "the owner vetoed the eviction and it happened anyway";
}

TEST_F(PlannerTest, AnEmptyPoolWithNothingEvictableRefusesRatherThanCorrupting) {
    bringUp(2, 1);

    for (int32_t i = 0; i < 2; ++i) ASSERT_NE(makeResident(key(i, 0, 0, 0)), kInvalidPage);
    owner[0].pinned.insert(key(0, 0, 0, 0));
    owner[0].pinned.insert(key(1, 0, 0, 0));

    EXPECT_EQ(makeResident(key(7, 0, 0, 0)), kInvalidPage);
    EXPECT_EQ(residentTotal(), 2u);
    EXPECT_TRUE(co.validate());
}

TEST_F(PlannerTest, ARevokedPageIsReportedToItsOwnerExactlyOnce) {
    bringUp(4, 1);

    for (int32_t i = 0; i < 4; ++i) ASSERT_NE(makeResident(key(i, 0, 0, 0)), kInvalidPage);
    ASSERT_TRUE(owner[0].revoked.empty());

    ASSERT_NE(makeResident(key(9, 0, 0, 0)), kInvalidPage);

    ASSERT_EQ(owner[0].revoked.size(), 1u)
        << "the mirror was told about a different number of evictions than happened";
    EXPECT_FALSE(co.isResident(owner[0].revoked.front()));
}

TEST_F(PlannerTest, ABatchIsBoundedBySupplyAndGrantsAPrefix) {
    bringUp(4, 1);

    std::vector<PageKey> needed;
    for (int32_t i = 0; i < 16; ++i) needed.push_back(key(i, 0, 0, 0));

    std::vector<PageOperation> ops;
    const uint32_t granted = planner.plan(needed, UINT32_MAX, ops);

    EXPECT_EQ(granted, 4u) << "a four page pool granted " << granted << " additions";
    EXPECT_EQ(residentTotal(), 4u);
    EXPECT_TRUE(co.validate());
}

TEST_F(PlannerTest, TheBudgetCapsTheBatchAheadOfSupply) {
    bringUp(16, 1);

    std::vector<PageKey> needed;
    for (int32_t i = 0; i < 16; ++i) needed.push_back(key(i, 0, 0, 0));

    std::vector<PageOperation> ops;
    EXPECT_EQ(planner.plan(needed, 3u, ops), 3u);
    EXPECT_EQ(residentTotal(), 3u);
}

TEST_F(PlannerTest, EveryInvariantSurvivesAChurnOfPlans) {
    bringUp(12, 3);

    for (int32_t round = 0; round < 200; ++round) {
        std::vector<PageKey> needed;
        for (int32_t i = 0; i < 3; ++i) {
            needed.push_back(key((round * 7 + i * 3) % 9, round % 5, i, round % 3));
        }

        std::vector<PageOperation> ops;
        planner.plan(needed, 8u, ops);

        if ((round % 17) == 0) co.beginFrame();

        ASSERT_TRUE(co.validate()) << "the ledger broke at round " << round;
    }
}
