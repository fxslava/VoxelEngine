// Device-free: where a density victim comes from, now that PageResidencyPlanner
// is gone and the law lives beside the geometry zip in virtualGeometryFrame.
// The coordinator holds pages and applies operations; this suite holds the
// RELOCATED FUNCTIONS to the eviction order the geometry frame already obeys --
// fine before coarse, least-recently-visible before recently-seen, never a page
// this plan needs, never a parent with resident children.
//
// There is no per-cascade ceiling any more, so the density zip is as blind as
// the geometry one: it takes a victim when the pool has no free page and never
// because a cascade is "over its share". What protects the coarse horizon is
// the addition queue's coarse-first order, and nothing else.
//
// These are the laws the arena LRU and the coordinator victim search used to
// carry between them. They live in one place now, over both currencies, and a
// drift here is a hole in the world or a page handed to two owners.

#include <gtest/gtest.h>

#include "compute/memory/unifiedPagePool.h"
#include "compute/svo/cascadeBudgetCoordinator.h"
#include "compute/svo/virtualGeometryFrame.h"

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
using compute::svo::parentKeyOf;
using compute::svo::AdditionCandidate;
using compute::svo::buildAdditionQueue;
using compute::svo::buildEvictionQueue;
using compute::svo::EvictionCandidate;
using compute::svo::expandNeededAncestors;
using compute::svo::IGeometryLedger;
using compute::svo::NeededChunk;
using compute::svo::ResidentPage;
using compute::svo::ResidentPageView;
using compute::svo::zipDensity;

namespace {
    class FakeOwner : public ICascadePageOwner {
    public:
        std::unordered_set<PageKey> pinned;
        std::vector<PageKey>        revoked;

        bool mayEvict(PageKey key) const override { return pinned.count(key) == 0; }
        void onPageRevoked(PageKey key, uint32_t) override { revoked.push_back(key); }
    };

    class LedgerView final : public IGeometryLedger {
    public:
        explicit LedgerView(const CascadeBudgetCoordinator* ledger) : m_ledger(ledger) {}

        bool isResident(PageKey k) const override { return m_ledger->isResident(k); }
        void collectResidentPages(std::vector<ResidentPageView>&) const override {}

    private:
        const CascadeBudgetCoordinator* m_ledger;
    };

    struct PlanStats {
        uint64_t fundedFree       = 0;
        uint64_t fundedByEviction = 0;
        uint64_t refused          = 0;
    };

    class PlannerTest : public ::testing::Test {
    protected:
        UnifiedPagePool          pool;
        CascadeBudgetCoordinator co;
        FakeOwner                owner[compute::svo::SVO_MAX_LODS];
        PlanStats                planStats;

        void bringUp(uint32_t pages, uint32_t maxLod = 4) {
            pool.adopt(0, pages);

            CascadeBudgetConfig config;
            config.maxLod = maxLod;
            co.initialize(&pool, config);

            for (uint32_t lod = 0; lod < maxLod; ++lod) co.setOwner(lod, &owner[lod]);
        }

        static PageKey key(int32_t x, int32_t y, int32_t z, uint32_t lod) {
            return makePageKey(x, y, z, lod);
        }

        // The body of the deleted PageResidencyPlanner::plan(), assembled from the
        // functions it was dissolved into. If this drifts from GlobalPageManager::
        // planResidency() the suite is testing something the engine does not run.
        uint32_t plan(const std::vector<PageKey>& needed, uint32_t budget,
                      std::vector<PageOperation>& out) {
            out.clear();
            if (needed.empty()) return 0;

            std::vector<NeededChunk> chunks;
            chunks.reserve(needed.size());
            for (const PageKey k : needed) chunks.push_back({ k, 0.0f });

            expandNeededAncestors(chunks, co.maxLod());

            std::unordered_set<PageKey> neededSet;
            for (const NeededChunk& c : chunks) neededSet.insert(c.key);

            std::vector<AdditionCandidate> additions;
            const LedgerView view(&co);
            buildAdditionQueue(chunks, view, additions);

            std::vector<ResidentPage> resident;
            co.collectResidentPages(resident);

            std::vector<ResidentPageView> residentView;
            for (const ResidentPage& page : resident) {
                if (!page.ownerAllowsEviction) continue;
                residentView.push_back({ page.key, page.pageIndex, page.visibleFrame,
                                         page.residentChildren });
            }

            std::vector<EvictionCandidate> evictions;
            buildEvictionQueue(residentView, neededSet, evictions);

            if (zipDensity(additions, evictions, co.freePages(), budget, out) == 0) return 0;

            const uint32_t granted = co.applyOperations(out);

            for (const PageOperation& op : out) {
                if (!op.granted)     ++planStats.refused;
                else if (op.evicted) ++planStats.fundedByEviction;
                else                 ++planStats.fundedFree;
            }
            return granted;
        }

        uint32_t makeResident(PageKey k) {
            if (co.isResident(k)) return co.pageOf(k);

            std::vector<PageOperation> ops;
            plan(std::vector<PageKey>{ k }, UINT32_MAX, ops);
            return co.pageOf(k);
        }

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
    EXPECT_EQ(planStats.fundedByEviction, 0u)
        << "a pool with free pages funded an addition by taking one from somebody";
    EXPECT_GT(planStats.fundedFree, 0u);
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

    const uint64_t evictedBefore = planStats.fundedByEviction;

    ASSERT_NE(makeResident(key(9, 0, 0, 0)), kInvalidPage);

    EXPECT_EQ(residentTotal(), 4u) << "the pool grew, which it cannot";
    EXPECT_EQ(planStats.fundedByEviction, evictedBefore + 1u)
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
    plan(needed, UINT32_MAX, ops);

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
    const uint32_t granted = plan(needed, UINT32_MAX, ops);

    EXPECT_EQ(granted, 4u) << "a four page pool granted " << granted << " additions";
    EXPECT_EQ(residentTotal(), 4u);
    EXPECT_TRUE(co.validate());
}

TEST_F(PlannerTest, TheBudgetCapsTheBatchAheadOfSupply) {
    bringUp(16, 1);

    std::vector<PageKey> needed;
    for (int32_t i = 0; i < 16; ++i) needed.push_back(key(i, 0, 0, 0));

    std::vector<PageOperation> ops;
    EXPECT_EQ(plan(needed, 3u, ops), 3u);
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
        plan(needed, 8u, ops);

        if ((round % 17) == 0) co.beginFrame();

        ASSERT_TRUE(co.validate()) << "the ledger broke at round " << round;
    }
}
