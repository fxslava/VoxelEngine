#include <gtest/gtest.h>

#include "compute/memory/unifiedPagePool.h"
#include "compute/svo/cascadeBudgetCoordinator.h"

#include <random>
#include <unordered_set>
#include <vector>

using compute::memory::kInvalidPage;
using compute::memory::UnifiedPagePool;
using compute::svo::CascadeBudgetConfig;
using compute::svo::CascadeBudgetCoordinator;
using compute::svo::EvictedPage;
using compute::svo::ICascadePageOwner;
using compute::svo::makePageKey;
using compute::svo::PageGrant;
using compute::svo::PageKey;
using compute::svo::pageKeyLod;
using compute::svo::pageKeyX;
using compute::svo::pageKeyY;
using compute::svo::pageKeyZ;
using compute::svo::parentKeyOf;
using compute::svo::signExtend20;

namespace {
    class FakeOwner : public ICascadePageOwner {
    public:
        std::unordered_set<PageKey> pinned;
        std::vector<PageKey>        revoked;

        bool mayEvict(PageKey key) const override { return pinned.count(key) == 0; }
        void onPageRevoked(PageKey key, uint32_t) override { revoked.push_back(key); }
    };

    class CascadeBudgetTest : public ::testing::Test {
    protected:
        UnifiedPagePool          pool;
        CascadeBudgetCoordinator co;
        FakeOwner                owner[compute::svo::SVO_MAX_LODS];

        void bringUp(uint32_t pages, uint32_t maxLod = 4, bool ruthless = true) {
            pool.adopt( 0, pages);

            CascadeBudgetConfig config;
            config.maxLod           = maxLod;
            config.ruthlessEviction = ruthless;
            co.initialize(&pool, config);

            for (uint32_t lod = 0; lod < maxLod; ++lod) co.setOwner(lod, &owner[lod]);
        }

        uint32_t request(PageKey key, PageGrant* outGrant = nullptr) {
            uint32_t page = kInvalidPage;
            const PageGrant grant = co.requestPage(key, page);
            if (outGrant) *outGrant = grant;
            return page;
        }

        uint32_t residentTotal() const {
            uint32_t n = 0;
            for (uint32_t lod = 0; lod < co.maxLod(); ++lod) n += co.residentPages(lod);
            return n;
        }
    };

}

TEST(PageKeyTest, RoundTripsEveryFieldIncludingNegativeCoordinates) {
    struct Case { int32_t x, y, z; uint32_t lod; };
    const Case cases[] = {
        { 0, 0, 0, 0 },
        { 1, 2, 3, 4 },
        { -1, -1, -1, 0 },
        { -1, 5, -9, 7 },
        { 524287, -524288, 12345, 10 },
        { -524288, 524287, -524288, 14 },
    };

    for (const Case& c : cases) {
        const PageKey k = makePageKey(c.x, c.y, c.z, c.lod);
        EXPECT_EQ(pageKeyX(k), c.x)     << "x lost for (" << c.x << "," << c.y << "," << c.z << ")";
        EXPECT_EQ(pageKeyY(k), c.y)     << "y lost";
        EXPECT_EQ(pageKeyZ(k), c.z)     << "z lost";
        EXPECT_EQ(pageKeyLod(k), c.lod) << "lod lost";
    }
}

TEST(PageKeyTest, DistinctChunksNeverCollide) {
    std::unordered_set<PageKey> seen;
    uint32_t count = 0;

    for (int32_t x = -4; x <= 4; ++x)
    for (int32_t y = -4; y <= 4; ++y)
    for (int32_t z = -4; z <= 4; ++z)
    for (uint32_t lod = 0; lod < 11; ++lod) {
        EXPECT_TRUE(seen.insert(makePageKey(x, y, z, lod)).second)
            << "collision at (" << x << "," << y << "," << z << ") lod " << lod;
        ++count;
    }
    EXPECT_EQ(seen.size(), count);
}

TEST(PageKeyTest, SignExtensionRecoversTheFullNegativeRange) {
    EXPECT_EQ(signExtend20(0u), 0);
    EXPECT_EQ(signExtend20(1u), 1);
    EXPECT_EQ(signExtend20(0x7FFFFu), 524287);
    EXPECT_EQ(signExtend20(0x80000u), -524288);
    EXPECT_EQ(signExtend20(0xFFFFFu), -1);
    EXPECT_EQ(signExtend20(0xFFFFFFFFFFFFFull), -1) << "bits above the field must be ignored";
}

TEST(PageKeyTest, ParentIsAFloorHalvingAndSiblingsAgreeOnIt) {
    EXPECT_EQ(parentKeyOf(makePageKey(0, 0, 0, 0)), makePageKey(0, 0, 0, 1));
    EXPECT_EQ(parentKeyOf(makePageKey(1, 1, 1, 0)), makePageKey(0, 0, 0, 1));
    EXPECT_EQ(parentKeyOf(makePageKey(-1, -1, -1, 0)), makePageKey(-1, -1, -1, 1));
    EXPECT_EQ(parentKeyOf(makePageKey(-2, -2, -2, 0)), makePageKey(-1, -1, -1, 1));

    EXPECT_NE(parentKeyOf(makePageKey(-1, 0, 0, 0)), parentKeyOf(makePageKey(0, 0, 0, 0)));
    EXPECT_EQ(parentKeyOf(makePageKey(-3, 0, 0, 0)), makePageKey(-2, 0, 0, 1));

    PageKey k = makePageKey(37, -19, 6, 0);
    for (uint32_t lod = 1; lod <= 6; ++lod) {
        k = parentKeyOf(k);
        EXPECT_EQ(pageKeyLod(k), lod);
    }
    EXPECT_EQ(k, makePageKey(37 >> 6, -19 >> 6, 6 >> 6, 6));
}

TEST_F(CascadeBudgetTest, AGrantBringsInTheWholeAncestorChain) {
    bringUp( 64,  4);

    const PageKey leaf = makePageKey(5, 3, 9, 0);
    PageGrant grant{};
    ASSERT_NE(request(leaf, &grant), kInvalidPage);
    EXPECT_EQ(grant, PageGrant::Granted);

    EXPECT_EQ(residentTotal(), 4u);
    PageKey k = leaf;
    for (uint32_t lod = 0; lod < 4; ++lod) {
        EXPECT_TRUE(co.isResident(k)) << "LOD" << lod << " of the chain is missing";
        EXPECT_EQ(pageKeyLod(k), lod);
        if (lod + 1 < 4) k = parentKeyOf(k);
    }
    EXPECT_EQ(co.stats().ancestorGrants, 3u);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, AllocatingALeafIncrementsItsParentsResidentChildren) {
    bringUp(64, 4);

    const PageKey a      = makePageKey(0, 0, 0, 0);
    const PageKey b      = makePageKey(1, 0, 0, 0);
    const PageKey parent = parentKeyOf(a);
    ASSERT_EQ(parentKeyOf(b), parent);

    ASSERT_NE(request(a), kInvalidPage);
    EXPECT_EQ(co.residentChildren(parent), 1u);

    ASSERT_NE(request(b), kInvalidPage);
    EXPECT_EQ(co.residentChildren(parent), 2u) << "the second sibling did not register";

    ASSERT_NE(request(makePageKey(64, 0, 0, 0)), kInvalidPage);
    EXPECT_EQ(co.residentChildren(parent), 2u);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, ReleasingALeafDecrementsItsParentsResidentChildren) {
    bringUp(64, 4);

    const PageKey a      = makePageKey(0, 0, 0, 0);
    const PageKey b      = makePageKey(1, 0, 0, 0);
    const PageKey parent = parentKeyOf(a);

    ASSERT_NE(request(a), kInvalidPage);
    ASSERT_NE(request(b), kInvalidPage);
    ASSERT_EQ(co.residentChildren(parent), 2u);

    EXPECT_TRUE(co.releasePage(a));
    EXPECT_EQ(co.residentChildren(parent), 1u);

    EXPECT_TRUE(co.releasePage(b));
    EXPECT_EQ(co.residentChildren(parent), 0u) << "the parent should be a leaf again";
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, APageWithResidentChildrenCannotBeReleasedByItsOwner) {
    bringUp(64, 4);

    const PageKey leaf   = makePageKey(0, 0, 0, 0);
    const PageKey parent = parentKeyOf(leaf);
    ASSERT_NE(request(leaf), kInvalidPage);

    EXPECT_FALSE(co.releasePage(parent)) << "releasing it would orphan the leaf below it";
    EXPECT_TRUE(co.isResident(parent));

    EXPECT_TRUE(co.releasePage(leaf));
    EXPECT_TRUE(co.releasePage(parent));
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, TheVictimSearchStrictlyIgnoresEntriesWithResidentChildren) {
    bringUp( 4,  4);

    const PageKey leaf = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(leaf), kInvalidPage);
    ASSERT_EQ(residentTotal(), 4u);
    ASSERT_EQ(pool.freePages(), 0u);

    for (PageKey k = parentKeyOf(leaf); ; k = parentKeyOf(k)) {
        EXPECT_GT(co.residentChildren(k), 0u);
        if (pageKeyLod(k) == 3) break;
    }

    co.beginFrame();

    const PageKey sibling = makePageKey(1, 0, 0, 0);
    PageGrant grant{};
    ASSERT_NE(request(sibling, &grant), kInvalidPage);
    EXPECT_EQ(grant, PageGrant::GrantedByEviction);

    EXPECT_FALSE(co.isResident(leaf)) << "the leaf should have been the victim";
    EXPECT_TRUE(co.isResident(sibling));
    EXPECT_TRUE(co.isResident(parentKeyOf(leaf))) << "an ancestor was evicted; the pyramid is holed";

    EXPECT_EQ(co.stats().evictions[0], 1u);
    for (uint32_t lod = 1; lod < 4; ++lod) {
        EXPECT_EQ(co.stats().evictions[lod], 0u) << "an ancestor at LOD" << lod << " was taken";
    }
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, AnAncestorIsSkippedByTheSearchRatherThanEvicted) {
    bringUp( 4,  4);

    const PageKey leaf = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(leaf), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    co.beginFrame();
    owner[0].pinned.insert(leaf);

    const uint64_t skipsBefore = co.stats().pyramidSkips;

    PageGrant grant{};
    EXPECT_EQ(request(makePageKey(9000, 0, 0, 3), &grant), kInvalidPage);
    EXPECT_EQ(grant, PageGrant::Denied)
        << "with the leaf pinned there is no lawful victim, so this must refuse";

    EXPECT_GT(co.stats().pyramidSkips, skipsBefore)
        << "the search never rejected an ancestor, so it was not enforcing the pyramid";

    EXPECT_EQ(residentTotal(), 4u);
    PageKey k = leaf;
    for (uint32_t lod = 0; lod < 4; ++lod) {
        EXPECT_TRUE(co.isResident(k)) << "LOD" << lod << " was evicted despite holding a child";
        if (lod + 1 < 4) k = parentKeyOf(k);
    }
    for (uint32_t lod = 0; lod < 4; ++lod) EXPECT_EQ(co.stats().evictions[lod], 0u);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, EvictingTheLastChildMakesTheParentEvictableAgain) {
    bringUp(64, 4);

    const PageKey leaf   = makePageKey(0, 0, 0, 0);
    const PageKey parent = parentKeyOf(leaf);
    ASSERT_NE(request(leaf), kInvalidPage);
    ASSERT_EQ(co.residentChildren(parent), 1u);

    ASSERT_TRUE(co.releasePage(leaf));

    EXPECT_EQ(co.residentChildren(parent), 0u);
    EXPECT_TRUE(co.isResident(parent));
    EXPECT_TRUE(co.releasePage(parent)) << "with no children it must now be releasable";
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, AChainThatCannotBeCompletedLeavesNothingBehind) {
    bringUp( 3,  4);

    PageGrant grant{};
    EXPECT_EQ(request(makePageKey(0, 0, 0, 0), &grant), kInvalidPage);
    EXPECT_EQ(grant, PageGrant::Denied);

    EXPECT_EQ(residentTotal(), 0u) << "a partial chain survived the refusal";
    EXPECT_EQ(pool.pagesInUse(), 0u) << "the rollback leaked pages";
    EXPECT_EQ(pool.freePages(), 3u);
    EXPECT_EQ(co.stats().rollbacks, 1u);
    EXPECT_EQ(co.stats().rolledBackPages, 3u) << "three levels were funded before the refusal";
    EXPECT_EQ(co.stats().denials[0], 1u);
    EXPECT_EQ(pool.stats().badReleases, 0u);
    EXPECT_TRUE(co.validate());
    EXPECT_TRUE(pool.validate());
}

TEST_F(CascadeBudgetTest, RollbackKeepsAncestorsThatWereAlreadyResident) {
    bringUp( 5,  4);

    const PageKey first = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(first), kInvalidPage);
    ASSERT_EQ(residentTotal(), 4u);

    co.beginFrame();
    for (uint32_t lod = 0; lod < 4; ++lod) owner[lod].pinned.insert(
        lod == 0 ? first : parentKeyOf(makePageKey(0, 0, 0, lod - 1)));

    PageGrant grant{};
    EXPECT_EQ(request(makePageKey(1000, 0, 0, 0), &grant), kInvalidPage);
    EXPECT_EQ(grant, PageGrant::Denied);

    EXPECT_EQ(residentTotal(), 4u) << "the surviving chain lost pages to another chunk's rollback";
    PageKey k = first;
    for (uint32_t lod = 0; lod < 4; ++lod) {
        EXPECT_TRUE(co.isResident(k)) << "LOD" << lod << " of the untouched chain was rolled back";
        if (lod + 1 < 4) k = parentKeyOf(k);
    }
    EXPECT_EQ(pool.stats().badReleases, 0u);
    EXPECT_TRUE(co.validate());
    EXPECT_TRUE(pool.validate());
}

TEST_F(CascadeBudgetTest, AChainInFlightIsNotItsOwnVictim) {
    bringUp( 4,  4);

    PageGrant grant{};
    const uint32_t page = request(makePageKey(7, 7, 7, 0), &grant);

    EXPECT_NE(page, kInvalidPage) << "the chain cannibalised itself";
    EXPECT_EQ(grant, PageGrant::Granted);
    EXPECT_EQ(residentTotal(), 4u);
    EXPECT_EQ(co.stats().evictions[0] + co.stats().evictions[1]
            + co.stats().evictions[2] + co.stats().evictions[3], 0u)
        << "a chain on an empty pool should not have evicted anything";
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, InvisiblePagesAreTakenBeforeVisibleOnes) {
    bringUp( 8,  2);

    const PageKey seen   = makePageKey(0, 0, 0, 0);
    const PageKey unseen = makePageKey(1, 0, 0, 0);
    ASSERT_NE(request(seen), kInvalidPage);
    ASSERT_NE(request(unseen), kInvalidPage);

    ASSERT_NE(request(makePageKey(100, 0, 0, 0)), kInvalidPage);
    ASSERT_NE(request(makePageKey(102, 0, 0, 0)), kInvalidPage);
    ASSERT_NE(request(makePageKey(101, 0, 0, 0)), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);
    ASSERT_EQ(co.stats().evictions[0], 0u) << "the fill itself evicted; the test proves nothing";

    co.beginFrame();
    ASSERT_TRUE(co.noteVisible(seen));

    EvictedPage victim;
    uint32_t page = kInvalidPage;
    const PageGrant grant = co.requestPage(makePageKey(-50, 0, 0, 0), page, &victim);
    ASSERT_EQ(grant, PageGrant::GrantedByEviction);

    EXPECT_FALSE(victim.wasVisible) << "a visible page was taken while invisible ones remained";
    EXPECT_TRUE(co.isResident(seen));
    EXPECT_EQ(co.stats().ruthless[0], 0u);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, AVisibleLeafIsSacrificedToFundADistantRoot) {
    bringUp( 4,  4,  true);

    const PageKey nearLeaf = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(nearLeaf), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    co.beginFrame();
    PageKey k = nearLeaf;
    for (uint32_t lod = 0; lod < 4; ++lod) { ASSERT_TRUE(co.noteVisible(k)); k = parentKeyOf(k); }

    const PageKey distantRoot = makePageKey(9000, 0, 0, 3);
    EvictedPage victim;
    uint32_t page = kInvalidPage;
    const PageGrant grant = co.requestPage(distantRoot, page, &victim);

    ASSERT_EQ(grant, PageGrant::GrantedByEviction);
    EXPECT_NE(page, kInvalidPage);
    EXPECT_TRUE(co.isResident(distantRoot));

    EXPECT_EQ(victim.lod, 0u);
    EXPECT_EQ(victim.key, nearLeaf);
    EXPECT_TRUE(victim.wasVisible);
    EXPECT_EQ(co.stats().ruthless[0], 1u);
    EXPECT_FALSE(co.isResident(nearLeaf));
    EXPECT_TRUE(co.isResident(parentKeyOf(nearLeaf))) << "an ancestor was taken before the leaf";

    EXPECT_LE(victim.lod, pageKeyLod(distantRoot));
    EXPECT_EQ(co.stats().directionViolations, 0u);

    EXPECT_EQ(owner[0].revoked.size(), 1u);
    EXPECT_EQ(owner[0].revoked.front(), nearLeaf);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, VisibleDetailIsSurrenderedBeforeInvisibleCoverage) {
    bringUp( 4,  2,  true);

    const PageKey detail = makePageKey(0, 0, 0, 0);
    const PageKey other  = makePageKey(2, 0, 0, 0);
    ASSERT_NE(request(detail), kInvalidPage);
    ASSERT_NE(request(other),  kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    const PageKey coverage = parentKeyOf(other);
    ASSERT_TRUE(co.releasePage(other));
    ASSERT_EQ(co.residentChildren(coverage), 0u);

    const PageKey horizon = makePageKey(5000, 0, 0, 1);
    ASSERT_NE(request(horizon), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);
    ASSERT_EQ(co.stats().evictions[0] + co.stats().evictions[1], 0u)
        << "the fill itself evicted; the test proves nothing";

    co.beginFrame();
    ASSERT_TRUE(co.noteVisible(detail));

    EvictedPage victim;
    uint32_t page = kInvalidPage;
    const PageGrant grant = co.requestPage(makePageKey(6000, 0, 0, 1), page, &victim);
    ASSERT_EQ(grant, PageGrant::GrantedByEviction);

    EXPECT_EQ(victim.lod, 0u) << "coverage was surrendered while detail was still resident";
    EXPECT_EQ(victim.key, detail);
    EXPECT_TRUE(victim.wasVisible);
    EXPECT_EQ(co.stats().ruthless[0], 1u);

    EXPECT_TRUE(co.isResident(coverage));
    EXPECT_TRUE(co.isResident(horizon));
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, AFineRequestNeverTakesACoarserPage) {
    bringUp( 4,  4);

    const PageKey leaf = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(leaf), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    co.beginFrame();

    owner[0].pinned.insert(leaf);

    PageGrant grant{};
    EXPECT_EQ(request(makePageKey(500, 0, 0, 0), &grant), kInvalidPage);
    EXPECT_EQ(grant, PageGrant::Denied);

    EXPECT_EQ(co.stats().directionViolations, 0u);
    for (uint32_t lod = 1; lod < 4; ++lod) EXPECT_EQ(co.stats().evictions[lod], 0u);
    EXPECT_TRUE(co.isResident(leaf)) << "THE ONE RULE was overridden by pressure";
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, RuthlessnessOffRefusesRatherThanTakingAVisiblePage) {
    bringUp( 4,  4,  false);

    const PageKey leaf = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(leaf), kInvalidPage);

    co.beginFrame();
    PageKey k = leaf;
    for (uint32_t lod = 0; lod < 4; ++lod) { ASSERT_TRUE(co.noteVisible(k)); k = parentKeyOf(k); }

    PageGrant grant{};
    EXPECT_EQ(request(makePageKey(9000, 0, 0, 3), &grant), kInvalidPage);
    EXPECT_EQ(grant, PageGrant::Denied);
    EXPECT_EQ(co.stats().ruthless[0], 0u);
    EXPECT_TRUE(co.isResident(leaf));
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, AGrantIsVisibleAndCannotBeTakenInTheSameFrame) {
    bringUp( 5,  4);

    co.beginFrame();
    const PageKey first = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(first), kInvalidPage);
    EXPECT_TRUE(co.isVisible(first)) << "asking for a page IS seeing it";

    PageGrant grant{};
    request(makePageKey(1, 0, 0, 0), &grant);
    EXPECT_TRUE(co.isResident(first)) << "a page granted this frame was evicted in the same frame";
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, WithNoVisibilitySignalVictimsStillRotate) {
    bringUp( 4,  1);

    for (int32_t i = 0; i < 4; ++i) ASSERT_NE(request(makePageKey(i, 0, 0, 0)), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    for (int32_t i = 0; i < 4; ++i) {
        ASSERT_NE(request(makePageKey(100 + i, 0, 0, 0)), kInvalidPage);
    }

    for (int32_t i = 0; i < 4; ++i) {
        EXPECT_FALSE(co.isResident(makePageKey(i, 0, 0, 0)))
            << "chunk " << i << " survived four evictions from a four-page cache: the search "
               "is recycling one position instead of rotating";
    }
    for (int32_t i = 0; i < 4; ++i) EXPECT_TRUE(co.isResident(makePageKey(100 + i, 0, 0, 0)));
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, AnOperationDoesNotEvictThePagesItHasAlreadyTaken) {
    bringUp( 4,  1);

    std::vector<PageKey> taken;
    {
        compute::svo::AllocationTransaction tx(co);
        for (int32_t i = 0; i < 4; ++i) {
            const PageKey k = makePageKey(i, 0, 0, 0);
            ASSERT_NE(request(k), kInvalidPage) << "chunk " << i;
            taken.push_back(k);
        }
        EXPECT_EQ(co.protectedPages(), 4u);
        EXPECT_TRUE(co.inTransaction());

        PageGrant grant{};
        EXPECT_EQ(request(makePageKey(99, 0, 0, 0), &grant), kInvalidPage);
        EXPECT_EQ(grant, PageGrant::Denied);

        for (const PageKey k : taken) {
            EXPECT_TRUE(co.isResident(k)) << "the operation evicted one of its own pages";
        }
    }

    EXPECT_EQ(co.protectedPages(), 0u);
    EXPECT_FALSE(co.inTransaction());
    for (const PageKey k : taken) EXPECT_TRUE(co.isResident(k));

    co.beginFrame();
    PageGrant grant{};
    EXPECT_NE(request(makePageKey(99, 0, 0, 0), &grant), kInvalidPage);
    EXPECT_EQ(grant, PageGrant::GrantedByEviction);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, TransactionsNestAndOnlyTheOutermostLiftsImmunity) {
    bringUp(8, 1);

    {
        compute::svo::AllocationTransaction outer(co);
        ASSERT_NE(request(makePageKey(0, 0, 0, 0)), kInvalidPage);
        {
            compute::svo::AllocationTransaction inner(co);
            ASSERT_NE(request(makePageKey(1, 0, 0, 0)), kInvalidPage);
            EXPECT_EQ(co.protectedPages(), 2u);
        }

        EXPECT_TRUE(co.inTransaction());
        EXPECT_EQ(co.protectedPages(), 2u);
    }
    EXPECT_FALSE(co.inTransaction());
    EXPECT_EQ(co.protectedPages(), 0u);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, AnOpportunisticRequestNeverEvictsAnything) {
    bringUp( 3,  1);

    for (int32_t i = 0; i < 3; ++i) ASSERT_NE(request(makePageKey(i, 0, 0, 0)), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    co.beginFrame();

    uint32_t page = kInvalidPage;
    const PageGrant grant = co.requestPage(makePageKey(50, 0, 0, 0), page, nullptr,
                                           compute::svo::RequestMode::Opportunistic);
    EXPECT_EQ(grant, PageGrant::Denied);
    EXPECT_EQ(page, kInvalidPage);

    EXPECT_EQ(residentTotal(), 3u) << "an unrequested sibling displaced a requested page";
    for (uint32_t lod = 0; lod < co.maxLod(); ++lod) EXPECT_EQ(co.stats().evictions[lod], 0u);
    for (int32_t i = 0; i < 3; ++i) EXPECT_TRUE(co.isResident(makePageKey(i, 0, 0, 0)));
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, AnOpportunisticRequestLandsWhileThereIsRoomToSpare) {
    UnifiedPagePool bigPool;
    bigPool.adopt(0, 8);

    CascadeBudgetConfig config;
    config.maxLod = 1;

    config.opportunisticReserve = 2;

    CascadeBudgetCoordinator opp;
    opp.initialize(&bigPool, config);

    uint32_t page = kInvalidPage;
    for (int32_t i = 0; i < 5; ++i) {
        ASSERT_EQ(opp.requestPage(makePageKey(i, 0, 0, 0), page), PageGrant::Granted);
    }
    ASSERT_EQ(bigPool.freePages(), 3u);

    EXPECT_EQ(opp.requestPage(makePageKey(60, 0, 0, 0), page, nullptr,
                              compute::svo::RequestMode::Opportunistic),
              PageGrant::Granted);
    ASSERT_EQ(bigPool.freePages(), 2u);

    EXPECT_EQ(opp.requestPage(makePageKey(61, 0, 0, 0), page, nullptr,
                              compute::svo::RequestMode::Opportunistic),
              PageGrant::Denied);
    EXPECT_EQ(bigPool.freePages(), 2u) << "the reserve was spent";
    EXPECT_TRUE(opp.validate());
}

TEST_F(CascadeBudgetTest, ReplaceInvisibleTakesColdPagesAndNeverOneOnScreen) {
    bringUp( 4,  1);

    for (int32_t i = 0; i < 4; ++i) ASSERT_NE(request(makePageKey(i, 0, 0, 0)), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    co.beginFrame();
    ASSERT_TRUE(co.noteVisible(makePageKey(0, 0, 0, 0)));
    ASSERT_TRUE(co.noteVisible(makePageKey(1, 0, 0, 0)));

    for (int32_t i = 0; i < 2; ++i) {
        uint32_t page = kInvalidPage;
        const PageGrant grant = co.requestPage(makePageKey(50 + i, 0, 0, 0), page, nullptr,
                                               compute::svo::RequestMode::ReplaceInvisible);
        EXPECT_EQ(grant, PageGrant::GrantedByEviction) << "sibling " << i << " was dropped";
        EXPECT_NE(page, kInvalidPage);
    }

    EXPECT_TRUE(co.isResident(makePageKey(0, 0, 0, 0))) << "a visible page was displaced";
    EXPECT_TRUE(co.isResident(makePageKey(1, 0, 0, 0))) << "a visible page was displaced";
    EXPECT_FALSE(co.isResident(makePageKey(2, 0, 0, 0)));
    EXPECT_FALSE(co.isResident(makePageKey(3, 0, 0, 0)));
    EXPECT_EQ(co.stats().ruthless[0], 0u) << "the ruthless pass ran for an unrequested chunk";

    uint32_t page = kInvalidPage;
    EXPECT_EQ(co.requestPage(makePageKey(60, 0, 0, 0), page, nullptr,
                             compute::svo::RequestMode::ReplaceInvisible),
              PageGrant::Denied);
    EXPECT_TRUE(co.isResident(makePageKey(0, 0, 0, 0)));
    EXPECT_TRUE(co.isResident(makePageKey(1, 0, 0, 0)));

    EXPECT_EQ(co.requestPage(makePageKey(61, 0, 0, 0), page), PageGrant::GrantedByEviction);
    EXPECT_EQ(co.stats().ruthless[0], 1u);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, ABatchDoesNotDisplaceTheSiblingsItJustTook) {
    bringUp( 4,  1);

    for (int32_t i = 0; i < 4; ++i) ASSERT_NE(request(makePageKey(i, 0, 0, 0)), kInvalidPage);
    co.beginFrame();
    ASSERT_EQ(pool.freePages(), 0u);

    std::vector<PageKey> batch;
    {
        compute::svo::AllocationTransaction faultScope(co);
        for (int32_t i = 0; i < 4; ++i) {
            const PageKey k = makePageKey(50 + i, 0, 0, 0);
            uint32_t page = kInvalidPage;
            ASSERT_EQ(co.requestPage(k, page, nullptr,
                                     compute::svo::RequestMode::ReplaceInvisible),
                      PageGrant::GrantedByEviction) << "sibling " << i;
            batch.push_back(k);
        }

        for (const PageKey k : batch) {
            EXPECT_TRUE(co.isResident(k)) << "the batch evicted a sibling it had already taken";
        }

        uint32_t page = kInvalidPage;
        EXPECT_EQ(co.requestPage(makePageKey(60, 0, 0, 0), page, nullptr,
                                 compute::svo::RequestMode::ReplaceInvisible),
                  PageGrant::Denied);
    }
    for (const PageKey k : batch) EXPECT_TRUE(co.isResident(k));
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, EveryInvariantSurvivesRandomisedChurn) {
    bringUp( 96,  4);

    std::mt19937 rng(20260821);
    std::vector<PageKey> live;

    for (int step = 0; step < 40000; ++step) {
        if (step % 300 == 0) co.beginFrame();

        const uint32_t roll = rng() % 100;

        if (roll < 60) {
            const int32_t x = static_cast<int32_t>(rng() % 16) - 8;
            const int32_t y = static_cast<int32_t>(rng() % 8) - 4;
            const int32_t z = static_cast<int32_t>(rng() % 16) - 8;
            const uint32_t lod = rng() % co.maxLod();

            const PageKey key = makePageKey(x, y, z, lod);
            uint32_t page = kInvalidPage;
            EvictedPage victim;
            const PageGrant grant = co.requestPage(key, page, &victim);

            if (grant == PageGrant::GrantedByEviction) {
                ASSERT_LE(victim.lod, lod) << "the directional rule was violated";
            }
            if (grant != PageGrant::Denied) live.push_back(key);
        } else if (roll < 80 && !live.empty()) {
            co.noteVisible(live[rng() % live.size()]);
        } else if (!live.empty()) {
            const size_t i = rng() % live.size();
            co.releasePage(live[i]);
            live[i] = live.back();
            live.pop_back();
        }

        if (step % 97 == 0 && !live.empty()) {
            const PageKey k = live[rng() % live.size()];
            FakeOwner& o = owner[pageKeyLod(k)];
            if (o.pinned.count(k)) o.pinned.erase(k); else o.pinned.insert(k);
        }
    }

    EXPECT_TRUE(co.validate())  << "the ledger or the pyramid is inconsistent after churn";
    EXPECT_TRUE(pool.validate()) << "the free ring is inconsistent after churn";
    EXPECT_EQ(co.stats().directionViolations, 0u);
    EXPECT_EQ(pool.stats().badReleases, 0u);
    EXPECT_EQ(residentTotal(), pool.pagesInUse()) << "the ledger and the pool disagree";

    EXPECT_GT(co.stats().evictions[0], 0u)  << "no eviction ever happened";
    EXPECT_GT(co.stats().pyramidSkips, 0u)  << "the pyramid rule was never exercised";
    EXPECT_GT(co.stats().ancestorGrants, 0u) << "no ancestor chain was ever built";
}

TEST(UnifiedPagePoolTest, HandsOutPagesFifoAndWrapsItsRing) {
    UnifiedPagePool pool;
    pool.adopt(0, 8);
    ASSERT_TRUE(pool.validate());

    for (uint32_t i = 0; i < 8; ++i) EXPECT_EQ(pool.acquire(0), i);
    EXPECT_EQ(pool.acquire(0), kInvalidPage);
    EXPECT_EQ(pool.stats().acquireFailures, 1u);

    EXPECT_TRUE(pool.release(3));
    EXPECT_TRUE(pool.release(0));
    EXPECT_EQ(pool.acquire(5), 3u);
    EXPECT_EQ(pool.acquire(5), 0u);
    EXPECT_EQ(pool.stats().pagesByCascade[5], 2u);
    EXPECT_EQ(pool.stats().pagesByCascade[0], 6u);
    EXPECT_TRUE(pool.validate());
}

TEST(UnifiedPagePoolTest, RefusesADoubleReleaseInsteadOfCorruptingTheRing) {
    UnifiedPagePool pool;
    pool.adopt(0, 8);

    ASSERT_NE(pool.acquire(0), kInvalidPage);
    EXPECT_TRUE(pool.release(0));

    EXPECT_FALSE(pool.release(0));
    EXPECT_FALSE(pool.release(99));
    EXPECT_EQ(pool.stats().badReleases, 2u);
    EXPECT_TRUE(pool.validate());
}

TEST(UnifiedPagePoolTest, PageAddressIsTheOnlyDerivation) {
    UnifiedPagePool pool;
    pool.adopt(0x100000, 4);

    EXPECT_EQ(UnifiedPagePool::kPageBytes, 32768u);
    EXPECT_EQ(pool.pageAddress(0), 0x100000u);
    EXPECT_EQ(pool.pageAddress(3), 0x100000u + 3u * 32768u);
    EXPECT_EQ(pool.capacityBytes(), 4u * 32768u);
    EXPECT_EQ(pool.acquire(compute::svo::SVO_MAX_LODS), kInvalidPage) << "not a cascade";
}

TEST(UnifiedPagePoolTest, EveryInvariantSurvivesRandomisedChurn) {
    UnifiedPagePool pool;
    pool.adopt(0, 64);

    std::mt19937 rng(4242);
    std::vector<uint32_t> held;

    for (int step = 0; step < 20000; ++step) {
        if (held.empty() || (rng() % 100) < 55) {
            const uint32_t page = pool.acquire(rng() % compute::svo::SVO_MAX_LODS);
            if (page != kInvalidPage) held.push_back(page);
        } else {
            const size_t i = rng() % held.size();
            EXPECT_TRUE(pool.release(held[i]));
            held[i] = held.back();
            held.pop_back();
        }
    }

    EXPECT_TRUE(pool.validate());
    EXPECT_EQ(pool.pagesInUse(), held.size());
    EXPECT_EQ(pool.stats().badReleases, 0u);
}
