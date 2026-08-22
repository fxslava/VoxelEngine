/**
 * @file test_cascade_budget_coordinator.cpp
 * @brief The page ledger and the pool under it. NO DEVICE, deliberately.
 *
 * `UnifiedPagePool::adopt()` takes a base of zero and never dereferences it, so
 * every invariant here is decidable with no card at all -- which is the point.
 * This is the half of the memory architecture whose failure modes are silent:
 *
 *   * a double-released page handed to two owners puts one chunk's density
 *     inside another chunk;
 *   * a broken MIP pyramid leaves a page whose parent is missing, which the
 *     mesher's ancestor walk reads straight past into whatever is coarser;
 *   * a half-rolled-back chain leaks pages that nothing will ever release, and
 *     presents as "the world stops loading" several minutes later.
 *
 * None of those crash and none of them log. They are only ever caught here.
 */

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

    /// Records what the coordinator told it, and can refuse an eviction the way a
    /// pager holding irreproducible density does.
    class FakeOwner : public ICascadePageOwner {
    public:
        std::unordered_set<PageKey> pinned;
        std::vector<PageKey>        revoked;

        bool mayEvict(PageKey key) const override { return pinned.count(key) == 0; }
        void onPageRevoked(PageKey key, uint32_t) override { revoked.push_back(key); }
    };

    /// A fixture that owns a pool sized per test, plus one owner per cascade so
    /// revocation is observable at every level.
    class CascadeBudgetTest : public ::testing::Test {
    protected:
        UnifiedPagePool          pool;
        CascadeBudgetCoordinator co;
        FakeOwner                owner[compute::svo::SVO_MAX_LODS];

        void bringUp(uint32_t pages, uint32_t maxLod = 4, bool ruthless = true) {
            pool.adopt(/*base*/ 0, pages);          // host-only: no device needed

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

        /// Total pages held across every cascade.
        uint32_t residentTotal() const {
            uint32_t n = 0;
            for (uint32_t lod = 0; lod < co.maxLod(); ++lod) n += co.residentPages(lod);
            return n;
        }
    };

} // namespace

// ============================================================================
// 1. THE KEY
// ============================================================================

TEST(PageKeyTest, RoundTripsEveryFieldIncludingNegativeCoordinates) {
    struct Case { int32_t x, y, z; uint32_t lod; };
    const Case cases[] = {
        { 0, 0, 0, 0 },
        { 1, 2, 3, 4 },
        { -1, -1, -1, 0 },
        { -1, 5, -9, 7 },
        { 524287, -524288, 12345, 10 },       // the extremes of the 20-bit field
        { -524288, 524287, -524288, 14 },     // and the deepest nameable cascade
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
    // An exhaustive sweep of a small neighbourhood spanning the origin, which is
    // where a sign-extension bug folds two chunks onto one key.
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
    EXPECT_EQ(signExtend20(0x7FFFFu), 524287);      // largest positive
    EXPECT_EQ(signExtend20(0x80000u), -524288);     // sign bit alone
    EXPECT_EQ(signExtend20(0xFFFFFu), -1);          // all ones
    EXPECT_EQ(signExtend20(0xFFFFFFFFFFFFFull), -1) << "bits above the field must be ignored";
}

TEST(PageKeyTest, ParentIsAFloorHalvingAndSiblingsAgreeOnIt) {
    // The eight children of one group must all name it, INCLUDING across the
    // origin: -1 and 0 are not siblings, -1 and -2 are.
    EXPECT_EQ(parentKeyOf(makePageKey(0, 0, 0, 0)), makePageKey(0, 0, 0, 1));
    EXPECT_EQ(parentKeyOf(makePageKey(1, 1, 1, 0)), makePageKey(0, 0, 0, 1));
    EXPECT_EQ(parentKeyOf(makePageKey(-1, -1, -1, 0)), makePageKey(-1, -1, -1, 1));
    EXPECT_EQ(parentKeyOf(makePageKey(-2, -2, -2, 0)), makePageKey(-1, -1, -1, 1));

    // ⚠️ THE ONE A DIVIDE GETS WRONG. -1/2 == 0 rounds toward zero and would put
    // chunk -1 in the same parent as chunk 0, which is geometry from one side of
    // the world axis appearing on the other.
    EXPECT_NE(parentKeyOf(makePageKey(-1, 0, 0, 0)), parentKeyOf(makePageKey(0, 0, 0, 0)));
    EXPECT_EQ(parentKeyOf(makePageKey(-3, 0, 0, 0)), makePageKey(-2, 0, 0, 1));

    // Each step up raises the cascade by exactly one.
    PageKey k = makePageKey(37, -19, 6, 0);
    for (uint32_t lod = 1; lod <= 6; ++lod) {
        k = parentKeyOf(k);
        EXPECT_EQ(pageKeyLod(k), lod);
    }
    EXPECT_EQ(k, makePageKey(37 >> 6, -19 >> 6, 6 >> 6, 6));
}

// ============================================================================
// 2. THE PYRAMID
// ============================================================================

TEST_F(CascadeBudgetTest, AGrantBringsInTheWholeAncestorChain) {
    bringUp(/*pages*/ 64, /*maxLod*/ 4);

    const PageKey leaf = makePageKey(5, 3, 9, 0);
    PageGrant grant{};
    ASSERT_NE(request(leaf, &grant), kInvalidPage);
    EXPECT_EQ(grant, PageGrant::Granted);

    // Four levels: the leaf and its three ancestors, one per cascade.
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
    const PageKey b      = makePageKey(1, 0, 0, 0);   // same parent as a
    const PageKey parent = parentKeyOf(a);
    ASSERT_EQ(parentKeyOf(b), parent);

    ASSERT_NE(request(a), kInvalidPage);
    EXPECT_EQ(co.residentChildren(parent), 1u);

    ASSERT_NE(request(b), kInvalidPage);
    EXPECT_EQ(co.residentChildren(parent), 2u) << "the second sibling did not register";

    // The count is per-parent, not global: a chunk elsewhere must not touch it.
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

    // Leaves first, and then it is allowed.
    EXPECT_TRUE(co.releasePage(leaf));
    EXPECT_TRUE(co.releasePage(parent));
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, TheVictimSearchStrictlyIgnoresEntriesWithResidentChildren) {
    // Exactly enough pages for one four-level chain, so the next request MUST
    // evict and the only entries available are the chain itself.
    bringUp(/*pages*/ 4, /*maxLod*/ 4);

    const PageKey leaf = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(leaf), kInvalidPage);
    ASSERT_EQ(residentTotal(), 4u);
    ASSERT_EQ(pool.freePages(), 0u);

    // Every ancestor holds a child, so the leaf is the only lawful victim.
    for (PageKey k = parentKeyOf(leaf); ; k = parentKeyOf(k)) {
        EXPECT_GT(co.residentChildren(k), 0u);
        if (pageKeyLod(k) == 3) break;
    }

    co.beginFrame();

    // A sibling of the leaf: it shares the whole ancestor chain, so it needs one
    // page and the only one it can take is the resident leaf.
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
    // The case where the search actually REACHES an ancestor. A coarse request
    // scans cascades 0..lod, so unlike the test above it walks right past the
    // parents -- and must reject every one of them for holding children rather
    // than taking the first unpinned page it finds.
    bringUp(/*pages*/ 4, /*maxLod*/ 4);

    const PageKey leaf = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(leaf), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    co.beginFrame();
    owner[0].pinned.insert(leaf);       // the one lawful victim, made ineligible

    const uint64_t skipsBefore = co.stats().pyramidSkips;

    // LOD3, so the search range is 0..3 and covers every ancestor in the chain.
    PageGrant grant{};
    EXPECT_EQ(request(makePageKey(9000, 0, 0, 3), &grant), kInvalidPage);
    EXPECT_EQ(grant, PageGrant::Denied)
        << "with the leaf pinned there is no lawful victim, so this must refuse";

    EXPECT_GT(co.stats().pyramidSkips, skipsBefore)
        << "the search never rejected an ancestor, so it was not enforcing the pyramid";

    // The pyramid is intact and nothing was taken.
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

    // The pyramid collapses toward the root one level per release, rather than
    // all at once: the parent is a leaf now, but it is still resident.
    EXPECT_EQ(co.residentChildren(parent), 0u);
    EXPECT_TRUE(co.isResident(parent));
    EXPECT_TRUE(co.releasePage(parent)) << "with no children it must now be releasable";
    EXPECT_TRUE(co.validate());
}

// ============================================================================
// 3. TRANSACTIONAL ROLLBACK
// ============================================================================

TEST_F(CascadeBudgetTest, AChainThatCannotBeCompletedLeavesNothingBehind) {
    // Three pages, a four-level chain. The first three levels fund, the fourth
    // cannot, and everything must come back.
    bringUp(/*pages*/ 3, /*maxLod*/ 4);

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
    // The subtle half: unwinding must release only what THIS call created. An
    // over-eager rollback tears down a chain another chunk is still using.
    bringUp(/*pages*/ 5, /*maxLod*/ 4);

    const PageKey first = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(first), kInvalidPage);
    ASSERT_EQ(residentTotal(), 4u);          // 4 of 5 pages spent on the chain

    // A chunk far away: it shares no ancestors, so it needs four pages and only
    // one is free. It must fail -- and take nothing of the first chain with it.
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
    // ⚠️ The regression this exists for: a chain funds itself one level at a
    // time, and a freshly inserted ancestor has residentChildren == 0 until its
    // child lands. Without an immunity list the search evicts the root this very
    // call just made, and the chain can never complete on a tight pool.
    bringUp(/*pages*/ 4, /*maxLod*/ 4);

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

// ============================================================================
// 4. PRIORITY, RUTHLESSNESS AND THE DIRECTIONAL RULE
// ============================================================================

TEST_F(CascadeBudgetTest, InvisiblePagesAreTakenBeforeVisibleOnes) {
    bringUp(/*pages*/ 8, /*maxLod*/ 2);

    const PageKey seen   = makePageKey(0, 0, 0, 0);
    const PageKey unseen = makePageKey(1, 0, 0, 0);
    ASSERT_NE(request(seen), kInvalidPage);
    ASSERT_NE(request(unseen), kInvalidPage);

    // Fill the rest of the pool EXACTLY, with no eviction on the way: 100 and 101
    // share a LOD1 parent, 102 has its own. 2 + 1 + 2 + 2 + 1 = 8.
    ASSERT_NE(request(makePageKey(100, 0, 0, 0)), kInvalidPage);
    ASSERT_NE(request(makePageKey(102, 0, 0, 0)), kInvalidPage);
    ASSERT_NE(request(makePageKey(101, 0, 0, 0)), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);
    ASSERT_EQ(co.stats().evictions[0], 0u) << "the fill itself evicted; the test proves nothing";

    // A frame in which exactly one of the two originals is on screen.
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
    // The ruthless pass, and the reason it exists: a LOD3 page covers 512x the
    // world of a LOD0 one, so surrendering the near field costs one blocky chunk
    // and surrendering the horizon costs a hole in the skyline.
    bringUp(/*pages*/ 4, /*maxLod*/ 4, /*ruthless*/ true);

    const PageKey nearLeaf = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(nearLeaf), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    // Everything on screen. Nothing invisible is left to take.
    co.beginFrame();
    PageKey k = nearLeaf;
    for (uint32_t lod = 0; lod < 4; ++lod) { ASSERT_TRUE(co.noteVisible(k)); k = parentKeyOf(k); }

    // A DISTANT ROOT asks: its own LOD3 group, far from the near chain, needing
    // exactly one page at the coarsest cascade.
    const PageKey distantRoot = makePageKey(9000, 0, 0, 3);
    EvictedPage victim;
    uint32_t page = kInvalidPage;
    const PageGrant grant = co.requestPage(distantRoot, page, &victim);

    ASSERT_EQ(grant, PageGrant::GrantedByEviction);
    EXPECT_NE(page, kInvalidPage);
    EXPECT_TRUE(co.isResident(distantRoot));

    // The visible LEAF paid, not any ancestor -- leaves-first survives the
    // ruthless pass.
    EXPECT_EQ(victim.lod, 0u);
    EXPECT_EQ(victim.key, nearLeaf);
    EXPECT_TRUE(victim.wasVisible);
    EXPECT_EQ(co.stats().ruthless[0], 1u);
    EXPECT_FALSE(co.isResident(nearLeaf));
    EXPECT_TRUE(co.isResident(parentKeyOf(nearLeaf))) << "an ancestor was taken before the leaf";

    // THE DIRECTIONAL RULE: victim.lod (0) <= requestingLod (3).
    EXPECT_LE(victim.lod, pageKeyLod(distantRoot));
    EXPECT_EQ(co.stats().directionViolations, 0u);

    EXPECT_EQ(owner[0].revoked.size(), 1u);
    EXPECT_EQ(owner[0].revoked.front(), nearLeaf);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, VisibleDetailIsSurrenderedBeforeInvisibleCoverage) {
    // THE CASCADE IS THE OUTER KEY, and this is the only case that can tell the
    // two orderings apart. A visibility-major sweep takes the invisible COARSE
    // page and leaves the visible fine one; a cascade-major sweep takes the
    // visible fine page, because a LOD1 page is the cover for all 8 of its
    // children and a LOD0 page is one blurry close-up a coarser page still draws.
    bringUp(/*pages*/ 4, /*maxLod*/ 2, /*ruthless*/ true);

    const PageKey detail = makePageKey(0, 0, 0, 0);   // + its LOD1 parent
    const PageKey other  = makePageKey(2, 0, 0, 0);   // + a DIFFERENT LOD1 parent
    ASSERT_NE(request(detail), kInvalidPage);
    ASSERT_NE(request(other),  kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    // Drop the second leaf so its parent is left childless -- a lawful victim,
    // which is what makes the ordering observable at all.
    const PageKey coverage = parentKeyOf(other);
    ASSERT_TRUE(co.releasePage(other));
    ASSERT_EQ(co.residentChildren(coverage), 0u);

    const PageKey horizon = makePageKey(5000, 0, 0, 1);
    ASSERT_NE(request(horizon), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);
    ASSERT_EQ(co.stats().evictions[0] + co.stats().evictions[1], 0u)
        << "the fill itself evicted; the test proves nothing";

    // Only the fine detail is on screen. Both coarse pages are cold.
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
    // The forbidden direction, and the bake-evict loop it prevents: a fine
    // request steals a coarse page, the scout re-requests it on the next march
    // because the horizon is still on screen, and the two trade one page forever.
    bringUp(/*pages*/ 4, /*maxLod*/ 4);

    const PageKey leaf = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(leaf), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    co.beginFrame();
    // Everything except the leaf's own cascade is coarser than a LOD0 request,
    // and the leaf itself is pinned, so there is no lawful victim at all.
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
    bringUp(/*pages*/ 4, /*maxLod*/ 4, /*ruthless*/ false);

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
    bringUp(/*pages*/ 5, /*maxLod*/ 4);

    co.beginFrame();
    const PageKey first = makePageKey(0, 0, 0, 0);
    ASSERT_NE(request(first), kInvalidPage);
    EXPECT_TRUE(co.isVisible(first)) << "asking for a page IS seeing it";

    // One page left, and a chunk needing one more than that.
    PageGrant grant{};
    request(makePageKey(1, 0, 0, 0), &grant);
    EXPECT_TRUE(co.isResident(first)) << "a page granted this frame was evicted in the same frame";
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, WithNoVisibilitySignalVictimsStillRotate) {
    // ⚠️ THE RING IS SWAP-ERASED, so the victim's position is refilled by the
    // ring's LAST entry -- the newest one. A cursor left AT that position eats
    // each newcomer in turn and never touches the older residents, which is
    // strictly worse than a round robin and is the state the cache is in
    // whenever no visibility readback is arriving: a headless run, the frames
    // before the first readback, a build with the pass off.
    bringUp(/*pages*/ 4, /*maxLod*/ 1);

    for (int32_t i = 0; i < 4; ++i) ASSERT_NE(request(makePageKey(i, 0, 0, 0)), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    // Four more into a four-page cache, nothing ever reported visible. Each must
    // displace a DIFFERENT one of the originals.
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

// ============================================================================
// 4b. SCOPED IMMUNITY, AND THE UNREQUESTED PAGE
// ============================================================================

TEST_F(CascadeBudgetTest, AnOperationDoesNotEvictThePagesItHasAlreadyTaken) {
    // The regression this exists for, measured before it was fixed: a sector
    // fault-in decoding eight chunks into a smaller budget evicted the siblings
    // it had itself just decoded, and the operation scribbled over its own
    // density -- 2,469 mismatched voxels in the chunk the fault-in was FOR.
    bringUp(/*pages*/ 4, /*maxLod*/ 1);   // one level, so a page is a page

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

        // The pool is now empty and everything in it belongs to this operation,
        // so a fifth chunk must be REFUSED rather than served by cannibalising
        // one of the four.
        PageGrant grant{};
        EXPECT_EQ(request(makePageKey(99, 0, 0, 0), &grant), kInvalidPage);
        EXPECT_EQ(grant, PageGrant::Denied);

        for (const PageKey k : taken) {
            EXPECT_TRUE(co.isResident(k)) << "the operation evicted one of its own pages";
        }
    }

    // Closing lifts the immunity and keeps the pages: they were granted
    // lawfully, and the scope protected the ALLOCATION, not the data.
    EXPECT_EQ(co.protectedPages(), 0u);
    EXPECT_FALSE(co.inTransaction());
    for (const PageKey k : taken) EXPECT_TRUE(co.isResident(k));

    // ...and now somebody else may have one.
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
        // The inner scope closing must not expose what the outer one holds.
        EXPECT_TRUE(co.inTransaction());
        EXPECT_EQ(co.protectedPages(), 2u);
    }
    EXPECT_FALSE(co.inTransaction());
    EXPECT_EQ(co.protectedPages(), 0u);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, AnOpportunisticRequestNeverEvictsAnything) {
    bringUp(/*pages*/ 3, /*maxLod*/ 1);

    // Fill it with pages somebody asked for.
    for (int32_t i = 0; i < 3; ++i) ASSERT_NE(request(makePageKey(i, 0, 0, 0)), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    co.beginFrame();

    // A sibling nobody asked for. It is free to keep and worthless to fight
    // for, so a full cache simply drops it.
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
    // Two pages must survive an opportunistic grant: "abundant", as a number.
    config.opportunisticReserve = 2;

    CascadeBudgetCoordinator opp;
    opp.initialize(&bigPool, config);

    uint32_t page = kInvalidPage;
    for (int32_t i = 0; i < 5; ++i) {
        ASSERT_EQ(opp.requestPage(makePageKey(i, 0, 0, 0), page), PageGrant::Granted);
    }
    ASSERT_EQ(bigPool.freePages(), 3u);

    // 3 free, reserve 2 -> one to spare, so the sibling lands.
    EXPECT_EQ(opp.requestPage(makePageKey(60, 0, 0, 0), page, nullptr,
                              compute::svo::RequestMode::Opportunistic),
              PageGrant::Granted);
    ASSERT_EQ(bigPool.freePages(), 2u);

    // At the reserve exactly, the next one is dropped rather than eating it.
    EXPECT_EQ(opp.requestPage(makePageKey(61, 0, 0, 0), page, nullptr,
                              compute::svo::RequestMode::Opportunistic),
              PageGrant::Denied);
    EXPECT_EQ(bigPool.freePages(), 2u) << "the reserve was spent";
    EXPECT_TRUE(opp.validate());
}

TEST_F(CascadeBudgetTest, ReplaceInvisibleTakesColdPagesAndNeverOneOnScreen) {
    // The prefetch win, and the guarantee it must not cost. A packet is a 4x4x4
    // spatial cube, so its 63 free siblings are the movement horizon -- worth a
    // cold page, never worth a page the player is looking through.
    bringUp(/*pages*/ 4, /*maxLod*/ 1);

    for (int32_t i = 0; i < 4; ++i) ASSERT_NE(request(makePageKey(i, 0, 0, 0)), kInvalidPage);
    ASSERT_EQ(pool.freePages(), 0u);

    // A frame in which only two of the four are on screen.
    co.beginFrame();
    ASSERT_TRUE(co.noteVisible(makePageKey(0, 0, 0, 0)));
    ASSERT_TRUE(co.noteVisible(makePageKey(1, 0, 0, 0)));

    // Two siblings arrive. Both must land, on the two COLD pages.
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

    // Nothing invisible is left, so a third sibling is REFUSED rather than
    // taking one of the two on screen.
    uint32_t page = kInvalidPage;
    EXPECT_EQ(co.requestPage(makePageKey(60, 0, 0, 0), page, nullptr,
                             compute::svo::RequestMode::ReplaceInvisible),
              PageGrant::Denied);
    EXPECT_TRUE(co.isResident(makePageKey(0, 0, 0, 0)));
    EXPECT_TRUE(co.isResident(makePageKey(1, 0, 0, 0)));

    // ...where a NORMAL request, which cannot be refused, still gets one.
    EXPECT_EQ(co.requestPage(makePageKey(61, 0, 0, 0), page), PageGrant::GrantedByEviction);
    EXPECT_EQ(co.stats().ruthless[0], 1u);
    EXPECT_TRUE(co.validate());
}

TEST_F(CascadeBudgetTest, ABatchDoesNotDisplaceTheSiblingsItJustTook) {
    // ⚠️ THE REGRESSION ReplaceInvisible REINTRODUCES WITHOUT A TRANSACTION. A
    // sibling decoded a moment ago is INVISIBLE -- nothing has drawn it yet -- so
    // it is a lawful victim for the next sibling in the same batch, and the
    // operation scatters over its own density. Opportunistic could not do this
    // because it never evicted at all.
    bringUp(/*pages*/ 4, /*maxLod*/ 1);

    // A full cache of cold pages: every one is a lawful ReplaceInvisible victim.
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

        // Everything left is either on screen or this batch's own, so a fifth is
        // refused rather than served by cannibalising the batch.
        uint32_t page = kInvalidPage;
        EXPECT_EQ(co.requestPage(makePageKey(60, 0, 0, 0), page, nullptr,
                                 compute::svo::RequestMode::ReplaceInvisible),
                  PageGrant::Denied);
    }
    for (const PageKey k : batch) EXPECT_TRUE(co.isResident(k));
    EXPECT_TRUE(co.validate());
}

// ============================================================================
// 5. CHURN -- every invariant at once, over an arbitrary interleaving
// ============================================================================

TEST_F(CascadeBudgetTest, EveryInvariantSurvivesRandomisedChurn) {
    bringUp(/*pages*/ 96, /*maxLod*/ 4);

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
            co.releasePage(live[i]);          // refused when it still has children
            live[i] = live.back();
            live.pop_back();
        }

        // Pin and unpin under the churn, so mayEvict() is refusing during
        // ancestor chains and rollbacks rather than only in isolation.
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

    // The churn must actually have exercised the paths, or this proves nothing.
    EXPECT_GT(co.stats().evictions[0], 0u)  << "no eviction ever happened";
    EXPECT_GT(co.stats().pyramidSkips, 0u)  << "the pyramid rule was never exercised";
    EXPECT_GT(co.stats().ancestorGrants, 0u) << "no ancestor chain was ever built";
}

// ============================================================================
// 6. THE POOL UNDERNEATH
// ============================================================================

TEST(UnifiedPagePoolTest, HandsOutPagesFifoAndWrapsItsRing) {
    UnifiedPagePool pool;
    pool.adopt(0, 8);
    ASSERT_TRUE(pool.validate());

    for (uint32_t i = 0; i < 8; ++i) EXPECT_EQ(pool.acquire(0), i);
    EXPECT_EQ(pool.acquire(0), kInvalidPage);
    EXPECT_EQ(pool.stats().acquireFailures, 1u);

    // FIFO, not LIFO: a page released now is the LAST one out again, which is
    // what turns a kernel still reading a page it no longer owns into
    // stale-but-harmless data rather than another cascade's live density.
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

    // The failure this guard exists for: a second release would push the same
    // index into the ring twice, and the page would later be handed to two
    // owners at once.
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
