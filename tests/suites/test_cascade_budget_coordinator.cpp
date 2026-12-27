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
using compute::svo::ICascadePageOwner;
using compute::svo::makePageKey;
using compute::svo::PageKey;
using compute::svo::PageOperation;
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

        void bringUp(uint32_t pages, uint32_t maxLod = 4) {
            pool.adopt( 0, pages);

            CascadeBudgetConfig config;
            config.maxLod = maxLod;
            co.initialize(&pool, config);

            for (uint32_t lod = 0; lod < maxLod; ++lod) co.setOwner(lod, &owner[lod]);
        }

        // The ledger is passive: it applies the chain it is handed, coarsest
        // first, and never completes one itself.
        uint32_t request(PageKey key) {
            std::vector<PageKey> chain;
            for (PageKey k = key; ; k = parentKeyOf(k)) {
                chain.push_back(k);
                if (pageKeyLod(k) + 1u >= co.maxLod()) break;
            }

            std::vector<PageOperation> ops;
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                if (co.isResident(*it)) continue;
                PageOperation op;
                op.addKey = *it;
                ops.push_back(op);
            }
            if (ops.empty()) return co.pageOf(key);

            co.applyOperations(ops);
            return co.pageOf(key);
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

// --- Broken mip-chains: a resident page whose ancestor is missing --------------------
//
// The fallback walk climbs from a chunk to its ancestors, so a gap in that chain is a hole
// nothing above it can fill. Two rules are supposed to make it impossible: additions go
// coarse-to-fine, and the eviction queue refuses any page with resident children. This
// counts the thing those rules are about rather than trusting them.

TEST_F(CascadeBudgetTest, AFullyRequestedPyramidHasNoBrokenMipChains) {
    bringUp(64);

    for (int32_t x = 0; x < 4; ++x) {
        for (int32_t z = 0; z < 4; ++z) {
            ASSERT_NE(request(makePageKey(x, 0, z, 0)), compute::memory::kInvalidPage);
        }
    }

    ASSERT_GT(residentTotal(), 16u) << "no ancestors were admitted; this test proves nothing";
    EXPECT_EQ(co.brokenMipChains(), 0u);
}

TEST_F(CascadeBudgetTest, ARootIsNeverCountedAsBrokenForHavingNoParent) {
    bringUp(64);
    ASSERT_NE(request(makePageKey(0, 0, 0, 0)), compute::memory::kInvalidPage);

    // Every cascade of one column is resident, the coarsest of which has no parent by
    // construction. Counting that as a break would make the healthy state read as broken.
    EXPECT_EQ(residentTotal(), co.maxLod());
    EXPECT_EQ(co.brokenMipChains(), 0u);
}

// The counter reads zero because the ledger will not build a break, not because nothing
// checks. The next two name the mechanisms, so a change that loosens either one fails here
// rather than showing up later as a hole in the distance.

TEST_F(CascadeBudgetTest, AnOrphanAdditionIsRefusedRatherThanAdmittedWithNoAncestor) {
    bringUp(64);

    std::vector<PageOperation> ops(1);
    ops[0].addKey = makePageKey(9, 0, 9, 0);
    co.applyOperations(ops);

    EXPECT_EQ(residentTotal(), 0u)
        << "a LOD0 page was admitted with nothing above it, which is a chunk the fallback "
           "walk can reach and no ancestor it can fall back to";
    EXPECT_FALSE(ops[0].granted);
    EXPECT_EQ(co.stats().orphanRefusals, 1u);
    EXPECT_EQ(co.brokenMipChains(), 0u);
}

TEST_F(CascadeBudgetTest, AnAncestorCannotBeTakenOutFromUnderAResidentChild) {
    bringUp(64);
    const PageKey leaf = makePageKey(1, 0, 1, 0);
    ASSERT_NE(request(leaf), compute::memory::kInvalidPage);
    ASSERT_EQ(co.brokenMipChains(), 0u);

    const PageKey parent = parentKeyOf(leaf);

    EXPECT_FALSE(co.releasePage(parent))
        << "the ledger surrendered an ancestor while its child was still resident";

    // The same guard on the eviction path, which is the one a frame under pressure takes.
    std::vector<PageOperation> ops(1);
    ops[0].addKey   = makePageKey(20, 0, 20, 2);
    ops[0].evictKey = parent;
    co.applyOperations(ops);

    EXPECT_FALSE(ops[0].evicted)
        << "an addition funded itself by evicting an ancestor that still had a child";
    EXPECT_EQ(co.brokenMipChains(), 0u);
}

TEST_F(CascadeBudgetTest, StalePairUsesFreeSupplyAndRechecksHeatAtCommit) {
    bringUp(2, 1);
    const auto a = makePageKey(1,0,0,0);
    const auto b = makePageKey(2,0,0,0);
    const auto c = makePageKey(3,0,0,0);
    const auto original = request(a);
    ASSERT_NE(original,kInvalidPage);
    std::vector<PageOperation> ops(2);
    ops[0].addKey = a;  // already granted by another plan
    ops[1].addKey = b;
    ops[1].evictKey = a;
    ASSERT_EQ(co.applyOperations(ops),2u);
    EXPECT_FALSE(ops[1].evicted);
    EXPECT_EQ(co.pageOf(a),original);
    ASSERT_EQ(co.freePages(),0u);
    ops.resize(1);
    ops[0].addKey = c;
    ops[0].evictKey = a;
    co.beginFrame();
    ASSERT_TRUE(co.noteVisible(a));
    EXPECT_EQ(co.applyOperations(ops),0u);
    EXPECT_TRUE(owner[0].revoked.empty());
    co.beginFrame();
    ASSERT_EQ(co.applyOperations(ops),1u);
    EXPECT_TRUE(ops[0].evicted);
    EXPECT_EQ(co.pageOf(c),original);
    EXPECT_EQ(owner[0].revoked,std::vector<PageKey>{a});
    EXPECT_TRUE(pool.validate());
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
