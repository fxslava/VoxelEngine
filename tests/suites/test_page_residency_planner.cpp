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
#include "compute/streaming/stagingRing.h"
#include "compute/streaming/windowLayerSource.h"
#include "compute/svo/vistaManager.h"
#include "compute/svo/voxelDataProvider.h"
#include <array>
#include <chrono>
#include <filesystem>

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
                if (!page.ownerAllowsEviction || page.visibleFrame == co.frame()) continue;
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

TEST_F(PlannerTest, GrantsAndHitsDoNotHeatDependencyPages) {
    bringUp(4, 2);
    const auto leaf = key(3, 0, 0, 0);
    const auto parent = parentKeyOf(leaf);
    ASSERT_NE(makeResident(leaf), kInvalidPage);
    EXPECT_EQ(co.lastVisibleFrame(leaf), 0u);
    EXPECT_EQ(co.lastVisibleFrame(parent), 0u);
    ASSERT_TRUE(co.noteVisible(leaf));
    ASSERT_TRUE(co.noteVisible(leaf));
    EXPECT_EQ(co.stats().temperatureUpdates, 1u);
    const auto stamp = co.lastVisibleFrame(leaf);
    co.beginFrame();
    std::vector<PageOperation> repeated(1);
    repeated[0].addKey = leaf;
    EXPECT_EQ(co.applyOperations(repeated), 1u);
    EXPECT_EQ(co.lastVisibleFrame(leaf), stamp);
    EXPECT_EQ(co.lastVisibleFrame(parent), 0u);
    EXPECT_EQ(co.stats().temperatureUpdates, 1u);
    EXPECT_TRUE(co.validate());
}

TEST_F(PlannerTest, OffScreenAuthoringLeavesEveryCameraDecisionUnchanged) {
    namespace fs = std::filesystem;
    using namespace compute::svo;
    const auto directory = fs::temp_directory_path() /
        ("wave3-vista-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ASSERT_TRUE(fs::create_directory(directory));
    VoxelDataProvider edits;
    ASSERT_TRUE(edits.open(directory, 2, 2));
    std::array<uint8_t, VoxelDataProvider::pageBytes> bytes{};
    SvoWorldConfig world{};
    world.gridX = 256;
    world.gridY = world.gridZ = 1;
    world.worldMin = {0, 0, 0};
    world.worldMax = {4096, 16, 16};

    using Trace = std::vector<std::array<uint64_t, 7>>;
    const auto replay = [&](bool edit, Trace& trace) {
        co.reset();
        bringUp(3, 1);
        VistaManager vista;
        VistaConfig config;
        config.lodMask = 1;
        config.halfExtentUnits = kVistaMinHalfExtentUnits;
        ASSERT_TRUE(vista.initialize(world, config));
        vista.setProvider(&edits);
        int32_t visibleX = -1;
        vista.setOccupancy([&](const WorldBounds& box) {
            return static_cast<int32_t>(box.min.x / 16.0f) == visibleX;
        });
        for (int32_t i = 0; i < 48; ++i) {
            co.beginFrame();
            if (edit) {
                bytes.fill(static_cast<uint8_t>(i + 1));
                ASSERT_TRUE(edits.commitBlocking({0, 160 + i % 11, 0, 0}, bytes.data()));
            }
            visibleX = 8 + (i * 19) % 80;
            vista.update((visibleX + 0.5f) * 16.0f, 8, 8);
            ASSERT_EQ(vista.needed().size(), 1u);
            const auto wanted = vista.needed().front().key;
            ASSERT_EQ(wanted, key(visibleX, 0, 0, 0));
            std::vector<PageOperation> ops;
            ASSERT_EQ(plan({wanted}, 1, ops), 1u);
            ASSERT_TRUE(co.noteVisible(wanted));
            trace.push_back({wanted, ops.front().evictKey, ops.front().page, co.stats().requests[0],
                             co.stats().temperatureUpdates, co.stats().evictions[0], pool.stats().acquires});
            ASSERT_TRUE(co.validate());
        }
        EXPECT_EQ(co.stats().evictions[0], 45u);
        EXPECT_EQ(co.stats().temperatureUpdates, 48u);
        EXPECT_EQ(pool.stats().acquires, 48u);
        if (edit) {
            visibleX = -1;
            vista.update(160.5f * 16.0f, 8, 8);
            ASSERT_FALSE(vista.needed().empty());
            const auto sample = VoxelChunkKey{0, 160, 0, 0};
            ASSERT_EQ(edits.readBlocking(sample, bytes.data()), VoxelRead::Ready);
            EXPECT_EQ(bytes.front(), 45u);
            EXPECT_EQ(bytes.back(), 45u);
        }
    };
    Trace before, after;
    replay(false, before);
    replay(true, after);
    EXPECT_EQ(before, after);
    EXPECT_EQ(after.size(), 48u);
    EXPECT_GT(edits.stats().evictions, 0u);
    EXPECT_TRUE(edits.close());
    fs::remove_all(directory);
}

namespace {
struct WindowLayer {
    int32_t x = 0;
    bool compressed = true;
    core::VoxelBlendMode blend = core::VoxelBlendMode::Union;

    bool isReady() const { return true; }
    bool streamsCompressed() const { return compressed; }
    const WindowLayer& desc() const { return *this; }
    bool coversGroup(int32_t left, int32_t y, int32_t z, uint32_t span) const {
        return y == 0 && z == 0 && left <= x && x < left + int32_t(span);
    }
};
}

TEST(WindowSourceTest, OverlappingCompressedSourcesBypassTheWindowInEitherOrder) {
    using compute::streaming::windowLayerSource;
    std::vector<std::unique_ptr<WindowLayer>> layers;
    layers.push_back(std::make_unique<WindowLayer>(WindowLayer{3}));
    EXPECT_EQ(windowLayerSource(layers, 0, 0, 0, 0), layers[0].get());
    layers.push_back(std::make_unique<WindowLayer>(WindowLayer{3}));
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        EXPECT_EQ(windowLayerSource(layers, lod, 0, 0, 0), nullptr);
        std::swap(layers[0], layers[1]);
        EXPECT_EQ(windowLayerSource(layers, lod, 0, 0, 0), nullptr);
    }
    layers[1]->x = 0;
    EXPECT_EQ(windowLayerSource(layers, 0, 0, 0, 0), nullptr);
    layers[1]->x = 4;
    EXPECT_EQ(windowLayerSource(layers, 0, 0, 0, 0), layers[0].get());
    EXPECT_EQ(windowLayerSource(layers, 0, 1, 0, 0), layers[1].get());
    EXPECT_EQ(windowLayerSource(layers, 1, 0, 0, 0), nullptr);
    layers.pop_back();
    EXPECT_EQ(windowLayerSource(layers, 1, 0, 0, 0), layers[0].get());
}

TEST(WindowSourceTest, RawAndNonAdditiveContributionsRequireTheComposer) {
    using compute::streaming::windowLayerSource;
    std::vector<std::unique_ptr<WindowLayer>> layers;
    layers.push_back(std::make_unique<WindowLayer>(WindowLayer{3, false}));
    EXPECT_EQ(windowLayerSource(layers, 0, 0, 0, 0), nullptr);
    layers[0]->compressed = true;
    layers[0]->blend = core::VoxelBlendMode::Subtract;
    EXPECT_EQ(windowLayerSource(layers, 0, 0, 0, 0), nullptr);
    layers[0]->blend = core::VoxelBlendMode::Union;
    EXPECT_EQ(windowLayerSource(layers, 0, -1, 0, 0), nullptr);
    EXPECT_EQ(windowLayerSource(layers, 0, 1, 0, 0), nullptr);
    EXPECT_EQ(windowLayerSource(layers, 0, 0, 0, 0), layers[0].get());
}

TEST(RenderStagingTest, RepeatedSaturationDoesNotConsumeTheTailOrReuseLiveBytes) {
    using compute::streaming::tryClaimStaging;
    uint64_t cursor = 61, start = 0;
    for (int i = 0; i < 128; ++i) {
        EXPECT_FALSE(tryClaimStaging(64, 8, true, true, 7, cursor, start));
        EXPECT_FALSE(tryClaimStaging(64, 8, false, false, 0, cursor, start));
        EXPECT_EQ(cursor, 61u);
    }
    ASSERT_TRUE(tryClaimStaging(64, 8, true, true, 8, cursor, start));
    EXPECT_EQ(start, 64u);
    EXPECT_EQ(cursor, 72u);
    EXPECT_FALSE(tryClaimStaging(64, 65, true, false, 0, cursor, start));
    ASSERT_TRUE(tryClaimStaging(64, 64, true, false, 0, cursor, start));
    EXPECT_EQ(start, 128u);
    EXPECT_EQ(cursor, 192u);
}

TEST(GeometryEstimateTest, LateCountsCannotReplaceAVisibleVictimOrPublishAnObsoleteHalo) {
    using namespace compute::svo;
    const auto a = makePageKey(1, 0, 0, 1);
    const auto b = makePageKey(2, 0, 0, 1);
    const auto other = makePageKey(3, 0, 0, 1);
    const GeometryOperation op{42, b, a};
    EXPECT_TRUE(estimateStillWanted(op, {a, other}, 7, 7, 11, 11));
    EXPECT_FALSE(estimateStillWanted(op, {b}, 7, 7, 11, 11));
    EXPECT_FALSE(estimateStillWanted(op, {a, b}, 7, 7, 11, 11));
    EXPECT_FALSE(estimateStillWanted(op, {a}, 7, 8, 11, 11));
    EXPECT_FALSE(estimateStillWanted(op, {a}, 7, 7, 11, 12));

    GeometryOperation refresh;
    refresh.addKey = a;
    EXPECT_TRUE(estimateStillWanted(refresh, {a, b}, 7, 7, 11, 11));
    EXPECT_FALSE(estimateStillWanted(refresh, {}, 7, 7, 11, 11));
}

TEST(GeometryEstimateTest, InvalidationReversesAllElevenDependenciesIncludingLowFaces) {
    using namespace compute::svo;
    std::unordered_set<PageKey> consumers;
    visitDensityHalo(2, 3, 4, true, [&](int32_t x, int32_t y, int32_t z) {
        consumers.insert(makePageKey(x, y, z, 2));
        int matches = 0;
        visitDensityHalo(x, y, z, false, [&](int32_t a, int32_t b, int32_t c) {
            if (a == 2 && b == 3 && c == 4) ++matches;
        });
        EXPECT_EQ(matches, 1);
    });
    EXPECT_EQ(consumers.size(), 11u);
    EXPECT_EQ(consumers.count(makePageKey(3, 3, 4, 2)), 1u);
    EXPECT_EQ(consumers.count(makePageKey(2, 4, 4, 2)), 1u);
    EXPECT_EQ(consumers.count(makePageKey(2, 3, 5, 2)), 1u);
}
