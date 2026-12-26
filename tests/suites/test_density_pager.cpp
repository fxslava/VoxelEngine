#include "support/test_utils.h"

#include "densityPagerFixture.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace test_utils;
using namespace compute::svo;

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

class DensityPagerTest : public VoxelCodecTestBase {
protected:
    SvoManager   svo;
    FixtureDensityPager pager;
    CUstream     stream = nullptr;

    // `slots` used to be LOD0's per-cascade ceiling. There are no ceilings now, so
    // the pressure it names has to come from the only place pressure can come from:
    // the size of the one pool.
    void bringUp(uint32_t slots = 2) {
        SvoWorldConfig world = tinyWorld();
        world.coarseReservePages = 0;

        ASSERT_TRUE(svo.initialize(cuda, slots, world));
        ASSERT_EQ(svo.unifiedPool()->pageCount(), slots)
            << "the pool is not the size this test asked for, so it exerts no pressure";

        DensityArenaConfig cfg;
        cfg.slotCount = slots;
        ASSERT_TRUE(pager.initialize(cuda, &svo, cfg));

        stream = cuda->getMainStream();
    }

    void TearDown() override {
        pager.destroy();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    void stamp(int32_t cx, int32_t cy, int32_t cz, const std::vector<uint8_t>& bytes) {
        uint32_t page = UINT32_MAX;
        const ResidencyStatus st = pager.makeResident(cx, cy, cz, page, stream);

        ASSERT_TRUE(st == ResidencyStatus::Decoded || st == ResidencyStatus::Cleared ||
                    st == ResidencyStatus::Regenerated || st == ResidencyStatus::AlreadyResident)
            << "makeResident: " << toString(st);
        ASSERT_NE(page, UINT32_MAX);

        const CUdeviceptr dst = svo.getVoxelPool(0) + size_t(page) * SVO_PAGE_VOXELS;
        ASSERT_EQ(cuMemcpyHtoDAsync(dst, bytes.data(), bytes.size(), stream), CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        ASSERT_TRUE(pager.writeDurableChunk(cx, cy, cz, page, stream));
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    std::vector<uint8_t> readPage(uint32_t page) {
        std::vector<uint8_t> out(SVO_PAGE_VOXELS);
        cuMemcpyDtoH(out.data(), svo.getVoxelPool(0) + size_t(page) * SVO_PAGE_VOXELS,
                     SVO_PAGE_VOXELS);
        return out;
    }

    uint32_t pageTableEntry(int32_t cx, int32_t cy, int32_t cz) const {
        const uint32_t macro = uint32_t(cy) * 4 * 4 + uint32_t(cz) * 4 + uint32_t(cx);
        return svo.getHostPageTable()[macro];
    }

    void generateMipsFor(int32_t cx, int32_t cy, int32_t cz, uint32_t page) {
        const RockChunkParams params{
            static_cast<uint16_t>(cx), static_cast<uint16_t>(cy), static_cast<uint16_t>(cz),
            0u, page, 0u
        };
        CUdeviceptr dList = 0;
        ASSERT_EQ(cuMemAlloc(&dList, sizeof(RockChunkParams)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemcpyHtoD(dList, &params, sizeof(RockChunkParams)), CUDA_SUCCESS);

        cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            1, 1, 1,  16, 8, 8,  stream,
            dList, 1u, svo.getVoxelPool(0), svo.getVoxelPool(1), 16u);
        cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
            1, 1, 1,  8, 8, 8,  stream,
            dList, 1u, svo.getVoxelPool(1), svo.getVoxelPool(2), 8u);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        cuMemFree(dList);
    }

    std::vector<uint8_t> readPageLod(uint32_t page, uint32_t lod, uint32_t dim) {
        const size_t bytes = (size_t)dim * dim * dim;
        std::vector<uint8_t> out(bytes);
        cuMemcpyDtoH(out.data(), svo.getVoxelPool(lod) + (size_t)page * bytes, bytes);
        return out;
    }
};

TEST_F(DensityPagerTest, DensitySurvivesBeingPagedOutAndBackIn) {
    bringUp( 2);

    const std::vector<uint8_t> original = patternedChunk(1);
    stamp(0, 0, 0, original);

    ASSERT_EQ(pager.seedStats().encodes, 1u) << "The write-through never reached the encoder.";
    ASSERT_TRUE(pager.store()->has(0)) << "...and nothing reached the store.";

    uint32_t p1 = 0, p2 = 0;
    ASSERT_EQ(pager.makeResident(1, 0, 0, p1, stream), ResidencyStatus::Cleared);
    ASSERT_EQ(pager.makeResident(2, 0, 0, p2, stream), ResidencyStatus::Cleared);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_FALSE(pager.arena().isResident(0)) << "Chunk 0 should have been evicted.";
    EXPECT_EQ(pager.stats().evictions, 1u);

    EXPECT_EQ(pageTableEntry(0, 0, 0), SVO_PAGE_COMPRESSED)
        << "Evicted density must be marked away, not marked absent.";

    uint32_t back = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(0, 0, 0, back, stream), ResidencyStatus::Decoded);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_NE(back, UINT32_MAX);

    EXPECT_TRUE(svoPageIsResident(pageTableEntry(0, 0, 0)))
        << "A decoded chunk's table entry is a page index again.";
    EXPECT_EQ(pageTableEntry(0, 0, 0), back);

    expectVoxelsMatch(original, readPage(back), "Chunk 0 after a full page-out/page-in");
}

TEST_F(DensityPagerTest, CoarseLodsAreRebuiltWhenAChunkIsPagedBackIn) {
    bringUp( 2);

    const std::vector<uint8_t> chunk0 = patternedChunk(1);
    stamp(0, 0, 0, chunk0);
    ASSERT_TRUE(pager.store()->has(0));

    ASSERT_TRUE(pager.arena().isResident(0));
    const uint32_t page0 = pageTableEntry(0, 0, 0);
    ASSERT_TRUE(svoPageIsResident(page0));
    generateMipsFor(0, 0, 0, page0);

    const std::vector<uint8_t> lod1Before = readPageLod(page0, 1, 16);
    const std::vector<uint8_t> lod2Before = readPageLod(page0, 2, 8);

    ASSERT_NE(std::count(lod1Before.begin(), lod1Before.end(), uint8_t{0}), (ptrdiff_t)lod1Before.size())
        << "the reference LOD1 is empty, so this test cannot detect a stale one";

    const std::vector<uint8_t> other = patternedChunk(7);
    stamp(1, 0, 0, other);
    stamp(2, 0, 0, other);
    ASSERT_FALSE(pager.arena().isResident(0)) << "chunk 0 should have been displaced";

    uint32_t back = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(0, 0, 0, back, stream), ResidencyStatus::Decoded);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    expectVoxelsMatch(chunk0, readPage(back), "LOD0 after page-in");
    expectVoxelsMatch(lod1Before, readPageLod(back, 1, 16), "LOD1 after page-in");
    expectVoxelsMatch(lod2Before, readPageLod(back, 2, 8), "LOD2 after page-in");
}

TEST_F(DensityPagerTest, VisibilityRequestsStillRefusePinnedSlots) {
    bringUp( 2);

    stamp(0, 0, 0, patternedChunk(3));
    stamp(1, 0, 0, patternedChunk(4));
    ASSERT_TRUE(pager.pin(0, 0, 0));
    ASSERT_TRUE(pager.pin(1, 0, 0));

    uint32_t page = UINT32_MAX;
    EXPECT_EQ(pager.makeResident(2, 0, 0, page, stream),
              ResidencyStatus::ArenaFull)
        << "a fully pinned arena must refuse an extra request";

    EXPECT_TRUE(pager.arena().isResident(0));
    EXPECT_TRUE(pager.arena().isResident(1));

    pager.unpin(0, 0, 0);
    pager.unpin(1, 0, 0);
}

TEST_F(DensityPagerTest, AFreshChunkArrivesClearedNotStale) {
    bringUp( 1);

    const std::vector<uint8_t> first = patternedChunk(3);
    stamp(0, 0, 0, first);
    ASSERT_EQ(pager.seedStats().encodes, 1u);

    uint32_t page = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(1, 1, 1, page, stream), ResidencyStatus::Cleared);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    const std::vector<uint8_t> got = readPage(page);
    const std::vector<uint8_t> zeros(SVO_PAGE_VOXELS, 0);
    expectVoxelsMatch(zeros, got,
                      "A never-encoded chunk must arrive as air, not as whoever held the page");
}

TEST_F(DensityPagerTest, APinnedChunkHoldsItsPageThroughPressure) {
    bringUp( 2);

    stamp(0, 0, 0, patternedChunk(1));
    ASSERT_EQ(pager.seedStats().encodes, 1u);

    ASSERT_TRUE(pager.pin(0, 0, 0));
    const uint32_t pinnedPage = pageTableEntry(0, 0, 0);
    ASSERT_TRUE(svoPageIsResident(pinnedPage));

    for (uint32_t newcomer = 1; newcomer <= 5; ++newcomer) {
        uint32_t p = 0;
        ASSERT_EQ(pager.makeResident(int32_t(newcomer % 4), int32_t(newcomer / 4), 1, p, stream),
                  ResidencyStatus::Cleared);
        ASSERT_TRUE(pager.arena().isResident(0)) << "Chunk 0 was evicted while pinned.";
        EXPECT_EQ(pageTableEntry(0, 0, 0), pinnedPage)
            << "A pinned chunk must keep the exact page a kernel may be writing.";
    }

    ASSERT_TRUE(pager.unpin(0, 0, 0));
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    bool evictedEventually = false;
    for (uint32_t newcomer = 0; newcomer < 4 && !evictedEventually; ++newcomer) {
        uint32_t p = 0;
        pager.makeResident(int32_t(newcomer), 2, 2, p, stream);
        evictedEventually = !pager.arena().isResident(0);
    }
    EXPECT_TRUE(evictedEventually) << "Unpinned and clean, it should be evictable like any other.";
    EXPECT_EQ(pageTableEntry(0, 0, 0), SVO_PAGE_COMPRESSED);
}

TEST_F(DensityPagerTest, SlotsOwnDistinctPagesForLife) {
    bringUp( 3);

    std::vector<uint32_t> pages;
    for (uint32_t s = 0; s < 3; ++s) {
        const uint32_t p = pager.pageForSlot(s);
        EXPECT_NE(p, UINT32_MAX);
        EXPECT_TRUE(svoPageIsResident(p)) << "A slot's page must be a real index.";
        pages.push_back(p);
    }

    EXPECT_NE(pages[0], pages[1]);
    EXPECT_NE(pages[1], pages[2]);
    EXPECT_NE(pages[0], pages[2]);

    uint32_t page = 0;
    ASSERT_EQ(pager.makeResident(0, 0, 0, page, stream), ResidencyStatus::Cleared);
    const uint32_t held = page;
    for (uint32_t s = 0; s < 3; ++s) {
        if (pager.pageForSlot(s) == held) {
            EXPECT_EQ(pageTableEntry(0, 0, 0), held)
                << "The table must name the page the slot owns.";
        }
    }
    for (uint32_t s = 0; s < 3; ++s) EXPECT_EQ(pager.pageForSlot(s), pages[s]);
}

TEST_F(DensityPagerTest, OutOfGridCoordinatesAreRefusedNotClamped) {
    bringUp();

    uint32_t page = 0;
    EXPECT_EQ(pager.makeResident(-1, 0, 0, page, stream), ResidencyStatus::Invalid);
    EXPECT_EQ(pager.makeResident(4, 0, 0, page, stream), ResidencyStatus::Invalid);
    EXPECT_EQ(pager.makeResident(0, 99, 0, page, stream), ResidencyStatus::Invalid);
    EXPECT_FALSE(pager.pin(-1, 0, 0));
    EXPECT_FALSE(pager.unpin(-1, 0, 0));
}

TEST_F(DensityPagerTest, ThePageTableRefusesASentinelAsAPageIndex) {
    bringUp();

    EXPECT_FALSE(svo.setPageIndexForChunk(0, 0, 0, SVO_PAGE_COMPRESSED));
    EXPECT_FALSE(svo.setPageIndexForChunk(0, 0, 0, SVO_PAGE_EMPTY));
    EXPECT_FALSE(svo.setPageIndexForChunk(0, 0, 0, svo.mipCapacityPages()))
        << "An index beyond the pool resolves to memory that is not a page. The bound is the "
           "whole unified pool, not the LOD0 claim -- a global allocator hands LOD0 pages from "
           "anywhere in it, so a literal here would either pass a real page or go stale.";
    EXPECT_FALSE(svo.setPageIndexForChunk(0, 0, 0, 0)) << "an unheld page is not a valid grant";
    uint32_t page = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(0, 0, 0, page, stream), ResidencyStatus::Cleared);
    EXPECT_TRUE(svo.setPageIndexForChunk(0, 0, 0, page));
}

TEST_F(DensityPagerTest, TheOwnerRefusesToStampAbsenceOverALivePage) {
    bringUp();

    uint32_t page = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(0, 0, 0, page, stream), ResidencyStatus::Cleared);
    ASSERT_TRUE(svoPageIsResident(pageTableEntry(0, 0, 0)));

    EXPECT_FALSE(svo.revokePageEntry(0, 0, SVO_PAGE_EMPTY))
        << "EMPTY is authoritative 'there is nothing here'. Stamping it over a live page is how "
           "a chunk with density reads as sky and is never requested back.";
    EXPECT_FALSE(svo.revokePageEntry(0, 0, SVO_PAGE_SOLID));
    EXPECT_FALSE(svo.revokePageEntry(0, 0, SVO_PAGE_FALLBACK));

    EXPECT_TRUE(svoPageIsResident(pageTableEntry(0, 0, 0)))
        << "A refused revoke must leave the entry alone.";

    EXPECT_TRUE(svo.revokePageEntry(0, 0, SVO_PAGE_COMPRESSED));
    EXPECT_EQ(pageTableEntry(0, 0, 0), SVO_PAGE_COMPRESSED);

    EXPECT_FALSE(svo.revokePageEntry(0, 0, SVO_PAGE_COMPRESSED))
        << "There is nothing left to revoke; a second revoke must report that rather than "
           "silently succeeding, or a double-revoke would look like two evictions.";
}

TEST_F(DensityPagerTest, ARevokedPageStopsBeingMirroredByTheArena) {
    bringUp( 2);

    uint32_t a = UINT32_MAX, b = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(0, 0, 0, a, stream), ResidencyStatus::Cleared);
    ASSERT_EQ(pager.makeResident(1, 0, 0, b, stream), ResidencyStatus::Cleared);
    ASSERT_TRUE(pager.arena().isResident(0));

    uint32_t c = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(2, 0, 0, c, stream), ResidencyStatus::Cleared);

    EXPECT_FALSE(pager.arena().isResident(0))
        << "the ledger evicted chunk 0 and the arena went on thinking it held it";

    EXPECT_EQ(c, a)
        << "precondition: a pool sized to its working set hands the freed page straight back, "
           "which is the sharpest form of why the arena cannot infer an eviction from the slot "
           "it was handed -- it got the SAME slot back and must still be told by the revoke.";

    EXPECT_EQ(pager.stats().evictions, 1u);
    EXPECT_TRUE(pager.arena().validateIndices())
        << "the unbind left the free list, the LRU or the counters inconsistent";
}

TEST_F(DensityPagerTest, ACascadeMayTakeTheWholePoolBecauseNothingPartitionsIt) {
    bringUp( 8);

    const GlobalPageManager* pages = pager.pageManager();
    ASSERT_NE(pages, nullptr);

    const uint32_t poolPages = svo.unifiedPool()->pageCount();
    ASSERT_GT(poolPages, 3u) << "precondition: the pool has room past the old ceiling of 3";

    for (uint32_t i = 0; i < poolPages; ++i) {
        uint32_t page = UINT32_MAX;
        pager.makeResident((int32_t)(i % 4), (int32_t)(i / 4), 0, page, stream);
    }

    EXPECT_GT(pages->coordinatorView().residentPages(0), 3u)
        << "LOD0 stopped at the ceiling this refactor deleted. There is no per-cascade quota: a "
           "cascade competes for the one pool on the addition queue's terms. What keeps it from "
           "starving the coarse horizon is that the queue is sorted coarse-first, not a cap.";
}

namespace {
    // What GlobalPageManager::acquirePageFor() used to be. It is gone from the engine
    // because a single-key, on-demand acquire is exactly the CPU-side allocation the
    // pull-only cache bans -- but a test still needs to put one page in the ledger.
    uint32_t acquireOne(GlobalPageManager& pages, PageKey key) {
        if (pages.isResident(key)) return pages.pageOf(key);

        std::vector<compute::svo::PageOperation> ops;
        pages.planResidency(std::vector<PageKey>{ key }, UINT32_MAX, ops);
        return pages.pageOf(key);
    }
}

TEST_F(DensityPagerTest, AnIdleCascadeLendsItsShareToABusyOne) {
    ASSERT_TRUE(svo.initialize(cuda, 8, tinyWorld()));

    compute::memory::UnifiedPagePool* pool = svo.unifiedPool();
    ASSERT_NE(pool, nullptr);

    CascadeBudgetConfig budget;
    budget.maxLod = 2; // The tested LOD1 is a root. No hidden charge for ten ancestors.

    GlobalPageManager pages;
    ASSERT_TRUE(pages.initialize(&svo, pool, budget));

    const uint32_t capacity = pool->pageCount();

    uint32_t taken = 0;
    for (uint32_t i = 0; i < capacity; ++i) {
        const uint32_t page =
            acquireOne(pages, makePageKey(static_cast<int32_t>(i), 0, 0, 1));
        if (page == compute::memory::kInvalidPage) break;
        ++taken;
    }

    EXPECT_EQ(taken, capacity)
        << "cascade 1 could not reach the whole pool while every other cascade sat idle. "
           "Under the old static partition its share was fixed at bring-up and the rest of "
           "the pool was unreachable no matter how hard it thrashed -- that is the partition "
           "this refactor exists to delete.";

    EXPECT_EQ(pool->freePages(), 0u);
    EXPECT_TRUE(pages.validate());

    pages.destroy();
}

TEST_F(DensityPagerTest, APinnedPageIsNotEvictedFromACascadeWithNoArena) {
    ASSERT_TRUE(svo.initialize(cuda, 8, tinyWorld()));

    compute::memory::UnifiedPagePool* pool = svo.unifiedPool();
    ASSERT_NE(pool, nullptr);

    CascadeBudgetConfig budget;
    budget.maxLod = 2; // The tested LOD1 is a root. No hidden charge for ten ancestors.

    GlobalPageManager pages;
    ASSERT_TRUE(pages.initialize(&svo, pool, budget));
    ASSERT_TRUE(pages.registerCascade(1, nullptr, nullptr));

    const PageKey pinned = makePageKey(0, 0, 0, 1);
    const PageKey other  = makePageKey(1, 0, 0, 1);

    const uint32_t pinnedPage = acquireOne(pages, pinned);
    ASSERT_NE(pinnedPage, compute::memory::kInvalidPage);
    ASSERT_NE(acquireOne(pages, other), compute::memory::kInvalidPage);

    ASSERT_TRUE(pages.pin(pinned));
    EXPECT_EQ(pages.pinnedPages(1), 1u);

    for (int32_t z = 0; z < 2; ++z) {
        for (int32_t y = 0; y < 2; ++y) {
            for (int32_t x = 0; x < 2; ++x) {
                if (x == 0 && y == 0 && z == 0) continue;
                acquireOne(pages, makePageKey(x, y, z, 1));
            }
        }
    }

    EXPECT_TRUE(pages.isResident(pinned))
        << "a pinned coarse page was evicted -- a kernel may still be writing that page, and "
           "these cascades have no arena of their own to refuse on their behalf";
    EXPECT_EQ(pages.pageOf(pinned), pinnedPage)
        << "the pin held the key resident but not the exact page behind it";

    EXPECT_TRUE(pages.unpin(pinned));
    EXPECT_EQ(pages.pinnedPages(1), 0u);
    EXPECT_TRUE(pages.validate());

    pages.destroy();
}

TEST_F(DensityPagerTest, TheOwnerWillNotStampAnotherCascadesTable) {
    bringUp();

    CascadePageOwner owner;
    ASSERT_TRUE(owner.initialize(&svo, 0));

    uint32_t page = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(1, 0, 0, page, stream), ResidencyStatus::Cleared);
    ASSERT_TRUE(svoPageIsResident(pageTableEntry(1, 0, 0)));

    owner.onPageRevoked(makePageKey(1, 0, 0, 3), page);

    EXPECT_EQ(owner.stats().revokes, 0u);
    EXPECT_EQ(owner.stats().stampFailures, 1u);
    EXPECT_TRUE(svoPageIsResident(pageTableEntry(1, 0, 0)))
        << "A cascade-3 key must not reach cascade 0's table.";

    owner.onPageRevoked(makePageKey(1, 0, 0, 0), page);

    EXPECT_EQ(owner.stats().revokes, 1u);
    EXPECT_EQ(pageTableEntry(1, 0, 0), SVO_PAGE_COMPRESSED);
}

TEST_F(DensityPagerTest, AnOutOfGridKeyIsReportedRatherThanStampingSomeoneElse) {
    bringUp();

    CascadePageOwner owner;
    ASSERT_TRUE(owner.initialize(&svo, 0));

    EXPECT_EQ(owner.unitIndexOf(makePageKey(-1, 0, 0, 0)), UINT32_MAX);
    EXPECT_EQ(owner.unitIndexOf(makePageKey(4, 0, 0, 0)), UINT32_MAX);

    owner.onPageRevoked(makePageKey(99, 0, 0, 0), 0);
    EXPECT_EQ(owner.stats().revokes, 0u);
    EXPECT_EQ(owner.stats().stampFailures, 1u);
}

TEST_F(DensityPagerTest, EveryUnitIndexRoundTripsThroughItsKey) {
    bringUp();

    CascadePageOwner owner;
    ASSERT_TRUE(owner.initialize(&svo, 0));

    const uint32_t cells = 4u * 4u * 4u;
    for (uint32_t unit = 0; unit < cells; ++unit) {
        const PageKey key = owner.keyOfUnit(unit);
        ASSERT_NE(key, kInvalidPageKey) << "unit " << unit;
        EXPECT_EQ(owner.unitIndexOf(key), unit)
            << "unit " << unit << " came back as a different cell; the owner would stamp the "
               "wrong entry and leave the real one pointing at a recycled page.";
    }

    EXPECT_EQ(owner.keyOfUnit(cells), kInvalidPageKey);
}

class DensityPagerAnnounceTest : public DensityPagerTest {
protected:
    std::vector<uint32_t> drainAnnounced() {
        std::vector<uint32_t> out;
        svo.drainChunksWithNewDensity(out);
        return out;
    }

    uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) const {
        return uint32_t(cy) * 4 * 4 + uint32_t(cz) * 4 + uint32_t(cx);
    }

    // What Phase 1 does for the frame. A BoundarySample fault cannot allocate -- it
    // reads a page the plan already granted -- so a test that means to exercise one
    // has to grant it first, exactly as the frame would.
    void predict(int32_t cx, int32_t cy, int32_t cz) {
        GlobalPageManager* pages = pager.pageManager();
        ASSERT_NE(pages, nullptr);

        std::vector<compute::svo::PageOperation> ops;
        pages->planResidency(std::vector<PageKey>{ makePageKey(cx, cy, cz, 0) },
                             UINT32_MAX, ops);
    }

    bool announced(const std::vector<uint32_t>& list, int32_t cx, int32_t cy, int32_t cz) const {
        return std::find(list.begin(), list.end(), macroOf(cx, cy, cz)) != list.end();
    }
};

TEST_F(DensityPagerAnnounceTest, ABoundarySampleNeverAnnouncesTheChunkAsMeshable) {
    bringUp( 4);
    drainAnnounced();
    predict(1, 0, 1);

    uint32_t page = UINT32_MAX;
    const ResidencyStatus st = pager.makeResident(
        1, 0, 1, page, stream,
        DensityPager::ResidencyPurpose::BoundarySample);
    ASSERT_NE(st, ResidencyStatus::ArenaFull);
    ASSERT_NE(st, ResidencyStatus::Invalid);

    ASSERT_NE(page, UINT32_MAX);
    EXPECT_TRUE(svoPageIsResident(pageTableEntry(1, 0, 1)))
        << "the boundary sample did not get a page; the mesher would read air across the seam";

    EXPECT_TRUE(drainAnnounced().empty())
        << "a chunk faulted in for boundary sampling was queued for meshing -- this is the "
           "cascade: each of a job's neighbours becomes a job, whose neighbours become jobs";

    EXPECT_EQ(pager.stats().boundarySampleFaults, 1u);
}

TEST_F(DensityPagerAnnounceTest, BindingAPageThePlanAlreadyGrantedIsNotADrift) {
    bringUp( 4);
    predict(1, 0, 1);

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(1, 0, 1, page, stream), ResidencyStatus::ArenaFull);
    ASSERT_TRUE(pager.arena().isResident(macroOf(1, 0, 1)));

    const CoordinatorResidencyStats& res = pager.residencyStats();
    EXPECT_EQ(res.planned, 1u) << "the bind did not recognise the page as one the plan named";
    EXPECT_EQ(res.grants, 1u)  << "a page was handed out and not counted as a grant";
    EXPECT_EQ(res.onDemandGrants, 0u)
        << "the plan had already granted this page; allocating a second one behind it is the "
           "debt the pull-only cache exists to pay off";
    EXPECT_EQ(res.desyncs, 0u)
        << "the ledger leading the arena is the design, not a divergence";
}

TEST_F(DensityPagerAnnounceTest, AChunkSomebodyActuallyWantsIsStillAnnounced) {
    bringUp( 4);
    drainAnnounced();

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(1, 0, 1, page, stream), ResidencyStatus::ArenaFull);

    EXPECT_TRUE(announced(drainAnnounced(), 1, 0, 1))
        << "the streamer's own fault-in stopped reaching the bake queue; nothing would ever mesh";
    EXPECT_EQ(pager.stats().boundarySampleFaults, 0u);
}

TEST_F(DensityPagerAnnounceTest, AChunkFirstMetAsANeighbourIsAnnouncedWhenItIsFinallyWanted) {
    bringUp( 4);
    drainAnnounced();
    predict(1, 0, 1);

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(1, 0, 1, page, stream,
                                 DensityPager::ResidencyPurpose::BoundarySample),
              ResidencyStatus::ArenaFull);
    ASSERT_TRUE(drainAnnounced().empty());
    EXPECT_TRUE(pager.slotIsGhostNeighbour(pager.arena().slotOf(macroOf(1, 0, 1))))
        << "the slot is not marked as owing an announcement, so the debt cannot be paid";

    uint32_t again = UINT32_MAX;
    EXPECT_EQ(pager.makeResident(1, 0, 1, again, stream), ResidencyStatus::AlreadyResident);
    EXPECT_EQ(again, page);

    EXPECT_TRUE(announced(drainAnnounced(), 1, 0, 1))
        << "a chunk met as a neighbour and wanted afterwards was never announced -- it holds "
           "density that nothing will ever mesh";
    EXPECT_EQ(pager.stats().deferredAnnouncements, 1u);

    EXPECT_FALSE(pager.slotIsGhostNeighbour(pager.arena().slotOf(macroOf(1, 0, 1))));
    uint32_t third = UINT32_MAX;
    EXPECT_EQ(pager.makeResident(1, 0, 1, third, stream), ResidencyStatus::AlreadyResident);
    EXPECT_TRUE(drainAnnounced().empty()) << "the announcement debt was paid twice";
}

TEST_F(DensityPagerAnnounceTest, AChunkComingHomeFromCompressedOwesNothingEitherWay) {
    bringUp( 1);
    drainAnnounced();

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(0, 0, 0, page, stream), ResidencyStatus::ArenaFull);
    ASSERT_NE(pager.makeResident(1, 0, 0, page, stream), ResidencyStatus::ArenaFull);
    ASSERT_EQ(pageTableEntry(0, 0, 0), SVO_PAGE_COMPRESSED) << "no eviction happened";
    drainAnnounced();
    predict(0, 0, 0);

    uint32_t back = UINT32_MAX;
    ASSERT_NE(pager.makeResident(0, 0, 0, back, stream,
                                 DensityPager::ResidencyPurpose::BoundarySample),
              ResidencyStatus::ArenaFull);
    EXPECT_TRUE(drainAnnounced().empty());
    EXPECT_FALSE(pager.slotIsGhostNeighbour(pager.arena().slotOf(macroOf(0, 0, 0))))
        << "a chunk that merely came home was recorded as owing an announcement";
    EXPECT_EQ(pager.stats().boundarySampleFaults, 0u)
        << "coming home from COMPRESSED is not a suppressed gain; counting it as one would "
           "make the ghost-neighbour figure meaningless in a churning arena";
}

class DensityPagerSourceTest : public DensityPagerTest {
protected:
    std::vector<uint32_t> regenerated;

    std::unordered_map<uint32_t, std::vector<uint8_t>> proceduralBytes;

    static std::vector<uint8_t> proceduralFor(uint32_t macro) {
        return patternedChunk(100u + macro);
    }

    void installRegenerator() {
        pager.setRegenerator([this](int32_t cx, int32_t cy, int32_t cz,
                                    uint32_t pageIndex, CUstream s) {
            const uint32_t macro = uint32_t(cy) * 4 * 4 + uint32_t(cz) * 4 + uint32_t(cx);
            regenerated.push_back(macro);

            const std::vector<uint8_t>& bytes =
                proceduralBytes.emplace(macro, proceduralFor(macro)).first->second;

            const CUdeviceptr dst = svo.getVoxelPool(0) + size_t(pageIndex) * SVO_PAGE_VOXELS;
            EXPECT_EQ(cuMemcpyHtoDAsync(dst, bytes.data(), bytes.size(), s), CUDA_SUCCESS);
            return true;
        });
    }

    void stampProcedural(int32_t cx, int32_t cy, int32_t cz, const std::vector<uint8_t>& bytes) {
        uint32_t page = UINT32_MAX;
        const ResidencyStatus st = pager.makeResident(cx, cy, cz, page, stream);
        ASSERT_NE(page, UINT32_MAX) << "makeResident: " << toString(st);

        const CUdeviceptr dst = svo.getVoxelPool(0) + size_t(page) * SVO_PAGE_VOXELS;
        ASSERT_EQ(cuMemcpyHtoDAsync(dst, bytes.data(), bytes.size(), stream), CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }
};

TEST_F(DensityPagerSourceTest, ProceduralDensityIsNeverEncodedOrStored) {
    bringUp( 2);
    installRegenerator();

    stampProcedural(0, 0, 0, proceduralFor(0));
    stampProcedural(1, 0, 0, proceduralFor(1));

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(2, 0, 0, page, stream), ResidencyStatus::ArenaFull);
    ASSERT_NE(pager.makeResident(3, 0, 0, page, stream), ResidencyStatus::ArenaFull);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_EQ(pager.seedStats().encodes, 0u)
        << "the encoder ran on density the scene already describes exactly";
    EXPECT_EQ(pager.seedStats().storedBytes, 0u)
        << "a purely procedural session produced save-file bytes";
    EXPECT_FALSE(pager.store()->has(0));
}

TEST_F(DensityPagerSourceTest, AProceduralWorldNeverExhaustsTheArena) {
    bringUp( 2);
    installRegenerator();

    stampProcedural(0, 0, 0, proceduralFor(0));
    stampProcedural(1, 0, 0, proceduralFor(1));

    uint32_t page = UINT32_MAX;
    const ResidencyStatus st = pager.makeResident(2, 0, 0, page, stream);
    EXPECT_NE(st, ResidencyStatus::ArenaFull) << "status: " << toString(st);
    EXPECT_NE(page, UINT32_MAX);
    EXPECT_GT(pager.stats().discards, 0u) << "a slot was freed, but not by discarding";
}

TEST_F(DensityPagerSourceTest, ADiscardedChunkIsRebuiltByTheRegenerator) {
    bringUp( 2);
    installRegenerator();

    stampProcedural(0, 0, 0, proceduralFor(0));
    stampProcedural(1, 0, 0, proceduralFor(1));

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(2, 0, 0, page, stream), ResidencyStatus::ArenaFull);
    ASSERT_NE(pager.makeResident(3, 0, 0, page, stream), ResidencyStatus::ArenaFull);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    ASSERT_EQ(pageTableEntry(0, 0, 0), SVO_PAGE_COMPRESSED)
        << "an evicted chunk must not be marked EMPTY -- nothing would ever ask for it back";
    ASSERT_FALSE(pager.arena().isResident(0));

    regenerated.clear();
    const uint64_t regensBefore = pager.stats().regenerations;

    uint32_t back = UINT32_MAX;
    const ResidencyStatus st = pager.makeResident(0, 0, 0, back, stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_EQ(st, ResidencyStatus::Regenerated) << "status: " << toString(st);
    ASSERT_EQ(regenerated.size(), 1u);
    EXPECT_EQ(regenerated[0], 0u);

    EXPECT_EQ(readPage(back), proceduralFor(0))
        << "the rebuilt page does not hold this chunk's procedural density";
    EXPECT_EQ(pager.stats().regenerations, regensBefore + 1u);
}

TEST_F(DensityPagerSourceTest, ARegeneratedChunkHasItsCoarseLodsRebuiltToo) {
    bringUp( 2);
    installRegenerator();

    stampProcedural(0, 0, 0, proceduralFor(0));
    stampProcedural(1, 0, 0, proceduralFor(1));

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(2, 0, 0, page, stream), ResidencyStatus::ArenaFull);
    ASSERT_NE(pager.makeResident(3, 0, 0, page, stream), ResidencyStatus::ArenaFull);

    uint32_t back = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(0, 0, 0, back, stream), ResidencyStatus::Regenerated);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    const std::vector<uint8_t> lod1 = readPageLod(back, 1, 16);

    generateMipsFor(0, 0, 0, back);
    const std::vector<uint8_t> reference = readPageLod(back, 1, 16);

    EXPECT_EQ(lod1, reference)
        << "LOD1 was stale after a regeneration -- correct up close, wrong at distance, "
           "which reads as an LOD-selection bug and is not one";
}

TEST_F(DensityPagerSourceTest, AnEditedChunkIsStillEncodedAndSurvivesEviction) {
    bringUp( 2);
    installRegenerator();

    const std::vector<uint8_t> sculpted = patternedChunk(3);
    stamp(0, 0, 0, sculpted);
    stampProcedural(1, 0, 0, proceduralFor(1));

    EXPECT_EQ(pager.seedStats().encodes, 1u) << "exactly the edited chunk should have been encoded";
    EXPECT_GT(pager.seedStats().storedBytes, 0u);

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(2, 0, 0, page, stream), ResidencyStatus::ArenaFull);
    ASSERT_NE(pager.makeResident(3, 0, 0, page, stream), ResidencyStatus::ArenaFull);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_FALSE(pager.arena().isResident(0));

    uint32_t back = UINT32_MAX;
    const ResidencyStatus st = pager.makeResident(0, 0, 0, back, stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_EQ(st, ResidencyStatus::Decoded) << "status: " << toString(st);
    EXPECT_EQ(readPage(back), sculpted) << "the sculpted density did not survive the round trip";
}


TEST_F(DensityPagerTest, ADelayedGrantDoesNotSurviveSceneReset) {
    bringUp(2);
    auto* pages = pager.pageManager();
    const auto key = makePageKey(1, 0, 0, 0);
    std::vector<PageOperation> ops;
    ASSERT_EQ(pages->planResidency({key}, 1, ops), 1u);
    EXPECT_FALSE(pager.arena().isResident(1));
    EXPECT_EQ(pages->coordinatorView().lastVisibleFrame(key), 0u);
    pager.resetResidency();
    EXPECT_FALSE(pages->isResident(key));
    EXPECT_EQ(svo.unifiedPool()->pagesInUse(), 0u);
    EXPECT_TRUE(pages->validate());
}

TEST_F(DensityPagerTest, InvalidationDoesNotChangeTheLedgerOrTouchTemperature) {
    bringUp(1);
    auto* pages = pager.pageManager();
    uint32_t page = UINT32_MAX;
    ASSERT_EQ(pager.makeResident(1, 0, 0, page, stream), ResidencyStatus::Cleared);
    const auto before = pages->residencyStats();
    const auto stats = pages->stats();
    const auto pool = svo.unifiedPool()->stats();
    pager.invalidateChunk(1, 0, 0);
    pager.invalidateChunk(2, 0, 0);
    EXPECT_EQ(pageTableEntry(1, 0, 0), page);
    EXPECT_EQ(pages->residencyStats().requested, before.requested);
    EXPECT_EQ(pages->stats().temperatureUpdates, stats.temperatureUpdates);
    EXPECT_EQ(svo.unifiedPool()->stats().acquires, pool.acquires);
    EXPECT_EQ(svo.unifiedPool()->stats().releases, pool.releases);
    uint32_t refreshed = UINT32_MAX;
    EXPECT_EQ(pager.makeResident(1, 0, 0, refreshed, stream), ResidencyStatus::Cleared);
    EXPECT_EQ(refreshed, page);
    EXPECT_EQ(svo.unifiedPool()->stats().acquires, pool.acquires);
    EXPECT_TRUE(pages->validate());
}

TEST_F(DensityPagerTest, VirtualTerrainIsColdUntilDemandAndRefreshesInPlace) {
    namespace fs = std::filesystem;
    bringUp(2);
    const auto path = fs::temp_directory_path() /
        ("IsolithCUDA-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    VoxelDataProvider data;
    ASSERT_TRUE(data.open(path));
    ASSERT_TRUE(data.bindGrid({4,4,4,0,0,0,1}));
    pager.setProvider(&data);
    auto& store = data.terrain();
    TerrainPage tile{};
    tile.desc.layer = 11;
    tile.desc.bottom = 4;
    tile.desc.minimum = 29;
    tile.desc.maximum = 44.5f;
    tile.desc.lastY = 1;
    tile.bytes.resize(4096);
    for (unsigned i = 0; i < 1024; ++i) {
        const float h = (i == 9) ? TerrainHole : 29.f + float(i % 32) * .5f;
        std::memcpy(tile.bytes.data() + i * 4, &h, 4);
    }
    TerrainPage tunnel{};
    tunnel.desc.layer = 12;
    tunnel.desc.kind = TerrainKind::Voxel;
    tunnel.desc.op = TerrainOp::Masked;
    tunnel.desc.order = 1;
    tunnel.bytes.resize(65536, 0);
    const int cut = 12 * 1024 + 97;
    tunnel.bytes[32768 + cut] = 255;

    const auto version = svo.getTableVersion();
    {
        auto tx = store.begin();
        ASSERT_TRUE(tx && tx->put(tile) && tx->put(tunnel) && tx->commit());
    }
    EXPECT_EQ(svo.getTableVersion(), version);
    EXPECT_EQ(pager.terrainStats().deviceBytes, 0u);
    EXPECT_EQ(pager.pageManager()->residencyStats().requested, 0u);
    ASSERT_TRUE(data.close());
    ASSERT_TRUE(data.open(path));
    auto pull = [&](int cy, uint32_t& slot) {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        do {
            const auto state = pager.makeResident(0, cy, 0, slot, stream);
            if (state != ResidencyStatus::Missing)
                return state == ResidencyStatus::Regenerated && cuStreamSynchronize(stream) == CUDA_SUCCESS;
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < limit);
        return false;
    };
    uint32_t first = UINT32_MAX;
    for (int cy = 0; cy <= 1; ++cy) {
        uint32_t slot = UINT32_MAX;
        ASSERT_TRUE(pull(cy, slot));
        if (!cy) first = slot;
        const auto values = readPage(slot);
        for (int i = 0; i < 32768; ++i) {
            const float distance = (cy*32 + i/1024) - (29.f + float(i % 32)*.5f);
            const int expected = ((i % 1024) == 9 || (!cy && (i == cut || i < 4096))) ? 0
                : std::clamp(int(127.5f - 63.5f * distance), 0, 255);
            ASSERT_NEAR(int(values[i]), expected, 1) << cy << '/' << i;
        }
    }
    const auto grants = pager.pageManager()->residencyStats().granted;
    ASSERT_TRUE(store.undo());
    EXPECT_GT(readPage(first)[cut+1], 127);
    uint32_t refreshed = UINT32_MAX;
    ASSERT_TRUE(pull(0, refreshed));
    ASSERT_EQ(refreshed, first);
    EXPECT_EQ(readPage(refreshed), std::vector<uint8_t>(32768, 0));
    ASSERT_TRUE(store.redo());
    ASSERT_TRUE(pull(0, refreshed));
    EXPECT_EQ(readPage(refreshed)[cut], 0);
    EXPECT_GT(readPage(refreshed)[cut+1], 127);
    EXPECT_EQ(pager.pageManager()->residencyStats().granted, grants);
    pager.setProvider(nullptr);
    ASSERT_TRUE(data.close());
    std::error_code ec;
    fs::remove_all(path, ec);
    EXPECT_FALSE(ec);
}
