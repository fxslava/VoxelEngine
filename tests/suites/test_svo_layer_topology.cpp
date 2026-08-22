#include <gtest/gtest.h>

#include "support/test_utils.h"

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoLayerTopology.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/svoScout.h"
#include "compute/svo/voxelLayer.h"
#include "core/pageIdFeedback.h"

#include <algorithm>
#include <array>
#include <vector>

using test_utils::VoxelCodecTestBase;
using namespace compute::svo;

namespace {
    constexpr uint32_t kGrid = 16;
    constexpr float    kSpan = 512.0f;

    SvoWorldConfig world() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { kSpan, kSpan, kSpan };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
        return cfg;
    }

    struct Chunk { int32_t x = 0, y = 0, z = 0; };

    uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) {
        return uint32_t(cy) * kGrid * kGrid + uint32_t(cz) * kGrid + uint32_t(cx);
    }

    std::vector<uint8_t> somePage(uint32_t seed) {
        std::vector<uint8_t> d(SVO_PAGE_VOXELS, 0);
        for (uint32_t y = 0; y < 32; ++y) {
            for (uint32_t z = 0; z < 32; ++z) {
                for (uint32_t x = 0; x < 32; ++x) {
                    const int dx = int(x) - 16, dy = int(y) - 16, dz = int(z) - 16;
                    const bool solid = (dx * dx + dy * dy + dz * dz) < int(60 + seed % 30);
                    d[y * 1024 + z * 32 + x] = solid ? uint8_t(220) : uint8_t(0);
                }
            }
        }
        return d;
    }

}

class SvoAncestorTest : public ::testing::Test {};

TEST_F(SvoAncestorTest, AChunksAncestorsAreOnePerCascadeAboveIt) {
    std::vector<AncestorRequest> out;
    expandAncestors(5, 3, 9,  0, SVO_MAX_LODS, kGrid, kGrid, kGrid, out);

    ASSERT_EQ(out.size(), SVO_MAX_LODS - 1u);
    for (uint32_t i = 0; i < out.size(); ++i) {
        EXPECT_EQ(out[i].lod, i + 1u) << "cascade order";
    }

    for (const AncestorRequest& parent : out) {
        const GroupRef expected = coarseGroupOf(5, 3, 9, parent.lod, kGrid, kGrid, kGrid);
        ASSERT_TRUE(expected.valid);
        EXPECT_EQ(parent.groupIndex, expected.index) << "cascade " << parent.lod;
    }
}

TEST_F(SvoAncestorTest, ACoarseRequestsAncestorsStartAboveIt) {
    std::vector<AncestorRequest> out;
    expandAncestors(5, 3, 9,  4, SVO_MAX_LODS, kGrid, kGrid, kGrid, out);

    ASSERT_EQ(out.size(), SVO_MAX_LODS - 5u);
    EXPECT_EQ(out.front().lod, 5u);
    EXPECT_EQ(out.back().lod, SVO_MAX_LODS - 1u);
}

TEST_F(SvoAncestorTest, NeighbouringChunksShareTheirDeepAncestors) {
    std::vector<AncestorRequest> a, b;
    expandAncestors(0, 0, 0, 0, SVO_MAX_LODS, kGrid, kGrid, kGrid, a);
    expandAncestors(1, 0, 0, 0, SVO_MAX_LODS, kGrid, kGrid, kGrid, b);

    ASSERT_EQ(a.size(), b.size());

    uint32_t shared = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].lod, b[i].lod);
        if (a[i].groupIndex == b[i].groupIndex) ++shared;
    }

    EXPECT_EQ(shared, a.size());
}

TEST_F(SvoAncestorTest, AChunkOutsideTheGridProducesNoAncestors) {
    std::vector<AncestorRequest> out;
    expandAncestors(int32_t(kGrid) + 4, 0, 0, 0, SVO_MAX_LODS, kGrid, kGrid, kGrid, out);
    EXPECT_TRUE(out.empty());
}

class SvoLayerTopologyTest : public VoxelCodecTestBase {
protected:
    SvoManager     svo;
    DensityPager   pager;
    BitstreamArena l2;
    CUstream       stream = nullptr;

    CascadeSectorSpace   globalSpace;
    SectorBitstreamStore globalSectors;

    VoxelLayerRegistry layers;

    uint32_t scratchPage = UINT32_MAX;

    void bringUp(std::initializer_list<uint32_t> coarseCascades = {}) {
        ASSERT_TRUE(svo.initialize(cuda, 64, world()));
        for (const uint32_t lod : coarseCascades) {
            ASSERT_TRUE(svo.initializeCoarseCascade(lod, 32)) << "cascade " << lod;
        }

        BitstreamArenaConfig l2cfg;
        l2cfg.budgetBytes = 8u * 1024u * 1024u;
        l2.initialize(l2cfg);

        ASSERT_TRUE(globalSpace.initialize(kGrid, kGrid, kGrid));
        ASSERT_TRUE(globalSectors.initialize(&l2, &globalSpace));

        DensityArenaConfig cfg;
        cfg.slotCount = 8;
        cfg.encodeDebounceTicks = 0;
        cfg.maxEncodesPerTick = 4;
        cfg.sectorPrefetchPages = 1;
        ASSERT_TRUE(pager.initialize(cuda, &svo, cfg, &l2));

        stream = cuda->getMainStream();

        scratchPage = svo.reservePageIndex(stream);
        ASSERT_NE(scratchPage, UINT32_MAX);
    }

    void TearDown() override {
        layers.clear();
        pager.destroy();
        globalSectors.shutdown();
        l2.shutdown();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    VoxelLayer* makeLayer(uint64_t uuid,
                          const std::vector<Chunk>& chunks,
                          std::initializer_list<uint32_t> coarseCascades = {}) {
        int32_t lo[3] = { INT32_MAX, INT32_MAX, INT32_MAX };
        int32_t hi[3] = { 0, 0, 0 };
        for (const Chunk& c : chunks) {
            const int32_t v[3] = { c.x, c.y, c.z };
            for (int a = 0; a < 3; ++a) {
                lo[a] = std::min(lo[a], v[a]);
                hi[a] = std::max(hi[a], v[a]);
            }
        }

        VoxelLayerDesc desc;
        desc.uuid  = uuid;
        desc.name  = "TopologyLayer";
        desc.minCx = uint32_t(lo[0]); desc.maxCx = uint32_t(hi[0]);
        desc.minCy = uint32_t(lo[1]); desc.maxCy = uint32_t(hi[1]);
        desc.minCz = uint32_t(lo[2]); desc.maxCz = uint32_t(hi[2]);

        auto owned = std::make_unique<VoxelLayer>();
        if (!owned->initialize(cuda, desc, kGrid, kGrid, kGrid)) return nullptr;
        VoxelLayer* layer = layers.add(std::move(owned));
        if (!layer) return nullptr;

        for (size_t i = 0; i < chunks.size(); ++i) {
            const int32_t cx = chunks[i].x, cy = chunks[i].y, cz = chunks[i].z;
            if (!bankOnePage(layer, 0, macroOf(cx, cy, cz), uint32_t(i))) return nullptr;

            for (const uint32_t lod : coarseCascades) {
                const GroupRef group = coarseGroupOf(cx, cy, cz, lod, kGrid, kGrid, kGrid);
                if (!group.valid) return nullptr;
                if (!bankOnePage(layer, lod, group.index, uint32_t(i) + 100u)) return nullptr;
            }
        }
        return layer;
    }

    bool bankOnePage(VoxelLayer* layer, uint32_t lod, uint32_t pageIndex, uint32_t seed) {
        const SectorSpace* space = layer->cascades().cascade(lod);
        if (!space || !space->isValid()) return false;

        const uint32_t sector = space->sectorOf(pageIndex);
        const uint32_t slot   = space->slotOf(pageIndex);
        if (sector == kInvalidSector || slot >= kPagesPerSector) return false;

        const uint32_t page = scratchPage;
        if (page == UINT32_MAX) return false;

        const std::vector<uint8_t> density = somePage(seed);
        if (cuMemcpyHtoDAsync(svo.getVoxelPool(0) + size_t(page) * SVO_PAGE_VOXELS,
                              density.data(), density.size(), stream) != CUDA_SUCCESS) return false;
        if (cuStreamSynchronize(stream) != CUDA_SUCCESS) return false;

        SectorEncodeRequest request;
        request.poolBase    = svo.getVoxelPool(0);
        request.lod         = lod;
        request.sectorIndex = sector;
        request.cls         = BitstreamClass::Voxelized;
        request.pageIndices.push_back(page);
        request.occupancy   = 1ull << slot;

        const bool ok = pager.encodeSectorNow(request, stream, &layer->store());
        cuStreamSynchronize(stream);
        return ok;
    }

    uint32_t stateAt(int32_t cx, int32_t cy, int32_t cz) const {
        const uint32_t* table = svo.getHostPageTable();
        return table[macroOf(cx, cy, cz)];
    }

    void publishTables() {
        svo.flushTableToGPU(stream);
        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            if (svo.coarseCascadeReady(lod)) svo.flushCoarseTableToGPU(lod, stream);
        }
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    static ScoutView lookingAlongX() {
        ScoutView view;
        view.eye     = { 1.0f, kSpan * 0.5f, kSpan * 0.5f };
        view.forward = { 1.0f, 0.0f, 0.0f };
        view.right   = { 0.0f, 0.0f, -1.0f };
        view.up      = { 0.0f, 1.0f, 0.0f };
        view.fovY    = 1.0f;
        view.aspect  = 1.0f;
        view.nearZ   = 0.0f;
        return view;
    }

    void march(SvoScout& scout, bool hierarchy,
               std::vector<uint32_t>& fine,
               std::vector<SvoScout::CoarseRequest>& coarse) {
        SvoScoutConfig config;
        config.maxFineRequestsPerTick   = 4096;
        config.maxCoarseRequestsPerTick = 4096;
        config.hierarchyGuarantee       = hierarchy;
        ASSERT_TRUE(scout.initialize(cuda, &svo, config));

        const ScoutView view = lookingAlongX();
        scout.update(view, stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        scout.update(view, stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        scout.takeFineRequests(fine);
        scout.takeCoarseRequests(coarse);
    }
};

TEST_F(SvoLayerTopologyTest, AnUnstampedLayerIsInvisibleToTheTable) {
    bringUp();
    ASSERT_NE(makeLayer(1, { Chunk{ 4, 5, 6 } }), nullptr);

    EXPECT_EQ(stateAt(4, 5, 6), SVO_PAGE_EMPTY);
}

TEST_F(SvoLayerTopologyTest, TheStampMarksOnlyWhatTheLayerOwns) {
    bringUp();

    VoxelLayer* layer = makeLayer(1, { Chunk{ 4, 5, 6 } });
    ASSERT_NE(layer, nullptr);
    layer->desc().maxCx = 5;

    const LayerTopologyStamp stamp = stampLayerTopology(svo, *layer);

    EXPECT_EQ(stamp.stamped[0], 1u);
    EXPECT_EQ(stamp.totalStamped(), 1u);
    EXPECT_EQ(stamp.unplaceable, 0u);
    EXPECT_EQ(stateAt(4, 5, 6), SVO_PAGE_L2_AVAILABLE);

    EXPECT_EQ(stateAt(5, 5, 6), SVO_PAGE_EMPTY);

    EXPECT_EQ(stateAt(0, 0, 0), SVO_PAGE_EMPTY);
    EXPECT_EQ(stateAt(4, 5, 7), SVO_PAGE_EMPTY);
}

TEST_F(SvoLayerTopologyTest, TheStampReachesEveryCascadeTheLayerBaked) {
    bringUp({ 1, 2, 3 });

    ASSERT_NE(makeLayer(1, { Chunk{ 4, 5, 6 } }, { 1, 2, 3 }), nullptr);
    const LayerTopologyStamp stamp = stampLayerTopology(svo, *layers.find(1));

    EXPECT_EQ(stamp.stamped[0], 1u);
    for (uint32_t lod = 1; lod <= 3; ++lod) {
        EXPECT_EQ(stamp.stamped[lod], 1u) << "cascade " << lod;

        const GroupRef group = coarseGroupOf(4, 5, 6, lod, kGrid, kGrid, kGrid);
        ASSERT_TRUE(group.valid);
        EXPECT_EQ(svo.coarsePageState(lod, group.index), SVO_PAGE_L2_AVAILABLE)
            << "cascade " << lod;
    }

    const GroupRef elsewhere = coarseGroupOf(15, 15, 15, 1, kGrid, kGrid, kGrid);
    ASSERT_TRUE(elsewhere.valid);
    EXPECT_EQ(svo.coarsePageState(1, elsewhere.index), SVO_PAGE_COMPRESSED);
}

TEST_F(SvoLayerTopologyTest, ASecondStampWritesNothingAndSaysSo) {
    bringUp();
    ASSERT_NE(makeLayer(1, { Chunk{ 4, 5, 6 }, Chunk{ 7, 2, 3 } }), nullptr);

    const LayerTopologyStamp first = stampLayerTopology(svo, *layers.find(1));
    EXPECT_EQ(first.totalStamped(), 2u);
    EXPECT_EQ(first.alreadyClaimed, 0u);

    const LayerTopologyStamp second = stampLayerTopology(svo, *layers.find(1));
    EXPECT_EQ(second.totalStamped(), 0u);
    EXPECT_EQ(second.alreadyClaimed, 2u);
}

TEST_F(SvoLayerTopologyTest, TheStampNeverOverwritesALivePage) {
    bringUp();
    ASSERT_NE(makeLayer(1, { Chunk{ 4, 5, 6 } }), nullptr);

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(4, 5, 6, page, stream, DensityPager::ResidencyMode::Forced),
              ResidencyStatus::ArenaFull);
    ASSERT_NE(page, UINT32_MAX);
    ASSERT_TRUE(svoPageIsResident(stateAt(4, 5, 6)));

    const LayerTopologyStamp stamp = stampLayerTopology(svo, *layers.find(1));

    EXPECT_EQ(stamp.totalStamped(), 0u);
    EXPECT_EQ(stamp.alreadyClaimed, 1u);
    EXPECT_EQ(stateAt(4, 5, 6), page) << "the live page index must survive the stamp";
}

TEST_F(SvoLayerTopologyTest, AMismatchedGridIsRefusedRatherThanResampled) {
    bringUp();
    ASSERT_NE(makeLayer(1, { Chunk{ 4, 5, 6 } }), nullptr);

    SvoManager other;
    SvoWorldConfig cfg = world();
    cfg.gridY = kGrid / 2;
    ASSERT_TRUE(other.initialize(cuda, 64, cfg));

    const LayerTopologyStamp stamp = stampLayerTopology(other, *layers.find(1));
    EXPECT_EQ(stamp.totalStamped(), 0u);
    EXPECT_EQ(stamp.pagesNamed, 0u) << "it must refuse before walking, not after";

    other.destroy();
}

TEST_F(SvoLayerTopologyTest, TheScoutFindsAStampedLayerAndNotAnUnstampedOne) {
    bringUp();

    std::vector<Chunk> wall;
    for (int32_t cy = 7; cy <= 8; ++cy) {
        for (int32_t cz = 7; cz <= 8; ++cz) wall.push_back(Chunk{ 8, cy, cz });
    }
    ASSERT_NE(makeLayer(1, wall), nullptr);
    publishTables();

    std::vector<uint32_t> before;
    std::vector<SvoScout::CoarseRequest> beforeCoarse;
    SvoScout cold;
    march(cold,  true, before, beforeCoarse);

    EXPECT_TRUE(before.empty())
        << "an unstamped layer reads as EMPTY, and EMPTY is skipped rather than "
           "asked about -- which is the whole of the cold-load bug";

    const LayerTopologyStamp stamp = stampLayerTopology(svo, *layers.find(1));
    ASSERT_EQ(stamp.totalStamped(), wall.size());
    publishTables();

    std::vector<uint32_t> after;
    std::vector<SvoScout::CoarseRequest> afterCoarse;
    SvoScout warm;
    march(warm,  true, after, afterCoarse);

    ASSERT_FALSE(after.empty()) << "the stamped wall must be discoverable";

    for (const uint32_t macroIdx : after) {
        const bool owned = std::any_of(wall.begin(), wall.end(), [&](const Chunk& c) {
            return macroOf(c.x, c.y, c.z) == macroIdx;
        });
        EXPECT_TRUE(owned) << "unexpected macro index " << macroIdx;
    }
}

namespace {
    uint32_t missingParents(const std::vector<uint32_t>& fine,
                            const std::vector<SvoScout::CoarseRequest>& coarse,
                            uint32_t deepestLive) {
        const auto queued = [&](uint32_t lod, uint32_t index) {
            return std::any_of(coarse.begin(), coarse.end(),
                               [&](const SvoScout::CoarseRequest& r) {
                                   return r.lod == lod && r.groupIndex == index;
                               });
        };

        const auto parentsOf = [&](int32_t cx, int32_t cy, int32_t cz, uint32_t fromLod) {
            uint32_t missing = 0;
            for (uint32_t lod = fromLod + 1u; lod <= deepestLive; ++lod) {
                const GroupRef group = coarseGroupOf(cx, cy, cz, lod, kGrid, kGrid, kGrid);
                if (!group.valid) continue;
                if (!queued(lod, group.index)) ++missing;
            }
            return missing;
        };

        uint32_t missing = 0;

        for (const uint32_t macroIdx : fine) {
            const int32_t cy = int32_t(macroIdx / (kGrid * kGrid));
            const int32_t cz = int32_t((macroIdx / kGrid) % kGrid);
            const int32_t cx = int32_t(macroIdx % kGrid);
            missing += parentsOf(cx, cy, cz, 0);
        }

        for (const SvoScout::CoarseRequest& r : coarse) {
            const GroupAnchor anchor = coarseGroupAnchor(r.groupIndex, r.lod, kGrid, kGrid, kGrid);
            if (!anchor.valid) continue;
            missing += parentsOf(anchor.cx, anchor.cy, anchor.cz, r.lod);
        }

        return missing;
    }

}

TEST_F(SvoLayerTopologyTest, TheQueuesAreClosedUnderParenthood) {
    bringUp({ 1, 2, 3 });

    std::vector<Chunk> wall;
    for (int32_t cy = 7; cy <= 8; ++cy) {
        for (int32_t cz = 7; cz <= 8; ++cz) wall.push_back(Chunk{ 8, cy, cz });
    }
    ASSERT_NE(makeLayer(1, wall), nullptr);
    ASSERT_GT(stampLayerTopology(svo, *layers.find(1)).totalStamped(), 0u);
    publishTables();

    std::vector<uint32_t> fine;
    std::vector<SvoScout::CoarseRequest> coarse;
    SvoScout scout;
    march(scout,  true, fine, coarse);

    ASSERT_FALSE(fine.empty() && coarse.empty())
        << "nothing was discovered, so there is no guarantee to check";

    EXPECT_EQ(missingParents(fine, coarse, 3u), 0u);
    EXPECT_GT(scout.stats().ancestorsAdded, 0u);
}

TEST_F(SvoLayerTopologyTest, WithoutTheGuaranteeTheParentsAreMissing) {
    bringUp({ 1, 2, 3 });

    std::vector<Chunk> wall;
    for (int32_t cy = 7; cy <= 8; ++cy) {
        for (int32_t cz = 7; cz <= 8; ++cz) wall.push_back(Chunk{ 8, cy, cz });
    }
    ASSERT_NE(makeLayer(1, wall), nullptr);
    ASSERT_GT(stampLayerTopology(svo, *layers.find(1)).totalStamped(), 0u);
    publishTables();

    std::vector<uint32_t> fine;
    std::vector<SvoScout::CoarseRequest> coarse;
    SvoScout scout;
    march(scout,  false, fine, coarse);

    ASSERT_FALSE(fine.empty() && coarse.empty());

    EXPECT_EQ(scout.stats().ancestorsAdded, 0u);
    EXPECT_GT(missingParents(fine, coarse, 3u), 0u)
        << "with the guarantee off, something must be asked for whose parent is not";
}

TEST_F(SvoLayerTopologyTest, ADormantCascadeIsNeverNamedAsAParent) {
    bringUp({ 1 });

    std::vector<Chunk> wall;
    for (int32_t cy = 7; cy <= 8; ++cy) {
        for (int32_t cz = 7; cz <= 8; ++cz) wall.push_back(Chunk{ 8, cy, cz });
    }
    ASSERT_NE(makeLayer(1, wall), nullptr);
    ASSERT_GT(stampLayerTopology(svo, *layers.find(1)).totalStamped(), 0u);
    publishTables();

    std::vector<uint32_t> fine;
    std::vector<SvoScout::CoarseRequest> coarse;
    SvoScout scout;
    march(scout,  true, fine, coarse);

    for (const SvoScout::CoarseRequest& r : coarse) {
        EXPECT_TRUE(svo.coarseCascadeReady(r.lod))
            << "cascade " << r.lod << " has no table and was asked for anyway";
    }
}

TEST_F(SvoLayerTopologyTest, TheWalkUpFindsTheFinestResidentParent) {
    bringUp({ 1, 2, 3 });

    EXPECT_EQ(finestResidentAncestor(svo, 4, 5, 6, 0), UINT32_MAX);

    const GroupRef at2 = coarseGroupOf(4, 5, 6, 2, kGrid, kGrid, kGrid);
    const GroupRef at3 = coarseGroupOf(4, 5, 6, 3, kGrid, kGrid, kGrid);
    ASSERT_TRUE(at2.valid && at3.valid);

    const uint32_t page2 = svo.reserveCoarsePageIndex(2, stream);
    const uint32_t page3 = svo.reserveCoarsePageIndex(3, stream);
    ASSERT_NE(page2, UINT32_MAX);
    ASSERT_NE(page3, UINT32_MAX);
    ASSERT_TRUE(svo.setCoarsePageIndex(2, at2.index, page2));
    ASSERT_TRUE(svo.setCoarsePageIndex(3, at3.index, page3));

    EXPECT_EQ(finestResidentAncestor(svo, 4, 5, 6, 0), 2u);

    EXPECT_EQ(finestResidentAncestor(svo, 4, 5, 6, 3), 3u);

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(4, 5, 6, page, stream, DensityPager::ResidencyMode::Forced),
              ResidencyStatus::ArenaFull);
    EXPECT_EQ(finestResidentAncestor(svo, 4, 5, 6, 0), 0u);
}
