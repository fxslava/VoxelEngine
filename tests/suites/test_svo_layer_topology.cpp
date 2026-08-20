/**
 * @file test_svo_layer_topology.cpp
 * @brief Cold-load discovery: a layer's LOCAL SVO merged into the GLOBAL page
 *        tables, the ancestor expansion that keeps the fallback chain whole,
 *        and the walk back up it.
 *
 * ══ THE BUG THIS SUITE IS THE REGRESSION TEST FOR ═══════════════════════════
 *
 * `Big_Vox.scene` -- a scene whose entire terrain is one baked `.voxel` --
 * loaded to an EMPTY VIEWPORT. Every counter read normal. The layer opened, the
 * directory was right, the bytes were on disk, nothing errored, and no frame
 * ever drew anything.
 *
 * There is no single wrong line in that chain. `openFile()` correctly reads a
 * header and stops. `SvoManager::initialize()` correctly fills the page table
 * with EMPTY. `svo_scout.cu` correctly takes the empty-space skip over an EMPTY
 * page -- that skip is what makes a 32 km march affordable. And a ray that
 * skips every page correctly reports nothing.
 *
 * ⚠️ WHICH MAKES IT A FIXED POINT AND NOT A TRANSIENT, and that is the property
 * every test below is really about. Nothing is requested, so nothing becomes
 * resident, so nothing is drawn, so the next frame's rays see the same empty
 * world. The system is stable in the wrong state and no amount of waiting,
 * flying or re-baking moves it.
 *
 * ══ WHY THESE ASSERTIONS AND NOT "THE PICTURE IS RIGHT" ═════════════════════
 *
 * The failure is invisible in every intermediate value: no NaN, no out-of-range
 * index, no count that reads as wrong. It is only visible as absence. So what
 * is asserted here is IDENTITY and REACHABILITY -- that the stamp marks the
 * cells the layer actually owns and no others, and that a ray which found
 * nothing before the stamp finds exactly those cells after it.
 *
 * ⚠️ AND THE NEGATIVE HALF IS ASSERTED FIRST, DELIBERATELY. A suite that only
 * checks "the scout reports the page after stamping" passes just as happily
 * against a stamp that marks the layer's whole bounding box -- which would
 * produce a permanent non-converging request loop over a third of the world
 * (see svoLayerTopology.h). `TheStampMarksOnlyWhatTheLayerOwns` is what
 * separates them.
 */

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

    // 16 chunks a side at 1 m voxels: a 512 m box. Big enough that LOD1..LOD4
    // all have more than one group, so an ancestor that landed in the wrong
    // cascade's table cannot accidentally be right.
    constexpr uint32_t kGrid = 16;
    constexpr float    kSpan = 512.0f;

    SvoWorldConfig world() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { kSpan, kSpan, kSpan };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
        return cfg;
    }

    /// A chunk coordinate triple. A named struct rather than std::array so the
    /// fixtures below can brace-initialise a vector of them without the extra
    /// layer of braces an aggregate-in-aggregate needs.
    struct Chunk { int32_t x = 0, y = 0, z = 0; };

    uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) {
        return uint32_t(cy) * kGrid * kGrid + uint32_t(cz) * kGrid + uint32_t(cx);
    }

    /// Any non-uniform page. The topology stamp never looks at density -- it
    /// walks a directory -- so what matters is only that the encoder produces a
    /// container rather than refusing an all-zero one.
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

} // namespace

// ===========================================================================
// PART 1 -- THE ANCESTOR ALGEBRA. NO DEVICE, NO ENGINE STATE.
//
// Rule 3 and rule 4 walk the same chain in opposite directions, so the
// arithmetic is asserted on its own before anything with a page table in it can
// confuse a wrong answer for a residency question.
// ===========================================================================
class SvoAncestorTest : public ::testing::Test {};

TEST_F(SvoAncestorTest, AChunksAncestorsAreOnePerCascadeAboveIt) {
    std::vector<AncestorRequest> out;
    expandAncestors(5, 3, 9, /*fromLod*/ 0, SVO_MAX_LODS, kGrid, kGrid, kGrid, out);

    // One per cascade from 1 upward, in order, and NOT including cascade 0 --
    // the caller's own request is the caller's to make, and appending it here
    // would double every request the scout produces.
    ASSERT_EQ(out.size(), SVO_MAX_LODS - 1u);
    for (uint32_t i = 0; i < out.size(); ++i) {
        EXPECT_EQ(out[i].lod, i + 1u) << "cascade order";
    }

    // ⚠️ AND EACH ONE IS THE GROUP THAT ACTUALLY CONTAINS THE CHUNK. Asserted
    // against coarseGroupOf() rather than against a hand-computed number,
    // because the thing that must hold is that rule 3 and every other consumer
    // of the cascade chain agree -- a self-consistent but private mapping here
    // would put residency in a group the renderer never looks at.
    for (const AncestorRequest& parent : out) {
        const GroupRef expected = coarseGroupOf(5, 3, 9, parent.lod, kGrid, kGrid, kGrid);
        ASSERT_TRUE(expected.valid);
        EXPECT_EQ(parent.groupIndex, expected.index) << "cascade " << parent.lod;
    }
}

TEST_F(SvoAncestorTest, ACoarseRequestsAncestorsStartAboveIt) {
    std::vector<AncestorRequest> out;
    expandAncestors(5, 3, 9, /*fromLod*/ 4, SVO_MAX_LODS, kGrid, kGrid, kGrid, out);

    ASSERT_EQ(out.size(), SVO_MAX_LODS - 5u);
    EXPECT_EQ(out.front().lod, 5u);
    EXPECT_EQ(out.back().lod, SVO_MAX_LODS - 1u);
}

TEST_F(SvoAncestorTest, NeighbouringChunksShareTheirDeepAncestors) {
    // The property the cost argument rests on. Ten parents per request would be
    // an eleven-fold cost if every chunk had its own; they do not, and at LOD5 a
    // group covers 32x32x32 chunks -- more than this whole world.
    std::vector<AncestorRequest> a, b;
    expandAncestors(0, 0, 0, 0, SVO_MAX_LODS, kGrid, kGrid, kGrid, a);
    expandAncestors(1, 0, 0, 0, SVO_MAX_LODS, kGrid, kGrid, kGrid, b);

    ASSERT_EQ(a.size(), b.size());

    uint32_t shared = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].lod, b[i].lod);
        if (a[i].groupIndex == b[i].groupIndex) ++shared;
    }

    // Chunks 0 and 1 on X differ only at LOD0, so every cascade from 1 up puts
    // them in the same group.
    EXPECT_EQ(shared, a.size());
}

TEST_F(SvoAncestorTest, AChunkOutsideTheGridProducesNoAncestors) {
    // A readback recorded against a different world is what this looks like from
    // the scout's side, and it arrives as an index that decodes to coordinates
    // this grid does not have. Producing "ancestors" for it would hold an
    // unrelated region of the world resident.
    std::vector<AncestorRequest> out;
    expandAncestors(int32_t(kGrid) + 4, 0, 0, 0, SVO_MAX_LODS, kGrid, kGrid, kGrid, out);
    EXPECT_TRUE(out.empty());
}

// ===========================================================================
// PART 2 -- THE STAMP, AND WHAT THE SCOUT DOES WITH IT
// ===========================================================================
class SvoLayerTopologyTest : public VoxelCodecTestBase {
protected:
    SvoManager     svo;
    DensityPager   pager;
    BitstreamArena l2;
    CUstream       stream = nullptr;

    CascadeSectorSpace   globalSpace;
    SectorBitstreamStore globalSectors;

    VoxelLayerRegistry layers;

    /// One page of the LOD0 pool, owned by nobody, that every bankOnePage()
    /// encodes out of. See there for why it is not a resident chunk.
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

        // After the pager, whose arena reserves its own slots at initialise
        // time. Taking this first would hand the arena one page fewer than it
        // asked for, which is a fixture that quietly changes the eviction
        // behaviour of the thing it is testing.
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

    /// A registered layer owning exactly the chunks named, at LOD0, plus their
    /// groups at each of @p coarseCascades.
    ///
    /// ⚠️ ROUTED THROUGH THE REAL ENCODER AND THE REAL STORE, not through a
    /// hand-built directory. The stamp's whole job is to transcribe what a bake
    /// actually produced, so a fixture that wrote the directory itself would be
    /// asserting the stamp against the test's own idea of the format.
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

    /// Encodes one page into the layer's own store under (@p lod, the sector
    /// holding @p pageIndex). The CONTENT is irrelevant here -- the topology
    /// stamp reads the directory and never a byte of payload -- so every
    /// cascade is encoded out of the LOD0 pool.
    bool bankOnePage(VoxelLayer* layer, uint32_t lod, uint32_t pageIndex, uint32_t seed) {
        const SectorSpace* space = layer->cascades().cascade(lod);
        if (!space || !space->isValid()) return false;

        const uint32_t sector = space->sectorOf(pageIndex);
        const uint32_t slot   = space->slotOf(pageIndex);
        if (sector == kInvalidSector || slot >= kPagesPerSector) return false;

        // ⚠️ AN UNBOUND SCRATCH PAGE, NOT A CHUNK MADE RESIDENT. Borrowing a
        // chunk to encode out of writes that chunk's cell in the page table, and
        // every assertion below is about which cells the STAMP wrote -- so the
        // fixture would be leaving its own fingerprints in the thing under test.
        // reservePageIndex() exists precisely for "give me a page, bound to
        // nothing", so the table is never touched at all.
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

    /// Every table the march reads, on the device.
    ///
    /// ⚠️ THE COARSE ONES TOO. A stamp writes the host shadow; a cascade
    /// left unflushed is still reporting its initial COMPRESSED to the kernel,
    /// so the march finds cells the stamp has since re-labelled and the test
    /// passes for a reason that has nothing to do with the code under it.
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
        view.right   = { 0.0f, 0.0f, -1.0f };   // left-handed: cross(up, forward)
        view.up      = { 0.0f, 1.0f, 0.0f };
        view.fovY    = 1.0f;
        view.aspect  = 1.0f;
        view.nearZ   = 0.0f;
        return view;
    }

    /// Two ticks and a harvest.
    ///
    /// ⚠️ TWO, BECAUSE THE READBACK IS ONE TICK LATE BY DESIGN. The first
    /// update() dispatches into slot 0 and consumes slot 1, which has never been
    /// written; the second consumes slot 0. A single tick harvests nothing and
    /// reads exactly like a march that found nothing.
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

// ---------------------------------------------------------------------------
// THE STAMP ITSELF
// ---------------------------------------------------------------------------

TEST_F(SvoLayerTopologyTest, AnUnstampedLayerIsInvisibleToTheTable) {
    // The bug, stated as an assertion. This is what `Big_Vox.scene` looked like
    // for a whole shift: a layer registered, its bytes reachable, and a page
    // table that says the world was never anything but air.
    bringUp();
    ASSERT_NE(makeLayer(1, { Chunk{ 4, 5, 6 } }), nullptr);

    EXPECT_EQ(stateAt(4, 5, 6), SVO_PAGE_EMPTY);
}

TEST_F(SvoLayerTopologyTest, TheStampMarksOnlyWhatTheLayerOwns) {
    bringUp();

    // A footprint two chunks wide on X, of which the layer stores ONE. That gap
    // is what a real bake produces constantly -- 6,604 of 17,706 pages were
    // provably air on `Big.scene` and were not stored.
    VoxelLayer* layer = makeLayer(1, { Chunk{ 4, 5, 6 } });
    ASSERT_NE(layer, nullptr);
    layer->desc().maxCx = 5;

    const LayerTopologyStamp stamp = stampLayerTopology(svo, *layer);

    EXPECT_EQ(stamp.stamped[0], 1u);
    EXPECT_EQ(stamp.totalStamped(), 1u);
    EXPECT_EQ(stamp.unplaceable, 0u);
    EXPECT_EQ(stateAt(4, 5, 6), SVO_PAGE_L2_AVAILABLE);

    // ⚠️ AND THE CELL INSIDE THE BOX THAT THE LAYER DOES NOT STORE IS STILL
    // EMPTY. Marking it would be a promise nothing can keep: no container
    // exists, the fault comes back with nothing, the cell never leaves
    // L2_AVAILABLE, and the same ray re-requests it every frame forever while
    // consuming the budget the real geometry needs.
    EXPECT_EQ(stateAt(5, 5, 6), SVO_PAGE_EMPTY);

    // ...and so is everything else.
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

    // ⚠️ A COARSE CELL STARTS AT COMPRESSED, NOT EMPTY, and re-labelling it is
    // the whole reason stampCoarseTopology() is allowed to overwrite. COMPRESSED
    // there asserts "the CSG stack can produce this group" -- true of a
    // procedural world and a LIE about a group whose only geometry is a frozen
    // layer's. Left alone, the fill asks the CSG, gets air, publishes the group
    // resident-and-empty, and the far field is blank with every counter normal.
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

    // Idempotent, because the scene load, a bake finishing and a reconcile all
    // call it and none of them knows what the others did.
    const LayerTopologyStamp second = stampLayerTopology(svo, *layers.find(1));
    EXPECT_EQ(second.totalStamped(), 0u);
    EXPECT_EQ(second.alreadyClaimed, 2u);
}

TEST_F(SvoLayerTopologyTest, TheStampNeverOverwritesALivePage) {
    bringUp();
    ASSERT_NE(makeLayer(1, { Chunk{ 4, 5, 6 } }), nullptr);

    // Somebody made the chunk resident before the stamp ran -- which is the
    // ordinary state of affairs on a re-stamp, and is exactly the case where
    // overwriting would STRAND the page: the arena still believes it owns the
    // slot, and every read of the chunk would answer air until the slot happened
    // to be recycled.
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

    // A world of a different shape. A sector index is a cell of a grid derived
    // from these three numbers, so stamping across a mismatch marks real
    // geometry in cells nobody authored -- and every value involved stays inside
    // its own legal range, so there is no later point at which it is detectable.
    SvoManager other;
    SvoWorldConfig cfg = world();
    cfg.gridY = kGrid / 2;
    ASSERT_TRUE(other.initialize(cuda, 64, cfg));

    const LayerTopologyStamp stamp = stampLayerTopology(other, *layers.find(1));
    EXPECT_EQ(stamp.totalStamped(), 0u);
    EXPECT_EQ(stamp.pagesNamed, 0u) << "it must refuse before walking, not after";

    other.destroy();
}

// ---------------------------------------------------------------------------
// THE FIXED POINT, BROKEN -- THE HEADLINE ASSERTION
// ---------------------------------------------------------------------------

TEST_F(SvoLayerTopologyTest, TheScoutFindsAStampedLayerAndNotAnUnstampedOne) {
    // ⚠️ NO COARSE CASCADE IS BROUGHT UP, AND THAT IS THE POINT OF THE
    // FIXTURE. A coarse table initialises to COMPRESSED everywhere, so with one
    // up every ray would stop on a coarse cell the moment the cone justified it
    // and the test would pass without the fine table being consulted at all.
    // With cascade 0 alone, the only thing a ray can find is what the stamp
    // wrote -- which is exactly the state a cold load produces.
    bringUp();

    std::vector<Chunk> wall;
    for (int32_t cy = 7; cy <= 8; ++cy) {
        for (int32_t cz = 7; cz <= 8; ++cz) wall.push_back(Chunk{ 8, cy, cz });
    }
    ASSERT_NE(makeLayer(1, wall), nullptr);
    publishTables();

    // -- Before the stamp: the fixed point ------------------------------------
    std::vector<uint32_t> before;
    std::vector<SvoScout::CoarseRequest> beforeCoarse;
    SvoScout cold;
    march(cold, /*hierarchy*/ true, before, beforeCoarse);

    EXPECT_TRUE(before.empty())
        << "an unstamped layer reads as EMPTY, and EMPTY is skipped rather than "
           "asked about -- which is the whole of the cold-load bug";

    // -- After it -------------------------------------------------------------
    const LayerTopologyStamp stamp = stampLayerTopology(svo, *layers.find(1));
    ASSERT_EQ(stamp.totalStamped(), wall.size());
    publishTables();

    std::vector<uint32_t> after;
    std::vector<SvoScout::CoarseRequest> afterCoarse;
    SvoScout warm;
    march(warm, /*hierarchy*/ true, after, afterCoarse);

    ASSERT_FALSE(after.empty()) << "the stamped wall must be discoverable";

    // ⚠️ AND EVERY REPORTED PAGE IS ONE OF THE WALL'S. A march that reported
    // the right COUNT of the wrong pages would stream a region the camera is not
    // looking at while the one it IS looking at stays empty -- which reads as a
    // streaming bug and is a ray that went the wrong way.
    for (const uint32_t macroIdx : after) {
        const bool owned = std::any_of(wall.begin(), wall.end(), [&](const Chunk& c) {
            return macroOf(c.x, c.y, c.z) == macroIdx;
        });
        EXPECT_TRUE(owned) << "unexpected macro index " << macroIdx;
    }
}

// ---------------------------------------------------------------------------
// RULE 3, THROUGH THE REAL SCOUT
//
// ⚠️ ASSERTED AS A CLOSURE, NOT AS "THE FINE REQUESTS HAVE PARENTS", and
// the difference is what makes this test survive a tuning change. Which cascade
// a ray stops at is decided by the CONE, so it moves with the field of view, the
// ray count and the world's voxel size -- in this fixture the cone passes one
// metre at ~123 m and every ray therefore reports a LOD1 group rather than the
// LOD0 wall behind it. A test that demanded fine requests would be asserting the
// cone's arithmetic while claiming to assert rule 3, and would go red the next
// time `rayRows` is touched.
//
// What rule 3 actually says is that the queues are CLOSED UNDER PARENTHOOD: for
// anything asked for, everything above it is asked for too. That holds whichever
// cascade the march happened to reach.
// ---------------------------------------------------------------------------

namespace {

    /// Requests in the queues whose parent at some live cascade is absent. Zero
    /// is rule 3 holding.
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

} // namespace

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
    march(scout, /*hierarchy*/ true, fine, coarse);

    ASSERT_FALSE(fine.empty() && coarse.empty())
        << "nothing was discovered, so there is no guarantee to check";

    EXPECT_EQ(missingParents(fine, coarse, 3u), 0u);
    EXPECT_GT(scout.stats().ancestorsAdded, 0u);
}

TEST_F(SvoLayerTopologyTest, WithoutTheGuaranteeTheParentsAreMissing) {
    // The A/B half, and it is not decoration: "the parents are queued" is
    // equally true of a march that happened to report them itself, and this is
    // the only assertion that separates the two. Without it, rule 3 could be
    // deleted outright and the test above would stay green.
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
    march(scout, /*hierarchy*/ false, fine, coarse);

    ASSERT_FALSE(fine.empty() && coarse.empty());

    EXPECT_EQ(scout.stats().ancestorsAdded, 0u);
    EXPECT_GT(missingParents(fine, coarse, 3u), 0u)
        << "with the guarantee off, something must be asked for whose parent is not";
}

TEST_F(SvoLayerTopologyTest, ADormantCascadeIsNeverNamedAsAParent) {
    // Only cascade 1 is up. Rule 3's expansion is pure arithmetic over the grid
    // and will happily name a group at every cascade the world COULD have -- and
    // a request for a cascade with no table behind it can never be served, so
    // the next march derives it again from the same geometry, forever.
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
    march(scout, /*hierarchy*/ true, fine, coarse);

    for (const SvoScout::CoarseRequest& r : coarse) {
        EXPECT_TRUE(svo.coarseCascadeReady(r.lod))
            << "cascade " << r.lod << " has no table and was asked for anyway";
    }
}

// ---------------------------------------------------------------------------
// RULE 4's HALF OF THE CHAIN
// ---------------------------------------------------------------------------

TEST_F(SvoLayerTopologyTest, TheWalkUpFindsTheFinestResidentParent) {
    bringUp({ 1, 2, 3 });

    // Nothing resident anywhere: rule 4 has nothing to fall back to and must say
    // so rather than naming a cascade whose page is a sentinel.
    EXPECT_EQ(finestResidentAncestor(svo, 4, 5, 6, 0), UINT32_MAX);

    // A resident LOD2 group and nothing finer. The walk must skip cascades 0 and
    // 1 -- both hold sentinels -- and stop at 2 rather than continuing to 3.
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

    // ...and asking from cascade 3 upward must not answer 2, which is BELOW the
    // question. A renderer that took a finer parent than it asked for would draw
    // geometry at a resolution the budget already refused.
    EXPECT_EQ(finestResidentAncestor(svo, 4, 5, 6, 3), 3u);

    // A resident LOD0 page outranks both.
    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(4, 5, 6, page, stream, DensityPager::ResidencyMode::Forced),
              ResidencyStatus::ArenaFull);
    EXPECT_EQ(finestResidentAncestor(svo, 4, 5, 6, 0), 0u);
}
