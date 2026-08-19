/**
 * @file test_voxel_layer_io.cpp
 * @brief A voxelized layer survives a reload, and its L2 is a CACHE rather than
 *        a residency that only grows.
 *
 * ============================================================================
 * WHAT THIS PROVES THAT `test_compositor.cpp` COULD NOT
 * ============================================================================
 *
 * `CompositorTest` established the ownership: a layer owns its density, so a
 * chunk with no AST and no global bitstream is still rebuildable and the global
 * arena is free to throw it away. Every one of its assertions is about a layer
 * that exists for the length of the test, in RAM, and §0.15.5's item 3 said so
 * in as many words -- "a voxelized layer is still lost on reload".
 *
 * Two things follow from fixing that, and only the first is the obvious one:
 *
 *   1. THE LAYER COMES BACK. A `.voxel` written beside the scene, re-opened,
 *      and composited into a global page that is byte-for-byte what it was
 *      before the round trip.
 *
 *   2. ⚠️ AND ITS L2 BECOMES DROPPABLE, WHICH IS THE HALF THAT MAKES RADIUS
 *      STREAMING MEAN ANYTHING. Before a save, a layer's sectors are the only
 *      copy of that density and the pool is FORBIDDEN to drop one -- so a
 *      streamer faulting sectors in by radius would only ever grow the
 *      residency, and it would grow it to the whole layer. After a save the
 *      same sectors are re-readable, so the budget can bite, and the tier is a
 *      cache again.
 *
 * The second is asserted in both directions below, because either one alone
 * passes against a build that has the polarity backwards.
 *
 * ⚠️ AND `holds()` IS ASSERTED ACROSS AN EVICTION, which is the specific way
 * this can be got wrong and stay green everywhere else. Once L2 is bounded,
 * "the bytes are resident" and "the layer covers this chunk" stop being the
 * same statement -- and a compositor that asked only the first would skip every
 * sector the budget had dropped. The symptom is a chunk that goes to air after
 * you fly away and come back, which reads as a streaming bug and is a missing
 * question.
 */

#include "support/test_utils.h"

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/voxelLayerFile.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

using namespace test_utils;
using namespace compute::svo;

namespace {

    // ⚠️ 8x8x8 RATHER THAN CompositorTest's 4x4x4, AND THE REASON IS THE SECTOR
    // GRID. A sector is 4x4x4 pages, so a 4-chunk world has exactly ONE sector --
    // which is enough to prove a round trip and not enough to prove anything
    // about a BUDGET, because a pool holding one entry never has to choose. At 8
    // the sector grid is 2x2x2 and eviction is reachable through the real path.
    //
    // Same 32 m chunks either way (256/8 == 128/4), so every distance and every
    // voxel size below reads as it does in the other suites.
    constexpr uint32_t kGrid = 8;

    SvoWorldConfig tinyWorld() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { 256.0f, 256.0f, 256.0f };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
        return cfg;
    }

    /// Structure in all three axes and a real interior, so an X/Z transpose or an
    /// off-by-one slot cannot survive the comparison. Same generator
    /// `test_compositor.cpp` uses, deliberately: a round trip that only preserves
    /// a constant field preserves nothing.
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

} // namespace

class VoxelLayerIoTest : public VoxelCodecTestBase {
protected:
    SvoManager     svo;
    DensityPager   pager;
    BitstreamArena l2;
    CUstream       stream = nullptr;

    CascadeSectorSpace   space;
    SectorBitstreamStore sectors;

    VoxelLayerRegistry layers;
    DensityCompositor  compositor;

    std::filesystem::path tempDir;

    static uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) {
        return uint32_t(cy) * kGrid * kGrid + uint32_t(cz) * kGrid + uint32_t(cx);
    }

    void SetUp() override {
        VoxelCodecTestBase::SetUp();
        if (::testing::Test::IsSkipped()) return;

        // Per-test directory, named by the running case, so a failure leaves a
        // file somebody can look at and two cases can never race over one path.
        const ::testing::TestInfo* info =
            ::testing::UnitTest::GetInstance()->current_test_info();
        tempDir = std::filesystem::temp_directory_path()
                / "dx12_voxel_layer_io"
                / (std::string(info->test_suite_name()) + "_" + info->name());

        std::error_code error;
        std::filesystem::remove_all(tempDir, error);
        std::filesystem::create_directories(tempDir, error);
    }

    void bringUp(uint32_t slots = 3) {
        ASSERT_TRUE(svo.initialize(cuda, 64, tinyWorld()));

        BitstreamArenaConfig l2cfg;
        l2cfg.budgetBytes = 8u * 256u * 1024u;
        l2.initialize(l2cfg);

        ASSERT_TRUE(space.initialize(kGrid, kGrid, kGrid));
        ASSERT_TRUE(sectors.initialize(&l2, &space));

        DensityArenaConfig cfg;
        cfg.slotCount = slots;
        cfg.encodeDebounceTicks = 0;
        cfg.maxEncodesPerTick = 4;
        cfg.sectorPrefetchPages = 1;
        ASSERT_TRUE(pager.initialize(cuda, &svo, cfg, &l2));
        pager.setSectorStore(&sectors, &space);

        stream = cuda->getMainStream();

        // No RockModifierSystem, exactly as CompositorTest: this IS the world a
        // voxelized layer lives in once its primitives are gone, and it is the
        // world a scene load produces for a layer whose CSG was never saved
        // because it no longer exists.
        ASSERT_TRUE(compositor.initialize(cuda, &svo, nullptr, &layers));

        DensityCompositor* comp = &compositor;
        pager.setRegenerator([comp](int32_t cx, int32_t cy, int32_t cz,
                                    uint32_t pageIndex, CUstream s) {
            return comp->regenerate(cx, cy, cz, pageIndex, s);
        });
    }

    void TearDown() override {
        pager.setRegenerator(nullptr);
        compositor.destroy();
        layers.clear();
        pager.destroy();
        sectors.shutdown();
        l2.shutdown();
        svo.destroy();

        std::error_code error;
        std::filesystem::remove_all(tempDir, error);

        VoxelCodecTestBase::TearDown();
    }

    std::string pathFor(const char* name) const {
        return (tempDir / name).string();
    }

    /// A layer holding @p density for one chunk, filed in the layer's OWN store
    /// through the pager's encoder -- the route `VoxelizeJob::runFineSector()`
    /// takes. Registered, so the compositor sees it.
    /// A pool small enough that the budget actually bites. BOTH numbers matter:
    /// eviction only happens once a size class has run out of blocks inside the
    /// segments it already holds, so a small budget over a 256 KiB segment
    /// silently holds ~128 entries before it drops anything.
    static BitstreamArenaConfig tightPool() {
        BitstreamArenaConfig c;
        c.budgetBytes  = 8 * 1024;
        c.segmentBytes = 8 * 1024;
        return c;
    }

    VoxelLayer* makeLayer(uint64_t uuid, int32_t cx, int32_t cy, int32_t cz,
                          const std::vector<uint8_t>& density,
                          core::VoxelBlendMode blend = core::VoxelBlendMode::Union,
                          int32_t order = 0,
                          BitstreamArenaConfig poolConfig = VoxelLayer::inMemoryPoolConfig()) {
        VoxelLayerDesc desc;
        desc.uuid        = uuid;
        desc.name        = "SavedLayer";
        desc.blend       = blend;
        desc.blendRadius = 2.5f;
        desc.order       = order;
        desc.minCx = uint32_t(cx); desc.maxCx = uint32_t(cx);
        desc.minCy = uint32_t(cy); desc.maxCy = uint32_t(cy);
        desc.minCz = uint32_t(cz); desc.maxCz = uint32_t(cz);

        auto owned = std::make_unique<VoxelLayer>();
        if (!owned->initialize(cuda, desc, kGrid, kGrid, kGrid, poolConfig)) return nullptr;

        VoxelLayer* layer = layers.add(std::move(owned));
        if (!layer) return nullptr;

        uint32_t page = UINT32_MAX;
        const ResidencyStatus st = pager.makeResident(cx, cy, cz, page, stream,
                                                      DensityPager::ResidencyMode::Forced);
        EXPECT_NE(st, ResidencyStatus::ArenaFull);
        EXPECT_NE(page, UINT32_MAX);

        EXPECT_EQ(cuMemcpyHtoDAsync(svo.getVoxelPool(0) + size_t(page) * SVO_PAGE_VOXELS,
                                    density.data(), density.size(), stream), CUDA_SUCCESS);
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        const uint32_t macro = macroOf(cx, cy, cz);

        SectorEncodeRequest request;
        request.poolBase    = svo.getVoxelPool(0);
        request.lod         = 0;
        request.sectorIndex = space.cascade(0)->sectorOf(macro);
        request.cls         = BitstreamClass::Voxelized;
        request.pageIndices.push_back(page);
        request.occupancy   = 1ull << space.cascade(0)->slotOf(macro);

        EXPECT_TRUE(pager.encodeSectorNow(request, stream, &layer->store()));
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        return layer;
    }

    std::vector<uint8_t> readPage(uint32_t page) {
        std::vector<uint8_t> out(SVO_PAGE_VOXELS);
        cuMemcpyDtoH(out.data(), svo.getVoxelPool(0) + size_t(page) * SVO_PAGE_VOXELS,
                     SVO_PAGE_VOXELS);
        return out;
    }

    /// Fills @p layer's OTHER sectors with copies of one container until the
    /// pool's budget drops something, or until it runs out of sectors.
    ///
    /// ⚠️ PRESSURE THROUGH `putSector()` AND NOT THROUGH A RE-`initialize()` OF
    /// THE POOL. Re-initialising drops every entry behind the store's back, which
    /// is the very drift `notePoolEvicted()` exists to prevent -- so a test that
    /// did it would be manufacturing the broken state instead of provoking the
    /// real one, and would pass against a build with no eviction callback wired
    /// at all.
    ///
    /// @return how many filler sectors were stored.
    uint32_t fillOtherSectors(VoxelLayer& layer, uint32_t skipSector,
                              const std::vector<uint8_t>& container,
                              BitstreamClass cls) {
        uint32_t stored = 0;
        const uint32_t count = layer.space().sectorCount();
        for (uint32_t sector = 0; sector < count; ++sector) {
            if (sector == skipSector) continue;
            if (!layer.store().putSector(0, sector, container.data(), container.size(), cls)) {
                continue;
            }
            ++stored;
        }
        return stored;
    }

    /// Real memory pressure on the GLOBAL arena, exactly as CompositorTest does
    /// it: there is no test-only eviction hook, because the victim choice is the
    /// arena's and a test that bypassed it would prove something else.
    void forceOut(int32_t cx, int32_t cy, int32_t cz) {
        uint32_t page = UINT32_MAX;
        for (int32_t i = 1; i <= 3; ++i) {
            pager.makeResident((cx + i) % int32_t(kGrid), cy, cz, page, stream);
            cuStreamSynchronize(stream);
            if (!pager.arena().isResident(macroOf(cx, cy, cz))) return;
        }
    }
};

// ===========================================================================
// THE DELIVERABLE: A LAYER SURVIVES THE ROUND TRIP
//
// Written to a `.voxel`, opened into a FRESH VoxelLayer with nothing in common
// with the first but the file, registered, and composited into a global page
// that matches byte for byte.
//
// ⚠️ THE SECOND LAYER IS BROUGHT UP THROUGH openFile() AND NOT THROUGH
// initialize(), which is the whole point: its desc, its footprint and its grid
// all come out of the file's header. Passing the desc in from the test would
// prove that the containers round trip and would prove nothing about the header,
// which is where a layer's blend mode and composite order live -- and a layer
// that comes back as a Union when it was authored as a Subtract adds rock where
// it should have cut a hole.
// ===========================================================================
TEST_F(VoxelLayerIoTest, ALayerSurvivesASaveAndAReload) {
    bringUp();

    const std::vector<uint8_t> density = patternedChunk(7);
    VoxelLayer* original = makeLayer(0xA1, 1, 0, 0, density,
                                     core::VoxelBlendMode::SmoothSubtract, /*order*/ 4);
    ASSERT_NE(original, nullptr);

    const std::string path = pathFor("layer.voxel");
    ASSERT_TRUE(original->saveTo(path)) << "the layer would not write itself out";
    ASSERT_TRUE(std::filesystem::exists(path));

    // ⚠️ AND SAVING MADE ITS SECTORS DROPPABLE. Before the save they are the only
    // copy and the pool may not touch them; after it the file can produce them
    // again. Without this the radius streamer's residency could only grow.
    EXPECT_TRUE(original->isFileBacked());
    EXPECT_EQ(original->pool().stats().voxelizedEntries, 0u)
        << "the layer's sectors are still filed as irreplaceable after being written to disk, "
           "so the L2 budget can never reclaim one and the tier is a residency rather than a "
           "cache";
    EXPECT_GT(original->pool().stats().warmEntries, 0u);

    // Everything about the original goes, including its BitstreamArena. What is
    // left is the file.
    ASSERT_TRUE(layers.remove(0xA1));
    ASSERT_TRUE(layers.empty());

    auto reopened = std::make_unique<VoxelLayer>();
    ASSERT_TRUE(reopened->openFile(cuda, path, kGrid, kGrid, kGrid))
        << "the .voxel would not open into a fresh layer";

    // ── The header ──────────────────────────────────────────────────────────
    const VoxelLayerDesc& desc = reopened->desc();
    EXPECT_EQ(desc.uuid, 0xA1u);
    EXPECT_EQ(desc.name, "SavedLayer");
    EXPECT_EQ(desc.blend, core::VoxelBlendMode::SmoothSubtract)
        << "the blend mode did not survive, so the layer composites differently from how it "
           "was authored -- invisible for a Union and destructive for a Subtract";
    EXPECT_FLOAT_EQ(desc.blendRadius, 2.5f);
    EXPECT_EQ(desc.order, 4);
    EXPECT_EQ(desc.minCx, 1u); EXPECT_EQ(desc.maxCx, 1u);
    EXPECT_EQ(desc.minCy, 0u); EXPECT_EQ(desc.maxCy, 0u);
    EXPECT_EQ(desc.minCz, 0u); EXPECT_EQ(desc.maxCz, 0u);

    // ── ...and NOTHING has been read ────────────────────────────────────────
    //
    // The load path is a header and a directory. A scene carrying a
    // world-covering layer has to load at the same speed as one carrying none,
    // or persistence has bought a save at the price of a startup.
    EXPECT_EQ(reopened->stats().storedChunks, 0u)
        << "openFile() pulled density into L2. It is supposed to read the directory and stop -- "
           "the containers arrive later, by radius, a sector at a time";
    EXPECT_GT(reopened->stats().fileSectors, 0u);

    // ...and yet the layer already knows what it covers, from the directory.
    EXPECT_TRUE(reopened->holds(macroOf(1, 0, 0)))
        << "the reopened layer does not know it covers the chunk it was saved with, so the "
           "compositor would skip it and the region would come back as air";

    // ── The picture ─────────────────────────────────────────────────────────
    //
    // ⚠️ Union rather than the authored SmoothSubtract for this half. The
    // reopened layer is composited over an EMPTY canvas (no CSG stack, see the
    // fixture), and subtracting from nothing is nothing -- which would pass
    // against a build that read no bytes at all.
    reopened->desc().blend = core::VoxelBlendMode::Union;
    ASSERT_NE(layers.add(std::move(reopened)), nullptr);

    forceOut(1, 0, 0);
    ASSERT_FALSE(pager.arena().isResident(macroOf(1, 0, 0)));

    uint32_t page = UINT32_MAX;
    const ResidencyStatus st = pager.makeResident(1, 0, 0, page, stream,
                                                  DensityPager::ResidencyMode::Forced);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_NE(st, ResidencyStatus::ArenaFull);

    EXPECT_EQ(readPage(page), density)
        << "the density that came back through the file differs from what went in. The layer "
           "was written, re-opened and composited, and the world is not the world that was "
           "saved";

    // The fault came from DISK, which is what says the reopened layer is serving
    // out of the file rather than out of some copy it never gave up.
    EXPECT_GT(layers.find(0xA1)->stats().sectorFaults, 0u);
}

// ===========================================================================
// THE BOUNDED HALF, AND `holds()` ACROSS AN EVICTION
//
// This is the assertion the radius retarget rests on. A file-backed layer's L2
// is a budget, so a sector CAN be dropped -- and when one is, three things must
// all still be true or the world develops holes that appear minutes after the
// eviction that caused them:
//
//   1. the store's occupancy mirror forgot it too (or hasPage() lies high and
//      the decoder is handed a slot the pool no longer has);
//   2. `holds()` still says yes, from the FILE's directory rather than from the
//      pool (or the compositor skips the chunk and it composites to air);
//   3. the next acquire reads it back.
// ===========================================================================
TEST_F(VoxelLayerIoTest, AnEvictedSectorIsStillHeldAndComesBackFromDisk) {
    bringUp();

    const std::vector<uint8_t> density = patternedChunk(11);
    VoxelLayer* layer = makeLayer(0xB1, 1, 0, 0, density,
                                  core::VoxelBlendMode::Union, /*order*/ 0, tightPool());
    ASSERT_NE(layer, nullptr);

    const std::string path = pathFor("bounded.voxel");
    ASSERT_TRUE(layer->saveTo(path));

    const uint32_t macro  = macroOf(1, 0, 0);
    const uint32_t sector = layer->sectorOfChunk(macro);
    ASSERT_NE(sector, kInvalidSector);
    ASSERT_TRUE(layer->store().hasSector(0, sector)) << "precondition: the sector is resident";

    // One sector's bytes, to push the pool over its budget with. Lifted before
    // anything is evicted, because after that there is nothing to lift.
    std::vector<uint8_t> filler;
    ASSERT_TRUE(layer->store().extractPage(0, macro, filler));
    ASSERT_FALSE(filler.empty());

    // ── (1) THE BUDGET DROPS IT, AND THE MIRROR HEARS ABOUT IT ─────────────
    ASSERT_GT(fillOtherSectors(*layer, sector, filler, BitstreamClass::Warm), 0u);

    ASSERT_GT(layer->pool().stats().warmEvictions, 0u)
        << "the budget never dropped anything, so this test never reached the state it is "
           "about. The pool is sized by BOTH budgetBytes and segmentBytes -- see tightPool()";

    ASSERT_FALSE(layer->store().hasSector(0, sector))
        << "the pool dropped the sector and the store's occupancy mirror still claims it. "
           "hasPage() now lies high, and the next fault hands the decoder a slot the pool does "
           "not have";
    EXPECT_GT(layer->store().stats().poolEvictions, 0u);

    // ── (2) ...AND THE LAYER STILL HOLDS IT ────────────────────────────────
    EXPECT_TRUE(layer->holds(macro))
        << "the layer forgot it covers this chunk the moment L2 dropped the bytes. The durable "
           "answer is the file's directory, not the pool -- a compositor asking only the pool "
           "punches a hole in the world every time the budget bites";

    // ── (3) ...AND ASKING FOR IT READS IT BACK ─────────────────────────────
    const uint64_t faultsBefore = layer->stats().sectorFaults;
    EXPECT_TRUE(layer->ensureSectorResident(0, sector));
    EXPECT_EQ(layer->stats().sectorFaults, faultsBefore + 1);
    EXPECT_TRUE(layer->store().hasSector(0, sector));
    EXPECT_EQ(layer->stats().sectorMisses, 0u);

    // ...and the picture is the one that was saved. THE ASSERTION THE OTHER
    // THREE ARE FOR: everything above is bookkeeping unless the density that
    // comes back through the file is the density that went in.
    forceOut(1, 0, 0);
    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(1, 0, 0, page, stream, DensityPager::ResidencyMode::Forced),
              ResidencyStatus::ArenaFull);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_EQ(readPage(page), density)
        << "the sector that came back off disk after an eviction is not the sector that was "
           "written";
}

// ===========================================================================
// THE OTHER POLARITY, AND WITHOUT IT THE TEST ABOVE PASSES ON A BUILD THAT
// THROWS AWAY EVERY LAYER
//
// An UNSAVED layer's sectors are the only copy of that density. The pool must
// sooner exceed its own budget than drop one -- the same rule DensityArena
// applies to unencoded user edits, one tier down: degrade the resource
// guarantee, never the data one.
// ===========================================================================
TEST_F(VoxelLayerIoTest, AnUnsavedLayerIsNeverDropped) {
    bringUp();

    VoxelLayer* layer = makeLayer(0xC1, 1, 0, 0, patternedChunk(13),
                                  core::VoxelBlendMode::Union, /*order*/ 0, tightPool());
    ASSERT_NE(layer, nullptr);
    ASSERT_FALSE(layer->isFileBacked());

    EXPECT_GT(layer->pool().stats().voxelizedEntries, 0u)
        << "an unsaved layer's sectors are not filed as irreplaceable, so the budget may drop "
           "one -- and nothing anywhere can produce it again";
    EXPECT_EQ(layer->pool().stats().warmEntries, 0u);

    const uint32_t macro  = macroOf(1, 0, 0);
    const uint32_t sector = layer->sectorOfChunk(macro);

    std::vector<uint8_t> filler;
    ASSERT_TRUE(layer->store().extractPage(0, macro, filler));

    // The SAME pressure the test above uses, over the same tiny pool. The only
    // difference is the class, which is the only thing that should decide the
    // outcome.
    ASSERT_GT(fillOtherSectors(*layer, sector, filler, BitstreamClass::Voxelized), 0u);

    const BitstreamArenaStats after = layer->pool().stats();
    EXPECT_EQ(after.warmEvictions, 0u)
        << "the pool dropped a sector of an unsaved layer. Those bytes exist nowhere else, so "
           "that is not eviction, it is data loss";
    EXPECT_GT(after.budgetOverruns, 0u)
        << "the budget was never exceeded, so the pressure this test thinks it applied did not "
           "reach the arena and the assertion above proves nothing";
    EXPECT_TRUE(layer->store().hasSector(0, sector));
    EXPECT_TRUE(layer->holds(macro));
}

// ===========================================================================
// A LAYER IS AUTHORED AGAINST A GRID, AND OPENING IT INTO A DIFFERENT ONE IS
// REAL DENSITY IN THE WRONG CELLS
//
// A sector index names a cell of a grid derived from the world's macro-chunk
// dimensions. Nothing about a container says which grid it was cut from, so a
// mismatch produces valid bytes in the wrong place with no error anywhere --
// refused rather than resampled, the same stance SculptLayerData takes on a
// canvas-resolution change.
// ===========================================================================
TEST_F(VoxelLayerIoTest, ALayerAuthoredAgainstAnotherGridIsRefused) {
    bringUp();

    VoxelLayer* layer = makeLayer(0xD1, 1, 0, 0, patternedChunk(3));
    ASSERT_NE(layer, nullptr);

    const std::string path = pathFor("grid.voxel");
    ASSERT_TRUE(layer->saveTo(path));

    VoxelLayer wrongGrid;
    EXPECT_FALSE(wrongGrid.openFile(cuda, path, kGrid * 2, kGrid, kGrid))
        << "a layer cut from the world's grid opened into a differently-shaped one. Every sector index in it "
           "now names a different cell, so the density lands somewhere nobody authored it";

    VoxelLayer rightGrid;
    EXPECT_TRUE(rightGrid.openFile(cuda, path, kGrid, kGrid, kGrid))
        << "...and the matching grid was refused too, so the check is rejecting everything";
}

// ===========================================================================
// A TRUNCATED FILE IS AN ERROR, NOT A BEST EFFORT
//
// Half a container parses as a container with fewer chunks in it. Handing one
// back would file real bytes under the wrong slots, silently -- so the reader
// checks every directory offset against the real file length before it trusts
// one, and refuses the whole file rather than the entry.
// ===========================================================================
TEST_F(VoxelLayerIoTest, ATruncatedFileWillNotOpen) {
    bringUp();

    VoxelLayer* layer = makeLayer(0xE1, 1, 0, 0, patternedChunk(5));
    ASSERT_NE(layer, nullptr);

    const std::string path = pathFor("truncated.voxel");
    ASSERT_TRUE(layer->saveTo(path));

    // ⚠️ THE LAYER GOES FIRST, AND THE REASON IS A PROPERTY WORTH KNOWING: a
    // file-backed layer holds its .voxel OPEN for its whole life, so that a
    // sector fault is a seek and a read rather than a re-open. Windows will not
    // truncate a file underneath that handle -- which is the correct behaviour
    // and is why this drops the layer before corrupting the file.
    ASSERT_TRUE(layers.remove(0xE1));

    std::error_code error;
    const uintmax_t full = std::filesystem::file_size(path, error);
    ASSERT_FALSE(error);
    ASSERT_GT(full, 64u);

    // Two thirds of it: past the header, into the payload.
    std::filesystem::resize_file(path, full * 2 / 3, error);
    ASSERT_FALSE(error);

    VoxelLayerFile file;
    EXPECT_FALSE(file.open(path))
        << "a truncated .voxel opened. Its directory points past the end of the file, so the "
           "next read hands the decoder a short container -- which parses, and puts density in "
           "cells nobody authored";
}

// ===========================================================================
// THE FILE IS THE SAVE, SO A "SAVE AS" MOVES THE BYTES RATHER THAN
// RE-SERIALISING WHATEVER L2 HAPPENS TO BE HOLDING
//
// ⚠️ THIS IS THE ONE THAT IS EASY TO GET WRONG AND HARD TO NOTICE. Once a layer
// is file-backed its L2 is a MOVING SUBSET of it -- whatever the camera has been
// near. Writing "what the store holds" to the new path would produce a .voxel
// containing that subset, and the rest of the layer would be gone. The user's
// evidence would be a Save As that quietly deleted the half of the world they
// were not standing in.
// ===========================================================================
TEST_F(VoxelLayerIoTest, SavingAFileBackedLayerElsewhereCopiesTheWholeFile) {
    bringUp();

    VoxelLayer* layer = makeLayer(0xF1, 1, 0, 0, patternedChunk(17));
    ASSERT_NE(layer, nullptr);

    const std::string first = pathFor("first.voxel");
    ASSERT_TRUE(layer->saveTo(first));

    std::error_code error;
    const uintmax_t firstBytes = std::filesystem::file_size(first, error);
    ASSERT_FALSE(error);

    // Drop everything L2 is holding, so "what the store holds" is now nothing.
    // Through the store, so the pool and the occupancy mirror stay in step --
    // this is the state a camera that has flown away produces, reached
    // deterministically.
    layer->store().clear();
    ASSERT_EQ(layer->stats().sectors, 0u) << "precondition: L2 is empty";

    const std::string second = pathFor("second.voxel");
    ASSERT_TRUE(layer->saveTo(second));

    const uintmax_t secondBytes = std::filesystem::file_size(second, error);
    ASSERT_FALSE(error);

    EXPECT_EQ(secondBytes, firstBytes)
        << "the Save As wrote " << secondBytes << " bytes where the original is " << firstBytes
        << ". It re-serialised the resident subset of L2 instead of copying the record, so the "
           "part of the layer the camera was not near has been dropped on the floor";

    // ...and it is a working layer, not just a file of the right length.
    VoxelLayer copy;
    ASSERT_TRUE(copy.openFile(cuda, second, kGrid, kGrid, kGrid));
    EXPECT_TRUE(copy.holds(macroOf(1, 0, 0)));
    EXPECT_EQ(copy.filePath(), second);
}
