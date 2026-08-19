/**
 * @file test_compositor.cpp
 * @brief The compositing pipeline: a layer owns its density, and the global
 *        arena is output.
 *
 * ============================================================================
 * WHAT THIS PROVES THAT NOTHING ELSE COULD
 * ============================================================================
 *
 * `test_bitstream_l2.cpp` proves the L1 -> L2 -> L1 loop for density the GLOBAL
 * arena owns. That loop was never wrong. What was wrong is that a voxelized
 * layer was pushed through it at all: its bytes went into the engine's one
 * global sector tier, keyed by macro index, sharing a budget with everything
 * else and outliving nothing. Two consequences followed, and shift 22 spent
 * itself on both:
 *
 *   * the global arena held density nothing could rebuild, so it could not be
 *     discarded, so every path that might repaint a chunk needed a guard;
 *   * deleting the layer's primitives -- which is CORRECT invalidation -- looked
 *     like data loss, because the data had nowhere else to live.
 *
 * Under the compositing pipeline the layer owns its bytes (voxelLayer.h) and a
 * global page is OUTPUT: substrate, CSG stack, then every layer that reaches the
 * chunk. The property that buys is the one asserted below, and it is a property
 * no test could have stated before, because the two halves did not exist apart:
 *
 *     A CHUNK WITH NO AST AND NO GLOBAL BITSTREAM IS STILL REBUILDABLE,
 *     FROM THE LAYER, AS MANY TIMES AS THE ARENA CARES TO THROW IT AWAY.
 *
 * ⚠️ THE FIXTURE PASSES nullptr FOR RockModifierSystem, AND THAT IS THE POINT
 * RATHER THAN A CONVENIENCE. There is no CSG stack here, no evaluator and
 * nothing in the scene -- which is exactly the world "Voxelize Procedural
 * Layer" leaves behind when it destroys the primitives, and exactly the world
 * the engine used to read as empty.
 */

#include "support/test_utils.h"

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/voxelLayer.h"

#include <algorithm>
#include <memory>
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

    /// Density with structure in all three axes and a real interior, so an X/Z
    /// transpose or an off-by-one page offset cannot survive the comparison.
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

class CompositorTest : public VoxelCodecTestBase {
protected:
    SvoManager     svo;
    DensityPager   pager;
    BitstreamArena l2;
    CUstream       stream = nullptr;

    CascadeSectorSpace   space;
    SectorBitstreamStore sectors;

    VoxelLayerRegistry layers;
    DensityCompositor  compositor;

    static uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) {
        return uint32_t(cy) * 4 * 4 + uint32_t(cz) * 4 + uint32_t(cx);
    }

    void bringUp(uint32_t slots = 2) {
        ASSERT_TRUE(svo.initialize(cuda, 64, tinyWorld()));

        BitstreamArenaConfig l2cfg;
        l2cfg.budgetBytes = 8u * 256u * 1024u;
        l2.initialize(l2cfg);

        ASSERT_TRUE(space.initialize(4, 4, 4));
        ASSERT_TRUE(sectors.initialize(&l2, &space));

        DensityArenaConfig cfg;
        cfg.slotCount = slots;
        cfg.encodeDebounceTicks = 0;
        cfg.maxEncodesPerTick = 4;
        cfg.sectorPrefetchPages = 1;
        ASSERT_TRUE(pager.initialize(cuda, &svo, cfg, &l2));
        pager.setSectorStore(&sectors, &space);

        stream = cuda->getMainStream();

        // ⚠️ NO RockModifierSystem. See the file header: this IS the world the
        // voxelize tool leaves behind, and the compositor has to serve it.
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
        VoxelCodecTestBase::TearDown();
    }

    /// A layer holding @p density for one chunk, filed in the layer's OWN store.
    ///
    /// The encode goes through the pager's encoder -- single-flight for the whole
    /// engine (design.md R4) -- with the LAYER's store as the destination, which
    /// is precisely what VoxelizeJob::runFineSector() does.
    VoxelLayer* makeLayer(uint64_t uuid, int32_t cx, int32_t cy, int32_t cz,
                          const std::vector<uint8_t>& density,
                          core::VoxelBlendMode blend = core::VoxelBlendMode::Union,
                          int32_t order = 0) {
        VoxelLayerDesc desc;
        desc.uuid  = uuid;
        desc.name  = "TestLayer";
        desc.blend = blend;
        desc.order = order;
        desc.minCx = uint32_t(cx); desc.maxCx = uint32_t(cx);
        desc.minCy = uint32_t(cy); desc.maxCy = uint32_t(cy);
        desc.minCz = uint32_t(cz); desc.maxCz = uint32_t(cz);

        auto owned = std::make_unique<VoxelLayer>();
        if (!owned->initialize(cuda, desc, 4, 4, 4)) return nullptr;

        VoxelLayer* layer = layers.add(std::move(owned));
        if (!layer) return nullptr;

        // Put the density in a global page, then encode THAT page into the
        // layer's store -- the same route the voxelize pass takes.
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

    /// Fills the arena with other chunks until (cx,cy,cz) is gone. Real memory
    /// pressure -- there is no test-only eviction hook, deliberately: the victim
    /// choice is the arena's and a test that bypassed it would prove something
    /// else.
    void forceOut(int32_t cx, int32_t cy, int32_t cz) {
        uint32_t page = UINT32_MAX;
        for (int32_t i = 1; i <= 3; ++i) {
            pager.makeResident((cx + i) % 4, cy, cz, page, stream);
            cuStreamSynchronize(stream);
            if (!pager.arena().isResident(macroOf(cx, cy, cz))) return;
        }
    }
};

// ===========================================================================
// THE DELIVERABLE
//
// A chunk whose density exists ONLY inside a VoxelLayer -- no CSG stack, no
// global bitstream, nothing in the scene -- is composited into the global arena
// on demand, thrown away by capacity, and composited again identically.
//
// Shift 22 could not express this. Its voxelized density WAS the global arena's,
// so it could not be discarded at all: the arena had to refuse the eviction,
// which is why `holdsOnlyCopy()` existed and why every repaint path needed a
// guard. Here the eviction is not merely survivable -- it is the assertion.
// ===========================================================================
TEST_F(CompositorTest, ALayerOnlyChunkIsCompositedRebuiltAndCompositedAgain) {
    bringUp();

    const std::vector<uint8_t> layerDensity = patternedChunk(7);
    ASSERT_NE(makeLayer(0xA1, 1, 0, 0, layerDensity), nullptr);

    // ── 1. It composites at all ─────────────────────────────────────────────
    forceOut(1, 0, 0);
    ASSERT_FALSE(pager.arena().isResident(macroOf(1, 0, 0)))
        << "the chunk never left the arena, so nothing had to be rebuilt";

    uint32_t page = UINT32_MAX;
    ResidencyStatus st = pager.makeResident(1, 0, 0, page, stream,
                                            DensityPager::ResidencyMode::Forced);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_NE(st, ResidencyStatus::ArenaFull);

    EXPECT_EQ(readPage(page), layerDensity)
        << "the layer's density did not reach the global page. Its bytes are in the layer, "
           "the compositor was asked for the chunk, and the canvas came back without it -- "
           "which is the original disconnect wearing new clothes";

    // ── 2. THE GLOBAL ARENA IS FREE TO THROW IT AWAY ────────────────────────
    //
    // The property the whole architecture is for. Under shift 22 this chunk was
    // irreproducible and the arena was forbidden to evict it; here it is output,
    // so `holdsOnlyCopy()` is false and eviction is ordinary.
    EXPECT_FALSE(pager.arena().isIrreproducible(macroOf(1, 0, 0)))
        << "the global arena still thinks this chunk is irreproducible. The composited page "
           "is OUTPUT -- if the arena believes otherwise it will encode it before every "
           "eviction, which is the tier and the four guards shift 22 needed";

    forceOut(1, 0, 0);
    ASSERT_FALSE(pager.arena().isResident(macroOf(1, 0, 0)));

    // ── 3. ...and it comes back identical ───────────────────────────────────
    st = pager.makeResident(1, 0, 0, page, stream, DensityPager::ResidencyMode::Forced);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_NE(st, ResidencyStatus::ArenaFull);

    EXPECT_EQ(readPage(page), layerDensity)
        << "the recomposite produced different bytes. A composite has to be a pure function "
           "of its inputs, or the world differs either side of a camera move";

    EXPECT_GT(compositor.stats().layerBlends, 1u)
        << "the layer was blended fewer than twice, so one of the two composites above did "
           "not actually run and this test is comparing a cached page against itself";
    EXPECT_GT(compositor.stats().layerOnlyChunks, 0u)
        << "no chunk was reported as layer-only, so the CSG-free population this whole "
           "architecture is about was never exercised";
}

// The other direction, and without it the test above would pass against a build
// that composited every layer into every chunk. A layer's footprint is a box in
// a much larger world, and the compositor must leave everything outside it
// alone -- otherwise voxelizing one rock repaints the entire grid.
TEST_F(CompositorTest, ALayerContributesNothingOutsideItsFootprint) {
    bringUp();

    ASSERT_NE(makeLayer(0xA1, 1, 0, 0, patternedChunk(7)), nullptr);

    uint32_t page = UINT32_MAX;
    const ResidencyStatus st = pager.makeResident(3, 0, 0, page, stream,
                                                  DensityPager::ResidencyMode::Forced);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_NE(st, ResidencyStatus::ArenaFull);

    const std::vector<uint8_t> got = readPage(page);
    EXPECT_EQ(std::count(got.begin(), got.end(), uint8_t(0)), (ptrdiff_t)got.size())
        << "a chunk outside every layer's footprint came back with density in it";
}

// A layer's bytes are ITS OWN. The global sector tier -- which is where shift 22
// put them, and where their sharing a budget with everything else made a layer
// destructible by unrelated pressure -- must not have a copy.
TEST_F(CompositorTest, TheLayersBytesAreNotInTheGlobalSectorTier) {
    bringUp();

    VoxelLayer* layer = makeLayer(0xA1, 1, 0, 0, patternedChunk(7));
    ASSERT_NE(layer, nullptr);

    EXPECT_TRUE(layer->holds(macroOf(1, 0, 0)))
        << "the layer does not hold the chunk it was just given, so the ownership move "
           "did not happen at all";

    EXPECT_FALSE(sectors.hasPage(0, macroOf(1, 0, 0)))
        << "the global sector tier has a copy of the layer's density. Two owners is how a "
           "layer becomes destructible by pressure that has nothing to do with it -- and it "
           "is exactly the arrangement this architecture replaces";
}

// THE REGISTRY IS SORTED, AND BY THE AUTHORED ORDER RATHER THAN BY INSERTION.
// Insertion order is whatever order the editor happened to voxelize things in,
// which differs between a session and the same scene reloaded. CSG is
// order-dependent, so an insertion-ordered registry is a world that quietly
// differs from itself -- the same argument RockModifierSystem makes about
// sorting its placement stack.
TEST_F(CompositorTest, LayersAreHeldInAuthoredOrderRatherThanInsertionOrder) {
    bringUp(/*slots*/ 3);

    // Added HIGH order first, deliberately.
    ASSERT_NE(makeLayer(0xB2, 1, 0, 0, patternedChunk(3),
                        core::VoxelBlendMode::Union, /*order*/ 10), nullptr);
    ASSERT_NE(makeLayer(0xB1, 1, 0, 0, patternedChunk(4),
                        core::VoxelBlendMode::Union, /*order*/ 1), nullptr);

    ASSERT_EQ(layers.size(), size_t{ 2 });
    EXPECT_EQ(layers.layers()[0]->uuid(), 0xB1u)
        << "the registry is in insertion order, so the composite depends on which layer the "
           "user happened to voxelize first";
    EXPECT_EQ(layers.layers()[1]->uuid(), 0xB2u);
}

// A re-voxelize of the same scene entity produces the same uuid. Two layers
// under one uuid would composite the region twice -- invisible for a Union and
// destructive for a Subtract, which is the failure that would have been found
// by a user rather than by this.
TEST_F(CompositorTest, ReVoxelizingALayerReplacesItRatherThanDuplicatingIt) {
    bringUp(/*slots*/ 3);

    ASSERT_NE(makeLayer(0xC1, 1, 0, 0, patternedChunk(3)), nullptr);
    ASSERT_EQ(layers.size(), size_t{ 1 });

    ASSERT_NE(makeLayer(0xC1, 1, 0, 0, patternedChunk(9)), nullptr);
    EXPECT_EQ(layers.size(), size_t{ 1 })
        << "the same layer was added twice, so its density composites twice";
}

// ===========================================================================
// THE LIFECYCLE HALF: UNREGISTERING A LAYER ACTUALLY STOPS IT
//
// An engine VoxelLayer is not something the user can see. What they can see is
// an entity in the outliner, and every way they have of getting rid of one --
// Delete, Ctrl+Z over the voxelize itself, a scene load -- ends with that entity
// gone. `EditorVoxelWorld::syncVoxelLayers()` reconciles the two and calls
// `remove()`; this is what `remove()` has to mean.
//
// ⚠️ THE UNDO CASE IS WHY THIS MATTERS. Ctrl+Z revives the CSG primitives. If
// the engine layer survived that, the region would be described TWICE -- once by
// the restored expression and once by the layer -- which for a Union is
// invisible and for a Subtract removes what it should have kept. Two live
// authorities over one volume, which is the same class of bug as the phantom CSG
// orphan.
// ===========================================================================
TEST_F(CompositorTest, AnUnregisteredLayerStopsCompositing) {
    bringUp();

    const std::vector<uint8_t> layerDensity = patternedChunk(7);
    ASSERT_NE(makeLayer(0xD1, 1, 0, 0, layerDensity), nullptr);

    // It composites while it is registered.
    forceOut(1, 0, 0);
    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(1, 0, 0, page, stream, DensityPager::ResidencyMode::Forced),
              ResidencyStatus::ArenaFull);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_EQ(readPage(page), layerDensity) << "precondition: the layer never composited";

    // ...and not once it is gone. The bytes go with it: the layer owns its own
    // BitstreamArena, so unregistering it frees them rather than leaving them in
    // a shared tier for something else to trip over.
    ASSERT_TRUE(layers.remove(0xD1));
    EXPECT_TRUE(layers.empty());

    forceOut(1, 0, 0);
    ASSERT_NE(pager.makeResident(1, 0, 0, page, stream, DensityPager::ResidencyMode::Forced),
              ResidencyStatus::ArenaFull);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    const std::vector<uint8_t> got = readPage(page);
    EXPECT_EQ(std::count(got.begin(), got.end(), uint8_t(0)), (ptrdiff_t)got.size())
        << "the unregistered layer is still compositing. After an undo the CSG primitives are "
           "back, so this region would be described twice -- invisible for a Union and "
           "destructive for a Subtract";
}
