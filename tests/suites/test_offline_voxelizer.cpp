/**
 * @file test_offline_voxelizer.cpp
 * @brief The bake, and the four coordinate spaces it translates between.
 *
 * ============================================================================
 * WHY THIS SUITE EXISTS, AND WHAT COULD NOT BE TESTED BEFORE IT
 * ============================================================================
 *
 * "Voxelize Procedural Layer" shipped with chunks landing a grid row from where
 * their density had been evaluated. Nothing faulted, no counter moved, and the
 * symptom -- geometry flying off, holes appearing where the layer should be --
 * reads as a streaming bug rather than as arithmetic.
 *
 * It could not be tested, either, and that is the part worth fixing. The old
 * cursor's coordinate handling was reachable only by driving a `DensityPager`
 * through a hundred ticks with a camera moving; there was no function to call.
 *
 * The bake is now a pure synchronous call over private scratch, and the
 * arithmetic under it is a set of free functions over integers. So this suite is
 * in two halves:
 *
 *   VoxelizeFootprintTest   NO DEVICE. The mappings, walked exhaustively over
 *                           whole grids. This is where the row drift is pinned.
 *   OfflineVoxelizerTest    Needs CUDA. That the bytes a bake produces are the
 *                           layer's own density, in the chunk it was authored
 *                           in, and that nothing global was touched to get them.
 *
 * ============================================================================
 * THE HEADLINE ASSERTION
 * ============================================================================
 *
 * `TheFootprintAgreesWithTheKernelsOwnChunkMapping`. The authority on which
 * chunk a world position is in is `csg_eval_chunk_kernel`, which computes
 * `w = worldMin + (c * 32 + l) * voxelSize` with ONE voxelSize on every axis.
 * `csgChunkQueryBounds()` is the host-side statement of exactly that. The
 * footprint used `getVoxelSizeY()` instead -- 4% smaller in the shipping world --
 * and drifted a whole chunk row by mid-height.
 */

#include "support/test_utils.h"

#include "compute/streaming/packetContainer.h"
#include "compute/svo/bitstreamArena.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/offlineVoxelizer.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/voxelizeFootprint.h"
#include "compute/svo/voxelizeTask.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

using namespace compute::svo;
using namespace DirectX;

namespace {

    // =======================================================================
    // THE SHIPPING WORLD, EXACTLY
    //
    // 128x20x128 chunks over 2000 x 300 x 2000 metres -- assets/scenes/
    // Untitled.scene, field for field. Reproduced rather than approximated
    // because the drift this suite pins is a property of the ANISOTROPY:
    //
    //     voxelSizeX = 2000 / (128*32) = 0.48828125
    //     voxelSizeY =  300 / ( 20*32) = 0.46875
    //
    // A cubic test world makes them equal and every assertion below passes
    // against the bug.
    // =======================================================================
    SvoWorldConfig shippingWorld() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { -1000.0f, -50.0f, -1000.0f };
        cfg.worldMax = {  1000.0f, 250.0f,  1000.0f };
        cfg.gridX = 128; cfg.gridY = 20; cfg.gridZ = 128;
        return cfg;
    }

    /// A small isotropic world for the exhaustive walks, where "every page in
    /// the grid" is a few thousand rather than a third of a million.
    SvoWorldConfig smallWorld(uint32_t gx = 6, uint32_t gy = 5, uint32_t gz = 7) {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { float(gx) * 32.0f, float(gy) * 32.0f, float(gz) * 32.0f };
        cfg.gridX = gx; cfg.gridY = gy; cfg.gridZ = gz;
        return cfg;
    }

    WorldBounds boxAround(const XMFLOAT3& centre, float half) {
        WorldBounds b;
        b.min = { centre.x - half, centre.y - half, centre.z - half };
        b.max = { centre.x + half, centre.y + half, centre.z + half };
        return b;
    }

    /// Which chunk the KERNEL puts world position @p w in, on one axis. Derived
    /// the kernel's way and from nothing else: `worldMin + c * 32 * voxelSizeX`.
    int32_t kernelChunkOf(float w, float worldMin, float voxelSizeX) {
        return static_cast<int32_t>(std::floor((w - worldMin) / (voxelSizeX * 32.0f)));
    }

} // namespace

// ===========================================================================
// PART ONE: THE ARITHMETIC, WITHOUT A DEVICE
// ===========================================================================

class VoxelizeFootprintTest : public ::testing::Test {};

// ---------------------------------------------------------------------------
// THE REGRESSION THIS SHIFT WAS OPENED FOR.
//
// A layer sitting at mid-height in the shipping world. The footprint has to name
// the chunk rows the kernel actually writes into. The per-axis derivation names
// rows one higher from about a third of the way up, and every one of those is
// simultaneously a hole (a row claimed and never stored) and a piece of geometry
// standing where nobody authored it (a row stored and never claimed).
// ---------------------------------------------------------------------------
TEST_F(VoxelizeFootprintTest, TheFootprintAgreesWithTheKernelsOwnChunkMapping) {
    const SvoWorldConfig world = shippingWorld();
    const float voxelX = world.getVoxelSizeX();

    ASSERT_NE(world.getVoxelSizeY(), voxelX)
        << "this fixture is supposed to be ANISOTROPIC. With equal voxel sizes the bug this "
           "test exists for cannot be expressed and the assertion below is vacuous";

    // Walk the whole height of the world in metre steps. Every one of them has
    // to agree, not just the ones somebody thought to name.
    for (float y = -49.0f; y < 249.0f; y += 1.0f) {
        VoxelizeFootprint footprint;
        ASSERT_TRUE(computeVoxelizeFootprint(world, 1, boxAround({ 0.0f, y, 0.0f }, 0.5f),
                                             footprint))
            << "a box in the middle of the world produced no footprint at y=" << y;

        const int32_t expectedLo = kernelChunkOf(y - 0.5f, world.worldMin.y, voxelX);
        const int32_t expectedHi = kernelChunkOf(y + 0.5f, world.worldMin.y, voxelX);

        EXPECT_LE(footprint.box[0].minY, uint32_t(expectedLo))
            << "at world y=" << y << " the footprint starts at chunk row "
            << footprint.box[0].minY << ", above the row " << expectedLo
            << " the kernel writes into. That row is a HOLE: the layer never stores it and "
               "the compositor is never asked for it";

        EXPECT_GE(footprint.box[0].maxY, uint32_t(expectedHi))
            << "at world y=" << y << " the footprint ends at chunk row "
            << footprint.box[0].maxY << ", below the row " << expectedHi
            << " the kernel writes into";
    }
}

// The same statement made once, concretely, so the numbers are in the failure
// text rather than in a loop. 150 m is where the two derivations differ.
TEST_F(VoxelizeFootprintTest, ThePerAxisVoxelSizeIsNotTheGridPitch) {
    const SvoWorldConfig world = shippingWorld();

    VoxelizeFootprint footprint;
    ASSERT_TRUE(computeVoxelizeFootprint(world, 1, boxAround({ 0.0f, 150.0f, 0.0f }, 0.5f),
                                         footprint));

    EXPECT_EQ(footprint.box[0].minY, 12u)
        << "world y=150 is in chunk row 12: (150 - -50) / (0.48828125 * 32) = 12.8. Row 13 is "
           "the answer you get from getVoxelSizeY(), which describes the box the user typed "
           "and not the grid the voxels are in";

    EXPECT_FLOAT_EQ(voxelizePageSpan(world, 0), world.getVoxelSizeX() * 32.0f);
    EXPECT_FLOAT_EQ(voxelizePageSpan(world, 2), world.getVoxelSizeX() * 32.0f * 4.0f)
        << "a LOD2 page covers four chunks per axis, so its span is four times the fine one";
}

// ---------------------------------------------------------------------------
// NO HOLES: every chunk whose QUERY BOX the layer's bounds reach is in the
// footprint. Brute force over a whole small grid, against csgChunkQueryBounds()
// -- which is the same box the compiler prunes with, so a chunk this misses is
// a chunk the layer can write density into and never store.
// ---------------------------------------------------------------------------
TEST_F(VoxelizeFootprintTest, EveryChunkTheBoundsReachIsInsideTheFootprint) {
    const SvoWorldConfig world = smallWorld();

    const WorldBounds bounds = boxAround({ 70.0f, 45.0f, 130.0f }, 21.0f);

    VoxelizeFootprint footprint;
    ASSERT_TRUE(computeVoxelizeFootprint(world, 1, bounds, footprint));

    uint32_t reached = 0;
    for (uint32_t cy = 0; cy < world.gridY; ++cy) {
        for (uint32_t cz = 0; cz < world.gridZ; ++cz) {
            for (uint32_t cx = 0; cx < world.gridX; ++cx) {
                const WorldBounds query = csgChunkQueryBounds(world, int32_t(cx), int32_t(cy),
                                                              int32_t(cz));
                if (!boundsOverlap(query, bounds)) continue;

                ++reached;
                EXPECT_TRUE(footprint.box[0].contains(cx, cy, cz))
                    << "chunk (" << cx << "," << cy << "," << cz << ") overlaps the layer's "
                       "bounds and is outside its footprint. That is a hole: the layer's own "
                       "CSG writes density there and nothing ever stores it";
            }
        }
    }
    EXPECT_GT(reached, 0u) << "the fixture's box reaches no chunk at all; nothing was tested";
}

// ---------------------------------------------------------------------------
// A box outside the world is REFUSED, not clamped onto the nearest face. Clamping
// gives a legal-looking one-column footprint at the world's edge, so a layer
// authored out of bounds bakes a stripe of somebody else's terrain and
// composites it under that layer's blend mode.
// ---------------------------------------------------------------------------
TEST_F(VoxelizeFootprintTest, ABoxOutsideTheWorldIsRefusedRatherThanClamped) {
    const SvoWorldConfig world = smallWorld();
    VoxelizeFootprint footprint;

    EXPECT_FALSE(computeVoxelizeFootprint(world, 1,
                                          boxAround({ 5000.0f, 45.0f, 130.0f }, 8.0f), footprint));
    EXPECT_FALSE(footprint.valid);

    EXPECT_FALSE(computeVoxelizeFootprint(world, 1,
                                          boxAround({ -5000.0f, 45.0f, 130.0f }, 8.0f), footprint))
        << "the -X side must be refused too; clamping only one end hides one polarity";

    EXPECT_FALSE(computeVoxelizeFootprint(world, 1, WorldBounds{}, footprint))
        << "an empty influence box is not a footprint of one page at the origin";
}

// ---------------------------------------------------------------------------
// THE PAGE-INDEX ROUND TRIP, over every page of every cascade.
//
// This is the mapping the old cursor spelled out by hand at three call sites.
// All three were right, which is not the point: the fourth copy transposes z and
// y, and its symptom is a chunk of density landing a grid row away.
// ---------------------------------------------------------------------------
TEST_F(VoxelizeFootprintTest, PageIndexAndPageCoordinateAreInverses) {
    const SvoWorldConfig world = smallWorld();

    CascadeSectorSpace space;
    ASSERT_TRUE(space.initialize(world.gridX, world.gridY, world.gridZ));

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const SectorSpace* cascade = space.cascade(lod);
        ASSERT_NE(cascade, nullptr);
        if (!cascade->isValid()) continue;

        for (uint32_t page = 0; page < cascade->pageCount(); ++page) {
            const PageCoord coord = pageCoordIn(*cascade, page);
            ASSERT_TRUE(coord.valid) << "LOD" << lod << " page " << page;

            EXPECT_EQ(pageIndexIn(*cascade, coord.x, coord.y, coord.z), page)
                << "LOD" << lod << ": page " << page << " decoded to (" << coord.x << ","
                << coord.y << "," << coord.z << ") and re-encoded to something else";

            EXPECT_LT(coord.x, cascade->pageGridX());
            EXPECT_LT(coord.y, cascade->pageGridY());
            EXPECT_LT(coord.z, cascade->pageGridZ());
        }
    }
}

// ---------------------------------------------------------------------------
// ...AND THE SECTOR/SLOT ROUND TRIP ON TOP OF IT.
//
// The bake writes page p into scratch slot `slotOf(p)` and sets bit `slotOf(p)`
// of the occupancy; the store hands slot s back as page `pageAt(sector, s)`. If
// those two disagree for any page, one chunk's bytes decode -- perfectly -- into
// another chunk's cell.
// ---------------------------------------------------------------------------
TEST_F(VoxelizeFootprintTest, SectorAndSlotResolveBackToTheSamePage) {
    const SvoWorldConfig world = smallWorld();

    CascadeSectorSpace space;
    ASSERT_TRUE(space.initialize(world.gridX, world.gridY, world.gridZ));

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const SectorSpace* cascade = space.cascade(lod);
        if (!cascade || !cascade->isValid()) continue;

        for (uint32_t page = 0; page < cascade->pageCount(); ++page) {
            const uint32_t sector = cascade->sectorOf(page);
            const uint32_t slot   = cascade->slotOf(page);
            ASSERT_NE(sector, kInvalidSector);
            ASSERT_LT(slot, kPagesPerSector);

            EXPECT_EQ(cascade->pageAt(sector, slot), page)
                << "LOD" << lod << " page " << page << " lives in sector " << sector
                << " slot " << slot << ", and that slot names a different page. A container "
                   "written this way decodes without complaint into the wrong chunk";
        }
    }
}

// ---------------------------------------------------------------------------
// THE COARSE CASCADES COVER THE FINE BOX.
//
// Derived from the chunk box by coarseGroupOf() rather than re-derived from the
// world bounds -- so this asserts the derivation, not a second rounding. A fine
// chunk whose group is outside the coarse box is a chunk with LOD0 density and
// no coarse representation: it vanishes the moment the camera backs off.
// ---------------------------------------------------------------------------
TEST_F(VoxelizeFootprintTest, EveryFineChunksGroupIsInsideItsCoarseBox) {
    const SvoWorldConfig world = smallWorld(9, 7, 11);

    VoxelizeFootprint footprint;
    ASSERT_TRUE(computeVoxelizeFootprint(world, SVO_MAX_LODS,
                                         boxAround({ 100.0f, 90.0f, 140.0f }, 40.0f), footprint));

    const PageBox& fine = footprint.box[0];
    ASSERT_FALSE(fine.empty);

    for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
        const PageBox& coarse = footprint.box[lod];
        if (coarse.empty) continue;

        for (uint32_t cy = fine.minY; cy <= fine.maxY; ++cy) {
            for (uint32_t cz = fine.minZ; cz <= fine.maxZ; ++cz) {
                for (uint32_t cx = fine.minX; cx <= fine.maxX; ++cx) {
                    const GroupRef group = coarseGroupOf(int32_t(cx), int32_t(cy), int32_t(cz),
                                                         lod, world.gridX, world.gridY,
                                                         world.gridZ);
                    ASSERT_TRUE(group.valid);
                    EXPECT_TRUE(coarse.contains(group.gx, group.gy, group.gz))
                        << "LOD" << lod << ": chunk (" << cx << "," << cy << "," << cz
                        << ") belongs to group (" << group.gx << "," << group.gy << ","
                        << group.gz << "), which the coarse footprint does not contain";
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PAGE -> WORLD -> PAGE. The repaint region a departed layer leaves behind is
// built through pageBoxWorldBounds(), so it has to name back the pages it came
// from -- a region that is a row short leaves the layer's density on screen
// until something happens to evict it.
// ---------------------------------------------------------------------------
TEST_F(VoxelizeFootprintTest, APageBoxsWorldBoundsNameTheSamePages) {
    const SvoWorldConfig world = shippingWorld();

    VoxelizeFootprint footprint;
    ASSERT_TRUE(computeVoxelizeFootprint(world, 1, boxAround({ 12.0f, 150.0f, -33.0f }, 30.0f),
                                         footprint));

    const WorldBounds region = pageBoxWorldBounds(world, 0, footprint.box[0]);

    VoxelizeFootprint again;
    ASSERT_TRUE(computeVoxelizeFootprint(world, 1, region, again));

    EXPECT_LE(again.box[0].minX, footprint.box[0].minX);
    EXPECT_LE(again.box[0].minY, footprint.box[0].minY);
    EXPECT_LE(again.box[0].minZ, footprint.box[0].minZ);
    EXPECT_GE(again.box[0].maxX, footprint.box[0].maxX);
    EXPECT_GE(again.box[0].maxY, footprint.box[0].maxY);
    EXPECT_GE(again.box[0].maxZ, footprint.box[0].maxZ)
        << "the world box of a page box does not contain the pages it was built from, so the "
           "repaint after a layer is removed misses the row the layer most recently occupied";
}

// ===========================================================================
// PART TWO: THE BAKE ITSELF
// ===========================================================================

/// A registry holding one procedural layer over one sphere, plus whatever else a
/// test adds. Deliberately not EditorScene: the bake takes a CsgTree and knows
/// nothing about the editor.
class BakeScene {
public:
    uint64_t addSphere(float radius, const XMFLOAT3& position) {
        const entt::entity entity = create();
        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Sphere });

        core::VoxelSphereComponent sphere;
        sphere.radius = radius;
        registry.emplace<core::VoxelSphereComponent>(entity, sphere);
        registry.get<core::transform>(entity).position = position;

        return registry.get<core::UUIDComponent>(entity).value;
    }

    uint64_t addOperator(core::VoxelBlendMode op, float blendRadius,
                         uint64_t operandA, uint64_t operandB) {
        const entt::entity entity = create();

        core::VoxelOperatorComponent component;
        component.op          = op;
        component.blendRadius = blendRadius;
        component.operandA    = operandA;
        component.operandB    = operandB;
        registry.emplace<core::VoxelOperatorComponent>(entity, component);

        return registry.get<core::UUIDComponent>(entity).value;
    }

    uint64_t addLayer(uint64_t content, core::VoxelBlendMode blend = core::VoxelBlendMode::Union,
                      int32_t order = 0) {
        const entt::entity entity = create();

        core::ProceduralLayerComponent layer;
        layer.blendMode  = blend;
        layer.content    = content;
        layer.layerOrder = order;
        registry.emplace<core::ProceduralLayerComponent>(entity, layer);

        return registry.get<core::UUIDComponent>(entity).value;
    }

    CsgTree build(float band) const {
        CsgTreeContext context;
        context.bandMetres = band;

        CsgTree tree;
        tree.rebuild(registry, context);
        return tree;
    }

    entt::registry registry;

private:
    entt::entity create() {
        const entt::entity entity = registry.create();
        registry.emplace<core::UUIDComponent>(entity, core::UUIDComponent{ nextUuid++ });
        registry.emplace<core::NameComponent>(entity, core::NameComponent{ "node" });
        registry.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});
        registry.emplace<core::transform>(entity, core::transform{});
        return entity;
    }

    uint64_t nextUuid = 0x1000;
};

class OfflineVoxelizerTest : public test_utils::VoxelCodecTestBase {
protected:
    static constexpr uint32_t kGrid = 4;

    SvoManager       svo;
    OfflineVoxelizer voxelizer;

    // The consumer side, only so a test can prove the baked bytes come back out
    // as the density they went in as.
    BitstreamArena       l2;
    CascadeSectorSpace   space;
    SectorBitstreamStore sectors;
    DensityPager         pager;
    VoxelLayerRegistry   layers;
    DensityCompositor    compositor;

    CUstream stream = nullptr;

    static SvoWorldConfig world() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { float(kGrid) * 32.0f, float(kGrid) * 32.0f, float(kGrid) * 32.0f };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
        return cfg;
    }

    static uint32_t macroOf(uint32_t cx, uint32_t cy, uint32_t cz) {
        return cy * kGrid * kGrid + cz * kGrid + cx;
    }

    void bringUp() {
        ASSERT_TRUE(svo.initialize(cuda, 64, world()));
        ASSERT_TRUE(voxelizer.initialize(cuda, &svo));

        BitstreamArenaConfig l2cfg;
        l2cfg.budgetBytes = 32u * 256u * 1024u;
        l2.initialize(l2cfg);

        ASSERT_TRUE(space.initialize(kGrid, kGrid, kGrid));
        ASSERT_TRUE(sectors.initialize(&l2, &space));

        DensityArenaConfig cfg;
        cfg.slotCount = 8;
        cfg.encodeDebounceTicks = 0;
        ASSERT_TRUE(pager.initialize(cuda, &svo, cfg, &l2));
        pager.setSectorStore(&sectors, &space);

        stream = cuda->getMainStream();

        // No RockModifierSystem: the only thing that may write to a global page
        // in this fixture is a VoxelLayer, so a page that comes back with density
        // in it came from the bake and from nothing else.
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
        voxelizer.destroy();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    float band() const { return kDensityBandVoxels * world().getVoxelSizeX(); }

    OfflineVoxelizeRequest requestFor(const CsgTree& tree, uint64_t layerUuid,
                                  uint32_t maxLod = 1) const {
        OfflineVoxelizeRequest request;
        request.tree       = &tree;
        request.layerUuid  = layerUuid;
        request.bounds     = tree.influenceBounds(layerUuid);
        request.maxLod     = maxLod;
        request.bandMetres = band();
        return request;
    }

    /// Registers a layer over the bake's own footprint and files its containers.
    VoxelLayer* install(const OfflineVoxelizeResult& result, uint64_t uuid) {
        const PageBox& fine = result.footprint.box[0];
        if (fine.empty) return nullptr;

        VoxelLayerDesc desc;
        desc.uuid  = uuid;
        desc.name  = "Baked";
        desc.minCx = fine.minX; desc.maxCx = fine.maxX;
        desc.minCy = fine.minY; desc.maxCy = fine.maxY;
        desc.minCz = fine.minZ; desc.maxCz = fine.maxZ;

        auto owned = std::make_unique<VoxelLayer>();
        if (!owned->initialize(cuda, desc, kGrid, kGrid, kGrid)) return nullptr;
        if (!installVoxelize(result, owned->store())) return nullptr;

        return layers.add(std::move(owned));
    }

    /// The global page for a chunk, composited from whatever is registered.
    std::vector<uint8_t> composite(uint32_t cx, uint32_t cy, uint32_t cz) {
        uint32_t page = UINT32_MAX;
        const ResidencyStatus st = pager.makeResident(int32_t(cx), int32_t(cy), int32_t(cz),
                                                      page, stream,
                                                      DensityPager::ResidencyMode::Forced);
        EXPECT_NE(st, ResidencyStatus::ArenaFull);
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        if (page == UINT32_MAX) return {};

        std::vector<uint8_t> out(SVO_PAGE_VOXELS);
        cuMemcpyDtoH(out.data(), svo.getVoxelPool(0) + size_t(page) * SVO_PAGE_VOXELS,
                     SVO_PAGE_VOXELS);
        return out;
    }

    static size_t solidVoxels(const std::vector<uint8_t>& page) {
        return size_t(std::count_if(page.begin(), page.end(),
                                    [](uint8_t v) { return v != 0; }));
    }

    /// Fills the arena with other chunks until (cx,cy,cz) has been evicted.
    ///
    /// WARNING: WITHOUT THIS, A SECOND composite() OF THE SAME CHUNK READS THE
    /// FIRST ONE'S PAGE. makeResident() on a chunk that is already resident is a
    /// lookup, not a recomposite -- so a test that changes the layer registry
    /// and measures again is comparing a cached page against itself, and passes
    /// against any bug that makes the two composites differ.
    void forceOut(uint32_t cx, uint32_t cy, uint32_t cz) {
        constexpr uint32_t kChunks = kGrid * kGrid * kGrid;
        const uint32_t home = macroOf(cx, cy, cz);

        uint32_t page = UINT32_MAX;
        for (uint32_t i = 1; i <= kChunks; ++i) {
            if (!pager.arena().isResident(home)) return;

            const uint32_t macro = (home + i) % kChunks;
            pager.makeResident(int32_t(macro % kGrid),
                               int32_t(macro / (kGrid * kGrid)),
                               int32_t((macro / kGrid) % kGrid),
                               page, stream);
            cuStreamSynchronize(stream);
        }
    }

    /// The container a bake produced for the sector holding @p macro, or empty.
    static std::vector<uint8_t> containerFor(const OfflineVoxelizeResult& result,
                                             const SectorSpace& cascade, uint32_t macro) {
        const uint32_t sector = cascade.sectorOf(macro);
        for (const VoxelizedSector& baked : result.sectors) {
            if (baked.lod == 0 && baked.sectorIndex == sector) return baked.container;
        }
        return {};
    }
};

// ---------------------------------------------------------------------------
// THE DELIVERABLE.
//
// A sphere authored in one chunk is baked, installed, and composited back into
// the global arena as the same density -- in THAT chunk, and in no other. A
// footprint that drifts a row, a slot that names its neighbour, or an occupancy
// that disagrees with the gather all show up here as either an empty page or a
// page with somebody else's geometry in it.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, ABakedSphereCompositesBackIntoTheChunkItWasAuthoredIn) {
    bringUp();

    // Centre of chunk (2,1,3): each chunk is 32 m, so (80, 48, 112).
    BakeScene scene;
    const uint64_t sphere = scene.addSphere(6.0f, { 80.0f, 48.0f, 112.0f });
    const uint64_t layer  = scene.addLayer(sphere);

    const CsgTree tree = scene.build(band());

    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer), result))
        << "the bake refused or lost a sector";

    EXPECT_EQ(result.stats.encodeFailures, 0u);
    EXPECT_GT(result.stats.written[0], 0u) << "nothing was written at LOD0";
    ASSERT_NE(install(result, 0xBA4ED), nullptr);

    const std::vector<uint8_t> home = composite(2, 1, 3);
    ASSERT_EQ(home.size(), size_t(SVO_PAGE_VOXELS));
    EXPECT_GT(solidVoxels(home), 0u)
        << "the chunk the sphere is centred in composited to air. Its density was evaluated "
           "and encoded -- so either the footprint named a different chunk, or the slot the "
           "container was filed under names one";

    // ...and nowhere else. Every chunk of this 4x4x4 world that the sphere's
    // 6 m radius cannot reach must be untouched.
    for (uint32_t cy = 0; cy < kGrid; ++cy) {
        for (uint32_t cz = 0; cz < kGrid; ++cz) {
            for (uint32_t cx = 0; cx < kGrid; ++cx) {
                if (cx == 2 && cy == 1 && cz == 3) continue;

                const std::vector<uint8_t> page = composite(cx, cy, cz);
                ASSERT_EQ(page.size(), size_t(SVO_PAGE_VOXELS));
                EXPECT_EQ(solidVoxels(page), 0u)
                    << "chunk (" << cx << "," << cy << "," << cz << ") came back with density "
                       "in it. The sphere is 6 m across in the middle of chunk (2,1,3) and "
                       "reaches no other chunk -- this is geometry standing where nobody "
                       "authored it, which is the 'flying off' half of the bug";
            }
        }
    }
}

// ---------------------------------------------------------------------------
// BYTE FOR BYTE, AGAINST THE FIELD THE BAKE WAS SUPPOSED TO CAPTURE.
//
// The strongest statement available, and the one the "does it composite at all"
// test above cannot make: over the whole footprint, the density a baked layer
// composites into a global page must equal the density the SAME CSG expression
// writes into a page directly. Anything that survives that -- a band that scales
// differently at a cascade, a lossy encode, a Union that is not the identity
// against air, a slot off by one -- changes the picture the instant the button
// is pressed, which is precisely what "voxelizing must not change the world"
// forbids.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, ACompositedBakeEqualsTheFieldItWasBakedFrom) {
    bringUp();

    // A shape with real interior and real exterior in every chunk it touches:
    // a sphere with a smaller one carved out of it, which is the shipping
    // fixture's own structure (SmoothSubtract(Rock, Sphere)) at test scale.
    BakeScene scene;
    const uint64_t solid = scene.addSphere(30.0f, { 64.0f, 64.0f, 64.0f });
    const uint64_t hole  = scene.addSphere(12.0f, { 64.0f, 64.0f, 64.0f });
    const uint64_t carve = scene.addOperator(core::VoxelBlendMode::SmoothSubtract, 2.0f,
                                             solid, hole);
    const uint64_t layer = scene.addLayer(carve);

    const CsgTree tree = scene.build(band());

    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer), result));
    ASSERT_GT(result.stats.written[0], 0u);

    // The reference: the same expression, evaluated straight into a global page
    // by the same evaluator the bake uses. No codec, no store, no compositor.
    CsgEvaluator direct;
    ASSERT_TRUE(direct.initialize(cuda, &svo));
    direct.adoptTree(tree);

    const PageBox& fine = result.footprint.box[0];
    ASSERT_FALSE(fine.empty);

    ASSERT_NE(install(result, 0xEE), nullptr);

    size_t compared = 0, mismatched = 0, firstBadChunk = SIZE_MAX;

    for (uint32_t cy = fine.minY; cy <= fine.maxY; ++cy) {
        for (uint32_t cz = fine.minZ; cz <= fine.maxZ; ++cz) {
            for (uint32_t cx = fine.minX; cx <= fine.maxX; ++cx) {
                // What the layer produces, through encode -> store -> decode ->
                // composite.
                const std::vector<uint8_t> viaLayer = composite(cx, cy, cz);
                ASSERT_EQ(viaLayer.size(), size_t(SVO_PAGE_VOXELS));

                // ...and what the expression produces directly, into a scratch
                // page of the same pool. Written AFTER the read above so the two
                // never share a page.
                std::vector<uint8_t> viaCsg(SVO_PAGE_VOXELS, 0);
                {
                    uint32_t scratchPage = UINT32_MAX;
                    const ResidencyStatus st =
                        pager.makeResident(int32_t(cx), int32_t(cy), int32_t(cz), scratchPage,
                                           stream, DensityPager::ResidencyMode::Forced);
                    ASSERT_NE(st, ResidencyStatus::ArenaFull);

                    const CUdeviceptr page =
                        svo.getVoxelPool(0) + size_t(scratchPage) * SVO_PAGE_VOXELS;
                    ASSERT_EQ(cuMemsetD8Async(page, 0, SVO_PAGE_VOXELS, stream), CUDA_SUCCESS);

                    RockChunkParams params{};
                    params.cx = uint16_t(cx); params.cy = uint16_t(cy); params.cz = uint16_t(cz);
                    params.pageIndex = scratchPage;

                    ChunkRef ref{};
                    ref.cx = int32_t(cx); ref.cy = int32_t(cy); ref.cz = int32_t(cz);
                    ref.macroIdx = macroOf(cx, cy, cz);

                    CsgEvaluator::CsgFillTarget target;
                    target.pool          = svo.getVoxelPool(0);
                    target.onlyLayerUuid = layer;

                    direct.evaluateInto({ params }, { ref }, band(), stream, target);
                    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
                    cuMemcpyDtoH(viaCsg.data(), page, SVO_PAGE_VOXELS);
                }

                ++compared;
                if (viaLayer != viaCsg) {
                    if (firstBadChunk == SIZE_MAX) firstBadChunk = compared;
                    ++mismatched;
                }

                // The layer's page has to be recomposited next time round, or
                // the loop reads whatever the direct evaluation just wrote.
                forceOut(cx, cy, cz);
            }
        }
    }

    EXPECT_GT(compared, 0u);
    EXPECT_EQ(mismatched, 0u)
        << mismatched << " of " << compared << " chunks composited to something other than the "
           "field they were baked from (first at chunk #" << firstBadChunk << "). Voxelizing a "
           "layer is supposed to be invisible: the bytes stored are exactly what the CSG "
           "produced, so the picture either side of the button must be identical";

    direct.destroy();
}

// ---------------------------------------------------------------------------
// THE MANDATE, ASSERTED DIRECTLY.
//
// "Do not touch the DensityPager or global caches during the bake." The bake
// owns a 2 MiB scratch pool and nothing else, so a whole bake must leave the
// arena exactly as it found it: nothing resident, nothing evicted, no encode.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, ABakeLeavesTheGlobalArenaUntouched) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(10.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());

    const DensityPagerStats before = pager.stats();

    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer, SVO_MAX_LODS), result));
    EXPECT_GT(result.stats.sectorsEncoded, 0u) << "nothing was baked, so nothing was proved";

    const DensityPagerStats after = pager.stats();

    EXPECT_EQ(after.regenerations, before.regenerations)
        << "the bake ran the global regenerator, so it made pages resident in the GLOBAL "
           "arena. That is the whole failure the offline pass exists to remove: a producer "
           "taking slots from the camera's cache, and losing them again the moment the "
           "viewer moves";
    EXPECT_EQ(after.evictions, before.evictions)
        << "the bake evicted somebody else's chunk to make room for itself";
    EXPECT_EQ(after.encodes, before.encodes)
        << "the bake drove the pager's encoder. It owns one";
    EXPECT_EQ(after.sectorEncodes, before.sectorEncodes)
        << "the bake went through DensityPager::encodeSectorNow(), which is the route the old "
           "cursor took and the one that made the encoder single-flight for the whole engine";

    for (uint32_t cy = 0; cy < kGrid; ++cy) {
        for (uint32_t cz = 0; cz < kGrid; ++cz) {
            for (uint32_t cx = 0; cx < kGrid; ++cx) {
                EXPECT_FALSE(pager.arena().isResident(macroOf(cx, cy, cz)))
                    << "chunk (" << cx << "," << cy << "," << cz << ") is resident after a bake "
                       "that was supposed to touch nothing global";
            }
        }
    }

    EXPECT_EQ(sectors.stats().sectorPuts, 0u)
        << "the bake filed containers in the ENGINE's sector tier. They belong to the layer, "
           "which does not exist yet -- this is shift 22's ownership bug returning";
}

// ---------------------------------------------------------------------------
// ISOLATION: A LAYER'S BAKE IS ITS OWN DENSITY, NOT THE COMPOSITE.
//
// Two layers whose spheres overlap in one chunk. Baking A must produce A's
// density alone. The old pass read the finished composite out of the global
// arena, so it captured B as well -- harmless-looking under Union and
// destructive under Subtract, where the frozen copy fills back in exactly what
// the subtraction removed.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, ABakeCapturesOneLayerAndNotTheStackAroundIt) {
    bringUp();

    BakeScene scene;
    const uint64_t layerA = scene.addLayer(scene.addSphere(6.0f, { 80.0f, 48.0f, 112.0f }),
                                           core::VoxelBlendMode::Union, 0);
    const uint64_t layerB = scene.addLayer(scene.addSphere(9.0f, { 88.0f, 48.0f, 112.0f }),
                                           core::VoxelBlendMode::Union, 1);
    ASSERT_NE(layerA, layerB);

    const CsgTree tree = scene.build(band());

    OfflineVoxelizeResult onlyA;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layerA), onlyA));

    OfflineVoxelizeResult wholeStack;
    OfflineVoxelizeRequest stackRequest = requestFor(tree, layerA);
    stackRequest.layerUuid = 0;        // 0 == the whole world stack
    ASSERT_TRUE(voxelizer.voxelizeLayer(stackRequest, wholeStack));

    // -- The bytes themselves, before anything is installed -----------------
    //
    // The crispest form of the question: the two bakes cover the same chunk, so
    // if the isolated one is really evaluating layer A alone its container
    // cannot be the one that evaluated A and B together.
    const SectorSpace* cascade = space.cascade(0);
    ASSERT_NE(cascade, nullptr);

    const std::vector<uint8_t> aBytes     = containerFor(onlyA,      *cascade, macroOf(2, 1, 3));
    const std::vector<uint8_t> stackBytes = containerFor(wholeStack, *cascade, macroOf(2, 1, 3));
    ASSERT_FALSE(aBytes.empty())     << "the isolated bake stored nothing for chunk (2,1,3)";
    ASSERT_FALSE(stackBytes.empty()) << "the whole-stack bake stored nothing for chunk (2,1,3)";

    EXPECT_NE(aBytes, stackBytes)
        << "baking layer A produced the same container as baking the whole stack, so the bake "
           "is capturing the composite rather than the layer. A baked layer carries its "
           "ancestor's blend mode and is composited on top of everything again -- so this is "
           "silent duplication under Union and data loss under Subtract";

    // -- ...and the same thing again through the compositor ------------------
    ASSERT_NE(install(onlyA, 0xA), nullptr);
    const size_t aAlone = solidVoxels(composite(2, 1, 3));

    // WARNING: EVICTED FIRST. makeResident() on a resident chunk is a lookup, so
    // without this the second measurement is the first one read back.
    forceOut(2, 1, 3);
    ASSERT_FALSE(pager.arena().isResident(macroOf(2, 1, 3)))
        << "the chunk would not leave the arena, so the second composite below would be the "
           "first one's page and this test would compare a value against itself";

    layers.clear();
    ASSERT_NE(install(wholeStack, 0xB), nullptr);
    const size_t bothLayers = solidVoxels(composite(2, 1, 3));

    EXPECT_GT(aAlone, 0u) << "layer A baked to nothing";
    EXPECT_LT(aAlone, bothLayers)
        << "the isolated bake composited to as much density as the whole stack did (" << aAlone
        << " voxels either way). Layer B's sphere overlaps this chunk and is larger, so the "
           "two cannot be equal unless the isolated bake captured B as well";
}

// ---------------------------------------------------------------------------
// A layer's bounding box is mostly air, and air is NOT stored: the compositor's
// answer for a page a layer does not hold is "contribute nothing", which is
// exactly what a stored page of air would have contributed. Storing it anyway
// costs ~113 B a chunk over a box that is almost entirely empty.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, PagesTheLayerCannotReachAreNotStored) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(4.0f, { 80.0f, 48.0f, 112.0f }));
    const CsgTree tree = scene.build(band());

    // Bake over a footprint far larger than the sphere, which is what a layer
    // holding several distant primitives produces.
    OfflineVoxelizeRequest request = requestFor(tree, layer);
    request.bounds = boxAround({ 64.0f, 64.0f, 64.0f }, 60.0f);

    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(request, result));

    EXPECT_GT(result.stats.emptyPages, 0u)
        << "no page of a 120 m box around a 4 m sphere was found to be air, so the emptiness "
           "proof is not running and every chunk of every layer's bounding box is being stored";
    EXPECT_LT(result.stats.written[0], result.footprint.box[0].count())
        << "every page in the footprint was written, including the ones provably out of the "
           "sphere's reach";
}

// ---------------------------------------------------------------------------
// THE COARSE CASCADES ARE BAKED FROM THE SAME EXPRESSION AT A LARGER STEP,
// never downsampled from LOD0 -- which is what lets them be produced with
// nothing resident at all.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, TheCoarseCascadesAreBakedFromTheSameExpression) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(20.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());

    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer, SVO_MAX_LODS), result));

    EXPECT_GT(result.stats.written[0], 0u) << "no LOD0 pages";
    EXPECT_GT(result.stats.written[1], 0u)
        << "the LOD1 cascade produced nothing. A voxelized layer with no coarse pages vanishes "
           "the moment the camera is far enough away to be served from one";

    bool sawCoarseSector = false;
    for (const VoxelizedSector& sector : result.sectors) {
        if (sector.lod == 0) continue;
        sawCoarseSector = true;
        EXPECT_NE(sector.occupancy, 0ull)
            << "a coarse container was produced with an empty occupancy mask, which files "
               "every chunk it carries against slots 0..n-1";
    }
    EXPECT_TRUE(sawCoarseSector);
}

// ---------------------------------------------------------------------------
// THE ASYNC WRAPPER.
//
// It has to produce exactly what the synchronous core produces -- the worker's
// only job is to call it on another thread with the context bound. The tree it
// compiles against is a COPY, so the test edits the scene while the bake runs:
// under the old registry-reaching compiler that is a data race on an entt pool.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, TheBackgroundTaskProducesWhatTheSynchronousCoreDoes) {
    bringUp();

    BakeScene scene;
    const uint64_t sphere = scene.addSphere(7.0f, { 80.0f, 48.0f, 112.0f });
    const uint64_t layer  = scene.addLayer(sphere);

    const CsgTree tree = scene.build(band());
    const WorldBounds bounds = tree.influenceBounds(layer);

    OfflineVoxelizeResult reference;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer), reference));

    VoxelizeTask task;
    ASSERT_TRUE(task.start(cuda, &voxelizer, tree, layer, bounds, 1, band()));
    EXPECT_TRUE(task.isRunning());

    // Keep editing the scene the tree came from. The worker holds its own copy;
    // before CsgShapeSnapshot it held a pointer into these very pools and adding
    // components here reallocated them underneath it.
    for (int i = 0; i < 64; ++i) scene.addSphere(1.0f, { float(i), 4.0f, 4.0f });

    OfflineVoxelizeResult fromTask;
    for (int spin = 0; spin < 20000 && !task.poll(fromTask); ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    ASSERT_TRUE(fromTask.ok) << "the background bake did not complete";
    EXPECT_FALSE(task.isRunning());

    ASSERT_EQ(fromTask.sectors.size(), reference.sectors.size());
    for (size_t i = 0; i < fromTask.sectors.size(); ++i) {
        EXPECT_EQ(fromTask.sectors[i].lod,         reference.sectors[i].lod);
        EXPECT_EQ(fromTask.sectors[i].sectorIndex, reference.sectors[i].sectorIndex);
        EXPECT_EQ(fromTask.sectors[i].occupancy,   reference.sectors[i].occupancy);
        EXPECT_EQ(fromTask.sectors[i].container,   reference.sectors[i].container)
            << "sector " << i << " came back with different bytes off the worker thread. The "
               "bake is supposed to be a pure function of the tree and the world";
    }
}

// A cancelled bake commits nothing -- which is the property that makes cancel
// free. Under the old cursor a cancel left a half-populated layer and whatever
// it had already forced through the global arena.
TEST_F(OfflineVoxelizerTest, ACancelledBakeYieldsAResultThatMustNotBeInstalled) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(30.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());
    const WorldBounds bounds = tree.influenceBounds(layer);

    VoxelizeTask task;
    ASSERT_TRUE(task.start(cuda, &voxelizer, tree, layer, bounds, SVO_MAX_LODS, band()));
    task.cancel();

    OfflineVoxelizeResult result;
    for (int spin = 0; spin < 20000 && !task.poll(result); ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    EXPECT_FALSE(result.ok)
        << "a cancelled bake reported success. `ok` is what the editor keys 'install this "
           "layer' off, and half a layer is indistinguishable from a whole one once it is "
           "in a store";

    VoxelLayer layerObject;
    VoxelLayerDesc desc;
    desc.uuid = 0xC;
    desc.minCx = 0; desc.maxCx = kGrid - 1;
    desc.minCy = 0; desc.maxCy = kGrid - 1;
    desc.minCz = 0; desc.maxCz = kGrid - 1;
    ASSERT_TRUE(layerObject.initialize(cuda, desc, kGrid, kGrid, kGrid));

    EXPECT_FALSE(installVoxelize(result, layerObject.store()))
        << "installVoxelize() accepted a result whose `ok` is false";
    EXPECT_EQ(layerObject.store().stats().sectorPuts, 0u);
}

// ---------------------------------------------------------------------------
// DUAL STORAGE MODES
//
// Compressed and Raw are the same bake with a different payload encoding. Every
// structural property -- which cascades, which sectors, which slots, how many
// pages -- must be identical, or the two modes are not comparable and neither
// can be used to exonerate the other.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, BothStorageModesProduceTheSameStructure) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(20.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());

    OfflineVoxelizeRequest request = requestFor(tree, layer, SVO_MAX_LODS);

    request.storage = VoxelStorageMode::Compressed;
    OfflineVoxelizeResult packed;
    ASSERT_TRUE(voxelizer.voxelizeLayer(request, packed));

    request.storage = VoxelStorageMode::Raw;
    OfflineVoxelizeResult raw;
    ASSERT_TRUE(voxelizer.voxelizeLayer(request, raw));

    // The per-cascade census, cascade by cascade. Compared as a whole array
    // rather than summed: a total can agree while two cascades trade pages,
    // which is exactly the failure this pair of modes exists to detect.
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        EXPECT_EQ(packed.stats.written[lod], raw.stats.written[lod])
            << "LOD" << lod << " wrote a different number of pages depending on the codec";
    }
    EXPECT_EQ(packed.stats.emptyPages, raw.stats.emptyPages);
    EXPECT_EQ(packed.stats.sectorsEncoded, raw.stats.sectorsEncoded);
    EXPECT_EQ(packed.sectors.size(), raw.sectors.size());

    // The deep cascades exist at all. Without this the loop above passes on a
    // pair of bakes that both stop at LOD2.
    EXPECT_GT(packed.stats.written[0], 0u);
    uint64_t deepPages = 0;
    for (uint32_t lod = 3; lod < SVO_MAX_LODS; ++lod) deepPages += packed.stats.written[lod];
    EXPECT_GT(deepPages, 0u)
        << "nothing was baked past LOD2 on an " << SVO_MAX_LODS << "-deep chain";

    // Sector for sector: same cascade, same index, same occupancy mask. The mask
    // is the pairing rule between a container's chunks and the pages they decode
    // into, so two modes agreeing on it is what makes their payloads comparable.
    for (size_t i = 0; i < packed.sectors.size() && i < raw.sectors.size(); ++i) {
        EXPECT_EQ(packed.sectors[i].lod, raw.sectors[i].lod) << "sector " << i;
        EXPECT_EQ(packed.sectors[i].sectorIndex, raw.sectors[i].sectorIndex) << "sector " << i;
        EXPECT_EQ(packed.sectors[i].occupancy, raw.sectors[i].occupancy) << "sector " << i;
    }

    // ...and the payloads really did differ, or the modes are not being applied
    // and every assertion above is comparing a bake against itself.
    EXPECT_GT(raw.stats.bytes, packed.stats.bytes)
        << "the raw bake was no larger than the compressed one, so the storage mode on the "
           "request is not reaching the encoder";

    for (const VoxelizedSector& sector : raw.sectors) {
        EXPECT_EQ(compute::streaming::containerFormat(sector.container.data(),
                                                      sector.container.size()),
                  uint32_t(compute::VOXEL_FORMAT_RAW))
            << "a Raw bake produced a container still tagged as codec output";
    }
    for (const VoxelizedSector& sector : packed.sectors) {
        EXPECT_EQ(compute::streaming::containerFormat(sector.container.data(),
                                                      sector.container.size()),
                  uint32_t(compute::VOXEL_FORMAT_CA))
            << "a Compressed bake produced a container tagged raw";
    }
}

// ---------------------------------------------------------------------------
// ...AND THE SAME DENSITY COMES BACK OUT.
//
// The structural test above proves the two modes agree about WHICH pages exist.
// This one proves they agree about what is IN them, through the whole read path:
// install the layer, composite the chunk, compare the bytes.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, BothStorageModesDecodeToTheSameDensity) {
    bringUp();

    // Centre of chunk (2,1,3), the same cell the headline test authors in.
    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(7.0f, { 80.0f, 48.0f, 112.0f }));
    const CsgTree tree = scene.build(band());

    OfflineVoxelizeRequest request = requestFor(tree, layer);

    auto densityThrough = [&](VoxelStorageMode mode) {
        request.storage = mode;

        OfflineVoxelizeResult result;
        EXPECT_TRUE(voxelizer.voxelizeLayer(request, result));

        // The registry is emptied and the chunk forced out of the arena between
        // the two runs, or the second composite() is a lookup of the first one's
        // page and the comparison is a page against itself.
        layers.clear();
        forceOut(2, 1, 3);
        EXPECT_NE(install(result, 0xD00D), nullptr);
        return composite(2, 1, 3);
    };

    const std::vector<uint8_t> packed = densityThrough(VoxelStorageMode::Compressed);
    const std::vector<uint8_t> raw    = densityThrough(VoxelStorageMode::Raw);

    ASSERT_EQ(packed.size(), size_t(SVO_PAGE_VOXELS));
    ASSERT_EQ(raw.size(), size_t(SVO_PAGE_VOXELS));

    EXPECT_GT(solidVoxels(packed), 0u)
        << "the compressed bake composited to an empty page, so this test compares two "
           "kinds of nothing";

    size_t differing = 0;
    for (size_t i = 0; i < packed.size(); ++i) {
        if (packed[i] != raw[i]) ++differing;
    }
    EXPECT_EQ(differing, 0u)
        << differing << " of " << packed.size() << " voxels differ between the codec and the "
           "raw path. The codec reconstructs the bytes it was handed, so a difference here "
           "is a defect and not a rounding";
}

// ---------------------------------------------------------------------------
// COARSE CASCADES COVER THE CORRECT SCALED VOLUME.
//
// A cascade page is 32 voxels on a side at that cascade's step, and the step
// doubles per level -- so a LOD-n page spans 2^n times a LOD0 page on every
// axis. Everything downstream converts chunk boxes to world boxes through that
// one relation, and a cascade whose span is wrong puts real geometry in the
// wrong cubic kilometre while every count still agrees.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, EachCascadeSpansTwiceThePreviousOne) {
    const SvoWorldConfig cfg = world();

    const float fineStep = voxelizeStep(cfg, 0);
    const float fineSpan = voxelizePageSpan(cfg, 0);

    EXPECT_FLOAT_EQ(fineSpan, fineStep * float(SVO_PAGE_DIM))
        << "a page is not 32 voxels of its own cascade's step";

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const float scale = float(1u << lod);

        EXPECT_FLOAT_EQ(voxelizeStep(cfg, lod), fineStep * scale)
            << "LOD" << lod << " voxel step is not 2^" << lod << " times LOD0";
        EXPECT_FLOAT_EQ(voxelizePageSpan(cfg, lod), fineSpan * scale)
            << "LOD" << lod << " page span is not 2^" << lod << " times LOD0";
    }
}

// ---------------------------------------------------------------------------
// ...AND THE FOOTPRINT'S COARSE BOXES REALLY COVER THE FINE ONE.
//
// The coarse boxes are derived from the CHUNK box by coarseGroupOf(), so the
// question a test can answer is whether that derivation still encloses what it
// came from. A coarse box covering less than the fine one is a layer with a hole
// in its far field: the region is voxelized, the camera backs away, and the
// cascade serving it has no page there.
// ---------------------------------------------------------------------------
TEST_F(OfflineVoxelizerTest, EveryCoarseCascadeEnclosesTheFineFootprint) {
    const SvoWorldConfig cfg = world();

    VoxelizeFootprint footprint;
    const WorldBounds bounds = boxAround({ 64.0f, 64.0f, 64.0f }, 26.0f);
    ASSERT_TRUE(computeVoxelizeFootprint(cfg, SVO_MAX_LODS, bounds, footprint));

    const WorldBounds fine = pageBoxWorldBounds(cfg, 0, footprint.box[0]);

    for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
        const PageBox& box = footprint.box[lod];
        if (box.empty) continue;

        const WorldBounds coarse = pageBoxWorldBounds(cfg, lod, box);

        EXPECT_LE(coarse.min.x, fine.min.x + 1e-3f) << "LOD" << lod << " starts inside LOD0 on X";
        EXPECT_LE(coarse.min.y, fine.min.y + 1e-3f) << "LOD" << lod << " starts inside LOD0 on Y";
        EXPECT_LE(coarse.min.z, fine.min.z + 1e-3f) << "LOD" << lod << " starts inside LOD0 on Z";

        EXPECT_GE(coarse.max.x, fine.max.x - 1e-3f) << "LOD" << lod << " ends inside LOD0 on X";
        EXPECT_GE(coarse.max.y, fine.max.y - 1e-3f) << "LOD" << lod << " ends inside LOD0 on Y";
        EXPECT_GE(coarse.max.z, fine.max.z - 1e-3f) << "LOD" << lod << " ends inside LOD0 on Z";
    }
}
