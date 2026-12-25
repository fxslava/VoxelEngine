#include "support/test_utils.h"
#include "support/sector_collector.h"

#include <string>

#include "compute/streaming/packetContainer.h"
#include "compute/svo/bitstreamArena.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/voxelGenerationSource.h"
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
    SvoWorldConfig shippingWorld() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { -1000.0f, -50.0f, -1000.0f };
        cfg.worldMax = {  1000.0f, 250.0f,  1000.0f };
        cfg.gridX = 128; cfg.gridY = 20; cfg.gridZ = 128;
        return cfg;
    }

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

    int32_t kernelChunkOf(float w, float worldMin, float voxelSizeX) {
        return static_cast<int32_t>(std::floor((w - worldMin) / (voxelSizeX * 32.0f)));
    }

}

class VoxelizeFootprintTest : public ::testing::Test {};

TEST_F(VoxelizeFootprintTest, TheFootprintAgreesWithTheKernelsOwnChunkMapping) {
    const SvoWorldConfig world = shippingWorld();
    const float voxelX = world.getVoxelSizeX();

    ASSERT_NE(world.getVoxelSizeY(), voxelX)
        << "this fixture is supposed to be ANISOTROPIC. With equal voxel sizes the bug this "
           "test exists for cannot be expressed and the assertion below is vacuous";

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

    BitstreamArena       l2;
    CascadeSectorSpace   space;
    SectorBitstreamStore sectors;
    DensityPager         pager;
    VoxelLayerRegistry   layers;
    DensityCompositor    compositor;
    VoxelGenerationSource generation;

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
        SvoWorldConfig cfgWorld = world();
        cfgWorld.coarseReservePages = 0;
        ASSERT_TRUE(svo.initialize(cuda, 8, cfgWorld));
        ASSERT_EQ(svo.unifiedPool()->pageCount(), 8u)
            << "no ceilings remain, so the pool size is the only pressure this test has";
        ASSERT_TRUE(voxelizer.initialize(cuda, &svo));

        BitstreamArenaConfig l2cfg;
        l2cfg.budgetBytes = 32u * 256u * 1024u;
        l2.initialize(l2cfg);

        ASSERT_TRUE(space.initialize(kGrid, kGrid, kGrid));
        ASSERT_TRUE(sectors.initialize(&l2, &space));

        DensityArenaConfig cfg;
        cfg.slotCount = 8;
        ASSERT_TRUE(pager.initialize(cuda, &svo, cfg, &l2));
        pager.setSectorStore(&sectors, &space);

        stream = cuda->getMainStream();

        ASSERT_TRUE(compositor.initialize(cuda, &svo, nullptr, &layers));
        ASSERT_TRUE(generation.initialize(cuda, &svo, nullptr, &compositor));

        VoxelGenerationSource* source = &generation;
        pager.setRegenerator([source](int32_t cx, int32_t cy, int32_t cz,
                                      uint32_t pageIndex, CUstream s) {
            return source->generate(cx, cy, cz, pageIndex, s);
        });
    }

    void TearDown() override {
        pager.setRegenerator(nullptr);
        generation.destroy();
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
                                  test_utils::SectorCollector& into,
                                  uint32_t maxLod = 1) const {
        OfflineVoxelizeRequest request;
        request.tree       = &tree;
        request.sink       = into.sink();
        request.layerUuid  = layerUuid;
        request.bounds     = tree.influenceBounds(layerUuid);
        request.maxLod     = maxLod;
        request.bandMetres = band();
        return request;
    }

    VoxelLayer* install(const OfflineVoxelizeResult& result,
                        const test_utils::SectorCollector& baked, uint64_t uuid) {
        if (!result.ok) return nullptr;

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
        if (!baked.replayInto(owned->store())) return nullptr;

        return layers.add(std::move(owned));
    }

    VoxelLayer* bakeInto(const CsgTree& tree, uint64_t layerUuid, uint64_t uuid,
                         uint32_t maxLod = 1) {
        auto owned = std::make_unique<VoxelLayer>();

        VoxelizeFootprint footprint;
        if (!computeVoxelizeFootprint(world(), maxLod, tree.influenceBounds(layerUuid),
                                      footprint)) {
            return nullptr;
        }

        const PageBox& fine = footprint.box[0];
        if (fine.empty) return nullptr;

        VoxelLayerDesc desc;
        desc.uuid  = uuid;
        desc.name  = "Streamed";
        desc.minCx = fine.minX; desc.maxCx = fine.maxX;
        desc.minCy = fine.minY; desc.maxCy = fine.maxY;
        desc.minCz = fine.minZ; desc.maxCz = fine.maxZ;

        if (!owned->initialize(cuda, desc, kGrid, kGrid, kGrid)) return nullptr;

        OfflineVoxelizeRequest request;
        request.tree       = &tree;
        request.sink       = sectorStoreSink(owned->store());
        request.layerUuid  = layerUuid;
        request.bounds     = tree.influenceBounds(layerUuid);
        request.maxLod     = maxLod;
        request.bandMetres = band();

        OfflineVoxelizeResult result;
        if (!voxelizer.voxelizeLayer(request, result)) return nullptr;

        return layers.add(std::move(owned));
    }

    std::vector<uint8_t> composite(uint32_t cx, uint32_t cy, uint32_t cz) {
        uint32_t page = UINT32_MAX;
        const ResidencyStatus st = pager.makeResident(int32_t(cx), int32_t(cy), int32_t(cz),
                                                      page, stream);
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

    static std::vector<uint8_t> containerFor(const test_utils::SectorCollector& baked,
                                             const SectorSpace& cascade, uint32_t macro) {
        const uint32_t sector = cascade.sectorOf(macro);
        if (const test_utils::CollectedSector* found = baked.find(0, sector)) {
            return found->container;
        }
        return {};
    }
};

TEST_F(OfflineVoxelizerTest, ABakedSphereCompositesBackIntoTheChunkItWasAuthoredIn) {
    bringUp();

    BakeScene scene;
    const uint64_t sphere = scene.addSphere(6.0f, { 80.0f, 48.0f, 112.0f });
    const uint64_t layer  = scene.addLayer(sphere);

    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector baked;
    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer, baked), result))
        << "the bake refused or lost a sector";

    EXPECT_EQ(result.stats.encodeFailures, 0u);
    EXPECT_GT(result.stats.written[0], 0u) << "nothing was written at LOD0";
    ASSERT_NE(install(result, baked, 0xBA4ED), nullptr);

    const std::vector<uint8_t> home = composite(2, 1, 3);
    ASSERT_EQ(home.size(), size_t(SVO_PAGE_VOXELS));
    EXPECT_GT(solidVoxels(home), 0u)
        << "the chunk the sphere is centred in composited to air. Its density was evaluated "
           "and encoded -- so either the footprint named a different chunk, or the slot the "
           "container was filed under names one";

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

TEST_F(OfflineVoxelizerTest, ACompositedBakeEqualsTheFieldItWasBakedFrom) {
    bringUp();

    BakeScene scene;
    const uint64_t solid = scene.addSphere(30.0f, { 64.0f, 64.0f, 64.0f });
    const uint64_t hole  = scene.addSphere(12.0f, { 64.0f, 64.0f, 64.0f });
    const uint64_t carve = scene.addOperator(core::VoxelBlendMode::SmoothSubtract, 2.0f,
                                             solid, hole);
    const uint64_t layer = scene.addLayer(carve);

    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector baked;
    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer, baked), result));
    ASSERT_GT(result.stats.written[0], 0u);

    CsgEvaluator direct;
    ASSERT_TRUE(direct.initialize(cuda, &svo));
    direct.adoptTree(tree);

    const PageBox& fine = result.footprint.box[0];
    ASSERT_FALSE(fine.empty);

    ASSERT_NE(install(result, baked, 0xEE), nullptr);

    size_t compared = 0, mismatched = 0, firstBadChunk = SIZE_MAX;

    for (uint32_t cy = fine.minY; cy <= fine.maxY; ++cy) {
        for (uint32_t cz = fine.minZ; cz <= fine.maxZ; ++cz) {
            for (uint32_t cx = fine.minX; cx <= fine.maxX; ++cx) {
                const std::vector<uint8_t> viaLayer = composite(cx, cy, cz);
                ASSERT_EQ(viaLayer.size(), size_t(SVO_PAGE_VOXELS));

                std::vector<uint8_t> viaCsg(SVO_PAGE_VOXELS, 0);
                {
                    uint32_t scratchPage = UINT32_MAX;
                    const ResidencyStatus st =
                        pager.makeResident(int32_t(cx), int32_t(cy), int32_t(cz), scratchPage,
                                           stream);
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

TEST_F(OfflineVoxelizerTest, ABakeLeavesTheGlobalArenaUntouched) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(10.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());

    const DensityPagerStats before = pager.stats();

    test_utils::SectorCollector baked;
    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer, baked, SVO_MAX_LODS), result));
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

TEST_F(OfflineVoxelizerTest, ABakeCapturesOneLayerAndNotTheStackAroundIt) {
    bringUp();

    BakeScene scene;
    const uint64_t layerA = scene.addLayer(scene.addSphere(6.0f, { 80.0f, 48.0f, 112.0f }),
                                           core::VoxelBlendMode::Union, 0);
    const uint64_t layerB = scene.addLayer(scene.addSphere(9.0f, { 88.0f, 48.0f, 112.0f }),
                                           core::VoxelBlendMode::Union, 1);
    ASSERT_NE(layerA, layerB);

    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector bakedA;
    OfflineVoxelizeResult onlyA;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layerA, bakedA), onlyA));

    test_utils::SectorCollector bakedStack;
    OfflineVoxelizeResult wholeStack;
    OfflineVoxelizeRequest stackRequest = requestFor(tree, layerA, bakedStack);
    stackRequest.layerUuid = 0;
    ASSERT_TRUE(voxelizer.voxelizeLayer(stackRequest, wholeStack));

    const SectorSpace* cascade = space.cascade(0);
    ASSERT_NE(cascade, nullptr);

    const std::vector<uint8_t> aBytes     = containerFor(bakedA,     *cascade, macroOf(2, 1, 3));
    const std::vector<uint8_t> stackBytes = containerFor(bakedStack, *cascade, macroOf(2, 1, 3));
    ASSERT_FALSE(aBytes.empty())     << "the isolated bake stored nothing for chunk (2,1,3)";
    ASSERT_FALSE(stackBytes.empty()) << "the whole-stack bake stored nothing for chunk (2,1,3)";

    EXPECT_NE(aBytes, stackBytes)
        << "baking layer A produced the same container as baking the whole stack, so the bake "
           "is capturing the composite rather than the layer. A baked layer carries its "
           "ancestor's blend mode and is composited on top of everything again -- so this is "
           "silent duplication under Union and data loss under Subtract";

    ASSERT_NE(install(onlyA, bakedA, 0xA), nullptr);
    const size_t aAlone = solidVoxels(composite(2, 1, 3));

    forceOut(2, 1, 3);
    ASSERT_FALSE(pager.arena().isResident(macroOf(2, 1, 3)))
        << "the chunk would not leave the arena, so the second composite below would be the "
           "first one's page and this test would compare a value against itself";

    layers.clear();
    ASSERT_NE(install(wholeStack, bakedStack, 0xB), nullptr);
    const size_t bothLayers = solidVoxels(composite(2, 1, 3));

    EXPECT_GT(aAlone, 0u) << "layer A baked to nothing";
    EXPECT_LT(aAlone, bothLayers)
        << "the isolated bake composited to as much density as the whole stack did (" << aAlone
        << " voxels either way). Layer B's sphere overlaps this chunk and is larger, so the "
           "two cannot be equal unless the isolated bake captured B as well";
}

TEST_F(OfflineVoxelizerTest, PagesTheLayerCannotReachAreNotStored) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(4.0f, { 80.0f, 48.0f, 112.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector baked;
    OfflineVoxelizeRequest request = requestFor(tree, layer, baked);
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

TEST_F(OfflineVoxelizerTest, TheCoarseCascadesAreBakedFromTheSameExpression) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(20.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector baked;
    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer, baked, SVO_MAX_LODS), result));

    EXPECT_GT(result.stats.written[0], 0u) << "no LOD0 pages";
    EXPECT_GT(result.stats.written[1], 0u)
        << "the LOD1 cascade produced nothing. A voxelized layer with no coarse pages vanishes "
           "the moment the camera is far enough away to be served from one";

    bool sawCoarseSector = false;
    for (const test_utils::CollectedSector& sector : baked.sectors()) {
        if (sector.lod == 0) continue;
        sawCoarseSector = true;
        EXPECT_NE(sector.occupancy, 0ull)
            << "a coarse container was produced with an empty occupancy mask, which files "
               "every chunk it carries against slots 0..n-1";
    }
    EXPECT_TRUE(sawCoarseSector);
}

TEST_F(OfflineVoxelizerTest, TheBackgroundTaskProducesWhatTheSynchronousCoreDoes) {
    bringUp();

    BakeScene scene;
    const uint64_t sphere = scene.addSphere(7.0f, { 80.0f, 48.0f, 112.0f });
    const uint64_t layer  = scene.addLayer(sphere);

    const CsgTree tree = scene.build(band());
    const WorldBounds bounds = tree.influenceBounds(layer);

    test_utils::SectorCollector direct;
    OfflineVoxelizeResult reference;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer, direct), reference));

    test_utils::SectorCollector streamed;

    VoxelizeTaskDesc desc;
    desc.layerUuid  = layer;
    desc.bounds     = bounds;
    desc.maxLod     = 1;
    desc.bandMetres = band();
    desc.sink       = streamed.sink();

    VoxelizeTask task;
    ASSERT_TRUE(task.start(cuda, &voxelizer, tree, desc));
    EXPECT_TRUE(task.isRunning());

    for (int i = 0; i < 64; ++i) scene.addSphere(1.0f, { float(i), 4.0f, 4.0f });

    OfflineVoxelizeResult fromTask;
    for (int spin = 0; spin < 20000 && !task.poll(fromTask); ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    ASSERT_TRUE(fromTask.ok) << "the background bake did not complete";
    EXPECT_FALSE(task.isRunning());

    EXPECT_EQ(task.progress().state(), core::AsyncProgress::State::Succeeded)
        << "the task left its progress unsettled, so a UI bound to it would spin forever";
    EXPECT_FLOAT_EQ(task.fraction(), 1.0f);

    ASSERT_EQ(streamed.size(), direct.size())
        << "the worker streamed a different number of sectors than the synchronous core";
    for (size_t i = 0; i < streamed.size(); ++i) {
        EXPECT_EQ(streamed.sectors()[i].lod,         direct.sectors()[i].lod);
        EXPECT_EQ(streamed.sectors()[i].sectorIndex, direct.sectors()[i].sectorIndex);
        EXPECT_EQ(streamed.sectors()[i].occupancy,   direct.sectors()[i].occupancy);
        EXPECT_EQ(streamed.sectors()[i].container,   direct.sectors()[i].container)
            << "sector " << i << " came back with different bytes off the worker thread. The "
               "bake is supposed to be a pure function of the tree and the world";
    }
}

TEST_F(OfflineVoxelizerTest, PrivateSidecarCanPublishWhileTheCameraRequestsAnotherChunk) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(7.0f, {80.0f, 48.0f, 112.0f}));
    const CsgTree tree = scene.build(band());
    for (auto mode : {VoxelStorageMode::Raw, VoxelStorageMode::Compressed}) {
        test_utils::SectorCollector reference;
        auto request = requestFor(tree, layer, reference, SVO_MAX_LODS);
        request.storage = mode;
        OfflineVoxelizeResult expected;
        ASSERT_TRUE(voxelizer.voxelizeLayer(request, expected));

        VoxelLayerDesc desc;
        desc.uuid = 0xF123;
        desc.storage = mode;
        const auto& box = expected.footprint.box[0];
        desc.minCx = box.minX; desc.minCy = box.minY; desc.minCz = box.minZ;
        desc.maxCx = box.maxX; desc.maxCy = box.maxY; desc.maxCz = box.maxZ;
        auto target = std::make_unique<VoxelLayer>();
        ASSERT_TRUE(target->initialize(cuda, desc, kGrid, kGrid, kGrid,
                                       VoxelLayer::fileBackedPoolConfig()));

        VoxelizeTaskDesc work;
        work.bounds = tree.influenceBounds(layer);
        work.layerUuid = layer;
        work.storage = mode;
        work.bandMetres = band();
        work.fileLayer = target.get();
        VoxelizeTask task;
        ASSERT_TRUE(task.start(cuda, &voxelizer, tree, work));

        uint32_t page = UINT32_MAX;
        pager.makeResident(0, 0, 0, page, stream);
        ASSERT_NE(page, UINT32_MAX);
        OfflineVoxelizeResult actual;
        for (int spin = 0; spin < 20000 && !task.poll(actual); ++spin)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ASSERT_TRUE(actual.ok);
        ASSERT_TRUE(target->isFileBacked());
        EXPECT_EQ(target->hostBytes(), 0u);
        EXPECT_FALSE(target->cache().isReady());
        EXPECT_EQ(target->cache().vramBytes(), 0u);
        EXPECT_EQ(target->stats().totalChunks, expected.stats.totalWritten());
        EXPECT_EQ(target->stats().storedBytes, expected.stats.bytes);
        EXPECT_EQ(target->file().entries().size(), reference.size());
        for (const auto& sector : reference.sectors()) {
            std::vector<uint8_t> bytes;
            ASSERT_TRUE(target->file().readSector(sector.lod, sector.sectorIndex, bytes));
            EXPECT_EQ(bytes, sector.container);
        }

        auto* published = layers.add(std::move(target));
        ASSERT_TRUE(published);
        EXPECT_EQ(published->cache().stats().decodes, 0u);
        EXPECT_EQ(published->cache().vramBytes(), 0u);
        for (uint32_t i = 0; i < kGrid * kGrid * kGrid; ++i)
            EXPECT_EQ(pager.arena().isResident(i), i == 0);
        ASSERT_FALSE(layers.requestLayersFor(2, 1, 3, macroOf(2, 1, 3)));
        EXPECT_EQ(published->cache().vramBytes(), 0u);
        for (int spin = 0; spin < 5000 && !layers.requestLayersFor(2, 1, 3, macroOf(2, 1, 3)); ++spin)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        EXPECT_TRUE(layers.requestLayersFor(2, 1, 3, macroOf(2, 1, 3)));
        EXPECT_GT(published->cache().vramBytes(), 0u);
        EXPECT_FALSE(pager.arena().isResident(macroOf(2, 1, 3)));
        const auto beforeClear = layers.generation();
        layers.clear();
        EXPECT_GT(layers.generation(), beforeClear);
    }
}

TEST_F(OfflineVoxelizerTest, ABakeWithNoSinkIsRefusedRatherThanRunAndDropped) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(6.0f, { 80.0f, 48.0f, 112.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector unused;
    OfflineVoxelizeRequest request = requestFor(tree, layer, unused);
    request.sink = nullptr;

    OfflineVoxelizeResult result;
    EXPECT_FALSE(voxelizer.voxelizeLayer(request, result))
        << "the bake ran with nowhere to put what it encoded. There is no accumulator behind "
           "it any more, so every sector would have been evaluated on the GPU, encoded, and "
           "then dropped";
    EXPECT_EQ(result.stats.sectorsEncoded, 0u);

    const WorldBounds bounds = tree.influenceBounds(layer);

    VoxelizeTaskDesc desc;
    desc.layerUuid  = layer;
    desc.bounds     = bounds;
    desc.bandMetres = band();

    VoxelizeTask task;
    EXPECT_FALSE(task.start(cuda, &voxelizer, tree, desc))
        << "the task started a bake with no sink";
    EXPECT_FALSE(task.isRunning());
}

TEST_F(OfflineVoxelizerTest, ASinkThatRefusesStopsTheBakeInsteadOfLeavingAHole) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(20.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector partial;

    OfflineVoxelizeRequest request = requestFor(tree, layer, partial, SVO_MAX_LODS);
    request.sink = partial.refusingSink(1);

    OfflineVoxelizeResult result;
    EXPECT_FALSE(voxelizer.voxelizeLayer(request, result))
        << "a bake whose store stopped accepting sectors reported success; the layer it was "
           "streaming into is missing everything after the refusal";
    EXPECT_FALSE(result.ok);
    EXPECT_GT(result.stats.sinkRejections, 0u);

    EXPECT_EQ(partial.size(), 1u)
        << "the bake kept encoding after its destination refused a sector, so it burned the "
           "GPU producing density that had nowhere to go";
}

TEST_F(OfflineVoxelizerTest, TheBakeStreamsIntoItsLayerWithoutAnAccumulator) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(7.0f, { 80.0f, 48.0f, 112.0f }));
    const CsgTree tree = scene.build(band());

    VoxelLayer* streamed = bakeInto(tree, layer, 0x57EA);
    ASSERT_NE(streamed, nullptr);

    EXPECT_GT(streamed->store().stats().sectorPuts, 0u)
        << "the bake finished and its layer holds no sector, so nothing was streamed";

    const std::vector<uint8_t> home = composite(2, 1, 3);
    ASSERT_EQ(home.size(), size_t(SVO_PAGE_VOXELS));
    EXPECT_GT(solidVoxels(home), 0u)
        << "a layer filled straight from the sink composites to nothing";
}

TEST_F(OfflineVoxelizerTest, ACancelledBakeLeavesAPartlyFilledLayerThatMustBeDropped) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(30.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());
    const WorldBounds bounds = tree.influenceBounds(layer);

    VoxelLayer layerObject;
    VoxelLayerDesc desc;
    desc.uuid = 0xC;
    desc.minCx = 0; desc.maxCx = kGrid - 1;
    desc.minCy = 0; desc.maxCy = kGrid - 1;
    desc.minCz = 0; desc.maxCz = kGrid - 1;
    ASSERT_TRUE(layerObject.initialize(cuda, desc, kGrid, kGrid, kGrid));

    VoxelizeTaskDesc taskDesc;
    taskDesc.layerUuid  = layer;
    taskDesc.bounds     = bounds;
    taskDesc.maxLod     = SVO_MAX_LODS;
    taskDesc.bandMetres = band();
    taskDesc.sink       = sectorStoreSink(layerObject.store());

    VoxelizeTask task;
    ASSERT_TRUE(task.start(cuda, &voxelizer, tree, taskDesc));
    task.cancel();

    OfflineVoxelizeResult result;
    for (int spin = 0; spin < 20000 && !task.poll(result); ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    EXPECT_FALSE(result.ok)
        << "a cancelled bake reported success. `ok` is what the editor keys 'publish this "
           "layer' off, and half a layer is indistinguishable from a whole one once it is "
           "in the registry";

    EXPECT_EQ(task.progress().state(), core::AsyncProgress::State::Failed)
        << "a cancelled bake settled its progress as a success, so the overlay would report a "
           "layer that does not exist";

    EXPECT_FALSE(install(result, test_utils::SectorCollector{}, 0xC))
        << "a result whose `ok` is false was published anyway";
}

TEST_F(OfflineVoxelizerTest, ProgressIsReportedOncePerCascadeAndNeverGoesBackwards) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(20.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());

    core::AsyncProgress progress;
    progress.begin("Preparing the bake");

    VoxelizeControl control;
    control.progress = &progress;

    std::vector<std::string> labels;
    float lowest = 0.0f;
    bool  wentBackwards = false;

    test_utils::SectorCollector baked;
    OfflineVoxelizeRequest request = requestFor(tree, layer, baked, SVO_MAX_LODS);

    SectorSink keep = baked.sink();
    request.sink = [&](const VoxelizedSectorView& view) {
        const std::string status = progress.status();
        if (labels.empty() || labels.back() != status) labels.push_back(status);

        const float now = progress.fraction();
        if (now < lowest) wentBackwards = true;
        lowest = now;

        return keep(view);
    };

    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(request, result, &control));

    EXPECT_GT(labels.size(), 1u)
        << "every sector of an 11-cascade bake was reported under one label, so the bar sits "
           "still through the cascade that owns most of the work and then jumps";

    EXPECT_FALSE(wentBackwards)
        << "the reported fraction fell during the bake, so the phases overlap";

    for (const std::string& label : labels) {
        EXPECT_NE(label.find("Cascade"), std::string::npos)
            << "a phase was reported as '" << label << "', which names no cascade";
    }

    EXPECT_FLOAT_EQ(progress.fraction(), 1.0f)
        << "the bake reserved no phases, so it should have driven the bar to full";
}

TEST_F(OfflineVoxelizerTest, AReservedPhaseLeavesRoomForTheCallerToPublish) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(12.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());

    core::AsyncProgress progress;
    progress.begin("Preparing the bake");

    VoxelizeControl control;
    control.progress       = &progress;
    control.reservedPhases = 1;

    test_utils::SectorCollector baked;
    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer, baked, SVO_MAX_LODS), result,
                                        &control));

    EXPECT_LT(progress.fraction(), 1.0f)
        << "the bake drove the bar to full while a phase was reserved for publishing, so the "
           "editor's stamp would have nowhere to report and the overlay would sit at 100% "
           "through it";
    EXPECT_GT(progress.fraction(), 0.5f)
        << "the reserved phase swallowed most of the bar";
}

TEST_F(OfflineVoxelizerTest, BothStorageModesProduceTheSameStructure) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(20.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector packedSectors;
    test_utils::SectorCollector rawSectors;

    OfflineVoxelizeRequest request = requestFor(tree, layer, packedSectors, SVO_MAX_LODS);

    request.storage = VoxelStorageMode::Compressed;
    OfflineVoxelizeResult packed;
    ASSERT_TRUE(voxelizer.voxelizeLayer(request, packed));

    request.storage = VoxelStorageMode::Raw;
    request.sink    = rawSectors.sink();
    OfflineVoxelizeResult raw;
    ASSERT_TRUE(voxelizer.voxelizeLayer(request, raw));

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        EXPECT_EQ(packed.stats.written[lod], raw.stats.written[lod])
            << "LOD" << lod << " wrote a different number of pages depending on the codec";
    }
    EXPECT_EQ(packed.stats.emptyPages, raw.stats.emptyPages);
    EXPECT_EQ(packed.stats.sectorsEncoded, raw.stats.sectorsEncoded);
    EXPECT_EQ(packedSectors.size(), rawSectors.size());

    EXPECT_GT(packed.stats.written[0], 0u);
    uint64_t deepPages = 0;
    for (uint32_t lod = 3; lod < SVO_MAX_LODS; ++lod) deepPages += packed.stats.written[lod];
    EXPECT_GT(deepPages, 0u)
        << "nothing was baked past LOD2 on an " << SVO_MAX_LODS << "-deep chain";

    for (size_t i = 0; i < packedSectors.size() && i < rawSectors.size(); ++i) {
        EXPECT_EQ(packedSectors.sectors()[i].lod, rawSectors.sectors()[i].lod) << "sector " << i;
        EXPECT_EQ(packedSectors.sectors()[i].sectorIndex, rawSectors.sectors()[i].sectorIndex)
            << "sector " << i;
        EXPECT_EQ(packedSectors.sectors()[i].occupancy, rawSectors.sectors()[i].occupancy)
            << "sector " << i;
    }

    EXPECT_GT(raw.stats.bytes, packed.stats.bytes)
        << "the raw bake was no larger than the compressed one, so the storage mode on the "
           "request is not reaching the encoder";

    for (const test_utils::CollectedSector& sector : rawSectors.sectors()) {
        EXPECT_EQ(compute::streaming::containerFormat(sector.container.data(),
                                                      sector.container.size()),
                  uint32_t(compute::VOXEL_FORMAT_RAW))
            << "a Raw bake produced a container still tagged as codec output";
    }
    for (const test_utils::CollectedSector& sector : packedSectors.sectors()) {
        EXPECT_EQ(compute::streaming::containerFormat(sector.container.data(),
                                                      sector.container.size()),
                  uint32_t(compute::VOXEL_FORMAT_CA))
            << "a Compressed bake produced a container tagged raw";
    }
}

TEST_F(OfflineVoxelizerTest, BothStorageModesDecodeToTheSameDensity) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(7.0f, { 80.0f, 48.0f, 112.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector baked;
    OfflineVoxelizeRequest request = requestFor(tree, layer, baked);

    auto densityThrough = [&](VoxelStorageMode mode) {
        request.storage = mode;

        baked.clear();

        OfflineVoxelizeResult result;
        EXPECT_TRUE(voxelizer.voxelizeLayer(request, result));

        layers.clear();
        forceOut(2, 1, 3);
        EXPECT_NE(install(result, baked, 0xD00D), nullptr);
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

TEST_F(OfflineVoxelizerTest, TheCompressionFlagDecidesAnInheritedBake) {
    bringUp();

    BakeScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(12.0f, { 64.0f, 64.0f, 64.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector packedSectors;
    test_utils::SectorCollector rawSectors;

    OfflineVoxelizeRequest request = requestFor(tree, layer, packedSectors, 2);
    request.storage = VoxelStorageMode::Inherit;

    EXPECT_TRUE(voxelizer.compressionEnabled())
        << "the voxelizer came up with compression off; every default bake would be raw";

    OfflineVoxelizeResult packed;
    ASSERT_TRUE(voxelizer.voxelizeLayer(request, packed));
    EXPECT_EQ(packed.storage, VoxelStorageMode::Compressed)
        << "an inherited request did not pick up the voxelizer's configured mode";

    voxelizer.setCompressionEnabled(false);
    EXPECT_EQ(voxelizer.resolveStorage(VoxelStorageMode::Inherit), VoxelStorageMode::Raw);

    request.sink = rawSectors.sink();

    OfflineVoxelizeResult raw;
    ASSERT_TRUE(voxelizer.voxelizeLayer(request, raw));
    EXPECT_EQ(raw.storage, VoxelStorageMode::Raw)
        << "enableCompression = false did not reach the encoder. The flag would read as wired "
           "up in the editor and change nothing about what is stored";

    for (const test_utils::CollectedSector& sector : rawSectors.sectors()) {
        EXPECT_EQ(compute::streaming::containerFormat(sector.container.data(),
                                                      sector.container.size()),
                  uint32_t(compute::VOXEL_FORMAT_RAW));
    }

    EXPECT_GT(raw.stats.bytes, packed.stats.bytes);

    voxelizer.setCompressionEnabled(true);
    EXPECT_EQ(voxelizer.resolveStorage(VoxelStorageMode::Raw), VoxelStorageMode::Raw)
        << "an explicit Raw request was overridden by the configured default; the per-request "
           "mode has to win or a diagnostic bake cannot be asked for";
    EXPECT_EQ(voxelizer.resolveStorage(VoxelStorageMode::Compressed),
              VoxelStorageMode::Compressed);
}

TEST_F(OfflineVoxelizerTest, TheRawEstimateIsTheDenseSizeAndNotTheCodecs) {
    VoxelizeFootprint footprint;
    ASSERT_TRUE(computeVoxelizeFootprint(world(), 1,
                                         WorldBounds{ { 40.0f, 40.0f, 40.0f },
                                                      { 90.0f, 90.0f, 90.0f } },
                                         footprint));

    const uint64_t pages = footprint.totalPages();
    ASSERT_GT(pages, 0u);

    const uint64_t packed = estimateVoxelizeBytes(footprint, VoxelStorageMode::Compressed);
    const uint64_t raw    = estimateVoxelizeBytes(footprint, VoxelStorageMode::Raw);

    EXPECT_EQ(packed, estimateVoxelizeBytes(footprint))
        << "the compressed estimate drifted from the one-argument form the confirm dialog used "
           "to call";

    EXPECT_GE(raw, pages * uint64_t(SVO_PAGE_VOXELS))
        << "the raw estimate is under one dense byte per voxel, so the dialog would understate "
           "an uncompressed bake";
}

// A coarse cascade's query box is 2^lod times as wide as a chunk's, so it captures 2^lod
// times as many primitives. Past about LOD4 on a field of them the compile stopped fitting
// kCsgMaxLeaves -- and an overflow reports itself as `isBaseOnly`, which the bake read as
// "this page is empty" and skipped. The measured result on a 128-chunk world of 841 unioned
// spheres was a .voxel complete at LOD0-LOD3, holding 9 of 64 pages at LOD4, and empty
// above: the entire far field absent from the bake, with nothing in the log to say so.
TEST_F(OfflineVoxelizerTest, ACascadeTooFullForOneProgramIsSplitRatherThanSkipped) {
    bringUp();

    BakeScene scene;

    // A lattice dense enough that the whole-world box at the coarse cascades overflows
    // while every individual chunk still compiles in one program.
    std::vector<uint64_t> level;
    for (uint32_t x = 0; x < 4; ++x) {
        for (uint32_t y = 0; y < 4; ++y) {
            for (uint32_t z = 0; z < 4; ++z) {
                level.push_back(scene.addSphere(8.0f, { 16.0f + x * 32.0f,
                                                        16.0f + y * 32.0f,
                                                        16.0f + z * 32.0f }));
            }
        }
    }
    ASSERT_GT(level.size(), kCsgMaxLeaves);

    while (level.size() > 1) {
        std::vector<uint64_t> next;
        for (size_t i = 0; i < level.size(); i += 2) {
            if (i + 1 >= level.size()) { next.push_back(level[i]); continue; }
            next.push_back(scene.addOperator(core::VoxelBlendMode::Union, 0.0f,
                                             level[i], level[i + 1]));
        }
        level = next;
    }

    const uint64_t layer = scene.addLayer(level.front());
    const CsgTree tree = scene.build(band());

    // The premise: the coarsest box really is too full for one program.
    const CsgProgramBuild whole = compileCsgProgram(
        tree, csgCoarseQueryBounds(world(), 0, 0, 0, 2), layer);
    ASSERT_TRUE(whole.overflowed) << "the fixture does not overflow, so it proves nothing";

    // Three cascades is as deep as this 4x4x4 world goes before a coarse page spans many
    // times the whole world and every primitive in it lands inside one voxel -- a shape no
    // spatial split can separate, and not the case under test.
    test_utils::SectorCollector baked;
    OfflineVoxelizeResult result;
    ASSERT_TRUE(voxelizer.voxelizeLayer(requestFor(tree, layer, baked, 3), result));

    EXPECT_GT(result.stats.overflowPages, 0u)
        << "the bake did not notice it was over budget anywhere";

    EXPECT_EQ(result.stats.truncatedPieces, 0u)
        << "the split ran out of subdivisions before it fit, so this density is approximate";

    for (uint32_t lod = 0; lod < 3; ++lod) {
        EXPECT_GT(result.stats.written[lod], 0u)
            << "LOD" << lod << " wrote nothing. A cascade absent from the .voxel is a cascade "
               "that comes back as air, and the ones above it with it";
    }
}

#include "compute/svo/autonomousBrushManager.h"
#include "compute/svo/coarsePager.h"
#include "compute/svo/globalPageManager.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/terrainAuthoring.h"
#include "support/terrain_brush_reference.h"
#include "compute/svo/vistaManager.h"
#include "compute/svo/voxelizer.h"
#include "core/pageIdFeedback.h"
#include <fstream>
#include <future>
#include <tuple>

namespace {
struct NativeCameraLane {
    SvoManager svo;
    GlobalPageManager pages;
    DensityPager fine;
    CoarsePager coarse;
    VistaManager vista;
    Voxelizer vox;
    RockModifierSystem rocks;
    VoxelLayerRegistry layers;
    std::vector<PageOperation> ops;
    std::vector<ResidentPage> residents;
    CUstream stream{};

    void init(CudaManager* gpu, const SvoWorldConfig& world,
              BakeScene& scene, VoxelDataProvider* source) {
        stream=gpu->getMainStream();
        ASSERT_TRUE(svo.initialize(gpu,256,world));
        ASSERT_TRUE(pages.initialize(&svo,svo.unifiedPool()));
        fine.setPageManager(&pages);
        coarse.setPageManager(&pages);
        ASSERT_TRUE(fine.initialize(gpu,&svo));
        ASSERT_TRUE(coarse.initialize(gpu,&svo));
        ASSERT_TRUE(vox.initialize(gpu,&svo,256));
        ASSERT_TRUE(rocks.initialize(gpu,&svo,&vox));
        ASSERT_TRUE(vista.initialize(world));
        vista.setProvider(source);
        fine.setProvider(source);
        coarse.setProvider(source);
        fine.setLayerRegistry(&layers);
        coarse.setLayerRegistry(&layers);
        CsgTreeContext ctx;
        ctx.bandMetres=2;
        rocks.setCsgTree(scene.registry,ctx);
        coarse.setCsgTree(scene.registry,ctx);
        fine.setRegenerator([this](int x,int y,int z,unsigned page,CUstream s){
            return rocks.regenerateChunk(x,y,z,page,s,false);
        });
    }

    ~NativeCameraLane() {
        cuStreamSynchronize(stream);
        layers.clear();
        rocks.destroy();
        vox.destroy();
        fine.destroy();
        coarse.destroy();
        pages.destroy();
        svo.destroy();
    }

    void step(int x, TerrainStore* store) {
        fine.update(stream);
        const float eye=float(x*32+16);
        vista.setOccupancy([eye](const WorldBounds& b){return b.min.x<=eye && eye<b.max.x;});
        vista.update(eye,16,16);
        ASSERT_EQ(vista.needed().size(),1u);
        const auto key=vista.needed().front().key;
        ASSERT_EQ(key,makePageKey(x,0,0,0));
        for(unsigned l=0;l<SVO_MAX_LODS;++l)
            ASSERT_GT(vista.boxOf(l).lo[0],int(8+(1u<<l)));

        ops.clear();
        std::vector<PageOperation> batch;
        for(unsigned round=0; round<SVO_MAX_LODS; ++round) {
            pages.planResidency({key},24,batch);
            for(const auto& op:batch) {
                ops.push_back(op);
                const auto lod=pageKeyLod(op.addKey);
                ASSERT_LT(lod,SVO_MAX_LODS);
                ASSERT_EQ(op.addKey,makePageKey(x>>lod,0,0,lod));
                ASSERT_TRUE(op.granted);
                if(store) ASSERT_EQ(store->revision({lod,x>>lod,0,0}),0u);
                uint32_t slot=UINT32_MAX;
                if(lod) coarse.makeResident(lod,x>>lod,slot,stream);
                else fine.makeResident(x,0,0,slot,stream,DensityPager::ResidencyPurpose::BoundarySample);
                ASSERT_EQ(slot,op.page);
            }
            if(pages.isResident(key)) break;
        }
        ASSERT_TRUE(pages.isResident(key));
        svo.flipPageTables(stream);
        ASSERT_EQ(cuStreamSynchronize(stream),CUDA_SUCCESS);
        const auto packed=core::packPageId(x,0);
        fine.notePageVisibility(&packed,1);
        ASSERT_TRUE(pages.validate());
        ASSERT_EQ(pages.coordinatorView().brokenMipChains(),0u);
    }

    void compare(NativeCameraLane& other) {
        ASSERT_EQ(ops.size(),other.ops.size());
        for(size_t i=0;i<ops.size();++i) {
            auto a=ops[i],b=other.ops[i];
            ASSERT_EQ(std::tie(a.addKey,a.evictKey,a.page,a.granted,a.evicted),
                      std::tie(b.addKey,b.evictKey,b.page,b.granted,b.evicted));
        }
        pages.coordinatorView().collectResidentPages(residents);
        other.pages.coordinatorView().collectResidentPages(other.residents);
        ASSERT_EQ(residents.size(),other.residents.size());
        for(size_t i=0;i<residents.size();++i) {
            auto a=residents[i],b=other.residents[i];
            ASSERT_EQ(std::tie(a.key,a.pageIndex,a.visibleFrame,a.residentChildren,a.ownerAllowsEviction),
                      std::tie(b.key,b.pageIndex,b.visibleFrame,b.residentChildren,b.ownerAllowsEviction));
        }
        const auto& a=pages.stats();
        const auto& b=other.pages.stats();
        for(unsigned l=0;l<SVO_MAX_LODS;++l)
            ASSERT_EQ(std::tie(a.requests[l],a.grants[l],a.denials[l],a.evictions[l],a.residentPages[l],a.visiblePages[l]),
                      std::tie(b.requests[l],b.grants[l],b.denials[l],b.evictions[l],b.residentPages[l],b.visiblePages[l]));
        ASSERT_EQ(std::tie(a.temperatureUpdates,a.hits,a.orphanRefusals,a.victimRefusals),
                  std::tie(b.temperatureUpdates,b.hits,b.orphanRefusals,b.victimRefusals));
        const auto& u=pages.residencyStats();
        const auto& v=other.pages.residencyStats();
        ASSERT_EQ(std::tie(u.plans,u.requested,u.granted,u.refused,u.fundedFree,u.fundedByEviction,u.candidates),
                  std::tie(v.plans,v.requested,v.granted,v.refused,v.fundedFree,v.fundedByEviction,v.candidates));
        ASSERT_EQ(pages.pinStats().pins,0u);
        ASSERT_EQ(other.pages.pinStats().pins,0u);
        ASSERT_EQ(svo.unifiedPool()->stats().acquires,other.svo.unifiedPool()->stats().acquires);
    }
};
}

class NativeTerrainIsolation : public test_utils::VoxelCodecTestBase {};

TEST_F(NativeTerrainIsolation, PairedVirtualTerrain1537) {
    namespace fs=std::filesystem;
    using Clock=std::chrono::steady_clock;
    struct Temp {
        fs::path dir=fs::temp_directory_path()/("wave4-cuda-"+std::to_string(Clock::now().time_since_epoch().count()));
        ~Temp(){std::error_code ec;fs::remove_all(dir,ec);}
    } temp;
    ASSERT_TRUE(fs::create_directory(temp.dir));
    test_utils::checkTerrainBrushes(temp.dir,cuda);
    auto world=smallWorld(16384,1,1);
    world.coarseReservePages=0;
    VoxelDataProvider edits;
    ASSERT_TRUE(edits.open(temp.dir/"work",12,11) && edits.bindGrid({16384,1,1,0,0,0,1}));
    auto& store=edits.terrain();
    BakeScene camera,scene;
    camera.addLayer(camera.addSphere(9000.f,{401408,9016,16}));
    auto control=std::make_unique<NativeCameraLane>();
    auto treatment=std::make_unique<NativeCameraLane>();
    ASSERT_NO_FATAL_FAILURE(control->init(cuda,world,camera,nullptr));
    ASSERT_NO_FATAL_FAILURE(treatment->init(cuda,world,camera,&edits));
    auto kernel=makeTerrainDispatch(cuda);
    ASSERT_TRUE(kernel);
    AutonomousBrushManager brush;
    ASSERT_TRUE(brush.initialize(cuda,&treatment->svo,&treatment->rocks,&edits));
    brush.setLayerRegistry(&treatment->layers);
    OfflineVoxelizer offline;
    ASSERT_TRUE(offline.initialize(cuda,&treatment->svo));
    auto layer=scene.addLayer(scene.addSphere(5.f,{240.f,16,16}));
    auto tree=scene.build(2);
    VoxelizeTaskDesc req;
    req.bounds=tree.influenceBounds(layer);
    req.layerUuid=layer;
    req.bandMetres=2;
    req.storage=VoxelStorageMode::Raw;
    VoxelizeFootprint footprint;
    ASSERT_TRUE(computeVoxelizeFootprint(world,SVO_MAX_LODS,req.bounds,footprint));
    auto& b=footprint.box[0];
    ASSERT_LE(b.maxX,8u);
    VoxelLayerDesc desc;
    desc.uuid=21;
    desc.storage=req.storage;
    desc.minCx=b.minX; desc.minCy=b.minY; desc.minCz=b.minZ;
    desc.maxCx=b.maxX; desc.maxCy=b.maxY; desc.maxCz=b.maxZ;
    TerrainImport raw;
    raw.width=raw.height=32;
    raw.path=temp.dir/"ramp.r32";
    raw.x=raw.z=0;
    raw.extentX=raw.extentZ=31;
    raw.scale=1;
    std::ofstream out(raw.path,std::ios::binary);
    for(int z=0;z<32;++z) for(int x=0;x<32;++x) {
        float v=8.f+(x+3*z)/256.f;
        out.write(reinterpret_cast<const char*>(&v),4);
    }
    out.close();
    ASSERT_TRUE(out.good());
    auto projected=raw;
    projected.layer=2;
    projected.x=32;
    auto plane=[](float x,float z,float& h){h=12+x*.0625f-z*.03125f;return true;};
    int x=0;
    constexpr unsigned frames=1537;
    unsigned ops[5]{};
    for(unsigned i=0;i<frames;++i) {
        SCOPED_TRACE(i);
        std::unique_ptr<VoxelLayer> target;
        VoxelizeTask task;
        std::future<bool> pending;
        if(i%5==4) {
            target=std::make_unique<VoxelLayer>();
            ASSERT_TRUE(target->initialize(cuda,desc,16384,1,1,VoxelLayer::fileBackedPoolConfig()));
            req.fileLayer=target.get();
            ASSERT_TRUE(task.start(cuda,&offline,tree,req));
        } else {
            auto sample=i%5==3?brush.captureSampler():TerrainSampler{};
            pending=std::async(std::launch::async,[&,sample,i]{
                TerrainProgress p;
                TerrainDab d;
                d.center={16,8,16};
                d.radius=4;
                d.hardness=1;
                switch(i%5) {
                case 0: return importTerrain(store,raw,p);
                case 1: return importTerrain(store,projected,p,plane);
                case 2: return sculptHeight(store,{1,0,{d},kernel},p);
                default:
                    d.center={112,16,16};
                    d.tool=(i/5)&1?TerrainTool::Subtract:TerrainTool::Add;
                    return sculptVoxel(store,{3,10,{d},kernel},sample,p);
                }
            });
        }
        x=12288+int(i*19%512);
        ASSERT_NO_FATAL_FAILURE(control->step(x,nullptr));
        ASSERT_NO_FATAL_FAILURE(treatment->step(x,&store));
        if(target) {
            OfflineVoxelizeResult result;
            auto deadline=Clock::now()+std::chrono::seconds(10);
            while(!task.poll(result)) {
                ASSERT_LT(Clock::now(),deadline);
                std::this_thread::yield();
            }
            ASSERT_TRUE(result.ok && target->isFileBacked());
            ASSERT_EQ(target->cache().vramBytes(),0u);
            treatment->layers.clear();
            ASSERT_TRUE(treatment->layers.add(std::move(target)));
        } else ASSERT_TRUE(pending.get());
        ++ops[i%5];
        ASSERT_NO_FATAL_FAILURE(control->compare(*treatment));
    }
    auto stats=treatment->pages.residencyStats();
    ASSERT_GT(stats.fundedByEviction,0u);
    ASSERT_EQ(treatment->pages.stats().temperatureUpdates,frames);
    ASSERT_EQ(store.generation(),frames-ops[4]);
    ASSERT_EQ(treatment->fine.terrainStats().deviceBytes,0u);
    ASSERT_EQ(treatment->coarse.terrainStats().deviceBytes,0u);
    std::printf("CUDA paired %u frames synthetic visibility imports=%u projections=%u height=%u voxel=%u "
                "offline=%u requests=%llu grants=%llu evictions=%llu temperatures=%llu all deltas=0\n",
                frames,ops[0],ops[1],ops[2],ops[3],ops[4],stats.requested,stats.granted,
                stats.fundedByEviction,treatment->pages.stats().temperatureUpdates);
    auto slot=treatment->pages.pageOf(makePageKey(x,0,0,0));
    raw.x=float(x*32);
    raw.layer=4;
    TerrainProgress p;
    ASSERT_TRUE(importTerrain(store,raw,p));
    ASSERT_NO_FATAL_FAILURE(control->compare(*treatment));
    uint32_t after=UINT32_MAX;
    auto deadline=Clock::now()+std::chrono::seconds(10);
    while(treatment->fine.makeResident(x,0,0,after,treatment->stream,
              DensityPager::ResidencyPurpose::BoundarySample)==ResidencyStatus::Missing) {
        ASSERT_LT(Clock::now(),deadline);
        std::this_thread::yield();
    }
    ASSERT_EQ(cuStreamSynchronize(treatment->stream),CUDA_SUCCESS);
    ASSERT_EQ(after,slot);
    ASSERT_GT(treatment->fine.terrainStats().uploads,0u);
    ASSERT_EQ(treatment->pages.stats().temperatureUpdates,frames);
    ASSERT_EQ(treatment->pages.residencyStats().granted,stats.granted);
    brush.destroy();
    offline.destroy();
}
