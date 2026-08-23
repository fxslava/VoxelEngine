#include "support/test_utils.h"

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/voxelGenerationSource.h"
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
    VoxelGenerationSource generation;

    static uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) {
        return uint32_t(cy) * 4 * 4 + uint32_t(cz) * 4 + uint32_t(cx);
    }

    void bringUp(uint32_t slots = 2) {
        SvoWorldConfig world = tinyWorld();
        world.coarseReservePages = 0;
        ASSERT_TRUE(svo.initialize(cuda, slots, world));
        ASSERT_EQ(svo.unifiedPool()->pageCount(), slots)
            << "no ceilings remain, so the pool size is the only pressure this test has";

        BitstreamArenaConfig l2cfg;
        l2cfg.budgetBytes = 8u * 256u * 1024u;
        l2.initialize(l2cfg);

        ASSERT_TRUE(space.initialize(4, 4, 4));
        ASSERT_TRUE(sectors.initialize(&l2, &space));

        DensityArenaConfig cfg;
        cfg.slotCount = slots;
        cfg.sectorPrefetchPages = 1;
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
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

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

    void forceOut(int32_t cx, int32_t cy, int32_t cz) {
        uint32_t page = UINT32_MAX;
        for (int32_t i = 1; i <= 3; ++i) {
            pager.makeResident((cx + i) % 4, cy, cz, page, stream);
            cuStreamSynchronize(stream);
            if (!pager.arena().isResident(macroOf(cx, cy, cz))) return;
        }
    }
};

TEST_F(CompositorTest, ALayerOnlyChunkIsCompositedRebuiltAndCompositedAgain) {
    bringUp();

    const std::vector<uint8_t> layerDensity = patternedChunk(7);
    ASSERT_NE(makeLayer(0xA1, 1, 0, 0, layerDensity), nullptr);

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

    forceOut(1, 0, 0);
    ASSERT_FALSE(pager.arena().isResident(macroOf(1, 0, 0)));

    st = pager.makeResident(1, 0, 0, page, stream, DensityPager::ResidencyMode::Forced);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_NE(st, ResidencyStatus::ArenaFull);

    EXPECT_EQ(readPage(page), layerDensity)
        << "the recomposite produced different bytes. A composite has to be a pure function "
           "of its inputs, or the world differs either side of a camera move";

    EXPECT_GT(compositor.stats().layerBlends, 1u)
        << "the layer was blended fewer than twice, so one of the two composites above did "
           "not actually run and this test is comparing a cached page against itself";
    EXPECT_GT(generation.stats().layerOnlyChunks, 0u)
        << "no chunk was reported as layer-only, so the CSG-free population this whole "
           "architecture is about was never exercised";
}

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

TEST_F(CompositorTest, LayersAreHeldInAuthoredOrderRatherThanInsertionOrder) {
    bringUp( 3);

    ASSERT_NE(makeLayer(0xB2, 1, 0, 0, patternedChunk(3),
                        core::VoxelBlendMode::Union,  10), nullptr);
    ASSERT_NE(makeLayer(0xB1, 1, 0, 0, patternedChunk(4),
                        core::VoxelBlendMode::Union,  1), nullptr);

    ASSERT_EQ(layers.size(), size_t{ 2 });
    EXPECT_EQ(layers.layers()[0]->uuid(), 0xB1u)
        << "the registry is in insertion order, so the composite depends on which layer the "
           "user happened to voxelize first";
    EXPECT_EQ(layers.layers()[1]->uuid(), 0xB2u);
}

TEST_F(CompositorTest, ReVoxelizingALayerReplacesItRatherThanDuplicatingIt) {
    bringUp( 3);

    ASSERT_NE(makeLayer(0xC1, 1, 0, 0, patternedChunk(3)), nullptr);
    ASSERT_EQ(layers.size(), size_t{ 1 });

    ASSERT_NE(makeLayer(0xC1, 1, 0, 0, patternedChunk(9)), nullptr);
    EXPECT_EQ(layers.size(), size_t{ 1 })
        << "the same layer was added twice, so its density composites twice";
}

TEST_F(CompositorTest, AnUnregisteredLayerStopsCompositing) {
    bringUp();

    const std::vector<uint8_t> layerDensity = patternedChunk(7);
    ASSERT_NE(makeLayer(0xD1, 1, 0, 0, layerDensity), nullptr);

    forceOut(1, 0, 0);
    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(1, 0, 0, page, stream, DensityPager::ResidencyMode::Forced),
              ResidencyStatus::ArenaFull);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_EQ(readPage(page), layerDensity) << "precondition: the layer never composited";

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
