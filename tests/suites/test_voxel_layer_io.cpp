#include "support/test_utils.h"

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/voxelGenerationSource.h"
#include "densityPagerFixture.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/voxelLayerFile.h"
#include "compute/streaming/packetContainer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

using namespace test_utils;
using namespace compute::svo;

namespace {
    constexpr uint32_t kGrid = 8;

    SvoWorldConfig tinyWorld() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { 256.0f, 256.0f, 256.0f };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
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

class VoxelLayerIoTest : public VoxelCodecTestBase {
protected:
    SvoManager     svo;
    FixtureDensityPager pager;
    BitstreamArena l2;
    CUstream       stream = nullptr;

    CascadeSectorSpace   space;
    SectorBitstreamStore sectors;

    VoxelLayerRegistry layers;
    DensityCompositor  compositor;
    VoxelGenerationSource generation;

    std::filesystem::path tempDir;

    static uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) {
        return uint32_t(cy) * kGrid * kGrid + uint32_t(cz) * kGrid + uint32_t(cx);
    }

    void SetUp() override {
        VoxelCodecTestBase::SetUp();
        if (::testing::Test::IsSkipped()) return;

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
        SvoWorldConfig world = tinyWorld();
        world.coarseReservePages = 0;
        ASSERT_TRUE(svo.initialize(cuda, slots, world));
        ASSERT_EQ(svo.unifiedPool()->pageCount(), slots)
            << "no ceilings remain, so the pool size is the only pressure this test has";

        BitstreamArenaConfig l2cfg;
        l2cfg.budgetBytes = 8u * 256u * 1024u;
        l2.initialize(l2cfg);

        ASSERT_TRUE(space.initialize(kGrid, kGrid, kGrid));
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

        std::error_code error;
        std::filesystem::remove_all(tempDir, error);

        VoxelCodecTestBase::TearDown();
    }

    std::string pathFor(const char* name) const {
        return (tempDir / name).string();
    }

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
                          BitstreamArenaConfig poolConfig = VoxelLayer::inMemoryPoolConfig(),
                          VoxelStorageMode storage = VoxelStorageMode::Compressed) {
        VoxelLayerDesc desc;
        desc.uuid        = uuid;
        desc.name        = "SavedLayer";
        desc.blend       = blend;
        desc.blendRadius = 2.5f;
        desc.order       = order;
        desc.storage     = storage;
        desc.minCx = uint32_t(cx); desc.maxCx = uint32_t(cx);
        desc.minCy = uint32_t(cy); desc.maxCy = uint32_t(cy);
        desc.minCz = uint32_t(cz); desc.maxCz = uint32_t(cz);

        auto owned = std::make_unique<VoxelLayer>();
        if (!owned->initialize(cuda, desc, kGrid, kGrid, kGrid, poolConfig)) return nullptr;

        VoxelLayer* layer = layers.add(std::move(owned));
        if (!layer) return nullptr;

        uint32_t page = UINT32_MAX;
        const ResidencyStatus st = pager.makeResident(cx, cy, cz, page, stream);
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
        request.storage     = storage;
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

    void forceOut(int32_t cx, int32_t cy, int32_t cz) {
        uint32_t page = UINT32_MAX;
        for (int32_t i = 1; i <= 3; ++i) {
            pager.makeResident((cx + i) % int32_t(kGrid), cy, cz, page, stream);
            cuStreamSynchronize(stream);
            if (!pager.arena().isResident(macroOf(cx, cy, cz))) return;
        }
    }
};

TEST_F(VoxelLayerIoTest, ALayerSurvivesASaveAndAReload) {
    bringUp();

    const std::vector<uint8_t> density = patternedChunk(7);
    VoxelLayer* original = makeLayer(0xA1, 1, 0, 0, density,
                                     core::VoxelBlendMode::SmoothSubtract,  4);
    ASSERT_NE(original, nullptr);

    const std::string path = pathFor("layer.voxel");
    ASSERT_TRUE(original->saveTo(path)) << "the layer would not write itself out";
    ASSERT_TRUE(std::filesystem::exists(path));

    EXPECT_TRUE(original->isFileBacked());
    EXPECT_EQ(original->pool().stats().voxelizedEntries, 0u)
        << "the layer's sectors are still filed as irreplaceable after being written to disk, "
           "so the L2 budget can never reclaim one and the tier is a residency rather than a "
           "cache";
    EXPECT_GT(original->pool().stats().warmEntries, 0u);

    ASSERT_TRUE(layers.remove(0xA1));
    ASSERT_TRUE(layers.empty());

    auto reopened = std::make_unique<VoxelLayer>();
    ASSERT_TRUE(reopened->openFile(cuda, path, kGrid, kGrid, kGrid))
        << "the .voxel would not open into a fresh layer";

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

    EXPECT_EQ(reopened->stats().storedChunks, 0u)
        << "openFile() pulled density into L2. It is supposed to read the directory and stop -- "
           "the containers arrive later, by radius, a sector at a time";
    EXPECT_GT(reopened->stats().fileSectors, 0u);

    EXPECT_TRUE(reopened->holds(macroOf(1, 0, 0)))
        << "the reopened layer does not know it covers the chunk it was saved with, so the "
           "compositor would skip it and the region would come back as air";

    reopened->desc().blend = core::VoxelBlendMode::Union;
    ASSERT_NE(layers.add(std::move(reopened)), nullptr);


    // The production grant now preflights layer data. Exercise the same read
    // explicitly in this fixture, which owns a standalone pager.
    const auto home = macroOf(1, 0, 0);
    ASSERT_FALSE(layers.requestLayersFor(1, 0, 0, home));
    for (int i = 0; i < 5000 && !layers.requestLayersFor(1, 0, 0, home); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_TRUE(layers.requestLayersFor(1, 0, 0, home));

    forceOut(1, 0, 0);
    ASSERT_FALSE(pager.arena().isResident(macroOf(1, 0, 0)));

    uint32_t page = UINT32_MAX;
    const ResidencyStatus st = pager.makeResident(1, 0, 0, page, stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_NE(st, ResidencyStatus::ArenaFull);

    EXPECT_EQ(readPage(page), density)
        << "the density that came back through the file differs from what went in. The layer "
           "was written, re-opened and composited, and the world is not the world that was "
           "saved";

    EXPECT_GT(layers.find(0xA1)->stats().sectorFaults, 0u);
}

TEST_F(VoxelLayerIoTest, AnEvictedSectorIsStillHeldAndComesBackFromDisk) {
    bringUp();

    const std::vector<uint8_t> density = patternedChunk(11);
    VoxelLayer* layer = makeLayer(0xB1, 1, 0, 0, density,
                                  core::VoxelBlendMode::Union,  0, tightPool());
    ASSERT_NE(layer, nullptr);

    const std::string path = pathFor("bounded.voxel");
    ASSERT_TRUE(layer->saveTo(path));

    const uint32_t macro  = macroOf(1, 0, 0);
    const uint32_t sector = layer->sectorOfChunk(macro);
    ASSERT_NE(sector, kInvalidSector);
    ASSERT_TRUE(layer->store().hasSector(0, sector)) << "precondition: the sector is resident";

    std::vector<uint8_t> filler;
    ASSERT_TRUE(layer->store().extractPage(0, macro, filler));
    ASSERT_FALSE(filler.empty());

    ASSERT_GT(fillOtherSectors(*layer, sector, filler, BitstreamClass::Warm), 0u);

    ASSERT_GT(layer->pool().stats().warmEvictions, 0u)
        << "the budget never dropped anything, so this test never reached the state it is "
           "about. The pool is sized by BOTH budgetBytes and segmentBytes -- see tightPool()";

    ASSERT_FALSE(layer->store().hasSector(0, sector))
        << "the pool dropped the sector and the store's occupancy mirror still claims it. "
           "hasPage() now lies high, and the next fault hands the decoder a slot the pool does "
           "not have";
    EXPECT_GT(layer->store().stats().poolEvictions, 0u);

    EXPECT_TRUE(layer->holds(macro))
        << "the layer forgot it covers this chunk the moment L2 dropped the bytes. The durable "
           "answer is the file's directory, not the pool -- a compositor asking only the pool "
           "punches a hole in the world every time the budget bites";

    const uint64_t faultsBefore = layer->stats().sectorFaults;
    EXPECT_TRUE(layer->ensureSectorResident(0, sector));
    EXPECT_EQ(layer->stats().sectorFaults, faultsBefore + 1);
    EXPECT_TRUE(layer->store().hasSector(0, sector));
    EXPECT_EQ(layer->stats().sectorMisses, 0u);

    forceOut(1, 0, 0);
    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(1, 0, 0, page, stream),
              ResidencyStatus::ArenaFull);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_EQ(readPage(page), density)
        << "the sector that came back off disk after an eviction is not the sector that was "
           "written";
}

TEST_F(VoxelLayerIoTest, AnUnsavedLayerIsNeverDropped) {
    bringUp();

    VoxelLayer* layer = makeLayer(0xC1, 1, 0, 0, patternedChunk(13),
                                  core::VoxelBlendMode::Union,  0, tightPool());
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

TEST_F(VoxelLayerIoTest, ATruncatedFileWillNotOpen) {
    bringUp();

    VoxelLayer* layer = makeLayer(0xE1, 1, 0, 0, patternedChunk(5));
    ASSERT_NE(layer, nullptr);

    const std::string path = pathFor("truncated.voxel");
    ASSERT_TRUE(layer->saveTo(path));

    ASSERT_TRUE(layers.remove(0xE1));

    std::error_code error;
    const uintmax_t full = std::filesystem::file_size(path, error);
    ASSERT_FALSE(error);
    ASSERT_GT(full, 64u);

    std::filesystem::resize_file(path, full * 2 / 3, error);
    ASSERT_FALSE(error);

    VoxelLayerFile file;
    EXPECT_FALSE(file.open(path))
        << "a truncated .voxel opened. Its directory points past the end of the file, so the "
           "next read hands the decoder a short container -- which parses, and puts density in "
           "cells nobody authored";
}

TEST_F(VoxelLayerIoTest, SavingAFileBackedLayerElsewhereCopiesTheWholeFile) {
    bringUp();

    VoxelLayer* layer = makeLayer(0xF1, 1, 0, 0, patternedChunk(17));
    ASSERT_NE(layer, nullptr);

    const std::string first = pathFor("first.voxel");
    ASSERT_TRUE(layer->saveTo(first));

    std::error_code error;
    const uintmax_t firstBytes = std::filesystem::file_size(first, error);
    ASSERT_FALSE(error);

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

    VoxelLayer copy;
    ASSERT_TRUE(copy.openFile(cuda, second, kGrid, kGrid, kGrid));
    EXPECT_TRUE(copy.holds(macroOf(1, 0, 0)));
    EXPECT_EQ(copy.filePath(), second);
}

TEST_F(VoxelLayerIoTest, ARawLayerSaysSoInItsFileAndComesBackByteForByte) {
    bringUp();

    const std::vector<uint8_t> density = patternedChunk(11);

    VoxelLayer* raw = makeLayer(0xBEEF01, 3, 2, 4, density, core::VoxelBlendMode::Union, 0,
                                VoxelLayer::inMemoryPoolConfig(), VoxelStorageMode::Raw);
    ASSERT_NE(raw, nullptr);

    EXPECT_EQ(raw->storageMode(), VoxelStorageMode::Raw)
        << "the store did not adopt the format of the container it was handed, so nothing "
           "downstream can tell a raw layer from a compressed one";

    const std::string path = pathFor("raw_layer.voxel");
    ASSERT_TRUE(raw->saveTo(path));

    layers.clear();

    VoxelLayerFile probe;
    ASSERT_TRUE(probe.open(path));
    EXPECT_EQ(probe.header().storage, VoxelStorageMode::Raw)
        << "the .voxel header does not record the storage mode. A reader that assumes the codec "
           "would launch the decode kernel over bytes that were never encoded";

    auto reopened = std::make_unique<VoxelLayer>();
    ASSERT_TRUE(reopened->openFile(cuda, path, kGrid, kGrid, kGrid));

    VoxelLayer* opened = layers.add(std::move(reopened));
    ASSERT_NE(opened, nullptr);
    EXPECT_EQ(opened->desc().storage, VoxelStorageMode::Raw);

    ASSERT_TRUE(opened->ensureSectorResident(0, space.cascade(0)->sectorOf(macroOf(3, 2, 4))));

    const std::vector<uint8_t>* held =
        opened->store().getSector(0, space.cascade(0)->sectorOf(macroOf(3, 2, 4)));
    ASSERT_NE(held, nullptr);

    EXPECT_EQ(compute::streaming::containerFormat(held->data(), held->size()),
              uint32_t(compute::VOXEL_FORMAT_RAW))
        << "a raw container came back from disk retagged; the format lives in the container and "
           "the file must copy it through unchanged";
}

TEST_F(VoxelLayerIoTest, AStoreWillNotHoldBothFormatsAtOnce) {
    bringUp();

    VoxelLayer* packed = makeLayer(0xC0DEC, 1, 1, 1, patternedChunk(3));
    ASSERT_NE(packed, nullptr);
    ASSERT_EQ(packed->storageMode(), VoxelStorageMode::Compressed);

    std::vector<compute::streaming::ContainerChunkView> views;
    std::vector<uint8_t> page(SVO_PAGE_VOXELS, 0x42);

    compute::streaming::ContainerChunkView view;
    view.slot         = 0;
    view.seedCount    = 0;
    view.payloadCount = static_cast<uint16_t>(SVO_PAGE_VOXELS / 2);
    view.volumeCount  = 0;
    view.volumeOffset = 0;
    view.bytes        = SVO_PAGE_VOXELS;
    view.data         = page.data();
    views.push_back(view);

    std::vector<uint8_t> rawContainer;
    ASSERT_EQ(compute::streaming::buildContainer(views, rawContainer, compute::VOXEL_FORMAT_RAW),
              compute::streaming::ContainerStatus::Ok);

    const uint32_t before = static_cast<uint32_t>(packed->store().stats().formatRejects);

    EXPECT_FALSE(packed->store().putSector(0, 0, rawContainer.data(), rawContainer.size(),
                                           BitstreamClass::Voxelized))
        << "a store holding codec output accepted a raw container. The two cannot be spliced, "
           "and the layer could then be written to a .voxel that says one thing and holds both";

    EXPECT_EQ(packed->store().stats().formatRejects, before + 1)
        << "the put was refused without being counted as a format rejection, so the reason is "
           "invisible to anything reading the store's stats";
}
