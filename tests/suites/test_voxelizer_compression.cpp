#include "support/test_utils.h"
#include "support/sector_collector.h"

#include "compute/cuda/voxelCodec.h"
#include "compute/streaming/packetContainer.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/offlineVoxelizer.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizeFootprint.h"
#include "compute/svo/voxelizeTask.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace compute::svo;
using namespace DirectX;

namespace {
    constexpr uint8_t kPoison = 0xAB;

    class CompressionScene {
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

        uint64_t addLayer(uint64_t content) {
            const entt::entity entity = create();

            core::ProceduralLayerComponent layer;
            layer.blendMode  = core::VoxelBlendMode::Union;
            layer.content    = content;
            layer.layerOrder = 0;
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

        uint64_t nextUuid = 0x2000;
    };

    struct DecodedSector {
        std::map<uint32_t, std::vector<uint8_t>> pageBySlot;
    };

    std::string where(uint32_t lod, uint32_t sectorIndex, uint32_t slot) {
        return "LOD" + std::to_string(lod) + " sector " + std::to_string(sectorIndex)
             + " slot " + std::to_string(slot);
    }
}

class VoxelizerCompressionTest : public test_utils::VoxelCodecTestBase {
protected:
    static constexpr uint32_t kGrid = 8;

    SvoManager       svo;
    OfflineVoxelizer voxelizer;
    SectorDecoder    decoder;

    CUdeviceptr dPool  = 0;
    CUstream    stream = nullptr;

    static SvoWorldConfig world() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { float(kGrid) * 32.0f, float(kGrid) * 32.0f, float(kGrid) * 32.0f };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
        return cfg;
    }

    void bringUp() {
        ASSERT_TRUE(svo.initialize(cuda, 64, world()));
        ASSERT_TRUE(voxelizer.initialize(cuda, &svo));
        ASSERT_TRUE(decoder.initialize(cuda));

        stream = cuda->getMainStream();

        ASSERT_EQ(cuMemAlloc(&dPool, size_t(kPagesPerSector) * SVO_PAGE_VOXELS), CUDA_SUCCESS);
    }

    void TearDown() override {
        if (dPool) { cuMemFree(dPool); dPool = 0; }
        decoder.destroy();
        voxelizer.destroy();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    float band() const { return kDensityBandVoxels * world().getVoxelSizeX(); }

    bool bakeOnWorker(const CsgTree& tree, uint64_t layerUuid, VoxelStorageMode storage,
                      OfflineVoxelizeResult& out, test_utils::SectorCollector& into,
                      uint32_t& outPolls) {
        VoxelizeTask task;

        VoxelizeTaskDesc desc;
        desc.layerUuid  = layerUuid;
        desc.bounds     = tree.influenceBounds(layerUuid);
        desc.maxLod     = SVO_MAX_LODS;
        desc.bandMetres = band();
        desc.storage    = storage;
        desc.sink       = into.sink();

        if (!task.start(cuda, &voxelizer, tree, desc)) return false;

        outPolls = 0;
        while (!task.poll(out)) {
            ++outPolls;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    }

    DecodedSector decodeToPages(const test_utils::CollectedSector& sector, uint8_t fill) {
        DecodedSector out;

        std::vector<uint32_t> slots;
        for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
            if (sector.occupancy & (1ull << slot)) slots.push_back(slot);
        }
        if (slots.empty()) return out;

        std::vector<uint32_t> destinations(slots.size());
        for (uint32_t i = 0; i < destinations.size(); ++i) destinations[i] = i;

        EXPECT_EQ(cuMemsetD8(dPool, fill,
                             size_t(kPagesPerSector) * SVO_PAGE_VOXELS), CUDA_SUCCESS)
            << "the destination pages must be filled deliberately so that a decoder writing "
               "air and a decoder writing nothing are distinguishable";

        const bool ok = decoder.decode(sector.container.data(), sector.container.size(),
                                       dPool, destinations.data(),
                                       uint32_t(destinations.size()), stream);
        EXPECT_TRUE(ok) << "the decoder refused a container the encoder produced";
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        for (uint32_t i = 0; i < slots.size(); ++i) {
            std::vector<uint8_t> page(SVO_PAGE_VOXELS);
            cuMemcpyDtoH(page.data(), dPool + size_t(i) * SVO_PAGE_VOXELS, SVO_PAGE_VOXELS);
            out.pageBySlot.emplace(slots[i], std::move(page));
        }
        return out;
    }

    struct Divergence {
        uint64_t comparedPages   = 0;
        uint64_t differingPages  = 0;
        uint64_t untouchedVoxels = 0;
        uint64_t rebuiltWrong    = 0;
        uint64_t missingSectors  = 0;
        uint64_t cascadesCovered = 0;
        uint64_t cascadesDiffering = 0;
        std::string firstUntouched;
        std::string firstWrong;
    };

    void compareEveryCascade(const test_utils::SectorCollector& packed,
                             const test_utils::SectorCollector& raw,
                             uint8_t fill, Divergence& out) {
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            bool sawCascade    = false;
            bool cascadeDiffers = false;

            for (const test_utils::CollectedSector& packedSector : packed.sectors()) {
                if (packedSector.lod != lod) continue;
                sawCascade = true;

                const test_utils::CollectedSector* rawSector =
                    raw.find(lod, packedSector.sectorIndex);
                if (!rawSector) {
                    ++out.missingSectors;
                    ADD_FAILURE() << "the raw bake has no sector " << packedSector.sectorIndex
                                  << " at LOD" << lod
                                  << ", so the two storage modes did not cover the same pages";
                    continue;
                }

                EXPECT_EQ(packedSector.occupancy, rawSector->occupancy)
                    << where(lod, packedSector.sectorIndex, 0)
                    << ": the two modes disagree about which slots are occupied";

                const DecodedSector packedPages = decodeToPages(packedSector, fill);
                const DecodedSector rawPages    = decodeToPages(*rawSector, fill);

                for (const auto& entry : rawPages.pageBySlot) {
                    const uint32_t slot = entry.first;
                    const std::vector<uint8_t>& rawPage = entry.second;

                    const auto it = packedPages.pageBySlot.find(slot);
                    if (it == packedPages.pageBySlot.end()) {
                        ADD_FAILURE() << where(lod, packedSector.sectorIndex, slot)
                                      << " decoded from the raw container and not from the "
                                         "compressed one";
                        continue;
                    }

                    const std::vector<uint8_t>& packedPage = it->second;
                    ++out.comparedPages;

                    bool pageDiffers = false;

                    for (size_t i = 0; i < rawPage.size(); ++i) {
                        if (packedPage[i] == rawPage[i]) continue;
                        pageDiffers = true;

                        const bool untouched = (packedPage[i] == fill && rawPage[i] != fill);

                        if (untouched) {
                            ++out.untouchedVoxels;
                            if (out.firstUntouched.empty()) {
                                out.firstUntouched =
                                    where(lod, packedSector.sectorIndex, slot)
                                    + " voxel " + std::to_string(i)
                                    + ": the codec left the fill byte in place, raw wrote "
                                    + std::to_string(uint32_t(rawPage[i]));
                            }
                        } else {
                            ++out.rebuiltWrong;
                            if (out.firstWrong.empty()) {
                                out.firstWrong =
                                    where(lod, packedSector.sectorIndex, slot)
                                    + " voxel " + std::to_string(i)
                                    + ": codec rebuilt "
                                    + std::to_string(uint32_t(packedPage[i]))
                                    + " where raw stored "
                                    + std::to_string(uint32_t(rawPage[i]));
                            }
                        }
                    }

                    if (pageDiffers) {
                        ++out.differingPages;
                        cascadeDiffers = true;
                    }
                }
            }

            if (sawCascade)     ++out.cascadesCovered;
            if (cascadeDiffers) ++out.cascadesDiffering;
        }
    }
};

TEST_F(VoxelizerCompressionTest, EveryCascadeTheFootprintReachesIsStored) {
    bringUp();

    CompressionScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(24.0f, { 128.0f, 128.0f, 128.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector baked;
    OfflineVoxelizeResult result;
    uint32_t polls = 0;
    ASSERT_TRUE(bakeOnWorker(tree, layer, VoxelStorageMode::Compressed, result, baked, polls));
    ASSERT_TRUE(result.ok);

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        if (result.footprint.box[lod].empty) continue;

        const uint64_t sectorsAtLod = baked.countAtLod(lod);

        EXPECT_GT(sectorsAtLod, 0u)
            << "cascade " << lod << " covers " << result.footprint.box[lod].count()
            << " page(s) of this layer's footprint and the bake stored no sector for it. A "
               "layer stores every LOD down to max depth, so this cascade is a hole that "
               "nothing at runtime will re-derive";

        EXPECT_GT(result.stats.written[lod], 0u)
            << "cascade " << lod << " is inside the footprint and wrote no pages";
    }
}

TEST_F(VoxelizerCompressionTest, TheCodecReturnsExactlyTheBytesTheRawPathStores) {
    bringUp();

    CompressionScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(24.0f, { 128.0f, 128.0f, 128.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector packedSectors;
    test_utils::SectorCollector rawSectors;

    OfflineVoxelizeResult packed;
    OfflineVoxelizeResult raw;
    uint32_t packedPolls = 0;
    uint32_t rawPolls    = 0;

    ASSERT_TRUE(bakeOnWorker(tree, layer, VoxelStorageMode::Compressed, packed, packedSectors,
                             packedPolls));
    ASSERT_TRUE(bakeOnWorker(tree, layer, VoxelStorageMode::Raw, raw, rawSectors, rawPolls));

    ASSERT_TRUE(packed.ok);
    ASSERT_TRUE(raw.ok);
    ASSERT_FALSE(packedSectors.empty()) << "the compressed bake produced no sectors at all";

    Divergence d;
    compareEveryCascade(packedSectors, rawSectors, kPoison, d);

    EXPECT_GT(d.comparedPages, 0u) << "no page was compared, so this test asserted nothing";
    EXPECT_GT(d.cascadesCovered, 1u)
        << "only one cascade produced sectors, so a LOD-dependent defect cannot be expressed";
    EXPECT_EQ(d.missingSectors, 0u);

    EXPECT_EQ(d.untouchedVoxels, 0u)
        << d.untouchedVoxels << " voxel(s) over " << d.differingPages << " of "
        << d.comparedPages << " page(s) were left holding the fill byte by the codec path "
           "while the raw path wrote them. The two storage modes are not interchangeable "
           "unless both fully define the page they are handed. "
        << d.firstUntouched;

    EXPECT_EQ(d.rebuiltWrong, 0u)
        << d.rebuiltWrong << " voxel(s) were written by both paths with different values. "
           "The codec reconstructs the bytes it was handed, so this class is a "
           "reconstruction defect and not a clearing contract. "
        << d.firstWrong;
}

TEST_F(VoxelizerCompressionTest, TheCodecRebuildsEveryCascadeOnAClearedPage) {
    bringUp();

    CompressionScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(24.0f, { 128.0f, 128.0f, 128.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector packedSectors;
    test_utils::SectorCollector rawSectors;

    OfflineVoxelizeResult packed;
    OfflineVoxelizeResult raw;
    uint32_t packedPolls = 0;
    uint32_t rawPolls    = 0;

    ASSERT_TRUE(bakeOnWorker(tree, layer, VoxelStorageMode::Compressed, packed, packedSectors,
                             packedPolls));
    ASSERT_TRUE(bakeOnWorker(tree, layer, VoxelStorageMode::Raw, raw, rawSectors, rawPolls));

    ASSERT_TRUE(packed.ok);
    ASSERT_TRUE(raw.ok);

    Divergence d;
    compareEveryCascade(packedSectors, rawSectors, 0x00, d);

    EXPECT_GT(d.comparedPages, 0u) << "no page was compared, so this test asserted nothing";
    EXPECT_GT(d.cascadesCovered, 1u)
        << "only one cascade produced sectors, so a LOD-dependent defect cannot be expressed";

    EXPECT_EQ(d.differingPages, 0u)
        << d.differingPages << " of " << d.comparedPages << " page(s) differ on a page the "
           "caller already zeroed -- the condition both production callers create. "
        << d.rebuiltWrong << " voxel(s) were rebuilt with the wrong value and "
        << d.untouchedVoxels << " were never written, across "
        << d.cascadesDiffering << " of " << d.cascadesCovered << " cascade(s). "
        << (d.firstWrong.empty() ? d.firstUntouched : d.firstWrong);
}


TEST_F(VoxelizerCompressionTest, TheComparedBakesRanOffTheMainThread) {
    bringUp();

    CompressionScene scene;
    const uint64_t layer = scene.addLayer(scene.addSphere(24.0f, { 128.0f, 128.0f, 128.0f }));
    const CsgTree tree = scene.build(band());

    test_utils::SectorCollector baked;
    OfflineVoxelizeResult result;
    uint32_t polls = 0;
    ASSERT_TRUE(bakeOnWorker(tree, layer, VoxelStorageMode::Compressed, result, baked, polls));

    EXPECT_GT(polls, 0u)
        << "the bake was already finished the first time the caller looked, so this run does "
           "not show that the pass yields to whatever is driving it";

    EXPECT_TRUE(result.ok);
}
