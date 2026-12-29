#include "compute/streaming/portableVoxelDecoder.h"
#include "core/logger.h"
#include "dxcompute/rawLayer.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <future>
#include <random>

namespace {
    using namespace compute::streaming;
    using namespace compute::svo;
    using namespace dxcompute;
    using compute::VOXEL_FORMAT_CA;
    using compute::VOXEL_FORMAT_RAW;
    namespace fs = std::filesystem;

    // Hand-packed CUDA v2 container. Bit 1 holds a shell whose five seeds are
    // deliberately in reverse thread/tile order. Bit 63 holds a volume only.
    const std::vector<uint8_t> golden = {
        2,0,0,0, 88,0,0,0, 0x57,0x43,1,2, 0,0,0,0, 2,0,0,0, 0,0,0,128,
        0,0,0,0, 0,0,0,0, 0,0,0,0, 64,0,0,0, 5,0,5,0,
        1,0,0,0, 1,0,0,0, 0,0,0,0, 84,0,0,0, 0,0,0,0,
        32,0, 0,66, 0,64, 0,2, 0,0, 0,0,0,0,0, 11,22,33,44,55,
        255,255,191,0
    };
    constexpr uint64_t mask = (1ull << 63) | 2;

    TEST(PortableVoxelCodec, SparseSlotsAndCudaThreadTileOrder) {
        std::vector<ContainerChunkView> views;
        ASSERT_TRUE(parseVoxelSector(golden, VOXEL_FORMAT_CA, mask, views));
        ASSERT_EQ(views.size(), 2u);
        EXPECT_EQ(views[0].slot, 1u);
        EXPECT_EQ(views[1].slot, 63u);
        VoxelPage page, expected{};
        ASSERT_TRUE(decodeVoxelChunk(views[0], VOXEL_FORMAT_CA, page));
        expected[0] = 11;
        expected[512] = 22;
        expected[16384] = 33;
        expected[16896] = 44;
        expected[32] = 55;
        EXPECT_EQ(page, expected);
        ASSERT_TRUE(decodeVoxelChunk(views[1], VOXEL_FORMAT_CA, page));
        expected.fill(191);
        EXPECT_EQ(page, expected);
    }

    TEST(PortableVoxelCodec, SixDirectionsAndDuplicateChild) {
        // (1,1,1) followed in the next wave by -Y,-Z,-X,+X,+Z,+Y.
        const uint8_t star[] = {33,4, 63,0,0,0,0,0,0, 90,91,92,93,94,95,96};
        VoxelPage page, expected{};
        ASSERT_TRUE(decodeVoxelChunk({0,star,sizeof(star),1,7}, VOXEL_FORMAT_CA, page));
        expected[1057] = 90;
        expected[33] = 91; expected[1025] = 92; expected[1056] = 93;
        expected[1058] = 94; expected[1089] = 95; expected[2081] = 96;
        EXPECT_EQ(page, expected);

        const uint8_t shared[] = {0,0, 2,0, 16,32,0, 2,4,3};
        ASSERT_TRUE(decodeVoxelChunk({0,shared,sizeof(shared),2,3}, VOXEL_FORMAT_CA, page));
        expected.fill(0);
        expected[0] = 2; expected[1] = 3; expected[2] = 4;
        EXPECT_EQ(page, expected);
    }

    TEST(PortableVoxelCodec, ZeroShellSeparatesVolumesAndLowerDensityWins) {
        std::vector<uint8_t> bytes;
        for (unsigned i = 16384; i < 17408; ++i) {
            bytes.push_back(uint8_t(i));
            bytes.push_back(uint8_t(i >> 8));
        }
        bytes.resize(4096, 0); // shell is a plane of explicitly written zeroes
        bytes.insert(bytes.end(), {0,128,220,0, 0,255,72,0, 1,128,112,0,
                                   2,0,1,0, 1,129,0,0});
        VoxelPage page;
        ASSERT_TRUE(decodeVoxelChunk({0,bytes.data(),bytes.size(),1024,1024,5,4096},
                                     VOXEL_FORMAT_CA, page));
        for (unsigned i = 0; i < page.size(); ++i)
            ASSERT_EQ(page[i], i < 16384 ? 112 : i < 17408 ? 0 : 72) << i;
    }

    TEST(PortableVoxelCodec, InvalidBoundsMasksAndCyclesFailClosed) {
        std::vector<ContainerChunkView> views;
        EXPECT_FALSE(parseVoxelSector(golden, VOXEL_FORMAT_RAW, mask, views));
        EXPECT_FALSE(parseVoxelSector(golden, VOXEL_FORMAT_CA, 3, views));
        for (unsigned offset : {4,8,11,16,36,52,56}) {
            auto broken = golden;
            ++broken[offset];
            EXPECT_FALSE(parseVoxelSector(broken, VOXEL_FORMAT_CA, mask, views)) << offset;
        }
        auto truncated = golden;
        truncated.pop_back();
        EXPECT_FALSE(parseVoxelSector(truncated, VOXEL_FORMAT_CA, mask, views));
        VoxelPage page;
        const uint8_t invalid[] = {0,128, 0,10};
        const uint8_t cycle[] = {0,0, 16,32, 1,2};
        const uint8_t excess[] = {0,0, 0,0, 1,2};
        const uint8_t missing[] = {0,0, 16,10};
        for (auto block : {ContainerChunkView{0,invalid,4,1,1}, ContainerChunkView{0,cycle,6,1,2},
                           ContainerChunkView{0,excess,6,1,2}, ContainerChunkView{0,missing,4,1,1}})
            EXPECT_FALSE(decodeVoxelChunk(block, VOXEL_FORMAT_CA, page));
    }

    TEST(PortableVoxelCodec, LosslessEmptySolidSparseDenseAndInterior) {
        std::mt19937 rng(3087);
        VoxelPage source{}, result;
        std::vector<uint8_t> bytes;
        for (int pattern = 0; pattern < 6; ++pattern) {
            for (unsigned i = 0; i < source.size(); ++i) {
                switch (pattern) {
                case 0: source[i] = 0; break;
                case 1: source[i] = 179; break;
                case 2: source[i] = i % 2 ? 255 : 0; break;
                case 3: source[i] = uint8_t(rng()); break;
                case 4: source[i] = uint8_t(1 + i % 255); break;
                default: source[i] = (i % 32 < 5 || i < 1024) ? 0 : i < 16000 ? 59 : 224;
                }
            }
            auto view = encodeVoxelChunk(17, source.data(), bytes);
            if (pattern == 0) EXPECT_TRUE(bytes.empty());
            if (pattern == 1) EXPECT_EQ(bytes.size(), 4u);
            if (pattern == 5) EXPECT_GT(view.volumeCount, 0u);
            ASSERT_TRUE(decodeVoxelChunk(view, VOXEL_FORMAT_CA, result));
            EXPECT_EQ(source, result) << pattern;
        }
    }

    class PortableVoxelLayer : public testing::Test {
    protected:
        fs::path directory = fs::temp_directory_path() /
            ("portable-voxel-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::path path = directory / "layer.voxel";
        SvoWorldConfig grid{{0,0,0},{128,128,128},4,4,4};

        void SetUp() override {
            if (!core::Logger::getCoreLogger()) core::Logger::init();
            ASSERT_TRUE(fs::create_directory(directory));
        }

        void TearDown() override {
            std::error_code ec;
            fs::remove_all(directory, ec);
            EXPECT_FALSE(ec);
        }
    };

    TEST_F(PortableVoxelLayer, OverlappingCaAndRawHaveIndependentSnapshotsAtEveryLod) {
        const auto second = directory / "cut.voxel";
        VoxelPage page;
        for (int layer = 0; layer < 2; ++layer) {
            RawLayerWriter writer(layer ? second : path, grid, 71 + layer, "input");
            writer.setStorage(layer ? VoxelStorageMode::Raw : VoxelStorageMode::Compressed);
            writer.setBlend(layer ? core::VoxelBlendMode::Intersect : core::VoxelBlendMode::Union,
                            2.25f, layer - 10);
            writer.setFootprint(0,0,0,3,3,3);
            page.fill(208);
            writer.add({3,3,3,0}, page.data());
            for (unsigned lod = 0; lod < SVO_MAX_LODS; ++lod) {
                page.fill(uint8_t(40 + layer * 50 + lod));
                writer.add({0,0,0,lod}, page.data());
            }
            writer.finish();
        }
        RawLayer ca(path, grid, 71), raw(second, grid, 72);
        EXPECT_LT(ca.header().order, raw.header().order);
        EXPECT_EQ(raw.header().blend, core::VoxelBlendMode::Intersect);
        EXPECT_FLOAT_EQ(raw.header().blendRadius, 2.25f);
        EXPECT_LT(fs::file_size(path), fs::file_size(second));
        for (auto* layer : {&ca,&raw}) {
            EXPECT_TRUE(layer->occupied({0,0,0,0}));
            ASSERT_TRUE(layer->preflight());
            EXPECT_FALSE(layer->occupied({0,0,0,0}));
            EXPECT_TRUE(layer->occupied({2,2,2,0}));
            RawLayer::Snapshot snapshot;
            EXPECT_EQ(layer->read({2,2,2,0}, 7, snapshot), VoxelRead::Pending);
            ASSERT_EQ(layer->readBlocking({2,2,2,0}, 7, snapshot), VoxelRead::Ready);
            EXPECT_EQ((*snapshot)[32767], 208);
            EXPECT_EQ(layer->read({2,2,2,0}, 0, snapshot), VoxelRead::Missing);
            EXPECT_FALSE(snapshot);
            EXPECT_EQ(layer->read({0,0,0,SVO_MAX_LODS}, 0, snapshot), VoxelRead::Failed);
            for (unsigned lod = 0; lod < SVO_MAX_LODS; ++lod) {
                ASSERT_EQ(layer->readBlocking({0,0,0,lod}, 0, snapshot), VoxelRead::Ready);
                EXPECT_EQ((*snapshot)[0], (layer == &ca ? 40 : 90) + lod);
            }
        }
    }

    TEST_F(PortableVoxelLayer, SectionRequestsSolidInteriorWithoutRequestingAir) {
        RawLayerWriter writer(path, grid, 1, "solid");
        writer.setFootprint(0,0,0,1,1,1);
        VoxelPage page;
        page.fill(255);
        for (int y=0; y<2; ++y)
            for (int z=0; z<2; ++z)
                for (int x=0; x<2; ++x)
                    writer.add({x,y,z,0},page.data());
        writer.finish();
        RawLayer layer(path,grid,1);
        ASSERT_TRUE(layer.preflight());
        EXPECT_FALSE(layer.occupied({0,0,0,0}));
        EXPECT_TRUE(layer.occupied({0,0,0,0},true));
        EXPECT_FALSE(layer.occupied({2,2,2,0},true));
    }

    TEST_F(PortableVoxelLayer, InvalidPayloadIsNeitherMissingNorAir) {
        RawLayerWriter writer(path, grid, 1, "damaged");
        writer.setStorage(VoxelStorageMode::Compressed);
        writer.setFootprint(1,0,0,1,0,0);
        VoxelPage page{};
        page[0] = 202;
        writer.add({1,0,0,0}, page.data());
        writer.finish();
        {
            std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp(-2, std::ios::end);
            f.put(16); // claims another X child without its payload
            ASSERT_TRUE(f);
        }
        RawLayer layer(path, grid, 1);
        EXPECT_EQ(layer.header().minCx, 1u);
        EXPECT_EQ(layer.header().maxCx, 1u);
        EXPECT_FALSE(layer.preflight());
        RawLayer::Snapshot snapshot;
        ASSERT_EQ(layer.readBlocking({1,0,0,0}, 0, snapshot), VoxelRead::Failed);
        EXPECT_EQ(layer.stats().failures, 1u);
        EXPECT_FALSE(snapshot);
    }

    TEST_F(PortableVoxelLayer, PinnedReadersBackpressureThenEvictAndReload) {
        constexpr int count = int(RawLayer::maxPages);
        grid.gridX = count + 1;
        VoxelPage page;
        RawLayerWriter writer(path, grid, 9, "pressure");
        for (int x = 0; x <= count; ++x) {
            page.fill(uint8_t(x));
            writer.add({x,0,0,0}, page.data());
        }
        writer.finish();
        RawLayer::Snapshot out;
        {
            RawLayer layer(path, grid, 9);
            std::vector<RawLayer::Snapshot> held(count);
            auto first = std::async(std::launch::async, [&] {
                return layer.readBlocking({0,0,0,0}, 0, held[0]);
            });
            ASSERT_EQ(layer.readBlocking({0,0,0,0}, 0, out), VoxelRead::Ready);
            ASSERT_EQ(first.get(), VoxelRead::Ready);
            ASSERT_EQ(held[0], out);
            for (int x = 1; x < count; ++x)
                ASSERT_EQ(layer.readBlocking({x,0,0,0}, 0, held[x]), VoxelRead::Ready);
            EXPECT_EQ(layer.read({count,0,0,0}, 0, out), VoxelRead::Pending);
            EXPECT_EQ(layer.stats().backpressure, 1u);
            EXPECT_EQ(layer.stats().resident, RawLayer::maxPages);
            EXPECT_EQ(layer.stats().evictions, 0u);
            held[7].reset();
            ASSERT_EQ(layer.readBlocking({count,0,0,0}, 0, out), VoxelRead::Ready);
            EXPECT_EQ((*out)[0], uint8_t(count));
            EXPECT_EQ(layer.stats().evictions, 1u);
            held.clear();
            ASSERT_EQ(layer.readBlocking({7,0,0,0}, 0, out), VoxelRead::Ready);
            EXPECT_EQ(layer.stats().evictions, 2u);
            EXPECT_EQ(layer.stats().resident, RawLayer::maxPages);
        }
        EXPECT_EQ((*out)[0], 7);
        RawLayer reopen(path, grid, 9);
        for (int x = 0; x <= count; ++x) {
            reopen.read({x,0,0,0}, 0, out);
            ASSERT_LE(reopen.stats().pending, RawLayer::maxPending);
        }
        // Destruction cancels pending requests and joins the only consumer.
    }
}
