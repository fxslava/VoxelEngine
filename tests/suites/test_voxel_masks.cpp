#include "core/voxelMasks.h"
#include "compute/svo/terrainStore.h"
#include <gtest/gtest.h>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace {
using namespace core::masks;
namespace fs = std::filesystem;

// Small independent fixture writer. CRC covers exactly the stored bytes.
uint32_t payloadCrc(const Page& page, size_t size) {
    uint32_t crc = 0xffffffffu;
    auto bytes = reinterpret_cast<const uint8_t*>(&page);
    for (size_t i = 0; i < size; ++i) {
        crc ^= bytes[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0u);
    }
    return ~crc;
}
Page single(unsigned cell, uint8_t weight) {
    Page page;
    page.support = uint64_t(1) << cell;
    page.bytes[4 * cell] = weight;
    return page;
}

class VoxelMasksTest : public testing::Test {
protected:
    fs::path dir, file;
    Header header;
    Store store;
    using Entries = std::vector<std::pair<Key, Page>>;

    void SetUp() override {
        dir = fs::temp_directory_path() / ("vvm-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        ASSERT_TRUE(fs::create_directory(dir));
        file = dir / "test.vvm";
        header.codec = 0;
        header.surface = 0;
    }
    void TearDown() override {
        store = Store{};
        std::error_code ec;
        fs::remove_all(dir, ec);
        EXPECT_FALSE(ec);
    }
    void save(const Entries& entries) {
        std::ofstream out(file, std::ios::binary);
        header.count = static_cast<uint32_t>(entries.size());
        out.write(reinterpret_cast<const char*>(&header), sizeof(header));
        const size_t size = header.codec == 1 ? 104 : 296;
        for (const auto& [key, page] : entries) {
            Index index{key, payloadCrc(page, size)};
            out.write(reinterpret_cast<const char*>(&index), sizeof(index));
        }
        for (const auto& entry : entries)
            out.write(reinterpret_cast<const char*>(&entry.second), size);
        out.close();
        ASSERT_TRUE(out);
    }
};

TEST_F(VoxelMasksTest, ColormapIsDistinctFromWeightsAndNormalizesCoveredRGB) {
    std::memcpy(header.magic,"VVC1",4);
    header.surface=1;
    header.lod=3;
    auto left=single(3,255), right=single(0,0);
    left.bytes[15]=255;
    right.bytes[1]=255;
    right.bytes[3]=85;
    left.height[3]=right.height[0]=512;
    save({{{0,0,0,0},left},{{1,0,0,0},right}});
    EXPECT_FALSE(store.open(file));
    ASSERT_TRUE(store.openColor(file,1));
    EXPECT_FLOAT_EQ(store.sample(3.5f,.5f,.5f,0,1),0);
    const auto rgb=store.sampleColor(4,.5f,.5f,.1f);
    EXPECT_FLOAT_EQ(rgb[0],.75f);
    EXPECT_FLOAT_EQ(rgb[1],.25f);
    EXPECT_FLOAT_EQ(rgb[2],0);
    EXPECT_FLOAT_EQ(rgb[3],2.f/3);
    EXPECT_GT(store.stats().evictions,0u);
    const auto edge=store.sampleColor(3,.5f,.5f,.1f);
    EXPECT_FLOAT_EQ(edge[0],1);
    EXPECT_FLOAT_EQ(edge[3],.5f);
    EXPECT_FLOAT_EQ(store.sampleColor(3,.75f,.5f,.1f)[3],0);
    EXPECT_FLOAT_EQ(store.sampleColor(3,.5f,.5f,.1f)[0],1);
}

TEST_F(VoxelMasksTest, ColorReaderRejectsMaskMagicAndInvalidGroupsOrLayout) {
    save({});
    EXPECT_FALSE(store.openColor(file));
    std::memcpy(header.magic,"VVC1",4);
    save({});
    EXPECT_FALSE(store.openColor(file));
    header.surface=1;
    header.groups=2;
    save({});
    EXPECT_FALSE(store.openColor(file));
}

TEST_F(VoxelMasksTest, TrilinearAcrossEightSignedChunksWithNonzeroOrigin) {
    header.origin[0] = 100;
    header.origin[1] = -20;
    header.origin[2] = 4;
    Entries entries;
    for (int z = -1; z <= 0; ++z)
        for (int y = -1; y <= 0; ++y)
            for (int x = -1; x <= 0; ++x) {
                unsigned slot = unsigned(-3*x - 12*z - 48*y);
                entries.emplace_back(Key{x,y,z,0}, single(slot, uint8_t(176 + 8*x + 32*y + 128*z)));
            }
    save(entries);
    ASSERT_TRUE(store.open(file, 2));
    EXPECT_NEAR(store.sample(100, -20, 4, 0, 1), 92.f/255, 1e-6f);
    EXPECT_NEAR(store.sample(100.25f, -20.25f, 4.25f, 0, 1), 118.f/255, 1e-6f);
    EXPECT_FLOAT_EQ(store.sample(99.5f, -20.5f, 3.5f, 0, 1), 8.f/255);
    EXPECT_FLOAT_EQ(store.sample(100.5f, -19.5f, 4.5f, 0, 1), 176.f/255);
}

TEST_F(VoxelMasksTest, RawChannelsAreIndependentAcrossGroupsAndSupportIsAuthoritative) {
    header.groups = 2;
    Page p = single(0,255);
    p.bytes[1] = 255;
    p.bytes[2] = 23;
    p.bytes[3] = 128;
    p.bytes[4] = 255; // Nonzero data outside support must never leak.
    save({{{},p}, {{0,0,0,1},single(0,33)}});
    ASSERT_TRUE(store.open(file));
    const unsigned weights[] = {255,255,23,128,33,0,0,0,0};
    for (unsigned i = 0; i < 9; ++i)
        EXPECT_FLOAT_EQ(store.sample(.5f,.5f,.5f,i,1), float(weights[i])/255);
    EXPECT_FLOAT_EQ(store.sample(1.5f,.5f,.5f,0,1),0);
    EXPECT_FLOAT_EQ(store.sample(1.f,.5f,.5f,0,1),.5f);
}

TEST_F(VoxelMasksTest, BC7ColormapCacheStoresOnlyEncodedBytesAndSlotLinks) {
    std::memcpy(header.magic,"VVC1",4);
    header.surface=1;
    header.codec=1;
    Page a;
    a.support=1;
    a.height[0]=512;
    for (unsigned i=0;i<4;++i) a.bytes[16*i]=64;
    Page b=a;
    b.bytes[63]=73;
    const Key other{1,0,0,0};
    save({{{},a},{other,b}});
    ASSERT_TRUE(store.openColor(file,1));
    EXPECT_EQ(store.stats().ram,104u+3*sizeof(uint32_t));
    Page out;
    ASSERT_TRUE(store.read({},out));
    out.bytes[255]=42;
    ASSERT_TRUE(store.read({},out));
    EXPECT_EQ(out.bytes[255],0);
    EXPECT_EQ(out.height[0],512);
    ASSERT_TRUE(store.read(other,out));
    EXPECT_EQ(out.bytes[63],73);
    ASSERT_TRUE(store.read({},out));
    EXPECT_EQ(out.bytes[63],0);
    EXPECT_EQ(store.stats().hits,1u);
    EXPECT_EQ(store.stats().evictions,2u);
}

TEST_F(VoxelMasksTest, BC7ModeSixAnchorEndpointsAndIndexOrderMatchIndependentDecoder) {
    header.codec = 1;
    // Pillow BCN mode 7. Distinct p-bits, indices 0..15, XZ plane at Y=2.
    const uint8_t block[]{64,192,31,244,3,2,254,31,17,50,84,118,152,186,220,254};
    Page p;
    for (unsigned i = 0; i < 4; ++i)
        std::memcpy(&p.bytes[16*i],block,sizeof(block));
    p.support = uint64_t(0xffff) << 32;
    save({{{},p}});
    ASSERT_TRUE(store.open(file));
    const uint8_t expected[][4] = {
        {0,64,128,254},{16,68,120,242},{36,73,110,227},{52,77,102,215},
        {68,81,94,203},{84,85,86,191},{104,90,76,176},{120,94,68,164},
        {135,97,61,153},{151,101,53,141},{171,106,43,126},{187,110,35,114},
        {203,114,27,102},{219,118,19,90},{239,123,9,75},{255,127,1,63}};
    for (int n = 0; n < 16; ++n)
        for (unsigned c = 0; c < 4; ++c)
            EXPECT_FLOAT_EQ(store.sample(float(n%4)+.5f,2.5f,float(n/4)+.5f,c,1),
                            float(expected[n][c])/255);
    EXPECT_FLOAT_EQ(store.sample(3.5f,1.5f,3.5f,0,1),0);
}

TEST_F(VoxelMasksTest, SurfaceInterpolatesHeightAcrossXAndYChunkBoundary) {
    header.surface = 1;
    Page left = single(51, 100), right = single(0, 200);
    left.height[3] = 3584; // y=3.5
    right.height[0] = 512; // y=4.5
    save({{{0,0,0,0},left}, {{1,1,0,0},right}});
    ASSERT_TRUE(store.open(file));
    EXPECT_NEAR(store.sample(4.f,4.f,.5f,0,.1f),150.f/255,1e-6f);
    EXPECT_FLOAT_EQ(store.sample(4.f,4.5f,.5f,0,.1f),0);
    EXPECT_FLOAT_EQ(store.sample(4.f,3.5f,.5f,0,.1f),0);
}

TEST_F(VoxelMasksTest, TerrainTransactionsUndoRedoAndReopenDoNotMoveSurfaceMask) {
    using namespace compute::svo;
    header.surface = 1;
    header.pitch = 2;
    header.lod = 3;
    auto page = single(16, 255);
    page.height[0] = 1536; // Original world height 3, cell [2,4).
    save({{{},page}});
    ASSERT_TRUE(store.open(file));
    TerrainStore terrain;
    ASSERT_TRUE(terrain.open(dir));
    ASSERT_TRUE(terrain.bindGrid({128,32,128,0,0,0,.25f}));
    auto edit = [&](float y) {
        auto tx = terrain.beginInteractive();
        ASSERT_TRUE(tx);
        TerrainPage tile{{1,{0,0,0,0},0,0,TerrainKind::Height,TerrainOp::Union,0,y,y},
                         std::vector<uint8_t>(4096)};
        for (size_t i = 0; i < tile.bytes.size(); i += sizeof(y))
            std::memcpy(tile.bytes.data() + i,&y,sizeof(y));
        ASSERT_TRUE(tx->put(tile));
        ASSERT_TRUE(tx->commit());
    };
    auto verify = [&](float height, float expected) {
        TerrainPage tile;
        ASSERT_EQ(terrain.lookup(1,TerrainKind::Height,{0,0,0,0},tile),VoxelRead::Ready);
        float y;
        std::memcpy(&y,tile.bytes.data(),sizeof(y));
        ASSERT_EQ(y,height);
        EXPECT_FLOAT_EQ(store.sample(1,y,1,0,.2f),expected);
        EXPECT_FLOAT_EQ(store.sample(1,3,1,0,.2f),1);
    };
    edit(3); verify(3,1);
    edit(3.125f); verify(3.125f,1);
    edit(2.875f); verify(2.875f,1);
    edit(3.5f); verify(3.5f,0);
    EXPECT_FLOAT_EQ(store.sample(1,3.5f,1,0,.7f),1);
    edit(2.5f); verify(2.5f,0);
    edit(7); verify(7,0);
    edit(3); verify(3,1);
    edit(.25f); verify(.25f,0);
    ASSERT_TRUE(terrain.undo()); verify(3,1);
    ASSERT_TRUE(terrain.redo()); verify(.25f,0);
    terrain.close();
    ASSERT_TRUE(terrain.open(dir));
    ASSERT_TRUE(store.open(file));
    verify(.25f,0);
}

TEST_F(VoxelMasksTest, SparseMissDoesNotAllocateOrDisplaceAndEvictionRestoresFromDisk) {
    save({{{},single(0,99)}, {{1,0,0,0},single(0,55)}});
    ASSERT_TRUE(store.open(file,1));
    Page p;
    ASSERT_TRUE(store.read({},p));
    ASSERT_EQ(p.bytes[0],99);
    const auto warm = store.stats();
    EXPECT_FALSE(store.read({-1,0,0,0},p));
    EXPECT_EQ(store.stats().reads,warm.reads);
    EXPECT_EQ(store.stats().ram,warm.ram);
    ASSERT_TRUE(store.read({},p));
    EXPECT_GT(store.stats().hits,warm.hits);
    ASSERT_TRUE(store.read({1,0,0,0},p));
    EXPECT_EQ(p.bytes[0],55);
    ASSERT_TRUE(store.read({},p));
    EXPECT_EQ(p.bytes[0],99);
    EXPECT_EQ(store.stats().ram,warm.ram);
    EXPECT_EQ(store.stats().evictions,2u);
    EXPECT_EQ(store.stats().reads,3u);
    EXPECT_EQ(store.stats().disk,fs::file_size(file));
}

TEST_F(VoxelMasksTest, EmptyDatasetHasNoPayloadAndReadsZero) {
    save({});
    ASSERT_TRUE(store.open(file));
    EXPECT_TRUE(store.index().empty());
    EXPECT_FLOAT_EQ(store.sample(0,0,0,0,1),0);
    EXPECT_EQ(store.stats().reads,0u);
    EXPECT_EQ(store.stats().ram,0u);
    EXPECT_EQ(fs::file_size(file),sizeof(Header));
}

TEST_F(VoxelMasksTest, RejectMalformedHeaderDuplicateKeysAndTruncatedPayload) {
    auto p = single(0,255);
    header.pitch = std::numeric_limits<float>::quiet_NaN();
    save({{{},p}});
    EXPECT_FALSE(store.open(file));
    header.pitch = 1;
    save({{{},p},{{},p}});
    EXPECT_FALSE(store.open(file));
    save({{{0,0,0,1},p}});
    EXPECT_FALSE(store.open(file));
    save({{{},p}});
    fs::resize_file(file,fs::file_size(file)-1);
    EXPECT_FALSE(store.open(file));
}

TEST_F(VoxelMasksTest, CorruptPageIsNotPublishedOrCached) {
    save({{{},single(0,255)}});
    std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
    f.seekp(-1,std::ios::end);
    f.put('X');
    f.close();
    ASSERT_TRUE(f);
    if (store.open(file)) { // Eager or lazy CRC verification must fail closed.
        Page p;
        EXPECT_FALSE(store.read({},p));
        EXPECT_GT(store.stats().errors,0u);
        EXPECT_FLOAT_EQ(store.sample(.5f,.5f,.5f,0,1),0);
        EXPECT_EQ(store.stats().hits,0u);
    }
}
}
