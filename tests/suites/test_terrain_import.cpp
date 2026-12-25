#include "compute/svo/terrainAuthoring.h"
#include <gtest/gtest.h>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>

namespace {
using namespace compute::svo;
namespace fs = std::filesystem;
class TerrainImportTest : public testing::Test {
protected:
    TerrainStore store;
    TerrainImport source;
    TerrainProgress progress;
    fs::path directory;
    VoxelEditGrid grid{4,5,3,-50,-15,-40,1};
    void SetUp() override {
        directory=fs::temp_directory_path()/("vta-import-"+std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        ASSERT_TRUE(fs::create_directory(directory));
        ASSERT_TRUE(store.open(directory,4096,1));
        ASSERT_TRUE(store.bindGrid(grid));
        source.path=directory/"tiny.r32";
        source.x=-50;
        source.z=-40;
        source.extentX=64;
        source.extentZ=32;
        source.width=3;
        source.height=2;
        source.offset=10;
        source.scale=8;
        source.bottom=-4;
        write({.25f,.50f,.75f,.5f,.75f,1});
    }
    void write(std::initializer_list<float> values) {
        std::ofstream out(source.path,std::ios::binary);
        for (auto v:values) out.write(reinterpret_cast<const char*>(&v),4);
    }
    float sample(int x,int z,unsigned lod=0) {
        TerrainPage page;
        EXPECT_EQ(store.lookup(source.layer,TerrainKind::Height,{lod,x/32,0,z/32},page),VoxelRead::Ready);
        if (page.bytes.empty()) return TerrainHole;
        float h;
        std::memcpy(&h,page.bytes.data()+4*((x%32)+(z%32)*32),4);
        return h;
    }
    void TearDown() override {
        store.close();
        std::error_code ec;
        fs::remove_all(directory,ec);
    }
};

TEST_F(TerrainImportTest, EndpointsPitchAndFilteredLevelsRemainAfterSourceRemoval) {
    ASSERT_TRUE(importTerrain(store,source,progress)) << progress.message;
    EXPECT_EQ(progress.minimum,.25f);
    EXPECT_EQ(progress.maximum,1);
    EXPECT_EQ(progress.finePages,6u);
    EXPECT_EQ(progress.ancestors,11u);
    EXPECT_EQ(store.stats().ramBytes,0u);
    ASSERT_TRUE(fs::remove(source.path));
    store.close();
    ASSERT_TRUE(store.open(directory,4096,1));
    for (int x=0;x<=64;++x) for (int z=0;z<=32;++z)
        EXPECT_EQ(sample(x,z),12.f+(x+z)/16.f);
    EXPECT_EQ(sample(65,32),TerrainHole);
    EXPECT_EQ(sample(15,0,1),12.f+31.f/16.f);
    EXPECT_EQ(sample(16,0,1),12.f+33.f/16.f);
    EXPECT_EQ(sample(0,0,5),12.f+31.f/16.f);
    EXPECT_EQ(sample(1,0,5),12.f+63.f/16.f);
    EXPECT_EQ(sample(2,1,5),18.f);
    for (unsigned lod=6;lod<=10;++lod)
        EXPECT_GE(sample(0,0,lod),12.f);
    EXPECT_TRUE(store.occupied({0,2,1,1}));
    EXPECT_FALSE(store.occupied({0,2,2,1}));
}

TEST_F(TerrainImportTest, AxisSwapBigEndianCenterSamplingAndNearest) {
    const unsigned char values[]={0,0,0x80,0,0xff,0xff,0x40,0};
    std::ofstream(source.path,std::ios::binary).write(reinterpret_cast<const char*>(values),sizeof(values));
    source.width=source.height=2;
    source.bigEndian=source.unsigned16=source.transpose=source.flipX=source.centers=true;
    source.scale=65535;
    source.offset=0;
    ASSERT_TRUE(importTerrain(store,source,progress));
    EXPECT_EQ(sample(0,0),65535);
    EXPECT_EQ(sample(64,0),0);
    EXPECT_EQ(sample(64,32),32768);
    EXPECT_FLOAT_EQ(sample(32,16),(65535+32768+16384)/4.f);
    source.nearest=true;
    ASSERT_TRUE(importTerrain(store,source,progress));
    EXPECT_EQ(sample(32,16),16384);
}

TEST_F(TerrainImportTest, RejectMalformedEvenWhenUnsampledAndRollbackCancelledProjection) {
    ASSERT_TRUE(importTerrain(store,source,progress));
    const auto before=store.stats().diskBytes;
    source.extentX=1;
    write({0,1,2,3});
    EXPECT_FALSE(importTerrain(store,source,progress));
    write({0,1,2,3,4,5,6});
    EXPECT_FALSE(importTerrain(store,source,progress));
    write({0,std::numeric_limits<float>::quiet_NaN(),2,3,4,5});
    EXPECT_FALSE(importTerrain(store,source,progress));
    source.extentX=64;
    unsigned hits=0;
    EXPECT_FALSE(importTerrain(store,source,progress,[&](float,float,float& h) {
        if (++hits==1050) progress.cancel=true;
        h=3;
        return true;
    }));
    EXPECT_EQ(store.generation(),1u);
    EXPECT_EQ(store.stats().diskBytes,before);
    EXPECT_EQ(sample(0,0),12.f);
}

TEST_F(TerrainImportTest, ExplicitProjectionHolesAndLocalReclassification) {
    ASSERT_TRUE(importTerrain(store,source,progress,[](float x,float z,float& h) {
        h=x>0 ? TerrainHole : 10-x+z/10;
        return true;
    }));
    EXPECT_EQ(sample(0,0),56.f);
    EXPECT_EQ(sample(51,0),TerrainHole);
    EXPECT_TRUE(store.occupied({0,0,2,0}));
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    TerrainPage page;
    ASSERT_EQ(tx->lookup(1,TerrainKind::Height,{0,0,0,0},page),VoxelRead::Ready);
    std::fill(page.bytes.begin(),page.bytes.end(),uint8_t{});
    ASSERT_TRUE(putHeightTile(*tx,grid,page));
    progress.ancestors=0;
    ASSERT_TRUE(filterHeightAncestors(*tx,grid,1,{{0,0,2,0},{0,0,0,0}},progress));
    EXPECT_EQ(progress.ancestors,10u);
    ASSERT_TRUE(tx->commit());
    EXPECT_FALSE(store.occupied({0,0,2,0}));
    EXPECT_EQ(sample(0,0,5),0);
    EXPECT_GT(sample(1,0,5),0);
}
} // namespace
