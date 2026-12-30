#include "editor/sculptPath.h"
#include <gtest/gtest.h>
#include <cstring>

namespace {
using namespace editor::sculpt;
struct SculptPath : testing::Test {
    VoxelEditGrid grid{2,2,2,-32,-32,-32,1};
    TerrainProgress progress;
    bool pending=false, gap=false, cliff=false, slope=false;
    TerrainSampler sample=[this](VoxelChunkKey k,uint8_t* out) {
        if(pending) return false;
        for(int i=0;i<32768;++i) {
            const int x=k.x*32+i%32-32, y=k.y*32+i/1024-32;
            const int height=cliff && x>0 ? -12 : (slope ? x : 0);
            out[i]=((!gap || std::abs(x)>3) && y<=height) ? 254 : 0;
        }
        return true;
    };
    TerrainDab brush{};
    Path path{grid,sample,progress,{},brush,1};
    TerrainHit tip{};
    void SetUp() override { path.brush.tool=TerrainTool::ClayBuild; }
    bool pick(float x,float dt=.02f) {
        return path.extend({{x,24,.2f},{0,-1,0},64,false,false,0,0,dt},tip,true);
    }
};

TEST_F(SculptPath, HeldClaySubdividesSlowFramesWithoutSpendingStallTime) {
    path.brush.strength=10;
    ASSERT_TRUE(pick(0,.8f));
    ASSERT_EQ(path.stroke.dabs.size(),5u);
    for(auto& d:path.stroke.dabs) {
        EXPECT_TRUE(d.surfaceClay);
        EXPECT_FLOAT_EQ(d.strength,.25f);
    }
    EXPECT_EQ(path.totalDabs,5u);
    ASSERT_TRUE(path.extend({{0,24,.2f},{0,-1,0},64,false,true,0,0,.1f},tip,true));
    ASSERT_EQ(path.stroke.dabs.size(),1u);
    EXPECT_EQ(path.stroke.dabs.front().tool,TerrainTool::Smooth);
    EXPECT_FALSE(path.stroke.dabs.front().surfaceClay);
    EXPECT_FLOAT_EQ(path.brush.strength,10.f);
}

TEST_F(SculptPath, PendingBeforeAndDuringStrokeBreaksPathWithoutRollback) {
    pending=true;
    ASSERT_TRUE(pick(-6));
    EXPECT_TRUE(path.stroke.dabs.empty());
    pending=false;
    ASSERT_TRUE(pick(-6));
    ASSERT_EQ(path.stroke.dabs.size(),1);
    pending=true;
    ASSERT_TRUE(pick(0));
    EXPECT_TRUE(path.stroke.dabs.empty());
    pending=false;
    ASSERT_TRUE(pick(8,.8f));
    ASSERT_EQ(path.stroke.dabs.size(),1);
    EXPECT_FLOAT_EQ(path.stroke.dabs.front().center.x,8);
    EXPECT_LE(path.stroke.dabs.front().strength,.02f);
}

TEST_F(SculptPath, LostHitCannotIntegrateTimeSpentWaiting) {
    gap=true;
    ASSERT_TRUE(pick(-8));
    ASSERT_TRUE(pick(0));
    EXPECT_TRUE(path.stroke.dabs.empty());
    ASSERT_TRUE(pick(8,.8f));
    ASSERT_EQ(path.stroke.dabs.size(),1);
    EXPECT_LE(path.stroke.dabs.front().strength,.02f);
}

TEST_F(SculptPath, AirGapAndCliffDiscardPartialInterpolation) {
    for(bool split : {true,false}) {
        gap=split;
        cliff=!split;
        path.havePrevious=false;
        ASSERT_TRUE(pick(-9));
        ASSERT_TRUE(pick(7));
        EXPECT_TRUE(path.stroke.dabs.empty());
        ASSERT_TRUE(pick(8));
        ASSERT_EQ(path.stroke.dabs.size(),1);
        EXPECT_FLOAT_EQ(path.stroke.dabs.front().center.x,8);
    }
}

TEST_F(SculptPath, ProjectionRemainsLockedAcrossSurfaceRevisionAndGap) {
    for(auto alignment : {BrushAlignment::Hit,BrushAlignment::Averaged,BrushAlignment::Live}) {
        path.frame={};
        path.havePrevious=false;
        path.brush.projection.ellipsoid=true;
        path.brush.projection.alignment=alignment;
        slope=false;
        ASSERT_TRUE(pick(-1));
        const auto first=tip.normal;
        ASSERT_GT(std::abs(first.y),.99f);
        gap=true;
        ASSERT_TRUE(pick(0));
        gap=false;
        slope=true;
        ASSERT_TRUE(pick(6));
        EXPECT_FLOAT_EQ(tip.point.x,6);
        if(alignment==BrushAlignment::Live) EXPECT_GT(std::abs(tip.normal.x),.5f);
        else {
            EXPECT_FLOAT_EQ(first.x,tip.normal.x);
            EXPECT_FLOAT_EQ(first.y,tip.normal.y);
            EXPECT_FLOAT_EQ(first.z,tip.normal.z);
        }
    }
}

TEST_F(SculptPath, PendingAveragingProbeCannotLockAPartialFrame) {
    // The center hits within the low X page. One ring probe crosses
    // into the high page, which is not yet available.
    auto terrain=sample;
    bool cold=true;
    sample=[&](VoxelChunkKey k,uint8_t* out) {
        if(cold && k.x>0) return false;
        return terrain(k,out);
    };
    path.brush.projection.ellipsoid=true;
    path.brush.projection.alignment=BrushAlignment::Averaged;
    ASSERT_TRUE(pick(-1.5f));
    EXPECT_TRUE(path.stroke.dabs.empty());
    EXPECT_EQ(path.totalDabs,0);
    cold=false;
    slope=true;
    ASSERT_TRUE(pick(6));
    ASSERT_EQ(path.stroke.dabs.size(),1);
    EXPECT_GT(std::abs(tip.normal.x),.5f);
}

TEST_F(SculptPath, ThinWallOpeningDoesNotPaintABridgeToTheBackWall) {
    sample=[](VoxelChunkKey k,uint8_t* out) {
        for(int i=0;i<32768;++i) {
            const int x=k.x*32+i%32-32, z=k.z*32+i/32%32-32;
            out[i]=((x==0 && std::abs(z)>2) || x>=9) ? 254 : 0;
        }
        return true;
    };
    auto through=[&](float z) {
        return path.extend({{-20,.1f,z},{1,0,0},64,false,false,0,0,.02f},tip,true);
    };
    ASSERT_TRUE(through(-6));
    ASSERT_NEAR(tip.point.x,-.5f,.01f);
    ASSERT_TRUE(through(0));
    EXPECT_TRUE(path.stroke.dabs.empty());
    ASSERT_TRUE(through(.5f));
    ASSERT_EQ(path.stroke.dabs.size(),1);
    EXPECT_NEAR(path.stroke.dabs.front().center.x,8.5f,.01f);
}

TEST_F(SculptPath, SphereUsesLiveHitsWithoutNormals) {
    ASSERT_TRUE(pick(6));
    const auto first=tip.point.y;
    slope=true;
    ASSERT_TRUE(pick(6));
    ASSERT_EQ(path.stroke.dabs.size(),1);
    EXPECT_NEAR(tip.point.y-first,6,.01f);
    EXPECT_FLOAT_EQ(tip.normal.y,0);
}
}
