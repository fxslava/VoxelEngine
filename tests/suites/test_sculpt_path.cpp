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
