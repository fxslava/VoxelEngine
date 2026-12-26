#include "compute/svo/terrainAuthoring.h"
#include <gtest/gtest.h>
#include <chrono>
#include <cstring>

namespace {
using namespace compute::svo;
constexpr int count=32768;
constexpr int idx(int x,int y,int z) { return x+32*z+1024*y; }
const VoxelEditGrid grid{2,2,2,-32,-32,-32,1};
struct VirtualVoxelStroke : testing::Test {
    std::filesystem::path dir=std::filesystem::temp_directory_path() /
        ("vox-stroke-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TerrainStore store;
    TerrainProgress progress;
    void SetUp() override {
        ASSERT_TRUE(store.open(dir,65536,1));
        ASSERT_TRUE(store.bindGrid(grid));
    }
    void TearDown() override {
        store.close();
        std::error_code ec;
        for(auto name:{"terrain.vta","terrain.vta.saving"}) std::filesystem::remove(dir/name,ec);
        std::filesystem::remove(dir,ec);
    }
    TerrainSampler sample=[this](VoxelChunkKey k,uint8_t* out) {
        for(int i=0;i<count;++i) {
            float y=(k.y*32+i/1024)*float(1<<k.lod)-32;
            out[i]=uint8_t(std::clamp(127.5f+(10-y)*63.5f/(1<<k.lod),0.f,254.f));
        }
        TerrainStack stack;
        auto status=store.read(k,stack,true);
        if(status!=VoxelRead::Missing && status!=VoxelRead::Ready) return false;
        for(auto& page:stack) {
            if(page->desc.kind!=TerrainKind::Voxel) return false;
            for(int i=0;i<count;++i) if(page->bytes[count+i]) out[i]=page->bytes[i];
        }
        return true;
    };
};

TEST_F(VirtualVoxelStroke, NearestSurfaceMissAndPending) {
    TerrainHit h{};
    ASSERT_EQ(raycastTerrain(grid,sample,{0,50,0},{0,-5,0},100,h),TerrainRay::Hit);
    EXPECT_NEAR(h.distance,40,1e-4);
    EXPECT_NEAR(h.normal.y,1,1e-4);
    EXPECT_EQ(raycastTerrain(grid,sample,{31.5f,50,0},{0,-1,0},100,h),TerrainRay::Miss);
    EXPECT_EQ(raycastTerrain(grid,sample,{0,50,0},{0,-1,0},30,h),TerrainRay::Miss);
    EXPECT_EQ(raycastTerrain(grid,[](auto,auto*){return false;},{0,50,0},{0,-1,0},100,h),TerrainRay::Pending);
    EXPECT_EQ(raycastTerrain(grid,sample,{0,50,0},{0,0,0},100,h),TerrainRay::Miss);
}

TEST_F(VirtualVoxelStroke, InteractiveNoOpAndWithdrawalKeepHeldSnapshotImmutable) {
    TerrainDab d{};
    d.radius=4; d.hardness=1; d.tool=TerrainTool::Subtract;
    auto tx=store.beginInteractive();
    ASSERT_TRUE(tx);
    const VoxelChunkKey q{0,1,1,1};
    const TerrainBounds box{{-4,-4,-4},{4,4,4}};
    uint64_t rev=0;
    ASSERT_TRUE(tx->preview(&rev,&box,&q));
    EXPECT_GT(rev,0u);
    EXPECT_FALSE(store.occupied(q));
    for(int i=0;i<3;++i) {
        ASSERT_TRUE(stageVoxel(store,*tx,{2,100,{d}},sample,progress)) << progress.message;
        EXPECT_EQ(progress.finePages,i==0?8u:0u);
        const auto previous=rev;
        ASSERT_TRUE(tx->preview(&rev,&box,&q));
        EXPECT_GT(rev,previous);
        EXPECT_EQ(store.revision(q),rev);
        for(unsigned l=1;l<=10;++l)
            EXPECT_EQ(store.revision({l,q.x>>l,q.y>>l,q.z>>l}),rev) << "cascade " << l;
        EXPECT_EQ(store.stats().previewBytes,18*65536u);
    }
    TerrainStack held;
    ASSERT_EQ(store.read(q,held),VoxelRead::Ready);
    ASSERT_EQ(held.size(),1u);
    tx.reset();
    EXPECT_FALSE(store.occupied(q));
    EXPECT_GT(store.revision(q),rev);
    EXPECT_EQ(store.stats().previewBytes,0u);
    EXPECT_EQ(store.stats().diskBytes,0u);
    EXPECT_EQ(held.front()->bytes[0],0);
}

TEST_F(VirtualVoxelStroke, OverlappingDragPreviewsAreVisibleToQueriesAndReversible) {
    TerrainDab d{};
    d.radius=4; d.hardness=1; d.tool=TerrainTool::Subtract;
    auto query=[&](float x,float expected) {
        TerrainHit h{};
        ASSERT_EQ(raycastTerrain(grid,sample,{x,0,0},{0,1,0},30,h),TerrainRay::Hit);
        EXPECT_NEAR(h.point.y,expected,1e-3);
    };
    for(bool commit:{false,true}) {
        auto tx=store.begin();
        ASSERT_NE(tx,nullptr);
        for(int i=-3;i<=3;i+=3) {
            d.center.x=float(i);
            ASSERT_TRUE(stageVoxel(store,*tx,{2,100,{d}},sample,progress)) << progress.message;
            ASSERT_GT(progress.finePages,0u);
            EXPECT_EQ(progress.ancestors,10);
            ASSERT_TRUE(tx->preview());
            EXPECT_EQ(store.generation(),0);
            query(d.center.x,4);
            EXPECT_LE(store.stats().ramBytes,65536u);
        }
        // Repeating a saturated dab is allowed and produces no new work.
        ASSERT_TRUE(stageVoxel(store,*tx,{2,100,{d}},sample,progress)) << progress.message;
        EXPECT_EQ(progress.finePages,0);
        if(commit) ASSERT_TRUE(tx->commit());
        else {
            tx.reset();
            query(0,10);
            EXPECT_FALSE(store.occupied({0,1,1,1}));
        }
    }
    EXPECT_EQ(store.generation(),1);
    ASSERT_TRUE(store.undo());
    query(0,10);
    store.close();
    ASSERT_TRUE(store.open(dir,65536,1));
    ASSERT_TRUE(store.redo());
    query(-3,4);
    query(3,4);
}

TEST_F(VirtualVoxelStroke, TunnelAcrossEightPagesOneUndoUniqueAncestors) {
    TerrainStroke stroke{2,100,{}};
    TerrainDab d{};
    d.radius=5; d.hardness=1; d.tool=TerrainTool::Subtract;
    for(int x=-20;x<=20;x+=2) { d.center.x=float(x); stroke.dabs.push_back(d); }
    ASSERT_TRUE(sculptVoxel(store,stroke,sample,progress)) << progress.message;
    EXPECT_EQ(store.generation(),1);
    EXPECT_EQ(progress.finePages,8);
    EXPECT_EQ(progress.ancestors,10);
    TerrainHit h{};
    ASSERT_EQ(raycastTerrain(grid,sample,{0,0,0},{0,1,0},30,h),TerrainRay::Hit);
    EXPECT_NEAR(h.point.y,5,1e-3);
    EXPECT_NEAR(h.normal.y,-1,.1);
    ASSERT_EQ(raycastTerrain(grid,sample,{0,27,0},{0,-1,0},55,h),TerrainRay::Hit);
    EXPECT_NEAR(h.point.y,10,1e-3);
    TerrainPage page;
    ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,{0,1,1,1},page),VoxelRead::Ready);
    EXPECT_EQ(page.bytes[count],255);
    EXPECT_EQ(page.bytes[0],0);
    EXPECT_EQ(page.bytes[count+idx(0,10,0)],0);
    const auto saved=page.bytes;
    ASSERT_TRUE(store.undo());
    EXPECT_FALSE(store.occupied({0,1,1,1}));
    ASSERT_EQ(raycastTerrain(grid,sample,{0,0,0},{0,1,0},30,h),TerrainRay::Hit);
    EXPECT_NEAR(h.point.y,10,1e-3);
    store.close();
    ASSERT_TRUE(store.open(dir,65536,1));
    ASSERT_TRUE(store.redo());
    ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,{0,1,1,1},page),VoxelRead::Ready);
    EXPECT_EQ(saved,page.bytes);
    ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,{1,0,0,0},page),VoxelRead::Ready);
    EXPECT_EQ(page.bytes[idx(16,16,16)],0);
    EXPECT_EQ(page.bytes[count+idx(16,16,16)],255);
}

TEST_F(VirtualVoxelStroke, SmoothUsesOriginalNeighborOnBothSides) {
    auto step=[](VoxelChunkKey key,uint8_t* values) {
        std::memset(values,key.x?0:248,count);
        return true;
    };
    TerrainDab d{};
    d.tool=TerrainTool::Smooth; d.center={0,6,6}; d.radius=2; d.hardness=1;
    ASSERT_TRUE(sculptVoxel(store,{3,20,{d}},step,progress)) << progress.message;
    TerrainPage p;
    ASSERT_EQ(store.lookup(3,TerrainKind::Voxel,{0,0,1,1},p),VoxelRead::Ready);
    EXPECT_EQ(p.bytes[idx(31,6,6)],217);
    ASSERT_EQ(store.lookup(3,TerrainKind::Voxel,{0,1,1,1},p),VoxelRead::Ready);
    EXPECT_EQ(p.bytes[idx(0,6,6)],31);
}

TEST_F(VirtualVoxelStroke, AllToolsCommitOrRollBackWhenCancelled) {
    TerrainDab d{};
    d.radius=3; d.center={6,10,7}; d.reference=12; d.hardness=.5f;
    for(auto tool:{TerrainTool::Add,TerrainTool::Subtract,TerrainTool::Noise,TerrainTool::Stamp,
                   TerrainTool::Smooth,TerrainTool::Inflate,TerrainTool::Deflate,TerrainTool::Flatten}) {
        d.tool=tool;
        ASSERT_TRUE(sculptVoxel(store,{4,100,{d}},sample,progress)) << int(tool)<<" "<<progress.message;
        EXPECT_EQ(progress.ancestors,10);
        ASSERT_TRUE(store.undo());
    }
    auto generation=store.generation();
    d.tool=TerrainTool::Add;
    ASSERT_FALSE(sculptVoxel(store,{4,100,{d}},[&](auto k,auto* p){
        if(k.lod==2) progress.cancel=true;
        return sample(k,p);
    },progress));
    EXPECT_EQ(store.generation(),generation);
    progress.cancel=false;
    EXPECT_FALSE(sculptVoxel(store,{4,100,{d}},[](auto,auto*){return false;},progress));
    EXPECT_EQ(store.generation(),generation);
}
} // namespace
namespace {
TEST_F(VirtualVoxelStroke, FailedDeviceDispatchDoesNotPublishOrSubstituteHostArithmetic) {
    TerrainDab d{};
    d.center={-16,-16,-16};
    d.tool=TerrainTool::Smooth;
    int submitted=0;
    TerrainStroke stroke{4,100,{d}};
    stroke.dispatch=[&](const TerrainKernelInput& cmd) {
        ++submitted;
        EXPECT_EQ(cmd.neighbors,42u);
        EXPECT_EQ(cmd.pitch,1);
        EXPECT_EQ(cmd.origin.x,-32);
        EXPECT_FALSE(cmd.height);
        return false;
    };
    EXPECT_FALSE(sculptVoxel(store,stroke,sample,progress));
    EXPECT_EQ(submitted,1);
    EXPECT_EQ(store.generation(),0);
    EXPECT_EQ(progress.message,"Private GPU voxel brush failed");
}
} // namespace
