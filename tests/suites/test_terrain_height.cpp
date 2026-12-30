#include "compute/svo/terrainAuthoring.h"
#include "compute/svo/terrainRepresentation.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>

namespace {
using namespace compute::svo;
namespace fs = std::filesystem;
class TerrainHeightTest : public testing::Test {
protected:
    TerrainStore store;
    TerrainProgress progress;
    VoxelEditGrid grid{4,5,3,-32,-32,-32,1};
    fs::path directory;
    TerrainStroke stroke;
    void SetUp() override {
        directory=fs::temp_directory_path()/("vta-sculpt-"+std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        ASSERT_TRUE(fs::create_directory(directory));
        ASSERT_TRUE(store.open(directory,4096,1));
        ASSERT_TRUE(store.bindGrid(grid));
        stroke.dabs.emplace_back();
    }
    void TearDown() override {
        store.close();
        std::error_code ec;
        fs::remove_all(directory,ec);
    }
    void patch(float h, uint64_t layer=1, float bottom=-10) {
        TerrainImport source;
        source.layer=layer;
        source.x=source.z=-32;
        source.extentX=127;
        source.extentZ=95;
        source.bottom=bottom;
        ASSERT_TRUE(importTerrain(store,source,progress,[h](float,float,float& v) {
            v=h; return true;
        })) << progress.message;
    }
    float sample(int x,int z,uint32_t lod=0,uint64_t layer=1) {
        const int u=(x+32)>>lod,v=(z+32)>>lod;
        TerrainPage page;
        EXPECT_EQ(store.lookup(layer,TerrainKind::Height,{lod,u>>5,0,v>>5},page),VoxelRead::Ready);
        if (page.bytes.size()!=4096) return TerrainHole;
        float h;
        std::memcpy(&h,page.bytes.data()+4*((u&31)+32*(v&31)),4);
        return h;
    }
};

TEST_F(TerrainHeightTest, ChunkDiagnosticsSeparateSlopesCavesAndDetachedRoofs) {
    patch(10);
    using Kind=ChunkRepresentation;
    representation::Column column;
    EXPECT_EQ(column.inspect(store,store,1,1,1,false),Kind::Height);
    EXPECT_EQ(column.inspect(store,store,1,1,1,true),Kind::Protected);
    constexpr size_t n=VoxelDataProvider::pageBytes;
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    for(int x=0;x<3;++x) {
        TerrainPage page{{2,{0,x,1,1},1,1,TerrainKind::Voxel,TerrainOp::Masked},
                         std::vector<uint8_t>(2*n)};
        for(int i=0;i<1024;++i) {
            for(int y=7;y<=16;++y) {
                auto k=i+1024*y;
                page.bytes[k]=terrainHeight(10.f+(i%32)*.125f,float(y),1.f);
                page.bytes[n+k]=255;
            }
            if(x==1) {
                // A horizontal cave floor with a roof above.
                page.bytes[i+1024*8]=0;
            }
            if(x==2) {
                // A floating solid above the visible terrain.
                page.bytes[i+1024*22]=255;
                page.bytes[n+i+1024*22]=255;
            }
        }
        ASSERT_TRUE(tx->put(page));
    }
    ASSERT_TRUE(tx->commit());
    EXPECT_EQ(column.inspect(store,store,1,0,1,false),Kind::Convertible);
    EXPECT_NEAR(column.surface[24],13,.02);
    EXPECT_EQ(column.inspect(store,store,1,1,1,false),Kind::Protected);
    EXPECT_EQ(column.inspect(store,store,1,2,1,false),Kind::Protected);
    TerrainLayerSettings lock;
    lock.locked=true;
    ASSERT_TRUE(store.configureLayer(2,lock));
    EXPECT_EQ(column.inspect(store,store,1,0,1,false),Kind::Protected);
}

TEST_F(TerrainHeightTest, MixedChunkStrokeConvertsOnlySafeSamplesWithAtomicHistory) {
    patch(10);
    constexpr size_t n=VoxelDataProvider::pageBytes;
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    TerrainPage slope{{2,{0,0,1,1},1,1,TerrainKind::Voxel,TerrainOp::Masked},
                      std::vector<uint8_t>(2*n)};
    for(int y=7;y<=16;++y) {
        auto k=31+32*10+1024*y;
        slope.bytes[k]=terrainHeight(12,float(y),1);
        slope.bytes[n+k]=255;
    }
    TerrainPage parent{{2,{1,0,0,0},0,1,TerrainKind::Voxel,TerrainOp::Masked},
                       std::vector<uint8_t>(2*n)};
    parent.bytes[n+15+32*21+1024*21]=255;
    const auto unrelated=7+32*22+1024*21;
    parent.bytes[n+unrelated]=255;
    parent.bytes[unrelated]=91;
    TerrainPage cave{{2,{0,1,1,1},1,1,TerrainKind::Voxel,TerrainOp::Masked},
                     std::vector<uint8_t>(2*n)};
    cave.bytes[n+32*10+1024*3]=255;
    ASSERT_TRUE(tx->put(slope));
    ASSERT_TRUE(tx->put(parent));
    ASSERT_TRUE(tx->put(cave));
    ASSERT_TRUE(tx->commit());
    const auto revision=store.generation();
    auto& d=stroke.dabs.front();
    d.center={-1,12,10};
    d.radius=5;
    d.hardness=1;
    d.strength=1;
    bool converted=false,protectedArea=false;
    stroke.heightGuard.report=[&](const auto& cell) {
        converted|=cell.kind==ChunkRepresentation::Converted;
        protectedArea|=cell.kind==ChunkRepresentation::Protected;
    };
    ASSERT_TRUE(sculptHeight(store,stroke,progress)) << progress.message;
    EXPECT_TRUE(converted);
    EXPECT_TRUE(protectedArea);
    EXPECT_GE(progress.scratchPeak,2*n);
    EXPECT_EQ(store.generation(),revision+1);
    EXPECT_NEAR(sample(-1,10),13,.02);
    EXPECT_FLOAT_EQ(sample(0,10),10);
    TerrainPage restored;
    EXPECT_EQ(store.lookup(2,TerrainKind::Voxel,slope.desc.key,restored),VoxelRead::Missing);
    ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,parent.desc.key,restored),VoxelRead::Ready);
    EXPECT_EQ(restored.bytes[n+15+32*21+1024*21],0);
    EXPECT_EQ(restored.bytes[n+unrelated],255);
    EXPECT_EQ(restored.bytes[unrelated],91);
    ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,cave.desc.key,restored),VoxelRead::Ready);
    EXPECT_EQ(restored.bytes,cave.bytes);
    ASSERT_TRUE(store.undo());
    EXPECT_FLOAT_EQ(sample(-1,10),10);
    ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,slope.desc.key,restored),VoxelRead::Ready);
    EXPECT_EQ(restored.bytes,slope.bytes);
    ASSERT_TRUE(store.redo());
    EXPECT_NEAR(sample(-1,10),13,.02);
}

TEST_F(TerrainHeightTest, RoofAcrossVerticalPageBoundaryIsProtected) {
    patch(30);
    constexpr size_t n=VoxelDataProvider::pageBytes;
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    TerrainPage roof{{2,{0,1,2,1},2,1,TerrainKind::Voxel,TerrainOp::Masked},
                     std::vector<uint8_t>(2*n)};
    roof.bytes[0]=roof.bytes[n]=255;
    ASSERT_TRUE(tx->put(roof));
    ASSERT_TRUE(tx->commit());
    representation::Column column;
    EXPECT_EQ(column.inspect(store,store,1,1,1,false),ChunkRepresentation::Protected);
    auto& d=stroke.dabs.front();
    d.center={12,30,10};
    d.strength=1;
    d.radius=4;
    stroke.heightGuard.external=[](int,int){return false;};
    auto generation=store.generation();
    EXPECT_FALSE(sculptHeight(store,stroke,progress));
    EXPECT_EQ(store.generation(),generation);
    EXPECT_FLOAT_EQ(sample(12,10),30);
}

TEST_F(TerrainHeightTest, StationaryFramesAreLocalImmediateAndDurableOnce) {
    patch(10);
    const auto disk=store.stats().diskBytes;
    const auto writes=store.stats().writes;
    auto& d=stroke.dabs.front();
    d.center={4,10,4}; d.strength=frameStrength(d,false,.02f); d.radius=2;
    auto tx=store.beginInteractive();
    ASSERT_TRUE(tx);
    const VoxelChunkKey q{0,1,1,1};
    uint64_t stamp=store.revision(q);
    const auto other=store.revision({0,3,1,2});
    TerrainStack held;
    for(int i=1;i<=110;++i) {
        ASSERT_TRUE(stageHeight(store,*tx,stroke,progress)) << progress.message;
        ASSERT_EQ(progress.finePages,1u);
        uint64_t rev=0;
        ASSERT_TRUE(tx->preview(&rev,&progress.changed,&q));
        ASSERT_GT(rev,stamp);
        ASSERT_EQ(store.revision(q),rev);
        for(unsigned l=1;l<=10;++l)
            EXPECT_EQ(store.revision({l,q.x>>l,q.y>>l,q.z>>l}),rev) << "cascade " << l;
        EXPECT_EQ(store.revision({0,3,1,2}),other);
        stamp=rev;
        EXPECT_NEAR(sample(4,4),10.+i*.02,1.e-4);
        EXPECT_EQ(fs::file_size(directory/"terrain.vta"),disk);
        EXPECT_EQ(store.stats().previewBytes,11*4096u);
        if(i==1) ASSERT_EQ(store.read(q,held),VoxelRead::Ready);
    }
    ASSERT_EQ(held.size(),1u);
    EXPECT_NEAR(held.front()->desc.maximum,10.02,1.e-5);
    ASSERT_TRUE(tx->commit());
    EXPECT_EQ(store.stats().writes-writes,11u);
    EXPECT_EQ(store.stats().previewBytes,0u);
    store.close();
    ASSERT_TRUE(store.open(directory));
    EXPECT_NEAR(sample(4,4),12.2,1.e-4);
    ASSERT_TRUE(store.undo());
    EXPECT_EQ(sample(4,4),10.f);
    ASSERT_TRUE(store.redo());
    EXPECT_NEAR(sample(4,4),12.2,1.e-4);
}

TEST(TerrainFrameStrength, ElapsedTimeAndStamp) {
    TerrainDab d{};
    for(int n:{30,60,120}) {
        const float dt=1.f/n;
        d.tool=TerrainTool::Raise;
        EXPECT_NEAR(n*frameStrength(d,false,dt),d.strength,1.e-6f);
        d.tool=TerrainTool::Add;
        EXPECT_NEAR(std::pow(1.-frameStrength(d,true,dt),n),std::exp(-1.),1.e-6);
        d.tool=TerrainTool::Stamp;
        EXPECT_EQ(frameStrength(d,false,dt),d.strength);
        EXPECT_EQ(frameStrength(d,true,dt),d.strength);
    }
}

TEST_F(TerrainHeightTest, DragPreviewsAcrossBoundaryThenCancelOrCommitOnce) {
    patch(28);
    const auto generation=store.generation();
    const auto disk=store.stats().diskBytes;
    auto& d=stroke.dabs.front();
    d.center={0,28,0}; d.strength=4; d.radius=5; d.hardness=1;
    const VoxelChunkKey gained{0,1,2,1};
    uint64_t stamp=store.revision(gained);
    for(bool commit:{false,true}) {
        auto tx=store.begin();
        ASSERT_NE(tx,nullptr);
        for(int update=1;update<=3;++update) {
            ASSERT_TRUE(stageHeight(store,*tx,stroke,progress)) << progress.message;
            EXPECT_EQ(progress.finePages,4u);
            EXPECT_EQ(progress.ancestors,10u);
            uint64_t visible=0;
            ASSERT_TRUE(tx->preview(&visible));
            EXPECT_EQ(store.generation(),generation);
            EXPECT_EQ(store.viewGeneration(),visible);
            EXPECT_GT(store.revision(gained),stamp);
            stamp=store.revision(gained);
            EXPECT_EQ(sample(-1,-1),28+4*update);
            EXPECT_EQ(sample(0,0),28+4*update);
            EXPECT_EQ(sample(0,0,1),28+4*update);
            EXPECT_GT(sample(0,0,10),28);
            EXPECT_LE(store.stats().ramBytes,4096u);
        }
        if(!commit) {
            // Esc during a later update withdraws all earlier previews.
            progress.cancel=true;
            EXPECT_FALSE(stageHeight(store,*tx,stroke,progress));
            tx.reset();
            progress.cancel=false;
            EXPECT_EQ(store.generation(),generation);
            EXPECT_EQ(store.stats().diskBytes,disk);
            EXPECT_GT(store.revision(gained),stamp);
            EXPECT_EQ(sample(0,0),28);
            EXPECT_EQ(sample(0,0,10),28);
        } else ASSERT_TRUE(tx->commit());
    }
    EXPECT_EQ(store.generation(),generation+1);
    store.close();
    ASSERT_TRUE(store.open(directory,4096,1));
    EXPECT_EQ(sample(0,0),40);
    ASSERT_TRUE(store.undo());
    EXPECT_EQ(sample(0,0),28);
    EXPECT_EQ(sample(0,0,10),28);
    ASSERT_TRUE(store.redo());
    EXPECT_EQ(sample(0,0),40);
}

TEST_F(TerrainHeightTest, VerticalCrossingReversibleAcrossColdRestartWithoutReplacingNeighborOrTunnel) {
    patch(28);
    patch(81,2,60);
    auto tx=store.begin();
    ASSERT_NE(tx,nullptr);
    TerrainPage cave;
    cave.desc={3,{0,1,1,1},1,2,TerrainKind::Voxel,TerrainOp::Subtract};
    cave.bytes.resize(65536,255);
    ASSERT_TRUE(tx->put(cave));
    ASSERT_TRUE(tx->commit());
    const auto revision=store.generation();
    const VoxelChunkKey gained{0,1,2,1};
    ASSERT_TRUE(store.occupied(gained)); // The stacked tile already owns Y2.
    TerrainStack before;
    ASSERT_EQ(store.read(gained,before,true),VoxelRead::Ready);
    ASSERT_EQ(before.size(),1u);
    EXPECT_EQ(before.front()->desc.layer,2u);
    auto& d=stroke.dabs.front();
    d.center={0,28,0}; d.strength=4; d.radius=5; d.hardness=1;
    stroke.dabs.push_back(d);
    ASSERT_TRUE(sculptHeight(store,stroke,progress)) << progress.message;
    EXPECT_EQ(progress.finePages,4u);
    EXPECT_EQ(progress.ancestors,10u);
    EXPECT_EQ(store.generation(),revision+1);
    EXPECT_EQ(sample(-1,-1),36);
    EXPECT_EQ(sample(0,0),36);
    EXPECT_EQ(sample(0,0,1),36);
    EXPECT_EQ(sample(6,0),28);
    EXPECT_EQ(sample(0,0,0,2),81);
    EXPECT_GT(store.revision(gained),revision);
    TerrainStack after;
    ASSERT_EQ(store.read(gained,after,true),VoxelRead::Ready);
    EXPECT_EQ(after.size(),2u);
    EXPECT_EQ(store.stats().ramBytes,0u);
    const auto root=sample(0,0,10);
    EXPECT_GT(root,28);
    store.close();
    ASSERT_TRUE(store.open(directory,4096,1));
    ASSERT_TRUE(store.undo());
    EXPECT_EQ(sample(0,0),28);
    EXPECT_EQ(sample(0,0,10),28);
    ASSERT_EQ(store.read(gained,after,true),VoxelRead::Ready);
    ASSERT_EQ(after.size(),1u);
    EXPECT_EQ(after[0]->desc.layer,2u);
    ASSERT_TRUE(store.redo());
    EXPECT_EQ(sample(0,0,10),root);
    TerrainPage tunnel;
    ASSERT_EQ(store.lookup(3,TerrainKind::Voxel,cave.desc.key,tunnel),VoxelRead::Ready);
    EXPECT_EQ(tunnel.bytes,cave.bytes);
}

TEST_F(TerrainHeightTest, SeamSmoothingUsesSameOriginalImpulseOnAllFourFaces) {
    patch(10);
    TerrainDab impulse;
    impulse.center={-1,10,-1};
    impulse.radius=.5f;
    impulse.strength=6;
    auto smooth=impulse;
    smooth.radius=4;
    smooth.hardness=1;
    smooth.strength=1;
    smooth.tool=TerrainTool::Smooth;
    stroke.dabs={impulse,smooth};
    ASSERT_TRUE(sculptHeight(store,stroke,progress)) << progress.message;
    EXPECT_EQ(sample(-1,-1),12);
    EXPECT_EQ(sample(-2,-1),11);
    EXPECT_EQ(sample(-1,-2),11);
    EXPECT_EQ(sample(0,-1),11);
    EXPECT_EQ(sample(-1,0),11);
    EXPECT_EQ(sample(0,0),10);
    EXPECT_EQ(sample(-1,-1,1),11);
    EXPECT_EQ(sample(0,-1,1),10.25f);
    EXPECT_EQ(sample(-1,0,1),10.25f);
    EXPECT_EQ(sample(0,0,1),10);
}

TEST_F(TerrainHeightTest, ToolTargetsShapeInversionAndDeterministicNoise) {
    patch(9.25f);
    auto& d=stroke.dabs.front();
    d.center={0,12,0}; d.radius=4; d.strength=1; d.hardness=1;
    auto apply=[&](TerrainTool tool) {
        d.tool=tool;
        EXPECT_TRUE(sculptHeight(store,stroke,progress)) << progress.message;
        return sample(0,0);
    };
    EXPECT_EQ(apply(TerrainTool::Lower),8.25f);
    EXPECT_EQ(sample(3,3),9.25f);
    d.square=true;
    d.invert=true;
    EXPECT_EQ(apply(TerrainTool::Lower),9.25f);
    EXPECT_EQ(sample(3,3),10.25f);
    d.invert=false;
    d.reference=5.75f;
    EXPECT_EQ(apply(TerrainTool::Flatten),5.75f);
    EXPECT_EQ(apply(TerrainTool::Level),12);
    d.reference=0; d.frequency=5;
    EXPECT_EQ(apply(TerrainTool::Terrace),10);
    EXPECT_EQ(apply(TerrainTool::Stamp),11);
    EXPECT_FLOAT_EQ(sample(2,0),10.5f);
    EXPECT_EQ(sample(4,0),10);
    const auto noise=apply(TerrainTool::Noise);
    EXPECT_NE(noise,11);
    ASSERT_TRUE(store.undo());
    EXPECT_EQ(apply(TerrainTool::Noise),noise);
}

TEST_F(TerrainHeightTest, InvalidSecondDabAndCancellationNeverPublishPartialStroke) {
    patch(10);
    const auto old=store.stats();
    const auto generation=store.generation();
    stroke.dabs.emplace_back();
    stroke.dabs.back().center.x=500;
    EXPECT_FALSE(sculptHeight(store,stroke,progress));
    EXPECT_EQ(store.stats().diskBytes,old.diskBytes);
    stroke.dabs.pop_back();
    progress.cancel=true;
    EXPECT_FALSE(sculptHeight(store,stroke,progress));
    progress.cancel=false;
    stroke.dabs[0].strength=std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(sculptHeight(store,stroke,progress));
    EXPECT_EQ(store.generation(),generation);
    EXPECT_EQ(sample(0,0),10);
}

TEST_F(TerrainHeightTest, LargerThanCacheTouchesOneJournalGenerationAndUniqueParents) {
    patch(10);
    auto& d=stroke.dabs[0];
    d.center={30,10,10}; d.radius=100; d.hardness=1;
    d.strength=1;
    stroke.dabs.resize(20,d);
    ASSERT_TRUE(sculptHeight(store,stroke,progress)) << progress.message;
    EXPECT_EQ(store.generation(),2u);
    EXPECT_EQ(progress.finePages,12u);
    EXPECT_EQ(progress.ancestors,13u);
    EXPECT_EQ(sample(-32,-32),30);
    EXPECT_EQ(sample(95,63),30);
    EXPECT_EQ(sample(0,0,10),30);
    EXPECT_LT(progress.scratchPeak,20*1024u);
    EXPECT_EQ(store.stats().ramBytes,0u);
    ASSERT_TRUE(store.undo());
    EXPECT_EQ(sample(0,0,10),10);
}

TEST_F(TerrainHeightTest, PrivateGroupsKeepOriginalSmoothEdgesAndFinishBeforeNextDab) {
    patch(10);
    auto& d=stroke.dabs.front();
    d.center={0,10,0}; d.radius=3; d.tool=TerrainTool::Smooth;
    stroke.dabs.resize(2,d);
    for (unsigned width:{1u,3u,8u}) {
        unsigned visited=0;
        stroke.dispatch=TerrainDabBatch{1,[&](const TerrainKernelInput* cmds,unsigned n) {
            EXPECT_EQ(n,(std::min)(width,4u-visited%4));
            for (unsigned i=0;i<n;++i,++visited) {
                const auto& c=cmds[i];
                EXPECT_TRUE(c.height);
                EXPECT_EQ(c.bottom,-10.f);
                EXPECT_EQ(c.origin.x,visited%2 ? 0.f : -32.f);
                EXPECT_EQ(c.origin.z,visited%4>=2 ? 0.f : -32.f);
                const auto* src=reinterpret_cast<const float*>(c.input);
                const float before=10.f+float(visited/4);
                EXPECT_EQ(src[0],before);
                if (c.origin.x==0.f) EXPECT_EQ(src[1024+31],before);
                if (c.origin.z==0.f) EXPECT_EQ(src[1088+31],before);
                std::array<float,1024> result;
                result.fill(before+1.f);
                std::memcpy(c.output,result.data(),sizeof(result));
            }
            return true;
        },width};
        ASSERT_TRUE(sculptHeight(store,stroke,progress)) << progress.message;
        EXPECT_EQ(visited,8u);
        EXPECT_EQ(progress.finePages,4u);
        EXPECT_EQ(sample(-1,-1),12.f);
        EXPECT_EQ(sample(0,0),12.f);
        ASSERT_TRUE(store.undo());
        EXPECT_EQ(sample(0,0),10.f);
    }
}

TEST_F(TerrainHeightTest, RejectedPartialGroupAfterMissingTilesRollsBackEarlierWrites) {
    patch(10);
    const auto generation=store.generation();
    auto& d=stroke.dabs.front();
    d.center={30,10,10}; d.radius=100;
    unsigned groups=0;
    stroke.dispatch=TerrainDabBatch{1,[&](const TerrainKernelInput* cmds,unsigned n) {
        ++groups;
        EXPECT_EQ(n,groups==1 ? 8u : 4u);
        if (groups>1) return false;
        const float changed=11.f;
        for (unsigned i=0;i<n;++i)
            std::memcpy(cmds[i].output,&changed,sizeof(changed));
        return true;
    },8};
    EXPECT_FALSE(sculptHeight(store,stroke,progress));
    EXPECT_EQ(groups,2u);
    EXPECT_EQ(store.generation(),generation);
    EXPECT_EQ(sample(-32,-32),10.f);
    EXPECT_NE(progress.message.find("dispatch failed"),std::string::npos);
}

TEST_F(TerrainHeightTest, RefusedDispatchRollsBackInsteadOfSwitchingToScalar) {
    patch(10);
    const auto generation=store.generation();
    auto& d=stroke.dabs.front();
    d.center={0,10,0};
    d.tool=TerrainTool::Smooth;
    int calls=0;
    stroke.dispatch=[&](const TerrainKernelInput& cmd) {
        ++calls;
        EXPECT_TRUE(cmd.height);
        EXPECT_EQ(cmd.bottom,-10.f);
        EXPECT_EQ(cmd.pitch,1.f);
        EXPECT_EQ(cmd.dab.tool,TerrainTool::Smooth);
        const auto* src=reinterpret_cast<const float*>(cmd.input);
        EXPECT_EQ(src[0],10.f);
        if (calls==2) {
            // Previous page already changed. Its original +X edge is the
            // pre-dab halo of the next page, including its final sample.
            EXPECT_EQ(cmd.origin.x,0.f);
            EXPECT_EQ(src[1024+31],10.f);
            return false;
        }
        std::memcpy(cmd.output,cmd.input,4096);
        float changed=11;
        std::memcpy(cmd.output+1023*4,&changed,4);
        return true;
    };
    EXPECT_FALSE(sculptHeight(store,stroke,progress));
    EXPECT_EQ(calls,2);
    EXPECT_EQ(store.generation(),generation);
    EXPECT_EQ(sample(-1,-1),10);
    EXPECT_NE(progress.message.find("dispatch failed"),std::string::npos);
    stroke.dispatch=[](const TerrainKernelInput& cmd) {
        const float hole=TerrainHole;
        std::memcpy(cmd.output,&hole,4);
        return true;
    };
    EXPECT_FALSE(sculptHeight(store,stroke,progress));
    EXPECT_EQ(store.generation(),generation);
    EXPECT_NE(progress.message.find("support mask"),std::string::npos);
}
} // namespace
