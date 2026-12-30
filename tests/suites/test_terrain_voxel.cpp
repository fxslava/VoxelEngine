#include "compute/svo/terrainNearest.h"
#include <gtest/gtest.h>
#include "editor/inspectionPick.h"
#include "compute/svo/brushInfluence.h"
#include "editor/smoothValidation.h"
#include "editor/sculptTargets.h"
#include "editor/proceduralBake.h"
#include "scene/transform.h"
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

TEST_F(VirtualVoxelStroke, InspectionOnlyPicksTheVisibleSurfaceOrSolidCap) {
    editor::InspectionPick clip;
    clip.box.enabled=true;
    clip.box.bounds={{-8,-4,-8},{8,6,8}};
    const TerrainPoint up{0,5,0},down{0,-5,0};
    TerrainHit h{};
    ASSERT_EQ(clip.cast(grid,sample,{0,20,0},down,50,h),TerrainRay::Hit);
    EXPECT_FLOAT_EQ(h.point.y,6);
    EXPECT_FLOAT_EQ(h.normal.y,1);
    EXPECT_FLOAT_EQ(h.distance,14);
    ASSERT_EQ(clip.cast(grid,sample,{0,-20,0},up,50,h),TerrainRay::Hit);
    EXPECT_FLOAT_EQ(h.point.y,-4);
    EXPECT_FLOAT_EQ(h.normal.y,-1);
    EXPECT_EQ(clip.cast(grid,sample,{9,20,0},down,50,h),TerrainRay::Miss);
    EXPECT_EQ(clip.cast(grid,sample,{0,20,0},down,12,h),TerrainRay::Miss);
    // Air above the original surface must stay open.
    clip.box.bounds.hi[1]=15;
    ASSERT_EQ(clip.cast(grid,sample,{0,20,0},down,50,h),TerrainRay::Hit);
    EXPECT_NEAR(h.point.y,10,.05f);
    clip.box.inverted=true;
    ASSERT_EQ(clip.cast(grid,sample,{0,20,0},down,50,h),TerrainRay::Hit);
    EXPECT_FLOAT_EQ(h.point.y,-4);
    EXPECT_FLOAT_EQ(h.normal.y,1);
    // Do not skip missing front samples on the way to a valid back cap.
    auto missing=[&](VoxelChunkKey k,uint8_t* out){return k.y==0 && sample(k,out);};
    EXPECT_EQ(clip.cast(grid,missing,{0,20,0},down,50,h),TerrainRay::Pending);
    ASSERT_EQ(clip.cast(grid,sample,{0,0,0},down,50,h),TerrainRay::Hit);
    EXPECT_FLOAT_EQ(h.point.y,-4);
    ASSERT_EQ(clip.cast(grid,sample,{0,-10,0},up,50,h),TerrainRay::Hit);
    EXPECT_FLOAT_EQ(h.point.y,-4);
    EXPECT_FLOAT_EQ(h.normal.y,1);
    EXPECT_TRUE(clip.crossesHole({-8,0,0},{8,0,0}));
    EXPECT_FALSE(clip.crossesHole({-8,0,0},{-8,1,1}));
}

TEST_F(VirtualVoxelStroke, SectionAndBoxClipsComposeBeforeCellSampling) {
    editor::InspectionPick clip;
    clip.box.enabled=true;
    clip.box.bounds={{-8,-4,-8},{8,12,8}};
    clip.axis=1;
    clip.positive=false;
    clip.plane=3;
    TerrainHit h{};
    ASSERT_EQ(clip.cast(grid,sample,{0,20,0},{0,-1,0},50,h),TerrainRay::Hit);
    EXPECT_FLOAT_EQ(h.point.y,3);
    EXPECT_FLOAT_EQ(h.normal.y,1);
    clip.positive=true;
    clip.plane=15;
    int requests=0;
    auto countRequests=[&](VoxelChunkKey k,uint8_t* out){ ++requests; return sample(k,out); };
    EXPECT_EQ(clip.cast(grid,countRequests,{0,20,0},{0,-1,0},50,h),TerrainRay::Miss);
    EXPECT_EQ(requests,0);
    // In a mixed cell use the actual triangulated surface, including its air side.
    clip.box.enabled=false;
    clip.axis=0;
    clip.plane=.25f;
    auto splitCell=[](VoxelChunkKey k,uint8_t* out) {
        for(int i=0;i<count;++i) out[i]=(k.y*32+i/1024-32)<=9 ? 191 : 63;
        return true;
    };
    ASSERT_EQ(clip.cast(grid,splitCell,{-1,9.25f,.25f},{1,0,0},10,h),TerrainRay::Hit);
    EXPECT_FLOAT_EQ(h.point.x,.25f);
    EXPECT_EQ(clip.cast(grid,splitCell,{-1,9.75f,.25f},{1,0,0},10,h),TerrainRay::Miss);
}

TEST(SculptTargets, SeparateRepresentationsKeepSelectionsAfterReorderingAndEditing) {
    editor::SculptTargets targets;
    TerrainLayerInfo height{},voxel{},other{};
    height.id=31;
    height.kind=TerrainKind::Height;
    height.settings.name="Source";
    voxel.id=32;
    voxel.kind=TerrainKind::Voxel;
    voxel.settings.name="Cliffs";
    other=voxel;
    other.id=33;
    targets.resolve({other,voxel,height});
    EXPECT_EQ(targets.get(false).id,31u);
    EXPECT_EQ(targets.get(true).id,33u);
    targets.select(true,32,1);
    voxel.order=17;
    targets.resolve({voxel,height,other});
    EXPECT_EQ(targets.get(true).id,32u);
    EXPECT_EQ(targets.get(true).order,17);
    EXPECT_EQ(targets.get(true).label,"Cliffs");
    EXPECT_EQ(targets.get(false).id,31u);
    EXPECT_EQ(targets.get(false).label,"Source");
}

TEST(SculptTargets, LockedHiddenIncompatibleAndRemovedTargetsNeverRetarget) {
    editor::SculptTargets targets;
    TerrainLayerInfo layer{};
    layer.id=4;
    layer.kind=TerrainKind::Voxel;
    auto other=layer;
    other.id=5;
    targets.resolve({layer,other});
    ASSERT_TRUE(targets.get(true).ready());
    layer.settings.locked=true;
    targets.resolve({layer,other});
    EXPECT_FALSE(targets.get(true).ready());
    layer.settings.locked=false;
    layer.settings.visible=false;
    targets.resolve({layer,other});
    EXPECT_FALSE(targets.get(true).ready());
    layer.settings.visible=true;
    layer.kind=TerrainKind::Height;
    targets.resolve({layer,other});
    EXPECT_FALSE(targets.get(true).ready());
    targets.resolve({other});
    EXPECT_FALSE(targets.get(true).ready());
    EXPECT_EQ(targets.get(true).id,4u);
    layer.kind=TerrainKind::Voxel;
    targets.resolve({layer,other});
    EXPECT_TRUE(targets.get(true).ready());
    EXPECT_EQ(targets.get(true).id,4u);
}

TEST_F(VirtualVoxelStroke, DefaultLayerTransitionsToAuthoredAndUndoNeverRecreatesIt) {
    editor::SculptTargets targets;
    targets.resolve(store.layerList());
    const auto fresh=targets.get(true);
    ASSERT_TRUE(fresh.ready());
    EXPECT_TRUE(fresh.pending);
    EXPECT_FALSE(targets.get(false).ready());
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    TerrainPage p{{fresh.id,{0,0,0,0},0,fresh.order,TerrainKind::Voxel,TerrainOp::Masked},
                  std::vector<uint8_t>(2*count)};
    p.bytes[count]=255;
    ASSERT_TRUE(tx->put(p));
    ASSERT_TRUE(tx->commit());
    targets.resolve(store.layerList());
    EXPECT_FALSE(targets.get(true).pending);
    EXPECT_TRUE(targets.get(true).ready());
    ASSERT_TRUE(store.undo());
    targets.resolve(store.layerList());
    EXPECT_FALSE(targets.get(true).ready());
    ASSERT_TRUE(store.redo());
    targets.resolve(store.layerList());
    EXPECT_TRUE(targets.get(true).ready());
    EXPECT_EQ(targets.get(true).id,fresh.id);
}

TEST_F(VirtualVoxelStroke, LayerOverridesReorderAndHideWithoutJournalWrites) {
    store.close();
    auto edits=std::make_shared<VoxelDataProvider>();
    ASSERT_TRUE(edits->open(dir,2,1));
    ASSERT_TRUE(edits->bindGrid(grid));
    auto& atlas=edits->terrain();
    auto tx=atlas.begin();
    ASSERT_TRUE(tx);
    const VoxelChunkKey k{0,0,0,0};
    TerrainPage p{{2,k,0,0,TerrainKind::Voxel,TerrainOp::Masked},std::vector<uint8_t>(2*count)};
    p.bytes[count]=255;
    p.bytes[0]=71;
    ASSERT_TRUE(tx->put(p));
    p.desc.layer=3;
    p.desc.order=1;
    p.bytes[0]=153;
    ASSERT_TRUE(tx->put(p));
    ASSERT_TRUE(tx->commit());
    const auto rev=atlas.revision(k);
    const auto stats=atlas.stats();
    auto rows=atlas.layerList();
    ASSERT_EQ(rows.size(),2u);
    EXPECT_EQ(rows[0].id,3u);
    EXPECT_EQ(rows[0].pages,1u);
    EXPECT_EQ(rows[0].payloadBytes,65536u);
    TerrainLayerSettings props;
    props.name="Cut";
    props.baked=true;
    props.order=-1;
    ASSERT_TRUE(atlas.configureLayer(3,props));
    EXPECT_GT(atlas.revision(k),rev);
    EXPECT_EQ(atlas.revision({0,1,1,1}),0u);
    EXPECT_EQ(atlas.stats().writes,stats.writes);
    EXPECT_EQ(atlas.stats().reads,stats.reads);
    TerrainStack stack;
    ASSERT_EQ(atlas.read(k,stack,true),VoxelRead::Ready);
    ASSERT_EQ(stack.size(),2u);
    EXPECT_EQ(stack.front()->bytes[0],153);
    EXPECT_EQ(stack.back()->bytes[0],71);
    props.visible=false;
    props.locked=true;
    ASSERT_TRUE(atlas.configureLayer(3,props));
    nlohmann::json document={{"voxelLayerSettings",editor::captureLayerSettings(edits)}};
    ASSERT_TRUE(edits->close());
    ASSERT_TRUE(edits->open(dir,2,1));
    ASSERT_TRUE(edits->bindGrid(grid));
    ASSERT_TRUE(editor::loadLayerSettings(edits,document));
    ASSERT_EQ(atlas.read(k,stack,true),VoxelRead::Ready);
    ASSERT_EQ(stack.size(),1u);
    EXPECT_EQ(stack.front()->bytes[0],71);
    props=atlas.layerSettings(3);
    EXPECT_EQ(props.name,"Cut");
    EXPECT_TRUE(props.baked && props.locked && !props.visible);
    EXPECT_EQ(props.order,-1);
    props.visible=true;
    ASSERT_TRUE(atlas.configureLayer(3,props));
    tx=atlas.begin();
    ASSERT_TRUE(tx);
    EXPECT_FALSE(tx->put(p));
    tx.reset();
    EXPECT_EQ(atlas.generation(),1u);
    ASSERT_TRUE(edits->close());
    std::error_code ec;
    std::filesystem::remove(dir/"edits.vxd",ec);
}

TEST_F(VirtualVoxelStroke, DisjointBakeUsesSampleSupportInsteadOfPageGranularity) {
    entt::registry scene;
    scene.ctx().emplace<editor::SceneEdits>(std::make_shared<VoxelDataProvider>());
    core::GlobalVoxelSettings w;
    w.worldMin={0,0,0};
    w.worldMax={64,64,64};
    w.gridX=w.gridY=w.gridZ=2;
    core::SceneSerializer::setVoxelSettings(scene,w);
    const auto node=[&](uint64_t id,float x,float y,float z) {
        auto e=scene.create();
        scene.emplace<core::UUIDComponent>(e,core::UUIDComponent{id});
        scene.emplace<core::VoxelNodeComponent>(e);
        auto& transform=scene.emplace<core::transform>(e);
        transform.position={x,y,z};
        transform.updateHistory();
        return e;
    };
    auto sphere=[&](uint64_t id,float x) {
        auto item=node(id,x,16,16);
        scene.emplace<core::VoxelPrimitiveComponent>(item).kind=core::VoxelPrimitiveKind::Sphere;
        scene.emplace<core::VoxelSphereComponent>(item).radius=2;
        auto wrapper=node(id+1,0,0,0);
        auto& op=scene.emplace<core::ProceduralLayerComponent>(wrapper);
        op.blendMode=core::VoxelBlendMode::Union;
        op.content=id;
        op.layerOrder=int(id);
        return wrapper;
    };
    auto first=sphere(10,6);
    sphere(20,25);
    std::string reason;
    editor::ProceduralBake plan;
    ASSERT_TRUE(plan.capture(scene,{21},reason)) << reason;
    EXPECT_EQ(plan.remaining.layerStack(),std::vector<uint64_t>{11});
    auto& operation=scene.get<core::ProceduralLayerComponent>(first);
    operation.blendMode=core::VoxelBlendMode::SmoothUnion;
    operation.blendRadius=15;
    editor::ProceduralBake conflicting;
    EXPECT_FALSE(conflicting.capture(scene,{21},reason));
    editor::ProceduralBake together;
    ASSERT_TRUE(together.capture(scene,{21,11},reason)) << reason;
    EXPECT_EQ(together.roots,(std::vector<uint64_t>{11,21}));
}

TEST_F(VirtualVoxelStroke, RepeatedBakePreservesDestinationAndExtractedSurface) {
    store.close();
    editor::ProceduralBake plan;
    plan.edits=std::make_shared<VoxelDataProvider>();
    ASSERT_TRUE(plan.edits->open(dir,2,1));
    ASSERT_TRUE(plan.edits->bindGrid(grid));
    auto& atlas=plan.edits->terrain();
    auto tx=atlas.begin();
    ASSERT_TRUE(tx);
    TerrainPage prior{{2,{0,0,1,0},1,1,TerrainKind::Voxel,TerrainOp::Masked},
                      std::vector<uint8_t>(2*count)};
    prior.bytes[count]=255;
    prior.bytes[0]=201;
    ASSERT_TRUE(tx->put(prior));
    ASSERT_TRUE(tx->commit());
    plan.terrainGeneration=atlas.generation();
    plan.footprint.valid=true;
    plan.footprint.box[0]={0,1,0,0,1,0,false};
    plan.owner=902;
    ASSERT_EQ(plan.mainTarget(atlas.layerList()),2u);
    auto base=[&](VoxelChunkKey key,uint8_t* out) {
        std::fill_n(out,count,uint8_t(0));
        TerrainPage page;
        if(atlas.lookup(2,TerrainKind::Voxel,key,page)==VoxelRead::Ready)
            for(int i=0;i<count;++i) if(page.bytes[count+i]) out[i]=page.bytes[i];
        return true;
    };
    auto shape=[&](VoxelChunkKey key,uint8_t* out) {
        base(key,out);
        if(key.y==1 && !key.x && !key.z)
            for(int z=5;z<20;++z) for(int x=5;x<20;++x) for(int y=3;y<=11;++y)
                out[idx(x,y,z)]=255;
        return true;
    };
    TerrainHit before,after;
    auto hit=[&](const TerrainSampler& sampler,TerrainHit& h) {
        return raycastTerrain(grid,sampler,{-20,20,-20},{0,-1,0},20,h,false);
    };
    ASSERT_EQ(hit(shape,before),TerrainRay::Hit);
    plan.verify=[](auto,auto){return false;};
    ASSERT_FALSE(plan.run(shape,base,2,progress));
    EXPECT_EQ(atlas.generation(),plan.terrainGeneration);
    plan.verify={};
    ASSERT_TRUE(plan.run(shape,base,2,progress)) << progress.message;
    EXPECT_EQ(atlas.layerList().size(),1u);
    EXPECT_EQ(plan.order,1);
    ASSERT_EQ(hit(base,after),TerrainRay::Hit);
    EXPECT_FLOAT_EQ(before.point.y,after.point.y);
    TerrainPage baked;
    ASSERT_EQ(atlas.lookup(2,TerrainKind::Voxel,prior.desc.key,baked),VoxelRead::Ready);
    EXPECT_EQ(baked.bytes[0],201);
    EXPECT_EQ(baked.bytes[count],255);
    EXPECT_EQ(baked.bytes[idx(10,8,10)],255);
    EXPECT_FALSE(atlas.undo(2));
    ASSERT_TRUE(atlas.undo(902));
    ASSERT_EQ(atlas.lookup(2,TerrainKind::Voxel,prior.desc.key,baked),VoxelRead::Ready);
    EXPECT_EQ(baked.bytes,prior.bytes);
    ASSERT_TRUE(atlas.redo(902));
    ASSERT_TRUE(plan.edits->close());
    std::error_code ec;
    std::filesystem::remove(dir/"edits.vxd",ec);
}

TEST_F(VirtualVoxelStroke, SparseBakePublishesOnlyChangedBytesAndPairsHistory) {
    // One unchanged neighbor, plus a changed child and all ten ancestors.
    store.close();
    editor::ProceduralBake plan;
    plan.edits=std::make_shared<VoxelDataProvider>();
    ASSERT_TRUE(plan.edits->open(dir,2,1));
    ASSERT_TRUE(plan.edits->bindGrid(grid));
    auto& atlas=plan.edits->terrain();
    auto tx=atlas.begin();
    ASSERT_TRUE(tx);
    TerrainPage sculpted{{2,{0,0,0,0},0,17,TerrainKind::Voxel,TerrainOp::Masked},
                         std::vector<uint8_t>(2*count)};
    sculpted.bytes[0]=201;
    sculpted.bytes[count]=255;
    ASSERT_TRUE(tx->put(sculpted));
    ASSERT_TRUE(tx->commit());
    plan.terrainGeneration=atlas.generation();
    plan.footprint.valid=true;
    for(auto& box:plan.footprint.box) box.empty=false;
    plan.footprint.box[0].maxX=1;
    auto base=[](VoxelChunkKey key,uint8_t* page) {
        std::fill_n(page,count,uint8_t(154));
        if(!key.lod && !key.x) page[0]=201;
        return true;
    };
    auto live=[&](VoxelChunkKey key,uint8_t* page) {
        base(key,page);
        if(!key.x) page[0]=uint8_t(43+key.lod);
        return true;
    };
    TerrainProgress failed;
    ASSERT_FALSE(plan.run([&](auto key,auto* page){return key.lod!=3 && live(key,page);},
                          base,9001,failed));
    EXPECT_EQ(atlas.generation(),plan.terrainGeneration);
    EXPECT_EQ(atlas.stats().pages,1u);
    ASSERT_TRUE(plan.run(live,base,9001,progress)) << progress.message;
    EXPECT_EQ(plan.order,18);
    EXPECT_EQ(progress.finePages,1u);
    EXPECT_EQ(progress.ancestors,10u);
    EXPECT_EQ(atlas.stats().pages,12u);
    EXPECT_FALSE(atlas.undo());
    EXPECT_FALSE(atlas.undo(42));
    ASSERT_TRUE(atlas.undo(9001));
    EXPECT_EQ(atlas.stats().pages,1u);
    EXPECT_FALSE(atlas.redo());
    ASSERT_TRUE(atlas.redo(9001));
    ASSERT_TRUE(plan.edits->close());
    ASSERT_TRUE(store.open(dir,65536,1));
    ASSERT_TRUE(store.bindGrid(grid));
    TerrainPage page;
    for(unsigned lod=0;lod<11;++lod) {
        ASSERT_EQ(store.lookup(9001,TerrainKind::Voxel,{lod,0,0,0},page),VoxelRead::Ready);
        EXPECT_EQ(page.desc.order,18);
        EXPECT_EQ(page.bytes[0],43+lod);
        EXPECT_EQ(page.bytes[count],255);
        EXPECT_EQ(std::count(page.bytes.begin()+count,page.bytes.end(),0),count-1);
    }
    ASSERT_EQ(store.lookup(9001,TerrainKind::Voxel,{0,1,0,0},page),VoxelRead::Missing);
    ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,{0,0,0,0},page),VoxelRead::Ready);
    EXPECT_EQ(page.bytes[0],201);
    std::error_code ec;
    std::filesystem::remove(dir/"edits.vxd",ec);
}

TEST_F(VirtualVoxelStroke, ClayCrossesSeamsAndAccumulatesAcrossPreviewBatches) {
    auto tx=store.beginInteractive();
    ASSERT_TRUE(tx);
    TerrainDab d{};
    d.center={0,10,0};
    d.tool=TerrainTool::ClayBuild;
    d.hardness=0;
    d.falloff=3;
    d.radius=5;
    d.strength=.2f/127;
    auto read=[&](int x,int y,int z) {
        auto bytes=std::make_unique<std::array<uint8_t,count>>();
        EXPECT_TRUE(sample({0,(x+32)/32,1,(z+32)/32},bytes->data()));
        return int((*bytes)[idx((x+32)%32,y,(z+32)%32)]);
    };
    const auto base=read(0,10,0);
    const TerrainBounds support{{-5,5,-5},{5,15,5}};
    for(int i=0;i<5;++i) {
        ASSERT_TRUE(stageVoxel(store,*tx,{2,100,{d}},sample,progress)) << progress.message;
        ASSERT_TRUE(tx->preview(nullptr,&support));
        EXPECT_EQ(read(0,10,0),base+(i>=2));
    }
    EXPECT_EQ(read(-1,10,0),base+1);
    EXPECT_EQ(read(1,10,0),read(0,10,-1));
    d.strength=1.5f;
    ASSERT_TRUE(stageVoxel(store,*tx,{2,100,{d}},sample,progress));
    ASSERT_TRUE(tx->preview());
    TerrainHit h{};
    auto pick=[&]() {
        EXPECT_EQ(raycastTerrain(grid,sample,{0,20,0},{0,-1,0},20,h,false),TerrainRay::Hit);
        EXPECT_FLOAT_EQ(h.normal.y,0);
        return h.point.y;
    };
    const auto raised=pick();
    EXPECT_GT(raised,11);
    ASSERT_TRUE(tx->commit());
    tx.reset();
    EXPECT_FLOAT_EQ(pick(),raised);
    ASSERT_TRUE(store.undo());
    EXPECT_NEAR(pick(),10,1.e-4);
    ASSERT_TRUE(store.redo());
    EXPECT_FLOAT_EQ(pick(),raised);

    tx=store.beginInteractive();
    d.invert=true;
    ASSERT_TRUE(stageVoxel(store,*tx,{2,100,{d}},sample,progress));
    ASSERT_TRUE(tx->preview());
    EXPECT_LT(pick(),raised);
    tx.reset();
    EXPECT_FLOAT_EQ(pick(),raised);
}

TEST_F(VirtualVoxelStroke, LowStrengthSurvivesFractionalPageEviction) {
    ASSERT_TRUE(store.bindGrid({3,3,3,-48,-48,-48,1}));
    auto tx=store.beginInteractive();
    ASSERT_TRUE(tx);
    TerrainDab d{};
    d.tool=TerrainTool::ClayBuild;
    d.radius=34;
    d.falloff=3;
    d.hardness=0;
    d.strength=.2f/127;
    auto uniform=[](VoxelChunkKey, uint8_t* out) {
        std::memset(out,100,count);
        return true;
    };
    for(int i=0;i<3;++i) {
        ASSERT_TRUE(stageVoxel(store,*tx,{2,100,{d}},uniform,progress)) << progress.message;
        EXPECT_EQ(progress.finePages,i==2?1u:0u);
    }
    TerrainPage center;
    ASSERT_EQ(tx->lookup(2,TerrainKind::Voxel,{0,1,1,1},center),VoxelRead::Ready);
    EXPECT_EQ(center.bytes[idx(16,16,16)],101);
    EXPECT_EQ(center.bytes[idx(16,16,16)+count],255);
}

TEST_F(VirtualVoxelStroke, LockedAndTransportedFramesOnLiveSurface) {
    BrushProjection p;
    BrushFrame frame;
    TerrainHit hit{{0,10,0},{0,1,0}};
    ASSERT_TRUE(frame.align(p,{},2,grid,{})); // Solid is independent of normals.
    p.ellipsoid=true;
    ASSERT_TRUE(frame.align(p,hit,2,grid,sample));
    EXPECT_NEAR(p.normal.y,1,1e-4);
    hit.normal={1,0,0};
    ASSERT_TRUE(frame.align(p,hit,2,grid,{}));
    EXPECT_NEAR(p.normal.y,1,1e-4);
    EXPECT_NEAR(p.tangent.x,1,1e-4);
    p.alignment=BrushAlignment::Live;
    auto dot=[](TerrainPoint a,TerrainPoint b) { return a.x*b.x+a.y*b.y+a.z*b.z; };
    for(int i=0;i<=180;++i) {
        auto last=p.tangent;
        float angle=i*.01745329252f;
        hit.normal={std::sin(angle),std::cos(angle),0};
        ASSERT_TRUE(frame.align(p,hit,2,grid,{}));
        EXPECT_NEAR(dot(p.normal,hit.normal),1,1.e-5);
        EXPECT_NEAR(dot(p.tangent,p.normal),0,1.e-5);
        EXPECT_NEAR(dot(p.bitangent,p.normal),0,1.e-5);
        EXPECT_GT(dot(last,p.tangent),.999);
    }
    p.alignment=BrushAlignment::Hit;
    frame={};
    ASSERT_TRUE(frame.align(p,hit,2,grid,{}));
    ASSERT_TRUE(frame.align(p,{{},{0,1,0}},2,grid,{}));
    EXPECT_NEAR(p.normal.y,-1,1.e-5);
}

TEST_F(VirtualVoxelStroke, ClosestTriangleIncludesObliqueFacesAndGridEdges) {
    TerrainHit h{};
    // Plane x+y=0.5 crosses a page boundary. Neither cardinal ray
    // intersects it inside the search sphere.
    TerrainSampler diagonal=[](VoxelChunkKey key,uint8_t* bytes) {
        for(int i=0;i<count;++i) {
            const int x=key.x*32+i%32-32, y=key.y*32+i/1024-32;
            bytes[i]=uint8_t(std::clamp(128-2*(x+y),0,255));
        }
        return true;
    };
    const TerrainPoint p{2,1,1.5f};
    ASSERT_EQ(nearestTerrain(grid,diagonal,p,2,h),TerrainRay::Hit);
    EXPECT_NEAR(h.distance,std::sqrt(3.125),1e-4);
    EXPECT_NEAR(h.point.x,.75,1e-4);
    EXPECT_NEAR(h.point.y,-.25,1e-4);
    EXPECT_NEAR(h.point.z,1.5,1e-4);
    EXPECT_NEAR(h.normal.x,std::sqrt(.5),1e-4);
    EXPECT_NEAR(h.normal.y,std::sqrt(.5),1e-4);
    EXPECT_EQ(nearestTerrain(grid,diagonal,p,1,h),TerrainRay::Miss);
    ASSERT_EQ(nearestTerrain(grid,sample,{31.5f,12,0},3,h),TerrainRay::Hit);
    EXPECT_NEAR(h.point.x,31,1e-4);
    EXPECT_NEAR(h.point.y,10,1e-4);
    EXPECT_EQ(nearestTerrain(grid,[](auto,auto*){return false;},p,2,h),TerrainRay::Pending);
}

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
TEST_F(VirtualVoxelStroke, DabBatchKeepsSweepOrderHalosAndCarryAcrossTails) {
    auto base=[](VoxelChunkKey,uint8_t* out) { std::memset(out,100,count); return true; };
    for(unsigned width:{1u,3u,8u}) {
        auto tx=store.beginInteractive();
        ASSERT_TRUE(tx);
        TerrainDab clay{};
        clay.tool=TerrainTool::ClayBuild;
        clay.center={0,0,0};
        auto smooth=clay;
        smooth.tool=TerrainTool::Smooth;
        unsigned index=0, submits=0;
        TerrainDabBatch group{width,[&](const TerrainKernelInput* cmds,unsigned n) {
            EXPECT_EQ(n,(std::min)(width,8u-index%8));
            ++submits;
            for(unsigned i=0;i<n;++i,++index) {
                const auto& c=cmds[i];
                const unsigned k=index%8;
                const bool filtering=index>=8;
                EXPECT_EQ(c.dab.tool,filtering ? TerrainTool::Smooth : TerrainTool::ClayBuild);
                EXPECT_EQ(c.origin.x,(k&1)?0:-32);
                EXPECT_EQ(c.origin.z,(k&2)?0:-32);
                EXPECT_EQ(c.origin.y,(k&4)?0:-32);
                EXPECT_EQ(c.residual[0],filtering ? float(k+1)/32 : 0.f);
                EXPECT_EQ(c.input[0],filtering ? 101+k : 100u);
                if(filtering) {
                    const unsigned bits[]={1,4,2};
                    for(unsigned axis=0;axis<3;++axis) {
                        unsigned f=2*axis+!(k&bits[axis]);
                        EXPECT_TRUE(c.neighbors&(1u<<f));
                        EXPECT_EQ(c.input[(1+f)*count],101+(k^bits[axis]));
                    }
                }
                std::memcpy(c.output,c.input,count);
                c.output[0]=uint8_t(c.input[0]+(filtering ? 1 : k+1));
                c.residual[0]=float(k+1)/32;
            }
            return true;
        }};
        ASSERT_TRUE(stageVoxel(store,*tx,{2,100,{clay,smooth},group},base,progress)) << progress.message;
        EXPECT_EQ(submits,2*((8+width-1)/width));
        EXPECT_EQ(index,16u);
        for(int k=0;k<8;++k) {
            TerrainPage page;
            ASSERT_EQ(tx->lookup(2,TerrainKind::Voxel,{0,k&1,k>>2,(k>>1)&1},page),VoxelRead::Ready);
            EXPECT_EQ(page.bytes[0],102+k);
            EXPECT_EQ(page.bytes[count],255);
        }
    }
}

TEST_F(VirtualVoxelStroke, FailedSecondDabBatchWithdrawsFirstGroup) {
    TerrainDab clay{};
    clay.tool=TerrainTool::ClayBuild;
    unsigned submissions=0;
    TerrainDabBatch group{4,[&](const TerrainKernelInput* cmds,unsigned n) {
        if(++submissions==2) return false;
        for(unsigned i=0;i<n;++i) {
            std::memcpy(cmds[i].output,cmds[i].input,count);
            cmds[i].output[0]^=1;
        }
        return true;
    }};
    EXPECT_FALSE(sculptVoxel(store,{2,100,{clay},group},sample,progress));
    EXPECT_EQ(submissions,2u);
    EXPECT_EQ(store.generation(),0);
    EXPECT_EQ(progress.message,"Private GPU voxel brush failed");
}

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

TEST(TerrainSmooth, ImpulsesMatchContiguousReferenceBeforeAndAfterColdRestart) {
    editor::smooth_validation::run({},[](const auto& r,bool ok) {
        EXPECT_TRUE(ok) << "voxel=" << r.voxel << " cold=" << r.cold << " sign=" << r.sign
                        << " fps=" << r.fps << " borders=" << r.borders << " center=" << r.center
                        << " expected=" << r.expected << " max_error=" << r.maxError << " drift=" << r.drift;
    });
}

TEST_F(VirtualVoxelStroke, ClayAndSmoothShareRoundingAcrossReversiblePreviews) {
    auto tx=store.beginInteractive();
    ASSERT_TRUE(tx);
    auto base=[](VoxelChunkKey,uint8_t* out) { std::memset(out,120,count); return true; };
    const VoxelChunkKey q{0,0,1,1};
    const TerrainBounds support{{-2,4,8},{0,6,10}};
    auto apply=[&](TerrainTool tool,float strength,int expected) {
        TerrainDab d{};
        d.tool=tool;
        d.center={-1,5,9};
        d.radius=.5f;
        d.strength=strength;
        ASSERT_TRUE(stageVoxel(store,*tx,{2,100,{d}},base,progress)) << progress.message;
        ASSERT_TRUE(tx->preview(nullptr,&support,&q));
        TerrainPage page;
        ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,q,page),VoxelRead::Ready);
        EXPECT_EQ(page.bytes[idx(31,5,9)],expected);
    };
    apply(TerrainTool::ClayBuild,24.25f/127,144);
    // Delta is -18 / 45 per dab. After two samples 144.25 becomes 143.45.
    apply(TerrainTool::Smooth,1.f/45,144);
    apply(TerrainTool::Smooth,1.f/45,143);
    apply(TerrainTool::ClayBuild,.2f/127,144);
    ASSERT_TRUE(tx->commit());
    tx.reset();
    ASSERT_EQ(store.generation(),1);
    ASSERT_TRUE(store.undo());
    EXPECT_FALSE(store.occupied(q));
}

TEST_F(VirtualVoxelStroke, UnavailableSmoothNeighborIsNeverSampledAsAir) {
    TerrainDab d{};
    d.tool=TerrainTool::Smooth;
    d.center={-1,5,9};
    d.radius=.5f;
    bool requested=false;
    auto missing=[&](VoxelChunkKey key,uint8_t* out) {
        if(key==VoxelChunkKey{0,1,1,1}) { requested=true; return false; }
        std::memset(out,120,count);
        return true;
    };
    EXPECT_FALSE(sculptVoxel(store,{2,100,{d}},missing,progress));
    EXPECT_TRUE(requested);
    EXPECT_EQ(progress.message,"Cannot resolve smoothing halo");
    EXPECT_EQ(store.generation(),0);
}
