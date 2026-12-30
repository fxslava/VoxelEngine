#include "compute/svo/adaptiveResidency.h"
#include "compute/svo/terrainStore.h"
#include <gtest/gtest.h>
#include <chrono>
#include <cstring>
#include <fstream>
#include <thread>

namespace {
using namespace compute::svo;
namespace fs = std::filesystem;
constexpr VoxelEditGrid grid{128,32,93,-999,-300,-20,0.5f};
TerrainPage tile(uint64_t layer, int x, int lo, int hi, float value) {
    TerrainPage p{{layer,{0,x,lo,-8},hi,int32_t(100-layer),TerrainKind::Height,
                   TerrainOp::Union,-300,value,value},std::vector<uint8_t>(4096)};
    for(size_t i=0;i<4096;i+=4) std::memcpy(&p.bytes[i],&value,4);
    return p;
}

class TerrainStoreTest : public testing::Test {
protected:
    TerrainStore store;
    fs::path dir;
    void SetUp() override {
        dir=fs::temp_directory_path()/("vta-test-"+std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        ASSERT_TRUE(fs::create_directory(dir));
        ASSERT_TRUE(store.open(dir,8192,1));
        ASSERT_TRUE(store.bindGrid(grid));
    }
    void TearDown() override {
        store.close();
        std::error_code ec;
        fs::remove_all(dir,ec);
    }
    VoxelRead poll(VoxelChunkKey q,TerrainStack& stack) {
        auto until=std::chrono::steady_clock::now()+std::chrono::seconds(3);
        VoxelRead status;
        while((status=store.read(q,stack))==VoxelRead::Pending && std::chrono::steady_clock::now()<until)
            std::this_thread::yield();
        return status;
    }
};
TEST_F(TerrainStoreTest, MergePreservesMaskedAirSeamsAncestorsHistoryAndReload) {
    constexpr auto count=VoxelDataProvider::pageBytes;
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    const VoxelChunkKey k{0,2,1,1}, next{0,3,1,1}, coarse{1,1,0,0};
    auto put=[&](uint64_t id,VoxelChunkKey key,size_t i,uint8_t value) {
        TerrainPage page{{id,key,key.y,int32_t(id),TerrainKind::Voxel,TerrainOp::Masked},
                         std::vector<uint8_t>(2*count)};
        page.bytes[i]=value;
        page.bytes[count+i]=255;
        if(id==2) {page.bytes[1]=181;page.bytes[count+1]=255;}
        ASSERT_TRUE(tx->put(page));
    };
    put(2,k,31,255);
    put(3,k,31,60);
    put(4,k,31,0);
    put(4,next,0,211);
    put(4,coarse,8,55);
    put(5,k,7,128);
    ASSERT_TRUE(tx->commit());
    const auto revision=store.revision(k);
    std::atomic<bool> cancel{false};
    tx=store.begin();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->mergeVoxelLayers({4,2,3},cancel));
    ASSERT_TRUE(tx->commit());
    EXPECT_GT(store.revision(k),revision);
    auto check=[&] {
        TerrainPage page;
        ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,k,page),VoxelRead::Ready);
        EXPECT_EQ(page.bytes[31],0);
        EXPECT_EQ(page.bytes[count+31],255);
        EXPECT_EQ(page.bytes[1],181);
        EXPECT_EQ(page.bytes[count+7],0);
        ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,next,page),VoxelRead::Ready);
        EXPECT_EQ(page.bytes[0],211);
        ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,coarse,page),VoxelRead::Ready);
        EXPECT_EQ(page.bytes[8],55);
        EXPECT_EQ(store.lookup(3,TerrainKind::Voxel,k,page),VoxelRead::Missing);
        EXPECT_EQ(store.lookup(4,TerrainKind::Voxel,k,page),VoxelRead::Missing);
        ASSERT_EQ(store.lookup(5,TerrainKind::Voxel,k,page),VoxelRead::Ready);
        EXPECT_EQ(page.bytes[7],128);
    };
    check();
    ASSERT_TRUE(store.undo());
    TerrainPage page;
    ASSERT_EQ(store.lookup(2,TerrainKind::Voxel,k,page),VoxelRead::Ready);
    EXPECT_EQ(page.bytes[31],255);
    EXPECT_EQ(store.lookup(2,TerrainKind::Voxel,next,page),VoxelRead::Missing);
    EXPECT_EQ(store.lookup(3,TerrainKind::Voxel,k,page),VoxelRead::Ready);
    EXPECT_EQ(store.lookup(4,TerrainKind::Voxel,coarse,page),VoxelRead::Ready);
    ASSERT_TRUE(store.redo());
    check();
    store.close();
    ASSERT_TRUE(store.open(dir,8192,1));
    ASSERT_TRUE(store.bindGrid(grid));
    check();
}
TEST_F(TerrainStoreTest, RejectsPartialConflictingLockedAndCancelledMerges) {
    constexpr auto count=VoxelDataProvider::pageBytes;
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    for(int id=2;id<=4;++id) {
        TerrainPage page{{uint64_t(id),{0,0,0,0},0,id,TerrainKind::Voxel,TerrainOp::Masked},
                         std::vector<uint8_t>(2*count)};
        page.bytes[0]=uint8_t(100*id);
        page.bytes[count]=255;
        ASSERT_TRUE(tx->put(page));
    }
    ASSERT_TRUE(tx->commit());
    std::atomic<bool> cancel{false};
    auto reject=[&](std::vector<uint64_t> ids) {
        auto attempt=store.begin();
        ASSERT_TRUE(attempt);
        EXPECT_FALSE(attempt->mergeVoxelLayers(ids,cancel));
        EXPECT_FALSE(attempt->commit());
        EXPECT_EQ(store.generation(),1u);
    };
    reject({2,4});
    reject({2,3,4,5});
    cancel=true;
    reject({2,3,4});
    cancel=false;
    TerrainLayerSettings lock;
    lock.locked=true;
    ASSERT_TRUE(store.configureLayer(2,lock));
    reject({2,3,4});
}

TEST_F(TerrainStoreTest, DuplicateLayerPreservesEveryLevelAndHasSeparateHistory) {
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    auto fine=tile(1,2,0,1,-275), coarse=tile(1,1,0,1,-280);
    coarse.desc.key.lod=1;
    ASSERT_TRUE(tx->put(fine));
    ASSERT_TRUE(tx->put(coarse));
    ASSERT_TRUE(tx->commit());
    std::atomic<bool> cancel{false};
    tx=store.begin();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->duplicateLayer(1,2,cancel));
    ASSERT_TRUE(tx->commit());
    TerrainPage p;
    for(const auto& src:{fine,coarse}) {
        ASSERT_EQ(store.lookup(2,TerrainKind::Height,src.desc.key,p),VoxelRead::Ready);
        EXPECT_EQ(p.bytes,src.bytes);
        EXPECT_EQ(p.desc.order,src.desc.order+1);
    }
    ASSERT_TRUE(store.undo());
    EXPECT_EQ(store.lookup(2,TerrainKind::Height,fine.desc.key,p),VoxelRead::Missing);
    EXPECT_EQ(store.lookup(1,TerrainKind::Height,fine.desc.key,p),VoxelRead::Ready);
    ASSERT_TRUE(store.redo());
    tx=store.begin();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->eraseLayer(1));
    ASSERT_TRUE(tx->commit());
    EXPECT_EQ(store.lookup(1,TerrainKind::Height,fine.desc.key,p),VoxelRead::Missing);
    EXPECT_EQ(store.lookup(2,TerrainKind::Height,fine.desc.key,p),VoxelRead::Ready);
}

TEST_F(TerrainStoreTest, DuplicateRejectsCancelledHiddenLockedAndExistingTargets) {
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->put(tile(1,2,0,1,-275)));
    ASSERT_TRUE(tx->put(tile(2,3,0,1,-270)));
    ASSERT_TRUE(tx->commit());
    std::atomic<bool> cancel{true};
    const auto version=store.generation();
    auto reject=[&](uint64_t id) {
        auto attempt=store.begin();
        ASSERT_TRUE(attempt);
        EXPECT_FALSE(attempt->duplicateLayer(1,id,cancel));
        EXPECT_FALSE(attempt->commit());
        EXPECT_EQ(store.generation(),version);
    };
    reject(3);
    cancel=false;
    reject(2);
    TerrainLayerSettings props;
    props.visible=false;
    ASSERT_TRUE(store.configureLayer(1,props));
    reject(3);
    props.visible=true;
    props.locked=true;
    ASSERT_TRUE(store.configureLayer(1,props));
    reject(3);
}

TEST_F(TerrainStoreTest, SharedBaseIsReadOnlyAndPrivateDeltasRecoverAndExport) {
    auto original=tile(1,2,0,1,-275), changed=tile(1,2,0,1,-190);
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->put(original));
    ASSERT_TRUE(tx->put(tile(1,3,0,1,-270)));
    ASSERT_TRUE(tx->commit());
    store.close();
    const auto base=dir/"terrain.vta", work=dir/"first";
    const auto bytes=fs::file_size(base);
    TerrainStore other;
    ASSERT_TRUE(other.open(dir/"second",8192,1,base));
    ASSERT_TRUE(store.open(work,8192,1,base));
    EXPECT_FALSE(fs::exists(work/"terrain.vta"));
    EXPECT_EQ(fs::file_size(work/"terrain.delta"),0u);
    EXPECT_EQ(store.generation(),1u);
    const auto key=original.desc.key;
    TerrainStack stack;
    ASSERT_EQ(poll(key,stack),VoxelRead::Ready);
    ASSERT_EQ(stack.front()->bytes,original.bytes);
    tx=store.beginInteractive();
    ASSERT_TRUE(tx);
    TerrainPage page;
    ASSERT_EQ(tx->lookup(1,TerrainKind::Height,key,page),VoxelRead::Ready);
    EXPECT_EQ(page.bytes,original.bytes);
    ASSERT_TRUE(tx->put(changed));
    ASSERT_TRUE(tx->commit());
    EXPECT_LT(store.stats().diskBytes,bytes);
    ASSERT_TRUE(store.undo());
    ASSERT_EQ(store.read(key,stack,true),VoxelRead::Ready);
    EXPECT_EQ(stack.front()->bytes,original.bytes);
    ASSERT_TRUE(store.redo());
    tx=store.begin();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->put(tile(2,2,0,1,-170)));
    ASSERT_TRUE(tx->commit());
    ASSERT_EQ(other.read(key,stack,true),VoxelRead::Ready);
    EXPECT_EQ(stack.front()->bytes,original.bytes);
    EXPECT_EQ(other.stats().diskBytes,0u);
    store.close();
    std::ofstream(work/"terrain.delta",std::ios::binary|std::ios::app)<<"torn";
    ASSERT_TRUE(store.open(work));
    ASSERT_EQ(store.generation(),5u);
    EXPECT_EQ(fs::file_size(work/"terrain.delta"),store.stats().diskBytes);
    ASSERT_EQ(poll(key,stack),VoxelRead::Ready);
    ASSERT_EQ(stack.size(),2u);
    EXPECT_EQ(stack.back()->bytes,changed.bytes);
    EXPECT_FALSE(store.saveTo(dir));
    EXPECT_FALSE(store.saveTo(work));
    EXPECT_EQ(fs::file_size(base),bytes);
    ASSERT_TRUE(store.saveTo(dir/"export",5));
    store.close();
    ASSERT_TRUE(store.open(dir/"export"));
    EXPECT_EQ(store.generation(),5u);
    ASSERT_EQ(store.lookup(1,TerrainKind::Height,key,page),VoxelRead::Ready);
    EXPECT_EQ(page.bytes,changed.bytes);
    store.close();
    other.close();
    fs::rename(base,dir/"missing.vta");
    EXPECT_FALSE(store.open(work));
    EXPECT_FALSE(fs::exists(base));
}

TEST_F(TerrainStoreTest, ExportRejectsValidReplacementWithSameRevisionAndByteCount) {
    auto tx=store.begin();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->put(tile(1,2,0,1,-275)));
    ASSERT_TRUE(tx->commit());
    store.close();
    const auto base=dir/"terrain.vta", work=dir/"private";
    ASSERT_TRUE(store.open(work,8192,1,base));
    tx=store.begin();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->put(tile(2,3,0,1,-190)));
    ASSERT_TRUE(tx->commit());

    TerrainStore alternate;
    ASSERT_TRUE(alternate.open(dir/"alternate",8192,1));
    ASSERT_TRUE(alternate.bindGrid(grid));
    tx=alternate.begin();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->put(tile(1,2,0,1,-270)));
    ASSERT_TRUE(tx->commit());
    alternate.close();
    const auto replacement=dir/"alternate"/"terrain.vta";
    ASSERT_EQ(fs::file_size(replacement),fs::file_size(base));
    fs::rename(base,dir/"original.vta");
    fs::rename(replacement,base);
    EXPECT_FALSE(store.saveTo(dir/"bad",2));
    EXPECT_FALSE(fs::exists(dir/"bad"/"terrain.vta"));
    store.close();
    EXPECT_FALSE(store.open(work));
    fs::rename(base,replacement);
    fs::rename(dir/"original.vta",base);
    ASSERT_TRUE(store.open(work));
    ASSERT_TRUE(store.saveTo(dir/"saved",2));
}

TEST_F(TerrainStoreTest, VistaHandlesAndWorldBoundsSurviveMotionWithoutHeatingOrEditing) {
    const std::array<double,3> point{grid.originX+16.,grid.originY+16.,grid.originZ+16.};
    VistaRequest brush{1,{point,point},0,0}, other{2,{point,point},8,3};
    other.resources=VistaRequest::Density;
    const auto a=store.registerVista(brush), b=store.registerVista(other);
    ASSERT_NE(a,0u);
    ASSERT_NE(b,0u);
    ASSERT_NE(a,b);
    auto snapshot=store.vistaInterests();
    ASSERT_EQ(snapshot.size(),2u);
    EXPECT_TRUE(snapshot[0].overlaps(0,0,0,0));
    EXPECT_TRUE(snapshot[0].overlaps(1,1,1,0));
    EXPECT_EQ(snapshot[1].target,3u);
    EXPECT_EQ(snapshot[1].resources,unsigned(VistaRequest::Density));
    EXPECT_FALSE(store.updateVista(a,other));
    brush.bounds.low[0]+=16;
    brush.bounds.high[0]+=32;
    ASSERT_TRUE(store.updateVista(a,brush));
    EXPECT_FALSE(store.vistaInterests()[0].overlaps(0,0,0,0));
    EXPECT_TRUE(store.vistaInterests()[0].overlaps(3,0,0,0));
    brush.bounds.high[0]=point[0];
    EXPECT_FALSE(store.updateVista(a,brush));
    EXPECT_TRUE(store.releaseVista(a));
    EXPECT_FALSE(store.releaseVista(a));
    auto left=store.vistaInterests();
    ASSERT_EQ(left.size(),1u);
    EXPECT_EQ(left.front().owner,2u);
    EXPECT_EQ(store.viewGeneration(),0u);
    EXPECT_EQ(store.stats().reads,0u);
    EXPECT_EQ(store.stats().pages,0u);
    store.close();
    ASSERT_TRUE(store.open(dir));
    ASSERT_TRUE(store.bindGrid(grid));
    ASSERT_NE(store.registerVista(other),b);
    EXPECT_FALSE(store.releaseVista(b));
}

TEST_F(TerrainStoreTest, VistaOutstandingEditsSurviveReleaseAndStaleAcknowledgement) {
    const std::array<double,3> at{grid.originX+16.,grid.originY+16.,grid.originZ+16.};
    const TerrainBounds bounds{at,at};
    auto tx=store.beginInteractive();
    ASSERT_TRUE(tx);
    auto page=tile(1,1,0,1,-275);
    page.desc.key.z=1;
    auto handle=store.registerVista({9,bounds,0,0});
    ASSERT_NE(handle,0u);
    uint64_t first=0, latest=0;
    ASSERT_TRUE(tx->put(page));
    ASSERT_TRUE(tx->preview(&first,&bounds,nullptr,9));
    ASSERT_TRUE(tx->put(page));
    ASSERT_TRUE(tx->preview(&latest,&bounds,nullptr,9));
    ASSERT_TRUE(tx->commit());
    ASSERT_TRUE(store.releaseVista(handle));
    store.acknowledgeVista(first);
    const auto left=store.vistaInterests();
    ASSERT_EQ(left.size(),1u);
    EXPECT_TRUE(left.front().pending);
    EXPECT_EQ(left.front().revision,latest);
    const auto timed=store.registerVista({10,bounds,2,2,latest});
    ASSERT_NE(timed,0u);
    tx=store.beginInteractive();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->put(page));
    ASSERT_TRUE(tx->preview(nullptr,&bounds,nullptr,11));
    tx.reset();
    EXPECT_EQ(store.vistaInterests().size(),2u);
    store.acknowledgeVista(latest);
    EXPECT_TRUE(store.vistaInterests().empty());
    EXPECT_FALSE(store.releaseVista(timed));
}

TEST_F(TerrainStoreTest, VistaBoundedPendingRegionsNeverLoseUnpublishedSamples) {
    auto tx=store.beginInteractive();
    ASSERT_TRUE(tx);
    auto page=tile(1,0,0,1,-275);
    page.desc.key.z=1;
    for(int i=0;i<80;++i) {
        const std::array<double,3> point{grid.originX+16.*i+1,grid.originY+1.,grid.originZ+17.};
        const TerrainBounds bounds{point,point};
        page.desc.key.x=i;
        ASSERT_TRUE(tx->put(page));
        ASSERT_TRUE(tx->preview(nullptr,&bounds,nullptr,1));
    }
    const auto snapshot=store.vistaInterests();
    EXPECT_LE(snapshot.size(),64u);
    for(int i=0;i<80;++i)
        EXPECT_TRUE(std::any_of(snapshot.begin(),snapshot.end(),
            [i](const auto& region){return region.overlaps(i,0,1,0);}));
    tx.reset();
    EXPECT_TRUE(store.vistaInterests().empty());
}

TEST_F(TerrainStoreTest, UniformInteriorRequiresFourCompleteHeightOwners) {
    auto tx=store.begin();
    for(int z=-8;z<=-7;++z) for(int x=-2;x<=-1;++x) {
        auto p=tile(1,x,0,8,-180);
        p.desc.key.z=z;
        ASSERT_TRUE(tx->put(p));
    }
    ASSERT_TRUE(tx->commit());
    EXPECT_FALSE(store.mayCross({0,-2,3,-8}));
    EXPECT_TRUE(store.mayCross({0,-2,7,-8}));
    EXPECT_TRUE(store.mayCross({0,-1,3,-8}));
    auto p=tile(1,-2,0,8,-180);
    std::memcpy(p.bytes.data(),&TerrainHole,4);
    tx=store.begin();
    ASSERT_TRUE(tx->put(p));
    ASSERT_TRUE(tx->commit());
    EXPECT_TRUE(store.mayCross({0,-2,3,-8}));
    EXPECT_EQ(store.stats().reads,0);
}
TEST_F(TerrainStoreTest, SpansRemovalUndoAndDurableMixedStack) {
    auto low=tile(1,-2,-3,-1,21), high=tile(2,-2,1,2,100);
    TerrainPage brick{{3,{0,-2,-1,-8},-1,102,TerrainKind::Voxel,TerrainOp::Masked},
                      std::vector<uint8_t>(65536,255)};
    auto tx=store.begin(0);
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->put(low));
    ASSERT_TRUE(tx->put(high));
    ASSERT_TRUE(tx->put(brick));
    TerrainPage scratch;
    EXPECT_EQ(tx->lookup(1,TerrainKind::Height,high.desc.key,scratch),VoxelRead::Ready);
    EXPECT_EQ(scratch.bytes,low.bytes);
    EXPECT_FALSE(store.occupied(low.desc.key));
    ASSERT_TRUE(tx->commit());
    EXPECT_FALSE(store.begin(0));
    EXPECT_EQ(store.stats().ramBytes,0u);
    EXPECT_FALSE(store.occupied({0,-2,0,-8}));
    TerrainStack stack;
    ASSERT_EQ(store.read(brick.desc.key,stack,true),VoxelRead::Ready);
    ASSERT_EQ(stack.size(),2u);
    EXPECT_EQ(stack[0]->bytes,low.bytes);
    EXPECT_EQ(stack[1]->bytes,brick.bytes);
    tx=store.begin();
    ASSERT_TRUE(tx->put(tile(1,-2,2,3,200)));
    ASSERT_TRUE(tx->commit());
    EXPECT_FALSE(store.occupied(low.desc.key));
    EXPECT_EQ(store.revision(low.desc.key),2u);
    EXPECT_EQ(store.revision(high.desc.key),1u);
    ASSERT_EQ(poll({0,-2,2,-8},stack),VoxelRead::Ready);
    ASSERT_EQ(stack.size(),2u);
    EXPECT_EQ(stack.front()->desc.layer,2u);
    ASSERT_TRUE(store.undo());
    EXPECT_EQ(store.revision(low.desc.key),3u);
    EXPECT_TRUE(store.occupied(low.desc.key));
    ASSERT_TRUE(store.saveTo(dir/"copy",3));
    store.close();
    ASSERT_TRUE(store.open(dir/"copy"));
    auto other=grid; other.originY++;
    EXPECT_FALSE(store.bindGrid(other));
    ASSERT_TRUE(store.redo());
    EXPECT_EQ(store.revision(low.desc.key),4u);
    EXPECT_FALSE(store.occupied(low.desc.key));
    tx=store.begin();
    ASSERT_TRUE(tx->eraseLayer(3));
    ASSERT_TRUE(tx->commit());
    EXPECT_FALSE(store.occupied(brick.desc.key));
    ASSERT_TRUE(store.undo());
    ASSERT_TRUE(store.occupied(brick.desc.key));
}
TEST_F(TerrainStoreTest, BoundCacheRecoverTailAndRejectPayloadDamage) {
    auto tx=store.begin();
    for(int i=0;i<96;++i) ASSERT_TRUE(tx->put(tile(1,i,-4,8,float(i))));
    ASSERT_TRUE(tx->commit());
    auto end=store.stats().diskBytes;
    TerrainStack stack;
    for(int i=0;i<96;++i) {
        auto expected=tile(1,i,-4,8,float(i));
        ASSERT_EQ(poll(expected.desc.key,stack),VoxelRead::Ready);
        ASSERT_EQ(stack.size(),1u);
        EXPECT_EQ(stack.front()->bytes,expected.bytes);
    }
    auto stats=store.stats();
    EXPECT_LE(stats.peakBytes,8192u);
    EXPECT_LE(stats.peakQueue,1u);
    EXPECT_GE(stats.evictions,94u);
    EXPECT_EQ(stats.pages,96u);
    tx=store.begin();
    ASSERT_TRUE(tx->eraseLayer(1));
    ASSERT_TRUE(tx->commit());
    store.close();
    auto path=dir/"terrain.vta";
    fs::resize_file(path,fs::file_size(path)-1);
    ASSERT_TRUE(store.open(dir));
    EXPECT_EQ(store.stats().diskBytes,end);
    EXPECT_EQ(store.stats().pages,96u);
    store.close();
    std::fstream f(path,std::ios::binary|std::ios::in|std::ios::out);
    ASSERT_TRUE(f.seekp(512).put(1));
    f.close();
    ASSERT_TRUE(store.open(dir));
    EXPECT_TRUE(store.occupied({0,0,0,-8}));
    EXPECT_EQ(poll({0,0,0,-8},stack),VoxelRead::Failed);
    EXPECT_FALSE(store.saveTo(dir/"bad"));
}
TEST_F(TerrainStoreTest, AbortedAndOverfullStacksNeverPublish) {
    auto tx=store.begin();
    ASSERT_TRUE(tx->put(tile(1,1,0,1,3)));
    tx.reset();
    EXPECT_EQ(store.generation(),0u);
    tx=store.begin();
    for(unsigned i=1;i<=16;++i) ASSERT_TRUE(tx->put(tile(i,1,0,1,3)));
    EXPECT_FALSE(tx->put(tile(17,1,0,1,4)));
    EXPECT_FALSE(tx->commit());
    EXPECT_EQ(store.stats().pages,0u);
    EXPECT_EQ(fs::file_size(dir/"terrain.vta"),0u);
}

TEST_F(TerrainStoreTest, ClosedWorldBoundsMarkEveryCascadeWithoutLoadingOrCreatingCoverage) {
    // At x,y,z = 16 m from the origin, all eight L0 owners meet.
    TerrainBounds box{{-983,-284,-4},{-983,-284,-4}};
    ASSERT_TRUE(store.invalidateWorld(box));
    for(int x=0;x<=1;x++) for(int y=0;y<=1;y++) for(int z=0;z<=1;z++) {
        EXPECT_EQ(store.revision({0,x,y,z}),1u);
        EXPECT_FALSE(store.occupied({0,x,y,z}));
    }
    for(unsigned lod=1;lod<=10;lod++) EXPECT_EQ(store.revision({lod,0,0,0}),1u);
    EXPECT_EQ(store.revision({0,2,1,1}),0u);
    EXPECT_EQ(store.generation(),0u);
    EXPECT_EQ(store.stats().reads,0u);
    EXPECT_EQ(store.stats().pages,0u);
    EXPECT_EQ(store.stats().queueDepth,0u);
    box.low[1]=0;
    EXPECT_FALSE(store.invalidateWorld(box));
    EXPECT_EQ(store.viewGeneration(),1u);
}
TEST_F(TerrainStoreTest, RegionalPublicationReachesCoarseOnlyStackWithoutFaultingFinePages) {
    auto tx=store.begin();
    const VoxelChunkKey q{0,41,9,55};
    for(unsigned l=1;l<=10;++l) {
        auto page=tile(1,q.x>>l,q.y>>l,q.y>>l,-150.f);
        page.desc.key.lod=l;
        page.desc.key.z=q.z>>l;
        ASSERT_TRUE(tx->put(page));
    }
    ASSERT_TRUE(tx->commit());
    const std::array<double,3> p{grid.originX+16.*q.x+5,grid.originY+16.*q.y+5,grid.originZ+16.*q.z+5};
    const TerrainBounds box{p,p};
    tx=store.beginInteractive();
    uint64_t stamp=store.viewGeneration();
    for(unsigned i=0;i<110;++i) {
        uint64_t rev=0;
        ASSERT_TRUE(tx->preview(&rev,&box,&q));
        ASSERT_GT(rev,stamp);
        stamp=rev;
        ASSERT_FALSE(store.occupied(q));
        for(unsigned l=1;l<=10;++l) {
            const VoxelChunkKey ancestor{l,q.x>>l,q.y>>l,q.z>>l};
            EXPECT_TRUE(store.occupied(ancestor));
            EXPECT_EQ(store.revision(ancestor),rev);
        }
    }
    tx.reset();
    EXPECT_FALSE(store.occupied(q));
    EXPECT_EQ(store.stats().pages,10u);
    EXPECT_EQ(store.stats().reads,0u);
    EXPECT_EQ(store.stats().queueDepth,0u);
    for(unsigned l=1;l<=10;++l)
        EXPECT_GT(store.revision({l,q.x>>l,q.y>>l,q.z>>l}),stamp);
}

TEST_F(TerrainStoreTest, CameraPacketsLatchOneFrameAndExpireOnCancelOrCommit) {
    auto a=tile(1,1,0,1,-275);
    auto b=tile(1,1,0,1,-272);
    for(bool commit:{false,true}) {
        auto tx=store.beginInteractive();
        ASSERT_TRUE(tx);
        ASSERT_TRUE(tx->put(a));
        uint64_t first=0, latest=0;
        ASSERT_TRUE(tx->preview(&first));
        const auto packet=store.capturePreview();
        ASSERT_TRUE(packet);
        ASSERT_TRUE(tx->put(b));
        ASSERT_TRUE(tx->preview(&latest));
        ASSERT_GT(latest,first);
        EXPECT_EQ(store.revision(a.desc.key,packet.get()),first);
        EXPECT_EQ(store.revision(a.desc.key),latest);
        EXPECT_EQ(store.revision(a.desc.key,store.capturePreview().get()),latest);
        if(commit) ASSERT_TRUE(tx->commit());
        else tx.reset();
        EXPECT_FALSE(store.capturePreview());
        EXPECT_GT(store.revision(a.desc.key,packet.get()),first);
        EXPECT_EQ(store.revision(a.desc.key,packet.get()),store.revision(a.desc.key));
    }
}

TEST_F(TerrainStoreTest, PreviewWithdrawsAndReusedTailNeverAliasesCachedBytes) {
    auto a=tile(1,1,0,1,-275);
    a.desc.key.z=1;
    auto b=tile(1,1,0,1,-272);
    b.desc.key.z=1;
    TerrainStack stack;
    auto tx=store.begin();
    ASSERT_TRUE(tx->put(a));
    uint64_t v=0;
    ASSERT_TRUE(tx->preview(&v));
    EXPECT_EQ(v,1u);
    EXPECT_EQ(store.generation(),0u);
    EXPECT_EQ(store.revision({1,0,0,0}),v);
    ASSERT_EQ(poll(a.desc.key,stack),VoxelRead::Ready);
    ASSERT_EQ(stack.front()->bytes,a.bytes);
    ASSERT_TRUE(tx->put(b));
    ASSERT_TRUE(tx->preview(&v));
    EXPECT_EQ(v,2u);
    ASSERT_EQ(store.read(a.desc.key,stack,true),VoxelRead::Ready);
    EXPECT_EQ(stack.front()->bytes,b.bytes);
    tx.reset();
    EXPECT_GT(store.revision(a.desc.key),v);
    EXPECT_FALSE(store.occupied(a.desc.key));
    EXPECT_EQ(store.generation(),0u);
    EXPECT_EQ(fs::file_size(dir/"terrain.vta"),0u);
    tx=store.begin();
    ASSERT_TRUE(tx->put(b));
    ASSERT_TRUE(tx->preview());
    ASSERT_EQ(poll(b.desc.key,stack),VoxelRead::Ready);
    ASSERT_EQ(stack.front()->bytes,b.bytes);
    ASSERT_TRUE(tx->put(a));
    ASSERT_TRUE(tx->preview());
    ASSERT_TRUE(tx->commit());
    EXPECT_EQ(store.generation(),1u);
    ASSERT_TRUE(store.undo());
    EXPECT_FALSE(store.occupied(a.desc.key));
    EXPECT_FALSE(store.undo());
    store.close();
    ASSERT_TRUE(store.open(dir));
    ASSERT_TRUE(store.redo());
    ASSERT_EQ(poll(a.desc.key,stack),VoxelRead::Ready);
    EXPECT_EQ(stack.front()->bytes,a.bytes);
}

TEST_F(TerrainStoreTest, NewlySolidCornerCanEnterCameraPlanWithoutPageIdFeedback) {
    // One new solid sample at a corner creates triangles in eight L0
    // chunks. The first box-filtered value is only 32, so no L1 pixel
    // can report these children to the feedback pass.
    const VoxelChunkKey q{0,2,2,2};
    const std::array<double,3> point{grid.originX+32.,grid.originY+32.,grid.originZ+32.};
    const TerrainBounds box{point,point};
    auto tx=store.beginInteractive();
    for(unsigned l=0;l<=1;++l) {
        const int c=2>>l;
        TerrainPage page{{7,{l,c,c,c},c,1,TerrainKind::Voxel,TerrainOp::Masked},
                         std::vector<uint8_t>(65536)};
        page.bytes[0]=l ? 32 : 255;
        page.bytes[32768]=255;
        ASSERT_TRUE(tx->put(page));
    }
    ASSERT_TRUE(tx->preview(nullptr,&box,&q));
    const auto occupied=[&](PageKey k) {
        return store.mayCross({pageKeyLod(k),pageKeyX(k),pageKeyY(k),pageKeyZ(k)});
    };
    std::vector<NeededChunk> roots, leaves;
    std::unordered_set<PageKey> expected;
    for(int x=0;x<=1;++x) for(int y=0;y<=1;++y) for(int z=0;z<=1;++z) {
        const auto root=makePageKey(x,y,z,1);
        ASSERT_TRUE(occupied(root));
        roots.push_back({root,0,true});
        expected.insert(makePageKey(1+x,1+y,1+z,0));
    }
    AdaptiveResidency policy;
    const auto refine=[&](unsigned budget,unsigned floor) {
        policy.refine(roots,{},grid.x,grid.y,grid.z,budget,{64,64,200,600},occupied,
                      leaves,floor,store.previewInterest());
    };
    refine(0,0);
    EXPECT_TRUE(policy.splits().empty());
    refine(8,1);
    EXPECT_TRUE(policy.splits().empty());
    for(int i=0;i<5;++i) refine(8,0);
    ASSERT_EQ(leaves.size(),8u);
    for(const auto& leaf : leaves) EXPECT_EQ(expected.erase(leaf.key),1u);
    EXPECT_TRUE(expected.empty());
    EXPECT_EQ(store.stats().reads,0u);
    EXPECT_EQ(policy.pendingInterests().size(),8u);
    ASSERT_TRUE(tx->commit());
    EXPECT_FALSE(store.previewInterest().revision);
    // One sibling awaits a cold read beyond the feedback grace period.
    const auto cold=makePageKey(1,1,1,0);
    for(int i=0;i<10;++i) {
        policy.retireInterests(leaves,[&](PageKey k){return k!=cold;});
        refine(8,0);
        ASSERT_EQ(policy.pendingInterests().size(),1u);
    }
    policy.retireInterests(leaves,[](PageKey){return true;});
    EXPECT_TRUE(policy.pendingInterests().empty());
    for(int i=0;i<5;++i) refine(8,0);
    EXPECT_TRUE(policy.splits().empty());
    ASSERT_TRUE(store.undo());
    for (auto root : roots) EXPECT_FALSE(occupied(root.key));
}
}
