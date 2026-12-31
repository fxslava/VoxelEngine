#include "core/fields.h"
#include "renderer/passes/grassFields.h"
#include "material/stackUpload.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>

namespace {
using namespace core::fields;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;

Desc descriptor(Role role=Role::Scalar) {
    Desc d;
    d.role=role;
    d.name="Profile";
    d.format=channels(role)==1?Format::R8:Format::RGBA8;
    if(role==Role::Vegetation) d.fallback[0]=.5f;
    return d;
}

// Four tiles meet on the world origin. The reference heights and the stripe
// pattern are functions of world coordinates, independent of the chosen LOD.
HeightField sheet(const Desc& d,int side=64) {
    HeightField s;
    s.below=1.5f;
    s.above=.75f;
    s.feather=.5f;
    for(int z=-side/2;z<side/2;++z) for(int x=-side/2;x<side/2;++x) {
        auto& tile=s.tiles.try_emplace(Key{x>>4,0,z>>4},channels(d.role)).first->second;
        int index=(x&15)+16*(z&15);
        float u=(x+.5f)*d.pitch(),v=(z+.5f)*d.pitch();
        tile.heights[index]=.25f*u+.12f*v;
        auto* data=&tile.values[index*channels(d.role)];
        data[0]=uint8_t(128+80*std::sin(3*u+2*v));
        if(channels(d.role)>1) data[1]=255;
        if(channels(d.role)==4) {data[2]=80;data[3]=255;}
    }
    return s;
}
std::vector<Write> dense(const Desc& d,const HeightField& h,int side) {
    std::vector<Write> writes;
    for(int z=-side/8;z<side/8;++z) for(int y=-side/8;y<side/8;++y)
        for(int x=-side/8;x<side/8;++x) {
            Page p;
            for(int i=0;i<64;++i)
                p[i]=h.cell(d,4*x+i%4,4*y+i/16,4*z+(i/4)%4);
            writes.push_back({{x,y,z},p});
        }
    return writes;
}

struct TempFile {
    fs::path path=fs::temp_directory_path()/("hybrid-"+std::to_string(Clock::now().time_since_epoch().count())+".vvf");
    ~TempFile(){std::error_code ec;fs::remove(path,ec);}
};

TEST(HybridFields, StoredHeightAndVolumeShareSignedFilterAndArchive) {
    Library db;
    auto d=descriptor();
    auto h=sheet(d);
    auto id=db.createHeightfield(d,h);
    ASSERT_NE(id,0u)<<db.error();
    EXPECT_EQ(db.storage(id,{-1,0,-1}),Storage::Heightfield2D);
    EXPECT_EQ(db.storage(id,{-1,-9,-1}),Storage::Empty);
    EXPECT_TRUE(db.overrides(id).empty());
    auto original=db.sample(id,{0,0,0});
    EXPECT_NEAR(original[0],.5f,.01f);
    const Key key{-1,0,-1};
    Page implicit;
    ASSERT_TRUE(db.read(id,key,implicit));
    auto entries=db.directory(id);
    auto entry=std::find_if(entries.begin(),entries.end(),[&](auto& e){return e.key==key;});
    ASSERT_NE(entry,entries.end());
    Page before;
    ASSERT_TRUE(db.readRevision(id,*entry,before));
    EXPECT_EQ(before,implicit);
    // Completely erasing a tile is an explicit override, not a missing row.
    Page empty{};
    ASSERT_TRUE(db.apply(id,{{key,empty}}));
    EXPECT_EQ(db.storage(id,key),Storage::Constant);
    EXPECT_FALSE(db.readRevision(id,*entry,before));
    EXPECT_EQ(db.sample(id,{-.125f,.125f,-.125f})[0],0);
    EXPECT_EQ(db.storage(id,{0,0,-1}),Storage::Heightfield2D);
    TempFile file;
    ASSERT_TRUE(db.save(file.path))<<db.error();
    Library loaded;
    ASSERT_TRUE(loaded.load(file.path))<<loaded.error();
    EXPECT_EQ(loaded.sample(id,{-.125f,.125f,-.125f})[0],0);
    auto copy=loaded.duplicate(id,"Copy");
    ASSERT_NE(copy,0u);
    ASSERT_TRUE(loaded.apply(id,{{key,implicit}}));
    EXPECT_TRUE(loaded.overrides(id).empty());
    EXPECT_EQ(loaded.sample(id,{0,0,0}),original);
    EXPECT_EQ(loaded.sample(copy,{-.125f,.125f,-.125f})[0],0);
    auto updated=loaded.get(id);
    updated.resolution*=2;
    EXPECT_FALSE(loaded.update(updated,true));
    auto invalid=sheet(d);
    invalid.tiles.begin()->second.values.clear();
    d.name="Bad";
    EXPECT_EQ(loaded.createHeightfield(d,std::move(invalid)),0u);
}

TEST(HybridFields, SharedExteriorHasIndependentOverridesAndSurvivesReload) {
    Library db;
    auto d=descriptor(Role::Weights);
    d.origin={-16,0,-16};
    auto grid=std::make_shared<BandGrid>();
    grid->cells=64;
    grid->range=655.35f;
    grid->blocks.resize(9);
    for(unsigned z=0;z<=64;++z) for(unsigned x=0;x<=64;++x)
        grid->at(x,z)=200+2*x+(64u<<16);
    HeightField a;
    a.grid=grid;
    a.feather=.125f;
    Id first=db.createHeightfield(d,a);
    d.name="Runner up";
    a.secondary=true;
    Id second=db.createHeightfield(d,a);
    ASSERT_TRUE(first && second)<<db.error();
    for(float x:{-16.f,-.01f,16.f,16.01f,48.f}) {
        Point p{x,2+.02f*(x+16),.1f};
        EXPECT_NEAR(db.sample(first,p)[0]+db.sample(second,p)[0],1,1.e-5f);
        p[1]-=1.5f;
        EXPECT_EQ(db.sample(first,p)[0],0);
    }
    EXPECT_TRUE(db.directory(first).empty());
    EXPECT_FALSE(db.nearby(first,{16,2,0},2).empty());
    const Key k{32,2,16};
    Page original;
    ASSERT_TRUE(db.read(first,k,original));
    ASSERT_NEAR(original[32][0],191.f/255,.001f);
    Page painted=original;
    painted[32][0]=0;
    ASSERT_TRUE(db.apply(first,{{k,painted}}));
    EXPECT_EQ(db.storage(first,k),Storage::SparseVolume3D);
    EXPECT_EQ(db.storage(second,k),Storage::Heightfield2D);
    TempFile file;
    ASSERT_TRUE(db.save(file.path));
    Library saved;
    ASSERT_TRUE(saved.load(file.path))<<saved.error();
    ASSERT_EQ(saved.heightfield(first)->grid,saved.heightfield(second)->grid);
    Page test;
    ASSERT_TRUE(saved.read(first,k,test));
    EXPECT_EQ(test,painted);
    ASSERT_TRUE(saved.apply(first,{{k,original}}));
    EXPECT_TRUE(saved.overrides(first).empty());
    EXPECT_EQ(saved.storage(first,k),Storage::Heightfield2D);
}

TEST(HybridFields, FrozenOneSidedProfileAllowsIndependentCavePainting) {
    Library db;
    auto d=descriptor();
    auto h=sheet(d);
    h.above=0;
    for(auto& row:h.tiles) row.second.heights.fill(0);
    auto id=db.createHeightfield(d,h);
    ASSERT_NE(id,0u)<<db.error();
    Painter p(db);
    Brush b;
    b.radius=2.5f;
    b.falloff=0;
    b.directMask=true;
    ASSERT_TRUE(p.begin(id,b));
    ASSERT_TRUE(p.move({0,0,0}));
    ASSERT_TRUE(p.end());
    EXPECT_EQ(db.sample(id,{0,-.625f,0})[0],1);
    EXPECT_EQ(db.sample(id,{0,.625f,0})[0],0);
    EXPECT_EQ(db.sample(id,{0,-2.125f,0})[0],0);
    ASSERT_TRUE(p.undo());
    EXPECT_TRUE(db.overrides(id).empty());
    const auto reference=db.sample(id,{0,-.625f,0});
    uint64_t token=0;
    db.changes(token);
    b.mode=Mode::Volume;
    b.radius=.75f;
    const Point cave{0,-4,0};
    ASSERT_TRUE(p.begin(id,b));
    ASSERT_TRUE(p.move(cave));
    ASSERT_TRUE(p.end());
    auto changes=db.changes(token);
    ASSERT_EQ(changes.size(),1u);
    EXPECT_LT(changes[0].hi[1],-1.5f);
    EXPECT_EQ(db.storage(id,{-1,-4,0}),Storage::SparseVolume3D);
    EXPECT_EQ(db.sample(id,cave)[0],1);
    EXPECT_EQ(db.sample(id,{0,-.625f,0}),reference);
    EXPECT_TRUE(p.undo());
    EXPECT_EQ(db.sample(id,cave)[0],0);
    EXPECT_TRUE(p.redo());
    EXPECT_EQ(db.sample(id,cave)[0],1);
    b.op=Op::Erase;
    ASSERT_TRUE(p.begin(id,b));
    ASSERT_TRUE(p.move(cave));
    ASSERT_TRUE(p.end());
    EXPECT_EQ(db.sample(id,cave)[0],0);
    ASSERT_TRUE(p.undo());
    EXPECT_EQ(db.sample(id,cave)[0],1);
    TempFile file;
    ASSERT_TRUE(db.save(file.path));
    Library reopened;
    ASSERT_TRUE(reopened.load(file.path));
    EXPECT_EQ(reopened.sample(id,cave)[0],1);
    EXPECT_EQ(reopened.sample(id,{0,-.625f,0}),reference);
    EXPECT_EQ(reopened.sample(id,{0,-2.5f,0})[0],0);
}

TEST(HybridFields, ExistingPageReadersConsumeColorDensityAndWeights) {
    auto& db=library();
    for(auto role:{Role::Color,Role::Colormap,Role::Vegetation,Role::Weights,Role::Scalar}) {
        auto d=descriptor(role);
        d.name="Hybrid "+std::to_string(int(role));
        auto id=db.createHeightfield(d,sheet(d,32));
        ASSERT_TRUE(id)<<db.error();
        wave6::StackUpload::Mask mask;
        mask.desc=db.get(id);
        mask.refresh();
        ASSERT_TRUE(mask.pages.count({-1,0,-1}));
        const auto packed=mask.pages.at({-1,0,-1}).data[15];
        auto sample=db.sample(id,{-.125f,.125f,-.125f});
        for(int i=0;i<channels(role);++i)
            EXPECT_NEAR(float((packed>>(8*i))&255)/255,sample[i],1.f/255.f);
        EXPECT_EQ(db.sample(id,{0,-10,0}),d.fallback);
        EXPECT_TRUE(db.remove(id));
    }
}

TEST(HybridFields, CompareSignedSixteenMetrePatch) {
    // All cases traverse the identical points, including both sides of zero
    // and signed 4^3 and 16^2 seams. The volume cases submit every cell once.
    std::vector<Point> queries;
    for(int i=-128;i<128;++i) for(int j=-16;j<16;++j) {
        float x=i/16.f, z=j/2.f;
        queries.push_back({x,.25f*x+.12f*z-.25f,z});
    }
    std::vector<float> reference;
    for(char which:std::string("BACD")) {
        Library db;
        auto d=descriptor();
        int n=which=='A'?16:64;
        d.resolution=16.f/n;
        auto h=sheet(d,n);
        Id id;
        if(which=='A'||which=='B') {
            id=db.create(d);
            ASSERT_TRUE(db.apply(id,dense(d,h,n)))<<db.error();
        } else id=db.createHeightfield(d,h);
        ASSERT_NE(id,0u)<<db.error();
        double latency=0;
        if(which=='D') {
            Painter paint(db);
            Brush b;
            b.mode=Mode::Volume;
            b.radius=.75f;
            b.directMask=true;
            // Excavation changes only the position at which we query the field.
            const Point cut{0,-4,0};
            ASSERT_EQ(db.sample(id,cut)[0],0);
            ASSERT_TRUE(db.overrides(id).empty());
            auto begin=Clock::now();
            ASSERT_TRUE(paint.begin(id,b));
            ASSERT_TRUE(paint.move(cut));
            ASSERT_TRUE(paint.end());
            latency=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
            EXPECT_GT(db.sample(id,cut)[0],.9f);
        }
        std::vector<float> actual(queries.size());
        std::vector<double> ns;
        for(int rep=0;rep<6;++rep) {
            auto begin=Clock::now();
            for(size_t i=0;i<queries.size();++i) actual[i]=db.sample(id,queries[i])[0];
            if(rep) ns.push_back(std::chrono::duration<double,std::nano>(Clock::now()-begin).count()/queries.size());
        }
        std::sort(ns.begin(),ns.end());
        if(which=='B') reference=actual;
        double maxError=0,sum=0;
        for(size_t i=0;i<actual.size();++i) {
            const double error=std::abs(reference[i]-actual[i]);
            sum+=error;
            maxError=std::max(maxError,error);
        }
        if(which!='A') EXPECT_LE(maxError,1.e-6);
        TempFile file;
        ASSERT_TRUE(db.save(file.path));
        auto s=db.stats(id);
        RecordProperty("case_"+std::string(1,which),
            "pitch_m="+std::to_string(d.pitch())+" sample_ns="+std::to_string(ns[2])+
            " ram_bytes="+std::to_string(s.ramBytes)+" backing_bytes="+std::to_string(s.diskBytes)+
            " saved_bytes="+std::to_string(fs::file_size(file.path))+
            " explicit_rows="+std::to_string(db.overrides(id).size())+
            " max_abs_error="+std::to_string(maxError)+" mean_abs_error="+std::to_string(sum/queries.size())+
            " first_cave_stroke_us="+std::to_string(latency));
    }
}
} // namespace
