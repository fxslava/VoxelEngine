#include "core/fields.h"
#include "material/proceduralAssets.h"
#include "material/terrainColor.h"
#include "material/densityAuthoring.h"
#include "material/stackUpload.h"
#include "material/vegetationUpload.h"
#include "material/exteriorMask.h"
#include "renderer/passes/grassFields.h"
#include <gtest/gtest.h>

namespace {
using namespace core::fields;
namespace pm=isolith::materials;
struct GrassRuntime : testing::Test {
    Library prior=library();
    pm::Stack original=pm::current(),stack=pm::migrate();
    renderer::grass::GrassZones zones;
    renderer::grass::GrassFields fields;
    void SetUp() override {
        library()=Library{};
        zones.configure(16);
        stack.distributions.push_back({80,"Grass",0,0,0,1,true,false,pm::grassUri});
        stack.colors.push_back({81,"Surface color",0,0,0,1,false});
        stack.colors.back().blend=pm::Blend::LowFrequency;
        pm::replaceDocument(stack);
    }
    void TearDown() override {
        library()=std::move(prior);
        pm::replaceDocument(std::move(original));
    }
    Id colormap(float x=0) {
        Desc d;
        d.role=Role::Colormap;
        d.format=Format::RGBA8;
        d.name=x==0 ? "Tint" : "Second tint";
        d.origin[0]=x;
        return library().create(d);
    }
    void paint(Id id,float red) {
        Page page{};
        page.fill({red,.4f,.1f,1});
        ASSERT_TRUE(library().apply(id,{{{},page}}));
    }
    // Keep the eye in the same resident chunk. Color-only changes may
    // advance the tint stamp but must never regenerate blade geometry.
    uint32_t centerStamp(unsigned frame) {
        auto chunks=zones.plan(.1f,.1f,.25f,frame);
        fields.tag(chunks,4.f);
        uint32_t stamp=0;
        for(const auto& chunk:chunks) {
            if(frame>1) EXPECT_EQ(chunk.dirty,0u);
            if(chunk.x==0 && chunk.z==0) stamp=chunk.reserved;
            if(chunk.x==-2 && chunk.z==-2) EXPECT_EQ(chunk.reserved,0u);
        }
        return stamp;
    }
};
TEST_F(GrassRuntime, MaterialFootprintsAreSparseIndependentAndSigned) {
    namespace veg=isolith::vegetation;
    wave6::Settings s;
    s.vegetation=true;
    s.geology=true;
    s.tiling=8;
    stack.voxelPlacement=true;
    stack.distributions.front().slopeMax=52;
    stack.distributions.push_back({82,"Down",0,0,0,.5f,true,false,"dist://ceiling"});
    auto& row=stack.distributions.back();
    row.slopeMin=125;
    row.slopeMax=180;
    Desc mask;
    mask.name="Suppress";
    mask.role=Role::Pair;
    mask.format=Format::RGBA8;
    row.field=library().create(mask);
    row.densityOverride=true;
    mask.name="Separate pigment";
    mask.role=Role::Color;
    row.vegetationColor=library().create(mask);
    pm::replaceDocument(stack);
    auto asset=std::make_shared<veg::Asset>();
    asset->footprint.width=.6f;
    asset->footprint.depth=.8f;
    asset->footprint.mips.emplace_back();
    auto& mip=asset->footprint.mips.back();
    mip.albedo={0x80403020u};
    mip.normalTint={0x807fff7fu};
    wave6::VegetationUpload data;
    wave6::GeologySource geology;
    auto sync=[&](uint64_t revision=1) {
        s.dirty.clear();
        geology.sync(s);
        data.sync(s,geology,{},revision,[&](const std::string&){return asset;});
    };
    sync();
    ASSERT_GE(data.words.size(),36+64);
    EXPECT_EQ(data.words[0],2u);
    EXPECT_EQ(data.words[4],2u); // downward band
    EXPECT_EQ(data.words[35],1u); // upward band
    constexpr unsigned base=36+32;
    ASSERT_NE(data.words[base],0u);
    ASSERT_TRUE(data.words[base+2]&8u);
    EXPECT_EQ(data.words[base+22],mip.albedo[0]);
    EXPECT_EQ(data.words[base+23],mip.normalTint[0]);
    const auto generation=data.generation;
    const auto source=s.source;
    s.vegetationFar=82;
    s.vegetationLod=4;
    s.vegetationStrength=.75f;
    s.vegetationBoostStart=2;
    s.vegetationBoostEnd=6;
    s.vegetationBoost=1.75f;
    s.vegetationGrazing=.45f;
    sync();
    EXPECT_EQ(source,s.source);
    EXPECT_EQ(generation,data.generation);
    EXPECT_TRUE(geology.regions.empty());
    Page page{};
    page[2+4+16*3]={0,1,0,0};
    ASSERT_TRUE(library().apply(row.field,{{{-1,1,1},page}}));
    sync();
    EXPECT_EQ(source,s.source);
    EXPECT_GT(data.generation,generation);
    // One eraser texel survives both levels at its signed depth only.
    const auto plane=data.words.at(data.words.at(base)+7);
    ASSERT_NE(plane,0u);
    const auto levels=data.words.at(plane);
    ASSERT_GE(levels,2u);
    const unsigned depth[]={2,3,1};
    for(unsigned axis=0;axis<3;axis++) for(unsigned lod=0;lod<2;lod++) {
        const auto dir=plane+1+2*(axis*levels+lod);
        const auto start=data.words.at(dir);
        const auto cap=data.words.at(dir+1)+1;
        unsigned found=0;
        for(unsigned j=0;j<cap;j++) {
            const auto entry=start+j*4;
            const auto payload=data.words.at(entry+3);
            if(!payload) continue;
            ++found;
            EXPECT_EQ(data.words.at(entry+2),axis==0?~0u:1u);
            for(unsigned layer=0;layer<4;layer++) {
                float opacity=0;
                std::memcpy(&opacity,&data.words.at(payload+layer*4+1),sizeof(opacity));
                EXPECT_FLOAT_EQ(opacity,depth[axis]==layer?(lod?1.f/256:1.f/16):0.f);
            }
        }
        EXPECT_EQ(found,1u);
    }
    ASSERT_EQ(geology.regions.size(),1u);
    const auto& bounds=geology.regions.front();
    EXPECT_LT(bounds[0],-1);
    EXPECT_GT(bounds[3],0);
    EXPECT_GT(bounds[0],-5);
    EXPECT_LT(bounds[3],5);
    page.fill({1,.25f,0,1});
    ASSERT_TRUE(library().apply(row.vegetationColor,{{{3,-1,2},page}}));
    sync();
    ASSERT_EQ(geology.regions.size(),1u);
    EXPECT_NE(data.words[base+1],0u);
    EXPECT_EQ(source,s.source);
    mip.albedo[0]=0x90603010u;
    sync(2);
    EXPECT_GT(s.source,source);
    EXPECT_EQ(data.words[base+22],mip.albedo[0]);
    // One minimally covered pixel survives a completely empty RGBA8 tail.
    mip.albedo[0]=0;
    auto fine=mip;
    fine.width=fine.height=4;
    fine.albedo.assign(16,0xffffff);
    fine.normalTint.assign(16,0);
    fine.albedo[7]=0x010a2040;
    fine.normalTint[7]=0x807fff7f;
    asset->footprint.mips.insert(asset->footprint.mips.begin(),fine);
    sync(3);
    float alpha=0;
    std::memcpy(&alpha,&data.words[base+26],sizeof(alpha));
    EXPECT_FLOAT_EQ(alpha,1.f/(16*255));
    EXPECT_EQ(data.words[base+22],0x000a2040u);
    EXPECT_EQ(data.words[base+23],0x807fff7fu);
    s.vegetation=false;
    sync(3);
    EXPECT_TRUE(data.words.empty());
}
TEST_F(GrassRuntime, ZeroDensityDoesNotReactivateImplicitGrass) {
    auto refresh=[&] {
        pm::publish(stack);
        ASSERT_TRUE(fields.update(zones,0,0));
    };
    stack.distributions.front().weight=0;
    refresh();
    EXPECT_TRUE(fields.suppressImplicitGrass());
    stack.distributions.front().weight=1;
    refresh();
    EXPECT_FALSE(fields.suppressImplicitGrass());
    stack.distributions.front().enabled=false;
    refresh();
    EXPECT_TRUE(fields.suppressImplicitGrass());
    stack.distributions.clear();
    refresh();
    EXPECT_FALSE(fields.suppressImplicitGrass());
}
TEST_F(GrassRuntime, DetachedMaskNeverInvertsMountainSuitability) {
    Desc mask;
    mask.name="Distribution";
    auto& row=stack.distributions.front();
    row.field=library().create(mask);
    ASSERT_NE(row.field,0u);
    row.invert=true;
    auto expectFlags=[&](uint32_t expected) {
        pm::publish(stack);
        ASSERT_TRUE(fields.update(zones,0,0));
        ASSERT_EQ(fields.vegetation.pad,1u);
        ASSERT_GE(fields.bytes.size(),48u);
        // grass.hlsl reads the flags in rule.y after the 32-byte grid.
        uint32_t flags=0;
        std::memcpy(&flags,fields.bytes.data()+36,sizeof(flags));
        EXPECT_EQ(flags,expected);
    };
    expectFlags(3);
    row.field=0; // Older documents retain invert when the mask is detached.
    expectFlags(0);
}
TEST_F(GrassRuntime, ExteriorOnlyRestrictsProceduralBase) {
    stack.voxelPlacement=true;
    auto legacy=pm::io::encode(stack);
    EXPECT_FALSE(legacy["distributions"][0].contains("exterior"));
    EXPECT_FALSE(pm::io::readStack(legacy,{}).distributions.front().exterior);
    EXPECT_TRUE(pm::exteriorMask({},1.f).empty());

    Desc mask;
    mask.name="Local density";
    mask.role=Role::Pair;
    mask.format=Format::RGBA8;
    auto id=library().create(mask);
    ASSERT_NE(id,0u);
    auto& rows=stack.distributions;
    rows[0].exterior=true;
    rows.push_back({82,"Outside or painted",0,id,0,.5f,true,false,"dist://outside"});
    rows.back().exterior=rows.back().densityOverride=true;
    rows.push_back({83,"Direct mask",0,id,0,.5f,true,false,"dist://direct"});
    rows.back().exterior=true;
    rows.push_back({84,"Cave ceiling",0,0,0,.5f,true,false,"dist://ceiling"});
    rows.back().slopeMin=125;
    rows.back().slopeMax=180;
    ASSERT_EQ(pm::io::readStack(pm::io::encode(stack),{}),stack);
    pm::publish(stack);
    ASSERT_TRUE(fields.update(zones,0,0,0));
    ASSERT_EQ(fields.meshes.size(),3u);
    ASSERT_GE(fields.bytes.size(),4*144u);
    auto flags=[&](unsigned address) {
        uint32_t value=0;
        std::memcpy(&value,fields.bytes.data()+address+36,sizeof(value));
        return value;
    };
    EXPECT_EQ(flags(0),8u);
    EXPECT_EQ(flags(fields.meshes[0].address),8u|4u|2u);
    EXPECT_EQ(flags(fields.meshes[1].address),2u);
    EXPECT_EQ(flags(fields.meshes[2].address),0u);
}
TEST_F(GrassRuntime, MigratedSurfaceKeepsLocalColormapAndCameraReuse) {
    auto id=colormap();
    paint(id,.6f);
    ASSERT_TRUE(fields.update(zones,0,0));
    ASSERT_NE(fields.color.buckets,0u);
    auto first=centerStamp(1);
    EXPECT_FALSE(fields.update(zones,.1f,.1f));
    EXPECT_EQ(centerStamp(2),first);
    paint(id,.8f);
    ASSERT_TRUE(fields.update(zones,.1f,.1f));
    EXPECT_NE(centerStamp(3),first);
}
TEST_F(GrassRuntime, BoundColorsNeverApplyTwiceOrLeakWhenHidden) {
    auto id=colormap();
    paint(id,.6f);
    ASSERT_TRUE(fields.update(zones,0,0));
    auto initial=centerStamp(1);
    stack.colors.push_back({82,"Authored",0,id,0,1,false});
    pm::publish(stack);
    ASSERT_TRUE(fields.update(zones,0,0));
    EXPECT_EQ(fields.color.buckets,0u);
    auto detached=centerStamp(2);
    EXPECT_NE(detached,initial);
    paint(id,.7f);
    fields.update(zones,0,0);
    EXPECT_EQ(fields.color.buckets,0u);
    EXPECT_EQ(centerStamp(3),detached);
    stack.colors.back().enabled=true;
    pm::publish(stack);
    paint(id,.8f);
    fields.update(zones,0,0);
    EXPECT_EQ(fields.color.buckets,0u);
    EXPECT_NE(centerStamp(4),detached);
    auto legacy=colormap(4);
    paint(legacy,.4f);
    ASSERT_TRUE(fields.update(zones,0,0));
    EXPECT_NE(fields.color.buckets,0u);
    EXPECT_EQ(fields.color.origin[0],4.f);
}
struct Editing : testing::Test {
    Library db;
    Painter tool{db};
    Point p{.125f,.125f,.125f};
    Desc d;
    Id create(const char* name,Value v={}) {
        d.name=name;
        d.fallback=v;
        return db.create(d);
    }
    void TearDown() override { pm::replaceDocument(pm::migrate()); }
    Brush brush;
    void stamp(Id id) {
        ASSERT_TRUE(tool.begin(id,brush));
        ASSERT_TRUE(tool.move(p));
        ASSERT_TRUE(tool.end());
    }
};
TEST_F(Editing, NormalizedMasksOneUndoAcrossNegativePageBoundary) {
    auto a=create("A",{.2f}), b=create("B",{.4f}), c=create("C",{.2f});
    auto stack=pm::migrate({a,b,c,0});
    pm::replaceDocument(stack);
    brush.value={.6f};
    brush.falloff=0;
    stamp(a);
    for(float x:{-.125f,.125f}) {
        p[0]=x;
        EXPECT_FLOAT_EQ(db.sample(a,p)[0],.6f);
        EXPECT_FLOAT_EQ(db.sample(b,p)[0],.2f);
        EXPECT_FLOAT_EQ(db.sample(c,p)[0],.1f);
    }
    ASSERT_TRUE(tool.undo());
    for(Id id:{a,b,c}) EXPECT_EQ(db.stats(id).pages,0u);
    ASSERT_TRUE(tool.redo());
    EXPECT_FLOAT_EQ(db.sample(b,p)[0],.2f);
    ASSERT_TRUE(tool.begin(a,brush));
    ASSERT_TRUE(tool.move({.875f,0,0}));
    EXPECT_FALSE(tool.end(true));
    EXPECT_FLOAT_EQ(db.sample(c,p)[0],.1f);
}
TEST_F(Editing, DirectMaskHonorsLocksAndLeavesOtherWeightsAndGridsAlone) {
    auto a=create("A",{.25f}), b=create("B",{.5f});
    auto stack=pm::migrate({a,b,0,0});
    pm::replaceDocument(stack);
    brush.directMask=true;
    const auto revision=db.stats(b).revision;
    stamp(a);
    EXPECT_FLOAT_EQ(db.sample(a,p)[0],1.f);
    EXPECT_EQ(db.stats(b).revision,revision);
    ASSERT_TRUE(tool.undo());
    EXPECT_FLOAT_EQ(db.sample(a,p)[0],.25f);
    ASSERT_TRUE(tool.redo());
    EXPECT_EQ(db.stats(b).revision,revision);
    ASSERT_TRUE(tool.undo());
    auto other=db.get(b);
    other.resolution=1;
    ASSERT_TRUE(db.update(other));
    stamp(a);
    ASSERT_TRUE(tool.undo());
    stack.layers.front().locked=true;
    pm::publish(stack);
    EXPECT_FALSE(tool.begin(a,brush));
}
TEST_F(Editing, LockedMassChannelsAndAtomicReject) {
    d.role=Role::Weights;
    d.format=Format::RGBA8;
    auto a=create("A",{.1f,.2f,.3f,.4f}), b=create("B",{.25f});
    auto stack=pm::migrate({a,b,a,0});
    stack.layers[0].channel=1;
    stack.layers[1].locked=true;
    stack.layers[2].channel=3;
    pm::replaceDocument(stack);
    brush.mask=2;
    stamp(a);
    EXPECT_EQ(db.sample(a,p),Value({.1f,.75f,.3f,0}));
    EXPECT_FALSE(tool.begin(b,brush=Brush{}));
    auto before=db.stats(a).revision;
    EXPECT_FALSE(db.applyBatch({{a,{{{},Page{}}}},{999,{{{},Page{}}}}}));
    EXPECT_EQ(db.stats(a).revision,before);
    EXPECT_EQ(db.sample(a,p)[1],.75f);
}
TEST_F(Editing, DistributionDabsBypassNormalizationAndEraseToZeroOccupancy) {
    auto a=create("Shared",{.25f}), b=create("Geology",{.5f});
    auto stack=pm::migrate({a,b,0,0});
    stack.distributions.push_back({89,"Plant",0,a,0,1,true,true,"dist://test"});
    pm::replaceDocument(stack);
    const auto revision=db.stats(b).revision;
    brush.density=DensityMask::Inverted;
    brush.falloff=0;
    uint64_t cursor=0;
    db.changes(cursor);
    ASSERT_TRUE(tool.begin(a,brush));
    ASSERT_TRUE(tool.move(p));
    EXPECT_FLOAT_EQ(db.sample(a,p)[0],0);
    EXPECT_FALSE(db.changes(cursor).empty());
    ASSERT_TRUE(tool.move({-1.125f,p[1],p[2]}));
    EXPECT_FALSE(db.changes(cursor).empty());
    ASSERT_TRUE(tool.end());
    brush.op=Op::Erase;
    stamp(a);
    EXPECT_FLOAT_EQ(db.sample(a,p)[0],1);
    ASSERT_TRUE(tool.undo());
    EXPECT_FLOAT_EQ(db.sample(a,p)[0],0);
    ASSERT_TRUE(tool.redo());
    EXPECT_FLOAT_EQ(db.sample(a,p)[0],1);
    brush.density=DensityMask::Direct;
    stamp(a);
    EXPECT_FLOAT_EQ(db.sample(a,p)[0],0);
    EXPECT_EQ(db.stats(b).revision,revision);
}
TEST_F(Editing, IndependentMasksAndAtomicDistributionErase) {
    auto shared=create("Geology",{.8f});
    auto stack=pm::migrate({shared,0,0,0});
    stack.distributions={{81,"Grass",0,0,0,1,true,false,pm::grassUri},
                         {82,"A",0,shared,0,1,true,false,"dist://fern"},
                         {83,"B",0,shared,0,1,true,false,"dist://fern"},
                         {84,"Stone",0,shared,0,1,true,false,"dist://rock",true}};
    auto& rows=stack.distributions;
    ASSERT_TRUE(pm::prepareDensity(stack,81,true,db));
    EXPECT_TRUE(rows[0].densityOverride);
    EXPECT_NE(rows[1].field,shared);
    EXPECT_EQ(rows[2].field,rows[1].field);
    EXPECT_EQ(rows[3].field,shared);
    const Id overlay=rows[0].field, a=rows[1].field;
    pm::replaceDocument(stack);
    brush.density=DensityMask::Override;
    brush.op=Op::Erase;
    brush.strength=.5f;
    brush.falloff=0;
    ASSERT_TRUE(tool.begin(overlay,brush,{{overlay,0,DensityMask::Override},
                    {a,0,DensityMask::Direct},{a,0,DensityMask::Direct}}));
    ASSERT_TRUE(tool.move(p));
    ASSERT_TRUE(tool.end());
    EXPECT_NEAR(db.sample(overlay,p)[1],.5f,.003f);
    EXPECT_NEAR(db.sample(a,p)[0],.4f,.001f);
    EXPECT_FLOAT_EQ(db.sample(shared,p)[0],.8f);
    EXPECT_EQ(db.sample(overlay,{5,5,5}),Value{});
    ASSERT_TRUE(tool.undo());
    EXPECT_EQ(db.sample(overlay,p),Value{});
    EXPECT_NEAR(db.sample(a,p)[0],.8f,.001f);
    ASSERT_TRUE(tool.redo());
    EXPECT_NEAR(db.sample(a,p)[0],.4f,.001f);
    EXPECT_NEAR(db.sample(overlay,p)[1],.5f,.003f);
    ASSERT_TRUE(pm::prepareDensity(stack,82,false,db));
    EXPECT_NE(rows[1].field,rows[2].field);
}
TEST_F(Editing, IndependentDistributionAndDisabledNormalization) {
    auto a=create("A",{.25f}), b=create("B",{.5f}), grass=create("Grass",{.8f});
    auto stack=pm::migrate({a,b,0,0});
    stack.distributions.push_back({89,"Grass",0,grass,0,1,true,false,pm::grassUri});
    pm::replaceDocument(stack);
    stamp(grass);
    EXPECT_FLOAT_EQ(db.sample(b,p)[0],.5f);
    stamp(a);
    EXPECT_FLOAT_EQ(db.sample(grass,p)[0],1);
    EXPECT_FLOAT_EQ(db.sample(b,p)[0],0);
    ASSERT_TRUE(tool.undo());
    stack.normalize=false;
    pm::publish(stack);
    stamp(a);
    EXPECT_FLOAT_EQ(db.sample(b,p)[0],.5f);
}
TEST_F(Editing, InvertedMaskPreservesLockedDefaultAndRejectsMismatchedGrids) {
    auto a=create("A",{.75f}), b=create("B",{.5f});
    auto stack=pm::migrate({a,b,0,0});
    stack.layers[0].invert=true;
    pm::replaceDocument(stack);
    brush.value={.25f};
    stamp(a);
    EXPECT_NEAR(db.sample(b,p)[0],1.f/6,1.e-6f);
    ASSERT_TRUE(tool.undo());
    auto desc=db.get(b);
    desc.resolution=1;
    ASSERT_TRUE(db.update(desc));
    EXPECT_FALSE(tool.begin(a,brush));
}
TEST_F(Editing, MinimumInteractiveRadiusReachesAllEightCellsAtPageCorner) {
    d.lod=3;
    auto id=create("Mask");
    brush.radius=d.pitch();
    p={0,0,0};
    stamp(id);
    for(float x:{-1.f,1.f}) for(float y:{-1.f,1.f}) for(float z:{-1.f,1.f})
        EXPECT_GT(db.sample(id,{x,y,z})[0],0.f);
    EXPECT_TRUE(tool.undo());
    EXPECT_TRUE(db.directory(id).empty());
}
TEST_F(Editing, ColorLayerCreationUndoPreservesDataAndStrokeRedoIdentity) {
    d.role=Role::Color;
    d.format=Format::RGBA8;
    const auto id=create("Paint color");
    Library::EmptyField token;
    brush.value={.8f,.3f,.1f,.75f};
    stamp(id);
    EXPECT_FALSE(db.detachEmpty(id,token));
    ASSERT_TRUE(tool.undo());
    ASSERT_TRUE(db.detachEmpty(id,token));
    EXPECT_FALSE(db.get(id).id);
    Library unrelated;
    EXPECT_FALSE(unrelated.restoreEmpty(token));
    const auto collision=create("Paint color");
    EXPECT_FALSE(db.restoreEmpty(token));
    ASSERT_TRUE(db.remove(collision));
    ASSERT_TRUE(db.restoreEmpty(token));
    EXPECT_FALSE(db.restoreEmpty(token));
    EXPECT_EQ(db.get(id).name,"Paint color");
    ASSERT_TRUE(tool.redo());
    EXPECT_FLOAT_EQ(db.sample(id,p)[3],.75f);
    brush.op=Op::Erase;
    stamp(id);
    EXPECT_EQ(db.sample(id,p),Value{});
    ASSERT_TRUE(tool.undo());
    EXPECT_FLOAT_EQ(db.sample(id,p)[3],.75f);
}
TEST_F(Editing, SoftColorDoesNotDarkenOrPaintSingleSlice) {
    d.role=Role::Colormap;
    d.format=Format::RGBA8;
    auto a=create("Color");
    brush.value={.9f,.6f,.2f,1};
    brush.strength=.5f;
    stamp(a);
    p[1]+=.5f;
    EXPECT_FLOAT_EQ(db.sample(a,p)[0],.9f);
    EXPECT_FLOAT_EQ(db.sample(a,p)[3],.5f);
    brush.strength=1;
    brush.op=Op::Erase;
    stamp(a);
    EXPECT_EQ(db.sample(a,p),Value{});
}
TEST_F(Editing, CalibrationPreservesIntervalsAndRejectsSparseCoverage) {
    auto source=pm::preset(0);
    pm::Moments target;
    target.add({.4f,.42f,.5f},12);
    EXPECT_EQ(pm::match(source,target,true),pm::Calibration{});
    target.add({.08f,.1f,.14f},48);
    auto transform=pm::match(source,target,true);
    auto result=pm::calibrated(source,transform);
    EXPECT_NE(source.palette,result.palette);
    EXPECT_EQ(source,pm::preset(0));
    for(int k=0;k<4;k++) for(size_t j=0;j<source.palette[k].size();j++)
        EXPECT_EQ(source.palette[k][j].probability,result.palette[k][j].probability);
    for(float gain:pm::match(source,target,false).gain) EXPECT_EQ(gain,1.f);
}
TEST_F(Editing, ColorEditInvalidatesOnlyBoundFootprint) {
    auto& lib=library();
    lib=Library{};
    d.role=Role::Colormap; d.format=Format::RGBA8; d.name="wash";
    auto field=lib.create(d);
    auto s=pm::migrate();
    s.colors.push_back({45,"Color",0,field});
    pm::replaceDocument(s);
    uint64_t cursor=0;
    wave6::StackUpload upload;
    std::vector<WorldBounds> boxes;
    auto dirty=[&](Point lo,Point hi){boxes.push_back({lo,hi});};
    ASSERT_TRUE(upload.sync({},true,lib.changes(cursor),dirty));
    ASSERT_NE(upload.words[3],0u);
    boxes.clear();
    Page page{};
    page[3]={.3f,.6f,.2f,1};
    ASSERT_TRUE(lib.apply(field,{{{1,2,3},page}}));
    ASSERT_TRUE(upload.sync({},true,lib.changes(cursor),dirty));
    ASSERT_EQ(boxes.size(),1u);
    EXPECT_TRUE(boxes[0].contains({1.5f,2.5f,3.5f}));
    EXPECT_FALSE(boxes[0].contains({0,0,0}));
    EXPECT_FALSE(boxes[0].contains({.5f,2.5f,3.5f}));
    s.colors.push_back({46,"Broad wash",0,field});
    s.colors.back().blend=pm::Blend::LowFrequency;
    pm::replaceDocument(s);
    ASSERT_TRUE(upload.sync({},true,lib.changes(cursor),dirty));
    boxes.clear();
    page[3][0]=.8f;
    ASSERT_TRUE(lib.apply(field,{{{1,2,3},page}}));
    ASSERT_TRUE(upload.sync({},true,lib.changes(cursor),dirty));
    ASSERT_EQ(boxes.size(),1u);
    EXPECT_TRUE(boxes[0].contains({.5f,2.5f,3.5f}));
    EXPECT_FALSE(boxes[0].contains({0,0,0}));
    auto words=upload.words;
    boxes.clear();
    cursor=UINT64_MAX;
    ASSERT_TRUE(upload.sync({},true,lib.changes(cursor),dirty));
    EXPECT_EQ(words,upload.words);
    ASSERT_EQ(boxes.size(),1u);
    EXPECT_TRUE(boxes[0].contains({-200,400,700}));
    lib=Library{};
}
TEST_F(Editing, LocalOverridesRoundTrip) {
    auto stack=pm::migrate({44,0,0,0});
    stack.assets[0].params.clusters=10;
    stack.baseCalibration.bias[1]=.05f;
    stack.layers.front().locked=true;
    stack.colors.push_back({99,"Weathering",0,7});
    stack.colors.front().mask=44;
    stack.colors.front().blend=pm::Blend::LowFrequency;
    stack.distributions.push_back({32,"Grass",0,6,0,.4f,true,false,pm::grassUri});
    EXPECT_EQ(pm::io::readStack(pm::io::encode(stack),{}),stack);
}
}
