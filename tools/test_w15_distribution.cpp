// cl /EHsc /std:c++17 /I src tools/test_w15_distribution.cpp src/core/fields.cpp src/scene/uuid.cpp
#include "renderer/passes/grassFields.h"
#include "renderer/passes/grassModels.h"
#include "renderer/passes/grassPools.h"
#include <iostream>

#define CHECK(condition) do { if(!(condition)) throw std::runtime_error(#condition); } while(false)

namespace grass=renderer::grass;
namespace pm=isolith::materials;

static void edits() {
    using namespace core::fields;
    Desc scalar;
    scalar.name="Density";
    Id mask=library().create(scalar);
    Desc paint;
    paint.name="Vegetation paint";
    paint.role=Role::Color;
    paint.format=Format::RGBA8;
    Id color=library().create(paint);
    CHECK(mask && color);
    auto stack=pm::migrate();
    for(auto uri:{pm::grassUri,"dist://flower","dist://fern"}) {
        pm::Assignment row{pm::newId(),uri,0,mask,0,1,true,false,uri};
        row.vegetationColor=color;
        stack.distributions.push_back(row);
    }
    pm::replaceDocument(stack);
    grass::GrassZones zones;
    grass::GrassFields fields;
    zones.configure(16);
    CHECK(fields.update(zones,.1f,.1f));
    CHECK(fields.vegetation.pad==1 && fields.meshes.size()==2);
    CHECK(fields.meshes[0].address==144 && fields.meshes[1].address==288);
    const auto initial=zones.plan(.1f,.1f,.25f,1);
    Write dab{};
    dab.data.fill({1,.4f,.3f,1});
    CHECK(library().apply(mask,{dab}));
    CHECK(fields.update(zones,.1f,.1f));
    CHECK(fields.densityPages==1 && !fields.colorPages);
    auto chunks=zones.plan(.1f,.1f,.25f,2);
    auto checkAdmission=[&] {
        for(size_t i=0;i<chunks.size();i++) {
            const auto& c=chunks[i];
            CHECK(c.identity==initial[i].identity);
            const bool edge=c.x>=-1 && c.x<=0 && c.z>=-1 && c.z<=0;
            CHECK(c.dirty==(edge?16u:0u));
        }
    };
    checkAdmission();
    CHECK(library().apply(color,{dab}));
    CHECK(fields.update(zones,.1f,.1f));
    CHECK(!fields.densityPages && fields.colorPages==1);
    chunks=zones.plan(.1f,.1f,.25f,3);
    fields.tag(chunks,4);
    for(const auto& c:chunks) {
        CHECK(!c.dirty);
        const bool edge=c.x>=-1 && c.x<=0 && c.z>=-1 && c.z<=0;
        CHECK(bool(c.reserved)==edge);
    }
    CHECK(!fields.update(zones,.1f,.1f));
    stack.distributions.front().vegetationColor=0;
    pm::publish(stack);
    CHECK(fields.update(zones,.1f,.1f));
    for(auto& c:zones.plan(.1f,.1f,.25f,4)) CHECK(!c.dirty);
    CHECK(library().apply(mask,{Write{}}));
    CHECK(fields.update(zones,.1f,.1f));
    chunks=zones.plan(.1f,.1f,.25f,5);
    checkAdmission();
    auto empty=library().get(mask);
    empty.visible=false;
    CHECK(library().update(empty));
    CHECK(fields.update(zones,.1f,.1f));
    for(auto& c:zones.plan(.1f,.1f,.25f,6)) CHECK(c.dirty==16);
    empty.visible=true;
    empty.fallback[0]=.5f;
    CHECK(library().update(empty));
    CHECK(fields.update(zones,.1f,.1f));
    for(auto& c:zones.plan(.1f,.1f,.25f,7)) CHECK(c.dirty==16);
}

static void voxelRules() {
    using namespace core::fields;
    auto stack=pm::migrate();
    Desc paint;
    paint.name="Ceiling tint";
    paint.role=Role::Color;
    paint.format=Format::RGBA8;
    const auto pigment=library().create(paint);
    CHECK(pigment);
    stack.voxelPlacement=true;
    pm::Assignment blades{pm::newId(),"Wall",0,0,0,1,true,false,pm::grassUri};
    blades.slopeMin=blades.slopeMax=90;
    blades.surfaceAlignment=.625f;
    blades.vegetationColor=pigment;
    stack.distributions.push_back(blades);
    pm::Assignment asset{pm::newId(),"Ceiling",0,0,0,1,true,false,"dist://fern"};
    asset.slopeMin=90;
    asset.slopeMax=180;
    asset.elevationMin=-8;
    asset.elevationMax=-3;
    stack.distributions.push_back(asset);
    pm::replaceDocument(stack);
    grass::GrassZones zones;
    grass::GrassFields fields;
    CHECK(fields.update(zones,.1f,.1f,-4.f));
    CHECK(fields.meshes.size()==1 && fields.meshes.front().address==144);
    auto read=[&](size_t address) {
        float value;
        CHECK(address+sizeof(value)<=fields.bytes.size());
        std::memcpy(&value,fields.bytes.data()+address,sizeof(value));
        return value;
    };
    CHECK(read(48)==0 && read(52)==0 && read(140)==.625f);
    CHECK(read(144+48)==-1 && read(144+52)==0 && read(144+140)==-1);
    CHECK(read(144+56)==-8 && read(144+60)==-3);
    Write dab{};
    dab.key={1,-4,1};
    dab.data.fill({1,.3f,0,1});
    CHECK(library().apply(pigment,{dab}));
    CHECK(fields.update(zones,.1f,.1f,-4.f));
    CHECK(fields.colorPages==1 && !fields.densityPages);
    std::vector<grass::Chunk> chunks(2);
    chunks[0].y=1;
    chunks[1].y=3;
    const float origin[3]={0,-8,0};
    fields.tag(chunks,4,origin);
    CHECK(chunks[0].reserved && !chunks[1].reserved);
}

static void cutoutCoverage() {
    using U=uint32_t;
    isolith::vegetation::Asset a;
    grass::MeshParams p;
    std::vector<uint8_t> bytes;
    a.lod[0].vertices.resize(3);
    a.lod[0].width=5;
    a.lod[0].albedo={0x200000ff,0x000000ff,0xff00ff00,0x000000ff,0x000000ff};
    a.billboard.vertices.resize(6);
    a.billboard.width=4; a.billboard.height=2;
    a.mode=3; a.views=2;
    // L0 has one visible green texel out of five. The two independent
    // impostors have 25% blue and 75% red coverage over a bright matte.
    a.billboard.albedo={0xffff0000,0x00ffffff,0xff0000ff,0xff0000ff,
                        0x00ffffff,0x00ffffff,0x00ffffff,0xff0000ff};
    a.billboard.normalTint={0x12345678,0,0xabcdef01,0xabcdef01,0,0,0,0xabcdef01};
    CHECK(grass::packModel(a,8192,p,bytes));
    auto original=bytes;
    grass::appendCutouts(a,8,p,bytes);
    CHECK(bytes==original && !p.mipCount[0] && !p.mipCount[3]);
    grass::appendCutouts(a,8192,p,bytes);
    CHECK(p.mipCount[0]==2 && p.mipCount[3]==1);
    CHECK(p.mipTable[0]==p.mipTable[1] && p.mipTable[0]==p.mipTable[2]);
    auto word=[&](U offset) {
        CHECK(offset+4<=bytes.size());
        U x;
        std::memcpy(&x,bytes.data()+offset,4);
        return x;
    };
    auto last=word(p.mipTable[0]+16);
    CHECK(word(last)==0x3300ff00);
    auto rgb=word(p.mipTable[3]),nt=word(p.mipTable[3]+4);
    CHECK(word(rgb)==0x40ff0000 && word(rgb+4)==0xbf0000ff);
    CHECK(word(nt)==0x12345678 && word(nt+4)==0xabcdef01);
}

static void models() {
    isolith::vegetation::Asset a;
    grass::MeshParams p;
    std::vector<uint8_t> bytes;
    CHECK(!grass::packModel(a,8192,p,bytes));
    a.lod[0].vertices.resize(9);
    a.lod[2].vertices.resize(3);
    a.billboard.vertices.resize(6);
    a.billboard.width=4;
    a.billboard.albedo.resize(4);
    a.billboard.normalTint.resize(4);
    a.mode=3;
    a.views=4;
    CHECK(grass::packModel(a,8192,p,bytes));
    CHECK(p.vertex[0]==p.vertex[1] && p.vertex[2]!=p.vertex[1]);
    CHECK(p.draws[0][0]==9 && p.draws[1][0]==9 && p.draws[2][0]==3 && p.draws[3][0]==6);
    CHECK(bytes.size()==(9+3+6)*48+4*(1+1+4+4));
    CHECK(p.normal+16==bytes.size());
    CHECK(!grass::packModel(a,uint32_t(bytes.size()-1),p,bytes));
    a.views=3;
    CHECK(!grass::packModel(a,8192,p,bytes));
    a.views=4;
    a.billboard.normalTint.resize(2);
    CHECK(!grass::packModel(a,8192,p,bytes));
}

int main() try {
    edits();
    voxelRules();
    models();
    cutoutCoverage();
    std::cout<<"Distribution upload, boundaries, mask erasure, tint isolation, mesh budgets and LOD aliases passed.\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
