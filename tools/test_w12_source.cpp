#include "material/geologySource.h"
#include "renderer/passes/grassFields.h"
#include <iostream>

using namespace core::fields;
using U=uint32_t;
#define CHECK(test) do { if(!(test)) throw std::runtime_error(#test); } while(false)

// Independent reader of the packed header and open-addressed table consumed by geoBake.hlsl.
static U lookup(const std::vector<U>& words,Key k) {
    const U mask=words.at(0);
    if(!mask) return 0;
    U bucket=(U(k.x)*73856093u ^ U(k.y)*19349663u ^ U(k.z)*83492791u)&mask;
    for(U n=0;n<=mask;++n) {
        const auto i=20+4*bucket;
        if(!words.at(i+3)) return 0;
        if(words.at(i)==U(k.x) && words.at(i+1)==U(k.y) && words.at(i+2)==U(k.z))
            return words.at(i+3);
        bucket=(bucket+1)&mask;
    }
    throw std::runtime_error("No terminating hash bucket");
}

static void checkCorrections() {
    using namespace renderer::grass;
    auto& db=library();
    db=Library{};
    Desc d;
    d.name="Correction collisions";
    d.role=Role::Vegetation;
    d.fallback[0]=.5f;
    const auto id=db.create(d);
    CHECK(id);
    std::vector<Write> edits(9);
    for(int i=0;i<9;++i) {
        edits[i].key.x=32*i; // force every key into bucket 0
        edits[i].data[0][0]=1;
    }
    CHECK(db.apply(id,edits));
    auto first=db.directory(id).front();
    Page page;
    CHECK(db.readRevision(id,first,page));
    GrassFields fields;
    GrassZones zones;
    CHECK(fields.update(zones,0,0));
    CHECK(fields.vegetation.buckets==32);
    for(U i=0;i<9;++i) {
        U payload=0;
        std::memcpy(&payload,fields.bytes.data()+16*i+12,4);
        CHECK(payload==512+256*i && fields.bytes.at(payload)==254);
    }
    d=db.get(id);
    d.gpuPages=1;
    CHECK(db.update(d) && fields.update(zones,0,0));
    zones.plan(0,0,.25f,1);
    CHECK(fields.update(zones,32,0));
    auto chunks=zones.plan(0,0,.25f,2);
    int dirty=0;
    for(auto chunk:chunks) if(chunk.dirty) {
        CHECK(chunk.x==-1 || chunk.x==0 || chunk.x==7 || chunk.x==8);
        ++dirty;
    }
    CHECK(dirty==8); // both departing and incoming footprints only
    edits[0].data[0][0]=.25f;
    CHECK(db.apply(id,{edits[0]}) && !db.readRevision(id,first,page));
    first=db.directory(id).front();
    edits[0].data.fill(d.fallback);
    CHECK(db.apply(id,{edits[0]}) && !db.readRevision(id,first,page));
}

int main(int argc,char** argv) try {
    CHECK(argc==2);
    auto& db=library();
    CHECK(geology::loadSeed(db,argv[1]));
    wave6::Settings settings;
    wave6::GeologySource src;
    src.sync(settings);
    const auto generation=src.generation;
    const auto initialRevision=settings.source;
    src.sync(settings);
    CHECK(src.generation==generation && settings.dirty.empty());
    const auto ids=geology::bindings(db);
    const auto& words=src.words;
    std::array<float,4> grid{};
    std::memcpy(grid.data(),words.data()+12,16);
    CHECK(grid[0]==-1000 && grid[1]==-50 && grid[2]==-1000 && grid[3]==geology::pitch);
    int reads=0;
    float worst=0;
    for(U lane=0;lane<ids.size();++lane) {
        for(const auto& item:db.directory(ids[lane])) {
            auto ptr=lookup(words,item.key);
            CHECK(ptr>0);
            Page page;
            CHECK(db.read(ids[lane],item.key,page));
            for(U i=0;i<64;i++) {
                const float packed=((words.at(ptr+i)>>(8*lane))&255)/255.f;
                worst=std::max(worst,std::abs(page[i][0]-packed));
                ++reads;
            }
        }
    }
    CHECK(worst<=.5001f/255);
    std::cout << reads << " channel checks, max UNORM error " << worst << ", " << 4*words.size() << " bytes\n";
    Desc grass;
    grass.name="Grass tint"; grass.role=Role::Colormap; grass.format=Format::RGBA8;
    const auto grassId=db.create(grass);
    Write dab{};
    dab.data[0]={.1f,.2f,.3f,1.f};
    CHECK(grassId && db.apply(grassId,{dab}));
    src.sync(settings);
    CHECK(src.generation==generation && settings.dirty.empty());
    // Start outside any occupied page. Signed keys exercise negative shader ownership.
    Key key{-3,-2,-1};
    CHECK(!lookup(words,key));
    auto modify=[&](float v,int channel) {
        Write edit{};
        edit.key=key;
        edit.data[57][0]=v;
        CHECK(db.apply(ids[channel],{edit}));
        const auto before=src.generation;
        src.sync(settings);
        CHECK(src.generation==before+1 && settings.source==initialRevision);
        CHECK(settings.dirty.size()==1);
        CHECK(src.regions.size()==1);
        const int xyz[]={1,3,2}; // cell 57 = x + 4z + 16y
        for(int i=0;i<3;i++) {
            const float center=geology::origin[i]+(4*(i-3)+xyz[i]+.5f)*geology::pitch;
            CHECK(src.regions[0][i]==center-geology::pitch);
            CHECK(src.regions[0][i+3]==center+geology::pitch);
        }
        for(int i=0;i<3;i++) {
            const float edge=geology::origin[i]+4.f*(i-3)*geology::pitch;
            CHECK(settings.dirty[0][i]<=edge-geology::pitch-48.f);
            CHECK(settings.dirty[0][i+3]>=edge+5*geology::pitch+48.f);
        }
        settings.dirty.clear();
        const auto ptr=lookup(words,key);
        return ptr ? words.at(ptr+57) : 0u;
    };
    CHECK(modify(1.f,0)==255);
    CHECK(modify(.5f,3)==0x800000ffu);
    CHECK(modify(0.f,0)==0x80000000u);
    CHECK(modify(0.f,3)==0);
    src.sync(settings);
    CHECK(src.regions.empty());
    // Repeated edits in a single render frame must publish only the final
    // authoritative value. A newer revision at the same address wins.
    for(int i=0;i<32;++i) {
        Write edit{};
        edit.key=key;
        edit.data[57][0]=float(i+1)/32;
        CHECK(db.apply(ids[0],{edit}));
    }
    src.sync(settings);
    CHECK(settings.source==initialRevision && src.regions.size()==1);
    CHECK(words.at(lookup(words,key)+57)==255);
    auto d=db.get(ids[0]); d.visible=false;
    CHECK(db.update(d));
    src.sync(settings);
    CHECK(settings.source!=initialRevision && !geology::bindings(db)[0]);
    checkCorrections();
    std::cout << "PASS: grass collisions, camera eviction, revision rejection, warm reuse, grass tint exclusion, regional edits, negative ownership, shared channels, layer removal\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
