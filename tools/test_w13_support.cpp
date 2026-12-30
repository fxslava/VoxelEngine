// C++17 with src/core/fields.cpp and /I src. No adapter or scene required.
#include "material/geologySource.h"
#include "material/frontier.h"
#include <iostream>

#define CHECK(condition) do { if(!(condition)) throw std::runtime_error(#condition); } while(false)

static void checkBoundaries() {
    using namespace wave6;
    Settings s;
    s.geology=true;
    s.refinement=5;
    s.step=1.f/32.f;
    s.ox=-21.f; s.oy=-17.f; s.oz=-3.f;
    // The same negative world-space corner belongs to all thirteen LODs.
    const EditRegion corner{s.ox,s.oy,s.oz,s.ox,s.oy,s.oz,0.f,0.f};
    for(int lod=-4;lod<=rootLod(s);++lod) {
        const float h=std::ldexp(s.step,lod);
        CHECK(geoSupportRadius(h,0,0)==2*h);
        CHECK(geoSupportRadius(h,0,1.99f*h)==2*h);
        CHECK(geoSupportRadius(h,0,2*h)==3*h);
        CHECK(geoSupportRadius(h,0,3.99f*h)==3*h);
        CHECK(geoSupportRadius(h,0,4*h)==5*h);
        CHECK(geoSupportRadius(h,0,10*h)==5*h);
        CHECK(geoSupportRadius(h,6*h,4*h)==7*h);
        for(int x=-1;x<=0;++x) for(int y=-1;y<=0;++y) for(int z=-1;z<=0;++z)
            CHECK(overlaps({x,y,z,lod},s,corner));
        // Signed offsets one page farther than the eight corner owners.
        for(int x=-2;x<=1;x+=3) for(int y=-2;y<=1;y+=3) for(int z=-2;z<=1;z+=3) {
            CHECK(!overlaps({x,y,z,lod},s,corner));
            auto ao=corner;
            ao[7]=4*h;
            CHECK(overlaps({x,y,z,lod},s,ao));
            CHECK(!overlaps({x*2,y*2,z*2,lod},s,ao));
            auto palette=corner;
            palette[6]=6*h;
            CHECK(overlaps({x,y,z,lod},s,palette));
        }
    }
}

static void checkSweep() {
    using namespace core::fields;
    namespace pm=isolith::materials;
    auto& db=library();
    Desc mask;
    mask.name="Boundary";
    geology::assign(mask,1);
    auto id=db.create(mask);
    CHECK(id);
    auto stack=pm::migrate(geology::bindings(db));
    pm::replaceDocument(stack);
    wave6::Settings s;
    s.tiling=8;
    s.aoQuality=2;
    s.aoRadius=3;
    wave6::GeologySource src;
    src.sync(s);
    // Each event changes a separate voxel. Trace every intervening point,
    // including samples at the page crossings.
    auto paint=[&](float value) {
        s.dirty.clear();
        Write dab{};
        for(int page=-10;page<=10;page++) {
            dab.key={page,-1,1};
            dab.data={};
            if(!value) for(int i=0;i<4;i++) dab.data[i][0]=1;
            for(int i=0;i<4;i++) {
                dab.data[i][0]=value;
                CHECK(db.apply(id,{dab}));
                src.sync(s);
            }
        }
        for(int i=-160;i<=173;++i) {
            const float p=geology::origin[0]+i*.25f*geology::pitch;
            CHECK(std::any_of(s.dirty.begin(),s.dirty.end(),[&](const auto& b){
                return b[0]<=p && b[3]>=p;
            }));
        }
    };
    paint(1);
    const auto normal=src.regions.at(0);
    CHECK(normal[6]>4 && normal[6]<5);
    auto authored=stack;
    authored.assets[5].params.rockScale=2;
    authored.assets[5].params.jitter=2;
    authored.assets[5].params.clusters=2;
    authored.assets[5].params.aoRadius=2;
    pm::publish(authored);
    src.sync(s);
    const auto large=src.regions.at(0);
    CHECK(large[6]>12 && large[7]>=6);
    pm::publish(stack);
    src.sync(s);
    CHECK(src.regions.at(0)[6]==large[6] && src.regions.at(0)[7]==large[7]);
    paint(0);
    CHECK(src.regions.at(0)[6]==normal[6]);
    s.dirty.clear();
    src.sync(s);
    for(int i=0;i<128;i++) src.invalidate(s,{float(i),0,0},{float(i+1),1,1});
    CHECK(src.regions.size()==64 && src.regions==s.dirty);
    CHECK(src.regions.back()[0]==63 && src.regions.back()[3]==128);
}

int main() try {
    checkBoundaries();
    checkSweep();
    std::cout<<"PASS: signed faces, edges, corners, 13 LODs, detail, anchors, undo, sweep and overflow\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"FAIL: "<<e.what()<<'\n';
    return 1;
}
