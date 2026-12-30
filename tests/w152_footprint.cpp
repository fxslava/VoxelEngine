// Standalone CPU contract. Build with cl /std:c++17 /EHsc /Isrc tests/w152_footprint.cpp
#include "editor/vegetationFootprint.h"
#include <cassert>
#include <iostream>

using namespace editor::flora;
using namespace isolith::vegetation;
int main() {
    FootprintRecipe r;
    Model mesh;
    mesh.vertices={{-1,0,-.25f},{2,1,-.25f},{2,2,.25f}};
    auto single=footprint::patch(r);
    assert(single.size()==1 && single[0].scale==1);
    auto bounds=footprint::fit(mesh,single);
    auto f=footprint::frame(bounds,r);
    assert(std::abs(f.centerX-.5f)<1.e-5f && f.centerZ==0);
    assert(std::abs(f.width/f.depth-6)<1.e-5f);
    assert(f.width>3 && f.depth>.5f && bounds.y0==0 && bounds.y1==2);

    r.cluster=true;
    r.density=1.5f;
    r.count=10;
    r.depth=4;
    for(int pattern=0;pattern<2;pattern++) {
        r.pattern=pattern;
        auto a=footprint::patch(r),b=footprint::patch(r);
        assert(a.size()==15 && b.size()==a.size());
        f=footprint::frame(footprint::fit(mesh,a),r);
        assert(f.width>=r.width && f.depth>=r.depth);
        for(size_t i=0;i<a.size();i++) {
            auto& t=a[i];
            assert(t.x==b[i].x && t.z==b[i].z && t.c==b[i].c && t.scale==b[i].scale);
            for(auto v:mesh.vertices) {
                auto x=t.x+t.scale*(t.c*v.x-t.s*v.z);
                auto z=t.z+t.scale*(t.s*v.x+t.c*v.z);
                assert(std::abs(x-f.centerX)<.5f*f.width && std::abs(z-f.centerZ)<.5f*f.depth);
            }
        }
        r.seed++;
        assert(footprint::patch(r)[0].x!=b[0].x);
    }

    r.resolution=192;
    bool rejected=false;
    try { r.validate(); } catch(const std::runtime_error&) { rejected=true; }
    assert(rejected);

    // A red blade covering one quarter, blue outside the silhouette.
    Model src;
    src.width=src.height=8;
    src.albedo.assign(64,0x00ff0000);
    src.normalTint.assign(64,0);
    src.depth.assign(64,0);
    for(int i=0;i<16;i++) {
        src.albedo[i]=0xff0000ff;
        src.normalTint[i]=0x8080ff80;
        src.depth[i]=.35f;
    }
    for(auto size:{4,2,1}) {
        auto mip=footprint::reduce(src,size);
        assert(std::abs(footprint::coverage(mip)-.25f)<.002f);
        assert((mip.albedo[0]&0xffffff)==255); // no darkening or blue bleed
        assert(mip.normalTint[0]==0x8080ff80);
        assert(std::abs(mip.depth[0]-.35f)<1e-6f);
        if(size==4) assert(mip.albedo[4]==255 && mip.albedo[8]==0);
    }
    // Opaque red, one-third green and two transparent blue gutter texels.
    Footprint patch;
    patch.width=3; patch.depth=12;
    Model m;
    m.width=m.height=2;
    m.albedo={0xff0000ff,0x5500ff00,0x00ff0000,0x00ff0000};
    patch.mips.push_back(m);
    footprint::measure(patch,.25f);
    auto& stats=patch.stats;
    assert(stats.meanAlbedo[0]==.75f && stats.meanAlbedo[1]==.25f && stats.meanAlbedo[2]==0);
    assert(stats.variance[0]==.1875f && stats.variance[1]==.1875f && stats.variance[2]==0);
    assert(std::abs(stats.coverage-1.f/3)<1.e-6f && stats.clusterSize==4 && patch.frequency>0);
    patch.mips.front().albedo.assign(4,0xff0000ff);
    footprint::measure(patch,.25f);
    assert(stats.coverage==1 && stats.meanAlbedo[0]==1 && stats.variance[0]==0 && patch.frequency==0);
    patch.mips.front().albedo.assign(4,0x00ffffff);
    footprint::measure(patch,.25f);
    assert(stats.coverage==0 && stats.meanAlbedo[0]==0 && stats.variance[0]==0 && patch.frequency==0);
    std::cout<<"Top-down patch, bounds, coverage, gutters, normals and depth passed.\n";
}
