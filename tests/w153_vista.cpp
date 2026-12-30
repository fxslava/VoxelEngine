// Compile in x64 Native Tools using cl /std:c++17 /EHsc /Isrc tests/w153_vista.cpp
#include "editor/vegetationVista.h"
#include <cassert>
#include <iostream>

using namespace editor::flora;
using namespace isolith::vegetation;

int main() {
    // Flat white disk integral in a uniform field, h=.15 m and R=.2 m.
    // Exactly 64 percent of diffuse sky irradiance should be blocked.
    Model plane;
    plane.width=plane.height=64;
    plane.albedo.assign(4096,0xffffffffu);
    plane.normalTint.assign(4096,0xff80ff80u);
    plane.depth.assign(4096,.5f);
    auto capture=[&]() {
        Footprint f;
        f.width=f.depth=1;
        for(int side=64;side;side/=2) f.mips.push_back(footprint::reduce(plane,side));
        vista::visibility(f,{0,1,0,.3f,0,1},.2f);
        vista::compensate(f,.5f);
        return f;
    };
    auto f=capture();
    const int center=32+32*64;
    auto p=f.mips[0].vista[center];
    assert((p&255)==92 && ((p>>8)&255)==255 && ((p>>16)&255)==128 && !(p>>24));
    plane.albedo[center]=0x00ffffff;
    plane.depth[center+1]=.85f;
    plane.normalTint[center+2]=0xff8080ffu;
    plane.normalTint[center+3]=0xff808000u;
    f=capture();
    // Bare ground sees the surrounding plants. The recessed receiver sees
    // other leaves. The opposing normals broaden the effective roughness.
    assert(!(f.mips[0].albedo[center]>>24));
    assert((f.mips[0].vista[center]&255)<150);
    assert(((f.mips[0].vista[center+1]>>8)&255)<240);
    auto pair=f.mips[1].vista[17+16*32];
    assert((pair>>24)>100 && ((pair>>16)&255)>165);
    double ground=0,leaf=0,mass=0;
    for(size_t i=0;i<plane.albedo.size();i++) {
        auto value=f.mips.front().vista[i];
        auto alpha=plane.albedo[i]>>24;
        ground+=value&255;
        leaf+=alpha*((value>>8)&255);
        mass+=alpha;
    }
    auto tail=f.mips.back().vista[0];
    assert(std::abs((tail&255)-ground/4096)<.51);
    assert(std::abs(((tail>>8)&255)-leaf/mass)<.51);
    // Sparse colors at full chroma survive clustering. Integrated linear
    // color and coverage weights must be conserved to float accuracy.
    plane.albedo.assign(4096,0xff00ff00u);
    plane.albedo[0]=0xff0000ff;
    plane.albedo[1]=0x55ff0000;
    plane.albedo[2]=0x00ffffff;
    for(int capacity:{4,8,16}) {
        auto palette=vista::palette(plane,capacity);
        assert(palette.size()==3 && palette==vista::palette(plane,capacity));
        assert(palette[0][1]==1 && palette[1][0]==1 && palette[2][2]==1);
        assert(std::abs(palette[2][3]-85./(4094*255+85))<1.e-8);
    }
    std::atomic<bool> cancel{true};
    try { vista::visibility(f,{},.2f,&cancel); assert(false); }
    catch(const std::runtime_error&) {}
    std::cout<<"Vista diffuse disk, independent soil visibility, leaf AO, roughness, palette and cancellation passed.\n";
}
