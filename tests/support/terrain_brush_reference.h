#pragma once
#include "compute/svo/terrainAuthoring.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace test_utils {
// No device path is allowed to supply its own expected values. Scalar tools
// run in a separate journal with the same analytic source. Compare every
// published level, including the inactive mask, before moving to the next dab.
inline void checkTerrainBrushes(const std::filesystem::path& dir,void* device) {
    using namespace compute::svo;
    auto require=[](bool pass,const char* why){if(!pass) throw std::runtime_error(why);};
    TerrainStore scalar,actual;
    TerrainImport raw;
    raw.x=raw.z=-16;
    raw.extentX=raw.extentZ=31;
    auto pattern=[](float x,float z,float& h) {
        h=12.f+float((int(x+16)*7+int(z+16)*13)%23)*.125f;
        return true;
    };
    TerrainProgress progress;
    for (auto store:{&scalar,&actual}) {
        require(store->open(dir/(store==&scalar?"scalar":"device")) &&
                store->bindGrid({1,1,1,-16,0,-16,1}),"Reference grid");
        require(importTerrain(*store,raw,progress,pattern),"Reference plane");
    }
    const auto kernel=makeTerrainDispatch(device);
    require(bool(kernel),"Missing brush dispatch");
    auto sampler=[](VoxelChunkKey k,uint8_t* out){
        for (int i=0;i<32768;++i) out[i]=uint8_t(16+(i*79u+29u*k.lod)%223u);
        return true;
    };
    using T=TerrainTool;
    const T tools[]={T::Raise,T::Lower,T::Smooth,T::Flatten,T::Level,T::Noise,T::Terrace,T::Stamp,
                     T::Add,T::Subtract,T::Smooth,T::Flatten,T::Inflate,T::Deflate,T::Noise,T::Stamp,
                     T::ClayBuild,T::ClayBuild,T::Raise};
    auto alpha=std::make_shared<AlphaMask>();
    alpha->width=3;
    alpha->height=2;
    alpha->pixels={0,23017,48010,5203,65535,3192};
    float maxHeight=0;
    int maxByte=0;
    unsigned masks=0;
    for (int i=0;i<int(std::size(tools));++i) {
        const bool voxel=i>=8 && i!=18;
        TerrainDab d;
        d.tool=tools[i];
        d.center={.25f,13.25f,-.5f};
        d.radius=11.125f;
        d.strength=.75f;
        d.reference=14.75f;
        d.frequency=1.5f;
        d.hardness=.375f;
        d.falloff=1.25f;
        d.square=i%3==0;
        if(d.tool==T::ClayBuild) {
            d.hardness=0;
            d.falloff=3;
        }
        if(i>=17) {
            d.projection.alpha=alpha;
            d.projection.rotation=30;
            d.projection.scale=.85f;
            d.projection.ellipsoid=voxel;
            d.projection.depth=.7f;
        }
        TerrainStroke stroke{voxel?2ull:1ull,voxel?1:0,{d},{}};
        for(auto store:{&scalar,&actual}) {
            if(store==&actual) stroke.dispatch=kernel;
            require(voxel?sculptVoxel(*store,stroke,sampler,progress):sculptHeight(*store,stroke,progress),
                    "Reference or device stroke failed");
            require(progress.finePages==1 && progress.ancestors==10,"Unexpected dirty footprint");
        }
        for(unsigned l=0;l<=10;++l) {
            TerrainPage a,b;
            auto kind=voxel?TerrainKind::Voxel:TerrainKind::Height;
            require(scalar.lookup(stroke.layer,kind,{l,0,0,0},a)==VoxelRead::Ready &&
                    actual.lookup(stroke.layer,kind,{l,0,0,0},b)==VoxelRead::Ready &&
                    a.bytes.size()==b.bytes.size(),"Missing reference page");
            if(voxel) {
                for(int n=0;n<32768;++n) {
                    maxByte=(std::max)(maxByte,std::abs(int(a.bytes[n])-int(b.bytes[n])));
                    masks+=a.bytes[n+32768]!=b.bytes[n+32768];
                }
            } else for(size_t n=0;n<a.bytes.size();n+=4) {
                float x,y;
                std::memcpy(&x,a.bytes.data()+n,4);
                std::memcpy(&y,b.bytes.data()+n,4);
                require(std::isfinite(y),"Non-finite reference comparison");
                maxHeight=(std::max)(maxHeight,std::abs(x-y));
            }
        }
        require(scalar.undo() && actual.undo(),"Reference undo");
    }
    std::printf("Brush oracle 19 cases x 11 levels, max height %.9g m, max density %d, mask differences %u\n",
                maxHeight,maxByte,masks);
    require(maxHeight<=.0001f && maxByte<=1 && !masks,"Device brush disagrees with scalar oracle");
}
}
