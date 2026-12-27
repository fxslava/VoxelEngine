#pragma once
#include "compute/svo/terrainAuthoring.h"
#include <chrono>
#include <cstring>

// Shared by the CPU regression and the opt-in editor device probe. No render
// cache or scene is involved. Both paths use the real transaction and halo code.
namespace editor::smooth_validation {
using namespace compute::svo;
struct Result {
    bool voxel, cold;
    int sign, fps, borders;
    double center=0, expected=0, maxError=0;
    int drift=0;
};

inline bool check(const TerrainDispatch& dispatch, Result& r) {
    namespace fs=std::filesystem;
    struct Scratch {
        fs::path dir;
        ~Scratch() {
            std::error_code ec;
            fs::remove(dir/"terrain.vta",ec);
            fs::remove(dir,ec);
        }
    };
    auto dir=fs::temp_directory_path()/("isolith-smooth-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    if(!fs::create_directory(dir)) return false;
    Scratch cleanup{dir};
    TerrainStore store;
    TerrainProgress progress;
    const VoxelEditGrid grid{2,2,2,0,0,0,1};
    auto open=[&] { return store.open(dir,r.voxel?65536:4096,1) && store.bindGrid(grid); };
    if(!open()) return false;
    const float base=r.voxel?120.f:10.01f;
    if(!r.voxel) {
        TerrainImport source;
        source.x=source.z=0;
        source.extentX=source.extentZ=63;
        if(!importTerrain(store,source,progress,[&](float,float,float& h){h=base; return true;})) return false;
    }
    const int edge=r.sign>0?31:32;
    const int x=r.borders>=1?edge:16, z=r.borders>=2?edge:16, y=r.borders>=3?edge:16;
    auto tx=store.beginInteractive();
    // The source is uniform. Both committed and private impulses must come
    // from the selected layer rather than being supplied by the sampler.
    auto sample=[](VoxelChunkKey,uint8_t* out){std::memset(out,120,32768); return true;};
    auto stage=[&](const TerrainDab& dab,int frames=1) {
        TerrainStroke stroke{1,0,std::vector<TerrainDab>(frames,dab),dispatch};
        return tx && (r.voxel?stageVoxel(store,*tx,stroke,sample,progress):stageHeight(store,*tx,stroke,progress));
    };
    TerrainDab dab;
    dab.center={float(x),float(y),float(z)};
    dab.tool=r.voxel?TerrainTool::ClayBuild:TerrainTool::Raise;
    dab.radius=.5f;
    dab.hardness=1;
    dab.invert=r.sign<0;
    dab.strength=r.voxel?24.f/127:6.f;
    if(!stage(dab) || !tx->preview()) return false;
    if(r.cold) {
        if(!tx->commit()) return false;
        tx.reset();
        store.close();
        if(!open()) return false;
        tx=store.beginInteractive();
    }
    dab.tool=TerrainTool::Smooth;
    dab.invert=false;
    dab.strength=1;
    if(r.fps) {
        dab.strength=frameStrength(dab,r.voxel,1.f/r.fps);
    } else {
        dab.radius=3;
        dab.projection.alpha=std::make_shared<AlphaMask>(AlphaMask{"white",1,1,{65535}});
        dab.projection.intensity=.7f;
    }
    if(!stage(dab,(std::max)(1,r.fps))) return false;

    // Unpartitioned impulse response: center has weight two, every axial
    // neighbor one. Only the center is exposed in the stationary rate check.
    double center=base+r.sign*(r.voxel?24.:6.);
    const int neighbors=r.voxel?6:4;
    const double factor=double(neighbors)/(neighbors+2);
    if(r.fps) {
        const double response=1-std::exp(-1./r.fps);
        for(int i=0;i<r.fps;++i)
            center+=response*factor*(base-(r.voxel?std::round(center):center));
    } else center+=.7*factor*(base-center);
    r.expected=r.voxel?std::round(center):center;
    const int vertical=r.voxel?4:0;
    TerrainPage page;
    for(int j=-vertical;j<=vertical;++j) for(int k=-4;k<=4;++k) for(int i=-4;i<=4;++i) {
        VoxelChunkKey q{0,(x+i)/32,r.voxel?(y+j)/32:0,(z+k)/32};
        const auto status=tx->lookup(1,r.voxel?TerrainKind::Voxel:TerrainKind::Height,q,page);
        const int n=(x+i)%32+32*((z+k)%32)+1024*(r.voxel?(y+j)%32:0);
        float actual=base;
        if(status==VoxelRead::Ready) {
            if(!r.voxel) std::memcpy(&actual,page.bytes.data()+4*n,4);
            else if(page.bytes[32768+n]) actual=page.bytes[n];
        } else if(!r.voxel || status!=VoxelRead::Missing) return false;
        int distance=std::abs(i)+std::abs(j)+std::abs(k);
        double expected=base;
        if(distance==0) { expected=r.expected; r.center=actual; }
        else if(distance==1 && !r.fps) {
            expected+=.7*r.sign*(r.voxel?3.:1.);
            if(r.voxel) expected=std::round(expected);
        } else if(actual!=base) ++r.drift;
        if(!std::isfinite(actual)) return false;
        r.maxError=(std::max)(r.maxError,std::abs(actual-expected));
    }
    return r.drift==0 && r.maxError<=(r.voxel?0.:.00005);
}

template<class Report>
bool run(const TerrainDispatch& dispatch,Report report) {
    bool passed=true;
    auto probe=[&](Result r) {
        const bool ok=check(dispatch,r);
        report(r,ok);
        passed&=ok;
    };
    for(bool voxel:{true,false}) {
        for(int fps:{30,60,120}) probe({voxel,false,1,fps,0});
        for(bool cold:{false,true}) for(int sign:{1,-1})
            for(int borders=0;borders<=(voxel?3:2);++borders)
                probe({voxel,cold,sign,0,borders});
    }
    return passed;
}
} // namespace editor::smooth_validation
