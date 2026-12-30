// Standalone CPU checks. Link geometry/terrainExport.cpp, use a private scratch directory.
#include "geometry/terrainExport.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

namespace {
namespace fs=std::filesystem;
using namespace geometry;
using Point=std::array<double,3>;
using Sample=std::function<int(int,int,int)>;
const compute::svo::SvoWorldConfig world{{-64,-64,-64},{64,64,64},4,4,4};

void require(bool condition,const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
dxcompute::TerrainSampler source(Sample f, uint32_t lod=0) {
    return [=](compute::svo::VoxelChunkKey k, uint8_t* data) {
        require(k.lod==lod,"Wrong export cascade");
        for (int y=0;y<32;++y) for (int z=0;z<32;++z) for (int x=0;x<32;++x)
            data[x+32*z+1024*y] = uint8_t(f(((32*k.x+x)<<lod)-64,((32*k.y+y)<<lod)-64,((32*k.z+z)<<lod)-64));
        return true;
    };
}

Point sub(const Point& a, const Point& b) {
    return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
}
Point cross(const Point& a,const Point& b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
double dot(const Point& a, const Point& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
struct Stats {
    double volume=0;
    size_t open=0;
    std::vector<Point> vertices;
};

Stats inspect(const fs::path& path, const TerrainExportResult& result, bool welded=true) {
    Stats stats;
    auto& vertices=stats.vertices;
    std::ifstream in(path);
    std::string token;
    Point n{};
    size_t faces=0;
    std::set<Point> unique;
    std::map<std::pair<size_t,size_t>,int> edges;
    while (in>>token) {
        if (token=="v") {
            Point p{};
            in>>p[0]>>p[1]>>p[2];
            if (welded) require(unique.insert(p).second,"Duplicate position across cells or chunks");
            vertices.push_back(p);
        } else if (token=="vn") {
            in>>n[0]>>n[1]>>n[2];
            require(std::abs(dot(n,n)-1)<1e-10,"Nonunit OBJ normal");
        } else if (token=="f") {
            size_t i[3]{};
            ++faces;
            for (auto& index:i) {
                size_t normal=0;
                char a=0,b=0;
                in>>index>>a>>b>>normal;
                require(index && index<=vertices.size() && normal==faces && a=='/' && b=='/',"Bad index stream");
                --index;
            }
            const auto& a=vertices[i[0]];
            const auto& b=vertices[i[1]];
            const auto& c=vertices[i[2]];
            require(dot(cross(sub(b,a),sub(c,a)),n)>0,"Degenerate or reversed face");
            stats.volume+=dot(a,cross(b,c))/6.;
            for (int k=0;k<3;++k) ++edges[{i[k],i[(k+1)%3]}];
        } else {
            std::getline(in,token);
        }
    }
    require(result.vertices==vertices.size() && faces==result.triangles && fs::file_size(path)==result.bytes,
            "Incorrect export statistics");
    for (const auto& pair:edges) {
        require(pair.second==1,"Duplicate directed edge");
        if (!edges.count({pair.first.second,pair.first.first})) ++stats.open;
    }
    return stats;
}
}

int main(int argc,char** argv) try {
    require(argc==2,"Pass a slot-private output directory");
    const fs::path dir=argv[1];
    fs::create_directories(dir);
    TerrainExportOptions o;
    o.closed=true;
    o.bounds=core::fields::WorldBounds{{-3.75f,-3.25f,-2.5f},{4.25f,4.75f,5.5f}};
    auto run = [&](std::string name, Sample field, double expected=-1) {
        auto path=dir/(name+".obj");
        uint64_t count=0;
        auto estimate=estimateTerrain(world,o);
        o.progress=[&](uint64_t done,uint64_t total,uint64_t) {
            require(done==count++ && total==estimate.chunks,"Progress disagrees with plan");
            return true;
        };
        auto start=std::chrono::steady_clock::now();
        auto result=exportTerrainObj(path,world,source(field,o.lod),o);
        const double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        require(result.ok,name+": "+result.error);
        require(count==estimate.chunks+1,"Missing terminal callback");
        auto stats=inspect(path,result,o.weld);
        std::cout<<name<<" "<<result.triangles<<" triangles, "<<result.vertices<<" positions, "<<stats.open
                 <<" boundary edges, volume "<<stats.volume<<", "<<(result.bytes/sec/1e6)<<" MB/s\n";
        if (o.closed && o.weld) require(!stats.open && stats.volume>0,"Expected a watertight oriented volume");
        if (expected>=0) require(std::abs(stats.volume-expected)<1e-6,"Incorrect clipped volume");
        return stats;
    };
    auto full=[](int,int,int) { return 255; };
    auto plane=[](int,int y,int) { return std::clamp(128-2*y,0,255); };
    run("solid",full,512);
    run("plane",plane,240);
    run("cavity",[](int x,int y,int z){ return x*x+y*y+z*z<4 ? 0 : 255; });
    run("checker",[](int x,int y,int z){ return ((x+y+z)&1) ? 127 : 255; });
    run("lattice",[](int x,int y,int z){ return int((709u*x+503u*y+193u*z)%256u); });
    o.closed=false;
    auto surface=run("surface",plane);
    require(surface.open>0,"Surface only should have a boundary");
    for (auto p:surface.vertices) require(p[1]==.5 && p[0]>=-3.75 && p[0]<=4.25 &&
                                         p[2]>=-2.5 && p[2]<=5.5,"Surface clipping changed plane geometry");
    o.weld=false;
    auto separate=run("unwelded",plane);
    require(separate.vertices.size()==separate.open,"Unwelded mode should emit disjoint corners");
    o.weld=true;
    o.closed=true;
    o.lod=1;
    o.axis=TerrainExportOptions::Axis::FlipZ;
    o.local=true;
    o.scale=2;
    run("mirror",plane,1920);
    o.axis=TerrainExportOptions::Axis::ZUp;
    run("z_up",plane,1920);
    o={};
    o.closed=true;
    o.bounds=core::fields::WorldBounds{{-4,-3,-5},{4,3,5}};
    run("grid_box",full,480);
    o.bounds=core::fields::WorldBounds{{-.875f,-.5f,-.5f},{-.125f,-.25f,-.25f}};
    run("subvoxel",full,.75*.25*.25);
    o.bounds=core::fields::WorldBounds{{-4.1f,-3.28f,-5.7f},{4.84f,3.8f,5.91f}};
    run("fractional",plane);
    o.bounds=core::fields::WorldBounds{{-2,-1,-1},{2,.5f,1}};
    run("surface_on_face",plane,12);
    o.bounds=core::fields::WorldBounds{{-2,.5f,-1},{2,2,1}};
    o.closed=false;
    require(run("surface_back",plane).open>0,"Exterior contact should remain visible in surface mode");
    o.closed=true;
    // Thirty-two chunks, many collinear page edges, and more than the solid asset limit.
    o.bounds=core::fields::WorldBounds{{-48,-1,-48},{48,1,48}};
    run("wide",plane,13824);
    o={};
    o.lod=2;
    o.closed=true;
    run("whole",[](int x,int y,int z) { return x*x+y*y+z*z<400 ? 254 : 0; });

    auto path=dir/"target.obj";
    std::ofstream(path)<<"prior";
    o.progress=[](uint64_t done,uint64_t,uint64_t) { return !done; };
    auto r=exportTerrainObj(path,world,source(full,2),o);
    require(!r.ok && r.cancelled,"Failed to cancel");
    o.progress={};
    auto failed=[](compute::svo::VoxelChunkKey,uint8_t*){ return false; };
    require(!exportTerrainObj(path,world,failed,o).ok,"Failed read accepted");
    o.lod=compute::svo::SVO_MAX_LODS;
    require(!estimateTerrain(world,o).cells && !exportTerrainObj(path,world,source(full),o).ok,"Bad LOD accepted");
    std::string line;
    std::ifstream(path)>>line;
    require(line=="prior","Existing output replaced on failure");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
