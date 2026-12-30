// Device-free regression measurement for interactive Clay Build.
// Use a private, empty output directory. Coordinates and displacement in pitches.
#include "editor/brushAlphas.h"
#include "editor/sculptPath.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cstring>

namespace {
using namespace compute::svo;
using namespace editor::sculpt;
namespace fs=std::filesystem;
constexpr int count=32768;
void check(bool valid,const char* why) {
    if(!valid) throw std::runtime_error(why);
}

void measure(std::ofstream& out,const fs::path& dir,bool legacy,int alpha,bool cut,
             bool moving,int fps,float spacing) {
    const VoxelEditGrid grid{1,2,1,-16,-32,-16,1};
    TerrainStore store;
    check(store.open(dir) && store.bindGrid(grid),"grid");
    // Height zero lies exactly on the Y seam between two L0 bricks.
    TerrainSampler plane=[](VoxelChunkKey k,uint8_t* result) {
        const float pitch=float(1<<k.lod);
        for(int y=0;y<32;y++)
            std::memset(result+y*1024,terrainHeight(0,(k.y*32+y)*pitch-32,pitch),1024);
        return true;
    };
    TerrainSampler live=[&](VoxelChunkKey k,uint8_t* data) {
        plane(k,data);
        TerrainStack stack;
        auto state=store.read(k,stack,true);
        if(state!=VoxelRead::Ready && state!=VoxelRead::Missing) return false;
        for(auto& page:stack)
            for(int i=0;i<count;i++) if(page->bytes[count+i]) data[i]=page->bytes[i];
        return true;
    };
    auto probe=[&] {
        TerrainHit hit;
        check(raycastTerrain(grid,live,{0,28,0},{0,-1,0},56,hit,false)==TerrainRay::Hit,"probe");
        return hit.point.y;
    };
    auto tx=store.beginInteractive();
    check(bool(tx),"transaction");
    TerrainDab brush;
    brush.tool=TerrainTool::ClayBuild;
    brush.strength=1.5f;
    brush.hardness=0;
    brush.falloff=3;
    brush.radius=10;
    brush.projection.alpha=editor::builtinAlpha(alpha);
    TerrainProgress progress;
    Path path{grid,live,progress,{2,1},brush,spacing*brush.radius};
    double previous=0;
    for(int i=0;i<=fps*2;i++) {
        const float time=float(i)/fps;
        // The slow-input spacing test alternates across the center; all
        // other moving strokes travel eight pitches in one continuous pass.
        const bool overlap=moving && fps==10;
        const float travel=overlap ? std::max(0.f,2.f*(i-1)) : moving ? 4*time : 0;
        bool suspended=false;
        if(i) {
            TerrainHit hit{};
            const float x=overlap ? (i%2 ? -1.f : 1.f) : moving ? travel-4 : 0;
            Ray ray{{x,28,0},{0,-1,0},56,cut,false,0,uint64_t(i),1.f/fps};
            check(path.extend(ray,hit,true),"stroke extension");
            suspended=path.stroke.dabs.empty();
            check(legacy || !suspended,"live pick");
            for(auto& d:path.stroke.dabs) {
                check(d.surfaceClay && d.strength<=.25f,"surface step");
                // The explicit script mode retains the 0.12.2 density formula.
                if(legacy) d.surfaceClay=false;
            }
            if(!suspended) {
                check(stageVoxel(store,*tx,path.stroke,plane,progress),"stage");
                check(tx->preview(),"preview");
            }
        }
        const double displacement=probe();
        const double advance=(cut?-1:1)*(displacement-previous);
        if(!legacy) check(advance>=-1.e-5 && advance<=.8*30/fps,"unstable advance");
        previous=displacement;
        out<<(legacy?"before":"after")<<','<<alpha<<','<<(cut?"cut":"build")<<','
           <<(moving?"moving":"held")<<','<<fps<<','<<spacing<<','<<path.totalDabs<<','
           <<time<<','<<travel<<','<<displacement<<','<<suspended<<'\n';
    }
    check(tx->commit(),"commit");
    tx.reset();
    check(store.undo() && std::abs(probe())<1.e-4,"undo");
    check(store.redo() && std::abs(probe()-previous)<1.e-4,"redo");
    store.close();
    fs::remove(dir/"terrain.vta");
    fs::remove(dir);
}
}

int main(int argc,char** argv) try {
    check(argc==2,"Usage: clay_response empty-output-directory");
    fs::path folder=argv[1];
    check(fs::create_directories(folder),"new output directory required");
    std::ofstream out(folder/"response.csv");
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<"version,alpha,sign,path,fps,spacing,dabs,seconds,distance,displacement,suspended\n";
    for(int fps:{60,30,120}) for(bool moving:{false,true}) for(int alpha:{4,0})
        for(bool cut:{true,false}) for(bool legacy:{true,false}) {
            if(legacy && fps!=60) continue;
            measure(out,folder/"scratch",legacy,alpha,cut,moving,fps,.2f);
            out.flush();
        }
    for(bool cut:{true,false}) for(float spacing:{.05f,.5f})
        measure(out,folder/"scratch",false,4,cut,true,10,spacing);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
