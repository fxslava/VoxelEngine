#include "core/vgTrace.h"
#include "compute/svo/terrainNearest.h"
#include "compute/svo/terrainTiming.h"
#include <cstdio>
#include <cstring>
#include <set>
#include <map>
#include "brushInfluence.h"
#ifdef _WIN32
#include <process.h>
#endif
#include <tuple>
#include <type_traits>

namespace compute::svo {
namespace {
constexpr int N=32*32*32;
using Tx=TerrainStore::Transaction;
using Coord=std::array<int,3>;
using Brick=std::array<uint8_t,N>;
bool validGrid(const VoxelEditGrid& g) {
    return g.x && g.y && g.z && g.x<=65536 && g.y<=65536 && g.z<=65536 &&
        std::isfinite(g.originX) && std::isfinite(g.originY) && std::isfinite(g.originZ) &&
        std::isfinite(g.pitch) && g.pitch>0;
}
int indexOf(int x,int y,int z) { return x+32*z+1024*y; }
VoxelChunkKey keyOf(Coord p,unsigned lod=0) { return {lod,p[0],p[1],p[2]}; }
Coord parent(Coord p) { return {p[0]/2,p[1]/2,p[2]/2}; }

// Fixed private read window. No cache miss is interpreted as air.
struct Samples {
    const TerrainSampler& gpu;
    struct Slot { VoxelChunkKey key{}; uint64_t age=0; Brick data; };
    std::unique_ptr<Slot[]> slots{new Slot[8]};
    uint64_t tick=0;
    const uint8_t* load(VoxelChunkKey k) {
        auto* oldest=slots.get();
        for(int i=0;i<8;++i) {
            auto& s=slots[i];
            if(s.age && s.key==k) { s.age=++tick; return s.data.data(); }
            if(s.age<oldest->age) oldest=&s;
        }
        oldest->age=0;
        if(!gpu(k,oldest->data.data())) return nullptr;
        oldest->key=k;
        oldest->age=++tick;
        return oldest->data.data();
    }
};

struct Vec {
    double x,y,z;
    Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    Vec operator*(double k) const { return {x*k,y*k,z*k}; }
    double dot(Vec b) const { return x*b.x+y*b.y+z*b.z; }
    Vec cross(Vec b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    TerrainPoint point() const { return {float(x),float(y),float(z)}; }
};
Vec vec(TerrainPoint p) { return {p.x,p.y,p.z}; }
struct uint2 { unsigned x,y; constexpr uint2(unsigned a,unsigned b):x(a),y(b){} };
#include "shaders/mcCases.hlsli"
constexpr Vec corners[]={{0,0,0},{1,0,0},{1,0,1},{0,0,1},{0,1,0},{1,1,0},{1,1,1},{0,1,1}};
constexpr uint2 ends[]={{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};

// Use identical signs, case tables and edge interpolation for ray hits
// and closest points. A missing owner cannot be treated as empty space.
bool sampleCell(Samples& samples,Coord cell,double* d,unsigned& cube) {
    cube=0;
    for(int i=0;i<8;++i) {
        int x=cell[0]+int(corners[i].x), y=cell[1]+int(corners[i].y), z=cell[2]+int(corners[i].z);
        auto* p=samples.load({0,x/32,y/32,z/32});
        if(!p) return false;
        d[i]=p[indexOf(x%32,y%32,z%32)];
        if(d[i]>127) cube|=1u<<i;
    }
    return true;
}

Vec cellVertex(uint2 edges,const double* d,unsigned i) {
    auto edge=ends[((i<8?edges.x:edges.y)>>(4*(i&7)))&15];
    double t=std::clamp((127.-d[edge.x])/(d[edge.y]-d[edge.x]+1e-6),0.,1.);
    return corners[edge.x]+(corners[edge.y]-corners[edge.x])*t;
}

Vec closestOnTriangle(Vec p,Vec a,Vec b,Vec c,Vec n) {
    const auto projection=p-n*((p-a).dot(n)/n.dot(n));
    auto inside=[&](Vec x,Vec y) { return (y-x).cross(projection-x).dot(n)>=0; };
    if(inside(a,b) && inside(b,c) && inside(c,a)) return projection;
    // Outside the face the minimizer is on an edge, including its endpoints.
    auto edge=[&](Vec x,Vec y) {
        const auto d=y-x;
        return x+d*std::clamp((p-x).dot(d)/d.dot(d),0.,1.);
    };
    auto distance=[&](Vec q) { return (p-q).dot(p-q); };
    auto best=edge(a,b);
    for(auto q:{edge(b,c),edge(c,a)}) if(distance(q)<distance(best)) best=q;
    return best;
}

bool intersect(Vec origin,Vec dir,Vec a,Vec b,Vec c,double lo,double& hi,Vec* normal) {
    Vec e=b-a, f=c-a, p=dir.cross(f), delta=origin-a;
    double det=e.dot(p);
    if(std::abs(det)<1e-12) return false;
    double u=delta.dot(p)/det;
    auto q=delta.cross(e);
    double v=dir.dot(q)/det,t=f.dot(q)/det;
    if(u< -1e-8 || v< -1e-8 || u+v>1+1e-8 || t<lo-1e-8 || t>hi+1e-8) return false;
    hi=std::clamp(t,lo,hi);
    if(normal) {
        Vec n=e.cross(f);
        *normal=n*(1/std::sqrt(n.dot(n)));
    }
    return true;
}

bool overlay(Tx& tx,const TerrainStroke& stroke,VoxelChunkKey k,TerrainPage& out) {
    auto state=tx.lookup(stroke.layer,TerrainKind::Voxel,k,out);
    if(state==VoxelRead::Ready)
        return out.desc.op==TerrainOp::Masked && out.desc.order==stroke.order && out.bytes.size()==2*N;
    if(state!=VoxelRead::Missing) return false;
    out.desc={stroke.layer,k,k.y,stroke.order,TerrainKind::Voxel,TerrainOp::Masked};
    out.bytes.assign(2*N,0);
    return true;
}

// The device supplies committed composition. The private overlay supplies the
// latest values from earlier dabs in this same uncommitted stroke.
bool resolve(Samples& input,Tx& tx,const TerrainStroke& stroke,VoxelChunkKey k,
             TerrainPage& page,Brick& values) {
    const auto* src=input.load(k);
    if(!src || !overlay(tx,stroke,k,page)) return false;
    for(int i=0;i<N;++i) values[i]=page.bytes[i+N]?page.bytes[i]:src[i];
    return true;
}

// Rebuild the touched octants only, averaging the eight actual child values.
// A single marked sample activates its parent mask, never an entire octant.
bool filter(Samples& samples,Tx& tx,const TerrainStroke& stroke,std::set<Coord> dirty,TerrainProgress& progress) {
    TerrainPage out,child;
    auto values=std::make_unique<Brick>();
    for(unsigned lod=1;lod<=10;++lod) {
        std::set<Coord> next;
        for(auto c:dirty) next.insert(parent(c));
        for(auto p:next) {
            if(progress.cancel.load() || !overlay(tx,stroke,keyOf(p,lod),out)) return false;
            for(int j=0;j<8;++j) {
                Coord c{2*p[0]+(j&1),2*p[1]+((j>>1)&1),2*p[2]+(j>>2)};
                if(!dirty.count(c)) continue;
                if(!resolve(samples,tx,stroke,keyOf(c,lod-1),child,*values)) return false;
                int base=16*indexOf(c[0]&1,c[1]&1,c[2]&1);
                for(int y=0;y<16;++y) for(int z=0;z<16;++z) for(int x=0;x<16;++x) {
                    int i=indexOf(x,y,z),sum=0,mask=0;
                    for(int offset:{0,1,32,33,1024,1025,1056,1057}) {
                        sum+=(*values)[2*i+offset];
                        mask|=child.bytes[N+2*i+offset];
                    }
                    out.bytes[i+base]=uint8_t((sum+4)/8);
                    out.bytes[N+i+base]=uint8_t(mask);
                }
            }
            if(!tx.put(out)) return false;
            ++progress.ancestors;
        }
        dirty.swap(next);
        progress.fraction=.8f+.018f*lod;
    }
    return true;
}

struct Brush {
    const TerrainDab& dab;
    double sign;
    double pitch;
    static int accumulate(int before,double amount,float& residual) {
        const double offset=std::clamp(residual+amount,-double(before),255.-before);
        const int shift=int(std::floor(offset+.5));
        residual=float(offset-shift);
        return before+shift;
    }
    int apply(double x,double y,double z,int before,double stencil,float* residual) const {
        const auto dx=x-dab.center.x,dy=y-dab.center.y,dz=z-dab.center.z;
        const double r=dab.radius;
        const auto& p=dab.projection;
        double squared=dx*dx+dy*dy+dz*dz;
        if(p.ellipsoid) {
            const double h=dx*p.normal.x+dy*p.normal.y+dz*p.normal.z;
            squared=(std::max)(0.,squared+h*h*(1./(p.depth*p.depth)-1));
        }
        if(dab.tool==TerrainTool::ClayBuild) {
            if(squared>=r*r) return before;
            const double field=(std::min)(1.,(1.-squared/(r*r))/(std::max)(1.e-6,1.-double(dab.hardness)*dab.hardness));
            const double weight=std::pow(field,std::clamp(double(dab.falloff),.01,16.));
            const double rate=dab.surfaceClay ? 2.*stencil : 127.;
            const double amount=sign*rate*std::abs(dab.strength)*weight*alphaWeight(p,dx,dy,dz,r,false,dab.center);
            return accumulate(before,amount,*residual);
        }
        const double t=(dab.square && !p.ellipsoid ? (std::max)({std::abs(dx),std::abs(dy),std::abs(dz)}) :
            std::sqrt(squared))/r;
        // A hard CSG boundary must carry the outside half of its distance band.
        // Clipping at d=0 leaves full solid one sample beyond a tangent and
        // changes the normal of the shared Marching Cubes triangle.
        const bool hardCsg=dab.hardness==1 && (dab.tool==TerrainTool::Add ||
            dab.tool==TerrainTool::Subtract || dab.tool==TerrainTool::Stamp);
        if(t>1 && (!hardCsg || (t-1)*r>=2*pitch)) return before;
        double w=std::clamp(std::abs(double(dab.strength)),0.,1.);
        if(!hardCsg && t>dab.hardness) w*=std::pow((1-t)/(1-dab.hardness),std::clamp(double(dab.falloff),.01,16.));
        w*=alphaWeight(p,dx,dy,dz,r,false,dab.center);
        double target=before;
        switch(dab.tool) {
        case TerrainTool::Smooth: return accumulate(before,sign*(stencil-before)*w,*residual);
        case TerrainTool::Flatten: target+=sign*(terrainHeight(dab.reference,float(y),float(pitch))-before); break;
        case TerrainTool::Inflate:
        case TerrainTool::Deflate:
            if(before>0 && before<254) target+=sign*(dab.tool==TerrainTool::Inflate?64:-64);
            break;
        case TerrainTool::Noise: {
            double q=dab.frequency;
            target+=sign*96*std::sin(x*q+std::sin(z*q))*std::cos(y*q-.37*z*q);
            break;
        }
        case TerrainTool::Add:
        case TerrainTool::Subtract:
        case TerrainTool::Stamp: {
            double d=(t-1)*r;
            if(dab.tool==TerrainTool::Stamp)
                d+=r*.24*(1-std::cos(6*dx/r)*std::cos(6*dz/r)*std::cos(6*dy/r));
            const bool cut=(dab.tool==TerrainTool::Subtract)!=(sign<0);
            const double b=std::clamp(127.-d*63.5/pitch,0.,254.);
            target=cut?(std::min)(double(before),254.-b):(std::max)(double(before),b);
            break;
        }
        default: break;
        }
        return int(std::clamp(before+(target-before)*w+.5,0.,255.));
    }
};
} // namespace

TerrainRay nearestTerrain(const VoxelEditGrid& grid,const TerrainSampler& sampler,TerrainPoint origin,
                          float radius,TerrainHit& out) {
    if(!validGrid(grid) || !sampler || !(radius>0) || !std::isfinite(radius) ||
       radius>nearestTerrainPitches*grid.pitch) return TerrainRay::Miss;
    const Vec base{grid.originX,grid.originY,grid.originZ};
    const auto p=(vec(origin)-base)*(1./grid.pitch);
    const double r=double(radius)/grid.pitch;
    // Sort only the three short axis lists. AABB lower bounds increase
    // monotonically along each, so a nearby hit prunes whole slabs.
    struct Interval { int cell; double d2; };
    auto axis=[&](double v,unsigned chunks) {
        std::vector<Interval> intervals;
        const auto end=double(chunks*32-2);
        if(!std::isfinite(v) || v+r<0 || v-r>end+1) return intervals;
        const int lo=int((std::max)(0.,std::ceil(v-r)-1));
        const int hi=int((std::min)(end,std::floor(v+r)));
        for(int i=lo;i<=hi;++i) {
            const auto delta=v-std::clamp(v,double(i),double(i+1));
            intervals.push_back({i,delta*delta});
        }
        std::sort(intervals.begin(),intervals.end(),[](Interval a,Interval b) {
            return a.d2==b.d2 ? a.cell<b.cell : a.d2<b.d2;
        });
        return intervals;
    };
    auto xs=axis(p.x,grid.x),ys=axis(p.y,grid.y),zs=axis(p.z,grid.z);
    if(xs.empty() || ys.empty() || zs.empty()) return TerrainRay::Miss;
    Samples samples{sampler};
    bool hit=false;
    double best=r*r;
    for(auto y:ys) {
        if(y.d2>best) break;
        for(auto z:zs) {
            if(y.d2+z.d2>best) break;
            for(auto x:xs) {
                if(y.d2+z.d2+x.d2>best) break;
                double d[8];
                unsigned cube;
                if(!sampleCell(samples,{x.cell,y.cell,z.cell},d,cube)) return TerrainRay::Pending;
                const auto edges=cases[cube];
                auto vertex=[&](unsigned i) { return cellVertex(edges,d,i); };
                const Vec offset{double(x.cell),double(y.cell),double(z.cell)};
                const auto local=p-offset;
                for(unsigned j=0;j<(edges.y>>28);j+=3) {
                    const auto a=vertex(j),b=vertex(j+1),c=vertex(j+2);
                    const auto n=(b-a).cross(c-a);
                    if(n.dot(n)<1e-24) continue;
                    const auto q=closestOnTriangle(local,a,b,c,n);
                    const auto d2=(q-local).dot(q-local);
                    if(d2>best || (hit && d2==best)) continue;
                    hit=true;
                    best=d2;
                    out={(base+(offset+q)*grid.pitch).point(),(n*(1/std::sqrt(n.dot(n)))).point(),
                         float(std::sqrt(d2)*grid.pitch)};
                }
            }
        }
    }
    return hit ? TerrainRay::Hit : TerrainRay::Miss;
}

TerrainRay raycastTerrain(const VoxelEditGrid& grid,const TerrainSampler& sampler,TerrainPoint origin,
                          TerrainPoint direction,float farDistance,TerrainHit& out,bool computeNormal) {
    return raycastTerrainSegment(grid,sampler,origin,direction,{0,farDistance},out,computeNormal);
}

TerrainRay raycastTerrainSegment(const VoxelEditGrid& grid,const TerrainSampler& sampler,TerrainPoint origin,
                                 TerrainPoint direction,TerrainSegment segment,TerrainHit& out,bool computeNormal) {
    Vec dir=vec(direction);
    const double mag=std::sqrt(dir.dot(dir));
    if(!validGrid(grid) || !sampler || !(mag>0) || !std::isfinite(mag) ||
       !(segment.first>=0 && segment.last>segment.first) || !std::isfinite(segment.last)) return TerrainRay::Miss;
    dir=dir*(1./mag);
    Vec o=(vec(origin)-Vec{grid.originX,grid.originY,grid.originZ})*(1./grid.pitch);
    Coord size{int(grid.x*32),int(grid.y*32),int(grid.z*32)};
    const double nearClip=segment.first/grid.pitch,farClip=segment.last/grid.pitch;
    double start=nearClip, stop=farClip;
    const double a[]={o.x,o.y,o.z},v[]={dir.x,dir.y,dir.z};
    for(int i=0;i<3;++i) {
        if(!std::isfinite(a[i])) return TerrainRay::Miss;
        if(!v[i]) {
            if(a[i]<0 || a[i]>size[i]-1) return TerrainRay::Miss;
            continue;
        }
        double nearT=-a[i]/v[i],farT=(size[i]-1-a[i])/v[i];
        if(nearT>farT) std::swap(nearT,farT);
        start=(std::max)(start,nearT);
        stop=(std::min)(stop,farT);
        if(start>stop) return TerrainRay::Miss;
    }
    Coord cell{},step{};
    double next[3]{},inc[3]{};
    for(int i=0;i<3;++i) {
        step[i]=v[i]<0?-1:1;
        cell[i]=int(std::clamp(std::floor(a[i]+start*v[i]),0.,double(size[i]-2)));
        next[i]=v[i]?(cell[i]+(step[i]>0)-a[i])/v[i]:DBL_MAX;
        inc[i]=v[i]?std::abs(1/v[i]):DBL_MAX;
    }
    Samples samples{sampler};
    // DDA in cell order, then closest two-sided triangle in that cell.
    while(start<=stop) {
        double end=(std::min)({stop,next[0],next[1],next[2]});
        unsigned cube;
        double d[8];
        if(!sampleCell(samples,cell,d,cube)) return TerrainRay::Pending;
        const auto edges=cases[cube];
        auto vertex=[&](unsigned i) { return cellVertex(edges,d,i); };
        Vec normal{},local=o-Vec{double(cell[0]),double(cell[1]),double(cell[2])};
        auto cap=[&](double t,TerrainPoint face) {
            if(!cube || !(face.x || face.y || face.z)) return false;
            if(cube!=255) {
                // Classify exactly as solidSection: follow the nearest oriented
                // MC crossing to a corner with known sign, even in cavity cells.
                int reference=0;
                for(int i=1;i<8;++i)
                    if(std::abs(d[i]-127)>std::abs(d[reference]-127)) reference=i;
                const Vec q=local+dir*t,toward=corners[reference]-q;
                bool solid=d[reference]>127;
                double nearest=1;
                Vec n{};
                for(unsigned j=0;j<(edges.y>>28);j+=3)
                    if(intersect(q,toward,vertex(j),vertex(j+1),vertex(j+2),0,nearest,&n))
                        solid=n.dot(toward)>0;
                if(!solid) return false;
            }
            const double meters=t*grid.pitch;
            out={(vec(origin)+dir*meters).point(),face,float(meters)};
            return true;
        };
        if(start==nearClip && cap(start,segment.entry)) return TerrainRay::Hit;
        double nearest=(std::max)(start,end);
        bool hit=false;
        for(unsigned j=0;j<(edges.y>>28);j+=3)
            hit|=intersect(local,dir,vertex(j),vertex(j+1),vertex(j+2),start,nearest,computeNormal ? &normal : nullptr);
        if(hit) {
            double distance=nearest*grid.pitch;
            out={(vec(origin)+dir*distance).point(),normal.point(),float(distance)};
            return TerrainRay::Hit;
        }
        if(end>=stop) {
            if(stop==farClip && cap(stop,segment.exit)) return TerrainRay::Hit;
            break;
        }
        for(int i=0;i<3;++i) if(next[i]<=end) {
            cell[i]+=step[i];
            if(cell[i]<0 || cell[i]>=size[i]-1) return TerrainRay::Miss;
            next[i]+=inc[i];
        }
        start=(std::max)(end,start);
    }
    return TerrainRay::Miss;
}

// Only fractional Clay and Smooth offsets live here, never a copy of
// the geometry. Eight hot pages share the existing private sampling budget.
// Spill colder pages like the smooth frontier. A failed seek/read/write
// aborts the transaction instead of losing the sub-byte part of a stroke.
struct BrushCarry {
    using Error=std::array<float,N>;
    static constexpr size_t capacity=8*sizeof(Error);
    using Key=std::pair<uint64_t,Coord>;
    struct Slot {
        std::unique_ptr<Error> data;
        Key key{};
        uint64_t age=0;
    };
    Slot slots[8];
    uint64_t clock=0;
    std::map<Key,long> spilled;
    std::unique_ptr<FILE,decltype(&std::fclose)> file{nullptr,std::fclose};

    static float* acquire(Tx& tx,uint64_t layer,Coord c) {
        if(!tx.carry) tx.carry=std::make_shared<BrushCarry>();
        return tx.carry->load({layer,c});
    }
    float* load(Key key) {
        auto* slot=slots;
        for(auto& s:slots) {
            if(s.data && s.key==key) { s.age=++clock; return s.data->data(); }
            if(s.age<slot->age) slot=&s;
        }
        if(!slot->data) slot->data=std::make_unique<Error>();
        else {
            if(!file) {
#ifdef _WIN32
                const auto temp=std::filesystem::temp_directory_path() /
                    ("isolith-carry-"+std::to_string(reinterpret_cast<uintptr_t>(this))+"-"+std::to_string(_getpid()));
                file.reset(_wfopen(temp.c_str(),L"w+bxTD"));
#else
                file.reset(std::tmpfile());
#endif
                if(!file) return nullptr;
            }
            auto where=spilled.emplace(slot->key,long(spilled.size()*sizeof(Error))).first;
            if(spilled.size()>4096 || std::fseek(file.get(),where->second,SEEK_SET) ||
               std::fwrite(slot->data.get(),sizeof(Error),1,file.get())!=1) return nullptr;
            auto in=spilled.find(key);
            if(in==spilled.end()) slot->data->fill(0);
            else if(std::fseek(file.get(),in->second,SEEK_SET) ||
                    std::fread(slot->data.get(),sizeof(Error),1,file.get())!=1) return nullptr;
        }
        slot->key=key;
        slot->age=++clock;
        return slot->data->data();
    }
};

bool stageVoxel(TerrainStore& store, Tx& tx, const TerrainStroke& stroke,const TerrainSampler& sampler,TerrainProgress& progress) {
    auto fail=[&](const char* msg) { progress.message=progress.cancel.load()?"Cancelled":msg; return false; };
    const auto g=store.grid();
    if(!validGrid(g) || !stroke.layer || !sampler || stroke.dabs.empty()) return fail("Select a voxel layer and a valid surface");
    progress.hasBounds=false;
    progress.finePages=progress.ancestors=0;
    progress.fraction=0;
    vgtrace::Scope working("Voxel work allocation");
    Samples samples{sampler};
    std::set<Coord> dirty;
    // A group contains distinct coordinates of one dab. Every acquired
    // residual remains hot until readback since the carry LRU is at least
    // this wide. The next group can spill it only after unpack finishes.
    static_assert(TerrainDabBatch::maxBricks<=std::extent_v<decltype(BrushCarry::slots)>);
    const auto* batch=stroke.dispatch.target<TerrainDabBatch>();
    const unsigned limit=batch ? batch->limit : 1;
    if(!limit || limit>TerrainDabBatch::maxBricks) return fail("Invalid private brush batch");
    struct Work {
        Coord coord;
        TerrainPage page;
        std::array<Brick,7> area;
        Brick output;
    };
    auto work=std::make_unique<Work[]>(limit);
    std::array<TerrainKernelInput,TerrainDabBatch::maxBricks> commands{};
    TerrainPage peer;
    const Coord count{int(g.x),int(g.y),int(g.z)};
    const double origin[]={g.originX,g.originY,g.originZ};
    const double pitch=g.pitch;
    const uint64_t workspace=8*sizeof(Samples::Slot)+limit*(sizeof(Work)+2*N)+2*N;
    progress.scratchPeak=workspace;
    working.finish();
    size_t done=0;
    for(const auto& dab:stroke.dabs) {
        if(progress.cancel.load()) return fail("Cancelled");
        if(!validProjection(dab.projection) || !(dab.radius>0) || !std::isfinite(dab.radius) || !std::isfinite(dab.strength) ||
            !std::isfinite(dab.reference) || !std::isfinite(dab.falloff) || !std::isfinite(dab.frequency) ||
            !std::isfinite(dab.hardness) || dab.hardness<0 || dab.hardness>1 ||
            dab.tool==TerrainTool::Raise || dab.tool==TerrainTool::Lower ||
            dab.tool==TerrainTool::Level || dab.tool==TerrainTool::Terrace) return fail("Invalid voxel brush");
        const Brush brush{dab,(dab.invert!=(dab.strength<0))?-1.:1.,pitch};
        const double center[]={dab.center.x,dab.center.y,dab.center.z};
        Coord lo{},hi{};
        for(int i=0;i<3;++i) {
            if(!std::isfinite(center[i])) return fail("Invalid brush center");
            auto cell=[&](double delta) { return std::floor((center[i]+delta-origin[i])/(32*pitch)); };
            const auto& projection=dab.projection;
            const float n[]={projection.normal.x,projection.normal.y,projection.normal.z};
            const double axis=projection.ellipsoid ?
                std::sqrt((std::max)(0.,1.+(projection.depth*projection.depth-1.)*n[i]*n[i])) : 1.;
            const double extent=axis*(dab.radius+(dab.hardness==1 && (dab.tool==TerrainTool::Add ||
                dab.tool==TerrainTool::Subtract || dab.tool==TerrainTool::Stamp)?2*pitch:0.));
            lo[i]=int(std::clamp(cell(-extent),0.,double(count[i])));
            hi[i]=int(std::clamp(cell(extent),-1.,double(count[i]-1)));
        }
        // Both stencils need an immutable six-face frontier. If the dab fits
        // in one batch, every read already precedes the first installation.
        const bool smooth=dab.tool==TerrainTool::Smooth;
        const bool surface=dab.tool==TerrainTool::ClayBuild && dab.surfaceClay;
        const bool stencil=smooth || surface;
        const unsigned width=(smooth || dab.tool==TerrainTool::ClayBuild) ? limit : 1;
        const auto cells=int64_t(hi[0]-lo[0]+1)*(hi[1]-lo[1]+1)*(hi[2]-lo[2]+1);
        std::unique_ptr<FILE,decltype(&std::fclose)> spill(nullptr,std::fclose);
        size_t pending=0;
        if(stencil && cells>width) {
#ifdef _WIN32
            const auto temp=std::filesystem::temp_directory_path() /
                ("isolith-sweep-"+std::to_string(reinterpret_cast<uintptr_t>(&tx))+"-"+std::to_string(_getpid()));
            spill.reset(_wfopen(temp.c_str(),L"w+bxTD"));
#else
            spill.reset(std::tmpfile());
#endif
            if(!spill) return fail("Cannot stage brush sweep on disk");
        }
        unsigned queued=0;
        auto install=[&](Work& item) {
            const auto c=item.coord;
            const auto [x,y,z]=c;
            auto& page=item.page;
            const auto* area=&item.area;
            const auto* output=&item.output;
            bool changed=false;
            for(int j=0;j<N;++j) {
                if((*output)[j]==(*area)[0][j]) continue;
                progress.include(origin[0]+pitch*(32*x+j%32),origin[1]+pitch*(32*y+j/1024),
                                 origin[2]+pitch*(32*z+(j/32)%32));
                page.bytes[j]=(*output)[j];
                page.bytes[j+N]=255;
                changed=true;
            }
            if(!changed) return true;
            if(dirty.insert(c).second) {
                TerrainStack stack;
                const auto status=store.read(keyOf(c),stack,true);
                if(status!=VoxelRead::Ready && status!=VoxelRead::Missing) return fail("Cannot inspect target layers");
                uint64_t payload=workspace;
                for(auto& layer:stack) payload+=layer->bytes.size();
                progress.scratchPeak=(std::max)(progress.scratchPeak,payload);
                for(auto& layer:stack) {
                    const auto& d=layer->desc;
                    const auto order=store.layerSettings(d.layer).order.value_or(d.order);
                    if((d.kind==TerrainKind::Height && d.layer==stroke.layer) ||
                       std::tie(order,d.layer)>std::tie(stroke.order,stroke.layer))
                        return fail("Choose a distinct voxel layer above the existing contributors");
                }
            }
            if(spill) {
                if(std::fwrite(&c,sizeof(c),1,spill.get())!=1 ||
                   std::fwrite(page.bytes.data(),2*N,1,spill.get())!=1) return fail("Cannot write brush scratch");
                ++pending;
            } else if(!tx.put(page)) return fail("Voxel journal write failed");
            return true;
        };
        for(int y=lo[1];y<=hi[1];++y) for(int z=lo[2];z<=hi[2];++z) for(int x=lo[0];x<=hi[0];++x) {
            if(progress.cancel.load()) return fail("Cancelled");
            Coord c{x,y,z};
            auto& item=work[queued];
            item.coord=c;
            auto* area=&item.area;
            auto* output=&item.output;
            if(!resolve(samples,tx,stroke,keyOf(c),item.page,(*area)[0]))
                return fail("Cannot read composed density or selected voxel layer");
            uint32_t neighbors=0;
            if(stencil) for(int f=0;f<6;++f) {
                Coord n=c;
                const int axis=f/2;
                n[axis]+=(f&1)?1:-1;
                if(n[axis]<0 || n[axis]>=count[axis]) continue;
                neighbors|=1u<<f;
                if(!resolve(samples,tx,stroke,keyOf(n),peer,(*area)[f+1]))
                    return fail("Cannot resolve smoothing halo");
            }
            float* residual=nullptr;
            if(dab.tool==TerrainTool::ClayBuild || smooth) {
                residual=BrushCarry::acquire(tx,stroke.layer,c);
                if(!residual) return fail("Cannot stage fractional brush changes. Reduce radius or stroke length");
                progress.scratchPeak=(std::max)(progress.scratchPeak,
                    workspace+BrushCarry::capacity);
            }
            if(stroke.dispatch) {
                TerrainPoint first{float(origin[0]+pitch*32*x),float(origin[1]+pitch*32*y),
                                   float(origin[2]+pitch*32*z)};
                static_assert(sizeof(*area)==7*N);
                commands[queued]={dab,first,g.pitch,(*area)[0].data(),output->data(),neighbors,false,0,residual};
            } else for(int j=0;j<N;++j) { // Reference implementation for device-free tests.

                const Coord local{j%32,j/1024,(j/32)%32};
                const int before=(*area)[0][j];
                double filtered=before;
                if(stencil) {
                    int sum=2*before;
                    double upwind[3]={};
                    constexpr int stride[]={1,1024,32};
                    for(int f=0;f<6;++f) {
                        int axis=f/2, step=(f&1)?1:-1;
                        int k=local[axis]+step;
                        const int value=k>=0 && k<32 ? (*area)[0][j+step*stride[axis]] :
                            (neighbors&(1u<<f)) ? (*area)[f+1][j-31*step*stride[axis]] : before;
                        sum+=value;
                        // Build propagates denser neighbors, cut propagates
                        // thinner ones. A saturated plateau has zero velocity.
                        upwind[axis]=std::max(upwind[axis],brush.sign*(value-before));
                    }
                    filtered=smooth ? sum/8. : std::hypot(upwind[0],upwind[1],upwind[2]);
                }
                (*output)[j]=uint8_t(brush.apply(origin[0]+pitch*(32*x+local[0]),origin[1]+pitch*(32*y+local[1]),
                                                origin[2]+pitch*(32*z+local[2]),before,filtered,residual?residual+j:nullptr));
            }
            ++queued;
            if(queued<width && (x!=hi[0] || y!=hi[1] || z!=hi[2])) continue;
            if(stroke.dispatch) {
                const bool ok=width>1 ? batch->submit(commands.data(),queued) : stroke.dispatch(commands[0]);
                if(!ok) return fail("Private GPU voxel brush failed");
            }
            // Install in sweep order. Smooth still sees the immutable input
            // frontier until the final spill is replayed below.
            for(unsigned i=0;i<queued;++i)
                if(progress.cancel.load() || !install(work[i])) return false;
            queued=0;
        }
        auto& page=work[0].page;
        if(pending && std::fseek(spill.get(),0,SEEK_SET)) return fail("Cannot rewind brush scratch");
        for(size_t i=0;i<pending;++i) {
            Coord c;
            if(progress.cancel.load() || std::fread(&c,sizeof(c),1,spill.get())!=1 ||
                std::fread(page.bytes.data(),2*N,1,spill.get())!=1) return fail("Cannot read brush scratch");
            page.desc.key=keyOf(c);
            page.desc.lastY=c[1];
            if(!tx.put(page)) return fail("Cannot journal brush sweep");
        }
        progress.fraction=.8f*float(++done)/float(stroke.dabs.size());
    }
    progress.finePages=dirty.size();
    if(dirty.empty()) return true;
    work.reset();
    vgtrace::Scope filtering("Voxel filter ancestors");
    TerrainStageTimer timer(terrainTiming.filter);
    if(!filter(samples,tx,stroke,std::move(dirty),progress)) return fail("Cannot filter voxel ancestors");
    return !progress.cancel;
}

bool sculptVoxel(TerrainStore& store,const TerrainStroke& stroke,const TerrainSampler& sampler,TerrainProgress& progress) {
    vgtrace::Scope startTx("Journal begin");
    auto tx=store.begin();
    startTx.finish();
    if(!tx) { progress.message="Terrain busy or changed"; return false; }
    vgtrace::Scope stage("Voxel stage");
    if(!stageVoxel(store,*tx,stroke,sampler,progress)) return false;
    stage.finish();
    auto fail=[&](const char* msg) { progress.message=progress.cancel.load()?"Cancelled":msg; return false; };
    if(!progress.finePages) return fail("No voxel samples changed");
    if(progress.cancel.load() || !tx->commit(0,progress.hasBounds ? &progress.changed : nullptr)) return fail("Cannot commit voxel stroke");
    progress.fraction=1;
    progress.message="Published";
    return true;
}
} // namespace compute::svo
