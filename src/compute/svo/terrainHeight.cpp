#include "compute/svo/terrainAuthoring.h"
#include "compute/svo/terrainTiming.h"
#include "compute/svo/terrainRepresentation.h"
#include "brushInfluence.h"
#include <cstring>
#include <memory>
#include <set>

namespace compute::svo {
namespace {
using Tile = std::array<float, 1024>;
using Edge = std::array<float, 32>;
using Tx = TerrainStore::Transaction;

bool validDab(const TerrainDab& d) {
    return validProjection(d.projection) && d.tool <= TerrainTool::Stamp && std::isfinite(d.center.x) && std::isfinite(d.center.y)
        && std::isfinite(d.center.z) && d.radius > 0 && std::isfinite(d.radius)
        && d.strength >= 0 && std::isfinite(d.strength) && d.hardness >= 0 && d.hardness <= 1
        && d.falloff > 0 && std::isfinite(d.falloff) && std::isfinite(d.reference)
        && d.frequency > 0 && std::isfinite(d.frequency);
}

// Deterministic world-space value noise. No per-page random state at seams.
double noise(double x, double z) {
    auto hash=[](double u,double v) {
        uint32_t h=uint32_t(int64_t(std::fmod(u,4294967296.)))*0x9e3779b9u
                 ^ uint32_t(int64_t(std::fmod(v,4294967296.)))*0x85ebca6bu ^ 0x452821e6u;
        h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
        return double(h)/2147483647.5-1.;
    };
    auto smooth=[](double t){return t*t*(3.-2.*t);};
    double i=std::floor(x), j=std::floor(z);
    double tx=smooth(x-i),tz=smooth(z-j);
    auto row=[&](double v){return (1.-tx)*hash(i,v)+tx*hash(i+1,v);};
    return (1.-tz)*row(j)+tz*row(j+1);
}

// Four-neighbour filter. Only the original positive faces of tiles already
// visited must be retained. The next dab sees this dab's completed writes.
struct Stencil {
    Edge left{}, right{}, up{}, down{};
    bool load(Tx& tx, uint64_t layer, int x, int z, Edge& edge, int first, int stride) {
        TerrainPage peer;
        const auto status=tx.lookup(layer,TerrainKind::Height,{0,x,0,z},peer);
        if (status==VoxelRead::Missing) { edge.fill(TerrainHole); return true; }
        if (status!=VoxelRead::Ready || peer.bytes.size()!=sizeof(Tile)) return false;
        for (int i=0;i<32;++i)
            std::memcpy(&edge[i],peer.bytes.data()+4*(first+stride*i),4);
        return true;
    }
    double meanOffset(const Tile& src,int i,int j) const {
        const int n=i+32*j;
        double sum=0;
        int count=2;
        for (float v : {i ? src[n-1] : left[j], i<31 ? src[n+1] : right[j],
                        j ? src[n-32] : up[i], j<31 ? src[n+32] : down[i]})
            if (v!=TerrainHole) { sum+=double(v)-src[n]; ++count; }
        return sum/count;
    }
};

// Strength is metres for displacement tools and a blend weight for targets.
double delta(const TerrainDab& d, double x, double z, int i, int j,
             const Tile& src, const Stencil& stencil) {
    const double dx=std::abs(x-d.center.x), dz=std::abs(z-d.center.z);
    const double t=(d.square ? std::max(dx,dz) : std::sqrt(dx*dx+dz*dz))/d.radius;
    if (t>1.) return 0;
    const double w=t<=d.hardness ? 1. : std::pow((1.-t)/(1.-d.hardness),d.falloff);
    const double signedWeight=(d.invert ? -w : w)*alphaWeight(d.projection,x-d.center.x,0,z-d.center.z,d.radius,true,d.center);
    const double h=src[i+32*j];
    double target=h;
    switch (d.tool) {
    case TerrainTool::Raise: return signedWeight*d.strength;
    case TerrainTool::Lower: return -signedWeight*d.strength;
    case TerrainTool::Smooth: return signedWeight*std::min(1.f,d.strength)*stencil.meanOffset(src,i,j);
    case TerrainTool::Flatten: target=d.reference; break;
    case TerrainTool::Level: target=d.center.y; break;
    case TerrainTool::Noise: return signedWeight*d.strength*noise(x*d.frequency,z*d.frequency);
    case TerrainTool::Terrace:
        target=d.reference+std::round((h-d.reference)/d.frequency)*d.frequency;
        break;
    case TerrainTool::Stamp:
        return signedWeight*d.strength*.5*(1.+std::cos(3.141592653589793*t));
    default: break;
    }
    return signedWeight*std::min(1.f,d.strength)*(target-h);
}
} // namespace

bool stageHeight(TerrainStore& store, Tx& tx, const TerrainStroke& stroke, TerrainProgress& progress) {
    progress.hasBounds=false;
    progress.finePages=progress.ancestors=progress.scratchPeak=0;
    progress.fraction=0;
    auto fail=[&](const char* reason) {
        progress.message=progress.cancel.load() ? "Cancelled" : reason;
        return false;
    };
    if (progress.cancel || !stroke.layer || stroke.dabs.empty())
        return fail("Select an editable height layer and place a stroke");
    const auto g=store.grid();
    const double span=double(g.pitch)*32;
    std::set<std::pair<int,int>> dirty;
    representation::Dirty converted;
    const auto& guard=stroke.heightGuard;
    bool protectedArea=false;
    const auto* batch=stroke.dispatch.target<TerrainDabBatch>();
    const unsigned limit=batch ? batch->heightLimit : 1;
    if(!limit || limit>TerrainDabBatch::maxBricks) return fail("Invalid private height batch");
    struct Work {
        TerrainPage page;
        Tile src;
        std::array<float,1152> input;
        int x,z;
    };
    auto work=std::make_unique<Work[]>(limit);
    std::unique_ptr<representation::Column[]> columns;
    if(guard.report || guard.external) columns=std::make_unique<representation::Column[]>(limit);
    size_t resident=0;
    std::array<TerrainKernelInput,TerrainDabBatch::maxBricks> commands{};
    size_t done=0;
    for (const auto& d:stroke.dabs) {
        if (progress.cancel || !validDab(d)) return fail("Invalid height brush parameters");
        const double x=double(d.center.x)-g.originX,z=double(d.center.z)-g.originZ;
        const double x0=std::floor((x-d.radius)/span), x1=std::floor((x+d.radius)/span);
        const double z0=std::floor((z-d.radius)/span), z1=std::floor((z+d.radius)/span);
        if (x0<=INT32_MIN || x1>=INT32_MAX || z0<=INT32_MIN || z1>=INT32_MAX ||
            x1-x0>=4096 || z1-z0>=4096)
            return fail("Brush exceeds the supported tile range. Reduce radius");
        const int ax=int(x0),bx=int(x1),az=int(z0),bz=int(z1);
        const bool smooth=d.tool==TerrainTool::Smooth;
        std::vector<Edge> frontier(smooth ? bx-ax+1 : 0);
        const size_t scratch=frontier.size()*sizeof(Edge)+sizeof(Stencil)+4*sizeof(Tile)
                           +(limit-1)*(sizeof(Work)+sizeof(Tile))
                           +(columns ? limit*sizeof(representation::Column) : 0);
        progress.scratchPeak=std::max(progress.scratchPeak,uint64_t(scratch));
        bool supported=false;
        // The scalar path consumes the live stencil immediately. GPU commands
        // retain their own pre-dab edges, even when a group spans rows.
        Stencil stencil;
        unsigned queued=0;
        auto flush=[&]() {
            if (!queued) return true;
            if (stroke.dispatch && !(limit>1 ? batch->submit(commands.data(),queued)
                                             : stroke.dispatch(commands[0])))
                return fail("Height brush GPU dispatch failed. No stroke was published");
            for (unsigned k=0;k<queued;++k) {
                if (progress.cancel) return fail("Cancelled");
                auto& page=work[k].page;
                const auto& src=work[k].src;
                const int txi=work[k].x,tz=work[k].z;
                bool changed=false;
                for (int j=0;j<32;++j) for (int i=0;i<32;++i) {
                    const int index=i+32*j;
                    const float h=src[index];
                    const double wx=g.originX+(32.*txi+i)*g.pitch;
                    const double wz=g.originZ+(32.*tz+j)*g.pitch;
                    if (stroke.dispatch) {
                        float next;
                        std::memcpy(&next,page.bytes.data()+4*index,4);
                        if (!std::isfinite(next) || (next==TerrainHole)!=(h==TerrainHole))
                            return fail("Invalid GPU height or changed support mask");
                        if(next!=h) {
                            progress.include(wx,h,wz);
                            progress.include(wx,next,wz);
                            changed=true;
                        }
                    }
                    if (h==TerrainHole) continue;
                    if (std::abs(wx-d.center.x)<=g.pitch && std::abs(wz-d.center.z)<=g.pitch)
                        supported=true;
                    if (stroke.dispatch) continue;
                    const auto shift=delta(d,wx,wz,i,j,src,stencil);
                    if (!shift) continue;
                    const double target=std::max(double(page.desc.bottom),h+shift);
                    if (!std::isfinite(target) || std::abs(target)>=FLT_MAX)
                        return fail("Height outside the supported numeric range");
                    const float next=float(target);
                    if (next==h) continue;
                    progress.include(wx,h,wz);
                    progress.include(wx,next,wz);
                    std::memcpy(page.bytes.data()+4*index,&next,4);
                    changed=true;
                }
                if (!changed) continue;
                if(columns && columns[k].diagnostic.kind==ChunkRepresentation::Convertible) {
                    auto& column=columns[k];
                    if(!column.migrate(tx,page,converted))
                        return fail("Cannot migrate this voxel column. No changes were committed.");
                    if(guard.report) guard.report(column.diagnostic);
                }
                if (!putHeightTile(tx,g,page)) return fail("Failed to stage height data");
                dirty.emplace(txi,tz);
            }
            queued=0;
            return true;
        };
        for (int tz=az;tz<=bz;++tz) {
            stencil={};
            for (int txi=ax;txi<=bx;++txi) {
                if (progress.cancel) return fail("Cancelled");
                auto& item=work[queued];
                auto& page=item.page;
                item.x=txi; item.z=tz;
                auto status=VoxelRead::Missing;
                if(columns) {
                    // Inspect directly into the staging page. A guarded brush
                    // reads each height tile once, including cold journal data.
                    auto& column=columns[queued];
                    resident-=column.bricks.size();
                    const auto kind=column.inspect(store,tx,stroke.layer,txi,tz,
                        guard.external && guard.external(txi,tz),&page);
                    resident+=column.bricks.size();
                    progress.scratchPeak=std::max(progress.scratchPeak,
                        uint64_t(scratch+resident*2*representation::count));
                    if(guard.report) guard.report(column.diagnostic);
                    if(kind==ChunkRepresentation::Height || kind==ChunkRepresentation::Convertible)
                        status=VoxelRead::Ready;
                    else if(kind!=ChunkRepresentation::Missing) protectedArea=true;
                } else status=tx.lookup(stroke.layer,TerrainKind::Height,{0,txi,0,tz},page);
                if (status==VoxelRead::Missing) {
                    if (smooth) { stencil.left.fill(TerrainHole); frontier[txi-ax].fill(TerrainHole); }
                    continue;
                }
                if (status!=VoxelRead::Ready || page.bytes.size()!=sizeof(Tile))
                    return fail("Could not read the height tile. Check the terrain journal");
                auto& src=item.src;
                if(columns && columns[queued].diagnostic.kind==ChunkRepresentation::Convertible)
                    std::memcpy(page.bytes.data(),columns[queued].surface.data(),sizeof(Tile));
                std::memcpy(src.data(),page.bytes.data(),sizeof(src));
                if (smooth) {
                    if (tz>az) stencil.up=frontier[txi-ax];
                    if ((txi==ax && !stencil.load(tx,stroke.layer,txi-1,tz,stencil.left,31,32)) ||
                        (tz==az && !stencil.load(tx,stroke.layer,txi,tz-1,stencil.up,992,1)) ||
                        !stencil.load(tx,stroke.layer,txi+1,tz,stencil.right,0,32) ||
                        !stencil.load(tx,stroke.layer,txi,tz+1,stencil.down,0,1))
                        return fail("Could not read the smoothing halo");
                }
                // The backend owns a private upload, scratch and readback. Supply
                // the same pre-dab halo as the scalar reference and never resume
                // on the CPU after a refused or failed dispatch.
                if (stroke.dispatch) {
                    auto& input=item.input;
                    std::copy(src.begin(),src.end(),input.begin());
                    auto dst=input.begin()+1024;
                    for (auto edge:{&stencil.left,&stencil.right,&stencil.up,&stencil.down})
                        dst=std::copy(edge->begin(),edge->end(),dst);
                    const TerrainPoint origin{float(g.originX+txi*span),g.originY,float(g.originZ+tz*span)};
                    if (!std::isfinite(origin.x) || !std::isfinite(origin.z) ||
                        (d.tool==TerrainTool::Noise &&
                         (std::max(std::abs(origin.x),std::abs(origin.z))+span)*d.frequency>=INT32_MAX))
                        return fail("Coordinates exceed GPU range. Reduce noise frequency or move the grid");
                    commands[queued]={d,origin,g.pitch,reinterpret_cast<const uint8_t*>(input.data()),
                                      page.bytes.data(),0,true,page.desc.bottom};
                }
                if (++queued==limit && !flush()) return false;
                if (smooth) for (int i=0;i<32;++i) {
                    stencil.left[i]=src[31+32*i];
                    frontier[txi-ax][i]=src[992+i];
                }
            }
        }
        if (!flush()) return false;
        if (!supported && !protectedArea)
            return fail("No editable patch at this point. Select its height layer or use voxel mode");
        progress.fraction=.8f*float(++done)/float(stroke.dabs.size());
    }
    if (dirty.empty()) {
        if(protectedArea) progress.message="Protected voxel surface. Use the voxel brush here.";
        return true;
    }
    std::vector<VoxelChunkKey> keys;
    keys.reserve(dirty.size());
    for (auto [x,z]:dirty) keys.push_back({0,x,0,z});
    progress.finePages=keys.size();
    dirty.clear();
    TerrainStageTimer timer(terrainTiming.filter);
    if (!filterHeightAncestors(tx,g,stroke.layer,keys,progress))
        return fail("Could not rebuild height levels");
    if(!representation::filter(tx,g,stroke.layer,converted,progress))
        return fail("Cannot preserve the neighboring voxel levels");
    return !progress.cancel;
}

bool sculptHeight(TerrainStore& store, const TerrainStroke& stroke, TerrainProgress& progress) {
    auto tx=store.begin();
    if (!tx) { progress.message="Height store unavailable or another writer is busy"; return false; }
    if (!stageHeight(store,*tx,stroke,progress)) return false;
    auto fail=[&](const char* reason) {
        progress.message=progress.cancel.load() ? "Cancelled" : reason;
        return false;
    };
    if (!progress.finePages) return fail("No height change. Check strength and sample spacing");
    if (progress.cancel || !tx->commit()) return fail("Height transaction failed");
    progress.fraction=1;
    progress.message="Height stroke committed";
    return true;
}
} // namespace compute::svo
