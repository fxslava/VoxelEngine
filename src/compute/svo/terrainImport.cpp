#include "core/assetInput.h"
#include "compute/svo/terrainAuthoring.h"
#include <cstring>
#include <fstream>
#include <limits>
#include <set>

namespace compute::svo {
namespace {
using Tx = TerrainStore::Transaction;
using Tile = std::array<float, 1024>;
using XZ = std::pair<int32_t,int32_t>;

int32_t parent(int32_t v) { return v/2 - (v%2 < 0); }

bool writeTile(Tx& tx, const VoxelEditGrid& grid, TerrainPage& page,
               float lo = FLT_MAX, float hi = -FLT_MAX) {
    auto& d = page.desc;
    if (page.bytes.size()!=sizeof(Tile) || d.kind!=TerrainKind::Height || d.key.lod>10 ||
        !std::isfinite(d.bottom) || !(grid.pitch>0)) return false;
    bool valid = false;
    for (size_t i=0; i<page.bytes.size(); i+=4) {
        float h;
        std::memcpy(&h,page.bytes.data()+i,4);
        if (h==TerrainHole) continue;
        if (!std::isfinite(h)) return false;
        valid = true;
        lo = std::min(lo,h);
        hi = std::max(hi,h);
    }
    if (!valid) return tx.erase(d);
    // Keep the entire density transition at the top. An internal Y boundary is
    // never a clip plane. Coarse bounds also include the extrema of all children.
    const double step = std::ldexp(double(grid.pitch),int(d.key.lod));
    double first = std::floor((double(d.bottom)-grid.originY)/(32*step));
    double last = std::floor((double(hi)-grid.originY+2*step)/(32*step));
    if (!(first>=INT32_MIN && first<=INT32_MAX && last<=INT32_MAX)) return false;
    d.key.y = int32_t(first);
    d.lastY = int32_t(std::max(first,last));
    d.minimum = lo;
    d.maximum = hi;
    return tx.put(page);
}

bool boxFilter(Tx& tx, const VoxelEditGrid& grid, uint64_t layer, VoxelChunkKey key) {
    TerrainPage out, child;
    auto& d = out.desc;
    d.key=key;
    d.layer=layer;
    Tile tile, src;
    tile.fill(TerrainHole);
    float lo=FLT_MAX, hi=-FLT_MAX;
    for (int z=0; z<2; ++z) for (int x=0; x<2; ++x) {
        VoxelChunkKey k{key.lod-1,2*key.x+x,0,2*key.z+z};
        auto read=tx.lookup(layer,TerrainKind::Height,k,child);
        if (read==VoxelRead::Missing) { d.partial=true; continue; }
        if (read!=VoxelRead::Ready || child.bytes.size()!=sizeof(src)) return false;
        if (hi!=-FLT_MAX && (child.desc.op!=d.op || child.desc.order!=d.order ||
                            child.desc.bottom!=d.bottom)) return false;
        d.partial |= child.desc.partial;
        d.order=child.desc.order;
        d.bottom=child.desc.bottom;
        d.op=child.desc.op;
        lo=std::min(lo,child.desc.minimum);
        hi=std::max(hi,child.desc.maximum);
        std::memcpy(src.data(),child.bytes.data(),sizeof(src));
        for (int j=0; j<16; ++j) for (int i=0; i<16; ++i) {
            double sum=0;
            unsigned n=0;
            for (int offset : {0,1,32,33}) {
                float v=src[j*64+i*2+offset];
                if (v!=TerrainHole) { sum+=v; ++n; }
            }
            if (n) tile[(j+16*z)*32+i+16*x]=float(sum/n);
        }
    }
    out.bytes.resize(sizeof(tile));
    std::memcpy(out.bytes.data(),tile.data(),sizeof(tile));
    return writeTile(tx,grid,out,lo,hi);
}

// Fixed-size blocks keep transposed and reversed lookup bounded as well.
// Prime slot count avoids repeated conflicts on power-of-two source strides.
class Raw {
    static constexpr size_t block=16384, slots=257;
    static constexpr uint64_t none=UINT64_MAX;
    const TerrainImport& options;
    std::ifstream input;
    std::vector<uint8_t> window;
    std::array<uint64_t,slots> tags{};
    uint64_t length=0;
    unsigned stride;
    const uint8_t* get(uint64_t byte) {
        const auto id=byte/block;
        auto& tag=tags[id%slots];
        auto* p=window.data()+(id%slots)*block;
        if (tag!=id) {
            tag=none;
            if (!input.seekg(std::streamoff(id*block)) ||
                !input.read(reinterpret_cast<char*>(p),std::streamsize(std::min<uint64_t>(block,length-id*block))))
                return nullptr;
            tag=id;
        }
        return p+byte%block;
    }
    float decode(const uint8_t* p) const {
        if (stride==2) {
            unsigned v=options.bigEndian ? p[0]*256u+p[1] : p[1]*256u+p[0];
            return float(v)/65535.f;
        }
        uint32_t bits;
        std::memcpy(&bits,p,4);
        if (options.bigEndian) bits=(bits>>24)|((bits>>8)&0xff00)|((bits<<8)&0xff0000)|(bits<<24);
        float f;
        std::memcpy(&f,&bits,4);
        return f;
    }
    double at(uint32_t x, uint32_t y) {
        const auto* p=get((uint64_t(y)*options.width+x)*stride);
        return p ? decode(p) : std::numeric_limits<double>::quiet_NaN();
    }
public:
    explicit Raw(const TerrainImport& o) : options(o), stride(o.unsigned16?2:4) { tags.fill(none); }
    bool validate(TerrainProgress& progress) {
        const uint64_t samples=uint64_t(options.width)*options.height;
        if (!samples || samples>uint64_t(INT64_MAX)/stride) return false;
        length=samples*stride;
        input.open(core::assetInput(options.path),std::ios::binary|std::ios::ate);
        if (!input || input.tellg()!=std::streamoff(length)) return false;
        window.resize(slots*block);
        progress.scratchPeak+=window.size()+sizeof(tags);
        for (uint64_t pos=0; pos<length; pos+=block) {
            if (progress.cancel.load()) return false;
            const auto* p=get(pos);
            if (!p) return false;
            auto n=std::min<uint64_t>(block,length-pos);
            for (size_t i=0; i<n; i+=stride) {
                const float f=decode(p+i);
                if (!std::isfinite(f) || f==TerrainHole) return false;
                progress.minimum=std::min(progress.minimum,f);
                progress.maximum=std::max(progress.maximum,f);
            }
            progress.fraction=.15f*float(double(pos+n)/double(length));
        }
        return true;
    }
    float sample(double u,double v) {
        if (options.flipX) u=1-u;
        if (options.flipZ) v=1-v;
        if (options.transpose) std::swap(u,v);
        auto map=[&](double t,uint32_t n) {
            return std::clamp(options.centers ? t*n-.5 : t*(n-1),0.,double(n-1));
        };
        const double x=map(u,options.width), z=map(v,options.height);
        double value;
        if (options.nearest) value=at(uint32_t(x+.5),uint32_t(z+.5));
        else {
            const uint32_t i=uint32_t(x),j=uint32_t(z);
            const uint32_t k=std::min(i+1,options.width-1),l=std::min(j+1,options.height-1);
            const double a=x-i,b=z-j;
            value=(1-b)*((1-a)*at(i,j)+a*at(k,j))+b*((1-a)*at(i,l)+a*at(k,l));
        }
        return float(value*options.scale+options.offset);
    }
};
} // namespace

bool putHeightTile(Tx& tx,const VoxelEditGrid& grid,TerrainPage& page) {
    return writeTile(tx,grid,page);
}

bool filterHeightAncestors(Tx& tx,const VoxelEditGrid& grid,uint64_t layer,
                           const std::vector<VoxelChunkKey>& dirty,TerrainProgress& progress) {
    std::set<XZ> pending;
    for (auto k:dirty) {
        if (k.lod) return false;
        pending.emplace(parent(k.x),parent(k.z));
    }
    for (unsigned lod=1; lod<=10; ++lod) {
        std::set<XZ> next;
        for (auto [x,z]:pending) {
            if (progress.cancel.load() || !boxFilter(tx,grid,layer,{lod,x,0,z})) return false;
            ++progress.ancestors;
            next.emplace(parent(x),parent(z));
        }
        pending.swap(next);
    }
    return true;
}

bool importTerrain(TerrainStore& store,const TerrainImport& o,TerrainProgress& progress,
                   TerrainProjection projection) {
    auto fail=[&](const char* reason) {
        progress.message=progress.cancel.load() ? "Cancelled" : reason;
        return false;
    };
    progress.finePages=progress.ancestors=0;
    progress.minimum=FLT_MAX;
    progress.maximum=-FLT_MAX;
    progress.scratchPeak=4*sizeof(Tile);
    progress.fraction=0;
    auto generation=store.generation();
    const auto g=store.grid();
    if (!o.layer || !(g.pitch>0) || !(o.extentX>0) || !(o.extentZ>0) ||
        !std::isfinite(o.x+o.extentX) || !std::isfinite(o.z+o.extentZ) ||
        !std::isfinite(o.bottom) || !std::isfinite(o.scale) || !std::isfinite(o.offset) ||
        o.op>TerrainOp::Intersect || progress.cancel.load()) return fail("Invalid placement, operation or grid");
    auto range=[&](double start,double extent,double origin,uint32_t pages,int64_t& a,int64_t& b) {
        const double lo=std::max(0.,std::ceil((start-origin)/g.pitch));
        const double hi=std::min(double(pages)*32-1,std::floor((start+extent-origin)/g.pitch));
        if (!(lo<=hi && hi<=32.*INT32_MAX)) return false;
        a=int64_t(lo); b=int64_t(hi);
        return true;
    };
    int64_t x0,x1,z0,z1;
    if (!range(o.x,o.extentX,g.originX,g.x,x0,x1) || !range(o.z,o.extentZ,g.originZ,g.z,z0,z1))
        return fail("Placement has no samples inside this grid");
    Raw raw(o);
    if (!projection && !raw.validate(progress))
        return fail("Invalid raw length, non-finite value or file read failure");
    auto tx=store.begin(generation);
    if (!tx || !tx->eraseLayer(o.layer)) return fail("Layer changed, busy, or unavailable");
    int32_t ax=int32_t(x0/32), bx=int32_t(x1/32), az=int32_t(z0/32), bz=int32_t(z1/32);
    const auto count=double(bx-ax+1)*(bz-az+1);
    uint64_t done=0;
    // Iterate in source order even for axis swaps. A worker only holds one output tile.
    for (int outer=o.transpose?ax:az; outer<=(o.transpose?bx:bz); ++outer)
        for (int inner=o.transpose?az:ax; inner<=(o.transpose?bz:bx); ++inner) {
            const int x=o.transpose?outer:inner,z=o.transpose?inner:outer;
            Tile tile;
            tile.fill(TerrainHole);
            bool any=false;
            for (int j=0; j<32; ++j) {
                if (progress.cancel.load()) return fail("Cancelled");
                const int64_t gz=int64_t(z)*32+j;
                if (gz<z0 || gz>z1) continue;
                for (int i=0; i<32; ++i) {
                    const int64_t gx=int64_t(x)*32+i;
                    if (gx<x0 || gx>x1) continue;
                    const double wx=g.originX+double(gx)*g.pitch,wz=g.originZ+double(gz)*g.pitch;
                    float h=TerrainHole;
                    if (projection) {
                        if (!projection(float(wx),float(wz),h)) return fail("Projection failed");
                        if (h==TerrainHole) continue;
                        progress.minimum=std::min(progress.minimum,h);
                        progress.maximum=std::max(progress.maximum,h);
                    } else h=raw.sample((wx-o.x)/o.extentX,(wz-o.z)/o.extentZ);
                    if (!std::isfinite(h) || h==TerrainHole) return fail("Mapped sample outside float range");
                    tile[j*32+i]=h;
                    any=true;
                }
            }
            if (any) {
                TerrainPage page;
                page.desc.layer=o.layer;
                page.desc.key={0,x,0,z};
                page.desc.bottom=o.bottom;
                page.desc.order=o.order;
                page.desc.op=o.op;
                page.bytes.resize(sizeof(tile));
                std::memcpy(page.bytes.data(),tile.data(),sizeof(tile));
                if (!putHeightTile(*tx,g,page)) return fail("Height tile rejected by store");
                ++progress.finePages;
            }
            progress.fraction=.15f+.60f*float(double(++done)/count);
        }
    if (!progress.finePages) return fail("Projection contains no surface");
    // Rectangular import needs no per-tile dirty vector, even on a very large landscape.
    for (unsigned lod=1; lod<=10; ++lod) {
        ax/=2; bx/=2; az/=2; bz/=2;
        for (int z=az; z<=bz; ++z) for (int x=ax; x<=bx; ++x) {
            if (progress.cancel.load() || !boxFilter(*tx,g,o.layer,{lod,x,0,z}))
                return fail("Could not filter height ancestors");
            ++progress.ancestors;
            progress.fraction=1.f-std::max(.01f,.25f-.70f*float(double(progress.ancestors)/count));
        }
    }
    if (progress.cancel.load() || !tx->commit()) return fail("Terrain transaction failed");
    progress.fraction=1;
    progress.message="Published";
    return true;
}

bool projectTerrain(TerrainStore& store, const TerrainImport& options, TerrainProgress& progress,
                    const TerrainSampler& sample) {
    if (!sample) return false;
    const auto g=store.grid();
    int lastX=-1,lastZ=-1;
    Tile heights{};
    std::array<uint8_t,1024> above{};
    std::array<uint8_t,32768> brick{};
    // The importer walks one tile at a time. A column here is only private scratch
    // for an explicit projection. Each output tile keeps its own spatial support.
    auto project=[&](float x,float z,float& h) {
        const int ix=int(std::lround((x-g.originX)/g.pitch));
        const int iz=int(std::lround((z-g.originZ)/g.pitch));
        if (ix<0 || iz<0 || unsigned(ix)>=g.x*32 || unsigned(iz)>=g.z*32) return false;
        if(ix/32!=lastX || iz/32!=lastZ) {
            lastX=ix/32; lastZ=iz/32;
            heights.fill(TerrainHole);
            above.fill(0);
            unsigned missing=1024;
            for(int y=int(g.y)-1;y>=0 && missing;--y) {
                if(progress.cancel || !sample({0,lastX,y,lastZ},brick.data())) return false;
                for(int j=31;j>=0;--j) for(int i=0;i<1024;++i) {
                    if(heights[i]!=TerrainHole) continue;
                    int d=brick[i+j*1024];
                    if(d>=128) {
                        heights[i]=g.originY+(32*y+j+(d-127.5f)/(d-above[i]))*g.pitch;
                        --missing;
                    }
                    above[i]=uint8_t(d);
                }
            }
        }
        h=heights[ix%32+32*(iz%32)];
        return true;
    };
    bool ok=importTerrain(store,options,progress,project);
    progress.scratchPeak+=sizeof(heights)+sizeof(above)+sizeof(brick);
    return ok;
}
} // namespace compute::svo
