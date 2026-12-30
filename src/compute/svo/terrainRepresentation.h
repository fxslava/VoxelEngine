#pragma once

#include "compute/svo/terrainAuthoring.h"
#include <cstring>
#include <map>
#include <bitset>
#include <tuple>

namespace compute::svo::representation {
using Tile = std::array<float,1024>;
using Kind = ChunkRepresentation;
using Cell = std::array<int,3>;
using DirtyColumns = std::map<Cell,std::bitset<1024>>;
using Dirty = std::map<uint64_t,DirtyColumns>;
constexpr size_t count = VoxelDataProvider::pageBytes;

// A conversion owns one height base and one sparse override. Never flatten
// another layer, a live expression, a hidden source or an unavailable page.
struct Column {
    ChunkDiagnostic diagnostic;
    Tile original{};
    Tile surface{};
    std::map<int,TerrainPage> bricks;

    void corners(float fallback) {
        size_t corner=0;
        for(int i:{0,31,1023,992})
            diagnostic.heights[corner++]=surface[i]==TerrainHole ? fallback : surface[i];
    }

    bool resolve(const VoxelEditGrid& grid,float bottom) {
        // Check a complete vertical column on both sides of each 32-sample
        // boundary. Untouched runs are the known single-valued height base.
        for(int i=0;i<1024;++i) {
            int low=INT32_MAX,high=INT32_MIN;
            for(const auto& [cy,page]:bricks) {
                for(int y=0;y<32;++y) if(page.bytes[count+i+1024*y]) {
                    low=std::min(low,32*cy+y);
                    high=std::max(high,32*cy+y);
                }
            }
            if(low>high) continue;
            const auto base=original[i];
            if(base==TerrainHole || base<bottom) return false;
            const double level=(double(base)-grid.originY)/grid.pitch;
            if(level<0 || level>double(grid.y)*32 || level>INT32_MAX-8) return false;
            low=std::min(low,int(level)-3);
            high=std::max(high,int(level)+3);
            if(int64_t(high)-low>1024) return false; // excessive vertical support
            uint8_t prior=255;
            bool crossed=false;
            float h=base;
            for(int y=low-1;y<=high+1;++y) {
                const auto world=grid.originY+float(y)*grid.pitch;
                auto value=terrainHeight(base,world,grid.pitch);
                const auto it=bricks.find(y>=0 ? y/32 : -1);
                const size_t j=i+1024*(y&31);
                if(it!=bricks.end() && it->second.bytes[count+j]) {
                    if(world<bottom) return false;
                    value=it->second.bytes[j];
                }
                // A second solid interval is a cave, roof or floating shelf.
                // A density reversal is also unsafe for interpolation between
                // adjacent columns, even if neither column alone crosses twice.
                if(value>prior) return false;
                if(prior>127 && value<=127) {
                    const float t=float(prior-127)/float(prior-value);
                    h=grid.originY+(float(y-1)+t)*grid.pitch;
                    if(h<bottom || !std::isfinite(h)) return false;
                    crossed=true;
                }
                prior=value;
            }
            if(!crossed) return false;
            surface[i]=h;
        }
        return true;
    }

    template<class Reader>
    Kind inspect(TerrainStore& store,Reader& reader,uint64_t height,int x,int z,bool external,
                 TerrainPage* destination=nullptr) {
        diagnostic={x,z};
        bricks.clear();
        const auto grid=store.grid();
        const auto pages=store.columnLayers(x,z);
        const TerrainDesc* base=nullptr;
        uint64_t voxel=0;
        bool conflict=external;
        for(const auto& d:pages) {
            if(d.kind==TerrainKind::Height) {
                if(base || (height && height!=d.layer) || d.op!=TerrainOp::Union) conflict=true;
                base=&d;
                diagnostic.heights.fill(d.maximum);
            } else {
                if((voxel && d.layer!=voxel) || d.op!=TerrainOp::Masked ||
                    d.key.y<0 || d.key.y>=INT32_MAX/32-2) conflict=true;
                voxel=d.layer;
            }
        }
        if(!base) {
            if(!voxel) return diagnostic.kind;
            diagnostic.heights.fill(grid.originY+(32.f*pages.front().key.y+16.f)*grid.pitch);
            return diagnostic.kind=Kind::Voxel;
        }
        diagnostic.kind=Kind::Protected;
        if(conflict || store.layerSettings(base->layer).locked ||
           (voxel && store.layerSettings(voxel).locked)) return diagnostic.kind;
        TerrainPage scratch;
        auto& tile=destination ? *destination : scratch;
        if(reader.lookup(base->layer,TerrainKind::Height,base->key,tile)!=VoxelRead::Ready ||
           tile.bytes.size()!=sizeof(Tile)) return diagnostic.kind;
        std::memcpy(original.data(),tile.bytes.data(),sizeof(Tile));
        surface=original;
        corners(base->maximum);
        if(!voxel) return diagnostic.kind=Kind::Height;
        for(const auto& d:pages) if(d.layer==voxel) {
            if(std::tie(d.order,d.layer)<=std::tie(base->order,base->layer) || bricks.size()>=32)
                return diagnostic.kind;
            TerrainPage page;
            auto status=reader.lookup(voxel,TerrainKind::Voxel,d.key,page);
            if(status==VoxelRead::Missing) continue; // consumed earlier in this batch
            if(status!=VoxelRead::Ready || page.bytes.size()!=2*count) return diagnostic.kind;
            bricks.emplace(d.key.y,std::move(page));
        }
        if(bricks.empty()) return diagnostic.kind=Kind::Height;
        if(!resolve(grid,base->bottom)) return diagnostic.kind;
        corners(base->maximum);
        return diagnostic.kind=Kind::Convertible;
    }

    // Only migrate changed XZ samples. Preserve the previous authored height
    // and density overrides everywhere else, including the rest of the tile.
    bool migrate(TerrainStore::Transaction& tx,TerrainPage& tile,Dirty& dirty) {
        Tile edited;
        std::memcpy(edited.data(),tile.bytes.data(),sizeof(Tile));
        for(auto& [y,brick]:bricks) {
            bool changed=false;
            for(size_t i=0;i<count;++i) if(brick.bytes[count+i] && edited[i%1024]!=surface[i%1024]) {
                brick.bytes[count+i]=0;
                dirty[brick.desc.layer][{diagnostic.x,y,diagnostic.z}].set(i%1024);
                changed=true;
            }
            if(!changed) continue;
            const bool any=std::any_of(brick.bytes.begin()+count,brick.bytes.end(),[](auto mask){return mask!=0;});
            if(!(any ? tx.put(brick) : tx.erase(brick.desc))) return false;
            diagnostic.kind=Kind::Converted;
        }
        for(int i=0;i<1024;++i) if(edited[i]==surface[i]) edited[i]=original[i];
        std::memcpy(tile.bytes.data(),edited.data(),sizeof(Tile));
        return true;
    }
};

// Revisit only octants whose fine masks shrank. A coarse sample remains
// owned by a voxel layer if any of its eight children still has coverage.
// Height filtering has already regenerated the unmasked child contribution.
inline bool filter(TerrainStore::Transaction& tx,const VoxelEditGrid& grid,
                   uint64_t height,Dirty& dirty,TerrainProgress& progress) {
    for(auto& [id,cells]:dirty) for(unsigned lod=1;lod<=10 && !cells.empty();++lod) {
        DirtyColumns parents;
        for(const auto& [cell,columns]:cells) {
            auto& bits=parents[{cell[0]/2,cell[1]/2,cell[2]/2}];
            const int start=16*((cell[0]&1)+32*(cell[2]&1));
            for(int j=0;j<1024;++j)
                if(columns.test(j)) bits.set(start+(j%32)/2+(j/64)*32);
        }
        for(const auto& [p,columns]:parents) {
            if(progress.cancel) return false;
            TerrainPage out;
            auto status=tx.lookup(id,TerrainKind::Voxel,{lod,p[0],p[1],p[2]},out);
            if(status==VoxelRead::Missing) continue;
            if(status!=VoxelRead::Ready || out.desc.op!=TerrainOp::Masked) return false;
            for(int octant=0;octant<8;++octant) {
                Cell c{2*p[0]+(octant&1),2*p[1]+((octant>>1)&1),2*p[2]+((octant>>2)&1)};
                if(!cells.count(c)) continue;
                VoxelChunkKey k{lod-1,c[0],c[1],c[2]};
                TerrainPage child,tile;
                const auto state=tx.lookup(id,TerrainKind::Voxel,k,child);
                if(state!=VoxelRead::Missing && state!=VoxelRead::Ready) return false;
                if(tx.lookup(height,TerrainKind::Height,k,tile)!=VoxelRead::Ready) return false;
                Tile h;
                std::memcpy(h.data(),tile.bytes.data(),sizeof(h));
                const auto step=std::ldexp(grid.pitch,int(lod)-1);
                int start=16*((c[0]&1)+32*(c[2]&1)+1024*(c[1]&1));
                for(int y=0;y<16;++y) for(int z=0;z<16;++z) for(int x=0;x<16;++x) {
                    const auto i=x+32*z+1024*y;
                    if(!columns.test((start+i)%1024) || !out.bytes[count+start+i]) continue;
                    unsigned mask=0,sum=0;
                    if(state==VoxelRead::Ready) for(int offset:{0,1,32,33,1024,1025,1056,1057}) {
                        const int j=2*i+offset;
                        const float wy=grid.originY+float(c[1]*32+j/1024)*step;
                        if(child.bytes[count+j]) {
                            sum+=child.bytes[j];
                            mask=255;
                        } else if(h[j%1024]!=TerrainHole && wy>=tile.desc.bottom)
                            sum+=terrainHeight(h[j%1024],wy,step);
                    }
                    out.bytes[count+start+i]=uint8_t(mask);
                    out.bytes[start+i]=uint8_t((sum+4)/8);
                }
            }
            const bool any=std::any_of(out.bytes.begin()+count,out.bytes.end(),[](auto m){return m!=0;});
            if(!(any ? tx.put(out) : tx.erase(out.desc))) return false;
            ++progress.ancestors;
        }
        cells.swap(parents);
    }
    return true;
}
} // namespace compute::svo::representation
