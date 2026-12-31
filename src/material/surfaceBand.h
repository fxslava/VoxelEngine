#pragma once
#include "core/fields.h"
#include "core/voxelMasks.h"
#include "material/proceduralAssets.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <fstream>

namespace isolith::materials {
// The mask is a snapshot in world metres. Its normal is kept independently
// of the brush's coverage channel and never re-derived after an excavation.
struct SurfaceBand {
    using Point=core::fields::Point;
    using Key=core::fields::Key;
    core::fields::Desc desc;
    std::map<Key,core::fields::Page> pages;
    SurfaceBand(Point origin,float pitch,std::string label) {
        desc.origin=origin;
        desc.resolution=pitch;
        desc.name=std::move(label);
        desc.description="Surface band. Paint R for coverage. GBA records the original outward normal.";
        desc.role=core::fields::Role::Weights;
        desc.format=core::fields::Format::RGBA8;
        desc.fallback={0,.5f,1,.5f};
    }
    void set(int x,int y,int z,float weight,Point n) {
        if(weight<=0) return;
        auto [it,fresh]=pages.try_emplace(Key{x>>2,y>>2,z>>2});
        if(fresh) it->second.fill(desc.fallback);
        auto& v=it->second[(x&3)+4*(z&3)+16*(y&3)];
        if(weight<=v[0]) return;
        v[0]=std::min(1.f,weight);
        for(int i=0;i<3;++i) v[i+1]=std::clamp(.5f+.5f*n[i],0.f,1.f);
    }
    void uniqueName(core::fields::Library& db) {
        const auto stem=desc.name;
        const auto all=db.list();
        for(int i=2;std::any_of(all.begin(),all.end(),[&](auto& d){return d.name==desc.name;});++i)
            desc.name=stem+" "+std::to_string(i);
    }
    // Publish only complete snapshots. Never overwrite a user mask.
    Id publish(core::fields::Library& db) {
        if(pages.empty()) return 0;
        uniqueName(db);
        std::vector<core::fields::Write> writes;
        writes.reserve(pages.size());
        for(auto& [k,p]:pages) writes.push_back({k,p});
        const Id id=db.create(desc);
        if(!id) return 0;
        if(!db.apply(id,writes)) { db.remove(id); return 0; }
        return id;
    }
};

// Comparison B materializes exactly the same finite band as C and D. Build
// complete XZ tiles in bounded batches. Every explicit 4^3 brick belongs to
// one tile, so no later batch can overwrite a partially populated brick.
inline Id expandMountainBand(core::fields::Library& db,core::fields::Desc desc,
                             const core::fields::HeightField& source) {
    namespace vf=core::fields;
    constexpr unsigned limit=131072;
    desc.diskPages=limit;
    const auto id=db.create(desc);
    if(!id) return 0;
    std::vector<vf::Write> writes;
    unsigned count=0;
    auto flush=[&] {
        if(writes.empty()) return true;
        if(!db.apply(id,writes)) return false;
        writes.clear();
        return true;
    };
    for(const auto& [key,tile]:source.tiles) {
        std::map<vf::Key,vf::Page> pages;
        for(int i=0;i<256;++i) {
            const float h=tile.heights[i];
            if(h==vf::HeightTile::hole) continue;
            const double center=(double(h)-desc.origin[1])/desc.pitch()-.5;
            if(!std::isfinite(center) || std::abs(center)>1.e8) { db.remove(id); return 0; }
            const int lo=int(std::floor(center-source.below/desc.pitch()));
            const int hi=int(std::ceil(center+source.above/desc.pitch()));
            const int x=16*key.x+(i&15), z=16*key.z+(i>>4);
            for(int y=lo;y<=hi;++y) {
                const auto value=source.cell(desc,x,y,z);
                if(value==desc.fallback) continue;
                auto [it,fresh]=pages.try_emplace(vf::Key{x>>2,y>>2,z>>2});
                if(fresh) {
                    if(++count>limit) { db.remove(id); return 0; }
                    it->second.fill(desc.fallback);
                }
                it->second[(x&3)+4*(z&3)+16*(y&3)]=value;
            }
        }
        for(const auto& [k,page]:pages) writes.push_back({k,page});
        if(writes.size()>=2048 && !flush()) { db.remove(id); return 0; }
    }
    if(!count || !flush()) { db.remove(id); return 0; }
    return id;
}

// Freeze the Mountain exterior once. C and D retain only XZ samples until a
// user edits a 3D brick. A keeps the original coarse volume for comparison.
inline bool loadExterior(Stack& stack,core::fields::Library& db,const char* file) {
    namespace vf=core::fields;
    auto grid=std::make_shared<vf::BandGrid>();
    grid->cells=4096;
    grid->y0=-50;
    grid->range=300;
    std::ifstream in(std::filesystem::path(file),std::ios::binary);
    if(!in) return false;
    grid->blocks.resize(grid->stride()*grid->stride());
    std::vector<uint32_t> row(grid->cells+1);
    for(unsigned z=0;z<=grid->cells;z++) {
        if(!in.read(reinterpret_cast<char*>(row.data()),row.size()*4)) return false;
        for(unsigned x=0;x<=grid->cells;x++) grid->at(x,z)=row[x];
    }
    if(in.peek()!=std::char_traits<char>::eof()) return false;
    auto layer=[&](bool secondary) {
        SurfaceBand band({-1000,-50,-1000},2000.f/16384,secondary?"Surface / secondary":"Surface / primary");
        band.uniqueName(db);
        vf::HeightField base;
        base.grid=grid;
        base.secondary=secondary;
        base.below=base.above=1.3f;
        base.feather=band.desc.pitch();
        return db.createHeightfield(band.desc,std::move(base));
    };
    const auto primary=layer(false);
    if(!primary) return false;
    const auto secondary=layer(true);
    if(!secondary) { db.remove(primary); return false; }
    for(unsigned i=0;i<2;i++) {
        Assignment r{newId(),i?"Mountain secondary":"Mountain primary",0,i?secondary:primary};
        r.surfaceInput=i;
        r.surfaceNormals=true;
        stack.surfaces.push_back(r);
    }
    return true;
}

inline bool seedMountainSurface(Stack& stack,core::fields::Library& fields,const core::masks::Store& source) {
    const auto h=source.header();
    if(!stack.surfaces.empty() || !h.surface || !h.count || !(h.pitch>0)) return false;
    if(const char* file=std::getenv("ISOLITH_FULL_MOUNTAIN"))
        return loadExterior(stack,fields,file);
    const char* mode=std::getenv("ISOLITH_FIELD_CASE");
    // With spatial selection the family map provides the initial preference.
    // Both editable biases begin neutral, retaining the finite exterior band.
    const bool spatial=std::getenv("ISOLITH_SPATIAL_PAIRS")!=nullptr;
    const bool coarse=mode && std::string(mode)=="A";
    const bool dense=mode && std::string(mode)=="B";
    const int subdivision=coarse?4:16;
    const float step=h.pitch/subdivision;
    if(!(step>=.0625f)) return false; // bound explicit band depth on unexpected source grids
    constexpr float cx=-105.47f,cz=19.53f;
    constexpr int half=20,side=2*half+2;
    const int x0=int(std::floor((cx-h.origin[0])/h.pitch))-half;
    const int z0=int(std::floor((cz-h.origin[2])/h.pitch))-half;
    float heights[side][side]{};
    bool has[side][side]{};
    for(const auto& entry:source.index()) {
        auto k=entry.key;
        const int x=4*k.x-x0,z=4*k.z-z0;
        if(k.group || x<=-4 || x>=side || z<=-4 || z>=side) continue;
        core::masks::Page page;
        if(!source.read(k,page)) return false;
        for(unsigned i=0;i<64;i++) if(page.support&(uint64_t(1)<<i)) {
            const int ix=x+int(i&3),iz=z+int((i>>2)&3);
            if(unsigned(ix)>=side || unsigned(iz)>=side) continue;
            heights[ix][iz]=h.origin[1]+h.pitch*(4*k.y+page.height[i&15]/1024.f);
            has[ix][iz]=true;
        }
    }
    const SurfaceBand::Point origin{h.origin[0]+(x0+.5f)*h.pitch,h.origin[1],h.origin[2]+(z0+.5f)*h.pitch};
    SurfaceBand soil(origin,step,"Surface / soil"),rock(origin,step,"Surface / rock");
    core::fields::HeightField ground,stone;
    for(auto* field:{&ground,&stone}) {
        field->below=field->above=1.3f;
        field->feather=step;
    }
    auto freeze=[](auto& field,int i,int j,float y,float weight,const auto& normal) {
        auto quantize=[](float v){ return uint8_t(255.f*std::clamp(v,0.f,1.f)+.5f); };
        const auto coverage=quantize(weight);
        // Retain zero-weight columns so Surface paint can add another finish.
        auto& tile=field.tiles.try_emplace(core::fields::Key{i>>4,0,j>>4},4).first->second;
        const int index=(i&15)+16*(j&15);
        tile.heights[index]=y;
        tile.values[4*index]=coverage;
        for(int c=0;c<3;c++) tile.values[4*index+1+c]=quantize(.5f+.5f*normal[c]);
    };
    for(int i=0;i<(side-1)*subdivision;++i) for(int j=0;j<(side-1)*subdivision;++j) {
        const int x=i/subdivision,z=j/subdivision;
        if(!has[x][z] || !has[x+1][z] || !has[x][z+1] || !has[x+1][z+1]) continue;
        float u=(i%subdivision+.5f)/subdivision,v=(j%subdivision+.5f)/subdivision;
        float a=heights[x][z],b=heights[x+1][z],c=heights[x][z+1],d=heights[x+1][z+1];
        const float y=(a+(b-a)*u)*(1-v)+(c+(d-c)*u)*v;
        const float dx=((b-a)*(1-v)+(d-c)*v)/h.pitch,dz=((c-a)*(1-u)+(d-b)*u)/h.pitch;
        const float ny=1/std::sqrt(1+dx*dx+dz*dz);
        SurfaceBand::Point normal{-dx*ny,ny,-dz*ny};
        float wx=origin[0]+(i+.5f)*step-cx,wz=origin[2]+(j+.5f)*step-cz;
        const float edge=std::clamp((36.f-std::sqrt(wx*wx+wz*wz))*.25f,0.f,1.f);
        float split=.45f+2.5f*(.92f-ny)+.48f*std::sin(.6f*wx+.4f*wz)+.31f*std::sin(1.37f*wz-.16f*wx);
        split=spatial ? .5f : std::clamp(split,0.f,1.f);
        if(!coarse) {
            if(edge<=0) continue;
            freeze(ground,i,j,y,edge*(1-split),normal);
            freeze(stone,i,j,y,edge*split,normal);
            continue;
        }
        const int center=int(std::floor((y-origin[1])/step));
        for(int k=center-3;k<=center+3;++k) {
            float w=edge*std::clamp((1.3f-std::abs(origin[1]+(k+.5f)*step-y))/step,0.f,1.f);
            soil.set(i,k,j,w*(1-split),normal);
            rock.set(i,k,j,w*split,normal);
        }
    }
    auto publish=[&](SurfaceBand& band,core::fields::HeightField& sourceBand) -> Id {
        if(coarse) return band.publish(fields);
        if(sourceBand.tiles.empty()) return 0;
        band.uniqueName(fields);
        if(dense) return expandMountainBand(fields,band.desc,sourceBand);
        return fields.createHeightfield(band.desc,std::move(sourceBand));
    };
    const auto first=publish(soil,ground);
    if(!first) return false;
    const auto second=publish(rock,stone);
    if(!second) { fields.remove(first); return false; }
    for(unsigned i=0;i<2;++i) {
        Assignment row{newId(),i?"Triplanar rock":"Triplanar soil",0,i?second:first};
        row.surfaceInput=i;
        row.surfaceNormals=true;
        stack.surfaces.push_back(row);
    }
    return true;
}
}
