#pragma once
#include "core/fields.h"
#include "core/voxelMasks.h"
#include "material/proceduralAssets.h"
#include <cmath>
#include <map>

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
    // Publish only complete snapshots. Never overwrite a user mask.
    Id publish(core::fields::Library& db) {
        if(pages.empty()) return 0;
        const auto stem=desc.name;
        const auto all=db.list();
        for(int i=2;std::any_of(all.begin(),all.end(),[&](auto& d){return d.name==desc.name;});++i)
            desc.name=stem+" "+std::to_string(i);
        std::vector<core::fields::Write> writes;
        writes.reserve(pages.size());
        for(auto& [k,p]:pages) writes.push_back({k,p});
        const Id id=db.create(desc);
        if(!id) return 0;
        if(!db.apply(id,writes)) { db.remove(id); return 0; }
        return id;
    }
};

// The stock Mountain fixture already contains an immutable exterior height
// source. Resample once at L0 and paint two independent volumetric masks.
// This deliberately never projects a height map during page generation.
inline bool seedMountainSurface(Stack& stack,core::fields::Library& fields,const core::masks::Store& source) {
    const auto h=source.header();
    if(!stack.surfaces.empty() || !h.surface || !h.count || !(h.pitch>0)) return false;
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
    const float step=.25f*h.pitch;
    const SurfaceBand::Point origin{h.origin[0]+(x0+.5f)*h.pitch,h.origin[1],h.origin[2]+(z0+.5f)*h.pitch};
    SurfaceBand soil(origin,step,"Surface / soil"),rock(origin,step,"Surface / rock");
    for(int i=0;i<(side-1)*4;++i) for(int j=0;j<(side-1)*4;++j) {
        const int x=i/4,z=j/4;
        if(!has[x][z] || !has[x+1][z] || !has[x][z+1] || !has[x+1][z+1]) continue;
        float u=((i&3)+.5f)*.25f,v=((j&3)+.5f)*.25f;
        float a=heights[x][z],b=heights[x+1][z],c=heights[x][z+1],d=heights[x+1][z+1];
        const float y=(a+(b-a)*u)*(1-v)+(c+(d-c)*u)*v;
        const float dx=((b-a)*(1-v)+(d-c)*v)/h.pitch,dz=((c-a)*(1-u)+(d-b)*u)/h.pitch;
        const float ny=1/std::sqrt(1+dx*dx+dz*dz);
        SurfaceBand::Point normal{-dx*ny,ny,-dz*ny};
        float wx=origin[0]+(i+.5f)*step-cx,wz=origin[2]+(j+.5f)*step-cz;
        const float edge=std::clamp((36.f-std::sqrt(wx*wx+wz*wz))*.25f,0.f,1.f);
        float split=.45f+2.5f*(.92f-ny)+.48f*std::sin(.6f*wx+.4f*wz)+.31f*std::sin(1.37f*wz-.16f*wx);
        split=std::clamp(split,0.f,1.f);
        const int center=int(std::floor((y-origin[1])/step));
        for(int k=center-3;k<=center+3;++k) {
            float w=edge*std::clamp((1.3f-std::abs(origin[1]+(k+.5f)*step-y))/step,0.f,1.f);
            soil.set(i,k,j,w*(1-split),normal);
            rock.set(i,k,j,w*split,normal);
        }
    }
    const auto first=soil.publish(fields);
    if(!first) return false;
    const auto second=rock.publish(fields);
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
