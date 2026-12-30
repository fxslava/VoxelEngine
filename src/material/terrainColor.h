#pragma once
#include "material/proceduralAssets.h"
#include "core/fields.h"
#include "core/voxelMasks.h"
#include <cmath>

namespace isolith::materials {
using RGB=std::array<float,3>;

// Source colormap columns carry a real surface height. A cut samples that
// surface only inside the layer's finite attachment band.
struct SourceSurface {
    struct Pixel { uint32_t rgba=0; float height=0; };
    static_assert(sizeof(Pixel)==8);
    int x0=0,z0=0;
    uint32_t width=0,depth=0;
    float pitch=1,x=0,z=0;
    std::vector<Pixel> pixels;
    const char* error=nullptr;
    explicit SourceSurface(const core::masks::Store& store) {
        const auto h=store.header();
        if(!h.surface || !h.count || h.magic[2]!='C') return;
        auto first=store.index().front().key;
        int xmax=x0=first.x,zmax=z0=first.z;
        for(auto& row:store.index()) {
            x0=std::min(x0,row.key.x); z0=std::min(z0,row.key.z);
            xmax=std::max(xmax,row.key.x); zmax=std::max(zmax,row.key.z);
        }
        const int64_t w=(int64_t(xmax)-x0+1)*4,d=(int64_t(zmax)-z0+1)*4;
        if(w>16384 || d>16384 || w*d>8388608) {
            error="Source surface exceeds the 8M column or 16384 axis limit";
            return;
        }
        width=uint32_t(w); depth=uint32_t(d); pitch=h.pitch;
        x=h.origin[0]+4.f*x0*pitch; z=h.origin[2]+4.f*z0*pitch;
        pixels.resize(size_t(width)*depth);
        for(auto& row:store.index()) {
            core::masks::Page page;
            auto k=row.key;
            if(!store.read(k,page)) {
                error="Invalid surface color page";
                pixels.clear();
                return;
            }
            for(unsigned i=0;i<64;i++) if(page.support&(uint64_t(1)<<i)) {
                const auto ix=4*(k.x-x0)+(i&3),iz=4*(k.z-z0)+((i>>2)&3);
                auto& px=pixels[ix+iz*width];
                auto rgba=core::masks::unpackColor(page,h.codec!=0,i);
                if((rgba>>24)>(px.rgba>>24)) {
                    px.rgba=rgba;
                    px.height=h.origin[1]+pitch*(4.f*k.y+page.height[i&15]/1024.f);
                }
            }
        }
    }
};
struct Moments {
    double mass=0;
    std::array<double,3> sum{},square{};
    void add(const RGB& rgb,double w) {
        mass+=w;
        for(int j=0;j<3;j++) {
            sum[j]+=w*rgb[j]; square[j]+=w*rgb[j]*rgb[j];
        }
    }
    double mean(int j) const {return sum[j]/std::max(1.e-12,mass);}
    double sigma(int j) const {return std::sqrt(std::max(0.,square[j]/std::max(1.e-12,mass)-mean(j)*mean(j)));}
};
inline Moments mineralStats(const Asset& a) {
    Moments m;
    for(auto& component:a.palette) {
        double previous=0;
        forMinerals(component,[&](const RGB& rgb,double p) {m.add(rgb,p-previous); previous=p;});
    }
    return m;
}
inline Calibration match(const Asset& asset,const Moments& target,bool distribution) {
    Calibration t;
    if(target.mass<32) return t;
    auto source=mineralStats(asset);
    for(int j=0;j<3;j++) {
        if(distribution && source.sigma(j)>.001)
            t.gain[j]=float(std::clamp(target.sigma(j)/source.sigma(j),.25,4.));
        t.bias[j]=float(target.mean(j)-t.gain[j]*source.mean(j));
    }
    return t;
}
inline void resetCalibration(Stack& s) {
    s.baseCalibration={};
    for(auto& a:s.layers) a.calibration={};
}
inline unsigned calibrate(Stack& s,const SourceSurface& surface,const core::fields::Library& fields,bool distribution) {
    if(surface.error) return 0;
    std::vector<Moments> stats(s.layers.size()+1);
    std::vector<size_t> active;
    for(size_t i=0;i<s.layers.size() && active.size()<maxLayers;i++) {
        auto& a=s.layers[i];
        auto d=fields.get(a.field);
        if(a.enabled && a.weight>0 && d.id && d.visible && a.channel<unsigned(core::fields::channels(d.role)))
            active.push_back(i);
    }
    // A coprime stride avoids repeatedly sampling the same source column.
    size_t stride=1+surface.pixels.size()/32768;
    if(stride%2==0) ++stride;
    for(size_t i=0;i<surface.pixels.size();i+=stride) {
        auto px=surface.pixels[i];
        const float coverage=(px.rgba>>24)/255.f;
        if(!coverage) continue;
        RGB rgb{};
        for(int j=0;j<3;j++) rgb[j]=((px.rgba>>(8*j))&255)/255.f;
        core::fields::Point p{surface.x+(i%surface.width+.5f)*surface.pitch,px.height,
                              surface.z+(i/surface.width+.5f)*surface.pitch};
        float total=0;
        std::array<float,maxLayers> weights{};
        for(size_t k=0;k<active.size();k++) {
            const auto& a=s.layers[active[k]];
            const float m=fields.sample(a.field,p)[a.channel];
            total+=weights[k]=(a.invert?1-m:m)*a.weight;
        }
        for(size_t k=0;k<active.size();k++)
            stats[active[k]].add(rgb,coverage*weights[k]/std::max(1.f,total));
        stats.back().add(rgb,coverage*std::max(0.f,1-total));
    }
    unsigned updated=0;
    auto update=[&](Id id,const Moments& m,Calibration& t) {
        if(m.mass<32) return;
        t=match(*find(s,id),m,distribution);
        ++updated;
    };
    update(s.fallback,stats.back(),s.baseCalibration);
    for(size_t i:active) update(s.layers[i].asset,stats[i],s.layers[i].calibration);
    return updated;
}
}
