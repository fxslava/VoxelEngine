#pragma once
#include "editor/vegetationFootprint.h"
#include <atomic>

namespace editor::flora {
struct VistaRecipe {
    float reach=.36f, roughness=.58f;
    int colors=8;
    void validate() const {
        if(!(reach>=.01f && reach<=8 && roughness>=.04f && roughness<=1 &&
             (colors==4 || colors==8 || colors==16)))
            throw std::runtime_error("Invalid Vista acquisition recipe.");
    }
};

namespace vista {
using namespace isolith::vegetation;
constexpr uint32_t revision=1;
inline void checkpoint(const std::atomic<bool>* cancel) {
    if(cancel && cancel->load(std::memory_order_relaxed))
        throw std::runtime_error("Vista bake cancelled.");
}

// Unlit linear colors. A 5-bit histogram accelerates fitting, but each bin
// stores full-precision weighted sums, preserving the global covered mean.
using Color=std::array<float,4>;
struct Sum {
    double x=0,y=0,z=0,w=0;
    void add(const Color& p) {
        x+=double(p[0])*p[3]; y+=double(p[1])*p[3]; z+=double(p[2])*p[3]; w+=p[3];
    }
    Color mean() const { return {float(x/w),float(y/w),float(z/w),float(w)}; }
};
inline float distance2(const Color& a,const Color& b) {
    float r=a[0]-b[0],g=a[1]-b[1],b0=a[2]-b[2];
    return r*r+g*g+b0*b0;
}
inline std::vector<Color> palette(const Model& m,int capacity,const std::atomic<bool>* cancel=nullptr) {
    std::vector<Sum> bins(32768);
    Sum total;
    for(auto p:m.albedo) if(p>>24) {
        Color c{float(p&255)/255,float((p>>8)&255)/255,float((p>>16)&255)/255,float(p>>24)};
        bins[((p>>3)&31)|((p>>6)&992)|((p>>9)&31744)].add(c);
        total.add(c);
    }
    if(!total.w) return {};
    std::vector<Color> points,centers{total.mean()};
    for(auto& bin:bins) if(bin.w) points.push_back(bin.mean());
    // Farthest-first with tempered mass lets small, distinct flowers compete
    // with the body color. Lloyd passes use actual covered area throughout.
    std::vector<float> error(points.size(),4.f);
    while(int(centers.size())<capacity) {
        float best=0;
        size_t pick=0;
        for(size_t i=0;i<points.size();i++) {
            error[i]=std::min(error[i],distance2(points[i],centers.back()));
            float score=error[i]*std::sqrt(std::sqrt(points[i][3]));
            if(score>best) { best=score; pick=i; }
        }
        if(best<1.e-10f) break;
        centers.push_back(points[pick]);
    }
    for(int pass=0;pass<10;pass++) {
        checkpoint(cancel);
        std::vector<Sum> groups(centers.size());
        for(auto& p:points) {
            size_t choice=0;
            float best=4;
            for(size_t i=0;i<centers.size();i++) {
                float d=distance2(centers[i],p);
                if(d<best) { best=d; choice=i; }
            }
            groups[choice].add(p);
        }
        centers.clear();
        for(auto& g:groups) if(g.w) centers.push_back(g.mean());
    }
    for(auto& c:centers) c[3]=float(c[3]/total.w);
    std::stable_sort(centers.begin(),centers.end(),[](auto& a,auto& b){return a[3]>b[3];});
    return centers;
}

inline uint32_t unorm(float value) { return uint32_t(std::clamp(value,0.f,1.f)*255+.5f); }

// Cosine-weighted sky integral over an annulus of horizontal projected
// surface at relative height h. The angular width is applied separately.
// An isolated full disk of radius R at h blocks R^2 / (R^2 + h^2).
struct Tap {
    int dx,dz,level;
    float inner2,outer2;
    float blocked(float h) const {
        float h2=h*h;
        return h2/(inner2+h2)-h2/(outer2+h2);
    }
};
inline std::vector<Tap> stencil(const Footprint& f,float reach) {
    const auto& base=f.mips.front();
    float sx=f.width/base.width,sz=f.depth/base.height;
    std::vector<Tap> taps;
    float last=0;
    for(int j=1;j<=14;j++) {
        float edge=reach*(j*j/196.f);
        float r=.5f*(last+edge);
        int level=std::clamp(int(std::log2(std::max(1.f,.28f*r/std::max(sx,sz)))),0,int(f.mips.size())-1);
        for(int i=0;i<16;i++) {
            float a=i*.392699082f+j*2.39996323f;
            taps.push_back({int(std::round(std::cos(a)*r/sx)),int(std::round(std::sin(a)*r/sz)),
                            level,last*last,edge*edge});
        }
        last=edge;
    }
    return taps;
}

// The reference plane is local Y=0. Recover physical height using the
// orthographic fit in vegetationBake.cpp. Outside the finite patch is sky.
// This is a single top-surface approximation, so hidden leaves contribute
// only indirectly through the covered-area mip pyramid.
inline void visibility(Footprint& f,footprint::Bounds bounds,float reach,
                       const std::atomic<bool>* cancel=nullptr) {
    auto& base=f.mips.front();
    const auto taps=stencil(f,reach);
    const float center=.5f*(bounds.y1+bounds.y0);
    const float span=1.04f*std::max(.0002f,bounds.y1-bounds.y0);
    const float bias=.5f*std::min(f.width/base.width,f.depth/base.height);
    for(int y=0;y<int(base.height);y++) {
        checkpoint(cancel);
        for(int x=0;x<int(base.width);x++) {
            int k=x+y*base.width;
            float ground=0,leaf=0;
            for(auto& t:taps) {
                int u=x+t.dx,v=y+t.dz;
                if(unsigned(u)>=base.width || unsigned(v)>=base.height) continue;
                auto& m=f.mips[t.level];
                size_t i=(v>>t.level)*m.width+(u>>t.level);
                float alpha=float(m.albedo[i]>>24)/255;
                if(!alpha) continue;
                float h=center+span*(.5f-m.depth[i]);
                if(h>=0) ground+=alpha*t.blocked(std::max(h,bias));
                float above=span*(base.depth[k]-m.depth[i]);
                if((base.albedo[k]>>24) && above>bias) leaf+=alpha*t.blocked(above);
            }
            base.vista[k]=(base.vista[k]&0xff000000u)|unorm(1-ground/16)|(unorm(1-leaf/16)<<8);
        }
    }
    // Integrate ground over the *entire* domain, including transparent
    // pixels. Leaf visibility instead follows the same measure as albedo.
    for(size_t l=1;l<f.mips.size();l++) {
        checkpoint(cancel);
        auto& m=f.mips[l];
        uint32_t stride=base.width/m.width;
        for(uint32_t y=0;y<m.height;y++) for(uint32_t x=0;x<m.width;x++) {
            uint64_t ground=0,weight=0,leaf=0;
            for(uint32_t j=0;j<stride;j++) for(uint32_t i=0;i<stride;i++) {
                size_t k=(y*stride+j)*base.width+x*stride+i;
                uint32_t a=base.albedo[k]>>24;
                ground+=base.vista[k]&255;
                leaf+=a*((base.vista[k]>>8)&255);
                weight+=a;
            }
            auto& dst=m.vista[x+y*m.width];
            dst=(dst&0xff000000u)|uint32_t((ground+stride*stride/2)/(stride*stride))|
                ((weight?uint32_t((leaf+weight/2)/weight):255u)<<8);
        }
    }
}
inline void compensate(Footprint& f,float roughness) {
    for(auto& m:f.mips) for(auto& p:m.vista) {
        float variance=float(p>>24)/255;
        p=(p&0xff00ffffu)|(unorm(std::sqrt(roughness*roughness+.5f*variance))<<16);
    }
}
} // namespace vista
} // namespace editor::flora
