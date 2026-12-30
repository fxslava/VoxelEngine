#pragma once
#include "material/vegetation.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace editor::flora {
struct FootprintRecipe {
    bool cluster=false;
    int count=12, pattern=0, resolution=128;
    uint32_t seed=749;
    float width=1, depth=1, density=1, rotation=180, scale=.15f, jitter=.9f, padding=.04f;

    int instances() const {
        return cluster ? std::max(1,int(std::lround(count*density))) : 1;
    }
    void validate() const {
        if(!(count>=1 && count<=128 && (pattern==0 || pattern==1) &&
             resolution>=32 && resolution<=512 && !(resolution&(resolution-1)) &&
             width>=.01f && width<=1000 && depth>=.01f && depth<=1000 &&
             density>=.01f && density<=2 && rotation>=0 && rotation<=180 &&
             scale>=0 && scale<=.95f && jitter>=0 && jitter<=1 && padding>=0 && padding<=1))
            throw std::runtime_error("Invalid top-down bake recipe.");
    }
};

namespace footprint {
using namespace isolith::vegetation;
constexpr uint32_t revision=1;
constexpr int samples=4; // per axis

struct Instance {
    float x=0,z=0,c=1,s=0,scale=1;
};
inline std::vector<Instance> patch(const FootprintRecipe& r) {
    r.validate();
    if(!r.cluster) return {Instance{}};
    const int count=r.instances();
    const int cols=std::clamp(int(std::lround(std::sqrt(count*r.width/r.depth))),1,count);
    const int rows=(count+cols-1)/cols;
    uint32_t state=r.seed;
    auto random=[&]() {
        state=1664525u*state+1013904223u;
        return float(state>>8)*(1.f/16777216.f)-.5f;
    };
    std::vector<Instance> result;
    for(int i=0;i<count;i++) {
        const int row=i/cols;
        const int inRow=std::min(cols,count-row*cols);
        const float x=(i%cols+.5f+random()*r.jitter)/inRow-.5f;
        const float z=(row+.5f+random()*r.jitter)/rows-.5f;
        const float a=r.rotation*random()*.03490658504f;
        const float scale=1+r.scale*random()*2;
        // Pattern 1 scatters uniformly across the patch at full jitter.
        result.push_back({(r.pattern ? x*(1-r.jitter)+random()*r.jitter : x)*r.width,
                          (r.pattern ? z*(1-r.jitter)+random()*r.jitter : z)*r.depth,
                          std::cos(a),std::sin(a),scale});
    }
    return result;
}
struct Bounds {
    float x0=0,x1=0,y0=0,y1=0,z0=0,z1=0,radius=0;
};
inline Bounds fit(const Model& mesh,const std::vector<Instance>& instances) {
    Bounds b;
    bool first=true;
    for(auto& t:instances) for(auto& v:mesh.vertices) {
        float x=t.x+t.scale*(t.c*v.x-t.s*v.z);
        float y=v.y*t.scale;
        float z=t.z+t.scale*(t.s*v.x+t.c*v.z);
        if(first) { b={x,x,y,y,z,z}; first=false; }
        b.x0=std::min(b.x0,x); b.x1=std::max(b.x1,x);
        b.y0=std::min(b.y0,y); b.y1=std::max(b.y1,y);
        b.z0=std::min(b.z0,z); b.z1=std::max(b.z1,z);
        b.radius=std::max(b.radius,x*x+z*z);
    }
    if(first) throw std::runtime_error("Missing LOD 0 mesh.");
    b.radius=std::sqrt(b.radius);
    return b;
}
inline Footprint frame(Bounds b,const FootprintRecipe& r) {
    // Include deliberate gaps even in sparse clusters. Expand beyond the
    // planting rectangle for overhanging leaves, never clip to the roots.
    if(r.cluster) {
        b.x0=std::min(b.x0,-r.width*.5f); b.x1=std::max(b.x1,r.width*.5f);
        b.z0=std::min(b.z0,-r.depth*.5f); b.z1=std::max(b.z1,r.depth*.5f);
    }
    return {std::max(.0001f,b.x1-b.x0)*(1+2*r.padding),
            std::max(.0001f,b.z1-b.z0)*(1+2*r.padding),
            .5f*(b.x1+b.x0),.5f*(b.z1+b.z0),{}};
}

inline float coverage(const Model& m) {
    uint64_t sum=0;
    for(auto p:m.albedo) sum+=p>>24;
    return m.albedo.empty() ? 0 : float(double(sum)/(255.*m.albedo.size()));
}

// Work in byte units up to the final divisions. The 1x1 color alone loses
// variance and can round sparse coverage to zero. Transparent gutters contribute
// no color. Existing v2 assets without metrics use this same path once on load.
inline void measure(Footprint& f,float padding) {
    f.stats={};
    f.frequency=0;
    if(f.mips.empty()) return;
    const auto& m=f.mips.front();
    auto& stats=f.stats;
    stats.clusterSize=float(std::sqrt(double(f.width)*f.depth)/(1.+2.*padding));
    uint64_t weight=0,alpha2=0,sum[3]{},square[3]{},dx2=0,dz2=0;
    for(size_t i=0;i<m.albedo.size();i++) {
        const uint32_t pixel=m.albedo[i],a=pixel>>24;
        weight+=a;
        alpha2+=a*a;
        auto jump=[&](size_t j) {
            int delta=int(a)-int(m.albedo[j]>>24);
            return delta*delta;
        };
        if(i%m.width) dx2+=jump(i-1);
        if(i>=m.width) dz2+=jump(i-m.width);
        for(int k=0;k<3;k++) {
            const uint32_t v=(pixel>>(8*k))&255;
            sum[k]+=a*v;
            square[k]+=a*v*v;
        }
    }
    if(!weight) return;
    double count=double(m.albedo.size());
    stats.coverage=float(weight/(255.*count));
    for(int k=0;k<3;k++) {
        const double mean=sum[k]/(255.*weight);
        stats.meanAlbedo[k]=float(mean);
        stats.variance[k]=float(std::max(0.,square[k]/(65025.*weight)-mean*mean));
    }
    // Finite differences of non-wrapping alpha divided by its AC energy.
    // Constant coverage has no spatial modulation.
    const double ac=alpha2-double(weight)*weight/count;
    if(ac>0 && f.width>0 && f.depth>0) {
        const double sx=m.width/double(f.width),sz=m.height/double(f.depth);
        f.frequency=float(std::sqrt((dx2*sx*sx+dz2*sz*sz)/ac)/6.283185307179586);
    }
}

// Integrate directly from the supersampled readback at each level. Never
// accumulate the previous mip's rounded UNORM values or renormalized normals.
inline Model reduce(const Model& src,uint32_t size) {
    Model dst;
    dst.width=dst.height=size;
    const uint32_t side=src.width/size;
    dst.albedo.assign(size*size,0);
    dst.normalTint.resize(size*size);
    dst.depth.resize(size*size);
    dst.vista.assign(size*size,0x0000ffffu);
    for(uint32_t y=0;y<size;y++) for(uint32_t x=0;x<size;x++) {
        uint64_t weight=0,rgb[3]{},tint=0;
        double n[3]{},depth=0;
        for(uint32_t j=y*side;j<(y+1)*side;j++) for(uint32_t i=x*side;i<(x+1)*side;i++) {
            uint32_t k=i+src.width*j, color=src.albedo[k], a=color>>24;
            if(!a) continue;
            uint32_t nt=src.normalTint[k];
            weight+=a;
            depth+=double(src.depth[k])*a;
            tint+=a*(nt>>24);
            for(int l=0;l<3;l++) {
                rgb[l]+=a*((color>>(8*l))&255);
                n[l]+=a*(double((nt>>(8*l))&255)-127.5);
            }
        }
        if(!weight) continue;
        const uint32_t k=y*size+x;
        auto round=[weight](uint64_t v) { return uint32_t((v+weight/2)/weight); };
        dst.depth[k]=float(depth/weight);
        dst.albedo[k]=uint32_t((weight+side*side/2)/(side*side))<<24;
        dst.normalTint[k]=round(tint)<<24;
        double len=std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        // Length loss before renormalization measures unresolved variation.
        // Estimate from the full supersampled stream even at the finest mip.
        double variance=std::clamp(1.-len/(127.5*weight),0.,1.);
        dst.vista[k]|=uint32_t(255*variance+.5)<<24;
        for(int l=0;l<3;l++) {
            dst.albedo[k]|=round(rgb[l])<<(8*l);
            double component=len>0 ? n[l]/len : double(l==1);
            dst.normalTint[k]|=uint32_t(128+127.5*component)<<(8*l);
        }
    }
    // Carry straight RGB into a one-texel gutter for consumers using a
    // linear sampler. Zero coverage stays exactly zero. Never use a gutter
    // as the source for another mip or another gutter texel.
    for(int y=0;y<int(size);y++) for(int x=0;x<int(size);x++) {
        const int k=x+y*size;
        if(dst.albedo[k]>>24) continue;
        uint32_t strongest=0;
        for(int j=std::max(0,y-1);j<=std::min(y+1,int(size)-1);j++)
            for(int i=std::max(0,x-1);i<=std::min(x+1,int(size)-1);i++) {
                const int source=i+j*size;
                const uint32_t a=dst.albedo[source]>>24;
                if(a<=strongest) continue;
                strongest=a;
                dst.albedo[k]=dst.albedo[source]&0x00ffffffu;
                dst.normalTint[k]=dst.normalTint[source];
                dst.depth[k]=dst.depth[source];
            }
    }
    return dst;
}
} // namespace footprint
} // namespace editor::flora
