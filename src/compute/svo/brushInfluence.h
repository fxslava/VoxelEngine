#pragma once
#include "terrainAuthoring.h"

namespace compute::svo {
inline bool validProjection(const BrushProjection& p) {
    if (!p.oriented()) return true;
    const auto& a = p.alpha;
    if (a && (!a->width || !a->height || a->width>2048 || a->height>2048 ||
              a->pixels.size()!=size_t(a->width)*a->height)) return false;
    auto unit=[](TerrainPoint v) { return std::abs(v.x*v.x+v.y*v.y+v.z*v.z-1)<.001f; };
    return unit(p.normal) && unit(p.tangent) && unit(p.bitangent) &&
           p.mapping.valid() && std::isfinite(p.rotation) && p.scale>=.05f && p.scale<=8 &&
           p.depth>=.05f && p.depth<=4 && p.intensity>=0 && p.intensity<=1;
}

// Scalar path for offline authoring and device-free tests. Row zero lies on
// the negative bitangent side. Do not apply a display transfer function.
inline double alphaWeight(const BrushProjection& p, double dx, double dy, double dz,
                          double radius, bool planar, TerrainPoint center) {
    if (!p.alpha) return 1;
    auto dot=[&](TerrainPoint a) { return a.x*dx+a.y*dy+a.z*dz; };
    if (!planar && std::abs(dot(p.normal))>radius*p.depth) return 0;
    TerrainPoint axisU,axisV;
    p.axes(axisU,axisV);
    if(p.mapping.world) {
        dx+=center.x;
        dy+=center.y;
        dz+=center.z;
        radius=1;
    }
    const double x=dot(axisU)-(p.mapping.world?p.mapping.offset[0]:0.f);
    const double y=dot(axisV)-(p.mapping.world?p.mapping.offset[1]:0.f);
    const double angle=p.rotation*0.017453292519943295;
    const double c=std::cos(angle), s=std::sin(angle);
    double u=.5+(c*x+s*y)/ (2*radius*p.scale);
    double v=.5+(c*y-s*x)/ (2*radius*p.scale);
    if(p.mapping.world) { u-=std::floor(u); v-=std::floor(v); }
    if (!(u>=0 && v>=0 && u<=1 && v<=1)) return 0;
    const auto& a=*p.alpha;
    const double tx=u*(a.width-1), ty=v*(a.height-1);
    const auto ix=uint32_t(tx), iy=uint32_t(ty);
    auto row=[&](uint32_t j) {
        const auto* r=&a.pixels[size_t(j)*a.width];
        return r[ix]+(tx-ix)*(r[(std::min)(ix+1,a.width-1)]-r[ix]);
    };
    const double top=row(iy);
    const double w=(top+(ty-iy)*(row((std::min)(iy+1,a.height-1))-top))/65535.;
    return p.intensity*(p.inverted ? 1-w : w);
}

// One per gesture. Parallel transport avoids switching reference axes as
// the cursor crosses a cliff. For antipodal hits rotate about the last U.
class BrushFrame {
    using P=TerrainPoint;
    P n{}, u{}, v{};
    bool initialized=false;
    static float dot(P a,P b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
    static P step(P a,P b,float t) { return {a.x+t*b.x,a.y+t*b.y,a.z+t*b.z}; }
    static P cross(P a,P b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
    static P unit(P a) { return step({},a,1/std::sqrt(dot(a,a))); }
    void orient(P next) {
        if (!initialized) {
            u=std::abs(next.x)<.95f ? P{1,0,0} : P{0,0,1};
        } else {
            const float denom=1+dot(n,next);
            if (denom>1.e-4f) u=step(u,step(n,next,1),-dot(u,next)/denom);
        }
        n=next;
        u=unit(step(u,n,-dot(u,n)));
        v=unit(cross(u,n));
        initialized=true;
    }
public:
    bool transport(BrushProjection& p,TerrainPoint normal) {
        const auto len=dot(normal,normal);
        if (!(len>1.e-10f) || !std::isfinite(len)) return false;
        orient(unit(normal));
        p.normal=n;
        p.tangent=u;
        p.bitangent=v;
        return true;
    }
    bool align(BrushProjection& p, const TerrainHit& hit, float radius,
               const VoxelEditGrid& grid, const TerrainSampler& sample) {
        if (!p.oriented()) return true;
        if (!initialized || p.alignment==BrushAlignment::Live) {
            if(!transport(p,hit.normal)) return false;
            if (p.alignment==BrushAlignment::Averaged) {
                // Short local probes on the same live revision. Ignore holes,
                // distant sheets and back faces. Pending data is never air.
                const float r=std::clamp(radius*.35f,grid.pitch*.5f,grid.pitch*8.f);
                P sum=n;
                for (int i=0;i<8;++i) {
                    const float t=i*.7853981634f;
                    P center=step(step(hit.point,u,r*std::cos(t)),v,r*std::sin(t));
                    TerrainHit h;
                    auto result=raycastTerrain(grid,sample,step(center,n,r),step({},n,-1),2*r,h);
                    if (result==TerrainRay::Pending) return false;
                    if (result==TerrainRay::Hit && dot(h.normal,n)>0) sum=step(sum,h.normal,1);
                }
                orient(unit(sum));
            }
        }
        p.normal=n;
        p.tangent=u;
        p.bitangent=v;
        return true;
    }
};
} // namespace compute::svo
