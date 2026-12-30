#pragma once
#include <DirectXMath.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace editor::parameter {
using Vec = DirectX::XMFLOAT3;
using Pixel = DirectX::XMFLOAT2;
using Matrix = DirectX::XMFLOAT4X4;

// A handle is stable within its owner even while values, visibility, camera
// and draw order change. local and anchor are both in the primitive frame.
enum class Kind { Point, Axis, Plane, Dimension, Radius, Angle, Face, Edge, Corner, Direction, Profile };
enum class Field { Center, Bounds, Radius, Height, Lower, Upper, Ring, Tube, Rounding, Ridge, Warp };
struct Handle {
    uint64_t owner = 0;
    Kind kind{};
    unsigned index = 0;
    Field field{};
    const char* label = "";
    Vec local{}, anchor{};
    // +/-1 for each participating local axis. One axis is linear, two
    // describe a plane. Three track the pointer in the view plane.
    Vec axes{};
    float value = 0;
    Kind constraint() const {
        const int count=(axes.x!=0)+(axes.y!=0)+(axes.z!=0);
        return count==1 ? Kind::Axis : count==2 ? Kind::Plane : Kind::Point;
    }
    bool matches(const Handle& h) const {
        return owner == h.owner && kind == h.kind && index == h.index && field == h.field;
    }
};
struct Motion {
    Vec delta{};
    bool symmetric = false, uniform = false;
};

inline float get(Vec v,int i) { return i==0 ? v.x : i==1 ? v.y : v.z; }
inline float& at(Vec& v,int i) { return i==0 ? v.x : i==1 ? v.y : v.z; }
inline Vec add(Vec a,Vec b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
inline Vec mul(Vec a,float f) { return {a.x*f,a.y*f,a.z*f}; }
inline bool finite(Vec a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }
inline Vec direction(Vec a,const Matrix& m) {
    Vec out;
    DirectX::XMStoreFloat3(&out,DirectX::XMVector3TransformNormal(
        DirectX::XMLoadFloat3(&a),DirectX::XMLoadFloat4x4(&m)));
    return out;
}
inline float dot(Pixel a,Pixel b) { return a.x*b.x+a.y*b.y; }
inline float cross(Pixel a,Pixel b) { return a.x*b.y-a.y*b.x; }
inline float snap(float x,float step) { return step>0 ? std::round(x/step)*step : x; }

// Screen-space profile grips use a fractional change in the displayed
// lever length. Angle grips use degrees. Snap the change, preserving the
// artist's unsnapped starting value even during multi-point editing.
inline float profileDrag(Kind kind,float start,float change,float step) {
    const float result=start+snap(kind==Kind::Angle ? change : start*change,step);
    if(!std::isfinite(result)) return start;
    return kind==Kind::Angle ? result : std::clamp(result,.01f,10000.f);
}
inline Vec pointDrag(Kind kind,Vec start,Vec shift,float lever=1) {
    const auto result=add(start,kind==Kind::Direction ? mul(shift,lever) : shift);
    return finite(result) ? result : start;
}

// Freeze the Jacobian and camera on press. The perspective division below
// recovers finite displacement from the tangent-space solution. This avoids
// inverting a sheared parent into Euler angles or accumulating per-frame drift.
struct Projection {
    Matrix clip{}, objectToWorld{}, worldToObject{};
    Pixel origin{}, size{};
    bool project(Vec pos,Pixel& px,float& w) const {
        using namespace DirectX;
        auto p=XMVector3Transform(XMLoadFloat3(&pos),XMLoadFloat4x4(&clip));
        w=XMVectorGetW(p);
        if(!(w>.01f)) return false;
        px={origin.x+.5f*size.x*(1+XMVectorGetX(p)/w),
            origin.y+.5f*size.y*(1-XMVectorGetY(p)/w)};
        return std::isfinite(px.x) && std::isfinite(px.y);
    }
    Vec displacement(const Handle& h,Pixel offset,float step,bool local) const {
        Pixel px;
        float w;
        if(!project(h.local,px,w) || size.x<=0 || size.y<=0) return {};
        int axes[3]{}, count=0;
        for(int i=0;i<3;++i) if(get(h.axes,i)!=0) axes[count++]=i;
        Vec result{};
        if(h.constraint()==Kind::Point) {
            // For a point/corner the third degree of freedom is held at
            // constant clip W. Transform a difference, never a world position.
            using namespace DirectX;
            const auto delta=XMVectorSet(2*w*offset.x/size.x,-2*w*offset.y/size.y,0,0);
            XMStoreFloat3(&result,XMVector4Transform(delta,XMMatrixInverse(nullptr,XMLoadFloat4x4(&clip))));
        } else if(count) {
            const auto derivative=[&](int i) -> Pixel {
                return {(.5f*size.x*clip.m[i][0]-(px.x-origin.x-.5f*size.x)*clip.m[i][3])/w,
                        (-.5f*size.y*clip.m[i][1]-(px.y-origin.y-.5f*size.y)*clip.m[i][3])/w};
            };
            const int a=axes[0], b=axes[1];
            const auto u=derivative(a), v=count==2 ? derivative(b) : Pixel{};
            const float uu=dot(u,u), vv=dot(v,v), det=cross(u,v);
            // At grazing angles collapse to the better-conditioned axis.
            // Never divide by a nearly invisible projection.
            if(h.constraint()==Kind::Plane && std::min(uu,vv)>.01f && det*det>.025f*uu*vv) {
                at(result,a)=cross(offset,v)/det;
                at(result,b)=cross(u,offset)/det;
            } else if(uu>=vv && uu>.01f) at(result,a)=dot(offset,u)/uu;
            else if(vv>.01f) at(result,b)=dot(offset,v)/vv;
            else return {};
            const float depth=result.x*clip._14+result.y*clip._24+result.z*clip._34;
            result=mul(result,1.f/std::max(.25f,1-depth/w));
        }
        if(!finite(result)) return {};
        if(step>0) {
            // Shape dimensions are intrinsic. World mode measures their
            // displacement along each transformed axis in world metres.
            const bool worldPoint=!local && h.kind==Kind::Point;
            if(worldPoint) result=direction(result,objectToWorld);
            for(int i=0;i<3;++i) {
                float unit=step;
                if(!local && !worldPoint) {
                    Vec axis{};
                    at(axis,i)=1;
                    const auto d=direction(axis,objectToWorld);
                    unit/=std::max(.00001f,std::hypot(d.x,d.y,d.z));
                }
                at(result,i)=snap(get(result,i),unit);
            }
            if(worldPoint) result=direction(result,worldToObject);
        }
        return finite(result) ? result : Vec{};
    }
};
}
