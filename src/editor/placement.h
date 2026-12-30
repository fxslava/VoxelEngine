#pragma once
#include "scene/transform.h"
#include <vector>
#include <cfloat>

// Runtime-neutral placement rules. Distribution tools can reuse the same
// support calculation and supply a sampled frame and a random azimuth.
namespace editor::placement {
using namespace DirectX;
using Point=XMFLOAT3;
inline Point point(FXMVECTOR v) { Point p; XMStoreFloat3(&p,v); return p; }

struct Frame {
    Point origin{}, normal{0,1,0}, tangent{1,0,0};
    void follow(Point position,Point direction) {
        origin=position;
        auto y=XMVector3Normalize(XMLoadFloat3(&direction));
        if(!(XMVectorGetX(XMVector3LengthSq(y))>.5f)) y=XMVectorSet(0,1,0,0);
        // Transport the last tangent along the shortest arc. At a 180
        // degree flip keep the same tangent instead of choosing a new seam.
        auto n=XMLoadFloat3(&normal),x=XMLoadFloat3(&tangent);
        const float k=1+XMVectorGetX(XMVector3Dot(n,y));
        if(k>1.e-5f) x-=(n+y)*(XMVectorGetX(XMVector3Dot(x,y))/k);
        tangent=point(XMVector3Normalize(XMVector3Cross(y,XMVector3Cross(x,y))));
        normal=point(y);
    }
    float tangentDistance(Point other) const {
        auto d=XMLoadFloat3(&other)-XMLoadFloat3(&origin);
        auto n=XMLoadFloat3(&normal);
        return XMVectorGetX(XMVector3Length(d-n*XMVector3Dot(d,n)));
    }
    XMMATRIX rotation() const {
        auto x=XMLoadFloat3(&tangent),y=XMLoadFloat3(&normal);
        return XMMATRIX(x,y,XMVector3Cross(x,y),XMVectorSet(0,0,0,1));
    }
};

struct Settings {
    Point offset{}, degrees{}, scale{1,1,1}, pivot{};
    int anchor=0; // 0 bottom, 1 bounds center, 2 custom pivot
};

struct Fitted {
    Point scale{},translation{};
    XMMATRIX rotation=XMMatrixIdentity();
    core::transform place(const Frame& frame,float angle) const {
        const auto surface=XMMatrixRotationY(angle)*frame.rotation();
        core::transform t;
        t.scale=scale;
        t.rotation=core::transform::eulerFromRotationMatrix(rotation*surface);
        t.position=point(XMLoadFloat3(&frame.origin)+XMVector3TransformNormal(XMLoadFloat3(&translation),surface));
        t.currentMatrix=t.previousMatrix=t.getMatrix();
        return t;
    }
};

// One scalar fit before authored local scale. Project the rotated vertices,
// not the world-aligned box, to avoid large gaps under tilted assets.
inline Fitted fit(const std::vector<Point>& points,const Settings& settings,float radius) {
    if(points.empty()) return {};
    auto lo=XMLoadFloat3(&points.front()),hi=lo;
    for(const auto& v:points) {
        auto p=XMLoadFloat3(&v);
        lo=XMVectorMin(lo,p); hi=XMVectorMax(hi,p);
    }
    const auto centre=(lo+hi)*.5f;
    const auto pivot=centre+XMLoadFloat3(&settings.pivot)*(hi-lo)*.5f;
    Fitted f;
    f.rotation=XMMatrixRotationRollPitchYawFromVector(XMLoadFloat3(&settings.degrees)*(XM_PI/180));
    const auto factors=XMLoadFloat3(&settings.scale);
    float extent=0,base=FLT_MAX;
    for(const auto& v:points) {
        auto relative=XMLoadFloat3(&v)-pivot;
        auto p=point(XMVector3TransformNormal(relative,f.rotation));
        extent=std::max(extent,p.x*p.x+p.z*p.z);
        base=std::min(base,XMVectorGetY(XMVector3TransformNormal(relative*factors,f.rotation)));
    }
    float ratio=radius/std::max(.00001f,std::sqrt(extent));
    f.scale=point(factors*ratio);
    auto shift=XMVectorZero();
    if(settings.anchor==0) shift=XMVectorSet(0,base,0,0);
    if(settings.anchor==1) shift=XMVector3TransformNormal((centre-pivot)*factors,f.rotation);
    f.translation=point(XMLoadFloat3(&settings.offset)-
        (shift+XMVector3TransformNormal(pivot*factors,f.rotation))*ratio);
    return f;
}
}
