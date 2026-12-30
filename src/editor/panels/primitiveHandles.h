#pragma once
#include "editor/panels/parameterHandle.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include <type_traits>
#include <variant>
#include <vector>

namespace editor::parameter {
// Only the edited component is snapshotted. Mesh Solid uses its instance
// transform because mesh vertices are immutable and shared by other solids.
using Value=std::variant<core::VoxelBoxComponent,core::VoxelSphereComponent,
    core::VoxelCaveComponent,core::VoxelCylinderComponent,core::VoxelCapsuleComponent,
    core::VoxelConeComponent,core::VoxelTorusComponent,core::VoxelRockComponent,core::transform>;
struct Bounds { Vec center{}, size{}; };
inline bool same(Vec a,Vec b) { return a.x==b.x && a.y==b.y && a.z==b.z; }
inline Vec move(Vec center,Vec d) {
    for(int i=0;i<3;++i) at(center,i)=std::clamp(get(center,i)+get(d,i),
        -core::kPrimitiveOffsetLimit,core::kPrimitiveOffsetLimit);
    return center;
}
inline std::vector<Handle> describe(uint64_t id,const Value& v,Bounds mesh={}) {
    std::vector<Handle> out;
    std::visit([&](const auto& s) {
        using T=std::decay_t<decltype(s)>;
        constexpr bool box=std::is_same_v<T,core::VoxelBoxComponent>;
        constexpr bool solid=std::is_same_v<T,core::transform>;
        constexpr bool rock=std::is_same_v<T,core::VoxelRockComponent>;
        constexpr bool cylinder=std::is_same_v<T,core::VoxelCylinderComponent>;
        constexpr bool capsule=std::is_same_v<T,core::VoxelCapsuleComponent>;
        constexpr bool cone=std::is_same_v<T,core::VoxelConeComponent>;
        Vec c{};
        if constexpr(solid) c=mesh.center;
        else if constexpr(!rock) c=s.centreOffset;
        auto emit=[&](Kind kind,Field field,unsigned index,const char* label,
                      Vec position,Vec anchor,Vec axes,float value) {
            out.push_back({id,kind,index,field,label,add(c,position),add(c,anchor),axes,value});
        };
        if constexpr(!rock && !solid)
            emit(Kind::Point,Field::Center,0,"Centre offset",{},{},{1,1,1},0);
        if constexpr(box || solid) {
            Vec size=mesh.size,dimensions{};
            if constexpr(box) dimensions=size=s.extents;
            else dimensions={size.x*std::abs(s.scale.x),size.y*std::abs(s.scale.y),size.z*std::abs(s.scale.z)};
            for(unsigned i=0;i<27;++i) {
                const Vec sign{float(i%3)-1,float(i/3%3)-1,float(i/9)-1};
                const int count=(sign.x!=0)+(sign.y!=0)+(sign.z!=0);
                if(!count) continue;
                Vec q{sign.x*size.x*.5f,sign.y*size.y*.5f,sign.z*size.z*.5f};
                emit(count==1 ? Kind::Face : count==2 ? Kind::Edge : Kind::Corner,Field::Bounds,i,
                    count==1 ? "Resize face" : count==2 ? "Resize edge" : "Resize corner",
                    q,{},sign,sign.x ? dimensions.x : sign.y ? dimensions.y : dimensions.z);
            }
            if constexpr(box) {
                const Vec anchor{size.x*.5f,size.y*.5f,-.24f*size.z};
                emit(Kind::Profile,Field::Rounding,0,"Corner radius",add(anchor,{-s.cornerRadius,0,0}),
                     anchor,{-1,0,0},s.cornerRadius);
            }
        } else if constexpr(std::is_same_v<T,core::VoxelTorusComponent>) {
            for(unsigned i=0;i<2;++i) {
                const float side=i ? -1.f : 1.f;
                Vec base{side*s.majorRadius,0,0};
                emit(Kind::Radius,Field::Ring,i,"Ring radius",base,{},{side,0,0},s.majorRadius);
                emit(Kind::Radius,Field::Tube,i,"Tube radius",add(base,{0,s.minorRadius,0}),
                     base,{0,1,0},s.minorRadius);
            }
        } else {
            if constexpr(cylinder || capsule || cone) {
                for(unsigned i=0;i<2;++i) {
                    const float side=i ? 1.f : -1.f;
                    const float y=side*s.height*.5f;
                    float tip=y;
                    if constexpr(capsule) tip+=side*s.radius;
                    emit(Kind::Dimension,Field::Height,i,i?"Top extent":"Bottom extent",
                         {0,tip,0},{},{0,side,0},s.height);
                    if constexpr(cone) {
                        const float r=i ? s.upperRadius : s.lowerRadius;
                        // Offset the gauge from an end point even at radius zero.
                        const float gap=.12f*s.height;
                        emit(Kind::Radius,i?Field::Upper:Field::Lower,i,i?"Upper radius":"Lower radius",
                             {r+gap,y,0},{0,y,0},{1,0,0},r);
                    }
                }
            }
            if constexpr(!cone) {
                const Vec dirs[]={{1,0,0},{-1,0,0},{0,0,1},{0,0,-1},{0,1,0},{0,-1,0}};
                for(unsigned i=0;i<((cylinder||capsule||rock)?4u:6u);++i)
                    emit(Kind::Radius,Field::Radius,i,"Radius",mul(dirs[i],s.radius),{},dirs[i],s.radius);
            }
            if constexpr(cylinder) {
                Vec rim{s.radius,.5f*s.height,0};
                emit(Kind::Profile,Field::Rounding,0,"Rim radius",add(rim,{-s.cornerRadius,0,0}),rim,
                     {-1,0,0},s.cornerRadius);
            }
            if constexpr(rock) {
                emit(Kind::Profile,Field::Ridge,0,"Ridge amplitude",{0,s.radius*(1+s.ridgeAmplitude),0},
                     {0,s.radius,0},{0,1,0},s.ridgeAmplitude);
                emit(Kind::Profile,Field::Warp,0,"Warp strength",{0,-s.radius-s.warpStrength,0},
                     {0,-s.radius,0},{0,-1,0},s.warpStrength);
            }
        }
    },v);
    return out;
}

inline Vec sizeChange(Vec size,Vec low,Vec high,Vec sign,const Motion& motion) {
    Vec d{};
    float ratio=1, minRatio=0, maxRatio=1.e9f;
    for(int i=0;i<3;++i) {
        const float n=get(size,i);
        if(n<=0) continue;
        const float delta=get(sign,i)*get(motion.delta,i)*(motion.symmetric?2.f:1.f);
        const float r=1+delta/n;
        if(std::abs(r-1)>std::abs(ratio-1)) ratio=r;
        minRatio=std::max(minRatio,get(low,i)/n);
        maxRatio=std::min(maxRatio,get(high,i)/n);
        if(delta!=0) at(d,i)=std::clamp(n+delta,get(low,i),get(high,i))-n;
    }
    if(motion.uniform && maxRatio>=minRatio)
        d=mul(size,std::clamp(ratio,minRatio,maxRatio)-1);
    return d;
}

// The opposite side stays fixed, including at size and offset limits.
inline void boundOffset(Vec& low,Vec& high,Vec size,Vec c,Vec sign,bool symmetric) {
    if(symmetric) return;
    for(int i=0;i<3;++i) if(get(sign,i)) {
        const float n=get(size,i), off=get(sign,i)*get(c,i);
        at(low,i)=std::max(get(low,i),n-2*(core::kPrimitiveOffsetLimit+off));
        at(high,i)=std::min(get(high,i),n+2*(core::kPrimitiveOffsetLimit-off));
    }
}

inline Value edit(const Value& before,const Handle& h,Motion m,Bounds mesh={}) {
    if(!finite(m.delta) || same(m.delta,{})) return before;
    const auto sign=h.axes;
    const float delta=m.delta.x*sign.x+m.delta.y*sign.y+m.delta.z*sign.z;
    return std::visit([&](auto s)->Value {
        using T=std::decay_t<decltype(s)>;
        constexpr bool cylinder=std::is_same_v<T,core::VoxelCylinderComponent>;
        constexpr bool capsule=std::is_same_v<T,core::VoxelCapsuleComponent>;
        constexpr bool cone=std::is_same_v<T,core::VoxelConeComponent>;
        if constexpr(std::is_same_v<T,core::transform>) {
            Vec low{}, high{};
            for(int i=0;i<3;++i) {
                const float scale=std::abs(get(s.scale,i)), n=get(mesh.size,i);
                if(scale<.00001f || n<=0) return before;
                at(low,i)=n*.001f/scale;
                at(high,i)=n*1000.f/scale;
            }
            const auto change=sizeChange(mesh.size,low,high,sign,m);
            Vec shift{};
            for(int i=0;i<3;++i) {
                const float side=m.symmetric?0:get(sign,i);
                const float pivot=get(mesh.center,i)-.5f*side*get(mesh.size,i);
                const float diff=get(s.scale,i)*get(change,i)/get(mesh.size,i);
                at(s.scale,i)+=diff;
                at(shift,i)=-pivot*diff;
            }
            DirectX::XMStoreFloat3(&shift,DirectX::XMVector3Rotate(DirectX::XMLoadFloat3(&shift),
                s.getRotationQuaternion()));
            s.position=add(s.position,shift);
        } else if constexpr(std::is_same_v<T,core::VoxelRockComponent>) {
            if(h.field==Field::Ridge) s.ridgeAmplitude=std::clamp(s.ridgeAmplitude+delta/s.radius,0.f,1.f);
            else if(h.field==Field::Warp) s.warpStrength=std::clamp(s.warpStrength+delta,0.f,10.f);
            else s.radius=std::clamp(s.radius+delta,core::kRockRadiusMin,core::kRockRadiusMax);
        } else if(h.field==Field::Center) s.centreOffset=move(s.centreOffset,m.delta);
        else if constexpr(std::is_same_v<T,core::VoxelBoxComponent>) {
            if(h.field==Field::Bounds) {
                Vec low{.1f,.1f,.1f},high{200,200,200};
                boundOffset(low,high,s.extents,s.centreOffset,sign,m.symmetric);
                const auto d=sizeChange(s.extents,low,high,sign,m);
                if(!m.symmetric) s.centreOffset=move(s.centreOffset,mul({sign.x*d.x,sign.y*d.y,sign.z*d.z},.5f));
                s.extents=add(s.extents,d);
            } else s.cornerRadius+=delta;
            const auto a=s.extents;
            s.cornerRadius=std::clamp(s.cornerRadius,0.f,std::min({50.f,a.x*.5f,a.y*.5f,a.z*.5f}));
        } else if constexpr(std::is_same_v<T,core::VoxelTorusComponent>) {
            if(h.field==Field::Ring) s.majorRadius=std::clamp(s.majorRadius+delta,s.minorRadius+.01f,100.f);
            else s.minorRadius=std::clamp(s.minorRadius+delta,.05f,s.majorRadius-.01f);
        } else if constexpr(cylinder || capsule || cone) {
            if(h.field==Field::Height) {
                Vec low{0,capsule?0.f:.1f,0},high{0,400,0},size{0,s.height,0};
                boundOffset(low,high,size,s.centreOffset,sign,m.symmetric);
                const float prior=s.height;
                s.height=std::clamp(prior+delta*(m.symmetric?2.f:1.f),low.y,high.y);
                if(!m.symmetric) s.centreOffset.y+=sign.y*.5f*(s.height-prior);
            } else if constexpr(cone) {
                float& r=h.field==Field::Upper?s.upperRadius:s.lowerRadius;
                const float other=h.field==Field::Upper?s.lowerRadius:s.upperRadius;
                r=std::clamp(r+delta,other>0?0.f:.05f,100.f);
            } else if(h.field==Field::Radius) s.radius=std::clamp(s.radius+delta,.05f,100.f);
            if constexpr(cylinder) {
                if(h.field==Field::Rounding) s.cornerRadius+=delta;
                s.cornerRadius=std::clamp(s.cornerRadius,0.f,std::min({25.f,s.radius,s.height*.5f}));
            }
        } else {
            constexpr bool cave=std::is_same_v<T,core::VoxelCaveComponent>;
            s.radius=std::clamp(s.radius+delta,cave?core::kCaveRadiusMin:core::kSphereRadiusMin,100.f);
        }
        return s;
    },before);
}

inline bool different(const Value& a,const Value& b) {
    if(a.index()!=b.index()) return true;
    return std::visit([&](const auto& x) {
        using T=std::decay_t<decltype(x)>;
        const auto& y=std::get<T>(b);
        if constexpr(std::is_same_v<T,core::transform>) return !same(x.position,y.position) || !same(x.scale,y.scale);
        else if constexpr(std::is_same_v<T,core::VoxelRockComponent>)
            return x.radius!=y.radius || x.ridgeAmplitude!=y.ridgeAmplitude || x.warpStrength!=y.warpStrength;
        else if(!same(x.centreOffset,y.centreOffset)) return true;
        else if constexpr(std::is_same_v<T,core::VoxelBoxComponent>)
            return !same(x.extents,y.extents) || x.cornerRadius!=y.cornerRadius;
        else if constexpr(std::is_same_v<T,core::VoxelTorusComponent>)
            return x.majorRadius!=y.majorRadius || x.minorRadius!=y.minorRadius;
        else if constexpr(std::is_same_v<T,core::VoxelConeComponent>)
            return x.height!=y.height || x.lowerRadius!=y.lowerRadius || x.upperRadius!=y.upperRadius;
        else if constexpr(std::is_same_v<T,core::VoxelCylinderComponent>)
            return x.height!=y.height || x.radius!=y.radius || x.cornerRadius!=y.cornerRadius;
        else if constexpr(std::is_same_v<T,core::VoxelCapsuleComponent>) return x.height!=y.height || x.radius!=y.radius;
        else return x.radius!=y.radius;
    },a);
}
}
