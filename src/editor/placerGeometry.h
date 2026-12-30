#pragma once
#include "editor/placement.h"
#include "scene/sceneComponents.h"
#include "kernels/rock_sdf.cuh"
#include <imgui.h>
#include <unordered_map>

namespace editor::placement {
using Kind=core::VoxelPrimitiveKind;
struct Geometry {
    std::vector<Point> vertices;
    std::vector<uint32_t> indices;
    static constexpr uint32_t rockSeed=1337;
    // Large source meshes use a clustered preview. The full vertex stream
    // remains the support oracle and the scene retains the original URI.
    void mesh(const std::vector<Point>& source,const std::vector<uint32_t>& triangles) {
        if(source.empty() || triangles.empty()) return;
        auto lo=XMLoadFloat3(&source.front()),hi=lo;
        for(auto& p:source) {
            if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return;
            lo=XMVectorMin(lo,XMLoadFloat3(&p)); hi=XMVectorMax(hi,XMLoadFloat3(&p));
        }
        auto size=point(hi-lo);
        if(!(std::max({size.x,size.y,size.z})>1.e-6f)) return;
        std::vector<uint32_t> map(source.size());
        for(uint32_t resolution=32;resolution>=2;resolution/=2) {
            indices.clear(); vertices.clear();
            std::unordered_map<unsigned,uint32_t> cells;
            const auto factor=XMVectorReplicate(float(resolution))/XMVectorMax(hi-lo,XMVectorReplicate(1.e-6f));
            for(size_t i=0;i<source.size();i++) {
                if(triangles.size()<36000) { map[i]=uint32_t(i); vertices.push_back(source[i]); continue; }
                auto v=point((XMLoadFloat3(&source[i])-lo)*factor);
                const unsigned key=unsigned(v.x)+64*unsigned(v.y)+4096*unsigned(v.z);
                auto [it,inserted]=cells.emplace(key,uint32_t(vertices.size()));
                if(inserted) vertices.push_back(source[i]);
                map[i]=it->second;
            }
            for(size_t i=0;i+2<triangles.size();i+=3) {
                if(std::max({triangles[i],triangles[i+1],triangles[i+2]})>=map.size()) continue;
                auto a=map[triangles[i]],b=map[triangles[i+1]],c=map[triangles[i+2]];
                if(a!=b && b!=c && a!=c) indices.insert(indices.end(),{a,b,c});
                if(indices.size()>=36000) break;
            }
            if(indices.size()<36000) break;
        }
    }

    void primitive(Kind kind) {
        vertices.clear(); indices.clear();
        if(kind==Kind::Box) {
            const auto side=core::VoxelBoxComponent{}.extents.x*.5f;
            for(float x:{-side,side}) for(float y:{-side,side}) for(float z:{-side,side})
                vertices.push_back({x,y,z});
            indices={0,1,3,0,3,2,4,6,7,4,7,5,0,4,5,0,5,1,2,3,7,2,7,6,0,2,6,0,6,4,1,5,7,1,7,3};
            return;
        }
        constexpr unsigned sides=32;
        // Revolve the default CSG profile, including flat end caps.
        auto ring=[&](float radius,float y) {
            const unsigned start=unsigned(vertices.size());
            for(unsigned i=0;i<sides;i++) {
                const float a=XM_2PI*i/sides;
                Point p{radius*std::cos(a),y,radius*std::sin(a)};
                if(kind==Kind::Rock) {
                    const core::VoxelRockComponent rock{};
                    float low=0,high=2*rock.radius;
                    for(unsigned step=0;step<12;step++) {
                        float r=(low+high)*.5f;
                        if(compute::svo::rockSdfLocal(p.x*r,p.y*r,p.z*r,rock.radius,rock.ridgeAmplitude,
                            rock.noiseFrequency,rock.warpStrength,rock.octaves,rockSeed)>0) high=r;
                        else low=r;
                    }
                    p=point(XMLoadFloat3(&p)*high);
                }
                if(kind==Kind::Spline) std::swap(p.y,p.z);
                vertices.push_back(p);
                if(start) {
                    auto j=start+i,k=start+(i+1)%sides;
                    indices.insert(indices.end(),{j-sides,j,k,j-sides,k,k-sides});
                }
            }
        };
        if(kind==Kind::Torus) {
            core::VoxelTorusComponent t;
            for(int i=0;i<=16;i++) {
                float a=i*XM_2PI/16;
                ring(t.majorRadius+t.minorRadius*std::cos(a),t.minorRadius*std::sin(a));
            }
        } else if(kind==Kind::Cylinder || kind==Kind::Cone || kind==Kind::TruncatedCone || kind==Kind::Spline) {
            float r=core::VoxelCylinderComponent{}.radius,h=core::VoxelCylinderComponent{}.height*.5f,top=r;
            if(kind==Kind::Cone || kind==Kind::TruncatedCone) {
                core::VoxelConeComponent c;
                r=c.lowerRadius; h=c.height*.5f; top=kind==Kind::Cone ? 0.f : 2.f;
            } else if(kind==Kind::Spline) { r=top=core::SplinePoint{}.radius; h=12; }
            ring(0,-h); ring(r,-h); ring(top,h); ring(0,h);
        } else {
            const auto capsule=core::VoxelCapsuleComponent{};
            float r=kind==Kind::Rock?1.f:kind==Kind::Capsule?capsule.radius:core::VoxelSphereComponent{}.radius;
            float offset=kind==Kind::Capsule?capsule.height*.5f:0;
            for(int half:{-1,1}) for(int i=0;i<=10;i++) {
                float a=(i-(half<0?10:0))*XM_PIDIV2/10;
                ring(r*std::cos(a),r*std::sin(a)+half*offset);
            }
        }
    }

    void render(ImDrawList* draw,ImVec2 origin,ImVec2 size,const XMMATRIX& model,
                const XMMATRIX& projection,bool ghost) const {
        struct Face { ImVec2 a,b,c; float depth; ImU32 color; };
        std::vector<Face> faces;
        std::vector<Point> local;
        std::vector<XMFLOAT4> clip;
        for(auto& v:vertices) {
            auto pos=XMVector3TransformCoord(XMLoadFloat3(&v),model);
            local.push_back(point(pos));
            XMStoreFloat4(&clip.emplace_back(),XMVector3Transform(pos,projection));
        }
        auto screen=[&](unsigned i) {
            auto& p=clip[i];
            return ImVec2{origin.x+size.x*(.5f+.5f*p.x/p.w),origin.y+size.y*(.5f-.5f*p.y/p.w)};
        };
        for(size_t i=0;i+2<indices.size();i+=3) {
            unsigned a=indices[i],b=indices[i+1],c=indices[i+2];
            if(!(std::min({clip[a].w,clip[b].w,clip[c].w})>.01f)) continue;
            auto p=screen(a),q=screen(b),r=screen(c);
            if(std::abs((p.x-q.x)*(p.y-r.y)-(p.y-q.y)*(p.x-r.x))<.01f) continue;
            auto u=XMLoadFloat3(&local[a]);
            auto n=XMVector3Normalize(XMVector3Cross(XMLoadFloat3(&local[b])-u,XMLoadFloat3(&local[c])-u));
            float light=.30f+.70f*std::abs(XMVectorGetX(XMVector3Dot(n,XMVectorSet(-.4f,.78f,-.46f,0))));
            auto ink=ghost ? IM_COL32(int(53*light),int(237*light),int(218*light),104) :
                IM_COL32(int(193*light),int(211*light),int(223*light),255);
            faces.push_back({p,q,r,clip[a].z+clip[b].z+clip[c].z,ink});
        }
        std::sort(faces.begin(),faces.end(),[](auto& a,auto& b){return a.depth>b.depth;});
        draw->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
        const auto flags=draw->Flags;
        draw->Flags&=~ImDrawListFlags_AntiAliasedFill;
        for(auto& f:faces) draw->AddTriangleFilled(f.a,f.b,f.c,f.color);
        draw->Flags=flags;
        draw->PopClipRect();
    }
};
}
