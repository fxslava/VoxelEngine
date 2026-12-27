#pragma once

#include "compute/svo/csgProfile.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/terrainAuthoring.h"
#include "editor/editorCamera.h"
#include "kernels/rock_sdf.cuh"

namespace editor::modeling {
using namespace compute::svo;
using DirectX::XMFLOAT3;
struct Ray {
    XMFLOAT3 origin{}, direction{}, point{};
    float range=0, pitch=0;
    TerrainRay result=TerrainRay::Pending;

    XMFLOAT3 at(float t) const {
        return {origin.x+t*direction.x,origin.y+t*direction.y,origin.z+t*direction.z};
    }

    bool aim(const EditorCamera& camera,float ndcX,float ndcY,float fallback) {
        using namespace DirectX;
        if (!camera.screenPointToRay(ndcX,ndcY,origin,direction)) return false;
        const auto d = XMLoadFloat3(&direction);
        range = XMVectorGetX(XMVector3Length(d));
        if (!(range>0)) return false;
        XMStoreFloat3(&direction,XMVector3Normalize(d));
        const auto eye = camera.getPosition();
        XMStoreFloat3(&point,XMVectorMultiplyAdd(XMLoadFloat3(&direction),XMVectorReplicate(fallback),XMLoadFloat3(&eye)));
        return true;
    }

    void cast(const VoxelEditGrid& grid,const TerrainSampler& sample) {
        pitch=grid.pitch;
        TerrainHit hit;
        result=raycastTerrain(grid,sample,{origin.x,origin.y,origin.z},
                              {direction.x,direction.y,direction.z},range,hit,false);
        if (result==TerrainRay::Hit) point={hit.point.x,hit.point.y,hit.point.z};
    }
};

// The first two-sided triangle in the composed voxel field establishes
// visibility. Compare in object space so a cutter can own its back wall.
inline float distance(const CsgNode& node, const ResolvedTransform& frame, XMFLOAT3 point) {
    auto p=affineTransformPoint(frame.worldToObject,point);
    const auto& s=node.shape;
    p.x-=s.centre[0]; p.y-=s.centre[1]; p.z-=s.centre[2];
    const float r=std::abs(s.radius), h=std::abs(s.height)*.5f, radial=std::hypot(p.x,p.z);
    const float edge=std::abs(s.cornerRadius);
    using Kind=core::VoxelPrimitiveKind;
    float d=0;
    switch(node.kind) {
    case Kind::Spline: d=node.splineDistance(p); break;
    case Kind::Sphere: d=std::hypot(radial,p.y)-r; break;
    case Kind::Rock:
        d=rockSdfLocal(p.x,p.y,p.z,r,s.ridgeAmplitude,s.noiseFrequency,s.warpStrength,s.octaves,s.seed);
        break;
    case Kind::Box: {
        const float k=std::min({edge,(.5f*std::abs(s.extents[0])),(.5f*std::abs(s.extents[1])),(.5f*std::abs(s.extents[2]))});
        const float x=std::abs(p.x)-(.5f*std::abs(s.extents[0]))+k,y=std::abs(p.y)-(.5f*std::abs(s.extents[1]))+k,z=std::abs(p.z)-(.5f*std::abs(s.extents[2]))+k;
        d=std::hypot(std::max(x,0.f),std::max(y,0.f),std::max(z,0.f))+std::min(0.f,std::max({x,y,z}))-k;
        break;
    }
    case Kind::Cylinder: {
        const float k=std::min({edge,r,h}), x=radial-r+k, y=std::abs(p.y)-h+k;
        d=std::hypot(std::max(x,0.f),std::max(y,0.f))+std::min(0.f,std::max(x,y))-k;
        break;
    }
    case Kind::Capsule: d=std::hypot(radial,std::max(0.f,std::abs(p.y)-h))-r; break;
    case Kind::Cone:
    case Kind::TruncatedCone: d=sdCappedCone(radial,p.y,h,r,s.upperRadius); break;
    case Kind::Torus: d=std::hypot(radial-r,p.y)-s.upperRadius; break;
    default: return FLT_MAX;
    }
    return d*frame.lipschitz;
}

inline bool clip(const Ray& ray,const WorldBounds& box,float& start,float& end) {
    auto axis=[&](float lo,float hi,float origin,float direction) {
        if (std::abs(direction)<1e-8f) return origin>=lo && origin<=hi;
        float a=(lo-origin)/direction,b=(hi-origin)/direction;
        if(a>b) std::swap(a,b);
        start=std::max(start,a);
        end=std::min(end,b);
        return start<=end;
    };
    return !box.isEmpty() && axis(box.min.x,box.max.x,ray.origin.x,ray.direction.x)
        && axis(box.min.y,box.max.y,ray.origin.y,ray.direction.y)
        && axis(box.min.z,box.max.z,ray.origin.z,ray.direction.z);
}

template<class Locked>
uint64_t pick(const CsgTree& tree,const Ray& ray,bool cycle,uint64_t current,Locked locked) {
    struct Candidate { uint64_t id; bool visible; float score; };
    std::vector<Candidate> hits;
    for(const auto& n : tree.nodes()) {
        if(n.profileOnly || !n.isPrimitive || !n.effectiveEnabled || !n.shape.valid || locked(n.entity)) continue;
        const auto* frame=tree.globalTransform(n.uuid);
        if(!frame || frame->singular) continue;
        float tolerance=ray.pitch*.65f;
        for(auto* a=tree.find(n.parent);a;a=tree.find(a->parent))
            if(core::voxelBlendModeIsSmooth(a->op)) tolerance+=a->blendRadius*.25f;
        const auto bounds=tree.solidBounds(n.uuid);
        if(ray.result==TerrainRay::Hit && boundsContains(boundsDilate(bounds,tolerance),ray.point)) {
            const float error=std::abs(distance(n,*frame,ray.point));
            if(error<=tolerance) {
                hits.push_back({n.uuid,true,error});
                continue;
            }
        }
        // Only the explicit cycle command may select an occluded shape or
        // a cutter whose entire surface lies in air. Reject empty AABB corners.
        float t=0,end=ray.range;
        if(!cycle || !clip(ray,bounds,t,end)) continue;
        const float epsilon=std::max(1e-5f,ray.pitch*.01f);
        for(int i=0;i<256 && t<=end;++i) {
            const float sdf=distance(n,*frame,ray.at(t));
            if(sdf<=epsilon) {
                hits.push_back({n.uuid,false,t});
                break;
            }
            t+=n.kind==core::VoxelPrimitiveKind::Rock ? sdf*.2f : sdf;
        }
    }
    if(hits.empty()) return 0;
    std::sort(hits.begin(),hits.end(),[](auto& a,auto& b) {
        if(a.visible!=b.visible) return a.visible;
        if(a.score!=b.score) return a.score<b.score;
        return a.id<b.id;
    });
    if(cycle) for(size_t i=0;i<hits.size();++i)
        if(hits[i].id==current) return hits[(i+1)%hits.size()].id;
    return hits.front().id;
}
}
