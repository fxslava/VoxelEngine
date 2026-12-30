#pragma once

#include "compute/svo/primitiveDistance.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/terrainAuthoring.h"
#include "editor/editorCamera.h"
#include "editor/inspectionPick.h"
#include "kernels/rock_sdf.cuh"

namespace editor::modeling {
using namespace compute::svo;
using DirectX::XMFLOAT3;
struct Ray {
    XMFLOAT3 origin{}, direction{}, point{}, normal{};
    float range=0, pitch=0;
    TerrainRay result=TerrainRay::Pending;
    InspectionPick inspection{};

    XMFLOAT3 at(float t) const {
        return {origin.x+t*direction.x,origin.y+t*direction.y,origin.z+t*direction.z};
    }

    bool aim(const EditorCamera& camera,float ndcX,float ndcY,float fallback) {
        using namespace DirectX;
        inspection=InspectionPick::capture();
        if (!camera.screenPointToRay(ndcX,ndcY,origin,direction)) return false;
        const auto d = XMLoadFloat3(&direction);
        range = XMVectorGetX(XMVector3Length(d));
        if (!(range>0)) return false;
        XMStoreFloat3(&direction,XMVector3Normalize(d));
        const auto eye = camera.getPosition();
        XMStoreFloat3(&point,XMVectorMultiplyAdd(XMLoadFloat3(&direction),XMVectorReplicate(fallback),XMLoadFloat3(&eye)));
        return true;
    }

    void cast(const VoxelEditGrid& grid,const TerrainSampler& sample,bool withNormal=false) {
        pitch=grid.pitch;
        TerrainHit hit;
        result=inspection.cast(grid,sample,{origin.x,origin.y,origin.z},
                              {direction.x,direction.y,direction.z},range,hit,withNormal);
        if(result==TerrainRay::Hit && withNormal) normal={hit.normal.x,hit.normal.y,hit.normal.z};
        if (result==TerrainRay::Hit) point={hit.point.x,hit.point.y,hit.point.z};
    }
};

// The first two-sided triangle in the composed voxel field establishes
// visibility. Compare in object space so a cutter can own its back wall.
inline float distance(const CsgNode& node, const ResolvedTransform& frame, XMFLOAT3 point) {
    return primitiveDistance(node,frame,point);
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
            const auto p=ray.at(t);
            const float sdf=distance(n,*frame,p);
            if(sdf<=epsilon && ray.inspection.retains({p.x,p.y,p.z})) {
                hits.push_back({n.uuid,false,t});
                break;
            }
            t+=std::max(epsilon,n.kind==core::VoxelPrimitiveKind::Rock ? sdf*.2f : sdf);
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
