#pragma once
#include "compute/svo/csgTree.h"
#include "compute/svo/csgProfile.h"
#include "kernels/rock_sdf.cuh"

namespace compute::svo {
inline float primitiveDistance(const CsgNode& node, const ResolvedTransform& frame, DirectX::XMFLOAT3 point) {
    auto p=affineTransformPoint(frame.worldToObject,point);
    const auto& s=node.shape;
    p.x-=s.centre[0]; p.y-=s.centre[1]; p.z-=s.centre[2];
    const float r=std::abs(s.radius), h=std::abs(s.height)*.5f, radial=std::hypot(p.x,p.z);
    const float edge=std::abs(s.cornerRadius);
    using Kind=core::VoxelPrimitiveKind;
    float d=0;
    switch(node.kind) {
    case Kind::Mesh: d=node.meshDistance(p); break;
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

}
