#pragma once

#include "compute/svo/rockModifier.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <DirectXMath.h>

namespace compute::svo {
    struct Affine3x4 {
        float m[12] = { 1.0f, 0.0f, 0.0f, 0.0f,
                        0.0f, 1.0f, 0.0f, 0.0f,
                        0.0f, 0.0f, 1.0f, 0.0f };

        float linear(int row, int col) const { return m[row * 4 + col]; }
        float translation(int row) const { return m[row * 4 + 3]; }
    };

    Affine3x4 affineFromTransform(const core::transform& xf);

    Affine3x4 affineCompose(const Affine3x4& parent, const Affine3x4& local);

    DirectX::XMMATRIX affineToMatrix(const Affine3x4& affine);

    Affine3x4 affineInverse(const Affine3x4& a, bool* outSingular = nullptr);

    DirectX::XMFLOAT3 affineTransformPoint(const Affine3x4& a, const DirectX::XMFLOAT3& p);

    float affineLipschitz(const Affine3x4& objectToWorld);

    float affineMaxScale(const Affine3x4& objectToWorld);

    WorldBounds boundsHull(const WorldBounds& a, const WorldBounds& b);

    WorldBounds boundsIntersection(const WorldBounds& a, const WorldBounds& b);

    WorldBounds boundsDilate(const WorldBounds& a, float d);

    bool boundsOverlap(const WorldBounds& a, const WorldBounds& b);

    bool boundsContains(const WorldBounds& a, const DirectX::XMFLOAT3& p);

    float boundsDiagonal(const WorldBounds& a);

    float csgReach(core::VoxelBlendMode mode, float band, float k);

    float csgInfluenceDilation(core::VoxelBlendMode mode, float band, float k);

    WorldBounds sphereSolidBounds(const core::VoxelSphereComponent& sphere,
                                  const Affine3x4& objectToWorld, float band);

    WorldBounds rockSolidBounds(const core::VoxelRockComponent& rock,
                                const Affine3x4& objectToWorld, float band);

    WorldBounds boxSolidBounds(const core::VoxelBoxComponent& box,
                               const Affine3x4& objectToWorld, float band);

    WorldBounds cylinderSolidBounds(const core::VoxelCylinderComponent& cylinder,
                                    const Affine3x4& objectToWorld, float band);

    WorldBounds coneSolidBounds(const core::VoxelConeComponent& cone,
                                const Affine3x4& objectToWorld, float band);

    WorldBounds torusSolidBounds(const core::VoxelTorusComponent& torus,
                                 const Affine3x4& objectToWorld, float band);

    WorldBounds capsuleSolidBounds(const core::VoxelCapsuleComponent& capsule,
                                   const Affine3x4& objectToWorld, float band);

    WorldBounds operatorSolidBounds(core::VoxelBlendMode op,
                                    const WorldBounds& a,
                                    const WorldBounds& b,
                                    float band,
                                    float k);

}
