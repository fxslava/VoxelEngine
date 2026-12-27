#include "compute/svo/csgBounds.h"

#include <algorithm>
#include <cmath>

using namespace DirectX;

namespace compute::svo {
namespace {
    inline bool usable(float v) {
        return v > 0.0f && std::isfinite(v);
    }

    inline bool finite3(const XMFLOAT3& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }

    inline float rowNormL2(const Affine3x4& a, int row) {
        const float x = a.linear(row, 0);
        const float y = a.linear(row, 1);
        const float z = a.linear(row, 2);
        return std::sqrt(x * x + y * y + z * z);
    }

    inline WorldBounds boxFromExtent(const XMFLOAT3& centre, const float extent[3], float band) {
        WorldBounds bounds;
        if (!finite3(centre)) return bounds;

        const float pad = std::isfinite(band) ? std::max(band, 0.0f) : 0.0f;
        const float c[3] = { centre.x, centre.y, centre.z };

        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(extent[axis])) return WorldBounds{};
        }

        bounds.min = { c[0] - extent[0] - pad, c[1] - extent[1] - pad, c[2] - extent[2] - pad };
        bounds.max = { c[0] + extent[0] + pad, c[1] + extent[1] + pad, c[2] + extent[2] + pad };
        return bounds;
    }

    WorldBounds ellipsoidBounds(float reach, const XMFLOAT3& centreOffset,
                                const Affine3x4& objectToWorld, float band) {
        if (!usable(reach) || !finite3(centreOffset)) return WorldBounds{};

        const XMFLOAT3 centre = affineTransformPoint(objectToWorld, centreOffset);

        const float extent[3] = {
            reach * rowNormL2(objectToWorld, 0),
            reach * rowNormL2(objectToWorld, 1),
            reach * rowNormL2(objectToWorld, 2),
        };
        return boxFromExtent(centre, extent, band);
    }

}

Affine3x4 affineFromTransform(const core::transform& xf) {
    Affine3x4 out;

    XMFLOAT4X4 m;
    XMStoreFloat4x4(&m, xf.getMatrix());

    out.m[0]  = m._11; out.m[1]  = m._21; out.m[2]  = m._31; out.m[3]  = m._41;
    out.m[4]  = m._12; out.m[5]  = m._22; out.m[6]  = m._32; out.m[7]  = m._42;
    out.m[8]  = m._13; out.m[9]  = m._23; out.m[10] = m._33; out.m[11] = m._43;

    return out;
}

XMMATRIX affineToMatrix(const Affine3x4& affine) {
    return XMMatrixSet(
        affine.linear(0, 0), affine.linear(1, 0), affine.linear(2, 0), 0.0f,
        affine.linear(0, 1), affine.linear(1, 1), affine.linear(2, 1), 0.0f,
        affine.linear(0, 2), affine.linear(1, 2), affine.linear(2, 2), 0.0f,
        affine.translation(0), affine.translation(1), affine.translation(2), 1.0f);
}

Affine3x4 affineCompose(const Affine3x4& parent, const Affine3x4& local) {
    Affine3x4 out;

    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < 3; ++k) {
                sum += parent.linear(row, k) * local.linear(k, col);
            }
            out.m[row * 4 + col] = sum;
        }

        float t = parent.translation(row);
        for (int k = 0; k < 3; ++k) {
            t += parent.linear(row, k) * local.translation(k);
        }
        out.m[row * 4 + 3] = t;
    }

    return out;
}

Affine3x4 affineInverse(const Affine3x4& a, bool* outSingular) {
    if (outSingular) *outSingular = false;

    const float m00 = a.linear(0, 0), m01 = a.linear(0, 1), m02 = a.linear(0, 2);
    const float m10 = a.linear(1, 0), m11 = a.linear(1, 1), m12 = a.linear(1, 2);
    const float m20 = a.linear(2, 0), m21 = a.linear(2, 1), m22 = a.linear(2, 2);

    const float c00 =  (m11 * m22 - m12 * m21);
    const float c01 = -(m10 * m22 - m12 * m20);
    const float c02 =  (m10 * m21 - m11 * m20);

    const float det = m00 * c00 + m01 * c01 + m02 * c02;

    if (!std::isfinite(det) || std::fabs(det) < 1e-12f) {
        if (outSingular) *outSingular = true;
        return Affine3x4{};
    }

    const float inv = 1.0f / det;

    Affine3x4 out;
    out.m[0] = c00 * inv;
    out.m[1] = -(m01 * m22 - m02 * m21) * inv;
    out.m[2] =  (m01 * m12 - m02 * m11) * inv;

    out.m[4] = c01 * inv;
    out.m[5] =  (m00 * m22 - m02 * m20) * inv;
    out.m[6] = -(m00 * m12 - m02 * m10) * inv;

    out.m[8]  = c02 * inv;
    out.m[9]  = -(m00 * m21 - m01 * m20) * inv;
    out.m[10] =  (m00 * m11 - m01 * m10) * inv;

    for (int row = 0; row < 3; ++row) {
        float t = 0.0f;
        for (int k = 0; k < 3; ++k) {
            t -= out.linear(row, k) * a.translation(k);
        }
        out.m[row * 4 + 3] = t;
    }

    return out;
}

XMFLOAT3 affineTransformPoint(const Affine3x4& a, const XMFLOAT3& p) {
    return XMFLOAT3{
        a.linear(0, 0) * p.x + a.linear(0, 1) * p.y + a.linear(0, 2) * p.z + a.translation(0),
        a.linear(1, 0) * p.x + a.linear(1, 1) * p.y + a.linear(1, 2) * p.z + a.translation(1),
        a.linear(2, 0) * p.x + a.linear(2, 1) * p.y + a.linear(2, 2) * p.z + a.translation(2),
    };
}

float affineLipschitz(const Affine3x4& objectToWorld) {
    bool singular = false;
    const Affine3x4 worldToObject = affineInverse(objectToWorld, &singular);
    if (singular) return 1.0f;

    // Upper-bound ||inverse||^2 by the maximum absolute row sum of
    // inverse * inverse^T. Exact for orthogonal object axes (including
    // identity), conservative for shear. A Frobenius bound widened even
    // an unscaled sphere's density band by sqrt(3), past its culling box.
    float upper = 0.0f;
    for (int i = 0; i < 3; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < 3; ++j) {
            float dot = 0.0f;
            for (int k = 0; k < 3; ++k)
                dot += worldToObject.linear(i, k) * worldToObject.linear(j, k);
            sum += std::fabs(dot);
        }
        upper = std::max(upper, sum);
    }
    const float norm = std::sqrt(upper);
    return usable(norm) ? 1.0f / norm : 1.0f;
}

float affineMaxScale(const Affine3x4& objectToWorld) {
    float frobeniusSq = 0.0f;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            const float v = objectToWorld.linear(row, col);
            frobeniusSq += v * v;
        }
    }

    const float frobenius = std::sqrt(frobeniusSq);
    return usable(frobenius) ? frobenius : 1.0f;
}

WorldBounds boundsHull(const WorldBounds& a, const WorldBounds& b) {
    if (a.isEmpty()) return b;
    if (b.isEmpty()) return a;

    WorldBounds out;
    out.min = { std::min(a.min.x, b.min.x), std::min(a.min.y, b.min.y), std::min(a.min.z, b.min.z) };
    out.max = { std::max(a.max.x, b.max.x), std::max(a.max.y, b.max.y), std::max(a.max.z, b.max.z) };
    return out;
}

WorldBounds boundsIntersection(const WorldBounds& a, const WorldBounds& b) {
    if (a.isEmpty() || b.isEmpty()) return WorldBounds{};

    WorldBounds out;
    out.min = { std::max(a.min.x, b.min.x), std::max(a.min.y, b.min.y), std::max(a.min.z, b.min.z) };
    out.max = { std::min(a.max.x, b.max.x), std::min(a.max.y, b.max.y), std::min(a.max.z, b.max.z) };

    return out;
}

WorldBounds boundsDilate(const WorldBounds& a, float d) {
    if (a.isEmpty()) return a;
    if (!(d > 0.0f) || !std::isfinite(d)) return a;

    WorldBounds out;
    out.min = { a.min.x - d, a.min.y - d, a.min.z - d };
    out.max = { a.max.x + d, a.max.y + d, a.max.z + d };
    return out;
}

bool boundsOverlap(const WorldBounds& a, const WorldBounds& b) {
    if (a.isEmpty() || b.isEmpty()) return false;

    return a.min.x <= b.max.x && a.max.x >= b.min.x
        && a.min.y <= b.max.y && a.max.y >= b.min.y
        && a.min.z <= b.max.z && a.max.z >= b.min.z;
}

bool boundsContains(const WorldBounds& a, const XMFLOAT3& p) {
    if (a.isEmpty()) return false;

    return p.x >= a.min.x && p.x <= a.max.x
        && p.y >= a.min.y && p.y <= a.max.y
        && p.z >= a.min.z && p.z <= a.max.z;
}

float boundsDiagonal(const WorldBounds& a) {
    if (a.isEmpty()) return 0.0f;

    const float dx = a.max.x - a.min.x;
    const float dy = a.max.y - a.min.y;
    const float dz = a.max.z - a.min.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

float csgReach(core::VoxelBlendMode mode, float band, float k) {
    const bool smooth = (mode == core::VoxelBlendMode::SmoothUnion)
                     || (mode == core::VoxelBlendMode::SmoothSubtract);
    return smooth ? (band + std::max(k, 0.0f)) : band;
}

float csgInfluenceDilation(core::VoxelBlendMode mode, float band, float k) {
    const float dilation = csgReach(mode, band, k) - band;
    return (dilation > 0.0f && std::isfinite(dilation)) ? dilation : 0.0f;
}

WorldBounds sphereSolidBounds(const core::VoxelSphereComponent& sphere,
                              const Affine3x4& objectToWorld, float band) {
    return ellipsoidBounds(std::fabs(sphere.radius), sphere.centreOffset, objectToWorld, band);
}

WorldBounds rockSolidBounds(const core::VoxelRockComponent& rock,
                            const Affine3x4& objectToWorld, float band) {
    const float radius = std::fabs(rock.radius);
    if (!usable(radius)) return WorldBounds{};

    const float reach = radius * (1.0f + std::fabs(rock.ridgeAmplitude))
                      + std::fabs(rock.warpStrength);

    return ellipsoidBounds(reach, XMFLOAT3{ 0.0f, 0.0f, 0.0f }, objectToWorld, band);
}

WorldBounds boxSolidBounds(const core::VoxelBoxComponent& box,
                           const Affine3x4& objectToWorld, float band) {
    const float e[3] = { std::fabs(box.extents.x) * 0.5f,
                         std::fabs(box.extents.y) * 0.5f,
                         std::fabs(box.extents.z) * 0.5f };

    if (!std::isfinite(e[0]) || !std::isfinite(e[1]) || !std::isfinite(e[2])
        || !finite3(box.centreOffset)) {
        return WorldBounds{};
    }
    if (!usable(e[0] + e[1] + e[2])) return WorldBounds{};

    const XMFLOAT3 centre = affineTransformPoint(objectToWorld, box.centreOffset);

    float extent[3];
    for (int axis = 0; axis < 3; ++axis) {
        extent[axis] = e[0] * std::fabs(objectToWorld.linear(axis, 0))
                     + e[1] * std::fabs(objectToWorld.linear(axis, 1))
                     + e[2] * std::fabs(objectToWorld.linear(axis, 2));
    }

    return boxFromExtent(centre, extent, band);
}

WorldBounds cylinderSolidBounds(const core::VoxelCylinderComponent& cylinder,
                                const Affine3x4& objectToWorld, float band) {
    const float radius = std::fabs(cylinder.radius);
    const float half   = std::fabs(cylinder.height) * 0.5f;

    if (!std::isfinite(radius) || !std::isfinite(half) || !finite3(cylinder.centreOffset)) {
        return WorldBounds{};
    }
    if (!usable(radius + half)) return WorldBounds{};

    const XMFLOAT3 centre = affineTransformPoint(objectToWorld, cylinder.centreOffset);

    float extent[3];
    for (int axis = 0; axis < 3; ++axis) {
        const float ax = objectToWorld.linear(axis, 0);
        const float ay = objectToWorld.linear(axis, 1);
        const float az = objectToWorld.linear(axis, 2);

        extent[axis] = half * std::fabs(ay)
                     + radius * std::sqrt(ax * ax + az * az);
    }

    return boxFromExtent(centre, extent, band);
}

WorldBounds coneSolidBounds(const core::VoxelConeComponent& cone,
                             const Affine3x4& a, float band) {
    if (!usable(cone.height) || !finite3(cone.centreOffset)
        || !(cone.lowerRadius >= 0) || !(cone.upperRadius >= 0)
        || !usable(cone.lowerRadius + cone.upperRadius)) return {};
    // The volume is the convex hull of its two end discs. Project each
    // disc onto the world axes, including a zero-radius endpoint.
    WorldBounds hull;
    for (int end = 0; end < 2; ++end) {
        auto center = cone.centreOffset;
        center.y += (end ? 0.5f : -0.5f) * cone.height;
        const float radius = end ? cone.upperRadius : cone.lowerRadius;
        float extent[3];
        for (int i = 0; i < 3; ++i) {
            const float x = a.linear(i, 0), z = a.linear(i, 2);
            extent[i] = radius * std::sqrt(x*x + z*z);
        }
        hull = boundsHull(hull, boxFromExtent(affineTransformPoint(a, center), extent, band));
    }
    return hull;
}

WorldBounds torusSolidBounds(const core::VoxelTorusComponent& torus,
                              const Affine3x4& a, float band) {
    if (!usable(torus.majorRadius) || !usable(torus.minorRadius)
        || !finite3(torus.centreOffset)) return {};
    float extent[3];
    for (int i = 0; i < 3; ++i) {
        const float x = a.linear(i, 0), z = a.linear(i, 2);
        extent[i] = torus.majorRadius * std::sqrt(x*x + z*z) + torus.minorRadius * rowNormL2(a, i);
    }
    return boxFromExtent(affineTransformPoint(a, torus.centreOffset), extent, band);
}

WorldBounds capsuleSolidBounds(const core::VoxelCapsuleComponent& capsule,
                               const Affine3x4& objectToWorld, float band) {
    const float radius = std::fabs(capsule.radius);
    const float half   = std::fabs(capsule.height) * 0.5f;

    if (!std::isfinite(radius) || !std::isfinite(half) || !finite3(capsule.centreOffset)) {
        return WorldBounds{};
    }
    if (!usable(radius + half)) return WorldBounds{};

    const XMFLOAT3 centre = affineTransformPoint(objectToWorld, capsule.centreOffset);

    float extent[3];
    for (int axis = 0; axis < 3; ++axis) {
        extent[axis] = half * std::fabs(objectToWorld.linear(axis, 1))
                     + radius * rowNormL2(objectToWorld, axis);
    }

    return boxFromExtent(centre, extent, band);
}

WorldBounds operatorSolidBounds(core::VoxelBlendMode op,
                                const WorldBounds& a,
                                const WorldBounds& b,
                                float ,
                                float k) {
    switch (op) {
    case core::VoxelBlendMode::Union:
        return boundsHull(a, b);

    case core::VoxelBlendMode::SmoothUnion:
        return boundsDilate(boundsHull(a, b), std::max(k, 0.0f));

    case core::VoxelBlendMode::Subtract:
    case core::VoxelBlendMode::SmoothSubtract:
        return a;

    case core::VoxelBlendMode::Intersect:
        return boundsIntersection(a, b);

    case core::VoxelBlendMode::Count:
    default:
        return boundsHull(a, b);
    }
}

}
