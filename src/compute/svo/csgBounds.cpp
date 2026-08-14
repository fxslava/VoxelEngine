#include "compute/svo/csgBounds.h"

#include <algorithm>
#include <cmath>

using namespace DirectX;

namespace compute::svo {

namespace {

    /// True for a finite, strictly positive dimension. Folded through fabs by
    /// every caller first: a negative authored amplitude is a legal field (it
    /// carves inward instead of outward) and its reach is still symmetric, so
    /// the bound stays conservative. NaN fails, which is the point -- a NaN
    /// extent would produce a box that compares false against everything and
    /// prunes the node out of every chunk.
    inline bool usable(float v) {
        return v > 0.0f && std::isfinite(v);
    }

    inline bool finite3(const XMFLOAT3& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }

    /// L2 norm of row `i` of the linear part -- the support of a unit sphere
    /// along world axis i, by Cauchy-Schwarz.
    inline float rowNormL2(const Affine3x4& a, int row) {
        const float x = a.linear(row, 0);
        const float y = a.linear(row, 1);
        const float z = a.linear(row, 2);
        return std::sqrt(x * x + y * y + z * z);
    }

    /// Assembles a box from a world centre and a per-axis half-extent, with the
    /// band folded in. One place rather than five copies, because the band is
    /// exactly the term a copy forgets.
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

    /// The ellipsoid case, shared by the sphere and the rock: a local sphere of
    /// `reach` about `centreOffset`, carried through the affine. Extracted for
    /// the reason ellipsoidWorldBounds() was extracted from its two callers --
    /// the two subtleties (the local centre going through the FULL affine, and
    /// the Cauchy-Schwarz support) are both silent when wrong.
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

} // namespace

// ============================================================================
// THE AFFINE
// ============================================================================
Affine3x4 affineFromTransform(const core::transform& xf) {
    Affine3x4 out;

    XMFLOAT4X4 m;
    XMStoreFloat4x4(&m, xf.getMatrix());

    // DirectXMath is row-vector (v' = v * M), so the affine ROWS this struct
    // multiplies by are the COLUMNS of the stored matrix. This is the same
    // transposition makeRockGpuParams() writes out by hand, and writing the
    // rows in storage order instead is the transpose -- an object rotated the
    // wrong way about every axis at once.
    out.m[0]  = m._11; out.m[1]  = m._21; out.m[2]  = m._31; out.m[3]  = m._41;
    out.m[4]  = m._12; out.m[5]  = m._22; out.m[6]  = m._32; out.m[7]  = m._42;
    out.m[8]  = m._13; out.m[9]  = m._23; out.m[10] = m._33; out.m[11] = m._43;

    return out;
}

XMMATRIX affineToMatrix(const Affine3x4& affine) {
    // linear(row, col) is stored._(col+1)(row+1) -- see affineFromTransform(),
    // which is where that relationship is established. XMMatrixSet takes its
    // arguments in storage order, row by row, so each row below reads DOWN a
    // column of the affine.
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

        // The translation is the parent's linear part applied to the child's
        // offset, plus the parent's own offset -- NOT the two offsets added.
        // Adding them is the bug that looks correct until a parent is scaled or
        // rotated, at which point every child drifts by a factor of that
        // transform.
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

    // The same threshold makeRockGpuParams() refuses at, and for the same
    // reason: a zero scale on any axis is authorable through the inspector, and
    // the alternative to refusing is a matrix of infinities reaching the grid
    // maths.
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

    // t' = -inv(L) * t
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

    float frobeniusSq = 0.0f;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            const float v = worldToObject.linear(row, col);
            frobeniusSq += v * v;
        }
    }

    const float frobenius = std::sqrt(frobeniusSq);
    if (!usable(frobenius)) return 1.0f;

    return 1.0f / frobenius;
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

// ============================================================================
// THE LATTICE
// ============================================================================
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

    // Disjoint boxes produce an inverted result here, which IS the empty box by
    // WorldBounds' own convention -- so there is nothing to normalise and
    // isEmpty() already reports it correctly.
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

// ============================================================================
// THE REACH MIRROR
//
// Kept structurally identical to densityCsgReach() in density_csg.cuh -- same
// branch, same fmax, same order -- rather than merely numerically equal, so a
// change to one is visibly a change to the other in review. test_csg_bounds.cpp
// sweeps the pair.
// ============================================================================
float csgReach(core::VoxelBlendMode mode, float band, float k) {
    const bool smooth = (mode == core::VoxelBlendMode::SmoothUnion)
                     || (mode == core::VoxelBlendMode::SmoothSubtract);
    return smooth ? (band + std::max(k, 0.0f)) : band;
}

float csgInfluenceDilation(core::VoxelBlendMode mode, float band, float k) {
    const float dilation = csgReach(mode, band, k) - band;
    return (dilation > 0.0f && std::isfinite(dilation)) ? dilation : 0.0f;
}

// ============================================================================
// PRIMITIVES
// ============================================================================
WorldBounds sphereSolidBounds(const core::VoxelSphereComponent& sphere,
                              const Affine3x4& objectToWorld, float band) {
    return ellipsoidBounds(std::fabs(sphere.radius), sphere.centreOffset, objectToWorld, band);
}

WorldBounds rockSolidBounds(const core::VoxelRockComponent& rock,
                            const Affine3x4& objectToWorld, float band) {
    const float radius = std::fabs(rock.radius);
    if (!usable(radius)) return WorldBounds{};

    // The rock's surface is NOT at `radius`. Ridged noise pushes it outward by
    // up to ridgeAmplitude * radius, and the domain warp displaces the sample
    // point by up to warpStrength before the ridges are evaluated at all.
    // Bounding by the radius alone leaves the outermost ridges outside the chunk
    // set, and the rock comes out with its spikes cleanly sliced off at the
    // chunk planes. Same expression as rockWorldBounds(), deliberately.
    const float reach = radius * (1.0f + std::fabs(rock.ridgeAmplitude))
                      + std::fabs(rock.warpStrength);

    // The rock has no centreOffset; its local centre is the origin of its frame.
    return ellipsoidBounds(reach, XMFLOAT3{ 0.0f, 0.0f, 0.0f }, objectToWorld, band);
}

WorldBounds boxSolidBounds(const core::VoxelBoxComponent& box,
                           const Affine3x4& objectToWorld, float band) {
    // HALVED HERE AND NOWHERE ELSE ON THIS PATH. `extents` is the full span; the
    // support arithmetic below, like every closed-form SDF, is written about the
    // origin and wants half.
    const float e[3] = { std::fabs(box.extents.x) * 0.5f,
                         std::fabs(box.extents.y) * 0.5f,
                         std::fabs(box.extents.z) * 0.5f };

    // Every extent finite, at least one non-zero. A box with a zero extent on
    // one axis is a legal (if unmeshable) quad and still has a support box; a
    // box with all three zero has no support at all.
    if (!std::isfinite(e[0]) || !std::isfinite(e[1]) || !std::isfinite(e[2])
        || !finite3(box.centreOffset)) {
        return WorldBounds{};
    }
    if (!usable(e[0] + e[1] + e[2])) return WorldBounds{};

    const XMFLOAT3 centre = affineTransformPoint(objectToWorld, box.centreOffset);

    // L1 ON THE EXTENTS, not L2. The support of a box along world axis i is
    // sum_k e_k * |M[i][k]| -- the extreme point is a CORNER, so every axis
    // contributes its full half-extent. The ellipsoid's sqrt(sum(...)^2) would
    // under-estimate by up to sqrt(3) on a 45-degree-rotated cube, and an
    // under-estimate is the one error direction this file forbids.
    //
    // THE CORNER RADIUS DOES NOT APPEAR, and its absence is load-bearing rather
    // than an omission: the rounded form is sdBox(p, half - r) - r, which rounds
    // INWARD. The outer size stays exactly `extents`, so a rounded box is a
    // SUBSET of the hard one and needs no extra room. Adding a term here would
    // be slack that never closes.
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

    // MIXED NORMS, and the split follows the shape rather than convenience: the
    // cylinder is a segment along local +Y swept by a disc in the local XZ
    // plane. The segment contributes L1 on its own axis (column 1); the disc
    // contributes L2 over the two axes it spans (columns 0 and 2). Using one
    // norm for both is wrong in one direction or the other for every rotation
    // but the identity.
    //
    // The corner radius is absent for the same reason as the box's: it rounds
    // inward, so the rounded cylinder fits inside the hard one.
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

WorldBounds capsuleSolidBounds(const core::VoxelCapsuleComponent& capsule,
                               const Affine3x4& objectToWorld, float band) {
    const float radius = std::fabs(capsule.radius);
    const float half   = std::fabs(capsule.height) * 0.5f;

    if (!std::isfinite(radius) || !std::isfinite(half) || !finite3(capsule.centreOffset)) {
        return WorldBounds{};
    }
    if (!usable(radius + half)) return WorldBounds{};

    const XMFLOAT3 centre = affineTransformPoint(objectToWorld, capsule.centreOffset);

    // L1 on the segment, L2 on the caps. A capsule is the Minkowski sum of a
    // local +/-Y segment and a sphere, and the support of a sum is the sum of
    // the supports -- so the two terms are exactly the segment's and the
    // sphere's, each under its own norm. halfHeight = 0 degenerates to the
    // sphere case correctly, with no branch.
    float extent[3];
    for (int axis = 0; axis < 3; ++axis) {
        extent[axis] = half * std::fabs(objectToWorld.linear(axis, 1))
                     + radius * rowNormL2(objectToWorld, axis);
    }

    return boxFromExtent(centre, extent, band);
}

// ============================================================================
// THE OPERATOR ALGEBRA
// ============================================================================
WorldBounds operatorSolidBounds(core::VoxelBlendMode op,
                                const WorldBounds& a,
                                const WorldBounds& b,
                                float /*band*/,
                                float k) {
    switch (op) {
    case core::VoxelBlendMode::Union:
        // d = min(dA,dB), so { d <= band } is exactly the union of the two solid
        // sets. The hull of the two boxes is the tightest AABB over that.
        return boundsHull(a, b);

    case core::VoxelBlendMode::SmoothUnion:
        // smin(a,b,k) >= min(a,b) - k/4, so the tight dilation is k/4. `k` is
        // used instead, deliberately: it is what csgReach() returns and what the
        // kernel's per-voxel early-out will skip by, and the invariant that the
        // two agree is worth more than the factor of four. Over-estimating is
        // free correctness; disagreeing is a hairline crack on a chunk plane.
        return boundsDilate(boundsHull(a, b), std::max(k, 0.0f));

    case core::VoxelBlendMode::Subtract:
    case core::VoxelBlendMode::SmoothSubtract:
        // THE COUNTER-INTUITIVE ROW, AND THE ONE MOST LIKELY TO BE "FIXED".
        //
        // d = max(dA, -dB) >= dA, and smax(a,b,k) >= max(a,b) >= a. Either way
        // the result's solid set is a SUBSET of A's, unconditionally, for any B
        // whatsoever -- including a B a kilometre wide. B cannot enlarge the
        // result, ever, so B's box does not enter.
        //
        // The smooth variant is NOT dilated either: the fillet a smooth subtract
        // cuts is INSIDE A. It rounds the wall; it does not push it outward.
        // Dilating here would be pure waste, and waste that reads as correctness
        // to anyone who pattern-matches it against the SmoothUnion row above.
        return a;

    case core::VoxelBlendMode::Intersect:
        // d = max(dA,dB) >= both, so the solid set is contained in BOTH. Empty
        // when they are disjoint, which boundsIntersection() already produces --
        // and which is the whole difference between this row and the two above.
        return boundsIntersection(a, b);

    case core::VoxelBlendMode::Count:
    default:
        // Unreachable through toVoxelBlendMode(), which clamps. Folded to Union
        // rather than asserted, matching the stance the enum's own converter
        // takes: this value can arrive from a hand-edited .scene file.
        return boundsHull(a, b);
    }
}

} // namespace compute::svo
