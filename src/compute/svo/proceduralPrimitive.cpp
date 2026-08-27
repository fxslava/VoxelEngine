#include "compute/svo/proceduralPrimitive.h"

#include <algorithm>
#include <cmath>

using DirectX::XMFLOAT3;

namespace compute::svo {
namespace {
    bool usable(float v) { return std::isfinite(v) && v > 1e-6f; }

    // Squared distance from a point to a box; zero inside. The projection this rests on
    // is what makes a sphere's interval exact.
    float distSqPointToBox(const XMFLOAT3& p, const WorldBounds& box) {
        const float dx = std::max({ box.min.x - p.x, 0.0f, p.x - box.max.x });
        const float dy = std::max({ box.min.y - p.y, 0.0f, p.y - box.max.y });
        const float dz = std::max({ box.min.z - p.z, 0.0f, p.z - box.max.z });
        return dx * dx + dy * dy + dz * dz;
    }

    // Squared distance from a point to the FARTHEST corner of a box.
    float farthestDistSqPointToBox(const XMFLOAT3& p, const WorldBounds& box) {
        const float dx = std::max(std::fabs(p.x - box.min.x), std::fabs(p.x - box.max.x));
        const float dy = std::max(std::fabs(p.y - box.min.y), std::fabs(p.y - box.max.y));
        const float dz = std::max(std::fabs(p.z - box.min.z), std::fabs(p.z - box.max.z));
        return dx * dx + dy * dy + dz * dz;
    }
}

    AffineScaleSpan affineScaleSpan(const Affine3x4& objectToWorld) {
        // Columns of the linear part: the images of the object-space basis vectors.
        float col[3][3];
        float len[3];
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 3; ++r) col[c][r] = objectToWorld.linear(r, c);
            len[c] = std::sqrt(col[c][0] * col[c][0] + col[c][1] * col[c][1]
                             + col[c][2] * col[c][2]);
        }

        AffineScaleSpan span;
        if (!usable(len[0]) || !usable(len[1]) || !usable(len[2])) return span;

        span.sigmaMin = std::min({ len[0], len[1], len[2] });
        span.sigmaMax = std::max({ len[0], len[1], len[2] });

        // A rotation times one scale, which is the case a sphere stays a sphere in. Two
        // conditions, and both are needed: equal column lengths alone admit a shear.
        const float tolerance = 1e-4f * span.sigmaMax;
        const bool equalLengths = (span.sigmaMax - span.sigmaMin) <= tolerance;

        bool orthogonal = true;
        for (int a = 0; a < 3 && orthogonal; ++a) {
            for (int b = a + 1; b < 3 && orthogonal; ++b) {
                const float dot = col[a][0] * col[b][0] + col[a][1] * col[b][1]
                                + col[a][2] * col[b][2];
                if (std::fabs(dot) > tolerance * span.sigmaMax) orthogonal = false;
            }
        }

        span.uniform = equalLengths && orthogonal;

        // A shear can stretch further than any column is long, so the column lengths do
        // not bracket a general matrix's singular values. Widen to the Frobenius norm --
        // a true upper bound on sigmaMax -- and shrink the lower end to zero, which is the
        // only bound available without an SVD. Loose, but never wrong in the direction
        // that would cull real geometry.
        if (!span.uniform) {
            float frobeniusSq = 0.0f;
            for (int c = 0; c < 3; ++c) frobeniusSq += len[c] * len[c];
            span.sigmaMax = std::sqrt(frobeniusSq);
            span.sigmaMin = 0.0f;
        }

        return span;
    }

    SdfInterval IProceduralPrimitive::evaluateAnalyticalLOD(uint32_t, const WorldBounds& box) const {
        const WorldBounds own = getBounds();

        // Disjoint boxes are the one thing bounds alone can settle, and it is the answer
        // the oracle is actually asking for. `lo` is deliberately a token positive rather
        // than a distance -- the box says where the shape is, not how far away it is.
        if (own.isEmpty() || box.isEmpty() || !boundsOverlap(own, box)) {
            return SdfInterval{ 1.0f, 1.0f, false };
        }
        return SdfInterval::unknown();
    }

    // ---- sphere ---------------------------------------------------------------------

    SpherePrimitive::SpherePrimitive(uint64_t uuid, const XMFLOAT3& centreWorld,
                                     float radiusMin, float radiusMax, float band,
                                     const WorldBounds& solidBounds)
        : m_uuid(uuid), m_centre(centreWorld),
          m_radiusMin(radiusMin), m_radiusMax(radiusMax), m_band(band),
          m_bounds(solidBounds) {}

    WorldBounds SpherePrimitive::getBounds() const { return m_bounds; }

    float SpherePrimitive::evaluateSDF(const XMFLOAT3& world) const {
        const float dx = world.x - m_centre.x;
        const float dy = world.y - m_centre.y;
        const float dz = world.z - m_centre.z;

        // The OUTER radius, so the field this reports is never more solid than the shape
        // actually is -- the conservative direction for a caller culling on the sign.
        return std::sqrt(dx * dx + dy * dy + dz * dz) - m_radiusMax;
    }

    SdfInterval SpherePrimitive::evaluateAnalyticalLOD(uint32_t, const WorldBounds& box) const {
        if (!usable(m_radiusMax) || box.isEmpty()) return SdfInterval{ 1.0f, 1.0f, false };

        // EXACT, and this is the whole point of the contract. The nearest point of a box
        // to a centre and its farthest corner are both closed form, so the range of
        // (|p - c| - r) over the box is closed form too. No sampling, at any cascade --
        // which is why `cascade` is unused here and a rock's override would need it.
        //
        // The two radii bracket the ellipsoid an anisotropic scale produces: the largest
        // gives the smallest reachable field value and the smallest the largest. They are
        // equal under a rotation-plus-uniform-scale, which is when this is exact.
        // Not `near`/`far`: those are macros from windef.h and the shadowing is a hard
        // error rather than a warning.
        const float nearest   = std::sqrt(distSqPointToBox(m_centre, box));
        const float farthest  = std::sqrt(farthestDistSqPointToBox(m_centre, box));

        SdfInterval interval;
        interval.lo    = nearest  - m_radiusMax - m_band;
        interval.hi    = farthest - m_radiusMin + m_band;
        interval.exact = std::fabs(m_radiusMax - m_radiusMin) <= 1e-4f * m_radiusMax;
        return interval;
    }

    // ---- rock -----------------------------------------------------------------------

    RockPrimitive::RockPrimitive(uint64_t uuid, const XMFLOAT3& centreWorld,
                                 float reachRadius, const WorldBounds& solidBounds)
        : m_uuid(uuid), m_centre(centreWorld), m_reachRadius(reachRadius),
          m_bounds(solidBounds) {}

    WorldBounds RockPrimitive::getBounds() const { return m_bounds; }

    float RockPrimitive::evaluateSDF(const XMFLOAT3& world) const {
        const float dx = world.x - m_centre.x;
        const float dy = world.y - m_centre.y;
        const float dz = world.z - m_centre.z;

        // The OUTER reach, undisplaced: the host does not have the kernel's noise, and
        // inventing one here would be a second rock rather than an approximation of the
        // first. Callers that need the true surface must ask the device; callers culling
        // on the sign get a field that is never more solid than the rock is.
        return std::sqrt(dx * dx + dy * dy + dz * dz) - m_reachRadius;
    }

    // ---- everything else ------------------------------------------------------------

    BoundsOnlyPrimitive::BoundsOnlyPrimitive(uint64_t uuid, core::VoxelPrimitiveKind kind,
                                             const WorldBounds& bounds)
        : m_uuid(uuid), m_kind(kind), m_bounds(bounds) {}

    float BoundsOnlyPrimitive::evaluateSDF(const XMFLOAT3& world) const {
        if (m_bounds.isEmpty()) return 1.0f;

        // Distance to the AABB, which is a lower bound on the distance to the shape inside
        // it: zero anywhere within, so a caller never reads "outside" for a point that
        // could be in the shape.
        return std::sqrt(distSqPointToBox(world, m_bounds));
    }

    // ---- the factory ----------------------------------------------------------------

    std::unique_ptr<IProceduralPrimitive> makeProceduralPrimitive(const CsgNode& node,
                                                                  const ResolvedTransform& global,
                                                                  const WorldBounds& solidBounds,
                                                                  float band) {
        if (!node.isPrimitive || global.singular) return nullptr;
        if (solidBounds.isEmpty()) return nullptr;

        // Box, cylinder and capsule fall through to the bounds-only implementation, which
        // needs no shape snapshot. Only the two analytical kinds below require one.
        const XMFLOAT3 localCentre{ node.shape.centre[0], node.shape.centre[1],
                                    node.shape.centre[2] };
        const XMFLOAT3 centreWorld = affineTransformPoint(global.objectToWorld, localCentre);

        const AffineScaleSpan scale = affineScaleSpan(global.objectToWorld);

        switch (node.kind) {
        case core::VoxelPrimitiveKind::Sphere: {
            const float r = std::fabs(node.shape.radius);
            if (!node.shape.valid || !usable(r)) break;

            return std::make_unique<SpherePrimitive>(node.uuid, centreWorld,
                                                     r * scale.sigmaMin,
                                                     r * scale.sigmaMax,
                                                     band, solidBounds);
        }

        case core::VoxelPrimitiveKind::Rock: {
            const float r = std::fabs(node.shape.radius);
            if (!node.shape.valid || !usable(r)) break;

            // The same reach the tree's own rockSolidBounds() uses, so the two agree about
            // how far the displacement can push the surface.
            const float reach = r * (1.0f + std::fabs(node.shape.ridgeAmplitude))
                              + std::fabs(node.shape.warpStrength);

            return std::make_unique<RockPrimitive>(node.uuid, centreWorld,
                                                   reach * scale.sigmaMax + band,
                                                   solidBounds);
        }

        default:
            break;
        }

        return std::make_unique<BoundsOnlyPrimitive>(node.uuid, node.kind, solidBounds);
    }
}
