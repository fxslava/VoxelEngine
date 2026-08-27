#pragma once

// ============================================================================
// THE PROCEDURAL PRIMITIVE CONTRACT.
//
// One authored shape, in WORLD space, answering the three questions the CPU side
// of the engine asks about geometry it has not evaluated yet:
//
//     getBounds()              where could this possibly put matter
//     evaluateSDF(p)           what is the field at this point
//     evaluateAnalyticalLOD()  what is the field's RANGE over this box
//
// The third is the one that is new, and it is what an empty-space oracle actually
// wants. An AABB test can only say "the shape's box touches this box"; an SDF
// interval can say "every point in this box is at least 40 m outside the shape",
// which culls the volume outright. For a sphere that interval is exact in closed
// form -- the distance from a box to a point is a projection, and a sphere's field
// is that distance minus a radius -- so a sphere needs no sampling at any cascade.
// A rock does not have one: its surface is displaced by summed noise, and the only
// honest answer there is supportsAnalyticalLOD() == false and a bounds-derived
// interval that admits it knows nothing about the interior.
//
// ⚠️ THIS IS NOT THE EVALUATOR. The field that actually reaches a voxel is compiled
// to the CsgProgram ISA and run by src/kernels/csg_eval.cu; that is the ONE
// implementation the world is made of. evaluateSDF() here is a host-side oracle for
// culling, picking and tests, and it is a SECOND piece of arithmetic describing the
// same shape -- exactly the hazard csgContracts.h warns about. Treat a disagreement
// between the two as a bug in this file, never as a reason to change the kernel, and
// keep the conservative direction: this may say "matter might be here" when there is
// none, and must NEVER say "nothing here" when there is.
// ============================================================================

#include "compute/svo/csgBounds.h"
#include "compute/svo/csgTree.h"
#include "scene/sceneComponents.h"

#include <DirectXMath.h>
#include <cstdint>
#include <memory>

namespace compute::svo {

    // A conservative range of the signed distance field over a box.
    //
    // `lo` is a lower bound on the field anywhere in the box and `hi` an upper bound.
    // Conservatism runs one way: lo may be smaller than the truth and hi larger, never
    // the reverse, because the consumer culls on `lo > isovalue`.
    struct SdfInterval {
        float lo = -1.0f;
        float hi =  1.0f;

        // True when the primitive solved the range in closed form rather than falling
        // back to its bounding box. Diagnostic -- correctness does not depend on it.
        bool exact = false;

        // Nothing in this box is inside the surface. The only claim the oracle needs.
        bool definitelyOutside(float isovalue = 0.0f) const { return lo > isovalue; }

        bool definitelyInside(float isovalue = 0.0f) const { return hi < isovalue; }

        static SdfInterval unknown() { return SdfInterval{ -1.0f, 1.0f, false }; }
    };

    class IProceduralPrimitive {
    public:
        virtual ~IProceduralPrimitive() = default;

        virtual core::VoxelPrimitiveKind kind() const = 0;

        virtual uint64_t uuid() const = 0;

        // Conservative world-space bounds of the solid, already dilated by the band the
        // tree was built with. Never tighter than the truth.
        virtual WorldBounds getBounds() const = 0;

        // Signed distance at a world point; negative inside. Not required to be a true
        // Euclidean distance -- a Lipschitz-bounded field is what the engine composes --
        // but the SIGN must agree with the kernel.
        virtual float evaluateSDF(const DirectX::XMFLOAT3& world) const = 0;

        // Can this primitive bound its own field over a box without sampling it?
        virtual bool supportsAnalyticalLOD() const { return false; }

        // The field's conservative range over `box`, as seen at `cascade`.
        //
        // `cascade` is the SVO level the query is being asked at. It does not change the
        // shape -- a sphere is a sphere at every cascade -- but it tells a primitive whose
        // detail is scale-dependent (a rock's ridges) how much of its own high frequency
        // the sample rate at that level can even represent, so it may widen the interval
        // rather than pretend to a precision the cascade cannot carry.
        //
        // The default is the honest bounds-only answer: outside the box, definitely
        // outside; overlapping it, unknown.
        virtual SdfInterval evaluateAnalyticalLOD(uint32_t cascade, const WorldBounds& box) const;
    };

    // What a linear map does to a sphere. A sphere maps to a sphere exactly when the map
    // is a rotation times a single scale -- columns mutually orthogonal and of equal
    // length -- and to an ellipsoid otherwise. `sigmaMin`/`sigmaMax` bracket the ellipsoid
    // between two spheres in the general case; they are equal when `uniform`.
    //
    // Split out because affineMaxScale() is a Frobenius norm, which over-states a uniform
    // scale by sqrt(3) -- fine for a bounding box, useless for an interval that wants to
    // claim exactness.
    struct AffineScaleSpan {
        bool  uniform  = false;
        float sigmaMin = 1.0f;
        float sigmaMax = 1.0f;
    };

    AffineScaleSpan affineScaleSpan(const Affine3x4& objectToWorld);

    // Builds the primitive for one CSG node, or nullptr when the node is not a primitive
    // (an operator, a layer, or one whose shape snapshot never filled in).
    //
    // `solidBounds` is the tree's OWN bounds for this node, handed in rather than
    // recomputed: a primitive whose getBounds() disagreed with the tree it came from would
    // be a second answer to a question that already has one. `band` is the tree's
    // CsgTreeContext::bandMetres.
    std::unique_ptr<IProceduralPrimitive> makeProceduralPrimitive(const CsgNode& node,
                                                                  const ResolvedTransform& global,
                                                                  const WorldBounds& solidBounds,
                                                                  float band);

    // ---- the concrete kinds ---------------------------------------------------------
    //
    // Data-only: everything they need is already on CsgNode::shape and the resolved
    // transform, so none of them touches entt and all of them construct in a test.

    // The one with a perfect analytical solution, and the reason the contract has the
    // method at all. Under a non-uniform scale the shape is an ellipsoid rather than a
    // sphere; the exact interval is claimed only when the scale is (near) uniform, and
    // otherwise the radius is bounded by the extreme scales and the interval stays
    // conservative. See the .cpp.
    class SpherePrimitive final : public IProceduralPrimitive {
    public:
        SpherePrimitive(uint64_t uuid, const DirectX::XMFLOAT3& centreWorld,
                        float radiusMin, float radiusMax, float band,
                        const WorldBounds& solidBounds);

        core::VoxelPrimitiveKind kind() const override { return core::VoxelPrimitiveKind::Sphere; }
        uint64_t uuid() const override { return m_uuid; }
        WorldBounds getBounds() const override;
        float evaluateSDF(const DirectX::XMFLOAT3& world) const override;

        bool supportsAnalyticalLOD() const override { return true; }
        SdfInterval evaluateAnalyticalLOD(uint32_t cascade, const WorldBounds& box) const override;

        const DirectX::XMFLOAT3& centre() const { return m_centre; }
        float radius() const { return m_radiusMax; }

    private:
        uint64_t          m_uuid = 0;
        DirectX::XMFLOAT3 m_centre{ 0.0f, 0.0f, 0.0f };

        // Under anisotropic scale the ellipsoid is bracketed by two spheres. Equal when
        // the scale is uniform, which is what makes the interval exact.
        float m_radiusMin = 0.0f;
        float m_radiusMax = 0.0f;
        float m_band      = 0.0f;

        WorldBounds m_bounds;
    };

    // Noise-displaced, so it has no closed form. It reports its bounds honestly and
    // declines the analytical path rather than guessing at an interval.
    class RockPrimitive final : public IProceduralPrimitive {
    public:
        RockPrimitive(uint64_t uuid, const DirectX::XMFLOAT3& centreWorld,
                      float reachRadius, const WorldBounds& solidBounds);

        core::VoxelPrimitiveKind kind() const override { return core::VoxelPrimitiveKind::Rock; }
        uint64_t uuid() const override { return m_uuid; }
        WorldBounds getBounds() const override;
        float evaluateSDF(const DirectX::XMFLOAT3& world) const override;

        // The displacement is summed noise the host does not reproduce. False, and it
        // must stay false unless the host gains the kernel's exact generator.
        bool supportsAnalyticalLOD() const override { return false; }

    private:
        uint64_t          m_uuid = 0;
        DirectX::XMFLOAT3 m_centre{ 0.0f, 0.0f, 0.0f };
        float             m_reachRadius = 0.0f;
        WorldBounds       m_bounds;
    };

    // Box, cylinder and capsule share one implementation: each is exactly described by
    // its world AABB for culling purposes, and none of them claims an analytical LOD yet.
    // Splitting them the moment one needs a real interval is the intended path -- the
    // contract is what makes that a local change.
    class BoundsOnlyPrimitive final : public IProceduralPrimitive {
    public:
        BoundsOnlyPrimitive(uint64_t uuid, core::VoxelPrimitiveKind kind,
                            const WorldBounds& bounds);

        core::VoxelPrimitiveKind kind() const override { return m_kind; }
        uint64_t uuid() const override { return m_uuid; }
        WorldBounds getBounds() const override { return m_bounds; }
        float evaluateSDF(const DirectX::XMFLOAT3& world) const override;

    private:
        uint64_t                 m_uuid = 0;
        core::VoxelPrimitiveKind m_kind = core::VoxelPrimitiveKind::Box;
        WorldBounds              m_bounds;
    };
}
