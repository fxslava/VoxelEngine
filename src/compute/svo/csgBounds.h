/**
 * @file csgBounds.h
 * @brief The bounds algebra the CSG tree is pruned with, and the affine the
 *        transform cascade composes into.
 *
 * Two things live here, together because the second is what the first is
 * evaluated against:
 *
 *   Affine3x4      a composed object->world transform that is NOT a TRS triple.
 *   WorldBounds    algebra -- hull, intersection, dilation -- plus one support
 *                  function per primitive, taken under an Affine3x4.
 *
 * No CUDA, no SvoManager, no page allocation, exactly as rockModifier.h next
 * door: this is geometry, and keeping it free of the dispatch is what lets it be
 * unit-tested on a machine with no GPU (tests/suites/test_csg_bounds.cpp).
 *
 * ============================================================================
 * THE ONE ERROR DIRECTION THAT MATTERS
 * ============================================================================
 *
 * Every bound produced here is a CONSERVATIVE OVER-ESTIMATE. The compiler is
 * allowed to keep a node it did not need -- slower, still correct -- and is
 * never allowed to drop one it did.
 *
 * An under-estimate is silent. It does not crash, it does not fail to mesh: it
 * produces a world where a shape is present in some chunks and missing in
 * others, with the discontinuity landing exactly on a chunk plane, which reads
 * as a mesher bug and is not one. Anything added to this file gets the same
 * treatment, and tests/suites/test_csg_bounds.cpp is where that is enforced by
 * sampling rather than by argument.
 *
 * @see docs/astCsg/design.md §2 for the derivations, §9 for the cascade.
 */

#pragma once

#include "compute/svo/rockModifier.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <DirectXMath.h>

namespace compute::svo {

    // ========================================================================
    // THE COMPOSED TRANSFORM
    //
    // WHY A MATRIX AND NOT A TRS TRIPLE.
    //
    // TRS o TRS is not TRS. A parent with a non-uniform scale above a rotated
    // child composes to a matrix carrying SHEAR, and (position, rotation, scale)
    // has nowhere to put it. This codebase already knows -- core::transform's
    // eulerFromRotationMatrix() carries the warning in as many words: the matrix
    // "must be a pure rotation. Decompose the scale out first". Round-tripping a
    // composed global back through TRS silently drops the shear, and the symptom
    // is a child that is subtly the wrong shape only when its parent is both
    // scaled and rotated -- rare enough to escape review, common enough to ship.
    //
    // WHY 3x4 AND NOT 4x4. This is already the engine's wire format: the GPU
    // contract is `float worldToLocal[12]`, a row-major 3x4 affine
    // (rockContracts.h), which makeRockGpuParams() produces today by inverting a
    // TRS and transposing it. Caching the composed affine in that layout does
    // not add a conversion -- it removes one.
    // ========================================================================

    /**
     * @brief A 3x4 affine, row-major, in the COLUMN-VECTOR convention:
     *
     *     out[i] = m[4i+0]*p.x + m[4i+1]*p.y + m[4i+2]*p.z + m[4i+3]
     *
     * Byte-identical in meaning to RockGpuParams::worldToLocal, deliberately:
     * the resolved transform can be memcpy'd into a leaf's param block with no
     * transpose in between, and there is one convention in the engine rather
     * than two that must agree.
     *
     * NOTE THIS IS THE TRANSPOSE OF HOW DirectXMath STORES A MATRIX.
     * DirectXMath is row-vector (v' = v * M), so the affine rows here are the
     * COLUMNS of an XMFLOAT4X4. fromTransform() below is the only place that
     * conversion is written; getting it wrong produces a shape rotated the wrong
     * way about every axis at once, which is at least loud.
     *
     * Row `i` of the 3x3 linear part is `M[i][*]` in the design's notation, and
     * is what every support function in this file takes its norm over.
     */
    struct Affine3x4 {
        float m[12] = { 1.0f, 0.0f, 0.0f, 0.0f,
                        0.0f, 1.0f, 0.0f, 0.0f,
                        0.0f, 0.0f, 1.0f, 0.0f };

        /// Linear-part element (row, col). Translation is column 3.
        float linear(int row, int col) const { return m[row * 4 + col]; }
        float translation(int row) const { return m[row * 4 + 3]; }
    };

    /// The 3x4 affine of a TRS triple: scale, then rotation, then translation,
    /// composed exactly as core::transform::getMatrix() composes them, so a
    /// bound taken here can never disagree with where the object is drawn.
    Affine3x4 affineFromTransform(const core::transform& xf);

    /**
     * @brief `parent` applied AFTER `local` -- i.e. the child's object->world
     *        when `local` is authored in `parent`'s frame.
     *
     * The whole cascade is this function in a loop. Order matters and is not
     * symmetric; composing the other way puts a child at its parent's offset
     * scaled by its own transform, which looks almost right for small offsets
     * and diverges as the scene grows.
     */
    Affine3x4 affineCompose(const Affine3x4& parent, const Affine3x4& local);

    /**
     * @brief Back to DirectXMath's row-vector, row-major-storage convention.
     *
     * The exact inverse of affineFromTransform()'s transposition, and it exists
     * for ONE caller: the editor's gizmo, which draws and edits in world space
     * while a CSG node's authored transform is local to its parent operator's
     * frame. The manipulator therefore needs the composed matrix on the way in
     * and the inverse composition on the way out.
     *
     * It lives here rather than in the panel because the transposition is the
     * part that is wrong silently: written out in storage order instead, it
     * produces a matrix that is correct for a pure translation and shears the
     * moment anything is rotated -- which is a gizmo that tracks the shape until
     * the first time somebody rotates an operator.
     */
    DirectX::XMMATRIX affineToMatrix(const Affine3x4& affine);

    /**
     * @brief The inverse affine -- what a kernel consumes, and what the gizmo
     *        needs to turn a world drag back into a local transform.
     *
     * @param outSingular Set true when the linear part is not invertible, in
     *                    which case the identity is returned rather than
     *                    infinities. A singular transform is authorable (a zero
     *                    scale on one axis) and must not poison the grid maths
     *                    downstream of it.
     */
    Affine3x4 affineInverse(const Affine3x4& a, bool* outSingular = nullptr);

    /// Full affine including translation, applied to a LOCAL point. Local
    /// centre offsets go through this rather than being added to the position:
    /// `xf.position + centreOffset` is the same thing only for an unrotated,
    /// unscaled entity, which is the trap ellipsoidWorldBounds() already
    /// documents.
    DirectX::XMFLOAT3 affineTransformPoint(const Affine3x4& a, const DirectX::XMFLOAT3& p);

    /**
     * @brief A conservative LOWER bound on the smallest singular value of the
     *        linear part -- the Lipschitz constant that converts a local-space
     *        distance into a world one.
     *
     * Today the engine uses min(|scale|) (rockContracts.h), which is exactly
     * sigma_min for a TRS linear part and is WRONG under composition: sigma_min
     * of a product is not the product of the sigma_min values. The replacement
     * is 1 / ||inverse_3x3||_F, a valid under-estimate of sigma_min, which is
     * conservative in precisely the direction the contract requires ("never
     * over-estimating"). One Frobenius norm over a matrix already in hand; no
     * SVD, and nothing to get subtly wrong.
     *
     * Returns 1.0 for a singular or degenerate transform, matching what
     * makeRockGpuParams() falls back to.
     */
    float affineLipschitz(const Affine3x4& objectToWorld);

    /**
     * @brief A conservative UPPER bound on the largest singular value -- how
     *        much the transform can stretch a local length.
     *
     * ||A||_F >= sigma_max, so this over-estimates, which is the safe direction
     * for a reach dilation for the same reason the Lipschitz one under-estimates
     * for a band.
     */
    float affineMaxScale(const Affine3x4& objectToWorld);

    // ========================================================================
    // THE BOUNDS LATTICE
    //
    // WorldBounds (rockModifier.h) defaults to an INVERTED box, so a value that
    // was never filled in overlaps nothing rather than everything. Every
    // operation below preserves that: empty is the lattice's bottom element and
    // absorbs correctly through all of them.
    // ========================================================================

    /// Smallest box containing both. Empty operands drop out, so
    /// `hull(empty, b) == b` -- which is what makes a one-armed operator fold.
    WorldBounds boundsHull(const WorldBounds& a, const WorldBounds& b);

    /// The overlap, or an empty box when they are disjoint. THE ONE THAT IS NOT
    /// LIKE THE OTHERS: Intersect's bounds are this, and returning `a` for a
    /// disjoint pair -- the shape of the Union/Subtract rules -- produces an
    /// intersection that is correct near the shape and leaves the world solid
    /// everywhere else.
    WorldBounds boundsIntersection(const WorldBounds& a, const WorldBounds& b);

    /// Grown by `d` on every side. A non-positive `d` returns the box unchanged
    /// rather than shrinking it: every caller here dilates, and a negative reach
    /// arriving from a hand-edited blendRadius must not erode a bound.
    WorldBounds boundsDilate(const WorldBounds& a, float d);

    /// True when the two boxes share any volume. Touching faces count as
    /// overlapping -- a surface exactly on the plane is a surface both sides
    /// have to reconstruct.
    bool boundsOverlap(const WorldBounds& a, const WorldBounds& b);

    /// True when `p` is inside or on the boundary. Used by the property tests
    /// rather than by the compiler.
    bool boundsContains(const WorldBounds& a, const DirectX::XMFLOAT3& p);

    /// Diagonal of the box, or 0 for an empty one. Read by the Outliner's cost
    /// column and by the tests; nothing in the compiler needs it.
    float boundsDiagonal(const WorldBounds& a);

    // ========================================================================
    // THE REACH MIRROR
    //
    // THE INVARIANT THIS FUNCTION EXISTS TO HOLD:
    //
    //   The compiler's box dilation and the kernel's per-voxel early-out must be
    //   computed by the SAME function. If the compiler dilates by less than the
    //   kernel skips, it prunes a node the kernel would have evaluated, and the
    //   shape loses a shell exactly `reach` thick at the chunk boundary --
    //   visible as a hairline crack on a chunk plane and on no other geometry.
    //
    // This is the same class of trap as the CSG_* / VoxelBlendMode renumbering
    // that rockContracts.h pins with static_assert, and it gets the same
    // treatment: this is a host mirror of densityCsgReach() in
    // src/kernels/density_csg.cuh, and test_csg_bounds.cpp sweeps (mode, band,
    // k) asserting the two agree. A .cu cannot include a C++ header, so the
    // definition is written twice and only that test stops the two drifting.
    // ========================================================================

    /// How far past its own surface a shape can still change the field, world
    /// metres. The band, plus the smoothing width for the modes that read one.
    float csgReach(core::VoxelBlendMode mode, float band, float k);

    /// The dilation an EDGE contributes: `csgReach(...) - band`. Zero for the
    /// hard operators.
    ///
    /// The dilation belongs to the edge and not to the node, which is why this
    /// takes the parent's operator rather than living on the shape: the same
    /// sphere under a hard union and under a smooth union with k = 4 has one
    /// solid box and two influence boxes four metres apart. Storing it on the
    /// node would make a node's box depend on which slot it happened to sit in.
    float csgInfluenceDilation(core::VoxelBlendMode mode, float band, float k);

    // ========================================================================
    // PRIMITIVE SUPPORT BOXES
    //
    // Each returns solidBounds: a box containing everywhere the primitive
    // writes something that is not air, i.e. its exact support under the
    // transform, dilated by `band`.
    //
    // THE NORMS ARE NOT INTERCHANGEABLE, and this is the single most likely
    // place for an under-estimate to enter:
    //
    //   Sphere/capsule cap   L2   sqrt(sum_k (r * M[i][k])^2)   Cauchy-Schwarz
    //   Box extents          L1   sum_k e_k * |M[i][k]|
    //   Cylinder axis        L1 on the axis, L2 on the disc
    //
    // Reusing the ellipsoid's L2 form for a box UNDER-estimates its extent by up
    // to sqrt(3) on a 45-degree-rotated cube, and the corners then get sliced
    // off at whatever chunk plane the bound fell short of. Reusing the box's L1
    // form for a sphere is merely wasteful (up to sqrt(3) too large), which is
    // why this mistake survives review in one direction and not the other.
    //
    // A non-positive or NaN dimension yields the default empty box in every
    // case, matching rockWorldBounds()'s existing behaviour.
    // ========================================================================

    WorldBounds sphereSolidBounds(const core::VoxelSphereComponent& sphere,
                                  const Affine3x4& objectToWorld, float band);

    WorldBounds rockSolidBounds(const core::VoxelRockComponent& rock,
                                const Affine3x4& objectToWorld, float band);

    WorldBounds boxSolidBounds(const core::VoxelBoxComponent& box,
                               const Affine3x4& objectToWorld, float band);

    WorldBounds cylinderSolidBounds(const core::VoxelCylinderComponent& cylinder,
                                    const Affine3x4& objectToWorld, float band);

    WorldBounds capsuleSolidBounds(const core::VoxelCapsuleComponent& capsule,
                                   const Affine3x4& objectToWorld, float band);

    // ========================================================================
    // THE OPERATOR ALGEBRA
    //
    // Throughout: d_N is the node's signed distance, negative inside; `band` is
    // the quantisation half-width; `k` is the operator's blendRadius. All
    // primitives are 1-Lipschitz, so { d <= band + delta } is contained in
    // dilate({ d <= band }, delta), which is what licenses every dilation here.
    //
    //   Union(A,B)            hull(solid A, solid B)          exact
    //   SmoothUnion_k(A,B)    dilate(hull(...), k)            smin >= min - k/4;
    //                                                         k is looser than
    //                                                         the tight k/4 and
    //                                                         is used so this
    //                                                         matches csgReach
    //   Subtract(A,B)         solid(A)                        B CANNOT ENLARGE
    //                                                         THE RESULT, EVER
    //   SmoothSubtract(A,B)   solid(A), UNDILATED             the fillet is
    //                                                         INSIDE A
    //   Intersect(A,B)        solid(A) ^ solid(B), empty if disjoint
    //
    // The two subtractive rows are the counter-intuitive ones and the ones most
    // likely to be "fixed" into a dilation that is pure waste. Subtraction is
    // monotone in the wrong direction for growth: d_result >= d_A pointwise
    // means the result's solid set is a SUBSET of A's, unconditionally, for any
    // B whatsoever -- including a B a kilometre wide. A chunk that misses A
    // misses the whole node, and no property of B can change that. The smooth
    // variant rounds the wall it cuts; it does not push it outward.
    // ========================================================================

    /**
     * @brief solidBounds of an operator, from its two operands' solid boxes.
     *
     * @param band Quantisation half-width, world metres. Not applied here --
     *             the operands already carry it -- but taken so the signature
     *             matches csgReach()'s and a future operator that needs it does
     *             not change the call sites.
     */
    WorldBounds operatorSolidBounds(core::VoxelBlendMode op,
                                    const WorldBounds& a,
                                    const WorldBounds& b,
                                    float band,
                                    float k);

} // namespace compute::svo
