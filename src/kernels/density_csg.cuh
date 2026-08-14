// density_csg.cuh
//
// Quantisation and CSG union for the uint8 density field, shared by every
// volumetric modifier kernel (rock.cu, sphere.cu).
//
// Extracted from rock.cu when the analytic sphere was added, and shared rather
// than copied for a specific reason: the sphere exists to be a ground truth for
// debugging the voxelisation and meshing pipeline. A second, independently
// maintained copy of the quantisation would make it a ground truth for a
// slightly different field than the one the rock writes -- so the moment the two
// drifted, the reference shape would be lying, and it would be lying in exactly
// the situation someone reached for it to get a straight answer.
//
// Three facts about this field drive everything below, and all three are the
// opposite of what a float SDF volume would want:
//
//   * The field is DENSITY, not distance. Solid is the HIGH value -- mc.cu tests
//     `d > MC_ISOVALUE` with MC_ISOVALUE = 127 -- so a CSG union is max(), not
//     min(). Using min() here would carve the modifier out of the terrain.
//
//   * It is 8-bit, and CUDA has no 8-bit atomics. Every read-modify-write goes
//     through a 32-bit CAS loop on the containing word (see atomicBlendU8).
//
//   * mc.cu interpolates its vertices at exactly 127.0, so the quantisation
//     below is built to put the zero-crossing there and nowhere else.
//
// The helpers take the two field parameters they need (blendRadius, band) as
// plain floats rather than a params struct, so they stay shape-agnostic: each
// modifier owns its own GpuParams layout and only the SDF differs.

#ifndef DENSITY_CSG_CUH
#define DENSITY_CSG_CUH

#include <stdint.h>

// Must agree with MC_ISOVALUE in mc.cu. Not shared with it via a header because
// the kernels are compiled to PTX independently and mc.cu defines its own; the
// static_assert that ties them to the host side lives in rockModifierSystem.cpp.
#define DENSITY_ISOVALUE 127.0f

// ---------------------------------------------------------------------------
// Density quantisation
//
// d = 0 maps to exactly 127.0, which is where mc.cu interpolates its vertices,
// so the meshed surface lands on the analytic surface rather than half a voxel
// off it. Inside (d < 0) goes above 127 and is therefore solid under mc.cu's
// `> MC_ISOVALUE` test; outside goes below.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint8_t densityQuantise(float dWorld, float band) {
    const float t = DENSITY_ISOVALUE - (dWorld / band) * DENSITY_ISOVALUE;
    return (uint8_t)fminf(255.0f, fmaxf(0.0f, t + 0.5f));
}

/// The inverse, used to recover a pseudo-distance for whatever is already in the
/// field. Only meaningful inside the band: the terrain voxeliser writes hard 0
/// and 255 with a single fractional voxel at the surface, so anything saturated
/// comes back clamped at +/-band. That is precisely the region where a smooth
/// blend has nothing to do anyway, which is why the approximation is safe here
/// and would not be if the field were a real distance volume.
__device__ __forceinline__ float densityDequantise(uint8_t density, float band) {
    return -(((float)density - DENSITY_ISOVALUE) / DENSITY_ISOVALUE) * band;
}

/// Polynomial smooth minimum. Standard quadratic form: exact min outside the
/// blend width, and C1 across it.
__device__ __forceinline__ float densitySmoothMin(float a, float b, float k) {
    if (k <= 0.0f) return fminf(a, b);
    const float h = fmaxf(k - fabsf(a - b), 0.0f) / k;
    return fminf(a, b) - h * h * k * 0.25f;
}

/// The mirror of the above, and what a SUBTRACTION blends with. Same quadratic
/// form reflected through zero, so smoothMax(a, b, k) == -smoothMin(-a, -b, k)
/// exactly rather than approximately -- which matters because a cave wall and
/// the terrain it is cut from meet along a surface both functions describe.
__device__ __forceinline__ float densitySmoothMax(float a, float b, float k) {
    if (k <= 0.0f) return fmaxf(a, b);
    const float h = fmaxf(k - fabsf(a - b), 0.0f) / k;
    return fmaxf(a, b) + h * h * k * 0.25f;
}

/// The union itself: what this voxel's density becomes given what is already
/// there, for a modifier whose surface is at signed world distance @p dWorld.
__device__ __forceinline__ uint8_t densityUnion(uint8_t current, float dWorld,
                                                float blendRadius, float band) {
    const uint8_t added = densityQuantise(dWorld, band);

    if (blendRadius <= 0.0f) {
        // Hard union. max(), because solid is the high value in this field.
        return current > added ? current : added;
    }

    const float dTerrain = densityDequantise(current, band);
    const float blended  = densitySmoothMin(dTerrain, dWorld, blendRadius);
    const uint8_t out    = densityQuantise(blended, band);

    // smoothMin can only pull the distance down (more solid), so this max is a
    // guard rather than a correction: it keeps a saturated terrain voxel, whose
    // dequantised distance was clamped and therefore lossy, from being written
    // back as something less solid than it started.
    const uint8_t keep = current > added ? current : added;
    return out > keep ? out : keep;
}

// ---------------------------------------------------------------------------
// SUBTRACTION -- carving a cave out of what is already there.
//
// THE ONE THING TO GET RIGHT, and it is the opposite of the union above in two
// separate ways that cancel if you only flip one of them.
//
// In DISTANCE space, subtracting shape B from solid A is
//
//     d = max(dA, -dB)
//
// -- the complement of B is the same surface with its sign flipped, and
// intersecting with a complement is a max. Now push that through
// densityQuantise(), which is monotonically DECREASING in distance (solid is
// the HIGH byte, at distance <= 0). A max in distance is therefore a MIN in
// density:
//
//     density = min(current, quantise(-dB))
//
// So the correct carve is min() against the NEGATED field. Writing max(), by
// analogy with the union, welds the cave shut into a solid ball. Writing min()
// against the un-negated field erases everything OUTSIDE the cave and leaves
// the world as a lone sphere. Both are one character from correct and neither
// looks like a CSG bug from the viewport -- hence the length of this comment.
//
// The smooth branch follows the same rule: smoothMax in distance space, which
// rounds the fillet where the cave meets the rock rather than leaving the hard
// crease a plain max gives.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint8_t densitySubtract(uint8_t current, float dWorld,
                                                   float blendRadius, float band) {
    // The complement. Everything below is an intersection against it.
    const float dCut = -dWorld;
    const uint8_t cut = densityQuantise(dCut, band);

    if (blendRadius <= 0.0f) {
        // Hard subtraction. min(), because solid is the high value and we are
        // taking the LESS solid of the two.
        return current < cut ? current : cut;
    }

    const float dTerrain = densityDequantise(current, band);
    const float blended  = densitySmoothMax(dTerrain, dCut, blendRadius);
    const uint8_t out    = densityQuantise(blended, band);

    // smoothMax can only push the distance up (more air), so this is a guard
    // rather than a correction -- the mirror of the one in densityUnion(). It
    // stops a saturated voxel, whose dequantised distance was clamped and
    // therefore lossy, from being written back MORE solid than the hard
    // subtraction would have left it.
    const uint8_t keep = current < cut ? current : cut;
    return out < keep ? out : keep;
}

// ---------------------------------------------------------------------------
// INTERSECTION -- keep only what BOTH the field and the shape contain.
//
// In distance space that is max(dA, dB), and pushing it through the decreasing
// quantiser makes it min() in density -- the same operator subtraction uses,
// but WITHOUT the sign flip. That is the whole difference between the two, and
// it is one character.
//
// No dequantise anywhere: both operands are already densities and the operator
// is a plain min, so unlike the two above there is no lossy round trip through
// distance and therefore no guard needed to repair one.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint8_t densityIntersect(uint8_t current, float dWorld, float band) {
    const uint8_t added = densityQuantise(dWorld, band);
    return current < added ? current : added;
}

// ===========================================================================
// THE OPERATOR SET, AS THE STACK DISPATCHES IT
//
// Must match core::VoxelBlendMode in scene/sceneComponents.h. The kernels are
// compiled to PTX independently and cannot include a C++ header, so the
// numbering is written twice and pinned by static_assert on the host side (see
// rockContracts.h). Renumbering one without the other turns every Subtract into
// an Intersect: no crash, no assert, just a world that quietly deletes itself.
// ===========================================================================
#define CSG_UNION           0u
#define CSG_SUBTRACT        1u
#define CSG_INTERSECT       2u
#define CSG_SMOOTH_UNION    3u
#define CSG_SMOOTH_SUBTRACT 4u

/**
 * One CSG step: combine @p current with a shape whose signed world distance
 * here is @p dWorld, under @p mode with smoothing @p k.
 *
 * The hard and smooth variants share an implementation and differ only in
 * whether k reaches it -- densityUnion() and densitySubtract() already degrade
 * to their hard forms at k <= 0, so Union is exactly SmoothUnion with the
 * smoothing forced off. Keeping that as a forced ZERO rather than as a separate
 * code path means the two modes cannot drift apart, which matters because the
 * hard ones are what the analytic tests measure against.
 */
__device__ __forceinline__ uint8_t densityCsgCombine(uint8_t current, float dWorld,
                                                     uint32_t mode, float k, float band) {
    switch (mode) {
        case CSG_SUBTRACT:        return densitySubtract(current, dWorld, 0.0f, band);
        case CSG_INTERSECT:       return densityIntersect(current, dWorld, band);
        case CSG_SMOOTH_UNION:    return densityUnion   (current, dWorld, k,    band);
        case CSG_SMOOTH_SUBTRACT: return densitySubtract(current, dWorld, k,    band);
        case CSG_UNION:
        default:                  return densityUnion   (current, dWorld, 0.0f, band);
    }
}

/**
 * Does this operator have to visit EVERY voxel in the chunk?
 *
 * THE TRAP THIS EXISTS FOR. Every additive and subtractive operator is the
 * identity far from its shape -- union with air is a no-op, and subtracting
 * something you are nowhere near is a no-op -- so the kernels skip voxels
 * outside the band and the launch stays proportional to the shape.
 *
 * Intersection is not. Far from the shape it evaluates min(current, 0), which
 * is AIR: the whole point of an intersection is that everything outside it goes
 * away. A kernel that kept the usual early-out would leave exactly those voxels
 * solid and produce the one result an intersection must never produce -- the
 * original field, unchanged, with a slightly softened rim.
 */
__device__ __forceinline__ bool densityCsgVisitsWholeChunk(uint32_t mode) {
    return mode == CSG_INTERSECT;
}

/**
 * How far past its own surface a shape can still change the field, in world
 * metres.
 *
 * The band, plus the smoothing width for the modes that have one. The second
 * term is not decoration: a smooth-min pulls the surface down while the two
 * operands are within k of each other, so a cutoff of `band` alone truncates
 * the fillet at exactly the distance the blend was supposed to be widest, and
 * the result is a smooth blend with a hard step around it.
 */
__device__ __forceinline__ float densityCsgReach(uint32_t mode, float band, float k) {
    const bool smooth = (mode == CSG_SMOOTH_UNION) || (mode == CSG_SMOOTH_SUBTRACT);
    return smooth ? (band + fmaxf(k, 0.0f)) : band;
}

// ---------------------------------------------------------------------------
// 8-bit atomic blend, built on 32-bit CAS
//
// CUDA has no atomicMax for uint8_t, so the byte is updated inside its
// containing 32-bit word: read the word, splice the new byte in, CAS, and retry
// if another thread got there first. Re-deriving the result from the *observed*
// value on every attempt is what makes this correct rather than merely
// thread-safe -- the smooth-union branch is a genuine read-modify-write, and a
// loop that computed the result once outside would silently drop a concurrent
// modifier's contribution.
//
// For a single modifier no two threads address the same byte (one thread per
// voxel, chunks de-duplicated on the host), so the loop resolves on the first
// attempt. It earns its cost the moment a second modifier is dispatched over an
// overlapping volume -- a rock and a sphere sharing chunks, say -- which is the
// case a plain store would corrupt.
//
// Alignment: the pools come from cuMemAlloc (256-byte aligned) and page offsets
// are whole multiples of the page size, so masking the low two bits always lands
// inside the same page.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void densityAtomicBlendU8(uint8_t* addr, float dWorld,
                                                     float blendRadius, float band) {
    uint32_t* word = (uint32_t*)((uintptr_t)addr & ~(uintptr_t)3u);
    const uint32_t shift = (uint32_t)((uintptr_t)addr & 3u) * 8u;
    const uint32_t mask  = 0xFFu << shift;

    uint32_t old = *word;
    uint32_t assumed;

    do {
        assumed = old;

        const uint8_t current = (uint8_t)((assumed >> shift) & 0xFFu);
        const uint8_t updated = densityUnion(current, dWorld, blendRadius, band);

        if (updated == current) return; // nothing to write; skip the traffic

        const uint32_t desired = (assumed & ~mask) | ((uint32_t)updated << shift);
        old = atomicCAS(word, assumed, desired);
    } while (assumed != old);
}

/// The general form, and what the sequential CSG stack dispatches. Identical
/// CAS structure to the two specialised versions around it -- including
/// re-deriving the result from the OBSERVED byte on every attempt, which is
/// what keeps two modifiers over the same voxel from dropping one another's
/// contribution -- and differs only in taking the operator as a parameter.
__device__ __forceinline__ void densityAtomicCsgU8(uint8_t* addr, float dWorld,
                                                   uint32_t mode, float k, float band) {
    uint32_t* word = (uint32_t*)((uintptr_t)addr & ~(uintptr_t)3u);
    const uint32_t shift = (uint32_t)((uintptr_t)addr & 3u) * 8u;
    const uint32_t mask  = 0xFFu << shift;

    uint32_t old = *word;
    uint32_t assumed;

    do {
        assumed = old;

        const uint8_t current = (uint8_t)((assumed >> shift) & 0xFFu);
        const uint8_t updated = densityCsgCombine(current, dWorld, mode, k, band);

        if (updated == current) return; // nothing to write; skip the traffic

        const uint32_t desired = (assumed & ~mask) | ((uint32_t)updated << shift);
        old = atomicCAS(word, assumed, desired);
    } while (assumed != old);
}

/// The subtractive twin of densityAtomicBlendU8. Identical CAS structure --
/// including re-deriving the result from the OBSERVED byte on every attempt,
/// which is what keeps two overlapping caves from dropping one another's cut --
/// and differs only in which CSG operator it applies.
__device__ __forceinline__ void densityAtomicSubtractU8(uint8_t* addr, float dWorld,
                                                        float blendRadius, float band) {
    uint32_t* word = (uint32_t*)((uintptr_t)addr & ~(uintptr_t)3u);
    const uint32_t shift = (uint32_t)((uintptr_t)addr & 3u) * 8u;
    const uint32_t mask  = 0xFFu << shift;

    uint32_t old = *word;
    uint32_t assumed;

    do {
        assumed = old;

        const uint8_t current = (uint8_t)((assumed >> shift) & 0xFFu);
        const uint8_t updated = densitySubtract(current, dWorld, blendRadius, band);

        if (updated == current) return; // nothing to write; skip the traffic

        const uint32_t desired = (assumed & ~mask) | ((uint32_t)updated << shift);
        old = atomicCAS(word, assumed, desired);
    } while (assumed != old);
}

// ===========================================================================
// EXACT PRIMITIVE SDFs, IN LOCAL SPACE
//
// Inigo Quilez's standard closed forms. All of them are EXACT signed Euclidean
// distances -- not bounds, not approximations -- which is what the whole design
// rests on: the narrow-band quantisation, every bound in csgBounds.h and the
// per-leaf early-out are all valid without a fudge factor precisely because
// these functions are 1-Lipschitz.
//
// DO NOT REPLACE ANY OF THESE WITH A CHEAPER BOUND. The classic "optimisation"
// is to drop the interior term of sdBox and return only length(max(q,0)), which
// is correct outside the box and returns ZERO everywhere inside it. Nothing
// crashes; the surface still meshes; and every smooth blend against that box
// silently loses its fillet because the field it is blending with is flat.
//
// EVERY LENGTH ARGUMENT IS A HALF-LENGTH. The authored components carry full
// sizes and the conversion happens once, on the host, in csgCompiler.cpp.
//
// These take plain floats rather than a params struct for the same reason the
// helpers above do: they are shape-specific but field-agnostic, and the
// interpreter calls them from a switch that has already unpacked a leaf.
// ===========================================================================

/// |p - c| - r. The reference shape, and the one every artefact is measured
/// against -- see the header comment in sphere.cu.
__device__ __forceinline__ float sdSphere(float px, float py, float pz, float radius) {
    return sqrtf(px * px + py * py + pz * pz) - radius;
}

/**
 * Exact box, half-extents (ex, ey, ez).
 *
 *     q = |p| - e
 *     d = |max(q, 0)| + min(max(q.x, q.y, q.z), 0)
 *
 * The two terms cover disjoint regions and both are load-bearing:
 *
 *   OUTSIDE, at least one component of q is positive, and |max(q,0)| is the
 *   exact distance to the nearest face, edge or corner -- the max() is what
 *   collapses the calculation onto whichever of those three it is.
 *
 *   INSIDE, every component is negative, the first term is 0, and the second
 *   returns the largest (i.e. least negative) component -- the distance to the
 *   NEAREST face, negated. Dropping it gives a field that is zero throughout the
 *   interior, which is the failure described above.
 */
__device__ __forceinline__ float sdBox(float px, float py, float pz,
                                       float ex, float ey, float ez) {
    const float qx = fabsf(px) - ex;
    const float qy = fabsf(py) - ey;
    const float qz = fabsf(pz) - ez;

    const float ox = fmaxf(qx, 0.0f);
    const float oy = fmaxf(qy, 0.0f);
    const float oz = fmaxf(qz, 0.0f);

    const float outside = sqrtf(ox * ox + oy * oy + oz * oz);
    const float inside  = fminf(fmaxf(qx, fmaxf(qy, qz)), 0.0f);
    return outside + inside;
}

/// Rounded box. Shrinking the half-extents by `r` and then offsetting by it
/// rounds INWARD: the outer size is unchanged, so raising the corner radius
/// carves the corners off rather than growing the shape. csgCompiler.cpp clamps
/// r to the smallest half-extent, past which (e - r) goes negative and the box
/// turns inside out.
__device__ __forceinline__ float sdRoundBox(float px, float py, float pz,
                                            float ex, float ey, float ez, float r) {
    return sdBox(px, py, pz, ex - r, ey - r, ez - r) - r;
}

/**
 * Exact capped cylinder about the LOCAL +/-Y axis -- the engine's up axis --
 * with radius `radius` and half-height `halfHeight`.
 *
 * The 3D problem reduces to a 2D one in (radial, axial): the shape is a
 * rectangle of (radius, halfHeight) in that half-plane, so this is sdBox in two
 * dimensions with the radial coordinate standing in for x.
 *
 * MIXED NORMS, and they are not interchangeable. The radial term is an L2 length
 * over local x and z because the cross-section is a disc; the axial term is a
 * plain absolute value because the extent along Y is a segment. Using one for
 * both gives a box or a sphere, either of which meshes without complaint.
 */
__device__ __forceinline__ float sdCylinder(float px, float py, float pz,
                                            float radius, float halfHeight) {
    const float radial = sqrtf(px * px + pz * pz) - radius;
    const float axial  = fabsf(py) - halfHeight;

    const float ox = fmaxf(radial, 0.0f);
    const float oy = fmaxf(axial,  0.0f);

    // Same two-term structure as sdBox, in 2D: the outside distance to the rim
    // or the cap, plus the interior distance to whichever is nearer.
    return fminf(fmaxf(radial, axial), 0.0f) + sqrtf(ox * ox + oy * oy);
}

/// Rounded cylinder. Rounds the rim inward exactly as sdRoundBox does, so the
/// cylinder keeps its authored radius and height.
__device__ __forceinline__ float sdRoundCylinder(float px, float py, float pz,
                                                 float radius, float halfHeight, float r) {
    return sdCylinder(px, py, pz, radius - r, halfHeight - r) - r;
}

/**
 * Exact capsule about the LOCAL +/-Y segment: radius `radius`, half-segment
 * `halfHeight`, NOT counting the caps. Total length is 2*(halfHeight + radius).
 *
 * The whole shape is the Minkowski sum of a segment and a sphere, so its
 * distance field is the distance to the segment minus the radius -- which is
 * what makes this the cheapest of the four and exactly why it is written as a
 * clamp rather than as a special case of the cylinder.
 *
 * halfHeight == 0 degenerates to sdSphere with no branch, which is why the
 * component documents a height of zero as "exactly a sphere".
 */
__device__ __forceinline__ float sdCapsule(float px, float py, float pz,
                                           float radius, float halfHeight) {
    const float clampedY = fminf(fmaxf(py, -halfHeight), halfHeight);
    const float dy = py - clampedY;
    return sqrtf(px * px + dy * dy + pz * pz) - radius;
}

#endif // DENSITY_CSG_CUH
