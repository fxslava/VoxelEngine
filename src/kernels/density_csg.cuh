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

#endif // DENSITY_CSG_CUH
