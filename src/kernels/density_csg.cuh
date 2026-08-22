#ifndef DENSITY_CSG_CUH
#define DENSITY_CSG_CUH

#include <stdint.h>

#define DENSITY_ISOVALUE 127.0f

__device__ __forceinline__ uint8_t densityQuantise(float dWorld, float band) {
    const float t = DENSITY_ISOVALUE - (dWorld / band) * DENSITY_ISOVALUE;
    return (uint8_t)fminf(255.0f, fmaxf(0.0f, t + 0.5f));
}

__device__ __forceinline__ float densityDequantise(uint8_t density, float band) {
    return -(((float)density - DENSITY_ISOVALUE) / DENSITY_ISOVALUE) * band;
}

__device__ __forceinline__ float densitySmoothMin(float a, float b, float k) {
    if (k <= 0.0f) return fminf(a, b);
    const float h = fmaxf(k - fabsf(a - b), 0.0f) / k;
    return fminf(a, b) - h * h * k * 0.25f;
}

__device__ __forceinline__ float densitySmoothMax(float a, float b, float k) {
    if (k <= 0.0f) return fmaxf(a, b);
    const float h = fmaxf(k - fabsf(a - b), 0.0f) / k;
    return fmaxf(a, b) + h * h * k * 0.25f;
}

__device__ __forceinline__ uint8_t densityUnion(uint8_t current, float dWorld,
                                                float blendRadius, float band) {
    const uint8_t added = densityQuantise(dWorld, band);

    if (blendRadius <= 0.0f) {
        return current > added ? current : added;
    }

    const float dTerrain = densityDequantise(current, band);
    const float blended  = densitySmoothMin(dTerrain, dWorld, blendRadius);
    const uint8_t out    = densityQuantise(blended, band);

    const uint8_t keep = current > added ? current : added;
    return out > keep ? out : keep;
}

__device__ __forceinline__ uint8_t densitySubtract(uint8_t current, float dWorld,
                                                   float blendRadius, float band) {
    const float dCut = -dWorld;
    const uint8_t cut = densityQuantise(dCut, band);

    if (blendRadius <= 0.0f) {
        return current < cut ? current : cut;
    }

    const float dTerrain = densityDequantise(current, band);
    const float blended  = densitySmoothMax(dTerrain, dCut, blendRadius);
    const uint8_t out    = densityQuantise(blended, band);

    const uint8_t keep = current < cut ? current : cut;
    return out < keep ? out : keep;
}

__device__ __forceinline__ uint8_t densityIntersect(uint8_t current, float dWorld, float band) {
    const uint8_t added = densityQuantise(dWorld, band);
    return current < added ? current : added;
}

#define CSG_UNION           0u
#define CSG_SUBTRACT        1u
#define CSG_INTERSECT       2u
#define CSG_SMOOTH_UNION    3u
#define CSG_SMOOTH_SUBTRACT 4u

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

__device__ __forceinline__ bool densityCsgVisitsWholeChunk(uint32_t mode) {
    return mode == CSG_INTERSECT;
}

__device__ __forceinline__ float densityCsgReach(uint32_t mode, float band, float k) {
    const bool smooth = (mode == CSG_SMOOTH_UNION) || (mode == CSG_SMOOTH_SUBTRACT);
    return smooth ? (band + fmaxf(k, 0.0f)) : band;
}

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

        if (updated == current) return;

        const uint32_t desired = (assumed & ~mask) | ((uint32_t)updated << shift);
        old = atomicCAS(word, assumed, desired);
    } while (assumed != old);
}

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

        if (updated == current) return;

        const uint32_t desired = (assumed & ~mask) | ((uint32_t)updated << shift);
        old = atomicCAS(word, assumed, desired);
    } while (assumed != old);
}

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

        if (updated == current) return;

        const uint32_t desired = (assumed & ~mask) | ((uint32_t)updated << shift);
        old = atomicCAS(word, assumed, desired);
    } while (assumed != old);
}

__device__ __forceinline__ float sdSphere(float px, float py, float pz, float radius) {
    return sqrtf(px * px + py * py + pz * pz) - radius;
}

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

__device__ __forceinline__ float sdRoundBox(float px, float py, float pz,
                                            float ex, float ey, float ez, float r) {
    return sdBox(px, py, pz, ex - r, ey - r, ez - r) - r;
}

__device__ __forceinline__ float sdCylinder(float px, float py, float pz,
                                            float radius, float halfHeight) {
    const float radial = sqrtf(px * px + pz * pz) - radius;
    const float axial  = fabsf(py) - halfHeight;

    const float ox = fmaxf(radial, 0.0f);
    const float oy = fmaxf(axial,  0.0f);

    return fminf(fmaxf(radial, axial), 0.0f) + sqrtf(ox * ox + oy * oy);
}

__device__ __forceinline__ float sdRoundCylinder(float px, float py, float pz,
                                                 float radius, float halfHeight, float r) {
    return sdCylinder(px, py, pz, radius - r, halfHeight - r) - r;
}

__device__ __forceinline__ float sdCapsule(float px, float py, float pz,
                                           float radius, float halfHeight) {
    const float clampedY = fminf(fmaxf(py, -halfHeight), halfHeight);
    const float dy = py - clampedY;
    return sqrtf(px * px + dy * dy + pz * pz) - radius;
}

#endif
