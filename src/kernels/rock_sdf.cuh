#ifndef ROCK_SDF_CUH
#define ROCK_SDF_CUH

#include <stdint.h>
#ifdef __CUDACC__
#define ROCK_INLINE __device__ __forceinline__
#define ROCK_FN __device__
#else
#include <cmath>
namespace compute::svo {
#define ROCK_INLINE inline
#define ROCK_FN inline
#endif

ROCK_INLINE uint32_t hashU32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

ROCK_INLINE uint32_t hashLattice(int ix, int iy, int iz, uint32_t seed) {
    uint32_t h = uint32_t(ix) * 73856093u ^ uint32_t(iy) * 19349663u ^ uint32_t(iz) * 83492791u;
    return hashU32(h ^ (seed * 0x9e3779b9u));
}

ROCK_INLINE float gradDot(uint32_t h, float x, float y, float z) {
    switch (h & 15u) {
        case  0: return  x + y;
        case  1: return -x + y;
        case  2: return  x - y;
        case  3: return -x - y;
        case  4: return  x + z;
        case  5: return -x + z;
        case  6: return  x - z;
        case  7: return -x - z;
        case  8: return  y + z;
        case  9: return -y + z;
        case 10: return  y - z;
        case 11: return -y - z;
        case 12: return  x + y;
        case 13: return -y + z;
        case 14: return -x + y;
        default: return -y - z;
    }
}

ROCK_INLINE float fade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

ROCK_FN float perlin3(float x, float y, float z, uint32_t seed) {
    const float fx = floorf(x), fy = floorf(y), fz = floorf(z);
    const int ix = (int)fx, iy = (int)fy, iz = (int)fz;

    const float rx = x - fx, ry = y - fy, rz = z - fz;
    const float u = fade(rx), v = fade(ry), w = fade(rz);

    const float n000 = gradDot(hashLattice(ix,   iy,   iz,   seed), rx,        ry,        rz);
    const float n100 = gradDot(hashLattice(ix+1, iy,   iz,   seed), rx - 1.0f, ry,        rz);
    const float n010 = gradDot(hashLattice(ix,   iy+1, iz,   seed), rx,        ry - 1.0f, rz);
    const float n110 = gradDot(hashLattice(ix+1, iy+1, iz,   seed), rx - 1.0f, ry - 1.0f, rz);
    const float n001 = gradDot(hashLattice(ix,   iy,   iz+1, seed), rx,        ry,        rz - 1.0f);
    const float n101 = gradDot(hashLattice(ix+1, iy,   iz+1, seed), rx - 1.0f, ry,        rz - 1.0f);
    const float n011 = gradDot(hashLattice(ix,   iy+1, iz+1, seed), rx,        ry - 1.0f, rz - 1.0f);
    const float n111 = gradDot(hashLattice(ix+1, iy+1, iz+1, seed), rx - 1.0f, ry - 1.0f, rz - 1.0f);

    const float x00 = n000 + u * (n100 - n000);
    const float x10 = n010 + u * (n110 - n010);
    const float x01 = n001 + u * (n101 - n001);
    const float x11 = n011 + u * (n111 - n011);

    const float y0 = x00 + v * (x10 - x00);
    const float y1 = x01 + v * (x11 - x01);

    return y0 + w * (y1 - y0);
}

ROCK_FN float ridgedFbm(float x, float y, float z, uint32_t octaves, uint32_t seed) {
    float sum = 0.0f, norm = 0.0f;
    float amp = 1.0f, freq = 1.0f;

    if (octaves == 0u) octaves = 1u;
    if (octaves > 8u)  octaves = 8u;

    for (uint32_t i = 0u; i < octaves; ++i) {
        float n = perlin3(x * freq, y * freq, z * freq, seed + i * 101u);
        n = 1.0f - fabsf(n);
        n = n * n;

        sum  += n * amp;
        norm += amp;

        freq *= 2.0f;
        amp  *= 0.5f;
    }

    return (norm > 0.0f) ? (sum / norm) : 0.0f;
}

ROCK_INLINE void warpPoint(float& x, float& y, float& z,
                                          float strength, float freq, uint32_t seed) {
    if (strength == 0.0f) return;

    const float wx = perlin3(x * freq,          y * freq,          z * freq,          seed ^ 0x1b873593u);
    const float wy = perlin3(x * freq + 31.416f, y * freq - 17.29f, z * freq + 5.813f, seed ^ 0xcc9e2d51u);
    const float wz = perlin3(x * freq - 7.777f,  y * freq + 42.42f, z * freq - 23.05f, seed ^ 0x85ebca6bu);

    const float s = strength * 0.57735027f;
    x += wx * s;
    y += wy * s;
    z += wz * s;
}

ROCK_INLINE float rockSdfLocal(float px, float py, float pz,
                                              float radius, float ridgeAmplitude,
                                              float noiseFrequency, float warpStrength,
                                              uint32_t octaves, uint32_t seed) {
    warpPoint(px, py, pz, warpStrength, noiseFrequency * 0.5f, seed);

    const float len = sqrtf(px * px + py * py + pz * pz);

    const float r = ridgedFbm(px * noiseFrequency,
                              py * noiseFrequency,
                              pz * noiseFrequency,
                              octaves, seed);
    const float displacement = ridgeAmplitude * radius * (2.0f * r - 1.0f);

    return len - radius - displacement;
}

#undef ROCK_INLINE
#undef ROCK_FN
#ifndef __CUDACC__
}
#endif
#endif
