#pragma once
#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace zfill {
inline uint32_t brev32(uint32_t v) {
    v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1);
    v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
    v = ((v >> 4) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4);
    v = ((v >> 8) & 0x00FF00FFu) | ((v & 0x00FF00FFu) << 8);
    return (v >> 16) | (v << 16);
}

inline int countrZero(uint32_t v) {
#if defined(_MSC_VER)
    unsigned long index = 0;
    _BitScanForward(&index, v);
    return static_cast<int>(index);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(v);
#else
    int z = 0;
    while (((v >> z) & 1u) == 0u) ++z;
    return z;
#endif
}

inline int popCount(uint32_t v) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt(v));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(v);
#else
    int n = 0;
    while (v) { v &= (v - 1u); ++n; }
    return n;
#endif
}

inline uint32_t fillUp(uint32_t valid, int seedBit) {
    const uint32_t seed = 1u << seedBit;

    return ((valid + seed) ^ valid) & valid;
}

inline uint32_t fillDown(uint32_t valid, int seedBit) {
    const uint32_t rv = brev32(valid);
    const uint32_t rs = brev32(1u << seedBit);
    return brev32(((rv + rs) ^ rv) & rv);
}

inline uint32_t columnFill(uint32_t valid, int seedBit) {
    return fillUp(valid, seedBit) | fillDown(valid, seedBit);
}

}
