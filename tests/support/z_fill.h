#pragma once
#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

/**
 * @file z_fill.h
 * @brief Constant-time 1D flood fill through a 32-bit column mask.
 *
 * A chunk stores each Z-column of 32 voxels as one uint32_t, so flooding along Z
 * is flooding through the set bits of a word. The obvious implementation smears
 * the seed with shifts until it stops growing, which costs up to 32 iterations
 * per column per wave step. The identity below does it in four instructions by
 * letting the carry chain of a single ADD do the propagating: adding the seed
 * bit into the word ripples up through the contiguous run and stops dead at the
 * first clear bit, and XOR-ing against the original recovers exactly the bits
 * the carry passed through.
 *
 * Downward is the same trick on the mirrored word.
 *
 * This is the host-side twin of what the volumetric decoder will run on the GPU,
 * where brev32() is the __brev intrinsic and countrZero() is __ffs()-1. It lives
 * in tests/ because that is the only thing consuming it today; move it beside the
 * kernel when the device side is written, and keep test_volumetric_prep.cpp
 * pointed at whichever copy is authoritative.
 */
namespace zfill {

/// Bit-reverses a 32-bit word. Mirrors CUDA's __brev.
inline uint32_t brev32(uint32_t v) {
    v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1);
    v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
    v = ((v >> 4) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4);
    v = ((v >> 8) & 0x00FF00FFu) | ((v & 0x00FF00FFu) << 8);
    return (v >> 16) | (v << 16);
}

/// Index of the lowest set bit. Mirrors CUDA's __ffs(v) - 1. Undefined for v == 0.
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

/// Number of set bits. Mirrors CUDA's __popc.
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

/**
 * @brief Fills from @p seedBit upward through the run of set bits in @p valid.
 * @return The bits at or above seedBit belonging to that run; 0 if seedBit is clear.
 */
inline uint32_t fillUp(uint32_t valid, int seedBit) {
    const uint32_t seed = 1u << seedBit;
    // The ADD may overflow out of the word when the run reaches bit 31. That is
    // harmless: the bits the carry visited are still recovered by the XOR.
    return ((valid + seed) ^ valid) & valid;
}

/**
 * @brief Fills from @p seedBit downward through the run of set bits in @p valid.
 * @return The bits at or below seedBit belonging to that run; 0 if seedBit is clear.
 */
inline uint32_t fillDown(uint32_t valid, int seedBit) {
    const uint32_t rv = brev32(valid);
    const uint32_t rs = brev32(1u << seedBit);
    return brev32(((rv + rs) ^ rv) & rv);
}

/**
 * @brief The complete run of set bits in @p valid that contains @p seedBit.
 * @return 0 when seedBit is not itself set, otherwise the whole contiguous run.
 */
inline uint32_t columnFill(uint32_t valid, int seedBit) {
    return fillUp(valid, seedBit) | fillDown(valid, seedBit);
}

} // namespace zfill
