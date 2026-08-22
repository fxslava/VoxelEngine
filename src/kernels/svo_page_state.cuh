#pragma once

#include <stdint.h>

#define SVO_PAGE_EMPTY      0xFFFFFFFFu

#define SVO_PAGE_SOLID      0xFFFFFFFEu

#define SVO_PAGE_FALLBACK   0xFFFFFFFDu

#define SVO_PAGE_COMPRESSED 0xFFFFFFFCu

#define SVO_PAGE_L2_AVAILABLE 0xFFFFFFFBu

#define SVO_PAGE_FIRST_SENTINEL SVO_PAGE_L2_AVAILABLE

static_assert(SVO_PAGE_EMPTY      == 0xFFFFFFFFu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_SOLID      == 0xFFFFFFFEu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_FALLBACK   == 0xFFFFFFFDu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_COMPRESSED == 0xFFFFFFFCu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_L2_AVAILABLE == 0xFFFFFFFBu, "host mirror in svoManager.h must agree");

__device__ __host__ __forceinline__ bool svoPageIsResident(uint32_t state) {
    return state < SVO_PAGE_FIRST_SENTINEL;
}

__device__ __host__ __forceinline__ bool svoPageIsPending(uint32_t state) {
    return state == SVO_PAGE_COMPRESSED || state == SVO_PAGE_L2_AVAILABLE;
}

__device__ __host__ __forceinline__ bool svoPageIsSentinel(uint32_t state) {
    return state >= SVO_PAGE_FIRST_SENTINEL;
}

__device__ __host__ __forceinline__ uint8_t svoSentinelDensity(uint32_t state) {
    return (state == SVO_PAGE_SOLID) ? (uint8_t)255 : (uint8_t)0;
}
