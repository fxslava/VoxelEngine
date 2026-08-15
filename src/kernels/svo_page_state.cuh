// svo_page_state.cuh
//
// The page-table sentinels, and the ONE predicate that decides whether an entry
// is a pool index or a sentinel. Included by svo_sampler.cuh, render.cu and
// mc.cu so the four states cannot drift between them -- render.cu used to carry
// its own copy of the #defines, which is exactly the kind of duplication that
// survives right up until a fifth state is added.
//
// ── WHY THE PREDICATE EXISTS, AND WHY OPEN-CODING IT IS A BUG ────────────────
//
// The old idiom for "this entry is a real page" was
//
//     state != SVO_PAGE_EMPTY && state != SVO_PAGE_SOLID && state != SVO_PAGE_FALLBACK
//
// which is correct for exactly the set of sentinels that existed when it was
// written and silently wrong the moment another is added: the new sentinel falls
// through as a page index and is multiplied by the page stride, reading megabytes
// past the end of the pool. Nothing faults -- the pool is a large allocation and
// the read lands inside it -- so the symptom is geometry from an unrelated chunk,
// not a crash.
//
// svoPageIsResident() is the only sanctioned spelling. Sentinels are allocated
// DOWNWARD from 0xFFFFFFFF so the test stays a single unsigned compare against
// the lowest one, and adding a fifth costs one line here and nothing anywhere
// else.
#pragma once

#include <stdint.h>

/** Empty voxel space (air). The sampler answers 0 without touching the pool. */
#define SVO_PAGE_EMPTY      0xFFFFFFFFu
/** Fully solid voxel space (underground). Answers 255 without touching the pool. */
#define SVO_PAGE_SOLID      0xFFFFFFFEu
/** Defers to the 2.5D heightmap for geometry. Answers 0 to a 3D density read. */
#define SVO_PAGE_FALLBACK   0xFFFFFFFDu
/**
 * Real density exists for this chunk, but it is NOT RESIDENT -- it lives as a
 * compressed bitstream in the packet hierarchy and has to be decoded into an
 * arena page before any kernel can read it.
 *
 * A density read of a compressed chunk answers 0, which is a LIE, and the only
 * safe one available: the alternative is a pool read at a sentinel offset. The
 * lie is confined by making it the bake pipeline's job to guarantee residency of
 * every chunk in a job AND its halo before meshing -- a mesher that reads air
 * across a compressed neighbour produces a seam, and the halo rule is what stops
 * it. See docs/virtualVoxelPaging/design.md R2.
 */
#define SVO_PAGE_COMPRESSED 0xFFFFFFFCu

/**
 * The lowest sentinel. Everything below it is a physical pool index; everything
 * at or above it is a state. NEW SENTINELS GO BELOW THIS AND MOVE IT DOWN.
 */
#define SVO_PAGE_FIRST_SENTINEL SVO_PAGE_COMPRESSED

// The values are pinned as literals HERE and again in svoManager.h. The two
// files cannot include each other -- one is compiled by nvcc, the other by
// cl.exe, and the macro names collide with the namespaced constants -- so this
// is what stands in for a shared definition. Changing a value therefore takes
// two deliberate edits in two files rather than one accidental one.
static_assert(SVO_PAGE_EMPTY      == 0xFFFFFFFFu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_SOLID      == 0xFFFFFFFEu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_FALLBACK   == 0xFFFFFFFDu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_COMPRESSED == 0xFFFFFFFCu, "host mirror in svoManager.h must agree");

/// True when @p state is a physical index into the LOD pool.
__device__ __host__ __forceinline__ bool svoPageIsResident(uint32_t state) {
    return state < SVO_PAGE_FIRST_SENTINEL;
}

/// True when @p state is one of the sentinels -- i.e. the chunk is uniform or
/// non-resident, and no pool read may be issued for it.
__device__ __host__ __forceinline__ bool svoPageIsSentinel(uint32_t state) {
    return state >= SVO_PAGE_FIRST_SENTINEL;
}

/**
 * The density a sentinel answers with. Only meaningful when svoPageIsSentinel().
 *
 * COMPRESSED answers 0 for the reason given above; FALLBACK answers 0 because
 * its geometry belongs to the heightmap path, not to the 3D field.
 */
__device__ __host__ __forceinline__ uint8_t svoSentinelDensity(uint32_t state) {
    return (state == SVO_PAGE_SOLID) ? (uint8_t)255 : (uint8_t)0;
}
