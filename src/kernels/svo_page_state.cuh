// svo_page_state.cuh
//
// The page-table sentinels, and the ONE predicate that decides whether an entry
// is a pool index or a sentinel. Included by svo_sampler.cuh, render.cu and
// mc.cu so the five states cannot drift between them -- render.cu used to carry
// its own copy of the #defines, which is exactly the kind of duplication that
// survives right up until another state is added.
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
// the lowest one, and adding another costs one line here and nothing anywhere
// else. SVO_PAGE_L2_AVAILABLE was the fifth and cost exactly that.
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
 * A VoxelLayer's compressed bitstream covers this page. It is in L2, or it is
 * on disk one seek below L2, and it has NOT been unpacked into L1.
 *
 * ── WHY THIS IS NOT JUST COMPRESSED, WHICH SOUNDS IDENTICAL ───────────────
 *
 * To a SAMPLER it is identical: both answer 0, and a kernel reading density has
 * no use for the difference. What differs is WHO WROTE IT, and what that
 * implies about who can serve the request.
 *
 * COMPRESSED is the EVICTOR's word. It means "this page was resident a moment
 * ago, I took its slot, and the stores can produce it again", and it is only
 * ever written over a cell the writer already owned.
 *
 * L2_AVAILABLE is TOPOLOGY STAMPING's word, about cells nothing has ever made
 * resident. It is the answer to the cold-load question: a scene whose geometry
 * lives entirely in a `.voxel` comes up with a page table full of EMPTY, EMPTY
 * means "there was never anything here", so every scout ray skips the whole
 * world and nothing is ever asked for. Stamping the layer's sector directory
 * into the table is what turns that silence into a request.
 *
 * Keeping the two distinct is also what makes the picture legible.
 * L2_AVAILABLE cells are a layer's OWN topology and their count is its
 * footprint; COMPRESSED cells are churn. Merged, "how much of the world do we
 * know about" and "how much did we just evict" would be one number.
 *
 * ⚠️ IT IS A PROMISE, AND RULE 3 RESTS ON IT. Marking a page L2_AVAILABLE
 * asserts that something can produce it on demand. A stamp for a sector the
 * directory does not list is a request nothing can serve -- and the ray that
 * found it will find it again, every frame, forever.
 */
#define SVO_PAGE_L2_AVAILABLE 0xFFFFFFFBu

/**
 * The lowest sentinel. Everything below it is a physical pool index; everything
 * at or above it is a state. NEW SENTINELS GO BELOW THIS AND MOVE IT DOWN.
 */
#define SVO_PAGE_FIRST_SENTINEL SVO_PAGE_L2_AVAILABLE

// The values are pinned as literals HERE and again in svoManager.h. The two
// files cannot include each other -- one is compiled by nvcc, the other by
// cl.exe, and the macro names collide with the namespaced constants -- so this
// is what stands in for a shared definition. Changing a value therefore takes
// two deliberate edits in two files rather than one accidental one.
static_assert(SVO_PAGE_EMPTY      == 0xFFFFFFFFu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_SOLID      == 0xFFFFFFFEu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_FALLBACK   == 0xFFFFFFFDu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_COMPRESSED == 0xFFFFFFFCu, "host mirror in svoManager.h must agree");
static_assert(SVO_PAGE_L2_AVAILABLE == 0xFFFFFFFBu, "host mirror in svoManager.h must agree");

/// True when @p state is a physical index into the LOD pool.
__device__ __host__ __forceinline__ bool svoPageIsResident(uint32_t state) {
    return state < SVO_PAGE_FIRST_SENTINEL;
}

/**
 * True when @p state means "geometry exists here and you cannot read it yet".
 *
 * ⚠️ THE SCOUT'S WHOLE EMIT TEST, AND DELIBERATELY NOT A RESIDENCY TEST.
 * Rule 2 is that discovery answers about EXISTENCE: a ray stops at a node
 * because something is there, not because of which cache happens to be holding
 * it this frame. A march that asked "is this in L1" would report a different
 * world every time the arena churned, and the far field would appear and
 * disappear with the camera's own working set.
 *
 * EMPTY and FALLBACK are excluded because there is nothing to fetch. SOLID is
 * excluded because it already answers with density. Everything else means
 * "exists, not readable", which is exactly a request.
 */
__device__ __host__ __forceinline__ bool svoPageIsPending(uint32_t state) {
    return state == SVO_PAGE_COMPRESSED || state == SVO_PAGE_L2_AVAILABLE;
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
