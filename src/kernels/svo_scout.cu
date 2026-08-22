// svo_scout.cu
//
// ============================================================================
// THE SCOUT PASS -- ONE RAY PER 8x8 PIXELS, MARCHED THROUGH THE CASCADE CHAIN
// ============================================================================
//
// == WHAT IT REPLACES, AND WHY THE THING IT REPLACES COULD NOT SCALE =========
//
// `PageIdFeedbackPass` derives its requests from the G-BUFFER: it reads the
// world position of visible SURFACES and turns each into a (chunk, cascade)
// request. That is exact and cheap and has one fixed point -- "empty world".
// If nothing is drawn, nothing is asked for, nothing becomes resident, nothing
// is meshed, and nothing is drawn.
//
// Shift 23 broke that fixed point with `l1BootstrapRadius`: a small sphere of
// chunks around the camera, made resident by distance so that SOMETHING is
// standing there for the raster feedback to see. It works, and it does not
// scale, for a reason that is arithmetic rather than tuning: a radius in metres
// names a number of chunks that depends on the world's grid, and it can only
// ever name FINE chunks. At planetary distances the thing the camera needs is
// not a bigger sphere of LOD0 -- it is one LOD8 page thirty kilometres away,
// which no radius small enough to be affordable will ever reach.
//
// This pass answers the same question the shell was standing in for -- "what
// does the camera need that it does not have" -- by ASKING THE CAMERA. It
// marches the cascade chain from the eye and reports the first thing along each
// ray that exists and is not resident. That is a request list whose size is
// bounded by the screen rather than by the world, and whose CONTENT is bounded
// by what is actually in front of the viewer.
//
// == ⚠️ WHY THIS IS CUDA AND NOT HLSL, WHICH IS THE ONE STRUCTURAL DECISION ==
//
// The obvious shape is a compute shader beside pageid_feedback.hlsl. It cannot
// be: the cascade page tables and the page pools are `cuMemAlloc` allocations
// owned by SvoManager, and a D3D12 shader cannot read a CUDA device pointer.
// Making it HLSL would mean mirroring eleven page tables into DX12 buffers
// every frame -- a copy of the exact data structure this pass exists to read,
// kept in step with a pager that mutates it per chunk made resident. That is a
// second source of truth about residency, which is the failure class this
// codebase has spent two shifts on.
//
// So the ray march is a CUDA kernel and reads the real tables. It needs no
// G-buffer, which also makes it independent of whether anything was drawn --
// the property the bootstrap shell was bought for.
//
// == THE RAY CONE, AND WHY THE LOD IS CHOSEN PER STEP =======================
//
// A ray is really a cone: at distance t it covers a disc whose radius grows
// with the pixel's angular size. Sampling a cascade whose voxel is much smaller
// than that disc is wasted work and, worse, wasted RESIDENCY -- it is exactly
// the "distant mountain meshed at 1 m" that exhausted both pools.
//
// So each step picks the coarsest cascade whose voxel is still no larger than
// the cone, i.e. the finest one that is worth having. That is the ideal LOD,
// and reporting it is what makes the request list a statement about DETAIL and
// not merely about visibility.
//
// == WHAT A RAY DOES WHEN IT MEETS EACH PAGE STATE ==========================
//
//   COMPRESSED   density exists here and is not resident. EMIT and stop. This
//                is the whole output of the pass.
//   EMPTY        nothing here and never was. Skip the whole page -- this is the
//                empty-space skip, and it is what makes a 32 km march cheap.
//   SOLID        opaque. Stop; nothing behind it can be seen.
//   resident     read the density. Solid enough -> stop. Otherwise step by one
//                voxel of the current cascade and continue.
//
// ⚠️ EMIT AND STOP, NOT EMIT AND CONTINUE. A ray that kept going would report
// everything along its length, which sounds like more coverage and is not: the
// far entries are behind geometry that has not arrived yet and may well be
// occluded once it does. Stopping makes the pass CONVERGE -- this frame's
// request is served, next frame's ray gets further -- which is the same
// front-to-back convergence the raster feedback has, and it is why the two
// compose instead of fighting.
//
// == THE OUTPUT IS THE SAME WIRE FORMAT THE RASTER FEEDBACK USES ============
//
// `(lod << 28) | pageIndex`, deduplicated on the device into a compact list.
// Identical to core::pageIdFeedback.h and to pageid_feedback.hlsl, so the host
// consumes one kind of request from two producers and nothing downstream has to
// know which pass a request came from. The dedup is the same open-addressed
// probe table for the same reason: 240x135 tiles naming a few hundred distinct
// pages is thirty thousand host-side hash lookups to learn a few hundred facts.
// ============================================================================

#include "kernels/svo_page_state.cuh"
#include "kernels/svo_sampler.cuh"

#include <cuda_runtime.h>
#include <stdint.h>

// ── The wire format, mirrored from core/pageIdFeedback.h ────────────────────
//
// Three files carry these four lines now: the host's, the HLSL producer's and
// this one. They cannot share a header (three compilers), which is the same
// situation svo_page_state.cuh is in and is handled the same way -- matching
// literals, so a value can only change by three deliberate edits.
#define SCOUT_PAGEID_CHUNK_BITS 28u
#define SCOUT_PAGEID_CHUNK_MASK ((1u << SCOUT_PAGEID_CHUNK_BITS) - 1u)
#define SCOUT_PAGEID_NONE       0xFFFFFFFFu

/// Slots in the probe table and entries in the output list. Mirrored in
/// svoScout.h, which sizes the buffers.
#define SCOUT_HASH_SLOTS 8192u
#define SCOUT_MAX_UNIQUE 4096u
#define SCOUT_MAX_PROBES 32u

/// Cascades this kernel will walk. Mirrored from SVO_MAX_LODS; the host passes
/// the live count and this is only the array bound.
#define SCOUT_MAX_CASCADES 16u

/**
 * One cascade, as the march needs to see it. Uploaded by the host once per tick
 * -- it changes when a cascade is brought up or a pool is reallocated, which is
 * rare, but it is a handful of bytes and re-uploading unconditionally is
 * cheaper than tracking when it moved.
 *
 * ⚠️ `pageTable` MAY BE NULL, and that is the ordinary state rather than an
 * error: a cascade nobody brought up has no table. The march skips such a
 * cascade when choosing an LOD, which is what keeps a build with three live
 * cascades behaving exactly as it did.
 *
 * ⚠️ AND THE HOST ONLY EVER FILLS A CASCADE THAT HAS A TABLE OF ITS OWN. A
 * dormant coarse cascade still has a LEGACY per-chunk mip layout indexed by the
 * SHARED chunk table -- a second view of cascade 0 rather than a cascade -- and
 * marching it makes the far field silently stop being requested past whatever
 * distance the cone reaches it at. See the note in SvoScout::dispatch().
 */
struct ScoutCascade {
    const uint32_t* pageTable;   ///< that cascade's table, in GROUP order. Null when dormant.
    const uint8_t*  pool;        ///< its page pool. Null when dormant.

    /// The cascade's grid, in the units its table is indexed by: GROUPS for a
    /// coarse cascade, CHUNKS for the fine one. The host resolves that
    /// distinction (SvoManager::samplingFor) so the kernel does not have to.
    uint32_t gridX, gridY, gridZ;

    /// Voxels per axis in one page: 32 for a migrated cascade, 32/2^lod for a
    /// dormant legacy one. The stride the sampler is handed.
    uint32_t pageDim;

    // World size of one of this cascade's voxels, per axis, in metres.
    //
    // ⚠️ THREE RATHER THAN ONE, BECAUSE A WORLD'S VOXELS NEED NOT BE CUBES.
    // SvoWorldConfig derives getVoxelSizeX/Y/Z from the box and the grid
    // independently, and the editor's default world is 2,000 m over 128 chunks
    // on X and Z against 20 on Y -- so a single "voxel size" here would put a
    // ray's Y coordinate in the wrong page as soon as it left the origin, which
    // is the invisible-wrong-geometry failure coarsePageSpace.h opens by
    // describing.
    float voxelX, voxelY, voxelZ;

    /// The smallest of the three. What the cone is compared against and what a
    /// resident-but-empty step advances by -- the conservative choice on both
    /// counts: it never picks a cascade coarser than the cone allows, and it
    /// never steps over a voxel.
    float voxelMin;
};

// ⚠️ THE HOST MIRRORS THIS STRUCT FIELD FOR FIELD (svoScout.cpp,
// ScoutCascadeGpu) AND NOTHING CHECKS THAT THEY AGREE -- two compilers, no
// shared declaration. Pinning the SIZE is the one cross-check available: a
// field added, removed or reordered on either side changes it, and the symptom
// otherwise is a march reading a voxel size as a grid dimension.
static_assert(sizeof(ScoutCascade) == 48, "host ScoutCascadeGpu in svoScout.cpp must agree");

struct ScoutParams {
    // ── The camera, as an origin and three basis vectors ────────────────────
    //
    // Basis rather than a matrix because the kernel needs exactly one thing
    // from it -- a direction per tile -- and an inverse-view-projection would
    // mean a 4x4 multiply and a perspective divide per ray to recover something
    // the host already had in three vectors.
    float ox, oy, oz;             ///< eye, world space
    float fx, fy, fz;             ///< forward, unit
    float rx, ry, rz;             ///< right  * tan(fovX/2)
    float ux, uy, uz;             ///< up     * tan(fovY/2)

    uint32_t tilesX, tilesY;      ///< the low-resolution ray grid

    /// Half-angle one TILE subtends, in radians. The ray cone's growth rate:
    /// the cone's radius at distance t is coneSlope * t. Derived on the host
    /// from the vertical FOV and the tile count, so the two cannot disagree.
    float coneSlope;

    float tMin, tMax;             ///< march bounds, world metres

    // The world's box. A ray outside it has nothing to report, and clamping the
    // march to it is what stops a 32 km tMax costing 32 km of steps in a scene
    // two kilometres across.
    float worldMinX, worldMinY, worldMinZ;
    float worldMaxX, worldMaxY, worldMaxZ;

    uint32_t cascadeCount;        ///< live cascades, <= SCOUT_MAX_CASCADES

    /// Hard ceiling on steps per ray. A ray that runs out reports nothing and
    /// stops, which is the safe direction: the next frame's ray starts from a
    /// world with more in it and gets further. Without it a pathological
    /// configuration (a zero voxel size, a cascade with a one-voxel page) is an
    /// infinite loop in a kernel, which is a hung display driver.
    uint32_t maxSteps;

    /// Density at or above which a voxel is opaque. The mesher's own iso
    /// threshold, passed rather than assumed so the scout stops where geometry
    /// actually is.
    uint32_t solidThreshold;

    /// How many pending pages ONE ray may report before it gives up and stops.
    ///
    /// The march used to emit the first hole it met and return, on the argument
    /// that what is behind a missing page cannot be judged until the page is
    /// here. That is true and it is also why a hole behind a hole took one frame
    /// per layer to be asked for. Emitting several and marching on trades a few
    /// requests that turn out to be occluded for filling a column in one frame.
    ///
    /// Bounded rather than unlimited: a ray down the length of a cold-loaded
    /// layer would otherwise emit a page per step for the whole march.
    uint32_t maxHolesPerRay;
};

// ---------------------------------------------------------------------------
// THE SPIKE RECORD -- one uint per ray, read by debug_view.hlsl
//
// What the ray ENDED on, plus how many pending pages it reported on the way.
// Written to a D3D12 buffer imported into CUDA, so the debug view reads the
// march's own answer rather than an approximation of it reconstructed from a
// counter.
//
// Layout, and it is mirrored in debug_view.hlsl's SpikeOutcome():
//
//   bits 28..31   outcome, one of SCOUT_TILE_*
//   bits  8..27   holes this ray emitted
//   bits  0.. 7   the cascade the outcome was found at
//
// SCOUT_TILE_NONE is zero so that a buffer nothing wrote reads as "no ray came
// here", which is the honest answer for a tile outside the dispatch.
// ---------------------------------------------------------------------------
#define SCOUT_TILE_NONE     0u   // SKY: no ray, or a ray that met no geometry at all
#define SCOUT_TILE_RESIDENT 1u   // stopped on geometry that is readable
#define SCOUT_TILE_SOLID    2u   // stopped on a uniformly solid page
#define SCOUT_TILE_SPIKE    3u   // found pending geometry and REQUESTED it
#define SCOUT_TILE_FALLBACK 4u   // the 2.5D heightmap owns a column the ray crossed
#define SCOUT_TILE_EXHAUSTED 5u  // ran out of steps inside geometry-bearing pages

__device__ __forceinline__ uint32_t scoutTile(uint32_t outcome, uint32_t holes, uint32_t lod) {
    return (outcome << 28) | ((holes & 0xFFFFFu) << 8) | (lod & 0xFFu);
}

// ---------------------------------------------------------------------------
// THE DEDUP TABLE -- identical in shape to pageid_feedback.hlsl's
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t scoutHash(uint32_t value) {
    // Wang / Jenkins. The low bits of a page index are the X coordinate, so an
    // identity hash would put a whole row of pages in consecutive slots and turn
    // linear probing into a linear scan.
    value = (value ^ 61u) ^ (value >> 16);
    value += value << 3;
    value ^= value >> 4;
    value *= 0x27D4EB2Du;
    value ^= value >> 15;
    return value;
}

/// Appends @p packed to @p outList if no thread has claimed it yet. outList[0]
/// is the count and the ids follow it -- the same layout the HLSL dedup writes,
/// so DensityPager's reader does not care which pass produced the buffer.
__device__ __forceinline__ void scoutEmit(uint32_t packed, uint32_t* table, uint32_t* outList) {
    uint32_t slot = scoutHash(packed) & (SCOUT_HASH_SLOTS - 1u);

    for (uint32_t probe = 0; probe < SCOUT_MAX_PROBES; ++probe) {
        const uint32_t previous = atomicCAS(&table[slot], SCOUT_PAGEID_NONE, packed);

        if (previous == packed) return;              // somebody else already claimed it

        if (previous == SCOUT_PAGEID_NONE) {
            // We won the slot, so we are the one thread that appends.
            const uint32_t at = atomicAdd(&outList[0], 1u);
            if (at < SCOUT_MAX_UNIQUE) outList[1u + at] = packed;
            return;
        }

        slot = (slot + 1u) & (SCOUT_HASH_SLOTS - 1u);
    }

    // Out of probes. Dropped rather than appended unconditionally, because
    // appending here is what would let one hot cluster fill the output list with
    // duplicates and push out everything else. A page that is not reported is
    // merely not requested THIS frame, and the next frame's ray finds it again.
}

// ---------------------------------------------------------------------------
// WHICH CASCADE THIS POINT WANTS
//
// The finest cascade whose voxel is no smaller than the ray cone at this
// distance -- i.e. the finest one worth having. Walking upward from 0 and
// stopping at the first that qualifies also skips DORMANT cascades for free,
// because a cascade with no table cannot qualify.
//
// ⚠️ AND IT NEVER RETURNS A DORMANT CASCADE, which is why the fallback is the
// last LIVE one rather than cascadeCount - 1. A build with three cascades up
// out of eleven must behave exactly as it did; answering "LOD9" there would
// name a table that does not exist and the ray would report nothing forever.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t scoutIdealLod(const ScoutCascade* cascades,
                                                  uint32_t count, float coneRadius) {
    uint32_t coarsestLive = 0u;
    bool haveLive = false;

    for (uint32_t lod = 0; lod < count; ++lod) {
        if (cascades[lod].pageTable == nullptr) continue;

        coarsestLive = lod;
        haveLive = true;

        if (cascades[lod].voxelMin >= coneRadius) return lod;
    }

    // Past every cascade's resolution, or a cone smaller than the finest voxel
    // (which is the near field and answers 0 on the first iteration above).
    return haveLive ? coarsestLive : 0u;
}

/// Where @p p sits in cascade @p lod: its page's index and the voxel inside it.
/// Returns false when the point is outside that cascade's grid, which happens
/// at the world's edge and is not an error.
__device__ __forceinline__ bool scoutLocate(const ScoutCascade& c,
                                            float px, float py, float pz,
                                            float worldMinX, float worldMinY, float worldMinZ,
                                            uint32_t& outPage, uint32_t& outVoxelIndex) {
    // Global voxel coordinate at this cascade. Floor rather than a cast,
    // because a cast truncates toward zero and a point just inside the world's
    // minimum corner has a small negative coordinate -- which would land on
    // voxel 0 instead of being refused.
    const float vfx = floorf((px - worldMinX) / c.voxelX);
    const float vfy = floorf((py - worldMinY) / c.voxelY);
    const float vfz = floorf((pz - worldMinZ) / c.voxelZ);

    if (vfx < 0.0f || vfy < 0.0f || vfz < 0.0f) return false;

    const uint32_t vx = (uint32_t)vfx;
    const uint32_t vy = (uint32_t)vfy;
    const uint32_t vz = (uint32_t)vfz;

    const uint32_t gx = vx / c.pageDim;
    const uint32_t gy = vy / c.pageDim;
    const uint32_t gz = vz / c.pageDim;

    if (gx >= c.gridX || gy >= c.gridY || gz >= c.gridZ) return false;

    // y-major, then z, then x -- the page table's own order, at every cascade.
    // The same spelling as coarseSampleAt() and as pageid_feedback.hlsl; see
    // coarsePageSpace.h on why all three say it identically.
    outPage = gy * c.gridX * c.gridZ + gz * c.gridX + gx;

    const uint32_t lx = vx % c.pageDim;
    const uint32_t ly = vy % c.pageDim;
    const uint32_t lz = vz % c.pageDim;
    outVoxelIndex = ly * c.pageDim * c.pageDim + lz * c.pageDim + lx;
    return true;
}

/// Distance along a ray at which it leaves the world box, or a negative number
/// when it never enters. The standard slab test, with the divide guarded rather
/// than relying on IEEE infinities -- a component of exactly zero is the common
/// case for an axis-aligned view and 0/0 is a NaN that poisons the max.
__device__ __forceinline__ bool scoutClipToWorld(const ScoutParams& p,
                                                 float dx, float dy, float dz,
                                                 float& tEnter, float& tExit) {
    tEnter = p.tMin;
    tExit  = p.tMax;

    const float o[3] = { p.ox, p.oy, p.oz };
    const float d[3] = { dx, dy, dz };
    const float lo[3] = { p.worldMinX, p.worldMinY, p.worldMinZ };
    const float hi[3] = { p.worldMaxX, p.worldMaxY, p.worldMaxZ };

    for (int axis = 0; axis < 3; ++axis) {
        if (fabsf(d[axis]) < 1e-8f) {
            // Parallel to this slab: inside it for the whole ray, or never.
            if (o[axis] < lo[axis] || o[axis] > hi[axis]) return false;
            continue;
        }

        const float inv = 1.0f / d[axis];
        float t0 = (lo[axis] - o[axis]) * inv;
        float t1 = (hi[axis] - o[axis]) * inv;
        if (t0 > t1) { const float swap = t0; t0 = t1; t1 = swap; }

        tEnter = fmaxf(tEnter, t0);
        tExit  = fminf(tExit,  t1);
        if (tEnter > tExit) return false;
    }
    return true;
}

// ===========================================================================
// THE MARCH
//
// One thread per tile. Deliberately not one thread per pixel and not one warp
// per ray: the rays of a tile row are coherent enough that the divergence cost
// is small, and the pass is meant to be a rounding error on the frame -- at
// 1920x1080 in 8x8 tiles this is 32,400 threads, i.e. one small dispatch.
// ===========================================================================
static_assert(sizeof(ScoutParams) == 108, "host ScoutParamsGpu in svoScout.cpp must agree");

extern "C" __global__ void svo_scout_kernel(ScoutParams params,
                                            const ScoutCascade* __restrict__ cascades,
                                            uint32_t* __restrict__ hashTable,
                                            uint32_t* __restrict__ outList,
                                            uint32_t* __restrict__ outTiles) {
    const uint32_t tx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= params.tilesX || ty >= params.tilesY) return;

    const uint32_t tile = ty * params.tilesX + tx;

    // Written BEFORE any early return below, so every tile inside the dispatch
    // carries this ray's answer and never the previous frame's. That is what
    // lets the buffer go uncleared between dispatches -- one write per thread,
    // every thread, rather than a clear pass over a quarter of a megabyte.
    if (outTiles) outTiles[tile] = scoutTile(SCOUT_TILE_NONE, 0u, 0u);

    if (params.cascadeCount == 0u) return;

    // Normalised device coordinates at the tile's CENTRE. Centre rather than
    // corner so a tile's ray represents the pixels it stands for rather than
    // the seam between them -- and so two adjacent tiles cannot both resolve to
    // the same voxel column at grazing angles.
    const float ndcX = (2.0f * ((float)tx + 0.5f) / (float)params.tilesX) - 1.0f;
    const float ndcY = 1.0f - (2.0f * ((float)ty + 0.5f) / (float)params.tilesY);

    float dx = params.fx + ndcX * params.rx + ndcY * params.ux;
    float dy = params.fy + ndcX * params.ry + ndcY * params.uy;
    float dz = params.fz + ndcX * params.rz + ndcY * params.uz;

    const float len = sqrtf(dx * dx + dy * dy + dz * dz);
    if (!(len > 1e-8f)) return;   // the NONE written above stands
    dx /= len; dy /= len; dz /= len;

    float t = params.tMin;
    float tExit = params.tMax;
    if (!scoutClipToWorld(params, dx, dy, dz, t, tExit)) return;

    // A camera inside the world starts at tMin rather than at the box entry.
    t = fmaxf(t, params.tMin);

    // Pending pages this ray has reported. See ScoutParams::maxHolesPerRay.
    uint32_t emitted = 0;

    // The cascade the ray was looking at WHEN IT MET GEOMETRY.
    //
    // ⚠️ NOT "the deepest cascade the march touched", which is what it used to
    // be and is a different claim. A ray into empty sky crosses every cascade on
    // its way to the far plane, so recording the cone's choice per step made
    // every sky tile report the coarsest cascade in the chain -- a readout of
    // how far the ray travelled, presented as a statement about detail somebody
    // asked for. It is set only on the branches below that actually find
    // something.
    uint32_t lastLod = 0;

    // Whether the march crossed a column the heightmap owns.
    //
    // ⚠️ IT CANNOT MEAN "THE RAY MET THE GROUND", AND READING IT THAT WAY WAS
    // THE SKY RENDERING BLUE. SvoManager stamps FALLBACK over a WHOLE COLUMN,
    // floor to ceiling, because the tile kernel's mark/suppress is a per-column
    // decision -- so the air a thousand metres above a hill carries the same
    // state as the hill. Measured on Big.scene: every one of the 240x135 tiles
    // above the horizon, 15,875 rays, reported "heightmap". The flag carries no
    // height information whatever, so it can only qualify an outcome the march
    // reached for another reason. See the end of the march.
    uint32_t sawFallback = 0;

    // A ray that emitted anything is a SPIKE whatever it stopped on afterwards:
    // "this column is missing geometry and I asked for it" is the finding, and
    // stopping on a solid page one step later does not undo it.
#define SCOUT_RECORD(outcome)     do { if (outTiles) outTiles[tile] =         scoutTile(emitted ? SCOUT_TILE_SPIKE : (outcome), emitted, lastLod); } while (0)

    uint32_t step = 0;
    for (; step < params.maxSteps && t < tExit; ++step) {
        const float px = params.ox + dx * t;
        const float py = params.oy + dy * t;
        const float pz = params.oz + dz * t;

        // The cone's radius here, and the cascade it justifies.
        const float coneRadius = params.coneSlope * t;
        const uint32_t lod = scoutIdealLod(cascades, params.cascadeCount, coneRadius);
        const ScoutCascade& c = cascades[lod];

        if (c.pageTable == nullptr) { SCOUT_RECORD(SCOUT_TILE_NONE); return; }

        // The page's span on its SHORTEST axis. Skipping by that can never jump
        // past a page on any axis, which is what makes the empty-space skip an
        // optimisation rather than a hole.
        const float pageSpan = c.voxelMin * (float)c.pageDim;

        uint32_t page = 0, voxel = 0;
        if (!scoutLocate(c, px, py, pz, params.worldMinX, params.worldMinY, params.worldMinZ,
                         page, voxel)) {
            // Outside this cascade's grid. Step by a whole page rather than by a
            // voxel: there is nothing here to sample and the next thing that
            // could be is a page away.
            t += fmaxf(pageSpan, 1e-3f);
            continue;
        }

        const uint32_t state = c.pageTable[page];

        // Recorded, though still skipped: a FALLBACK column is owned by the
        // 2.5D heightmap and has no 3D page to request.
        if (state == SVO_PAGE_FALLBACK) sawFallback = 1u;

        if (state == SVO_PAGE_EMPTY || state == SVO_PAGE_FALLBACK) {
            // ⚠️ THE EMPTY-SPACE SKIP, AND IT IS WHAT MAKES A 32 km MARCH CHEAP.
            // An empty page is empty for its whole span, so the ray jumps the
            // page rather than stepping through it a voxel at a time. At LOD8
            // one page is eight kilometres, so the sky costs a handful of steps.
            t += fmaxf(pageSpan, 1e-3f);
            continue;
        }

        if (svoPageIsPending(state)) {
            // ══ THE WHOLE POINT OF THE PASS ════════════════════════════════════
            //
            // Geometry exists here and is not readable, and a ray from the eye
            // reached it -- so it is both real and wanted, which is exactly the
            // pair the radius shell could only guess at. Emit and stop: what is
            // behind this page cannot be judged until this page is here.
            //
            // ⚠️ svoPageIsPending() AND NOT `state == SVO_PAGE_COMPRESSED`,
            // WHICH IS RULE 2 AND ALSO A CRASH THAT WOULD HAVE HAPPENED.
            //
            // Two things are wrong with naming one sentinel here. The first is
            // the one svo_page_state.cuh's header warns about in the abstract:
            // a sentinel this chain does not name falls THROUGH every branch and
            // is used below as a pool index, so SVO_PAGE_L2_AVAILABLE would have
            // been multiplied by the page stride -- 0xFFFFFFFB * 32768, a read
            // sixteen terabytes past the pool.
            //
            // The second is the one that matters even with the bounds fixed.
            // "Is this COMPRESSED" is a question about the CACHE: it asks
            // whether the evictor put the page there. A cold-loaded `.voxel` has
            // never been in any cache -- its topology is stamped L2_AVAILABLE
            // and nothing has evicted anything -- so the honest answer is no,
            // and the ray would march straight through a mountain it can see.
            // The question this pass is entitled to ask is about EXISTENCE, and
            // that is what pending means. A tier added later joins the set by
            // being added to one predicate rather than to this branch.
            lastLod = lod;
            scoutEmit((lod << SCOUT_PAGEID_CHUNK_BITS) | (page & SCOUT_PAGEID_CHUNK_MASK),
                      hashTable, outList);

            // --- AND KEEP GOING, WHICH IS THE AGGRESSIVE HALF ---
            //
            // Stopping here was correct and slow: what is behind a missing page
            // genuinely cannot be judged until the page arrives, so the ray
            // stopped and the page behind it waited for the next frame. A column
            // n pages deep therefore took n frames to be asked for, and a camera
            // turning towards cold geometry saw the holes fill in one layer at a
            // time.
            //
            // Marching on reports the whole column at once. The requests behind
            // the first may turn out to be occluded once it lands -- that is the
            // price, and it is bounded by maxHolesPerRay and by the dedup table
            // the emit goes through.
            if (++emitted >= params.maxHolesPerRay) { SCOUT_RECORD(SCOUT_TILE_SPIKE); return; }

            t += fmaxf(pageSpan, 1e-3f);
            continue;
        }

        // Opaque; nothing behind it matters.
        if (state == SVO_PAGE_SOLID) { lastLod = lod; SCOUT_RECORD(SCOUT_TILE_SOLID); return; }

        // ⚠️ THE SANCTIONED SPELLING, AS A FLOOR UNDER THE CHAIN ABOVE. Every
        // sentinel is handled by now, so this can only be false if a sixth state
        // is added and this chain is not updated -- and the whole point of the
        // predicate is that such a state must never reach the multiply below.
        // Returning is the safe direction: one ray reports nothing for one
        // frame, against a read of unmapped memory.
        if (!svoPageIsResident(state)) { SCOUT_RECORD(SCOUT_TILE_NONE); return; }

        // Resident. Read the density and stop on the surface.
        const size_t offset = (size_t)state * ((size_t)c.pageDim * c.pageDim * c.pageDim)
                            + (size_t)voxel;
        // ⚠️ THE SOLID-GEOMETRY TEST, AND IT IS THE ONLY THING THAT COUNTS AS A
        // HIT ON A RESIDENT PAGE. A page being resident says the pager holds it,
        // not that anything is standing in it; stopping on residency alone would
        // make every ray through held air report geometry.
        if ((uint32_t)c.pool[offset] >= params.solidThreshold) {
            lastLod = lod;
            SCOUT_RECORD(SCOUT_TILE_RESIDENT);
            return;
        }

        // Empty-ish voxel of a resident page: step by one voxel of THIS cascade.
        // Not by a fixed amount -- the step has to follow the cascade the cone
        // chose, or a distant ray takes a million one-metre steps to cross a
        // kilometre of resident air.
        t += fmaxf(c.voxelMin, 1e-3f);
    }

    // ── THE MARCH ENDED WITHOUT STOPPING ON ANYTHING ───────────────────────
    //
    // ⚠️ REACHING THE END OF THE RAY IS SKY, WHATEVER IT CROSSED ON THE WAY.
    // Three findings used to collapse into one amber "out of steps", and then
    // into FALLBACK's blue the moment any heightmap column was crossed -- which,
    // with columns stamped floor to ceiling, is every ray over terrain. The sky
    // therefore painted as a finding in the view whose whole job is showing
    // where geometry is missing.
    //
    //   ran out of steps, inside heightmap columns -> FALLBACK. The march was
    //       grinding through 2.5D ground it can never request a page for, which
    //       is the one thing the flag can honestly qualify.
    //   ran out of steps otherwise -> EXHAUSTED. The budget was the limit.
    //   reached the far plane or left the world -> NONE, painted strict black.
    //       Nothing was in front of this ray.
    const bool outOfSteps = step >= params.maxSteps;
    const uint32_t ending = !outOfSteps  ? SCOUT_TILE_NONE
                          : sawFallback  ? SCOUT_TILE_FALLBACK
                                         : SCOUT_TILE_EXHAUSTED;
    SCOUT_RECORD(ending);

#undef SCOUT_RECORD
}

// ---------------------------------------------------------------------------
// The table clear. A dispatch rather than a memset of the whole thing because
// the sentinel is 0xFFFFFFFF for the table and 0 for the list's count, and the
// two live in different buffers -- one launch that knows both is cheaper than
// two memsets and cannot get the polarity of one of them wrong.
// ---------------------------------------------------------------------------
extern "C" __global__ void svo_scout_clear_kernel(uint32_t* __restrict__ hashTable,
                                                  uint32_t* __restrict__ outList) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < SCOUT_HASH_SLOTS) hashTable[i] = SCOUT_PAGEID_NONE;

    // Thread zero also resets the output list's count. Folded in here rather
    // than given a dispatch of its own: it has to happen before the march and
    // after nothing, which is exactly this dispatch's contract.
    if (i == 0u) outList[0] = 0u;
}
