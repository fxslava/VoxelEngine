// svo_sampler.cuh
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// The sentinels and svoPageIsResident() live here so render.cu and mc.cu share
// exactly one definition of them. They must also match the C++ side in
// svoManager.h, which static_asserts against these values.
#include "svo_page_state.cuh"

/**
 * @brief Universal function to fetch a voxel's density from global coordinates.
 */
__device__ __forceinline__ uint8_t getVoxelDensityLOD(
    int gx, int gy, int gz, 
    const uint32_t* pageTable, // __restrict__ removed
    const uint8_t* lodPool,    // __restrict__ removed
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lodDim) 
{
    // Guard against leaving the global grid (negative coordinates)
    if (gx < 0 || gy < 0 || gz < 0) return 0;
    
    uint32_t cx = (uint32_t)gx / lodDim; 
    uint32_t cy = (uint32_t)gy / lodDim; 
    uint32_t cz = (uint32_t)gz / lodDim;
    
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return 0;

    // FORCED 64-bit math (size_t) to prevent overflow in Release!
    size_t macroIdx = (size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx;
    uint32_t pageState = pageTable[macroIdx];

    // One test covering every sentinel, so a state added later cannot fall
    // through and be multiplied by the page stride. See svo_page_state.cuh.
    if (svoPageIsSentinel(pageState)) return svoSentinelDensity(pageState);

    uint32_t lx = (uint32_t)gx % lodDim;
    uint32_t ly = (uint32_t)gy % lodDim; 
    uint32_t lz = (uint32_t)gz % lodDim;
    
    // Strict pool offset computation via 64-bit types
    size_t voxelOffset = (size_t)pageState * (lodDim * lodDim * lodDim) + 
                         (size_t)ly * (lodDim * lodDim) + 
                         (size_t)lz * lodDim + lx;
                         
    return lodPool[voxelOffset];
}

// ============================================================================
// RULE 4 -- THE MESHER-LEVEL FALLBACK ("THE PLUG")
// ============================================================================
//
// A chunk whose density is not resident meshes to NOTHING, and nothing is a
// hole. Under a moving camera the L1 arena churns constantly, so holes open and
// close across the near field -- the "swiss cheese" this shift is named for.
//
// == WHY THE SUBSTITUTION IS HERE AND NOT IN THE DRAW LIST ===================
//
// The obvious repair is on the draw side: if a chunk's mesh is missing, draw
// its coarse PARENT's mesh instead. It is wrong twice over, and the first way
// is geometric.
//
// A LOD1 block covers the volume of EIGHT LOD0 chunks. If seven of them are
// resident and one is not, drawing the parent puts a second surface over all
// seven -- two runs of marching cubes over one volume at two scales, z-fighting
// across every face of the overlap. There is no way to draw a PARTIAL block
// out of the geometry cache: a block is a contiguous vertex range and its
// vertices are wherever the mesher put them.
//
// The second way is worse because it is invisible. Holding a region at its
// parent means the fine chunks inside it stop being DRAWN, so they stop being
// reported by the screen-space feedback, so they stop being requested, so they
// never arrive. Measured on `Big_Vox.scene`: the picture stalled at 29 chunks
// and 4 draw commands and stayed there.
//
// == THE PLUG =================================================================
//
// So the substitution happens where the geometry is MADE. The mesher is already
// meshing a specific chunk over a specific cell list -- the chunk's own cells,
// and no others. When a sample lands in a chunk whose page is not readable, it
// is answered from the finest RESIDENT ancestor instead of with a zero. The
// marching cubes then runs exactly where it always would, over the chunk's own
// AABB, and produces a blockier surface in the right place at the right size.
//
// Nothing overlaps, because nothing moved. The seven resident neighbours draw
// their own fine meshes and the eighth draws a coarse plug of its own, and the
// two meet at the chunk boundary the way any two cascades meet.
//
// == ⚠️ EVERY PASS OVER A CELL MUST USE THIS OR NONE MAY =================
//
// The extraction, the cost estimate and the generation all classify the same
// cells, and mc.cu's own header says why they share their classification: an
// estimate that promises a vertex count the generation does not deliver is the
// one failure the VRAM governor cannot recover from, because it learns of the
// shortfall only after the buffers are committed. A fallback in one of the
// three and not the others is exactly that bug.
// ============================================================================

/**
 * @brief One cascade COARSER than the one being meshed, as the plug walk needs
 *        it.
 *
 * ⚠️ `shift` IS RELATIVE TO THE BASE CASCADE, NOT ABSOLUTE. A voxel of
 * cascade l is 2^l base-world voxels across, so a global voxel coordinate at
 * cascade `base` maps to cascade l by `v >> (l - base)`. Storing the difference
 * rather than l is what lets a COARSE bake job (base 2, say) use the same walk
 * as a fine one without the kernel knowing which cascade it is meshing.
 */
struct SvoParentCascade {
    const uint32_t* pageTable;   ///< that cascade's table, in GROUP order
    const uint8_t*  pool;        ///< its page pool
    uint32_t gridX, gridY, gridZ;///< its grid, in the units its table is indexed by
    uint32_t pageDim;            ///< voxels per axis in one of its pages
    uint32_t shift;              ///< right-shift from the base cascade's voxel grid
};

// The host mirrors this field for field in svoManager.cpp. Two compilers, no
// shared declaration -- the same situation the page-state mirror is in, handled
// the same way. Pinning the size is the one cross-check available.
static_assert(sizeof(SvoParentCascade) == 40, "host mirror in svoManager.cpp must agree");

/**
 * @brief How many cascades above the one being meshed a plug may be taken from.
 *
 * ⚠️ THE UNBOUNDED WALK IS NOT A SLOWER VERSION OF THIS, IT IS GARBAGE ON
 * SCREEN, AND IT SHIPPED FOR ONE BUILD. Left to climb, the walk always
 * succeeds: the deep cascades are ONE PAGE EACH over the whole world (§0.17.2),
 * so LOD7..LOD10 are permanently resident. Every pending chunk therefore found
 * an "ancestor" -- at LOD10, whose 32 voxels span the entire world, several
 * kilometres each.
 *
 * Sampling that inside a 32 m chunk gives a value that barely changes across
 * the chunk, so the marching cubes produced either nothing at all or ONE flat
 * quad where the iso happened to cross -- chunk-sized plates and slabs, at
 * every angle, scattered through the near field. It reads as geometry in the
 * wrong place and it is geometry at the wrong SCALE.
 *
 * Two cascades is the bound because that is where a substitute still says
 * something: the parent's voxel is 4x the child's, which is blocky and
 * recognisably the same surface. Past that the ancestor is not a coarser
 * version of this chunk, it is a different object -- and the right
 * representation for a region that far from any resident detail is the coarse
 * cascade's OWN mesh, which the draw list already selects. Answering with the
 * sentinel (no geometry) hands the region back to it.
 */
#define SVO_MAX_PLUG_DEPTH 2u

/**
 * @brief The finest RESIDENT ancestor's density at a base-cascade voxel, or the
 *        base sentinel's own answer when nothing near enough is readable.
 *
 * Only called when the base page is PENDING. Split out so the hot path -- a
 * resident page -- keeps its original shape and cost exactly.
 */
__device__ __forceinline__ uint8_t svoPlugDensity(
    int gx, int gy, int gz,
    uint32_t baseState,
    const SvoParentCascade* parents, uint32_t parentCount)
{
    for (uint32_t i = 0; i < parentCount; ++i) {
        const SvoParentCascade p = parents[i];
        if (p.pageTable == nullptr || p.pool == nullptr || p.pageDim == 0) continue;

        // ⚠️ THE BOUND, AND IT IS THE DIFFERENCE BETWEEN A PLUG AND A PLATE.
        // See SVO_MAX_PLUG_DEPTH. The chain is ascending, so once one entry is
        // too coarse every later one is: break rather than continue.
        if (p.shift > SVO_MAX_PLUG_DEPTH) break;

        const uint32_t vx = (uint32_t)gx >> p.shift;
        const uint32_t vy = (uint32_t)gy >> p.shift;
        const uint32_t vz = (uint32_t)gz >> p.shift;

        const uint32_t px = vx / p.pageDim, py = vy / p.pageDim, pz = vz / p.pageDim;
        if (px >= p.gridX || py >= p.gridY || pz >= p.gridZ) continue;

        const uint32_t state = p.pageTable[(size_t)py * p.gridX * p.gridZ
                                         + (size_t)pz * p.gridX + px];

        if (svoPageIsResident(state)) {
            const uint32_t lx = vx % p.pageDim, ly = vy % p.pageDim, lz = vz % p.pageDim;
            const size_t offset = (size_t)state * ((size_t)p.pageDim * p.pageDim * p.pageDim)
                                + (size_t)ly * p.pageDim * p.pageDim
                                + (size_t)lz * p.pageDim + lx;
            return p.pool[offset];
        }

        // ⚠️ A PARENT'S EMPTY OR SOLID IS AUTHORITATIVE AND STOPS THE WALK.
        // It is a statement about the whole volume this voxel sits in, made at a
        // coarser scale, so nothing coarser still can contradict it -- and
        // continuing would let a page four cascades up, covering kilometres,
        // overrule a page that covers metres.
        if (state == SVO_PAGE_SOLID) return (uint8_t)255;
        if (state == SVO_PAGE_EMPTY) return (uint8_t)0;

        // FALLBACK, or pending in its own right: this ancestor cannot answer
        // either. Keep climbing.
    }

    return svoSentinelDensity(baseState);
}

/**
 * @brief getVoxelDensityLOD(), with the plug walk behind it.
 *
 * Identical in every respect when @p parentCount is zero, which is what every
 * caller that has not been given a chain passes -- so the pre-rule-4 behaviour
 * is reachable by construction rather than by care.
 */
__device__ __forceinline__ uint8_t getVoxelDensityPlugged(
    int gx, int gy, int gz,
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lodDim,
    const SvoParentCascade* parents, uint32_t parentCount)
{
    if (gx < 0 || gy < 0 || gz < 0) return 0;

    const uint32_t cx = (uint32_t)gx / lodDim;
    const uint32_t cy = (uint32_t)gy / lodDim;
    const uint32_t cz = (uint32_t)gz / lodDim;
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return 0;

    const size_t macroIdx = (size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx;
    const uint32_t pageState = pageTable[macroIdx];

    if (svoPageIsSentinel(pageState)) {
        // Only a PENDING chunk has a plug to look for. EMPTY, SOLID and
        // FALLBACK are the base cascade's own final answers about this volume,
        // and an ancestor may not overrule them: a page marked EMPTY here is
        // provably air, whatever a coarser sampling of the neighbourhood says.
        if (parents != nullptr && parentCount > 0 && svoPageIsPending(pageState)) {
            return svoPlugDensity(gx, gy, gz, pageState, parents, parentCount);
        }
        return svoSentinelDensity(pageState);
    }

    const uint32_t lx = (uint32_t)gx % lodDim;
    const uint32_t ly = (uint32_t)gy % lodDim;
    const uint32_t lz = (uint32_t)gz % lodDim;

    const size_t voxelOffset = (size_t)pageState * (lodDim * lodDim * lodDim)
                             + (size_t)ly * (lodDim * lodDim)
                             + (size_t)lz * lodDim + lx;
    return lodPool[voxelOffset];
}

/**
 * @brief True when this chunk's own page is unreadable AND some ancestor can
 *        stand in for it -- i.e. the mesher should treat it as a full chunk of
 *        density rather than as a uniform one.
 *
 * ⚠️ THIS IS WHAT UNLOCKS THE CELL LIST, AND WITHOUT IT THE PLUG NEVER
 * RUNS. The extraction and the estimate both take a fast path for a chunk whose
 * page is a sentinel: only the +X/+Y/+Z boundary cells can produce geometry,
 * because the interior is uniform. That is exactly right for EMPTY and SOLID
 * and exactly wrong for a chunk that is about to be plugged -- its interior is
 * whatever its ancestor holds, which is the geometry the plug exists to draw.
 */
__device__ __forceinline__ bool svoChunkHasPlug(
    uint32_t cx, uint32_t cy, uint32_t cz,
    const uint32_t* pageTable, uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    uint32_t lodDim,
    const SvoParentCascade* parents, uint32_t parentCount)
{
    if (parents == nullptr || parentCount == 0) return false;
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return false;

    const uint32_t state = pageTable[(size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx];
    if (!svoPageIsPending(state)) return false;

    // One probe at the chunk's minimum corner. A chunk maps into exactly ONE
    // page of any given ancestor -- its voxel range is aligned to its own size
    // and every coarser page is a whole multiple of that -- so the corner's
    // answer is the whole chunk's answer about WHICH ancestor serves it.
    const int gx = (int)(cx * lodDim);
    const int gy = (int)(cy * lodDim);
    const int gz = (int)(cz * lodDim);

    for (uint32_t i = 0; i < parentCount; ++i) {
        const SvoParentCascade p = parents[i];
        if (p.pageTable == nullptr || p.pool == nullptr || p.pageDim == 0) continue;

        // The same bound the sampler applies. The two must agree exactly: this
        // one decides whether the chunk's interior cells are emitted at all, and
        // a cell emitted here that the sampler then refuses to answer for is a
        // cell whose eight corners all read as the base sentinel -- no crossing,
        // no geometry, and a whole chunk of cells estimated and meshed for
        // nothing.
        if (p.shift > SVO_MAX_PLUG_DEPTH) break;

        const uint32_t px = ((uint32_t)gx >> p.shift) / p.pageDim;
        const uint32_t py = ((uint32_t)gy >> p.shift) / p.pageDim;
        const uint32_t pz = ((uint32_t)gz >> p.shift) / p.pageDim;
        if (px >= p.gridX || py >= p.gridY || pz >= p.gridZ) continue;

        const uint32_t ps = p.pageTable[(size_t)py * p.gridX * p.gridZ
                                      + (size_t)pz * p.gridX + px];

        if (svoPageIsResident(ps)) return true;
        if (ps == SVO_PAGE_SOLID || ps == SVO_PAGE_EMPTY) return false;  // authoritative
    }
    return false;
}
