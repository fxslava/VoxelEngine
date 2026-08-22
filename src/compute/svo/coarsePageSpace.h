#pragma once
/**
 * @file coarsePageSpace.h
 * @brief The addressing algebra for uniform 32^3 pages that cover MORE WORLD at
 *        the coarser cascades.
 *
 * ══ WHAT THE MIGRATION ACTUALLY CHANGES, STATED ONCE ═══════════════════════
 *
 * The engine's three cascades are already 1 m, 2 m and 4 m steps: LOD1 is 16^3
 * over a 32 m chunk and LOD2 is 8^3. So "uniform 32^3 pages at those steps" is
 * NOT a change of resolution. It is the statement that a coarse page must cover
 * more world:
 *
 *   | cascade | page | chunks covered | world span | step        |
 *   |---------|------|----------------|------------|-------------|
 *   | LOD0    | 32^3 | 1x1x1          | 32 m       | 1x voxel    |
 *   | LOD1    | 32^3 | 2x2x2          | 64 m       | 2x voxel    |
 *   | LOD2    | 32^3 | 4x4x4          | 128 m      | 4x voxel    |
 *
 * The prize is the far field: 64x fewer LOD2 pages and 64x fewer LOD2 draws for
 * the same coverage, which is the backlog §0.8.4 could not keep up with.
 *
 * ══ WHY THIS FILE EXISTS BEFORE ANY CONSUMER USES IT ═══════════════════════
 *
 * Every consumer of the migration -- the sampler in svo_sampler.cuh AND its
 * second copy in render.cu, the mesher, the bake pipeline's residency and halo
 * sets, MeshResolution's per-chunk records, buildDrawLists() -- has to agree
 * about one thing: WHICH GROUP a chunk belongs to, and where that group's
 * anchor is. They cannot each derive it.
 *
 * A disagreement here is the worst class of bug this codebase has: it is not a
 * crash and not a refusal, it is real geometry standing in the wrong place,
 * appearing minutes later, with nothing connecting it to the arithmetic that
 * caused it. Exactly the shape of the two page-index bugs shift 11 and shift 14
 * spent most of a session each on.
 *
 * So the algebra is one device-free module with its own tests, landing BEFORE
 * the consumers move -- which is also the only way to cut this migration into
 * pieces at all. §0.8.5 warned that a half-migrated page table is the one state
 * nothing else can proceed from; a module nothing calls yet is not a half
 * migration, it is the part that can be finished and checked on its own.
 *
 * ⚠️ NOTHING IN THE ENGINE CALLS THIS YET. It is arithmetic and assertions.
 * The consumer list above is the work that remains.
 *
 * ══ THE DECISION THIS ENCODES, AND THE ONE IT DOES NOT ═════════════════════
 *
 * DECIDED (developer, shift 18): the coarse cascades get their OWN page tables
 * and their OWN pools, sized independently. Sharing the LOD0 page index is one
 * line and costs 476 MiB of mostly-unused VRAM -- it would spend the paging
 * work's entire reclaim to buy the thing paging was for. coarseTableCells() and
 * coarsePoolBytes() are what make that saving a number rather than a claim, and
 * CoarsePageSpaceTest asserts the 476 MiB.
 *
 * NOT DECIDED HERE: how a coarse page is FILLED. The developer's answer is CSG
 * re-evaluation at the scaled step (see coarseWorldStep()), which needs nothing
 * resident and is a pure function of world position -- but it does not see
 * freeform sculpt edits, so distant geometry shows the procedural world and the
 * near field the edited one. That is a visible behaviour trade and it belongs in
 * the kernel that does the filling, not in the addressing.
 */

#include "compute/svo/svoManager.h"

#include <cstddef>
#include <cstdint>

namespace compute::svo {

    /// Chunks per axis one page of @p lod covers. 1, 2, 4.
    ///
    /// This is the ONLY place the 2x/4x multiplier is written down. Every world
    /// span, every table dimension and every step below is derived from it, so
    /// a fourth cascade costs one constant and not a search.
    inline constexpr uint32_t coarseGroupSpan(uint32_t lod) {
        return 1u << lod;
    }

    /// Chunks one page of @p lod covers in total. 1, 8, 64.
    inline constexpr uint32_t coarseGroupChunks(uint32_t lod) {
        return coarseGroupSpan(lod) * coarseGroupSpan(lod) * coarseGroupSpan(lod);
    }

    /// Voxels per axis in a page, at EVERY cascade. The whole point of the
    /// migration: uniform pages, differing only in what one voxel covers.
    inline constexpr uint32_t kCoarsePageDim = SVO_PAGE_DIM;

    /// Bytes one page occupies, at every cascade. Identical to a LOD0 page,
    /// which is what lets one arena slot serve any cascade -- and is why
    /// DensityArena needs no change for this at all.
    inline constexpr uint32_t kCoarsePageBytes = SVO_PAGE_VOXELS;

    static_assert(kCoarsePageBytes == 32768u,
                  "an arena slot, a codec data block and a packet chunk are all this constant");

    /// World size of one voxel at @p lod, given the LOD0 voxel size. The
    /// spatial multiplier applied to AST sampling: 1x, 2x, 4x.
    inline constexpr float coarseWorldStep(float baseVoxelSize, uint32_t lod) {
        return baseVoxelSize * static_cast<float>(coarseGroupSpan(lod));
    }

    /// World size of one PAGE at @p lod. 32 m, 64 m, 128 m at 1 m voxels.
    inline constexpr float coarsePageWorldSpan(float baseVoxelSize, uint32_t lod) {
        return coarseWorldStep(baseVoxelSize, lod) * static_cast<float>(kCoarsePageDim);
    }

    /**
     * @brief A cascade's page-table dimensions, in GROUPS.
     *
     * ⚠️ CEIL DIVISION, AND IT IS NOT A ROUNDING PREFERENCE. A 129-chunk axis at
     * LOD2 needs 33 groups, not 32: the last group covers one chunk and three
     * quarters of empty space. Flooring loses the final chunks entirely, which
     * is a strip of world at the grid's maximum corner that has coarse geometry
     * nowhere and cannot be paged in at all -- and the editor's live grid is
     * 128x20x128, whose Y axis (20) is a multiple of neither 2 nor 4.
     */
    struct CoarseGrid {
        uint32_t x = 0, y = 0, z = 0;

        size_t cells() const {
            return static_cast<size_t>(x) * static_cast<size_t>(y) * static_cast<size_t>(z);
        }
    };

    CoarseGrid coarseGridFor(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod);

    /**
     * @brief Which group of @p lod a chunk belongs to, and where in the
     *        cascade's page table that group sits.
     *
     * ⚠️ THE INDEX USES THE SAME Y-MAJOR-THEN-Z-THEN-X ORDER THE LOD0 PAGE
     * TABLE USES, over the coarse grid. Spelled the same way deliberately: a
     * coarse table with its own ordering would be correct in isolation and
     * wrong the first time somebody copied a loop from the fine one.
     */
    struct GroupRef {
        uint32_t gx = 0, gy = 0, gz = 0;   ///< coordinates in the coarse grid
        uint32_t index = UINT32_MAX;       ///< into the cascade's page table
        bool valid = false;
    };

    GroupRef coarseGroupOf(int32_t cx, int32_t cy, int32_t cz, uint32_t lod,
                           uint32_t gridX, uint32_t gridY, uint32_t gridZ);

    /**
     * @brief The MINIMUM-CORNER chunk of a group -- its anchor.
     *
     * What the sampler needs to turn a global voxel coordinate into a page-local
     * one, and what a coarse bake job is keyed on. Always inside the grid when
     * the group is valid, because ceil division only ever adds groups past the
     * end and never moves an anchor past it.
     */
    struct GroupAnchor {
        int32_t cx = 0, cy = 0, cz = 0;
        bool valid = false;
    };

    GroupAnchor coarseGroupAnchor(uint32_t groupIndex, uint32_t lod,
                                  uint32_t gridX, uint32_t gridY, uint32_t gridZ);

    /// Page-table entries a cascade needs for a grid of this size.
    size_t coarseTableCells(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod);

    // ═══════════════════════════════════════════════════════════════════════
    // THE VOXEL-SPACE HALF -- WHAT THE SAMPLER NEEDS
    //
    // Everything above is about CHUNKS. The sampler is handed a GLOBAL VOXEL
    // coordinate at a cascade and has to answer "which page, and where in it",
    // which is a different mapping over a different grid -- and it is the
    // mapping that is invisible when it is wrong.
    //
    // ⚠️ THE GLOBAL VOXEL GRID DOES NOT CHANGE UNDER THE MIGRATION, and that is
    // the fact the whole exercise turns on. At cascade l the world is
    // `gridX * 32 / 2^l` voxels across today (gridX chunks of SVO_LOD_DIM[l] =
    // 32/2^l voxels) and `groups * 32` voxels across afterwards, and those are
    // the same number. So every caller that already computes a global voxel
    // coordinate keeps computing exactly the same one, and NOTHING about the
    // sample positions moves. What changes is only the second half:
    //
    //     today   page = pageTable[ v / lodDim ]   local = v % lodDim   (lodDim = 32/2^l)
    //     after   page = coarse[l][ v / 32 ]       local = v % 32       (always 32)
    //
    // Which makes the migrated sampler SIMPLER than the one it replaces: the
    // stride is a compile-time 32 at every cascade instead of a runtime lodDim,
    // and the per-cascade variation moves entirely into which table and which
    // pool it is handed.
    // ═══════════════════════════════════════════════════════════════════════

    /// Voxels per axis over the whole world at @p lod. `groups * 32`, so it
    /// covers the ceil-division slack at the maximum corner -- a voxel out
    /// there resolves to a real page whose far side is outside the authored
    /// world and evaluates to air, which is correct and is what the coarse
    /// table's extra groups exist for.
    struct CoarseVoxelGrid {
        uint32_t x = 0, y = 0, z = 0;
    };

    CoarseVoxelGrid coarseVoxelGrid(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod);

    /**
     * @brief Which page a global voxel coordinate falls in at @p lod, and where.
     *
     * The sampler's whole arithmetic, in one place, so `svo_sampler.cuh` and
     * `render.cu`'s second copy of it cannot drift apart -- which is the exact
     * failure §0.8.5 names as the worst this codebase has: not a crash and not a
     * refusal, but real geometry standing somewhere nobody authored it, minutes
     * later, with nothing connecting it to the arithmetic that caused it.
     */
    struct CoarseSample {
        uint32_t groupIndex = UINT32_MAX;  ///< into the cascade's page table
        uint32_t lx = 0, ly = 0, lz = 0;   ///< voxel within the 32^3 page

        /// Offset within the page, in the pool's own y-major-then-z-then-x
        /// order -- the same order csg_eval_chunk_kernel writes and
        /// generate_brick_mip_kernel reads. Spelled here rather than at the
        /// three call sites that would each get to spell it differently.
        uint32_t localIndex = 0;

        bool valid = false;
    };

    CoarseSample coarseSampleAt(int32_t vx, int32_t vy, int32_t vz, uint32_t lod,
                                uint32_t gridX, uint32_t gridY, uint32_t gridZ);

    // ═══════════════════════════════════════════════════════════════════════
    // THE FILL -- AND IT NEEDS NO KERNEL CHANGE AT ALL
    //
    // The developer's decision is CSG re-evaluation at the scaled step. Reading
    // csg_eval_chunk_kernel, that turns out to cost nothing on the device side,
    // and the reason is worth writing down because it is not obvious from the
    // objective:
    //
    //     wx = worldMinX + (chunk.cx * lodDim + lx) * voxelSize
    //
    // There is no chunk term in that beyond the multiply -- the kernel evaluates
    // density as a pure function of world position (§0.7.3). So handing it
    // lodDim = 32, voxelSize = baseVoxelSize * span, and a ChunkParams whose
    // cx/cy/cz are the GROUP's coordinates produces exactly the coarse page:
    //
    //     wx = worldMin + (group * 32 + lx) * (base * span)
    //        = worldMin + group * (32 * span * base) + lx * (base * span)
    //
    // which starts at the group's anchor chunk's own world origin and steps at
    // the cascade's step. coarseFillFor() is that substitution, and the test
    // beside it asserts the world origin it produces equals the one the ANCHOR
    // CHUNK produces -- so the two derivations have to agree rather than merely
    // both look right.
    //
    // ⚠️ THE TRADE THIS ENCODES IS STILL THE DEVELOPER'S AND IS STILL REAL. A
    // coarse page re-evaluated from the CSG stack does not see freeform sculpt
    // density, which lives only in the bitstream. Distant geometry therefore
    // shows the procedural world and the near field the edited one. At a 4 m
    // step a sculpt stroke is mostly below the sampling resolution anyway, which
    // is why the trade is acceptable -- but it is a visible behaviour and not an
    // implementation detail.
    // ═══════════════════════════════════════════════════════════════════════

    /// The three substitutions that turn a LOD0 chunk evaluation into a coarse
    /// page evaluation. Everything else about the launch is unchanged.
    struct CoarseFillLaunch {
        /// What to pass as the kernel's `lodDim`. 32 at every cascade -- the
        /// whole point of uniform pages.
        uint32_t pageDim = kCoarsePageDim;

        /// What to pass as `voxelSize`. baseVoxelSize * span.
        float voxelStep = 0.0f;

        /// What to put in ChunkParams::c{x,y,z}. THE GROUP'S COORDINATES, not
        /// the anchor chunk's -- the kernel multiplies these by pageDim, so
        /// passing the anchor (which is group * span) would place the page
        /// `span` times too far from the origin. That is the one substitution
        /// with a plausible wrong answer, which is why it is a named field
        /// rather than something the caller works out.
        int32_t gx = 0, gy = 0, gz = 0;

        bool valid = false;
    };

    CoarseFillLaunch coarseFillFor(uint32_t groupIndex, uint32_t lod,
                                   uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                                   float baseVoxelSize);

    /// World position of a coarse page's voxel (0,0,0) on one axis, derived the
    /// FILL's way: `worldMin + gx * pageDim * step`. The test pairs it against
    /// the anchor chunk's own origin, which is derived the CHUNK way.
    inline float coarsePageWorldOrigin(float worldMinAxis, int32_t groupAxis,
                                       float baseVoxelSize, uint32_t lod) {
        return worldMinAxis + static_cast<float>(groupAxis)
                            * static_cast<float>(kCoarsePageDim)
                            * coarseWorldStep(baseVoxelSize, lod);
    }

    /**
     * @brief Bytes a cascade's pool costs for @p pages of it.
     *
     * Trivial, and here so the comparison below is spelled in one place rather
     * than recomputed by whoever next argues about it.
     */
    inline constexpr size_t coarsePoolBytes(size_t pages) {
        return pages * static_cast<size_t>(kCoarsePageBytes);
    }

    /**
     * @brief What the SHARED-INDEX design would have cost, for the same
     *        residency, against what the separate one costs.
     *
     * ══ THE 476 MiB, AS ARITHMETIC RATHER THAN AS A CLAIM ══════════════════
     *
     * Keeping "one page index addresses all three pools" means every arena slot
     * reserves a 32 KiB page in all three pools whether or not the chunk is a
     * group anchor -- 3 x 32768 bytes per slot, of which the LOD1 page is unused
     * for 7 slots in 8 and the LOD2 page for 63 in 64. At 8,192 slots that is
     * 768 MiB against the 256 MiB the fine pool alone needs.
     *
     * Sizing the coarse pools independently means each holds only as many pages
     * as there are GROUPS worth caring about, which is the residency the arena
     * grants divided by the group size.
     *
     * @param slots       arena slots, i.e. the fine cascade's residency.
     * @param outShared   bytes the shared-index design costs.
     * @param outSeparate bytes the separate design costs for the SAME fine
     *                    residency plus a proportionate coarse one.
     * @param cascades    how deep a chain to price. Defaults to the engine's.
     *
     * ⚠️ THE CASCADE COUNT IS A PARAMETER SO THE 476 MiB SURVIVES. That figure
     * is the THREE-CASCADE chain's overhead and is the number §0.8.5 argued
     * against the shared design on; pricing eleven cascades gives a much larger
     * one, which would look like the decision record drifting rather than the
     * chain getting deeper. The test asserts both: the historic three-cascade
     * figure, unchanged, and what the shipped chain costs.
     */
    void coarsePoolComparison(uint32_t slots, size_t& outShared, size_t& outSeparate,
                              uint32_t cascades = SVO_MAX_LODS);

} // namespace compute::svo
