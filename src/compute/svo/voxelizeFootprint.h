#pragma once
/**
 * @file voxelizeFootprint.h
 * @brief Which pages a layer's world box covers, and where each of those pages
 *        sits -- for every cascade, derived once.
 *
 * ============================================================================
 * WHY THIS IS ITS OWN FILE, DEVICE-FREE, AND TESTED WITHOUT A CARD
 * ============================================================================
 *
 * "Voxelize Procedural Layer" is a translation between four coordinate spaces
 * and the bug it shipped with was in the translation, not in the CUDA:
 *
 *   1. WORLD metres            -- what the CSG tree's influence box is in
 *   2. the cascade's PAGE GRID -- chunks at LOD0, coarse groups at LOD1..10
 *   3. a SECTOR and a SLOT     -- how the codec addresses 64 pages at a time
 *   4. a POOL PAGE INDEX       -- where the density physically is
 *
 * Every one of those was open-coded at its point of use, and two derivations of
 * one mapping is how a layer ends up claiming coverage of a chunk it never
 * stored, or filing a chunk's bytes under its neighbour's slot. Neither faults.
 * Both produce real geometry standing somewhere nobody authored it -- the
 * "chunks flying off" that this file exists to make impossible to write.
 *
 * So the arithmetic lives here, once, as pure functions over integers. No CUDA,
 * no pager, no store, nothing to bring up: `test_offline_voxelizer.cpp` walks
 * whole grids through the round trips below and a GPU-less runner still proves
 * them. That is the property the old cursor could not have -- its coordinate
 * handling was reachable only through `makeResident()`.
 *
 * ============================================================================
 * ⚠️ THE CHUNK GRID IS UNIFORM IN THE X-DERIVED VOXEL SIZE, ON ALL THREE AXES.
 *    THIS IS THE BUG THAT MADE CHUNKS FLY OFF, AND IT IS ARITHMETIC.
 * ============================================================================
 *
 * `SvoWorldConfig` offers `getVoxelSizeX/Y/Z()`, and they are NOT equal in the
 * shipping world: `Untitled.scene` is 128x20x128 chunks over a 2000 x 300 x 2000
 * box, so X and Z are 0.48828125 m and Y is 0.46875 m -- 4% apart.
 *
 * Nothing that PLACES geometry uses the per-axis numbers. `csg_eval_chunk_kernel`
 * takes ONE `voxelSize`; `csgChunkQueryBounds()` says so in its own comment and
 * uses X's on all three axes; `coarseFillFor()` is handed X's. So a chunk `cy`
 * really covers `worldMin.y + cy * 32 * voxelSizeX`, i.e. 15.625 m of world, and
 * the 15.0 m the per-axis size implies is a volume nothing occupies.
 *
 * The old cursor derived its footprint per axis. The two agree at the world
 * floor and drift by a whole chunk row by mid-height:
 *
 *     world Y = 100 m  ->  footprint said cy = 10, the kernel wrote cy = 9
 *     world Y = 150 m  ->  footprint said cy = 13, the kernel wrote cy = 12
 *
 * A layer therefore claimed rows it never stored (which composite as air -- the
 * HOLES) and stored rows it never claimed (which the compositor skips, so the
 * density sits one row from where its author put it -- the CHUNKS FLYING OFF).
 * Nothing faults, and every counter reads normal.
 *
 * ⚠️ SO EVERY MAPPING BELOW USES `voxelizePageSpan()`, WHICH IS X-DERIVED, AND NO
 * CALLER MAY REACH FOR `getVoxelSizeY()` AGAIN. Not because the per-axis sizes
 * are wrong in themselves -- they describe the box the user typed -- but because
 * they are not the grid the voxels are in.
 *
 * ============================================================================
 * ⚠️ THE FOOTPRINT IS AN OVER-ESTIMATE, DELIBERATELY, AND ONLY IN ONE DIRECTION
 * ============================================================================
 *
 * The minimum is floored and the maximum is ceiled, so the box always contains
 * every page the layer's bounds touch and usually a rind of pages it barely
 * does. That asymmetry is not sloppiness:
 *
 *   * a page voxelized that the layer barely touches costs bytes and composites
 *     as the air it already was;
 *   * a page MISSED is a hole that appears the instant the primitives are
 *     destroyed, in a place nothing will ever ask to have filled again.
 *
 * @see offlineVoxelizer.h, which is the one consumer that walks it.
 */

#include "compute/svo/rockModifier.h"      // WorldBounds
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"

#include <cstdint>

namespace compute::svo {

    /**
     * @brief An inclusive box of PAGE coordinates in one cascade's own grid.
     *
     * "Page" is a chunk at LOD0 and a coarse group at LOD1..10. Inclusive rather
     * than half-open because the maximum corner is what a caller most often
     * wants to test against, and an off-by-one there is exactly the class of
     * mistake this file exists to remove -- so there is one convention and it is
     * stated on the type.
     */
    struct PageBox {
        uint32_t minX = 0, minY = 0, minZ = 0;
        uint32_t maxX = 0, maxY = 0, maxZ = 0;
        bool empty = true;

        uint64_t count() const {
            return empty ? 0 : uint64_t(maxX - minX + 1) * (maxY - minY + 1)
                                                         * (maxZ - minZ + 1);
        }

        bool contains(uint32_t x, uint32_t y, uint32_t z) const {
            return !empty && x >= minX && x <= maxX
                          && y >= minY && y <= maxY
                          && z >= minZ && z <= maxZ;
        }
    };

    /**
     * @brief One layer's footprint, in every cascade's page grid.
     *
     * Index 0 is the chunk grid; 1..SVO_MAX_LODS-1 are the coarse group grids.
     * A cascade the caller did not ask for stays `empty`, which every walk reads
     * as "nothing to do here" rather than as an error.
     */
    struct VoxelizeFootprint {
        PageBox box[SVO_MAX_LODS];

        /// True when at least one cascade has pages. A footprint that is valid
        /// but wholly outside the world is FALSE here -- see
        /// computeVoxelizeFootprint(), which refuses rather than clamping a box
        /// that never intersected the grid into a one-page box at the edge.
        bool valid = false;

        uint64_t totalPages() const {
            uint64_t total = 0;
            for (const PageBox& b : box) total += b.count();
            return total;
        }
    };

    /**
     * @brief Turns a layer's world-space influence box into a page box per
     *        cascade.
     *
     * @param config     the world the boxes are expressed in.
     * @param maxLod     one past the deepest cascade to fill. `1` gives LOD0
     *                   alone, which is what a world with no coarse pager wants;
     *                   `SVO_MAX_LODS` gives the whole chain. Clamped.
     * @param bounds     `CsgTree::influenceBounds()` -- a conservative
     *                   over-estimate, and over is the correct direction.
     *
     * @return false when the bounds are empty, the world is degenerate, or the
     *         box lies wholly outside the grid. In every one of those cases
     *         @p out is left `valid == false` and there is nothing to voxelize.
     *
     * ⚠️ THE COARSE BOXES ARE DERIVED FROM THE CHUNK BOX, not re-derived from
     * the world bounds at the cascade's own step. Two derivations of one
     * footprint is precisely the drift `coarsePageSpace.h` was written to
     * prevent, and the symptom -- a coarse page covering chunks the fine box
     * excluded -- is a seam that only appears at distance.
     */
    bool computeVoxelizeFootprint(const SvoWorldConfig& config, uint32_t maxLod,
                                  const WorldBounds& bounds, VoxelizeFootprint& out);

    // =======================================================================
    // PAGE INDEX <-> PAGE COORDINATE
    //
    // ⚠️ ONE ORDERING, WRITTEN DOWN ONCE: y-major, then z, then x. It is the
    // LOD0 page table's order, `SectorSpace::slotOf()`'s order and
    // `coarseGroupOf()`'s order, and the reason they are all the same is so that
    // a loop copied from one of them into another stays correct.
    //
    // The inverse existed three times in the old cursor, spelled out in place
    // each time. It was right in all three, which is not the point: the fourth
    // copy is the one that transposes z and y, and its symptom is a chunk of
    // density landing a grid-row away from where it was evaluated.
    // =======================================================================

    struct PageCoord {
        uint32_t x = 0, y = 0, z = 0;
        bool valid = false;
    };

    /// Index of (x,y,z) in a cascade whose page grid is @p space.
    /// UINT32_MAX when the coordinate is outside that grid.
    uint32_t pageIndexIn(const SectorSpace& space, uint32_t x, uint32_t y, uint32_t z);

    /// The inverse. `valid == false` when @p pageIndex is past the grid.
    PageCoord pageCoordIn(const SectorSpace& space, uint32_t pageIndex);

    // =======================================================================
    // PAGE -> WORLD
    //
    // What the CSG evaluation needs, and the one place a cascade's scale enters
    // the picture. A coarse page is 32^3 voxels of a LARGER voxel, so its origin
    // is `worldMin + group * 32 * step` -- which is the same formula as the fine
    // one with a different step, and is emphatically NOT `worldMin + anchorChunk
    // * 32 * baseVoxel`. Those agree only at LOD0. See CoarseFillLaunch, whose
    // `gx` field carries the same warning for the same reason.
    // =======================================================================

    /// World size of one voxel at @p lod. X-derived and therefore the same on
    /// every axis -- see the header, and note that this is the number the kernel
    /// is actually handed.
    float voxelizeStep(const SvoWorldConfig& config, uint32_t lod);

    /// World span of one PAGE at @p lod: 32 of the above. THE GRID PITCH, and
    /// the one quantity a chunk box and a world box convert through.
    float voxelizePageSpan(const SvoWorldConfig& config, uint32_t lod);

    /// World position of voxel (0,0,0) of the page at @p coord in cascade @p lod.
    DirectX::XMFLOAT3 voxelizePageOrigin(const SvoWorldConfig& config, uint32_t lod,
                                     const PageCoord& coord);

    /**
     * @brief The world box a cascade's page box occupies.
     *
     * The inverse of computeVoxelizeFootprint()'s rounding, and the one thing
     * that may be used to repaint a departed layer's region: `syncVoxelLayers()`
     * has to dirty exactly the volume the layer covered, and deriving that from
     * `getVoxelSizeY()` dirties a box that drifts from the pages by a row.
     *
     * Empty box in, empty box out.
     */
    WorldBounds pageBoxWorldBounds(const SvoWorldConfig& config, uint32_t lod,
                                   const PageBox& box);

} // namespace compute::svo
