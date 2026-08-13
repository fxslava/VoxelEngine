/**
 * @file caveModifier.h
 * @brief Where a subtractive cave reaches, and which macro-chunks that PROMOTES.
 *
 * The CPU half of the cave modifier -- no CUDA, so the geometry can be unit
 * tested on a GPU-less machine, exactly as rockModifier.h and sphereModifier.h
 * are.
 *
 * THE DIFFERENCE FROM THE OTHER TWO IS THE WORD "PROMOTES".
 *
 * A rock or a sphere ADDS density, and the chunks it covers are simply the
 * chunks it writes into. A cave REMOVES density, and the chunks it covers are
 * chunks that must stop being 2.5D at all:
 *
 *   - Terrain lives on the 2D canvas and costs no pages. A column's occupancy
 *     is one number, "where does the solid stop", and that is all a heightfield
 *     can say.
 *   - A void beneath a surface makes the answer solid/air/solid. No height
 *     describes it. The chunk therefore has to carry real voxels.
 *
 * So this file's chunk collection goes through collectPromotionBounds() rather
 * than collectOverlappedChunks(): the returned set is the promotion set, and
 * materialising it is what turns a stretch of canvas into 3D geometry. The tile
 * renderer suppresses the 2.5D tile for any column that ends up holding a real
 * page, and the boundary chunks are pinned to LOD0, so the two representations
 * meet without a crack.
 *
 * @see compute/svo/terrainFootprint.h for ChunkBounds and collectPromotionBounds().
 * @see scene/sceneComponents.h for the authored parameters.
 */

#pragma once

#include "compute/svo/rockModifier.h"      // WorldBounds, ChunkRef, ellipsoidWorldBounds
#include "compute/svo/svoManager.h"
#include "compute/svo/terrainFootprint.h"  // ChunkBounds, collectPromotionBounds
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <cstdint>
#include <vector>

namespace compute::svo {

    /**
     * @brief Exact world bounds of the cave's void.
     *
     * The same ellipsoid the analytic sphere is, and it goes through the same
     * shared helper for the same reason -- see ellipsoidWorldBounds().
     *
     * A non-positive or NaN radius yields the empty box, which promotes nothing.
     */
    WorldBounds caveWorldBounds(const core::VoxelCaveComponent& cave,
                                const core::transform& xf);

    /**
     * @brief The macro-chunk RANGE this cave promotes to 3D.
     *
     * Dilated by one voxel per side before the range is taken, for the reason
     * collectOverlappedChunks() documents: Marching Cubes reconstructs a cell
     * from the eight corners at (x..x+1), so a surface sitting exactly on a
     * chunk's last voxel plane is read from densities one voxel into the NEXT
     * chunk. Without the dilation the cave develops a seam precisely at the
     * chunk boundary -- and for a void that seam is a wall across the tunnel.
     */
    ChunkBounds cavePromotionBounds(const SvoWorldConfig& config,
                                     const core::VoxelCaveComponent& cave,
                                     const core::transform& xf);

    /**
     * @brief The promotion range, enumerated into @p outChunks.
     *
     * @param limit Refuses -- returning 0 and leaving @p outChunks empty -- when
     *              the range exceeds this many chunks. A cave large enough to
     *              promote thousands of chunks is an authoring mistake that
     *              would exhaust the page pool, and failing loudly beats
     *              half-materialising a world.
     * @return Number of chunks appended.
     */
    uint32_t collectCaveChunks(const SvoWorldConfig& config,
                               const core::VoxelCaveComponent& cave,
                               const core::transform& xf,
                               std::vector<ChunkRef>& outChunks,
                               uint64_t limit = 4096);

} // namespace compute::svo
