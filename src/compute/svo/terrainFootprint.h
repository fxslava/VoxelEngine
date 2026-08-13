/**
 * @file terrainFootprint.h
 * @brief Where a terrain layer reaches, in the two coordinate systems the
 *        hybrid world actually has.
 *
 * This file used to be heightmapModifier.h, and its job used to be to answer
 * "which macro-chunks does this heightmap voxelise into". That question was the
 * wrong one, and answering it was what made terrain unaffordable:
 *
 *   The editor's default world is 128 x 20 x 128 = 327,680 macro-chunks and the
 *   page pool holds 32,768. A heightmap covers ALL of them in X and Z. So the
 *   old path either enumerated a footprint ten times larger than the world can
 *   hold, or -- as it ended up doing -- silently applied itself only to whatever
 *   happened to be resident, which is not a definition of terrain so much as a
 *   description of the page pool.
 *
 * TERRAIN IS 2.5D UNTIL SOMETHING MAKES IT 3D
 *
 * A heightfield is a function of world X and Z. Storing it as voxels spends a
 * whole third dimension representing "solid, all the way down" -- and that third
 * dimension is where all the memory went. So the hybrid world keeps terrain in
 * a 2D canvas (see terrainCanvas.h) and PROMOTES a macro-chunk to real 3D voxels
 * only where something genuinely non-heightfield lives in it: a cave, an
 * overhang, an arch.
 *
 * That gives a layer two footprints, and they are not the same shape:
 *
 *   BakeRect     -- the 2D rect of CANVAS TEXELS the layer composites into.
 *                   This is the dirty rect. It is what bounds the compositing
 *                   dispatch, and it is why editing one 200 m hill does not cost
 *                   an 8192^2 kernel launch.
 *
 *   ChunkBounds  -- the PROMOTION SET: the macro-chunk range that has to hold
 *                   real voxels. For a pure heightfield layer this is EMPTY,
 *                   which is the entire point. It becomes non-empty only when a
 *                   subtractive/volumetric modifier overlaps the layer.
 *
 * ChunkBounds is kept rather than deleted because the promotion set is a chunk
 * range and asks exactly the same six-integer containment question the old
 * footprint did. Only its MEANING changed: it no longer says "terrain lives
 * here", it says "terrain here cannot be expressed as a height".
 *
 * @see scene/sceneComponents.h for the authored parameters.
 * @see compute/svo/terrainCanvas.h for what a BakeRect is composited into.
 */

#pragma once

#include "compute/svo/rockModifier.h" // WorldBounds, ChunkRef
#include "compute/svo/svoManager.h"
#include "scene/sceneComponents.h"

#include <cstdint>
#include <vector>

namespace compute::svo {

    /**
     * @brief A half-open rect of canvas texels: [minX, maxX) x [minZ, maxZ).
     *
     * HALF-OPEN, unlike ChunkBounds below, and the asymmetry is deliberate
     * rather than sloppy. A texel rect is a dispatch domain -- the width is
     * maxX - minX and it goes straight into a grid-size division -- whereas a
     * chunk range is a containment test. Half-open ranges compose under union
     * without the off-by-one that inclusive ranges invite every time two
     * adjacent rects meet, and adjacent rects are the normal case here: two
     * neighbouring layers must not both claim the texel on their shared edge.
     *
     * Empty when either extent is non-positive, which is what an out-of-canvas
     * or degenerate footprint collapses to.
     */
    struct BakeRect {
        int32_t minX = 0, minZ = 0;
        int32_t maxX = 0, maxZ = 0;   ///< exclusive

        bool isEmpty() const { return maxX <= minX || maxZ <= minZ; }

        uint32_t width()  const { return isEmpty() ? 0u : static_cast<uint32_t>(maxX - minX); }
        uint32_t height() const { return isEmpty() ? 0u : static_cast<uint32_t>(maxZ - minZ); }

        /// Texels covered. The figure the dispatch bound is computed from, and
        /// the one to compare against a full-canvas launch when deciding whether
        /// a dirty-rect update was worth it.
        uint64_t count() const {
            return static_cast<uint64_t>(width()) * static_cast<uint64_t>(height());
        }

        bool contains(int32_t x, int32_t z) const {
            return x >= minX && x < maxX && z >= minZ && z < maxZ;
        }

        /**
         * @brief Grows this rect to cover @p other. The union that accumulates a
         *        frame's dirty region across several edited layers.
         *
         * An empty rect is the identity, in both directions -- so a fold over a
         * mixed list of touched and untouched layers starting from a default
         * BakeRect gives the right answer without a "first iteration" special
         * case.
         */
        void unionWith(const BakeRect& other) {
            if (other.isEmpty()) return;
            if (isEmpty()) { *this = other; return; }
            minX = (other.minX < minX) ? other.minX : minX;
            minZ = (other.minZ < minZ) ? other.minZ : minZ;
            maxX = (other.maxX > maxX) ? other.maxX : maxX;
            maxZ = (other.maxZ > maxZ) ? other.maxZ : maxZ;
        }

        /// Clips to [0, res) on both axes. Applied after any grow, because a
        /// dilated rect is what runs off the edge of the canvas.
        void clipToCanvas(uint32_t resolution) {
            const int32_t res = static_cast<int32_t>(resolution);
            if (minX < 0)   minX = 0;
            if (minZ < 0)   minZ = 0;
            if (maxX > res) maxX = res;
            if (maxZ > res) maxZ = res;
        }

        /**
         * @brief Expands by @p texels on every side.
         *
         * Every consumer of a dirty rect needs this and it is the thing they
         * would each get slightly wrong. A composite that writes exactly the
         * texels a layer covers leaves the canvas correct but its DERIVATIVES
         * wrong on the boundary: the normal at the first texel outside the rect
         * was computed from a neighbour that has since changed. One texel of
         * skirt per derivative-taking consumer is the fix, and it belongs here
         * rather than at each of them.
         */
        void dilate(int32_t texels) {
            if (isEmpty()) return;
            minX -= texels; minZ -= texels;
            maxX += texels; maxZ += texels;
        }
    };

    /**
     * @brief An inclusive range of macro-chunks on each axis: the PROMOTION SET.
     *
     * Chunks that must carry real 3D voxels because a height cannot describe
     * what is in them. Empty -- the default -- means the whole layer is
     * expressible on the canvas, which is the case for every purely additive
     * heightfield and is why a terrain layer now costs no pages at all.
     *
     * Empty when any min exceeds its max, so contains() on a default-constructed
     * one correctly matches nothing rather than everything.
     */
    struct ChunkBounds {
        int32_t minCx = 1, minCy = 1, minCz = 1;
        int32_t maxCx = 0, maxCy = 0, maxCz = 0;

        bool isEmpty() const {
            return minCx > maxCx || minCy > maxCy || minCz > maxCz;
        }

        bool contains(int32_t cx, int32_t cy, int32_t cz) const {
            return cx >= minCx && cx <= maxCx
                && cy >= minCy && cy <= maxCy
                && cz >= minCz && cz <= maxCz;
        }

        /// True when the COLUMN (cx, cz) is promoted at any height. What tile
        /// suppression asks: a column with any promoted chunk in it must not
        /// also draw its 2.5D fallback tile, or the two surfaces z-fight.
        bool containsColumn(int32_t cx, int32_t cz) const {
            return !isEmpty()
                && cx >= minCx && cx <= maxCx
                && cz >= minCz && cz <= maxCz;
        }

        /// Chunks in the range. uint64_t because the product genuinely can
        /// exceed 32 bits for a large grid, and this figure is used to decide
        /// whether enumerating them is affordable.
        uint64_t count() const {
            if (isEmpty()) return 0;
            return static_cast<uint64_t>(maxCx - minCx + 1)
                 * static_cast<uint64_t>(maxCy - minCy + 1)
                 * static_cast<uint64_t>(maxCz - minCz + 1);
        }
    };

    /**
     * @brief World bounds of a terrain layer's field: its authored footprint
     *        AABB, or the empty box if degenerate.
     *
     * There is no transform to compose. A heightfield is a function of world X
     * and Z, and rotating it out of the XZ plane would stop it being one -- so
     * the entity transform does not place it; the footprint and baseHeight do.
     */
    WorldBounds heightmapWorldBounds(const core::VoxelHeightmapComponent& heightmap);

    /**
     * @brief The canvas texels a layer's footprint composites into.
     *
     * THE CANVAS SPANS THE WHOLE WORLD IN X AND Z, always, at a fixed
     * resolution. That is what makes this a simple affine map rather than a
     * per-layer projection, and it is what lets two layers with different
     * footprints composite into the same buffer without resampling each other.
     *
     * Rounds outward: floor on the low edge, ceil on the high. A layer must
     * write every texel its footprint touches AT ALL, because a texel written by
     * nobody keeps whatever the layer underneath left there -- and a half-covered
     * texel dropped on the low edge is exactly the seam a user notices.
     *
     * Returns an empty rect for a footprint entirely outside the world.
     */
    BakeRect collectHeightmapBakeRect(const SvoWorldConfig& config,
                                      uint32_t canvasResolution,
                                      const core::VoxelHeightmapComponent& heightmap);

    /**
     * @brief The world-space origin and step of a BakeRect, in metres.
     *
     * The inverse of the mapping above, and the reason it exists as a named
     * function rather than three lines at the call site: the compositing kernel
     * is dispatched over rect-local texels and has to turn them back into world
     * X and Z, and an affine map whose two ends are written in two places is an
     * affine map that eventually disagrees with itself by half a texel.
     *
     * @param outMinX,outMinZ World metres at the rect's low corner.
     * @param outStepX,outStepZ World metres per canvas texel.
     */
    void bakeRectToWorld(const SvoWorldConfig& config,
                         uint32_t canvasResolution,
                         const BakeRect& rect,
                         float* outMinX, float* outMinZ,
                         float* outStepX, float* outStepZ);

    /**
     * @brief The macro-chunk range a world AABB covers: the promotion set for a
     *        volumetric modifier that has to punch through the canvas.
     *
     * Clamped to the grid, so the result is always addressable. Returns an empty
     * range for an AABB entirely outside the world.
     *
     * NOT called for a plain terrain layer any more -- that is the change. It is
     * called for the things that make terrain stop being a heightfield, which is
     * why it takes bounds rather than a heightmap component.
     */
    ChunkBounds collectPromotionBounds(const SvoWorldConfig& config,
                                       const WorldBounds& bounds);

    /**
     * @brief Enumerates @p bounds into @p outChunks, up to @p limit entries.
     *
     * For the paths that genuinely need a list -- a small promotion set being
     * materialised in one go, or a test. Returns false and leaves @p outChunks
     * empty when the range exceeds @p limit, which is the caller's signal that
     * whatever asked for this promotion asked for too much.
     */
    bool enumerateChunkBounds(const SvoWorldConfig& config,
                              const ChunkBounds& bounds,
                              std::vector<ChunkRef>& outChunks,
                              uint64_t limit);

} // namespace compute::svo
