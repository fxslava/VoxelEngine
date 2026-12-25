#pragma once

#include "compute/svo/svoWorldConfig.h"

#include <cstddef>
#include <cstdint>

namespace compute::svo {
    inline constexpr uint32_t coarseGroupSpan(uint32_t lod) {
        return 1u << lod;
    }

    // ---- THE CLIPMAP WINDOW, AND WHY THE RULE LIVES HERE -----------------------------
    //
    // TWO OBJECTS DRAW A CLIPMAP OVER THE SAME WORLD. VistaManager decides which units of
    // each cascade are DRAWN; ToroidalPageCache decides which are RESIDENT. They are not
    // the same question and they are deliberately not the same calculation:
    //
    //   * the vista's box is a RENDER bound. It is rounded outward to the next live
    //     cascade's unit size so that a cascade's cutout is exactly the box below it, which
    //     means it moves in jumps whose size depends on which cascades are switched on.
    //   * the window is a RESIDENCY bound. It is symmetric about the camera in the
    //     cascade's own unit space and depends on nothing else -- not the box, not the
    //     half-extent, not any render-side bound.
    //
    // The window is sized to CONTAIN the box, and containment is asserted rather than
    // arranged: cascadeWindowMinDim() is the containment, StreamingManager enforces it at
    // bring-up, and ClipWindowContainmentTest proves it over every camera residue.
    //
    // The failure this ordering exists to prevent has happened twice. First a window two
    // units too narrow (dim 8) put 95% of coarse residency requests outside it -- measured
    // on voxelized_rebake.scene, L1 388 hit / 8581 miss. Then a window sized for the box
    // but not for the mesher's halo left the outermost ring of every cascade uncovered on
    // one face at every camera residue. Both read as a world with no far field, and both
    // were counted by CoarsePagerStats::streamOutside.

    // Half-extent of a cascade's box, in that cascade's own units. THE VISTA'S NUMBER.
    // The window is sized to hold a box this wide; it is not placed from it.
    inline constexpr uint32_t kClipHalfExtentUnits = 4;

    // Two is the floor, not a taste: the vista's containment proof needs half >= align, and
    // align is the next live cascade's unit size.
    inline constexpr uint32_t kClipMinHalfExtentUnits = 2;

    // A decode writes an ALIGNED 4x4x4 block of the torus, so the window's origin and its
    // dimension are both whole sectors -- an origin off this boundary scatters one sector's
    // chunks across the wrap and half of them land in whatever the opposite face held.
    // Spelled here rather than taken from sectorSpace.h, which includes this header; the
    // two are tied together by a static_assert there.
    inline constexpr int32_t kClipSectorAlign = 4;

    // ONE UNIT EITHER SIDE of every unit that is baked. VirtualGeometryManager::
    // gatherResidencyNeighbourhood() asks for it so the mesher can sample across the seam
    // for normals and gradients, and those are ordinary residency requests: a window that
    // does not cover them reports the halo as outside, every tick, forever.
    inline constexpr uint32_t kClipMesherHaloUnits = 1;

    // Round toward -inf to a multiple of m. Signed and correct for negatives: a divide
    // truncates toward zero, which folds unit -1 and unit 0 into the same cell and puts a
    // seam through the world axis.
    inline int32_t clipFloorTo(int32_t v, int32_t m) {
        if (m <= 1) return v;
        const int32_t q = (v >= 0) ? (v / m) : -(((-v) + m - 1) / m);
        return q * m;
    }

    // THE WINDOW'S LOW CORNER for a cascade, in that cascade's own units.
    //
    // CAMERA-CENTRIC, AND THAT IS THE WHOLE RULE. The three inputs are the camera, the
    // cascade and the window's own dimension. Nothing render-side reaches in here: no
    // vista box, no half-extent, no bounding volume. A clipmap placed from a render bound
    // has a near face and a far face, and a request past the far one is not late -- it is
    // unreachable, and no amount of waiting streams it.
    //
    // THE HALF-ALIGNMENT TERM IS WHAT MAKES IT SYMMETRIC rather than merely camera-derived.
    // The origin has to land on a sector boundary and the snap only ever moves it DOWN, by
    // 0..3 units and 1.5 on average, so a flat `unit - dim/2` leaves the camera a unit and
    // a half past the middle with the whole deficit on the high face -- the same asymmetry
    // as before, reintroduced by the rounding instead of by the box. Adding back half the
    // alignment cancels it exactly: at dim 16 the camera's offset into the window comes out
    // {6,7,8,9}, symmetric about (dim-1)/2 = 7.5, so both faces carry the same 6..9 units
    // of margin and the halo fits on either side.
    //
    // The origin moves in whole sectors and monotonically: walking the camera one chunk at
    // a time steps it by 0 or +4 and never backwards, so a one-chunk nudge re-streams a
    // plane only when it genuinely crosses an alignment boundary.
    inline int32_t cascadeWindowOrigin(int32_t cameraChunk, uint32_t lod, uint32_t dim) {
        const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));

        // floorTo in CHUNKS then divided is the same integer as floorTo in units, and this
        // way the camera's sub-unit remainder cannot round the corner up. It is the signed
        // form of `cameraChunk >> lod`; a divide truncates toward zero and would fold
        // unit -1 onto unit 0, putting a seam through the world axis.
        const int32_t unit = clipFloorTo(cameraChunk, span) / span;

        const int32_t centred = unit - static_cast<int32_t>(dim) / 2 + kClipSectorAlign / 2;
        return clipFloorTo(centred, kClipSectorAlign);
    }

    // The smallest window dimension, in units, that holds EVERYTHING a cascade asks for at
    // this half-extent. Four terms, and every one of them has been left out at least once:
    //
    //   2*half      the box the vista draws;
    //   + 2         its outward alignment rounding, one unit on each face;
    //   + 2         the mesher's halo, kClipMesherHaloUnits below and above;
    //   + 3         the worst sector snap, which can only push the window DOWN;
    //   rounded up to a whole sector.
    //
    // At the default half-extent of 4 that is 15 -> 16, and 16 is TIGHT: 12 covered the box
    // exactly and left the halo hanging off the low face at half the camera residues and
    // off the high face at the other half -- which is what streamOutside was counting.
    // ClipWindowContainmentTest asserts both directions: that 16 covers box and halo at
    // every residue, and that 12 does not.
    //
    // THE PRICE IS REAL AND IT IS PAID DELIBERATELY. VRAM is the sum over cascades of
    // dim^3 * 32 KiB with each cascade capped at its own world extent, so on an
    // eleven-cascade 128-chunk world this is 540 MiB against 12's 244. What the 296 MiB
    // buys is the difference between a hole that fills a moment later and one that never
    // fills at all: a unit outside the window is not slow, it is unreachable.
    inline constexpr uint32_t cascadeWindowMinDim(uint32_t halfExtentUnits) {
        const uint32_t align  = static_cast<uint32_t>(kClipSectorAlign);
        const uint32_t needed = 2u * halfExtentUnits          // the box
                              + 2u                            // its outward rounding
                              + 2u * kClipMesherHaloUnits     // the mesher's halo
                              + (align - 1u);                 // the worst sector snap
        return ((needed + align - 1u) / align) * align;
    }

    static_assert(cascadeWindowMinDim(kClipHalfExtentUnits) == 16u,
                  "16 is the number every VRAM figure in these comments is quoted against");
    static_assert(cascadeWindowMinDim(kClipMinHalfExtentUnits) == 12u, "");

    inline constexpr uint32_t coarseGroupChunks(uint32_t lod) {
        return coarseGroupSpan(lod) * coarseGroupSpan(lod) * coarseGroupSpan(lod);
    }

    inline constexpr uint32_t kCoarsePageDim = SVO_PAGE_DIM;

    inline constexpr uint32_t kCoarsePageBytes = SVO_PAGE_VOXELS;

    static_assert(kCoarsePageBytes == 32768u,
                  "an arena slot, a codec data block and a packet chunk are all this constant");

    inline constexpr float coarseWorldStep(float baseVoxelSize, uint32_t lod) {
        return baseVoxelSize * static_cast<float>(coarseGroupSpan(lod));
    }

    inline constexpr float coarsePageWorldSpan(float baseVoxelSize, uint32_t lod) {
        return coarseWorldStep(baseVoxelSize, lod) * static_cast<float>(kCoarsePageDim);
    }

    struct CoarseGrid {
        uint32_t x = 0, y = 0, z = 0;

        size_t cells() const {
            return static_cast<size_t>(x) * static_cast<size_t>(y) * static_cast<size_t>(z);
        }
    };

    CoarseGrid coarseGridFor(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod);

    // ---- THE OTHER TWO HALVES OF THE PLACEMENT LAW ----------------------------------
    //
    // cascadeWindowOrigin() above is where the window WANTS to sit. These two are how wide
    // it actually is and where it actually lands once the world it covers is taken into
    // account, and they live here beside it for one reason: the three of them together are
    // what decides whether a chunk's PARENT is addressable, and that question has to be
    // answerable without a GPU. ToroidalPageCache calls both -- it does not have its own
    // copies -- so VistaMipGuaranteeTest is asserting the shipping rule and not a
    // paraphrase of it.

    // A cascade never needs a window wider than the world it covers. Above about LOD5 the
    // world is a handful of units across, so without this the deep cascades pay a full
    // 16^3 cube to hold one occupied unit. A world dimension of 0 on any axis means
    // "unknown", which leaves every cascade at the requested ceiling.
    //
    // Rounded UP to a whole number of sectors, because a world of 5 units still needs the
    // sector containing unit 4; floored at one sector, because a decode is a whole sector.
    inline uint32_t cascadeWindowDim(uint32_t requested, uint32_t worldGridX,
                                     uint32_t worldGridY, uint32_t worldGridZ,
                                     uint32_t lod) {
        if (worldGridX == 0 || worldGridY == 0 || worldGridZ == 0) return requested;

        const CoarseGrid grid = coarseGridFor(worldGridX, worldGridY, worldGridZ, lod);
        const uint32_t widest = grid.x > grid.y ? (grid.x > grid.z ? grid.x : grid.z)
                                                : (grid.y > grid.z ? grid.y : grid.z);
        if (widest == 0) return static_cast<uint32_t>(kClipSectorAlign);

        const uint32_t align = static_cast<uint32_t>(kClipSectorAlign);
        const uint32_t whole = ((widest + align - 1u) / align) * align;

        const uint32_t capped = requested < whole ? requested : whole;
        return capped < align ? align : capped;
    }

    // ⚠️ THE ORIGIN THE WINDOW ACTUALLY SETTLES ON, clamp included. A cascade whose window
    // is no wider than its world would otherwise be parked wherever the camera's half
    // extent put it -- typically four units left of unit 0, covering nothing that exists.
    //
    // The clamp is onto [0, highest] and it is still sector-aligned on both ends, so the
    // window never leaves the sector grid. `worldUnitsAxis` is this cascade's own unit
    // count on this axis; 0 means the axis is unknown and the origin is left where
    // cascadeWindowOrigin() put it.
    inline int32_t cascadeWindowOriginClamped(int32_t cameraChunk, uint32_t lod, uint32_t dim,
                                              uint32_t worldUnitsAxis) {
        const int32_t raw = cascadeWindowOrigin(cameraChunk, lod, dim);
        if (worldUnitsAxis == 0) return raw;

        const int32_t highest = clipFloorTo(
            (int32_t)worldUnitsAxis - (int32_t)dim > 0 ? (int32_t)worldUnitsAxis - (int32_t)dim : 0,
            kClipSectorAlign);

        const int32_t low = raw < 0 ? 0 : raw;
        return low > highest ? highest : low;
    }


    struct GroupRef {
        uint32_t gx = 0, gy = 0, gz = 0;
        uint32_t index = UINT32_MAX;
        bool valid = false;
    };

    GroupRef coarseGroupOf(int32_t cx, int32_t cy, int32_t cz, uint32_t lod,
                           uint32_t gridX, uint32_t gridY, uint32_t gridZ);

    struct GroupAnchor {
        int32_t cx = 0, cy = 0, cz = 0;
        bool valid = false;
    };

    GroupAnchor coarseGroupAnchor(uint32_t groupIndex, uint32_t lod,
                                  uint32_t gridX, uint32_t gridY, uint32_t gridZ);

    size_t coarseTableCells(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod);

    struct CoarseVoxelGrid {
        uint32_t x = 0, y = 0, z = 0;
    };

    CoarseVoxelGrid coarseVoxelGrid(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod);

    struct CoarseSample {
        uint32_t groupIndex = UINT32_MAX;
        uint32_t lx = 0, ly = 0, lz = 0;

        uint32_t localIndex = 0;

        bool valid = false;
    };

    CoarseSample coarseSampleAt(int32_t vx, int32_t vy, int32_t vz, uint32_t lod,
                                uint32_t gridX, uint32_t gridY, uint32_t gridZ);

    struct CoarseFillLaunch {
        uint32_t pageDim = kCoarsePageDim;

        float voxelStep = 0.0f;

        int32_t gx = 0, gy = 0, gz = 0;

        bool valid = false;
    };

    CoarseFillLaunch coarseFillFor(uint32_t groupIndex, uint32_t lod,
                                   uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                                   float baseVoxelSize);

    inline float coarsePageWorldOrigin(float worldMinAxis, int32_t groupAxis,
                                       float baseVoxelSize, uint32_t lod) {
        return worldMinAxis + static_cast<float>(groupAxis)
                            * static_cast<float>(kCoarsePageDim)
                            * coarseWorldStep(baseVoxelSize, lod);
    }

    inline constexpr size_t coarsePoolBytes(size_t pages) {
        return pages * static_cast<size_t>(kCoarsePageBytes);
    }

    void coarsePoolComparison(uint32_t slots, size_t& outShared, size_t& outSeparate,
                              uint32_t cascades = SVO_MAX_LODS);

}
