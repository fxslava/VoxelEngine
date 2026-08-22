#include "compute/svo/voxelizeFootprint.h"

#include "compute/svo/coarsePageSpace.h"
#include "core/logger.h"

#include <algorithm>
#include <cmath>

namespace compute::svo {

    namespace {
        /// Brings a signed page coordinate inside [0, grid-1]. Only ever applied
        /// to a box that has already been proved to INTERSECT the grid -- see
        /// computeVoxelizeFootprint(), which rejects a box that misses entirely
        /// rather than clamping it into a one-page sliver at the edge. That
        /// distinction is the difference between "this layer reaches the world's
        /// edge" and "this layer is somewhere else and we voxelized the edge anyway".
        uint32_t clampToGrid(int32_t v, uint32_t grid) {
            if (v < 0) return 0;
            return std::min<uint32_t>(static_cast<uint32_t>(v), grid ? grid - 1 : 0);
        }
    }

    bool computeVoxelizeFootprint(const SvoWorldConfig& config, uint32_t maxLod,
                                  const WorldBounds& bounds, VoxelizeFootprint& out) {
        out = VoxelizeFootprint{};

        if (bounds.isEmpty()) return false;
        if (config.gridX == 0 || config.gridY == 0 || config.gridZ == 0) return false;

        // ⚠️ ONE SPAN, ON ALL THREE AXES, AND IT IS X'S. The per-axis
        // getVoxelSizeY() describes the box the user typed and NOT the grid the
        // voxels are in -- the kernel takes a single voxelSize. Using it here is
        // what put a layer's chunks a row from where its density was written.
        // The header has the measured drift.
        const float span = voxelizePageSpan(config, 0);
        if (!(span > 0.0f)) return false;

        // ── The footprint, in CHUNKS ─────────────────────────────────────────
        //
        // Floor the minimum, ceil the maximum. See the header: over-covering
        // costs bytes, under-covering is a hole nothing comes back for.
        const int32_t minCx = static_cast<int32_t>(std::floor((bounds.min.x - config.worldMin.x) / span));
        const int32_t minCy = static_cast<int32_t>(std::floor((bounds.min.y - config.worldMin.y) / span));
        const int32_t minCz = static_cast<int32_t>(std::floor((bounds.min.z - config.worldMin.z) / span));
        const int32_t maxCx = static_cast<int32_t>(std::ceil((bounds.max.x - config.worldMin.x) / span));
        const int32_t maxCy = static_cast<int32_t>(std::ceil((bounds.max.y - config.worldMin.y) / span));
        const int32_t maxCz = static_cast<int32_t>(std::ceil((bounds.max.z - config.worldMin.z) / span));

        // ⚠️ REFUSED, NOT CLAMPED. A box entirely past the +X face clamps to
        // `minX == maxX == gridX-1`, which is a legal-looking one-column
        // footprint at the far edge of the world -- so a layer authored outside
        // the grid would voxelize a stripe of somebody else's terrain and composite
        // it under that layer's blend mode. Both faces are tested because
        // clamping either end alone hides one polarity of the same mistake.
        if (maxCx < 0 || maxCy < 0 || maxCz < 0) return false;
        if (minCx >= (int32_t)config.gridX ||
            minCy >= (int32_t)config.gridY ||
            minCz >= (int32_t)config.gridZ) {
            return false;
        }

        PageBox& fine = out.box[0];
        fine.minX = clampToGrid(minCx, config.gridX); fine.maxX = clampToGrid(maxCx, config.gridX);
        fine.minY = clampToGrid(minCy, config.gridY); fine.maxY = clampToGrid(maxCy, config.gridY);
        fine.minZ = clampToGrid(minCz, config.gridZ); fine.maxZ = clampToGrid(maxCz, config.gridZ);
        fine.empty = false;

        // ── ...and in each COARSE cascade's group grid ───────────────────────
        //
        // Derived from the CHUNK box by coarseGroupOf(), never re-derived from
        // the world bounds. See the header.
        const uint32_t deepest = std::min(maxLod, uint32_t(SVO_MAX_LODS));
        for (uint32_t lod = 1; lod < deepest; ++lod) {
            const GroupRef lo = coarseGroupOf((int32_t)fine.minX, (int32_t)fine.minY,
                                              (int32_t)fine.minZ, lod,
                                              config.gridX, config.gridY, config.gridZ);
            const GroupRef hi = coarseGroupOf((int32_t)fine.maxX, (int32_t)fine.maxY,
                                              (int32_t)fine.maxZ, lod,
                                              config.gridX, config.gridY, config.gridZ);
            if (!lo.valid || !hi.valid) continue;

            PageBox& box = out.box[lod];
            box.minX = lo.gx; box.maxX = hi.gx;
            box.minY = lo.gy; box.maxY = hi.gy;
            box.minZ = lo.gz; box.maxZ = hi.gz;
            box.empty = false;
        }

        out.valid = out.totalPages() > 0;
        return out.valid;
    }

    // ── Page index <-> page coordinate ──────────────────────────────────────

    uint32_t pageIndexIn(const SectorSpace& space, uint32_t x, uint32_t y, uint32_t z) {
        if (!space.isValid()) return UINT32_MAX;
        if (x >= space.pageGridX() || y >= space.pageGridY() || z >= space.pageGridZ()) {
            return UINT32_MAX;
        }
        return y * space.pageGridX() * space.pageGridZ() + z * space.pageGridX() + x;
    }

    PageCoord pageCoordIn(const SectorSpace& space, uint32_t pageIndex) {
        PageCoord coord;
        if (!space.isValid() || pageIndex >= space.pageCount()) return coord;

        const uint32_t gx = space.pageGridX();
        const uint32_t gz = space.pageGridZ();

        coord.x = pageIndex % gx;
        coord.z = (pageIndex / gx) % gz;
        coord.y = pageIndex / (gx * gz);
        coord.valid = true;
        return coord;
    }

    // ── Page -> world ───────────────────────────────────────────────────────

    float voxelizeStep(const SvoWorldConfig& config, uint32_t lod) {
        return coarseWorldStep(config.getVoxelSizeX(), lod);
    }

    float voxelizePageSpan(const SvoWorldConfig& config, uint32_t lod) {
        return voxelizeStep(config, lod) * static_cast<float>(SVO_PAGE_DIM);
    }

    DirectX::XMFLOAT3 voxelizePageOrigin(const SvoWorldConfig& config, uint32_t lod,
                                     const PageCoord& coord) {
        // ⚠️ THE PAGE'S OWN COORDINATE TIMES THE PAGE'S OWN SPAN. At a coarse
        // cascade that coordinate is a GROUP index and the span is 32 of that
        // cascade's larger voxels, so the two scalings cancel into the same
        // world position the group's anchor chunk has -- which is the identity
        // `coarsePageOriginOnAxis()` exists to assert. Substituting the anchor
        // chunk here instead would place the page `2^lod` times too far out.
        const float span = voxelizePageSpan(config, lod);
        return DirectX::XMFLOAT3{
            config.worldMin.x + static_cast<float>(coord.x) * span,
            config.worldMin.y + static_cast<float>(coord.y) * span,
            config.worldMin.z + static_cast<float>(coord.z) * span,
        };
    }

    WorldBounds pageBoxWorldBounds(const SvoWorldConfig& config, uint32_t lod,
                                   const PageBox& box) {
        WorldBounds bounds;
        if (box.empty) return bounds;

        const float span = voxelizePageSpan(config, lod);

        bounds.min = { config.worldMin.x + static_cast<float>(box.minX) * span,
                       config.worldMin.y + static_cast<float>(box.minY) * span,
                       config.worldMin.z + static_cast<float>(box.minZ) * span };

        // +1 because the box is INCLUSIVE: the maximum page's far face is one
        // whole span past its own origin. Dropping the +1 leaves the last row of
        // pages outside the region, which for the repaint caller means the row
        // the layer most recently occupied is the one that does not get cleaned.
        bounds.max = { config.worldMin.x + static_cast<float>(box.maxX + 1) * span,
                       config.worldMin.y + static_cast<float>(box.maxY + 1) * span,
                       config.worldMin.z + static_cast<float>(box.maxZ + 1) * span };
        return bounds;
    }

} // namespace compute::svo
