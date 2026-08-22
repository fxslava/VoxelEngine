#include "compute/svo/coarsePageSpace.h"

namespace compute::svo {
    namespace {
        constexpr uint32_t ceilDiv(uint32_t a, uint32_t b) {
            return (a / b) + ((a % b) ? 1u : 0u);
        }
    }

    CoarseGrid coarseGridFor(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod) {
        if (lod >= SVO_MAX_LODS) return CoarseGrid{};

        const uint32_t span = coarseGroupSpan(lod);
        return CoarseGrid{ ceilDiv(gridX, span), ceilDiv(gridY, span), ceilDiv(gridZ, span) };
    }

    GroupRef coarseGroupOf(int32_t cx, int32_t cy, int32_t cz, uint32_t lod,
                           uint32_t gridX, uint32_t gridY, uint32_t gridZ) {
        GroupRef ref;
        if (lod >= SVO_MAX_LODS) return ref;

        if (cx < 0 || cy < 0 || cz < 0) return ref;
        if (static_cast<uint32_t>(cx) >= gridX ||
            static_cast<uint32_t>(cy) >= gridY ||
            static_cast<uint32_t>(cz) >= gridZ) return ref;

        const CoarseGrid grid = coarseGridFor(gridX, gridY, gridZ, lod);
        if (grid.cells() == 0) return ref;

        const uint32_t span = coarseGroupSpan(lod);
        ref.gx = static_cast<uint32_t>(cx) / span;
        ref.gy = static_cast<uint32_t>(cy) / span;
        ref.gz = static_cast<uint32_t>(cz) / span;

        ref.index = ref.gy * grid.x * grid.z + ref.gz * grid.x + ref.gx;
        ref.valid = true;
        return ref;
    }

    GroupAnchor coarseGroupAnchor(uint32_t groupIndex, uint32_t lod,
                                  uint32_t gridX, uint32_t gridY, uint32_t gridZ) {
        GroupAnchor anchor;
        if (lod >= SVO_MAX_LODS) return anchor;

        const CoarseGrid grid = coarseGridFor(gridX, gridY, gridZ, lod);
        if (grid.cells() == 0 || groupIndex >= grid.cells()) return anchor;

        const uint32_t gx = groupIndex % grid.x;
        const uint32_t gz = (groupIndex / grid.x) % grid.z;
        const uint32_t gy = groupIndex / (grid.x * grid.z);

        const uint32_t span = coarseGroupSpan(lod);
        anchor.cx = static_cast<int32_t>(gx * span);
        anchor.cy = static_cast<int32_t>(gy * span);
        anchor.cz = static_cast<int32_t>(gz * span);
        anchor.valid = true;
        return anchor;
    }

    size_t coarseTableCells(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod) {
        return coarseGridFor(gridX, gridY, gridZ, lod).cells();
    }

    CoarseVoxelGrid coarseVoxelGrid(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lod) {
        const CoarseGrid groups = coarseGridFor(gridX, gridY, gridZ, lod);
        return CoarseVoxelGrid{ groups.x * kCoarsePageDim,
                                groups.y * kCoarsePageDim,
                                groups.z * kCoarsePageDim };
    }

    CoarseSample coarseSampleAt(int32_t vx, int32_t vy, int32_t vz, uint32_t lod,
                                uint32_t gridX, uint32_t gridY, uint32_t gridZ) {
        CoarseSample s;
        if (lod >= SVO_MAX_LODS) return s;

        if (vx < 0 || vy < 0 || vz < 0) return s;

        const CoarseVoxelGrid voxels = coarseVoxelGrid(gridX, gridY, gridZ, lod);
        if (static_cast<uint32_t>(vx) >= voxels.x ||
            static_cast<uint32_t>(vy) >= voxels.y ||
            static_cast<uint32_t>(vz) >= voxels.z) return s;

        const CoarseGrid groups = coarseGridFor(gridX, gridY, gridZ, lod);
        if (groups.cells() == 0) return s;

        const uint32_t gx = static_cast<uint32_t>(vx) / kCoarsePageDim;
        const uint32_t gy = static_cast<uint32_t>(vy) / kCoarsePageDim;
        const uint32_t gz = static_cast<uint32_t>(vz) / kCoarsePageDim;

        s.lx = static_cast<uint32_t>(vx) % kCoarsePageDim;
        s.ly = static_cast<uint32_t>(vy) % kCoarsePageDim;
        s.lz = static_cast<uint32_t>(vz) % kCoarsePageDim;

        s.groupIndex = gy * groups.x * groups.z + gz * groups.x + gx;
        s.localIndex = s.ly * kCoarsePageDim * kCoarsePageDim + s.lz * kCoarsePageDim + s.lx;
        s.valid = true;
        return s;
    }

    CoarseFillLaunch coarseFillFor(uint32_t groupIndex, uint32_t lod,
                                   uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                                   float baseVoxelSize) {
        CoarseFillLaunch fill;
        if (lod >= SVO_MAX_LODS) return fill;

        const CoarseGrid groups = coarseGridFor(gridX, gridY, gridZ, lod);
        if (groups.cells() == 0 || groupIndex >= groups.cells()) return fill;

        fill.pageDim   = kCoarsePageDim;
        fill.voxelStep = coarseWorldStep(baseVoxelSize, lod);

        fill.gx = static_cast<int32_t>(groupIndex % groups.x);
        fill.gz = static_cast<int32_t>((groupIndex / groups.x) % groups.z);
        fill.gy = static_cast<int32_t>(groupIndex / (groups.x * groups.z));
        fill.valid = true;
        return fill;
    }

    void coarsePoolComparison(uint32_t slots, size_t& outShared, size_t& outSeparate,
                              uint32_t cascades) {
        if (cascades == 0) { outShared = 0; outSeparate = 0; return; }
        if (cascades > SVO_MAX_LODS) cascades = SVO_MAX_LODS;

        outShared = coarsePoolBytes(static_cast<size_t>(slots) * cascades);

        size_t separate = coarsePoolBytes(slots);
        for (uint32_t lod = 1; lod < cascades; ++lod) {
            const uint32_t perGroup = coarseGroupChunks(lod);
            separate += coarsePoolBytes((static_cast<size_t>(slots) + perGroup - 1) / perGroup);
        }
        outSeparate = separate;
    }

}
