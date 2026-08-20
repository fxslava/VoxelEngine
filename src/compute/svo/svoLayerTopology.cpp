#include "compute/svo/svoLayerTopology.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/voxelLayer.h"
#include "core/logger.h"

namespace compute::svo {

    namespace {

        /// A LOD0 page index IS a macro index, and this is the inverse of the
        /// y-major-then-z-then-x order the page table is built in. Spelled once
        /// here rather than at the two call sites below, for the reason
        /// coarsePageSpace.h opens with: two spellings of one mapping is real
        /// geometry standing where nobody authored it.
        void macroToChunk(uint32_t macroIdx, uint32_t gridX, uint32_t gridZ,
                          int32_t& cx, int32_t& cy, int32_t& cz) {
            const uint32_t layer = gridX * gridZ;
            cy = static_cast<int32_t>(macroIdx / layer);
            const uint32_t rem = macroIdx % layer;
            cz = static_cast<int32_t>(rem / gridX);
            cx = static_cast<int32_t>(rem % gridX);
        }

    } // namespace

    LayerTopologyStamp stampLayerTopology(SvoManager& svo, const VoxelLayer& layer) {
        LayerTopologyStamp out;

        const uint32_t gridX = svo.getGridX();
        const uint32_t gridY = svo.getGridY();
        const uint32_t gridZ = svo.getGridZ();
        if (gridX == 0 || gridY == 0 || gridZ == 0) return out;

        // ⚠️ CHECKED AGAIN HERE, NOT TRUSTED FROM openFile(). A sector index is
        // a cell of a grid derived from these three numbers, so stamping a
        // layer authored against a different world marks real geometry in cells
        // nobody authored -- and there is no later point at which that is
        // detectable, because every value involved stays inside its own valid
        // range. Refusing costs three comparisons.
        uint32_t lx = 0, ly = 0, lz = 0;
        layer.authoredGrid(lx, ly, lz);
        if (lx != gridX || ly != gridY || lz != gridZ) {
            LOG_ERROR("[SvoTopology] Layer {:016x} was authored against a {}x{}x{} grid and this "
                      "world is {}x{}x{}. Refusing to stamp it -- every sector index in it names "
                      "a different cell of this world.",
                      layer.uuid(), lx, ly, lz, gridX, gridY, gridZ);
            return out;
        }

        const CascadeSectorSpace& cascades = layer.cascades();
        if (!cascades.isValid()) return out;

        out.layerCascades = layer.cascadeMask();

        std::vector<VoxelLayerSectorRef> topology;
        layer.collectTopology(topology);

        for (const VoxelLayerSectorRef& ref : topology) {
            const SectorSpace* space = cascades.cascade(ref.lod);
            if (!space || !space->isValid()) { ++out.unplaceable; continue; }

            ++out.sectorsWalked;

            for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
                if ((ref.occupancy & (1ull << slot)) == 0) continue;

                const uint32_t pageIndex = space->pageAt(ref.sectorIndex, slot);
                if (pageIndex == UINT32_MAX) {
                    // A slot of a sector that straddles the grid's edge. The
                    // container cannot carry one (the encoder never writes it),
                    // so this is a corrupt directory rather than a normal edge
                    // case -- counted, not silently dropped.
                    ++out.unplaceable;
                    continue;
                }

                ++out.pagesNamed;

                bool wrote = false;
                if (ref.lod == 0) {
                    int32_t cx = 0, cy = 0, cz = 0;
                    macroToChunk(pageIndex, gridX, gridZ, cx, cy, cz);
                    wrote = svo.stampPageTopology(cx, cy, cz, SVO_PAGE_L2_AVAILABLE);
                    out.placeableCascades |= 1u;
                } else if (svo.coarseCascadeReady(ref.lod)) {
                    // A coarse cascade's page index IS its group index -- the
                    // layer's CascadeSectorSpace was built over the same derived
                    // group grids SvoManager computes, which is why no
                    // conversion appears here and why the two must be built from
                    // the same macro grid. That is what the check above buys.
                    wrote = svo.stampCoarseTopology(ref.lod, pageIndex, SVO_PAGE_L2_AVAILABLE);
                    out.placeableCascades |= (1u << ref.lod);
                } else {
                    // The file has this cascade and this engine does not. Not an
                    // error -- a build with three cascades up reads an
                    // eleven-cascade layer perfectly well -- but it IS a gap in
                    // rule 3's chain, so it is counted rather than ignored.
                    ++out.unplaceable;
                    continue;
                }

                if (wrote) {
                    ++out.stamped[ref.lod];
                    out.stampedCascades |= (1u << ref.lod);
                } else {
                    ++out.alreadyClaimed;
                }
            }
        }

        return out;
    }

    LayerTopologyStamp stampAllLayerTopology(SvoManager& svo, const VoxelLayerRegistry& layers) {
        LayerTopologyStamp total;

        for (const std::unique_ptr<VoxelLayer>& layer : layers.layers()) {
            if (!layer || !layer->isReady()) continue;

            const LayerTopologyStamp one = stampLayerTopology(svo, *layer);

            total.sectorsWalked  += one.sectorsWalked;
            total.pagesNamed     += one.pagesNamed;
            total.alreadyClaimed += one.alreadyClaimed;
            total.unplaceable    += one.unplaceable;
            total.layerCascades     |= one.layerCascades;
            total.stampedCascades   |= one.stampedCascades;
            total.placeableCascades |= one.placeableCascades;
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) total.stamped[lod] += one.stamped[lod];
        }

        return total;
    }

    // =======================================================================
    // RULE 3
    // =======================================================================

    void expandAncestors(int32_t cx, int32_t cy, int32_t cz,
                         uint32_t fromLod, uint32_t maxLod,
                         uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                         std::vector<AncestorRequest>& out) {
        if (maxLod > SVO_MAX_LODS) maxLod = SVO_MAX_LODS;

        // `fromLod + 1`: the caller's own request is theirs to make. Making it
        // here as well would double every request the scout produces, and the
        // dedup downstream would hide that rather than the counters showing it.
        for (uint32_t lod = fromLod + 1u; lod < maxLod; ++lod) {
            const GroupRef group = coarseGroupOf(cx, cy, cz, lod, gridX, gridY, gridZ);
            if (!group.valid) continue;
            out.push_back({ lod, group.index });
        }
    }

    uint32_t finestResidentAncestor(const SvoManager& svo,
                                    int32_t cx, int32_t cy, int32_t cz,
                                    uint32_t fromLod) {
        const uint32_t gridX = svo.getGridX();
        const uint32_t gridY = svo.getGridY();
        const uint32_t gridZ = svo.getGridZ();

        if (cx < 0 || cy < 0 || cz < 0) return UINT32_MAX;
        if ((uint32_t)cx >= gridX || (uint32_t)cy >= gridY || (uint32_t)cz >= gridZ) return UINT32_MAX;

        for (uint32_t lod = fromLod; lod < SVO_MAX_LODS; ++lod) {
            if (lod == 0) {
                const uint32_t* table = svo.getHostPageTable();
                if (!table) continue;
                const uint32_t macroIdx = (uint32_t)cy * gridX * gridZ + (uint32_t)cz * gridX + (uint32_t)cx;
                if (svoPageIsResident(table[macroIdx])) return 0;
                continue;
            }

            if (!svo.coarseCascadeReady(lod)) continue;

            const GroupRef group = coarseGroupOf(cx, cy, cz, lod, gridX, gridY, gridZ);
            if (!group.valid) continue;

            if (svoPageIsResident(svo.coarsePageState(lod, group.index))) return lod;
        }

        return UINT32_MAX;
    }

} // namespace compute::svo
