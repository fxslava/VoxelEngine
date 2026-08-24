#include "compute/svo/svoLayerTopology.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/voxelLayer.h"
#include "core/logger.h"

#include <algorithm>

namespace compute::svo {
    namespace {
        void macroToChunk(uint32_t macroIdx, uint32_t gridX, uint32_t gridZ,
                          int32_t& cx, int32_t& cy, int32_t& cz) {
            const uint32_t layer = gridX * gridZ;
            cy = static_cast<int32_t>(macroIdx / layer);
            const uint32_t rem = macroIdx % layer;
            cz = static_cast<int32_t>(rem / gridX);
            cx = static_cast<int32_t>(rem % gridX);
        }

    }

    bool beginLayerTopologyStamp(SvoManager& svo, const VoxelLayer& layer,
                                 LayerTopologyStampCursor& cursor) {
        cursor = LayerTopologyStampCursor{};

        const uint32_t gridX = svo.getGridX();
        const uint32_t gridY = svo.getGridY();
        const uint32_t gridZ = svo.getGridZ();
        if (gridX == 0 || gridY == 0 || gridZ == 0) return false;

        uint32_t lx = 0, ly = 0, lz = 0;
        layer.authoredGrid(lx, ly, lz);
        if (lx != gridX || ly != gridY || lz != gridZ) {
            LOG_ERROR("[SvoTopology] Layer {:016x} was authored against a {}x{}x{} grid and this "
                      "world is {}x{}x{}. Refusing to stamp it -- every sector index in it names "
                      "a different cell of this world.",
                      layer.uuid(), lx, ly, lz, gridX, gridY, gridZ);
            return false;
        }

        if (!layer.cascades().isValid()) return false;

        cursor.layer = &layer;
        cursor.stamp.layerCascades = layer.cascadeMask();

        layer.collectTopology(cursor.topology);
        cursor.valid = true;
        return true;
    }

    void stampLayerTopologySlice(SvoManager& svo, LayerTopologyStampCursor& cursor,
                                 uint32_t maxSectors) {
        if (cursor.done() || !cursor.layer) return;

        const uint32_t gridX = svo.getGridX();
        const uint32_t gridZ = svo.getGridZ();

        const CascadeSectorSpace& cascades = cursor.layer->cascades();

        LayerTopologyStamp& out = cursor.stamp;

        const size_t limit = maxSectors == 0
                           ? cursor.topology.size()
                           : std::min(cursor.topology.size(), cursor.next + maxSectors);

        for (; cursor.next < limit; ++cursor.next) {
            const VoxelLayerSectorRef& ref = cursor.topology[cursor.next];

            const SectorSpace* space = cascades.cascade(ref.lod);
            if (!space || !space->isValid()) { ++out.unplaceable; continue; }

            ++out.sectorsWalked;

            for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
                if ((ref.occupancy & (1ull << slot)) == 0) continue;

                const uint32_t pageIndex = space->pageAt(ref.sectorIndex, slot);
                if (pageIndex == UINT32_MAX) {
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
                    wrote = svo.stampCoarseTopology(ref.lod, pageIndex, SVO_PAGE_L2_AVAILABLE);
                    out.placeableCascades |= (1u << ref.lod);
                } else {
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
    }

    LayerTopologyStamp stampLayerTopology(SvoManager& svo, const VoxelLayer& layer) {
        LayerTopologyStampCursor cursor;
        if (!beginLayerTopologyStamp(svo, layer, cursor)) return cursor.stamp;

        stampLayerTopologySlice(svo, cursor, 0);
        return cursor.stamp;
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

    void expandAncestors(int32_t cx, int32_t cy, int32_t cz,
                         uint32_t fromLod, uint32_t maxLod,
                         uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                         std::vector<AncestorRequest>& out) {
        if (maxLod > SVO_MAX_LODS) maxLod = SVO_MAX_LODS;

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

}
