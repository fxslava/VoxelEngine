#pragma once

#include "compute/svo/svoManager.h"
#include "compute/svo/voxelLayer.h"

#include <cstdint>
#include <vector>

namespace compute::svo {
    class VoxelLayer;
    class VoxelLayerRegistry;

    struct LayerTopologyStamp {
        uint32_t sectorsWalked = 0;
        uint32_t pagesNamed    = 0;

        uint32_t stamped[SVO_MAX_LODS] = {};

        uint32_t alreadyClaimed = 0;

        uint32_t unplaceable = 0;

        uint32_t layerCascades = 0;

        uint32_t stampedCascades = 0;

        uint32_t placeableCascades = 0;

        uint32_t totalStamped() const {
            uint32_t n = 0;
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) n += stamped[lod];
            return n;
        }
    };

    struct LayerTopologyStampCursor {
        const VoxelLayer* layer = nullptr;

        std::vector<VoxelLayerSectorRef> topology;

        size_t next = 0;

        LayerTopologyStamp stamp;

        bool valid = false;

        bool done() const { return !valid || next >= topology.size(); }

        size_t remaining() const { return done() ? 0 : topology.size() - next; }

        float fraction() const {
            if (topology.empty()) return 1.0f;
            return static_cast<float>(next) / static_cast<float>(topology.size());
        }
    };

    bool beginLayerTopologyStamp(SvoManager& svo, const VoxelLayer& layer,
                                 LayerTopologyStampCursor& cursor);

    void stampLayerTopologySlice(SvoManager& svo, LayerTopologyStampCursor& cursor,
                                 uint32_t maxSectors);

    LayerTopologyStamp stampLayerTopology(SvoManager& svo, const VoxelLayer& layer);

    LayerTopologyStamp stampAllLayerTopology(SvoManager& svo, const VoxelLayerRegistry& layers);

    struct AncestorRequest {
        uint32_t lod = 0;
        uint32_t groupIndex = 0;
    };

    void expandAncestors(int32_t cx, int32_t cy, int32_t cz,
                         uint32_t fromLod, uint32_t maxLod,
                         uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                         std::vector<AncestorRequest>& out);

    uint32_t finestResidentAncestor(const SvoManager& svo,
                                    int32_t cx, int32_t cy, int32_t cz,
                                    uint32_t fromLod);

}
