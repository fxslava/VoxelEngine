#pragma once

#include "compute/svo/svoManager.h"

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
