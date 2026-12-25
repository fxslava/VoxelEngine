#pragma once

#include "compute/svo/sectorSpace.h"
#include "scene/sceneComponents.h"

#include <memory>
#include <vector>

namespace compute::streaming {
    // One toroidal sector has room for one immutable container. Even disjoint
    // chunks in that sector may have different owners. In that case the demand
    // composer must resolve exact contributions in registry order instead.
    template<class Layer>
    const Layer* windowLayerSource(const std::vector<std::unique_ptr<Layer>>& layers,
                                   uint32_t lod, int32_t sx, int32_t sy, int32_t sz) {
        if (lod >= svo::SVO_MAX_LODS || sx < 0 || sy < 0 || sz < 0) return nullptr;
        const int32_t span = int32_t(svo::coarseGroupSpan(lod) * svo::kSectorEdge);
        if (sx > (INT32_MAX - span + 1) / span || sy > (INT32_MAX - span + 1) / span
            || sz > (INT32_MAX - span + 1) / span) return nullptr;

        const Layer* source = nullptr;
        for (const auto& layer : layers) {
            if (!layer || !layer->isReady()
                || !layer->coversGroup(sx * span, sy * span, sz * span, span)) continue;
            if (source || !layer->streamsCompressed()
                || layer->desc().blend != core::VoxelBlendMode::Union) return nullptr;
            source = layer.get();
        }
        return source;
    }
}
