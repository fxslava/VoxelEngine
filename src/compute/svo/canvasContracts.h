#pragma once

#include "scene/sceneComponents.h"

#include <cstdint>

namespace compute::svo {
    struct alignas(16) CanvasLayerParams {
        float minX, minZ;
        float maxX, maxZ;

        float amplitude;
        float baseHeight;

        float blendRadius;

        uint32_t blendOp;

        uint32_t hasTexture;

        uint32_t materialId;

        uint32_t _pad[2];
    };
    static_assert(sizeof(CanvasLayerParams) == 48,
                  "CanvasLayerParams layout mismatch - must match terrain_canvas.cu byte for byte");

    static_assert(static_cast<uint32_t>(core::TerrainBlendOp::Add) == 0u,
                  "CANVAS_OP_ADD drift - see src/kernels/terrain_canvas.cu");
    static_assert(static_cast<uint32_t>(core::TerrainBlendOp::Sub) == 1u,
                  "CANVAS_OP_SUB drift - see src/kernels/terrain_canvas.cu");
    static_assert(static_cast<uint32_t>(core::TerrainBlendOp::Max) == 2u,
                  "CANVAS_OP_MAX drift - see src/kernels/terrain_canvas.cu");
    static_assert(static_cast<uint32_t>(core::TerrainBlendOp::Min) == 3u,
                  "CANVAS_OP_MIN drift - see src/kernels/terrain_canvas.cu");

}
