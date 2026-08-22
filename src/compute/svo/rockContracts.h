#pragma once

#include "scene/sceneComponents.h"

#include <cstdint>

namespace compute::svo {
    static_assert(static_cast<uint32_t>(core::VoxelBlendMode::Union) == 0u,
                  "CSG_UNION drift - see src/kernels/density_csg.cuh");
    static_assert(static_cast<uint32_t>(core::VoxelBlendMode::Subtract) == 1u,
                  "CSG_SUBTRACT drift - see src/kernels/density_csg.cuh");
    static_assert(static_cast<uint32_t>(core::VoxelBlendMode::Intersect) == 2u,
                  "CSG_INTERSECT drift - see src/kernels/density_csg.cuh");
    static_assert(static_cast<uint32_t>(core::VoxelBlendMode::SmoothUnion) == 3u,
                  "CSG_SMOOTH_UNION drift - see src/kernels/density_csg.cuh");
    static_assert(static_cast<uint32_t>(core::VoxelBlendMode::SmoothSubtract) == 4u,
                  "CSG_SMOOTH_SUBTRACT drift - see src/kernels/density_csg.cuh");

    inline constexpr float kDensityBandVoxels = 2.0f;

    struct alignas(16) RockChunkParams {
        uint16_t cx, cy, cz, _pad;
        uint32_t pageIndex;
        uint32_t _pad2;
    };
    static_assert(sizeof(RockChunkParams) == 16,
                  "RockChunkParams must stay 16 bytes and match ChunkParams in the kernels");

    struct alignas(16) RockGpuParams {
        float worldToLocal[12];

        float radius;
        float ridgeAmplitude;
        float noiseFrequency;
        float warpStrength;
        float blendRadius;

        float lipschitz;

        float bandMetres;

        uint32_t octaves;
        uint32_t seed;

        uint32_t blendMode;

        uint32_t _pad[2];
    };
    static_assert(sizeof(RockGpuParams) == 96,
                  "RockGpuParams layout mismatch - must match rock.cu byte for byte");

}
