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

    // The surface. Mirrors DENSITY_ISOVALUE in src/kernels/density_csg.cuh and MC_ISOVALUE
    // in src/kernels/mc.cu, which are the two halves of the same contract: the first
    // decides what a density byte MEANS, the second decides where the mesher cuts.
    //
    // The quantisation the band implies is what makes a density byte a distance:
    //   density = clamp(127 - (d / band) * 127), d = signed distance, positive outside.
    // So d = (127 - density) / 127 * band, and 0 or 255 means "further than band away".
    inline constexpr uint8_t kDensityIsovalue = 127u;

    inline constexpr float densityToDistance(uint8_t density, float bandMetres) {
        return -((static_cast<float>(density) - static_cast<float>(kDensityIsovalue))
                 / static_cast<float>(kDensityIsovalue)) * bandMetres;
    }

    inline uint8_t densityFromDistance(float distanceMetres, float bandMetres) {
        const float t = static_cast<float>(kDensityIsovalue)
                      - (distanceMetres / bandMetres) * static_cast<float>(kDensityIsovalue);
        const float clamped = t + 0.5f < 0.0f ? 0.0f : (t + 0.5f > 255.0f ? 255.0f : t + 0.5f);
        return static_cast<uint8_t>(clamped);
    }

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
