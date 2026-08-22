#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute {
    struct RenderParticle {
        float x, y, z;
        float life;
    };

    struct RenderPayload {
        CUdeviceptr renderBuffer;
        CUdeviceptr renderCount;
        uint32_t maxRenderParticles;
        uint32_t decimationFactor;

    };

    struct ParticleSlice {
        CUdeviceptr positions[2];
        CUdeviceptr velocities[2];
        CUdeviceptr aliveMask;
        CUdeviceptr prefixSums;
        CUdeviceptr compactedCount;
        CUdeviceptr cubTemp;
        size_t      cubTempBytes;
        uint32_t    count;
        uint32_t    frame;
    };

    struct EnvironmentPayload {
        CUtexObject  heightmap     = 0;
        CUsurfObject heightmapSurf = 0;
        float heightmapScaleX = 1.0f;
        float heightmapScaleZ = 1.0f;
        float heightmapMaxY   = 1.0f;

    };

    struct SimDataBundle {
        ParticleSlice      particles{};
        EnvironmentPayload env{};
        CUarray            heightmapArray = nullptr;
    };

}
