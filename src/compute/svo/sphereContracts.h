#pragma once

#include <cstdint>

namespace compute::svo {
    struct alignas(16) SphereGpuParams {
        float worldToLocal[12];

        float radius;

        float centreX, centreY, centreZ;

        float blendRadius;

        float lipschitz;

        float bandMetres;

        uint32_t blendMode;
    };
    static_assert(sizeof(SphereGpuParams) == 80,
                  "SphereGpuParams layout mismatch - must match sphere.cu byte for byte");

}
