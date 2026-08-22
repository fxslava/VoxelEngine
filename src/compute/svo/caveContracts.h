#pragma once

#include <cstdint>

namespace compute::svo {
    struct alignas(16) CaveGpuParams {
        float worldToLocal[12];

        float radius;

        float centreX, centreY, centreZ;

        float blendRadius;

        float lipschitz;

        float bandMetres;

        uint32_t blendMode;
    };
    static_assert(sizeof(CaveGpuParams) == 80,
                  "CaveGpuParams layout mismatch - must match cave.cu byte for byte");

}
