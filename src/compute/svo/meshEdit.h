#pragma once
#include "compute/svo/rockModifier.h"
#include <vector>

namespace compute::svo {
    // Per-scene change stamp for dependent passes. No consumer holds a
    // pointer to a live entity or needs to traverse the hierarchy again.
    struct MeshEdit {
        std::vector<WorldBounds> regions;
        uint64_t serial = 0;
    };
}
