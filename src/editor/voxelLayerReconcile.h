#pragma once

#include <cstdint>
#include <vector>

namespace editor {
    std::vector<uint64_t> planVoxelLayerReconcile(const std::vector<uint64_t>& registered,
                                                  const std::vector<uint64_t>& claimed,
                                                  uint64_t inFlight);

}
