#pragma once
#include <algorithm>
#include <cstdint>

namespace compute::svo {
inline constexpr uint64_t kMeshGovernorPercent = 85;

constexpr uint64_t meshVertexLimit(uint32_t capacity) {
    return uint64_t(capacity) * kMeshGovernorPercent / 100;
}

constexpr uint32_t meshAdmissionCount(uint32_t capacity, uint32_t live,
                                      uint32_t runs, uint32_t batch) {
    const auto limit = meshVertexLimit(capacity);
    if (live >= limit) return 0;
    const auto estimate = runs && live ? std::max(1u,live/runs) : 4096u;
    return uint32_t(std::min<uint64_t>(batch,(limit-live)/estimate));
}

constexpr bool requiresMeshVictim(uint32_t capacity, uint32_t live, bool needed) {
    return !needed && live > meshVertexLimit(capacity);
}
}
