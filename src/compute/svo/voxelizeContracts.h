#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

struct VoxelizeChunkParams {
    uint16_t cx, cy, cz, _pad;
    uint32_t pageIndex;
    uint32_t _pad2;
};

static_assert(sizeof(VoxelizeChunkParams) == 16, "VoxelizeChunkParams must be exactly 16 bytes (128-bit)");

} // namespace compute::svo