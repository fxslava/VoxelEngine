#pragma once
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <iostream>
#include <string>

namespace compute::cpu {
#pragma pack(push, 1)
struct VoxelBitstreamHeader {
    uint32_t chunkCount, totalSizeBytes, reserved[2];
};

struct VoxelChunkTOCEntry {
    uint32_t chunkX, chunkY, chunkZ, dataOffset;
    uint16_t seedCount, totalElements;
};
#pragma pack(pop)
}