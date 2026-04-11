#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// Параметры вокселизации одного чанка.
// Идеальный размер 16 байт (128 бит). Загружается одной нативной инструкцией GPU!
struct alignas(16) VoxelizeChunkParams {
    uint16_t cx;         // 2 байта
    uint16_t cy;         // 2 байта
    uint16_t cz;         // 2 байта
    uint16_t _pad;       // 2 байта (добили первую половину до 8 байт)
    
    uint64_t outDensity; // 8 байт (указатель)
};

static_assert(sizeof(VoxelizeChunkParams) == 16, "VoxelizeChunkParams must be exactly 16 bytes (128-bit)");

} // namespace compute::svo