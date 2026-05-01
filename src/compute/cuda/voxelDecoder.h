#pragma once

#include "compute/cudaManager.h"
#include <cstdint>
#include "voxelCodec.h"

namespace compute {

class VoxelDecoder {
private:
    CudaManager* m_cuda = nullptr;
    CUstream m_stream = nullptr;

public:
    VoxelDecoder() = default;
    ~VoxelDecoder() { destroy(); }

    bool initialize(CudaManager* cuda);
    void destroy();

    /**
     * @brief Асинхронное декодирование батча чанков прямо в VRAM
     * Принимает сжатый бинарник и разворачивает его в плотный массив плотностей.
     */
    void decodeBatchAsync(
        CUdeviceptr d_bitstream, 
        CUdeviceptr d_outDensities, 
        uint32_t expectedChunkCount
    );
};

} // namespace compute