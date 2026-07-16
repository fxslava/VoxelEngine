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
     * @brief Asynchronous batch decode of chunks straight into VRAM
     * Takes the compressed binary and unpacks it into a dense density array.
     */
    void decodeBatchAsync(
        CUdeviceptr d_bitstream, 
        CUdeviceptr d_outDensities, 
        uint32_t expectedChunkCount
    );
};

} // namespace compute