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

    CUstream defaultStream() const { return m_stream; }

    void decodeBatchAsync(
        CUdeviceptr d_bitstream,
        CUdeviceptr d_outDensities,
        uint32_t expectedChunkCount,
        CUdeviceptr d_pageIndices = 0,
        CUstream stream = nullptr
    );
};

}
