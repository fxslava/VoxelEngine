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

    // `chunkMask` names which of the container's chunks to decode, indexed by TOC
    // position. It is LAST and defaults to all-ones so that every existing call site keeps
    // its meaning; d_pageIndices is dense over the bits the mask keeps, not over the TOC.
    void decodeBatchAsync(
        CUdeviceptr d_bitstream,
        CUdeviceptr d_outDensities,
        uint32_t expectedChunkCount,
        CUdeviceptr d_pageIndices = 0,
        CUstream stream = nullptr,
        uint64_t chunkMask = ~0ull
    );
};

}
