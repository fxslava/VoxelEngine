#pragma once

#include "compute/cudaManager.h"
#include "voxelCodec.h"
#include <cstdint>

namespace compute {
class VoxelTranscoderToUint4 {
private:
    CudaManager* m_cuda = nullptr;
    CUstream m_stream = nullptr;
    uint32_t m_maxBatchSize = 0;

    static constexpr uint32_t VOXELS_PER_CHUNK = 32768;

    CUdeviceptr d_stagingDensities = 0;
    CUdeviceptr d_stagingTileMasks = 0;
    CUdeviceptr d_stagingTileOffsets = 0;
    CUdeviceptr d_chunkDensityCounts = 0;

    CUdeviceptr d_chunkSizesBytes = 0;
    CUdeviceptr d_globalOffsetsBytes = 0;
    CUdeviceptr d_scanTempBuf = 0;
    CUdeviceptr d_compactedBitstream = 0;

public:
    VoxelTranscoderToUint4() = default;
    ~VoxelTranscoderToUint4() { destroy(); }

    bool initialize(CudaManager* cuda, uint32_t maxBatchSize);
    void destroy();

    void transcodeBatchAsync(CUdeviceptr d_inCaBitstream, uint32_t expectedChunkCount);

    uint32_t getCompactedSizeBytes();
    CUdeviceptr getBitstreamBufferPtr() const { return d_compactedBitstream; }
};

}
