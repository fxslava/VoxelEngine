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

    // --- Intermediate (staging) buffers ---
    CUdeviceptr d_stagingDensities = 0;   // stride: 32768 bytes
    CUdeviceptr d_stagingTileMasks = 0;   // stride: 256 * 16 = 4096 bytes
    CUdeviceptr d_stagingTileOffsets = 0; // stride: 256 * 2  = 512 bytes
    CUdeviceptr d_chunkDensityCounts = 0; // Density count per chunk

    // --- Buffers for compaction ---
    CUdeviceptr d_chunkSizesBytes = 0;    // Aligned chunk sizes
    CUdeviceptr d_globalOffsetsBytes = 0; // Exclusive sum
    CUdeviceptr d_scanTempBuf = 0;        // CUB buffer
    CUdeviceptr d_compactedBitstream = 0; // Final compacted buffer

public:
    VoxelTranscoderToUint4() = default;
    ~VoxelTranscoderToUint4() { destroy(); }

    bool initialize(CudaManager* cuda, uint32_t maxBatchSize);
    void destroy();

    /**
     * @brief Asynchronous transcode with global compaction
     * @param d_inCaBitstream Incoming compressed CA bitstream
     * @param expectedChunkCount Expected number of chunks
     */
    void transcodeBatchAsync(CUdeviceptr d_inCaBitstream, uint32_t expectedChunkCount);

    uint32_t getCompactedSizeBytes();
    CUdeviceptr getBitstreamBufferPtr() const { return d_compactedBitstream; }
};

} // namespace compute