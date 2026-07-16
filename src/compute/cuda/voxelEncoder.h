#pragma once

#include "compute/cudaManager.h"
#include "voxelCodec.h"
#include <cstdint>
#include <vector>

namespace compute {

class VoxelEncoder {
private:
    CudaManager* m_cuda = nullptr;
    CUstream m_stream = nullptr;
    uint32_t m_maxBatchSize = 0;

    static constexpr uint32_t VOXELS_PER_CHUNK = 32768;

    // --- Buffers for the Mega-Kernel ---
    CUdeviceptr d_inSeeds = 0;           // Flattened array of all seeds
    CUdeviceptr d_inSeedCounts = 0;      // Seed count per chunk
    CUdeviceptr d_inSeedOffsets = 0;     // Global seed offsets
    
    CUdeviceptr d_outTempPayloads = 0;   // Raw payloads (stride 32768 per chunk)
    CUdeviceptr d_outPayloadCounts = 0;  // Payload count per chunk

    // --- Buffers for compaction ---
    CUdeviceptr d_chunkSizes = 0;
    CUdeviceptr d_globalOffsets = 0;
    CUdeviceptr d_scanTempBuf = 0;       // Temporary buffer for CUB Scan
    CUdeviceptr d_bitstreamBuffer = 0;   // Final dense binary

public:
    VoxelEncoder() = default;
    ~VoxelEncoder() { destroy(); }

    bool initialize(CudaManager* cuda, uint32_t maxBatchSize);
    void destroy();

    // Split methods for clean GPU profiling
    void uploadDensitiesAsync(CUdeviceptr d_dest, const void* h_src, size_t sizeBytes);
    void uploadDataForTest(CUdeviceptr d_inputDensities, const std::vector<std::vector<uint16_t>>& host_seeds, uint32_t chunkCount);
    void executeKernelsForTest(CUdeviceptr d_inputDensities, uint32_t chunkCount, CUdeviceptr d_chunkCoords = 0);

    // Special function for unit tests: takes seeds from the host
    void compressBatchForTest(
        CUdeviceptr d_inputDensities, 
        const std::vector<std::vector<uint16_t>>& host_seeds,
        uint32_t chunkCount, 
        CUdeviceptr d_chunkCoords = 0);

    uint32_t getCompressedSizeBytes();
    void copyBitstreamToHost(void* h_destArray, uint32_t bufferSizeBytes);

    CUdeviceptr getBitstreamBufferPtr() const { return d_bitstreamBuffer; }
};

} // namespace compute