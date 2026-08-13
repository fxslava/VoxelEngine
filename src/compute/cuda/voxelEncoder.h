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

public:
    static constexpr uint32_t VOXELS_PER_CHUNK = 32768;

    /**
     * @brief Seed slots reserved per chunk in the seed finder's strided output.
     *
     * A pathological chunk (an alternating checkerboard, where no two solid voxels
     * are 6-connected) has one component per solid voxel and would need 16384. That
     * is not a shape the terrain pipeline produces, so this is sized for realistic
     * input and the finder reports a per-chunk overflow count when it is not enough,
     * rather than quietly truncating -- dropped seeds mean lost geometry.
     */
    static constexpr uint32_t MAX_SEEDS_PER_CHUNK = 4096;

    /**
     * @brief Payload slots reserved per chunk in the staging buffer.
     *
     * The child-mask arbitration emits each solid voxel exactly once, so a chunk can
     * never legitimately exceed VOXELS_PER_CHUNK. The buffer used to be sized at
     * exactly that, leaving no margin at all: an overshoot wrote into the next
     * chunk's slot while the published count still counted it. The slack plus the
     * clamp in the kernel turns that class of bug into a reported number.
     */
    static constexpr uint32_t PAYLOAD_HEADROOM      = 1024;
    static constexpr uint32_t PAYLOAD_CAPACITY      = VOXELS_PER_CHUNK + PAYLOAD_HEADROOM;

private:
    // --- Buffers for the Mega-Kernel ---
    CUdeviceptr d_inSeeds = 0;           // Flattened array of all seeds (packed)
    CUdeviceptr d_inSeedCounts = 0;      // Seed count per chunk
    CUdeviceptr d_inSeedOffsets = 0;     // Global seed offsets

    // --- Buffers for GPU-side seed discovery ---
    CUdeviceptr d_stridedSeeds = 0;      // Finder output (stride MAX_SEEDS_PER_CHUNK)
    CUdeviceptr d_seedOverflow = 0;      // Per chunk: roots the finder could not store

    CUdeviceptr d_outTempPayloads = 0;   // Raw payloads (stride PAYLOAD_CAPACITY per chunk)
    CUdeviceptr d_outPayloadCounts = 0;  // Payload count per chunk
    CUdeviceptr d_payloadOverflow = 0;   // Per chunk: payloads that did not fit

    // --- Buffers for compaction ---
    CUdeviceptr d_chunkSizes = 0;
    CUdeviceptr d_globalOffsets = 0;
    CUdeviceptr d_scanTempBuf = 0;       // Temporary buffer for CUB Scan
    CUdeviceptr d_bitstreamBuffer = 0;   // Final dense binary

    /// Downloads a per-chunk counter array and returns its sum. Synchronizes.
    uint32_t sumCounters(CUdeviceptr d_counters, uint32_t chunkCount);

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

    /**
     * @brief Discovers the CA seeds on the GPU instead of taking them from the host.
     *
     * Runs the CCL seed finder, then compacts its strided output into the packed
     * layout the encoder megakernel expects (exclusive scan of the per-chunk counts
     * followed by a gather). Leaves d_inSeeds / d_inSeedCounts / d_inSeedOffsets in
     * exactly the state uploadDataForTest() would have produced, so
     * executeKernelsForTest() runs unchanged afterwards.
     *
     * @return false if the device cannot serve the finder's shared memory request.
     * @note Seed choice differs from the hand-picked host seeds, so the encoded
     *       bytes differ too. Both are valid streams; only the traversal order changes.
     */
    bool generateSeedsOnGpu(CUdeviceptr d_inputDensities, uint32_t chunkCount);

    /**
     * @brief Total seeds the finder had to drop for want of capacity, across the batch.
     * @return 0 when every chunk was fully seeded. Non-zero means the stream is lossy.
     * @note Synchronizes the stream.
     */
    uint32_t getSeedOverflowCount(uint32_t chunkCount);

    /**
     * @brief Total payloads the encoder had to drop for want of capacity, across the batch.
     * @return 0 in all correct operation; non-zero indicates the one-payload-per-voxel
     *         invariant was violated and the stream is truncated.
     * @note Synchronizes the stream.
     */
    uint32_t getPayloadOverflowCount(uint32_t chunkCount);

    uint32_t getCompressedSizeBytes();
    void copyBitstreamToHost(void* h_destArray, uint32_t bufferSizeBytes);

    CUdeviceptr getBitstreamBufferPtr() const { return d_bitstreamBuffer; }
    CUdeviceptr getSeedBufferPtr() const { return d_inSeeds; }
    CUdeviceptr getSeedCountsPtr() const { return d_inSeedCounts; }
};

} // namespace compute