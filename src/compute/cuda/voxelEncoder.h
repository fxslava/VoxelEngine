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

    CUstream m_activeStream = nullptr;

    uint32_t m_maxBatchSize = 0;

public:
    static constexpr uint32_t VOXELS_PER_CHUNK = 32768;

    static constexpr uint32_t MAX_SEEDS_PER_CHUNK = 4096;

    static constexpr uint32_t PAYLOAD_HEADROOM      = 1024;
    static constexpr uint32_t PAYLOAD_CAPACITY      = VOXELS_PER_CHUNK + PAYLOAD_HEADROOM;

    static constexpr uint32_t MAX_VOLUMES_PER_CHUNK = 2048;

    static constexpr uint32_t COLUMNS_PER_CHUNK = 1024;

private:
    CUdeviceptr d_inSeeds = 0;
    CUdeviceptr d_inSeedCounts = 0;
    CUdeviceptr d_inSeedOffsets = 0;

    CUdeviceptr d_stridedSeeds = 0;
    CUdeviceptr d_seedOverflow = 0;

    CUdeviceptr d_shellMasks = 0;
    CUdeviceptr d_volumeRecords = 0;
    CUdeviceptr d_volumeCounts = 0;
    CUdeviceptr d_volumeOverflow = 0;
    CUdeviceptr d_cclFallback = 0;

    CUdeviceptr d_outTempPayloads = 0;
    CUdeviceptr d_outPayloadCounts = 0;
    CUdeviceptr d_payloadOverflow = 0;

    CUdeviceptr d_chunkSizes = 0;
    CUdeviceptr d_globalOffsets = 0;
    CUdeviceptr d_scanTempBuf = 0;
    CUdeviceptr d_bitstreamBuffer = 0;

    uint32_t sumCounters(CUdeviceptr d_counters, uint32_t chunkCount);

    void compactSeeds(uint32_t chunkCount);

    void encodeAndPack(CUdeviceptr d_inputDensities,
                       uint32_t chunkCount,
                       CUdeviceptr d_geometryMasks,
                       CUdeviceptr d_volRecords,
                       CUdeviceptr d_volCounts,
                       uint64_t occupancy);

public:
    VoxelEncoder() = default;
    ~VoxelEncoder() { destroy(); }

    bool initialize(CudaManager* cuda, uint32_t maxBatchSize);
    void destroy();

    void uploadDensitiesAsync(CUdeviceptr d_dest, const void* h_src, size_t sizeBytes);
    void uploadDataForTest(CUdeviceptr d_inputDensities, const std::vector<std::vector<uint16_t>>& host_seeds, uint32_t chunkCount);
    void executeKernelsForTest(CUdeviceptr d_inputDensities, uint32_t chunkCount, CUdeviceptr d_chunkCoords = 0);

    void compressBatchForTest(
        CUdeviceptr d_inputDensities,
        const std::vector<std::vector<uint16_t>>& host_seeds,
        uint32_t chunkCount,
        CUdeviceptr d_chunkCoords = 0);

    bool generateSeedsOnGpu(CUdeviceptr d_inputDensities, uint32_t chunkCount);

    bool encodeVolumetric(CUdeviceptr d_inputDensities, uint32_t chunkCount,
                          CUstream stream = nullptr, uint64_t occupancy = 0);

    CUstream activeStream() const { return m_activeStream; }

    uint32_t getVolumeOverflowCount(uint32_t chunkCount);

    uint32_t getCclFallbackCount(uint32_t chunkCount);

    uint32_t getSeedOverflowCount(uint32_t chunkCount);

    uint32_t getPayloadOverflowCount(uint32_t chunkCount);

    uint32_t getCompressedSizeBytes();
    void copyBitstreamToHost(void* h_destArray, uint32_t bufferSizeBytes);

    void issueHeaderReadbackAsync(VoxelBitstreamHeader* h_header, CUstream stream);

    void issueOverflowReadbackAsync(uint32_t* h_seeds, uint32_t* h_payloads,
                                    uint32_t* h_volumes, uint32_t chunkCount,
                                    CUstream stream);

    void issueBitstreamReadbackAsync(void* h_destArray, uint32_t bytes, CUstream stream);

    CUdeviceptr getBitstreamBufferPtr() const { return d_bitstreamBuffer; }
    CUdeviceptr getSeedBufferPtr() const { return d_inSeeds; }
    CUdeviceptr getSeedCountsPtr() const { return d_inSeedCounts; }
    CUdeviceptr getVolumeRecordsPtr() const { return d_volumeRecords; }
    CUdeviceptr getVolumeCountsPtr() const { return d_volumeCounts; }
    CUdeviceptr getShellMasksPtr() const { return d_shellMasks; }
};

}
