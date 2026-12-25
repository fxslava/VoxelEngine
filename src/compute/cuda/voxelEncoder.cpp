#include "voxelEncoder.h"
#include "compute/cuda/cudaAlgorithm.h"
#include "core/logger.h"
#include <iostream>

namespace compute {
bool VoxelEncoder::initialize(CudaManager* cuda, uint32_t maxBatchSize) {
    if (!cuda || !cuda->isAvailable()) return false;

    m_cuda = cuda;
    m_stream       = cuda->getMainStream();
    m_activeStream = m_stream;
    m_maxBatchSize = maxBatchSize;

    size_t maxPayloadsBytes = static_cast<size_t>(maxBatchSize) * PAYLOAD_CAPACITY * sizeof(uint16_t);
    size_t maxSeedsBytes    = static_cast<size_t>(maxBatchSize) * MAX_SEEDS_PER_CHUNK * sizeof(uint16_t);

    size_t countsBytes = (static_cast<size_t>(maxBatchSize) + 1) * sizeof(uint32_t);

    CUDA_CHECK(cuMemAlloc(&d_inSeeds, maxSeedsBytes));
    CUDA_CHECK(cuMemAlloc(&d_inSeedCounts, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_inSeedOffsets, countsBytes));

    CUDA_CHECK(cuMemAlloc(&d_stridedSeeds, maxSeedsBytes));
    CUDA_CHECK(cuMemAlloc(&d_seedOverflow, countsBytes));

    CUDA_CHECK(cuMemAlloc(&d_outTempPayloads, maxPayloadsBytes));
    CUDA_CHECK(cuMemAlloc(&d_outPayloadCounts, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_payloadOverflow, countsBytes));

    size_t maxShellMaskBytes = static_cast<size_t>(maxBatchSize) * COLUMNS_PER_CHUNK * sizeof(uint32_t);
    size_t maxVolumeBytes    = static_cast<size_t>(maxBatchSize) * MAX_VOLUMES_PER_CHUNK * sizeof(uint32_t);
    CUDA_CHECK(cuMemAlloc(&d_shellMasks, maxShellMaskBytes));
    CUDA_CHECK(cuMemAlloc(&d_volumeRecords, maxVolumeBytes));
    CUDA_CHECK(cuMemAlloc(&d_volumeCounts, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_volumeOverflow, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_cclFallback, countsBytes));

    CUDA_CHECK(cuMemAlloc(&d_chunkSizes, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_globalOffsets, countsBytes));

    size_t scanTempBytes = compute::algo::exclusiveScanTempBytes(maxBatchSize + 1);
    CUDA_CHECK(cuMemAlloc(&d_scanTempBuf, scanTempBytes < 256 ? 256 : scanTempBytes));

    size_t maxStreamPayloadBytes = static_cast<size_t>(maxBatchSize) * VOXELS_PER_CHUNK * sizeof(uint16_t);
    size_t bitstreamMaxSize = sizeof(VoxelBitstreamHeader)
                            + (static_cast<size_t>(maxBatchSize) * sizeof(VoxelChunkTOCEntry))
                            + maxStreamPayloadBytes + maxSeedsBytes + maxVolumeBytes;
    CUDA_CHECK(cuMemAlloc(&d_bitstreamBuffer, bitstreamMaxSize));

    m_cuda->warmupCache({
        compute::KernelID("shaders/voxel_encoder.ptx|find_ca_seeds_ccl_fixed_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|classify_and_seed_volumes_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|compact_seeds_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|mega_cellular_encoder_kernel_256"),
        compute::KernelID("shaders/voxel_encoder.ptx|compute_chunk_sizes_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|pack_bitstream_kernel_optimized"),
        compute::KernelID("shaders/compact.ptx|block_exclusive_scan_kernel"),
        compute::KernelID("shaders/compact.ptx|propagate_block_sums_kernel")
    });

    return true;
}

void VoxelEncoder::destroy() {
    auto safeFree = [](CUdeviceptr& ptr) { if (ptr) { cuMemFree(ptr); ptr = 0; } };
    safeFree(d_inSeeds); safeFree(d_inSeedCounts); safeFree(d_inSeedOffsets);
    safeFree(d_stridedSeeds); safeFree(d_seedOverflow);
    safeFree(d_outTempPayloads); safeFree(d_outPayloadCounts); safeFree(d_payloadOverflow);
    safeFree(d_shellMasks); safeFree(d_volumeRecords); safeFree(d_volumeCounts);
    safeFree(d_volumeOverflow); safeFree(d_cclFallback);
    safeFree(d_chunkSizes); safeFree(d_globalOffsets);
    safeFree(d_scanTempBuf); safeFree(d_bitstreamBuffer);

    m_stream = m_activeStream = nullptr;
    m_cuda = nullptr;
}

void VoxelEncoder::uploadDensitiesAsync(CUdeviceptr d_dest, const void* h_src, size_t sizeBytes) {
    CUDA_CHECK(cuMemcpyHtoDAsync(d_dest, h_src, sizeBytes, m_activeStream));
}

void VoxelEncoder::uploadDataForTest(CUdeviceptr , const std::vector<std::vector<uint16_t>>& host_seeds, uint32_t chunkCount) {
    if (chunkCount == 0 || chunkCount > m_maxBatchSize) return;

    std::vector<uint16_t> flat_seeds;
    std::vector<uint32_t> seed_counts(chunkCount, 0);
    std::vector<uint32_t> seed_offsets(chunkCount, 0);

    uint32_t current_offset = 0;
    for (uint32_t i = 0; i < chunkCount; ++i) {
        seed_counts[i] = static_cast<uint32_t>(host_seeds[i].size());
        seed_offsets[i] = current_offset;
        flat_seeds.insert(flat_seeds.end(), host_seeds[i].begin(), host_seeds[i].end());
        current_offset += static_cast<uint32_t>(host_seeds[i].size());
    }

    CUDA_CHECK(cuMemcpyHtoDAsync(d_inSeeds, flat_seeds.data(), flat_seeds.size() * sizeof(uint16_t), m_activeStream));
    CUDA_CHECK(cuMemcpyHtoDAsync(d_inSeedCounts, seed_counts.data(), chunkCount * sizeof(uint32_t), m_activeStream));
    CUDA_CHECK(cuMemcpyHtoDAsync(d_inSeedOffsets, seed_offsets.data(), chunkCount * sizeof(uint32_t), m_activeStream));

    cuStreamSynchronize(m_activeStream);
}

bool VoxelEncoder::generateSeedsOnGpu(CUdeviceptr d_inputDensities, uint32_t chunkCount) {
    if (!m_cuda || chunkCount == 0 || chunkCount > m_maxBatchSize) return false;

    const uint32_t labelSmemBytes = VOXELS_PER_CHUNK * sizeof(uint16_t);
    if (labelSmemBytes > m_cuda->getMaxDynamicSmemBytes()) {
        LOG_ERROR("Seed finder needs {} bytes of shared memory; this device tops out at {}.",
                  labelSmemBytes, m_cuda->getMaxDynamicSmemBytes());
        return false;
    }

    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|find_ca_seeds_ccl_fixed_kernel"),
        chunkCount, 1, 1, 256, 1, 1, m_activeStream,
        compute::DynamicSharedMem(labelSmemBytes),
        d_inputDensities, d_stridedSeeds, d_inSeedCounts, d_seedOverflow,
        MAX_SEEDS_PER_CHUNK, chunkCount
    );

    compactSeeds(chunkCount);
    return true;
}

void VoxelEncoder::compactSeeds(uint32_t chunkCount) {
    CUDA_CHECK(cuMemsetD8Async(d_inSeedCounts + static_cast<size_t>(chunkCount) * sizeof(uint32_t),
                               0, sizeof(uint32_t), m_activeStream));

    compute::algo::exclusiveScan(
        m_cuda, m_activeStream,
        d_inSeedCounts, d_inSeedOffsets,
        chunkCount + 1, d_scanTempBuf
    );

    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|compact_seeds_kernel"),
        chunkCount, 1, 1, 256, 1, 1, m_activeStream,
        d_stridedSeeds, d_inSeedCounts, d_inSeedOffsets, d_inSeeds,
        MAX_SEEDS_PER_CHUNK, chunkCount
    );
}

bool VoxelEncoder::encodeVolumetric(CUdeviceptr d_inputDensities, uint32_t chunkCount,
                                    CUstream stream, uint64_t occupancy) {
    if (!m_cuda || chunkCount == 0 || chunkCount > m_maxBatchSize) return false;

    if (occupancy == 0) {
        occupancy = denseVoxelOccupancy(chunkCount);
    } else if (voxelOccupancyCount(occupancy) != chunkCount) {
        LOG_ERROR("[VoxelEncoder] occupancy 0x{:016X} has {} bits set but the batch has {} chunks; "
                  "refusing to write a container that cannot be decoded back to the right pages.",
                  occupancy, voxelOccupancyCount(occupancy), chunkCount);
        return false;
    }

    if (chunkCount > kVoxelMaxChunksPerContainer) {
        LOG_WARN("[VoxelEncoder] batch of {} chunks exceeds the {}-slot occupancy word; the "
                 "container's occupancy describes the first {} only.",
                 chunkCount, kVoxelMaxChunksPerContainer, kVoxelMaxChunksPerContainer);
    }

    m_activeStream = stream ? stream : m_stream;

    const size_t countsBytes = (static_cast<size_t>(chunkCount) + 1) * sizeof(uint32_t);
    CUDA_CHECK(cuMemsetD8Async(d_inSeedCounts, 0, countsBytes, m_activeStream));
    CUDA_CHECK(cuMemsetD8Async(d_seedOverflow, 0, countsBytes, m_activeStream));
    CUDA_CHECK(cuMemsetD8Async(d_volumeCounts, 0, countsBytes, m_activeStream));
    CUDA_CHECK(cuMemsetD8Async(d_volumeOverflow, 0, countsBytes, m_activeStream));
    CUDA_CHECK(cuMemsetD8Async(d_cclFallback, 0, countsBytes, m_activeStream));

    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|classify_and_seed_volumes_kernel"),
        chunkCount, 1, 1, 256, 1, 1, m_activeStream,
        d_inputDensities, d_shellMasks,
        d_stridedSeeds, d_inSeedCounts, d_seedOverflow,
        d_volumeRecords, d_volumeCounts, d_volumeOverflow, d_cclFallback,
        MAX_SEEDS_PER_CHUNK, MAX_VOLUMES_PER_CHUNK, chunkCount
    );

    compactSeeds(chunkCount);

    encodeAndPack(d_inputDensities, chunkCount, d_shellMasks, d_volumeRecords, d_volumeCounts,
                  occupancy);
    return true;
}

uint32_t VoxelEncoder::getSeedOverflowCount(uint32_t chunkCount) {
    return sumCounters(d_seedOverflow, chunkCount);
}

uint32_t VoxelEncoder::getPayloadOverflowCount(uint32_t chunkCount) {
    return sumCounters(d_payloadOverflow, chunkCount);
}

uint32_t VoxelEncoder::getVolumeOverflowCount(uint32_t chunkCount) {
    return sumCounters(d_volumeOverflow, chunkCount);
}

uint32_t VoxelEncoder::getCclFallbackCount(uint32_t chunkCount) {
    return sumCounters(d_cclFallback, chunkCount);
}

uint32_t VoxelEncoder::sumCounters(CUdeviceptr d_counters, uint32_t chunkCount) {
    if (!d_counters || chunkCount == 0) return 0;

    std::vector<uint32_t> host(chunkCount, 0);
    CUDA_CHECK(cuMemcpyDtoHAsync(host.data(), d_counters, chunkCount * sizeof(uint32_t), m_activeStream));
    CUDA_CHECK(cuStreamSynchronize(m_activeStream));

    uint32_t total = 0;
    for (uint32_t v : host) total += v;
    return total;
}

void VoxelEncoder::executeKernelsForTest(CUdeviceptr d_inputDensities, uint32_t chunkCount, CUdeviceptr ) {
    encodeAndPack(d_inputDensities, chunkCount, 0, 0, 0, denseVoxelOccupancy(chunkCount));
}

void VoxelEncoder::encodeAndPack(CUdeviceptr d_inputDensities,
                                 uint32_t chunkCount,
                                 CUdeviceptr d_geometryMasks,
                                 CUdeviceptr d_volRecords,
                                 CUdeviceptr d_volCounts,
                                 uint64_t occupancy) {
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|mega_cellular_encoder_kernel_256"),
        chunkCount, 1, 1, 256, 1, 1, m_activeStream,
        d_inputDensities, d_inSeeds, d_inSeedCounts, d_inSeedOffsets,
        d_outTempPayloads, d_outPayloadCounts, PAYLOAD_CAPACITY, d_payloadOverflow, chunkCount,
        d_geometryMasks
    );

    int gridSizeSizes = (chunkCount + 1 + 255) / 256;
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|compute_chunk_sizes_kernel"),
        gridSizeSizes, 1, 1, 256, 1, 1, m_activeStream,
        d_inSeedCounts, d_outPayloadCounts, d_volCounts, d_chunkSizes, chunkCount
    );

    compute::algo::exclusiveScan(
        m_cuda, m_activeStream,
        d_chunkSizes, d_globalOffsets,
        chunkCount + 1, d_scanTempBuf
    );

    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|pack_bitstream_kernel_optimized"),
        chunkCount, 1, 1, 256, 1, 1, m_activeStream,
        d_bitstreamBuffer, d_inSeeds, d_inSeedCounts, d_inSeedOffsets,
        d_outTempPayloads, d_outPayloadCounts, d_globalOffsets, PAYLOAD_CAPACITY, chunkCount,
        d_volRecords, d_volCounts, MAX_VOLUMES_PER_CHUNK,
        static_cast<uint32_t>(occupancy & 0xFFFFFFFFull),
        static_cast<uint32_t>(occupancy >> 32)
    );
}

void VoxelEncoder::compressBatchForTest(
    CUdeviceptr d_inputDensities,
    const std::vector<std::vector<uint16_t>>& host_seeds,
    uint32_t chunkCount,
    CUdeviceptr d_chunkCoords)
{
    uploadDataForTest(d_inputDensities, host_seeds, chunkCount);
    executeKernelsForTest(d_inputDensities, chunkCount, d_chunkCoords);
}

uint32_t VoxelEncoder::getCompressedSizeBytes() {
    VoxelBitstreamHeader h_header{};
    issueHeaderReadbackAsync(&h_header, m_activeStream);
    CUDA_CHECK(cuStreamSynchronize(m_activeStream));
    return h_header.totalSizeBytes;
}

void VoxelEncoder::copyBitstreamToHost(void* h_destArray, uint32_t bufferSizeBytes) {
    if (bufferSizeBytes == 0 || !h_destArray) return;
    cuMemcpyDtoHAsync(h_destArray, d_bitstreamBuffer, bufferSizeBytes, m_activeStream);
    cuStreamSynchronize(m_activeStream);
}

void VoxelEncoder::issueHeaderReadbackAsync(VoxelBitstreamHeader* h_header, CUstream stream) {
    if (!h_header || !d_bitstreamBuffer) return;
    CUDA_CHECK(cuMemcpyDtoHAsync(h_header, d_bitstreamBuffer, sizeof(VoxelBitstreamHeader),
                                 stream ? stream : m_activeStream));
}

void VoxelEncoder::issueOverflowReadbackAsync(uint32_t* h_seeds, uint32_t* h_payloads,
                                              uint32_t* h_volumes, uint32_t chunkCount,
                                              CUstream stream) {
    if (chunkCount == 0) return;
    CUstream s = stream ? stream : m_activeStream;
    const size_t bytes = (size_t)chunkCount * sizeof(uint32_t);

    if (h_seeds    && d_seedOverflow)    CUDA_CHECK(cuMemcpyDtoHAsync(h_seeds,    d_seedOverflow,    bytes, s));
    if (h_payloads && d_payloadOverflow) CUDA_CHECK(cuMemcpyDtoHAsync(h_payloads, d_payloadOverflow, bytes, s));
    if (h_volumes  && d_volumeOverflow)  CUDA_CHECK(cuMemcpyDtoHAsync(h_volumes,  d_volumeOverflow,  bytes, s));
}

void VoxelEncoder::issueBitstreamReadbackAsync(void* h_destArray, uint32_t bytes, CUstream stream) {
    if (!h_destArray || bytes == 0 || !d_bitstreamBuffer) return;
    CUDA_CHECK(cuMemcpyDtoHAsync(h_destArray, d_bitstreamBuffer, bytes,
                                 stream ? stream : m_activeStream));
}

}
