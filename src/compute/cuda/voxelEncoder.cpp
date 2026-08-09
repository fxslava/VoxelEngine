#include "voxelEncoder.h"
#include "compute/cuda/cudaAlgorithm.h" // The compaction algorithm
#include <iostream>

namespace compute {

bool VoxelEncoder::initialize(CudaManager* cuda, uint32_t maxBatchSize) {
    if (!cuda || !cuda->isAvailable()) return false;
    
    m_cuda = cuda; 
    m_stream = cuda->getMainStream(); 
    m_maxBatchSize = maxBatchSize;

    // Maximum data size per chunk (if everything is one solid cube)
    size_t maxPayloadsBytes = maxBatchSize * VOXELS_PER_CHUNK * sizeof(uint16_t);
    // Allocate seeds with headroom (e.g. up to 1024 seeds per chunk)
    size_t maxSeedsBytes = maxBatchSize * 1024 * sizeof(uint16_t);
    
    // IMPORTANT: allocate one extra element (+1) so CUB/Scan can write the total sum at the end!
    size_t countsBytes = (maxBatchSize + 1) * sizeof(uint32_t);

    CUDA_CHECK(cuMemAlloc(&d_inSeeds, maxSeedsBytes));
    CUDA_CHECK(cuMemAlloc(&d_inSeedCounts, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_inSeedOffsets, countsBytes));

    CUDA_CHECK(cuMemAlloc(&d_outTempPayloads, maxPayloadsBytes));
    CUDA_CHECK(cuMemAlloc(&d_outPayloadCounts, countsBytes));
    
    // New buffers for the O(1) packer
    CUDA_CHECK(cuMemAlloc(&d_chunkSizes, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_globalOffsets, countsBytes));
    CUDA_CHECK(cuMemAlloc(&d_scanTempBuf, maxBatchSize * 1024 * sizeof(uint32_t)));

    size_t bitstreamMaxSize = sizeof(VoxelBitstreamHeader) + (maxBatchSize * sizeof(VoxelChunkTOCEntry)) + maxPayloadsBytes + maxSeedsBytes; 
    CUDA_CHECK(cuMemAlloc(&d_bitstreamBuffer, bitstreamMaxSize));

    // Warm up the module cache (JIT compilation happens here, no runtime spikes)
    m_cuda->warmupCache({
        compute::KernelID("shaders/voxel_encoder.ptx|mega_cellular_encoder_kernel_256"),
        compute::KernelID("shaders/voxel_encoder.ptx|compute_chunk_sizes_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|pack_bitstream_kernel_optimized"),
        
        // Kernels from cudaAlgorithm used for scanning:
        compute::KernelID("shaders/compact.ptx|block_exclusive_scan_kernel"),
        compute::KernelID("shaders/compact.ptx|propagate_block_sums_kernel")
    });
    
    return true;
}

void VoxelEncoder::destroy() {
    auto safeFree = [](CUdeviceptr& ptr) { if (ptr) { cuMemFree(ptr); ptr = 0; } };
    safeFree(d_inSeeds); safeFree(d_inSeedCounts); safeFree(d_inSeedOffsets);
    safeFree(d_outTempPayloads); safeFree(d_outPayloadCounts);
    safeFree(d_chunkSizes); safeFree(d_globalOffsets); 
    safeFree(d_scanTempBuf); safeFree(d_bitstreamBuffer);
}

void VoxelEncoder::uploadDensitiesAsync(CUdeviceptr d_dest, const void* h_src, size_t sizeBytes) {
    CUDA_CHECK(cuMemcpyHtoDAsync(d_dest, h_src, sizeBytes, m_stream));
}

void VoxelEncoder::uploadDataForTest(CUdeviceptr /*d_inputDensities*/, const std::vector<std::vector<uint16_t>>& host_seeds, uint32_t chunkCount) {
    if (chunkCount == 0 || chunkCount > m_maxBatchSize) return;

    // 1. SEED PREPARATION ON THE CPU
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

    // 2. UPLOAD TO GPU (Host-to-Device)
    CUDA_CHECK(cuMemcpyHtoDAsync(d_inSeeds, flat_seeds.data(), flat_seeds.size() * sizeof(uint16_t), m_stream));
    CUDA_CHECK(cuMemcpyHtoDAsync(d_inSeedCounts, seed_counts.data(), chunkCount * sizeof(uint32_t), m_stream));
    CUDA_CHECK(cuMemcpyHtoDAsync(d_inSeedOffsets, seed_offsets.data(), chunkCount * sizeof(uint32_t), m_stream));

    // Sync the bus so benchmark timers don't capture leftover copies
    cuStreamSynchronize(m_stream);
    cuStreamSynchronize(0); 
}

void VoxelEncoder::executeKernelsForTest(CUdeviceptr d_inputDensities, uint32_t chunkCount, CUdeviceptr /*d_chunkCoords*/) {
    // 1. CLEAN MEGA-KERNEL LAUNCH (seed and payload generation)
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|mega_cellular_encoder_kernel_256"), 
        chunkCount, 1, 1, 256, 1, 1, m_stream, 
        d_inputDensities, d_inSeeds, d_inSeedCounts, d_inSeedOffsets, 
        d_outTempPayloads, d_outPayloadCounts, chunkCount
    );

    // 2. COMPUTE CHUNK SIZES
    int gridSizeSizes = (chunkCount + 1 + 255) / 256;
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|compute_chunk_sizes_kernel"),
        gridSizeSizes, 1, 1, 256, 1, 1, m_stream,
        d_inSeedCounts, d_outPayloadCounts, d_chunkSizes, chunkCount
    );

    // 3. EXCLUSIVE SCAN (compaction algorithm)
    // Scan chunkCount + 1 elements so the total size lands at the end of the array!
    compute::algo::exclusiveScan(
        m_cuda, m_stream, 
        d_chunkSizes, d_globalOffsets, 
        chunkCount + 1, d_scanTempBuf
    );

    // 4. INSTANT O(1) PACKING
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|pack_bitstream_kernel_optimized"),
        chunkCount, 1, 1, 256, 1, 1, m_stream,
        d_bitstreamBuffer, d_inSeeds, d_inSeedCounts, d_inSeedOffsets,
        d_outTempPayloads, d_outPayloadCounts, d_globalOffsets, chunkCount
    );
}

// Legacy wrapper for backward compatibility with the first test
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
    cuStreamSynchronize(m_stream); 
    VoxelBitstreamHeader h_header;
    cuMemcpyDtoH(&h_header, d_bitstreamBuffer, sizeof(VoxelBitstreamHeader));
    return h_header.totalSizeBytes;
}

void VoxelEncoder::copyBitstreamToHost(void* h_destArray, uint32_t bufferSizeBytes) {
    if (bufferSizeBytes == 0 || !h_destArray) return;
    cuMemcpyDtoHAsync(h_destArray, d_bitstreamBuffer, bufferSizeBytes, m_stream);
    cuStreamSynchronize(m_stream);
}

} // namespace compute