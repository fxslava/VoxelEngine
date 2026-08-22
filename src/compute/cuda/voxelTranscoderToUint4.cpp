#include "voxelTranscoderToUint4.h"
#include "compute/cuda/cudaAlgorithm.h"
#include <iostream>

namespace compute {
bool VoxelTranscoderToUint4::initialize(CudaManager* cuda, uint32_t maxBatchSize) {
    if (!cuda || !cuda->isAvailable() || maxBatchSize == 0) return false;

    m_cuda = cuda;
    m_stream = cuda->getMainStream();
    m_maxBatchSize = maxBatchSize;

    CUDA_CHECK(cuMemAlloc(&d_stagingDensities, maxBatchSize * VOXELS_PER_CHUNK * sizeof(uint8_t)));
    CUDA_CHECK(cuMemAlloc(&d_stagingTileMasks, maxBatchSize * 256 * 16));
    CUDA_CHECK(cuMemAlloc(&d_stagingTileOffsets, maxBatchSize * 256 * sizeof(uint16_t)));

    size_t countsAllocSize = (maxBatchSize + 1) * sizeof(uint32_t);
    CUDA_CHECK(cuMemAlloc(&d_chunkDensityCounts, countsAllocSize));
    CUDA_CHECK(cuMemAlloc(&d_chunkSizesBytes, countsAllocSize));
    CUDA_CHECK(cuMemAlloc(&d_globalOffsetsBytes, countsAllocSize));

    CUDA_CHECK(cuMemAlloc(&d_scanTempBuf, maxBatchSize * 1024 * sizeof(uint32_t)));

    size_t headerSize = 16;
    size_t maxTocSize = (headerSize + maxBatchSize * 20 + 15) & ~15;
    size_t maxBitstreamSize = maxTocSize + maxBatchSize * (4608 + VOXELS_PER_CHUNK);
    CUDA_CHECK(cuMemAlloc(&d_compactedBitstream, maxBitstreamSize));

    m_cuda->warmupCache({
        compute::KernelID("shaders/voxel_encoder.ptx|transcode_ca_to_staging_uint4_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|compute_transcoded_chunk_sizes_aligned_kernel"),
        compute::KernelID("shaders/voxel_encoder.ptx|pack_transcoded_bitstream_uint4_kernel"),
        compute::KernelID("shaders/compact.ptx|block_exclusive_scan_kernel"),
        compute::KernelID("shaders/compact.ptx|propagate_block_sums_kernel")
    });

    return true;
}

void VoxelTranscoderToUint4::destroy() {
    auto safeFree = [](CUdeviceptr& ptr) { if (ptr) { cuMemFree(ptr); ptr = 0; } };
    safeFree(d_stagingDensities); safeFree(d_stagingTileMasks);
    safeFree(d_stagingTileOffsets); safeFree(d_chunkDensityCounts);
    safeFree(d_chunkSizesBytes); safeFree(d_globalOffsetsBytes);
    safeFree(d_scanTempBuf); safeFree(d_compactedBitstream);
}

void VoxelTranscoderToUint4::transcodeBatchAsync(CUdeviceptr d_inCaBitstream, uint32_t expectedChunkCount) {
    if (!m_cuda || expectedChunkCount == 0 || expectedChunkCount > m_maxBatchSize) return;

    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|transcode_ca_to_staging_uint4_kernel"),
        expectedChunkCount, 1, 1,
        256, 1, 1,
        m_stream,
        d_inCaBitstream,
        d_stagingDensities,
        d_stagingTileMasks,
        d_stagingTileOffsets,
        d_chunkDensityCounts,
        expectedChunkCount
    );

    int gridSizeSizes = (expectedChunkCount + 1 + 255) / 256;
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|compute_transcoded_chunk_sizes_aligned_kernel"),
        gridSizeSizes, 1, 1, 256, 1, 1, m_stream,
        d_chunkDensityCounts, d_chunkSizesBytes, expectedChunkCount
    );

    compute::algo::exclusiveScan(
        m_cuda, m_stream,
        d_chunkSizesBytes, d_globalOffsetsBytes,
        expectedChunkCount + 1, d_scanTempBuf
    );

    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|pack_transcoded_bitstream_uint4_kernel"),
        expectedChunkCount, 1, 1, 256, 1, 1, m_stream,
        d_compactedBitstream,
        d_stagingTileMasks,
        d_stagingTileOffsets,
        d_stagingDensities,
        d_chunkDensityCounts,
        d_globalOffsetsBytes,
        expectedChunkCount
    );
}

uint32_t VoxelTranscoderToUint4::getCompactedSizeBytes() {
    cuStreamSynchronize(m_stream);
    VoxelBitstreamHeader h_header;
    cuMemcpyDtoH(&h_header, d_compactedBitstream, sizeof(VoxelBitstreamHeader));
    return h_header.totalSizeBytes;
}

}
