#include "voxelDecoder.h"
#include "compute/cuda/cudaAlgorithm.h"

namespace compute {
bool VoxelDecoder::initialize(CudaManager* cuda) {
    if (!cuda || !cuda->isAvailable()) return false;

    m_cuda = cuda;
    m_stream = cuda->getMainStream();

    m_cuda->warmupCache({
        compute::KernelID("shaders/voxel_encoder.ptx|mega_cellular_decoder_kernel_256")
    });

    return true;
}

void VoxelDecoder::destroy() {
    m_cuda = nullptr;
    m_stream = nullptr;
}

void VoxelDecoder::decodeBatchAsync(
    CUdeviceptr d_bitstream,
    CUdeviceptr d_outDensities,
    uint32_t expectedChunkCount,
    CUdeviceptr d_pageIndices,
    CUstream stream,
    uint64_t chunkMask)
{
    if (!m_cuda || expectedChunkCount == 0) return;

    // The grid is the CONTAINER's chunk count, not the number of destinations: a block is
    // a TOC entry, and the ones the mask drops exit in a few instructions.
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|mega_cellular_decoder_kernel_256"),
        expectedChunkCount, 1, 1,
        256, 1, 1,
        stream ? stream : m_stream,
        d_bitstream,
        d_outDensities,
        expectedChunkCount,
        d_pageIndices,
        chunkMask
    );
}

}
