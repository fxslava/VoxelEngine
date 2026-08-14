#include "voxelDecoder.h"
#include "compute/cuda/cudaAlgorithm.h"

namespace compute {

bool VoxelDecoder::initialize(CudaManager* cuda) {
    if (!cuda || !cuda->isAvailable()) return false;
    
    m_cuda = cuda;
    m_stream = cuda->getMainStream();

    // Warm up the cache for the decoder kernel only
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
    CUstream stream)
{
    if (!m_cuda || expectedChunkCount == 0) return;

    // Decoder kernel launch
    // Grid: one block per chunk (the SM scheduler distributes them efficiently)
    // Block: 256 threads (same 2x2 tiling logic as the encoder)
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|mega_cellular_decoder_kernel_256"),
        expectedChunkCount, 1, 1,      // Grid
        256, 1, 1,                     // Block
        stream ? stream : m_stream,    // Stream
        d_bitstream,
        d_outDensities,
        expectedChunkCount,
        d_pageIndices                  // 0 -> dense output; see the header
    );
}

} // namespace compute