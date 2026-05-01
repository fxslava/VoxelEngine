#include "voxelDecoder.h"
#include "compute/cuda/cudaAlgorithm.h"

namespace compute {

bool VoxelDecoder::initialize(CudaManager* cuda) {
    if (!cuda || !cuda->isAvailable()) return false;
    
    m_cuda = cuda;
    m_stream = cuda->getMainStream();

    // Прогреваем кэш только для ядра декодера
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
    uint32_t expectedChunkCount) 
{
    if (!m_cuda || expectedChunkCount == 0) return;

    // Запуск ядра декодера
    // Grid: Каждому чанку — свой блок (SM умеет эффективно их распределять)
    // Block: 256 потоков (сохраняем ту же логику тайлинга 2x2, что и в энкодере)
    m_cuda->launchKernel(
        compute::KernelID("shaders/voxel_encoder.ptx|mega_cellular_decoder_kernel_256"),
        expectedChunkCount, 1, 1,  // Grid
        256, 1, 1,                // Block
        m_stream,                 // Stream
        d_bitstream,
        d_outDensities,
        expectedChunkCount
    );
}

} // namespace compute