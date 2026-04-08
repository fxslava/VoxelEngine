#include "compute/svo/lossless8BitCodec.h"
#include <iostream>

namespace compute::svo {

bool Lossless8BitCodec::initialize(CudaManager* cuda, uint32_t safePaddedVol) {
    m_module = cuda->loadFatbin("shaders/voxelPayloadLossless.ptx");
    if (!m_module) {
        std::cerr << "[Lossless8BitCodec] Failed to load voxelPayloadLossless.ptx\n";
        return false;
    }

    m_kInject       = cuda->getKernel(m_module, "InjectMetadata");
    m_kExtractRaw   = cuda->getKernel(m_module, "ExtractToRaw");
    m_kExtractClean = cuda->getKernel(m_module, "ExtractToCleanBlocks");

    if (!m_kInject || !m_kExtractRaw || !m_kExtractClean) {
        std::cerr << "[Lossless8BitCodec] Failed to find one or more kernels\n";
        return false;
    }

    // Число блоков по 32 вокселя + 1 для padding
    uint32_t numBlocks = (safePaddedVol + 31u) / 32u + 1u;

    cuMemAlloc(&m_payloadData,      (size_t)numBlocks * 6u * sizeof(uint32_t));
    cuMemAlloc(&m_cleanColorBlocks, (size_t)numBlocks * 8u * sizeof(uint32_t));

    return true;
}

void Lossless8BitCodec::destroy() {
    if (m_payloadData)      { cuMemFree(m_payloadData);      m_payloadData      = 0; }
    if (m_cleanColorBlocks) { cuMemFree(m_cleanColorBlocks); m_cleanColorBlocks = 0; }
    m_module = nullptr;
}

void Lossless8BitCodec::inject(
    CUstream    stream,
    CUdeviceptr packedValues,
    CUdeviceptr topologyMasks,
    CUdeviceptr counters,
    uint32_t    deltaBlocks)
{
    void* args[] = { &packedValues, &topologyMasks, &m_payloadData, &counters };
    cuLaunchKernel(m_kInject, deltaBlocks, 1, 1, 32, 1, 1, 0, stream, args, nullptr);
}

void Lossless8BitCodec::extractToRaw(
    CUstream    stream,
    CUdeviceptr packedValues,
    CUdeviceptr topologyMasks,
    CUdeviceptr counters,
    uint32_t    deltaBlocks)
{
    void* args[] = { &packedValues, &topologyMasks, &m_payloadData, &counters };
    cuLaunchKernel(m_kExtractRaw, deltaBlocks, 1, 1, 32, 1, 1, 0, stream, args, nullptr);
}

void Lossless8BitCodec::extractToCleanBlocks(
    CUstream    stream,
    CUdeviceptr topologyMasks,
    CUdeviceptr counters,
    uint32_t    deltaBlocks)
{
    void* args[] = { &m_cleanColorBlocks, &topologyMasks, &m_payloadData, &counters };
    cuLaunchKernel(m_kExtractClean, deltaBlocks, 1, 1, 32, 1, 1, 0, stream, args, nullptr);
}

int64_t Lossless8BitCodec::getPayloadBytes(uint32_t totalVoxels) const {
    // 24 байта (6 uint32) на каждый блок из 32 вокселей
    return (int64_t)((totalVoxels + 31u) / 32u) * 24;
}

} // namespace compute::svo
