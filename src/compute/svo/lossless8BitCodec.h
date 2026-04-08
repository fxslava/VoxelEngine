#pragma once
#include "compute/svo/iVoxelPayloadCodec.h"
#include "compute/cudaManager.h"
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// Lossless 8-bit codec.
// Порт Lossless8BitCodec.cs (Unity).
//
// Хранение: 6 uint32 на блок из 32 вокселей (192 бит = 6 бит/воксель в payload +
//           2 бит/воксель спрятаны в [7:6] TopologyMasks).
// Итого: 8 бит/воксель восстанавливается полностью без потерь.
class Lossless8BitCodec final : public IVoxelPayloadCodec {
public:
    // safePaddedVol — VoxelCompressor::m_safePaddedVol
    bool initialize(CudaManager* cuda, uint32_t safePaddedVol);
    void destroy() override;

    void inject(
        CUstream    stream,
        CUdeviceptr packedValues,
        CUdeviceptr topologyMasks,
        CUdeviceptr counters,
        uint32_t    deltaBlocks) override;

    void extractToRaw(
        CUstream    stream,
        CUdeviceptr packedValues,
        CUdeviceptr topologyMasks,
        CUdeviceptr counters,
        uint32_t    deltaBlocks) override;

    void extractToCleanBlocks(
        CUstream    stream,
        CUdeviceptr topologyMasks,
        CUdeviceptr counters,
        uint32_t    deltaBlocks) override;

    int64_t     getPayloadBytes(uint32_t totalVoxels) const override;
    CUdeviceptr getCleanBlocksBuffer()                const override { return m_cleanColorBlocks; }

private:
    CUmodule   m_module           = nullptr;
    CUfunction m_kInject          = nullptr;
    CUfunction m_kExtractRaw      = nullptr;
    CUfunction m_kExtractClean    = nullptr;

    CUdeviceptr m_payloadData      = 0; // numBlocks * 6 uint32
    CUdeviceptr m_cleanColorBlocks = 0; // numBlocks * 8 uint32
};

} // namespace compute::svo
