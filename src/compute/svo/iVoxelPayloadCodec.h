#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// Интерфейс кодека полезной нагрузки вокселей.
// Порт IVoxelPayloadCodec из Unity (VoxelBlockCompressor.cs).
//
// Codec работает с «чистыми» (deinterleaved) буферами — TopologyMasks и PackedValues
// уже упорядочены по [chunk][layer], без перемежения BFS-волн.
//
// deltaBlocks = (totalClean + 31) / 32 вычисляется на CPU из Counters[7]
// и передаётся напрямую в качестве размера диспатча (замена indirect args).
class IVoxelPayloadCodec {
public:
    virtual ~IVoxelPayloadCodec() = default;
    virtual void destroy() = 0;

    // Упаковка: читает PackedValues, прячет часть бит в TopologyMasks, пишет в internal storage.
    virtual void inject(
        CUstream    stream,
        CUdeviceptr packedValues,
        CUdeviceptr topologyMasks,
        CUdeviceptr counters,
        uint32_t    deltaBlocks) = 0;

    // Распаковка в сырые PackedValues (для BFS-декодера).
    virtual void extractToRaw(
        CUstream    stream,
        CUdeviceptr packedValues,
        CUdeviceptr topologyMasks,
        CUdeviceptr counters,
        uint32_t    deltaBlocks) = 0;

    // Распаковка в отдельный cleanColorBlocks буфер (для рендера).
    virtual void extractToCleanBlocks(
        CUstream    stream,
        CUdeviceptr topologyMasks,
        CUdeviceptr counters,
        uint32_t    deltaBlocks) = 0;

    // Число байт хранения для totalVoxels вокселей.
    virtual int64_t getPayloadBytes(uint32_t totalVoxels) const = 0;

    // GPU-буфер cleanColorBlocks (uint32_t[], 8 uint на блок из 32 вокселей).
    virtual CUdeviceptr getCleanBlocksBuffer() const = 0;
};

} // namespace compute::svo
