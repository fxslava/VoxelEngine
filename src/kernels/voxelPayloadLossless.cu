#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Lossless 8-bit voxel payload codec.
// Порт VoxelPayloadLossless.compute (Unity HLSL) на CUDA Driver API.
//
// Схема: 8-битное значение вокселя разбивается на:
//   - 2 младших бита → прячутся в биты [7:6] TopologyMasks (геометрия занимает [5:0])
//   - 6 старших бит → упаковываются непрерывно в PayloadData (6 uint на блок из 32)
//
// Буферы (все uint32_t*):
//   packedValues    — 8-битные значения, упакованные по 4 вокселя в uint32 (idx/4, bit (idx%4)*8)
//   topologyMasks   — геометрическая маска (bits [5:0]), биты [7:6] свободны для payload
//   payloadData     — хранилище кодека: numBlocks * 6 uint32 (192 бит на 32 вокселя)
//   cleanColorBlocks— выходной буфер ExtractToCleanBlocks: numBlocks * 8 uint32
//   counters        — Counters[2] = totalPacked (read-only для ядер codec-а)
// ---------------------------------------------------------------------------

// =========================================================
// 1. УПАКОВКА (8 БИТ -> 2 БИТА В МАСКУ + 6 БИТ В PAYLOAD)
// =========================================================
extern "C" __global__ void InjectMetadata(
    uint32_t* packedValues,
    uint32_t* topologyMasks,
    uint32_t* payloadData,
    const uint32_t* counters)
{
    // groupIndex = threadIdx.x (0..31), groupID.x = blockIdx.x
    uint32_t globalIdx  = blockIdx.x * 32u + threadIdx.x;
    uint32_t totalPacked = counters[2];

    __shared__ uint32_t gs_payload[6];
    if (threadIdx.x < 6) gs_payload[threadIdx.x] = 0;
    __syncthreads();

    bool isActive = (globalIdx < totalPacked);

    if (isActive) {
        uint32_t wordIdx   = globalIdx / 4;
        uint32_t bitOffset = (globalIdx % 4) * 8;
        uint32_t val       = (packedValues[wordIdx] >> bitOffset) & 0xFF;

        uint32_t maskBits    = val & 0x3;          // младшие 2 бита
        uint32_t payloadBits = (val >> 2) & 0x3F;  // старшие 6 бит

        // Прячем 2 бита в биты [7:6] маски геометрии
        atomicOr(&topologyMasks[wordIdx], (maskBits << 6) << bitOffset);

        // Упаковываем 6 бит в непрерывный массив gs_payload[6]
        uint32_t localBitOffset = threadIdx.x * 6;
        uint32_t word0  = localBitOffset / 32;
        uint32_t shift0 = localBitOffset % 32;

        atomicOr(&gs_payload[word0], payloadBits << shift0);

        // Если 6 бит переваливают через 32-битную границу — пишем хвост
        if (shift0 > 26) {
            atomicOr(&gs_payload[word0 + 1], payloadBits >> (32 - shift0));
        }
    }
    __syncthreads();

    // Первые 6 потоков пишут упакованные uint-ы в глобальную память
    if (threadIdx.x < 6 && (blockIdx.x * 32u) < totalPacked) {
        payloadData[blockIdx.x * 6 + threadIdx.x] = gs_payload[threadIdx.x];
    }
}

// =========================================================
// 2. РАСПАКОВКА ДЛЯ BFS-ДЕКОДЕРА (ИЗВЛЕЧЕНИЕ В СЫРЫЕ PackedValues)
// =========================================================
extern "C" __global__ void ExtractToRaw(
    uint32_t* packedValues,
    uint32_t* topologyMasks,
    uint32_t* payloadData,
    const uint32_t* counters)
{
    uint32_t globalIdx   = blockIdx.x * 32u + threadIdx.x;
    uint32_t totalPacked = counters[2];

    __shared__ uint32_t gs_payload[6];
    __shared__ uint32_t gs_packedWords[8];

    if (threadIdx.x < 6 && (blockIdx.x * 32u) < totalPacked)
        gs_payload[threadIdx.x] = payloadData[blockIdx.x * 6 + threadIdx.x];
    if (threadIdx.x < 8)
        gs_packedWords[threadIdx.x] = 0;
    __syncthreads();

    bool isActive = (globalIdx < totalPacked);
    uint32_t val  = 0;

    if (isActive) {
        // Извлекаем 2 бита из [7:6] маски геометрии
        uint32_t maskWord  = topologyMasks[globalIdx / 4];
        uint32_t maskBits  = ((maskWord >> ((globalIdx % 4) * 8)) >> 6) & 0x3;

        // Извлекаем 6 бит из gs_payload
        uint32_t localBitOffset = threadIdx.x * 6;
        uint32_t word0  = localBitOffset / 32;
        uint32_t shift0 = localBitOffset % 32;

        uint32_t payloadBits = gs_payload[word0] >> shift0;
        if (shift0 > 26) {
            payloadBits |= (gs_payload[word0 + 1] << (32 - shift0));
        }
        payloadBits &= 0x3F;

        val = (payloadBits << 2) | maskBits;
    }

    // Собираем 8 uint32 из 32 распакованных байт
    uint32_t wordIdxLocal = threadIdx.x / 4;
    uint32_t bitOffset    = (threadIdx.x % 4) * 8;
    atomicOr(&gs_packedWords[wordIdxLocal], val << bitOffset);
    __syncthreads();

    // Пишем 8 сырых uint32 обратно в packedValues
    if (threadIdx.x < 8 && (blockIdx.x * 32u) < totalPacked) {
        uint32_t globalWordIdx = blockIdx.x * 8u + threadIdx.x;
        if (globalWordIdx * 4 < totalPacked + 32) {
            packedValues[globalWordIdx] = gs_packedWords[threadIdx.x];
        }
    }
}

// =========================================================
// 3. РАСПАКОВКА В ОТДЕЛЬНЫЙ БУФЕР (CLEAN BLOCKS ДЛЯ РЕНДЕРА)
// =========================================================
extern "C" __global__ void ExtractToCleanBlocks(
    uint32_t* cleanColorBlocks,
    uint32_t* topologyMasks,
    uint32_t* payloadData,
    const uint32_t* counters)
{
    uint32_t globalIdx   = blockIdx.x * 32u + threadIdx.x;
    uint32_t totalPacked = counters[2];

    __shared__ uint32_t gs_payload[6];
    __shared__ uint32_t gs_packedWords[8];

    if (threadIdx.x < 6 && (blockIdx.x * 32u) < totalPacked)
        gs_payload[threadIdx.x] = payloadData[blockIdx.x * 6 + threadIdx.x];
    if (threadIdx.x < 8)
        gs_packedWords[threadIdx.x] = 0;
    __syncthreads();

    bool isActive = (globalIdx < totalPacked);
    uint32_t val  = 0;

    if (isActive) {
        uint32_t maskWord  = topologyMasks[globalIdx / 4];
        uint32_t maskBits  = ((maskWord >> ((globalIdx % 4) * 8)) >> 6) & 0x3;

        uint32_t localBitOffset = threadIdx.x * 6;
        uint32_t word0  = localBitOffset / 32;
        uint32_t shift0 = localBitOffset % 32;

        uint32_t payloadBits = gs_payload[word0] >> shift0;
        if (shift0 > 26) {
            payloadBits |= (gs_payload[word0 + 1] << (32 - shift0));
        }
        payloadBits &= 0x3F;

        val = (payloadBits << 2) | maskBits;
    }

    uint32_t wordIdxLocal = threadIdx.x / 4;
    uint32_t bitOffset    = (threadIdx.x % 4) * 8;
    atomicOr(&gs_packedWords[wordIdxLocal], val << bitOffset);
    __syncthreads();

    // Пишем 8 чистых uint32 (32 байта) в cleanColorBlocks
    if (threadIdx.x < 8 && (blockIdx.x * 32u) < totalPacked) {
        cleanColorBlocks[blockIdx.x * 8 + threadIdx.x] = gs_packedWords[threadIdx.x];
    }
}
