#include "compute/svo/voxelCompressor.h"
#include <iostream>
#include <cstring>

namespace compute::svo {

// ---------------------------------------------------------------------------
// initialize / destroy
// ---------------------------------------------------------------------------

bool VoxelCompressor::initialize(CudaManager* cuda, const Options& opts) {
    m_cuda          = cuda;
    m_stream        = cuda->getMainStream();
    m_gridX         = opts.gridX;
    m_gridZ         = opts.gridZ;
    m_solidThreshold = opts.solidThreshold;

    uint32_t cs     = opts.chunkSize;
    m_totalVol      = cs * cs * cs * opts.gridX * opts.gridZ;
    m_safePaddedVol = m_totalVol + (VC_MAX_WAVE_LAYERS * 32u);
    m_packedVolSize = (m_safePaddedVol + 3u) / 4u + 1u;

    if (!loadKernels())  return false;
    allocBuffers();
    uploadConstants();
    return true;
}

bool VoxelCompressor::loadKernels() {
    m_module = m_cuda->loadFatbin("shaders/voxelCompressor.ptx");
    if (!m_module) {
        std::cerr << "[VoxelCompressor] Failed to load voxelCompressor.ptx\n";
        return false;
    }

    struct KernelDef { CUfunction* ptr; const char* name; };
    KernelDef defs[] = {
        { &m_kClearEncoder,           "ClearEncoderBuffers"          },
        { &m_kClearShadow,            "ClearShadowBuffers"           },
        { &m_kSetInitCounters,        "SetInitCounters"              },
        { &m_kSetupIndirectArgs,      "SetupIndirectArgs"            },
        { &m_kSetupCleanPayloadArgs,  "SetupCleanPayloadArgs"        },
        { &m_kUpdateDrawArgs,         "UpdateDrawArgs"               },
        { &m_kInitPass1Faces,         "Init_Pass1_Faces"             },
        { &m_kScanLocal,              "Scan_Local"                   },
        { &m_kScanGlobal,             "Scan_Global"                  },
        { &m_kInitPass3EmitFaces,     "Init_Pass3_EmitFaces"         },
        { &m_kSaveSeedCount,          "SaveSeedCount"                },
        { &m_kEncodePass1,            "Encode_Pass1_Masking"         },
        { &m_kEncodePass3,            "Encode_Pass3_Emit"            },
        { &m_kClearDecodedGrid,       "ClearDecodedGrid"             },
        { &m_kInitDecoder,            "InitDecoder"                  },
        { &m_kDecodePass1,            "Decode_Pass1_Count"           },
        { &m_kDecodePass3,            "Decode_Pass3_Emit"            },
        { &m_kVerify,                 "Verify"                       },
        { &m_kCalcOffsets,            "CalculateStructuredOffsets"   },
        { &m_kDeinterleave,           "DeinterleaveData"             },
        { &m_kCalcReinterleaveOffsets,"CalculateReinterleaveOffsets" },
        { &m_kSymmetricInterleave,    "SymmetricInterleaveData"      },
    };

    for (auto& d : defs) {
        *d.ptr = m_cuda->getKernel(m_module, d.name);
        if (!*d.ptr) {
            std::cerr << "[VoxelCompressor] Kernel not found: " << d.name << "\n";
            return false;
        }
    }
    return true;
}

void VoxelCompressor::uploadConstants() {
    // Записываем compile-time-константы в __constant__ память ядра.
    // Имена переменных должны совпадать с объявлениями в voxelCompressor.cu.
    struct ConstDef { const char* name; uint32_t value; };
    ConstDef consts[] = {
        { "vc_TotalVol",       m_totalVol        },
        { "vc_SafePaddedVol",  m_safePaddedVol   },
        { "vc_GridSizeX",      m_gridX           },
        { "vc_PackedVolSize",  m_packedVolSize   },
        { "vc_SolidThreshold", m_solidThreshold  },
    };
    for (auto& c : consts) {
        CUdeviceptr ptr = 0;
        size_t      sz  = 0;
        CUresult res = cuModuleGetGlobal(&ptr, &sz, m_module, c.name);
        if (res != CUDA_SUCCESS || sz != sizeof(uint32_t)) {
            std::cerr << "[VoxelCompressor] cuModuleGetGlobal failed for: " << c.name << "\n";
            continue;
        }
        cuMemcpyHtoD(ptr, &c.value, sizeof(uint32_t));
    }
}

void VoxelCompressor::allocBuffers() {
    auto alloc = [](CUdeviceptr& p, size_t n) { cuMemAlloc(&p, n); };

    size_t packed  = (size_t)m_packedVolSize  * sizeof(uint32_t);
    size_t safe    = (size_t)m_safePaddedVol  * sizeof(uint32_t);
    size_t total   = (size_t)m_totalVol       * sizeof(uint32_t);
    size_t matrix  = (size_t)VC_MATRIX_SIZE   * sizeof(uint32_t);
    size_t groupSz = ((size_t)((m_safePaddedVol + 1023u) / 1024u) + 1u) * sizeof(uint32_t);

    alloc(originalGrid,        packed);
    alloc(decodedGrid,         packed);
    alloc(topologyMasks,       packed);
    alloc(packedValues,        packed);
    alloc(cleanTopologyMasks,  packed);
    alloc(cleanPackedValues,   packed);

    alloc(m_visitedGrid,       total);
    alloc(m_debugLayerGrid,    total);

    alloc(seedCoords,          safe);
    alloc(cleanSeedCoords,     safe);
    alloc(m_cQ,                safe);
    alloc(m_nQ,                safe);
    alloc(m_cPQ,               safe);
    alloc(m_nPQ,               safe);
    alloc(m_layerChildCounts,  safe);
    alloc(m_layerLocalOffsets, safe);
    alloc(m_packedMetadata,    safe);

    alloc(instanceBuffer,      (size_t)m_safePaddedVol * sizeof(VcInstanceData));

    alloc(counters,            8 * sizeof(uint32_t));
    alloc(m_layerTotalSum,     sizeof(uint32_t));
    alloc(m_groupSums,         groupSz);
    alloc(m_indirectArgs,      12 * sizeof(uint32_t));

    alloc(chunkLayerCounts,    matrix);
    alloc(baseOffsets,         matrix);
    alloc(m_writeCounters,     matrix);
    alloc(reinterleaveOffsets, matrix);
}

void VoxelCompressor::destroy() {
    auto freePtr = [](CUdeviceptr& p) { if (p) { cuMemFree(p); p = 0; } };

    freePtr(originalGrid);       freePtr(decodedGrid);
    freePtr(topologyMasks);      freePtr(packedValues);
    freePtr(cleanTopologyMasks); freePtr(cleanPackedValues);
    freePtr(m_visitedGrid);      freePtr(m_debugLayerGrid);
    freePtr(seedCoords);         freePtr(cleanSeedCoords);
    freePtr(m_cQ);               freePtr(m_nQ);
    freePtr(m_cPQ);              freePtr(m_nPQ);
    freePtr(m_layerChildCounts); freePtr(m_layerLocalOffsets);
    freePtr(m_packedMetadata);   freePtr(instanceBuffer);
    freePtr(counters);           freePtr(m_layerTotalSum);
    freePtr(m_groupSums);        freePtr(m_indirectArgs);
    freePtr(chunkLayerCounts);   freePtr(baseOffsets);
    freePtr(m_writeCounters);    freePtr(reinterleaveOffsets);
    m_module = nullptr;
}

// ---------------------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------------------

void VoxelCompressor::dispatch1D(CUfunction f, uint32_t count, void** args, uint32_t groupSize) {
    if (!count) return;
    uint32_t groups = (count + groupSize - 1u) / groupSize;
    cuLaunchKernel(f, groups, 1, 1, groupSize, 1, 1, 0, m_stream, args, nullptr);
}

bool VoxelCompressor::readCountersForDispatch(uint32_t& qSize, uint32_t& groups64, uint32_t& groups1024) {
    cuStreamSynchronize(m_stream);
    uint32_t cnt[8];
    cuMemcpyDtoH(cnt, counters, 8 * sizeof(uint32_t));
    qSize     = cnt[0];
    groups1024 = cnt[6];
    if (qSize == 0) return false;
    groups64 = (qSize + 63u) / 64u;
    return true;
}

// ---------------------------------------------------------------------------
// BFS kernel launchers
// ---------------------------------------------------------------------------

void VoxelCompressor::launchSetupArgs(
    CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ)
{
    (void)cQ; (void)nQ; (void)cPQ; (void)nPQ;
    void* args[] = { &counters, &m_indirectArgs };
    cuLaunchKernel(m_kSetupIndirectArgs, 1, 1, 1, 1, 1, 1, 0, m_stream, args, nullptr);
}

void VoxelCompressor::launchScanLocal(
    uint32_t groups1024,
    CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ)
{
    (void)cQ; (void)nQ; (void)cPQ; (void)nPQ;
    void* args[] = { &m_layerLocalOffsets, &m_groupSums, &m_layerChildCounts, &counters };
    cuLaunchKernel(m_kScanLocal, groups1024, 1, 1, 1024, 1, 1, 0, m_stream, args, nullptr);
}

void VoxelCompressor::launchScanGlobal(
    CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ)
{
    void* args[] = { &m_groupSums, &m_layerTotalSum, &nQ, &nPQ, &counters };
    cuLaunchKernel(m_kScanGlobal, 1, 1, 1, 1, 1, 1, 0, m_stream, args, nullptr);
}

void VoxelCompressor::launchEncodePass1(
    uint32_t groups64,
    CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ,
    uint32_t layerIdx)
{
    (void)nQ; (void)nPQ;
    int enableDebug = 0;
    void* args[] = {
        &topologyMasks, &m_layerChildCounts, &chunkLayerCounts,
        &cQ, &cPQ, &m_visitedGrid, &counters, &layerIdx
    };
    cuLaunchKernel(m_kEncodePass1, groups64, 1, 1, 64, 1, 1, 0, m_stream, args, nullptr);
}

void VoxelCompressor::launchEncodePass3(
    uint32_t groups64,
    CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ,
    uint32_t layerIdx)
{
    int enableDebug = 0;
    void* args[] = {
        &topologyMasks, &m_layerLocalOffsets, &m_groupSums,
        &originalGrid, &cQ, &cPQ,
        &nQ, &nPQ,
        &packedValues, &m_packedMetadata,
        &m_visitedGrid, &m_debugLayerGrid,
        &counters, &layerIdx, &enableDebug
    };
    cuLaunchKernel(m_kEncodePass3, groups64, 1, 1, 64, 1, 1, 0, m_stream, args, nullptr);
}

void VoxelCompressor::launchDecodePass1(
    uint32_t groups64,
    CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ)
{
    (void)nQ; (void)nPQ;
    void* args[] = { &m_layerChildCounts, &cQ, &cPQ, &topologyMasks, &counters };
    cuLaunchKernel(m_kDecodePass1, groups64, 1, 1, 64, 1, 1, 0, m_stream, args, nullptr);
}

void VoxelCompressor::launchDecodePass3(
    uint32_t groups64,
    CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ,
    uint32_t layerIdx)
{
    void* args[] = {
        &decodedGrid, &nQ, &nPQ, &instanceBuffer,
        &cQ, &cPQ,
        &topologyMasks, &packedValues,
        &m_layerLocalOffsets, &m_groupSums,
        &counters, &layerIdx
    };
    cuLaunchKernel(m_kDecodePass3, groups64, 1, 1, 64, 1, 1, 0, m_stream, args, nullptr);
}

// ---------------------------------------------------------------------------
// ENCODE
// ---------------------------------------------------------------------------

void VoxelCompressor::encode() {
    // Обнуляем счётчики на CPU
    uint32_t zeroCnt[8] = {};
    cuMemcpyHtoD(counters, zeroCnt, 8 * sizeof(uint32_t));

    // --- Clear encoder buffers ---
    {
        int enableDebug = 0;
        void* args[] = {
            &topologyMasks, &packedValues, &m_layerChildCounts,
            &m_visitedGrid, &originalGrid, &m_debugLayerGrid, &enableDebug
        };
        dispatch1D(m_kClearEncoder, m_safePaddedVol, args);
    }

    // --- Clear shadow buffers ---
    {
        void* args[] = {
            &chunkLayerCounts, &m_writeCounters, &m_packedMetadata,
            &cleanTopologyMasks, &cleanPackedValues, &cleanSeedCoords
        };
        uint32_t shadowCount = (m_safePaddedVol > VC_MATRIX_SIZE) ? m_safePaddedVol : VC_MATRIX_SIZE;
        dispatch1D(m_kClearShadow, shadowCount, args);
    }

    // --- SetInitCounters ---
    {
        void* args[] = { &counters };
        cuLaunchKernel(m_kSetInitCounters, 1, 1, 1, 1, 1, 1, 0, m_stream, args, nullptr);
    }

    uint32_t numChunks = m_totalVol / VC_CHUNK_VOL;

    // --- Init_Pass1_Faces: находим корни компонент на гранях ---
    {
        void* args[] = { &m_layerChildCounts, &m_visitedGrid };
        cuLaunchKernel(m_kInitPass1Faces, 6 * numChunks, 1, 1, 1024, 1, 1, 0, m_stream, args, nullptr);
    }

    // --- Scan (prefix sum) по TotalVol элементам ---
    {
        uint32_t scanGroups = (m_totalVol + 1023u) / 1024u;
        // Устанавливаем Counters[0] = TotalVol, [6] = scanGroups вручную
        // (SetInitCounters уже это сделал)
        CUdeviceptr dummy1 = m_cQ, dummy2 = m_nQ, dummy3 = m_cPQ, dummy4 = m_nPQ;
        launchScanLocal(scanGroups, dummy1, dummy2, dummy3, dummy4);
        launchScanGlobal(dummy1, dummy2, dummy3, dummy4);
    }

    // --- Init_Pass3_EmitFaces: записываем сиды в очереди ---
    {
        void* args[] = {
            &m_layerChildCounts, &m_layerLocalOffsets, &m_groupSums,
            &originalGrid, &m_visitedGrid,
            &m_nQ, &m_nPQ,
            &seedCoords, &m_packedMetadata, &packedValues,
            &chunkLayerCounts, &counters
        };
        cuLaunchKernel(m_kInitPass3EmitFaces, 6 * numChunks, 1, 1, 1024, 1, 1, 0, m_stream, args, nullptr);
    }

    // --- SaveSeedCount ---
    {
        void* args[] = { &counters };
        cuLaunchKernel(m_kSaveSeedCount, 1, 1, 1, 1, 1, 1, 0, m_stream, args, nullptr);
    }

    // ---------------------------------------------------------------------------
    // BFS encode loop
    // ---------------------------------------------------------------------------
    CUdeviceptr cQ = m_cQ, nQ = m_nQ, cPQ = m_cPQ, nPQ = m_nPQ;

    for (uint32_t i = 0; i < VC_MAX_WAVE_LAYERS; i++) {
        // Swap queues: next → current
        CUdeviceptr tmp;
        tmp = cQ;  cQ  = nQ;  nQ  = tmp;
        tmp = cPQ; cPQ = nPQ; nPQ = tmp;

        launchSetupArgs(cQ, nQ, cPQ, nPQ);

        uint32_t qSize, groups64, groups1024;
        if (!readCountersForDispatch(qSize, groups64, groups1024)) break;

        launchEncodePass1(groups64,   cQ, nQ, cPQ, nPQ, i);
        launchScanLocal(groups1024,   cQ, nQ, cPQ, nPQ);
        launchScanGlobal(cQ, nQ, cPQ, nPQ);
        launchEncodePass3(groups64,   cQ, nQ, cPQ, nPQ, i);
    }

    m_cQ = cQ; m_nQ = nQ; m_cPQ = cPQ; m_nPQ = nPQ;

    // ---------------------------------------------------------------------------
    // Deinterleave
    // ---------------------------------------------------------------------------
    {
        void* args[] = { &chunkLayerCounts, &baseOffsets, &counters };
        cuLaunchKernel(m_kCalcOffsets, 1, 1, 1, 1, 1, 1, 0, m_stream, args, nullptr);
    }
    {
        void* args[] = {
            &m_packedMetadata, &baseOffsets, &m_writeCounters,
            &topologyMasks, &packedValues,
            &cleanTopologyMasks, &cleanPackedValues, &cleanSeedCoords,
            &counters
        };
        dispatch1D(m_kDeinterleave, m_safePaddedVol, args);
    }

    cuStreamSynchronize(m_stream);

    uint32_t cnt[8];
    cuMemcpyDtoH(cnt, counters, 8 * sizeof(uint32_t));
    m_totalEncodedVoxels = cnt[2];

    // ---------------------------------------------------------------------------
    // Codec inject (опционально)
    // ---------------------------------------------------------------------------
    if (codec) {
        uint32_t totalClean  = cnt[7];
        uint32_t deltaBlocks = (totalClean + 31u) / 32u;
        codec->inject(m_stream, cleanPackedValues, cleanTopologyMasks, counters, deltaBlocks);
        cuStreamSynchronize(m_stream);
    }
}

// ---------------------------------------------------------------------------
// DECODE
// ---------------------------------------------------------------------------

void VoxelCompressor::prepareDecoderVinaigrette() {
    // Очищаем encoder-буферы
    {
        int enableDebug = 0;
        void* args[] = {
            &topologyMasks, &packedValues, &m_layerChildCounts,
            &m_visitedGrid, &originalGrid, &m_debugLayerGrid, &enableDebug
        };
        dispatch1D(m_kClearEncoder, m_safePaddedVol, args);
    }

    // CalculateReinterleaveOffsets
    {
        void* args[] = { &chunkLayerCounts, &reinterleaveOffsets, &counters };
        cuLaunchKernel(m_kCalcReinterleaveOffsets, 1, 1, 1, 1, 1, 1, 0, m_stream, args, nullptr);
    }

    // SymmetricInterleaveData: (256 * 150, 1, 1) групп по 64 потока
    {
        void* args[] = {
            &chunkLayerCounts, &baseOffsets, &reinterleaveOffsets,
            &cleanTopologyMasks, &cleanPackedValues, &cleanSeedCoords,
            &topologyMasks, &packedValues, &seedCoords
        };
        cuLaunchKernel(m_kSymmetricInterleave, VC_MATRIX_SIZE, 1, 1, 64, 1, 1, 0, m_stream, args, nullptr);
    }
}

void VoxelCompressor::decodeInit() {
    // 1. Codec: распаковка clean-данных
    if (codec) {
        cuStreamSynchronize(m_stream);
        uint32_t cnt[8];
        cuMemcpyDtoH(cnt, counters, 8 * sizeof(uint32_t));
        uint32_t totalClean  = cnt[7];
        uint32_t deltaBlocks = (totalClean + 31u) / 32u;
        codec->extractToRaw(m_stream, cleanPackedValues, cleanTopologyMasks, counters, deltaBlocks);
    }

    // 2. Собираем vinaigrette из clean-данных
    prepareDecoderVinaigrette();

    // 3. Читаем seedCount и totalEncodedVoxels
    cuStreamSynchronize(m_stream);
    uint32_t cnt[8];
    cuMemcpyDtoH(cnt, counters, 8 * sizeof(uint32_t));
    m_totalEncodedVoxels = cnt[2];
    uint32_t seedCount   = cnt[3];

    // 4. Сбрасываем счётчики
    uint32_t initCnt[8] = { 0, seedCount, seedCount, seedCount, 0, 0, 0, 0 };
    cuMemcpyHtoD(counters, initCnt, 8 * sizeof(uint32_t));

    // 5. Очищаем decodedGrid
    {
        int enableDebug = 0;
        void* args[] = { &decodedGrid, &m_debugLayerGrid, &enableDebug };
        dispatch1D(m_kClearDecodedGrid, m_safePaddedVol, args);
    }

    // 6. InitDecoder: записываем seed-воксели
    {
        void* args[] = {
            &decodedGrid, &m_nQ, &m_nPQ, &instanceBuffer,
            &seedCoords, &packedValues, &counters
        };
        dispatch1D(m_kInitDecoder, seedCount, args);
    }

    cuStreamSynchronize(m_stream);
    m_currentDecodeLayer = 0;
}

bool VoxelCompressor::decodeStep() {
    cuStreamSynchronize(m_stream);
    uint32_t cnt[8];
    cuMemcpyDtoH(cnt, counters, 8 * sizeof(uint32_t));
    if (cnt[1] == 0) return true; // очередь пуста — декодирование завершено

    // Swap
    CUdeviceptr tmp;
    tmp = m_cQ;  m_cQ  = m_nQ;  m_nQ  = tmp;
    tmp = m_cPQ; m_cPQ = m_nPQ; m_nPQ = tmp;

    launchSetupArgs(m_cQ, m_nQ, m_cPQ, m_nPQ);

    uint32_t qSize, groups64, groups1024;
    if (!readCountersForDispatch(qSize, groups64, groups1024)) return true;

    uint32_t layerIdx = (uint32_t)m_currentDecodeLayer;
    launchDecodePass1(groups64,  m_cQ, m_nQ, m_cPQ, m_nPQ);
    launchScanLocal(groups1024,  m_cQ, m_nQ, m_cPQ, m_nPQ);
    launchScanGlobal(m_cQ, m_nQ, m_cPQ, m_nPQ);
    launchDecodePass3(groups64,  m_cQ, m_nQ, m_cPQ, m_nPQ, layerIdx);

    m_currentDecodeLayer++;
    return false;
}

void VoxelCompressor::decode() {
    decodeInit();

    for (uint32_t i = 0; i < VC_MAX_WAVE_LAYERS; i++) {
        CUdeviceptr tmp;
        tmp = m_cQ;  m_cQ  = m_nQ;  m_nQ  = tmp;
        tmp = m_cPQ; m_cPQ = m_nPQ; m_nPQ = tmp;

        launchSetupArgs(m_cQ, m_nQ, m_cPQ, m_nPQ);

        uint32_t qSize, groups64, groups1024;
        if (!readCountersForDispatch(qSize, groups64, groups1024)) break;

        launchDecodePass1(groups64,  m_cQ, m_nQ, m_cPQ, m_nPQ);
        launchScanLocal(groups1024,  m_cQ, m_nQ, m_cPQ, m_nPQ);
        launchScanGlobal(m_cQ, m_nQ, m_cPQ, m_nPQ);
        launchDecodePass3(groups64,  m_cQ, m_nQ, m_cPQ, m_nPQ, i);
    }
    cuStreamSynchronize(m_stream);
}

// ---------------------------------------------------------------------------
// VERIFY
// ---------------------------------------------------------------------------

int VoxelCompressor::verify() {
    // Обнуляем Counters[4]
    uint32_t zero = 0;
    CUdeviceptr cnt4 = counters + 4 * sizeof(uint32_t);
    cuMemcpyHtoD(cnt4, &zero, sizeof(uint32_t));

    {
        void* args[] = { &originalGrid, &decodedGrid, &counters };
        dispatch1D(m_kVerify, m_totalVol, args);
    }
    cuStreamSynchronize(m_stream);

    uint32_t cnt[8];
    cuMemcpyDtoH(cnt, counters, 8 * sizeof(uint32_t));
    return (int)cnt[4];
}

} // namespace compute::svo
