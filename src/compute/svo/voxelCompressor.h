#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/voxelCompressContracts.h"
#include "compute/svo/iVoxelPayloadCodec.h"
#include <cuda.h>
#include <cstdint>

namespace compute::svo {

// Менеджер BFS-компрессора/декомпрессора вокселей.
// Порт VoxelBlockCompressor.cs (Unity).
//
// Порядок работы (encode):
//   1. Записать данные в originalGrid (cuMemcpyHtoD или DX12 interop)
//   2. Вызвать encode()
//   3. Опционально: codec->inject() вызывается внутри encode()
//
// Порядок работы (decode):
//   1. Если используется codec — убедиться что payloadData заполнен
//   2. Вызвать decode() (или decodeInit() + цикл decodeStep())
//   3. Результат в decodedGrid
class VoxelCompressor {
public:
    struct Options {
        uint32_t chunkSize      = 32;
        uint32_t gridX          = 16;
        uint32_t gridZ          = 16;
        uint32_t solidThreshold = 0;
    };

    bool initialize(CudaManager* cuda, const Options& opts);
    void destroy();

    // Полный encode: BFS по всем MAX_WAVE_LAYERS + deinterleave + codec inject
    void encode();

    // Полный decode: codec extract + vinaigrette + BFS по всем слоям
    void decode();

    // Пошаговый decode (для инкрементального обновления):
    void decodeInit();   // подготовка буферов, запуск InitDecoder
    bool decodeStep();   // одна BFS-волна; возвращает true если всё декодировано

    // Пересборка interleaved-буферов из clean данных (используется в decodeInit)
    void prepareDecoderVinaigrette();

    // Сравнение originalGrid и decodedGrid; возвращает число несовпадений (0 = OK)
    int verify();

    uint32_t totalEncodedVoxels() const { return m_totalEncodedVoxels; }

    // Внешний кодек (не владеет объектом — caller отвечает за lifetime)
    IVoxelPayloadCodec* codec = nullptr;

    // ---------------------------------------------------------------------------
    // Публичные GPU-буферы (uint32_t[], упаковка 4 вокселя в uint32)
    // ---------------------------------------------------------------------------
    CUdeviceptr originalGrid       = 0; // packedVolSize uint32 — входные данные
    CUdeviceptr decodedGrid        = 0; // packedVolSize uint32 — результат декода
    CUdeviceptr seedCoords         = 0; // safePaddedVol uint32
    CUdeviceptr topologyMasks      = 0; // packedVolSize uint32 — vinaigrette топология
    CUdeviceptr packedValues       = 0; // packedVolSize uint32 — vinaigrette значения
    CUdeviceptr instanceBuffer     = 0; // safePaddedVol * sizeof(VcInstanceData)
    CUdeviceptr counters           = 0; // 8 uint32 [0..7]

    CUdeviceptr cleanTopologyMasks = 0; // packedVolSize uint32 — deinterleaved
    CUdeviceptr cleanPackedValues  = 0; // packedVolSize uint32
    CUdeviceptr cleanSeedCoords    = 0; // safePaddedVol uint32
    CUdeviceptr chunkLayerCounts   = 0; // VC_MATRIX_SIZE uint32
    CUdeviceptr baseOffsets        = 0; // VC_MATRIX_SIZE uint32
    CUdeviceptr reinterleaveOffsets = 0; // VC_MATRIX_SIZE uint32

private:
    // ---- Вспомогательные приватные буферы ----
    CUdeviceptr m_visitedGrid      = 0;
    CUdeviceptr m_debugLayerGrid   = 0;
    CUdeviceptr m_cQ               = 0; // current ping-pong queue
    CUdeviceptr m_nQ               = 0; // next queue
    CUdeviceptr m_cPQ              = 0; // current packed queue
    CUdeviceptr m_nPQ              = 0; // next packed queue
    CUdeviceptr m_layerChildCounts = 0;
    CUdeviceptr m_layerLocalOffsets= 0;
    CUdeviceptr m_layerTotalSum    = 0;
    CUdeviceptr m_groupSums        = 0;
    CUdeviceptr m_indirectArgs     = 0; // 12 uint32, scratch (не используется для dispatch)
    CUdeviceptr m_writeCounters    = 0;
    CUdeviceptr m_packedMetadata   = 0;

    // ---- CUDA модуль / ядра ----
    CUmodule m_module = nullptr;

    CUfunction m_kClearEncoder          = nullptr;
    CUfunction m_kClearShadow           = nullptr;
    CUfunction m_kSetInitCounters       = nullptr;
    CUfunction m_kSetupIndirectArgs     = nullptr;
    CUfunction m_kSetupCleanPayloadArgs = nullptr;
    CUfunction m_kUpdateDrawArgs        = nullptr;
    CUfunction m_kInitPass1Faces        = nullptr;
    CUfunction m_kScanLocal             = nullptr;
    CUfunction m_kScanGlobal            = nullptr;
    CUfunction m_kInitPass3EmitFaces    = nullptr;
    CUfunction m_kSaveSeedCount         = nullptr;
    CUfunction m_kEncodePass1           = nullptr;
    CUfunction m_kEncodePass3           = nullptr;
    CUfunction m_kClearDecodedGrid      = nullptr;
    CUfunction m_kInitDecoder           = nullptr;
    CUfunction m_kDecodePass1           = nullptr;
    CUfunction m_kDecodePass3           = nullptr;
    CUfunction m_kVerify                = nullptr;
    CUfunction m_kCalcOffsets           = nullptr;
    CUfunction m_kDeinterleave          = nullptr;
    CUfunction m_kCalcReinterleaveOffsets = nullptr;
    CUfunction m_kSymmetricInterleave   = nullptr;

    // ---- Параметры ----
    CudaManager* m_cuda        = nullptr;
    CUstream     m_stream      = nullptr;
    uint32_t     m_totalVol    = 0;
    uint32_t     m_safePaddedVol = 0;
    uint32_t     m_packedVolSize = 0;
    uint32_t     m_gridX       = 0;
    uint32_t     m_gridZ       = 0;
    uint32_t     m_solidThreshold = 0;
    uint32_t     m_totalEncodedVoxels = 0;
    int          m_currentDecodeLayer = 0;

    // ---- Внутренние методы ----
    bool loadKernels();
    void uploadConstants();
    void allocBuffers();

    void dispatch1D(CUfunction f, uint32_t count, void** args, uint32_t groupSize = 64);

    // BFS helpers — выдают dispatch по CPU-счётчикам
    void launchSetupArgs(CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ);
    void launchScanLocal(uint32_t groups1024, CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ);
    void launchScanGlobal(CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ);
    void launchEncodePass1(uint32_t groups64, CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ, uint32_t layerIdx);
    void launchEncodePass3(uint32_t groups64, CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ, uint32_t layerIdx);
    void launchDecodePass1(uint32_t groups64, CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ);
    void launchDecodePass3(uint32_t groups64, CUdeviceptr cQ, CUdeviceptr nQ, CUdeviceptr cPQ, CUdeviceptr nPQ, uint32_t layerIdx);

    // Читает Counters[0] и Counters[6] с GPU; возвращает false если qSize==0 (BFS завершён)
    bool readCountersForDispatch(uint32_t& qSize, uint32_t& groups64, uint32_t& groups1024);
};

} // namespace compute::svo
