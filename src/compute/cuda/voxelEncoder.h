#pragma once

#include "compute/cudaManager.h"
#include <cstdint>
#include <vector>

namespace compute {

struct VoxelBitstreamHeader {
    uint32_t chunkCount;      
    uint32_t totalSizeBytes;  
    uint32_t reserved[2];     
};

struct VoxelChunkTOCEntry {
    uint32_t chunkX, chunkY, chunkZ;          
    uint32_t dataOffset;      
    uint16_t seedCount;       
    uint16_t totalElements; // payload count   
};

class VoxelEncoder {
private:
    CudaManager* m_cuda = nullptr;
    CUstream m_stream = nullptr;
    uint32_t m_maxBatchSize = 0;

    static constexpr uint32_t VOXELS_PER_CHUNK = 32768;

    // --- Буферы для Mega-Kernel ---
    CUdeviceptr d_inSeeds = 0;           // Сплющенный массив всех сидов
    CUdeviceptr d_inSeedCounts = 0;      // Количество сидов на чанк
    CUdeviceptr d_inSeedOffsets = 0;     // Глобальные смещения сидов
    
    CUdeviceptr d_outTempPayloads = 0;   // Сырые пейлоады (страйд 32768 на чанк)
    CUdeviceptr d_outPayloadCounts = 0;  // Количество пейлоадов на чанк

    // --- Буферы для компактизации ---
    CUdeviceptr d_chunkDataOffsets = 0;  // Эксклюзивный скан (seeds + payloads)
    CUdeviceptr d_scanTempBuf = 0;       // Временный буфер для CUB Scan
    CUdeviceptr d_bitstreamBuffer = 0;   // Итоговый плотный бинарник

public:
    VoxelEncoder() = default;
    ~VoxelEncoder() { destroy(); }

    bool initialize(CudaManager* cuda, uint32_t maxBatchSize);
    void destroy();

    // Разделенные методы для чистого профилирования GPU
    void uploadDensitiesAsync(CUdeviceptr d_dest, const void* h_src, size_t sizeBytes);
    void uploadDataForTest(CUdeviceptr d_inputDensities, const std::vector<std::vector<uint16_t>>& host_seeds, uint32_t chunkCount);
    void executeKernelsForTest(CUdeviceptr d_inputDensities, uint32_t chunkCount, CUdeviceptr d_chunkCoords = 0);

    // Специальная функция для Unit-тестов: принимает сиды с хоста
    void compressBatchForTest(
        CUdeviceptr d_inputDensities, 
        const std::vector<std::vector<uint16_t>>& host_seeds,
        uint32_t chunkCount, 
        CUdeviceptr d_chunkCoords = 0);

    uint32_t getCompressedSizeBytes();
    void copyBitstreamToHost(void* h_destArray, uint32_t bufferSizeBytes);
};

} // namespace compute