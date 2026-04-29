#include <gtest/gtest.h>
#include "compute/cudaManager.h"
#include "compute/cuda/voxelEncoder.h"
#include "cpu_voxel_encoder.h" // Убедись, что тут лежит НОВАЯ SWAR-версия с сидами!
#include "core/logger.h"
#include <vector>
#include <random>

class VoxelCompressionTest : public ::testing::Test {
protected:
    CudaManager* cuda;
    compute::VoxelEncoder* gpuEncoder;

    void SetUp() override {
        cuda = new CudaManager();
        ASSERT_TRUE(cuda->initialize());
        gpuEncoder = new compute::VoxelEncoder();
        ASSERT_TRUE(gpuEncoder->initialize(cuda, 10)); // Max batch size 10
    }

    void TearDown() override {
        gpuEncoder->destroy();
        delete gpuEncoder;
        cuda->destroy();
        delete cuda;
    }

    // Генерируем сферу внутри чанка + возвращаем 1D индексы сидов
    void generateTestChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
        densities.assign(32768, 0);
        int centerX = 16, centerY = 16, centerZ = 16;
        float radius = 12.0f;

        for (int z = 0; z < 32; ++z) {
            for (int y = 0; y < 32; ++y) {
                for (int x = 0; x < 32; ++x) {
                    float dist = std::sqrt(std::pow(x - centerX, 2) + std::pow(y - centerY, 2) + std::pow(z - centerZ, 2));
                    int idx = x + y * 32 + z * 1024;
                    
                    // Основная сфера
                    if (dist <= radius) densities[idx] = 255;
                    
                    // "Летающий остров" 
                    if (x >= 2 && x <= 4 && y >= 2 && y <= 4 && z >= 2 && z <= 4) densities[idx] = 128;
                }
            }
        }
        
        // Для теста жестко зададим два сида: 
        // 1. В центре сферы (она сплошная, волна пойдет изнутри)
        // 2. Внутри летающего острова
        int seed1 = 16 + 16 * 32 + 16 * 1024; // Центр сферы
        int seed2 = 3 + 3 * 32 + 3 * 1024;    // Центр островка
        
        // Обязательно убеждаемся, что в точках сидов есть порода
        densities[seed1] = 255;
        densities[seed2] = 128;

        out_seeds.push_back(static_cast<uint16_t>(seed1));
        out_seeds.push_back(static_cast<uint16_t>(seed2));
    }
};

TEST_F(VoxelCompressionTest, CompareGpuAndCpuOutputs) {
    const uint32_t CHUNK_COUNT = 2;
    std::vector<uint8_t> h_densities(CHUNK_COUNT * 32768);
    std::vector<std::vector<uint16_t>> all_seeds(CHUNK_COUNT);
    
    // Генерируем данные для Чанка 0
    std::vector<uint8_t> singleChunk0;
    generateTestChunk(singleChunk0, all_seeds[0]);
    std::copy(singleChunk0.begin(), singleChunk0.end(), h_densities.begin());

    // Генерируем данные для Чанка 1 (такие же)
    std::vector<uint8_t> singleChunk1;
    generateTestChunk(singleChunk1, all_seeds[1]);
    std::copy(singleChunk1.begin(), singleChunk1.end(), h_densities.begin() + 32768);

    // --- CPU Сжатие ---
    std::vector<uint8_t> cpuBitstream;
    // Вызываем обновленный метод, который принимает all_seeds
    compute::cpu::CpuVoxelEncoder::compressBatch(h_densities, all_seeds, CHUNK_COUNT, cpuBitstream);

    // --- GPU Сжатие ---
    CUdeviceptr d_densities;
    cuMemAlloc(&d_densities, h_densities.size());
    cuMemcpyHtoD(d_densities, h_densities.data(), h_densities.size());

    // Вызываем новую функцию для тестов
    gpuEncoder->compressBatchForTest(d_densities, all_seeds, CHUNK_COUNT, 0);
    uint32_t gpuSize = gpuEncoder->getCompressedSizeBytes();

    std::vector<uint8_t> gpuBitstream(gpuSize);
    gpuEncoder->copyBitstreamToHost(gpuBitstream.data(), gpuSize);

    // --- Валидация ---
    ASSERT_EQ(cpuBitstream.size(), gpuBitstream.size()) << "Bitstream sizes do not match!";

    compute::VoxelBitstreamHeader* cpuH = reinterpret_cast<compute::VoxelBitstreamHeader*>(cpuBitstream.data());
    compute::VoxelBitstreamHeader* gpuH = reinterpret_cast<compute::VoxelBitstreamHeader*>(gpuBitstream.data());
    
    EXPECT_EQ(cpuH->chunkCount, gpuH->chunkCount);
    EXPECT_EQ(cpuH->totalSizeBytes, gpuH->totalSizeBytes);

    // Побайтовое сравнение. 
    // Поскольку теперь и CPU и GPU используют детерминированный SWAR и Tiled-развертку, 
    // массивы обязаны совпасть бит в бит!
    for (size_t i = 0; i < cpuBitstream.size(); ++i) {
        ASSERT_EQ(cpuBitstream[i], gpuBitstream[i]) << "Mismatch at byte offset " << i;
    }

    cuMemFree(d_densities);
}