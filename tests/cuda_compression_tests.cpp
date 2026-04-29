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
                    int idx = z + x * 32 + y * 1024;
                    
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
        int seed1 = 16 + 16 * 32 + 16 * 1024; // (z=16, x=16, y=16)
		int seed2 = 3 + 3 * 32 + 3 * 1024;    // (z=3, x=3, y=3)
        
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

// Хелпер для генерации 2D ландшафта минимальной толщины (Strict 6-Connected Manifold)
void generateHeightmapChunk(int offsetX, int offsetY, std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    int seedZ = -1;

    // Лямбда для вычисления высоты
    auto getHeight = [&](int px, int py) -> int {
        float gx = offsetX * 32.0f + px;
        float gy = offsetY * 32.0f + py;

        float h = std::sin(gx * 0.1f) * 4.0f + 
                  std::cos(gy * 0.1f) * 4.0f + 
                  std::sin((gx + gy) * 0.05f) * 3.0f + 
                  16.0f;

        // Оставляем зазор от пола и потолка чанка
        return std::clamp(static_cast<int>(h), 1, 30);
    };

    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            int z_curr = getHeight(x, y);
            
            // Ищем минимальную высоту только среди 4-х (прямых) соседей
            int z_min = z_curr;
            z_min = std::min(z_min, getHeight(x - 1, y));
            z_min = std::min(z_min, getHeight(x + 1, y));
            z_min = std::min(z_min, getHeight(x, y - 1));
            z_min = std::min(z_min, getHeight(x, y + 1));

            // Строим колонку ровно от z_min до z_curr!
            // На ровных участках это будет ровно 1 воксель.
            for (int z = z_min; z <= z_curr; ++z) {
                int idx = z + x * 32 + y * 1024;
                
                if (z == z_curr) {
                    densities[idx] = 200; // Поверхность
                } else {
                    densities[idx] = 250; // Вертикальная "стена" сшивки
                }
            }

            // Гарантированный корень топологии
            if (x == 16 && y == 16) {
                seedZ = z_curr;
            }
        }
    }

    int seedIdx = seedZ + 16 * 32 + 16 * 1024;
    out_seeds.push_back(static_cast<uint16_t>(seedIdx));
}


// ===========================================================================
// ТЕСТ: КОМПРЕССИЯ ЛАНДШАФТА (HEIGHTMAP)
// ===========================================================================
TEST_F(VoxelCompressionTest, HeightmapCompressionRatio) {
    const uint32_t CHUNKS_X = 2;
    const uint32_t CHUNKS_Y = 2;
    const uint32_t CHUNK_COUNT = CHUNKS_X * CHUNKS_Y;
    
    std::vector<uint8_t> h_densities(CHUNK_COUNT * 32768);
    std::vector<std::vector<uint16_t>> all_seeds(CHUNK_COUNT);
    
    // Генерируем бесшовный ландшафт 2x2 чанка
    uint32_t currentChunk = 0;
    for (uint32_t cy = 0; cy < CHUNKS_Y; ++cy) {
        for (uint32_t cx = 0; cx < CHUNKS_X; ++cx) {
            std::vector<uint8_t> chunkDensities;
            generateHeightmapChunk(cx, cy, chunkDensities, all_seeds[currentChunk]);
            
            std::copy(chunkDensities.begin(), chunkDensities.end(), 
                      h_densities.begin() + currentChunk * 32768);
            currentChunk++;
        }
    }

    // --- CPU Эталонное Сжатие ---
    std::vector<uint8_t> cpuBitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(h_densities, all_seeds, CHUNK_COUNT, cpuBitstream);

    // --- GPU Сжатие ---
    CUdeviceptr d_densities;
    cuMemAlloc(&d_densities, h_densities.size());
    cuMemcpyHtoD(d_densities, h_densities.data(), h_densities.size());

    gpuEncoder->compressBatchForTest(d_densities, all_seeds, CHUNK_COUNT, 0);
    uint32_t gpuSize = gpuEncoder->getCompressedSizeBytes();

    std::vector<uint8_t> gpuBitstream(gpuSize);
    gpuEncoder->copyBitstreamToHost(gpuBitstream.data(), gpuSize);

    // --- ВАЛИДАЦИЯ ---
    ASSERT_EQ(cpuBitstream.size(), gpuBitstream.size()) << "Landscape bitstream sizes do not match!";
    for (size_t i = 0; i < cpuBitstream.size(); ++i) {
        ASSERT_EQ(cpuBitstream[i], gpuBitstream[i]) << "Landscape mismatch at byte offset " << i;
    }

    // --- ВЫВОД МЕТРИК КОМПРЕССИИ ---
    size_t rawSize = h_densities.size();
    size_t compressedSize = gpuSize;
    float ratio = static_cast<float>(rawSize) / compressedSize;
    
    // Считаем активные воксели, чтобы показать эффективность относительно Октодеревьев
    size_t activeVoxels = 0;
    for(auto d : h_densities) { if (d > 0) activeVoxels++; }

    std::cout << "\n==================================================\n";
    std::cout << "[ METRICS  ] HEIGHTMAP TERRAIN COMPRESSION (" << CHUNKS_X * 32 << "x" << CHUNKS_Y * 32 << ")\n";
    std::cout << "==================================================\n";
    std::cout << "Raw Volume Size:      " << rawSize / 1024.0f << " KB\n";
    std::cout << "Active Voxels:        " << activeVoxels << " voxels\n";
    std::cout << "Compressed Size:      " << compressedSize / 1024.0f << " KB\n";
    std::cout << "--------------------------------------------------\n";
    std::cout << "Compression Ratio:    " << ratio << "x\n";
    std::cout << "Bytes per Voxel:      " << static_cast<float>(compressedSize) / activeVoxels << " bytes\n";
    std::cout << "==================================================\n\n";

    cuMemFree(d_densities);
}