#include <gtest/gtest.h>
#include "compute/cudaManager.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cuda/voxelDecoder.h"
#include "cpu_voxel_encoder.h"
#include "cpu_voxel_decoder.h"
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
    gpuEncoder->uploadDensitiesAsync(d_densities, h_densities.data(), h_densities.size());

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
    CUDA_CHECK(cuMemAlloc(&d_densities, h_densities.size()));
    gpuEncoder->uploadDensitiesAsync(d_densities, h_densities.data(), h_densities.size());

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

// ===========================================================================
// БЕНЧМАРК: MEGA STRESS TEST (134 Миллиона вокселей)
// ===========================================================================
TEST_F(VoxelCompressionTest, MegaStressBenchmark) {
    const uint32_t CHUNKS_X = 64; // 2048 вокселей в ширину
    const uint32_t CHUNKS_Y = 64; // 2048 вокселей в длину
    const uint32_t CHUNK_COUNT = CHUNKS_X * CHUNKS_Y; // 4096 чанков
    const size_t TOTAL_VOXELS = CHUNK_COUNT * 32768ull;
    const size_t RAW_SIZE_MB = TOTAL_VOXELS / (1024 * 1024);

    // Переинициализируем энкодер для гигантского батча
    gpuEncoder->destroy();
    ASSERT_TRUE(gpuEncoder->initialize(cuda, CHUNK_COUNT));

    std::vector<uint8_t> h_densities(TOTAL_VOXELS, 0);
    std::vector<std::vector<uint16_t>> all_seeds(CHUNK_COUNT);

    std::cout << "\n[INFO] Generating seamless landscape (" << CHUNKS_X << "x" << CHUNKS_Y 
              << " chunks, " << RAW_SIZE_MB << " MB raw data)..." << std::endl;

    size_t totalActiveVoxels = 0;
    uint32_t currentChunk = 0;
    
    for (uint32_t cy = 0; cy < CHUNKS_Y; ++cy) {
        for (uint32_t cx = 0; cx < CHUNKS_X; ++cx) {
            std::vector<uint8_t> chunkDensities;
            generateHeightmapChunk(cx, cy, chunkDensities, all_seeds[currentChunk]);
            
            // Подсчет активных вокселей для статистики
            for(auto d : chunkDensities) { if (d > 0) totalActiveVoxels++; }

            std::copy(chunkDensities.begin(), chunkDensities.end(), 
                      h_densities.begin() + currentChunk * 32768);
            currentChunk++;
        }
    }

    std::cout << "[INFO] Uploading to GPU..." << std::endl;
    CUdeviceptr d_densities;
    CUDA_CHECK(cuMemAlloc(&d_densities, TOTAL_VOXELS));
    gpuEncoder->uploadDensitiesAsync(d_densities, h_densities.data(), h_densities.size());

    // Загружаем метаданные на GPU до начала таймера!
    gpuEncoder->uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);

    // --- ПРОГРЕВ (Warmup) ---
    // Прогреваем кэши инструкций и пайплайн
    gpuEncoder->executeKernelsForTest(d_densities, CHUNK_COUNT, 0);
    cuStreamSynchronize(cuda->getMainStream()); 

    // --- ЧИСТЫЙ БЕНЧМАРК MEGA-KERNEL ---
    const int ITERATIONS = 20;
    std::cout << "[INFO] Running Pure GPU Stress Test (" << ITERATIONS << " iterations)..." << std::endl;

    CUevent start, stop;
    cuEventCreate(&start, CU_EVENT_DEFAULT);
    cuEventCreate(&stop, CU_EVENT_DEFAULT);

    cuEventRecord(start, cuda->getMainStream());
    for (int i = 0; i < ITERATIONS; ++i) {
        // Запускаем ТОЛЬКО исполнение CUDA ядер
        gpuEncoder->executeKernelsForTest(d_densities, CHUNK_COUNT, 0);
    }
    cuEventRecord(stop, cuda->getMainStream());
    cuEventSynchronize(stop);

    float milliseconds = 0;
    cuEventElapsedTime(&milliseconds, start, stop);
    float avgMs = milliseconds / ITERATIONS;

    cuEventDestroy(start);
    cuEventDestroy(stop);

    // --- МЕТРИКИ ---
    uint32_t compressedSizeBytes = gpuEncoder->getCompressedSizeBytes();
    float compressedSizeMB = compressedSizeBytes / (1024.0f * 1024.0f);
    float compressionRatio = static_cast<float>(TOTAL_VOXELS) / compressedSizeBytes;
    float bytesPerVoxel = static_cast<float>(compressedSizeBytes) / totalActiveVoxels;
    
    // Пропускная способность (GB/s). Берем полный объем данных, который ядро должно прочитать
    float throughputGBs = (TOTAL_VOXELS / (1024.0f * 1024.0f * 1024.0f)) / (avgMs / 1000.0f);

    std::cout << "\n=======================================================\n";
    std::cout << "        [ GLORY BOARD: VOXEL MEGA-COMPRESSOR ]         \n";
    std::cout << "=======================================================\n";
    std::cout << " Target:           " << CHUNKS_X * 32 << " x " << CHUNKS_Y * 32 << " Voxels (" << CHUNK_COUNT << " Chunks)\n";
    std::cout << " Raw Density Size: " << RAW_SIZE_MB << " MB (" << TOTAL_VOXELS << " voxels)\n";
    std::cout << " Active Surface:   " << totalActiveVoxels << " voxels\n";
    std::cout << "-------------------------------------------------------\n";
    std::cout << " Compressed Size:  " << compressedSizeMB << " MB\n";
    std::cout << " Compression Ratio:" << compressionRatio << "x\n";
    std::cout << " Bytes per Voxel:  " << bytesPerVoxel << " bytes\n";
    std::cout << "-------------------------------------------------------\n";
    std::cout << " Avg Time per Run: " << avgMs << " ms\n";
    std::cout << " Max Frame Target: " << 1000.0f / avgMs << " FPS\n";
    std::cout << " Memory Bandwidth: " << throughputGBs << " GB/s\n";
    std::cout << "=======================================================\n\n";

    cuMemFree(d_densities);
}

// ===========================================================================
// ТЕСТ: LOSSLESS ВОССТАНОВЛЕНИЕ (Оригинал == Распаковка)
// ===========================================================================
TEST_F(VoxelCompressionTest, LosslessReconstruction) {
    const uint32_t CHUNKS_X = 2;
    const uint32_t CHUNKS_Y = 2;
    const uint32_t CHUNK_COUNT = CHUNKS_X * CHUNKS_Y;
    const size_t TOTAL_VOXELS = CHUNK_COUNT * 32768;
    
    std::vector<uint8_t> original_densities(TOTAL_VOXELS, 0);
    std::vector<std::vector<uint16_t>> all_seeds(CHUNK_COUNT);
    
    // 1. Генерируем оригинальную поверхность
    uint32_t currentChunk = 0;
    for (uint32_t cy = 0; cy < CHUNKS_Y; ++cy) {
        for (uint32_t cx = 0; cx < CHUNKS_X; ++cx) {
            std::vector<uint8_t> chunkDensities;
            generateHeightmapChunk(cx, cy, chunkDensities, all_seeds[currentChunk]);
            std::copy(chunkDensities.begin(), chunkDensities.end(), 
                      original_densities.begin() + currentChunk * 32768);
            currentChunk++;
        }
    }

    // 2. Сжимаем на GPU (Наш Мега-Кернел)
    CUdeviceptr d_densities;
    CUDA_CHECK(cuMemAlloc(&d_densities, TOTAL_VOXELS));
    gpuEncoder->uploadDensitiesAsync(d_densities, original_densities.data(), original_densities.size());

    gpuEncoder->uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);
    gpuEncoder->executeKernelsForTest(d_densities, CHUNK_COUNT, 0);
    
    uint32_t gpuSize = gpuEncoder->getCompressedSizeBytes();
    std::vector<uint8_t> compressed_bitstream(gpuSize);
    gpuEncoder->copyBitstreamToHost(compressed_bitstream.data(), gpuSize);

    // 3. Распаковываем на CPU (Наш новый Декодер)
    std::vector<uint8_t> reconstructed_densities;
    compute::cpu::CpuVoxelDecoder::decompressBatch(
        compressed_bitstream, 
        CHUNK_COUNT, 
        reconstructed_densities
    );

    // 4. ВАЛИДАЦИЯ LOSSLESS (Оригинал против Восстановленного)
    ASSERT_EQ(original_densities.size(), reconstructed_densities.size());

    size_t mismatchCount = 0;
    for (size_t i = 0; i < TOTAL_VOXELS; ++i) {
        if (original_densities[i] != reconstructed_densities[i]) {
            if (mismatchCount == 0) {
                // Логируем первую ошибку для дебага
                int c = i / 32768;
                int rem = i % 32768;
                int z = rem % 32;
                int x = (rem / 32) % 32;
                int y = rem / 1024;
                std::cout << "[ERROR] Mismatch at Chunk " << c 
                          << " (x:" << x << ", y:" << y << ", z:" << z << "). "
                          << "Expected: " << (int)original_densities[i] 
                          << ", Got: " << (int)reconstructed_densities[i] << std::endl;
            }
            mismatchCount++;
        }
    }

    EXPECT_EQ(mismatchCount, 0) << "Found " << mismatchCount << " mismatched voxels!";
    if (mismatchCount == 0) {
        std::cout << "[INFO] SUCCESS! Compression is 100% Lossless." << std::endl;
    }

    cuMemFree(d_densities);
}

// ===========================================================================
// ТЕСТ: ИЗОЛИРОВАННЫЙ GPU ДЕКОДЕР (CPU Encode -> GPU Decode)
// ===========================================================================
TEST_F(VoxelCompressionTest, GpuDecoderHeightmapReconstruction) {
    const uint32_t CHUNKS_X = 2;
    const uint32_t CHUNKS_Y = 2;
    const uint32_t CHUNK_COUNT = CHUNKS_X * CHUNKS_Y;
    const size_t TOTAL_VOXELS = CHUNK_COUNT * 32768;

    std::vector<uint8_t> original_densities(TOTAL_VOXELS, 0);
    std::vector<std::vector<uint16_t>> all_seeds(CHUNK_COUNT);

    // 1. Генерируем оригинальную поверхность (Heightmap Manifold)
    uint32_t currentChunk = 0;
    for (uint32_t cy = 0; cy < CHUNKS_Y; ++cy) {
        for (uint32_t cx = 0; cx < CHUNKS_X; ++cx) {
            std::vector<uint8_t> chunkDensities;
            generateHeightmapChunk(cx, cy, chunkDensities, all_seeds[currentChunk]);
            std::copy(chunkDensities.begin(), chunkDensities.end(), 
                      original_densities.begin() + currentChunk * 32768);
            currentChunk++;
        }
    }

    // 2. ИЗОЛЯЦИЯ: Сжимаем на CPU (Создаем 100% корректный эталонный бинарник)
    std::vector<uint8_t> bitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(original_densities, all_seeds, CHUNK_COUNT, bitstream);
    ASSERT_GT(bitstream.size(), sizeof(compute::VoxelBitstreamHeader)) << "CPU Encoder failed to generate valid bitstream!";

    // 3. РЕФЕРЕНС: Распаковываем на CPU (Для тройной проверки)
    std::vector<uint8_t> cpu_reconstructed;
    compute::cpu::CpuVoxelDecoder::decompressBatch(bitstream, CHUNK_COUNT, cpu_reconstructed);

    // 4. ТЕСТИРУЕМЫЙ КОД: Распаковываем на GPU
    compute::VoxelDecoder gpuDecoder;
    ASSERT_TRUE(gpuDecoder.initialize(cuda)) << "Failed to initialize GPU Decoder!";

    CUdeviceptr d_bitstream = 0;
    CUdeviceptr d_outDensities = 0;

    // Выделяем память и копируем эталонный бинарник на GPU
    CUDA_CHECK(cuMemAlloc(&d_bitstream, bitstream.size()));
    CUDA_CHECK(cuMemcpyHtoD(d_bitstream, bitstream.data(), bitstream.size()));

    // Выделяем память под результат (обязательно зачищаем нулями, чтобы не было мусора!)
    CUDA_CHECK(cuMemAlloc(&d_outDensities, TOTAL_VOXELS));
    CUDA_CHECK(cuMemsetD8(d_outDensities, 0, TOTAL_VOXELS)); 

    // Запускаем GPU Декодер
    gpuDecoder.decodeBatchAsync(d_bitstream, d_outDensities, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream()); // Ждем завершения ядра

    // Скачиваем результат с видеокарты
    std::vector<uint8_t> gpu_reconstructed(TOTAL_VOXELS, 0);
    CUDA_CHECK(cuMemcpyDtoH(gpu_reconstructed.data(), d_outDensities, TOTAL_VOXELS));

    // 5. ВАЛИДАЦИЯ (Оригинал vs CPU Decoder vs GPU Decoder)
    ASSERT_EQ(original_densities.size(), gpu_reconstructed.size());

    size_t cpuMismatchCount = 0;
    size_t gpuMismatchCount = 0;

    for (size_t i = 0; i < TOTAL_VOXELS; ++i) {
        if (original_densities[i] != cpu_reconstructed[i]) cpuMismatchCount++;
        
        if (original_densities[i] != gpu_reconstructed[i]) {
            if (gpuMismatchCount == 0) {
                // Логируем только первую ошибку, чтобы не засорять консоль
                int c = i / 32768;
                int rem = i % 32768;
                int z = rem % 32;
                int x = (rem / 32) % 32;
                int y = rem / 1024;
                std::cout << "[ERROR] GPU Mismatch at Chunk " << c 
                          << " (x:" << x << ", y:" << y << ", z:" << z << "). "
                          << "Expected: " << (int)original_densities[i] 
                          << ", Got: " << (int)gpu_reconstructed[i] << std::endl;
            }
            gpuMismatchCount++;
        }
    }

    EXPECT_EQ(cpuMismatchCount, 0) << "CPU Decoder failed! The reference is broken.";
    EXPECT_EQ(gpuMismatchCount, 0) << "GPU Decoder failed to match the original data!";

    if (gpuMismatchCount == 0 && cpuMismatchCount == 0) {
        std::cout << "[INFO] SUCCESS! GPU Decoder perfectly matched both the Original Data and the CPU Decoder." << std::endl;
    }

    // Очистка памяти
    cuMemFree(d_bitstream);
    cuMemFree(d_outDensities);
    gpuDecoder.destroy();
}