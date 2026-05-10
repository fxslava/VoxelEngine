#include "test_utils.h"
#include <iomanip>

using namespace test_utils;

class BenchmarkTest : public VoxelCodecTestBase {
protected:
    // Настройки для Mega Stress Test (134 миллиона вокселей)
    const uint32_t CHUNKS_X = 128;
    const uint32_t CHUNKS_Y = 128;
    const uint32_t CHUNK_COUNT = CHUNKS_X * CHUNKS_Y;
    const size_t TOTAL_VOXELS = CHUNK_COUNT * 32768ull;
    const size_t RAW_SIZE_MB = TOTAL_VOXELS / (1024 * 1024);

    std::vector<uint8_t> original_densities;
    std::vector<std::vector<uint16_t>> all_seeds;
    size_t totalActiveVoxels = 0;

    void SetUp() override {
        VoxelCodecTestBase::SetUp();

        std::cout << "\n[INFO] Generating 134M Voxel Terrain for Benchmarks..." << std::endl;
        
        original_densities.assign(TOTAL_VOXELS, 0);
        all_seeds.resize(CHUNK_COUNT);

        uint32_t currentChunk = 0;
        for (uint32_t cy = 0; cy < CHUNKS_Y; ++cy) {
            for (uint32_t cx = 0; cx < CHUNKS_X; ++cx) {
                std::vector<uint8_t> chunkDensities;
                generateHeightmapChunk(cx, cy, chunkDensities, all_seeds[currentChunk]);
                
                for(auto d : chunkDensities) { if (d > 0) totalActiveVoxels++; }

                std::copy(chunkDensities.begin(), chunkDensities.end(), 
                          original_densities.begin() + currentChunk * 32768);
                currentChunk++;
            }
        }
    }
};

// ===========================================================================
// БЕНЧМАРК: СКОРОСТЬ СЖАТИЯ (ENCODER)
// ===========================================================================
TEST_F(BenchmarkTest, EncoderStress) {
    compute::VoxelEncoder encoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));

    CUdeviceptr d_densities = allocAndCopy(original_densities);
    encoder.uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);

    // --- ПРОГРЕВ ---
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT, 0);
    cuStreamSynchronize(cuda->getMainStream()); 

    const int ITERATIONS = 20;
    CUevent start, stop;
    cuEventCreate(&start, CU_EVENT_DEFAULT);
    cuEventCreate(&stop, CU_EVENT_DEFAULT);

    // --- ЗАМЕР ---
    cuEventRecord(start, cuda->getMainStream());
    for (int i = 0; i < ITERATIONS; ++i) {
        encoder.executeKernelsForTest(d_densities, CHUNK_COUNT, 0);
    }
    cuEventRecord(stop, cuda->getMainStream());
    cuStreamSynchronize(cuda->getMainStream());

    float milliseconds = 0;
    cuEventElapsedTime(&milliseconds, start, stop);
    float avgMs = milliseconds / ITERATIONS;

    cuEventDestroy(start);
    cuEventDestroy(stop);

    uint32_t compressedSize = encoder.getCompressedSizeBytes();
    float throughputGBs = (TOTAL_VOXELS / (1024.0f * 1024.0f * 1024.0f)) / (avgMs / 1000.0f);

    std::cout << "\n=======================================================\n";
    std::cout << " [ BENCHMARK ] GPU ENCODER (COMPRESSION) \n";
    std::cout << "=======================================================\n";
    std::cout << " Data Size:        " << RAW_SIZE_MB << " MB (" << TOTAL_VOXELS << " voxels)\n";
    std::cout << " Compressed Size:  " << compressedSize / (1024.0f * 1024.0f) << " MB\n";
    std::cout << " Compression Ratio:" << static_cast<float>(TOTAL_VOXELS) / compressedSize << "x\n";
    std::cout << " Avg Time per Run: " << avgMs << " ms\n";
    std::cout << " Memory Bandwidth: " << throughputGBs << " GB/s\n";
    std::cout << "=======================================================\n\n";

    cuMemFree(d_densities);
}

// ===========================================================================
// БЕНЧМАРК: СКОРОСТЬ РАСПАКОВКИ (DECODER)
// ===========================================================================
TEST_F(BenchmarkTest, DecoderStress) {
    // 1. Подготавливаем бинарник с помощью энкодера
    compute::VoxelEncoder encoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    CUdeviceptr d_densities = allocAndCopy(original_densities);
    encoder.uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT, 0);

    CUdeviceptr d_bitstream = encoder.getBitstreamBufferPtr();
    
    // 2. Инициализируем декодер
    compute::VoxelDecoder decoder;
    ASSERT_TRUE(decoder.initialize(cuda));

    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);
    cuMemsetD8(d_out, 0, TOTAL_VOXELS);

    // --- ПРОГРЕВ ---
    decoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    const int ITERATIONS = 50; // Декодер очень быстрый, можно больше итераций
    CUevent start, stop;
    cuEventCreate(&start, CU_EVENT_DEFAULT);
    cuEventCreate(&stop, CU_EVENT_DEFAULT);

    // --- ЗАМЕР ---
    cuEventRecord(start, cuda->getMainStream());
    for (int i = 0; i < ITERATIONS; ++i) {
        // Мы не делаем memset внутри цикла замеров, так как в реальном движке 
        // очистка памяти часто делается асинхронно или используется Ring Buffer.
        // Здесь мы тестируем чистую скорость математики/записи декодера.
        decoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    }
    cuEventRecord(stop, cuda->getMainStream());
    cuStreamSynchronize(cuda->getMainStream());

    float milliseconds = 0;
    cuEventElapsedTime(&milliseconds, start, stop);
    float avgMs = milliseconds / ITERATIONS;

    cuEventDestroy(start);
    cuEventDestroy(stop);

    // Считаем пропускную способность "на выход" (сколько вокселей мы восстановили за секунду)
    float throughputGBs = (TOTAL_VOXELS / (1024.0f * 1024.0f * 1024.0f)) / (avgMs / 1000.0f);

    std::cout << "\n=======================================================\n";
    std::cout << " [ BENCHMARK ] GPU DECODER (DECOMPRESSION) \n";
    std::cout << "=======================================================\n";
    std::cout << " Output Volume:    " << RAW_SIZE_MB << " MB (" << TOTAL_VOXELS << " voxels)\n";
    std::cout << " Avg Time per Run: " << avgMs << " ms\n";
    std::cout << " Generation Speed: " << throughputGBs << " GB/s\n";
    std::cout << "=======================================================\n\n";

    cuMemFree(d_densities);
    cuMemFree(d_out);
}

// ===========================================================================
// БЕНЧМАРК: СКОРОСТЬ ТРАНСКОДИРОВАНИЯ В УСКОРЯЮЩУЮ СТРУКТУРУ (UINT4)
// ===========================================================================
TEST_F(BenchmarkTest, TranscoderStress) {
    // 1. Подготавливаем исходный CA-битстрим с помощью эталонного энкодера
    compute::VoxelEncoder encoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    CUdeviceptr d_densities = allocAndCopy(original_densities);
    encoder.uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT, 0);

    CUdeviceptr d_caBitstream = encoder.getBitstreamBufferPtr();
    
    // 2. Инициализируем наш транскодер
    compute::VoxelTranscoderToUint4 transcoder;
    ASSERT_TRUE(transcoder.initialize(cuda, CHUNK_COUNT));

    // --- ПРОГРЕВ ---
    transcoder.transcodeBatchAsync(d_caBitstream, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    const int ITERATIONS = 20; // 20 итераций для точного усреднения
    CUevent start, stop;
    cuEventCreate(&start, CU_EVENT_DEFAULT);
    cuEventCreate(&stop, CU_EVENT_DEFAULT);

    // --- ЗАМЕР ---
    cuEventRecord(start, cuda->getMainStream());
    for (int i = 0; i < ITERATIONS; ++i) {
        // Выполняет полный асинхронный пайплайн переупаковки с CUB-сканированием
        transcoder.transcodeBatchAsync(d_caBitstream, CHUNK_COUNT);
    }
    cuEventRecord(stop, cuda->getMainStream());
    cuStreamSynchronize(cuda->getMainStream());

    float milliseconds = 0;
    cuEventElapsedTime(&milliseconds, start, stop);
    float avgMs = milliseconds / ITERATIONS;

    cuEventDestroy(start);
    cuEventDestroy(stop);

    uint32_t compactedSize = transcoder.getCompactedSizeBytes();
    
    // Считаем эквивалентную пропускную способность относительно полного объема вокселей
    float throughputGBs = (TOTAL_VOXELS / (1024.0f * 1024.0f * 1024.0f)) / (avgMs / 1000.0f);

    std::cout << "\n=======================================================\n";
    std::cout << " [ BENCHMARK ] GPU TRANSCODER (CA -> UINT4 STRUCTURE) \n";
    std::cout << "=======================================================\n";
    std::cout << " Input Volume:     " << RAW_SIZE_MB << " MB (" << TOTAL_VOXELS << " voxels)\n";
    std::cout << " Compacted Output: " << compactedSize / (1024.0f * 1024.0f) << " MB\n";
    std::cout << " Structure Ratio:  " << static_cast<float>(TOTAL_VOXELS) / compactedSize << "x\n";
    std::cout << " Avg Time per Run: " << avgMs << " ms\n";
    std::cout << " Processing Speed: " << throughputGBs << " GB/s\n";
    std::cout << "=======================================================\n\n";

    cuMemFree(d_densities);
}