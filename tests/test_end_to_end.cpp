#include "test_utils.h"

using namespace test_utils;

// Тестовая фикстура для сквозных тестов
class EndToEndTest : public VoxelCodecTestBase {
protected:
    const uint32_t CHUNK_COUNT = 4;
    const size_t TOTAL_VOXELS = CHUNK_COUNT * 32768;

    std::vector<uint8_t> original_densities;
    std::vector<std::vector<uint16_t>> all_seeds;

    void SetUp() override {
        VoxelCodecTestBase::SetUp();
        
        // Генерируем тестовый ландшафт 2х2 чанка
        original_densities.assign(TOTAL_VOXELS, 0);
        all_seeds.resize(CHUNK_COUNT);

        uint32_t current = 0;
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 2; ++x) {
                std::vector<uint8_t> chunk;
                generateHeightmapChunk(x, y, chunk, all_seeds[current]);
                std::copy(chunk.begin(), chunk.end(), original_densities.begin() + current * 32768);
                current++;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 1. CPU -> CPU (Базовая проверка логики алгоритма)
// ---------------------------------------------------------------------------
TEST_F(EndToEndTest, Path_CpuEncode_CpuDecode) {
    std::vector<uint8_t> bitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(original_densities, all_seeds, CHUNK_COUNT, bitstream);

    std::vector<uint8_t> reconstructed;
    compute::cpu::CpuVoxelDecoder::decompressBatch(bitstream, CHUNK_COUNT, reconstructed);

    expectVoxelsMatch(original_densities, reconstructed, "CPU-to-CPU Reconstruction");
}

// ---------------------------------------------------------------------------
// 2. GPU -> GPU (Основной рабочий путь движка)
// ---------------------------------------------------------------------------
TEST_F(EndToEndTest, Path_GpuEncode_GpuDecode) {
    compute::VoxelEncoder encoder;
    compute::VoxelDecoder decoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    ASSERT_TRUE(decoder.initialize(cuda));

    // Сжатие на GPU
    CUdeviceptr d_densities = allocAndCopy(original_densities);
    encoder.uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT);

    uint32_t size = encoder.getCompressedSizeBytes();
    // Мы не скачиваем битристрим на хост, используем его прямо в VRAM!
    CUdeviceptr d_bitstream = encoder.getBitstreamBufferPtr(); // Добавь этот геттер в VoxelEncoder

    // Распаковка на GPU (в новый буфер)
    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);
    cuMemsetD8(d_out, 0, TOTAL_VOXELS); // Начинаем с чистого листа

    decoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    std::vector<uint8_t> reconstructed = downloadFromGpu(d_out, TOTAL_VOXELS);

    expectVoxelsMatch(original_densities, reconstructed, "GPU-to-GPU Reconstruction");

    cuMemFree(d_densities);
    cuMemFree(d_out);
}

// ---------------------------------------------------------------------------
// 3. CPU -> GPU (Проверка совместимости формата: Загрузка с диска/сети)
// ---------------------------------------------------------------------------
TEST_F(EndToEndTest, Path_CpuEncode_GpuDecode) {
    // Сжимаем на CPU
    std::vector<uint8_t> bitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(original_densities, all_seeds, CHUNK_COUNT, bitstream);

    // Распаковываем на GPU
    compute::VoxelDecoder decoder;
    ASSERT_TRUE(decoder.initialize(cuda));

    CUdeviceptr d_bitstream = allocAndCopy(bitstream);
    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);
    cuMemsetD8(d_out, 0, TOTAL_VOXELS);

    decoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    std::vector<uint8_t> reconstructed = downloadFromGpu(d_out, TOTAL_VOXELS);

    expectVoxelsMatch(original_densities, reconstructed, "CPU-to-GPU Reconstruction");

    cuMemFree(d_bitstream);
    cuMemFree(d_out);
}

// ---------------------------------------------------------------------------
// 4. GPU -> CPU (Проверка совместимости формата: Сохранение на диск)
// ---------------------------------------------------------------------------
TEST_F(EndToEndTest, Path_GpuEncode_CpuDecode) {
    compute::VoxelEncoder encoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));

    // Сжатие на GPU
    CUdeviceptr d_densities = allocAndCopy(original_densities);
    encoder.uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT);

    // Скачиваем результат на CPU
    uint32_t size = encoder.getCompressedSizeBytes();
    std::vector<uint8_t> bitstream(size);
    encoder.copyBitstreamToHost(bitstream.data(), size);

    // Распаковываем на CPU
    std::vector<uint8_t> reconstructed;
    compute::cpu::CpuVoxelDecoder::decompressBatch(bitstream, CHUNK_COUNT, reconstructed);

    expectVoxelsMatch(original_densities, reconstructed, "GPU-to-CPU Reconstruction");

    cuMemFree(d_densities);
}