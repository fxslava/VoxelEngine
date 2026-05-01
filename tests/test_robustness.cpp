#include "test_utils.h"

using namespace test_utils;

class RobustnessTest : public VoxelCodecTestBase {};

// Тест 1: Контракт очистки VRAM (Отравление памяти)
TEST_F(RobustnessTest, DirtyVramDecodingContract) {
    const uint32_t CHUNK_COUNT = 1;
    const size_t TOTAL_VOXELS = 32768;

    std::vector<uint8_t> original(TOTAL_VOXELS);
    std::vector<std::vector<uint16_t>> seeds(CHUNK_COUNT);
    generateHeightmapChunk(0, 0, original, seeds[0]);

    std::vector<uint8_t> bitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(original, seeds, CHUNK_COUNT, bitstream);

    compute::VoxelDecoder decoder;
    ASSERT_TRUE(decoder.initialize(cuda));

    CUdeviceptr d_bitstream = allocAndCopy(bitstream);
    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);

    // === ОТРАВЛЯЕМ ПАМЯТЬ МУСОРОМ ===
    poisonGpuBuffer(d_out, TOTAL_VOXELS, 0xCD);

    // Выполняем контракт: очищаем перед декодированием
    cuMemsetD8(d_out, 0, TOTAL_VOXELS);
    cuStreamSynchronize(0);

    decoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    std::vector<uint8_t> reconstructed = downloadFromGpu(d_out, TOTAL_VOXELS);
    
    // Если контракт очистки работает, мусора 0xCD быть не должно
    expectVoxelsMatch(original, reconstructed, "Dirty VRAM Recovery");

    cuMemFree(d_bitstream);
    cuMemFree(d_out);
}

// Тест 2: Полностью пустой чанк (Чистый воздух)
TEST_F(RobustnessTest, EmptyChunkHandling) {
    const uint32_t CHUNK_COUNT = 1;
    const size_t TOTAL_VOXELS = 32768;

    std::vector<uint8_t> original(TOTAL_VOXELS);
    std::vector<std::vector<uint16_t>> seeds(CHUNK_COUNT);
    generateEmptyChunk(original, seeds[0]);

    // Сжимаем
    compute::VoxelEncoder encoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    CUdeviceptr d_densities = allocAndCopy(original);
    
    encoder.uploadDataForTest(d_densities, seeds, CHUNK_COUNT);
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT);

    uint32_t size = encoder.getCompressedSizeBytes();
    
    // Заголовок (16) + TOC (20) = 36 байт. Пэйлоадов быть не должно!
    EXPECT_EQ(size, 36) << "Empty chunk bitstream should only contain headers!";

    // Распаковываем
    CUdeviceptr d_bitstream = encoder.getBitstreamBufferPtr();
    compute::VoxelDecoder decoder;
    ASSERT_TRUE(decoder.initialize(cuda));

    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);
    cuMemsetD8(d_out, 0, TOTAL_VOXELS);

    decoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    std::vector<uint8_t> reconstructed = downloadFromGpu(d_out, TOTAL_VOXELS);
    expectVoxelsMatch(original, reconstructed, "Empty Chunk");

    cuMemFree(d_densities);
    cuMemFree(d_out);
}

// Тест 3: Монолитный куб (100% заполнение)
TEST_F(RobustnessTest, SolidChunkHandling) {
    const uint32_t CHUNK_COUNT = 1;
    const size_t TOTAL_VOXELS = 32768;

    std::vector<uint8_t> original(TOTAL_VOXELS);
    std::vector<std::vector<uint16_t>> seeds(CHUNK_COUNT);
    generateSolidChunk(original, seeds[0]);

    std::vector<uint8_t> bitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(original, seeds, CHUNK_COUNT, bitstream);

    compute::VoxelDecoder decoder;
    ASSERT_TRUE(decoder.initialize(cuda));

    CUdeviceptr d_bitstream = allocAndCopy(bitstream);
    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);
    cuMemsetD8(d_out, 0, TOTAL_VOXELS);

    decoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    std::vector<uint8_t> reconstructed = downloadFromGpu(d_out, TOTAL_VOXELS);
    expectVoxelsMatch(original, reconstructed, "Solid Chunk");

    cuMemFree(d_bitstream);
    cuMemFree(d_out);
}