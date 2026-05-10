#include "test_utils.h"

using namespace test_utils;

class EquivalenceTest : public VoxelCodecTestBase {
protected:
    const uint32_t CHUNK_COUNT = 2;
    const size_t TOTAL_VOXELS = CHUNK_COUNT * 32768;

    std::vector<uint8_t> h_densities;
    std::vector<std::vector<uint16_t>> all_seeds;

    void SetUp() override {
        VoxelCodecTestBase::SetUp();
        h_densities.assign(TOTAL_VOXELS, 0);
        all_seeds.resize(CHUNK_COUNT);

        std::vector<uint8_t> chunk;
        generateHeightmapChunk(0, 0, chunk, all_seeds[0]);
        std::copy(chunk.begin(), chunk.end(), h_densities.begin());
        
        generateHeightmapChunk(1, 0, chunk, all_seeds[1]);
        std::copy(chunk.begin(), chunk.end(), h_densities.begin() + 32768);
    }
};

// Проверяем, что бинарники от CPU и GPU побайтово идентичны
TEST_F(EquivalenceTest, EncoderMatch_CpuVsGpu) {
    // 1. Сжимаем на CPU
    std::vector<uint8_t> cpuBitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(h_densities, all_seeds, CHUNK_COUNT, cpuBitstream);

    // 2. Сжимаем на GPU
    compute::VoxelEncoder gpuEncoder;
    ASSERT_TRUE(gpuEncoder.initialize(cuda, CHUNK_COUNT));

    CUdeviceptr d_densities = allocAndCopy(h_densities);
    gpuEncoder.uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);
    gpuEncoder.executeKernelsForTest(d_densities, CHUNK_COUNT);

    uint32_t gpuSize = gpuEncoder.getCompressedSizeBytes();
    std::vector<uint8_t> gpuBitstream(gpuSize);
    gpuEncoder.copyBitstreamToHost(gpuBitstream.data(), gpuSize);

    // 3. Строгое сравнение
    ASSERT_EQ(cpuBitstream.size(), gpuBitstream.size()) << "Bitstream sizes differ!";
    for (size_t i = 0; i < cpuBitstream.size(); ++i) {
        ASSERT_EQ(cpuBitstream[i], gpuBitstream[i]) << "Bitstreams differ at byte " << i;
    }

    cuMemFree(d_densities);
}

// Проверяем, что при одинаковом эталонном бинарнике декодеры выдают идентичный VRAM/RAM
TEST_F(EquivalenceTest, DecoderMatch_CpuVsGpu) {
    // Используем CPU Encoder для создания 100% валидного бинарника
    std::vector<uint8_t> bitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(h_densities, all_seeds, CHUNK_COUNT, bitstream);

    // 1. Декодируем на CPU
    std::vector<uint8_t> cpuReconstructed;
    compute::cpu::CpuVoxelDecoder::decompressBatch(bitstream, CHUNK_COUNT, cpuReconstructed);

    // 2. Декодируем на GPU
    compute::VoxelDecoder gpuDecoder;
    ASSERT_TRUE(gpuDecoder.initialize(cuda));

    CUdeviceptr d_bitstream = allocAndCopy(bitstream);
    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);
    cuMemsetD8(d_out, 0, TOTAL_VOXELS); // Контракт API: память должна быть чистой!

    gpuDecoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    std::vector<uint8_t> gpuReconstructed = downloadFromGpu(d_out, TOTAL_VOXELS);

    // 3. Строгое сравнение
    expectVoxelsMatch(cpuReconstructed, gpuReconstructed, "CPU vs GPU Decoder");

    cuMemFree(d_bitstream);
    cuMemFree(d_out);
}

TEST_F(EquivalenceTest, EncoderMatch_ComplexTopology) {
    const uint32_t COMPLEX_CHUNKS = 1;
    std::vector<uint8_t> complex_densities(32768);
    std::vector<std::vector<uint16_t>> complex_seeds(COMPLEX_CHUNKS);
    
    generateComplexTopologyChunk(complex_densities, complex_seeds[0]);

    // CPU Сжатие
    std::vector<uint8_t> cpuBitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(complex_densities, complex_seeds, COMPLEX_CHUNKS, cpuBitstream);

    // GPU Сжатие
    compute::VoxelEncoder gpuEncoder;
    ASSERT_TRUE(gpuEncoder.initialize(cuda, COMPLEX_CHUNKS));

    CUdeviceptr d_densities = allocAndCopy(complex_densities);
    gpuEncoder.uploadDataForTest(d_densities, complex_seeds, COMPLEX_CHUNKS);
    gpuEncoder.executeKernelsForTest(d_densities, COMPLEX_CHUNKS);

    uint32_t gpuSize = gpuEncoder.getCompressedSizeBytes();
    std::vector<uint8_t> gpuBitstream(gpuSize);
    gpuEncoder.copyBitstreamToHost(gpuBitstream.data(), gpuSize);

    // Валидация
    ASSERT_EQ(cpuBitstream.size(), gpuBitstream.size()) << "Complex Topology bitstream sizes differ!";
    for (size_t i = 0; i < cpuBitstream.size(); ++i) {
        ASSERT_EQ(cpuBitstream[i], gpuBitstream[i]) << "Complex Topology mismatch at byte " << i;
    }

    cuMemFree(d_densities);
}

TEST_F(EquivalenceTest, TranscoderMatch_CpuVsGpu_Compacted) {
    // 1. Создаем эталонный входной CA-битстрим
    std::vector<uint8_t> caBitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(h_densities, all_seeds, CHUNK_COUNT, caBitstream);

    // 2. Компактизируем на CPU
    std::vector<uint8_t> cpuTranscoded;
    compute::cpu::CpuVoxelTranscoder::transcodeBatch(caBitstream, CHUNK_COUNT, cpuTranscoded);

    // 3. Компактизируем на GPU
    compute::VoxelTranscoderToUint4 gpuTranscoder;
    ASSERT_TRUE(gpuTranscoder.initialize(cuda, CHUNK_COUNT));

    CUdeviceptr d_caBitstream = allocAndCopy(caBitstream);
    gpuTranscoder.transcodeBatchAsync(d_caBitstream, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    uint32_t gpuSize = gpuTranscoder.getCompactedSizeBytes();
    std::vector<uint8_t> gpuTranscoded = downloadFromGpu(gpuTranscoder.getBitstreamBufferPtr(), gpuSize);

    // 4. Мгновенное прямое побайтовое сравнение всего буфера!
    ASSERT_EQ(cpuTranscoded.size(), gpuTranscoded.size()) << "Compacted bitstream sizes differ!";
    for (size_t i = 0; i < cpuTranscoded.size(); ++i) {
        ASSERT_EQ(cpuTranscoded[i], gpuTranscoded[i]) << "Compacted bitstreams differ at byte " << i;
    }

    cuMemFree(d_caBitstream);
}