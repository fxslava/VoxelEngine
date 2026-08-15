#include "support/test_utils.h"

using namespace test_utils;

class RobustnessTest : public VoxelCodecTestBase {};

// Test 1: The VRAM clearing contract (memory poisoning)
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

    // === POISON THE MEMORY WITH GARBAGE ===
    poisonGpuBuffer(d_out, TOTAL_VOXELS, 0xCD);

    // Honor the contract: clear before decoding
    cuMemsetD8(d_out, 0, TOTAL_VOXELS);
    cuStreamSynchronize(0);

    decoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    std::vector<uint8_t> reconstructed = downloadFromGpu(d_out, TOTAL_VOXELS);
    
    // If the clearing contract works, no 0xCD garbage should remain
    expectVoxelsMatch(original, reconstructed, "Dirty VRAM Recovery");

    cuMemFree(d_bitstream);
    cuMemFree(d_out);
}

// Test 2: A completely empty chunk (pure air)
TEST_F(RobustnessTest, EmptyChunkHandling) {
    const uint32_t CHUNK_COUNT = 1;
    const size_t TOTAL_VOXELS = 32768;

    std::vector<uint8_t> original(TOTAL_VOXELS);
    std::vector<std::vector<uint16_t>> seeds(CHUNK_COUNT);
    generateEmptyChunk(original, seeds[0]);

    // Compress
    compute::VoxelEncoder encoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    CUdeviceptr d_densities = allocAndCopy(original);
    
    encoder.uploadDataForTest(d_densities, seeds, CHUNK_COUNT);
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT);

    uint32_t size = encoder.getCompressedSizeBytes();
    
    // Header + one TOC entry, and nothing else. Spelled from the constants
    // rather than as a literal: the header grew from 16 to 24 bytes when the
    // occupancy word landed, and a hardcoded total turns a deliberate format
    // change into a failing test that says nothing about what changed.
    EXPECT_EQ(size, compute::kVoxelBitstreamHeaderSize + compute::kVoxelTOCEntrySize)
        << "Empty chunk bitstream should only contain headers!";

    // Decompress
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

// Test 3: A solid cube (100% fill)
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