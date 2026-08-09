#include "support/test_utils.h"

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

// Verify the CPU and GPU binaries are byte-for-byte identical
TEST_F(EquivalenceTest, EncoderMatch_CpuVsGpu) {
    // 1. Compress on the CPU
    std::vector<uint8_t> cpuBitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(h_densities, all_seeds, CHUNK_COUNT, cpuBitstream);

    // 2. Compress on the GPU
    compute::VoxelEncoder gpuEncoder;
    ASSERT_TRUE(gpuEncoder.initialize(cuda, CHUNK_COUNT));

    CUdeviceptr d_densities = allocAndCopy(h_densities);
    gpuEncoder.uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);
    gpuEncoder.executeKernelsForTest(d_densities, CHUNK_COUNT);

    uint32_t gpuSize = gpuEncoder.getCompressedSizeBytes();
    std::vector<uint8_t> gpuBitstream(gpuSize);
    gpuEncoder.copyBitstreamToHost(gpuBitstream.data(), gpuSize);

    // 3. Strict comparison
    ASSERT_EQ(cpuBitstream.size(), gpuBitstream.size()) << "Bitstream sizes differ!";
    for (size_t i = 0; i < cpuBitstream.size(); ++i) {
        ASSERT_EQ(cpuBitstream[i], gpuBitstream[i]) << "Bitstreams differ at byte " << i;
    }

    cuMemFree(d_densities);
}

// Verify that, given the same reference binary, the decoders produce identical VRAM/RAM
TEST_F(EquivalenceTest, DecoderMatch_CpuVsGpu) {
    // Use the CPU encoder to create a 100%-valid binary
    std::vector<uint8_t> bitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(h_densities, all_seeds, CHUNK_COUNT, bitstream);

    // 1. Decode on the CPU
    std::vector<uint8_t> cpuReconstructed;
    compute::cpu::CpuVoxelDecoder::decompressBatch(bitstream, CHUNK_COUNT, cpuReconstructed);

    // 2. Decode on the GPU
    compute::VoxelDecoder gpuDecoder;
    ASSERT_TRUE(gpuDecoder.initialize(cuda));

    CUdeviceptr d_bitstream = allocAndCopy(bitstream);
    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);
    cuMemsetD8(d_out, 0, TOTAL_VOXELS); // API contract: the memory must be clean!

    gpuDecoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    std::vector<uint8_t> gpuReconstructed = downloadFromGpu(d_out, TOTAL_VOXELS);

    // 3. Strict comparison
    expectVoxelsMatch(cpuReconstructed, gpuReconstructed, "CPU vs GPU Decoder");

    cuMemFree(d_bitstream);
    cuMemFree(d_out);
}

TEST_F(EquivalenceTest, EncoderMatch_ComplexTopology) {
    const uint32_t COMPLEX_CHUNKS = 1;
    std::vector<uint8_t> complex_densities(32768);
    std::vector<std::vector<uint16_t>> complex_seeds(COMPLEX_CHUNKS);
    
    generateComplexTopologyChunk(complex_densities, complex_seeds[0]);

    // CPU compression
    std::vector<uint8_t> cpuBitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(complex_densities, complex_seeds, COMPLEX_CHUNKS, cpuBitstream);

    // GPU compression
    compute::VoxelEncoder gpuEncoder;
    ASSERT_TRUE(gpuEncoder.initialize(cuda, COMPLEX_CHUNKS));

    CUdeviceptr d_densities = allocAndCopy(complex_densities);
    gpuEncoder.uploadDataForTest(d_densities, complex_seeds, COMPLEX_CHUNKS);
    gpuEncoder.executeKernelsForTest(d_densities, COMPLEX_CHUNKS);

    uint32_t gpuSize = gpuEncoder.getCompressedSizeBytes();
    std::vector<uint8_t> gpuBitstream(gpuSize);
    gpuEncoder.copyBitstreamToHost(gpuBitstream.data(), gpuSize);

    // Validation
    ASSERT_EQ(cpuBitstream.size(), gpuBitstream.size()) << "Complex Topology bitstream sizes differ!";
    for (size_t i = 0; i < cpuBitstream.size(); ++i) {
        ASSERT_EQ(cpuBitstream[i], gpuBitstream[i]) << "Complex Topology mismatch at byte " << i;
    }

    cuMemFree(d_densities);
}

TEST_F(EquivalenceTest, TranscoderMatch_CpuVsGpu_Compacted) {
    // 1. Create the reference input CA bitstream
    std::vector<uint8_t> caBitstream;
    compute::cpu::CpuVoxelEncoder::compressBatch(h_densities, all_seeds, CHUNK_COUNT, caBitstream);

    // 2. Compact on the CPU
    std::vector<uint8_t> cpuTranscoded;
    compute::cpu::CpuVoxelTranscoder::transcodeBatch(caBitstream, CHUNK_COUNT, cpuTranscoded);

    // 3. Compact on the GPU
    compute::VoxelTranscoderToUint4 gpuTranscoder;
    ASSERT_TRUE(gpuTranscoder.initialize(cuda, CHUNK_COUNT));

    CUdeviceptr d_caBitstream = allocAndCopy(caBitstream);
    gpuTranscoder.transcodeBatchAsync(d_caBitstream, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    uint32_t gpuSize = gpuTranscoder.getCompactedSizeBytes();
    std::vector<uint8_t> gpuTranscoded = downloadFromGpu(gpuTranscoder.getBitstreamBufferPtr(), gpuSize);

    // 4. Instant direct byte-for-byte comparison of the whole buffer!
    ASSERT_EQ(cpuTranscoded.size(), gpuTranscoded.size()) << "Compacted bitstream sizes differ!";
    for (size_t i = 0; i < cpuTranscoded.size(); ++i) {
        ASSERT_EQ(cpuTranscoded[i], gpuTranscoded[i]) << "Compacted bitstreams differ at byte " << i;
    }

    cuMemFree(d_caBitstream);
}