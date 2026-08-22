#include "support/test_utils.h"
#include <functional>
#include <iomanip>

using namespace test_utils;

class BenchmarkTest : public VoxelCodecTestBase {
protected:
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

TEST_F(BenchmarkTest, EncoderStress) {
    compute::VoxelEncoder encoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));

    CUdeviceptr d_densities = allocAndCopy(original_densities);
    encoder.uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);

    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT, 0);
    cuStreamSynchronize(cuda->getMainStream());

    const int ITERATIONS = 20;
    CUevent start, stop;
    cuEventCreate(&start, CU_EVENT_DEFAULT);
    cuEventCreate(&stop, CU_EVENT_DEFAULT);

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

TEST_F(BenchmarkTest, DecoderStress) {
    compute::VoxelEncoder encoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    CUdeviceptr d_densities = allocAndCopy(original_densities);
    encoder.uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT, 0);

    CUdeviceptr d_bitstream = encoder.getBitstreamBufferPtr();

    compute::VoxelDecoder decoder;
    ASSERT_TRUE(decoder.initialize(cuda));

    CUdeviceptr d_out;
    cuMemAlloc(&d_out, TOTAL_VOXELS);
    cuMemsetD8(d_out, 0, TOTAL_VOXELS);

    decoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    const int ITERATIONS = 50;
    CUevent start, stop;
    cuEventCreate(&start, CU_EVENT_DEFAULT);
    cuEventCreate(&stop, CU_EVENT_DEFAULT);

    cuEventRecord(start, cuda->getMainStream());
    for (int i = 0; i < ITERATIONS; ++i) {
        decoder.decodeBatchAsync(d_bitstream, d_out, CHUNK_COUNT);
    }
    cuEventRecord(stop, cuda->getMainStream());
    cuStreamSynchronize(cuda->getMainStream());

    float milliseconds = 0;
    cuEventElapsedTime(&milliseconds, start, stop);
    float avgMs = milliseconds / ITERATIONS;

    cuEventDestroy(start);
    cuEventDestroy(stop);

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

TEST_F(BenchmarkTest, TranscoderStress) {
    compute::VoxelEncoder encoder;
    ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
    CUdeviceptr d_densities = allocAndCopy(original_densities);
    encoder.uploadDataForTest(d_densities, all_seeds, CHUNK_COUNT);
    encoder.executeKernelsForTest(d_densities, CHUNK_COUNT, 0);

    CUdeviceptr d_caBitstream = encoder.getBitstreamBufferPtr();

    compute::VoxelTranscoderToUint4 transcoder;
    ASSERT_TRUE(transcoder.initialize(cuda, CHUNK_COUNT));

    transcoder.transcodeBatchAsync(d_caBitstream, CHUNK_COUNT);
    cuStreamSynchronize(cuda->getMainStream());

    const int ITERATIONS = 20;
    CUevent start, stop;
    cuEventCreate(&start, CU_EVENT_DEFAULT);
    cuEventCreate(&stop, CU_EVENT_DEFAULT);

    cuEventRecord(start, cuda->getMainStream());
    for (int i = 0; i < ITERATIONS; ++i) {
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

class VolumetricBenchmarkTest : public VoxelCodecTestBase {
protected:
    static constexpr uint32_t CHUNK_COUNT = 512;
    static constexpr size_t TOTAL_VOXELS = static_cast<size_t>(CHUNK_COUNT) * 32768;

    float timeGpu(const std::function<void()>& run, int iterations = 20) {
        run();
        cuStreamSynchronize(cuda->getMainStream());

        CUevent start, stop;
        cuEventCreate(&start, CU_EVENT_DEFAULT);
        cuEventCreate(&stop, CU_EVENT_DEFAULT);

        cuEventRecord(start, cuda->getMainStream());
        for (int i = 0; i < iterations; ++i) run();
        cuEventRecord(stop, cuda->getMainStream());
        cuStreamSynchronize(cuda->getMainStream());

        float ms = 0.0f;
        cuEventElapsedTime(&ms, start, stop);
        cuEventDestroy(start);
        cuEventDestroy(stop);
        return ms / iterations;
    }

    void report(const char* what, const std::vector<uint8_t>& densities) {
        compute::VoxelEncoder encoder;
        compute::VoxelDecoder decoder;
        ASSERT_TRUE(encoder.initialize(cuda, CHUNK_COUNT));
        ASSERT_TRUE(decoder.initialize(cuda));

        CUdeviceptr d_densities = allocAndCopy(densities);
        CUdeviceptr d_out = 0;
        cuMemAlloc(&d_out, TOTAL_VOXELS);

        const float caMs = timeGpu([&] {
            encoder.generateSeedsOnGpu(d_densities, CHUNK_COUNT);
            encoder.executeKernelsForTest(d_densities, CHUNK_COUNT);
        });
        const uint32_t caBytes = encoder.getCompressedSizeBytes();
        const float caDecodeMs = timeGpu([&] {
            decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_out, CHUNK_COUNT);
        });

        const float volMs = timeGpu([&] { encoder.encodeVolumetric(d_densities, CHUNK_COUNT); });
        const uint32_t volBytes = encoder.getCompressedSizeBytes();
        const float volDecodeMs = timeGpu([&] {
            decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_out, CHUNK_COUNT);
        });

        cuMemsetD8(d_out, 0, TOTAL_VOXELS);
        decoder.decodeBatchAsync(encoder.getBitstreamBufferPtr(), d_out, CHUNK_COUNT);
        cuStreamSynchronize(cuda->getMainStream());
        expectVoxelsMatch(densities, downloadFromGpu(d_out, TOTAL_VOXELS), what);

        std::cout << "\n=======================================================\n";
        std::cout << " [ BENCHMARK ] VOLUME SEEDS -- " << what << "\n";
        std::cout << "=======================================================\n";
        std::cout << " Chunks:           " << CHUNK_COUNT << " (" << TOTAL_VOXELS << " voxels)\n";
        std::cout << " Encode  pure CA:  " << caMs  << " ms -> " << caBytes / (1024.0f * 1024.0f) << " MB ("
                  << static_cast<float>(TOTAL_VOXELS) / caBytes << "x)\n";
        std::cout << " Encode  volumes:  " << volMs << " ms -> " << volBytes / (1024.0f * 1024.0f) << " MB ("
                  << static_cast<float>(TOTAL_VOXELS) / volBytes << "x)\n";

        std::cout << " Net encode delta: " << (volMs - caMs) << " ms\n";
        std::cout << " Decode  pure CA:  " << caDecodeMs << " ms\n";
        std::cout << " Decode  volumes:  " << volDecodeMs << " ms\n";
        std::cout << " Size ratio:       " << static_cast<float>(caBytes) / volBytes << "x smaller\n";
        std::cout << "=======================================================\n\n";

        cuMemFree(d_densities);
        cuMemFree(d_out);
    }
};

TEST_F(VolumetricBenchmarkTest, SolidChunks) {
    std::vector<uint8_t> densities(TOTAL_VOXELS, 0);
    std::vector<uint8_t> chunk;
    std::vector<uint16_t> unusedSeeds;
    generateSolidChunk(chunk, unusedSeeds);
    for (uint32_t c = 0; c < CHUNK_COUNT; ++c)
        std::copy(chunk.begin(), chunk.end(), densities.begin() + static_cast<size_t>(c) * 32768);

    report("solid chunks (all interior)", densities);
}

TEST_F(VolumetricBenchmarkTest, HeightmapTerrain) {
    std::vector<uint8_t> densities(TOTAL_VOXELS, 0);
    std::vector<uint16_t> unusedSeeds;
    for (uint32_t c = 0; c < CHUNK_COUNT; ++c) {
        std::vector<uint8_t> chunk;
        generateHeightmapChunk(static_cast<int>(c % 32), static_cast<int>(c / 32), chunk, unusedSeeds);
        std::copy(chunk.begin(), chunk.end(), densities.begin() + static_cast<size_t>(c) * 32768);
    }

    report("heightmap terrain (all shell)", densities);
}
