#include <gtest/gtest.h>
#include "compute/cudaManager.h"
#include "compute/cuda/cudaAlgorithm.h"
#include "core/logger.h"

#include <vector>
#include <bitset>
#include <numeric>
#include <random>
#include <algorithm>

namespace TestConfig {
    constexpr uint32_t BLOCK_SIZE = 1024;

    constexpr size_t TEMP_BUFFER_BYTES = 1024 * 1024;

    constexpr uint32_t SINGLE_BLOCK_ELEMENTS = 1024;
    constexpr uint32_t PROPAGATE_NUM_BLOCKS  = 1024;
    constexpr uint32_t PROPAGATE_ELEMENTS    = BLOCK_SIZE * PROPAGATE_NUM_BLOCKS;
    constexpr uint32_t LARGE_ARRAY_ELEMENTS  = 50000;

    constexpr uint32_t SEED_BLOCK_SCAN = 1337;
    constexpr uint32_t SEED_POPCOUNT   = 777;
    constexpr uint32_t SEED_PROPAGATE  = 555;
    constexpr uint32_t SEED_INTEGRATION= 42;
    constexpr uint32_t SEED_IN_PLACE   = 999;

    constexpr uint32_t DIST_PROPAGATE_MAX = 10;
    constexpr uint32_t DIST_IN_PLACE_MIN  = 1;
    constexpr uint32_t DIST_IN_PLACE_MAX  = 10;

    constexpr uint32_t BENCHMARK_ELEMENTS = 1024 * 1024 * 16;
    constexpr int BENCHMARK_ITERATIONS = 50;
    constexpr float SPARSITY_LEVELS[] = { 0.0f, 0.5f, 0.9f };
}

class CudaAlgorithmTest : public ::testing::Test {
protected:
    CudaManager* cuda = nullptr;
    CUstream stream = nullptr;

    void SetUp() override {
        cuda = new CudaManager();

        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device "
                            "(CudaManager::initialize() failed). GPU kernel "
                            "validation cannot run headless.";
        }
        stream = cuda->getMainStream();
    }

    void TearDown() override {
        if (cuda) {
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
    }

    CUdeviceptr toGpu(const std::vector<uint32_t>& host) {
        CUdeviceptr dev;
        cuMemAlloc(&dev, host.size() * sizeof(uint32_t));
        cuMemcpyHtoD(dev, host.data(), host.size() * sizeof(uint32_t));
        return dev;
    }

    std::vector<uint32_t> fromGpu(CUdeviceptr dev, size_t count) {
        std::vector<uint32_t> host(count);
        cuMemcpyDtoH(host.data(), dev, count * sizeof(uint32_t));
        return host;
    }
};

class Benchmark_CudaAlgorithm : public CudaAlgorithmTest {
protected:
    void fillSparseData(std::vector<uint32_t>& data, float zeroFraction, bool isBitfield) {
        std::mt19937 rng(TestConfig::SEED_INTEGRATION);
        std::uniform_real_distribution<float> prob(0.0f, 1.0f);
        std::uniform_int_distribution<uint32_t> valDist(1, 10);
        std::uniform_int_distribution<uint32_t> bitDist(0, 0xFFFFFFFF);

        for (auto& x : data) {
            if (prob(rng) < zeroFraction) {
                x = 0;
            } else {
                x = isBitfield ? bitDist(rng) : valDist(rng);
            }
        }
    }

    float measureExecutionTime(std::function<void()> launchKernel) {
        CUevent start, stop;
        cuEventCreate(&start, CU_EVENT_DEFAULT);
        cuEventCreate(&stop, CU_EVENT_DEFAULT);

        launchKernel();

        cuEventRecord(start, stream);
        for (int i = 0; i < TestConfig::BENCHMARK_ITERATIONS; ++i) {
            launchKernel();
        }
        cuEventRecord(stop, stream);
        cuEventSynchronize(stop);

        float milliseconds = 0;
        cuEventElapsedTime(&milliseconds, start, stop);

        cuEventDestroy(start);
        cuEventDestroy(stop);

        return milliseconds / TestConfig::BENCHMARK_ITERATIONS;
    }
};

TEST_F(CudaAlgorithmTest, KernelBlockExclusiveScan) {
    const uint32_t N = TestConfig::SINGLE_BLOCK_ELEMENTS;
    std::vector<uint32_t> h_in(N);
    std::iota(h_in.begin(), h_in.end(), 1);

    std::mt19937 rng(TestConfig::SEED_BLOCK_SCAN);
    std::shuffle(h_in.begin(), h_in.end(), rng);

    CUdeviceptr d_in = toGpu(h_in);
    CUdeviceptr d_out;
    cuMemAlloc(&d_out, N * sizeof(uint32_t));
    CUdeviceptr d_sums;
    cuMemAlloc(&d_sums, sizeof(uint32_t));

    cuda->launchKernel("shaders/compact.ptx|block_exclusive_scan_kernel",
        1, 1, 1,  N, 1, 1, stream,
        d_in, d_out, d_sums, N);

    cuStreamSynchronize(stream);

    auto h_gpu_out = fromGpu(d_out, N);
    uint32_t h_gpu_sum_total = fromGpu(d_sums, 1)[0];

    std::vector<uint32_t> h_cpu_out(N);
    uint32_t cpu_sum = 0;
    for(size_t i = 0; i < N; ++i) {
        h_cpu_out[i] = cpu_sum;
        cpu_sum += h_in[i];
    }

    for(size_t i = 0; i < N; ++i) {
        ASSERT_EQ(h_gpu_out[i], h_cpu_out[i]) << "Prefix sum mismatch at index " << i;
    }

    EXPECT_EQ(h_gpu_sum_total, cpu_sum) << "Total block sum mismatch!";

    cuMemFree(d_in); cuMemFree(d_out); cuMemFree(d_sums);
}

TEST_F(CudaAlgorithmTest, KernelPopcountScan) {
    const uint32_t N = TestConfig::SINGLE_BLOCK_ELEMENTS;
    std::vector<uint32_t> h_in(N);

    std::mt19937 rng(TestConfig::SEED_POPCOUNT);
    std::uniform_int_distribution<uint32_t> dist(0, 0xFFFFFFFF);
    for(size_t i = 0; i < N; ++i) {
        h_in[i] = dist(rng);
    }

    CUdeviceptr d_in = toGpu(h_in);
    CUdeviceptr d_out;
    cuMemAlloc(&d_out, N * sizeof(uint32_t));
    CUdeviceptr d_sums;
    cuMemAlloc(&d_sums, sizeof(uint32_t));

    cuda->launchKernel("shaders/compact.ptx|block_exclusive_scan_popc_kernel",
        1, 1, 1, N, 1, 1, stream,
        d_in, d_out, d_sums, N);

    cuStreamSynchronize(stream);

    auto h_gpu_out = fromGpu(d_out, N);
    uint32_t h_gpu_sum = fromGpu(d_sums, 1)[0];

    std::vector<uint32_t> h_cpu_out(N);
    uint32_t cpu_sum = 0;

    for(size_t i = 0; i < N; ++i) {
        h_cpu_out[i] = cpu_sum;

        uint32_t popcnt = std::bitset<32>(h_in[i]).count();
        cpu_sum += popcnt;
    }

    for(size_t i = 0; i < N; ++i) {
        ASSERT_EQ(h_gpu_out[i], h_cpu_out[i]) << "Popcount prefix sum mismatch at index " << i;
    }
    EXPECT_EQ(h_gpu_sum, cpu_sum) << "Total popcount block sum mismatch!";

    cuMemFree(d_in); cuMemFree(d_out); cuMemFree(d_sums);
}

TEST_F(CudaAlgorithmTest, KernelPropagateSums) {
    const uint32_t N = TestConfig::PROPAGATE_ELEMENTS;
    const uint32_t NUM_BLOCKS = TestConfig::PROPAGATE_NUM_BLOCKS;

    std::vector<uint32_t> h_data(N);
    std::vector<uint32_t> h_block_sums(NUM_BLOCKS);

    std::mt19937 rng(TestConfig::SEED_PROPAGATE);
    std::uniform_int_distribution<uint32_t> dist(0, TestConfig::DIST_PROPAGATE_MAX);

    uint32_t current_global_offset = 0;

    for (uint32_t b = 0; b < NUM_BLOCKS; ++b) {
        h_block_sums[b] = current_global_offset;

        uint32_t local_sum = 0;
        for (uint32_t i = 0; i < TestConfig::BLOCK_SIZE; ++i) {
            uint32_t idx = b * TestConfig::BLOCK_SIZE + i;
            h_data[idx] = local_sum;
            local_sum += dist(rng);
        }

        current_global_offset += local_sum;
    }

    CUdeviceptr d_data = toGpu(h_data);
    CUdeviceptr d_sums = toGpu(h_block_sums);

    std::vector<uint32_t> h_cpu_out(N);
    for (size_t i = 0; i < N; ++i) {
        uint32_t block_idx = i / TestConfig::BLOCK_SIZE;
        h_cpu_out[i] = h_data[i] + h_block_sums[block_idx];
    }

    cuda->launchKernel("shaders/compact.ptx|propagate_block_sums_kernel",
        NUM_BLOCKS, 1, 1, TestConfig::BLOCK_SIZE, 1, 1, stream,
        d_sums, d_data, N);

    cuStreamSynchronize(stream);

    auto h_gpu_out = fromGpu(d_data, N);

    for (size_t i = 0; i < N; ++i) {
        ASSERT_EQ(h_gpu_out[i], h_cpu_out[i])
            << "Propagation mismatch at global index " << i
            << " (Block " << i / TestConfig::BLOCK_SIZE << ", Local index " << i % TestConfig::BLOCK_SIZE << ")";
    }

    cuMemFree(d_data); cuMemFree(d_sums);
}

TEST_F(CudaAlgorithmTest, FullExclusiveScanLargeAndRandom) {
    const uint32_t N = TestConfig::LARGE_ARRAY_ELEMENTS;
    std::vector<uint32_t> h_in(N);
    std::iota(h_in.begin(), h_in.end(), 1);

    std::mt19937 rng(TestConfig::SEED_INTEGRATION);
    std::shuffle(h_in.begin(), h_in.end(), rng);

    CUdeviceptr d_in = toGpu(h_in);
    CUdeviceptr d_out;
    cuMemAlloc(&d_out, N * sizeof(uint32_t));

    CUdeviceptr d_temp;
    cuMemAlloc(&d_temp, TestConfig::TEMP_BUFFER_BYTES);

    compute::algo::exclusiveScan(cuda, stream, d_in, d_out, N, d_temp);

    cuStreamSynchronize(stream);

    auto h_gpu_out = fromGpu(d_out, N);

    const uint32_t numBlocks = (N + TestConfig::BLOCK_SIZE - 1) / TestConfig::BLOCK_SIZE;
    auto h_gpu_temp = fromGpu(d_temp, numBlocks);

    std::vector<uint32_t> h_cpu_out(N);
    std::vector<uint32_t> h_cpu_block_sums(numBlocks, 0);

    uint32_t sum = 0;
    for(size_t i = 0; i < N; ++i) {
        h_cpu_out[i] = sum;
        h_cpu_block_sums[i / TestConfig::BLOCK_SIZE] += h_in[i];
        sum += h_in[i];
    }

    std::vector<uint32_t> h_cpu_scanned_blocks(numBlocks);
    uint32_t b_sum = 0;
    for(size_t i = 0; i < numBlocks; ++i) {
        h_cpu_scanned_blocks[i] = b_sum;
        b_sum += h_cpu_block_sums[i];
    }

    for(size_t i = 0; i < N; ++i) {
        ASSERT_EQ(h_gpu_out[i], h_cpu_out[i]) << "Final result mismatch at index " << i;
    }

    for(size_t i = 0; i < numBlocks; ++i) {
        ASSERT_EQ(h_gpu_temp[i], h_cpu_scanned_blocks[i]) << "Block sum mismatch at block index " << i;
    }

    cuMemFree(d_in); cuMemFree(d_out); cuMemFree(d_temp);
}

TEST_F(CudaAlgorithmTest, InPlaceScanTestLarge) {
    const uint32_t N = TestConfig::LARGE_ARRAY_ELEMENTS;
    std::vector<uint32_t> h_data(N);

    std::mt19937 rng(TestConfig::SEED_IN_PLACE);
    std::uniform_int_distribution<uint32_t> dist(TestConfig::DIST_IN_PLACE_MIN, TestConfig::DIST_IN_PLACE_MAX);
    for(size_t i = 0; i < N; ++i) {
        h_data[i] = dist(rng);
    }

    CUdeviceptr d_data = toGpu(h_data);
    CUdeviceptr d_temp;
    cuMemAlloc(&d_temp, TestConfig::TEMP_BUFFER_BYTES);

    std::vector<uint32_t> h_cpu_out(N);
    uint32_t sum = 0;
    for (size_t i = 0; i < N; ++i) {
        h_cpu_out[i] = sum;
        sum += h_data[i];
    }

    compute::algo::exclusiveScan(cuda, stream, d_data, d_data, N, d_temp);

    cuStreamSynchronize(stream);

    auto h_gpu_out = fromGpu(d_data, N);

    for (size_t i = 0; i < N; ++i) {
        ASSERT_EQ(h_gpu_out[i], h_cpu_out[i]) << "Large In-Place scan mismatch at index " << i;
    }

    cuMemFree(d_data); cuMemFree(d_temp);
}

TEST_F(Benchmark_CudaAlgorithm, FullExclusiveScan_16M) {
    const uint32_t N = TestConfig::BENCHMARK_ELEMENTS;
    std::vector<uint32_t> h_in(N);

    CUdeviceptr d_in, d_out, d_temp;
    cuMemAlloc(&d_in, N * sizeof(uint32_t));
    cuMemAlloc(&d_out, N * sizeof(uint32_t));
    cuMemAlloc(&d_temp, TestConfig::TEMP_BUFFER_BYTES);

    printf("[ BENCHMARK ] Full Recursive Exclusive Scan (%u elements)\n", N);

    for (float sparsity : TestConfig::SPARSITY_LEVELS) {
        fillSparseData(h_in, sparsity, false);
        cuMemcpyHtoD(d_in, h_in.data(), N * sizeof(uint32_t));

        auto launch = [&]() {
            compute::algo::exclusiveScan(cuda, stream, d_in, d_out, N, d_temp);
        };

        float avgMs = measureExecutionTime(launch);
        printf("  -> Sparsity %.0f%%: Avg Time = %.4f ms (Bandwidth: %.2f GB/s)\n",
            sparsity * 100.0f,
            avgMs,

            (2.0 * N * sizeof(uint32_t)) / (avgMs * 1e6));
    }

    cuMemFree(d_in); cuMemFree(d_out); cuMemFree(d_temp);
}

TEST_F(Benchmark_CudaAlgorithm, KernelPopcountScan_16M) {
    const uint32_t N = TestConfig::BENCHMARK_ELEMENTS;
    const uint32_t numBlocks = (N + TestConfig::BLOCK_SIZE - 1) / TestConfig::BLOCK_SIZE;

    std::vector<uint32_t> h_in(N);

    CUdeviceptr d_in, d_out, d_sums;
    cuMemAlloc(&d_in, N * sizeof(uint32_t));
    cuMemAlloc(&d_out, N * sizeof(uint32_t));
    cuMemAlloc(&d_sums, numBlocks * sizeof(uint32_t));

    printf("[ BENCHMARK ] Popcount First-Level Scan (%u elements)\n", N);

    for (float sparsity : TestConfig::SPARSITY_LEVELS) {
        fillSparseData(h_in, sparsity, true);
        cuMemcpyHtoD(d_in, h_in.data(), N * sizeof(uint32_t));

        auto launch = [&]() {
            cuda->launchKernel("shaders/compact.ptx|block_exclusive_scan_popc_kernel",
                numBlocks, 1, 1, TestConfig::BLOCK_SIZE, 1, 1, stream,
                d_in, d_out, d_sums, N);
        };

        float avgMs = measureExecutionTime(launch);
        printf("  -> Sparsity %.0f%% (Zeros): Avg Time = %.4f ms\n", sparsity * 100.0f, avgMs);
    }

    cuMemFree(d_in); cuMemFree(d_out); cuMemFree(d_sums);
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);

    core::Logger::init();

    if (auto logger = core::Logger::getCoreLogger()) {
    }

    return RUN_ALL_TESTS();
}
