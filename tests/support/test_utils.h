#pragma once

#include <gtest/gtest.h>
#include "compute/cudaManager.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cuda/voxelDecoder.h"
#include "compute/cuda/voxelTranscoderToUint4.h"
#include "reference/cpu_voxel_encoder.h"
#include "reference/cpu_voxel_decoder.h"
#include "reference/cpu_voxel_transcoder.h"
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace test_utils {

// ===========================================================================
// MEMORY POISONING UTILITIES (BUFFER POISONING)
// ===========================================================================

// Fills a CPU vector with the "poison" pattern (0xCD = 205)
inline void poisonBuffer(std::vector<uint8_t>& buf, uint8_t pattern = 0xCD) {
    std::fill(buf.begin(), buf.end(), pattern);
}

// Fills a GPU buffer with the "poison" pattern
inline void poisonGpuBuffer(CUdeviceptr d_ptr, size_t sizeBytes, uint8_t pattern = 0xCD) {
    if (d_ptr) {
        cuMemsetD8(d_ptr, pattern, sizeBytes);
    }
}

// ===========================================================================
// TOPOLOGY GENERATORS
// ===========================================================================

inline void generateHeightmapChunk(int offsetX, int offsetY, std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    int seedZ = -1;

    auto getHeight = [&](int px, int py) -> int {
        float gx = offsetX * 32.0f + px;
        float gy = offsetY * 32.0f + py;
        float h = std::sin(gx * 0.1f) * 4.0f + 
                  std::cos(gy * 0.1f) * 4.0f + 
                  std::sin((gx + gy) * 0.05f) * 3.0f + 16.0f;
        return std::clamp(static_cast<int>(h), 1, 30);
    };

    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            int z_curr = getHeight(x, y);
            int z_min = z_curr;
            z_min = std::min(z_min, getHeight(x - 1, y));
            z_min = std::min(z_min, getHeight(x + 1, y));
            z_min = std::min(z_min, getHeight(x, y - 1));
            z_min = std::min(z_min, getHeight(x, y + 1));

            for (int z = z_min; z <= z_curr; ++z) {
                int idx = z + x * 32 + y * 1024;
                densities[idx] = (z == z_curr) ? 200 : 250; 
            }

            if (x == 16 && y == 16) seedZ = z_curr;
        }
    }

    int seedIdx = seedZ + 16 * 32 + 16 * 1024;
    out_seeds.push_back(static_cast<uint16_t>(seedIdx));
}

inline void generateSolidChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 255); // A solid monolithic cube
    out_seeds.push_back(16 + 16 * 32 + 16 * 1024); // A single seed at the very center
}

inline void generateEmptyChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0); // Pure air
    // No seeds!
}

inline void generateComplexTopologyChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    int centerX = 16, centerY = 16, centerZ = 16;
    float radius = 12.0f;

    for (int z = 0; z < 32; ++z) {
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < 32; ++x) {
                float dist = std::sqrt(std::pow(x - centerX, 2) + std::pow(y - centerY, 2) + std::pow(z - centerZ, 2));
                int idx = z + x * 32 + y * 1024;
                
                // The main sphere
                if (dist <= radius) densities[idx] = 255;
                
                // The "floating island"
                if (x >= 2 && x <= 4 && y >= 2 && y <= 4 && z >= 2 && z <= 4) densities[idx] = 128;
            }
        }
    }
    
    // Two seeds for the two disconnected pieces of rock
    int seed1 = 16 + 16 * 32 + 16 * 1024; 
    int seed2 = 3 + 3 * 32 + 3 * 1024;    
    
    densities[seed1] = 255;
    densities[seed2] = 128;

    out_seeds.push_back(static_cast<uint16_t>(seed1));
    out_seeds.push_back(static_cast<uint16_t>(seed2));
}

// ===========================================================================
// BASE FIXTURE (the universal foundation for all tests)
// ===========================================================================

class VoxelCodecTestBase : public ::testing::Test {
protected:
    CudaManager* cuda = nullptr;

    void SetUp() override {
        cuda = new CudaManager();

        // Every assertion in these suites compares GPU output against the CPU
        // reference, so without a device there is nothing to verify. Skip rather
        // than fail: GitHub-hosted Windows runners have no NVIDIA GPU, and a
        // hard failure there would make CI permanently red for an environmental
        // reason. CI asserts separately that tests actually ran on GPU runners.
        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device "
                            "(CudaManager::initialize() failed). GPU kernel "
                            "validation cannot run headless.";
        }
    }

    void TearDown() override {
        if (cuda) {
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
    }

    // --- GPU Memory Helpers ---
    
    CUdeviceptr allocAndCopy(const std::vector<uint8_t>& hostData) {
        CUdeviceptr ptr;
        cuMemAlloc(&ptr, hostData.size());
        cuMemcpyHtoD(ptr, hostData.data(), hostData.size());
        return ptr;
    }

    std::vector<uint8_t> downloadFromGpu(CUdeviceptr ptr, size_t sizeBytes) {
        std::vector<uint8_t> hostData(sizeBytes);
        cuMemcpyDtoH(hostData.data(), ptr, sizeBytes);
        return hostData;
    }
    
    // --- Validation Helper ---

    // Compares two voxel arrays and prints nice human-readable coordinates on mismatch
    void expectVoxelsMatch(const std::vector<uint8_t>& expected, const std::vector<uint8_t>& actual, const std::string& name = "Data") {
        ASSERT_EQ(expected.size(), actual.size()) << name << " size mismatch!";
        size_t mismatchCount = 0;
        
        for (size_t i = 0; i < expected.size(); ++i) {
            if (expected[i] != actual[i]) {
                if (mismatchCount == 0) {
                    int c = i / 32768;
                    int rem = i % 32768;
                    int z = rem % 32;
                    int x = (rem / 32) % 32;
                    int y = rem / 1024;
                    std::cerr << "\n[ERROR] " << name << " Mismatch at Chunk " << c 
                              << " (x:" << x << ", y:" << y << ", z:" << z << "). "
                              << "Expected: " << (int)expected[i] 
                              << ", Got: " << (int)actual[i] << "\n";
                }
                mismatchCount++;
            }
        }
        EXPECT_EQ(mismatchCount, 0) << "Found " << mismatchCount << " mismatched voxels in " << name;
    }
};

} // namespace test_utils