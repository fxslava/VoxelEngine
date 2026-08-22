#pragma once

#include <gtest/gtest.h>
#include "compute/cudaManager.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cuda/voxelDecoder.h"
#include "compute/cuda/voxelTranscoderToUint4.h"
#include "support/z_fill.h"
#include "reference/cpu_voxel_encoder.h"
#include "reference/cpu_voxel_decoder.h"
#include "reference/cpu_voxel_transcoder.h"
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace test_utils {
inline void poisonBuffer(std::vector<uint8_t>& buf, uint8_t pattern = 0xCD) {
    std::fill(buf.begin(), buf.end(), pattern);
}

inline void poisonGpuBuffer(CUdeviceptr d_ptr, size_t sizeBytes, uint8_t pattern = 0xCD) {
    if (d_ptr) {
        cuMemsetD8(d_ptr, pattern, sizeBytes);
    }
}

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
    densities.assign(32768, 255);
    out_seeds.push_back(16 + 16 * 32 + 16 * 1024);
}

inline void generateEmptyChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);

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

                if (dist <= radius) densities[idx] = 255;

                if (x >= 2 && x <= 4 && y >= 2 && y <= 4 && z >= 2 && z <= 4) densities[idx] = 128;
            }
        }
    }

    int seed1 = 16 + 16 * 32 + 16 * 1024;
    int seed2 = 3 + 3 * 32 + 3 * 1024;

    densities[seed1] = 255;
    densities[seed2] = 128;

    out_seeds.push_back(static_cast<uint16_t>(seed1));
    out_seeds.push_back(static_cast<uint16_t>(seed2));
}

inline int voxelIndex(int x, int y, int z) { return z + x * 32 + y * 1024; }

inline void generateGradientBlockChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    constexpr int lo = 4, hi = 27;

    for (int y = lo; y <= hi; ++y) {
        for (int x = lo; x <= hi; ++x) {
            for (int z = lo; z <= hi; ++z) {
                densities[voxelIndex(x, y, z)] = static_cast<uint8_t>(100 + (z - lo) * 5);
            }
        }
    }

    out_seeds.push_back(static_cast<uint16_t>(voxelIndex(lo, lo, lo)));
}

inline void generateHollowShellChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    constexpr int lo = 4,  hi = 27;
    constexpr int clo = 10, chi = 21;

    for (int y = lo; y <= hi; ++y) {
        for (int x = lo; x <= hi; ++x) {
            for (int z = lo; z <= hi; ++z) {
                const bool inCavity = (x >= clo && x <= chi) &&
                                      (y >= clo && y <= chi) &&
                                      (z >= clo && z <= chi);
                if (!inCavity) densities[voxelIndex(x, y, z)] = 180;
            }
        }
    }

    out_seeds.push_back(static_cast<uint16_t>(voxelIndex(lo, lo, lo)));
}

inline void generateDisjointInteriorsChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);

    auto fillCube = [&](int lo, int hi, uint8_t d) {
        for (int y = lo; y <= hi; ++y)
            for (int x = lo; x <= hi; ++x)
                for (int z = lo; z <= hi; ++z)
                    densities[voxelIndex(x, y, z)] = d;
    };

    fillCube(2, 13, 111);
    fillCube(18, 29, 222);

    out_seeds.push_back(static_cast<uint16_t>(voxelIndex(2, 2, 2)));
    out_seeds.push_back(static_cast<uint16_t>(voxelIndex(18, 18, 18)));
}

struct ChunkClassification {
    uint32_t geometry[32][32] = {};
    uint32_t interior[32][32] = {};
    uint32_t shell[32][32]    = {};
    uint32_t solidCount    = 0;
    uint32_t interiorCount = 0;
    uint32_t shellCount    = 0;
};

inline ChunkClassification classifyChunk(const std::vector<uint8_t>& densities, size_t chunkOffset = 0) {
    ChunkClassification c;

    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            uint32_t column = 0;
            for (int z = 0; z < 32; ++z) {
                if (densities[chunkOffset + voxelIndex(x, y, z)] > 0) column |= (1u << z);
            }
            c.geometry[y][x] = column;
        }
    }

    auto at = [&](int y, int x) -> uint32_t {
        return (x >= 0 && x < 32 && y >= 0 && y < 32) ? c.geometry[y][x] : 0u;
    };

    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            const uint32_t g = c.geometry[y][x];

            const uint32_t interior = g & (g << 1) & (g >> 1)
                                        & at(y, x - 1) & at(y, x + 1)
                                        & at(y - 1, x) & at(y + 1, x);

            c.interior[y][x] = interior;
            c.shell[y][x]    = g & ~interior;

            c.solidCount    += static_cast<uint32_t>(zfill::popCount(g));
            c.interiorCount += static_cast<uint32_t>(zfill::popCount(interior));
            c.shellCount    += static_cast<uint32_t>(zfill::popCount(g & ~interior));
        }
    }

    return c;
}

inline void interiorDensityRange(const std::vector<uint8_t>& densities,
                                 const ChunkClassification& c,
                                 uint8_t& outMin, uint8_t& outMax,
                                 size_t chunkOffset = 0) {
    outMin = 255;
    outMax = 0;
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            uint32_t m = c.interior[y][x];
            while (m) {
                const int z = zfill::countrZero(m);
                m &= ~(1u << z);
                const uint8_t d = densities[chunkOffset + voxelIndex(x, y, z)];
                if (d < outMin) outMin = d;
                if (d > outMax) outMax = d;
            }
        }
    }
}

struct VolumeSeedRecord {
    uint16_t voxelIndex = 0;
    uint8_t density = 0;
    uint8_t flags = 0;
};

inline const compute::VoxelChunkTOCEntry& chunkTOC(const std::vector<uint8_t>& stream, uint32_t chunkIdx) {
    const auto* toc = reinterpret_cast<const compute::VoxelChunkTOCEntry*>(
        stream.data() + sizeof(compute::VoxelBitstreamHeader));
    return toc[chunkIdx];
}

inline std::vector<VolumeSeedRecord> readVolumeRecords(const std::vector<uint8_t>& stream, uint32_t chunkIdx) {
    const compute::VoxelChunkTOCEntry& e = chunkTOC(stream, chunkIdx);

    std::vector<VolumeSeedRecord> out;
    const uint16_t* words = reinterpret_cast<const uint16_t*>(stream.data() + e.dataOffset + e.chunkZ);
    for (uint32_t i = 0; i < e.chunkY; ++i) {
        VolumeSeedRecord r;
        r.voxelIndex = words[i * 2 + 0];
        r.density    = static_cast<uint8_t>(words[i * 2 + 1] & 0xFF);
        r.flags      = static_cast<uint8_t>(words[i * 2 + 1] >> 8);
        out.push_back(r);
    }
    return out;
}

class VoxelCodecTestBase : public ::testing::Test {
protected:
    CudaManager* cuda = nullptr;

    void SetUp() override {
        cuda = new CudaManager();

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

    CUdeviceptr allocAndCopy(const std::vector<uint8_t>& hostData) {
        CUdeviceptr ptr;
        cuMemAlloc(&ptr, hostData.size());
        cuMemcpyHtoDAsync(ptr, hostData.data(), hostData.size(), cuda->getMainStream());
        cuStreamSynchronize(cuda->getMainStream());
        return ptr;
    }

    std::vector<uint8_t> downloadFromGpu(CUdeviceptr ptr, size_t sizeBytes) {
        std::vector<uint8_t> hostData(sizeBytes);
        cuMemcpyDtoH(hostData.data(), ptr, sizeBytes);
        return hostData;
    }

    std::vector<uint8_t> downloadBitstream(compute::VoxelEncoder& encoder) {
        const uint32_t size = encoder.getCompressedSizeBytes();
        std::vector<uint8_t> stream(size);
        encoder.copyBitstreamToHost(stream.data(), size);
        return stream;
    }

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

}
