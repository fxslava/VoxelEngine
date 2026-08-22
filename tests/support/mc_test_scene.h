#pragma once

#include <gtest/gtest.h>

#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mc_test_scene {
constexpr uint32_t CHUNK_DIM = compute::svo::SVO_LOD_DIM[0];

constexpr int CELL_MAX = static_cast<int>(CHUNK_DIM) - 2;

constexpr int ISOVALUE = 127;

constexpr float DENSITY_SLOPE = 32.0f;

constexpr uint32_t MAX_VERTS_PER_CELL = 15;

struct alignas(8) ShellInstance {
    uint16_t x, y, z;
    uint16_t packedNormal;
};
static_assert(sizeof(ShellInstance) == 8, "ShellInstance must stay 8 bytes");

struct McVertex {
    float px, py, pz;
    float cr, cg, cb, ca;
    float u, v;
    float nx, ny, nz;
    float tx, ty, tz;
};
static_assert(sizeof(McVertex) == 60, "McVertex must match the kernel's 60-byte layout");

constexpr int kCornerOffset[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1},
    {0, 1, 0}, {1, 1, 0}, {1, 1, 1}, {0, 1, 1}
};

inline float terrainHeight(int x, int z) {
    const float fx = static_cast<float>(x);
    const float fz = static_cast<float>(z);
    return 16.0f
         + 0.30f * (fx - 16.0f)
         + 2.00f * std::sin(0.35f * fx)
         + 1.50f * std::cos(0.40f * fz)
         + 5.00f * std::sin(1.10f * fx) * std::sin(0.95f * fz);
}

inline uint8_t encodeDensity(float signedDistance) {
    const int magnitude = static_cast<int>(std::lround(std::fabs(signedDistance) * DENSITY_SLOPE));
    if (signedDistance >= 0.0f) {
        return static_cast<uint8_t>(std::clamp(ISOVALUE + 1 + magnitude, 128, 255));
    }
    return static_cast<uint8_t>(std::clamp(ISOVALUE - 1 - magnitude, 0, 126));
}

inline size_t voxelIndex(int x, int y, int z) {
    const int dim = static_cast<int>(CHUNK_DIM);
    return static_cast<size_t>(y) * dim * dim + static_cast<size_t>(z) * dim + static_cast<size_t>(x);
}

inline std::vector<uint8_t> buildHeightmapDensities() {
    const int dim = static_cast<int>(CHUNK_DIM);
    std::vector<uint8_t> densities(static_cast<size_t>(dim) * dim * dim, 0);

    for (int z = 0; z < dim; ++z) {
        for (int x = 0; x < dim; ++x) {
            const float h = terrainHeight(x, z);
            for (int y = 0; y < dim; ++y) {
                densities[voxelIndex(x, y, z)] = encodeDensity(h - static_cast<float>(y));
            }
        }
    }
    return densities;
}

inline bool solidAt(const std::vector<uint8_t>& densities, int x, int y, int z) {
    return static_cast<int>(densities[voxelIndex(x, y, z)]) > ISOVALUE;
}

inline uint32_t cubeIndexAt(const std::vector<uint8_t>& densities, int cx, int cy, int cz) {
    uint32_t mask = 0;
    for (int i = 0; i < 8; ++i) {
        if (solidAt(densities, cx + kCornerOffset[i][0], cy + kCornerOffset[i][1], cz + kCornerOffset[i][2])) {
            mask |= (1u << i);
        }
    }
    return mask;
}

inline std::vector<ShellInstance> collectActiveCells(const std::vector<uint8_t>& densities) {
    std::vector<ShellInstance> cells;
    for (int y = 0; y <= CELL_MAX; ++y) {
        for (int z = 0; z <= CELL_MAX; ++z) {
            for (int x = 0; x <= CELL_MAX; ++x) {
                const uint32_t idx = cubeIndexAt(densities, x, y, z);
                if (idx == 0u || idx == 255u) continue;
                cells.push_back({ static_cast<uint16_t>(x),
                                  static_cast<uint16_t>(y),
                                  static_cast<uint16_t>(z), 0u });
            }
        }
    }
    return cells;
}

inline void uploadSinglePage(CudaManager* cuda,
                             compute::svo::SvoManager& svo,
                             const std::vector<uint8_t>& densities) {
    compute::svo::SvoWorldConfig config{};
    config.worldMin = { 0.0f, 0.0f, 0.0f };
    config.worldMax = { static_cast<float>(CHUNK_DIM),
                        static_cast<float>(CHUNK_DIM),
                        static_cast<float>(CHUNK_DIM) };
    config.gridX = config.gridY = config.gridZ = 1;

    ASSERT_TRUE(svo.initialize(cuda,  1, config));

    compute::svo::PageHandle* page = svo.allocPage(0, 0, 0);
    ASSERT_NE(page, nullptr);

    CUstream stream = cuda->getAsyncStream();
    const CUdeviceptr pagePtr = svo.getVoxelPool(0) +
        static_cast<size_t>(page->pageIndex) * compute::svo::getLodPageBytes(0);
    ASSERT_EQ(cuMemcpyHtoDAsync(pagePtr, densities.data(), densities.size(), stream), CUDA_SUCCESS);

    svo.flushTableToGPU(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
}

}
