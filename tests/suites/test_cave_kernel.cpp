#include <gtest/gtest.h>

#include "compute/cudaManager.h"
#include "compute/svo/caveContracts.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/svoManager.h"

#include <DirectXMath.h>
#include <cmath>
#include <cstdint>
#include <vector>

using compute::svo::CaveGpuParams;
using compute::svo::RockChunkParams;
using compute::svo::SVO_PAGE_DIM;

namespace {
constexpr int   kDim       = static_cast<int>(SVO_PAGE_DIM);
constexpr float kIsoValue  = 127.0f;
constexpr float kVoxelSize = 1.0f;
constexpr float kBand      = 2.0f * kVoxelSize;

constexpr float kWorldMinX = -16.0f;
constexpr float kWorldMinY = -8.0f;
constexpr float kWorldMinZ = -16.0f;

inline size_t voxelIndex(int x, int y, int z) {
    return static_cast<size_t>(y) * (kDim * kDim) + static_cast<size_t>(z) * kDim + x;
}

inline DirectX::XMFLOAT3 voxelWorld(int x, int y, int z) {
    return { kWorldMinX + x * kVoxelSize,
             kWorldMinY + y * kVoxelSize,
             kWorldMinZ + z * kVoxelSize };
}

inline float distanceTo(const DirectX::XMFLOAT3& p, const DirectX::XMFLOAT3& centre) {
    const float dx = p.x - centre.x;
    const float dy = p.y - centre.y;
    const float dz = p.z - centre.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

}

class CaveKernelTest : public ::testing::Test {
protected:
    CudaManager* cuda = nullptr;

    CUdeviceptr d_pool      = 0;
    CUdeviceptr d_chunkList = 0;

    std::vector<uint8_t> h_pool;

    void SetUp() override {
        cuda = new CudaManager();

        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device.";
        }

        const size_t pageBytes = static_cast<size_t>(kDim) * kDim * kDim;
        h_pool.assign(pageBytes, 0u);

        ASSERT_EQ(cuMemAlloc(&d_pool, pageBytes), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&d_chunkList, sizeof(RockChunkParams)), CUDA_SUCCESS);

        RockChunkParams chunk{};
        chunk.cx = 0; chunk.cy = 0; chunk.cz = 0; chunk._pad = 0;
        chunk.pageIndex = 0;
        chunk._pad2 = 0;
        ASSERT_EQ(cuMemcpyHtoD(d_chunkList, &chunk, sizeof(chunk)), CUDA_SUCCESS);
    }

    void TearDown() override {
        if (d_pool)      cuMemFree(d_pool);
        if (d_chunkList) cuMemFree(d_chunkList);
        d_pool = d_chunkList = 0;

        if (cuda) {
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
    }

    CaveGpuParams makeParams(float radius,
                             const DirectX::XMFLOAT3& centre,
                             float blendRadius = 0.0f,
                             core::VoxelBlendMode mode = core::VoxelBlendMode::Subtract) const {
        CaveGpuParams p{};
        p.blendMode = static_cast<uint32_t>(mode);

        p.worldToLocal[0]  = 1.0f; p.worldToLocal[1]  = 0.0f; p.worldToLocal[2]  = 0.0f;
        p.worldToLocal[3]  = -centre.x;
        p.worldToLocal[4]  = 0.0f; p.worldToLocal[5]  = 1.0f; p.worldToLocal[6]  = 0.0f;
        p.worldToLocal[7]  = -centre.y;
        p.worldToLocal[8]  = 0.0f; p.worldToLocal[9]  = 0.0f; p.worldToLocal[10] = 1.0f;
        p.worldToLocal[11] = -centre.z;

        p.radius      = radius;
        p.centreX     = 0.0f;
        p.centreY     = 0.0f;
        p.centreZ     = 0.0f;
        p.blendRadius = blendRadius;
        p.lipschitz   = 1.0f;
        p.bandMetres  = kBand;
        return p;
    }

    void fillSolid() { h_pool.assign(h_pool.size(), 255u); }

    void uploadPool() {
        ASSERT_EQ(cuMemcpyHtoD(d_pool, h_pool.data(), h_pool.size()), CUDA_SUCCESS);
    }

    void runKernel(const CaveGpuParams& params) {
        cuda->launchKernel("shaders/cave.ptx|cave_apply_kernel",
            1, 1, 1,
            SVO_PAGE_DIM, SVO_PAGE_DIM, 1,
            0,
            d_chunkList, 1u,
            d_pool, static_cast<uint32_t>(SVO_PAGE_DIM),
            kWorldMinX, kWorldMinY, kWorldMinZ,
            kVoxelSize,
            params
        );

        ASSERT_EQ(cuStreamSynchronize(0), CUDA_SUCCESS);
        ASSERT_EQ(cuMemcpyDtoH(h_pool.data(), d_pool, h_pool.size()), CUDA_SUCCESS);
    }
};

TEST_F(CaveKernelTest, SolidBlockGainsAVoid) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const float radius = 8.0f;

    fillSolid();
    uploadPool();
    runKernel(makeParams(radius, centre));

    size_t checked = 0;
    for (int y = 0; y < kDim; ++y) {
        for (int z = 0; z < kDim; ++z) {
            for (int x = 0; x < kDim; ++x) {
                const float d = distanceTo(voxelWorld(x, y, z), centre);

                if (d < radius - kBand) {
                    const uint8_t density = h_pool[voxelIndex(x, y, z)];
                    EXPECT_LE(static_cast<float>(density), kIsoValue)
                        << "voxel (" << x << ", " << y << ", " << z << ") is "
                        << static_cast<int>(density) << " at distance " << d
                        << " -- inside the void but still solid. A max() here "
                           "instead of min() welds the cave shut.";
                    ++checked;
                }
            }
        }
    }
    EXPECT_GT(checked, 0u) << "the test carved nothing; the radius is too small to sample";
}

TEST_F(CaveKernelTest, TheWorldOutsideTheVoidSurvives) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const float radius = 6.0f;

    fillSolid();
    uploadPool();
    runKernel(makeParams(radius, centre));

    size_t checked = 0;
    for (int y = 0; y < kDim; ++y) {
        for (int z = 0; z < kDim; ++z) {
            for (int x = 0; x < kDim; ++x) {
                const float d = distanceTo(voxelWorld(x, y, z), centre);

                if (d > radius + kBand) {
                    const uint8_t density = h_pool[voxelIndex(x, y, z)];
                    EXPECT_EQ(density, 255u)
                        << "voxel (" << x << ", " << y << ", " << z << ") at distance "
                        << d << " lost density it should never have been offered. "
                           "Subtracting the un-negated field erases the world "
                           "outside the void rather than inside it.";
                    ++checked;
                }
            }
        }
    }
    EXPECT_GT(checked, 0u);
}

TEST_F(CaveKernelTest, TheCrossingLandsOnTheAnalyticRadius) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const float radius = 9.0f;

    fillSolid();
    uploadPool();
    runKernel(makeParams(radius, centre));

    const int cx = static_cast<int>((centre.x - kWorldMinX) / kVoxelSize);
    const int cy = static_cast<int>((centre.y - kWorldMinY) / kVoxelSize);
    const int cz = static_cast<int>((centre.z - kWorldMinZ) / kVoxelSize);

    float crossing = -1.0f;
    for (int x = cx; x + 1 < kDim; ++x) {
        const float a = static_cast<float>(h_pool[voxelIndex(x,     cy, cz)]);
        const float b = static_cast<float>(h_pool[voxelIndex(x + 1, cy, cz)]);

        if (a <= kIsoValue && b > kIsoValue) {
            const float t = (kIsoValue - a) / (b - a);
            crossing = distanceTo(voxelWorld(x, cy, cz), centre) + t * kVoxelSize;
            break;
        }
    }

    ASSERT_GE(crossing, 0.0f) << "no air-to-solid crossing found along +X";

    EXPECT_NEAR(crossing, radius, 0.5f * kVoxelSize);
}

TEST_F(CaveKernelTest, CarvingAirAddsNothing) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };

    h_pool.assign(h_pool.size(), 0u);
    uploadPool();
    runKernel(makeParams(8.0f, centre));

    for (size_t i = 0; i < h_pool.size(); ++i) {
        ASSERT_EQ(h_pool[i], 0u)
            << "voxel " << i << " became " << static_cast<int>(h_pool[i])
            << "; subtraction must never add density.";
    }
}

TEST_F(CaveKernelTest, OverlappingCavesBothCut) {
    fillSolid();
    uploadPool();

    const DirectX::XMFLOAT3 left { -4.0f, 0.0f, 0.0f };
    const DirectX::XMFLOAT3 right{  4.0f, 0.0f, 0.0f };

    runKernel(makeParams(6.0f, left));

    uploadPool();
    runKernel(makeParams(6.0f, right));

    const auto isAir = [&](const DirectX::XMFLOAT3& p) {
        const int x = static_cast<int>((p.x - kWorldMinX) / kVoxelSize);
        const int y = static_cast<int>((p.y - kWorldMinY) / kVoxelSize);
        const int z = static_cast<int>((p.z - kWorldMinZ) / kVoxelSize);
        return static_cast<float>(h_pool[voxelIndex(x, y, z)]) <= kIsoValue;
    };

    EXPECT_TRUE(isAir(left))  << "the first cave was filled back in by the second";
    EXPECT_TRUE(isAir(right)) << "the second cave was never cut";
}

TEST_F(CaveKernelTest, UnionIntoSolidChangesNothing) {
    fillSolid();
    uploadPool();
    runKernel(makeParams(8.0f, { 0.0f, 0.0f, 0.0f }, 0.0f, core::VoxelBlendMode::Union));

    for (size_t i = 0; i < h_pool.size(); ++i) {
        ASSERT_EQ(h_pool[i], 255u)
            << "voxel " << i << " became " << static_cast<int>(h_pool[i])
            << "; a union must never remove density.";
    }
}

TEST_F(CaveKernelTest, UnionIntoAirBuildsTheShape) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const float radius = 8.0f;

    h_pool.assign(h_pool.size(), 0u);
    uploadPool();
    runKernel(makeParams(radius, centre, 0.0f, core::VoxelBlendMode::Union));

    const int cx = static_cast<int>((centre.x - kWorldMinX) / kVoxelSize);
    const int cy = static_cast<int>((centre.y - kWorldMinY) / kVoxelSize);
    const int cz = static_cast<int>((centre.z - kWorldMinZ) / kVoxelSize);

    EXPECT_GT(static_cast<float>(h_pool[voxelIndex(cx, cy, cz)]), kIsoValue)
        << "the centre of a unioned sphere is not solid";
}

TEST_F(CaveKernelTest, IntersectionClearsEverythingOutsideTheShape) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const float radius = 8.0f;

    fillSolid();
    uploadPool();
    runKernel(makeParams(radius, centre, 0.0f, core::VoxelBlendMode::Intersect));

    size_t insideChecked = 0, outsideChecked = 0;
    for (int y = 0; y < kDim; ++y) {
        for (int z = 0; z < kDim; ++z) {
            for (int x = 0; x < kDim; ++x) {
                const float d = distanceTo(voxelWorld(x, y, z), centre);
                const uint8_t density = h_pool[voxelIndex(x, y, z)];

                if (d < radius - kBand) {
                    EXPECT_GT(static_cast<float>(density), kIsoValue)
                        << "voxel (" << x << ", " << y << ", " << z << ") at distance "
                        << d << " is inside the intersection but was cleared.";
                    ++insideChecked;
                } else if (d > radius + kBand) {
                    EXPECT_EQ(density, 0u)
                        << "voxel (" << x << ", " << y << ", " << z << ") at distance "
                        << d << " survived an intersection that does not contain it. "
                           "The kernel skipped it -- see densityCsgVisitsWholeChunk().";
                    ++outsideChecked;
                }
            }
        }
    }

    EXPECT_GT(insideChecked,  0u);
    EXPECT_GT(outsideChecked, 0u) << "no far voxels sampled; the test proves nothing";
}

TEST_F(CaveKernelTest, SmoothSubtractionKeepsBothInvariants) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const float radius = 7.0f;
    const float blend  = 2.0f;

    fillSolid();
    uploadPool();
    runKernel(makeParams(radius, centre, blend, core::VoxelBlendMode::SmoothSubtract));

    for (int y = 0; y < kDim; ++y) {
        for (int z = 0; z < kDim; ++z) {
            for (int x = 0; x < kDim; ++x) {
                const float d = distanceTo(voxelWorld(x, y, z), centre);
                const uint8_t density = h_pool[voxelIndex(x, y, z)];

                if (d < radius - kBand - blend) {
                    ASSERT_LE(static_cast<float>(density), kIsoValue)
                        << "smooth cut left solid at the centre of the void";
                }

                if (d > radius + kBand + blend) {
                    ASSERT_EQ(density, 255u)
                        << "smooth cut reached rock outside its blend radius";
                }
            }
        }
    }
}
