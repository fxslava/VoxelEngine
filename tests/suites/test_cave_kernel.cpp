/**
 * @file test_cave_kernel.cpp
 * @brief The subtractive cave modifier on the GPU: does it actually REMOVE?
 *
 * This suite exists for one reason. In a uint8 density field where solid is the
 * HIGH value, subtraction is
 *
 *     density = min(current, quantise(-d))
 *
 * and there are two ways to get it one character wrong, both of which mesh
 * cleanly and neither of which looks like a CSG bug from a viewport:
 *
 *   * max() instead of min(), by analogy with the union -- the cave WELDS SHUT
 *     into a solid ball, so the author sees a boulder where they asked for a
 *     void;
 *   * min() against the un-negated distance -- everything OUTSIDE the void is
 *     erased instead of everything inside, so the world becomes a lone sphere.
 *
 * Both are checked below by assertions that the other spelling cannot pass:
 * SolidBlockGainsAVoid fails on max(), and TheWorldOutsideTheVoidSurvives fails
 * on the un-negated form. Everything else is a consequence of those two.
 *
 * The kernel is launched directly rather than through RockModifierSystem, for
 * the same reason test_rock_kernel.cpp does it: the system's job is page
 * materialisation and the canvas-seeded base field, which needs a DX12 device.
 * Here the page is filled by hand, so the field under test is exactly known and
 * every assertion is analytic.
 */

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

constexpr int   kDim       = static_cast<int>(SVO_PAGE_DIM); // 32
constexpr float kIsoValue  = 127.0f;
constexpr float kVoxelSize = 1.0f;   // one metre per voxel keeps expectations readable
constexpr float kBand      = 2.0f * kVoxelSize;

/// Non-zero on purpose: a kernel that forgot to add worldMin would still pass
/// with the origin at zero.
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

} // namespace

class CaveKernelTest : public ::testing::Test {
protected:
    CudaManager* cuda = nullptr;

    CUdeviceptr d_pool      = 0;
    CUdeviceptr d_chunkList = 0;

    std::vector<uint8_t> h_pool;

    void SetUp() override {
        cuda = new CudaManager();

        // Same policy as the other GPU suites: skip rather than fail on a
        // GPU-less runner, so CI does not go red for an environmental reason.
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

    /// A cave centred at `centre`, pure translation so the local space and the
    /// world agree up to that offset -- which is what makes the analytic
    /// expectations below exact rather than approximate.
    ///
    /// THE MODE IS EXPLICIT AND HAS NO DEFAULT OF ZERO. CaveGpuParams{} leaves
    /// blendMode at 0, which is CSG_UNION -- so a fixture that forgot to set it
    /// would have every test below silently measuring a union, and the ones
    /// that assert "the far field is untouched" would still pass. It defaults to
    /// Subtract here because that is what a cave is; the tests that want another
    /// operator say so.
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

    /// Fills the whole page with solid rock -- the state a chunk is in after
    /// being seeded from a canvas whose surface is above it.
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

// ===========================================================================
// THE TWO HEADLINE INVARIANTS
// ===========================================================================

// Solid rock, minus a sphere, leaves a hole. This is the assertion that fails
// if the kernel unions instead of subtracting: with max() every voxel here
// stays 255 and the centre reports solid.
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

                // Well inside the void: must read as air under mc.cu's `> 127`.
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

// The other half, and the one that fails if the distance is not negated: rock
// far from the void is untouched. `min(current, quantise(d))` without the sign
// flip erases everything outside instead.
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

// ===========================================================================
// THE SURFACE ITSELF
// ===========================================================================

// The isosurface has to land on the analytic sphere, not half a voxel off it.
// A cave mouth that meets the surrounding ground a voxel late is exactly the
// crack the promotion path exists to avoid.
TEST_F(CaveKernelTest, TheCrossingLandsOnTheAnalyticRadius) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const float radius = 9.0f;

    fillSolid();
    uploadPool();
    runKernel(makeParams(radius, centre));

    // March out along +X from the centre and find where the field crosses 127.
    const int cx = static_cast<int>((centre.x - kWorldMinX) / kVoxelSize);
    const int cy = static_cast<int>((centre.y - kWorldMinY) / kVoxelSize);
    const int cz = static_cast<int>((centre.z - kWorldMinZ) / kVoxelSize);

    float crossing = -1.0f;
    for (int x = cx; x + 1 < kDim; ++x) {
        const float a = static_cast<float>(h_pool[voxelIndex(x,     cy, cz)]);
        const float b = static_cast<float>(h_pool[voxelIndex(x + 1, cy, cz)]);

        if (a <= kIsoValue && b > kIsoValue) {
            // Linear interpolation, exactly as mc.cu places its vertex.
            const float t = (kIsoValue - a) / (b - a);
            crossing = distanceTo(voxelWorld(x, cy, cz), centre) + t * kVoxelSize;
            break;
        }
    }

    ASSERT_GE(crossing, 0.0f) << "no air-to-solid crossing found along +X";

    // Half a voxel of tolerance: the field is quantised to 8 bits over a
    // two-voxel band, so this is as tight as the representation allows.
    EXPECT_NEAR(crossing, radius, 0.5f * kVoxelSize);
}

// ===========================================================================
// SUBTRACTION IS ONE-WAY
// ===========================================================================

// Carving air leaves air. min() cannot raise a value, so a cave dispatched over
// a chunk that was never seeded -- which happens whenever materialisation
// succeeded but the canvas was not ready -- must produce nothing rather than a
// solid ball of "negative space".
TEST_F(CaveKernelTest, CarvingAirAddsNothing) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };

    h_pool.assign(h_pool.size(), 0u);   // all air
    uploadPool();
    runKernel(makeParams(8.0f, centre));

    for (size_t i = 0; i < h_pool.size(); ++i) {
        ASSERT_EQ(h_pool[i], 0u)
            << "voxel " << i << " became " << static_cast<int>(h_pool[i])
            << "; subtraction must never add density.";
    }
}

// Two overlapping caves must both be cut. The CAS loop re-derives its result
// from the observed byte on every attempt, so the second dispatch has to see
// the first one's work -- and the deeper cut has to win.
TEST_F(CaveKernelTest, OverlappingCavesBothCut) {
    fillSolid();
    uploadPool();

    const DirectX::XMFLOAT3 left { -4.0f, 0.0f, 0.0f };
    const DirectX::XMFLOAT3 right{  4.0f, 0.0f, 0.0f };

    runKernel(makeParams(6.0f, left));
    // The pool now holds the first cut; upload it back so the second runs on top
    // rather than on the original solid.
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

// ===========================================================================
// THE OTHER CSG OPERATORS
//
// The kernel takes its operator as a parameter now, so the same shape can
// union, subtract or intersect. These three pin the operators that the cave's
// own default never exercises.
// ===========================================================================

// Union against solid rock is the identity: max() cannot lower a value, so a
// shape unioned into ground that is already fully solid changes nothing. This
// is what the fixture accidentally measured before the mode was explicit.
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

// Union into AIR builds the shape -- the mirror of the test above, and the one
// that proves Union is doing something rather than merely not doing harm.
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

// INTERSECTION IS THE ONE THAT BREAKS THE EARLY-OUT.
//
// Every other operator is the identity far from its shape, so the kernels skip
// those voxels. Intersection evaluates min(current, air) out there, which is
// air -- so the voxels the kernel would normally skip are precisely the ones it
// must clear. A kernel that kept the usual `continue` leaves them solid and
// this test fails on the far corners of the chunk.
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
                    // Inside both operands: survives.
                    EXPECT_GT(static_cast<float>(density), kIsoValue)
                        << "voxel (" << x << ", " << y << ", " << z << ") at distance "
                        << d << " is inside the intersection but was cleared.";
                    ++insideChecked;
                } else if (d > radius + kBand) {
                    // Outside the shape: must be gone, however far away it is.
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

// ===========================================================================
// THE SMOOTH BRANCH
// ===========================================================================

// A blend radius rounds the fillet where the void meets rock. It must not break
// either headline invariant -- the interior is still air and the far field is
// still solid -- because the smooth path is a completely separate branch in
// densitySubtract() from the hard one.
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
                // Beyond the band AND the blend the smooth-max is exact, so the
                // rock is untouched.
                if (d > radius + kBand + blend) {
                    ASSERT_EQ(density, 255u)
                        << "smooth cut reached rock outside its blend radius";
                }
            }
        }
    }
}
