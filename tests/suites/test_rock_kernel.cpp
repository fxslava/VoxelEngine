/**
 * @file test_rock_kernel.cpp
 * @brief The rock modifier on the GPU: SDF sign, quantisation, and the CSG union.
 *
 * The CPU-side geometry is covered by test_rock_modifier.cpp. This suite is
 * about the half that only exists on the device, and specifically about the
 * three things that are easy to get backwards in a uint8 density field and
 * produce plausible-looking garbage rather than a crash:
 *
 *   * the SENSE of the field -- solid is the HIGH value, so a union is max();
 *     writing min() carves a hole in the terrain and still meshes cleanly;
 *   * the ISOVALUE -- mc.cu interpolates at exactly 127, so the quantisation has
 *     to put the zero crossing there and not half a voxel away;
 *   * the UNION -- the rock may never remove terrain that was already solid,
 *     which is the invariant the CAS loop in atomicBlendU8 has to preserve
 *     under any interleaving.
 *
 * The kernel is launched directly rather than through RockModifierSystem: the
 * system's job is page materialisation and terrain restore, which needs a
 * voxelised world and a heightmap. Here a page is filled by hand so the field
 * under test is exactly known and the assertions can be analytic.
 */

#include <gtest/gtest.h>

#include "compute/cudaManager.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/svoManager.h"

#include <DirectXMath.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using compute::svo::RockChunkParams;
using compute::svo::RockGpuParams;
using compute::svo::SVO_PAGE_DIM;

namespace {

constexpr int   kDim       = static_cast<int>(SVO_PAGE_DIM); // 32
constexpr float kIsoValue  = 127.0f;
constexpr float kVoxelSize = 1.0f;  // one metre per voxel keeps every expectation readable
constexpr float kBand      = 2.0f * kVoxelSize;

/// World origin of the test page. Non-zero on purpose: a kernel that forgot to
/// add worldMin would still pass with the origin at zero.
constexpr float kWorldMinX = -16.0f;
constexpr float kWorldMinY = -8.0f;
constexpr float kWorldMinZ = -16.0f;

inline size_t voxelIndex(int x, int y, int z) {
    return static_cast<size_t>(y) * (kDim * kDim) + static_cast<size_t>(z) * kDim + x;
}

/// World position of a voxel corner -- must match both the kernel and
/// VoxelRenderManager::getWorldMatrix().
inline DirectX::XMFLOAT3 voxelWorld(int x, int y, int z) {
    return { kWorldMinX + x * kVoxelSize,
             kWorldMinY + y * kVoxelSize,
             kWorldMinZ + z * kVoxelSize };
}

} // namespace

class RockKernelTest : public ::testing::Test {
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

    /// Params for a rock centred in the page, with noise disabled unless asked.
    /// A noiseless rock is an exact analytic sphere, which is what makes the
    /// surface assertions below checkable rather than approximate.
    RockGpuParams makeParams(float radius,
                             const DirectX::XMFLOAT3& centre,
                             float ridgeAmplitude = 0.0f,
                             float warpStrength   = 0.0f,
                             float blendRadius    = 0.0f) const {
        RockGpuParams p{};

        // Pure translation: world -> local is a translation by -centre.
        p.worldToLocal[0]  = 1.0f; p.worldToLocal[1]  = 0.0f; p.worldToLocal[2]  = 0.0f;
        p.worldToLocal[3]  = -centre.x;
        p.worldToLocal[4]  = 0.0f; p.worldToLocal[5]  = 1.0f; p.worldToLocal[6]  = 0.0f;
        p.worldToLocal[7]  = -centre.y;
        p.worldToLocal[8]  = 0.0f; p.worldToLocal[9]  = 0.0f; p.worldToLocal[10] = 1.0f;
        p.worldToLocal[11] = -centre.z;

        p.radius         = radius;
        p.ridgeAmplitude = ridgeAmplitude;
        p.noiseFrequency = 0.25f;
        p.warpStrength   = warpStrength;
        p.blendRadius    = blendRadius;
        p.lipschitz      = 1.0f;
        p.bandMetres     = kBand;
        p.octaves        = 4u;
        p.seed           = 1337u;
        return p;
    }

    void uploadPool() {
        ASSERT_EQ(cuMemcpyHtoD(d_pool, h_pool.data(), h_pool.size()), CUDA_SUCCESS);
    }

    void runKernel(const RockGpuParams& params) {
        cuda->launchKernel("shaders/rock.ptx|rock_apply_kernel",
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
// SDF SENSE AND QUANTISATION
// ===========================================================================

// The headline invariant: inside the sphere is solid under mc.cu's `> 127`
// test, outside is not. An inverted union (min instead of max) fails here.
TEST_F(RockKernelTest, SphereInteriorIsSolidAndExteriorIsAir) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const float radius = 8.0f;

    uploadPool();
    runKernel(makeParams(radius, centre));

    int interiorChecked = 0, exteriorChecked = 0;

    for (int y = 0; y < kDim; ++y)
    for (int z = 0; z < kDim; ++z)
    for (int x = 0; x < kDim; ++x) {
        const DirectX::XMFLOAT3 w = voxelWorld(x, y, z);
        const float d = std::sqrt((w.x - centre.x) * (w.x - centre.x) +
                                  (w.y - centre.y) * (w.y - centre.y) +
                                  (w.z - centre.z) * (w.z - centre.z)) - radius;

        const int density = h_pool[voxelIndex(x, y, z)];

        // Stay a full band away from the surface so quantisation rounding
        // cannot make the expectation ambiguous.
        if (d < -kBand) {
            EXPECT_GT(density, static_cast<int>(kIsoValue))
                << "interior voxel (" << x << "," << y << "," << z << ") must be solid";
            ++interiorChecked;
        } else if (d > kBand) {
            EXPECT_LT(density, static_cast<int>(kIsoValue))
                << "exterior voxel (" << x << "," << y << "," << z << ") must be air";
            ++exteriorChecked;
        }
    }

    EXPECT_GT(interiorChecked, 100);
    EXPECT_GT(exteriorChecked, 100);
}

// The zero crossing has to sit at 127, because that is where mc.cu interpolates.
// A half-voxel offset here shifts the whole meshed surface.
TEST_F(RockKernelTest, DensityCrossesTheIsovalueAtTheAnalyticSurface) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const float radius = 8.0f;

    uploadPool();
    runKernel(makeParams(radius, centre));

    // Walk +x from the centre and find where the field crosses 127.
    const int cy = static_cast<int>((centre.y - kWorldMinY) / kVoxelSize);
    const int cz = static_cast<int>((centre.z - kWorldMinZ) / kVoxelSize);
    const int cx = static_cast<int>((centre.x - kWorldMinX) / kVoxelSize);

    int crossing = -1;
    for (int x = cx; x < kDim - 1; ++x) {
        const int a = h_pool[voxelIndex(x, cy, cz)];
        const int b = h_pool[voxelIndex(x + 1, cy, cz)];
        if (a > kIsoValue && b <= kIsoValue) { crossing = x; break; }
    }

    ASSERT_GE(crossing, 0) << "no isosurface crossing found along +x";

    // The crossing voxel must bracket the analytic radius.
    const float crossWorldX = voxelWorld(crossing, cy, cz).x;
    EXPECT_NEAR(crossWorldX - centre.x, radius, 1.5f * kVoxelSize);
}

// Deep interior must saturate rather than plateau just above the isovalue --
// otherwise a coarser LOD's box filter drags it back under 127 and the rock
// thins out with distance.
TEST_F(RockKernelTest, DeepInteriorSaturates) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };

    uploadPool();
    runKernel(makeParams(10.0f, centre));

    const int cx = static_cast<int>((centre.x - kWorldMinX) / kVoxelSize);
    const int cy = static_cast<int>((centre.y - kWorldMinY) / kVoxelSize);
    const int cz = static_cast<int>((centre.z - kWorldMinZ) / kVoxelSize);

    EXPECT_EQ(static_cast<int>(h_pool[voxelIndex(cx, cy, cz)]), 255);
}

// ===========================================================================
// CSG UNION
// ===========================================================================

// The invariant the CAS loop exists to preserve: a union may only ever add
// solid. Pre-fill the page with solid terrain and confirm the rock never
// lowers a single voxel.
TEST_F(RockKernelTest, UnionNeverRemovesExistingTerrain) {
    // Solid slab across the bottom half of the page, exactly as the voxeliser
    // would leave it: hard 255 below, hard 0 above.
    for (int y = 0; y < kDim; ++y)
    for (int z = 0; z < kDim; ++z)
    for (int x = 0; x < kDim; ++x) {
        h_pool[voxelIndex(x, y, z)] = (y < kDim / 2) ? 255u : 0u;
    }

    const std::vector<uint8_t> before = h_pool;

    // A rock straddling the slab surface, so the interesting case -- rock air
    // over terrain solid -- actually occurs.
    const DirectX::XMFLOAT3 centre{ 0.0f, kWorldMinY + (kDim / 2) * kVoxelSize, 0.0f };

    uploadPool();
    runKernel(makeParams(7.0f, centre));

    for (size_t i = 0; i < h_pool.size(); ++i) {
        EXPECT_GE(static_cast<int>(h_pool[i]), static_cast<int>(before[i]))
            << "union lowered the density at linear index " << i
            << " (max() semantics violated)";
    }
}

// The rock must actually add something -- a test that only checks "never
// removes" would pass on a kernel that did nothing at all.
TEST_F(RockKernelTest, UnionAddsTheRockAboveTheTerrain) {
    for (int y = 0; y < kDim; ++y)
    for (int z = 0; z < kDim; ++z)
    for (int x = 0; x < kDim; ++x) {
        h_pool[voxelIndex(x, y, z)] = (y < kDim / 2) ? 255u : 0u;
    }

    const DirectX::XMFLOAT3 centre{ 0.0f, kWorldMinY + (kDim / 2) * kVoxelSize, 0.0f };

    uploadPool();
    runKernel(makeParams(7.0f, centre));

    // Just above the slab, at the rock's centre column: was air, must now be solid.
    const int cx = static_cast<int>((centre.x - kWorldMinX) / kVoxelSize);
    const int cz = static_cast<int>((centre.z - kWorldMinZ) / kVoxelSize);

    EXPECT_GT(static_cast<int>(h_pool[voxelIndex(cx, kDim / 2 + 2, cz)]),
              static_cast<int>(kIsoValue));
}

// Re-applying the same rock must change nothing. max() is idempotent, and the
// CAS loop must not turn it into an accumulate -- which is exactly the bug a
// naive read-add-write would introduce.
TEST_F(RockKernelTest, RepeatedApplicationIsIdempotent) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const RockGpuParams params = makeParams(8.0f, centre, 0.4f, 1.0f);

    uploadPool();
    runKernel(params);
    const std::vector<uint8_t> once = h_pool;

    runKernel(params); // pool already holds the first result
    EXPECT_EQ(h_pool, once);
}

// ===========================================================================
// NOISE
// ===========================================================================

// Ridged noise and domain warp have to actually perturb the surface, or the
// "rock" is a billiard ball. Compares the meshable surface against a noiseless
// sphere of the same radius.
TEST_F(RockKernelTest, NoiseDisplacesTheSurface) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };

    uploadPool();
    runKernel(makeParams(8.0f, centre, 0.0f, 0.0f));
    const std::vector<uint8_t> smooth = h_pool;

    std::fill(h_pool.begin(), h_pool.end(), 0u);
    uploadPool();
    runKernel(makeParams(8.0f, centre, 0.45f, 1.5f));

    size_t differing = 0;
    for (size_t i = 0; i < h_pool.size(); ++i) {
        if (h_pool[i] != smooth[i]) ++differing;
    }

    EXPECT_GT(differing, 200u) << "ridged noise and warp left the sphere unchanged";
}

// Different seeds must give different rocks; the same seed must reproduce.
TEST_F(RockKernelTest, SeedIsDeterministicAndDecorrelating) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };

    RockGpuParams a = makeParams(8.0f, centre, 0.45f, 1.0f);
    a.seed = 11u;

    RockGpuParams b = a;
    b.seed = 9001u;

    uploadPool();
    runKernel(a);
    const std::vector<uint8_t> first = h_pool;

    std::fill(h_pool.begin(), h_pool.end(), 0u);
    uploadPool();
    runKernel(a);
    EXPECT_EQ(h_pool, first) << "same seed must reproduce the same rock";

    std::fill(h_pool.begin(), h_pool.end(), 0u);
    uploadPool();
    runKernel(b);
    EXPECT_NE(h_pool, first) << "different seeds must produce different rocks";
}

// ===========================================================================
// TRANSFORM RESOLUTION
//
// These drive makeRockGpuParams -- the real production conversion -- rather than
// hand-built matrices, so a transpose or an axis swap in it is caught here
// instead of being discovered as a rock that points the wrong way.
// ===========================================================================

/// Extent of the solid region along each world axis, in voxels.
static void measureSolidExtent(const std::vector<uint8_t>& pool,
                               int& outX, int& outY, int& outZ) {
    int minX = kDim, maxX = -1, minY = kDim, maxY = -1, minZ = kDim, maxZ = -1;

    for (int y = 0; y < kDim; ++y)
    for (int z = 0; z < kDim; ++z)
    for (int x = 0; x < kDim; ++x) {
        if (pool[voxelIndex(x, y, z)] <= kIsoValue) continue;
        minX = std::min(minX, x); maxX = std::max(maxX, x);
        minY = std::min(minY, y); maxY = std::max(maxY, y);
        minZ = std::min(minZ, z); maxZ = std::max(maxZ, z);
    }

    outX = (maxX < 0) ? 0 : (maxX - minX + 1);
    outY = (maxY < 0) ? 0 : (maxY - minY + 1);
    outZ = (maxZ < 0) ? 0 : (maxZ - minZ + 1);
}

// A rock stretched 2x along local X must come out twice as wide as it is tall.
TEST_F(RockKernelTest, NonUniformScaleStretchesTheCorrectAxis) {
    core::VoxelRockComponent rock;
    rock.radius         = 4.0f;
    rock.ridgeAmplitude = 0.0f;
    rock.warpStrength   = 0.0f;

    core::transform xf;
    xf.position = { 0.0f, 0.0f, 0.0f };
    xf.scale    = { 2.0f, 1.0f, 1.0f };

    uploadPool();
    runKernel(compute::svo::makeRockGpuParams(rock, xf, kVoxelSize));

    int ex = 0, ey = 0, ez = 0;
    measureSolidExtent(h_pool, ex, ey, ez);

    ASSERT_GT(ex, 0);
    EXPECT_NEAR(static_cast<float>(ex), 2.0f * static_cast<float>(ey), 3.0f);
    EXPECT_NEAR(static_cast<float>(ey), static_cast<float>(ez), 2.0f);
}

// Rotating that same stretched rock 90 degrees about Z must swap the long axis
// from world X to world Y. A transposed matrix rotates the other way and fails
// here; the previous test alone would not notice.
TEST_F(RockKernelTest, RotationReorientsTheStretchedAxis) {
    core::VoxelRockComponent rock;
    rock.radius         = 4.0f;
    rock.ridgeAmplitude = 0.0f;
    rock.warpStrength   = 0.0f;

    core::transform xf;
    xf.position = { 0.0f, 0.0f, 0.0f };
    xf.scale    = { 2.0f, 1.0f, 1.0f };
    xf.rotation = { 0.0f, 0.0f, 1.5707963f }; // +90 deg about Z

    uploadPool();
    runKernel(compute::svo::makeRockGpuParams(rock, xf, kVoxelSize));

    int ex = 0, ey = 0, ez = 0;
    measureSolidExtent(h_pool, ex, ey, ez);

    ASSERT_GT(ey, 0);
    EXPECT_GT(ey, ex) << "the long axis should now run along world Y";
    EXPECT_NEAR(static_cast<float>(ey), 2.0f * static_cast<float>(ex), 3.0f);
}

// Translation has to be applied in world space, not local: a rock authored away
// from the origin must appear there.
TEST_F(RockKernelTest, TranslationPlacesTheRockInWorldSpace) {
    core::VoxelRockComponent rock;
    rock.radius         = 3.0f;
    rock.ridgeAmplitude = 0.0f;
    rock.warpStrength   = 0.0f;

    core::transform xf;
    xf.position = { 5.0f, 2.0f, -4.0f };

    uploadPool();
    runKernel(compute::svo::makeRockGpuParams(rock, xf, kVoxelSize));

    // Centre voxel of the authored position must be solid...
    const int cx = static_cast<int>((xf.position.x - kWorldMinX) / kVoxelSize);
    const int cy = static_cast<int>((xf.position.y - kWorldMinY) / kVoxelSize);
    const int cz = static_cast<int>((xf.position.z - kWorldMinZ) / kVoxelSize);

    ASSERT_GE(cx, 0); ASSERT_LT(cx, kDim);
    EXPECT_GT(static_cast<int>(h_pool[voxelIndex(cx, cy, cz)]), static_cast<int>(kIsoValue));

    // ...and the page origin, well outside a radius-3 rock, must not be.
    EXPECT_LE(static_cast<int>(h_pool[voxelIndex(0, 0, 0)]), static_cast<int>(kIsoValue));
}

TEST_F(RockKernelTest, SingularTransformIsReported) {
    core::VoxelRockComponent rock;
    core::transform xf;
    xf.scale = { 1.0f, 0.0f, 1.0f }; // collapsed

    bool singular = false;
    compute::svo::makeRockGpuParams(rock, xf, kVoxelSize, &singular);
    EXPECT_TRUE(singular);
}

// The CPU bounds in rockModifier.cpp promise the field reaches no further than
// radius*(1+ridgeAmplitude) + warpStrength. If the kernel exceeds that, the
// chunk selection is too small and rocks get sliced at chunk planes -- so the
// promise is verified against the kernel rather than assumed.
TEST_F(RockKernelTest, FieldStaysInsideTheAdvertisedReach) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 0.0f, 0.0f };
    const float radius = 6.0f, ridge = 0.5f, warp = 2.0f;

    uploadPool();
    runKernel(makeParams(radius, centre, ridge, warp));

    const float reach = radius * (1.0f + ridge) + warp;

    for (int y = 0; y < kDim; ++y)
    for (int z = 0; z < kDim; ++z)
    for (int x = 0; x < kDim; ++x) {
        if (h_pool[voxelIndex(x, y, z)] <= kIsoValue) continue;

        const DirectX::XMFLOAT3 w = voxelWorld(x, y, z);
        const float dist = std::sqrt((w.x - centre.x) * (w.x - centre.x) +
                                     (w.y - centre.y) * (w.y - centre.y) +
                                     (w.z - centre.z) * (w.z - centre.z));

        EXPECT_LE(dist, reach + kVoxelSize)
            << "solid voxel at (" << x << "," << y << "," << z << ") lies "
            << dist << " m out, beyond the advertised reach of " << reach << " m";
    }
}
