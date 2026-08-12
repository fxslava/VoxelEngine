/**
 * @file test_rock_modifier.cpp
 * @brief Reach and chunk coverage of the procedural rock modifier.
 *
 * Pure CPU: no CUDA, no device, no SvoManager. That is the point of keeping the
 * geometry in its own translation unit -- the failures this catches are the ones
 * that are invisible at runtime, where a rock with its ridges sliced off at a
 * chunk plane looks like a meshing bug rather than a bounds bug.
 *
 * The invariant under everything here: the chunk set must *cover* the field. It
 * is allowed to be too large (wasted work) and never allowed to be too small
 * (corrupted geometry), so the assertions are one-sided wherever the two differ.
 */

#include <gtest/gtest.h>

#include "compute/svo/rockModifier.h"

#include <algorithm>
#include <cmath>
#include <vector>

using compute::svo::ChunkRef;
using compute::svo::SvoWorldConfig;
using compute::svo::WorldBounds;
using compute::svo::collectOverlappedChunks;
using compute::svo::collectRockChunks;
using compute::svo::rockWorldBounds;
using core::VoxelRockComponent;

namespace {

/// A 16x4x16 grid of macro-chunks over 512x128x512 metres, so one chunk is a
/// round 32 m and one voxel a round 1 m. Every expected index below is then
/// checkable by hand, which is worth more here than realism.
SvoWorldConfig makeWorld() {
    SvoWorldConfig config;
    config.worldMin = { -256.0f, -64.0f, -256.0f };
    config.worldMax = {  256.0f,  64.0f,  256.0f };
    config.gridX = 16;
    config.gridY = 4;
    config.gridZ = 16;
    return config;
}

/// The engine's page-table index, spelled out independently of the
/// implementation so a change to either has to be deliberate.
uint32_t expectedMacroIdx(const SvoWorldConfig& c, int32_t cx, int32_t cy, int32_t cz) {
    return static_cast<uint32_t>(cy) * c.gridX * c.gridZ
         + static_cast<uint32_t>(cz) * c.gridX
         + static_cast<uint32_t>(cx);
}

bool containsChunk(const std::vector<ChunkRef>& chunks, int32_t cx, int32_t cy, int32_t cz) {
    return std::any_of(chunks.begin(), chunks.end(), [&](const ChunkRef& r) {
        return r.cx == cx && r.cy == cy && r.cz == cz;
    });
}

VoxelRockComponent makePlainRock(float radius) {
    VoxelRockComponent rock;
    rock.radius         = radius;
    rock.ridgeAmplitude = 0.0f;
    rock.warpStrength   = 0.0f;
    return rock;
}

} // namespace

// ============================================================================
// BOUNDS
// ============================================================================

TEST(RockBoundsTest, PlainSphereBoundsAreTheRadius) {
    core::transform xf;
    xf.position = { 10.0f, 20.0f, 30.0f };

    const WorldBounds b = rockWorldBounds(makePlainRock(4.0f), xf);

    EXPECT_FLOAT_EQ(b.min.x,  6.0f);
    EXPECT_FLOAT_EQ(b.max.x, 14.0f);
    EXPECT_FLOAT_EQ(b.min.y, 16.0f);
    EXPECT_FLOAT_EQ(b.max.y, 24.0f);
    EXPECT_FLOAT_EQ(b.min.z, 26.0f);
    EXPECT_FLOAT_EQ(b.max.z, 34.0f);
}

// The defect this whole file exists for: bounding by `radius` alone leaves the
// outermost ridges in chunks that are never written, and the rock is sliced
// flat at the chunk plane.
TEST(RockBoundsTest, NoiseAndWarpExtendTheReach) {
    VoxelRockComponent rock;
    rock.radius         = 10.0f;
    rock.ridgeAmplitude = 0.5f;  // -> +5 m
    rock.warpStrength   = 2.0f;  // -> +2 m

    core::transform xf; // identity

    const WorldBounds b = rockWorldBounds(rock, xf);

    EXPECT_FLOAT_EQ(b.max.x, 17.0f);
    EXPECT_FLOAT_EQ(b.min.x, -17.0f);
}

// A negative amplitude carves inward, but its reach is still symmetric, so the
// bound must not shrink below the sphere.
TEST(RockBoundsTest, NegativeAmplitudeStaysConservative) {
    VoxelRockComponent rock;
    rock.radius         = 10.0f;
    rock.ridgeAmplitude = -0.5f;
    rock.warpStrength   = 0.0f;

    core::transform xf;

    const WorldBounds b = rockWorldBounds(rock, xf);
    EXPECT_GE(b.max.x, 15.0f);
}

TEST(RockBoundsTest, NonUniformScaleProducesAnEllipsoid) {
    core::transform xf;
    xf.scale = { 3.0f, 1.0f, 0.5f };

    const WorldBounds b = rockWorldBounds(makePlainRock(4.0f), xf);

    EXPECT_FLOAT_EQ(b.max.x, 12.0f);
    EXPECT_FLOAT_EQ(b.max.y,  4.0f);
    EXPECT_FLOAT_EQ(b.max.z,  2.0f);
}

// Rotating a stretched rock 90 degrees about Y must swap its X and Z reach. A
// bounding-sphere shortcut passes the coverage tests but fails this one, and
// pays for it on every long rock in the scene.
TEST(RockBoundsTest, RotationIsTightNotSpherical) {
    core::transform xf;
    xf.scale    = { 4.0f, 1.0f, 1.0f };
    xf.rotation = { 0.0f, 3.14159265f * 0.5f, 0.0f };

    const WorldBounds b = rockWorldBounds(makePlainRock(2.0f), xf);

    EXPECT_NEAR(b.max.x, 2.0f, 1e-4f);
    EXPECT_NEAR(b.max.z, 8.0f, 1e-4f);
}

// The exhaustive version of the above: whatever the orientation, every point of
// the transformed ellipsoid has to land inside the reported box.
TEST(RockBoundsTest, BoundsContainTheRotatedSurface) {
    VoxelRockComponent rock = makePlainRock(3.0f);

    core::transform xf;
    xf.position = { 5.0f, -2.0f, 1.0f };
    xf.scale    = { 2.0f, 0.5f, 1.5f };
    xf.rotation = { 0.4f, 1.1f, -0.7f };

    const WorldBounds b = rockWorldBounds(rock, xf);
    const DirectX::XMMATRIX m = xf.getMatrix();

    for (int i = 0; i < 2000; ++i) {
        // Fibonacci-ish sweep over the unit sphere, scaled to the base radius.
        const float u = (i + 0.5f) / 2000.0f;
        const float theta = std::acos(1.0f - 2.0f * u);
        const float phi   = 2.39996323f * i;

        const DirectX::XMVECTOR local = DirectX::XMVectorSet(
            rock.radius * std::sin(theta) * std::cos(phi),
            rock.radius * std::cos(theta),
            rock.radius * std::sin(theta) * std::sin(phi), 1.0f);

        DirectX::XMFLOAT3 world;
        DirectX::XMStoreFloat3(&world, DirectX::XMVector3Transform(local, m));

        EXPECT_GE(world.x, b.min.x - 1e-3f);
        EXPECT_LE(world.x, b.max.x + 1e-3f);
        EXPECT_GE(world.y, b.min.y - 1e-3f);
        EXPECT_LE(world.y, b.max.y + 1e-3f);
        EXPECT_GE(world.z, b.min.z - 1e-3f);
        EXPECT_LE(world.z, b.max.z + 1e-3f);
    }
}

TEST(RockBoundsTest, DegenerateRadiusIsEmpty) {
    core::transform xf;
    EXPECT_TRUE(rockWorldBounds(makePlainRock(0.0f), xf).isEmpty());
}

// ============================================================================
// CHUNK INTERSECTION
// ============================================================================

TEST(RockChunkTest, SmallRockAtOriginTouchesTheCornerChunks) {
    const SvoWorldConfig config = makeWorld();

    core::transform xf; // at the world centre, which is a chunk corner
    std::vector<ChunkRef> chunks;
    const uint32_t count = collectRockChunks(config, makePlainRock(1.0f), xf, chunks);

    // Chunk 32 m, origin on the boundary between chunk 7 and chunk 8 on X/Z.
    EXPECT_EQ(count, 8u);
    EXPECT_TRUE(containsChunk(chunks, 7, 1, 7));
    EXPECT_TRUE(containsChunk(chunks, 8, 2, 8));
}

TEST(RockChunkTest, MacroIndexMatchesThePageTableOrder) {
    const SvoWorldConfig config = makeWorld();

    core::transform xf;
    xf.position = { 100.0f, 10.0f, -70.0f };

    std::vector<ChunkRef> chunks;
    collectRockChunks(config, makePlainRock(2.0f), xf, chunks);

    ASSERT_FALSE(chunks.empty());
    for (const ChunkRef& r : chunks) {
        EXPECT_EQ(r.macroIdx, expectedMacroIdx(config, r.cx, r.cy, r.cz));
    }
}

TEST(RockChunkTest, ChunksStayInsideTheGrid) {
    const SvoWorldConfig config = makeWorld();

    // Deliberately hanging over the world's minimum corner.
    core::transform xf;
    xf.position = { -250.0f, -60.0f, -250.0f };

    std::vector<ChunkRef> chunks;
    const uint32_t count = collectRockChunks(config, makePlainRock(40.0f), xf, chunks);

    EXPECT_GT(count, 0u);
    for (const ChunkRef& r : chunks) {
        EXPECT_GE(r.cx, 0); EXPECT_LT(r.cx, static_cast<int32_t>(config.gridX));
        EXPECT_GE(r.cy, 0); EXPECT_LT(r.cy, static_cast<int32_t>(config.gridY));
        EXPECT_GE(r.cz, 0); EXPECT_LT(r.cz, static_cast<int32_t>(config.gridZ));
    }
}

// Clamping instead of rejecting would fold this onto the far face of the world
// and quietly corrupt chunks nowhere near the rock.
TEST(RockChunkTest, RockOutsideTheWorldTouchesNothing) {
    const SvoWorldConfig config = makeWorld();

    core::transform xf;
    xf.position = { 10000.0f, 0.0f, 0.0f };

    std::vector<ChunkRef> chunks;
    EXPECT_EQ(collectRockChunks(config, makePlainRock(4.0f), xf, chunks), 0u);
    EXPECT_TRUE(chunks.empty());
}

// The Marching Cubes stencil reads one voxel into the neighbouring chunk, so a
// surface landing exactly on a chunk plane has to pull that neighbour in.
TEST(RockChunkTest, BoundaryRockPullsInTheNeighbour) {
    const SvoWorldConfig config = makeWorld();

    // Centre well inside chunk 8, with its +X surface exactly on the x = 0 plane
    // that divides chunk 7 from chunk 8.
    core::transform xf;
    xf.position = { 16.0f, 0.0f, 16.0f };

    std::vector<ChunkRef> chunks;
    collectRockChunks(config, makePlainRock(16.0f), xf, chunks);

    EXPECT_TRUE(containsChunk(chunks, 8, 1, 8));
    EXPECT_TRUE(containsChunk(chunks, 7, 1, 8)); // the neighbour across the plane
}

TEST(RockChunkTest, CoverageIsExhaustiveOverTheSurface) {
    const SvoWorldConfig config = makeWorld();

    VoxelRockComponent rock;
    rock.radius         = 12.0f;
    rock.ridgeAmplitude = 0.4f;
    rock.warpStrength   = 1.5f;

    core::transform xf;
    xf.position = { 33.0f, 5.0f, -47.0f };
    xf.scale    = { 1.5f, 1.0f, 0.75f };
    xf.rotation = { 0.3f, 0.9f, 0.2f };

    std::vector<ChunkRef> chunks;
    collectRockChunks(config, rock, xf, chunks);
    ASSERT_FALSE(chunks.empty());

    // Every point the field can possibly reach must live in a chunk we selected.
    const float reach = rock.radius * (1.0f + rock.ridgeAmplitude) + rock.warpStrength;
    const DirectX::XMMATRIX rotation = DirectX::XMMatrixRotationRollPitchYaw(
        xf.rotation.x, xf.rotation.y, xf.rotation.z);

    const float chunkX = config.getSizeX() / config.gridX;
    const float chunkY = config.getSizeY() / config.gridY;
    const float chunkZ = config.getSizeZ() / config.gridZ;

    for (int i = 0; i < 4000; ++i) {
        const float u = (i + 0.5f) / 4000.0f;
        const float theta = std::acos(1.0f - 2.0f * u);
        const float phi   = 2.39996323f * i;

        const DirectX::XMVECTOR local = DirectX::XMVectorSet(
            reach * xf.scale.x * std::sin(theta) * std::cos(phi),
            reach * xf.scale.y * std::cos(theta),
            reach * xf.scale.z * std::sin(theta) * std::sin(phi), 0.0f);

        DirectX::XMFLOAT3 offset;
        DirectX::XMStoreFloat3(&offset, DirectX::XMVector3Transform(local, rotation));

        const int32_t cx = static_cast<int32_t>(
            std::floor((xf.position.x + offset.x - config.worldMin.x) / chunkX));
        const int32_t cy = static_cast<int32_t>(
            std::floor((xf.position.y + offset.y - config.worldMin.y) / chunkY));
        const int32_t cz = static_cast<int32_t>(
            std::floor((xf.position.z + offset.z - config.worldMin.z) / chunkZ));

        EXPECT_TRUE(containsChunk(chunks, cx, cy, cz))
            << "surface point escaped the chunk set at (" << cx << "," << cy << "," << cz << ")";
    }
}

TEST(RockChunkTest, CollectAppendsRatherThanClears) {
    const SvoWorldConfig config = makeWorld();

    core::transform a, b;
    a.position = { -100.0f, 0.0f, -100.0f };
    b.position = {  100.0f, 0.0f,  100.0f };

    std::vector<ChunkRef> chunks;
    const uint32_t first  = collectRockChunks(config, makePlainRock(4.0f), a, chunks);
    const uint32_t second = collectRockChunks(config, makePlainRock(4.0f), b, chunks);

    EXPECT_EQ(chunks.size(), first + second);
}

// The world config the engine actually ships is anisotropic: 2000/(128*32) =
// 0.488 m per voxel on X against 300/(20*32) = 0.469 m on Y. The renderer
// resolves that by scaling uniformly by the X voxel size on every axis
// (VoxelRenderManager::getWorldMatrix), so a chunk is 32 * voxelSizeX tall --
// NOT getSizeY()/gridY. Deriving the Y span the arithmetically obvious way puts
// the edit in the right column and the wrong chunk vertically.
TEST(RockChunkTest, ChunkExtentIsUniformInTheXVoxelSize) {
    SvoWorldConfig config;
    config.worldMin = { -1000.0f, -50.0f, -1000.0f };
    config.worldMax = {  1000.0f, 250.0f,  1000.0f };
    config.gridX = 128;
    config.gridY = 20;
    config.gridZ = 128;

    const float voxelSize = config.getVoxelSizeX();      // 0.48828125
    const float chunkExtent = voxelSize * 32.0f;         // 15.625, not 15.0

    // Mid-way up the 12th chunk, measured the renderer's way. The stale reading
    // (getSizeY()/gridY = 15.0 m) puts this same height in chunk 13, so the two
    // conventions give different answers here and the test can tell them apart.
    const float targetY = config.worldMin.y + chunkExtent * 12.0f + chunkExtent * 0.5f;

    core::transform xf;
    xf.position = { 0.0f, targetY, 0.0f };

    std::vector<ChunkRef> chunks;
    collectRockChunks(config, makePlainRock(0.5f), xf, chunks);

    ASSERT_FALSE(chunks.empty());
    for (const ChunkRef& r : chunks) {
        EXPECT_EQ(r.cy, 12) << "chunk height must follow the renderer's uniform voxel size";
    }
}

TEST(RockChunkTest, DegenerateWorldYieldsNothing) {
    SvoWorldConfig config = makeWorld();
    config.gridX = 0;

    core::transform xf;
    std::vector<ChunkRef> chunks;
    EXPECT_EQ(collectRockChunks(config, makePlainRock(4.0f), xf, chunks), 0u);
}
