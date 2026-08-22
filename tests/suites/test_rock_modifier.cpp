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
SvoWorldConfig makeWorld() {
    SvoWorldConfig config;
    config.worldMin = { -256.0f, -64.0f, -256.0f };
    config.worldMax = {  256.0f,  64.0f,  256.0f };
    config.gridX = 16;
    config.gridY = 4;
    config.gridZ = 16;
    return config;
}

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

}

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

TEST(RockBoundsTest, NoiseAndWarpExtendTheReach) {
    VoxelRockComponent rock;
    rock.radius         = 10.0f;
    rock.ridgeAmplitude = 0.5f;
    rock.warpStrength   = 2.0f;

    core::transform xf;

    const WorldBounds b = rockWorldBounds(rock, xf);

    EXPECT_FLOAT_EQ(b.max.x, 17.0f);
    EXPECT_FLOAT_EQ(b.min.x, -17.0f);
}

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

TEST(RockBoundsTest, RotationIsTightNotSpherical) {
    core::transform xf;
    xf.scale    = { 4.0f, 1.0f, 1.0f };
    xf.rotation = { 0.0f, 3.14159265f * 0.5f, 0.0f };

    const WorldBounds b = rockWorldBounds(makePlainRock(2.0f), xf);

    EXPECT_NEAR(b.max.x, 2.0f, 1e-4f);
    EXPECT_NEAR(b.max.z, 8.0f, 1e-4f);
}

TEST(RockBoundsTest, BoundsContainTheRotatedSurface) {
    VoxelRockComponent rock = makePlainRock(3.0f);

    core::transform xf;
    xf.position = { 5.0f, -2.0f, 1.0f };
    xf.scale    = { 2.0f, 0.5f, 1.5f };
    xf.rotation = { 0.4f, 1.1f, -0.7f };

    const WorldBounds b = rockWorldBounds(rock, xf);
    const DirectX::XMMATRIX m = xf.getMatrix();

    for (int i = 0; i < 2000; ++i) {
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

TEST(RockChunkTest, SmallRockAtOriginTouchesTheCornerChunks) {
    const SvoWorldConfig config = makeWorld();

    core::transform xf;
    std::vector<ChunkRef> chunks;
    const uint32_t count = collectRockChunks(config, makePlainRock(1.0f), xf, chunks);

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

TEST(RockChunkTest, RockOutsideTheWorldTouchesNothing) {
    const SvoWorldConfig config = makeWorld();

    core::transform xf;
    xf.position = { 10000.0f, 0.0f, 0.0f };

    std::vector<ChunkRef> chunks;
    EXPECT_EQ(collectRockChunks(config, makePlainRock(4.0f), xf, chunks), 0u);
    EXPECT_TRUE(chunks.empty());
}

TEST(RockChunkTest, BoundaryRockPullsInTheNeighbour) {
    const SvoWorldConfig config = makeWorld();

    core::transform xf;
    xf.position = { 16.0f, 0.0f, 16.0f };

    std::vector<ChunkRef> chunks;
    collectRockChunks(config, makePlainRock(16.0f), xf, chunks);

    EXPECT_TRUE(containsChunk(chunks, 8, 1, 8));
    EXPECT_TRUE(containsChunk(chunks, 7, 1, 8));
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

TEST(RockChunkTest, ChunkExtentIsUniformInTheXVoxelSize) {
    SvoWorldConfig config;
    config.worldMin = { -1000.0f, -50.0f, -1000.0f };
    config.worldMax = {  1000.0f, 250.0f,  1000.0f };
    config.gridX = 128;
    config.gridY = 20;
    config.gridZ = 128;

    const float voxelSize = config.getVoxelSizeX();
    const float chunkExtent = voxelSize * 32.0f;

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
