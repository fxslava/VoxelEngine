#include "core/logger.h"
#include "physics/physicsEngine.h"
#include "physics/voxelCollisionBridge.h"

#include <gtest/gtest.h>
#include <iterator>

TEST(TerrainPhysicsWorld, SphereRestsOnInstalledTrianglesAndFallsAfterRemoval) {
    using namespace physics;
    if (!core::Logger::getCoreLogger()) core::Logger::init();

    PhysicsEngine world;
    PhysicsEngineDesc config;
    config.createDefaultGroundPlane = false;
    config.maxBodies = 64;
    config.numThreads = 1;
    ASSERT_TRUE(world.initialize(config));
    ASSERT_FALSE(world.getDefaultGroundPlane().isValid());
    world.setUniformGravity({0.0f, -9.81f, 0.0f});

    VoxelCollisionBridge terrain;
    VoxelCollisionBridgeDesc limits;
    limits.maxPooledBodies = 0;
    ASSERT_TRUE(terrain.initialize(world, limits));

    // Upward winding and a translated origin exercise the actual mesh transform.
    const float vertices[][3] = {{0, 0, 0}, {0, 0, 8}, {8, 0, 8}, {8, 0, 0}};
    const uint32_t indices[] = {0, 1, 2, 0, 2, 3};
    const ChunkKey key{3, 0, 2, 4};
    const ChunkMeshView mesh{vertices, std::size(vertices), sizeof(vertices[0]),
                             indices, std::size(indices), {-250.0, -4.0, -500.0}};
    ASSERT_TRUE(terrain.setChunkMesh(key, mesh));
    ASSERT_EQ(terrain.getStats().trianglesResident, 2u);

    BodyDesc sphere;
    sphere.radius = 0.5f;
    sphere.position = {-247.0, 0.0, -495.0};
    const auto body = world.createBody(sphere);
    ASSERT_TRUE(body.isValid());
    BodyState state;
    for (int step = 0; step < 120; ++step) world.step(world.getFixedTimeStep());
    ASSERT_TRUE(world.getBodyState(body, state));
    ASSERT_NEAR(state.position.y, mesh.origin.y + sphere.radius, 0.04);
    EXPECT_NEAR(state.linearVelocity.y, 0.0f, 0.05f);

    terrain.releaseChunk(key);
    EXPECT_FALSE(terrain.hasChunk(key));
    EXPECT_EQ(world.getBodyCount(), 1u);
    world.activateBody(body);
    for (int step = 0; step < 30; ++step) world.step(world.getFixedTimeStep());
    ASSERT_TRUE(world.getBodyState(body, state));
    EXPECT_LT(state.position.y, mesh.origin.y);
    world.destroyBody(body);
    EXPECT_EQ(world.getBodyCount(), 0u);
}
