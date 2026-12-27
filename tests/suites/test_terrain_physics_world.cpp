#include "core/logger.h"
#include "physics/physicsEngine.h"
#include "physics/terrainDemand.h"
#include "physics/terrainPublication.h"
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
    const DemandGrid grid{{-1000,-50,-1000}, {1000,250,1000}, 2000.0 / 4096};
    DemandPolicy policy;
    policy.reach = 0;
    const DemandBody falling{{-247,0,-495},{0,-10,0},{0.5,0.5,0.5}};
    const auto plan = planTerrainDemand(grid, {falling}, policy);
    ASSERT_EQ(plan.status, TerrainDemand::Status::Complete);
    ASSERT_EQ(plan.pages.size(), 1u);
    const auto key = plan.pages.front().key;
    ASSERT_EQ(key, (ChunkKey{3, 0, 2, 4}));
    const ChunkMeshView mesh{vertices, std::size(vertices), sizeof(vertices[0]),
                             indices, std::size(indices), {-250.0, -4.0, -500.0}};
    TerrainPublication pages;
    pages.beginStep();
    ASSERT_TRUE(pages.demand(key, 1));
    auto install = [&](const TerrainTicket& job, TerrainOccupancy occupancy) {
        if (occupancy == TerrainOccupancy::Mesh) return terrain.setChunkMesh(job.key, mesh);
        if (occupancy != TerrainOccupancy::Empty) return false;
        terrain.releaseChunk(job.key);
        return true;
    };
    auto first = pages.request(key);
    ASSERT_TRUE(first);
    ASSERT_EQ(pages.publish(*first, TerrainOccupancy::Mesh, install), TerrainPublishResult::Installed);
    ASSERT_EQ(terrain.getStats().trianglesResident, 2u);

    BodyDesc sphere;
    sphere.radius = 0.5f;
    sphere.position = falling.centre;
    const auto body = world.createBody(sphere);
    ASSERT_TRUE(body.isValid());
    BodyState state;
    for (int step = 0; step < 120; ++step) world.step(world.getFixedTimeStep());
    ASSERT_TRUE(world.getBodyState(body, state));
    ASSERT_NEAR(state.position.y, mesh.origin.y + sphere.radius, 0.04);
    EXPECT_NEAR(state.linearVelocity.y, 0.0f, 0.05f);

    pages.beginStep();
    ASSERT_TRUE(pages.demand(key, 2, TerrainChange::RemovalOnly));
    auto cancelled = pages.request(key);
    ASSERT_TRUE(cancelled);
    ASSERT_TRUE(pages.demand(key, 3));
    EXPECT_EQ(pages.publish(*cancelled, TerrainOccupancy::Empty, install),
              TerrainPublishResult::Obsolete);
    ASSERT_TRUE(terrain.hasChunk(key));
    ASSERT_TRUE(pages.state(key).guarded);
    auto latest = pages.request(key);
    ASSERT_TRUE(latest);
    ASSERT_EQ(pages.publish(*latest, TerrainOccupancy::Empty, install), TerrainPublishResult::Installed);
    EXPECT_FALSE(terrain.hasChunk(key));
    EXPECT_EQ(world.getBodyCount(), 1u);
    world.activateBody(body);
    for (int step = 0; step < 30; ++step) world.step(world.getFixedTimeStep());
    ASSERT_TRUE(world.getBodyState(body, state));
    EXPECT_LT(state.position.y, mesh.origin.y);
    world.destroyBody(body);
    EXPECT_EQ(world.getBodyCount(), 0u);
}
