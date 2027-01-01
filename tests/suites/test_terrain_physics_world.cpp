#include "core/logger.h"
#include "physics/physicsEngine.h"
#include "physics/terrainDemand.h"
#include "physics/terrainPublication.h"
#include "physics/voxelCollisionBridge.h"

#include <gtest/gtest.h>
#include <future>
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
    policy.nested = false;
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
    std::vector<Float3> visible;
    terrain.debugTriangles(key,falling.centre,8,visible,6);
    ASSERT_EQ(visible.size(),6u);
    for (auto v:visible) EXPECT_NEAR(v.y,mesh.origin.y,.001);
    terrain.debugTriangles(key,falling.centre,8,visible,6);
    EXPECT_EQ(visible.size(),6u);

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
    terrain.wakeBounds({-250,-5,-500},{-242,0,-492});
    for (int step = 0; step < 30; ++step) world.step(world.getFixedTimeStep());
    ASSERT_TRUE(world.getBodyState(body, state));
    EXPECT_LT(state.position.y, mesh.origin.y);
    world.destroyBody(body);
    EXPECT_EQ(world.getBodyCount(), 0u);
}

namespace {
    using namespace physics;

    class TerrainSweep : public testing::Test {
    protected:
        PhysicsEngine world;
        VoxelCollisionBridge terrain;

        void SetUp() override {
            if (!core::Logger::getCoreLogger()) core::Logger::init();
            PhysicsEngineDesc config;
            config.createDefaultGroundPlane = false;
            config.maxBodies = 64;
            config.numThreads = 1;
            ASSERT_TRUE(world.initialize(config));
            ASSERT_TRUE(terrain.initialize(world));
        }

        // A three-metre-wide tunnel with a 2.2 m ceiling and open ends.
        static std::shared_ptr<const CookedChunk> tunnel(double z) {
            const float vertices[][3] = {
                {-1.5f, 0, 0}, {-1.5f, 0, 8}, {1.5f, 0, 8}, {1.5f, 0, 0},
                {-1.5f, 2.2f, 0}, {-1.5f, 2.2f, 8}, {1.5f, 2.2f, 8}, {1.5f, 2.2f, 0}
            };
            const uint32_t indices[] = {
                0,1,2, 0,2,3,  4,6,5, 4,7,6,
                0,4,5, 0,5,1,  3,2,6, 3,6,7
            };
            return VoxelCollisionBridge::cook({vertices, std::size(vertices), sizeof(vertices[0]),
                                                indices, std::size(indices), {0, 0, z}});
        }
    };

    TEST_F(TerrainSweep, IsoCornerTouchIsDistinctFromACookFailure) {
        const float vertices[][3] = {{1,1,1},{1,1,1},{1,1,1}};
        const uint32_t indices[] = {0,1,2};
        bool noArea = false;
        EXPECT_FALSE(VoxelCollisionBridge::cook({vertices,3,sizeof(vertices[0]), indices,3,{}}, &noArea));
        EXPECT_TRUE(noArea);
        ASSERT_TRUE(tunnel(0));
    }

    TEST_F(TerrainSweep, CameraOnlyPublicationReclaimsBroadPhaseNodesWithoutStepping) {
        // Keep a small moving window of tunnel pages. Removing older bodies
        // leaves empty descendants below Jolt's insertion root until maintenance.
        // No probe is active, so camera navigation never calls world.step().
        constexpr int window = 16;
        constexpr int additions = 8192;
        for (const uint32_t pool : {0u, 16u}) {
            SCOPED_TRACE(pool);
            terrain.shutdown();
            VoxelCollisionBridgeDesc config;
            config.maxPooledBodies = pool;
            ASSERT_TRUE(terrain.initialize(world, config));
            TerrainPublication pages;
            for (int i = 0; i < additions; ++i) {
                pages.beginStep();
                if (i >= window) {
                    const ChunkKey old{0, 0, i - window, 1};
                    terrain.releaseChunk(old);
                    pages.withdraw(old);
                }
                const ChunkKey key{0, 0, i, 1};
                ASSERT_TRUE(pages.demand(key, 1));
                const auto ticket = pages.request(key);
                ASSERT_TRUE(ticket);
                const auto shape = tunnel(8.0 * i);
                ASSERT_EQ(pages.publish(*ticket, TerrainOccupancy::Mesh,
                    [&](const TerrainTicket& job, TerrainOccupancy) {
                        return terrain.install(job.key, shape);
                    }), TerrainPublishResult::Installed);
                if ((i + 1) % window == 0) {
                    ASSERT_EQ(world.getBodyCount(), window);
                    const auto floor = terrain.moveCapsule({0, 1.1, 8.0 * i + 4}, {0, -1, 0}, 0.3f, 0.6f);
                    ASSERT_TRUE(floor.blocked);
                    ASSERT_NEAR(floor.position.y, 0.9, 0.01);
                    const Double3 behind{0, 1.1, 8.0 * (i - window) + 4};
                    ASSERT_FALSE(terrain.moveCapsule(behind, {0, -1, 0}, 0.3f, 0.6f).blocked);
                }
            }
            const auto stats = terrain.getStats();
            EXPECT_EQ(stats.bodiesCreated, pool ? window : additions);
            EXPECT_EQ(stats.bodiesRecycled, pool ? additions - window : 0);
        }
    }

    TEST_F(TerrainSweep, ContinuousDropHitsFloorBeforeEnteringSolidNeighbour) {
        const float vertices[][3] = {{0,0,0}, {0,0,8}, {8,0,8}, {8,0,0}};
        const uint32_t indices[] = {0,1,2, 0,2,3};
        ASSERT_TRUE(terrain.setChunkMesh({}, {vertices,4,sizeof(vertices[0]),indices,6,{}}));
        world.setUniformGravity({0,-9.81f,0});
        BodyDesc sphere;
        sphere.continuous = true;
        sphere.radius = 2;
        sphere.position = {4,2.3,4};
        sphere.linearVelocity = {0,-62,0};
        const auto body = world.createBody(sphere);
        ASSERT_TRUE(body.isValid());
        BodyState state;
        bool contact = false;
        for (int step=0; step<120; ++step) {
            world.step(world.getFixedTimeStep());
            contact |= terrain.hadTerrainContact(body);
            ASSERT_TRUE(world.getBodyState(body,state));
            ASSERT_GE(state.position.y,1.96);
        }
        EXPECT_TRUE(contact);
        EXPECT_NEAR(state.position.y,2,0.04);
        EXPECT_NEAR(state.linearVelocity.y,0,0.01);
        world.destroyBody(body);
    }

    TEST_F(TerrainSweep, CookOnWorkerAndSweepTunnelFromBothDirections) {
        auto job = std::async(std::launch::async, tunnel, 0.0);
        auto shape = job.get();
        ASSERT_GT(VoxelCollisionBridge::cookedBytes(shape), 0u);
        ASSERT_EQ(world.getBodyCount(), 0u);
        ASSERT_TRUE(terrain.install({}, shape));
        shape.reset(); // The installed body retains its own shape reference.
        const Double3 start{0, 1.1, 4};
        const auto floor = terrain.moveCapsule(start, {0, -50, 0}, 0.3f, 0.6f);
        ASSERT_TRUE(floor.blocked);
        EXPECT_NEAR(floor.position.y, 0.9, 0.01);
        const auto roof = terrain.moveCapsule(start, {0, 50, 0}, 0.3f, 0.6f);
        ASSERT_TRUE(roof.blocked);
        EXPECT_NEAR(roof.position.y, 1.3, 0.01);
        const auto slide = terrain.moveCapsule(start, {6, 0, 3}, 0.3f, 0.6f);
        ASSERT_TRUE(slide.blocked);
        EXPECT_NEAR(slide.position.x, 1.2, 0.01);
        EXPECT_NEAR(slide.position.z, 7.0, 0.02);
        const auto reverse = terrain.moveCapsule(slide.position, {-30, 0, 0}, 0.3f, 0.6f);
        EXPECT_TRUE(reverse.blocked);
        EXPECT_NEAR(reverse.position.x, -1.2, 0.01);
        const auto recovery = terrain.moveCapsule({0, 0.8, 4}, {}, 0.3f, 0.6f);
        EXPECT_TRUE(recovery.overlap);
        EXPECT_NEAR(recovery.position.y, 0.9, 0.01);
        EXPECT_FALSE(terrain.moveCapsule(recovery.position, {}, 0.3f, 0.6f).overlap);
    }

    TEST_F(TerrainSweep, CrossSharedBoundaryAndFallThroughRealGap) {
        ASSERT_TRUE(terrain.install({0,0,0,3}, tunnel(0)));
        ASSERT_TRUE(terrain.install({0,0,1,3}, tunnel(8)));
        for (const float halfSegment : {0.0f, 0.6f}) {
            const Double3 start{0, halfSegment + 0.302, 1};
            const auto forward = terrain.moveCapsule(start, {0,0,14}, 0.3f, halfSegment);
            EXPECT_FALSE(forward.blocked);
            EXPECT_NEAR(forward.position.z, 15, 0.01);
            const auto reverse = terrain.moveCapsule(forward.position, {0,0,-14}, 0.3f, halfSegment);
            EXPECT_FALSE(reverse.blocked);
            EXPECT_NEAR(reverse.position.z, 1, 0.01);
            const auto seam = terrain.moveCapsule({0,1,8}, {0,-10,0}, 0.3f, halfSegment);
            EXPECT_TRUE(seam.blocked);
            EXPECT_NEAR(seam.position.y, halfSegment + 0.3, 0.01);
        }
        terrain.releaseChunk({0,0,1,3});
        ASSERT_TRUE(terrain.install({0,0,2,3}, tunnel(16)));
        const auto gap = terrain.moveCapsule({0,1,12}, {0,-10,0}, 0.3f, 0.6f);
        EXPECT_FALSE(gap.blocked);
        EXPECT_NEAR(gap.position.y, -9, 0.01);
    }
}
