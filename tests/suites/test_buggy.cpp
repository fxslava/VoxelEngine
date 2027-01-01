#include "physics/buggy.h"
#include "physics/physicsEngine.h"
#include "physics/voxelCollisionBridge.h"
#include "core/logger.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace {
using namespace physics;
constexpr float tick = 1.f / 120.f;

class BuggyPhysics : public testing::Test {
protected:
    PhysicsEngine world;
    Buggy car;

    void SetUp() override {
        if (!core::Logger::getCoreLogger()) core::Logger::init();
        PhysicsEngineDesc config;
        config.numThreads = 1;
        config.fixedTimeStep = tick;
        ASSERT_TRUE(world.initialize(config));
        world.setUniformGravity({0, -9.81f, 0});
    }

    BuggyState run(int ticks, DriveInput control = {}) {
        BuggyState s;
        while (ticks-- > 0) {
            car.drive(control, tick);
            world.step(tick);
            s = car.sample(tick);
        }
        return s;
    }

    BodyHandle box(Double3 p, Float3 half, MotionKind motion = MotionKind::Static,
                   Float4 rotation = {0, 0, 0, 1}) {
        BodyDesc d;
        d.shape = ShapeKind::Box;
        d.position = p;
        d.halfExtents = half;
        d.motion = motion;
        d.rotation = rotation;
        d.friction = .8f;
        return world.createBody(d);
    }
};

TEST_F(BuggyPhysics, FallingStackSleepsAndWakesOnImpact) {
    const auto a = box({0, 1, 0}, {.5f, .5f, .5f}, MotionKind::Dynamic);
    const auto b = box({0, 2.2, 0}, {.5f, .5f, .5f}, MotionKind::Dynamic);
    ASSERT_TRUE(a.isValid() && b.isValid());
    for (int i = 0; i < 600; ++i) world.step(tick);
    BodyState state;
    ASSERT_TRUE(world.getBodyState(b, state));
    EXPECT_NEAR(state.position.y, 1.5, .05);
    EXPECT_FALSE(state.isActive);
    const auto ram = box({0, 1.5, -2}, {.3f, .3f, .3f}, MotionKind::Kinematic);
    world.setLinearVelocity(ram, {0, 0, 5});
    for (int i = 0; i < 60; ++i) world.step(tick);
    ASSERT_TRUE(world.getBodyState(b, state));
    EXPECT_TRUE(state.isActive);
    EXPECT_GT(state.position.z, .5);
}

TEST_F(BuggyPhysics, RigidBodyDescendsRamp) {
    constexpr float angle = -.27f;
    box({0, 2, 0}, {3, .15f, 6}, MotionKind::Static,
        {std::sin(angle / 2), 0, 0, std::cos(angle / 2)});
    BodyDesc d;
    d.position = {0, 3.8, 2};
    const auto ball = world.createBody(d);
    for (int i = 0; i < 240; ++i) world.step(tick);
    BodyState state;
    ASSERT_TRUE(world.getBodyState(ball, state));
    EXPECT_LT(state.position.z, 0);
    EXPECT_GT(state.position.y, .4);
}

TEST_F(BuggyPhysics, SettlesOnFourSpringsAndReleasesConstraintOnRestart) {
    for (int i = 0; i < 16; ++i) {
        ASSERT_TRUE(car.create(world, {}, {0, 1, 0}, 0));
        auto s = run(320);
        EXPECT_NEAR(s.chassis.position.y, .75, .035);
        EXPECT_NEAR(s.speed, 0, .1);
        for (unsigned j = 0; j < 4; ++j) {
            const auto& w = s.wheels[j];
            EXPECT_TRUE(w.contact);
            EXPECT_NEAR(w.pose.position.x, j % 2 ? .875 : -.875, .03);
            EXPECT_NEAR(w.pose.position.z, j < 2 ? 1.325 : -1.325, .03);
            EXPECT_NEAR(w.pose.position.y, .425, .03);
            EXPECT_NEAR(w.normal.y, 1, .01);
            EXPECT_NEAR(w.load, 900 * 9.81 / 4, 250);
        }
        car.destroy();
        EXPECT_EQ(world.getBodyCount(), 1u);
    }
}

TEST_F(BuggyPhysics, AccelerationBrakeReverseAndSteering) {
    ASSERT_TRUE(car.create(world, {}, {0, 1, 0}, 0));
    run(180);
    const auto moving = run(420, {1});
    std::printf("Buggy 3.5s v=%.2f m/s rpm=%.0f gear=%d\n", moving.speed, moving.rpm, moving.gear);
    EXPECT_GT(moving.speed, 7);
    EXPECT_GT(moving.gear, 0);
    EXPECT_LT(run(60, {-1}).speed, moving.speed - 1);
    EXPECT_LT(run(720, {-1}).speed, -1);
    ASSERT_TRUE(car.create(world, {}, {0, 1, 0}, 0));
    run(180);
    EXPECT_GT(run(260, {1, .5f}).chassis.position.x, .5);
    EXPECT_LT(std::abs(run(360, {0, 0, 1}).speed), 2);
}

TEST_F(BuggyPhysics, RecoveryFromRoofAndForwardDrive) {
    ASSERT_TRUE(car.create(world, {}, {0, 1, 0}, 0));
    world.setBodyPosition(car.handle(), {0, 1.5, 0}, {0, 0, 1, 0});
    const auto roof = run(180);
    EXPECT_GT(std::abs(roof.chassis.rotation.z), .8);
    run(1, {0, 0, 0, true});
    const auto upright = run(240);
    EXPECT_LT(std::abs(upright.chassis.rotation.z), .1);
    EXPECT_TRUE(upright.wheels[0].contact);
    EXPECT_GT(run(240, {1}).speed, 3);
}

TEST_F(BuggyPhysics, StepsDiagonalRidgeAndSharpEdgesAcrossTesters) {
    // All testers see identical geometry and pedal schedule.
    box({0, .04, 8}, {4, .04f, 1.5f});
    box({0, .06, 16}, {4, .06f, .12f}, MotionKind::Static,
        {0, std::sin(.15f), 0, std::cos(.15f)});
    box({0, .05, 24}, {4, .05f, .07f});
    for (int tester = 0; tester < 3; ++tester) {
        BuggyConfig config;
        config.tester = tester;
        ASSERT_TRUE(car.create(world, config, {0, 1, 0}, 0));
        run(200);
        float peak = 0;
        int missed = 0, samples = 0;
        BuggyState s;
        for (int i = 0; i < 900; ++i) {
            s = run(1, {.65f});
            if (s.chassis.position.z > 32) break;
            if (s.chassis.position.z < 4) continue;
            for (const auto& wheel : s.wheels) {
                missed += !wheel.contact;
                ++samples;
                peak = std::max(peak, std::abs(wheel.velocity));
            }
        }
        std::printf("Buggy tester=%d missed=%d samples=%d peakSuspension=%.3f m/s z=%.2f\n",
                    tester, missed, samples, peak, s.chassis.position.z);
        EXPECT_GT(s.chassis.position.z, 32);
        EXPECT_GT(peak, .1f);
        EXPECT_LT(missed, samples / 2);
    }
}

TEST_F(BuggyPhysics, EditWhilePausedThenDriveThroughCoveredChunkSeam) {
    world.removeDefaultGroundPlane();
    VoxelCollisionBridge terrain;
    ASSERT_TRUE(terrain.initialize(world));
    const auto floor = [&](int key, double y) {
        const float corners[][3] = {{0, 0, 0}, {0, 0, 20}, {20, 0, 20}, {20, 0, 0}};
        const uint32_t indices[] = {0, 1, 2, 0, 2, 3};
        const ChunkMeshView mesh{corners, 4, sizeof(corners[0]), indices, 6, {-10, y, -10. + 20 * key}};
        auto cooked = VoxelCollisionBridge::cook(mesh);
        return cooked && terrain.install({0, 0, key, 0}, cooked);
    };
    ASSERT_TRUE(floor(0, 0));
    ASSERT_TRUE(floor(1, -2));
    // Lower collision and overhead geometry occupy the same XZ region.
    ASSERT_TRUE(floor(2, -2));
    box({0, 4, 10}, {10, .2f, 20});
    ASSERT_TRUE(car.create(world, {}, {0, 1, 0}, 0));
    const auto before = run(600);
    EXPECT_FALSE(before.chassis.isActive);
    EXPECT_NEAR(before.chassis.position.y, .75, .04);
    // Pause. Publish a cut, undo, redo and a small rise in the next chunk.
    ASSERT_TRUE(floor(0, -2));
    ASSERT_TRUE(floor(0, 0));
    ASSERT_TRUE(floor(0, -2));
    ASSERT_TRUE(floor(1, -1.95));
    terrain.wakeBounds({-10, -3, -10}, {10, 2, 10});
    EXPECT_DOUBLE_EQ(car.sample(0).chassis.position.y, before.chassis.position.y);
    EXPECT_NEAR(run(400).chassis.position.y, -1.25, .04);
    BuggyState after;
    for (int i = 0; i < 700; ++i) {
        after = run(1, {.65f});
        ASSERT_GT(after.chassis.position.y, -1.6);
        if (after.chassis.position.z > 18) break;
    }
    EXPECT_GT(after.chassis.position.z, 18);
    EXPECT_NEAR(after.chassis.position.y, -1.20, .1);
    car.destroy();
}

TEST_F(BuggyPhysics, SustainedDrivingWithBoundedWorld) {
    ASSERT_TRUE(car.create(world, {}, {0, 1, 0}, 0));
    // Steer on the flat course, modulating the pedal to keep a tight circle.
    auto sampleMemory = []() -> size_t {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS_EX p{};
        if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&p), sizeof(p)))
            return p.PrivateUsage;
#endif
        return 0;
    };
    auto s = run(240);
    size_t before = 0;
    double distance = 0;
    for (int i = 0; i < 36000; ++i) {
        s = run(1, {s.speed < 5 ? .25f : 0.f, .62f});
        distance += s.speed * tick;
        ASSERT_TRUE(std::isfinite(distance));
        ASSERT_LT(std::abs(s.chassis.position.y - .75), .1);
        if (i == 3600) before = sampleMemory();
    }
    const auto after = sampleMemory();
    std::printf("Buggy 300s %.2f m, process private bytes after 30s %zu, after 300s %zu\n",
                distance, before, after);
    EXPECT_GT(distance, 1300);
    EXPECT_EQ(world.getBodyCount(), 2u);
    EXPECT_LE(after, before + 8 * 1024 * 1024);
}

TEST_F(BuggyPhysics, FullThrottleLongRun) {
    ASSERT_TRUE(car.create(world, {}, {0, 1, 0}, 0));
    run(200);
    const auto s = run(120 * 20, {1});
    std::printf("Buggy 20s v=%.2f km/h rpm=%.0f gear=%d z=%.2f\n",
                3.6 * s.speed, s.rpm, s.gear, s.chassis.position.z);
    EXPECT_GT(s.speed * 3.6f, 120);
    EXPECT_LT(s.speed * 3.6f, 155);
    EXPECT_EQ(s.gear, 4);
    EXPECT_EQ(world.getBodyCount(), 2u);
}
}
