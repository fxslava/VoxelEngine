#include "editor/runtimeBodies.h"
#include "editor/editorScene.h"
#include "physics/physicsEngine.h"
#include "core/logger.h"

#include <gtest/gtest.h>
#include <limits>

TEST(RuntimeClock, FrameRateIndependentFixedTicksAndBoundedStalls) {
    for (int fps : {23, 30, 60, 75, 120, 144, 240}) {
        editor::FixedClock clock;
        int ticks = 0;
        for (int i = 0; i < fps * 5; ++i) {
            ticks += clock.advance(1. / fps, 120, 8, false, false);
            EXPECT_GE(clock.alpha(), 0.f);
            EXPECT_LE(clock.alpha(), 1.f);
        }
        EXPECT_EQ(ticks, 600) << fps;
        EXPECT_EQ(clock.advance(2, 120, 8, false, false), 8);
        EXPECT_EQ(clock.advance(1. / 120, 120, 8, false, false), 1);
    }
}

TEST(RuntimeClock, PausingDiscardsWallTimeAndSingleStepShowsCurrentPose) {
    editor::FixedClock clock;
    EXPECT_EQ(clock.advance(.005, 100, 8, false, false), 0);
    EXPECT_FLOAT_EQ(clock.alpha(), .5f);
    EXPECT_EQ(clock.advance(3, 100, 8, true, false), 0);
    EXPECT_EQ(clock.advance(3, 100, 8, true, true), 1);
    EXPECT_FLOAT_EQ(clock.alpha(), 1.f);
    EXPECT_EQ(clock.advance(.005, 100, 8, false, false), 1);
    EXPECT_FLOAT_EQ(clock.alpha(), 0.f);
    EXPECT_EQ(clock.advance(std::numeric_limits<double>::quiet_NaN(), 120, 8, false, false), 0);
    clock.reset();
    EXPECT_FLOAT_EQ(clock.alpha(), 0.f);
}

TEST(RuntimeBodies, RenderOnlyInterpolationPreservesAuthoredSceneAndSleepingInterest) {
    if (!core::Logger::getCoreLogger()) core::Logger::init();
    editor::EditorScene scene;
    auto& registry = scene.registry();
    const auto entity = registry.create();
    auto& pose = registry.emplace<core::transform>(entity);
    pose.position = {2, 4, -3};
    pose.scale = {1, 2, 1};
    pose.updateHistory();
    registry.emplace<core::RigidBodyComponent>(entity);
    scene.select(entity);
    physics::PhysicsEngine engine;
    physics::PhysicsEngineDesc config;
    config.numThreads = 1;
    ASSERT_TRUE(engine.initialize(config));
    editor::RuntimeBodies bodies;
    for (int pass = 0; pass < 8; ++pass) {
        bodies.begin(scene, engine);
        EXPECT_EQ(engine.getBodyCount(), 2u);
        for (int i = 0; i < 600; ++i) {
            engine.step(1.f / 120);
            bodies.stepped();
            if (i == 40) {
                bodies.bind(scene, 0);
                const auto y = pose.position.y;
                EXPECT_LT(y, 4);
                bodies.bind(scene, 1);
                const auto next = pose.position.y;
                EXPECT_LT(next, y);
                bodies.bind(scene, .5f);
                EXPECT_NEAR(pose.position.y, .5f * (y + next), .00001f);
                bodies.restore(scene);
                EXPECT_FLOAT_EQ(pose.position.y, 4);
            }
        }
        std::vector<physics::DemandBody> demand;
        bodies.demand(demand);
        ASSERT_EQ(demand.size(), 1u);
        EXPECT_EQ(engine.activeBodyCount(), 0u);
        bodies.bind(scene, 1);
        EXPECT_NEAR(pose.position.y, 1, .05);
        bodies.end(); // must restore even if rendering was interrupted
        EXPECT_EQ(scene.selection(), entity);
        EXPECT_FLOAT_EQ(pose.position.y, 4);
        EXPECT_FLOAT_EQ(pose.scale.y, 2);
        EXPECT_FLOAT_EQ(DirectX::XMVectorGetY(pose.currentMatrix.r[3]), 4);
        EXPECT_EQ(engine.getBodyCount(), 1u);
    }
}
