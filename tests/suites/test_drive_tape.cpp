#include "editor/driveTape.h"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

namespace editor {
namespace {
namespace fs=std::filesystem;
using Json=nlohmann::json;

class DriveTapeTest : public testing::Test {
protected:
    const fs::path directory=fs::temp_directory_path() /
        ("isolith-drive-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const fs::path path=directory/"unit.jsonl";
    DriveTape tape{path};
    bool created=false;
    DriveSettings config;
    DriveFrame frame;

    void SetUp() override {
        created=fs::create_directory(directory);
        ASSERT_TRUE(created);
        config.spawn={-5.22,10,1.623};
        config.hz=90;
        config.car.mass=1170;
        config.car.tester=2;
        config.car.com={-.1f,.2f,.15f};
        config.budget.detail=7.5f;
        config.track=true;
        frame.vehicle.chassis.position={100,20,1};
        frame.vehicle.wheels[2].contact=true;
        frame.collision.missing=7;
        frame.physicsMs=.375;
        ASSERT_TRUE(tape.record(config,"test"));
        tape.input(0,{-.4f,.55f,1,true});
        frame.tick=1;
        tape.sample(frame);
        tape.input(1,{.8f,0,0,false});
        frame.tick=2;
        tape.sample(frame);
        ASSERT_FALSE(tape.failed());
        tape.close();
    }

    void TearDown() override {
        if (!created) return;
        tape.close();
        fs::remove(path);
        fs::remove(directory);
    }
};

TEST_F(DriveTapeTest, RestoresSettingsInputsAndMeasuresPeakError) {
    DriveSettings target;
    ASSERT_TRUE(tape.replay(target,"test"));
    EXPECT_DOUBLE_EQ(target.spawn.z,config.spawn.z);
    EXPECT_EQ(target.hz,config.hz);
    EXPECT_EQ(target.track,config.track);
    EXPECT_FLOAT_EQ(target.car.mass,config.car.mass);
    EXPECT_FLOAT_EQ(target.car.com.x,config.car.com.x);
    EXPECT_EQ(target.car.tester,config.car.tester);
    EXPECT_FLOAT_EQ(target.budget.detail,config.budget.detail);
    auto input=tape.input(0,{1,-1,0,false});
    EXPECT_FLOAT_EQ(input.throttle,-.4f);
    EXPECT_FLOAT_EQ(input.steer,.55f);
    EXPECT_FLOAT_EQ(input.handbrake,1);
    EXPECT_TRUE(input.recover);
    frame.tick=1;
    frame.vehicle.chassis.position.x+=3;
    frame.vehicle.chassis.position.y+=4;
    tape.sample(frame);
    ASSERT_FALSE(tape.ended());
    input=tape.input(1,{});
    EXPECT_FALSE(input.recover);
    EXPECT_FLOAT_EQ(input.throttle,.8f);
    frame.tick=2;
    frame.vehicle.chassis.position={100,20,1};
    tape.sample(frame);
    EXPECT_TRUE(tape.ended());
    EXPECT_FALSE(tape.failed());
    EXPECT_DOUBLE_EQ(tape.divergence(),5);
}

TEST_F(DriveTapeTest, RejectsSceneMismatchInvalidBoundsAndMalformedInput) {
    DriveSettings target;
    EXPECT_FALSE(tape.replay(target,"foreign"));
    EXPECT_EQ(target.hz,120);
    Json head,row;
    {
        std::ifstream in(path);
        in>>head>>row;
    }
    EXPECT_EQ(row["contacts"],4);
    EXPECT_EQ(row["cache"]["missing"],7);
    EXPECT_EQ(row["physicsMs"],.375);
    auto invalidHead=head;
    invalidHead["hz"]=0;
    std::ofstream(path)<<invalidHead<<'\n'<<row<<'\n';
    EXPECT_FALSE(tape.replay(target,"test"));
    EXPECT_TRUE(tape.failed());
    EXPECT_EQ(target.hz,120);
    auto invalidRow=row;
    invalidRow["input"][0]=100;
    std::ofstream(path)<<head<<'\n'<<invalidRow<<'\n';
    EXPECT_FALSE(tape.replay(target,"test"));
    std::ofstream(path)<<head<<'\n'<<row<<"\n{bad json\n";
    ASSERT_TRUE(tape.replay(target,"test"));
    tape.input(0,{});
    frame.tick=1;
    tape.sample(frame);
    EXPECT_TRUE(tape.ended());
    EXPECT_TRUE(tape.failed());
}

TEST_F(DriveTapeTest, RejectsSkippedFixedTicks) {
    ASSERT_TRUE(tape.replay(config,"test"));
    EXPECT_EQ(tape.input(1,{1,0,0,false}).throttle,0);
    EXPECT_TRUE(tape.ended());
    EXPECT_TRUE(tape.failed());
}

TEST(DriveRouteTest, ControlsAreTickAddressableAndBounded) {
    for (auto route:{"straight","slalom","incline","downhill","rough","jump","boundary","fast","cave","eject","idle"}) {
        for (int tick=0;tick<1500;tick++) {
            const auto v=routeInput(route,tick/120.);
            ASSERT_LE(std::abs(v.throttle),1.f);
            ASSERT_LE(std::abs(v.steer),1.f);
            ASSERT_GE(v.handbrake,0.f);
            ASSERT_LE(v.handbrake,1.f);
        }
    }
    EXPECT_GT(routeInput("straight",1).throttle,0);
    EXPECT_LT(routeInput("straight",7).throttle,0);
    EXPECT_NE(routeInput("slalom",4).steer,0);
    EXPECT_EQ(routeInput("idle",4).throttle,0);
}
}
}
