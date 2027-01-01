#pragma once
#include "physics/physicsTypes.h"
#include <array>
#include <memory>

namespace physics {
class PhysicsEngine;
struct BuggyConfig {
    float mass=900, torque=340, finalDrive=4.5f, springHz=1.8f, damping=.65f;
    float travel=.45f, friction=1.4f, steerDegrees=35, antiRoll=4000;
    Float3 com{0,-.15f,0};
    int tester=1; // ray, sphere, cylinder
};
struct DriveInput {
    float throttle=0, steer=0, handbrake=0; // signed throttle, right positive steering
    bool recover=false;
};
struct WheelState {
    BodyState pose; // world
    bool contact=false;
    Float3 normal{}, point{};
    float compression=0, velocity=0, load=0, omega=0, longitudinal=0, lateral=0;
    uint32_t surface=BodyHandle::kInvalid;
};
struct BuggyState {
    BodyState chassis;
    std::array<WheelState,4> wheels{}; // FL FR RL RR
    Float3 acceleration{};
    float speed=0, rpm=0;
    int gear=0;
};
class Buggy {
public:
    Buggy();
    ~Buggy();
    bool create(PhysicsEngine&, const BuggyConfig&, Double3 position, float yaw);
    void destroy();
    void drive(DriveInput, float dt);
    BuggyState sample(float dt);
    BodyHandle handle() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}

