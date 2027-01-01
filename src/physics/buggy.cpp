#include "physics/physicsInternal.h"
#include "physics/buggy.h"

#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>

#include <algorithm>
#include <cmath>

namespace physics {
using namespace internal;

namespace {
    bool valid(const BuggyConfig& c) {
        return c.mass > 0 && c.mass <= 10000 && c.torque >= 0 && c.torque <= 5000 &&
               c.springHz > 0 && c.springHz <= 10 && c.damping >= 0 && c.damping <= 5 &&
               c.travel > 0 && c.travel <= 1 && c.finalDrive > 0 && c.finalDrive <= 20 &&
               c.steerDegrees >= 0 && c.steerDegrees < 90 && c.friction >= 0 && c.friction <= 10 &&
               c.antiRoll >= 0 && c.antiRoll <= 100000 && c.tester >= 0 && c.tester <= 2 &&
               std::abs(c.com.x) < 1 && std::abs(c.com.y) < 1 && std::abs(c.com.z) < 2;
    }

    JPH::ShapeRefC chassisShape(const BuggyConfig& config) {
        // Skid plate and roll cage. Keep the nose and tail short below the bumper line.
        JPH::StaticCompoundShapeSettings parts;
        parts.SetEmbedded();
        const auto box = [&](JPH::Vec3 centre, JPH::Vec3 halfSize) {
            parts.AddShape(centre, JPH::Quat::sIdentity(), new JPH::BoxShape(halfSize));
        };
        box({0, -.18f, 0}, {.71f, .22f, 1.53f});
        box({0, -.02f, 0}, {.65f, .15f, 1.9f});
        box({0, .51f, -.15f}, {.64f, .39f, .83f});
        auto result = parts.Create();
        if (result.HasError()) return {};
        const auto shape = result.Get();
        return new JPH::OffsetCenterOfMassShape(shape, toJolt(config.com) - shape->GetCenterOfMass());
    }

    void configure(JPH::VehicleConstraintSettings& settings, const BuggyConfig& c) {
        auto* controller = new JPH::WheeledVehicleControllerSettings;
        settings.mController = controller;
        auto& engine = controller->mEngine;
        engine.mMaxTorque = c.torque;
        engine.mMaxRPM = 6300;
        // ~181 kW at 6048 rpm. Torque tapers to zero at the engine limit.
        auto& torque = engine.mNormalizedTorque;
        torque.Clear();
        torque.AddPoint(0.f, .68f);
        torque.AddPoint(.65f, 1.f);
        torque.AddPoint(.96f, .84f);
        torque.AddPoint(1.f, 0.f);
        auto& transmission = controller->mTransmission;
        transmission.mGearRatios = {3.55f, 2.64f, 2.03f, 1.55f};
        transmission.mReverseGearRatios = {-4.2f};
        transmission.mShiftUpRPM = 5250;
        transmission.mShiftDownRPM = 2450;
        transmission.mSwitchTime = .18f;
        transmission.mClutchReleaseTime = .16f;
        transmission.mSwitchLatency = .2f;
        controller->mDifferentials.resize(2);
        settings.mAntiRollBars.resize(2);
        for (int axle = 0; axle < 2; ++axle) {
            auto& bar = settings.mAntiRollBars[axle];
            auto& diff = controller->mDifferentials[axle];
            bar.mLeftWheel = diff.mLeftWheel = 2 * axle;
            bar.mRightWheel = diff.mRightWheel = 2 * axle + 1;
            bar.mStiffness = c.antiRoll;
            diff.mEngineTorqueRatio = .5f;
            diff.mDifferentialRatio = c.finalDrive;
        }

        // Spring constants in N/m and N s/m from quarter-car sprung mass.
        // Set the nominal mount distance to .575 m under the static load.
        const float mass = .25f * c.mass;
        const float omega = 2 * JPH::JPH_PI * c.springHz;
        const float extension = std::min(.8f * c.travel, 9.81f / (omega * omega));
        for (int i = 0; i < 4; ++i) {
            auto* wheel = new JPH::WheelSettingsWV;
            settings.mWheels.push_back(wheel);
            wheel->mPosition = JPH::Vec3((i & 1) ? .875f : -.875f, .25f, i < 2 ? 1.325f : -1.325f);
            wheel->mRadius = .425f;
            wheel->mWidth = .30f;
            wheel->mInertia = 2.1f;
            wheel->mSuspensionMaxLength = std::max(c.travel + .02f, .575f + extension);
            wheel->mSuspensionMinLength = wheel->mSuspensionMaxLength - c.travel;
            wheel->mSuspensionSpring = {JPH::ESpringMode::StiffnessAndDamping,
                                        mass * omega * omega, 2 * mass * omega * c.damping};
            wheel->mMaxSteerAngle = i < 2 ? JPH::DegreesToRadians(c.steerDegrees) : 0.f;
            wheel->mMaxBrakeTorque = i < 2 ? 1750.f : 1250.f;
            wheel->mMaxHandBrakeTorque = i < 2 ? 0.f : 3000.f;
            auto tire = [&](JPH::LinearCurve& curve, float peak, float sliding) {
                curve.Clear();
                curve.AddPoint(0.f, 0.f);
                curve.AddPoint(peak, c.friction);
                curve.AddPoint(sliding, .8f * c.friction);
            };
            tire(wheel->mLongitudinalFriction, .1f, .4f);
            tire(wheel->mLateralFriction, 5.f, 25.f);
        }
    }
}

struct Buggy::Impl {
    PhysicsEngine* world;
    BodyHandle body;
    JPH::Ref<JPH::VehicleConstraint> constraint;
    float steer = 0;
    JPH::Vec3 previous = JPH::Vec3::sZero();
    std::array<float, 4> compression{};

    JPH::WheeledVehicleController& controller() {
        return *static_cast<JPH::WheeledVehicleController*>(constraint->GetController());
    }
};

Buggy::Buggy() = default;
Buggy::~Buggy() { destroy(); }

bool Buggy::create(PhysicsEngine& world, const BuggyConfig& config, Double3 position, float yaw) {
    if (!world.impl || !valid(config) || !std::isfinite(yaw) ||
        !std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z)) return false;
    destroy();
    auto shape = chassisShape(config);
    if (!shape) return false;
    constexpr auto layer = ObjectLayers::kMoving;
    JPH::BodyCreationSettings bodySettings(shape, toJolt(position),
        JPH::Quat::sRotation(JPH::Vec3::sAxisY(), yaw), JPH::EMotionType::Dynamic, layer);
    bodySettings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    bodySettings.mMassPropertiesOverride.mMass = config.mass;
    bodySettings.mMotionQuality = JPH::EMotionQuality::LinearCast;
    bodySettings.mFriction = .5f;
    auto& system = world.impl->system;
    auto& bodies = system.GetBodyInterface();
    auto* body = bodies.CreateBody(bodySettings);
    if (!body) return false;
    bodies.AddBody(body->GetID(), JPH::EActivation::Activate);

    impl = std::make_unique<Impl>();
    impl->world = &world;
    impl->body = {body->GetID().GetIndexAndSequenceNumber()};
    JPH::VehicleConstraintSettings vehicle;
    configure(vehicle, config);
    auto& constraint = impl->constraint;
    constraint = new JPH::VehicleConstraint(*body, vehicle);
    switch (config.tester) {
    case 0: constraint->SetVehicleCollisionTester(new JPH::VehicleCollisionTesterRay(layer)); break;
    case 1: constraint->SetVehicleCollisionTester(new JPH::VehicleCollisionTesterCastSphere(layer, .15f)); break;
    case 2: constraint->SetVehicleCollisionTester(new JPH::VehicleCollisionTesterCastCylinder(layer)); break;
    }
    system.AddConstraint(constraint);
    system.AddStepListener(constraint);
    return true;
}

void Buggy::destroy() {
    if (!impl) return;
    auto& world = *impl->world;
    auto& system = world.impl->system;
    system.RemoveStepListener(impl->constraint);
    system.RemoveConstraint(impl->constraint);
    impl->constraint = nullptr;
    world.destroyBody(impl->body);
    impl.reset();
}

BodyHandle Buggy::handle() const {
    return impl ? impl->body : BodyHandle{};
}

void Buggy::drive(DriveInput input, float dt) {
    if (!impl || !(dt > 0)) return;
    auto& b = *impl;
    BodyState state;
    if (!b.world->getBodyState(b.body, state)) return;
    const auto forward = toJoltRotation(state.rotation) * JPH::Vec3::sAxisZ();
    const float speed = forward.Dot(toJolt(state.linearVelocity));
    if (input.recover) {
        auto target = state.position;
        target.y += 1.05;
        const auto rotation = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), std::atan2(forward.GetX(), forward.GetZ()));
        b.world->impl->system.GetBodyInterface().SetPositionRotationAndVelocity(
            JPH::BodyID(b.body.value), toJolt(target), rotation, JPH::Vec3::sZero(), JPH::Vec3::sZero());
        for (auto* wheel : b.constraint->GetWheels()) wheel->SetAngularVelocity(0);
        b.controller().GetTransmission().Set(0, 0);
        b.controller().GetEngine().SetCurrentRPM(b.controller().GetEngine().mMinRPM);
        b.previous = JPH::Vec3::sZero();
        b.steer = 0;
    }
    const float pedal = std::clamp(input.throttle, -1.f, 1.f);
    const float handbrake = std::clamp(input.handbrake, 0.f, 1.f);
    const bool brake = (pedal < 0 && speed > .35f) || (pedal > 0 && speed < -.35f);
    const float target = std::clamp(input.steer, -1.f, 1.f) / (1.f + .004f * speed * speed);
    const float step = dt * (target == 0 ? 4.5f : 2.6f);
    b.steer += std::clamp(target - b.steer, -step, step);
    // Jolt defines right as forward cross up (-X). In the editor right is +X.
    b.controller().SetDriverInput(brake ? 0.f : pedal, -b.steer,
                                  brake ? std::abs(pedal) : 0.f, handbrake);
    if (input.recover || pedal || handbrake || b.steer) b.world->activateBody(b.body);
}

BuggyState Buggy::sample(float dt) {
    BuggyState result;
    if (!impl || !impl->world->getBodyState(impl->body, result.chassis)) return result;
    auto& b = *impl;
    const auto velocity = toJolt(result.chassis.linearVelocity);
    const auto forward = toJoltRotation(result.chassis.rotation) * JPH::Vec3::sAxisZ();
    result.speed = velocity.Dot(forward);
    result.rpm = b.controller().GetEngine().GetCurrentRPM();
    result.gear = b.controller().GetTransmission().GetCurrentGear();
    if (dt > 0) result.acceleration = toFloat3((velocity - b.previous) / dt);
    b.previous = velocity;
    for (unsigned i = 0; i < 4; ++i) {
        auto& out = result.wheels[i];
        const auto& wheel = *static_cast<const JPH::WheelWV*>(b.constraint->GetWheels()[i]);
        const auto pose = b.constraint->GetWheelWorldTransform(i, -JPH::Vec3::sAxisX(), JPH::Vec3::sAxisY());
        out.pose.position = toDouble3(pose.GetTranslation());
        out.pose.rotation = toFloat4(pose.GetQuaternion());
        out.omega = wheel.GetAngularVelocity();
        out.compression = wheel.GetSettings()->mSuspensionMaxLength - wheel.GetSuspensionLength();
        if (dt > 0) out.velocity = (out.compression - b.compression[i]) / dt;
        b.compression[i] = out.compression;
        out.contact = wheel.HasContact();
        if (!out.contact) continue;
        out.normal = toFloat3(wheel.GetContactNormal());
        out.point = toFloat3(JPH::Vec3(wheel.GetContactPosition()));
        out.surface = wheel.GetContactBodyID().GetIndexAndSequenceNumber();
        out.load = dt > 0 ? wheel.GetSuspensionLambda() / dt : 0.f;
        out.longitudinal = wheel.mLongitudinalSlip;
        out.lateral = wheel.mLateralSlip;
    }
    return result;
}
}
