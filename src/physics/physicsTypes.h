#pragma once
#include <cstdint>
#include <DirectXMath.h>

namespace physics {
    struct Double3 {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
    };

    using Float3 = DirectX::XMFLOAT3;
    using Float4 = DirectX::XMFLOAT4;

    struct BodyHandle {
        static constexpr uint32_t kInvalid = 0xffffffffu;

        uint32_t value = kInvalid;

        bool isValid() const { return value != kInvalid; }
    };

    inline bool operator==(BodyHandle a, BodyHandle b) { return a.value == b.value; }
    inline bool operator!=(BodyHandle a, BodyHandle b) { return a.value != b.value; }

    enum class MotionKind : uint8_t {
        Static,
        Kinematic,
        Dynamic
    };

    enum class ShapeKind : uint8_t {
        Sphere,
        Box,
        Capsule,

        Plane
    };

    struct BodyDesc {
        ShapeKind shape = ShapeKind::Sphere;

        float  radius       = 0.5f;
        float  halfHeight   = 0.5f;
        Float3 halfExtents  = { 0.5f, 0.5f, 0.5f };

        Float3 planeNormal  = { 0.0f, 1.0f, 0.0f };

        float  planeHalfExtent = 1000.0f;

        Double3 position       = {};
        Float4  rotation       = { 0.0f, 0.0f, 0.0f, 1.0f };
        Float3  linearVelocity = { 0.0f, 0.0f, 0.0f };

        MotionKind motion = MotionKind::Dynamic;

        float mass = 0.0f;

        float friction      = 0.2f;
        float restitution   = 0.0f;

        float gravityFactor = 1.0f;
        bool continuous = false;
    };

    struct BodyState {
        Double3 position        = {};
        Float4  rotation        = { 0.0f, 0.0f, 0.0f, 1.0f };
        Float3  linearVelocity  = { 0.0f, 0.0f, 0.0f };
        Float3  angularVelocity = { 0.0f, 0.0f, 0.0f };
        bool    isActive        = false;
    };

    struct PlanetDesc {
        Double3 center = {};

        double surfaceRadius = 0.0;

        double surfaceGravity = 9.81;
    };

    struct PhysicsEngineDesc {
        uint32_t maxBodies             = 65536;
        uint32_t maxBodyPairs          = 65536;
        uint32_t maxContactConstraints = 16384;

        uint32_t numBodyMutexes = 0;

        uint32_t tempAllocatorBytes = 32u * 1024u * 1024u;

        int numThreads = -1;

        float fixedTimeStep = 1.0f / 60.0f;

        uint32_t maxStepsPerUpdate = 4;

        bool   createDefaultGroundPlane = true;

        double groundPlaneHeight = 0.0;

        float  groundPlaneHalfExtent = 2000.0f;

        float  groundPlaneFriction    = 0.6f;
        float  groundPlaneRestitution = 0.0f;
    };

}
