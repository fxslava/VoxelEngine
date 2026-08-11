#pragma once

// ============================================================================
// INTERNAL HEADER -- includes Jolt.
//
// Shared plumbing for the .cpp files that make up engine_physics: the collision
// layer configuration, the conversions between our PODs and Jolt's vectors, and
// the definition of PhysicsEngine::Impl.
//
// Jolt is linked PRIVATE into engine_physics so that its /arch:AVX2 flag and its
// ABI-changing defines stay inside this target. That containment holds only
// while no public header includes this file: it may be included from
// src/physics/*.cpp and nowhere else.
//
// PhysicsEngine::Impl is private, so the siblings that need it
// (CharacterController, VoxelCollisionBridge) are friends of PhysicsEngine
// rather than reaching it through a public accessor.
// ============================================================================

#include <Jolt/Jolt.h>

#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>

#include "physics/physicsEngine.h"
#include "physics/planetGravity.h"

namespace physics::internal {

    // ================================================================
    // COLLISION LAYERS
    //
    // Two object layers and two matching broad phase layers: the minimum that
    // still lets Jolt skip the static-vs-static half of the broad phase, which
    // is where a planet's worth of voxel terrain lives. Splitting terrain out
    // further only pays off once something needs to filter against it
    // specifically (raycasts, character sweeps against terrain only).
    // ================================================================
    namespace ObjectLayers {
        static constexpr JPH::ObjectLayer kNonMoving = 0;
        static constexpr JPH::ObjectLayer kMoving    = 1;
        static constexpr JPH::ObjectLayer kCount     = 2;
    }

    namespace BroadPhaseLayers {
        static constexpr JPH::BroadPhaseLayer kNonMoving(0);
        static constexpr JPH::BroadPhaseLayer kMoving(1);
        static constexpr JPH::uint kCount = 2;
    }

    class BroadPhaseLayerMap final : public JPH::BroadPhaseLayerInterface {
    public:
        BroadPhaseLayerMap() {
            mapping[ObjectLayers::kNonMoving] = BroadPhaseLayers::kNonMoving;
            mapping[ObjectLayers::kMoving]    = BroadPhaseLayers::kMoving;
        }

        JPH::uint GetNumBroadPhaseLayers() const override {
            return BroadPhaseLayers::kCount;
        }

        JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override {
            JPH_ASSERT(layer < ObjectLayers::kCount);
            return mapping[layer];
        }

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
        const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer layer) const override {
            switch (static_cast<JPH::BroadPhaseLayer::Type>(layer)) {
            case static_cast<JPH::BroadPhaseLayer::Type>(0): return "NON_MOVING";
            case static_cast<JPH::BroadPhaseLayer::Type>(1): return "MOVING";
            default:                                        return "INVALID";
            }
        }
#endif

    private:
        JPH::BroadPhaseLayer mapping[ObjectLayers::kCount];
    };

    class ObjectVsBroadPhaseFilter final : public JPH::ObjectVsBroadPhaseLayerFilter {
    public:
        bool ShouldCollide(JPH::ObjectLayer layer1, JPH::BroadPhaseLayer layer2) const override {
            switch (layer1) {
            case ObjectLayers::kNonMoving: return layer2 == BroadPhaseLayers::kMoving;
            case ObjectLayers::kMoving:    return true;
            default:                       return false;
            }
        }
    };

    class LayerPairFilter final : public JPH::ObjectLayerPairFilter {
    public:
        bool ShouldCollide(JPH::ObjectLayer layer1, JPH::ObjectLayer layer2) const override {
            switch (layer1) {
            case ObjectLayers::kNonMoving: return layer2 == ObjectLayers::kMoving;
            case ObjectLayers::kMoving:    return true;
            default:                       return false;
            }
        }
    };

    // ================================================================
    // CONVERSIONS
    // ================================================================
    inline JPH::RVec3 toJolt(const Double3& v) {
        return JPH::RVec3(static_cast<JPH::Real>(v.x),
                          static_cast<JPH::Real>(v.y),
                          static_cast<JPH::Real>(v.z));
    }

    inline JPH::Vec3 toJolt(const Float3& v) {
        return JPH::Vec3(v.x, v.y, v.z);
    }

    inline Double3 toDouble3(JPH::RVec3Arg v) {
        return { static_cast<double>(v.GetX()),
                 static_cast<double>(v.GetY()),
                 static_cast<double>(v.GetZ()) };
    }

    inline Float3 toFloat3(JPH::Vec3Arg v) {
        return Float3(v.GetX(), v.GetY(), v.GetZ());
    }

    inline Float4 toFloat4(JPH::QuatArg q) {
        return Float4(q.GetX(), q.GetY(), q.GetZ(), q.GetW());
    }

    inline JPH::Quat toJoltRotation(const Float4& q) {
        const float lengthSq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;

        // An unnormalised quaternion scales the body's inertia response, and a
        // zero one turns every subsequent rotation into a NaN. Callers filling a
        // desc field by field are the common way to get here.
        if (!(lengthSq > 1.0e-12f)) {
            return JPH::Quat::sIdentity();
        }
        return JPH::Quat(q.x, q.y, q.z, q.w).Normalized();
    }

}   // namespace physics::internal

namespace physics {

    // ====================================================================
    // Member order is deliberate. PhysicsSystem holds references to the three
    // layer filters and a pointer to the step listener, and members are
    // destroyed in reverse declaration order -- so everything the system
    // borrows must be declared before it.
    // ====================================================================
    struct PhysicsEngine::Impl {
        internal::BroadPhaseLayerMap       broadPhaseLayers;
        internal::ObjectVsBroadPhaseFilter objectVsBroadPhaseFilter;
        internal::LayerPairFilter          objectLayerPairFilter;

        PlanetGravity planetGravity;
        bool          planetActive = false;

        JPH::PhysicsSystem system;

        JPH::TempAllocatorImpl   tempAllocator;
        JPH::JobSystemThreadPool jobSystem;

        float    fixedTimeStep;
        uint32_t maxStepsPerUpdate;

        /// The half-space stand-in for terrain, when one was asked for. Held so
        /// it can be destroyed the moment real collision geometry shows up --
        /// see PhysicsEngine::removeDefaultGroundPlane().
        BodyHandle defaultGroundPlane;

        explicit Impl(const PhysicsEngineDesc& desc);
    };

}
