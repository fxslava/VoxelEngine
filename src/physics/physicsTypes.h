#pragma once
#include <cstdint>
#include <DirectXMath.h>

// ============================================================================
// Public vocabulary for engine_physics.
//
// Deliberately free of any Jolt header. Jolt is linked PRIVATE into
// engine_physics because its CMake target publishes /arch:AVX2 and a set of
// PUBLIC defines (JPH_DOUBLE_PRECISION, JPH_USE_AVX2, JPH_OBJECT_LAYER_BITS,
// ...) that must not spread into engine_rhi, engine_compute or the CUDA
// compilation lines. Keeping the API expressed in these PODs is what makes that
// containment possible.
// ============================================================================

namespace physics {

    // ------------------------------------------------------------------
    // Absolute world positions are double precision.
    //
    // A float carries ~7 significant decimal digits, so at 6371 km -- Earth's
    // radius -- consecutive representable positions are already ~0.5 m apart.
    // A single-precision world visibly jitters long before it reaches
    // planetary scale, which is why Jolt is built with JPH_DOUBLE_PRECISION and
    // why every absolute position crossing this API is a Double3.
    //
    // Only absolute positions need it. Velocities, extents, orientations and
    // impulses are relative quantities that never accumulate the planetary
    // offset, so they stay single precision.
    //
    // This mirrors JPH::RVec3 without being it: no Jolt type may appear here.
    // ------------------------------------------------------------------
    struct Double3 {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
    };

    using Float3 = DirectX::XMFLOAT3;
    using Float4 = DirectX::XMFLOAT4;   // quaternion, stored (x, y, z, w)

    // ------------------------------------------------------------------
    // Opaque reference to a body owned by PhysicsEngine.
    //
    // The payload is JPH::BodyID's index-and-sequence-number encoding, so a
    // handle to a destroyed body does not silently alias a later one. It is
    // wrapped rather than typedef'd so that callers cannot invent one, and so
    // that engine_physics stays free to change the encoding.
    // ------------------------------------------------------------------
    struct BodyHandle {
        static constexpr uint32_t kInvalid = 0xffffffffu;

        uint32_t value = kInvalid;

        bool isValid() const { return value != kInvalid; }
    };

    inline bool operator==(BodyHandle a, BodyHandle b) { return a.value == b.value; }
    inline bool operator!=(BodyHandle a, BodyHandle b) { return a.value != b.value; }

    enum class MotionKind : uint8_t {
        Static,     ///< Never moves. Voxel terrain collision lives here.
        Kinematic,  ///< Moved by gameplay code; pushes dynamic bodies, ignores forces.
        Dynamic     ///< Fully simulated.
    };

    enum class ShapeKind : uint8_t {
        Sphere,
        Box,
        Capsule
    };

    struct BodyDesc {
        ShapeKind shape = ShapeKind::Sphere;

        float  radius       = 0.5f;                     ///< Sphere, Capsule.
        float  halfHeight   = 0.5f;                     ///< Capsule: half the cylindrical section, excluding the caps.
        Float3 halfExtents  = { 0.5f, 0.5f, 0.5f };     ///< Box.

        Double3 position       = {};
        Float4  rotation       = { 0.0f, 0.0f, 0.0f, 1.0f };
        Float3  linearVelocity = { 0.0f, 0.0f, 0.0f };

        MotionKind motion = MotionKind::Dynamic;

        /// Total mass in kg. Zero or less derives it from the shape's volume
        /// and Jolt's default density.
        float mass = 0.0f;

        float friction      = 0.2f;
        float restitution   = 0.0f;

        /// Scales whatever gravity the body receives, including the planet
        /// field. Zero makes the body weightless without making it kinematic.
        float gravityFactor = 1.0f;
    };

    struct BodyState {
        Double3 position        = {};
        Float4  rotation        = { 0.0f, 0.0f, 0.0f, 1.0f };
        Float3  linearVelocity  = { 0.0f, 0.0f, 0.0f };
        Float3  angularVelocity = { 0.0f, 0.0f, 0.0f };
        bool    isActive        = false;
    };

    // ------------------------------------------------------------------
    // Gravity field of one spherical planet.
    //
    // Expressed as the acceleration measured at the surface rather than as a
    // mass and a G, because that is the number a designer actually wants to
    // pick, and it avoids carrying ~1e24 kg through single precision anywhere
    // downstream.
    // ------------------------------------------------------------------
    struct PlanetDesc {
        Double3 center = {};

        /// Metres from the centre to the surface. Zero or less disables the field.
        double surfaceRadius = 0.0;

        /// Acceleration in m/s^2 at surfaceRadius, directed at the centre.
        double surfaceGravity = 9.81;
    };

    struct PhysicsEngineDesc {
        uint32_t maxBodies             = 65536;
        uint32_t maxBodyPairs          = 65536;
        uint32_t maxContactConstraints = 16384;

        /// Body mutexes for the simulation's internal locking. Zero picks
        /// Jolt's default, which is derived from the hardware thread count.
        uint32_t numBodyMutexes = 0;

        /// Scratch arena the simulation allocates from during a step. Sized
        /// once at startup; Jolt never grows it and falls back to malloc with a
        /// warning if a step needs more.
        uint32_t tempAllocatorBytes = 32u * 1024u * 1024u;

        /// Worker threads for the physics job system. -1 leaves one hardware
        /// thread for the render/main thread.
        int numThreads = -1;

        /// Physics runs at a fixed rate regardless of frame rate: a variable
        /// step makes contact resolution and integration frame-rate dependent,
        /// which shows up as jitter and as objects tunnelling on slow frames.
        float fixedTimeStep = 1.0f / 60.0f;

        /// Upper bound on sub-steps per update(). Simulation time is dropped
        /// past this rather than letting a stall queue work that costs more
        /// than a frame to clear.
        uint32_t maxStepsPerUpdate = 4;
    };

}
