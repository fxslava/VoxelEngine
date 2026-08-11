#pragma once
#include <memory>

#include "physics/physicsTypes.h"

namespace physics {

    class CharacterController;
    class VoxelCollisionBridge;

    // ========================================================================
    // Owner of the rigid body simulation.
    //
    // Wraps JPH::PhysicsSystem together with the job system, the temp allocator
    // and the collision layer configuration Jolt needs but does not own.
    //
    // No Jolt type appears in this header, and that is load bearing rather than
    // stylistic: the Jolt CMake target publishes /arch:AVX2 and a set of ABI
    // defines PUBLIC, so it is linked PRIVATE into engine_physics. Everything
    // Jolt lives behind the pimpl below; see cmake/Dependencies.cmake.
    //
    // ------------------------------------------------------------------------
    // Threading contract
    //
    //   update()  -- one thread at a time, and nothing else on this object may
    //                run concurrently with it. It is the simulation, and Jolt
    //                is writing every body while it runs.
    //   Everything else -- safe to call concurrently from any number of
    //                threads, provided update() is not in flight. Body access
    //                goes through Jolt's locking BodyInterface.
    //
    // In the engine loop that means: call update() from the loop thread, and
    // touch bodies from jobs only outside that call.
    // ========================================================================
    class PhysicsEngine {
    public:
        PhysicsEngine();
        ~PhysicsEngine();

        PhysicsEngine(const PhysicsEngine&) = delete;
        PhysicsEngine& operator=(const PhysicsEngine&) = delete;

        /// Allocates the simulation and starts the worker threads. Returns false
        /// and leaves the object unusable if that fails; already-initialised is
        /// a no-op that returns true.
        bool initialize(const PhysicsEngineDesc& desc = PhysicsEngineDesc{});

        /// Stops the workers and destroys every remaining body. Safe to call
        /// more than once; the destructor calls it.
        void shutdown();

        bool isInitialized() const;

        // --- Gravity ------------------------------------------------------

        /// Switches the world to point gravity toward `planet`. Replaces the
        /// uniform field entirely -- see planetGravity.h for the law.
        void setPlanet(const PlanetDesc& planet);

        /// Drops point gravity and installs a uniform field instead.
        void setUniformGravity(const Float3& acceleration);

        /// Acceleration in m/s^2 a body at `worldPosition` would receive, before
        /// its own gravityFactor. Returns the uniform field when no planet is
        /// set, so callers do not have to know which mode is active.
        Double3 gravityAt(const Double3& worldPosition) const;

        // --- Bodies -------------------------------------------------------

        /// Returns an invalid handle if the shape is degenerate or the body
        /// budget from PhysicsEngineDesc::maxBodies is exhausted; both are logged.
        BodyHandle createBody(const BodyDesc& desc);
        void       destroyBody(BodyHandle body);

        /// False if the handle does not name a live body, leaving `out` untouched.
        bool getBodyState(BodyHandle body, BodyState& out) const;

        void setLinearVelocity(BodyHandle body, const Float3& velocity);
        void addImpulse(BodyHandle body, const Float3& impulse);

        /// Moves a body directly. Teleports a dynamic body -- for kinematic
        /// bodies prefer velocities so contacts resolve properly.
        void setBodyPosition(BodyHandle body, const Double3& position, const Float4& rotation);

        void activateBody(BodyHandle body);

        // --- Default ground plane -----------------------------------------

        /// The half-space created by initialize() when
        /// PhysicsEngineDesc::createDefaultGroundPlane is set. Invalid once it
        /// has been removed, or if it was never asked for.
        BodyHandle getDefaultGroundPlane() const;

        /// Destroys the default plane. Idempotent, and safe to call when there
        /// never was one.
        ///
        /// VoxelCollisionBridge calls this as soon as it registers a chunk: the
        /// plane exists precisely to stand in for terrain that has not loaded,
        /// and leaving it under a voxel world would put an invisible floor at
        /// y = 0 through the middle of it.
        void removeDefaultGroundPlane();

        // --- Stepping -----------------------------------------------------

        /// Advances the simulation by exactly one fixed step.
        ///
        /// The accumulator that decides *how many* steps a frame owes lives in
        /// the caller (Engine::run), not here, because work has to interleave
        /// between steps: a CharacterVirtual must have its velocity and up
        /// vector resolved once per step, not once per frame. Passing a varying
        /// dt here defeats the point -- contact resolution and integration
        /// become frame-rate dependent, which reads as jitter and as fast
        /// bodies tunnelling on slow frames.
        void step(float fixedDeltaTime);

        /// The canonical step length and per-frame step budget from
        /// PhysicsEngineDesc, so the engine loop reads them from one place
        /// rather than redeclaring the constants.
        float    getFixedTimeStep() const;
        uint32_t getMaxStepsPerUpdate() const;

        /// Rebuilds the broad phase tree. Worth calling after bulk-loading
        /// static geometry (a terrain chunk stream-in), not per frame.
        void optimizeBroadPhase();

        /// Live body count, for debug UI and budget checks.
        uint32_t getBodyCount() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;

        // Siblings inside engine_physics reach the Jolt objects through
        // physicsInternal.h. Friendship rather than a public accessor keeps Impl
        // unreachable from outside this target.
        friend class CharacterController;
        friend class VoxelCollisionBridge;
    };

}
