#pragma once
#include <cstdint>
#include <memory>

#include "physics/physicsTypes.h"

namespace physics {

    class PhysicsEngine;

    struct CharacterControllerDesc {
        /// Capsule radius, and half the length of its cylindrical section
        /// (total height = 2 * (halfHeight + radius)).
        float radius     = 0.3f;
        float halfHeight = 0.675f;

        float mass                 = 70.0f;
        float maxStrength          = 100.0f;   ///< Max push force on dynamic bodies (N).
        float maxSlopeAngleDegrees = 50.0f;

        Double3 position;

        /// Distance the controller is willing to snap down to stay on a slope it
        /// would otherwise launch off, and the tallest step it can walk up.
        /// Magnitudes only -- the direction is the live up vector, not world Y.
        float stickToFloorStepDown = 0.5f;
        float walkStairsStepUp     = 0.4f;

        /// Blend applied to the horizontal move input each step; 1 is instant.
        float moveResponsiveness = 0.25f;
    };

    enum class GroundState : uint8_t {
        OnGround,        ///< Supported by a surface within the slope limit.
        OnSteepGround,   ///< Touching ground too steep to stand on; sliding.
        NotSupported,    ///< Touching something, but it cannot support the character.
        InAir
    };

    struct CharacterGroundInfo {
        GroundState state  = GroundState::InAir;
        Float3      normal = { 0.0f, 1.0f, 0.0f };
        bool        isSupported = false;
    };

    // ========================================================================
    // CharacterVirtual wrapper for walking on a sphere.
    //
    // The whole point of this class over a plain capsule body is the up vector.
    // Jolt's character is built around a single "up" that decides what counts as
    // ground, which way gravity is cancelled when standing, and which direction
    // stair-stepping happens in. On a planet that direction is different at
    // every position, so update() recomputes it every step from the same
    // PlanetGravity field the rigid bodies use -- which is what lets the
    // character stand on the far side of the world without flipping.
    //
    // Jolt does not track a CharacterVirtual inside PhysicsSystem, so update()
    // must be driven explicitly, once per fixed step, before PhysicsEngine::step()
    // for that step.
    // ========================================================================
    class CharacterController {
    public:
        CharacterController();
        ~CharacterController();

        CharacterController(const CharacterController&) = delete;
        CharacterController& operator=(const CharacterController&) = delete;

        /// `physics` must outlive the controller and must already be initialised.
        bool initialize(PhysicsEngine& physics, const CharacterControllerDesc& desc = CharacterControllerDesc{});
        void shutdown();
        bool isInitialized() const;

        // --- input ----------------------------------------------------------

        /// Desired horizontal velocity in world space, in m/s. The component
        /// along the current up vector is discarded, so callers can pass a raw
        /// camera-relative direction and let the controller project it onto the
        /// local tangent plane.
        void setMoveInput(const Float3& worldVelocity);

        /// Takes effect on the next update() in which the character is supported.
        void requestJump(float jumpSpeed);

        // --- stepping --------------------------------------------------------

        /// One fixed step. Recomputes the up vector, resolves velocity against
        /// the ground, then sweeps the capsule.
        void update(float fixedDeltaTime);

        // --- state -----------------------------------------------------------

        Double3 getPosition() const;

        /// Position blended between the previous and current step, for rendering
        /// on a frame that falls between physics steps. `alpha` is the leftover
        /// accumulator fraction from the engine loop.
        Double3 getInterpolatedPosition(float alpha) const;

        /// Current local "up": the unit vector opposing planet gravity at the
        /// character's position.
        Float3 getUpVector() const;

        Float3 getLinearVelocity() const;
        CharacterGroundInfo getGround() const;

        void setPosition(const Double3& position);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

}
