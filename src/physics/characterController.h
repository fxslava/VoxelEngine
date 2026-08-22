#pragma once
#include <cstdint>
#include <memory>

#include "physics/physicsTypes.h"

namespace physics {
    class PhysicsEngine;

    struct CharacterControllerDesc {
        float radius     = 0.3f;
        float halfHeight = 0.675f;

        float mass                 = 70.0f;
        float maxStrength          = 100.0f;
        float maxSlopeAngleDegrees = 50.0f;

        Double3 position;

        float stickToFloorStepDown = 0.5f;
        float walkStairsStepUp     = 0.4f;

        float moveResponsiveness = 0.25f;
    };

    enum class GroundState : uint8_t {
        OnGround,
        OnSteepGround,
        NotSupported,
        InAir
    };

    struct CharacterGroundInfo {
        GroundState state  = GroundState::InAir;
        Float3      normal = { 0.0f, 1.0f, 0.0f };
        bool        isSupported = false;
    };

    class CharacterController {
    public:
        CharacterController();
        ~CharacterController();

        CharacterController(const CharacterController&) = delete;
        CharacterController& operator=(const CharacterController&) = delete;

        bool initialize(PhysicsEngine& physics, const CharacterControllerDesc& desc = CharacterControllerDesc{});
        void shutdown();
        bool isInitialized() const;

        void setMoveInput(const Float3& worldVelocity);

        void requestJump(float jumpSpeed);

        void update(float fixedDeltaTime);

        Double3 getPosition() const;

        Double3 getInterpolatedPosition(float alpha) const;

        Float3 getUpVector() const;

        Float3 getLinearVelocity() const;
        CharacterGroundInfo getGround() const;

        void setPosition(const Double3& position);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

}
