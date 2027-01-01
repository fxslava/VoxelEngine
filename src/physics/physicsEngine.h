#pragma once
#include <memory>

#include "physics/physicsTypes.h"

namespace physics {
    class CharacterController;
    class VoxelCollisionBridge;

    class PhysicsEngine {
    public:
        PhysicsEngine();
        ~PhysicsEngine();

        PhysicsEngine(const PhysicsEngine&) = delete;
        PhysicsEngine& operator=(const PhysicsEngine&) = delete;

        bool initialize(const PhysicsEngineDesc& desc = PhysicsEngineDesc{});

        void shutdown();

        bool isInitialized() const;

        void setPlanet(const PlanetDesc& planet);

        void setUniformGravity(const Float3& acceleration);

        Double3 gravityAt(const Double3& worldPosition) const;

        BodyHandle createBody(const BodyDesc& desc);
        void       destroyBody(BodyHandle body);

        bool getBodyState(BodyHandle body, BodyState& out) const;

        void setLinearVelocity(BodyHandle body, const Float3& velocity);
        void addImpulse(BodyHandle body, const Float3& impulse);

        void setBodyPosition(BodyHandle body, const Double3& position, const Float4& rotation);

        void activateBody(BodyHandle body);

        BodyHandle getDefaultGroundPlane() const;

        void removeDefaultGroundPlane();

        void step(float fixedDeltaTime);

        float    getFixedTimeStep() const;
        uint32_t getMaxStepsPerUpdate() const;

        void optimizeBroadPhase();

        uint32_t getBodyCount() const;
        uint32_t activeBodyCount() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;

        friend class Buggy;
        friend class CharacterController;
        friend class VoxelCollisionBridge;
    };

}
