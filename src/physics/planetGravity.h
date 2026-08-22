#pragma once

#include <Jolt/Jolt.h>
#include <Jolt/Physics/PhysicsStepListener.h>
#include <Jolt/Physics/Body/BodyManager.h>

#include "physics/physicsTypes.h"

namespace physics {
    class PlanetGravity final : public JPH::PhysicsStepListener {
    public:
        void setPlanet(const PlanetDesc& newPlanet) { planet = newPlanet; }
        const PlanetDesc& getPlanet() const { return planet; }

        static Double3 accelerationAt(const PlanetDesc& planet, const Double3& worldPosition);

        void OnStep(const JPH::PhysicsStepListenerContext& context) override;

    private:
        PlanetDesc planet;

        JPH::BodyIDVector activeBodies;
    };

}
