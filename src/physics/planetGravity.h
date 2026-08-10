#pragma once

// ============================================================================
// INTERNAL HEADER -- includes Jolt.
//
// Jolt is linked PRIVATE into engine_physics so that its /arch:AVX2 flag and its
// PUBLIC ABI defines stay inside this target. That containment only holds while
// no public header includes this file: it may be included from src/physics/*.cpp
// and nowhere else. The planet is configured through PlanetDesc in
// physicsTypes.h, which is Jolt-free.
// ============================================================================

#include <Jolt/Jolt.h>
#include <Jolt/Physics/PhysicsStepListener.h>
#include <Jolt/Physics/Body/BodyManager.h>

#include "physics/physicsTypes.h"

namespace physics {

    // ========================================================================
    // Point gravity toward the centre of a spherical planet.
    //
    // Jolt's own gravity is a single world-space vector shared by every body,
    // which cannot express "down is toward the centre". The supported way to
    // replace it is a step listener that applies gravity as a per-body force,
    // with PhysicsSystem::SetGravity(0) so the uniform field does not add a
    // second pull. PhysicsEngine::setPlanet arranges both.
    // ========================================================================
    class PlanetGravity final : public JPH::PhysicsStepListener {
    public:
        void setPlanet(const PlanetDesc& newPlanet) { planet = newPlanet; }
        const PlanetDesc& getPlanet() const { return planet; }

        /// Gravitational acceleration at a world position, in m/s^2, pointing at
        /// the planet centre. A pure function of the parameters: no Jolt state
        /// is involved, so the law can be reasoned about (and tested) on its own.
        static Double3 accelerationAt(const PlanetDesc& planet, const Double3& worldPosition);

        /// Called by Jolt once per collision step, with every body already
        /// locked. Not reentrant -- see the scratch buffer below.
        void OnStep(const JPH::PhysicsStepListenerContext& context) override;

    private:
        PlanetDesc planet;

        /// Reused across steps to keep the active-body query off the heap at
        /// 60 Hz. Safe because Jolt calls a single listener's OnStep once per
        /// step; it is only concurrency *between different* listeners that Jolt
        /// leaves to the listener, and this engine registers just this one.
        JPH::BodyIDVector activeBodies;
    };

}
