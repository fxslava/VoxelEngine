#include "physics/planetGravity.h"

#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Body/BodyLockInterface.h>

#include <cmath>

namespace physics {

    Double3 PlanetGravity::accelerationAt(const PlanetDesc& planet, const Double3& worldPosition) {
        const double dx = worldPosition.x - planet.center.x;
        const double dy = worldPosition.y - planet.center.y;
        const double dz = worldPosition.z - planet.center.z;

        const double distanceSq = dx * dx + dy * dy + dz * dz;

        // Guards the degenerate planet and the body sitting exactly on the
        // centre, where the direction is undefined and the magnitude is zero by
        // symmetry anyway. Written as a positive test so a NaN radius or
        // position falls through here instead of propagating into the world.
        if (!(planet.surfaceRadius > 0.0) || !(distanceSq > 0.0)) {
            return {};
        }

        const double distance = std::sqrt(distanceSq);

        double magnitude;
        if (distance >= planet.surfaceRadius) {
            // Outside a spherically symmetric body the shell theorem collapses
            // the whole mass to a point at the centre: the usual inverse square,
            // normalised so that it equals surfaceGravity at surfaceRadius.
            const double ratio = planet.surfaceRadius / distance;
            magnitude = planet.surfaceGravity * ratio * ratio;
        } else {
            // Inside, only the enclosed mass pulls, and for uniform density that
            // grows as r^3 while the inverse square falls as r^2 -- so gravity
            // is linear in r and reaches zero at the centre. Without this branch
            // the inverse square diverges as r -> 0, and anything that ends up
            // below the surface (a body spawned inside terrain, a tunnelling
            // projectile) gets launched with an effectively infinite force.
            magnitude = planet.surfaceGravity * (distance / planet.surfaceRadius);
        }

        // One divide instead of a normalise followed by a scale.
        const double scale = -magnitude / distance;   // negative: toward the centre
        return { dx * scale, dy * scale, dz * scale };
    }

    void PlanetGravity::OnStep(const JPH::PhysicsStepListenerContext& context) {
        if (!(planet.surfaceRadius > 0.0) || planet.surfaceGravity == 0.0) {
            return;
        }

        JPH::PhysicsSystem& system = *context.mPhysicsSystem;

        // Every body is already locked for the duration of OnStep, so the
        // no-lock interface is the correct one -- acquiring the real locks here
        // would deadlock against the caller.
        const JPH::BodyLockInterface& lockInterface = system.GetBodyLockInterfaceNoLock();

        system.GetActiveBodies(JPH::EBodyType::RigidBody, activeBodies);

        for (const JPH::BodyID& id : activeBodies) {
            JPH::BodyLockWrite lock(lockInterface, id);
            if (!lock.Succeeded()) {
                continue;
            }

            JPH::Body& body = lock.GetBody();

            // The active set includes kinematic bodies, which ignore forces and
            // whose inverse mass is zero -- the reciprocal below would be a
            // divide by zero.
            if (!body.IsDynamic()) {
                continue;
            }

            const JPH::MotionProperties* motion = body.GetMotionProperties();
            const float inverseMass = motion->GetInverseMass();
            const float gravityFactor = motion->GetGravityFactor();
            if (inverseMass <= 0.0f || gravityFactor == 0.0f) {
                continue;
            }

            const JPH::RVec3 position = body.GetCenterOfMassPosition();
            const Double3 acceleration = accelerationAt(planet, {
                static_cast<double>(position.GetX()),
                static_cast<double>(position.GetY()),
                static_cast<double>(position.GetZ())
            });

            // Jolt integrates forces rather than accelerations, so the mass goes
            // back in here. gravityFactor is the per-body scale Jolt would have
            // applied to the uniform field, honoured so that bodies opting out
            // of gravity keep working under a planet.
            const float scale = gravityFactor / inverseMass;
            body.AddForce(JPH::Vec3(static_cast<float>(acceleration.x) * scale,
                                    static_cast<float>(acceleration.y) * scale,
                                    static_cast<float>(acceleration.z) * scale));
        }
    }

}
