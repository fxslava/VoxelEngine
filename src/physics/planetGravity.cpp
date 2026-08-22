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

        if (!(planet.surfaceRadius > 0.0) || !(distanceSq > 0.0)) {
            return {};
        }

        const double distance = std::sqrt(distanceSq);

        double magnitude;
        if (distance >= planet.surfaceRadius) {
            const double ratio = planet.surfaceRadius / distance;
            magnitude = planet.surfaceGravity * ratio * ratio;
        } else {
            magnitude = planet.surfaceGravity * (distance / planet.surfaceRadius);
        }

        const double scale = -magnitude / distance;
        return { dx * scale, dy * scale, dz * scale };
    }

    void PlanetGravity::OnStep(const JPH::PhysicsStepListenerContext& context) {
        if (!(planet.surfaceRadius > 0.0) || planet.surfaceGravity == 0.0) {
            return;
        }

        JPH::PhysicsSystem& system = *context.mPhysicsSystem;

        const JPH::BodyLockInterface& lockInterface = system.GetBodyLockInterfaceNoLock();

        system.GetActiveBodies(JPH::EBodyType::RigidBody, activeBodies);

        for (const JPH::BodyID& id : activeBodies) {
            JPH::BodyLockWrite lock(lockInterface, id);
            if (!lock.Succeeded()) {
                continue;
            }

            JPH::Body& body = lock.GetBody();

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

            const float scale = gravityFactor / inverseMass;
            body.AddForce(JPH::Vec3(static_cast<float>(acceleration.x) * scale,
                                    static_cast<float>(acceleration.y) * scale,
                                    static_cast<float>(acceleration.z) * scale));
        }
    }

}
