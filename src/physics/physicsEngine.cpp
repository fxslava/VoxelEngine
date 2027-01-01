#include "physics/physicsInternal.h"

#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/IssueReporting.h>
#include <Jolt/Physics/EPhysicsUpdateError.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/PlaneShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>

#include "core/logger.h"

#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <thread>

namespace physics {
    using namespace internal;

    namespace {
        void joltTrace(const char* format, ...) {
            char buffer[1024];

            va_list args;
            va_start(args, format);
            const int written = vsnprintf(buffer, sizeof(buffer), format, args);
            va_end(args);

            if (written > 0) {
                LOG_INFO("[Jolt] {}", buffer);
            }
        }

#ifdef JPH_ENABLE_ASSERTS
        bool joltAssertFailed(const char* expression, const char* message, const char* file, JPH::uint line) {
            LOG_ERROR("[Jolt] Assert failed at {}:{}: ({}) {}",
                      file, line, expression, message != nullptr ? message : "");
            return true;
        }
#endif

        std::mutex& joltGlobalsMutex() {
            static std::mutex mutex;
            return mutex;
        }

        int joltGlobalsRefCount = 0;

        void acquireJoltGlobals() {
            const std::lock_guard<std::mutex> lock(joltGlobalsMutex());
            if (joltGlobalsRefCount++ > 0) {
                return;
            }

            JPH::RegisterDefaultAllocator();

            JPH::Trace = &joltTrace;
            JPH_IF_ENABLE_ASSERTS(JPH::AssertFailed = &joltAssertFailed;)

            JPH::Factory::sInstance = new JPH::Factory();
            JPH::RegisterTypes();
        }

        void releaseJoltGlobals() {
            const std::lock_guard<std::mutex> lock(joltGlobalsMutex());
            if (joltGlobalsRefCount == 0 || --joltGlobalsRefCount > 0) {
                return;
            }

            JPH::UnregisterTypes();
            delete JPH::Factory::sInstance;
            JPH::Factory::sInstance = nullptr;
        }

        JPH::EMotionType toJolt(MotionKind kind) {
            switch (kind) {
            case MotionKind::Static:    return JPH::EMotionType::Static;
            case MotionKind::Kinematic: return JPH::EMotionType::Kinematic;
            case MotionKind::Dynamic:   break;
            }
            return JPH::EMotionType::Dynamic;
        }

        JPH::ObjectLayer layerFor(MotionKind kind) {
            return kind == MotionKind::Static ? ObjectLayers::kNonMoving : ObjectLayers::kMoving;
        }

        JPH::ShapeRefC makeShape(const BodyDesc& desc) {
            JPH::ShapeSettings::ShapeResult result;

            switch (desc.shape) {
            case ShapeKind::Sphere: {
                JPH::SphereShapeSettings settings(desc.radius);
                settings.SetEmbedded();
                result = settings.Create();
                break;
            }
            case ShapeKind::Box: {
                JPH::BoxShapeSettings settings(JPH::Vec3(desc.halfExtents.x,
                                                         desc.halfExtents.y,
                                                         desc.halfExtents.z));
                settings.SetEmbedded();
                result = settings.Create();
                break;
            }
            case ShapeKind::Capsule: {
                JPH::CapsuleShapeSettings settings(desc.halfHeight, desc.radius);
                settings.SetEmbedded();
                result = settings.Create();
                break;
            }
            case ShapeKind::Plane: {
                if (desc.motion != MotionKind::Static) {
                    LOG_ERROR("physics: a Plane shape must be static; ignoring the body");
                    return {};
                }

                const JPH::Vec3 normal(desc.planeNormal.x, desc.planeNormal.y, desc.planeNormal.z);
                if (normal.IsNearZero()) {
                    LOG_ERROR("physics: Plane shape has a zero normal");
                    return {};
                }

                const JPH::Plane plane(normal.Normalized(), 0.0f);

                JPH::PlaneShapeSettings settings(plane, nullptr, desc.planeHalfExtent);
                settings.SetEmbedded();
                result = settings.Create();
                break;
            }
            default:
                LOG_ERROR("physics: unknown ShapeKind {}", static_cast<int>(desc.shape));
                return {};
            }

            if (result.HasError()) {
                LOG_ERROR("physics: shape creation failed: {}", result.GetError().c_str());
                return {};
            }
            return result.Get();
        }

        int resolveThreadCount(int requested) {
            if (requested > 0) {
                return requested;
            }
            const int available = static_cast<int>(std::thread::hardware_concurrency());

            return available > 1 ? available - 1 : 1;
        }

        void logUpdateErrors(JPH::EPhysicsUpdateError errors) {
            const JPH::uint32 bits = static_cast<JPH::uint32>(errors);

            if (bits & static_cast<JPH::uint32>(JPH::EPhysicsUpdateError::ManifoldCacheFull)) {
                LOG_WARN("physics: manifold cache full, contacts were dropped -- raise maxContactConstraints");
            }
            if (bits & static_cast<JPH::uint32>(JPH::EPhysicsUpdateError::BodyPairCacheFull)) {
                LOG_WARN("physics: body pair cache full, contacts were dropped -- raise maxBodyPairs");
            }
            if (bits & static_cast<JPH::uint32>(JPH::EPhysicsUpdateError::ContactConstraintsFull)) {
                LOG_WARN("physics: contact constraint buffer full, contacts were dropped -- raise maxContactConstraints");
            }
        }

    }

    PhysicsEngine::Impl::Impl(const PhysicsEngineDesc& desc)
        : tempAllocator(desc.tempAllocatorBytes)
        , jobSystem(JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, resolveThreadCount(desc.numThreads))
        , fixedTimeStep(desc.fixedTimeStep)
        , maxStepsPerUpdate(desc.maxStepsPerUpdate) {
    }

    PhysicsEngine::PhysicsEngine() = default;

    PhysicsEngine::~PhysicsEngine() {
        shutdown();
    }

    bool PhysicsEngine::initialize(const PhysicsEngineDesc& desc) {
        if (impl) {
            return true;
        }

        if (!(desc.fixedTimeStep > 0.0f) || desc.maxStepsPerUpdate == 0 || desc.maxBodies == 0) {
            LOG_ERROR("physics: invalid PhysicsEngineDesc (fixedTimeStep={}, maxStepsPerUpdate={}, maxBodies={})",
                      desc.fixedTimeStep, desc.maxStepsPerUpdate, desc.maxBodies);
            return false;
        }

        acquireJoltGlobals();

        impl = std::make_unique<Impl>(desc);
        impl->system.Init(desc.maxBodies,
                          desc.numBodyMutexes,
                          desc.maxBodyPairs,
                          desc.maxContactConstraints,
                          impl->broadPhaseLayers,
                          impl->objectVsBroadPhaseFilter,
                          impl->objectLayerPairFilter);

        // LinearCast is opt-in. Start casting before a fast sphere can sink
        // into a page boundary between fixed steps (default is 0.75 radii).
        auto settings = impl->system.GetPhysicsSettings();
        settings.mLinearCastThreshold = 0.1f;
        settings.mLinearCastMaxPenetration = 0.01f;
        impl->system.SetPhysicsSettings(settings);

        LOG_INFO("physics: Jolt initialised ({} bodies max, {} worker threads, {:.1f} Hz, {} MB scratch)",
                 desc.maxBodies,
                 resolveThreadCount(desc.numThreads),
                 1.0f / desc.fixedTimeStep,
                 desc.tempAllocatorBytes / (1024u * 1024u));

        if (desc.createDefaultGroundPlane) {
            BodyDesc plane;
            plane.shape           = ShapeKind::Plane;
            plane.motion          = MotionKind::Static;
            plane.planeNormal     = { 0.0f, 1.0f, 0.0f };
            plane.planeHalfExtent = desc.groundPlaneHalfExtent;
            plane.position        = { 0.0, desc.groundPlaneHeight, 0.0 };
            plane.friction        = desc.groundPlaneFriction;
            plane.restitution     = desc.groundPlaneRestitution;

            impl->defaultGroundPlane = createBody(plane);

            if (impl->defaultGroundPlane.isValid()) {
                LOG_INFO("physics: default ground plane at y = {:.2f} (+/- {:.0f} m broad phase bound)",
                         desc.groundPlaneHeight, desc.groundPlaneHalfExtent);
            } else {
                LOG_WARN("physics: could not create the default ground plane — "
                         "bodies will fall through an empty world.");
            }
        }

        return true;
    }

    BodyHandle PhysicsEngine::getDefaultGroundPlane() const {
        return impl ? impl->defaultGroundPlane : BodyHandle{};
    }

    void PhysicsEngine::removeDefaultGroundPlane() {
        if (!impl || !impl->defaultGroundPlane.isValid()) {
            return;
        }

        destroyBody(impl->defaultGroundPlane);
        impl->defaultGroundPlane = BodyHandle{};

        LOG_INFO("physics: default ground plane removed — real collision geometry has taken over.");
    }

    void PhysicsEngine::shutdown() {
        if (!impl) {
            return;
        }

        if (impl->planetActive) {
            impl->system.RemoveStepListener(&impl->planetGravity);
            impl->planetActive = false;
        }

        impl.reset();
        releaseJoltGlobals();
    }

    bool PhysicsEngine::isInitialized() const {
        return impl != nullptr;
    }

    void PhysicsEngine::setPlanet(const PlanetDesc& planet) {
        if (!impl) {
            return;
        }

        impl->planetGravity.setPlanet(planet);

        if (!impl->planetActive) {
            impl->system.AddStepListener(&impl->planetGravity);
            impl->planetActive = true;
        }

        impl->system.SetGravity(JPH::Vec3::sZero());
    }

    void PhysicsEngine::setUniformGravity(const Float3& acceleration) {
        if (!impl) {
            return;
        }

        if (impl->planetActive) {
            impl->system.RemoveStepListener(&impl->planetGravity);
            impl->planetActive = false;
        }
        impl->system.SetGravity(toJolt(acceleration));
    }

    Double3 PhysicsEngine::gravityAt(const Double3& worldPosition) const {
        if (!impl) {
            return {};
        }

        if (impl->planetActive) {
            return PlanetGravity::accelerationAt(impl->planetGravity.getPlanet(), worldPosition);
        }

        const JPH::Vec3 gravity = impl->system.GetGravity();
        return { static_cast<double>(gravity.GetX()),
                 static_cast<double>(gravity.GetY()),
                 static_cast<double>(gravity.GetZ()) };
    }

    BodyHandle PhysicsEngine::createBody(const BodyDesc& desc) {
        if (!impl) {
            return {};
        }

        const JPH::ShapeRefC shape = makeShape(desc);
        if (shape == nullptr) {
            return {};
        }

        JPH::BodyCreationSettings settings(shape,
                                           toJolt(desc.position),
                                           toJoltRotation(desc.rotation),
                                           toJolt(desc.motion),
                                           layerFor(desc.motion));

        settings.mLinearVelocity = toJolt(desc.linearVelocity);
        settings.mFriction       = desc.friction;
        settings.mRestitution    = desc.restitution;
        settings.mGravityFactor  = desc.gravityFactor;
        if (desc.continuous && desc.motion == MotionKind::Dynamic)
            settings.mMotionQuality = JPH::EMotionQuality::LinearCast;

        if (desc.mass > 0.0f) {
            settings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
            settings.mMassPropertiesOverride.mMass = desc.mass;
        }

        JPH::BodyInterface& bodyInterface = impl->system.GetBodyInterface();
        const JPH::EActivation activation = desc.motion == MotionKind::Static
                                          ? JPH::EActivation::DontActivate
                                          : JPH::EActivation::Activate;

        const JPH::BodyID id = bodyInterface.CreateAndAddBody(settings, activation);
        if (id.IsInvalid()) {
            LOG_ERROR("physics: body budget exhausted ({} bodies), raise PhysicsEngineDesc::maxBodies",
                      impl->system.GetNumBodies());
            return {};
        }

        return BodyHandle{ id.GetIndexAndSequenceNumber() };
    }

    void PhysicsEngine::destroyBody(BodyHandle body) {
        if (!impl || !body.isValid()) {
            return;
        }

        const JPH::BodyID id(body.value);
        JPH::BodyInterface& bodyInterface = impl->system.GetBodyInterface();

        bodyInterface.RemoveBody(id);
        bodyInterface.DestroyBody(id);
    }

    bool PhysicsEngine::getBodyState(BodyHandle body, BodyState& out) const {
        if (!impl || !body.isValid()) {
            return false;
        }

        const JPH::BodyLockRead lock(impl->system.GetBodyLockInterface(), JPH::BodyID(body.value));
        if (!lock.Succeeded()) {
            return false;
        }

        const JPH::Body& joltBody = lock.GetBody();

        out.position = toDouble3(joltBody.GetPosition());
        out.rotation = toFloat4(joltBody.GetRotation());

        if (joltBody.IsStatic()) {
            out.linearVelocity  = Float3(0.0f, 0.0f, 0.0f);
            out.angularVelocity = Float3(0.0f, 0.0f, 0.0f);
        } else {
            out.linearVelocity  = toFloat3(joltBody.GetLinearVelocity());
            out.angularVelocity = toFloat3(joltBody.GetAngularVelocity());
        }

        out.isActive = joltBody.IsActive();
        return true;
    }

    void PhysicsEngine::setLinearVelocity(BodyHandle body, const Float3& velocity) {
        if (!impl || !body.isValid()) {
            return;
        }
        impl->system.GetBodyInterface().SetLinearVelocity(JPH::BodyID(body.value), toJolt(velocity));
    }

    void PhysicsEngine::addImpulse(BodyHandle body, const Float3& impulse) {
        if (!impl || !body.isValid()) {
            return;
        }
        impl->system.GetBodyInterface().AddImpulse(JPH::BodyID(body.value), toJolt(impulse));
    }

    void PhysicsEngine::setBodyPosition(BodyHandle body, const Double3& position, const Float4& rotation) {
        if (!impl || !body.isValid()) {
            return;
        }
        impl->system.GetBodyInterface().SetPositionAndRotation(JPH::BodyID(body.value),
                                                               toJolt(position),
                                                               toJoltRotation(rotation),
                                                               JPH::EActivation::Activate);
    }

    void PhysicsEngine::activateBody(BodyHandle body) {
        if (!impl || !body.isValid()) {
            return;
        }
        impl->system.GetBodyInterface().ActivateBody(JPH::BodyID(body.value));
    }

    void PhysicsEngine::step(float fixedDeltaTime) {
        if (!impl) {
            return;
        }

        if (!(fixedDeltaTime > 0.0f)) {
            return;
        }

        const JPH::EPhysicsUpdateError errors = impl->system.Update(fixedDeltaTime,
                                                                    1,
                                                                    &impl->tempAllocator,
                                                                    &impl->jobSystem);
        if (errors != JPH::EPhysicsUpdateError::None) {
            logUpdateErrors(errors);
        }
    }

    float PhysicsEngine::getFixedTimeStep() const {
        return impl ? impl->fixedTimeStep : PhysicsEngineDesc{}.fixedTimeStep;
    }

    uint32_t PhysicsEngine::getMaxStepsPerUpdate() const {
        return impl ? impl->maxStepsPerUpdate : PhysicsEngineDesc{}.maxStepsPerUpdate;
    }

    void PhysicsEngine::optimizeBroadPhase() {
        if (!impl) {
            return;
        }
        impl->system.OptimizeBroadPhase();
        impl->terrainInsertionsSinceRebuild = 0;
    }

    uint32_t PhysicsEngine::activeBodyCount() const {
        return impl ? impl->system.GetNumActiveBodies(JPH::EBodyType::RigidBody) : 0;
    }

    uint32_t PhysicsEngine::getBodyCount() const {
        if (!impl) {
            return 0;
        }
        return impl->system.GetNumBodies();
    }

}
