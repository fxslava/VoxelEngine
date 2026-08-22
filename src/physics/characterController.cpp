#include "physics/characterController.h"

#include "physics/physicsInternal.h"

#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>

#include "core/logger.h"

#include <cmath>

namespace physics {
    using namespace internal;

    struct CharacterController::Impl {
        PhysicsEngine*          physics = nullptr;
        CharacterControllerDesc desc;

        JPH::Ref<JPH::CharacterVirtual> character;

        Float3 desiredVelocity = { 0.0f, 0.0f, 0.0f };
        Float3 moveInput       = { 0.0f, 0.0f, 0.0f };

        bool  jumpRequested = false;
        float jumpSpeed     = 0.0f;

        Double3 previousPosition;
    };

    namespace {
        GroundState toGroundState(JPH::CharacterBase::EGroundState state) {
            switch (state) {
            case JPH::CharacterBase::EGroundState::OnGround:      return GroundState::OnGround;
            case JPH::CharacterBase::EGroundState::OnSteepGround: return GroundState::OnSteepGround;
            case JPH::CharacterBase::EGroundState::NotSupported:  return GroundState::NotSupported;
            case JPH::CharacterBase::EGroundState::InAir:         break;
            }
            return GroundState::InAir;
        }

    }

    CharacterController::CharacterController() = default;

    CharacterController::~CharacterController() {
        shutdown();
    }

    bool CharacterController::initialize(PhysicsEngine& physics, const CharacterControllerDesc& desc) {
        if (impl) {
            return true;
        }
        if (!physics.isInitialized()) {
            LOG_ERROR("character: PhysicsEngine must be initialised first");
            return false;
        }
        if (!(desc.radius > 0.0f) || !(desc.halfHeight > 0.0f)) {
            LOG_ERROR("character: invalid capsule (radius={}, halfHeight={})", desc.radius, desc.halfHeight);
            return false;
        }

        impl = std::make_unique<Impl>();
        impl->physics = &physics;
        impl->desc = desc;

        JPH::RotatedTranslatedShapeSettings shapeSettings(
            JPH::Vec3(0.0f, desc.halfHeight + desc.radius, 0.0f),
            JPH::Quat::sIdentity(),
            new JPH::CapsuleShape(desc.halfHeight, desc.radius));
        shapeSettings.SetEmbedded();

        const JPH::ShapeSettings::ShapeResult shapeResult = shapeSettings.Create();
        if (shapeResult.HasError()) {
            LOG_ERROR("character: shape creation failed: {}", shapeResult.GetError().c_str());
            impl.reset();
            return false;
        }

        const Double3 gravity = physics.gravityAt(desc.position);
        const double gravityLength = std::sqrt(gravity.x * gravity.x +
                                               gravity.y * gravity.y +
                                               gravity.z * gravity.z);

        JPH::Vec3 up = JPH::Vec3::sAxisY();
        if (gravityLength > 0.0) {
            up = JPH::Vec3(static_cast<float>(-gravity.x / gravityLength),
                           static_cast<float>(-gravity.y / gravityLength),
                           static_cast<float>(-gravity.z / gravityLength));
        }

        JPH::Ref<JPH::CharacterVirtualSettings> settings = new JPH::CharacterVirtualSettings();
        settings->mShape = shapeResult.Get();
        settings->mUp = up;
        settings->mMass = desc.mass;
        settings->mMaxStrength = desc.maxStrength;
        settings->mMaxSlopeAngle = JPH::DegreesToRadians(desc.maxSlopeAngleDegrees);

        settings->mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -desc.radius);

        settings->mBackFaceMode = JPH::EBackFaceMode::CollideWithBackFaces;

        const JPH::Quat rotation = JPH::Quat::sFromTo(JPH::Vec3::sAxisY(), up).Normalized();

        impl->character = new JPH::CharacterVirtual(settings,
                                                    toJolt(desc.position),
                                                    rotation,
                                                    0,
                                                    &physics.impl->system);
        impl->previousPosition = toDouble3(impl->character->GetPosition());

        LOG_INFO("character: spawned at ({:.2f}, {:.2f}, {:.2f}), up = ({:.3f}, {:.3f}, {:.3f})",
                 desc.position.x, desc.position.y, desc.position.z,
                 up.GetX(), up.GetY(), up.GetZ());
        return true;
    }

    void CharacterController::shutdown() {
        if (!impl) {
            return;
        }

        impl->character = nullptr;
        impl.reset();
    }

    bool CharacterController::isInitialized() const {
        return impl != nullptr;
    }

    void CharacterController::setMoveInput(const Float3& worldVelocity) {
        if (!impl) {
            return;
        }
        impl->moveInput = worldVelocity;
    }

    void CharacterController::requestJump(float jumpSpeed) {
        if (!impl) {
            return;
        }
        impl->jumpRequested = true;
        impl->jumpSpeed = jumpSpeed;
    }

    void CharacterController::update(float fixedDeltaTime) {
        if (!impl || impl->character == nullptr || !(fixedDeltaTime > 0.0f)) {
            return;
        }

        JPH::CharacterVirtual& character = *impl->character;
        JPH::PhysicsSystem& system = impl->physics->impl->system;

        impl->previousPosition = toDouble3(character.GetPosition());

        const Double3 position = toDouble3(character.GetPosition());
        const Double3 gravity = impl->physics->gravityAt(position);
        const double gravityLength = std::sqrt(gravity.x * gravity.x +
                                               gravity.y * gravity.y +
                                               gravity.z * gravity.z);

        const JPH::Vec3 oldUp = character.GetUp();
        JPH::Vec3 up = oldUp;
        if (gravityLength > 0.0) {
            up = JPH::Vec3(static_cast<float>(-gravity.x / gravityLength),
                           static_cast<float>(-gravity.y / gravityLength),
                           static_cast<float>(-gravity.z / gravityLength));
        }

        character.SetUp(up);

        character.SetRotation((JPH::Quat::sFromTo(oldUp, up) * character.GetRotation()).Normalized());

        const JPH::Vec3 gravityVector(static_cast<float>(gravity.x),
                                      static_cast<float>(gravity.y),
                                      static_cast<float>(gravity.z));

        const JPH::Vec3 rawInput = toJolt(impl->moveInput);
        const JPH::Vec3 horizontalInput = rawInput - rawInput.Dot(up) * up;
        const float responsiveness = impl->desc.moveResponsiveness;
        const JPH::Vec3 smoothed = responsiveness * horizontalInput
                                 + (1.0f - responsiveness) * toJolt(impl->desiredVelocity);
        impl->desiredVelocity = toFloat3(smoothed);

        const JPH::Vec3 currentVelocity = character.GetLinearVelocity();
        const JPH::Vec3 verticalVelocity = currentVelocity.Dot(up) * up;
        const JPH::Vec3 groundVelocity = character.GetGroundVelocity();

        JPH::Vec3 newVelocity;
        const bool onGround = character.GetGroundState() == JPH::CharacterBase::EGroundState::OnGround;

        if (onGround && (verticalVelocity - groundVelocity).Dot(up) < 0.1f) {
            newVelocity = groundVelocity;

            if (impl->jumpRequested) {
                newVelocity += impl->jumpSpeed * up;
            }
        } else {
            newVelocity = verticalVelocity;
        }
        impl->jumpRequested = false;

        newVelocity += gravityVector * fixedDeltaTime;
        newVelocity += smoothed;

        character.SetLinearVelocity(newVelocity);

        JPH::CharacterVirtual::ExtendedUpdateSettings updateSettings;

        updateSettings.mStickToFloorStepDown = -up * impl->desc.stickToFloorStepDown;
        updateSettings.mWalkStairsStepUp     =  up * impl->desc.walkStairsStepUp;

        character.ExtendedUpdate(fixedDeltaTime,
                                 gravityVector,
                                 updateSettings,
                                 system.GetDefaultBroadPhaseLayerFilter(ObjectLayers::kMoving),
                                 system.GetDefaultLayerFilter(ObjectLayers::kMoving),
                                 {},
                                 {},
                                 impl->physics->impl->tempAllocator);
    }

    Double3 CharacterController::getPosition() const {
        if (!impl || impl->character == nullptr) {
            return {};
        }
        return toDouble3(impl->character->GetPosition());
    }

    Double3 CharacterController::getInterpolatedPosition(float alpha) const {
        if (!impl || impl->character == nullptr) {
            return {};
        }

        const double t = alpha < 0.0f ? 0.0 : (alpha > 1.0f ? 1.0 : static_cast<double>(alpha));
        const Double3 previous = impl->previousPosition;
        const Double3 current = toDouble3(impl->character->GetPosition());

        return { previous.x + (current.x - previous.x) * t,
                 previous.y + (current.y - previous.y) * t,
                 previous.z + (current.z - previous.z) * t };
    }

    Float3 CharacterController::getUpVector() const {
        if (!impl || impl->character == nullptr) {
            return Float3(0.0f, 1.0f, 0.0f);
        }
        return toFloat3(impl->character->GetUp());
    }

    Float3 CharacterController::getLinearVelocity() const {
        if (!impl || impl->character == nullptr) {
            return Float3(0.0f, 0.0f, 0.0f);
        }
        return toFloat3(impl->character->GetLinearVelocity());
    }

    CharacterGroundInfo CharacterController::getGround() const {
        CharacterGroundInfo info;
        if (!impl || impl->character == nullptr) {
            return info;
        }

        info.state = toGroundState(impl->character->GetGroundState());
        info.normal = toFloat3(impl->character->GetGroundNormal());
        info.isSupported = impl->character->IsSupported();
        return info;
    }

    void CharacterController::setPosition(const Double3& position) {
        if (!impl || impl->character == nullptr) {
            return;
        }
        impl->character->SetPosition(toJolt(position));
        impl->previousPosition = toDouble3(impl->character->GetPosition());
    }

}
