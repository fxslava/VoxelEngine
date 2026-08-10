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

        // Stored as our own PODs rather than JPH::Vec3 / JPH::RVec3. Those are
        // SIMD types with a 16- (or, under double precision, 32-) byte alignment
        // specifier, and holding them by value here makes MSVC pad the struct
        // and warn (C4324). Nothing in this struct is on a hot path, so the
        // conversion at each use site costs nothing worth keeping the warning for.
        Float3 desiredVelocity = { 0.0f, 0.0f, 0.0f };
        Float3 moveInput       = { 0.0f, 0.0f, 0.0f };

        bool  jumpRequested = false;
        float jumpSpeed     = 0.0f;

        /// Position at the start of the current step, kept so a render frame
        /// landing between steps can interpolate instead of showing the
        /// simulation's 60 Hz staircase.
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

    }   // namespace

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

        // Capsule shifted up by half its total height so the character's origin
        // sits at its feet. Without the offset, setPosition() would place the
        // capsule's centre on the ground and bury half the character.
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

        // The up vector at the spawn point, so the character is oriented
        // correctly on its very first step rather than snapping on step two.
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

        // Only accept contacts on the lower hemisphere as "ground". The plane is
        // expressed in the character's local space, so it rotates with the
        // capsule and stays correct anywhere on the planet.
        settings->mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -desc.radius);

        // Voxel terrain from Marching Cubes has consistent winding, but chunk
        // seams can present a back face to a character standing exactly on the
        // boundary. Colliding with back faces keeps that from becoming a hole.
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
        // CharacterVirtual is not registered with the PhysicsSystem, so dropping
        // the last reference is the whole teardown.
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

        // ----------------------------------------------------------------
        // 1. Up vector, from the planet gravity field at the current position.
        //
        // This is the step that makes spherical navigation work. Everything
        // below -- what counts as ground, which way the capsule points, which
        // direction stairs are stepped in -- is expressed relative to this.
        // ----------------------------------------------------------------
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
        // At the exact planet centre gravity is zero and the direction is
        // undefined; keeping the previous up is the only continuous choice.

        character.SetUp(up);

        // Rotate the capsule by the same delta rather than rebuilding the
        // orientation from scratch, so the character's heading around its own up
        // axis is preserved as it walks over the horizon.
        character.SetRotation((JPH::Quat::sFromTo(oldUp, up) * character.GetRotation()).Normalized());

        const JPH::Vec3 gravityVector(static_cast<float>(gravity.x),
                                      static_cast<float>(gravity.y),
                                      static_cast<float>(gravity.z));

        // ----------------------------------------------------------------
        // 2. Velocity.
        // ----------------------------------------------------------------

        // Project the requested movement onto the local tangent plane, so a
        // caller passing a camera-relative direction cannot drive the character
        // into or away from the surface.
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
            // Standing: inherit the ground's motion and drop the accumulated
            // downward speed, otherwise it integrates forever and the character
            // sinks through a slope it is resting on.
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

        // ----------------------------------------------------------------
        // 3. Sweep.
        // ----------------------------------------------------------------
        JPH::CharacterVirtual::ExtendedUpdateSettings updateSettings;

        // Jolt defaults these to world-space Y vectors. On a sphere that is only
        // correct at one point on the surface -- everywhere else the character
        // would try to step "up" sideways and would fail to stick to slopes.
        // Rebuilding them along the live up vector is what generalises stair
        // stepping and floor snapping to a planet.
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

        // Lerp on the delta rather than on the absolute coordinates: at
        // planetary range the two endpoints agree in their leading digits, and
        // (1-t)*a + t*b throws that agreement away before subtracting it back.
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
