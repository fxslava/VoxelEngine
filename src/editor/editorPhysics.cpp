#include "editor/editorPhysics.h"

#include "core/logger.h"
#include "editor/editorScene.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <algorithm>
#include <cmath>

using namespace DirectX;

namespace {

    physics::ShapeKind toPhysicsShape(core::ColliderShape shape) {
        switch (shape) {
        case core::ColliderShape::Sphere:  return physics::ShapeKind::Sphere;
        case core::ColliderShape::Capsule: return physics::ShapeKind::Capsule;
        case core::ColliderShape::Box:     break;
        }
        return physics::ShapeKind::Box;
    }

    // Jolt refuses a shape whose extent is below its convex radius, so every
    // derived dimension is floored rather than passed through. A collider fitted
    // to a flat mesh -- a plane, a decal -- would otherwise be rejected and the
    // entity would silently not simulate.
    constexpr float kMinExtent = 0.02f;
}

namespace editor {

    bool EditorPhysics::initialize() {
        physics::PhysicsEngineDesc desc;

        // The editor's world is a scene someone is authoring, not a streamed
        // planet: a few hundred bodies, and a floor at the grid.
        desc.maxBodies = 4096;
        desc.createDefaultGroundPlane = true;
        desc.groundPlaneHeight = 0.0;

        if (!engine.initialize(desc)) {
            LOG_ERROR("[Editor] Physics unavailable — Play mode will not simulate.");
            return false;
        }

        // Uniform gravity, not the game's planet field. An editor scene is
        // authored around a flat grid at y = 0, and a point field would make
        // objects placed away from the origin fall sideways.
        engine.setUniformGravity({ 0.0f, -9.81f, 0.0f });
        return true;
    }

    void EditorPhysics::shutdown() {
        endPlay();
        engine.shutdown();
    }

    // ==========================================================================
    // BODY CONSTRUCTION
    // ==========================================================================
    bool EditorPhysics::describeBody(const EditorScene& scene,
                                     entt::entity entity,
                                     physics::BodyDesc& out,
                                     XMFLOAT3& outLocalCentre) const {
        const entt::registry& world = scene.registry();

        const auto* authored = world.try_get<core::RigidBodyComponent>(entity);
        const auto* tf = world.try_get<core::transform>(entity);
        if (!authored || !tf) return false;

        out.shape  = toPhysicsShape(authored->shape);
        out.motion = authored->isStatic ? physics::MotionKind::Static
                                        : physics::MotionKind::Dynamic;

        out.halfExtents = authored->halfExtents;
        out.radius      = authored->radius;
        out.halfHeight  = authored->halfHeight;

        outLocalCentre = { 0.0f, 0.0f, 0.0f };

        if (authored->autoFitCollider) {
            // Derived from the mesh's local AABB scaled by the transform, so the
            // collider matches what is on screen without anyone typing numbers.
            // Falls back to a unit box when the mesh has not streamed in yet --
            // pressing Play during a load should still do something reasonable.
            XMFLOAT3 localMin{ -0.5f, -0.5f, -0.5f };
            XMFLOAT3 localMax{  0.5f,  0.5f,  0.5f };

            if (const auto* mesh = world.try_get<core::MeshComponent>(entity)) {
                if (mesh->indexCount != 0) {
                    localMin = mesh->aabbMin;
                    localMax = mesh->aabbMax;
                }
            }

            const XMFLOAT3& scale = tf->scale;
            const float halfX = std::max(std::abs(localMax.x - localMin.x) * 0.5f * std::abs(scale.x), kMinExtent);
            const float halfY = std::max(std::abs(localMax.y - localMin.y) * 0.5f * std::abs(scale.y), kMinExtent);
            const float halfZ = std::max(std::abs(localMax.z - localMin.z) * 0.5f * std::abs(scale.z), kMinExtent);

            out.halfExtents = { halfX, halfY, halfZ };

            // A sphere or capsule has one radius but three extents to choose it
            // from. The largest keeps the collider enclosing, which is the safer
            // error for something that must not sink through the floor.
            out.radius     = std::max({ halfX, halfY, halfZ });
            out.halfHeight = std::max(halfY - out.radius, kMinExtent);

            // The mesh AABB is not necessarily centred on the entity's origin,
            // and Jolt's shapes all are. Carrying the difference keeps a model
            // whose pivot sits at its feet from being simulated as though its
            // pivot were at its middle.
            if (const auto* mesh = world.try_get<core::MeshComponent>(entity)) {
                if (mesh->indexCount != 0) {
                    outLocalCentre.x = (mesh->aabbMin.x + mesh->aabbMax.x) * 0.5f * tf->scale.x;
                    outLocalCentre.y = (mesh->aabbMin.y + mesh->aabbMax.y) * 0.5f * tf->scale.y;
                    outLocalCentre.z = (mesh->aabbMin.z + mesh->aabbMax.z) * 0.5f * tf->scale.z;
                }
            }
        }

        // core::transform holds Euler angles in the roll-pitch-yaw order
        // XMMatrixRotationRollPitchYaw applies; going through the transform's own
        // accessor is the only conversion guaranteed to agree with the matrix the
        // renderer draws it with.
        const XMVECTOR orientation = tf->getRotationQuaternion();

        XMFLOAT4 rotation;
        XMStoreFloat4(&rotation, orientation);
        out.rotation = rotation;

        // The offset is local, so it has to be rotated into world space before it
        // can be added to a world position.
        XMFLOAT3 worldCentre;
        XMStoreFloat3(&worldCentre, XMVector3Rotate(XMLoadFloat3(&outLocalCentre), orientation));

        out.position = { static_cast<double>(tf->position.x) + worldCentre.x,
                         static_cast<double>(tf->position.y) + worldCentre.y,
                         static_cast<double>(tf->position.z) + worldCentre.z };

        out.mass          = authored->mass;
        out.friction      = authored->friction;
        out.restitution   = authored->restitution;
        out.gravityFactor = authored->gravityFactor;

        return true;
    }

    // ==========================================================================
    // SESSION
    // ==========================================================================
    uint32_t EditorPhysics::beginPlay(EditorScene& scene) {
        if (!engine.isInitialized()) return 0;

        endPlay();   // defensive: a previous session must not leak bodies
        accumulator = 0.0f;

        uint32_t created = 0;
        for (const entt::entity entity : scene.registry().view<core::RigidBodyComponent>()) {
            physics::BodyDesc desc;
            XMFLOAT3 localCentre{};
            if (!describeBody(scene, entity, desc, localCentre)) continue;

            const physics::BodyHandle body = engine.createBody(desc);
            if (!body.isValid()) continue;

            bodies.emplace(entity, BodyBinding{ body, localCentre });
            ++created;
        }

        // Worth doing once here and never per frame: the tree has just been
        // filled from empty, and Play is a natural pause point.
        engine.optimizeBroadPhase();

        LOG_INFO("[Editor] Play: {} rigid body/bodies simulating against {}.",
                 created,
                 engine.getDefaultGroundPlane().isValid() ? "the default ground plane"
                                                          : "the loaded collision geometry");
        return created;
    }

    void EditorPhysics::endPlay() {
        if (!engine.isInitialized()) {
            bodies.clear();
            return;
        }

        for (const auto& [entity, binding] : bodies) {
            engine.destroyBody(binding.body);
        }
        bodies.clear();
        accumulator = 0.0f;
    }

    // ==========================================================================
    // STEP
    //
    // The same fixed-step accumulator core::Engine uses, and for the same reason:
    // a variable step makes contact resolution frame-rate dependent, which shows
    // up as jitter and as fast bodies tunnelling on slow frames. It is duplicated
    // rather than shared because core::Engine's version also drives the character
    // controller between steps, which the editor has no equivalent of.
    // ==========================================================================
    void EditorPhysics::step(float frameDeltaTime, EditorScene& scene) {
        if (!engine.isInitialized() || !(frameDeltaTime > 0.0f)) return;

        const float fixedDeltaTime = engine.getFixedTimeStep();
        const uint32_t maxSteps    = engine.getMaxStepsPerUpdate();

        // Clamp the frame before it enters the accumulator. A frame that took
        // longer than the step budget can pay off would otherwise queue work that
        // costs more than a frame to clear, which queues more still -- the spiral
        // of death. Dropping the excess makes physics run briefly slow instead.
        const float maxFrameTime = fixedDeltaTime * static_cast<float>(maxSteps);
        accumulator += std::min(frameDeltaTime, maxFrameTime);

        uint32_t steps = 0;
        while (accumulator >= fixedDeltaTime && steps < maxSteps) {
            accumulator -= fixedDeltaTime;
            engine.step(fixedDeltaTime);
            ++steps;
        }

        if (steps == 0) return;

        // --- publish back onto the scene --------------------------------------
        entt::registry& world = scene.registry();

        for (const auto& [entity, binding] : bodies) {
            if (!world.valid(entity)) continue;

            auto* tf = world.try_get<core::transform>(entity);
            if (!tf) continue;

            physics::BodyState state;
            if (!engine.getBodyState(binding.body, state)) continue;

            const XMVECTOR orientation = XMVectorSet(state.rotation.x, state.rotation.y,
                                                     state.rotation.z, state.rotation.w);

            // Undo the collider's centre offset under the body's *current*
            // orientation, so the entity's own pivot lands where it should as the
            // body tumbles. Rotating by the authored orientation instead would
            // make an off-centre model drift as soon as it started spinning.
            XMFLOAT3 worldCentre;
            XMStoreFloat3(&worldCentre, XMVector3Rotate(XMLoadFloat3(&binding.localCentre), orientation));

            tf->position.x = static_cast<float>(state.position.x) - worldCentre.x;
            tf->position.y = static_cast<float>(state.position.y) - worldCentre.y;
            tf->position.z = static_cast<float>(state.position.z) - worldCentre.z;

            tf->setRotationFromQuaternion(orientation);
            tf->updateHistory();
        }
    }
}
