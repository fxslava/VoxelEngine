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

    constexpr float kMinExtent = 0.02f;
}

namespace editor {
    bool EditorPhysics::initialize() {
        physics::PhysicsEngineDesc desc;

        desc.maxBodies = 4096;
        desc.createDefaultGroundPlane = true;
        desc.groundPlaneHeight = 0.0;

        if (!engine.initialize(desc)) {
            LOG_ERROR("[Editor] Physics unavailable — Play mode will not simulate.");
            return false;
        }

        engine.setUniformGravity({ 0.0f, -9.81f, 0.0f });
        return true;
    }

    void EditorPhysics::shutdown() {
        endPlay();
        engine.shutdown();
    }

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

            out.radius     = std::max({ halfX, halfY, halfZ });
            out.halfHeight = std::max(halfY - out.radius, kMinExtent);

            if (const auto* mesh = world.try_get<core::MeshComponent>(entity)) {
                if (mesh->indexCount != 0) {
                    outLocalCentre.x = (mesh->aabbMin.x + mesh->aabbMax.x) * 0.5f * tf->scale.x;
                    outLocalCentre.y = (mesh->aabbMin.y + mesh->aabbMax.y) * 0.5f * tf->scale.y;
                    outLocalCentre.z = (mesh->aabbMin.z + mesh->aabbMax.z) * 0.5f * tf->scale.z;
                }
            }
        }

        const XMVECTOR orientation = tf->getRotationQuaternion();

        XMFLOAT4 rotation;
        XMStoreFloat4(&rotation, orientation);
        out.rotation = rotation;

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

    uint32_t EditorPhysics::beginPlay(EditorScene& scene) {
        if (!engine.isInitialized()) return 0;

        endPlay();
        accumulator = 0.0f;

        uint32_t created = 0;
        for (const entt::entity entity : scene.registry().view<core::RigidBodyComponent>()) {
            physics::BodyDesc desc;
            XMFLOAT3 localCentre{};
            if (!describeBody(scene, entity, desc, localCentre)) continue;

            const physics::BodyHandle body = engine.createBody(desc);
            if (!body.isValid()) continue;

            double radius = 0;
            if (desc.motion == physics::MotionKind::Dynamic) {
                const auto e = desc.halfExtents;
                radius = desc.shape == physics::ShapeKind::Box ? std::hypot(e.x,e.y,e.z) :
                    desc.radius + (desc.shape == physics::ShapeKind::Capsule ? desc.halfHeight : 0);
            }
            bodies.emplace(entity, BodyBinding{ body, localCentre, radius });
            ++created;
        }

        engine.optimizeBroadPhase();

        LOG_INFO("[Editor] Play: {} rigid body/bodies simulating against {}.",
                 created,
                 engine.getDefaultGroundPlane().isValid() ? "the default ground plane"
                                                          : "the loaded collision geometry");
        return created;
    }

    std::vector<physics::DemandBody> EditorPhysics::collisionDemand() const {
        std::vector<physics::DemandBody> active;
        for (const auto& entry : bodies) {
            const auto& binding = entry.second;
            physics::BodyState s;
            const double r = binding.sweepRadius;
            if (r <= 0 || !engine.getBodyState(binding.body, s) || !s.isActive) continue;
            const auto v = s.linearVelocity;
            active.push_back({s.position, {v.x,v.y,v.z}, {r,r,r}});
            if (active.size() == 32) break;
        }
        return active;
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

    void EditorPhysics::step(float frameDeltaTime, EditorScene& scene) {
        if (!engine.isInitialized() || !(frameDeltaTime > 0.0f)) return;

        const float fixedDeltaTime = engine.getFixedTimeStep();
        const uint32_t maxSteps    = engine.getMaxStepsPerUpdate();

        const float maxFrameTime = fixedDeltaTime * static_cast<float>(maxSteps);
        accumulator += std::min(frameDeltaTime, maxFrameTime);

        uint32_t steps = 0;
        while (accumulator >= fixedDeltaTime && steps < maxSteps) {
            accumulator -= fixedDeltaTime;
            engine.step(fixedDeltaTime);
            ++steps;
        }

        if (steps == 0) return;

        entt::registry& world = scene.registry();

        for (const auto& [entity, binding] : bodies) {
            if (!world.valid(entity)) continue;

            auto* tf = world.try_get<core::transform>(entity);
            if (!tf) continue;

            physics::BodyState state;
            if (!engine.getBodyState(binding.body, state)) continue;

            const XMVECTOR orientation = XMVectorSet(state.rotation.x, state.rotation.y,
                                                     state.rotation.z, state.rotation.w);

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
