#include "editor/runtimeBodies.h"
#include "editor/editorPhysics.h"
#include "editor/editorScene.h"

#include <algorithm>
#include <cmath>

namespace editor {
    void FixedClock::reset() {
        fraction = 0;
        latest = false;
    }

    int FixedClock::advance(double frameSeconds, int hz, int maxSteps, bool paused, bool singleStep) {
        if (hz <= 0 || maxSteps <= 0) return 0;
        if (paused || singleStep) {
            latest = true;
            return singleStep ? 1 : 0;
        }
        if (!std::isfinite(frameSeconds) || frameSeconds <= 0) return 0;
        // Limit the contribution of a single stall. Preserve sub-tick phase
        // while dropping its excess whole ticks to prevent a catch-up spiral.
        fraction += std::min(frameSeconds * hz, double(maxSteps));
        const int steps = int(std::floor(fraction + 1.e-10));
        fraction = std::max(0., fraction - steps);
        if (steps) latest = false;
        return steps;
    }

    RuntimeBodies::~RuntimeBodies() { end(); }

    void RuntimeBodies::begin(EditorScene& scene, physics::PhysicsEngine& engine) {
        end();
        world = &engine;
        auto& registry = scene.registry();
        for (const auto entity : registry.view<core::RigidBodyComponent, core::transform>()) {
            physics::BodyDesc desc;
            Binding b{};
            if (!EditorPhysics::describeBody(scene, entity, desc, b.offset)) continue;
            const bool dynamic = desc.motion == physics::MotionKind::Dynamic;
            desc.continuous = dynamic;
            b.handle = world->createBody(desc);
            if (!b.handle.isValid()) continue;
            b.entity = entity;
            world->getBodyState(b.handle, b.current);
            b.previous = b.current;
            b.lastRender = registry.get<core::transform>(entity).getMatrix();
            if (dynamic) {
                const auto e = desc.halfExtents;
                b.radius = desc.shape == physics::ShapeKind::Box ? std::hypot(e.x, e.y, e.z) :
                    desc.radius + (desc.shape == physics::ShapeKind::Capsule ? desc.halfHeight : 0);
            }
            bindings.push_back(b);
        }
    }

    void RuntimeBodies::end() {
        if (bound) restore(*bound);
        if (world) {
            for (const auto& b : bindings) world->destroyBody(b.handle);
            bindings.clear();
            world = nullptr;
        }
    }

    void RuntimeBodies::demand(std::vector<physics::DemandBody>& bodies) const {
        for (const auto& b : bindings) {
            if (b.radius <= 0) continue;
            // Keep sleeping bodies covered so excavation can wake them.
            const auto v = b.current.linearVelocity;
            bodies.push_back({b.current.position, {v.x, v.y, v.z}, {b.radius, b.radius, b.radius}});
        }
    }

    void RuntimeBodies::stepped() {
        for (auto& b : bindings) {
            if (b.radius <= 0) continue;
            b.previous = b.current;
            world->getBodyState(b.handle, b.current);
        }
    }

    void RuntimeBodies::bind(EditorScene& scene, float alpha) {
        using namespace DirectX;
        if (bound) restore(*bound);
        if (bindings.empty()) return;
        bound = &scene;
        alpha = std::clamp(alpha, 0.f, 1.f);
        auto& registry = scene.registry();
        for (auto& b : bindings) {
            if (b.radius <= 0 || !registry.valid(b.entity)) continue;
            auto* tf = registry.try_get<core::transform>(b.entity);
            if (!tf) continue;
            b.saved = *tf;
            b.overridden = true;
            const auto q = XMQuaternionSlerp(XMLoadFloat4(&b.previous.rotation),
                                             XMLoadFloat4(&b.current.rotation), alpha);
            XMFLOAT3 centre;
            XMStoreFloat3(&centre, XMVector3Rotate(XMLoadFloat3(&b.offset), q));
            const auto p = b.previous.position;
            const auto n = b.current.position;
            tf->position = {float(p.x + alpha * (n.x - p.x)) - centre.x,
                            float(p.y + alpha * (n.y - p.y)) - centre.y,
                            float(p.z + alpha * (n.z - p.z)) - centre.z};
            tf->setRotationFromQuaternion(q);
            tf->previousMatrix = b.lastRender;
            tf->currentMatrix = b.lastRender = tf->getMatrix();
        }
    }

    void RuntimeBodies::restore(EditorScene& scene) {
        if (bound != &scene) return;
        auto& registry = scene.registry();
        for (auto& b : bindings) {
            if (!b.overridden) continue;
            b.overridden = false;
            if (registry.valid(b.entity)) {
                if (auto* tf = registry.try_get<core::transform>(b.entity)) *tf = b.saved;
            }
        }
        bound = nullptr;
    }
}
