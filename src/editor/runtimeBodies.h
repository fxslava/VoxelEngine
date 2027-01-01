#pragma once
#include "physics/terrainDemand.h"
#include "scene/transform.h"

#include <entt/entt.hpp>
#include <vector>

namespace physics { class PhysicsEngine; }
namespace editor {
    class EditorScene;

    class FixedClock {
    public:
        void reset();
        int advance(double frameSeconds, int hz, int maxSteps, bool paused, bool singleStep);
        float alpha() const { return latest ? 1.f : static_cast<float>(fraction); }
    private:
        double fraction = 0;
        bool latest = false;
    };

    // The scene and world outlive this binding. No registry pointers into
    // component storage survive a frame (EnTT may relocate those components).
    class RuntimeBodies {
    public:
        RuntimeBodies() = default;
        ~RuntimeBodies();
        RuntimeBodies(const RuntimeBodies&) = delete;
        RuntimeBodies& operator=(const RuntimeBodies&) = delete;

        void begin(EditorScene&, physics::PhysicsEngine&);
        void end();
        void demand(std::vector<physics::DemandBody>&) const;
        void stepped();
        void bind(EditorScene&, float alpha);
        void restore(EditorScene&);

    private:
        struct Binding {
            entt::entity entity;
            physics::BodyHandle handle;
            physics::BodyState previous, current;
            DirectX::XMFLOAT3 offset;
            double radius;
            core::transform saved;
            DirectX::XMMATRIX lastRender = DirectX::XMMatrixIdentity();
            bool overridden = false;
        };

        physics::PhysicsEngine* world = nullptr;
        EditorScene* bound = nullptr;
        std::vector<Binding> bindings;
    };
}
