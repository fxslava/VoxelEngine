#pragma once
#include "physics/physicsEngine.h"
#include "physics/terrainDemand.h"

#include <entt/entt.hpp>
#include <unordered_map>

namespace editor {
    class EditorScene;

    class EditorPhysics {
    public:
        bool initialize();
        void shutdown();

        bool isInitialized() const { return engine.isInitialized(); }

        uint32_t beginPlay(EditorScene& scene);

        void endPlay();

        void step(float frameDeltaTime, EditorScene& scene);

        physics::PhysicsEngine& physicsEngine() { return engine; }

        uint32_t liveBodyCount() const { return static_cast<uint32_t>(bodies.size()); }
        std::vector<physics::DemandBody> collisionDemand() const;

        static bool describeBody(const EditorScene& scene,
                          entt::entity entity,
                          physics::BodyDesc& outDesc,
                          DirectX::XMFLOAT3& outLocalCentre);

    private:
        struct BodyBinding {
            physics::BodyHandle body;
            DirectX::XMFLOAT3   localCentre{ 0.0f, 0.0f, 0.0f };
            double sweepRadius = 0;
        };

        physics::PhysicsEngine engine;

        std::unordered_map<entt::entity, BodyBinding> bodies;

        float accumulator = 0.0f;
    };
}
