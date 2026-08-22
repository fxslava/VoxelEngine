#pragma once
#include <entt/entt.hpp>
#include "core/engineContext.h"
#include "scene/camera.h"

namespace core {
    class iScene {
    protected:
        entt::registry registry;

    public:
        virtual ~iScene() = default;

        virtual void init(EngineContext* ctx) = 0;
        virtual void update(float deltaTime) = 0;
        virtual const camera& getMainCamera() const = 0;
        virtual void unload() { registry.clear(); }

        entt::registry& getRegistry() { return registry; }
    };
}
