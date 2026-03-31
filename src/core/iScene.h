#pragma once
#include <entt/entt.hpp>
#include "core/assetManager.h"

namespace core {
    class iScene {
    protected:
        entt::registry registry;

    public:
        virtual ~iScene() = default;

        virtual void init(AssetManager& resMgr) = 0;
        virtual void update(float deltaTime) = 0;
        virtual void unload() { registry.clear(); }

        entt::registry& getRegistry() { return registry; }
    };
}