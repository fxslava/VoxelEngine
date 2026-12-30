#pragma once
#include "geometry/library.h"
#include <entt/entt.hpp>
#include <nlohmann/json.hpp>

namespace core {
    // Capture only small mutable components and shared ownership of immutable
    // mesh data on the UI thread. The file worker expands the large arrays.
    struct SceneSnapshot {
        nlohmann::json document;
        geometry::Library geometry;

        void encodeGeometry() {
            for (const auto& entry : geometry.assets)
                document["geometry"][entry.first] = geometry::encodeMesh(*entry.second);
        }
    };

    SceneSnapshot captureScene(const entt::registry& registry, const std::string& sceneName);
}
