#pragma once
#include "scene/sceneComponents.h"

#include <entt/entt.hpp>

#include <string>

namespace core {
    class SceneSerializer {
    public:
        static constexpr int kFormatVersion = 1;

        static std::string toJson(const entt::registry& registry,
                                  const std::string& sceneName = "Untitled");

        static bool fromJson(entt::registry& registry, const std::string& json);

        static std::string entityToJson(const entt::registry& registry, entt::entity entity);

        static entt::entity entityFromJson(entt::registry& registry, const std::string& json);

        static GlobalVoxelSettings voxelSettingsOf(const entt::registry& registry);
        static void setVoxelSettings(entt::registry& registry, const GlobalVoxelSettings& settings);

        static bool saveToFile(const entt::registry& registry,
                               const std::string& path,
                               const std::string& sceneName = "Untitled");
        static bool writeJsonFile(const std::string& path, const std::string& text);
        static bool loadFromFile(entt::registry& registry, const std::string& path);
    };
}
