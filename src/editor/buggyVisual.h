#pragma once
#include "physics/buggy.h"
#include <entt/entt.hpp>
#include <vector>

namespace core { class AssetManager; struct AssetHandle; }
namespace editor {
// These records exist only between render extraction and Present.
class BuggyVisual {
    struct Part {
        int joint;
        std::shared_ptr<core::AssetHandle> mesh;
        physics::Float3 color;
        DirectX::XMMATRIX previous;
        bool first=true;
    };
    std::vector<Part> parts;
    std::vector<entt::entity> submitted;
public:
    void build(core::AssetManager&, const std::vector<physics::BodyDesc>& course);
    void submit(entt::registry&, const physics::BuggyState&);
    void retire(entt::registry&);
    void clear() { parts.clear(); }
};
}

