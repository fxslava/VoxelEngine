#pragma once
#include "editor/commands/editorUndo.h"
#include "scene/components.h"

namespace editor {
    inline entt::entity placePointLight(EditorScene& scene, EditorUndo& undo, const std::string& name,
                                        DirectX::XMFLOAT3 position, const core::PointLightComponent& light) {
        if (scene.fileBusy()) return entt::null;
        const auto e = scene.createEmpty(name,position);
        scene.registry().emplace<core::PointLightComponent>(e,light);
        scene.select(e);
        undo.recordCreate(e,"Create point light");
        return e;
    }
}
