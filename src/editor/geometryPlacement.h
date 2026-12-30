#pragma once
#include "editor/editorScene.h"
#include "editor/commands/editorUndo.h"
#include "geometry/library.h"
#include "scene/transform.h"

namespace editor {
    inline geometry::Library& geometryLibrary(EditorScene& scene) {
        auto& ctx = scene.registry().ctx();
        if (auto* library = ctx.find<geometry::Library>()) return *library;
        return ctx.emplace<geometry::Library>();
    }

    // The caller supplies the finished Placer transform. No picking or cursor state.
    inline entt::entity instantiateGeometry(EditorScene& scene, EditorUndo& history,
                                            const std::string& id, const core::transform& pose,
                                            core::VoxelBlendMode blend = core::VoxelBlendMode::Union,
                                            const std::string& name = "Mesh Solid") {
        auto asset = geometryLibrary(scene).find(id);
        if (!asset || scene.fileBusy()) return entt::null;
        auto& world = scene.registry();
        if (asset->solid && !scene.canAddNodes(2, true)) return entt::null;
        auto e = asset->solid
            ? scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Mesh, name, pose.position)
            : scene.instantiateMesh("geometry://" + id, name, pose.position);
        if (e == entt::null) return e;
        auto& transform = world.get<core::transform>(e);
        transform = pose;
        transform.updateHistory();
        if (asset->solid) {
            world.emplace<core::VoxelMeshComponent>(e, core::VoxelMeshComponent{asset});
            auto root = scene.instantiateProceduralLayer(blend, "Layer: " + name, scene.uuidOf(e));
            if (root == entt::null) {
                world.destroy(e);
                return entt::null;
            }
            auto& layer = world.get<core::ProceduralLayerComponent>(root);
            for (auto other : world.view<core::ProceduralLayerComponent>()) {
                const auto order = world.get<core::ProceduralLayerComponent>(other).layerOrder;
                if (other != root && order >= layer.layerOrder && order < INT32_MAX) layer.layerOrder = order + 1;
            }
            history.recordCreateWrapped(e, root, "Create Mesh Solid");
        } else history.recordCreate(e, "Create Static Mesh");
        scene.select(e);
        return e;
    }
}
