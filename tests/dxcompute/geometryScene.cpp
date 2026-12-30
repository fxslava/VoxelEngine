#include "editor/geometryPlacement.h"
#include "scene/sceneSerializer.h"
#include <gtest/gtest.h>

namespace {
TEST(GeometryScene, EmbeddedInstancesAndHistory) {
    editor::EditorScene scene;
    editor::EditorUndo history;
    history.initialize(&scene);
    auto& library = editor::geometryLibrary(scene);
    geometry::Mesh mesh;
    mesh.source = "removed-source.obj";
    mesh.positions = {{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    mesh.indices = {0,2,1};
    geometry::MeshReport report;
    ASSERT_TRUE(geometry::prepareMesh(mesh, {}, report));
    auto surface = library.add(mesh);
    core::transform pose;
    pose.position = {-33,4,-12};
    auto e = editor::instantiateGeometry(scene, history, surface->id, pose,
                                         core::VoxelBlendMode::Union, "Open");
    ASSERT_NE(e, entt::entity(entt::null));
    const auto uuid = scene.uuidOf(e);
    ASSERT_TRUE(history.undo());
    EXPECT_EQ(scene.findByUUID(uuid), entt::entity(entt::null));
    ASSERT_TRUE(history.redo());
    ASSERT_NE(scene.findByUUID(uuid), entt::entity(entt::null));

    mesh.indices = {0,2,1,0,1,3,1,2,3,0,3,2};
    geometry::MeshOptions options;
    options.solid = true;
    ASSERT_TRUE(geometry::prepareMesh(mesh, options, report)) << report.error;
    auto solid = library.add(mesh);
    for (auto op : {core::VoxelBlendMode::Union, core::VoxelBlendMode::Subtract}) {
        pose.position.x += 3;
        pose.rotation.y += .4f;
        pose.scale = {1,2,3};
        ASSERT_NE(editor::instantiateGeometry(scene,history,solid->id,pose,op), entt::entity(entt::null));
    }
    ASSERT_TRUE(history.undo());
    ASSERT_TRUE(history.redo());
    const auto snapshot = core::SceneSerializer::toJson(scene.registry(), "Embedded");
    auto data = nlohmann::json::parse(snapshot);
    EXPECT_EQ(data["geometry"].size(), 2u);
    entt::registry restored;
    ASSERT_TRUE(core::SceneSerializer::fromJson(restored,snapshot));
    auto& assets = restored.ctx().get<geometry::Library>();
    auto shape = assets.find(solid->id);
    ASSERT_TRUE(shape);
    EXPECT_EQ(restored.view<core::VoxelMeshComponent>().size(), 2u);
    for (auto node : restored.view<core::VoxelMeshComponent>()) {
        EXPECT_EQ(restored.get<core::VoxelMeshComponent>(node).mesh,shape);
        EXPECT_FLOAT_EQ(restored.get<core::transform>(node).scale.y,2);
    }
    ASSERT_EQ(restored.view<core::MeshAssetComponent>().size(), 1u);
    auto uri = restored.get<core::MeshAssetComponent>(restored.view<core::MeshAssetComponent>().front()).meshUri;
    EXPECT_EQ(assets.resolve(uri), assets.find(surface->id));
    auto broken = data;
    broken["geometry"].erase(solid->id);
    EXPECT_FALSE(core::SceneSerializer::fromJson(restored, broken.dump()));
    EXPECT_EQ(restored.view<core::VoxelMeshComponent>().size(), 2u);
    broken = data;
    broken["geometry"][solid->id]["indices"][1] = 100;
    EXPECT_FALSE(core::SceneSerializer::fromJson(restored, broken.dump()));
    EXPECT_EQ(restored.view<core::VoxelMeshComponent>().size(), 2u);
}
}
