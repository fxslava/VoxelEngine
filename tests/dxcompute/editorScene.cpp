#include "dxcompute/density.h"
#include "editor/editorScene.h"
#include "scene/sceneSerializer.h"
#include "scene/transform.h"
#include "scene/uuid.h"

#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <thread>

namespace {
    class ProceduralEditor : public testing::Test {
    protected:
        editor::EditorScene scene;
        const std::string path = (std::filesystem::temp_directory_path()
            / (core::uuidToString(core::makeUUID()) + ".scene")).string();

        void TearDown() override {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }

        bool drainFileTask() {
            using namespace std::chrono_literals;
            const auto deadline = std::chrono::steady_clock::now() + 10s;
            while (scene.fileBusy() && std::chrono::steady_clock::now() < deadline) {
                if (scene.pollFileTask()) return true;
                std::this_thread::sleep_for(1ms);
            }
            EXPECT_FALSE(scene.fileBusy());
            return false;
        }
    };

    TEST_F(ProceduralEditor, FocusResolvesParentTransformAndCutterBounds) {
        const auto op = scene.instantiateCsgOperator(core::VoxelBlendMode::Subtract, "Cut", {10, 0, 0});
        const auto block = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box, "Solid", {});
        const auto cut = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Sphere, "Void", {2, 0, 0});
        auto& combine = scene.registry().get<core::VoxelOperatorComponent>(op);
        combine.operandA = scene.uuidOf(block);
        combine.operandB = scene.uuidOf(cut);
        scene.registry().get<core::transform>(op).scale = {2, 2, 2};
        DirectX::XMFLOAT3 center;
        float radius = 0;
        ASSERT_TRUE(scene.boundingSphere(cut, center, radius));
        EXPECT_FLOAT_EQ(center.x, 14.0f);
        EXPECT_GE(radius, 20.0f);
    }

    TEST_F(ProceduralEditor, FileWorkerPublishesOnlyIfStillCurrent) {
        const auto sphere = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Sphere, "Ball", {});
        const auto id = scene.uuidOf(sphere);
        scene.wrapInProceduralLayer(sphere);
        scene.beginSave(path);
        scene.registry().get<core::VoxelSphereComponent>(sphere).radius = 7.0f;
        scene.markDirty();
        EXPECT_FALSE(drainFileTask());
        EXPECT_EQ(scene.currentPath(), path);
        EXPECT_TRUE(scene.isDirty());

        scene.beginOpen(path);
        scene.destroyEntityTree(sphere);
        EXPECT_FALSE(drainFileTask());
        EXPECT_EQ(scene.findByUUID(id), static_cast<entt::entity>(entt::null));
        scene.beginOpen(path);
        ASSERT_TRUE(drainFileTask()) << scene.diagnostic();
        const auto loaded = scene.findByUUID(id);
        ASSERT_NE(loaded, static_cast<entt::entity>(entt::null));
        EXPECT_FLOAT_EQ(scene.registry().get<core::VoxelSphereComponent>(loaded).radius, 10.0f);
        EXPECT_FALSE(scene.isDirty());
        EXPECT_FALSE(std::filesystem::exists(std::filesystem::path(path).replace_extension(".layers")));
    }

    TEST_F(ProceduralEditor, UnsupportedLayerPreservesSelectionAndAuthoredScene) {
        const auto box = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box, "Keep", {});
        scene.select(box);
        ASSERT_TRUE(core::SceneSerializer::writeJsonFile(path,
            R"({"version":1,"entities":[{"name":"Frozen","voxelNode":{},"voxelLayer":{"source":1}}]})"));
        EXPECT_FALSE(scene.loadFromFile(path));
        EXPECT_FALSE(scene.diagnostic().empty());
        EXPECT_EQ(scene.selection(), box);
        EXPECT_EQ(scene.displayName(box), "Keep");
        EXPECT_TRUE(scene.currentPath().empty());
        EXPECT_TRUE(scene.isDirty());
    }

    TEST_F(ProceduralEditor, CreationAndDuplicationRespectShaderCapacity) {
        entt::entity last = entt::null;
        for (unsigned i = 0; i < dxcompute::Density::MaxPrimitives; ++i) {
            last = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Cylinder, "Column", {});
            ASSERT_NE(last, static_cast<entt::entity>(entt::null));
        }
        EXPECT_EQ(scene.duplicate(last), static_cast<entt::entity>(entt::null));
        EXPECT_EQ(scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box, "Excess", {}), static_cast<entt::entity>(entt::null));
        scene.destroyEntity(last);
        EXPECT_NE(scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box, "Replacement", {}), static_cast<entt::entity>(entt::null));
    }
}
