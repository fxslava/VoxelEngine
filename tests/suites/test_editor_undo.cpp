#include <gtest/gtest.h>

#include "compute/svo/csgTree.h"
#include "editor/commands/commandHistory.h"
#include "editor/commands/editorCommands.h"
#include "editor/commands/editorUndo.h"
#include "editor/editorScene.h"
#include "scene/sceneSerializer.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include "scene/uuid.h"

#include <DirectXMath.h>
#include <entt/entt.hpp>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using DirectX::XMFLOAT3;
using editor::CommandContext;
using editor::CommandHistory;
using editor::ComponentPresenceCommand;
using editor::ComponentValueCommand;
using editor::EntityLifetimeCommand;

namespace {
    using RigidBodyPresence = ComponentPresenceCommand<core::RigidBodyComponent>;
    using TransformEdit     = ComponentValueCommand<core::transform>;

    class EditorUndoTest : public ::testing::Test {
    protected:
        editor::EditorScene scene;
        CommandHistory history;
        CommandContext ctx;

        void SetUp() override {
            scene.initialize(nullptr, nullptr);
            ctx.scene = &scene;
        }

        const core::transform& transformOf(entt::entity entity) const {
            return scene.registry().get<core::transform>(entity);
        }

        entt::entity byId(uint64_t uuid) const { return scene.findByUUID(uuid); }

        static bool exists(entt::entity entity) { return entity != entt::null; }

        struct Hierarchy {
            editor::EditorUndo undo;
            uint64_t a{}, b{}, add{}, cut{}, inner{}, outer{};
            std::vector<uint64_t> order;
        };

        // Group the selected geometry as the Outliner does. Wrappers must
        // travel with their contents and retain their original CSG order.
        void buildHierarchy(Hierarchy& h) {
            h.undo.initialize(&scene);
            const auto left = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Sphere, "Left", {-4, 0, 0});
            const auto right = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Sphere, "Right", {4, 0, 0});
            h.a = scene.uuidOf(left);
            h.b = scene.uuidOf(right);
            const auto add = scene.wrapInProceduralLayer(left);
            const auto cut = scene.instantiateProceduralLayer(core::VoxelBlendMode::Subtract, "Cut", h.b);
            ASSERT_TRUE(exists(add));
            ASSERT_TRUE(exists(cut));
            scene.registry().get<core::ProceduralLayerComponent>(cut).layerOrder = 1;
            h.add = scene.uuidOf(add);
            h.cut = scene.uuidOf(cut);
            h.order = {h.add, h.cut};
            scene.refreshCsgTree();
            ASSERT_EQ(scene.csgTree().layerStack(), h.order);

            scene.select(right);
            scene.select(left, true);
            ASSERT_EQ(scene.selectedIds().size(), 2u);
            const auto inner = h.undo.groupSelection("Inner");
            ASSERT_TRUE(exists(inner));
            h.inner = scene.uuidOf(inner);
            ASSERT_TRUE(scene.isSelected(inner));
            const auto outer = h.undo.groupSelection("Outer");
            ASSERT_TRUE(exists(outer));
            h.outer = scene.uuidOf(outer);
            scene.refreshCsgTree();
            const auto& tree = scene.csgTree();
            ASSERT_TRUE(tree.rejected().empty());
            ASSERT_EQ(tree.parentOf(h.inner), h.outer);
            ASSERT_EQ(tree.parentOf(h.add), h.inner);
            ASSERT_EQ(tree.parentOf(h.cut), h.inner);
            ASSERT_EQ(tree.parentOf(h.a), h.add);
            ASSERT_EQ(tree.parentOf(h.b), h.cut);
            ASSERT_EQ(scene.selectedLayers(), h.order);
            ASSERT_EQ(h.undo.depth(), 2u);
        }

        static void expectWorld(const editor::EditorScene& doc, uint64_t id,
                                const compute::svo::Affine3x4& expected) {
            const auto* current = doc.csgTree().globalTransform(id);
            ASSERT_NE(current, nullptr);
            for (int i = 0; i < 12; ++i)
                EXPECT_NEAR(current->objectToWorld.m[i], expected.m[i], 1e-4f) << "matrix element " << i;
        }
    };

    TEST_F(EditorUndoTest, HierarchyInheritsTransformAndPreservesWorldPoseOnReparent) {
        Hierarchy h;
        ASSERT_NO_FATAL_FAILURE(buildHierarchy(h));
        const auto& tree = scene.csgTree();
        auto& root = scene.registry().get<core::transform>(byId(h.outer));
        const auto before = root;
        root.position = {80, 10, -8};
        root.rotation.z = DirectX::XM_PIDIV2;
        root.scale = {2, 2, 2};
        root.updateHistory();
        h.undo.recordChange(byId(h.outer), before, root, "Transform outer group");
        scene.refreshCsgTree();

        // Independent expected coordinates for a 90 degree turn about Z.
        const compute::svo::Affine3x4 left{{0,-2,0,80, 2,0,0,2, 0,0,2,-8}};
        const compute::svo::Affine3x4 right{{0,-2,0,80, 2,0,0,18, 0,0,2,-8}};
        expectWorld(scene, h.a, left);
        expectWorld(scene, h.b, right);
        EXPECT_TRUE(tree.verifyTransformsFromScratch());
        EXPECT_TRUE(compute::svo::boundsContains(tree.dirtyWorldBox(), {-4, 0, 0}));
        EXPECT_TRUE(compute::svo::boundsContains(tree.dirtyWorldBox(), {80, 18, -8}));
        ASSERT_TRUE(h.undo.undo());
        scene.refreshCsgTree();
        ASSERT_NE(tree.globalTransform(h.a), nullptr);
        EXPECT_NEAR(tree.globalTransform(h.a)->objectToWorld.translation(0), -4, 1e-4f);
        ASSERT_TRUE(h.undo.redo());
        scene.refreshCsgTree();
        expectWorld(scene, h.a, left);

        ASSERT_TRUE(h.undo.reparentCsgNode(h.cut, 0, 0));
        scene.refreshCsgTree();
        EXPECT_EQ(tree.parentOf(h.cut), 0u);
        expectWorld(scene, h.b, right);
        ASSERT_TRUE(h.undo.undo());
        scene.refreshCsgTree();
        EXPECT_EQ(tree.parentOf(h.cut), h.inner);
        expectWorld(scene, h.b, right);
        ASSERT_TRUE(h.undo.redo());
        scene.refreshCsgTree();
        EXPECT_EQ(tree.parentOf(h.cut), 0u);
        expectWorld(scene, h.b, right);
        ASSERT_TRUE(h.undo.reparentCsgNode(h.cut, h.outer, 0));
        scene.refreshCsgTree();
        EXPECT_EQ(tree.parentOf(h.cut), h.outer);
        expectWorld(scene, h.b, right);
        EXPECT_EQ(tree.layerStack(), h.order);
        EXPECT_TRUE(tree.verifyTransformsFromScratch());
    }

    TEST_F(EditorUndoTest, HierarchyRejectsCyclesSlotTheftAndUnrepresentableShearAtomically) {
        Hierarchy h;
        ASSERT_NO_FATAL_FAILURE(buildHierarchy(h));
        const auto& tree = scene.csgTree();
        EXPECT_FALSE(h.undo.reparentCsgNode(h.outer, h.inner, 0));
        EXPECT_FALSE(h.undo.reparentCsgNode(h.inner, h.inner, 0));
        EXPECT_FALSE(h.undo.reparentCsgNode(h.a, h.outer, 0));
        scene.registry().get<core::transform>(byId(h.outer)).scale = {3, 1, 2};
        scene.registry().get<core::transform>(byId(h.inner)).rotation.z = DirectX::XM_PIDIV4;
        scene.refreshCsgTree();
        ASSERT_NE(tree.globalTransform(h.b), nullptr);
        const auto world = tree.globalTransform(h.b)->objectToWorld;
        EXPECT_FALSE(h.undo.reparentCsgNode(h.inner, 0, 0));
        scene.refreshCsgTree();
        EXPECT_EQ(h.undo.depth(), 2u);
        EXPECT_EQ(tree.parentOf(h.outer), 0u);
        EXPECT_EQ(tree.parentOf(h.inner), h.outer);
        EXPECT_EQ(tree.parentOf(h.a), h.add);
        EXPECT_TRUE(tree.rejected().empty());
        expectWorld(scene, h.b, world);
    }

    TEST_F(EditorUndoTest, HierarchyLockVisibilityAndTransformsSurviveReload) {
        Hierarchy h;
        ASSERT_NO_FATAL_FAILURE(buildHierarchy(h));
        auto& root = scene.registry().get<core::VoxelNodeComponent>(byId(h.outer));
        scene.registry().get<core::transform>(byId(h.inner)).position = {2, -3, 7};
        const auto before = root;
        root.locked = true;
        root.enabled = false;
        h.undo.recordChange(byId(h.outer), before, root, "Hide and lock");
        scene.refreshCsgTree();
        ASSERT_TRUE(scene.locked(byId(h.b)));
        EXPECT_FALSE(h.undo.reparentCsgNode(h.cut, 0, 0));
        EXPECT_EQ(h.undo.duplicateTree(byId(h.inner)), entt::null);
        h.undo.recordDestroyTree(byId(h.add), "Delete locked subtree");
        ASSERT_TRUE(exists(byId(h.add)));
        EXPECT_EQ(h.undo.depth(), 3u);

        editor::EditorScene restored;
        restored.initialize(nullptr, nullptr);
        ASSERT_TRUE(core::SceneSerializer::fromJson(restored.registry(),
            core::SceneSerializer::toJson(scene.registry(), "Nested groups")));
        restored.refreshCsgTree();
        const auto& tree = restored.csgTree();
        ASSERT_TRUE(tree.rejected().empty());
        ASSERT_NE(tree.find(h.b), nullptr);
        EXPECT_EQ(tree.parentOf(h.inner), h.outer);
        EXPECT_EQ(tree.parentOf(h.cut), h.inner);
        EXPECT_EQ(tree.parentOf(h.b), h.cut);
        EXPECT_EQ(tree.layerStack(), h.order);
        EXPECT_EQ(tree.find(h.b)->joinOp, core::VoxelBlendMode::Subtract);
        EXPECT_FALSE(tree.find(h.b)->effectiveEnabled);
        EXPECT_TRUE(restored.locked(restored.findByUUID(h.b)));
        expectWorld(restored, h.b, {{1,0,0,6, 0,1,0,-3, 0,0,1,7}});
        ASSERT_TRUE(h.undo.undo());
        scene.refreshCsgTree();
        EXPECT_FALSE(scene.locked(byId(h.b)));
        ASSERT_NE(scene.csgTree().find(h.b), nullptr);
        EXPECT_TRUE(scene.csgTree().find(h.b)->effectiveEnabled);
        ASSERT_TRUE(h.undo.redo());
        scene.refreshCsgTree();
        EXPECT_TRUE(scene.locked(byId(h.b)));
    }

    TEST_F(EditorUndoTest, HierarchyDuplicateDeleteAndGroupingAreSingleUndoSteps) {
        Hierarchy h;
        ASSERT_NO_FATAL_FAILURE(buildHierarchy(h));
        const auto& tree = scene.csgTree();
        const auto original = tree.subtree(h.outer);
        ASSERT_EQ(original.size(), 6u);
        ASSERT_TRUE(h.undo.undo());
        scene.refreshCsgTree();
        EXPECT_FALSE(exists(byId(h.outer)));
        EXPECT_EQ(tree.parentOf(h.inner), 0u);
        ASSERT_TRUE(h.undo.redo());
        scene.refreshCsgTree();
        EXPECT_EQ(tree.parentOf(h.inner), h.outer);
        const auto copy = h.undo.duplicateTree(byId(h.outer));
        ASSERT_TRUE(exists(copy));
        const auto clone = scene.uuidOf(copy);
        scene.refreshCsgTree();
        const auto copies = tree.subtree(clone);
        ASSERT_EQ(copies.size(), original.size());
        for (auto id : copies)
            EXPECT_EQ(std::find(original.begin(), original.end(), id), original.end());
        EXPECT_TRUE(tree.rejected().empty());
        EXPECT_EQ(tree.layerStack().size(), 4u);
        EXPECT_EQ(h.undo.depth(), 3u);
        ASSERT_TRUE(h.undo.undo());
        scene.refreshCsgTree();
        for (auto id : copies) EXPECT_FALSE(exists(byId(id)));
        EXPECT_EQ(tree.layerStack(), h.order);
        ASSERT_TRUE(h.undo.redo());
        scene.refreshCsgTree();
        EXPECT_EQ(tree.subtree(clone), copies);

        h.undo.recordDestroyTree(byId(h.outer), "Delete hierarchy");
        scene.refreshCsgTree();
        for (auto id : original) EXPECT_FALSE(exists(byId(id)));
        EXPECT_EQ(tree.subtree(clone), copies);
        EXPECT_EQ(h.undo.depth(), 4u);
        ASSERT_TRUE(h.undo.undo());
        scene.refreshCsgTree();
        EXPECT_EQ(tree.subtree(h.outer), original);
        EXPECT_EQ(tree.subtree(clone), copies);
        EXPECT_EQ(tree.parentOf(h.b), h.cut);
        ASSERT_TRUE(h.undo.redo());
        scene.refreshCsgTree();
        EXPECT_TRUE(tree.subtree(h.outer).empty());
        EXPECT_EQ(tree.subtree(clone), copies);
        EXPECT_TRUE(tree.rejected().empty());
    }

    TEST_F(EditorUndoTest, FreshOperandInheritsOperatorFrameWhileDraggedOperandKeepsWorldPose) {
        using Command = editor::ReparentCsgNodeCommand;
        const auto group = scene.instantiateCsgOperator(core::VoxelBlendMode::Subtract, "Cut", {40, 0, 0});
        const auto fresh = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box, "Solid", {});
        const auto moved = scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Sphere, "Cutter", {42, 0, 0});
        const auto parent = scene.uuidOf(group);
        auto created = Command::capture(scene, scene.uuidOf(fresh), parent, 0, Command::Placement::KeepLocal);
        ASSERT_NE(created, nullptr);
        history.push(std::move(created), false);
        EXPECT_FLOAT_EQ(transformOf(fresh).position.x, 0.0f);

        auto dragged = Command::capture(scene, scene.uuidOf(moved), parent, 1);
        ASSERT_NE(dragged, nullptr);
        history.push(std::move(dragged), false);
        EXPECT_FLOAT_EQ(transformOf(moved).position.x, 2.0f);
        ASSERT_TRUE(history.undo(ctx));
        EXPECT_FLOAT_EQ(transformOf(moved).position.x, 42.0f);
        ASSERT_TRUE(history.undo(ctx));
        EXPECT_EQ(scene.registry().get<core::VoxelOperatorComponent>(group).operandA, 0u);
        ASSERT_TRUE(history.redo(ctx));
        ASSERT_TRUE(history.redo(ctx));
        EXPECT_FLOAT_EQ(transformOf(fresh).position.x, 0.0f);
        EXPECT_FLOAT_EQ(transformOf(moved).position.x, 2.0f);
    }

    TEST_F(EditorUndoTest, UndoRestoresATransformAndRedoReappliesIt) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 10.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(rock);
        ASSERT_NE(id, 0u);

        const core::transform before = transformOf(rock);

        core::transform after = before;
        after.position = XMFLOAT3{ 25.0f, 4.0f, -3.0f };

        ASSERT_TRUE(history.execute(std::make_unique<TransformEdit>("Move", id, before, after), ctx));
        EXPECT_FLOAT_EQ(transformOf(byId(id)).position.x, 25.0f);

        ASSERT_TRUE(history.undo(ctx));
        EXPECT_FLOAT_EQ(transformOf(byId(id)).position.x, 10.0f);
        EXPECT_FLOAT_EQ(transformOf(byId(id)).position.y, 0.0f);

        ASSERT_TRUE(history.redo(ctx));
        EXPECT_FLOAT_EQ(transformOf(byId(id)).position.x, 25.0f);
        EXPECT_FLOAT_EQ(transformOf(byId(id)).position.z, -3.0f);
    }

    TEST_F(EditorUndoTest, UndoRebuildsTheCachedMatrixInsteadOfRestoringAStaleOne) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 1.0f, 2.0f, 3.0f });
        const uint64_t id = scene.uuidOf(rock);

        core::transform before = transformOf(rock);
        before.currentMatrix  = DirectX::XMMatrixIdentity();
        before.previousMatrix = DirectX::XMMatrixIdentity();

        core::transform after = before;
        after.position = XMFLOAT3{ 40.0f, 0.0f, 0.0f };

        ASSERT_TRUE(history.execute(std::make_unique<TransformEdit>("Move", id, before, after), ctx));
        ASSERT_TRUE(history.undo(ctx));

        const core::transform& restored = transformOf(byId(id));
        ASSERT_FLOAT_EQ(restored.position.x, 1.0f);

        const DirectX::XMFLOAT4X4 cached = [&] {
            DirectX::XMFLOAT4X4 m{};
            DirectX::XMStoreFloat4x4(&m, restored.currentMatrix);
            return m;
        }();

        EXPECT_FLOAT_EQ(cached._41, 1.0f);
        EXPECT_FLOAT_EQ(cached._42, 2.0f);
        EXPECT_FLOAT_EQ(cached._43, 3.0f);
    }

    TEST_F(EditorUndoTest, ConsecutiveEditsToOneComponentCollapseIntoOneEntry) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 0.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(rock);

        const core::transform a = transformOf(rock);
        core::transform b = a; b.position.x = 5.0f;
        core::transform c = a; c.position.x = 9.0f;

        history.push(std::make_unique<TransformEdit>("Move", id, a, b),  false);
        history.push(std::make_unique<TransformEdit>("Move", id, b, c),  true);

        EXPECT_EQ(history.undoDepth(), size_t{ 1 })
            << "a nudged slider left one history entry per nudge";

        ASSERT_TRUE(history.undo(ctx));
        EXPECT_FLOAT_EQ(transformOf(byId(id)).position.x, 0.0f);

        ASSERT_TRUE(history.redo(ctx));
        EXPECT_FLOAT_EQ(transformOf(byId(id)).position.x, 9.0f);
    }

    TEST_F(EditorUndoTest, EditingAfterAnUndoDiscardsTheRedoBranch) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 0.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(rock);

        const core::transform a = transformOf(rock);
        core::transform b = a; b.position.x = 5.0f;
        core::transform d = a; d.position.x = 7.0f;

        ASSERT_TRUE(history.execute(std::make_unique<TransformEdit>("Move", id, a, b), ctx));
        ASSERT_TRUE(history.undo(ctx));
        ASSERT_TRUE(history.canRedo());

        ASSERT_TRUE(history.execute(std::make_unique<TransformEdit>("Move", id, a, d), ctx));
        EXPECT_FALSE(history.canRedo()) << "the abandoned branch survived a new edit";
    }

    TEST_F(EditorUndoTest, RedoOfAComponentRemovalRemovesItRatherThanReAddingIt) {
        const entt::entity entity = scene.createEmpty("Body", XMFLOAT3{ 0.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(entity);

        core::RigidBodyComponent body{};
        body.mass = 12.5f;
        scene.registry().emplace<core::RigidBodyComponent>(entity, body);

        history.push(std::make_unique<RigidBodyPresence>(
            "Remove Rigid Body", RigidBodyPresence::Sense::Remove, id, body));
        scene.registry().remove<core::RigidBodyComponent>(entity);

        ASSERT_FALSE(scene.registry().all_of<core::RigidBodyComponent>(entity));

        ASSERT_TRUE(history.undo(ctx));
        ASSERT_TRUE(scene.registry().all_of<core::RigidBodyComponent>(byId(id)));
        EXPECT_FLOAT_EQ(scene.registry().get<core::RigidBodyComponent>(byId(id)).mass, 12.5f);

        ASSERT_TRUE(history.redo(ctx));
        EXPECT_FALSE(scene.registry().all_of<core::RigidBodyComponent>(byId(id)))
            << "redo re-added the component instead of removing it";
    }

    TEST_F(EditorUndoTest, UndoOfAComponentAdditionTakesItAwayAgain) {
        const entt::entity entity = scene.createEmpty("Body", XMFLOAT3{ 0.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(entity);

        const core::RigidBodyComponent added{};
        scene.registry().emplace<core::RigidBodyComponent>(entity, added);
        history.push(std::make_unique<RigidBodyPresence>(
            "Add Rigid Body", RigidBodyPresence::Sense::Add, id, added));

        ASSERT_TRUE(history.undo(ctx));
        EXPECT_FALSE(scene.registry().all_of<core::RigidBodyComponent>(byId(id)));

        ASSERT_TRUE(history.redo(ctx));
        EXPECT_TRUE(scene.registry().all_of<core::RigidBodyComponent>(byId(id)));
    }

    TEST_F(EditorUndoTest, UndoingADeleteBringsTheEntityBackUnderTheSameIdentity) {
        const entt::entity rock = scene.instantiateRock("Boulder", XMFLOAT3{ 5.0f, 1.0f, 2.0f });
        scene.registry().get<core::VoxelRockComponent>(rock).radius = 7.25f;

        const uint64_t id = scene.uuidOf(rock);
        ASSERT_NE(id, 0u);

        auto command = EntityLifetimeCommand::capture(
            "Delete", EntityLifetimeCommand::Sense::Destroy, scene, rock);
        ASSERT_NE(command, nullptr);

        history.push(std::move(command));
        scene.destroyEntity(rock);
        ASSERT_FALSE(exists(byId(id)));

        ASSERT_TRUE(history.undo(ctx));

        const entt::entity restored = byId(id);
        ASSERT_TRUE(exists(restored)) << "the entity did not come back";

        ASSERT_TRUE(scene.registry().all_of<core::VoxelRockComponent>(restored));
        EXPECT_FLOAT_EQ(scene.registry().get<core::VoxelRockComponent>(restored).radius, 7.25f);
        EXPECT_FLOAT_EQ(transformOf(restored).position.x, 5.0f);
        EXPECT_FLOAT_EQ(transformOf(restored).position.z, 2.0f);

        ASSERT_TRUE(history.redo(ctx));
        EXPECT_FALSE(exists(byId(id))) << "redo of a delete left the entity in the scene";
    }

    TEST_F(EditorUndoTest, UndoingACreateDestroysItAndRedoBringsItBack) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 0.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(rock);

        auto command = EntityLifetimeCommand::capture(
            "Create Rock", EntityLifetimeCommand::Sense::Create, scene, rock);
        ASSERT_NE(command, nullptr);
        history.push(std::move(command));

        ASSERT_TRUE(history.undo(ctx));
        EXPECT_FALSE(exists(byId(id)));

        ASSERT_TRUE(history.redo(ctx));
        EXPECT_TRUE(exists(byId(id)));
    }

    TEST_F(EditorUndoTest, AnUndoStillFindsItsTargetAfterTheRegistryIsRebuilt) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 3.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(rock);

        const core::transform before = transformOf(rock);
        core::transform after = before;
        after.position = XMFLOAT3{ 30.0f, 0.0f, 0.0f };

        ASSERT_TRUE(history.execute(std::make_unique<TransformEdit>("Move", id, before, after), ctx));

        scene.captureSnapshot();
        scene.restoreSnapshot();

        const entt::entity afterPlay = byId(id);
        ASSERT_TRUE(exists(afterPlay)) << "the snapshot did not preserve the identity";
        ASSERT_FLOAT_EQ(transformOf(afterPlay).position.x, 30.0f);

        ASSERT_TRUE(history.undo(ctx));
        EXPECT_FLOAT_EQ(transformOf(byId(id)).position.x, 3.0f)
            << "the undo did not reach the entity the rebuild produced";
    }

    TEST_F(EditorUndoTest, AnUndoWhoseTargetIsGoneIsRefusedAndDropped) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 0.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(rock);

        const core::transform before = transformOf(rock);
        core::transform after = before;
        after.position.x = 12.0f;

        ASSERT_TRUE(history.execute(std::make_unique<TransformEdit>("Move", id, before, after), ctx));
        ASSERT_EQ(history.undoDepth(), size_t{ 1 });

        scene.destroyEntity(rock);

        EXPECT_FALSE(history.undo(ctx));
        EXPECT_EQ(history.undoDepth(), size_t{ 0 }) << "a dead entry stayed on the stack";
    }

    TEST_F(EditorUndoTest, TheHistoryIsBounded) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 0.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(rock);
        const core::transform base = transformOf(rock);

        for (size_t i = 0; i < CommandHistory::kMaxEntries + 64; ++i) {
            core::transform step = base;
            step.position.x = static_cast<float>(i);
            history.push(std::make_unique<TransformEdit>("Move", id, base, step),  false);
        }

        EXPECT_EQ(history.undoDepth(), CommandHistory::kMaxEntries);
    }

    TEST_F(EditorUndoTest, TheMenuIsToldWhatTheNextPressWouldDo) {
        EXPECT_EQ(history.undoName(), nullptr);
        EXPECT_EQ(history.redoName(), nullptr);
        EXPECT_EQ(history.undoTarget(), 0u);

        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 0.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(rock);

        const core::transform before = transformOf(rock);
        core::transform after = before;
        after.position.x = 2.0f;

        ASSERT_TRUE(history.execute(std::make_unique<TransformEdit>("Move Rock", id, before, after), ctx));

        ASSERT_NE(history.undoName(), nullptr);
        EXPECT_STREQ(history.undoName(), "Move Rock");
        EXPECT_EQ(history.undoTarget(), id);

        ASSERT_TRUE(history.undo(ctx));
        ASSERT_NE(history.redoName(), nullptr);
        EXPECT_STREQ(history.redoName(), "Move Rock");
        EXPECT_EQ(history.redoTarget(), id);
    }
}
