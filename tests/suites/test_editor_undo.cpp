#include <gtest/gtest.h>

#include "editor/commands/commandHistory.h"
#include "editor/commands/editorCommands.h"
#include "editor/editorScene.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include "scene/uuid.h"

#include <DirectXMath.h>
#include <entt/entt.hpp>

#include <memory>
#include <string>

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
    };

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
