/**
 * @file test_editor_undo.cpp
 * @brief The editor's undo history, against a real document.
 *
 * Objective: an edit reversed by Ctrl+Z must leave the registry in exactly the
 * state it was in before, and a Ctrl+Y must put it back -- including for the two
 * kinds of edit a value copy cannot express, a component appearing or
 * disappearing and an entity being created or destroyed.
 *
 * WHY THIS RUNS WITH NO GPU AND NO IMGUI
 *
 * Because the layer under test needs neither. CommandHistory and the concrete
 * commands know about entt and about EditorScene, and that is all; the only file
 * in the undo stack that includes <imgui.h> is editorUndo.h, which exists to
 * turn a press-and-release into a transaction boundary and is the one part of
 * the design that genuinely cannot be tested without a UI frame. Everything
 * below the transaction boundary is here.
 *
 * EditorScene is constructed with no AssetManager and no MaterialLibrary, which
 * it tolerates by design -- every use of them is null-guarded, because the same
 * tolerance is what lets a scene be loaded before the renderer is up.
 *
 * WHAT THE VOXEL WORLD HAS TO DO WITH THIS
 *
 * Nothing directly, and that is the design being verified. Commands never touch
 * the density field: EditorVoxelWorld::syncRocks() reconciles the registry
 * against what it last stamped, keyed by UUID, every frame. So the property the
 * GPU side depends on is that an undo restores component *values* and that a
 * recreated entity keeps its *identity* -- both asserted below. The dispatch
 * itself is covered by EditorRockWorld.
 */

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

        /// The entity currently carrying `uuid`. Everything here resolves by id
        /// rather than by handle, for the same reason the commands do.
        entt::entity byId(uint64_t uuid) const { return scene.findByUUID(uuid); }

        /// Spelled as a predicate rather than compared against entt::null with
        /// EXPECT_NE, because gtest's failure formatter cannot print entt::null_t
        /// -- instantiating the printer for it is a page of template errors that
        /// says nothing about the test.
        static bool exists(entt::entity entity) { return entity != entt::null; }
    };

    // ==========================================================================
    // COMPONENT VALUES
    // ==========================================================================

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

    // core::transform caches two matrices derived from its own TRS. Writing the
    // component back verbatim would restore a cache that disagrees with the TRS
    // beside it -- one frame of a smeared motion vector. The command rebuilds
    // them, and this is what says so.
    TEST_F(EditorUndoTest, UndoRebuildsTheCachedMatrixInsteadOfRestoringAStaleOne) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 1.0f, 2.0f, 3.0f });
        const uint64_t id = scene.uuidOf(rock);

        // A "before" whose cached matrix is deliberately wrong: the TRS says the
        // rock is at (1,2,3) and the cache says the origin. A command that copies
        // the struct back would reinstate exactly this disagreement.
        core::transform before = transformOf(rock);
        before.currentMatrix  = DirectX::XMMatrixIdentity();
        before.previousMatrix = DirectX::XMMatrixIdentity();

        core::transform after = before;
        after.position = XMFLOAT3{ 40.0f, 0.0f, 0.0f };

        ASSERT_TRUE(history.execute(std::make_unique<TransformEdit>("Move", id, before, after), ctx));
        ASSERT_TRUE(history.undo(ctx));

        const core::transform& restored = transformOf(byId(id));
        ASSERT_FLOAT_EQ(restored.position.x, 1.0f);

        // The translation row of the cache has to agree with the TRS it came back with.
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

        history.push(std::make_unique<TransformEdit>("Move", id, a, b), /*allowMerge*/ false);
        history.push(std::make_unique<TransformEdit>("Move", id, b, c), /*allowMerge*/ true);

        EXPECT_EQ(history.undoDepth(), size_t{ 1 })
            << "a nudged slider left one history entry per nudge";

        // The merged entry keeps the earliest "before", so one press walks the
        // whole run back rather than half of it.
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

    // ==========================================================================
    // A COMPONENT EXISTING, OR NOT
    //
    // The case a value command cannot express, and the regression that motivated
    // ComponentPresenceCommand: recording a removal as a value edit gives it an
    // undo that correctly puts the body back and a redo that puts it back a
    // second time instead of taking it away.
    // ==========================================================================

    TEST_F(EditorUndoTest, RedoOfAComponentRemovalRemovesItRatherThanReAddingIt) {
        const entt::entity entity = scene.createEmpty("Body", XMFLOAT3{ 0.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(entity);

        core::RigidBodyComponent body{};
        body.mass = 12.5f;
        scene.registry().emplace<core::RigidBodyComponent>(entity, body);

        // Recorded before the removal and pushed already-applied, exactly as the
        // inspector's Remove button does it.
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

    // ==========================================================================
    // AN ENTITY EXISTING, OR NOT
    // ==========================================================================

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

        // Same UUID, which is the property the voxel world depends on: syncRocks()
        // keys its placements by this, so a restored rock is re-stamped under the
        // key its density was cleared from rather than as a second rock.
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

    // ==========================================================================
    // IDENTITY ACROSS A REGISTRY REBUILD
    //
    // Leaving Play restores the document from a JSON snapshot, so every
    // entt::entity taken before it names a different slot afterwards. Commands
    // store UUIDs for exactly this reason, and this is the test that would fail
    // if one of them ever stored a handle.
    // ==========================================================================
    TEST_F(EditorUndoTest, AnUndoStillFindsItsTargetAfterTheRegistryIsRebuilt) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 3.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(rock);

        const core::transform before = transformOf(rock);
        core::transform after = before;
        after.position = XMFLOAT3{ 30.0f, 0.0f, 0.0f };

        ASSERT_TRUE(history.execute(std::make_unique<TransformEdit>("Move", id, before, after), ctx));

        // A Play/Stop round trip: the snapshot is taken with the edit applied and
        // restored over a cleared registry.
        scene.captureSnapshot();
        scene.restoreSnapshot();

        const entt::entity afterPlay = byId(id);
        ASSERT_TRUE(exists(afterPlay)) << "the snapshot did not preserve the identity";
        ASSERT_FLOAT_EQ(transformOf(afterPlay).position.x, 30.0f);

        ASSERT_TRUE(history.undo(ctx));
        EXPECT_FLOAT_EQ(transformOf(byId(id)).position.x, 3.0f)
            << "the undo did not reach the entity the rebuild produced";
    }

    // ==========================================================================
    // FAILURE AND BOUNDS
    // ==========================================================================

    // An entry whose target is gone is dropped rather than put back. Retrying it
    // on the next press would fail again and leave the user on a key that does
    // nothing.
    TEST_F(EditorUndoTest, AnUndoWhoseTargetIsGoneIsRefusedAndDropped) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 0.0f, 0.0f, 0.0f });
        const uint64_t id = scene.uuidOf(rock);

        const core::transform before = transformOf(rock);
        core::transform after = before;
        after.position.x = 12.0f;

        ASSERT_TRUE(history.execute(std::make_unique<TransformEdit>("Move", id, before, after), ctx));
        ASSERT_EQ(history.undoDepth(), size_t{ 1 });

        // Removed outside the history, which is what a scene load does.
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
            history.push(std::make_unique<TransformEdit>("Move", id, base, step), /*allowMerge*/ false);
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
