/**
 * @file test_csg_deletion.cpp
 * @brief What "Delete" has to take with it, and the phantom it leaves when it
 *        does not.
 *
 * ============================================================================
 * THE BUG THIS SUITE EXISTS FOR
 * ============================================================================
 *
 * A CSG node's operands are SEPARATE ENTITIES, named by UUID out of the parent's
 * slots. Destroying only the entity the user clicked therefore leaves the whole
 * subtree in the registry -- and an orphan is not inert. CsgTree derives
 * parentage from the slots, so a node nothing names is a ROOT, roots go into the
 * layer stack, and the layer stack is what the evaluator composites into the
 * density field by an implicit Union.
 *
 * That is why the leftover does not behave like a stale mesh. Drag a live sphere
 * towards it and the two BLEND: the phantom is a live operand in the expression
 * being evaluated this frame, so a smooth-union layer fillets against it exactly
 * as it would against anything the user still believes is there. No amount of
 * cache invalidation touches it, because nothing is stale.
 *
 * Every test below is therefore in two halves: the registry no longer holds the
 * entities, AND the tree built from that registry can no longer see them. The
 * second half is the one that says the density stops being written.
 *
 * ============================================================================
 * WHY EditorScene AND NOT A BARE REGISTRY
 * ============================================================================
 *
 * Because the unit under test is the editor's answer to "what does deleting
 * this mean", not the tree's arithmetic -- test_csg_tree.cpp already owns that
 * and builds its own registry to keep it honest. The pairing that makes this
 * subtle (a node and the procedural layer auto-wrapped around it) is created by
 * EditorScene and has to be undone by EditorScene.
 *
 * EditorUndo is deliberately not exercised: it is the one file in the undo stack
 * that includes <imgui.h> and is out of reach here. What it does is capture this
 * same plan and replay it, so the plan is where the correctness lives.
 */

#include <gtest/gtest.h>

#include "compute/svo/csgTree.h"
#include "editor/editorScene.h"
#include "scene/sceneComponents.h"

#include <algorithm>
#include <vector>

using DirectX::XMFLOAT3;

namespace {

    class CsgDeletionTest : public ::testing::Test {
    protected:
        editor::EditorScene scene;

        void SetUp() override { scene.initialize(nullptr, nullptr); }

        entt::registry& world() { return scene.registry(); }

        bool alive(entt::entity entity) const {
            return entity != entt::null && scene.registry().valid(entity);
        }

        /// Spelled as a predicate rather than compared against entt::null with
        /// EXPECT_EQ, because gtest's failure formatter cannot print entt::null_t
        /// -- instantiating the printer for it is a page of template errors that
        /// says nothing about the test. Same reason test_editor_undo.cpp has one.
        static bool isNull(entt::entity entity) { return entity == entt::null; }

        /// A sphere and the procedural layer wrapping it -- exactly the pair
        /// drawAddCsgMenu() creates, which is what makes this the shape a user
        /// actually deletes.
        struct Wrapped {
            entt::entity node  = entt::null;
            entt::entity layer = entt::null;
        };

        Wrapped addWrappedSphere(const XMFLOAT3& position) {
            Wrapped pair;
            pair.node = scene.instantiateCsgPrimitive(
                core::VoxelPrimitiveKind::Sphere, "Sphere", position);
            pair.layer = scene.wrapInProceduralLayer(pair.node);
            return pair;
        }

        /// Everything the evaluator would composite, by UUID. THE list that
        /// matters: a node in here is a node whose SDF is sampled.
        std::vector<uint64_t> compositedNodes() {
            scene.refreshCsgTree();

            std::vector<uint64_t> live;
            for (const compute::svo::CsgNode& node : scene.csgTree().nodes()) {
                live.push_back(node.uuid);
            }
            return live;
        }

        bool composited(uint64_t uuid) {
            const std::vector<uint64_t> live = compositedNodes();
            return std::find(live.begin(), live.end(), uuid) != live.end();
        }
    };

    // ==========================================================================
    // THE PHANTOM
    // ==========================================================================

    // ⚠️ THE MECHANISM, PINNED. Every test below it would pass against a build
    // that simply stopped compositing orphans, and that build would be worse: a
    // bare primitive dragged out of a slot is a legitimate root and the outliner
    // shows it as one. So this asserts the thing that makes the bug a bug --
    // destroying only the clicked entity leaves a LIVE operand, not a stale
    // one -- and it is also what says the tests below are not vacuous, since
    // scene.destroyEntity() is exactly what Delete used to call.
    TEST_F(CsgDeletionTest, OrphaningAContentNodeLeavesItCompositedAsARoot) {
        const Wrapped sphere = addWrappedSphere({ 0.0f, 0.0f, 0.0f });
        const uint64_t nodeId = scene.uuidOf(sphere.node);

        scene.destroyEntity(sphere.layer);   // the old one-entity delete

        ASSERT_TRUE(alive(sphere.node));
        scene.refreshCsgTree();

        const std::vector<uint64_t>& roots = scene.csgTree().roots();
        EXPECT_NE(std::find(roots.begin(), roots.end(), nodeId), roots.end())
            << "the orphan is not a root -- the phantom has some other cause";

        const std::vector<uint64_t>& stack = scene.csgTree().layerStack();
        EXPECT_NE(std::find(stack.begin(), stack.end(), nodeId), stack.end())
            << "the orphan is not in the composition order, so it writes nothing";

        EXPECT_FALSE(scene.csgTree().solidBounds(nodeId).isEmpty())
            << "the orphan bounds to nothing, so it would be pruned everywhere";
    }

    // The headline. Deleting the layer used to leave the sphere behind as a root,
    // still in the layer stack, still authoring density -- and still unioning
    // with whatever was dragged past it.
    TEST_F(CsgDeletionTest, DeletingALayerTakesItsContentOutOfTheExpression) {
        const Wrapped sphere = addWrappedSphere({ 0.0f, 0.0f, 0.0f });
        ASSERT_TRUE(alive(sphere.node));
        ASSERT_TRUE(alive(sphere.layer));

        const uint64_t nodeId = scene.uuidOf(sphere.node);
        ASSERT_TRUE(composited(nodeId)) << "the fixture never put the sphere in the world";

        scene.destroyEntityTree(sphere.layer);

        EXPECT_FALSE(alive(sphere.node)) << "the content was orphaned rather than deleted";
        EXPECT_FALSE(alive(sphere.layer));
        EXPECT_FALSE(composited(nodeId)) << "the deleted sphere is still an operand";
        EXPECT_TRUE(compositedNodes().empty());
    }

    // And the other way round. The layer is scaffolding the user never asked for
    // -- creation makes the pair as ONE history entry -- so deleting the node it
    // wraps must not leave an empty compositor in the outliner.
    TEST_F(CsgDeletionTest, DeletingAWrappedNodeTakesItsLayerWithIt) {
        const Wrapped sphere = addWrappedSphere({ 0.0f, 0.0f, 0.0f });

        scene.destroyEntityTree(sphere.node);

        EXPECT_FALSE(alive(sphere.node));
        EXPECT_FALSE(alive(sphere.layer)) << "an empty layer was left behind";
        EXPECT_TRUE(compositedNodes().empty());
    }

    // A neighbouring layer is untouched. The set is the subtree, not the stack.
    TEST_F(CsgDeletionTest, DeletingOneLayerLeavesTheRestOfTheStackAlone) {
        const Wrapped first  = addWrappedSphere({ -20.0f, 0.0f, 0.0f });
        const Wrapped second = addWrappedSphere({ 20.0f, 0.0f, 0.0f });

        const uint64_t survivorId = scene.uuidOf(second.node);

        scene.destroyEntityTree(first.layer);

        EXPECT_FALSE(alive(first.node));
        EXPECT_TRUE(alive(second.node));
        EXPECT_TRUE(alive(second.layer));
        EXPECT_TRUE(composited(survivorId));
    }

    // ==========================================================================
    // OPERATORS
    // ==========================================================================

    // Deleting an operator takes both operands. They are the expression it was
    // written to combine; left behind they become two roots and the world gains
    // the union of a subtract's two halves -- geometry that was never on screen
    // at any point before the delete.
    TEST_F(CsgDeletionTest, DeletingAnOperatorTakesBothOperands) {
        const entt::entity op = scene.instantiateCsgOperator(
            core::VoxelBlendMode::Subtract, "Subtract", { 0.0f, 0.0f, 0.0f });

        const entt::entity a = scene.instantiateCsgPrimitive(
            core::VoxelPrimitiveKind::Sphere, "A", { 0.0f, 0.0f, 0.0f });
        const entt::entity b = scene.instantiateCsgPrimitive(
            core::VoxelPrimitiveKind::Box, "B", { 5.0f, 0.0f, 0.0f });

        auto& combiner = world().get<core::VoxelOperatorComponent>(op);
        combiner.operandA = scene.uuidOf(a);
        combiner.operandB = scene.uuidOf(b);

        scene.destroyEntityTree(op);

        EXPECT_FALSE(alive(op));
        EXPECT_FALSE(alive(a));
        EXPECT_FALSE(alive(b)) << "operand B survived a Subtract and became additive";
        EXPECT_TRUE(compositedNodes().empty());
    }

    // Deleting ONE operand does not take the operator or its sibling -- the other
    // slot may hold geometry the user still wants -- but the slot naming the
    // deleted node has to be cleared, or the reference survives into the saved
    // scene as a UUID resolving to nothing.
    TEST_F(CsgDeletionTest, DeletingAnOperandClearsTheSlotAndSparesTheSibling) {
        const entt::entity op = scene.instantiateCsgOperator(
            core::VoxelBlendMode::Union, "Union", { 0.0f, 0.0f, 0.0f });

        const entt::entity a = scene.instantiateCsgPrimitive(
            core::VoxelPrimitiveKind::Sphere, "A", { 0.0f, 0.0f, 0.0f });
        const entt::entity b = scene.instantiateCsgPrimitive(
            core::VoxelPrimitiveKind::Box, "B", { 5.0f, 0.0f, 0.0f });

        const uint64_t aId = scene.uuidOf(a);

        {
            auto& combiner = world().get<core::VoxelOperatorComponent>(op);
            combiner.operandA = aId;
            combiner.operandB = scene.uuidOf(b);
        }

        scene.destroyEntityTree(b);

        ASSERT_TRUE(alive(op));
        EXPECT_TRUE(alive(a));
        EXPECT_FALSE(alive(b));

        const auto& combiner = world().get<core::VoxelOperatorComponent>(op);
        EXPECT_EQ(combiner.operandA, aId) << "the surviving operand was cleared too";
        EXPECT_EQ(combiner.operandB, 0u) << "the slot still names a deleted node";
    }

    // An operand is NOT scaffolding: an operator with one full slot is a
    // legitimate half-built expression, and taking it away would delete work the
    // user can see. Only the LAYER wrapper is folded into the delete, because a
    // layer has exactly one slot and is left with nothing to composite.
    TEST_F(CsgDeletionTest, DeletingAnOperandDoesNotTakeTheOperator) {
        const entt::entity op = scene.instantiateCsgOperator(
            core::VoxelBlendMode::Union, "Union", { 0.0f, 0.0f, 0.0f });

        const entt::entity a = scene.instantiateCsgPrimitive(
            core::VoxelPrimitiveKind::Sphere, "A", { 0.0f, 0.0f, 0.0f });

        world().get<core::VoxelOperatorComponent>(op).operandA = scene.uuidOf(a);

        scene.destroyEntityTree(a);

        EXPECT_TRUE(alive(op)) << "a half-built expression was deleted out from under the user";
        EXPECT_FALSE(alive(a));
    }

    // The deep case: a layer over an operator over two leaves. Four entities, one
    // press of Delete.
    TEST_F(CsgDeletionTest, DeletingALayerTakesTheWholeSubtreeBeneathIt) {
        const entt::entity op = scene.instantiateCsgOperator(
            core::VoxelBlendMode::SmoothUnion, "Smooth Union", { 0.0f, 0.0f, 0.0f });

        const entt::entity a = scene.instantiateCsgPrimitive(
            core::VoxelPrimitiveKind::Sphere, "A", { 0.0f, 0.0f, 0.0f });
        const entt::entity b = scene.instantiateCsgPrimitive(
            core::VoxelPrimitiveKind::Sphere, "B", { 8.0f, 0.0f, 0.0f });

        {
            auto& combiner = world().get<core::VoxelOperatorComponent>(op);
            combiner.operandA = scene.uuidOf(a);
            combiner.operandB = scene.uuidOf(b);
        }

        const entt::entity layer = scene.wrapInProceduralLayer(op);
        ASSERT_TRUE(alive(layer));
        ASSERT_EQ(compositedNodes().size(), size_t{ 4 });

        scene.destroyEntityTree(layer);

        EXPECT_FALSE(alive(layer));
        EXPECT_FALSE(alive(op));
        EXPECT_FALSE(alive(a));
        EXPECT_FALSE(alive(b));
        EXPECT_TRUE(compositedNodes().empty());
    }

    // ==========================================================================
    // THE PLAN ITSELF
    // ==========================================================================

    // The undo record is built by walking the plan forwards and replayed by
    // walking it backwards, so a parent must not be recreated before the entity
    // its slot names. Deepest-first is what guarantees that, and it is a property
    // of the plan rather than of the command, so it is asserted here.
    TEST_F(CsgDeletionTest, ThePlanIsDeepestFirst) {
        const entt::entity op = scene.instantiateCsgOperator(
            core::VoxelBlendMode::Union, "Union", { 0.0f, 0.0f, 0.0f });
        const entt::entity a = scene.instantiateCsgPrimitive(
            core::VoxelPrimitiveKind::Sphere, "A", { 0.0f, 0.0f, 0.0f });

        world().get<core::VoxelOperatorComponent>(op).operandA = scene.uuidOf(a);

        const entt::entity layer = scene.wrapInProceduralLayer(op);

        const editor::EditorScene::CsgDeletion plan = scene.planCsgDeletion(layer);
        ASSERT_EQ(plan.entities.size(), size_t{ 3 });

        const auto position = [&](entt::entity target) {
            return std::find(plan.entities.begin(), plan.entities.end(), target)
                 - plan.entities.begin();
        };

        EXPECT_LT(position(a), position(op));
        EXPECT_LT(position(op), position(layer));
        EXPECT_TRUE(isNull(plan.slotHolder)) << "there is nothing above the layer to clear";
    }

    // A plain entity is a set of one. Every delete in the Outliner goes through
    // this call, so it has to be right for the things that are not CSG at all.
    TEST_F(CsgDeletionTest, ANonCsgEntityIsASetOfOne) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 0.0f, 0.0f, 0.0f });

        const editor::EditorScene::CsgDeletion plan = scene.planCsgDeletion(rock);
        EXPECT_EQ(plan.entities.size(), size_t{ 1 });
        EXPECT_TRUE(isNull(plan.slotHolder));

        scene.destroyEntityTree(rock);
        EXPECT_FALSE(alive(rock));
    }

    // Slots come out of a .scene file, which is user-editable text. A cycle there
    // would make the walk run forever inside a keypress, so it is bounded by the
    // ids already visited rather than by trusting the data to be a tree.
    TEST_F(CsgDeletionTest, ACycleInTheSlotsTerminates) {
        const entt::entity first = scene.instantiateCsgOperator(
            core::VoxelBlendMode::Union, "First", { 0.0f, 0.0f, 0.0f });
        const entt::entity second = scene.instantiateCsgOperator(
            core::VoxelBlendMode::Union, "Second", { 0.0f, 0.0f, 0.0f });

        world().get<core::VoxelOperatorComponent>(first).operandA  = scene.uuidOf(second);
        world().get<core::VoxelOperatorComponent>(second).operandA = scene.uuidOf(first);

        const editor::EditorScene::CsgDeletion plan = scene.planCsgDeletion(first);
        EXPECT_EQ(plan.entities.size(), size_t{ 2 });

        scene.destroyEntityTree(first);
        EXPECT_FALSE(alive(first));
        EXPECT_FALSE(alive(second));
    }

    // A node that references itself. The walk must not treat it as a child of
    // itself and must not mistake it for a slot worth clearing afterwards.
    TEST_F(CsgDeletionTest, ASelfReferencingSlotTerminates) {
        const entt::entity op = scene.instantiateCsgOperator(
            core::VoxelBlendMode::Union, "Loop", { 0.0f, 0.0f, 0.0f });

        world().get<core::VoxelOperatorComponent>(op).operandA = scene.uuidOf(op);

        const editor::EditorScene::CsgDeletion plan = scene.planCsgDeletion(op);
        EXPECT_EQ(plan.entities.size(), size_t{ 1 });

        scene.destroyEntityTree(op);
        EXPECT_FALSE(alive(op));
    }

} // namespace
