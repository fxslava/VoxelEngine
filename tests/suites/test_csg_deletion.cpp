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

        static bool isNull(entt::entity entity) { return entity == entt::null; }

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

    TEST_F(CsgDeletionTest, OrphaningAContentNodeLeavesItCompositedAsARoot) {
        const Wrapped sphere = addWrappedSphere({ 0.0f, 0.0f, 0.0f });
        const uint64_t nodeId = scene.uuidOf(sphere.node);

        scene.destroyEntity(sphere.layer);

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

    TEST_F(CsgDeletionTest, DeletingAWrappedNodeTakesItsLayerWithIt) {
        const Wrapped sphere = addWrappedSphere({ 0.0f, 0.0f, 0.0f });

        scene.destroyEntityTree(sphere.node);

        EXPECT_FALSE(alive(sphere.node));
        EXPECT_FALSE(alive(sphere.layer)) << "an empty layer was left behind";
        EXPECT_TRUE(compositedNodes().empty());
    }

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

    TEST_F(CsgDeletionTest, ANonCsgEntityIsASetOfOne) {
        const entt::entity rock = scene.instantiateRock("Rock", XMFLOAT3{ 0.0f, 0.0f, 0.0f });

        const editor::EditorScene::CsgDeletion plan = scene.planCsgDeletion(rock);
        EXPECT_EQ(plan.entities.size(), size_t{ 1 });
        EXPECT_TRUE(isNull(plan.slotHolder));

        scene.destroyEntityTree(rock);
        EXPECT_FALSE(alive(rock));
    }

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

    TEST_F(CsgDeletionTest, ASelfReferencingSlotTerminates) {
        const entt::entity op = scene.instantiateCsgOperator(
            core::VoxelBlendMode::Union, "Loop", { 0.0f, 0.0f, 0.0f });

        world().get<core::VoxelOperatorComponent>(op).operandA = scene.uuidOf(op);

        const editor::EditorScene::CsgDeletion plan = scene.planCsgDeletion(op);
        EXPECT_EQ(plan.entities.size(), size_t{ 1 });

        scene.destroyEntityTree(op);
        EXPECT_FALSE(alive(op));
    }

}
