#include <gtest/gtest.h>

#include "compute/svo/csgTree.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/csgSpatialIndex.h"
#include "compute/svo/splineSweep.h"
#include "scene/sceneSerializer.h"

#include <algorithm>
#include <cmath>
#include <vector>

using compute::svo::Affine3x4;
using compute::svo::CsgNode;
using compute::svo::CsgTree;
using compute::svo::CsgTreeContext;
using compute::svo::WorldBounds;
using compute::svo::affineCompose;
using compute::svo::affineFromTransform;
using compute::svo::boundsOverlap;
using core::VoxelBlendMode;

using namespace DirectX;

namespace {
class TreeFixture {
public:
    uint64_t addSpline(const core::VoxelSplineComponent& spline) {
        const auto entity = create();
        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Spline });
        registry.emplace<core::VoxelSplineComponent>(entity, spline);
        return registry.get<core::UUIDComponent>(entity).value;
    }

    uint64_t addGroup() {
        const auto entity = create();
        registry.get<core::VoxelNodeComponent>(entity).group = true;
        return registry.get<core::UUIDComponent>(entity).value;
    }

    core::VoxelSplineComponent& splineOf(uint64_t uuid) {
        return registry.get<core::VoxelSplineComponent>(entityOf(uuid));
    }

    uint64_t addOperator(VoxelBlendMode op, float blendRadius = 0.0f) {
        const entt::entity entity = create();

        core::VoxelOperatorComponent component;
        component.op          = op;
        component.blendRadius = blendRadius;
        registry.emplace<core::VoxelOperatorComponent>(entity, component);

        return registry.get<core::UUIDComponent>(entity).value;
    }

    uint64_t addSphere(float radius, const XMFLOAT3& position) {
        const entt::entity entity = create();

        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Sphere });

        core::VoxelSphereComponent sphere;
        sphere.radius = radius;
        registry.emplace<core::VoxelSphereComponent>(entity, sphere);

        transformOf(entity).position = position;
        return registry.get<core::UUIDComponent>(entity).value;
    }

    uint64_t addBox(const XMFLOAT3& extents) {
        const entt::entity entity = create();

        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Box });

        core::VoxelBoxComponent box;
        box.extents = extents;
        registry.emplace<core::VoxelBoxComponent>(entity, box);

        return registry.get<core::UUIDComponent>(entity).value;
    }

    uint64_t addLayer(VoxelBlendMode blend, uint64_t content,
                      int32_t order = 0, float blendRadius = 0.0f) {
        const entt::entity entity = create();

        core::ProceduralLayerComponent layer;
        layer.blendMode   = blend;
        layer.blendRadius = blendRadius;
        layer.content     = content;
        layer.layerOrder  = order;
        registry.emplace<core::ProceduralLayerComponent>(entity, layer);

        return registry.get<core::UUIDComponent>(entity).value;
    }

    uint64_t addCanvas() {
        const entt::entity entity = create();

        core::VoxelLayerComponent layer;
        layer.source = core::VoxelLayerSource::Canvas;
        registry.emplace<core::VoxelLayerComponent>(entity, layer);

        return registry.get<core::UUIDComponent>(entity).value;
    }

    core::ProceduralLayerComponent& layerOf(uint64_t uuid) {
        return registry.get<core::ProceduralLayerComponent>(entityOf(uuid));
    }

    void setSlot(uint64_t parent, int slot, uint64_t child) {
        auto& op = registry.get<core::VoxelOperatorComponent>(entityOf(parent));
        (slot == 0 ? op.operandA : op.operandB) = child;
    }

    entt::entity entityOf(uint64_t uuid) const {
        const auto found = handles.find(uuid);
        return (found == handles.end()) ? entt::null : found->second;
    }

    core::transform& transformOf(entt::entity entity) {
        return registry.get<core::transform>(entity);
    }
    core::transform& transformOf(uint64_t uuid) { return transformOf(entityOf(uuid)); }

    core::VoxelNodeComponent& nodeOf(uint64_t uuid) {
        return registry.get<core::VoxelNodeComponent>(entityOf(uuid));
    }
    core::VoxelOperatorComponent& operatorOf(uint64_t uuid) {
        return registry.get<core::VoxelOperatorComponent>(entityOf(uuid));
    }

    void rebuild(CsgTree& tree, float band = 0.0f) {
        CsgTreeContext context;
        context.bandMetres = band;
        tree.rebuild(registry, context);
    }

    entt::registry registry;

private:
    entt::entity create() {
        const entt::entity entity = registry.create();

        registry.emplace<core::UUIDComponent>(entity, core::UUIDComponent{ nextUuid });
        registry.emplace<core::NameComponent>(entity, core::NameComponent{ "node" });
        registry.emplace<core::transform>(entity, core::transform{});
        registry.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});

        handles[nextUuid] = entity;
        ++nextUuid;
        return entity;
    }

    std::unordered_map<uint64_t, entt::entity> handles;

    uint64_t nextUuid = 100;
};

XMFLOAT3 worldOrigin(const CsgTree& tree, uint64_t uuid) {
    const auto* resolved = tree.globalTransform(uuid);
    EXPECT_NE(resolved, nullptr);
    if (!resolved) return {};

    return XMFLOAT3{ resolved->objectToWorld.translation(0),
                     resolved->objectToWorld.translation(1),
                     resolved->objectToWorld.translation(2) };
}

}

TEST(CsgTransformCascade, ChildInheritsItsParentsFrame) {
    TreeFixture world;

    const uint64_t parent = world.addOperator(VoxelBlendMode::Union);
    const uint64_t child  = world.addSphere(1.0f, { 0.0f, 0.0f, 0.0f });
    world.setSlot(parent, 0, child);

    world.transformOf(parent).position = { 10.0f, 20.0f, 30.0f };
    world.transformOf(child).position  = {  1.0f,  2.0f,  3.0f };

    CsgTree tree;
    world.rebuild(tree);

    const XMFLOAT3 origin = worldOrigin(tree, child);
    EXPECT_NEAR(origin.x, 11.0f, 1e-4f);
    EXPECT_NEAR(origin.y, 22.0f, 1e-4f);
    EXPECT_NEAR(origin.z, 33.0f, 1e-4f);
}

TEST(CsgTransformCascade, ParentScaleAndRotationCarryToTheChildsOffset) {
    TreeFixture world;

    const uint64_t parent = world.addOperator(VoxelBlendMode::Union);
    const uint64_t child  = world.addSphere(1.0f, { 0.0f, 0.0f, 0.0f });
    world.setSlot(parent, 0, child);

    world.transformOf(parent).rotation = { 0.0f, 1.5707963f, 0.0f };
    world.transformOf(parent).scale    = { 2.0f, 2.0f, 2.0f };
    world.transformOf(child).position  = { 3.0f, 0.0f, 0.0f };

    CsgTree tree;
    world.rebuild(tree);

    const XMFLOAT3 origin = worldOrigin(tree, child);
    EXPECT_NEAR(origin.x,  0.0f, 1e-3f);
    EXPECT_NEAR(origin.y,  0.0f, 1e-3f);
    EXPECT_NEAR(origin.z, -6.0f, 1e-3f);
}

TEST(CsgTransformCascade, DeepChainMatchesAFlattenedProduct) {
    TreeFixture world;

    uint64_t chain[5];
    for (int i = 0; i < 5; ++i) {
        chain[i] = world.addOperator(VoxelBlendMode::Union);

        core::transform& xf = world.transformOf(chain[i]);
        xf.position = { static_cast<float>(i), 1.0f, -static_cast<float>(i) };
        xf.rotation = { 0.1f * i, 0.2f * i, -0.15f * i };

        const float s = 1.0f + 0.1f * i;
        xf.scale = { s, s, s };

        if (i > 0) world.setSlot(chain[i - 1], 0, chain[i]);
    }

    CsgTree tree;
    world.rebuild(tree);

    Affine3x4 expected;
    for (int i = 0; i < 5; ++i) {
        expected = affineCompose(expected, affineFromTransform(world.transformOf(chain[i])));
    }

    const auto* resolved = tree.globalTransform(chain[4]);
    ASSERT_NE(resolved, nullptr);

    for (int element = 0; element < 12; ++element) {
        EXPECT_NEAR(resolved->objectToWorld.m[element], expected.m[element], 1e-3f)
            << "element " << element;
    }
}

TEST(CsgTransformCascade, PreOrderPutsEveryParentBeforeItsChildren) {
    TreeFixture world;

    const uint64_t root  = world.addOperator(VoxelBlendMode::Subtract);
    const uint64_t inner = world.addOperator(VoxelBlendMode::SmoothUnion, 1.5f);
    const uint64_t leafA = world.addSphere(2.0f, { 0.0f, 0.0f, 0.0f });
    const uint64_t leafB = world.addBox({ 1.0f, 1.0f, 1.0f });
    const uint64_t leafC = world.addSphere(3.0f, { 0.0f, 0.0f, 0.0f });

    world.setSlot(root, 0, inner);
    world.setSlot(root, 1, leafC);
    world.setSlot(inner, 0, leafA);
    world.setSlot(inner, 1, leafB);

    CsgTree tree;
    world.rebuild(tree);

    ASSERT_EQ(tree.nodeCount(), 5u);

    for (size_t i = 0; i < tree.nodes().size(); ++i) {
        const CsgNode& node = tree.nodes()[i];
        if (node.parent == 0) continue;

        EXPECT_LT(tree.indexOf(node.parent), i)
            << "node " << node.uuid << " precedes its parent -- the cascade would read a stale global";
    }

    for (const uint32_t index : tree.postOrder()) {
        const CsgNode& node = tree.nodes()[index];
        if (node.parent == 0) continue;

        const auto& order = tree.postOrder();
        const auto self   = std::find(order.begin(), order.end(), index);
        const auto parent = std::find(order.begin(), order.end(), tree.indexOf(node.parent));

        EXPECT_LT(self, parent) << "a parent's bounds would be taken before its child's";
    }
}

TEST(CsgTransformCascade, SlotAIsWalkedBeforeSlotB) {
    TreeFixture world;

    const uint64_t root  = world.addOperator(VoxelBlendMode::Subtract);
    const uint64_t leafA = world.addSphere(1.0f, {});
    const uint64_t leafB = world.addSphere(1.0f, {});

    world.setSlot(root, 1, leafB);
    world.setSlot(root, 0, leafA);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_LT(tree.indexOf(leafA), tree.indexOf(leafB));
}

TEST(CsgTransformCascade, VerifyFromScratchAgreesWithTheSweep) {
    TreeFixture world;

    const uint64_t root  = world.addOperator(VoxelBlendMode::Union);
    const uint64_t mid   = world.addOperator(VoxelBlendMode::SmoothUnion, 2.0f);
    const uint64_t leaf  = world.addSphere(1.0f, { 1.0f, 1.0f, 1.0f });

    world.setSlot(root, 0, mid);
    world.setSlot(mid, 1, leaf);

    world.transformOf(root).position = { 5.0f, 0.0f, 0.0f };
    world.transformOf(mid).rotation  = { 0.0f, 0.4f, 0.0f };
    world.transformOf(mid).scale     = { 1.5f, 1.5f, 1.5f };

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_TRUE(tree.verifyTransformsFromScratch());
}

TEST(CsgTransformCascade, OperatorNonUniformScaleIsClampedNotRefused) {
    TreeFixture world;

    const uint64_t op = world.addOperator(VoxelBlendMode::Union);
    world.transformOf(op).scale = { 4.0f, 1.0f, 0.5f };

    CsgTree tree;
    world.rebuild(tree);

    const CsgNode* node = tree.find(op);
    ASSERT_NE(node, nullptr);
    EXPECT_TRUE(node->scaleWasClamped);

    const auto* resolved = tree.globalTransform(op);
    ASSERT_NE(resolved, nullptr);
    EXPECT_NEAR(resolved->objectToWorld.linear(0, 0), 4.0f, 1e-4f);
    EXPECT_NEAR(resolved->objectToWorld.linear(1, 1), 4.0f, 1e-4f);
    EXPECT_NEAR(resolved->objectToWorld.linear(2, 2), 4.0f, 1e-4f);
}

TEST(CsgTransformCascade, LeafKeepsItsNonUniformScale) {
    TreeFixture world;

    const uint64_t leaf = world.addSphere(1.0f, {});
    world.transformOf(leaf).scale = { 8.0f, 1.0f, 1.0f };

    CsgTree tree;
    world.rebuild(tree);

    const CsgNode* node = tree.find(leaf);
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(node->scaleWasClamped);

    const WorldBounds bounds = tree.solidBounds(leaf);
    ASSERT_FALSE(bounds.isEmpty());
    EXPECT_NEAR(bounds.max.x, 8.0f, 1e-3f);
    EXPECT_NEAR(bounds.max.y, 1.0f, 1e-3f);
}

TEST(CsgTreeTopology, RootsSortById) {
    TreeFixture world;

    world.addSphere(1.0f, {});
    world.addSphere(1.0f, {});
    world.addSphere(1.0f, {});

    CsgTree tree;
    world.rebuild(tree);

    ASSERT_EQ(tree.roots().size(), 3u);
    EXPECT_LT(tree.roots()[0], tree.roots()[1]);
    EXPECT_LT(tree.roots()[1], tree.roots()[2]);
}

TEST(CsgTreeSafety, CycleIsContainedRatherThanFollowed) {
    TreeFixture world;

    const uint64_t a = world.addOperator(VoxelBlendMode::Union);
    const uint64_t b = world.addOperator(VoxelBlendMode::Union);

    world.setSlot(a, 0, b);
    world.setSlot(b, 0, a);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_EQ(tree.nodeCount(), 0u);
    EXPECT_EQ(tree.rejected().size(), 2u);
}

TEST(CsgTreeSafety, SelfReferenceIsTreatedAsAnEmptySlot) {
    TreeFixture world;

    const uint64_t op = world.addOperator(VoxelBlendMode::Union);
    world.setSlot(op, 0, op);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_EQ(tree.nodeCount(), 1u);
    EXPECT_EQ(tree.roots().size(), 1u);
}

TEST(CsgTreeSafety, ANodeClaimedByTwoOperatorsKeepsOneParent) {
    TreeFixture world;

    const uint64_t first  = world.addOperator(VoxelBlendMode::Union);
    const uint64_t second = world.addOperator(VoxelBlendMode::Union);
    const uint64_t shared = world.addSphere(1.0f, {});

    world.setSlot(first, 0, shared);
    world.setSlot(second, 0, shared);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_EQ(tree.nodeCount(), 3u);

    const CsgNode* node = tree.find(shared);
    ASSERT_NE(node, nullptr);
    EXPECT_TRUE(node->parent == first || node->parent == second);
}

TEST(CsgTreeSafety, DanglingSlotIsInert) {
    TreeFixture world;

    const uint64_t op = world.addOperator(VoxelBlendMode::Subtract);
    world.setSlot(op, 1, 999999u);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_EQ(tree.nodeCount(), 1u);
    EXPECT_TRUE(tree.rejected().empty());
}

TEST(CsgTreeTopology, CanParentRefusesADescendantAndAllowsUnparenting) {
    TreeFixture world;

    const uint64_t root  = world.addOperator(VoxelBlendMode::Union);
    const uint64_t mid   = world.addOperator(VoxelBlendMode::Union);
    const uint64_t leaf  = world.addSphere(1.0f, {});
    const uint64_t other = world.addOperator(VoxelBlendMode::Union);

    world.setSlot(root, 0, mid);
    world.setSlot(mid, 0, leaf);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_FALSE(tree.canParent(root, mid))  << "would put a node inside its own subtree";
    EXPECT_FALSE(tree.canParent(root, leaf)) << "a leaf has no slots to drop into";
    EXPECT_FALSE(tree.canParent(root, root));

    EXPECT_TRUE(tree.canParent(mid, other));
    EXPECT_TRUE(tree.canParent(leaf, root));
    EXPECT_TRUE(tree.canParent(mid, 0)) << "unparenting to a root is always legal";
}

TEST(CsgTreeTopology, SubtreeIsTheContiguousPreOrderRun) {
    TreeFixture world;

    const uint64_t root  = world.addOperator(VoxelBlendMode::Union);
    const uint64_t mid   = world.addOperator(VoxelBlendMode::Union);
    const uint64_t leafA = world.addSphere(1.0f, {});
    const uint64_t leafB = world.addSphere(1.0f, {});
    const uint64_t aside = world.addSphere(1.0f, {});

    world.setSlot(root, 0, mid);
    world.setSlot(root, 1, aside);
    world.setSlot(mid, 0, leafA);
    world.setSlot(mid, 1, leafB);

    CsgTree tree;
    world.rebuild(tree);

    const std::vector<uint64_t> branch = tree.subtree(mid);
    ASSERT_EQ(branch.size(), 3u);
    EXPECT_EQ(branch[0], mid);

    EXPECT_EQ(tree.subtreeHeight(mid), 1);
    EXPECT_EQ(tree.subtreeHeight(root), 2);
    EXPECT_EQ(tree.subtreeHeight(leafA), 0);
}

TEST(CsgTreeSafety, DepthPastTheCapIsDroppedRatherThanEvaluated) {
    TreeFixture world;

    std::vector<uint64_t> chain;
    for (int i = 0; i <= core::kMaxCsgDepth; ++i) {
        chain.push_back(world.addOperator(VoxelBlendMode::Union));
        if (i > 0) world.setSlot(chain[static_cast<size_t>(i) - 1], 0, chain[static_cast<size_t>(i)]);
    }

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_EQ(tree.nodeCount(), static_cast<size_t>(core::kMaxCsgDepth));
    EXPECT_EQ(tree.rejected().size(), 1u);
}

TEST(CsgTreeBounds, OperatorBoundsComeFromItsChildren) {
    TreeFixture world;

    const uint64_t op = world.addOperator(VoxelBlendMode::Union);
    const uint64_t a  = world.addSphere(1.0f, { -10.0f, 0.0f, 0.0f });
    const uint64_t b  = world.addSphere(1.0f, {  10.0f, 0.0f, 0.0f });

    world.setSlot(op, 0, a);
    world.setSlot(op, 1, b);

    CsgTree tree;
    world.rebuild(tree);

    const WorldBounds bounds = tree.solidBounds(op);
    ASSERT_FALSE(bounds.isEmpty());
    EXPECT_NEAR(bounds.min.x, -11.0f, 1e-3f);
    EXPECT_NEAR(bounds.max.x,  11.0f, 1e-3f);
}

TEST(CsgTreeBounds, SubtractBoundsIgnoreOperandBThroughTheTree) {
    TreeFixture world;

    const uint64_t op = world.addOperator(VoxelBlendMode::Subtract);
    const uint64_t a  = world.addSphere(1.0f, { 0.0f, 0.0f, 0.0f });
    const uint64_t b  = world.addSphere(500.0f, { 0.0f, 0.0f, 0.0f });

    world.setSlot(op, 0, a);
    world.setSlot(op, 1, b);

    CsgTree tree;
    world.rebuild(tree);

    const WorldBounds bounds = tree.solidBounds(op);
    ASSERT_FALSE(bounds.isEmpty());
    EXPECT_NEAR(bounds.max.x, 1.0f, 1e-3f) << "operand B enlarged a subtract";
}

TEST(CsgTreeBounds, MutingANodeEmptiesItsWholeSubtree) {
    TreeFixture world;

    const uint64_t op   = world.addOperator(VoxelBlendMode::Union);
    const uint64_t leaf = world.addSphere(5.0f, {});
    world.setSlot(op, 0, leaf);

    CsgTree tree;
    world.rebuild(tree);
    ASSERT_FALSE(tree.solidBounds(leaf).isEmpty());

    world.nodeOf(op).enabled = false;
    world.rebuild(tree);

    const CsgNode* child = tree.find(leaf);
    ASSERT_NE(child, nullptr);
    EXPECT_TRUE(child->enabled)           << "the child's own flag is untouched";
    EXPECT_FALSE(child->effectiveEnabled) << "...but a muted ancestor mutes it";

    EXPECT_TRUE(tree.solidBounds(leaf).isEmpty());
    EXPECT_TRUE(tree.solidBounds(op).isEmpty());
}

TEST(CsgTreeBounds, InfluenceIsDilatedByTheParentEdgeNotTheNode) {
    TreeFixture world;

    const uint64_t hard   = world.addOperator(VoxelBlendMode::Union);
    const uint64_t smooth = world.addOperator(VoxelBlendMode::SmoothUnion, 4.0f);

    const uint64_t underHard   = world.addSphere(1.0f, { 0.0f, 0.0f, 0.0f });
    const uint64_t underSmooth = world.addSphere(1.0f, { 0.0f, 0.0f, 0.0f });

    world.setSlot(hard, 0, underHard);
    world.setSlot(smooth, 0, underSmooth);

    CsgTree tree;
    world.rebuild(tree);

    const WorldBounds hardInfluence   = tree.influenceBounds(underHard);
    const WorldBounds smoothInfluence = tree.influenceBounds(underSmooth);

    EXPECT_NEAR(hardInfluence.max.x, 1.0f, 1e-3f);
    EXPECT_NEAR(smoothInfluence.max.x, 5.0f, 1e-3f);
}

TEST(CsgTreeBounds, CanvasLayerTakesItsBoxFromTheContext) {
    TreeFixture world;

    const entt::entity entity = world.registry.create();
    world.registry.emplace<core::UUIDComponent>(entity, core::UUIDComponent{ 4242u });
    world.registry.emplace<core::transform>(entity, core::transform{});

    world.registry.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});

    core::VoxelLayerComponent layer;
    layer.source = core::VoxelLayerSource::Canvas;
    world.registry.emplace<core::VoxelLayerComponent>(entity, layer);

    CsgTreeContext context;
    context.canvasBounds.min = { -100.0f, -10.0f, -100.0f };
    context.canvasBounds.max = {  100.0f,  50.0f,  100.0f };

    CsgTree tree;
    tree.rebuild(world.registry, context);

    const CsgNode* resolved = tree.find(4242u);
    ASSERT_NE(resolved, nullptr);
    EXPECT_TRUE(resolved->isLayer);

    const WorldBounds bounds = tree.solidBounds(4242u);
    ASSERT_FALSE(bounds.isEmpty());
    EXPECT_FLOAT_EQ(bounds.max.y, 50.0f);
}

TEST(CsgDirtyRects, FollowsAMovedSubtractOperand) {
    TreeFixture world;

    const uint64_t op = world.addOperator(VoxelBlendMode::Subtract);
    const uint64_t a  = world.addSphere(20.0f, { 0.0f, 0.0f, 0.0f });
    const uint64_t b  = world.addSphere(3.0f,  { -5.0f, 0.0f, 0.0f });

    world.setSlot(op, 0, a);
    world.setSlot(op, 1, b);

    CsgTree tree;
    world.rebuild(tree);

    const WorldBounds parentBefore = tree.solidBounds(op);
    tree.clearDirty();

    world.transformOf(b).position = { 5.0f, 0.0f, 0.0f };
    world.rebuild(tree);

    const WorldBounds parentAfter = tree.solidBounds(op);
    EXPECT_FLOAT_EQ(parentBefore.min.x, parentAfter.min.x);
    EXPECT_FLOAT_EQ(parentBefore.max.x, parentAfter.max.x);

    ASSERT_FALSE(tree.dirtyRects().empty());

    const WorldBounds dirty = tree.dirtyWorldBox();
    ASSERT_FALSE(dirty.isEmpty());

    EXPECT_LE(dirty.min.x, -8.0f) << "the void's OLD position is not being repainted";
    EXPECT_GE(dirty.max.x,  8.0f) << "the void's NEW position is not being repainted";
}

TEST(CsgDirtyRects, AnUnchangedTreeReportsNothing) {
    TreeFixture world;

    const uint64_t op = world.addOperator(VoxelBlendMode::Union);
    world.setSlot(op, 0, world.addSphere(2.0f, {}));

    CsgTree tree;
    world.rebuild(tree);

    const uint64_t version = tree.version();

    tree.clearDirty();
    world.rebuild(tree);

    EXPECT_TRUE(tree.dirtyRects().empty());
    EXPECT_EQ(tree.version(), version) << "an idle rebuild bumped the version";
}

TEST(CsgDirtyRects, StructuralEditWithUnchangedBoundsStillDirties) {
    TreeFixture world;

    const uint64_t op = world.addOperator(VoxelBlendMode::Union);
    const uint64_t a  = world.addSphere(20.0f, { 0.0f, 0.0f, 0.0f });
    const uint64_t b  = world.addSphere(3.0f,  { 0.0f, 0.0f, 0.0f });

    world.setSlot(op, 0, a);
    world.setSlot(op, 1, b);

    CsgTree tree;
    world.rebuild(tree);

    const WorldBounds before = tree.solidBounds(op);
    tree.clearDirty();

    world.operatorOf(op).op = VoxelBlendMode::Subtract;
    world.rebuild(tree);

    const WorldBounds after = tree.solidBounds(op);
    EXPECT_FLOAT_EQ(before.max.x, after.max.x) << "premise: the bounds are identical";

    EXPECT_FALSE(tree.dirtyRects().empty())
        << "changing the operator changed the world and nothing was repainted";
}

TEST(CsgDirtyRects, RoundingOrMirroringABoxInvalidatesItsUnchangedBounds) {
    TreeFixture world;
    const auto id = world.addBox({8, 8, 20});
    world.transformOf(id).rotation.y = 0.4f;
    CsgTree tree;
    world.rebuild(tree);
    auto signature = tree.subtreeSignature(id);
    const auto bounds = tree.worldBounds();

    world.registry.get<core::VoxelBoxComponent>(world.entityOf(id)).cornerRadius = 3;
    world.rebuild(tree);
    EXPECT_NE(signature, tree.subtreeSignature(id));
    EXPECT_FALSE(tree.dirtyWorldBox().isEmpty());
    signature = tree.subtreeSignature(id);

    world.transformOf(id).rotation.y = -0.4f;
    world.rebuild(tree);
    EXPECT_FLOAT_EQ(bounds.max.x, tree.worldBounds().max.x);
    EXPECT_NE(signature, tree.subtreeSignature(id));
    EXPECT_FALSE(tree.dirtyWorldBox().isEmpty());
}

TEST(CsgDirtyRects, ADeletedNodeLeavesItsOldBoxDirty) {
    TreeFixture world;

    const uint64_t op   = world.addOperator(VoxelBlendMode::Union);
    const uint64_t leaf = world.addSphere(4.0f, { 30.0f, 0.0f, 0.0f });
    world.setSlot(op, 0, leaf);

    CsgTree tree;
    world.rebuild(tree);
    tree.clearDirty();

    world.registry.destroy(world.entityOf(leaf));
    world.operatorOf(op).operandA = 0;
    world.rebuild(tree);

    ASSERT_FALSE(tree.dirtyRects().empty());

    const WorldBounds dirty = tree.dirtyWorldBox();
    EXPECT_GE(dirty.max.x, 30.0f) << "the density the deleted node wrote is never overwritten";
}

TEST(CsgDirtyRects, MutingANodeDirtiesWhereItUsedToBe) {
    TreeFixture world;

    const uint64_t leaf = world.addSphere(6.0f, { -40.0f, 0.0f, 0.0f });

    CsgTree tree;
    world.rebuild(tree);
    tree.clearDirty();

    world.nodeOf(leaf).enabled = false;
    world.rebuild(tree);

    ASSERT_FALSE(tree.dirtyRects().empty());
    EXPECT_LE(tree.dirtyWorldBox().min.x, -40.0f);
}

TEST(CsgDirtyRects, MovingAParentOperatorDirtiesEveryLeafUnderIt) {
    TreeFixture world;

    const uint64_t op    = world.addOperator(VoxelBlendMode::Union);
    const uint64_t leafA = world.addSphere(2.0f, { -10.0f, 0.0f, 0.0f });
    const uint64_t leafB = world.addSphere(2.0f, {  10.0f, 0.0f, 0.0f });

    world.setSlot(op, 0, leafA);
    world.setSlot(op, 1, leafB);

    CsgTree tree;
    world.rebuild(tree);
    tree.clearDirty();

    world.transformOf(op).position = { 0.0f, 100.0f, 0.0f };
    world.rebuild(tree);

    const WorldBounds dirty = tree.dirtyWorldBox();
    ASSERT_FALSE(dirty.isEmpty());

    EXPECT_LE(dirty.min.y, -2.0f);
    EXPECT_GE(dirty.max.y, 102.0f);
}

TEST(CsgDirtyRects, RectsAreSeparateBoxesRatherThanOneHull) {
    TreeFixture world;

    const uint64_t farLeft  = world.addSphere(1.0f, { -900.0f, 0.0f, 0.0f });
    const uint64_t farRight = world.addSphere(1.0f, {  900.0f, 0.0f, 0.0f });

    CsgTree tree;
    world.rebuild(tree);
    tree.clearDirty();

    world.transformOf(farLeft).position  = { -901.0f, 0.0f, 0.0f };
    world.transformOf(farRight).position = {  901.0f, 0.0f, 0.0f };
    world.rebuild(tree);

    EXPECT_EQ(tree.dirtyRects().size(), 2u);
}

TEST(CsgTreeTriggers, ANewLayerDirtiesEverythingItReaches) {
    TreeFixture world;
    CsgTree tree;
    world.rebuild(tree);
    ASSERT_TRUE(tree.dirtyRects().empty());

    world.addLayer(VoxelBlendMode::Union, world.addSphere(4.0f, { 0.0f, 0.0f, 0.0f }));
    world.rebuild(tree);

    EXPECT_FALSE(tree.dirtyRects().empty())
        << "adding a layer must queue the region it covers";
}

TEST(CsgTreeTriggers, ChangingALayerBlendModeDirties) {
    TreeFixture world;
    const uint64_t layer = world.addLayer(VoxelBlendMode::Union,
                                          world.addSphere(4.0f, { 0.0f, 0.0f, 0.0f }));
    CsgTree tree;
    world.rebuild(tree);
    tree.clearDirty();

    world.rebuild(tree);
    ASSERT_TRUE(tree.dirtyRects().empty()) << "an idle rebuild must queue nothing";

    world.layerOf(layer).blendMode = VoxelBlendMode::Subtract;
    world.rebuild(tree);

    EXPECT_FALSE(tree.dirtyRects().empty())
        << "a layer that became a carve must repaint what it used to add";
}

TEST(CsgTreeTriggers, ReorderingALayerDirties) {
    TreeFixture world;
    const uint64_t carve = world.addLayer(VoxelBlendMode::Subtract,
                                          world.addSphere(2.0f, { 0.0f, 0.0f, 0.0f }), 10);
    world.addLayer(VoxelBlendMode::Union, world.addSphere(8.0f, { 0.0f, 0.0f, 0.0f }), -5);

    CsgTree tree;
    world.rebuild(tree);
    tree.clearDirty();
    world.rebuild(tree);
    ASSERT_TRUE(tree.dirtyRects().empty());

    world.layerOf(carve).layerOrder = -100;
    world.rebuild(tree);

    EXPECT_FALSE(tree.dirtyRects().empty())
        << "a reordered layer composites differently and must repaint";
}

TEST(CsgTreeTriggers, SwappingALayerContentDirties) {
    TreeFixture world;
    const uint64_t layer = world.addLayer(VoxelBlendMode::Union,
                                          world.addSphere(4.0f, { 0.0f, 0.0f, 0.0f }));
    const uint64_t other = world.addSphere(4.0f, { 0.0f, 0.0f, 0.0f });

    CsgTree tree;
    world.rebuild(tree);
    tree.clearDirty();
    world.rebuild(tree);
    ASSERT_TRUE(tree.dirtyRects().empty());

    world.layerOf(layer).content = other;
    world.rebuild(tree);

    EXPECT_FALSE(tree.dirtyRects().empty());
}

TEST(CsgTreeTriggers, MutingALayerDirties) {
    TreeFixture world;
    const uint64_t layer = world.addLayer(VoxelBlendMode::Union,
                                          world.addSphere(4.0f, { 0.0f, 0.0f, 0.0f }));
    CsgTree tree;
    world.rebuild(tree);
    tree.clearDirty();

    world.nodeOf(layer).enabled = false;
    world.rebuild(tree);

    EXPECT_FALSE(tree.dirtyRects().empty())
        << "hiding a layer must repaint the space it occupied";
}

TEST(CsgTreeCoverage, ALayerInEmptyAirCoversItsOwnChunks) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Union, world.addSphere(4.0f, { 40.0f, 40.0f, 40.0f }));

    CsgTree tree;
    world.rebuild(tree,  0.5f);

    compute::svo::SvoWorldConfig config;
    config.worldMin = { -128.0f, -128.0f, -128.0f };
    config.worldMax = {  128.0f,  128.0f,  128.0f };
    config.gridX = config.gridY = config.gridZ = 8;

    std::vector<compute::svo::ChunkRef> chunks;
    const uint32_t count = tree.collectCoveredChunks(config, chunks);

    EXPECT_GT(count, 0u) << "a shape in open air must still claim the chunks it needs";
    EXPECT_EQ(chunks.size(), count);
}

TEST(CsgTreeCoverage, TheSubstrateIsNotCoverage) {
    TreeFixture world;
    world.addCanvas();

    CsgTreeContext context;
    context.bandMetres = 0.5f;
    context.canvasBounds.min = { -128.0f, -128.0f, -128.0f };
    context.canvasBounds.max = {  128.0f,  128.0f,  128.0f };

    CsgTree tree;
    tree.rebuild(world.registry, context);

    compute::svo::SvoWorldConfig config;
    config.worldMin = { -128.0f, -128.0f, -128.0f };
    config.worldMax = {  128.0f,  128.0f,  128.0f };
    config.gridX = config.gridY = config.gridZ = 8;

    std::vector<compute::svo::ChunkRef> chunks;
    EXPECT_EQ(tree.collectCoveredChunks(config, chunks), 0u)
        << "the terrain's residency is the streamer's decision, not the tree's";

    EXPECT_TRUE(tree.hasCanvasLayer());
}

TEST(CsgTreeCoverage, AMutedLayerGivesItsChunksBack) {
    TreeFixture world;
    const uint64_t layer = world.addLayer(VoxelBlendMode::Union,
                                          world.addSphere(4.0f, { 0.0f, 0.0f, 0.0f }));
    CsgTree tree;
    world.rebuild(tree, 0.5f);

    compute::svo::SvoWorldConfig config;
    config.worldMin = { -128.0f, -128.0f, -128.0f };
    config.worldMax = {  128.0f,  128.0f,  128.0f };
    config.gridX = config.gridY = config.gridZ = 8;

    std::vector<compute::svo::ChunkRef> chunks;
    ASSERT_GT(tree.collectCoveredChunks(config, chunks), 0u);

    world.nodeOf(layer).enabled = false;
    world.rebuild(tree, 0.5f);

    chunks.clear();
    EXPECT_EQ(tree.collectCoveredChunks(config, chunks), 0u)
        << "hiding a branch must release its chunks rather than pin them resident";
}

TEST(CsgTreeCoverage, HasCanvasLayerIsFalseWithoutOne) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Union, world.addSphere(4.0f, { 0.0f, 0.0f, 0.0f }));

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_FALSE(tree.hasCanvasLayer());
}

namespace {
XMMATRIX gizmoWorldOf(const CsgTree& tree, const core::transform& local, uint64_t parent) {
    XMMATRIX parentFrame = XMMatrixIdentity();

    if (parent != 0) {
        const auto* resolved = tree.globalTransform(parent);
        EXPECT_NE(resolved, nullptr);
        if (resolved) parentFrame = compute::svo::affineToMatrix(resolved->objectToWorld);
    }
    return XMMatrixMultiply(local.getMatrix(), parentFrame);
}

void expectMatricesNear(const XMMATRIX& a, const XMMATRIX& b, const char* what) {
    XMFLOAT4X4 fa, fb;
    XMStoreFloat4x4(&fa, a);
    XMStoreFloat4x4(&fb, b);

    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            EXPECT_NEAR(fa.m[row][col], fb.m[row][col], 1e-4f)
                << what << " at (" << row << ", " << col << ")";
        }
    }
}

}

TEST(CsgGizmoFrame, AffineToMatrixInvertsAffineFromTransform) {
    core::transform xf;
    xf.position = { 3.0f, -4.0f, 5.0f };
    xf.rotation = { 0.4f, -0.9f, 1.3f };
    xf.scale    = { 2.0f, 0.5f, 1.75f };

    expectMatricesNear(compute::svo::affineToMatrix(compute::svo::affineFromTransform(xf)),
                       xf.getMatrix(),
                       "affineToMatrix(affineFromTransform(x)) != x");
}

TEST(CsgGizmoFrame, GizmoWorldMatchesTheTreesComposedTransform) {
    TreeFixture world;

    const uint64_t op   = world.addOperator(VoxelBlendMode::Union);
    const uint64_t leaf = world.addSphere(1.0f, { 1.0f, 2.0f, 3.0f });
    world.setSlot(op, 0, leaf);

    world.transformOf(op).position = { 10.0f, -5.0f, 2.0f };
    world.transformOf(op).rotation = { 0.0f, 1.1f, 0.0f };
    world.transformOf(op).scale    = { 2.0f, 2.0f, 2.0f };

    CsgTree tree;
    world.rebuild(tree);

    const auto* resolved = tree.globalTransform(leaf);
    ASSERT_NE(resolved, nullptr);

    expectMatricesNear(gizmoWorldOf(tree, world.transformOf(leaf), tree.parentOf(leaf)),
                       compute::svo::affineToMatrix(resolved->objectToWorld),
                       "the gizmo is not where the interpreter evaluates the node");
}

TEST(CsgGizmoFrame, TheComposedWorldDiffersFromTheAuthoredLocal) {
    TreeFixture world;

    const uint64_t op   = world.addOperator(VoxelBlendMode::Union);
    const uint64_t leaf = world.addSphere(1.0f, { 1.0f, 2.0f, 3.0f });
    world.setSlot(op, 0, leaf);
    world.transformOf(op).position = { 10.0f, -5.0f, 2.0f };

    CsgTree tree;
    world.rebuild(tree);

    const auto* resolved = tree.globalTransform(leaf);
    ASSERT_NE(resolved, nullptr);

    EXPECT_NEAR(resolved->objectToWorld.translation(0), 11.0f, 1e-4f);
    EXPECT_NEAR(resolved->objectToWorld.translation(1), -3.0f, 1e-4f);
    EXPECT_NEAR(resolved->objectToWorld.translation(2),  5.0f, 1e-4f);
}

TEST(CsgGizmoFrame, WorldToLocalRoundTripsThroughAParentFrame) {
    TreeFixture world;

    const uint64_t op   = world.addOperator(VoxelBlendMode::Union);
    const uint64_t leaf = world.addSphere(1.0f, { 1.0f, 2.0f, 3.0f });
    world.setSlot(op, 0, leaf);

    world.transformOf(op).position = { -7.0f, 3.0f, 11.0f };
    world.transformOf(op).rotation = { 0.3f, 0.7f, -0.2f };
    world.transformOf(op).scale    = { 1.5f, 1.5f, 1.5f };

    CsgTree tree;
    world.rebuild(tree);

    const auto* parentResolved = tree.globalTransform(op);
    ASSERT_NE(parentResolved, nullptr);
    const XMMATRIX parentFrame = compute::svo::affineToMatrix(parentResolved->objectToWorld);

    core::transform dragged;
    dragged.position = { 4.0f, 9.0f, -2.0f };
    dragged.rotation = { -0.5f, 0.25f, 0.8f };
    dragged.scale    = { 1.0f, 1.0f, 1.0f };
    const XMMATRIX draggedWorld = dragged.getMatrix();

    XMVECTOR determinant{};
    const XMMATRIX localMatrix =
        XMMatrixMultiply(draggedWorld, XMMatrixInverse(&determinant, parentFrame));

    XMVECTOR scale, rotation, translation;
    ASSERT_TRUE(XMMatrixDecompose(&scale, &rotation, &translation, localMatrix));

    core::transform recovered;
    XMStoreFloat3(&recovered.position, translation);
    XMStoreFloat3(&recovered.scale, scale);
    recovered.setRotationFromQuaternion(rotation);

    expectMatricesNear(XMMatrixMultiply(recovered.getMatrix(), parentFrame),
                       draggedWorld,
                       "a drag did not survive the world->local->world round trip");
}

TEST(CsgGizmoFrame, ARootNodeIsUnaffected) {
    TreeFixture world;
    const uint64_t leaf = world.addSphere(1.0f, { 1.0f, 2.0f, 3.0f });

    CsgTree tree;
    world.rebuild(tree);

    ASSERT_EQ(tree.parentOf(leaf), 0u);

    const auto* resolved = tree.globalTransform(leaf);
    ASSERT_NE(resolved, nullptr);

    expectMatricesNear(compute::svo::affineToMatrix(resolved->objectToWorld),
                       world.transformOf(leaf).getMatrix(),
                       "a root's composed transform is its authored one");
}

TEST(CsgLayerOrdering, TheStackIsSortedByAuthoredOrderNotById) {
    TreeFixture world;

    const uint64_t last   = world.addLayer(VoxelBlendMode::Union, world.addSphere(1.0f, {}),  10);
    const uint64_t middle = world.addLayer(VoxelBlendMode::Union, world.addSphere(1.0f, {}),   0);
    const uint64_t first  = world.addLayer(VoxelBlendMode::Union, world.addSphere(1.0f, {}), -10);

    CsgTree tree;
    world.rebuild(tree);

    ASSERT_EQ(tree.layerStack().size(), 3u);
    EXPECT_EQ(tree.layerStack()[0], first);
    EXPECT_EQ(tree.layerStack()[1], middle);
    EXPECT_EQ(tree.layerStack()[2], last);
}

TEST(CsgLayerOrdering, EqualOrdersBreakOnTheStableId) {
    TreeFixture world;

    const uint64_t a = world.addLayer(VoxelBlendMode::Union, world.addSphere(1.0f, {}), 5);
    const uint64_t b = world.addLayer(VoxelBlendMode::Union, world.addSphere(1.0f, {}), 5);

    CsgTree tree;
    world.rebuild(tree);

    ASSERT_EQ(tree.layerStack().size(), 2u);
    EXPECT_LT(tree.layerStack()[0], tree.layerStack()[1]);
    EXPECT_EQ(tree.layerStack()[0], (std::min)(a, b));
}

TEST(CsgLayerOrdering, NoDropCanPutALayerBeneathTheSubstrate) {
    TreeFixture world;

    world.addLayer(VoxelBlendMode::Union, world.addSphere(1.0f, {}), INT32_MIN);
    const uint64_t canvas = world.addCanvas();

    CsgTreeContext context;
    context.bandMetres = 0.5f;
    context.canvasBounds.min = { -100.0f, -100.0f, -100.0f };
    context.canvasBounds.max = {  100.0f,  100.0f,  100.0f };

    CsgTree tree;
    tree.rebuild(world.registry, context);

    ASSERT_GE(tree.layerStack().size(), 2u);
    EXPECT_EQ(tree.layerStack().front(), canvas);
}

namespace {
std::vector<uint64_t> reorderedBy(std::vector<uint64_t> order, uint64_t moved, int insertIndex) {
    const auto found = std::find(order.begin(), order.end(), moved);
    if (found == order.end()) return order;

    const int from = static_cast<int>(std::distance(order.begin(), found));

    int to = insertIndex;
    if (to > from) --to;
    to = std::clamp(to, 0, static_cast<int>(order.size()) - 1);

    if (to == from) return order;

    order.erase(found);
    order.insert(order.begin() + to, moved);
    return order;
}

}

TEST(CsgLayerReorder, DroppingOneSlotDownActuallyMoves) {
    EXPECT_EQ(reorderedBy({ 1, 2, 3 },  2,  2),
              (std::vector<uint64_t>{ 1, 2, 3 }))
        << "dropping into the gap it already occupies must be a no-op";

    EXPECT_EQ(reorderedBy({ 1, 2, 3 },  2,  3),
              (std::vector<uint64_t>{ 1, 3, 2 }))
        << "dropping below the last layer must move it to the end";
}

TEST(CsgLayerReorder, DroppingUpwardsNeedsNoCompensation) {
    EXPECT_EQ(reorderedBy({ 1, 2, 3 },  3,  0),
              (std::vector<uint64_t>{ 3, 1, 2 }));

    EXPECT_EQ(reorderedBy({ 1, 2, 3 },  3,  1),
              (std::vector<uint64_t>{ 1, 3, 2 }));
}

TEST(CsgLayerReorder, DroppingIntoItsOwnGapsChangesNothing) {
    EXPECT_EQ(reorderedBy({ 1, 2, 3 }, 2, 1), (std::vector<uint64_t>{ 1, 2, 3 }));
    EXPECT_EQ(reorderedBy({ 1, 2, 3 }, 2, 2), (std::vector<uint64_t>{ 1, 2, 3 }));
}

TEST(CsgLayerReorder, DenseRenumberingSurvivesRepeatedDrags) {
    std::vector<uint64_t> order{ 10, 20, 30, 40 };

    order = reorderedBy(order, 40, 0);
    order = reorderedBy(order, 10, 4);
    order = reorderedBy(order, 30, 1);

    EXPECT_EQ(order, (std::vector<uint64_t>{ 40, 30, 20, 10 }));

    std::vector<uint64_t> sorted = order;
    std::sort(sorted.begin(), sorted.end());
    EXPECT_EQ(sorted, (std::vector<uint64_t>{ 10, 20, 30, 40 }));
}

TEST(CsgTreeSubtreeSignature, TheSameSceneSignsTheSameWay) {
    TreeFixture world;
    const uint64_t sphere = world.addSphere(6.0f, { 10.0f, 0.0f, 0.0f });
    const uint64_t layer  = world.addLayer(VoxelBlendMode::Union, sphere);

    CsgTree first;
    world.rebuild(first);

    CsgTree second;
    world.rebuild(second);

    EXPECT_NE(first.subtreeSignature(layer), 0u)
        << "a layer that is in the tree signed as absent, so the bake's guard would never fire";
    EXPECT_EQ(first.subtreeSignature(layer), second.subtreeSignature(layer))
        << "two rebuilds of an untouched scene signed differently. The voxelizer compares this "
           "across the seconds a bake takes, so an unstable signature throws away every bake";
}

TEST(CsgTreeSubtreeSignature, MovingTheGeometryUnderALayerChangesIt) {
    TreeFixture world;
    const uint64_t sphere = world.addSphere(6.0f, { 10.0f, 0.0f, 0.0f });
    const uint64_t layer  = world.addLayer(VoxelBlendMode::Union, sphere);

    CsgTree before;
    world.rebuild(before);
    const uint64_t was = before.subtreeSignature(layer);

    world.transformOf(sphere).position = { 40.0f, 0.0f, 0.0f };

    CsgTree after;
    world.rebuild(after);

    EXPECT_NE(after.subtreeSignature(layer), was)
        << "a sphere moved 30 m and the layer signed the same. A bake in flight would be "
           "published as though it described where the sphere is now";
}

TEST(CsgTreeSubtreeSignature, ResizingTheGeometryUnderALayerChangesIt) {
    TreeFixture world;
    const uint64_t sphere = world.addSphere(6.0f, { 10.0f, 0.0f, 0.0f });
    const uint64_t layer  = world.addLayer(VoxelBlendMode::Union, sphere);

    CsgTree before;
    world.rebuild(before);
    const uint64_t was = before.subtreeSignature(layer);

    world.registry.get<core::VoxelSphereComponent>(world.entityOf(sphere)).radius = 18.0f;

    CsgTree after;
    world.rebuild(after);

    EXPECT_NE(after.subtreeSignature(layer), was)
        << "a sphere tripled in radius and the layer signed the same";
}

TEST(CsgTreeSubtreeSignature, EditsOutsideTheLayerLeaveItAlone) {
    TreeFixture world;
    const uint64_t baked   = world.addSphere(6.0f, { 10.0f, 0.0f, 0.0f });
    const uint64_t layer   = world.addLayer(VoxelBlendMode::Union, baked, 0);
    const uint64_t other   = world.addSphere(4.0f, { 90.0f, 0.0f, 0.0f });
    const uint64_t another = world.addLayer(VoxelBlendMode::Union, other, 1);

    CsgTree before;
    world.rebuild(before);
    const uint64_t was = before.subtreeSignature(layer);

    world.transformOf(other).position = { 120.0f, 30.0f, 0.0f };

    CsgTree after;
    world.rebuild(after);

    EXPECT_EQ(after.subtreeSignature(layer), was)
        << "editing a sphere in a different layer changed the baking layer's signature. The "
           "editor stays live during a bake, so a guard this broad throws away a good bake "
           "every time the user touches anything";
    EXPECT_NE(after.subtreeSignature(another), 0u);
}

TEST(CsgTreeSubtreeSignature, ALayerThatIsGoneSignsAsAbsent) {
    TreeFixture world;
    const uint64_t sphere = world.addSphere(6.0f, { 10.0f, 0.0f, 0.0f });
    const uint64_t layer  = world.addLayer(VoxelBlendMode::Union, sphere);

    CsgTree tree;
    world.rebuild(tree);
    ASSERT_NE(tree.subtreeSignature(layer), 0u);

    EXPECT_EQ(tree.subtreeSignature(layer + 0x9999), 0u)
        << "a uuid that is not in the tree signed as though it were present";
}

// ---------------------------------------------------------------------------------------
// A CUTTER IS NOT EVIDENCE OF MATTER.
//
// operatorSolidBounds already knows this -- a Subtract's solid bounds are operand A's
// alone -- but the AST probe walks the LEAF primitives, and a leaf carries no memory of
// how the tree composes it. That is how a subtract sphere's AABB came to report "1 shape
// reaches here" over empty air 27 m past the last rock, and how a unit of nothing came to
// cost a bake to disprove. addsMatter() is the leaf-level form of the same rule.
// ---------------------------------------------------------------------------------------

TEST(CsgTreeTest, TheSubtrahendOfASubtractAddsNoMatter) {
    TreeFixture world;

    const uint64_t rock   = world.addSphere(100.0f, XMFLOAT3(0.0f, 0.0f, 0.0f));
    const uint64_t cutter = world.addSphere(35.0f, XMFLOAT3(111.0f, 9.0f, 0.0f));
    const uint64_t op     = world.addOperator(VoxelBlendMode::SmoothSubtract, 2.0f);

    world.setSlot(op, 0, rock);
    world.setSlot(op, 1, cutter);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_TRUE(tree.addsMatter(rock));
    EXPECT_FALSE(tree.addsMatter(cutter));

    // The cutter's own bounds still reach where they reach -- the point is that reaching
    // is not the same as filling, and only the composition knows the difference.
    EXPECT_FALSE(tree.solidBounds(cutter).isEmpty());
}

TEST(CsgTreeTest, APlainSubtractHidesItsSubtrahendToo) {
    TreeFixture world;

    const uint64_t base   = world.addSphere(50.0f, XMFLOAT3(0.0f, 0.0f, 0.0f));
    const uint64_t cutter = world.addBox(XMFLOAT3(10.0f, 10.0f, 10.0f));
    const uint64_t op     = world.addOperator(VoxelBlendMode::Subtract);

    world.setSlot(op, 0, base);
    world.setSlot(op, 1, cutter);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_TRUE(tree.addsMatter(base));
    EXPECT_FALSE(tree.addsMatter(cutter));
}

TEST(CsgTreeTest, BothOperandsOfAUnionAddMatter) {
    TreeFixture world;

    const uint64_t a  = world.addSphere(20.0f, XMFLOAT3(0.0f, 0.0f, 0.0f));
    const uint64_t b  = world.addSphere(20.0f, XMFLOAT3(30.0f, 0.0f, 0.0f));
    const uint64_t op = world.addOperator(VoxelBlendMode::SmoothUnion, 4.0f);

    world.setSlot(op, 0, a);
    world.setSlot(op, 1, b);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_TRUE(tree.addsMatter(a));
    EXPECT_TRUE(tree.addsMatter(b));
}

TEST(CsgTreeTest, ACutterStaysACutterHoweverDeeplyItIsNested) {
    TreeFixture world;

    // (rock - (a + b)): the two spheres are inside a union, and that union is what gets
    // subtracted. A walk that only looked at the immediate parent would call them additive.
    const uint64_t rock = world.addSphere(100.0f, XMFLOAT3(0.0f, 0.0f, 0.0f));
    const uint64_t a    = world.addSphere(20.0f, XMFLOAT3(90.0f, 0.0f, 0.0f));
    const uint64_t b    = world.addSphere(20.0f, XMFLOAT3(110.0f, 0.0f, 0.0f));

    const uint64_t inner = world.addOperator(VoxelBlendMode::Union);
    world.setSlot(inner, 0, a);
    world.setSlot(inner, 1, b);

    const uint64_t outer = world.addOperator(VoxelBlendMode::Subtract);
    world.setSlot(outer, 0, rock);
    world.setSlot(outer, 1, inner);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_TRUE(tree.addsMatter(rock));
    EXPECT_FALSE(tree.addsMatter(a));
    EXPECT_FALSE(tree.addsMatter(b));
    EXPECT_FALSE(tree.addsMatter(inner));
}

TEST(CsgTreeTest, AnUnparentedPrimitiveStillAddsMatter) {
    TreeFixture world;

    // An orphan is a root, and a root is composited. Answering "nothing consumes it, so it
    // contributes nothing" here would make the probe blind to exactly the leftover shape
    // that is hardest to notice.
    const uint64_t lonely = world.addSphere(12.0f, XMFLOAT3(400.0f, 0.0f, 0.0f));

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_TRUE(tree.addsMatter(lonely));
}

TEST(CsgTreeTest, AProceduralLayerThatSubtractsCannotAddMatter) {
    TreeFixture world;

    const uint64_t shape = world.addSphere(30.0f, XMFLOAT3(0.0f, 0.0f, 0.0f));
    world.addLayer(VoxelBlendMode::Subtract, shape);

    CsgTree tree;
    world.rebuild(tree);

    // The shape is solid; the LAYER removes. What a shape does to the world is decided by
    // how it joins it, not by the shape.
    EXPECT_FALSE(tree.addsMatter(shape));
}

TEST(CsgTreeTest, AnUnknownIdIsTreatedAsAdditive) {
    TreeFixture world;
    world.addSphere(10.0f, XMFLOAT3(0.0f, 0.0f, 0.0f));

    CsgTree tree;
    world.rebuild(tree);

    // Conservative on purpose: a probe that answered "no matter" for an id it did not
    // recognise would under-report, and under-reporting matter is how a hole gets missed.
    EXPECT_TRUE(tree.addsMatter(0x1234567890abcdefull));
}

TEST(CsgSpline, KilometreEditInvalidatesOnlyNeighbouringSpansAndBlendHalo) {
    TreeFixture world;
    core::VoxelSplineComponent path;
    path.points.clear();
    for (int i = 0; i <= 128; ++i) path.points.push_back({{0, 0, 8.0f * i}});
    const auto id = world.addSpline(path);
    const auto layer = world.addLayer(VoxelBlendMode::SmoothSubtract, id, 1, 2.0f);
    const auto group = world.addGroup();
    world.nodeOf(layer).parentGroup = group;
    world.transformOf(group).position = {31, 0, -512};
    CsgTree tree;
    world.rebuild(tree, 1);
    ASSERT_TRUE(tree.rejected().empty());
    ASSERT_TRUE(tree.find(id) && tree.find(id)->sweep);
    EXPECT_FALSE(tree.addsMatter(id));
    auto oldSweep = tree.find(id)->sweep;
    tree.clearDirty();
    world.rebuild(tree, 1);
    EXPECT_EQ(oldSweep, tree.find(id)->sweep);
    EXPECT_TRUE(tree.dirtyRects().empty());

    world.splineOf(id).points[64].position.x = 24;
    world.rebuild(tree, 1);
    ASSERT_TRUE(tree.find(id)->sweep);
    EXPECT_LE(tree.find(id)->sweep->rebuiltSpans(), 5u);
    ASSERT_FALSE(tree.dirtyRects().empty());
    const auto dirty = tree.dirtyWorldBox();
    EXPECT_GT(dirty.min.z, -64);
    EXPECT_LT(dirty.max.z, 64);
    EXPECT_LE(dirty.min.x, 31 - 4 - 2);
    EXPECT_GE(dirty.max.x, 31 + 24 + 4 + 2);
    EXPECT_LT(tree.find(id)->splineDistance({24,0,512}), 0);
    EXPECT_GT(tree.find(id)->splineDistance({0,0,512}), 0);
    tree.clearDirty();
    world.splineOf(id).points[64].position.x = 0;
    world.rebuild(tree, 1);
    EXPECT_GE(tree.dirtyWorldBox().max.x, 31 + 24 + 4 + 2);
    EXPECT_TRUE(tree.find(id)->sweep->changedBounds(*oldSweep).empty());
}

TEST(CsgSpline, ProfileOnlyGroupSlicesSubtractedHoleAndRefreshesAllConsumers) {
    TreeFixture world;
    const auto group = world.addGroup();
    world.nodeOf(group).profileOnly = true;
    world.transformOf(group).position = {100, 0, 0};
    const auto cut = world.addOperator(VoxelBlendMode::Subtract);
    world.nodeOf(cut).parentGroup = group;
    const auto outer = world.addBox({8, 8, 8});
    const auto hole = world.addSphere(1.0f, {});
    world.setSlot(cut, 0, outer);
    world.setSlot(cut, 1, hole);
    core::VoxelSplineComponent path;
    path.profile = core::SplineProfile::Custom;
    path.profileUuid = group;
    const auto a = world.addSpline(path);
    const auto b = world.addSpline(path);
    world.transformOf(b).position = {-64, 0, 0};
    CsgTree tree;
    world.rebuild(tree);
    ASSERT_TRUE(tree.rejected().empty());
    EXPECT_EQ(tree.layerStack().size(), 2u);
    EXPECT_TRUE(tree.influenceBounds(hole).isEmpty());
    EXPECT_TRUE(compute::svo::compileCsgProgram(tree, {{95,-5,-5},{105,5,5}}).isBaseOnly);
    for (auto id : {a, b}) {
        ASSERT_TRUE(tree.find(id) && tree.find(id)->slice);
        EXPECT_GT(tree.find(id)->splineDistance({}), 0);
        EXPECT_LT(tree.find(id)->splineDistance({2,0,0}), 0);
    }
    const auto slice = tree.find(a)->slice;
    tree.clearDirty();
    world.rebuild(tree);
    EXPECT_TRUE(tree.dirtyRects().empty());
    EXPECT_EQ(tree.find(a)->slice, slice);
    world.transformOf(hole).position.x = 2;
    world.rebuild(tree);
    EXPECT_NE(tree.find(a)->slice, slice);
    for (auto id : {a, b}) {
        EXPECT_LT(tree.find(id)->splineDistance({}), 0);
        EXPECT_GT(tree.find(id)->splineDistance({2,0,0}), 0);
    }
    EXPECT_LT(tree.dirtyWorldBox().min.x, -64);
    EXPECT_GT(tree.dirtyWorldBox().max.x, 0);
    EXPECT_LT(tree.dirtyWorldBox().max.x, 32);
    world.splineOf(a).sliceOrigin.z = 2.5f;
    world.rebuild(tree);
    EXPECT_LT(tree.find(a)->splineDistance({2,0,0}), 0);
    EXPECT_GT(tree.find(b)->splineDistance({2,0,0}), 0);
}

TEST(CsgSpline, RejectsIndirectAndDirectCyclesAndRecoversAfterRetargeting) {
    TreeFixture world;
    const auto profile = world.addSphere(3, {});
    world.nodeOf(profile).profileOnly = true;
    core::VoxelSplineComponent path;
    path.profile = core::SplineProfile::Custom;
    const auto group = world.addGroup();
    const auto a = world.addSpline(path);
    const auto b = world.addSpline(path);
    world.nodeOf(a).parentGroup = group;
    world.splineOf(a).profileUuid = b;
    world.splineOf(b).profileUuid = group;
    CsgTree tree;
    world.rebuild(tree);
    ASSERT_TRUE(tree.find(a) && tree.find(b));
    EXPECT_FALSE(tree.find(a)->shape.valid);
    EXPECT_FALSE(tree.find(b)->shape.valid);
    world.splineOf(a).profileUuid = a;
    world.splineOf(b).profileUuid = profile;
    world.rebuild(tree);
    EXPECT_FALSE(tree.find(a)->shape.valid);
    ASSERT_TRUE(tree.find(b)->slice);
    EXPECT_LT(tree.find(b)->splineDistance({}), 0);
    world.splineOf(b).profileUuid = 0;
    world.rebuild(tree);
    EXPECT_FALSE(tree.find(b)->shape.valid);
}

TEST(CsgSpline, ChordIndexOmitsEmptyInteriorAndDefinitionAcrossCascades) {
    using namespace compute::svo;
    TreeFixture world;
    core::VoxelSplineComponent path;
    path.smooth=false;
    path.points={{{0,0,0}},{{32,0,0}},{{192,0,0}},{{192,0,192}},{{0,0,192}}};
    const auto group=world.addGroup();
    const auto id=world.addSpline(path);
    world.nodeOf(id).parentGroup=group;
    world.transformOf(group).position={16,16,16};
    const auto def=world.addSphere(12,{112,16,112});
    world.nodeOf(def).profileOnly=true;
    CsgTree tree;
    world.rebuild(tree,1);
    CsgSpatialIndex index;
    const SvoWorldConfig config{{0,0,0},{256,256,256},8,8,8};
    index.build(tree,config,{},0);
    EXPECT_EQ(index.stats().leaves,1u);
    EXPECT_FALSE(index.mayHoldGeometry(0,3*8+3));
    EXPECT_FALSE(index.mayHoldGeometry(WorldBounds{{108,12,108},{116,20,116}}));
    EXPECT_EQ(index.primitivesInChunk(1).count,1u); // two overlapping chords
    for (uint32_t lod=0;lod<SVO_MAX_LODS;++lod) {
        const auto unit=coarseGroupOf(6,0,4,lod,8,8,8);
        ASSERT_TRUE(unit.valid);
        EXPECT_TRUE(index.mayHoldGeometry(lod,unit.index));
    }
}

TEST(CsgSpline, SceneRoundTripPreservesProfileLinksFramesAndPointAttributes) {
    TreeFixture world;
    const auto source = world.addBox({8, 8, 8});
    world.nodeOf(source).profileOnly = true;
    core::VoxelSplineComponent path;
    path.profile = core::SplineProfile::Custom;
    path.profileUuid = source;
    path.scale = {1.5f, .8f};
    path.offset = {-.5f, .75f};
    path.rotation = 18;
    path.sliceOrigin = {0, 0, 1};
    path.sliceRotation = {0, 34, 0};
    path.points.push_back({{12, 4, 3}, {1, 2, 3}, 8, 12, 4.5f, 35});
    path.closed = true;
    const auto id = world.addSpline(path);
    CsgTree before, after;
    world.rebuild(before);
    entt::registry restored;
    ASSERT_TRUE(core::SceneSerializer::fromJson(restored, core::SceneSerializer::toJson(world.registry)));
    after.rebuild(restored, {});
    ASSERT_TRUE(after.find(source) && after.find(source)->profileOnly);
    ASSERT_TRUE(after.find(id) && after.find(id)->slice && after.find(id)->sweep);
    const auto& loaded = restored.get<core::VoxelSplineComponent>(after.find(id)->entity);
    ASSERT_EQ(loaded.points.size(), 3u);
    EXPECT_EQ(loaded.profileUuid, source);
    EXPECT_EQ(loaded.points[2].radius, 4.5f);
    EXPECT_EQ(loaded.points[2].roll, 35);
    EXPECT_EQ(loaded.points[2].tangent.z, 3);
    EXPECT_EQ(loaded.sliceRotation.y, 34);
    EXPECT_TRUE(loaded.closed);
    EXPECT_EQ(before.find(id)->sliceKey, after.find(id)->sliceKey);
    EXPECT_EQ(before.find(id)->sweepKey, after.find(id)->sweepKey);
}

TEST(CsgSpline, BadKnotsLeaveTheOpenSceneIntact) {
    TreeFixture world;
    const auto id=world.addSpline({});
    EXPECT_FALSE(core::SceneSerializer::fromJson(world.registry,
        R"({"entities":[{"voxelSpline":{"points":[]}}]})"));
    EXPECT_FALSE(core::SceneSerializer::fromJson(world.registry,
        R"({"entities":[{"voxelSpline":{"points":[{"position":[0,0,0]},{"position":[0,0,1e100]}]}}]})"));
    EXPECT_EQ(world.splineOf(id).points.size(),2u);
}
