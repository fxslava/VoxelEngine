/**
 * @file test_csg_tree.cpp
 * @brief The CPU transform cascade, the bounds passes and the dirty rects.
 *
 * Pure CPU: an entt::registry built by hand, no device, no SvoManager, no
 * editor. The failures here are the quiet ones -- a stale global transform is
 * self-consistently wrong, because the bounds recomputed from it agree with it,
 * so nothing at runtime fires.
 *
 * The headline case is DirtyRectFollowsAMovedSubtractOperand below. Moving
 * operand B of a Subtract changes the world and changes NO ancestor's
 * solidBounds at all -- bounds(Subtract(A,B)) is bounds(A), independent of B --
 * so any invalidation keyed on "whose bounds changed" reports nothing and
 * leaves the old void behind the dragged cave on screen, permanently.
 */

#include <gtest/gtest.h>

#include "compute/svo/csgTree.h"

#include <cmath>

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

// A world builder over a bare registry. Deliberately not EditorScene: this
// suite is about the tree's arithmetic, and going through the editor would pull
// asset resolution and the material library in to test a matrix product.
class TreeFixture {
public:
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

    /// A procedural layer wrapping `content` -- the only node kind with a blend
    /// mode, and the thing the compiler folds.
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

    /// The base substrate.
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

    /// Puts `child` into `slot` of `parent`. Writes the slot directly, which is
    /// what the editor's reparent command ultimately does.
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

    // Sequential and low, so a failure message names a node a human can find.
    // The tree sorts by id for determinism, so the order is also predictable.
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

} // namespace

// ============================================================================
// THE CASCADE
// ============================================================================
TEST(CsgTransformCascade, ChildInheritsItsParentsFrame) {
    TreeFixture world;

    const uint64_t parent = world.addOperator(VoxelBlendMode::Union);
    const uint64_t child  = world.addSphere(1.0f, { 0.0f, 0.0f, 0.0f });
    world.setSlot(parent, 0, child);

    world.transformOf(parent).position = { 10.0f, 20.0f, 30.0f };
    world.transformOf(child).position  = {  1.0f,  2.0f,  3.0f };

    CsgTree tree;
    world.rebuild(tree);

    // The child's authored transform is LOCAL, in the parent's frame -- so its
    // world position is the sum here, and would not be if the two composed the
    // other way round.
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

    // 90 degrees about Y, then a uniform scale of 2. A child at local +X ends up
    // at world -Z * 2 -- and at world +X * 2 if the offset is added rather than
    // transformed, which is the bug that looks right for small offsets.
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

    // Five operators nested one inside the other, each with a different frame.
    uint64_t chain[5];
    for (int i = 0; i < 5; ++i) {
        chain[i] = world.addOperator(VoxelBlendMode::Union);

        core::transform& xf = world.transformOf(chain[i]);
        xf.position = { static_cast<float>(i), 1.0f, -static_cast<float>(i) };
        xf.rotation = { 0.1f * i, 0.2f * i, -0.15f * i };

        // Uniform, because operators are constrained to it -- a non-uniform one
        // would be clamped and the flattened product below would disagree with
        // the cascade for a reason that is not the cascade's fault.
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

    // ...and the post-order list has to be the other way round.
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

    // Deliberately filled B first, so a walk that followed insertion order
    // rather than slot order would come out the other way.
    world.setSlot(root, 1, leafB);
    world.setSlot(root, 0, leafA);

    CsgTree tree;
    world.rebuild(tree);

    EXPECT_LT(tree.indexOf(leafA), tree.indexOf(leafB));
}

// R8. The check has to catch a broken pre-order, which is the only way the
// linear sweep can read a global that is not yet final.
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

// §9.6 / R12. The constraint is enforced in the inspector, so this only fires on
// a hand-edited scene -- and it must clamp rather than refuse, matching the
// stance toVoxelBlendMode() takes on the same class of input.
TEST(CsgTransformCascade, OperatorNonUniformScaleIsClampedNotRefused) {
    TreeFixture world;

    const uint64_t op = world.addOperator(VoxelBlendMode::Union);
    world.transformOf(op).scale = { 4.0f, 1.0f, 0.5f };

    CsgTree tree;
    world.rebuild(tree);

    const CsgNode* node = tree.find(op);
    ASSERT_NE(node, nullptr);
    EXPECT_TRUE(node->scaleWasClamped);

    // The largest axis wins: growing a subtree leaves it visible and its bounds
    // conservative, where shrinking would hide geometry the author placed.
    const auto* resolved = tree.globalTransform(op);
    ASSERT_NE(resolved, nullptr);
    EXPECT_NEAR(resolved->objectToWorld.linear(0, 0), 4.0f, 1e-4f);
    EXPECT_NEAR(resolved->objectToWorld.linear(1, 1), 4.0f, 1e-4f);
    EXPECT_NEAR(resolved->objectToWorld.linear(2, 2), 4.0f, 1e-4f);
}

TEST(CsgTransformCascade, LeafKeepsItsNonUniformScale) {
    TreeFixture world;

    // Stretching an ellipsoid into a tunnel is how the engine has always
    // authored one, and a leaf has no rotated child beneath it to shear.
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

// ============================================================================
// TOPOLOGY AND SAFETY
// ============================================================================
// Roots carry no authored order any more -- they are implicitly unioned, and
// min is commutative -- but the ORDER OF THE EMITTED OPS still has to be
// stable, because it is what the program hash the evaluator dedupes on is taken
// over. The UUID is the key, because it survives a save/load and the Play/Stop
// round trip where an entt handle would not.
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

// R6. A .scene file is user-editable text, and the failure mode of an
// uncontained cycle is a stack overflow inside the bake tick.
TEST(CsgTreeSafety, CycleIsContainedRatherThanFollowed) {
    TreeFixture world;

    const uint64_t a = world.addOperator(VoxelBlendMode::Union);
    const uint64_t b = world.addOperator(VoxelBlendMode::Union);

    world.setSlot(a, 0, b);
    world.setSlot(b, 0, a);

    CsgTree tree;
    world.rebuild(tree);   // must return, not hang

    // Neither is a root -- each is claimed by the other -- so neither is
    // reachable, and both are reported rather than silently vanishing.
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

    // A tree, not a DAG: sharing a subtree would mean the hierarchy has no
    // unique rendering, selection stops being a path, and "delete this node"
    // acquires a refcount.
    EXPECT_EQ(tree.nodeCount(), 3u);

    const CsgNode* node = tree.find(shared);
    ASSERT_NE(node, nullptr);
    EXPECT_TRUE(node->parent == first || node->parent == second);
}

TEST(CsgTreeSafety, DanglingSlotIsInert) {
    TreeFixture world;

    const uint64_t op = world.addOperator(VoxelBlendMode::Subtract);
    world.setSlot(op, 1, 999999u);   // names nothing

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

    // One past the cap, so the last node is refused and everything above it
    // survives.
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

// ============================================================================
// BOUNDS THROUGH THE TREE
// ============================================================================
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

    // The same sphere: one solid box, two influence boxes four metres apart.
    // Storing the dilation on the node would make its box depend on which slot
    // it happened to sit in.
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

// ============================================================================
// DIRTY RECTS
//
// The whole reason the transform cascade exists in a form that can be queried.
// ============================================================================

// THE HEADLINE CASE. Moving operand B of a Subtract changes the world and
// changes no ancestor's solidBounds at all, because bounds(Subtract(A,B)) is
// bounds(A) for any B. Keying the dirty rect on "whose bounds changed" reports
// nothing here and leaves the old void behind the dragged cave, on screen,
// permanently.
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

    // Drag the carving sphere across the shape it carves.
    world.transformOf(b).position = { 5.0f, 0.0f, 0.0f };
    world.rebuild(tree);

    // The premise: the operator's box is unchanged, so bounds-difference alone
    // sees nothing at all.
    const WorldBounds parentAfter = tree.solidBounds(op);
    EXPECT_FLOAT_EQ(parentBefore.min.x, parentAfter.min.x);
    EXPECT_FLOAT_EQ(parentBefore.max.x, parentAfter.max.x);

    // ...and yet the region has to be repainted, over BOTH the old void and the
    // new one, or the old hole stays in the density field forever.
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

// A structural edit whose bounds are identical either way: Union(A,B) becoming
// Subtract(A,B) with B entirely inside A. Every box in the tree is unchanged --
// the hull of the two and A alone are the same -- and yet the world now has a
// hole in it.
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

    // Both where the subtree was and where it has arrived.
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

    // Two pebbles at opposite corners of the world. Collecting chunks from the
    // hull would rewrite everything between them; the individual rects are what
    // keep that from being 1,800 metres of pointless work.
    EXPECT_EQ(tree.dirtyRects().size(), 2u);
}

// ============================================================================
// REACTIVE TRIGGERS
//
// Every one of these is an edit that changes what the world looks like WITHOUT
// necessarily moving a bounding box, which is the class of change a dirty-rect
// scheme keyed on bounds alone reports as "nothing happened". The viewport then
// stays wrong until something else happens to touch the same chunks.
// ============================================================================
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

    // Union -> Subtract. Not one box in the tree moves: the layer's bounds are
    // its content's either way. The WORLD changes completely.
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

    // Moving the carve UNDER the thing it was carving. Every bound is unchanged
    // and the result is a sphere with no hole in it.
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

    // Two identical spheres at the same place, so not one box changes value --
    // and yet the expression now names a different node.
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

// ============================================================================
// BOUNDS-DRIVEN ALLOCATION
//
// The clipping fix, at the level the dispatcher reads it. Coverage is derived
// from what the author placed, not from what the world currently holds -- which
// is the only way a shape in open air can be allocated a page at all.
// ============================================================================
TEST(CsgTreeCoverage, ALayerInEmptyAirCoversItsOwnChunks) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Union, world.addSphere(4.0f, { 40.0f, 40.0f, 40.0f }));

    CsgTree tree;
    world.rebuild(tree, /*band*/ 0.5f);

    compute::svo::SvoWorldConfig config;
    config.worldMin = { -128.0f, -128.0f, -128.0f };
    config.worldMax = {  128.0f,  128.0f,  128.0f };
    config.gridX = config.gridY = config.gridZ = 8;

    std::vector<compute::svo::ChunkRef> chunks;
    const uint32_t count = tree.collectCoveredChunks(config, chunks);

    EXPECT_GT(count, 0u) << "a shape in open air must still claim the chunks it needs";
    EXPECT_EQ(chunks.size(), count);
}

// The canvas is world-spanning: 327,680 macro-chunks against a 32,768-page
// pool. Counting it as coverage would mark the entire grid as occupied, which
// makes the reclamation pass that reads this never release anything again.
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

    // ...but the tree still reports that it OWNS the terrain, which is what
    // stops the base field being seeded underneath the expression.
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
