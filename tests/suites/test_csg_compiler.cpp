#include <gtest/gtest.h>

#include "compute/svo/csgCompiler.h"

#include <vector>

using compute::svo::CsgProgramBuild;
using compute::svo::CsgProgramForm;
using compute::svo::CsgTree;
using compute::svo::CsgTreeContext;
using compute::svo::WorldBounds;
using compute::svo::compileCsgProgram;
using core::VoxelBlendMode;

using namespace DirectX;
using namespace compute::svo;

namespace {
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

        registry.get<core::transform>(entity).position = position;
        return registry.get<core::UUIDComponent>(entity).value;
    }

    uint64_t addBox(const XMFLOAT3& extents, const XMFLOAT3& position) {
        const entt::entity entity = create();
        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Box });

        core::VoxelBoxComponent box;
        box.extents = extents;
        registry.emplace<core::VoxelBoxComponent>(entity, box);

        registry.get<core::transform>(entity).position = position;
        return registry.get<core::UUIDComponent>(entity).value;
    }

    uint64_t addCylinder(float radius, float height, const XMFLOAT3& position) {
        const entt::entity entity = create();
        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Cylinder });

        core::VoxelCylinderComponent cylinder;
        cylinder.radius = radius;
        cylinder.height = height;
        registry.emplace<core::VoxelCylinderComponent>(entity, cylinder);

        registry.get<core::transform>(entity).position = position;
        return registry.get<core::UUIDComponent>(entity).value;
    }

    uint64_t addCapsule(float radius, float height, const XMFLOAT3& position) {
        const entt::entity entity = create();
        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Capsule });

        core::VoxelCapsuleComponent capsule;
        capsule.radius = radius;
        capsule.height = height;
        registry.emplace<core::VoxelCapsuleComponent>(entity, capsule);

        registry.get<core::transform>(entity).position = position;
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

    void setSlot(uint64_t parent, int slot, uint64_t child) {
        auto& op = registry.get<core::VoxelOperatorComponent>(entityOf(parent));
        (slot == 0 ? op.operandA : op.operandB) = child;
    }

    entt::entity entityOf(uint64_t uuid) const {
        const auto found = handles.find(uuid);
        return (found == handles.end()) ? entt::null : found->second;
    }

    core::VoxelNodeComponent& nodeOf(uint64_t uuid) {
        return registry.get<core::VoxelNodeComponent>(entityOf(uuid));
    }

    void rebuild(CsgTree& tree) {
        CsgTreeContext context;
        context.bandMetres = 0.5f;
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

WorldBounds boxAt(const XMFLOAT3& centre, float halfSize) {
    WorldBounds bounds;
    bounds.min = { centre.x - halfSize, centre.y - halfSize, centre.z - halfSize };
    bounds.max = { centre.x + halfSize, centre.y + halfSize, centre.z + halfSize };
    return bounds;
}

std::vector<uint32_t> opcodes(const CsgProgramBuild& build) {
    std::vector<uint32_t> out;
    for (uint16_t i = 0; i < build.program.header.opCount; ++i) {
        out.push_back(build.program.ops[i] & 0xFFu);
    }
    return out;
}

bool containsOp(const CsgProgramBuild& build, uint32_t op) {
    const std::vector<uint32_t> ops = opcodes(build);
    return std::find(ops.begin(), ops.end(), op) != ops.end();
}

uint32_t binaryOpCount(const CsgProgramBuild& build) {
    uint32_t count = 0;
    for (const uint32_t op : opcodes(build)) {
        if (op >= CSG_OP_BINARY_BASE) ++count;
    }
    return count;
}

}

TEST(CsgCompiler, AnEmptyTreeCompilesToBaseOnly) {
    TreeFixture world;
    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_TRUE(build.isBaseOnly);
    EXPECT_EQ(build.program.header.opCount, 0u);
}

TEST(CsgCompiler, AChunkFarFromEverythingNeedsNoProgram) {
    TreeFixture world;
    world.addSphere(4.0f, { 0.0f, 0.0f, 0.0f });

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild inside = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    EXPECT_FALSE(inside.isBaseOnly) << "the chunk containing the sphere still needs a program";

    const CsgProgramBuild distant = compileCsgProgram(tree, boxAt({ 1000.0f, 0, 0 }, 16.0f));
    EXPECT_TRUE(distant.isBaseOnly);
    EXPECT_EQ(distant.program.header.opCount, 0u);
}

TEST(CsgCompiler, ASurvivingLeafCarriesItsShapeOpcode) {
    struct Case { const char* what; uint32_t expected; };

    TreeFixture world;
    const uint64_t box      = world.addBox({ 4.0f, 4.0f, 4.0f }, { 0.0f, 0.0f, 0.0f });
    const uint64_t cylinder = world.addCylinder(2.0f, 8.0f, { 0.0f, 0.0f, 0.0f });
    const uint64_t capsule  = world.addCapsule(1.5f, 6.0f, { 0.0f, 0.0f, 0.0f });

    (void)box; (void)cylinder; (void)capsule;

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_BOX));
    EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_CYLINDER));
    EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_CAPSULE));
    EXPECT_EQ(build.leafCount(), 3u);
}

TEST(CsgCompiler, AuthoredFullSizesReachTheLeafAsHalves) {
    TreeFixture world;
    world.addBox({ 10.0f, 6.0f, 4.0f }, { 0.0f, 0.0f, 0.0f });

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    ASSERT_EQ(build.leafCount(), 1u);

    const CsgLeaf& leaf = build.program.leaves[0];
    EXPECT_FLOAT_EQ(leaf.extents[0], 5.0f);
    EXPECT_FLOAT_EQ(leaf.extents[1], 3.0f);
    EXPECT_FLOAT_EQ(leaf.extents[2], 2.0f);
}

TEST(CsgCompiler, CylinderAndCapsuleHeightsAreHalvedToo) {
    TreeFixture world;
    world.addCylinder(2.0f, 20.0f, { 0.0f, 0.0f, 0.0f });

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 32.0f));
    ASSERT_EQ(build.leafCount(), 1u);

    EXPECT_FLOAT_EQ(build.program.leaves[0].halfHeight, 10.0f);
    EXPECT_FLOAT_EQ(build.program.leaves[0].radius, 2.0f);
}

TEST(CsgCompiler, CornerRadiusIsClampedToHalfTheSmallestExtent) {
    TreeFixture world;
    const uint64_t box = world.addBox({ 10.0f, 10.0f, 2.0f }, { 0.0f, 0.0f, 0.0f });

    world.registry.get<core::VoxelBoxComponent>(world.entityOf(box)).cornerRadius = 50.0f;

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 32.0f));
    ASSERT_EQ(build.leafCount(), 1u);

    EXPECT_FLOAT_EQ(build.program.leaves[0].cornerRadius, 1.0f);
}

namespace {
CsgProgramBuild compileBinary(TreeFixture& world, CsgTree& tree,
                              VoxelBlendMode op,
                              float radiusA, const XMFLOAT3& posA,
                              float radiusB, const XMFLOAT3& posB) {
    const uint64_t root = world.addOperator(op);
    if (radiusA > 0.0f) world.setSlot(root, 0, world.addSphere(radiusA, posA));
    if (radiusB > 0.0f) world.setSlot(root, 1, world.addSphere(radiusB, posB));

    world.rebuild(tree);
    return compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
}

const XMFLOAT3 kHere{ 0.0f, 0.0f, 0.0f };
const XMFLOAT3 kFar { 1000.0f, 0.0f, 0.0f };

}

TEST(CsgCompilerLattice, UnionWithAnEmptyOperandFoldsToTheOther) {
    for (const VoxelBlendMode op : { VoxelBlendMode::Union, VoxelBlendMode::SmoothUnion }) {
        {
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 0.0f, kHere, 4.0f, kHere);
            EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
            EXPECT_EQ(binaryOpCount(build), 0u)
                << "a one-armed union folds to its surviving operand, and there is no "
                   "root join left for it to be folded onto";
            EXPECT_EQ(build.leafCount(), 1u);
        }
        {
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 4.0f, kHere, 0.0f, kHere);
            EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
            EXPECT_EQ(binaryOpCount(build), 0u);
            EXPECT_EQ(build.leafCount(), 1u);
        }
        {
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 4.0f, kHere, 4.0f, kFar);
            EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
            EXPECT_EQ(binaryOpCount(build), 0u);
            EXPECT_EQ(build.leafCount(), 1u) << "the out-of-range operand was compiled in anyway";
        }
    }
}

TEST(CsgCompilerLattice, SubtractIsAsymmetric) {
    for (const VoxelBlendMode op : { VoxelBlendMode::Subtract, VoxelBlendMode::SmoothSubtract }) {
        {
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 0.0f, kHere, 4.0f, kHere);
            EXPECT_TRUE(build.isBaseOnly)
                << "a subtract with no minuend should vanish -- there is no base for it "
                   "to carve, and carving out of nothing leaves nothing";
        }
        {
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 4.0f, kHere, 0.0f, kHere);
            EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
            EXPECT_FALSE(containsOp(build, csgBinaryOpcode(op)))
                << "the subtract itself should have folded away";
            EXPECT_EQ(binaryOpCount(build), 0u)
                << "nothing should remain but the minuend itself";
        }
        {
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 4.0f, kHere, 4.0f, kFar);
            EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
            EXPECT_FALSE(containsOp(build, csgBinaryOpcode(op)));
            EXPECT_EQ(build.leafCount(), 1u) << "the distant carver was compiled in anyway";
        }
    }
}

TEST(CsgCompilerLattice, IntersectFoldsToEmptyRatherThanToTheSurvivingOperand) {
    {
        TreeFixture world; CsgTree tree;
        const auto build = compileBinary(world, tree, VoxelBlendMode::Intersect,
                                         0.0f, kHere, 4.0f, kHere);
        EXPECT_TRUE(build.isBaseOnly);
        EXPECT_FALSE(containsOp(build, CSG_OP_PUSH_SPHERE));
    }
    {
        TreeFixture world; CsgTree tree;
        const auto build = compileBinary(world, tree, VoxelBlendMode::Intersect,
                                         4.0f, kHere, 0.0f, kHere);
        EXPECT_TRUE(build.isBaseOnly);
        EXPECT_FALSE(containsOp(build, CSG_OP_PUSH_SPHERE));
    }
    {
        TreeFixture world; CsgTree tree;
        const auto build = compileBinary(world, tree, VoxelBlendMode::Intersect,
                                         4.0f, kHere, 4.0f, kFar);
        EXPECT_TRUE(build.isBaseOnly)
            << "a chunk that misses one operand of an intersection is AIR, not the other operand";
    }
}

TEST(CsgCompilerLattice, BothOperandsPresentEmitsTheOperator) {
    for (const VoxelBlendMode op : { VoxelBlendMode::Union, VoxelBlendMode::Subtract,
                                     VoxelBlendMode::Intersect, VoxelBlendMode::SmoothUnion,
                                     VoxelBlendMode::SmoothSubtract }) {
        TreeFixture world; CsgTree tree;
        const auto build = compileBinary(world, tree, op, 4.0f, kHere, 3.0f, kHere);

        EXPECT_TRUE(containsOp(build, csgBinaryOpcode(op)))
            << "mode " << static_cast<uint32_t>(op);
        EXPECT_EQ(build.leafCount(), 2u);
    }
}

TEST(CsgCompilerLattice, AMutedSubtreeCompilesAway) {
    TreeFixture world;
    const uint64_t root  = world.addOperator(VoxelBlendMode::Union);
    const uint64_t left  = world.addSphere(4.0f, kHere);
    const uint64_t right = world.addSphere(4.0f, kHere);

    world.setSlot(root, 0, left);
    world.setSlot(root, 1, right);
    world.nodeOf(right).enabled = false;

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_EQ(build.leafCount(), 1u) << "the muted operand was compiled in";
    EXPECT_EQ(binaryOpCount(build), 0u) << "the union should have folded to one arm";
}

TEST(CsgCompilerBytecode, PostfixPutsOperandsBeforeTheirOperator) {
    TreeFixture world;
    const uint64_t root = world.addOperator(VoxelBlendMode::Subtract);
    world.setSlot(root, 0, world.addSphere(6.0f, kHere));
    world.setSlot(root, 1, world.addSphere(2.0f, kHere));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    const std::vector<uint32_t> ops = opcodes(build);

    ASSERT_EQ(ops.size(), 3u);
    EXPECT_EQ(binaryOpCount(build), 1u);
    EXPECT_TRUE(containsOp(build, CSG_OP_SUBTRACT));

    int stack = 0;
    for (const uint32_t op : ops) {
        if (op >= CSG_OP_BINARY_BASE) {
            ASSERT_GE(stack, 2) << "a binary operator ran with fewer than two operands";
            stack -= 1;
        } else {
            stack += 1;
        }
    }
    EXPECT_EQ(stack, 1) << "a well-formed postfix program must leave exactly one value";
}

TEST(CsgCompilerBytecode, LeftDeepChainStaysOnTheAccumulatorFastPath) {
    TreeFixture world;

    uint64_t accumulator = world.addSphere(4.0f, kHere);
    for (int i = 0; i < 8; ++i) {
        const uint64_t op = world.addOperator(VoxelBlendMode::Union);
        world.setSlot(op, 0, accumulator);
        world.setSlot(op, 1, world.addSphere(3.0f, kHere));
        accumulator = op;
    }

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_EQ(build.leafCount(), 9u);
    EXPECT_LE(build.program.header.maxStackDepth, 2u)
        << "a left-deep chain should never need more than two stack slots";
    EXPECT_EQ(build.program.header.form, static_cast<uint8_t>(CsgProgramForm::Accumulator));
}

TEST(CsgCompilerBytecode, RightNestedSubtractionsReserveEveryLeftOperand) {
    TreeFixture world;
    auto root = world.addSphere(1.0f, {});
    for (unsigned depth = 2; depth <= kCsgMaxStack + 1; ++depth) {
        const auto op = world.addOperator(VoxelBlendMode::Subtract);
        world.setSlot(op, 0, world.addSphere(float(depth), {}));
        world.setSlot(op, 1, root);
        root = op;
        CsgTree tree;
        world.rebuild(tree);
        const auto build = compileCsgProgram(tree, boxAt({}, 16.0f));
        EXPECT_EQ(build.overflowed, depth > kCsgMaxStack);
        if (!build.overflowed) EXPECT_EQ(build.program.header.maxStackDepth, depth);
    }
}

TEST(CsgCompilerBytecode, ABalancedTreeNeedsTheGeneralStackMachine) {
    TreeFixture world;

    const uint64_t leftPair  = world.addOperator(VoxelBlendMode::Union);
    world.setSlot(leftPair, 0, world.addSphere(3.0f, kHere));
    world.setSlot(leftPair, 1, world.addSphere(3.0f, kHere));

    const uint64_t rightPair = world.addOperator(VoxelBlendMode::Union);
    world.setSlot(rightPair, 0, world.addSphere(3.0f, kHere));
    world.setSlot(rightPair, 1, world.addSphere(3.0f, kHere));

    const uint64_t root = world.addOperator(VoxelBlendMode::Union);
    world.setSlot(root, 0, leftPair);
    world.setSlot(root, 1, rightPair);

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_EQ(build.leafCount(), 4u);
    EXPECT_GT(build.program.header.maxStackDepth, 2u);
    EXPECT_EQ(build.program.header.form, static_cast<uint8_t>(CsgProgramForm::General));
    EXPECT_LE(build.program.header.maxStackDepth, kCsgMaxStack);
}

TEST(CsgCompilerBytecode, SmoothOperatorsCarryTheirKInTheTable) {
    TreeFixture world;
    const uint64_t root = world.addOperator(VoxelBlendMode::SmoothUnion, 2.5f);
    world.setSlot(root, 0, world.addSphere(4.0f, kHere));
    world.setSlot(root, 1, world.addSphere(4.0f, kHere));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    bool found = false;
    for (uint16_t i = 0; i < build.program.header.opCount; ++i) {
        if ((build.program.ops[i] & 0xFFu) != CSG_OP_SMOOTH_UNION) continue;

        const uint32_t index = (build.program.ops[i] >> 8) & 0xFFFFu;
        ASSERT_LT(index, kCsgMaxOps);
        EXPECT_FLOAT_EQ(build.program.kTable[index], 2.5f);
        found = true;
    }
    EXPECT_TRUE(found);
}

TEST(CsgCompilerBytecode, HardOperatorsCarryNoK) {
    TreeFixture world;
    const uint64_t root = world.addOperator(VoxelBlendMode::Union, 9.0f);
    world.setSlot(root, 0, world.addSphere(4.0f, kHere));
    world.setSlot(root, 1, world.addSphere(4.0f, kHere));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    for (uint16_t i = 0; i < build.program.header.opCount; ++i) {
        if ((build.program.ops[i] & 0xFFu) != CSG_OP_UNION) continue;

        const uint32_t index = (build.program.ops[i] >> 8) & 0xFFFFu;
        EXPECT_FLOAT_EQ(build.program.kTable[index], 0.0f)
            << "a hard union must not carry a fillet width into the kernel";
    }
}

TEST(CsgCompilerBytecode, LeafCarriesTheComposedInverseAndItsInfluenceBox) {
    TreeFixture world;

    const uint64_t parent = world.addOperator(VoxelBlendMode::Union);
    const uint64_t leaf   = world.addSphere(4.0f, { 2.0f, 0.0f, 0.0f });
    world.setSlot(parent, 0, leaf);

    world.registry.get<core::transform>(world.entityOf(parent)).position = { 10.0f, 0.0f, 0.0f };

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 12.0f, 0, 0 }, 16.0f));
    ASSERT_EQ(build.leafCount(), 1u);

    const CsgLeaf& compiled = build.program.leaves[0];

    const float lx = compiled.worldToLocal[0] * 12.0f + compiled.worldToLocal[3];
    EXPECT_NEAR(lx, 0.0f, 1e-3f);

    EXPECT_LE(compiled.boxMin[0], 8.0f);
    EXPECT_GE(compiled.boxMax[0], 16.0f);
}

TEST(CsgCompilerBytecode, IdenticalProgramsHashIdentically) {
    TreeFixture world;
    world.addSphere(40.0f, { 0.0f, 0.0f, 0.0f });

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild a = compileCsgProgram(tree, boxAt({ -4.0f, 0, 0 }, 8.0f));
    const CsgProgramBuild b = compileCsgProgram(tree, boxAt({  4.0f, 0, 0 }, 8.0f));

    ASSERT_FALSE(a.isBaseOnly);
    ASSERT_FALSE(b.isBaseOnly);
    EXPECT_EQ(a.program.header.hash, b.program.header.hash);
    EXPECT_EQ(a.program.header.programBytes, b.program.header.programBytes);
}

TEST(CsgCompilerBytecode, DifferentProgramsHashDifferently) {
    TreeFixture world;
    world.addSphere(8.0f, { -20.0f, 0.0f, 0.0f });
    world.addBox({ 8.0f, 8.0f, 8.0f }, { 20.0f, 0.0f, 0.0f });

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild sphereChunk = compileCsgProgram(tree, boxAt({ -20.0f, 0, 0 }, 4.0f));
    const CsgProgramBuild boxChunk    = compileCsgProgram(tree, boxAt({  20.0f, 0, 0 }, 4.0f));

    ASSERT_FALSE(sphereChunk.isBaseOnly);
    ASSERT_FALSE(boxChunk.isBaseOnly);
    EXPECT_NE(sphereChunk.program.header.hash, boxChunk.program.header.hash);
}

TEST(CsgCompilerBytecode, ProgramBytesCoverEveryEmittedLeaf) {
    TreeFixture world;
    const uint64_t root = world.addOperator(VoxelBlendMode::Union);
    world.setSlot(root, 0, world.addSphere(4.0f, kHere));
    world.setSlot(root, 1, world.addBox({ 4.0f, 4.0f, 4.0f }, kHere));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_EQ(build.program.header.programBytes, csgProgramBytes(build.leafCount()));
    EXPECT_LE(build.program.header.programBytes, sizeof(CsgProgram));

    const uint32_t lastLeafEnd = static_cast<uint32_t>(offsetof(CsgProgram, leaves))
                               + build.leafCount() * static_cast<uint32_t>(sizeof(CsgLeaf));
    EXPECT_GE(build.program.header.programBytes, lastLeafEnd);
}

TEST(CsgCompiler, OverflowingTheLeafTableIsRefusedRatherThanTruncated) {
    TreeFixture world;

    std::vector<uint64_t> level;
    for (uint32_t i = 0; i < kCsgMaxLeaves * 2u; ++i) level.push_back(world.addSphere(3.0f, kHere));

    while (level.size() > 1) {
        std::vector<uint64_t> next;
        for (size_t i = 0; i + 1 < level.size(); i += 2) {
            const uint64_t op = world.addOperator(VoxelBlendMode::Union);
            world.setSlot(op, 0, level[i]);
            world.setSlot(op, 1, level[i + 1]);
            next.push_back(op);
        }
        level = next;
    }

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_TRUE(build.overflowed);
    EXPECT_TRUE(build.isBaseOnly);
    EXPECT_EQ(build.program.header.opCount, 0u);
}

TEST(CsgCompiler, ADegenerateShapeIsPrunedNotEmitted) {
    TreeFixture world;
    const uint64_t sphere = world.addSphere(4.0f, kHere);
    world.registry.get<core::VoxelSphereComponent>(world.entityOf(sphere)).radius = 0.0f;

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    EXPECT_TRUE(build.isBaseOnly);
}

TEST(CsgCompiler, StackDepthNeverExceedsTheBudget) {
    TreeFixture world;

    std::vector<uint64_t> level;
    for (int i = 0; i < 16; ++i) level.push_back(world.addSphere(3.0f, kHere));

    while (level.size() > 1) {
        std::vector<uint64_t> next;
        for (size_t i = 0; i + 1 < level.size(); i += 2) {
            const uint64_t op = world.addOperator(VoxelBlendMode::Union);
            world.setSlot(op, 0, level[i]);
            world.setSlot(op, 1, level[i + 1]);
            next.push_back(op);
        }
        level = next;
    }

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    ASSERT_FALSE(build.overflowed);
    EXPECT_EQ(build.leafCount(), 16u);
    EXPECT_LE(build.program.header.maxStackDepth, kCsgMaxStack);
    EXPECT_GE(build.program.header.maxStackDepth, 5u) << "16 balanced leaves need ceil(log2)+1";
}

TEST(CsgLayerStack, IntersectingLayerClearsPagesOutsideItsBoundsUnlessMuted) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Union, world.addSphere(10, {}), 0);
    auto mask = world.addLayer(VoxelBlendMode::Intersect, world.addSphere(10, {50,0,0}), 1);
    CsgTree tree;
    world.rebuild(tree);
    EXPECT_TRUE(compileCsgProgram(tree, boxAt({}, 16)).isBaseOnly);
    world.nodeOf(mask).enabled = false;
    world.rebuild(tree);
    EXPECT_FALSE(compileCsgProgram(tree, boxAt({}, 16)).isBaseOnly);
}

TEST(CsgLayerStack, ASingleSphereCompilesToExactlyOnePush) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Union, world.addSphere(4.0f, kHere));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    const std::vector<uint32_t> ops = opcodes(build);

    ASSERT_EQ(ops.size(), 1u);
    EXPECT_EQ(ops[0] & 0xFFu, CSG_OP_PUSH_SPHERE);
    EXPECT_EQ(binaryOpCount(build), 0u);
    EXPECT_FALSE(build.isBaseOnly);
}

TEST(CsgLayerStack, AShapeInEmptyAirStillCompiles) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Union, world.addSphere(4.0f, { 500.0f, 300.0f, 500.0f }));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build =
        compileCsgProgram(tree, boxAt({ 500.0f, 300.0f, 500.0f }, 16.0f));

    EXPECT_FALSE(build.isBaseOnly) << "a shape in open air must still produce a program";
    EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
    EXPECT_EQ(build.leafCount(), 1u);
}

TEST(CsgLayerStack, TheCanvasCompilesToAHeightfieldPushRatherThanALeaf) {
    TreeFixture world;
    world.addCanvas();

    CsgTreeContext context;
    context.bandMetres = 0.5f;
    context.canvasBounds.min = { -1000.0f, -100.0f, -1000.0f };
    context.canvasBounds.max = {  1000.0f,  100.0f,  1000.0f };

    CsgTree tree;
    tree.rebuild(world.registry, context);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_CANVAS));

    EXPECT_EQ(build.leafCount(), 0u);
    EXPECT_TRUE((build.program.header.flags & kCsgFlagReadsCanvas) != 0)
        << "the launch has to know it needs the heightfield texture bound";
}

TEST(CsgLayerStack, TheSubstrateSortsBeneathEveryProceduralLayer) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Subtract, world.addSphere(4.0f, kHere), INT32_MIN);
    const uint64_t canvas = world.addCanvas();

    CsgTreeContext context;
    context.bandMetres = 0.5f;
    context.canvasBounds.min = { -1000.0f, -100.0f, -1000.0f };
    context.canvasBounds.max = {  1000.0f,  100.0f,  1000.0f };

    CsgTree tree;
    tree.rebuild(world.registry, context);

    ASSERT_GE(tree.layerStack().size(), 2u);
    EXPECT_EQ(tree.layerStack().front(), canvas);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_CANVAS));
    EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
    EXPECT_TRUE(containsOp(build, CSG_OP_SUBTRACT));
}

TEST(CsgLayerStack, ACarveLayerWithNothingBeneathItCompilesToNothing) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Subtract, world.addSphere(4.0f, kHere));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_TRUE(build.isBaseOnly);
    EXPECT_FALSE(containsOp(build, CSG_OP_PUSH_SPHERE));
}

TEST(CsgLayerStack, SeededCutterSurvivesCullingAllAdditiveLayers) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Union, world.addSphere(3, {100,0,0}), -1);
    const auto cutter = world.addLayer(VoxelBlendMode::Subtract, world.addSphere(4, {}));
    CsgTree tree;
    world.rebuild(tree);
    const auto query = boxAt({}, 8);
    const auto build = compileCsgProgram(tree, query, 0, true);
    EXPECT_FALSE(build.isBaseOnly);
    EXPECT_FALSE(build.isEmpty);
    EXPECT_EQ(opcodes(build), (std::vector<uint32_t>{
        CSG_OP_PUSH_DENSITY, CSG_OP_PUSH_SPHERE, CSG_OP_SUBTRACT}));
    EXPECT_NE(build.program.header.flags & kCsgFlagReadsDensity, 0u);
    EXPECT_EQ(build.leafCount(), 1u);
    EXPECT_FLOAT_EQ(build.program.leaves[0].lipschitz, 1.0f);
    EXPECT_TRUE(tree.mayAffect(query));
    EXPECT_FALSE(tree.mayAffect(boxAt({-100,0,0}, 8)));
    EXPECT_TRUE(compileCsgProgram(tree, boxAt({-100,0,0}, 8), 0, true).isBaseOnly);
    // Standalone object export still returns the operand, without consuming terrain.
    EXPECT_EQ(opcodes(compileCsgProgram(tree, query, cutter)),
              (std::vector<uint32_t>{CSG_OP_PUSH_SPHERE}));
}

TEST(CsgLayerStack, SeededStackConsumesTerrainOnceOutsideNestedOperations) {
    TreeFixture world;
    const auto group = world.addOperator(VoxelBlendMode::Subtract);
    world.setSlot(group, 0, world.addBox({8,8,8}, {}));
    world.setSlot(group, 1, world.addSphere(2, {}));
    world.addLayer(VoxelBlendMode::SmoothSubtract, group, -1, 0.75f);
    world.addLayer(VoxelBlendMode::Union, world.addCylinder(2, 8, {}));
    CsgTree tree;
    world.rebuild(tree);
    const auto build = compileCsgProgram(tree, boxAt({}, 8), 0, true);
    EXPECT_EQ(opcodes(build), (std::vector<uint32_t>{
        CSG_OP_PUSH_DENSITY, CSG_OP_PUSH_BOX, CSG_OP_PUSH_SPHERE, CSG_OP_SUBTRACT,
        CSG_OP_SMOOTH_SUBTRACT, CSG_OP_PUSH_CYLINDER, CSG_OP_UNION}));
    EXPECT_FLOAT_EQ(build.program.kTable[4], 0.75f);
    EXPECT_EQ(build.program.header.maxStackDepth, 3);
}

TEST(CsgLayerStack, SeededIntersectionWritesAirOutsideActiveMask) {
    TreeFixture world;
    const auto mask = world.addLayer(VoxelBlendMode::Intersect, world.addSphere(4, {100,0,0}));
    CsgTree tree;
    world.rebuild(tree);
    const auto query = boxAt({}, 8);
    EXPECT_EQ(opcodes(compileCsgProgram(tree, query, 0, true)),
              (std::vector<uint32_t>{CSG_OP_PUSH_EMPTY}));
    const auto signature = tree.stackMaskSignature();
    EXPECT_NE(signature, 0u);
    EXPECT_TRUE(tree.mayAffect(query));
    world.registry.get<core::transform>(world.entityOf(mask)).position.y = 10;
    world.rebuild(tree);
    EXPECT_EQ(tree.stackMaskSignature(), signature);
    EXPECT_FALSE(boundsOverlap(tree.dirtyWorldBox(), query));
    world.registry.get<core::ProceduralLayerComponent>(world.entityOf(mask)).layerOrder = 5;
    world.rebuild(tree);
    EXPECT_NE(tree.stackMaskSignature(), signature);
    world.nodeOf(mask).enabled = false;
    world.rebuild(tree);
    EXPECT_EQ(tree.stackMaskSignature(), 0u);
    EXPECT_FALSE(tree.mayAffect(query));
    EXPECT_TRUE(compileCsgProgram(tree, query, 0, true).isBaseOnly);
}

TEST(CsgLayerStack, LayersCompositeInAuthoredOrder) {
    TreeFixture world;

    world.addLayer(VoxelBlendMode::Subtract, world.addSphere(2.0f, kHere),  10);
    world.addLayer(VoxelBlendMode::Union,    world.addSphere(8.0f, kHere),  -5);

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    const std::vector<uint32_t> ops = opcodes(build);

    EXPECT_EQ(binaryOpCount(build), 1u);
    EXPECT_TRUE(containsOp(build, CSG_OP_SUBTRACT));
    EXPECT_EQ(build.leafCount(), 2u);

    ASSERT_FALSE(ops.empty());
    EXPECT_EQ(ops.back() & 0xFFu, CSG_OP_SUBTRACT);
}

TEST(CsgLayerStack, ABareOperatorRootJoinsByUnionRatherThanByItsOwnOperator) {
    TreeFixture world;
    const uint64_t root = world.addOperator(VoxelBlendMode::Subtract);
    world.setSlot(root, 0, world.addSphere(6.0f, kHere));
    world.setSlot(root, 1, world.addSphere(2.0f, kHere));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_FALSE(build.isBaseOnly) << "an unwrapped root must not be dropped";
    EXPECT_EQ(build.leafCount(), 2u);
    EXPECT_EQ(binaryOpCount(build), 1u) << "its own Subtract, and no stack join";
}

TEST(CsgLayerStack, ALayerInAnOperatorSlotContributesItsContent) {
    TreeFixture world;
    const uint64_t inner = world.addLayer(VoxelBlendMode::Subtract, world.addSphere(3.0f, kHere));

    const uint64_t root = world.addOperator(VoxelBlendMode::Union);
    world.setSlot(root, 0, world.addSphere(6.0f, kHere));
    world.setSlot(root, 1, inner);

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_EQ(build.leafCount(), 2u);
    EXPECT_TRUE(containsOp(build, CSG_OP_UNION));
    EXPECT_FALSE(containsOp(build, CSG_OP_SUBTRACT))
        << "the layer's own blend mode is a stack join, not an operator inside the tree";
}

// --------------------------------------------------------------------------------------
// Page splitting.
//
// A query box that will not fit one program used to be reported as `isBaseOnly`, and every
// caller read that as "this box is empty". A coarse cascade's box is 2^lod times as wide as
// a chunk's, so it captures 2^lod times as many primitives: on a field of them the far
// field overflowed, was filed as air, and LOD4 upward vanished from the world. These are
// the laws that make a split a correct substitute for the one program.
// --------------------------------------------------------------------------------------
namespace {
    struct SphereField {
        uint64_t              root = 0;
        std::vector<uint64_t> spheres;
    };

    // Overlapping spheres unioned into a balanced tree: the shape that overflows a coarse
    // box while every one of its chunks still compiles in one program.
    SphereField sphereField(TreeFixture& world, int32_t perAxis, float spacing, float radius) {
        SphereField field;

        for (int32_t x = 0; x < perAxis; ++x) {
            for (int32_t z = 0; z < perAxis; ++z) {
                field.spheres.push_back(world.addSphere(radius,
                    { (float)x * spacing, 0.0f, (float)z * spacing }));
            }
        }

        std::vector<uint64_t> level = field.spheres;
        while (level.size() > 1) {
            std::vector<uint64_t> next;
            for (size_t i = 0; i < level.size(); i += 2) {
                if (i + 1 >= level.size()) { next.push_back(level[i]); continue; }
                const uint64_t op = world.addOperator(VoxelBlendMode::Union);
                world.setSlot(op, 0, level[i]);
                world.setSlot(op, 1, level[i + 1]);
                next.push_back(op);
            }
            level = next;
        }

        field.root = level.front();
        return field;
    }

    CsgPageQuery pageOver(float originX, float originZ, float step, uint32_t dim) {
        CsgPageQuery page;
        page.originWorld[0] = originX;
        page.originWorld[1] = -0.5f * step * (float)dim;
        page.originWorld[2] = originZ;
        page.voxelStep = step;
        page.dim       = dim;
        return page;
    }
}

TEST(CsgPageSplit, AnOverflowingPageIsSplitRatherThanDropped) {
    TreeFixture world;
    sphereField(world, 8, 30.0f, 40.0f);

    CsgTree tree;
    world.rebuild(tree);

    const CsgPageQuery page = pageOver(0.0f, 0.0f, 8.0f, 32u);

    // The undivided box is exactly the thing that used to be thrown away.
    const CsgProgramBuild whole =
        compileCsgProgram(tree, boxAt({ 128.0f, 0.0f, 128.0f }, 136.0f));
    ASSERT_TRUE(whole.overflowed) << "the fixture must actually overflow, or this proves nothing";
    ASSERT_TRUE(whole.isBaseOnly) << "overflow still reports base-only -- that is why it was "
                                     "read as empty";

    std::vector<CsgProgramPiece> pieces;
    const uint32_t count = compileCsgPageProgram(tree, page, 0, 64u, pieces);

    EXPECT_GT(count, 1u) << "a box too full for one program must come back as several";
    EXPECT_EQ(count, pieces.size());

    for (const CsgProgramPiece& piece : pieces) {
        EXPECT_LE(piece.program.header.leafCount, kCsgMaxLeaves);
        EXPECT_LE(piece.program.header.opCount, kCsgMaxOps);
        EXPECT_LE(piece.program.header.maxStackDepth, kCsgMaxStack);
        EXPECT_GT(piece.program.header.opCount, 0u) << "an emitted piece must be runnable";
        EXPECT_FALSE(piece.truncated) << "this fixture is well within the split's reach";
    }
}

TEST(CsgPageSplit, EveryCutPieceReadsItsOwnDensity) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Subtract, sphereField(world, 8, 30, 40).root);
    CsgTree tree;
    world.rebuild(tree);
    std::vector<CsgProgramPiece> pieces;
    ASSERT_GT(compileCsgPageProgram(tree, pageOver(0, 0, 8, 32), 0, 64, pieces, true), 1u);
    for (const auto& piece : pieces) {
        ASSERT_FALSE(piece.truncated);
        ASSERT_GT(piece.program.header.opCount, 1u);
        EXPECT_EQ(piece.program.ops[0] & 255u, CSG_OP_PUSH_DENSITY);
        EXPECT_EQ(piece.program.ops[piece.program.header.opCount-1] & 255u, CSG_OP_SUBTRACT);
    }
}

TEST(CsgPageSplit, ThePiecesNeverWriteTheSameVoxelTwice) {
    TreeFixture world;
    sphereField(world, 8, 30.0f, 40.0f);

    CsgTree tree;
    world.rebuild(tree);

    constexpr uint32_t kDim = 32u;
    const CsgPageQuery page = pageOver(0.0f, 0.0f, 8.0f, kDim);

    std::vector<CsgProgramPiece> pieces;
    ASSERT_GT(compileCsgPageProgram(tree, page, 0, 64u, pieces), 1u);

    // Two pieces over one voxel would each know a different subset of the tree, and
    // whichever launched last would win -- the page would depend on launch order.
    std::vector<uint32_t> writes((size_t)kDim * kDim * kDim, 0u);

    for (const CsgProgramPiece& piece : pieces) {
        for (uint32_t axis = 0; axis < 3; ++axis) {
            ASSERT_LT(piece.max[axis], kDim);
            ASSERT_LE(piece.min[axis], piece.max[axis]);
        }

        for (uint32_t y = piece.min[1]; y <= piece.max[1]; ++y) {
            for (uint32_t z = piece.min[2]; z <= piece.max[2]; ++z) {
                for (uint32_t x = piece.min[0]; x <= piece.max[0]; ++x) {
                    ++writes[(size_t)y * kDim * kDim + (size_t)z * kDim + x];
                }
            }
        }
    }

    // A piece whose own box is genuinely base-only is dropped, so a voxel may be written
    // zero times -- that is air, and the page is cleared before the fill. Twice is the
    // failure.
    for (const uint32_t n : writes) EXPECT_LE(n, 1u);
}

TEST(CsgPageSplit, EveryPieceCarriesThePrimitivesItsOwnBoxTouches) {
    TreeFixture world;
    const SphereField field = sphereField(world, 8, 30.0f, 40.0f);

    CsgTree tree;
    world.rebuild(tree);

    constexpr uint32_t kDim  = 32u;
    constexpr float    kStep = 8.0f;
    const CsgPageQuery page  = pageOver(0.0f, 0.0f, kStep, kDim);

    std::vector<CsgProgramPiece> pieces;
    ASSERT_GT(compileCsgPageProgram(tree, page, 0, 64u, pieces), 1u);

    // The property that makes a split a substitute for the whole: the piece that owns a
    // voxel knows about every primitive whose influence reaches it. Checked against the
    // tree, not against the undivided program -- the undivided program is the thing that
    // does not exist here.
    uint32_t checked = 0;

    for (const CsgProgramPiece& piece : pieces) {
        const float wx = page.originWorld[0] + (float)piece.min[0] * kStep;
        const float wy = page.originWorld[1] + (float)piece.min[1] * kStep;
        const float wz = page.originWorld[2] + (float)piece.min[2] * kStep;

        uint32_t reaching = 0;
        for (const uint64_t uuid : field.spheres) {
            const WorldBounds influence = tree.influenceBounds(uuid);
            if (influence.isEmpty()) continue;
            if (wx < influence.min.x || wx > influence.max.x) continue;
            if (wy < influence.min.y || wy > influence.max.y) continue;
            if (wz < influence.min.z || wz > influence.max.z) continue;
            ++reaching;
        }

        EXPECT_GE(piece.program.header.leafCount, reaching)
            << "a piece dropped a primitive that reaches its own corner voxel";
        ++checked;
    }

    EXPECT_GT(checked, 0u);
}

TEST(CsgPageSplit, APageNothingReachesProducesNoPieces) {
    TreeFixture world;
    world.addSphere(4.0f, kHere);

    CsgTree tree;
    world.rebuild(tree);

    std::vector<CsgProgramPiece> pieces;
    EXPECT_EQ(compileCsgPageProgram(tree, pageOver(10000.0f, 10000.0f, 8.0f, 32u), 0, 64u, pieces),
              0u);
    EXPECT_TRUE(pieces.empty());
}

TEST(CsgPageSplit, APageThatFitsComesBackWhole) {
    TreeFixture world;
    world.addSphere(60.0f, { 128.0f, 0.0f, 128.0f });

    CsgTree tree;
    world.rebuild(tree);

    std::vector<CsgProgramPiece> pieces;
    ASSERT_EQ(compileCsgPageProgram(tree, pageOver(0.0f, 0.0f, 8.0f, 32u), 0, 64u, pieces), 1u);

    for (uint32_t axis = 0; axis < 3; ++axis) {
        EXPECT_EQ(pieces[0].min[axis], 0u);
        EXPECT_EQ(pieces[0].max[axis], 31u);
    }
}
