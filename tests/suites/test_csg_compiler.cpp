/**
 * @file test_csg_compiler.cpp
 * @brief The per-chunk prune, the simplification lattice, and the bytecode.
 *
 * Device-free: the compiler is CPU-side by design, and the bytecode is
 * INSPECTED here rather than run. That split is deliberate -- it means a
 * pruning bug is caught as a wrong opcode sequence rather than as a wrong
 * picture, which is the difference between a failing assertion and an argument
 * about a screenshot.
 *
 * The matrix that matters is the lattice:
 *
 *                  A = EMPTY   B = EMPTY   B outside the chunk
 *   Union          -> B        -> A        -> A
 *   SmoothUnion    -> B        -> A        -> A
 *   Subtract       -> EMPTY    -> A        -> A
 *   SmoothSubtract -> EMPTY    -> A        -> A
 *   Intersect      -> EMPTY    -> EMPTY    -> EMPTY
 *
 * Every cell has a case below. The Intersect row is the one that gets
 * pattern-matched into the shape of the other four, and the result is a world
 * that is solid everywhere the intersection is not -- which reads as "the CSG
 * deleted itself" rather than as a pruning bug.
 */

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

    /// A procedural layer wrapping `content`. The only thing in the world with
    /// a blend mode.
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

    /// The base substrate: the terrain canvas, as a node.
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

/// A query box about the origin -- "the chunk the camera is in".
WorldBounds boxAt(const XMFLOAT3& centre, float halfSize) {
    WorldBounds bounds;
    bounds.min = { centre.x - halfSize, centre.y - halfSize, centre.z - halfSize };
    bounds.max = { centre.x + halfSize, centre.y + halfSize, centre.z + halfSize };
    return bounds;
}

/// Opcodes only, with the operand index stripped -- what the expression IS,
/// independent of which slot a leaf landed in.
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

/// How many binary operators the program contains.
///
/// PRESENCE IS THE WRONG TEST FOR A FOLD, and this helper exists to say why:
/// every non-trivial program ends with the ROOT JOIN -- the operator folding the
/// surviving roots onto the base field -- so a Union opcode is in the bytecode
/// even when the authored Union folded away entirely. What separates "folded"
/// from "emitted" is the COUNT: one binary means the root join alone.
uint32_t binaryOpCount(const CsgProgramBuild& build) {
    uint32_t count = 0;
    for (const uint32_t op : opcodes(build)) {
        if (op >= CSG_OP_BINARY_BASE) ++count;
    }
    return count;
}

} // namespace

// ============================================================================
// THE PRUNE
// ============================================================================
TEST(CsgCompiler, AnEmptyTreeCompilesToBaseOnly) {
    TreeFixture world;
    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_TRUE(build.isBaseOnly);
    EXPECT_EQ(build.program.header.opCount, 0u);
}

// The case that pays for the whole per-chunk compile: open terrain far from
// every modifier. Nothing has to be launched at all, because the density
// already there is exactly what the program would write.
TEST(CsgCompiler, AChunkFarFromEverythingNeedsNoProgram) {
    TreeFixture world;
    world.addSphere(4.0f, { 0.0f, 0.0f, 0.0f });

    CsgTree tree;
    world.rebuild(tree);

    // NOT `near` and `far`: <windows.h> still defines both as empty macros, a
    // leftover of 16-bit segmented addressing, and the error it produces names
    // the type rather than the identifier.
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

// FULL SIZES BECOME HALVES EXACTLY ONCE, and this is where that is pinned. A
// second `* 0.5f` anywhere on the path would produce a box a quarter of its
// authored size, which is the kind of error that gets "fixed" by doubling the
// authored value until something else breaks.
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

// Past half the smallest extent, sdBox(p, half - r) takes a negative half-extent
// and the box turns inside out -- solid everywhere except where it should be.
TEST(CsgCompiler, CornerRadiusIsClampedToHalfTheSmallestExtent) {
    TreeFixture world;
    const uint64_t box = world.addBox({ 10.0f, 10.0f, 2.0f }, { 0.0f, 0.0f, 0.0f });

    world.registry.get<core::VoxelBoxComponent>(world.entityOf(box)).cornerRadius = 50.0f;

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 32.0f));
    ASSERT_EQ(build.leafCount(), 1u);

    // Half-extents are (5, 5, 1), so the smallest is 1.
    EXPECT_FLOAT_EQ(build.program.leaves[0].cornerRadius, 1.0f);
}

// ============================================================================
// THE LATTICE
// ============================================================================
namespace {

/// Builds `op(A, B)` where A and B are spheres at the given positions, then
/// compiles against a chunk at the origin. A radius of 0 means "no operand".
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

} // namespace

TEST(CsgCompilerLattice, UnionWithAnEmptyOperandFoldsToTheOther) {
    for (const VoxelBlendMode op : { VoxelBlendMode::Union, VoxelBlendMode::SmoothUnion }) {
        {   // A missing -> B
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 0.0f, kHere, 4.0f, kHere);
            EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
            EXPECT_EQ(binaryOpCount(build), 0u)
                << "a one-armed union folds to its surviving operand, and there is no "
                   "root join left for it to be folded onto";
            EXPECT_EQ(build.leafCount(), 1u);
        }
        {   // B missing -> A
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 4.0f, kHere, 0.0f, kHere);
            EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
            EXPECT_EQ(binaryOpCount(build), 0u);
            EXPECT_EQ(build.leafCount(), 1u);
        }
        {   // B out of range -> A
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 4.0f, kHere, 4.0f, kFar);
            EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
            EXPECT_EQ(binaryOpCount(build), 0u);
            EXPECT_EQ(build.leafCount(), 1u) << "the out-of-range operand was compiled in anyway";
        }
    }
}

// The asymmetry, expressed as control flow. Operand A disappearing kills the
// node; operand B disappearing leaves A untouched -- because d = max(dA, -dB)
// is pointwise >= dA, so nothing about B can make the result exist where A
// does not.
TEST(CsgCompilerLattice, SubtractIsAsymmetric) {
    for (const VoxelBlendMode op : { VoxelBlendMode::Subtract, VoxelBlendMode::SmoothSubtract }) {
        {   // A missing -> EMPTY. Carving out of nothing leaves nothing.
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 0.0f, kHere, 4.0f, kHere);
            EXPECT_TRUE(build.isBaseOnly)
                << "a subtract with no minuend should vanish -- there is no base for it "
                   "to carve, and carving out of nothing leaves nothing";
        }
        {   // B missing -> A
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 4.0f, kHere, 0.0f, kHere);
            EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
            EXPECT_FALSE(containsOp(build, csgBinaryOpcode(op)))
                << "the subtract itself should have folded away";
            EXPECT_EQ(binaryOpCount(build), 0u)
                << "nothing should remain but the minuend itself";
        }
        {   // B carving somewhere else -> A, undisturbed
            TreeFixture world; CsgTree tree;
            const auto build = compileBinary(world, tree, op, 4.0f, kHere, 4.0f, kFar);
            EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
            EXPECT_FALSE(containsOp(build, csgBinaryOpcode(op)));
            EXPECT_EQ(build.leafCount(), 1u) << "the distant carver was compiled in anyway";
        }
    }
}

// R3. This is the row that gets pattern-matched into the shape of the other
// four. Folding a missed Intersect to its surviving operand produces a world
// that is solid everywhere the intersection is not.
TEST(CsgCompilerLattice, IntersectFoldsToEmptyRatherThanToTheSurvivingOperand) {
    {   // A missing
        TreeFixture world; CsgTree tree;
        const auto build = compileBinary(world, tree, VoxelBlendMode::Intersect,
                                         0.0f, kHere, 4.0f, kHere);
        EXPECT_TRUE(build.isBaseOnly);
        EXPECT_FALSE(containsOp(build, CSG_OP_PUSH_SPHERE));
    }
    {   // B missing
        TreeFixture world; CsgTree tree;
        const auto build = compileBinary(world, tree, VoxelBlendMode::Intersect,
                                         4.0f, kHere, 0.0f, kHere);
        EXPECT_TRUE(build.isBaseOnly);
        EXPECT_FALSE(containsOp(build, CSG_OP_PUSH_SPHERE));
    }
    {   // B outside this chunk -- the case a bounds-only cull gets wrong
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

// ============================================================================
// THE BYTECODE
// ============================================================================
TEST(CsgCompilerBytecode, PostfixPutsOperandsBeforeTheirOperator) {
    TreeFixture world;
    const uint64_t root = world.addOperator(VoxelBlendMode::Subtract);
    world.setSlot(root, 0, world.addSphere(6.0f, kHere));
    world.setSlot(root, 1, world.addSphere(2.0f, kHere));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    const std::vector<uint32_t> ops = opcodes(build);

    // TWO pushes and ONE binary. The tree is a single Subtract of two spheres,
    // and that is the whole program -- there is no base push and no root join
    // onto one, because the expression is absolute.
    ASSERT_EQ(ops.size(), 3u);
    EXPECT_EQ(binaryOpCount(build), 1u);
    EXPECT_TRUE(containsOp(build, CSG_OP_SUBTRACT));

    // What must hold is the invariant the interpreter's stack rests on:
    // every prefix of the program leaves enough operands for the next operator,
    // and the whole program leaves exactly one value. That is the strongest
    // statement of "postfix", and it catches an emitter that reordered an
    // operator ahead of its operands, which the index check never would.
    int stack = 0;
    for (const uint32_t op : ops) {
        if (op >= CSG_OP_BINARY_BASE) {
            ASSERT_GE(stack, 2) << "a binary operator ran with fewer than two operands";
            stack -= 1;   // pops two, pushes one
        } else {
            stack += 1;
        }
    }
    EXPECT_EQ(stack, 1) << "a well-formed postfix program must leave exactly one value";
}

// A LEFT-DEEP chain of any length needs a stack of two, which is the whole
// reason the accumulator form exists -- and every migrated scene is left-deep.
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

TEST(CsgCompilerBytecode, ABalancedTreeNeedsTheGeneralStackMachine) {
    TreeFixture world;

    // Four leaves under two operators under one: Union(Union(a,b), Union(c,d)).
    // Ershov: leaves are 1, the inner unions are 2, the root is 3.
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

        // The operand index in the word must select the slot the k was written
        // into -- an off-by-one here gives every smooth blend somebody else's
        // fillet width.
        const uint32_t index = (build.program.ops[i] >> 8) & 0xFFFFu;
        ASSERT_LT(index, kCsgMaxOps);
        EXPECT_FLOAT_EQ(build.program.kTable[index], 2.5f);
        found = true;
    }
    EXPECT_TRUE(found);
}

TEST(CsgCompilerBytecode, HardOperatorsCarryNoK) {
    TreeFixture world;
    const uint64_t root = world.addOperator(VoxelBlendMode::Union, 9.0f);  // k set, mode hard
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

    // The parent's frame is offset, so the leaf's WORLD position is (12, 0, 0)
    // even though its authored transform says (2, 0, 0).
    world.registry.get<core::transform>(world.entityOf(parent)).position = { 10.0f, 0.0f, 0.0f };

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 12.0f, 0, 0 }, 16.0f));
    ASSERT_EQ(build.leafCount(), 1u);

    const CsgLeaf& compiled = build.program.leaves[0];

    // The world->local affine has to undo the WHOLE chain: world (12,0,0) is the
    // shape's own origin. A leaf carrying only its authored local transform
    // would put the sphere at (2,0,0) and the bounds at (12,0,0), which is a
    // shape that is invisible in the chunk that claims to contain it.
    const float lx = compiled.worldToLocal[0] * 12.0f + compiled.worldToLocal[3];
    EXPECT_NEAR(lx, 0.0f, 1e-3f);

    EXPECT_LE(compiled.boxMin[0], 8.0f);
    EXPECT_GE(compiled.boxMax[0], 16.0f);
}

// Neighbouring chunks in open terrain compile to identical programs. The hash
// is what collapses the upload to the number of DISTINCT programs and lets the
// dispatcher group chunks into one launch each.
TEST(CsgCompilerBytecode, IdenticalProgramsHashIdentically) {
    TreeFixture world;
    world.addSphere(40.0f, { 0.0f, 0.0f, 0.0f });

    CsgTree tree;
    world.rebuild(tree);

    // Two different chunks, both entirely inside the sphere's influence box, so
    // both compile to the same one-leaf program.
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

    // The leaf table is last, so programBytes has to reach past its final entry
    // -- otherwise the kernel's shared-memory copy stops short of a leaf the
    // opcodes still reference.
    const uint32_t lastLeafEnd = static_cast<uint32_t>(offsetof(CsgProgram, leaves))
                               + build.leafCount() * static_cast<uint32_t>(sizeof(CsgLeaf));
    EXPECT_GE(build.program.header.programBytes, lastLeafEnd);
}

// ============================================================================
// SAFETY
// ============================================================================
TEST(CsgCompiler, OverflowingTheLeafTableIsRefusedRatherThanTruncated) {
    TreeFixture world;

    // WIDE, not deep. A left-deep chain of 36 leaves is 36 levels tall, and
    // CsgTree drops everything past kMaxCsgDepth (32) before the compiler ever
    // sees it -- so the chain would exercise the DEPTH cap and never reach the
    // leaf table. A balanced tree of 64 leaves is 6 levels tall and isolates the
    // capacity this test is about.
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

    // Conservative failure: the chunk keeps its base field rather than running a
    // truncated program, which would write a shape that is authored but not the
    // authored one.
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

    // A perfectly balanced tree of 16 leaves: Ershov number 5, comfortably
    // inside the 8-slot stack but well past the accumulator form.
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

// ============================================================================
// THE LAYER STACK, AND THE ABSENCE OF AN IMPLICIT BASE
//
// The property every case below is circling: a program is the WHOLE density,
// not a modification of what a chunk already held. That is what makes a shape
// in empty air evaluable at all, and it is exactly what the old
// CSG_OP_PUSH_BASE made impossible.
// ============================================================================
TEST(CsgLayerStack, ASingleSphereCompilesToExactlyOnePush) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Union, world.addSphere(4.0f, kHere));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    const std::vector<uint32_t> ops = opcodes(build);

    // "Push Sphere". Nothing else -- no base, no join, no operator.
    ASSERT_EQ(ops.size(), 1u);
    EXPECT_EQ(ops[0] & 0xFFu, CSG_OP_PUSH_SPHERE);
    EXPECT_EQ(binaryOpCount(build), 0u);
    EXPECT_FALSE(build.isBaseOnly);
}

// The clipping bug, stated as a compiler property. A chunk of open air far from
// any terrain must still compile a real program for a shape that reaches it:
// the decision comes from the shape's influence box and owes nothing to whether
// the chunk has ever held density.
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

    // No leaf record: the canvas is world-spanning and has neither a transform
    // nor an influence box, so it does not spend one of the 32 leaf slots.
    EXPECT_EQ(build.leafCount(), 0u);
    EXPECT_TRUE((build.program.header.flags & kCsgFlagReadsCanvas) != 0)
        << "the launch has to know it needs the heightfield texture bound";
}

// The substrate is layer zero BY CONSTRUCTION, not by an order field: a
// procedural layer authored at INT32_MIN still composites on top of it.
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

    // ...and the carve therefore has something to carve: the program is
    // Subtract(Canvas, Sphere) rather than a subtract that folded to nothing.
    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_CANVAS));
    EXPECT_TRUE(containsOp(build, CSG_OP_PUSH_SPHERE));
    EXPECT_TRUE(containsOp(build, CSG_OP_SUBTRACT));
}

// A carve layer with nothing beneath it carves air out of air. It has to say
// so, rather than falling through to its own content -- which would turn every
// cave into a solid blob the moment it was the only thing in the chunk.
TEST(CsgLayerStack, ACarveLayerWithNothingBeneathItCompilesToNothing) {
    TreeFixture world;
    world.addLayer(VoxelBlendMode::Subtract, world.addSphere(4.0f, kHere));

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));

    EXPECT_TRUE(build.isBaseOnly);
    EXPECT_FALSE(containsOp(build, CSG_OP_PUSH_SPHERE));
}

TEST(CsgLayerStack, LayersCompositeInAuthoredOrder) {
    TreeFixture world;

    // Authored out of order, so the sort has to do real work.
    world.addLayer(VoxelBlendMode::Subtract, world.addSphere(2.0f, kHere), /*order*/ 10);
    world.addLayer(VoxelBlendMode::Union,    world.addSphere(8.0f, kHere), /*order*/ -5);

    CsgTree tree;
    world.rebuild(tree);

    const CsgProgramBuild build = compileCsgProgram(tree, boxAt({ 0, 0, 0 }, 16.0f));
    const std::vector<uint32_t> ops = opcodes(build);

    // Union seeds, Subtract carves it: exactly one binary, and it is the carve.
    EXPECT_EQ(binaryOpCount(build), 1u);
    EXPECT_TRUE(containsOp(build, CSG_OP_SUBTRACT));
    EXPECT_EQ(build.leafCount(), 2u);

    // ...and the carve is LAST, which is the whole of what ordering means here.
    ASSERT_FALSE(ops.empty());
    EXPECT_EQ(ops.back() & 0xFFu, CSG_OP_SUBTRACT);
}

// An AST node carries no blend mode, so a bare root -- one somebody dragged out
// of a slot, or a scene from before layers existed -- is joined by Union. The
// trap is reading an operator's OWN op as its stack join: a root Subtract would
// then be treated as a carve layer, and the whole tree would vanish.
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

// A layer met from INSIDE the tree -- dropped into an operator's slot -- is a
// pass-through. Its blend mode describes how it meets the stack, and there is
// no stack down there.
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
