#include <gtest/gtest.h>

#include "compute/svo/csgSpatialIndex.h"
#include "compute/svo/proceduralPrimitive.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

// ============================================================================
// Device-free, and the property under test is CONSERVATISM rather than speed.
//
// VistaRenderManager takes a false "empty" from this index as permission to stop
// descending and never asks for the volume again -- the hole does not heal. So every
// test here that matters is of the form "wherever the index says nothing is, prove
// nothing is", never "the index is tight".
// ============================================================================

using compute::svo::CsgSpatialIndex;
using compute::svo::CsgTree;
using compute::svo::CsgTreeContext;
using compute::svo::SdfInterval;
using compute::svo::SpherePrimitive;
using compute::svo::RockPrimitive;
using compute::svo::SvoWorldConfig;
using compute::svo::WorldBounds;
using compute::svo::boundsOverlap;
using compute::svo::coarseGridFor;
using compute::svo::coarseGroupOf;
using core::VoxelBlendMode;

using namespace DirectX;

namespace {

// The same shape of fixture test_csg_tree.cpp uses: a registry the tree is rebuilt from.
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

    uint64_t addRock(float radius, float ridge, const XMFLOAT3& position) {
        const entt::entity entity = create();
        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Rock });

        core::VoxelRockComponent rock;
        rock.radius         = radius;
        rock.ridgeAmplitude = ridge;
        registry.emplace<core::VoxelRockComponent>(entity, rock);

        registry.get<core::transform>(entity).position = position;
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

// A small world so an exhaustive sweep over every chunk is cheap. 8x8x8 macro chunks of
// 32 voxels each, one metre per voxel -- so a chunk is 32 m and the world is 256 m.
SvoWorldConfig testWorld() {
    SvoWorldConfig config{};
    config.worldMin = { 0.0f, 0.0f, 0.0f };
    config.worldMax = { 256.0f, 256.0f, 256.0f };
    config.gridX = 8; config.gridY = 8; config.gridZ = 8;
    return config;
}

WorldBounds chunkBounds(const SvoWorldConfig& world, uint32_t macroIdx) {
    const float span = world.getVoxelSizeX() * 32.0f;

    const uint32_t cx = macroIdx % world.gridX;
    const uint32_t cz = (macroIdx / world.gridX) % world.gridZ;
    const uint32_t cy = macroIdx / (world.gridX * world.gridZ);

    WorldBounds box;
    box.min = { world.worldMin.x + cx * span,
                world.worldMin.y + cy * span,
                world.worldMin.z + cz * span };
    box.max = { box.min.x + span, box.min.y + span, box.min.z + span };
    return box;
}

}

// A chunk the index calls empty must not be reachable by ANY leaf of the tree. This is
// the property the whole design rests on; everything else here is a corollary.
TEST(CsgSpatialIndexTest, AChunkTheIndexCallsEmptyIsNotReachedByAnyPrimitive) {
    TreeFixture fixture;

    const uint64_t a = fixture.addSphere(20.0f, XMFLOAT3{ 40.0f, 40.0f, 40.0f });
    const uint64_t b = fixture.addSphere(15.0f, XMFLOAT3{ 200.0f, 96.0f, 60.0f });
    const uint64_t root = fixture.addOperator(VoxelBlendMode::Union);
    fixture.setSlot(root, 0, a);
    fixture.setSlot(root, 1, b);

    CsgTree tree;
    fixture.rebuild(tree, 2.0f);

    const SvoWorldConfig world = testWorld();

    CsgSpatialIndex index;
    index.build(tree, world, {}, 0);

    const WorldBounds solidA = tree.solidBounds(a);
    const WorldBounds solidB = tree.solidBounds(b);

    const size_t cells = static_cast<size_t>(world.gridX) * world.gridY * world.gridZ;
    uint32_t empties = 0;

    for (uint32_t macroIdx = 0; macroIdx < cells; ++macroIdx) {
        if (index.mayHoldGeometry(0, macroIdx)) continue;
        ++empties;

        const WorldBounds box = chunkBounds(world, macroIdx);
        EXPECT_FALSE(boundsOverlap(solidA, box))
            << "chunk " << macroIdx << " was called empty but sphere A reaches it";
        EXPECT_FALSE(boundsOverlap(solidB, box))
            << "chunk " << macroIdx << " was called empty but sphere B reaches it";
    }

    // The test is worthless if nothing was culled -- two small spheres in a 512-chunk
    // world must leave most of it empty.
    EXPECT_GT(empties, 400u);
}

// A blend pulls matter outward at every operator between a leaf and the root, so what is
// indexed is the leaf's bounds dilated by the SUM of the joins on its path. Without that,
// the volume the blend actually fills reads as empty and is never asked for.
TEST(CsgSpatialIndexTest, ABlendReachesFurtherThanTheLeafsOwnBounds) {
    const float kBlend = 40.0f;

    TreeFixture fixture;
    const uint64_t a = fixture.addSphere(10.0f, XMFLOAT3{ 100.0f, 128.0f, 128.0f });
    const uint64_t b = fixture.addSphere(10.0f, XMFLOAT3{ 160.0f, 128.0f, 128.0f });
    const uint64_t root = fixture.addOperator(VoxelBlendMode::SmoothUnion, kBlend);
    fixture.setSlot(root, 0, a);
    fixture.setSlot(root, 1, b);

    CsgTree tree;
    fixture.rebuild(tree, 2.0f);

    const SvoWorldConfig world = testWorld();

    CsgSpatialIndex index;
    index.build(tree, world, {}, 0);

    // The midpoint between the two spheres: outside both of them, inside the blend.
    const XMFLOAT3 midpoint{ 130.0f, 128.0f, 128.0f };

    const float span = world.getVoxelSizeX() * 32.0f;
    const uint32_t cx = static_cast<uint32_t>(midpoint.x / span);
    const uint32_t cy = static_cast<uint32_t>(midpoint.y / span);
    const uint32_t cz = static_cast<uint32_t>(midpoint.z / span);
    const uint32_t macroIdx = cy * world.gridX * world.gridZ + cz * world.gridX + cx;

    EXPECT_TRUE(index.mayHoldGeometry(0, macroIdx))
        << "the volume a SmoothUnion fills between its operands read as empty";
}

TEST(CsgSpatialIndexTest, AnalyticalRefinementKeepsASmoothBulgeAcrossAFace) {
    TreeFixture fixture;
    const auto root = fixture.addOperator(VoxelBlendMode::SmoothUnion, 8.0f);
    // Both unblended spheres stop at x=30.5. Even the half-metre band
    // falls short of the page starting at 32, but the join reaches it.
    fixture.setSlot(root, 0, fixture.addSphere(10.0f, {20.5f, 16, 16}));
    fixture.setSlot(root, 1, fixture.addSphere(10.0f, {20.5f, 16, 16}));
    CsgTree tree;
    fixture.rebuild(tree, 0.5f);
    CsgSpatialIndex index;
    index.build(tree, testWorld(), {}, 0);
    EXPECT_TRUE(index.mayHoldGeometry(0, 1));
    EXPECT_FALSE(index.mayHoldGeometry(0, 2));
}

// The coarse cascades are a mip pyramid over LOD0's occupancy. A unit must be occupied
// whenever ANY chunk inside it is -- the direction that, reversed, loses whole groups.
TEST(CsgSpatialIndexTest, ACoarseUnitIsOccupiedWheneverAChunkInsideItIs) {
    TreeFixture fixture;
    fixture.addSphere(12.0f, XMFLOAT3{ 40.0f, 40.0f, 40.0f });

    CsgTree tree;
    fixture.rebuild(tree, 1.0f);

    const SvoWorldConfig world = testWorld();

    CsgSpatialIndex index;
    index.build(tree, world, {}, 0);

    const size_t cells = static_cast<size_t>(world.gridX) * world.gridY * world.gridZ;

    for (uint32_t macroIdx = 0; macroIdx < cells; ++macroIdx) {
        if (!index.mayHoldGeometry(0, macroIdx)) continue;

        const uint32_t cx = macroIdx % world.gridX;
        const uint32_t cz = (macroIdx / world.gridX) % world.gridZ;
        const uint32_t cy = macroIdx / (world.gridX * world.gridZ);

        for (uint32_t lod = 1; lod < 4; ++lod) {
            const auto unit = coarseGroupOf(static_cast<int32_t>(cx), static_cast<int32_t>(cy),
                                            static_cast<int32_t>(cz), lod,
                                            world.gridX, world.gridY, world.gridZ);
            if (!unit.valid) continue;

            EXPECT_TRUE(index.mayHoldGeometry(lod, unit.index))
                << "chunk " << macroIdx << " is occupied but its L" << lod << " parent is not";
        }
    }
}

// A BAKED LAYER IS WORLD. Voxelizing destroys the primitives it baked, so a fully baked
// scene has an EMPTY tree -- and an index built from the AST alone culls all of it.
TEST(CsgSpatialIndexTest, ABakedLayerIsIndexedEvenWithAnEmptyTree) {
    TreeFixture fixture;   // deliberately no nodes at all

    CsgTree tree;
    fixture.rebuild(tree, 0.0f);
    ASSERT_EQ(tree.nodeCount(), 0u);

    const SvoWorldConfig world = testWorld();

    WorldBounds footprint;
    footprint.min = { 32.0f, 32.0f, 32.0f };
    footprint.max = { 96.0f, 96.0f, 96.0f };

    CsgSpatialIndex withLayer;
    withLayer.build(tree, world, { footprint }, 1);

    const float span = world.getVoxelSizeX() * 32.0f;
    const uint32_t cx = static_cast<uint32_t>(48.0f / span);
    const uint32_t inside = cx * 1u + cx * world.gridX + cx * world.gridX * world.gridZ;

    EXPECT_TRUE(withLayer.mayHoldGeometry(0, inside))
        << "a baked layer's footprint read as air, which deletes the whole scene";

    // ...and with no layer handed in, the same empty tree really is empty.
    CsgSpatialIndex bare;
    bare.build(tree, world, {}, 0);
    EXPECT_FALSE(bare.mayHoldGeometry(0, inside));
}

// The index must not be reused across a bake. The tree's version does not move when a
// layer lands, so the registry's generation is the other half of the key.
TEST(CsgSpatialIndexTest, TheLayerGenerationIsPartOfTheFreshnessKey) {
    TreeFixture fixture;
    fixture.addSphere(10.0f, XMFLOAT3{ 40.0f, 40.0f, 40.0f });

    CsgTree tree;
    fixture.rebuild(tree, 0.0f);

    CsgSpatialIndex index;
    index.build(tree, testWorld(), {}, 7);

    EXPECT_TRUE(index.isCurrentFor(tree.version(), 7));
    EXPECT_FALSE(index.isCurrentFor(tree.version(), 8))
        << "a bake landed and the index still claimed to be current";
    EXPECT_FALSE(index.isCurrentFor(tree.version() + 1, 7));
}

// ---- the analytical LOD contract ----------------------------------------------------

// A sphere's interval must BRACKET every value its own field takes in the box, and be
// tight enough to be worth having. Checked against brute-force sampling of evaluateSDF.
TEST(ProceduralPrimitiveTest, ASphereBoundsItsOwnFieldOverABox) {
    const XMFLOAT3 centre{ 50.0f, 50.0f, 50.0f };
    const SpherePrimitive sphere(1, centre, 20.0f, 20.0f, 0.0f, WorldBounds{
        XMFLOAT3{ 30.0f, 30.0f, 30.0f }, XMFLOAT3{ 70.0f, 70.0f, 70.0f } });

    ASSERT_TRUE(sphere.supportsAnalyticalLOD());

    WorldBounds box;
    box.min = { 60.0f, 55.0f, 40.0f };
    box.max = { 90.0f, 85.0f, 70.0f };

    const SdfInterval interval = sphere.evaluateAnalyticalLOD(0, box);
    EXPECT_TRUE(interval.exact);

    float sampledLo =  1e30f;
    float sampledHi = -1e30f;

    constexpr int kSteps = 12;
    for (int i = 0; i <= kSteps; ++i) {
        for (int j = 0; j <= kSteps; ++j) {
            for (int k = 0; k <= kSteps; ++k) {
                const XMFLOAT3 p{
                    box.min.x + (box.max.x - box.min.x) * i / kSteps,
                    box.min.y + (box.max.y - box.min.y) * j / kSteps,
                    box.min.z + (box.max.z - box.min.z) * k / kSteps };
                const float d = sphere.evaluateSDF(p);
                sampledLo = std::min(sampledLo, d);
                sampledHi = std::max(sampledHi, d);
            }
        }
    }

    EXPECT_LE(interval.lo, sampledLo + 1e-3f) << "the interval missed the field's minimum";
    EXPECT_GE(interval.hi, sampledHi - 1e-3f) << "the interval missed the field's maximum";

    // Exact, so sampling on a fine grid should come close to both ends rather than the
    // interval being a vacuous [-inf, +inf].
    EXPECT_NEAR(interval.lo, sampledLo, 1.0f);
}

// A box entirely outside the sphere is the answer the oracle actually consumes.
TEST(ProceduralPrimitiveTest, ASphereKnowsABoxIsEntirelyOutsideIt) {
    const SpherePrimitive sphere(1, XMFLOAT3{ 0.0f, 0.0f, 0.0f }, 10.0f, 10.0f, 0.0f,
                                 WorldBounds{ XMFLOAT3{ -10.0f, -10.0f, -10.0f },
                                              XMFLOAT3{  10.0f,  10.0f,  10.0f } });

    WorldBounds distant;
    distant.min = { 100.0f, 100.0f, 100.0f };
    distant.max = { 132.0f, 132.0f, 132.0f };
    EXPECT_TRUE(sphere.evaluateAnalyticalLOD(0, distant).definitelyOutside());

    WorldBounds straddling;
    straddling.min = { -5.0f, -5.0f, -5.0f };
    straddling.max = {  5.0f,  5.0f,  5.0f };
    EXPECT_FALSE(sphere.evaluateAnalyticalLOD(0, straddling).definitelyOutside());
}

// A rock's surface is displaced by summed noise the host does not have. It must decline
// the analytical path rather than answer from a field it cannot reproduce.
TEST(ProceduralPrimitiveTest, ARockDeclinesTheAnalyticalPathAndStaysConservative) {
    const WorldBounds bounds{ XMFLOAT3{ -15.0f, -15.0f, -15.0f },
                              XMFLOAT3{  15.0f,  15.0f,  15.0f } };
    const RockPrimitive rock(2, XMFLOAT3{ 0.0f, 0.0f, 0.0f }, 15.0f, bounds);

    EXPECT_FALSE(rock.supportsAnalyticalLOD());

    // The base implementation still settles the disjoint case, which is all the oracle
    // needs; a box that touches its bounds must come back unknown, never "outside".
    WorldBounds overlapping;
    overlapping.min = { -5.0f, -5.0f, -5.0f };
    overlapping.max = {  5.0f,  5.0f,  5.0f };
    EXPECT_FALSE(rock.evaluateAnalyticalLOD(0, overlapping).definitelyOutside());

    WorldBounds distant;
    distant.min = { 500.0f, 500.0f, 500.0f };
    distant.max = { 532.0f, 532.0f, 532.0f };
    EXPECT_TRUE(rock.evaluateAnalyticalLOD(0, distant).definitelyOutside());
}

// An anisotropic scale turns a sphere into an ellipsoid, and the interval must widen
// rather than keep claiming exactness.
TEST(ProceduralPrimitiveTest, AnAnisotropicScaleIsNotClaimedExact) {
    compute::svo::Affine3x4 uniform;
    uniform.m[0] = 2.0f; uniform.m[5] = 2.0f; uniform.m[10] = 2.0f;
    const auto uniformSpan = compute::svo::affineScaleSpan(uniform);
    EXPECT_TRUE(uniformSpan.uniform);
    EXPECT_NEAR(uniformSpan.sigmaMin, 2.0f, 1e-4f);
    EXPECT_NEAR(uniformSpan.sigmaMax, 2.0f, 1e-4f);

    compute::svo::Affine3x4 stretched;
    stretched.m[0] = 3.0f; stretched.m[5] = 1.0f; stretched.m[10] = 1.0f;
    const auto stretchedSpan = compute::svo::affineScaleSpan(stretched);
    EXPECT_FALSE(stretchedSpan.uniform);
    EXPECT_GE(stretchedSpan.sigmaMax, 3.0f) << "the outer bound must still contain the shape";
}
