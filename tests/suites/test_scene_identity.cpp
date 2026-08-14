/**
 * @file test_scene_identity.cpp
 * @brief Stable entity identity, and the authored data that rides on it.
 *
 * The editor restores its selection across a Play/Stop round trip by writing the
 * selected entity's UUID down, rebuilding the registry from JSON, and looking
 * the UUID up again. Every part of that is exercised here, because the failure
 * mode is quiet: if identity does not survive the round trip, the editor does
 * not crash -- it silently reselects a different object, or nothing, and the
 * gizmo appears to be attached to the wrong thing.
 *
 * No CUDA and no device: SceneSerializer is pure data, so this runs on a
 * GPU-less CI runner.
 */

#include <gtest/gtest.h>

#include "assets/gltfMaterialImport.h"
#include "scene/sceneComponents.h"
#include "scene/sceneSerializer.h"
#include "scene/transform.h"
#include "scene/uuid.h"

#include <entt/entt.hpp>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <set>
#include <string>
#include <vector>

using core::MaterialAssetComponent;
using core::NameComponent;
using core::SceneSerializer;
using core::UUIDComponent;

namespace {

// An entity the serialiser will keep. A record with nothing recognisable in it
// is dropped by design (see toJson), and an identity alone does not count as
// recognisable -- so every fixture entity needs at least one real component.
entt::entity makeEntity(entt::registry& registry, const std::string& name, uint64_t uuid) {
    const entt::entity entity = registry.create();
    registry.emplace<UUIDComponent>(entity, UUIDComponent{ uuid });
    registry.emplace<NameComponent>(entity, NameComponent{ name });
    registry.emplace<core::transform>(entity, core::transform{});
    return entity;
}

entt::entity findByUUID(const entt::registry& registry, uint64_t uuid) {
    for (const entt::entity entity : registry.view<const UUIDComponent>()) {
        if (registry.get<const UUIDComponent>(entity).value == uuid) return entity;
    }
    return entt::null;
}

// Wrapped in a plain bool rather than asserted with ASSERT_NE(handle,
// entt::null). GTest's comparison macros want to *print* their operands on
// failure, and its universal printer reduces entt::null_t to a signed 64-bit
// integer -- for which entt declares entt_traits but never defines it, so the
// diagnostic path fails to compile before any test can run.
bool found(entt::entity entity) {
    return entity != entt::null;
}

size_t entityCount(const entt::registry& registry) {
    size_t count = 0;
    for ([[maybe_unused]] const entt::entity entity : registry.view<entt::entity>()) ++count;
    return count;
}

} // namespace

// ============================================================================
// THE CODEC
// ============================================================================
TEST(SceneIdentity, UuidTextRoundTripsExactly) {
    // Boundary values first: the format is 16 hex digits with no separators, so
    // the two ends of the range are where a padding or shift bug shows up.
    const uint64_t values[] = {
        1ull,
        0xFFFFFFFFFFFFFFFFull,
        0x0123456789ABCDEFull,
        0x00000000DEADBEEFull,   // leading zeros must survive
        0x8000000000000000ull    // the sign bit, if anyone signs it by mistake
    };

    for (const uint64_t value : values) {
        const std::string text = core::uuidToString(value);
        EXPECT_EQ(text.size(), 16u) << "value " << value;
        EXPECT_EQ(core::uuidFromString(text), value) << "text '" << text << "'";
    }
}

TEST(SceneIdentity, MalformedUuidTextDecodesToNoIdentity) {
    // Zero is the "no identity" sentinel, and every reader treats it as "mint a
    // new one" -- so a malformed field has to land there rather than on some
    // arbitrary partial value that two different files could share.
    EXPECT_EQ(core::uuidFromString(""), 0u);
    EXPECT_EQ(core::uuidFromString("0123"), 0u);                  // too short
    EXPECT_EQ(core::uuidFromString("0123456789abcdef0"), 0u);     // too long
    EXPECT_EQ(core::uuidFromString("0123456789abcdeg"), 0u);      // 'g'
    EXPECT_EQ(core::uuidFromString("0123456789abcde "), 0u);      // trailing space
}

TEST(SceneIdentity, GeneratedIdsAreNonZeroAndDistinct) {
    std::set<uint64_t> seen;
    for (int i = 0; i < 4096; ++i) {
        const uint64_t value = core::makeUUID();
        EXPECT_NE(value, 0u) << "zero is reserved for 'no identity'";
        EXPECT_TRUE(seen.insert(value).second) << "collision at " << i;
    }
}

// ============================================================================
// THE ROUND TRIP
// ============================================================================
TEST(SceneIdentity, IdsSurviveSerialisation) {
    entt::registry authored;
    makeEntity(authored, "Alpha", 0x0123456789ABCDEFull);
    makeEntity(authored, "Beta",  0xFEDCBA9876543210ull);
    makeEntity(authored, "Gamma", 0x00000000DEADBEEFull);

    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, SceneSerializer::toJson(authored, "test")));

    ASSERT_EQ(entityCount(restored), 3u);

    // The point of the whole exercise: a handle taken before the round trip is
    // meaningless afterwards, but the id still finds the right object.
    for (const auto& [uuid, name] : std::vector<std::pair<uint64_t, std::string>>{
             { 0x0123456789ABCDEFull, "Alpha" },
             { 0xFEDCBA9876543210ull, "Beta"  },
             { 0x00000000DEADBEEFull, "Gamma" } }) {
        const entt::entity entity = findByUUID(restored, uuid);
        ASSERT_TRUE(found(entity)) << "lost " << name;
        EXPECT_EQ(restored.get<NameComponent>(entity).name, name);
    }
}

TEST(SceneIdentity, SelectionIsRecoveredAfterTheRegistryIsRebuilt) {
    // The Play/Stop sequence in miniature, including the detail that makes a
    // handle unusable: entities created before the selected one are destroyed,
    // so the surviving entity lands in a different registry slot on reload.
    entt::registry world;
    const entt::entity discarded = makeEntity(world, "Discarded", core::makeUUID());
    const entt::entity selected  = makeEntity(world, "Selected",  core::makeUUID());

    const uint64_t selectedUuid = world.get<UUIDComponent>(selected).value;
    const std::string snapshot = SceneSerializer::toJson(world, "snapshot");

    // Destroying the entity *ahead* of the selected one is what shifts it into a
    // different slot when the snapshot is replayed, which is precisely the case
    // a saved entt::entity handle gets wrong.
    world.destroy(discarded);
    ASSERT_TRUE(SceneSerializer::fromJson(world, snapshot));

    const entt::entity recovered = findByUUID(world, selectedUuid);
    ASSERT_TRUE(found(recovered));
    EXPECT_EQ(world.get<NameComponent>(recovered).name, "Selected");
}

TEST(SceneIdentity, RecordsWithoutAnIdAreGivenOne) {
    // A scene authored before UUIDs existed, or one a human edited. Every entity
    // has to come out with an id regardless, because the code downstream is
    // written against the guarantee that the component is there.
    const std::string legacy = R"({
        "format": "dx12engine.scene",
        "version": 1,
        "entities": [
            { "name": "NoId",      "transform": { "position": [0,0,0] } },
            { "name": "BadId",     "uuid": "not-hex-at-all", "transform": { "position": [0,0,0] } },
            { "name": "ZeroId",    "uuid": "0000000000000000", "transform": { "position": [0,0,0] } }
        ]
    })";

    entt::registry world;
    ASSERT_TRUE(SceneSerializer::fromJson(world, legacy));
    ASSERT_EQ(entityCount(world), 3u);

    std::set<uint64_t> seen;
    for (const entt::entity entity : world.view<const UUIDComponent>()) {
        const uint64_t value = world.get<const UUIDComponent>(entity).value;
        EXPECT_NE(value, 0u);
        EXPECT_TRUE(seen.insert(value).second) << "two entities were given the same id";
    }
    EXPECT_EQ(seen.size(), 3u);
}

// ============================================================================
// AUTHORED MATERIALS
//
// Same round trip, because a material reference is only useful if it outlives
// the session that made it -- and because both halves of the component have to
// come back, not just the active one.
// ============================================================================
TEST(SceneIdentity, MaterialComponentRoundTripsBothHalves) {
    entt::registry authored;

    const entt::entity shared = makeEntity(authored, "Shared", core::makeUUID());
    MaterialAssetComponent referencing;
    referencing.materialUri = "file://assets/materials/brass.mat";
    // Populated even though the URI wins: detaching in the editor falls back to
    // these, so losing them would turn a Detach into a reset to grey.
    referencing.inlineMaterial.baseColor = { 0.25f, 0.5f, 0.75f, 1.0f };
    authored.emplace<MaterialAssetComponent>(shared, referencing);

    const entt::entity inlined = makeEntity(authored, "Inline", core::makeUUID());
    MaterialAssetComponent owning;
    owning.inlineMaterial.albedoUri    = "file://assets/a.png";
    owning.inlineMaterial.normalUri    = "file://assets/n.png";
    owning.inlineMaterial.roughnessUri = "file://assets/r.png";
    owning.inlineMaterial.baseColor    = { 0.1f, 0.2f, 0.3f, 0.4f };
    owning.inlineMaterial.emissive     = { 1.0f, 2.0f, 3.0f };
    owning.inlineMaterial.roughness    = 0.125f;
    owning.inlineMaterial.metallic     = 0.875f;

    // glTF's packing, which is the case that matters: both scalars come from one
    // map and the file is the only record of which channel each took. A round
    // trip that dropped these would reshade the surface off R twice.
    owning.inlineMaterial.roughnessChannel = core::TextureChannel::G;
    owning.inlineMaterial.metallicChannel  = core::TextureChannel::B;
    authored.emplace<MaterialAssetComponent>(inlined, owning);

    const uint64_t sharedUuid  = authored.get<UUIDComponent>(shared).value;
    const uint64_t inlinedUuid = authored.get<UUIDComponent>(inlined).value;

    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, SceneSerializer::toJson(authored, "test")));

    const entt::entity restoredShared = findByUUID(restored, sharedUuid);
    ASSERT_TRUE(found(restoredShared));
    const auto& sharedMaterial = restored.get<MaterialAssetComponent>(restoredShared);
    EXPECT_EQ(sharedMaterial.materialUri, "file://assets/materials/brass.mat");
    EXPECT_FLOAT_EQ(sharedMaterial.inlineMaterial.baseColor.z, 0.75f);

    const entt::entity restoredInline = findByUUID(restored, inlinedUuid);
    ASSERT_TRUE(found(restoredInline));
    const auto& inlineMaterial = restored.get<MaterialAssetComponent>(restoredInline).inlineMaterial;
    EXPECT_TRUE(restored.get<MaterialAssetComponent>(restoredInline).materialUri.empty());
    EXPECT_EQ(inlineMaterial.albedoUri,    "file://assets/a.png");
    EXPECT_EQ(inlineMaterial.normalUri,    "file://assets/n.png");
    EXPECT_EQ(inlineMaterial.roughnessUri, "file://assets/r.png");
    EXPECT_FLOAT_EQ(inlineMaterial.baseColor.w, 0.4f);
    EXPECT_FLOAT_EQ(inlineMaterial.emissive.y,  2.0f);
    EXPECT_FLOAT_EQ(inlineMaterial.roughness,   0.125f);
    EXPECT_FLOAT_EQ(inlineMaterial.metallic,    0.875f);
    EXPECT_EQ(inlineMaterial.roughnessChannel, core::TextureChannel::G);
    EXPECT_EQ(inlineMaterial.metallicChannel,  core::TextureChannel::B);

    // The default is R at both ends, so the entity that never set a routing must
    // not pick one up from the file -- which is what a writer that emitted an
    // index and a reader that defaulted differently would do.
    EXPECT_EQ(sharedMaterial.inlineMaterial.roughnessChannel, core::TextureChannel::R);
    EXPECT_EQ(sharedMaterial.inlineMaterial.metallicChannel,  core::TextureChannel::R);
}

// ============================================================================
// THE CSG TREE
//
// A tree edge is a UUID in a slot, which is precisely the kind of reference the
// suite above exists for: it goes in the .scene file and it has to survive both
// a save/load and the editor's Play/Stop snapshot round trip, where an entt
// handle would name a different object afterwards.
//
// The edge is written as a UUID STRING, matching the "uuid" field, so a reader
// that treats large integers as doubles cannot mangle it -- which for a 64-bit
// id is not hypothetical.
// ============================================================================
TEST(SceneIdentity, CsgTreeEdgesSurviveARoundTrip) {
    entt::registry authored;

    const entt::entity operatorEntity = makeEntity(authored, "Subtract", core::makeUUID());
    const entt::entity minuend        = makeEntity(authored, "Bedrock",  core::makeUUID());
    const entt::entity subtrahend     = makeEntity(authored, "Tunnel",   core::makeUUID());

    const uint64_t operatorUuid   = authored.get<UUIDComponent>(operatorEntity).value;
    const uint64_t minuendUuid    = authored.get<UUIDComponent>(minuend).value;
    const uint64_t subtrahendUuid = authored.get<UUIDComponent>(subtrahend).value;

    core::VoxelNodeComponent rootNode;
    rootNode.enabled            = false;
    rootNode.expandedInOutliner = false;
    authored.emplace<core::VoxelNodeComponent>(operatorEntity, rootNode);

    core::VoxelOperatorComponent combiner;
    combiner.op          = core::VoxelBlendMode::Subtract;
    combiner.operandA    = minuendUuid;
    combiner.operandB    = subtrahendUuid;
    combiner.blendRadius = 2.5f;
    authored.emplace<core::VoxelOperatorComponent>(operatorEntity, combiner);

    authored.emplace<core::VoxelNodeComponent>(minuend, core::VoxelNodeComponent{});
    authored.emplace<core::VoxelPrimitiveComponent>(
        minuend, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Box });

    core::VoxelBoxComponent box;
    box.extents      = { 12.0f, 3.0f, 8.5f };
    box.cornerRadius = 0.75f;
    box.centreOffset = { 1.0f, -2.0f, 0.5f };
    authored.emplace<core::VoxelBoxComponent>(minuend, box);

    authored.emplace<core::VoxelNodeComponent>(subtrahend, core::VoxelNodeComponent{});
    authored.emplace<core::VoxelPrimitiveComponent>(
        subtrahend, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Capsule });

    core::VoxelCapsuleComponent capsule;
    capsule.radius       = 1.25f;
    capsule.height       = 9.0f;
    capsule.centreOffset = { 0.0f, 4.0f, 0.0f };
    authored.emplace<core::VoxelCapsuleComponent>(subtrahend, capsule);

    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, SceneSerializer::toJson(authored, "test")));

    const entt::entity restoredOperator = findByUUID(restored, operatorUuid);
    ASSERT_TRUE(found(restoredOperator));

    const auto& restoredNode = restored.get<core::VoxelNodeComponent>(restoredOperator);
    EXPECT_FALSE(restoredNode.enabled);
    EXPECT_FALSE(restoredNode.expandedInOutliner);

    // The edges themselves. Compared against the ORIGINAL ids rather than
    // against whatever the restored entities happen to carry, because that is
    // the property under test: the reference survived, not merely the shape.
    const auto& restoredCombiner = restored.get<core::VoxelOperatorComponent>(restoredOperator);
    EXPECT_EQ(restoredCombiner.op, core::VoxelBlendMode::Subtract);
    EXPECT_EQ(restoredCombiner.operandA, minuendUuid);
    EXPECT_EQ(restoredCombiner.operandB, subtrahendUuid);
    EXPECT_FLOAT_EQ(restoredCombiner.blendRadius, 2.5f);

    // ...and A is still A. A round trip that swapped the slots would be
    // invisible on a Union and would carve the wrong shape here.
    EXPECT_NE(restoredCombiner.operandA, restoredCombiner.operandB);

    const entt::entity restoredMinuend = findByUUID(restored, minuendUuid);
    ASSERT_TRUE(found(restoredMinuend));
    EXPECT_EQ(restored.get<core::VoxelPrimitiveComponent>(restoredMinuend).kind,
              core::VoxelPrimitiveKind::Box);

    const auto& restoredBox = restored.get<core::VoxelBoxComponent>(restoredMinuend);
    EXPECT_FLOAT_EQ(restoredBox.extents.x,      12.0f);
    EXPECT_FLOAT_EQ(restoredBox.extents.z,       8.5f);
    EXPECT_FLOAT_EQ(restoredBox.cornerRadius,    0.75f);
    EXPECT_FLOAT_EQ(restoredBox.centreOffset.y, -2.0f);

    const entt::entity restoredSubtrahend = findByUUID(restored, subtrahendUuid);
    ASSERT_TRUE(found(restoredSubtrahend));

    const auto& restoredCapsule = restored.get<core::VoxelCapsuleComponent>(restoredSubtrahend);
    EXPECT_FLOAT_EQ(restoredCapsule.radius,       1.25f);
    EXPECT_FLOAT_EQ(restoredCapsule.height,       9.0f);
    EXPECT_FLOAT_EQ(restoredCapsule.centreOffset.y, 4.0f);
}

// The one component left with a blend mode, so the one whose round trip decides
// whether a scene composites the same way after a save. `content` is an EDGE and
// goes out as a UUID string, for the reason every other edge in the file does: a
// reader that parses numbers as doubles mangles a 64-bit id.
TEST(SceneIdentity, ProceduralLayerRoundTrips) {
    entt::registry authored;

    const entt::entity layerEntity = makeEntity(authored, "Caves", core::makeUUID());
    const entt::entity content     = makeEntity(authored, "Cave System", core::makeUUID());

    const uint64_t layerUuid   = authored.get<UUIDComponent>(layerEntity).value;
    const uint64_t contentUuid = authored.get<UUIDComponent>(content).value;

    authored.emplace<core::VoxelNodeComponent>(layerEntity, core::VoxelNodeComponent{});

    core::ProceduralLayerComponent layer;
    layer.blendMode   = core::VoxelBlendMode::SmoothSubtract;
    layer.blendRadius = 2.75f;
    layer.content     = contentUuid;
    layer.layerOrder  = -12;
    authored.emplace<core::ProceduralLayerComponent>(layerEntity, layer);

    authored.emplace<core::VoxelNodeComponent>(content, core::VoxelNodeComponent{});
    authored.emplace<core::VoxelPrimitiveComponent>(
        content, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Sphere });
    authored.emplace<core::VoxelSphereComponent>(content, core::VoxelSphereComponent{});

    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, SceneSerializer::toJson(authored, "test")));

    const entt::entity restoredLayer = findByUUID(restored, layerUuid);
    ASSERT_TRUE(found(restoredLayer));

    const auto& back = restored.get<core::ProceduralLayerComponent>(restoredLayer);
    EXPECT_EQ(back.blendMode, core::VoxelBlendMode::SmoothSubtract);
    EXPECT_FLOAT_EQ(back.blendRadius, 2.75f);
    EXPECT_EQ(back.layerOrder, -12);

    // Against the ORIGINAL id rather than whatever the restored entity carries:
    // the property under test is that the reference survived, not the shape.
    EXPECT_EQ(back.content, contentUuid);

    // A layer is a node like anything else, and the migration must not have
    // fired -- the scene already had a tree.
    EXPECT_TRUE(restored.all_of<core::VoxelNodeComponent>(restoredLayer));
    EXPECT_EQ(restored.view<core::ProceduralLayerComponent>().size(), 1u);
}

// A hand-edited blend mode reaches a switch in a kernel, so it clamps like every
// other enum in the file rather than selecting an operator that does not exist.
TEST(SceneIdentity, ProceduralLayerBlendModeIsClamped) {
    entt::registry authored;

    const entt::entity entity = makeEntity(authored, "Layer", 0x77ull);
    authored.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});

    core::ProceduralLayerComponent layer;
    layer.blendMode = core::VoxelBlendMode::SmoothSubtract;
    authored.emplace<core::ProceduralLayerComponent>(entity, layer);

    nlohmann::json document = nlohmann::json::parse(SceneSerializer::toJson(authored, "test"));
    for (auto& record : document["entities"]) {
        if (record.contains("proceduralLayer")) record["proceduralLayer"]["blendMode"] = 99u;
    }

    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, document.dump()));

    EXPECT_EQ(restored.get<core::ProceduralLayerComponent>(findByUUID(restored, 0x77ull)).blendMode,
              core::VoxelBlendMode::Union);
}

TEST(SceneIdentity, CanvasLayerRoundTripsAsANode) {
    entt::registry authored;

    const entt::entity canvas = makeEntity(authored, "Terrain Canvas", core::makeUUID());
    const uint64_t canvasUuid = authored.get<UUIDComponent>(canvas).value;

    authored.emplace<core::VoxelNodeComponent>(canvas, core::VoxelNodeComponent{});

    core::VoxelLayerComponent layer;
    layer.source            = core::VoxelLayerSource::Canvas;
    layer.bandMetres        = 0.5f;
    layer.lodMask           = 0x3;
    layer.contentGeneration = 9000000000ull;   // past 2^32, so a uint32 read truncates
    authored.emplace<core::VoxelLayerComponent>(canvas, layer);

    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, SceneSerializer::toJson(authored, "test")));

    const entt::entity restoredCanvas = findByUUID(restored, canvasUuid);
    ASSERT_TRUE(found(restoredCanvas));

    const auto& restoredLayer = restored.get<core::VoxelLayerComponent>(restoredCanvas);
    EXPECT_EQ(restoredLayer.source, core::VoxelLayerSource::Canvas);
    EXPECT_FLOAT_EQ(restoredLayer.bandMetres, 0.5f);
    EXPECT_EQ(restoredLayer.lodMask, 0x3u);
    EXPECT_EQ(restoredLayer.contentGeneration, 9000000000ull);
}

// ============================================================================
// MIGRATION
//
// The old world is sort(layerOrder, uuid) applied left to right against a base
// field. That IS a tree -- the left-deep one -- so the conversion is exact
// rather than approximate, and the property under every case below is that the
// EVALUATION ORDER and the OPERATORS are preserved exactly.
// ============================================================================
TEST(SceneIdentity, LegacyFlatStackMigratesToAnOperatorChainInTheSameOrder) {
    entt::registry authored;

    // Deliberately out of order in the file and with a duplicate layerOrder, so
    // the tie-break has to do real work: entities are created in an order that
    // does NOT match the stack they describe.
    const entt::entity third  = makeEntity(authored, "Third",  0x30ull);
    const entt::entity first  = makeEntity(authored, "First",  0x10ull);
    const entt::entity second = makeEntity(authored, "Second", 0x20ull);

    core::VoxelSphereComponent sphere;
    sphere.layerOrder  = 0;
    sphere.blendMode   = core::VoxelBlendMode::Union;
    authored.emplace<core::VoxelSphereComponent>(first, sphere);

    // Same layerOrder as `third`: the tie breaks on the UUID, and 0x20 < 0x30.
    core::VoxelRockComponent rock;
    rock.layerOrder = 5;
    rock.blendMode  = core::VoxelBlendMode::SmoothUnion;
    rock.blendRadius = 1.5f;
    authored.emplace<core::VoxelRockComponent>(second, rock);

    core::VoxelCaveComponent cave;
    cave.layerOrder  = 5;
    cave.blendMode   = core::VoxelBlendMode::SmoothSubtract;
    cave.blendRadius = 2.0f;
    authored.emplace<core::VoxelCaveComponent>(third, cave);

    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, SceneSerializer::toJson(authored, "test")));

    const entt::entity a = findByUUID(restored, 0x10ull);
    const entt::entity b = findByUUID(restored, 0x20ull);
    const entt::entity c = findByUUID(restored, 0x30ull);
    ASSERT_TRUE(found(a) && found(b) && found(c));

    // Every modifier is now a node...
    ASSERT_TRUE(restored.all_of<core::VoxelNodeComponent>(a));
    ASSERT_TRUE(restored.all_of<core::VoxelNodeComponent>(b));
    ASSERT_TRUE(restored.all_of<core::VoxelNodeComponent>(c));

    // ...and a LEAF node. None of the three carries an operator itself; the
    // operators are synthesised entities above them, because a root has no join
    // left to carry one on.
    EXPECT_FALSE(restored.all_of<core::VoxelOperatorComponent>(a));
    EXPECT_FALSE(restored.all_of<core::VoxelOperatorComponent>(b));
    EXPECT_FALSE(restored.all_of<core::VoxelOperatorComponent>(c));

    // Exactly one operator per modifier AFTER the first: the first one is the
    // seed of the chain rather than something joined onto anything.
    const auto operators = restored.view<core::VoxelOperatorComponent>();
    ASSERT_EQ(operators.size(), 2u);

    // The chain is left-deep and in the old dispatch order, which is the whole
    // property under test:  SmoothSubtract( SmoothUnion(first, second), third )
    const core::VoxelOperatorComponent* lower = nullptr;
    const core::VoxelOperatorComponent* upper = nullptr;
    uint64_t lowerUuid = 0;

    for (const entt::entity entity : operators) {
        const auto& op = restored.get<core::VoxelOperatorComponent>(entity);
        if (op.operandB == 0x20ull) {
            lower     = &op;
            lowerUuid = restored.get<UUIDComponent>(entity).value;
        } else if (op.operandB == 0x30ull) {
            upper = &op;
        }
    }
    ASSERT_NE(lower, nullptr);
    ASSERT_NE(upper, nullptr);

    // THE OPERATOR SURVIVES ON THE SYNTHESISED NODE, so a cave stays a carve
    // and a smooth union keeps its fillet.
    EXPECT_EQ(lower->op, core::VoxelBlendMode::SmoothUnion);
    EXPECT_FLOAT_EQ(lower->blendRadius, 1.5f);
    EXPECT_EQ(lower->operandA, 0x10ull);

    EXPECT_EQ(upper->op, core::VoxelBlendMode::SmoothSubtract);
    EXPECT_FLOAT_EQ(upper->blendRadius, 2.0f);
    EXPECT_EQ(upper->operandA, lowerUuid);

    // A cave migrates as a SPHERE, which is what it always meant: the two
    // components are byte-identical and separate only because the two reached
    // kernels applying opposite operators. The subtraction is on `upper` now.
    EXPECT_EQ(restored.get<core::VoxelPrimitiveComponent>(c).kind,
              core::VoxelPrimitiveKind::Sphere);
    EXPECT_EQ(restored.get<core::VoxelPrimitiveComponent>(b).kind,
              core::VoxelPrimitiveKind::Rock);

    // ...and the whole chain sits in ONE procedural layer, which is what the
    // rest of the editor now expects a root to be. Union, because that is how
    // the flat stack met the base field it was composited onto.
    const auto layers = restored.view<core::ProceduralLayerComponent>();
    ASSERT_EQ(layers.size(), 1u);

    for (const entt::entity entity : layers) {
        const auto& layer = restored.get<core::ProceduralLayerComponent>(entity);
        EXPECT_EQ(layer.blendMode, core::VoxelBlendMode::Union);
        EXPECT_NE(layer.content, 0ull) << "the migrated chain was not put in the layer";

        // Its content is the TOP of the chain -- the last operator applied --
        // not the first modifier in the stack.
        EXPECT_EQ(restored.get<core::VoxelOperatorComponent>(
                      findByUUID(restored, layer.content)).operandB, 0x30ull);
    }
}

// A scene that already has a tree must be left exactly as it is. Migrating it
// again would build a second chain of operators over modifiers that are already
// placed in the user's expression -- silently doubling the scene.
TEST(SceneIdentity, MigrationDoesNotTouchASceneThatIsAlreadyATree) {
    entt::registry authored;

    const entt::entity node = makeEntity(authored, "Authored", 0x11ull);

    core::VoxelNodeComponent authoredNode;
    authoredNode.expandedInOutliner = false;
    authored.emplace<core::VoxelNodeComponent>(node, authoredNode);
    authored.emplace<core::VoxelPrimitiveComponent>(
        node, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Box });
    authored.emplace<core::VoxelBoxComponent>(node, core::VoxelBoxComponent{});

    // A legacy modifier alongside it, carrying a layerOrder that would win if
    // the migration ran.
    const entt::entity legacy = makeEntity(authored, "Legacy", 0x22ull);
    core::VoxelSphereComponent sphere;
    sphere.layerOrder = -999;
    authored.emplace<core::VoxelSphereComponent>(legacy, sphere);

    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, SceneSerializer::toJson(authored, "test")));

    const entt::entity restoredNode = findByUUID(restored, 0x11ull);
    ASSERT_TRUE(found(restoredNode));
    EXPECT_FALSE(restored.get<core::VoxelNodeComponent>(restoredNode).expandedInOutliner);

    // Nothing was synthesised over it -- no operator chain, and no layer.
    EXPECT_EQ(restored.view<core::VoxelOperatorComponent>().size(), 0u);
    EXPECT_EQ(restored.view<core::ProceduralLayerComponent>().size(), 0u);

    // The half-authored modifier is left on the flat path rather than being
    // swept into the tree behind the user's back.
    const entt::entity restoredLegacy = findByUUID(restored, 0x22ull);
    ASSERT_TRUE(found(restoredLegacy));
    EXPECT_FALSE(restored.all_of<core::VoxelNodeComponent>(restoredLegacy));
}

TEST(SceneIdentity, MigrationIsIdempotentAcrossASaveAndReload) {
    entt::registry authored;

    const entt::entity entity = makeEntity(authored, "Boulder", 0x99ull);
    core::VoxelRockComponent rock;
    rock.layerOrder = 7;
    rock.blendMode  = core::VoxelBlendMode::Subtract;
    authored.emplace<core::VoxelRockComponent>(entity, rock);

    entt::registry once;
    ASSERT_TRUE(SceneSerializer::fromJson(once, SceneSerializer::toJson(authored, "test")));

    entt::registry twice;
    ASSERT_TRUE(SceneSerializer::fromJson(twice, SceneSerializer::toJson(once, "test")));

    const entt::entity a = findByUUID(once,  0x99ull);
    const entt::entity b = findByUUID(twice, 0x99ull);
    ASSERT_TRUE(found(a) && found(b));

    // The second load must be a no-op: the scene already carries a node, so no
    // second chain and no second layer are built over it. One modifier means no
    // operator at all -- it is the seed of the chain and there is nothing to
    // join it to.
    EXPECT_EQ(once.view<core::VoxelOperatorComponent>().size(), 0u);
    EXPECT_EQ(twice.view<core::VoxelOperatorComponent>().size(), 0u);
    EXPECT_EQ(once.view<core::ProceduralLayerComponent>().size(), 1u);
    EXPECT_EQ(twice.view<core::ProceduralLayerComponent>().size(), 1u)
        << "a second load wrapped the scene in a second layer";
    EXPECT_TRUE(twice.all_of<core::VoxelPrimitiveComponent>(b));
}

// A .scene file is user-editable text, and every enum in it reaches a switch
// that decides geometry. The clamping converters are what stop a hand-edited 7
// from selecting an operator that does not exist.
TEST(SceneIdentity, HandEditedCsgEnumsAreClamped) {
    EXPECT_EQ(core::toVoxelBlendMode(99u),     core::VoxelBlendMode::Union);
    EXPECT_EQ(core::toVoxelPrimitiveKind(99u), core::VoxelPrimitiveKind::Sphere);
    EXPECT_EQ(core::toVoxelLayerSource(99u),   core::VoxelLayerSource::Canvas);

    // ...and a legal value still passes through untouched.
    EXPECT_EQ(core::toVoxelBlendMode(4u),     core::VoxelBlendMode::SmoothSubtract);
    EXPECT_EQ(core::toVoxelPrimitiveKind(3u), core::VoxelPrimitiveKind::Cylinder);
    EXPECT_EQ(core::toVoxelLayerSource(1u),   core::VoxelLayerSource::Frozen);
}

// ============================================================================
// GLTF IMPORT
//
// The routing has to come from somewhere, and asking an artist to know that glTF
// packs roughness in G is asking them to reproduce a spec from memory. The
// importer reads it off the document instead, and this pins that against the
// shipped Damaged Helmet -- the asset the whole feature exists to shade
// correctly.
//
// Data only: the document's JSON is parsed, its .bin is not, so this stays in
// the GPU-less group with everything else here.
// ============================================================================
TEST(SceneIdentity, GltfImportRoutesThePackedMapPerTheSpec) {
    // Deployed beside the test binary by setup_runtime_environment(). Skipped
    // rather than failed when it is absent, so running the binary from a
    // different working directory reports "not exercised" instead of "broken".
    const std::string uri = "file://assets/DamagedHelmet.gltf";
    if (!std::filesystem::exists("assets/DamagedHelmet.gltf")) {
        GTEST_SKIP() << "assets/DamagedHelmet.gltf is not next to the test binary";
    }

    core::MaterialAsset material;
    ASSERT_TRUE(core::importGltfMaterial(uri, material));

    // The helmet's own five maps, resolved against the document's directory.
    // Only the three the MaterialData contract carries a slot for are read.
    EXPECT_EQ(material.albedoUri,    "file://assets/Default_albedo.jpg");
    EXPECT_EQ(material.normalUri,    "file://assets/Default_normal.jpg");
    EXPECT_EQ(material.roughnessUri, "file://assets/Default_metalRoughness.jpg");

    // What the bug was: both scalars sampling one packed image, and the format
    // says which channel each takes.
    EXPECT_EQ(material.roughnessChannel, core::TextureChannel::G);
    EXPECT_EQ(material.metallicChannel,  core::TextureChannel::B);

    // glTF defaults both factors to 1 when the document omits them, which this
    // one does -- so the texture passes through unscaled rather than being
    // multiplied by MaterialAsset's untextured defaults of 0.75 and 0.
    EXPECT_FLOAT_EQ(material.roughness, 1.0f);
    EXPECT_FLOAT_EQ(material.metallic,  1.0f);
}

// A model with no material at all must leave the caller's default in place, which
// is what lets instantiateMesh() call the importer unconditionally.
TEST(SceneIdentity, GltfImportLeavesTheMaterialAloneWhenThereIsNothingToRead) {
    core::MaterialAsset material;
    material.roughnessUri     = "file://assets/keep-me.png";
    material.roughnessChannel = core::TextureChannel::A;

    EXPECT_FALSE(core::importGltfMaterial("file://assets/does-not-exist.gltf", material));
    EXPECT_FALSE(core::importGltfMaterial("file://assets/DamagedHelmet.bin", material));

    EXPECT_EQ(material.roughnessUri, "file://assets/keep-me.png");
    EXPECT_EQ(material.roughnessChannel, core::TextureChannel::A);
}
