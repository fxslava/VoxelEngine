#include <gtest/gtest.h>

#include "assets/gltfMaterialImport.h"
#include "scene/sceneComponents.h"
#include "scene/sceneSerializer.h"
#include "scene/lightingJson.h"
#include "core/atmosphere.h"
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

bool found(entt::entity entity) {
    return entity != entt::null;
}

size_t entityCount(const entt::registry& registry) {
    size_t count = 0;
    for ([[maybe_unused]] const entt::entity entity : registry.view<entt::entity>()) ++count;
    return count;
}

}

TEST(SceneIdentity, UuidTextRoundTripsExactly) {
    const uint64_t values[] = {
        1ull,
        0xFFFFFFFFFFFFFFFFull,
        0x0123456789ABCDEFull,
        0x00000000DEADBEEFull,
        0x8000000000000000ull
    };

    for (const uint64_t value : values) {
        const std::string text = core::uuidToString(value);
        EXPECT_EQ(text.size(), 16u) << "value " << value;
        EXPECT_EQ(core::uuidFromString(text), value) << "text '" << text << "'";
    }
}

TEST(SceneIdentity, MalformedUuidTextDecodesToNoIdentity) {
    EXPECT_EQ(core::uuidFromString(""), 0u);
    EXPECT_EQ(core::uuidFromString("0123"), 0u);
    EXPECT_EQ(core::uuidFromString("0123456789abcdef0"), 0u);
    EXPECT_EQ(core::uuidFromString("0123456789abcdeg"), 0u);
    EXPECT_EQ(core::uuidFromString("0123456789abcde "), 0u);
}

TEST(SceneIdentity, GeneratedIdsAreNonZeroAndDistinct) {
    std::set<uint64_t> seen;
    for (int i = 0; i < 4096; ++i) {
        const uint64_t value = core::makeUUID();
        EXPECT_NE(value, 0u) << "zero is reserved for 'no identity'";
        EXPECT_TRUE(seen.insert(value).second) << "collision at " << i;
    }
}

TEST(SceneIdentity, IdsSurviveSerialisation) {
    entt::registry authored;
    makeEntity(authored, "Alpha", 0x0123456789ABCDEFull);
    makeEntity(authored, "Beta",  0xFEDCBA9876543210ull);
    makeEntity(authored, "Gamma", 0x00000000DEADBEEFull);

    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, SceneSerializer::toJson(authored, "test")));

    ASSERT_EQ(entityCount(restored), 3u);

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
    entt::registry world;
    const entt::entity discarded = makeEntity(world, "Discarded", core::makeUUID());
    const entt::entity selected  = makeEntity(world, "Selected",  core::makeUUID());

    const uint64_t selectedUuid = world.get<UUIDComponent>(selected).value;
    const std::string snapshot = SceneSerializer::toJson(world, "snapshot");

    world.destroy(discarded);
    ASSERT_TRUE(SceneSerializer::fromJson(world, snapshot));

    const entt::entity recovered = findByUUID(world, selectedUuid);
    ASSERT_TRUE(found(recovered));
    EXPECT_EQ(world.get<NameComponent>(recovered).name, "Selected");
}

TEST(SceneIdentity, RecordsWithoutAnIdAreGivenOne) {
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

TEST(SceneIdentity, MaterialComponentRoundTripsBothHalves) {
    entt::registry authored;

    const entt::entity shared = makeEntity(authored, "Shared", core::makeUUID());
    MaterialAssetComponent referencing;
    referencing.materialUri = "file://assets/materials/brass.mat";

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

    EXPECT_EQ(sharedMaterial.inlineMaterial.roughnessChannel, core::TextureChannel::R);
    EXPECT_EQ(sharedMaterial.inlineMaterial.metallicChannel,  core::TextureChannel::R);
}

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

    const auto& restoredCombiner = restored.get<core::VoxelOperatorComponent>(restoredOperator);
    EXPECT_EQ(restoredCombiner.op, core::VoxelBlendMode::Subtract);
    EXPECT_EQ(restoredCombiner.operandA, minuendUuid);
    EXPECT_EQ(restoredCombiner.operandB, subtrahendUuid);
    EXPECT_FLOAT_EQ(restoredCombiner.blendRadius, 2.5f);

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

TEST(SceneIdentity, ConeAndTorusProfilesRoundTrip) {
    entt::registry authored;
    using Kind = core::VoxelPrimitiveKind;
    const auto cone = makeEntity(authored, "Inverted", 42);
    authored.emplace<core::VoxelNodeComponent>(cone);
    authored.emplace<core::VoxelPrimitiveComponent>(cone).kind = Kind::TruncatedCone;
    authored.emplace<core::VoxelConeComponent>(cone, core::VoxelConeComponent{0,3.75f,9,{1,2,-3}});
    const auto ring = makeEntity(authored, "Ring", 43);
    authored.emplace<core::VoxelNodeComponent>(ring);
    authored.emplace<core::VoxelPrimitiveComponent>(ring).kind = Kind::Torus;
    authored.emplace<core::VoxelTorusComponent>(ring, core::VoxelTorusComponent{6,1.25f,{0,1,0}});
    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, SceneSerializer::toJson(authored, "test")));
    const auto a = findByUUID(restored,42), b = findByUUID(restored,43);
    ASSERT_TRUE(found(a) && found(b));
    ASSERT_TRUE(restored.all_of<core::VoxelConeComponent>(a));
    ASSERT_TRUE(restored.all_of<core::VoxelTorusComponent>(b));
    EXPECT_EQ(restored.get<core::VoxelPrimitiveComponent>(a).kind, Kind::TruncatedCone);
    EXPECT_EQ(restored.get<core::VoxelPrimitiveComponent>(b).kind, Kind::Torus);
    const auto& c = restored.get<core::VoxelConeComponent>(a);
    EXPECT_FLOAT_EQ(c.lowerRadius,0);
    EXPECT_FLOAT_EQ(c.upperRadius,3.75f);
    EXPECT_FLOAT_EQ(c.height,9);
    EXPECT_FLOAT_EQ(c.centreOffset.z,-3);
    const auto& t = restored.get<core::VoxelTorusComponent>(b);
    EXPECT_FLOAT_EQ(t.majorRadius,6);
    EXPECT_FLOAT_EQ(t.minorRadius,1.25f);
    EXPECT_FLOAT_EQ(t.centreOffset.y,1);
}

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

    EXPECT_EQ(back.content, contentUuid);

    EXPECT_TRUE(restored.all_of<core::VoxelNodeComponent>(restoredLayer));
    EXPECT_EQ(restored.view<core::ProceduralLayerComponent>().size(), 1u);
}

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
    layer.contentGeneration = 9000000000ull;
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

TEST(SceneIdentity, LegacyFlatStackMigratesToAnOperatorChainInTheSameOrder) {
    entt::registry authored;

    const entt::entity third  = makeEntity(authored, "Third",  0x30ull);
    const entt::entity first  = makeEntity(authored, "First",  0x10ull);
    const entt::entity second = makeEntity(authored, "Second", 0x20ull);

    core::VoxelSphereComponent sphere;
    sphere.layerOrder  = 0;
    sphere.blendMode   = core::VoxelBlendMode::Union;
    authored.emplace<core::VoxelSphereComponent>(first, sphere);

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

    ASSERT_TRUE(restored.all_of<core::VoxelNodeComponent>(a));
    ASSERT_TRUE(restored.all_of<core::VoxelNodeComponent>(b));
    ASSERT_TRUE(restored.all_of<core::VoxelNodeComponent>(c));

    EXPECT_FALSE(restored.all_of<core::VoxelOperatorComponent>(a));
    EXPECT_FALSE(restored.all_of<core::VoxelOperatorComponent>(b));
    EXPECT_FALSE(restored.all_of<core::VoxelOperatorComponent>(c));

    const auto operators = restored.view<core::VoxelOperatorComponent>();
    ASSERT_EQ(operators.size(), 2u);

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

    EXPECT_EQ(lower->op, core::VoxelBlendMode::SmoothUnion);
    EXPECT_FLOAT_EQ(lower->blendRadius, 1.5f);
    EXPECT_EQ(lower->operandA, 0x10ull);

    EXPECT_EQ(upper->op, core::VoxelBlendMode::SmoothSubtract);
    EXPECT_FLOAT_EQ(upper->blendRadius, 2.0f);
    EXPECT_EQ(upper->operandA, lowerUuid);

    EXPECT_EQ(restored.get<core::VoxelPrimitiveComponent>(c).kind,
              core::VoxelPrimitiveKind::Sphere);
    EXPECT_EQ(restored.get<core::VoxelPrimitiveComponent>(b).kind,
              core::VoxelPrimitiveKind::Rock);

    const auto layers = restored.view<core::ProceduralLayerComponent>();
    ASSERT_EQ(layers.size(), 1u);

    for (const entt::entity entity : layers) {
        const auto& layer = restored.get<core::ProceduralLayerComponent>(entity);
        EXPECT_EQ(layer.blendMode, core::VoxelBlendMode::Union);
        EXPECT_NE(layer.content, 0ull) << "the migrated chain was not put in the layer";

        EXPECT_EQ(restored.get<core::VoxelOperatorComponent>(
                      findByUUID(restored, layer.content)).operandB, 0x30ull);
    }
}

TEST(SceneIdentity, MigrationDoesNotTouchASceneThatIsAlreadyATree) {
    entt::registry authored;

    const entt::entity node = makeEntity(authored, "Authored", 0x11ull);

    core::VoxelNodeComponent authoredNode;
    authoredNode.expandedInOutliner = false;
    authored.emplace<core::VoxelNodeComponent>(node, authoredNode);
    authored.emplace<core::VoxelPrimitiveComponent>(
        node, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Box });
    authored.emplace<core::VoxelBoxComponent>(node, core::VoxelBoxComponent{});

    const entt::entity legacy = makeEntity(authored, "Legacy", 0x22ull);
    core::VoxelSphereComponent sphere;
    sphere.layerOrder = -999;
    authored.emplace<core::VoxelSphereComponent>(legacy, sphere);

    entt::registry restored;
    ASSERT_TRUE(SceneSerializer::fromJson(restored, SceneSerializer::toJson(authored, "test")));

    const entt::entity restoredNode = findByUUID(restored, 0x11ull);
    ASSERT_TRUE(found(restoredNode));
    EXPECT_FALSE(restored.get<core::VoxelNodeComponent>(restoredNode).expandedInOutliner);

    EXPECT_EQ(restored.view<core::VoxelOperatorComponent>().size(), 0u);
    EXPECT_EQ(restored.view<core::ProceduralLayerComponent>().size(), 0u);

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

    EXPECT_EQ(once.view<core::VoxelOperatorComponent>().size(), 0u);
    EXPECT_EQ(twice.view<core::VoxelOperatorComponent>().size(), 0u);
    EXPECT_EQ(once.view<core::ProceduralLayerComponent>().size(), 1u);
    EXPECT_EQ(twice.view<core::ProceduralLayerComponent>().size(), 1u)
        << "a second load wrapped the scene in a second layer";
    EXPECT_TRUE(twice.all_of<core::VoxelPrimitiveComponent>(b));
}

TEST(SceneIdentity, HandEditedCsgEnumsAreClamped) {
    EXPECT_EQ(core::toVoxelBlendMode(99u),     core::VoxelBlendMode::Union);
    EXPECT_EQ(core::toVoxelPrimitiveKind(99u), core::VoxelPrimitiveKind::Sphere);
    EXPECT_EQ(core::toVoxelLayerSource(99u),   core::VoxelLayerSource::Canvas);

    EXPECT_EQ(core::toVoxelBlendMode(4u),     core::VoxelBlendMode::SmoothSubtract);
    EXPECT_EQ(core::toVoxelPrimitiveKind(3u), core::VoxelPrimitiveKind::Cylinder);
    EXPECT_EQ(core::toVoxelLayerSource(1u),   core::VoxelLayerSource::Frozen);
}

TEST(SceneIdentity, GltfImportRoutesThePackedMapPerTheSpec) {
    const std::string uri = "file://assets/DamagedHelmet.gltf";
    if (!std::filesystem::exists("assets/DamagedHelmet.gltf")) {
        GTEST_SKIP() << "assets/DamagedHelmet.gltf is not next to the test binary";
    }

    core::MaterialAsset material;
    ASSERT_TRUE(core::importGltfMaterial(uri, material));

    EXPECT_EQ(material.albedoUri,    "file://assets/Default_albedo.jpg");
    EXPECT_EQ(material.normalUri,    "file://assets/Default_normal.jpg");
    EXPECT_EQ(material.roughnessUri, "file://assets/Default_metalRoughness.jpg");

    EXPECT_EQ(material.roughnessChannel, core::TextureChannel::G);
    EXPECT_EQ(material.metallicChannel,  core::TextureChannel::B);

    EXPECT_FLOAT_EQ(material.roughness, 1.0f);
    EXPECT_FLOAT_EQ(material.metallic,  1.0f);
}

TEST(SceneIdentity, GltfImportLeavesTheMaterialAloneWhenThereIsNothingToRead) {
    core::MaterialAsset material;
    material.roughnessUri     = "file://assets/keep-me.png";
    material.roughnessChannel = core::TextureChannel::A;

    EXPECT_FALSE(core::importGltfMaterial("file://assets/does-not-exist.gltf", material));
    EXPECT_FALSE(core::importGltfMaterial("file://assets/DamagedHelmet.bin", material));

    EXPECT_EQ(material.roughnessUri, "file://assets/keep-me.png");
    EXPECT_EQ(material.roughnessChannel, core::TextureChannel::A);
}

TEST(SceneIdentity, LightingRoundTripsWithoutContaminatingOtherScenes) {
    entt::registry authored, candidate;
    const auto settings = core::readLighting({
        {"azimuth", 234}, {"elevation", 10}, {"temperature", 2800},
        {"sunColor", {.9, .8, .7}}, {"colorOverride", true}, {"sunIntensity", 2},
        {"shadows", false}, {"resolution", 1024}, {"cascades", 3}, {"splits", {10, 20, 40, 80}},
        {"shadowDistance", 90}, {"normalBias", .3}, {"depthBias", .1}, {"pcf", 2},
        {"gi", false}, {"probeSpacing", .75}, {"probeDensity", 2}, {"temporal", .6},
        {"probeMemoryMB", 3}, {"updateBudget", 42}, {"indirectIntensity", 1.4},
        {"skyIntensity", .5}, {"skyColor", {.1, .2, .3}}, {"exposure", -1.5},
        {"toneMap", 2}, {"view", 11}
    });
    authored.ctx().insert_or_assign(settings);
    ASSERT_TRUE(SceneSerializer::fromJson(candidate, SceneSerializer::toJson(authored)));
    EXPECT_EQ(core::writeLighting(candidate.ctx().get<LightingSettings>()), core::writeLighting(settings));
    ASSERT_TRUE(SceneSerializer::fromJson(candidate, R"({"entities":[]})"));
    EXPECT_EQ(core::writeLighting(candidate.ctx().get<LightingSettings>()), core::writeLighting({}));
    EXPECT_EQ(authored.ctx().get<LightingSettings>().updateBudget, 42);
    EXPECT_EQ(authored.ctx().get<LightingSettings>().sunRGB(), settings.sunColor);
}

TEST(SceneIdentity, LightingBoundsUntrustedRequestsAndRejectsBrokenSplits) {
    const auto s = core::readLighting({
        {"cascades", -2}, {"resolution", 999}, {"splits", {5, 6, 6, 10}},
        {"updateBudget", 1e30}, {"probeMemoryMB", -3}, {"probeSpacing", 0},
        {"exposure", "broken"}, {"skyColor", {0, 1}}, {"gi", "false"}
    });
    const LightingSettings defaults;
    EXPECT_EQ(s.cascades, 1);
    EXPECT_EQ(s.resolution, 2048);
    EXPECT_EQ(s.splits, defaults.splits);
    EXPECT_EQ(s.updateBudget, 2048);
    EXPECT_EQ(s.probeMemoryMB, 1);
    EXPECT_EQ(s.probeSpacing, .5f);
    EXPECT_EQ(s.exposure, defaults.exposure);
    EXPECT_EQ(s.skyColor, defaults.skyColor);
    EXPECT_TRUE(s.gi);
}

TEST(SceneIdentity, SunAnglesAndTemperatureHaveConsistentOrientationAndWhitePoint) {
    LightingSettings s;
    s.azimuth = 90;
    s.elevation = 30;
    auto d = s.sunDirection();
    EXPECT_NEAR(d[0], 0, .0001f);
    EXPECT_NEAR(d[1], .5f, .0001f);
    EXPECT_NEAR(d[2], .8660254f, .0001f);
    s.temperature = 6500;
    EXPECT_EQ(s.sunRGB(), s.sunColor);
    s.temperature = 2500;
    EXPECT_GT(s.sunRGB()[0], s.sunRGB()[2]);
    s.temperature = 11000;
    EXPECT_LT(s.sunRGB()[0], s.sunRGB()[2]);
}

TEST(EnvironmentLighting, PresetsPersistEditedValuesAndKeepBudgets) {
    for (int preset=1;preset<=5;++preset) {
        LightingSettings prior;
        prior.resolution=1024;
        prior.updateBudget=17;
        prior.probeMemoryMB=3;
        prior.cine.volumeSteps=13;
        auto s=core::readLighting({{"environment",{{"preset",preset},{"phase",.24},
            {"moonLighting",false},{"moonVisible",true},{"zenith",{.3,.2,.1}}}}},prior);
        EXPECT_TRUE(s.environment.enabled);
        EXPECT_TRUE(s.cine.atmosphere);
        EXPECT_FALSE(s.environment.moonLighting);
        EXPECT_TRUE(s.environment.moonVisible);
        EXPECT_FLOAT_EQ(s.environment.phase,.24f);
        EXPECT_FLOAT_EQ(s.environment.zenith[1],.2f);
        EXPECT_EQ(s.resolution,1024);
        EXPECT_EQ(s.updateBudget,17);
        EXPECT_EQ(s.probeMemoryMB,3);
        EXPECT_EQ(s.cine.volumeSteps,13);
        s.elevation=18;
        entt::registry edited,reopened;
        edited.ctx().insert_or_assign(s);
        ASSERT_TRUE(SceneSerializer::fromJson(reopened, SceneSerializer::toJson(edited)));
        const auto saved=core::writeLighting(reopened.ctx().get<LightingSettings>());
        EXPECT_FALSE(saved.at("environment").contains("preset"));
        EXPECT_EQ(saved,core::writeLighting(s));
    }
}

TEST(EnvironmentLighting, LegacyDefaultsAndPartialCommandsAreBounded) {
    auto s=core::readLighting({{"azimuth",20}});
    EXPECT_FALSE(s.environment.enabled);
    DirectX::XMFLOAT4 packed[8]{};
    prepareEnvironment(s,packed);
    EXPECT_EQ(packed[0].x,0.f);
    EXPECT_EQ(packed[0].z,0.f);
    EXPECT_EQ(packed[2].w,0.f);
    const auto zenith=s.environment.zenith;
    s=core::readLighting({{"environment",{{"preset",8},{"bounce",1e30},{"phase",3},
        {"zenith",{.5,"bad",0}},{"stars",-100},{"moonVisible","yes"},{"moonDiameter",0}}}},s);
    EXPECT_EQ(s.azimuth,20.f);
    EXPECT_FALSE(s.environment.enabled);
    EXPECT_EQ(s.environment.bounce,2);
    EXPECT_EQ(s.environment.phase,1.f);
    EXPECT_EQ(s.environment.stars,0.f);
    EXPECT_EQ(s.environment.zenith,zenith);
    EXPECT_EQ(s.environment.moonDiameter,.1f);
}

TEST(EnvironmentLighting, LunarDiskAndIrradianceAreIndependent) {
    LightingSettings s;
    s.applyEnvironment(4);
    auto& e=s.environment;
    e.moonAzimuth=90;
    e.moonElevation=30;
    e.phase=.5f;
    e.moonVisible=false;
    DirectX::XMFLOAT4 packed[8]{};
    prepareEnvironment(s,packed);
    EXPECT_TRUE(s.moonCastsShadows());
    EXPECT_EQ(packed[0].y,1.f);
    EXPECT_NEAR(packed[1].x,0.f,.0001f);
    EXPECT_NEAR(packed[1].y,.5f,.0001f);
    EXPECT_NEAR(packed[1].z,.8660254f,.0001f);
    EXPECT_FLOAT_EQ(packed[2].w,.5f*e.moonIntensity);
    EXPECT_EQ(packed[6].z,0.f);
    e.moonLighting=false;
    e.moonVisible=true;
    prepareEnvironment(s,packed);
    EXPECT_FALSE(s.moonCastsShadows());
    EXPECT_EQ(packed[2].w,0.f);
    EXPECT_GT(packed[6].z,0.f);
    e.moonLighting=true;
    e.moonElevation=-10;
    prepareEnvironment(s,packed);
    EXPECT_FALSE(s.moonCastsShadows());
    EXPECT_EQ(packed[2].w,0.f);
    EXPECT_EQ(packed[6].z,0.f);
}

TEST(EnvironmentLighting, TwilightIsMonotoneAndNoSolarLightSurvivesAtNight) {
    LightingSettings s;
    s.applyEnvironment(1);
    float previous=0;
    for (int i=30;i>=-120;--i) {
        s.elevation=i*.1f;
        float weight=s.nightWeight();
        EXPECT_GE(weight,previous);
        EXPECT_LT(weight-previous,.016f);
        previous=weight;
    }
    EXPECT_EQ(previous,1.f);
    for (bool physical : {false,true}) {
        s.cine.atmosphere=physical;
        DirectX::XMFLOAT4 cine[24]{},sun{1,1,1,1},sky{1,1,1,1};
        prepareAtmosphere(s,0,0,cine,sun,sky);
        EXPECT_EQ(sun.x+sun.y+sun.z,0.f);
        EXPECT_GT(sky.z,sky.x);
        EXPECT_GT(sky.z,0.f);
    }
}
