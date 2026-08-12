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
