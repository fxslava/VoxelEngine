#include "scene/maskBinding.h"
#include "scene/sceneSerializer.h"
#include "scene/sceneSnapshot.h"
#include "geometry/library.h"
#include "scene/lightingJson.h"

#include "core/logger.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include "scene/uuid.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {
    float readFloat(const json& node, const char* key, float fallback) {
        const auto it = node.find(key);
        return (it != node.end() && it->is_number()) ? it->get<float>() : fallback;
    }

    bool readBool(const json& node, const char* key, bool fallback) {
        const auto it = node.find(key);
        return (it != node.end() && it->is_boolean()) ? it->get<bool>() : fallback;
    }

    uint32_t readUint(const json& node, const char* key, uint32_t fallback) {
        const auto it = node.find(key);
        return (it != node.end() && it->is_number_unsigned()) ? it->get<uint32_t>() : fallback;
    }

    int32_t readInt(const json& node, const char* key, int32_t fallback) {
        const auto it = node.find(key);
        return (it != node.end() && it->is_number_integer()) ? it->get<int32_t>() : fallback;
    }

    std::string readString(const json& node, const char* key, const std::string& fallback = {}) {
        const auto it = node.find(key);
        return (it != node.end() && it->is_string()) ? it->get<std::string>() : fallback;
    }

    json writeFloat3(const DirectX::XMFLOAT3& v) {
        return json::array({ v.x, v.y, v.z });
    }

    json writeFloat4(const DirectX::XMFLOAT4& v) {
        return json::array({ v.x, v.y, v.z, v.w });
    }

    DirectX::XMFLOAT3 readFloat3(const json& node, const char* key, const DirectX::XMFLOAT3& fallback) {
        const auto it = node.find(key);
        if (it == node.end() || !it->is_array() || it->size() != 3) return fallback;

        DirectX::XMFLOAT3 result = fallback;
        if ((*it)[0].is_number()) result.x = (*it)[0].get<float>();
        if ((*it)[1].is_number()) result.y = (*it)[1].get<float>();
        if ((*it)[2].is_number()) result.z = (*it)[2].get<float>();
        return result;
    }

    DirectX::XMFLOAT4 readFloat4(const json& node, const char* key, const DirectX::XMFLOAT4& fallback) {
        const auto it = node.find(key);
        if (it == node.end() || !it->is_array() || it->size() != 4) return fallback;

        DirectX::XMFLOAT4 result = fallback;
        for (int i = 0; i < 4; ++i) {
            if (!(*it)[i].is_number()) continue;
            (&result.x)[i] = (*it)[i].get<float>();
        }
        return result;
    }
}

namespace core {
    static entt::entity readEntityRecord(entt::registry& registry, const json& record);
    static size_t migrateLegacyCsgStack(entt::registry& registry);

    static bool writeEntityRecord(const entt::registry& registry, entt::entity entity, json& record) {
        {
            bool wroteAnything = false;

            if (const auto* uuid = registry.try_get<UUIDComponent>(entity)) {
                if (uuid->value != 0) {
                    record["uuid"] = uuidToString(uuid->value);
                }
            }

            if (const auto* name = registry.try_get<NameComponent>(entity)) {
                record["name"] = name->name;
                wroteAnything = true;
            }

            if (const auto* tf = registry.try_get<transform>(entity)) {
                record["transform"] = {
                    { "position", writeFloat3(tf->position) },
                    { "rotation", writeFloat3(tf->rotation) },
                    { "scale",    writeFloat3(tf->scale) }
                };
                wroteAnything = true;
            }

            if (const auto* shape = registry.try_get<VoxelMeshComponent>(entity)) {
                if (shape->mesh) record["meshSolid"] = shape->mesh->id;
            }
            if (const auto* mesh = registry.try_get<MeshAssetComponent>(entity)) {
                record["mesh"] = {
                    { "meshUri",   mesh->meshUri },
                    { "albedoUri", mesh->albedoUri },
                    { "baseColor", writeFloat4(mesh->baseColor) },
                    { "roughness", mesh->roughness },
                    { "metallic",  mesh->metallic }
                };
                wroteAnything = true;
            }

            if (const auto* material = registry.try_get<MaterialAssetComponent>(entity)) {
                record["material"] = {
                    { "materialUri",  material->materialUri },
                    { "albedoUri",    material->inlineMaterial.albedoUri },
                    { "normalUri",    material->inlineMaterial.normalUri },
                    { "roughnessUri", material->inlineMaterial.roughnessUri },
                    { "emissiveUri", material->inlineMaterial.emissiveUri },
                    { "baseColor",    writeFloat4(material->inlineMaterial.baseColor) },
                    { "emissive",     writeFloat3(material->inlineMaterial.emissive) },
                    { "roughness",    material->inlineMaterial.roughness },
                    { "metallic",     material->inlineMaterial.metallic },
                    { "roughnessChannel", static_cast<uint32_t>(material->inlineMaterial.roughnessChannel) },
                    { "metallicChannel",  static_cast<uint32_t>(material->inlineMaterial.metallicChannel) }
                };
                wroteAnything = true;
            }

            if (const auto* body = registry.try_get<RigidBodyComponent>(entity)) {
                record["rigidBody"] = {
                    { "shape",           static_cast<int>(body->shape) },
                    { "isStatic",        body->isStatic },
                    { "autoFitCollider", body->autoFitCollider },
                    { "halfExtents",     writeFloat3(body->halfExtents) },
                    { "radius",          body->radius },
                    { "halfHeight",      body->halfHeight },
                    { "mass",            body->mass },
                    { "friction",        body->friction },
                    { "restitution",     body->restitution },
                    { "gravityFactor",   body->gravityFactor }
                };
                wroteAnything = true;
            }

            if (const auto* light = registry.try_get<PointLightComponent>(entity)) {
                record["pointLight"] = {
                    { "color",     writeFloat3(light->color) },
                    { "intensity", light->intensity },
                    { "radius",    light->radius }
                };
                wroteAnything = true;
            }

            if (const auto* rock = registry.try_get<VoxelRockComponent>(entity)) {
                record["voxelRock"] = {
                    { "radius",         rock->radius },
                    { "ridgeAmplitude", rock->ridgeAmplitude },
                    { "noiseFrequency", rock->noiseFrequency },
                    { "warpStrength",   rock->warpStrength },
                    { "octaves",        rock->octaves },
                    { "seed",           rock->seed },
                    { "blendRadius",    rock->blendRadius },
                    { "blendMode",      static_cast<uint32_t>(rock->blendMode) },
                    { "layerOrder",     rock->layerOrder }
                };
                wroteAnything = true;
            }

            if (const auto* sphere = registry.try_get<VoxelSphereComponent>(entity)) {
                record["voxelSphere"] = {
                    { "radius",       sphere->radius },
                    { "centreOffset", writeFloat3(sphere->centreOffset) },
                    { "blendRadius",  sphere->blendRadius },
                    { "blendMode",    static_cast<uint32_t>(sphere->blendMode) },
                    { "layerOrder",   sphere->layerOrder }
                };
                wroteAnything = true;
            }

            if (const auto* cave = registry.try_get<VoxelCaveComponent>(entity)) {
                record["voxelCave"] = {
                    { "radius",       cave->radius },
                    { "centreOffset", writeFloat3(cave->centreOffset) },
                    { "blendRadius",  cave->blendRadius },
                    { "blendMode",    static_cast<uint32_t>(cave->blendMode) },
                    { "layerOrder",   cave->layerOrder }
                };
                wroteAnything = true;
            }

            if (const auto* node = registry.try_get<VoxelNodeComponent>(entity)) {
                record["voxelNode"] = {
                    { "enabled",  node->enabled },
                    { "expanded", node->expandedInOutliner },
                    { "locked", node->locked },
                    { "group", node->group },
                    { "profileOnly", node->profileOnly },
                    { "parentGroup", uuidToString(node->parentGroup) }
                };
                wroteAnything = true;
            }

            if (const auto* layer = registry.try_get<ProceduralLayerComponent>(entity)) {
                record["proceduralLayer"] = {
                    { "blendMode",   static_cast<uint32_t>(layer->blendMode) },
                    { "blendRadius", layer->blendRadius },
                    { "content",     uuidToString(layer->content) },
                    { "layerOrder",  layer->layerOrder }
                };
                wroteAnything = true;
            }

            if (const auto* op = registry.try_get<VoxelOperatorComponent>(entity)) {
                record["voxelOperator"] = {
                    { "op",          static_cast<uint32_t>(op->op) },
                    { "operandA",    uuidToString(op->operandA) },
                    { "operandB",    uuidToString(op->operandB) },
                    { "blendRadius", op->blendRadius }
                };
                wroteAnything = true;
            }

            if (const auto* primitive = registry.try_get<VoxelPrimitiveComponent>(entity)) {
                record["voxelPrimitive"] = {
                    { "kind", static_cast<uint32_t>(primitive->kind) }
                };
                wroteAnything = true;
            }

            if (const auto* box = registry.try_get<VoxelBoxComponent>(entity)) {
                record["voxelBox"] = {
                    { "extents",      writeFloat3(box->extents) },
                    { "cornerRadius", box->cornerRadius },
                    { "centreOffset", writeFloat3(box->centreOffset) }
                };
                wroteAnything = true;
            }

            if (const auto* cylinder = registry.try_get<VoxelCylinderComponent>(entity)) {
                record["voxelCylinder"] = {
                    { "radius",       cylinder->radius },
                    { "height",       cylinder->height },
                    { "cornerRadius", cylinder->cornerRadius },
                    { "centreOffset", writeFloat3(cylinder->centreOffset) }
                };
                wroteAnything = true;
            }

            if (const auto* cone = registry.try_get<VoxelConeComponent>(entity)) {
                record["voxelCone"] = {
                    { "lowerRadius", cone->lowerRadius },
                    { "upperRadius", cone->upperRadius },
                    { "height", cone->height },
                    { "centreOffset", writeFloat3(cone->centreOffset) }
                };
                wroteAnything = true;
            }

            if (const auto* path = registry.try_get<VoxelSplineComponent>(entity)) {
                json points = json::array();
                for (const auto& p : path->points)
                    points.push_back({{"position",writeFloat3(p.position)}, {"tangent",writeFloat3(p.tangent)},
                        {"width",p.width}, {"height",p.height}, {"radius",p.radius}, {"roll",p.roll}});
                record["voxelSpline"] = {
                    {"points",std::move(points)}, {"smooth",path->smooth}, {"closed",path->closed},
                    {"profile",static_cast<uint32_t>(path->profile)}, {"cornerRadius",path->cornerRadius},
                    {"topRatio",path->topRatio}, {"thickness",path->thickness}, {"rotation",path->rotation},
                    {"scaleX",path->scale.x}, {"scaleY",path->scale.y},
                    {"offsetX",path->offset.x}, {"offsetY",path->offset.y},
                    {"profileUuid",uuidToString(path->profileUuid)}, {"sliceOrigin",writeFloat3(path->sliceOrigin)},
                    {"sliceRotation",writeFloat3(path->sliceRotation)}
                };
                wroteAnything = true;
            }

            if (const auto* torus = registry.try_get<VoxelTorusComponent>(entity)) {
                record["voxelTorus"] = {
                    { "majorRadius", torus->majorRadius },
                    { "minorRadius", torus->minorRadius },
                    { "centreOffset", writeFloat3(torus->centreOffset) }
                };
                wroteAnything = true;
            }

            if (const auto* capsule = registry.try_get<VoxelCapsuleComponent>(entity)) {
                record["voxelCapsule"] = {
                    { "radius",       capsule->radius },
                    { "height",       capsule->height },
                    { "centreOffset", writeFloat3(capsule->centreOffset) }
                };
                wroteAnything = true;
            }

            if (const auto* layer = registry.try_get<VoxelLayerComponent>(entity)) {
                record["voxelLayer"] = {
                    { "source",            static_cast<uint32_t>(layer->source) },
                    { "bandMetres",        layer->bandMetres },
                    { "lodMask",           layer->lodMask },
                    { "contentGeneration", layer->contentGeneration }
                };
                wroteAnything = true;
            }

            if (const auto* heightmap = registry.try_get<VoxelHeightmapComponent>(entity)) {
                record["voxelHeightmap"] = {
                    { "uri",          heightmap->heightmapUri },
                    { "width",        heightmap->heightmapWidth },
                    { "height",       heightmap->heightmapHeight },
                    { "amplitude",    heightmap->amplitude },
                    { "baseHeight",   heightmap->baseHeight },
                    { "footprintMin", writeFloat3(heightmap->footprintMin) },
                    { "footprintMax", writeFloat3(heightmap->footprintMax) },
                    { "blendRadius",  heightmap->blendRadius },
                    { "layerOrder",   heightmap->layerOrder },
                    { "blendOp",      heightmap->blendOp },
                    { "materialId",   heightmap->materialId }
                };
                wroteAnything = true;
            }

            return wroteAnything;
        }
    }

    static json writeVoxelWorld(const GlobalVoxelSettings& settings) {
        return json::object({
            { "worldMin",        writeFloat3(settings.worldMin) },
            { "worldMax",        writeFloat3(settings.worldMax) },
            { "gridX",           settings.gridX },
            { "gridY",           settings.gridY },
            { "gridZ",           settings.gridZ },
            { "heightmapUri",    settings.heightmapUri },
            { "heightmapWidth",  settings.heightmapWidth },
            { "heightmapHeight", settings.heightmapHeight },
            { "terrainHeight",   settings.terrainHeightMetres },
            { "renderMode",           static_cast<uint32_t>(settings.renderMode) },
            { "streamingRadius",      settings.streamingRadius },
            { "streamingEvictMargin", settings.streamingEvictMargin },
            { "streamingEnabled",     settings.streamingEnabled },
            { "meshCacheBudgetMB",    settings.meshCacheBudgetMB },
            { "lod0MaxDistance",      settings.lod0MaxDistance },
            { "lod1MaxDistance",      settings.lod1MaxDistance }
        });
    }

    static GlobalVoxelSettings readVoxelWorld(const json& node) {
        const GlobalVoxelSettings defaults;
        if (!node.is_object()) return defaults;

        GlobalVoxelSettings settings;
        settings.worldMin = readFloat3(node, "worldMin", defaults.worldMin);
        settings.worldMax = readFloat3(node, "worldMax", defaults.worldMax);

        settings.gridX = std::clamp(readUint(node, "gridX", defaults.gridX), kVoxelGridMin, kVoxelGridMax);
        settings.gridY = std::clamp(readUint(node, "gridY", defaults.gridY), kVoxelGridMin, kVoxelGridMax);
        settings.gridZ = std::clamp(readUint(node, "gridZ", defaults.gridZ), kVoxelGridMin, kVoxelGridMax);

        settings.heightmapUri        = readString(node, "heightmapUri");
        settings.heightmapWidth      = readUint(node, "heightmapWidth",  defaults.heightmapWidth);
        settings.heightmapHeight     = readUint(node, "heightmapHeight", defaults.heightmapHeight);
        settings.terrainHeightMetres = readFloat(node, "terrainHeight",  defaults.terrainHeightMetres);

        settings.renderMode = toVoxelRenderMode(
            readUint(node, "renderMode", static_cast<uint32_t>(defaults.renderMode)));

        settings.streamingRadius = std::clamp(
            readFloat(node, "streamingRadius", defaults.streamingRadius),
            kStreamingRadiusMin, kStreamingRadiusMax);
        settings.streamingEvictMargin = std::clamp(
            readFloat(node, "streamingEvictMargin", defaults.streamingEvictMargin),
            kStreamingEvictMarginMin, kStreamingEvictMarginMax);
        settings.streamingEnabled = readBool(node, "streamingEnabled", defaults.streamingEnabled);

        settings.meshCacheBudgetMB = std::clamp(
            readUint(node, "meshCacheBudgetMB", defaults.meshCacheBudgetMB),
            kMeshCacheBudgetMinMB, kMeshCacheBudgetMaxMB);

        settings.lod0MaxDistance = std::clamp(
            readFloat(node, "lod0MaxDistance", defaults.lod0MaxDistance),
            kLodRingDistanceMin, kLodRingDistanceMax);
        settings.lod1MaxDistance = std::clamp(
            readFloat(node, "lod1MaxDistance", defaults.lod1MaxDistance),
            kLodRingDistanceMin, kLodRingDistanceMax);

        settings.lod1MaxDistance = std::max(settings.lod1MaxDistance, settings.lod0MaxDistance);

        return settings;
    }

    constexpr char kBase64Alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    std::string encodeBase64(const uint8_t* data, size_t bytes) {
        std::string out;
        out.reserve(((bytes + 2) / 3) * 4);

        size_t i = 0;
        for (; i + 2 < bytes; i += 3) {
            const uint32_t triple = (uint32_t(data[i]) << 16) | (uint32_t(data[i + 1]) << 8) | data[i + 2];
            out += kBase64Alphabet[(triple >> 18) & 0x3F];
            out += kBase64Alphabet[(triple >> 12) & 0x3F];
            out += kBase64Alphabet[(triple >>  6) & 0x3F];
            out += kBase64Alphabet[ triple        & 0x3F];
        }

        if (i < bytes) {
            const size_t remaining = bytes - i;
            uint32_t triple = uint32_t(data[i]) << 16;
            if (remaining == 2) triple |= uint32_t(data[i + 1]) << 8;

            out += kBase64Alphabet[(triple >> 18) & 0x3F];
            out += kBase64Alphabet[(triple >> 12) & 0x3F];
            out += (remaining == 2) ? kBase64Alphabet[(triple >> 6) & 0x3F] : '=';
            out += '=';
        }

        return out;
    }

    bool decodeBase64(const std::string& text, std::vector<uint8_t>& out) {
        auto valueOf = [](char c) -> int {
            if (c >= 'A' && c <= 'Z') return c - 'A';
            if (c >= 'a' && c <= 'z') return c - 'a' + 26;
            if (c >= '0' && c <= '9') return c - '0' + 52;
            if (c == '+') return 62;
            if (c == '/') return 63;
            return -1;
        };

        out.clear();
        if (text.size() % 4 != 0) return false;
        out.reserve((text.size() / 4) * 3);

        for (size_t i = 0; i < text.size(); i += 4) {
            const bool pad2 = (text[i + 2] == '=');
            const bool pad3 = (text[i + 3] == '=');

            if ((pad2 || pad3) && i + 4 != text.size()) return false;
            if (pad2 && !pad3) return false;

            const int v0 = valueOf(text[i]);
            const int v1 = valueOf(text[i + 1]);
            const int v2 = pad2 ? 0 : valueOf(text[i + 2]);
            const int v3 = pad3 ? 0 : valueOf(text[i + 3]);
            if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return false;

            const uint32_t triple = (uint32_t(v0) << 18) | (uint32_t(v1) << 12)
                                  | (uint32_t(v2) <<  6) |  uint32_t(v3);

            out.push_back(uint8_t((triple >> 16) & 0xFF));
            if (!pad2) out.push_back(uint8_t((triple >> 8) & 0xFF));
            if (!pad3) out.push_back(uint8_t(triple & 0xFF));
        }

        return true;
    }

    static json writeSculptLayer(const SculptLayerData& sculpt) {
        return json::object({
            { "minX",       sculpt.minX },
            { "minZ",       sculpt.minZ },
            { "maxX",       sculpt.maxX },
            { "maxZ",       sculpt.maxZ },
            { "resolution", sculpt.resolution },
            { "deltas",     encodeBase64(reinterpret_cast<const uint8_t*>(sculpt.deltas.data()),
                                         sculpt.deltas.size() * sizeof(float)) }
        });
    }

    static SculptLayerData readSculptLayer(const json& node) {
        SculptLayerData sculpt;
        if (!node.is_object()) return sculpt;

        sculpt.minX       = readInt (node, "minX", 0);
        sculpt.minZ       = readInt (node, "minZ", 0);
        sculpt.maxX       = readInt (node, "maxX", 0);
        sculpt.maxZ       = readInt (node, "maxZ", 0);
        sculpt.resolution = readUint(node, "resolution", 0u);

        std::vector<uint8_t> bytes;
        if (!decodeBase64(readString(node, "deltas"), bytes)) {
            LOG_ERROR("[SceneSerializer] The sculpt layer blob is malformed; the strokes are "
                      "dropped and the terrain loads from its procedural layers alone.");
            return SculptLayerData{};
        }

        if (bytes.size() % sizeof(float) != 0) {
            LOG_ERROR("[SceneSerializer] The sculpt layer blob is {} bytes, not a whole number "
                      "of floats; the strokes are dropped.", bytes.size());
            return SculptLayerData{};
        }

        const size_t expected = static_cast<size_t>(sculpt.width()) * sculpt.height();
        const size_t actual   = bytes.size() / sizeof(float);

        if (expected == 0 || actual != expected) {
            LOG_ERROR("[SceneSerializer] The sculpt layer claims a {}x{} rect but carries {} "
                      "floats; the strokes are dropped.",
                      sculpt.width(), sculpt.height(), actual);
            return SculptLayerData{};
        }

        sculpt.deltas.resize(actual);
        std::memcpy(sculpt.deltas.data(), bytes.data(), bytes.size());

        sculpt.replayed = false;
        return sculpt;
    }

    GlobalVoxelSettings SceneSerializer::voxelSettingsOf(const entt::registry& registry) {
        const GlobalVoxelSettings* stored = registry.ctx().find<GlobalVoxelSettings>();
        return stored ? *stored : GlobalVoxelSettings{};
    }

    void SceneSerializer::setVoxelSettings(entt::registry& registry, const GlobalVoxelSettings& settings) {
        registry.ctx().insert_or_assign(settings);
    }

    SceneSnapshot captureScene(const entt::registry& registry, const std::string& sceneName) {
        json entities = json::array();

        for (const entt::entity entity : registry.view<entt::entity>()) {
            json record = json::object();
            if (writeEntityRecord(registry, entity, record)) {
                entities.push_back(std::move(record));
            }
        }

        json document = {
            { "format",     "dx12engine.scene" },
            { "version",    SceneSerializer::kFormatVersion },
            { "name",       sceneName },
            { "voxelWorld", writeVoxelWorld(SceneSerializer::voxelSettingsOf(registry)) },
            { "entities",   std::move(entities) }
        };

        if (const auto* binding = registry.ctx().find<masks::Binding>()) {
            document["voxelMasks"] = {{"file",binding->file}, {"channelNames",binding->channelNames}};
            if (binding->snapshot) document["voxelMasks"]["snapshot"] = true;
        }

        if (const auto* color = registry.ctx().find<masks::ColorBinding>()) {
            document["voxelColormap"] = {{"version",1}, {"file",color->file}, {"fallback",color->fallback}};
            if (color->snapshot) document["voxelColormap"]["snapshot"] = true;
        }

        const auto* lighting = registry.ctx().find<LightingSettings>();
        document["lighting"] = writeLighting(lighting ? *lighting : LightingSettings{});

        if (const SculptLayerData* sculpt = registry.ctx().find<SculptLayerData>()) {
            if (!sculpt->isEmpty()) {
                document["sculptLayer"] = writeSculptLayer(*sculpt);
            }
        }

        SceneSnapshot snapshot{std::move(document), {}};
        if (const auto* library = registry.ctx().find<geometry::Library>())
            snapshot.geometry = *library;
        return snapshot;
    }

    std::string SceneSerializer::toJson(const entt::registry& registry, const std::string& sceneName) {
        auto snapshot = captureScene(registry,sceneName);
        snapshot.encodeGeometry();
        return snapshot.document.dump(2);
    }

    bool SceneSerializer::fromJson(entt::registry& registry, const std::string& text) {
        const json document = json::parse(text, nullptr,  false);

        if (document.is_discarded() || !document.is_object()) {
            LOG_ERROR("[Scene] Not valid JSON — load aborted, current scene left untouched.");
            return false;
        }

        const auto versionIt = document.find("version");
        const int version = (versionIt != document.end() && versionIt->is_number_integer())
                          ? versionIt->get<int>() : 0;
        if (version > kFormatVersion) {
            LOG_WARN("[Scene] File is format v{} but this build understands v{} — "
                     "unknown fields will be dropped.", version, kFormatVersion);
        }

        const auto entitiesIt = document.find("entities");
        if (entitiesIt == document.end() || !entitiesIt->is_array()) {
            LOG_ERROR("[Scene] No 'entities' array — load aborted.");
            return false;
        }

        geometry::Library geometryAssets;
        if (const auto assets = document.find("geometry"); assets != document.end()) {
            if (!assets->is_object()) return false;
            for (auto it = assets->begin(); it != assets->end(); ++it) {
                geometry::Mesh mesh;
                geometry::MeshReport report;
                if (!geometry::decodeMesh(it.value(), mesh, report) || it.key() != mesh.id) {
                    LOG_ERROR("[Scene] Invalid embedded geometry {}. {}", it.key(), report.error);
                    return false;
                }
                geometryAssets.add(std::move(mesh));
            }
        }
        for (const auto& record : *entitiesIt) {
            const auto shape = record.find("voxelPrimitive");
            const bool solid = shape != record.end() && shape->is_object() &&
                readUint(*shape, "kind", 0) == static_cast<uint32_t>(VoxelPrimitiveKind::Mesh);
            if (solid != record.contains("meshSolid")) return false;
            if (solid) {
                const auto asset = geometryAssets.find(readString(record, "meshSolid"));
                if (!asset || !asset->solid) return false;
            }
            if (const auto it = record.find("mesh"); it != record.end() && it->is_object()) {
                const auto uri = readString(*it, "meshUri");
                if (uri.compare(0, 11, "geometry://") == 0 && !geometryAssets.resolve(uri)) return false;
            }
        }

        // A bad imported path must not clear the open scene or leave an
        // empty knot vector for the inspector. Validate before mutation.
        for (const auto& record : *entitiesIt) {
            const auto path=record.find("voxelSpline");
            if (path==record.end()) continue;
            const auto pts=path->find("points");
            const auto kind=readInt(*path,"profile",0);
            if (!path->is_object() || pts==path->end() || !pts->is_array() ||
                pts->size()<(readBool(*path,"closed",false) ? 3u : 2u) || pts->size()>65536 ||
                kind<0 || kind>=static_cast<int>(SplineProfile::Count)) return false;
            for (const auto& knot:*pts) {
                if (!knot.is_object() || !knot.contains("position")) return false;
                for (const char* key:{"position","tangent"}) {
                    const auto v=knot.find(key);
                    if (v==knot.end()) continue;
                    if (!v->is_array() || v->size()!=3) return false;
                    for (const auto& a:*v)
                        if (!a.is_number() || !std::isfinite(a.get<float>())) return false;
                }
            }
        }

        masks::Binding binding;
        if (const auto mask = document.find("voxelMasks"); mask != document.end()) {
            if (!mask->is_object() || !mask->contains("file") || !mask->at("file").is_string() ||
                !mask->contains("channelNames") || !mask->at("channelNames").is_array() ||
                mask->at("channelNames").size()>256 ||
                (mask->contains("snapshot") && !mask->at("snapshot").is_boolean())) return false;
            binding.file = mask->at("file").get<std::string>();
            binding.snapshot = mask->value("snapshot",false);
            if (binding.file.size()>180 || std::filesystem::path(binding.file).extension()!=".vvm" ||
                binding.file.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
                    != std::string::npos || (binding.snapshot && binding.file!="masks.vvm")) return false;
            for (const auto& name:mask->at("channelNames")) {
                if (!name.is_string() || name.get_ref<const std::string&>().size()>128) return false;
                binding.channelNames.push_back(name.get<std::string>());
            }
        }

        masks::ColorBinding color;
        if (const auto map=document.find("voxelColormap"); map!=document.end()) {
            if (!map->is_object() || !map->contains("version") || !map->at("version").is_number_integer() ||
                map->at("version")!=1 || !map->contains("file") || !map->at("file").is_string() ||
                !map->contains("fallback") || !map->at("fallback").is_array() || map->at("fallback").size()!=3 ||
                (map->contains("snapshot") && !map->at("snapshot").is_boolean())) return false;
            color.file=map->at("file").get<std::string>();
            color.snapshot=map->value("snapshot",false);
            if (color.file.size()>180 ||
                color.file.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
                    != std::string::npos || std::filesystem::path(color.file).extension()!=".vvc" ||
                (color.snapshot && color.file!="colormap.vvc")) return false;
            for (size_t i=0;i<3;++i) {
                const auto& channel=map->at("fallback").at(i);
                if (!channel.is_number() || channel<0 || channel>1) return false;
                color.fallback[i]=channel.get<float>();
            }
        }

        registry.clear();
        registry.ctx().insert_or_assign(std::move(geometryAssets));
        registry.ctx().erase<masks::ColorBinding>();
        if (!color.file.empty()) registry.ctx().insert_or_assign(std::move(color));
        registry.ctx().erase<masks::Binding>();
        if (!binding.file.empty()) registry.ctx().insert_or_assign(std::move(binding));

        const auto voxelIt = document.find("voxelWorld");
        setVoxelSettings(registry, readVoxelWorld(voxelIt != document.end() ? *voxelIt : json{}));

        const auto lightingIt = document.find("lighting");
        registry.ctx().insert_or_assign(lightingIt != document.end()
            ? readLighting(*lightingIt) : LightingSettings{});

        const auto sculptIt = document.find("sculptLayer");
        registry.ctx().insert_or_assign(
            readSculptLayer(sculptIt != document.end() ? *sculptIt : json{}));

        size_t mintedIdentities = 0;

        for (const json& record : *entitiesIt) {
            if (!record.is_object()) continue;
            if (readEntityRecord(registry, record) == entt::null) continue;

            if (uuidFromString(readString(record, "uuid")) == 0) ++mintedIdentities;
        }

        if (mintedIdentities > 0) {
            LOG_WARN("[Scene] {} carried no stable id and {} assigned one on load — "
                     "save the scene to make those ids permanent.",
                     mintedIdentities == 1 ? "1 entity"
                                           : std::to_string(mintedIdentities) + " entities",
                     mintedIdentities == 1 ? "was" : "were");
        }

        if (const size_t migrated = migrateLegacyCsgStack(registry); migrated > 0) {
            LOG_INFO("[Scene] Migrated {} modifier(s) from the flat CSG stack into the "
                     "expression tree. Save the scene to make that permanent.", migrated);
        }

        return true;
    }

    static size_t migrateLegacyCsgStack(entt::registry& registry) {
        if (registry.view<VoxelNodeComponent>().begin() != registry.view<VoxelNodeComponent>().end()) {
            return 0;
        }

        struct Legacy {
            entt::entity          entity;
            uint64_t              uuid;
            int32_t               layerOrder;
            VoxelBlendMode        blendMode;
            float                 blendRadius;
            VoxelPrimitiveKind    kind;
        };

        std::vector<Legacy> stack;

        for (const entt::entity entity : registry.view<VoxelRockComponent, UUIDComponent>()) {
            const auto& rock = registry.get<VoxelRockComponent>(entity);
            stack.push_back({ entity, registry.get<UUIDComponent>(entity).value,
                              rock.layerOrder, rock.blendMode, rock.blendRadius,
                              VoxelPrimitiveKind::Rock });
        }
        for (const entt::entity entity : registry.view<VoxelSphereComponent, UUIDComponent>()) {
            const auto& sphere = registry.get<VoxelSphereComponent>(entity);
            stack.push_back({ entity, registry.get<UUIDComponent>(entity).value,
                              sphere.layerOrder, sphere.blendMode, sphere.blendRadius,
                              VoxelPrimitiveKind::Sphere });
        }
        for (const entt::entity entity : registry.view<VoxelCaveComponent, UUIDComponent>()) {
            const auto& cave = registry.get<VoxelCaveComponent>(entity);
            stack.push_back({ entity, registry.get<UUIDComponent>(entity).value,
                              cave.layerOrder, cave.blendMode, cave.blendRadius,
                              VoxelPrimitiveKind::Sphere });
        }

        if (stack.empty()) return 0;

        std::sort(stack.begin(), stack.end(), [](const Legacy& a, const Legacy& b) {
            if (a.layerOrder != b.layerOrder) return a.layerOrder < b.layerOrder;
            return a.uuid < b.uuid;
        });

        for (const Legacy& legacy : stack) {
            registry.emplace_or_replace<VoxelNodeComponent>(legacy.entity, VoxelNodeComponent{});
            registry.emplace_or_replace<VoxelPrimitiveComponent>(
                legacy.entity, VoxelPrimitiveComponent{ legacy.kind });
        }

        uint64_t accumulator = stack.front().uuid;

        for (size_t i = 1; i < stack.size(); ++i) {
            const Legacy& legacy = stack[i];

            const entt::entity combiner = registry.create();
            const uint64_t combinerUuid = makeUUID();

            registry.emplace<UUIDComponent>(combiner, UUIDComponent{ combinerUuid });
            registry.emplace<NameComponent>(combiner, NameComponent{
                kVoxelBlendModeNames[static_cast<size_t>(legacy.blendMode)] });

            registry.emplace<transform>(combiner, transform{});
            registry.emplace<VoxelNodeComponent>(combiner, VoxelNodeComponent{});

            VoxelOperatorComponent op;
            op.op          = legacy.blendMode;
            op.blendRadius = legacy.blendRadius;
            op.operandA    = accumulator;
            op.operandB    = legacy.uuid;
            registry.emplace<VoxelOperatorComponent>(combiner, op);

            accumulator = combinerUuid;
        }

        const entt::entity layerEntity = registry.create();

        registry.emplace<UUIDComponent>(layerEntity, UUIDComponent{ makeUUID() });
        registry.emplace<NameComponent>(layerEntity, NameComponent{ "Procedural Layer" });
        registry.emplace<transform>(layerEntity, transform{});
        registry.emplace<VoxelNodeComponent>(layerEntity, VoxelNodeComponent{});

        ProceduralLayerComponent layer;
        layer.blendMode = VoxelBlendMode::Union;
        layer.content   = accumulator;
        registry.emplace<ProceduralLayerComponent>(layerEntity, layer);

        return stack.size();
    }

    static entt::entity readEntityRecord(entt::registry& registry, const json& record) {
        {
            if (!record.is_object()) return entt::null;

            const entt::entity entity = registry.create();

            uint64_t uuid = uuidFromString(readString(record, "uuid"));
            if (uuid == 0) uuid = makeUUID();
            registry.emplace<UUIDComponent>(entity, UUIDComponent{ uuid });

            registry.emplace<NameComponent>(entity, NameComponent{ readString(record, "name", "Entity") });

            if (const auto it = record.find("transform"); it != record.end() && it->is_object()) {
                transform tf;
                tf.position = readFloat3(*it, "position", { 0.0f, 0.0f, 0.0f });
                tf.rotation = readFloat3(*it, "rotation", { 0.0f, 0.0f, 0.0f });
                tf.scale    = readFloat3(*it, "scale",    { 1.0f, 1.0f, 1.0f });

                tf.currentMatrix  = tf.getMatrix();
                tf.previousMatrix = tf.currentMatrix;

                registry.emplace<transform>(entity, tf);
            }

            if (const auto it = record.find("mesh"); it != record.end() && it->is_object()) {
                MeshAssetComponent mesh;
                mesh.meshUri   = readString(*it, "meshUri");
                mesh.albedoUri = readString(*it, "albedoUri");
                mesh.baseColor = readFloat4(*it, "baseColor", mesh.baseColor);
                mesh.roughness = readFloat(*it, "roughness", mesh.roughness);
                mesh.metallic  = readFloat(*it, "metallic",  mesh.metallic);
                registry.emplace<MeshAssetComponent>(entity, std::move(mesh));
            }

            if (const auto it = record.find("material"); it != record.end() && it->is_object()) {
                MaterialAssetComponent material;
                material.materialUri = readString(*it, "materialUri");

                material.inlineMaterial.albedoUri    = readString(*it, "albedoUri");
                material.inlineMaterial.normalUri    = readString(*it, "normalUri");
                material.inlineMaterial.roughnessUri = readString(*it, "roughnessUri");
                material.inlineMaterial.emissiveUri = readString(*it, "emissiveUri");
                material.inlineMaterial.baseColor    = readFloat4(*it, "baseColor", material.inlineMaterial.baseColor);
                material.inlineMaterial.emissive     = readFloat3(*it, "emissive",  material.inlineMaterial.emissive);
                material.inlineMaterial.roughness    = readFloat(*it, "roughness",  material.inlineMaterial.roughness);
                material.inlineMaterial.metallic     = readFloat(*it, "metallic",   material.inlineMaterial.metallic);

                material.inlineMaterial.roughnessChannel = toTextureChannel(
                    readUint(*it, "roughnessChannel",
                             static_cast<uint32_t>(material.inlineMaterial.roughnessChannel)));
                material.inlineMaterial.metallicChannel = toTextureChannel(
                    readUint(*it, "metallicChannel",
                             static_cast<uint32_t>(material.inlineMaterial.metallicChannel)));

                registry.emplace<MaterialAssetComponent>(entity, std::move(material));
            }

            if (const auto it = record.find("rigidBody"); it != record.end() && it->is_object()) {
                RigidBodyComponent body;

                const auto shapeIt = it->find("shape");
                if (shapeIt != it->end() && shapeIt->is_number_integer()) {
                    const int shape = shapeIt->get<int>();

                    if (shape >= 0 && shape <= static_cast<int>(ColliderShape::Capsule)) {
                        body.shape = static_cast<ColliderShape>(shape);
                    }
                }

                body.isStatic        = readBool(*it, "isStatic", body.isStatic);
                body.autoFitCollider = readBool(*it, "autoFitCollider", body.autoFitCollider);
                body.halfExtents     = readFloat3(*it, "halfExtents", body.halfExtents);
                body.radius          = readFloat(*it, "radius", body.radius);
                body.halfHeight      = readFloat(*it, "halfHeight", body.halfHeight);
                body.mass            = readFloat(*it, "mass", body.mass);
                body.friction        = readFloat(*it, "friction", body.friction);
                body.restitution     = readFloat(*it, "restitution", body.restitution);
                body.gravityFactor   = readFloat(*it, "gravityFactor", body.gravityFactor);

                registry.emplace<RigidBodyComponent>(entity, body);
            }

            if (const auto it = record.find("pointLight"); it != record.end() && it->is_object()) {
                PointLightComponent light;
                light.color     = readFloat3(*it, "color", light.color);
                light.intensity = readFloat(*it, "intensity", light.intensity);
                light.radius    = readFloat(*it, "radius", light.radius);
                registry.emplace<PointLightComponent>(entity, light);
            }

            if (const auto it = record.find("voxelRock"); it != record.end() && it->is_object()) {
                VoxelRockComponent rock;
                rock.radius         = readFloat(*it, "radius",         rock.radius);
                rock.ridgeAmplitude = readFloat(*it, "ridgeAmplitude", rock.ridgeAmplitude);
                rock.noiseFrequency = readFloat(*it, "noiseFrequency", rock.noiseFrequency);
                rock.warpStrength   = readFloat(*it, "warpStrength",   rock.warpStrength);
                rock.blendRadius    = readFloat(*it, "blendRadius",    rock.blendRadius);
                rock.seed           = readUint(*it, "seed",    rock.seed);

                rock.octaves = std::clamp(readUint(*it, "octaves", rock.octaves), 1u, 8u);

                rock.blendMode  = toVoxelBlendMode(
                    readUint(*it, "blendMode", static_cast<uint32_t>(rock.blendMode)));
                rock.layerOrder = readInt(*it, "layerOrder", rock.layerOrder);

                registry.emplace<VoxelRockComponent>(entity, rock);
            }

            if (const auto it = record.find("voxelSphere"); it != record.end() && it->is_object()) {
                VoxelSphereComponent sphere;
                sphere.radius       = readFloat(*it, "radius", sphere.radius);
                sphere.centreOffset = readFloat3(*it, "centreOffset", sphere.centreOffset);
                sphere.blendRadius  = readFloat(*it, "blendRadius", sphere.blendRadius);
                sphere.blendMode    = toVoxelBlendMode(
                    readUint(*it, "blendMode", static_cast<uint32_t>(sphere.blendMode)));
                sphere.layerOrder   = readInt(*it, "layerOrder", sphere.layerOrder);
                registry.emplace<VoxelSphereComponent>(entity, sphere);
            }

            if (const auto it = record.find("voxelCave"); it != record.end() && it->is_object()) {
                VoxelCaveComponent cave;
                cave.radius       = readFloat(*it, "radius", cave.radius);
                cave.centreOffset = readFloat3(*it, "centreOffset", cave.centreOffset);
                cave.blendRadius  = readFloat(*it, "blendRadius", cave.blendRadius);
                cave.blendMode    = toVoxelBlendMode(
                    readUint(*it, "blendMode", static_cast<uint32_t>(cave.blendMode)));
                cave.layerOrder   = readInt(*it, "layerOrder", cave.layerOrder);
                registry.emplace<VoxelCaveComponent>(entity, cave);
            }

            if (const auto it = record.find("voxelNode"); it != record.end() && it->is_object()) {
                VoxelNodeComponent node;
                node.enabled            = readBool(*it, "enabled",  node.enabled);
                node.expandedInOutliner = readBool(*it, "expanded", node.expandedInOutliner);

                node.locked = readBool(*it, "locked", false);
                node.group = readBool(*it, "group", false);
                node.profileOnly = readBool(*it, "profileOnly", false);
                node.parentGroup = uuidFromString(readString(*it, "parentGroup"));
                registry.emplace<VoxelNodeComponent>(entity, node);
            }

            if (const auto it = record.find("proceduralLayer"); it != record.end() && it->is_object()) {
                ProceduralLayerComponent layer;

                layer.blendMode = toVoxelBlendMode(
                    readUint(*it, "blendMode", static_cast<uint32_t>(layer.blendMode)));
                layer.blendRadius = readFloat(*it, "blendRadius", layer.blendRadius);

                layer.content    = uuidFromString(readString(*it, "content"));
                layer.layerOrder = readInt(*it, "layerOrder", layer.layerOrder);

                registry.emplace<ProceduralLayerComponent>(entity, layer);
            }

            if (const auto it = record.find("voxelOperator"); it != record.end() && it->is_object()) {
                VoxelOperatorComponent op;
                op.op = toVoxelBlendMode(readUint(*it, "op", static_cast<uint32_t>(op.op)));

                op.operandA = uuidFromString(readString(*it, "operandA"));
                op.operandB = uuidFromString(readString(*it, "operandB"));

                op.blendRadius = readFloat(*it, "blendRadius", op.blendRadius);
                registry.emplace<VoxelOperatorComponent>(entity, op);
            }

            if (const auto it = record.find("voxelPrimitive"); it != record.end() && it->is_object()) {
                VoxelPrimitiveComponent primitive;
                primitive.kind = toVoxelPrimitiveKind(
                    readUint(*it, "kind", static_cast<uint32_t>(primitive.kind)));
                if (primitive.kind == VoxelPrimitiveKind::Mesh) {
                    const auto* library = registry.ctx().find<geometry::Library>();
                    auto asset = library ? library->find(readString(record, "meshSolid")) : nullptr;
                    if (!asset || !asset->solid) {
                        registry.destroy(entity);
                        return entt::null;
                    }
                    registry.emplace<VoxelMeshComponent>(entity, VoxelMeshComponent{asset});
                }
                registry.emplace<VoxelPrimitiveComponent>(entity, primitive);
            }

            if (const auto it = record.find("voxelBox"); it != record.end() && it->is_object()) {
                VoxelBoxComponent box;
                box.extents      = readFloat3(*it, "extents",      box.extents);
                box.cornerRadius = readFloat (*it, "cornerRadius", box.cornerRadius);
                box.centreOffset = readFloat3(*it, "centreOffset", box.centreOffset);
                registry.emplace<VoxelBoxComponent>(entity, box);
            }

            if (const auto it = record.find("voxelCylinder"); it != record.end() && it->is_object()) {
                VoxelCylinderComponent cylinder;
                cylinder.radius       = readFloat (*it, "radius",       cylinder.radius);
                cylinder.height       = readFloat (*it, "height",       cylinder.height);
                cylinder.cornerRadius = readFloat (*it, "cornerRadius", cylinder.cornerRadius);
                cylinder.centreOffset = readFloat3(*it, "centreOffset", cylinder.centreOffset);
                registry.emplace<VoxelCylinderComponent>(entity, cylinder);
            }

            if (const auto it = record.find("voxelCone"); it != record.end() && it->is_object()) {
                auto& cone = registry.emplace<VoxelConeComponent>(entity);
                cone.lowerRadius = readFloat(*it, "lowerRadius", cone.lowerRadius);
                cone.upperRadius = readFloat(*it, "upperRadius", cone.upperRadius);
                cone.height = readFloat(*it, "height", cone.height);
                cone.centreOffset = readFloat3(*it, "centreOffset", cone.centreOffset);
            }

            if (const auto it = record.find("voxelSpline"); it != record.end() && it->is_object()) {
                auto& path = registry.emplace<VoxelSplineComponent>(entity);
                path.smooth = readBool(*it,"smooth",true);
                path.closed = readBool(*it,"closed",false);
                const auto kind = static_cast<uint32_t>(readInt(*it,"profile",0));
                path.profile = static_cast<SplineProfile>(kind);
                path.cornerRadius = readFloat(*it,"cornerRadius",1);
                path.topRatio = readFloat(*it,"topRatio",.6f);
                path.thickness = readFloat(*it,"thickness",.5f);
                path.scale = {readFloat(*it,"scaleX",1),readFloat(*it,"scaleY",1)};
                path.offset = {readFloat(*it,"offsetX",0),readFloat(*it,"offsetY",0)};
                path.rotation = readFloat(*it,"rotation",0);
                path.profileUuid = uuidFromString(readString(*it,"profileUuid"));
                path.sliceOrigin = readFloat3(*it,"sliceOrigin",{});
                path.sliceRotation = readFloat3(*it,"sliceRotation",{});
                path.points.clear();
                const auto& points = it->at("points");
                for (const auto& value : points) {
                    auto& p = path.points.emplace_back();
                    p.position = readFloat3(value,"position",{});
                    p.tangent = readFloat3(value,"tangent",{});
                    p.width = readFloat(value,"width",8);
                    p.height = readFloat(value,"height",6);
                    p.radius = readFloat(value,"radius",4);
                    p.roll = readFloat(value,"roll",0);
                }
            }

            if (const auto it = record.find("voxelTorus"); it != record.end() && it->is_object()) {
                auto& torus = registry.emplace<VoxelTorusComponent>(entity);
                torus.majorRadius = readFloat(*it, "majorRadius", torus.majorRadius);
                torus.minorRadius = readFloat(*it, "minorRadius", torus.minorRadius);
                torus.centreOffset = readFloat3(*it, "centreOffset", torus.centreOffset);
            }

            if (const auto it = record.find("voxelCapsule"); it != record.end() && it->is_object()) {
                VoxelCapsuleComponent capsule;
                capsule.radius       = readFloat (*it, "radius",       capsule.radius);
                capsule.height       = readFloat (*it, "height",       capsule.height);
                capsule.centreOffset = readFloat3(*it, "centreOffset", capsule.centreOffset);
                registry.emplace<VoxelCapsuleComponent>(entity, capsule);
            }

            if (const auto it = record.find("voxelLayer"); it != record.end() && it->is_object()) {
                VoxelLayerComponent layer;
                layer.source = toVoxelLayerSource(
                    readUint(*it, "source", static_cast<uint32_t>(layer.source)));
                layer.bandMetres = readFloat(*it, "bandMetres", layer.bandMetres);
                layer.lodMask    = readUint (*it, "lodMask",    layer.lodMask);

                if (const auto generation = it->find("contentGeneration");
                    generation != it->end() && generation->is_number_unsigned()) {
                    layer.contentGeneration = generation->get<uint64_t>();
                }

                registry.emplace<VoxelLayerComponent>(entity, layer);
            }

            if (const auto it = record.find("voxelHeightmap"); it != record.end() && it->is_object()) {
                VoxelHeightmapComponent heightmap;
                heightmap.heightmapUri    = readString(*it, "uri");
                heightmap.heightmapWidth  = readUint(*it, "width",  heightmap.heightmapWidth);
                heightmap.heightmapHeight = readUint(*it, "height", heightmap.heightmapHeight);
                heightmap.amplitude       = readFloat(*it, "amplitude",  heightmap.amplitude);
                heightmap.baseHeight      = readFloat(*it, "baseHeight", heightmap.baseHeight);
                heightmap.footprintMin    = readFloat3(*it, "footprintMin", heightmap.footprintMin);
                heightmap.footprintMax    = readFloat3(*it, "footprintMax", heightmap.footprintMax);
                heightmap.blendRadius     = readFloat(*it, "blendRadius", heightmap.blendRadius);
                heightmap.layerOrder      = readInt (*it, "layerOrder",  heightmap.layerOrder);
                heightmap.materialId      = readUint(*it, "materialId",  heightmap.materialId);

                heightmap.blendOp = static_cast<uint32_t>(
                    toTerrainBlendOp(readUint(*it, "blendOp", heightmap.blendOp)));

                registry.emplace<VoxelHeightmapComponent>(entity, heightmap);
            }

            return entity;
        }
    }

    std::string SceneSerializer::entityToJson(const entt::registry& registry, entt::entity entity) {
        if (!registry.valid(entity)) return {};

        json record = json::object();
        if (!writeEntityRecord(registry, entity, record)) return {};

        return record.dump();
    }

    entt::entity SceneSerializer::entityFromJson(entt::registry& registry, const std::string& text) {
        if (text.empty()) return entt::null;

        const json record = json::parse(text, nullptr,  false);
        if (record.is_discarded()) {
            LOG_ERROR("[Scene] Entity record is not valid JSON — nothing recreated.");
            return entt::null;
        }

        return readEntityRecord(registry, record);
    }

    bool SceneSerializer::saveToFile(const entt::registry& registry,
                                     const std::string& path,
                                     const std::string& sceneName) {
        return writeJsonFile(path, toJson(registry, sceneName));
    }

    bool SceneSerializer::writeJsonFile(const std::string& path, const std::string& text) {
        std::error_code error;
        const std::filesystem::path target(path);
        if (target.has_parent_path()) {
            std::filesystem::create_directories(target.parent_path(), error);
        }

        std::ofstream file(target, std::ios::binary | std::ios::trunc);
        if (!file) {
            LOG_ERROR("[Scene] Cannot open '{}' for writing.", path);
            return false;
        }

        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        file.close();

        if (!file) {
            LOG_ERROR("[Scene] Write to '{}' failed.", path);
            return false;
        }

        LOG_INFO("[Scene] Saved '{}'.", path);
        return true;
    }

    bool SceneSerializer::loadFromFile(entt::registry& registry, const std::string& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            LOG_ERROR("[Scene] Cannot open '{}' for reading.", path);
            return false;
        }

        const std::streamsize size = file.tellg();
        if (size <= 0) {
            LOG_ERROR("[Scene] '{}' is empty.", path);
            return false;
        }

        file.seekg(0, std::ios::beg);

        std::string text(static_cast<size_t>(size), '\0');
        if (!file.read(text.data(), size)) {
            LOG_ERROR("[Scene] Read of '{}' failed.", path);
            return false;
        }

        if (!fromJson(registry, text)) {
            return false;
        }

        LOG_INFO("[Scene] Loaded '{}'.", path);
        return true;
    }
}
