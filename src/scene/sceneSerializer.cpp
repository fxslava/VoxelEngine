#include "scene/sceneSerializer.h"

#include "core/logger.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include "scene/uuid.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

    // ------------------------------------------------------------------------
    // Readers that cannot throw.
    //
    // Every field goes through one of these, so a hand-edited file with a
    // missing key, a null, or a string where a number belongs loads with that
    // one field defaulted instead of aborting the whole scene. nlohmann's
    // operator[] and get<T>() both throw on exactly those cases, and a scene
    // file is user-editable text -- being strict about it would mean a typo in
    // one entity loses the other fifty.
    // ------------------------------------------------------------------------
    float readFloat(const json& node, const char* key, float fallback) {
        const auto it = node.find(key);
        return (it != node.end() && it->is_number()) ? it->get<float>() : fallback;
    }

    bool readBool(const json& node, const char* key, bool fallback) {
        const auto it = node.find(key);
        return (it != node.end() && it->is_boolean()) ? it->get<bool>() : fallback;
    }

    // is_number_unsigned() rather than is_number_integer(): a hand-edited "-1"
    // would otherwise wrap to 4294967295 and reach the kernel as an octave count
    // it will happily loop on.
    uint32_t readUint(const json& node, const char* key, uint32_t fallback) {
        const auto it = node.find(key);
        return (it != node.end() && it->is_number_unsigned()) ? it->get<uint32_t>() : fallback;
    }

    // is_number_integer() rather than is_number_unsigned(), unlike readUint
    // above: the one field that uses this -- a layer's position in the
    // compositing stack -- is signed ON PURPOSE, so a layer can be pushed
    // beneath an existing base without renumbering everything above it. A "-1"
    // here is authored intent, not the hand-edit typo readUint guards against.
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

    // Defined below, next to its writing counterpart; declared here because
    // fromJson() is written above it and reads better in file order than in
    // dependency order.
    static entt::entity readEntityRecord(entt::registry& registry, const json& record);
    static size_t migrateLegacyCsgStack(entt::registry& registry);

    // ==========================================================================
    // ONE ENTITY
    //
    // Split out of toJson() rather than inlined there, because there are now two
    // callers and there must only ever be one enumeration of the components an
    // entity can carry. The second caller is the editor's undo history: deleting
    // an entity has to be reversible, which means capturing everything about it
    // that a save would capture -- and a bespoke "snapshot" struct next to this
    // list would be a copy that silently stops covering a component the day one
    // is added here.
    //
    // Returns false when the entity carries nothing worth writing, in which case
    // `record` is left as it was.
    // ==========================================================================
    static bool writeEntityRecord(const entt::registry& registry, entt::entity entity, json& record) {
        {
            bool wroteAnything = false;

            // Written first, and on its own it is not enough to keep an entity:
            // wroteAnything stays false here deliberately. An identity with
            // nothing attached to it describes no object, and letting it hold a
            // record alive would resurrect the empty outliner rows the
            // wroteAnything test exists to suppress.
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
                // TRS only. currentMatrix/previousMatrix are caches of exactly
                // this data plus one frame of history, and updateHistory()
                // regenerates both.
                record["transform"] = {
                    { "position", writeFloat3(tf->position) },
                    { "rotation", writeFloat3(tf->rotation) },
                    { "scale",    writeFloat3(tf->scale) }
                };
                wroteAnything = true;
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

            // Both halves are written every time, not just the active one. Which
            // is active is decided by whether materialUri is empty, and keeping
            // the inline values alongside a URI means detaching a material in the
            // editor -- clearing the URI -- has something to fall back to that is
            // not the default grey.
            if (const auto* material = registry.try_get<MaterialAssetComponent>(entity)) {
                record["material"] = {
                    { "materialUri",  material->materialUri },
                    { "albedoUri",    material->inlineMaterial.albedoUri },
                    { "normalUri",    material->inlineMaterial.normalUri },
                    { "roughnessUri", material->inlineMaterial.roughnessUri },
                    { "baseColor",    writeFloat4(material->inlineMaterial.baseColor) },
                    { "emissive",     writeFloat3(material->inlineMaterial.emissive) },
                    { "roughness",    material->inlineMaterial.roughness },
                    { "metallic",     material->inlineMaterial.metallic },

                    // Channel routing for the packed map above, as indices --
                    // 0=R, 1=G, 2=B, 3=A. glTF's packing is 1 and 2.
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

            // The rock is authored data, not a cache of one: the density it
            // writes into the world is rebuilt from these numbers plus the
            // transform every time the scene is opened, so this record is the
            // only place the edit survives.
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

            // Same reasoning as the rock above: authored data, not a cache. The
            // density is re-stamped from these numbers on every open.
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

            // The subtractive one. Written under its OWN key rather than as a
            // flag on voxelSphere, even though the fields match: the two reach
            // opposite CSG operators, and a scene whose caves were stored as
            // spheres-with-a-bit-set would silently become a scene full of
            // boulders the moment anything failed to read the bit.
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

            // ------------------------------------------------------------------
            // THE CSG TREE
            //
            // Node membership, the operator's slots, and the leaf shapes the
            // tree adds. Nothing derived is written: the composed global
            // transform, the bounds and the parentage index are all rebuilt by
            // CsgTree from these fields plus core::transform, and writing a
            // cached copy would be a second source of truth that a hand-edited
            // file could contradict.
            //
            // SLOTS GO OUT AS UUID STRINGS, matching the "uuid" field above, so
            // the file is greppable and an id is never mangled by a JSON reader
            // that treats large integers as doubles.
            // ------------------------------------------------------------------
            if (const auto* node = registry.try_get<VoxelNodeComponent>(entity)) {
                // No rootOrder, no rootOp, no rootBlendRadius. Roots are an
                // unordered set that is implicitly unioned, so there is nothing
                // left about a root to record -- see VoxelNodeComponent. A file
                // written before this still carries the three keys and they are
                // simply not read, which is what makes an old scene load as the
                // same expression rather than as a parse error.
                record["voxelNode"] = {
                    { "enabled",  node->enabled },
                    { "expanded", node->expandedInOutliner }
                };
                wroteAnything = true;
            }

            // THE ONE COMPONENT WITH A BLEND MODE. `content` goes out as a UUID
            // string for the same reason the operand slots below do.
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

            if (const auto* capsule = registry.try_get<VoxelCapsuleComponent>(entity)) {
                record["voxelCapsule"] = {
                    { "radius",       capsule->radius },
                    { "height",       capsule->height },
                    { "centreOffset", writeFloat3(capsule->centreOffset) }
                };
                wroteAnything = true;
            }

            // The layer's CONTENTS are deliberately not here. A canvas layer has
            // none -- it is a view of the heightmap stack below -- and a frozen
            // layer's density is a compressed volume payload that belongs beside
            // the scene rather than inside it. What is written is the identity
            // and the parameters a reader needs to interpret those contents.
            if (const auto* layer = registry.try_get<VoxelLayerComponent>(entity)) {
                record["voxelLayer"] = {
                    { "source",            static_cast<uint32_t>(layer->source) },
                    { "bandMetres",        layer->bandMetres },
                    { "lodMask",           layer->lodMask },
                    { "contentGeneration", layer->contentGeneration }
                };
                wroteAnything = true;
            }

            // Terrain, authored exactly like the two modifiers above it -- which
            // is the whole point of it being a component. The URI is written,
            // not the texture: the density is re-stamped from the asset on every
            // open, so nothing about the reconstructed field is cached here.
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

            // An entity with nothing recognisable is not written. It would come
            // back as an empty row in the outliner that no one can act on.
            return wroteAnything;
        }
    }

    // ==========================================================================
    // THE VOXEL WORLD
    //
    // Scene-level state rather than an entity's, and stored in the registry's
    // context for exactly that reason: there is one grid, every voxel modifier
    // in the document addresses it in world metres, and an entity holding it
    // would show up in the outliner as an object the user can delete.
    //
    // Absent from the file is a valid and meaningful state -- it is what every
    // scene authored before this existed looks like -- and it loads as the
    // defaults, which are an EMPTY world. That is deliberate: a scene that never
    // said it wanted terrain does not get terrain.
    // ==========================================================================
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

            // The cached-geometry budget. Authored rather than derived from the
            // adapter, so it belongs in the document with the rest of the world
            // layout -- a scene opened on a smaller card should look the same
            // and merely evict more, not silently rescale its LOD rings.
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

        // Clamped on the way in, not merely defaulted: these size a GPU
        // allocation, and a hand-edited 0 or 100000 reaches cuMemAlloc as a
        // request that fails at a point where the only symptom is a world that
        // never appears.
        settings.gridX = std::clamp(readUint(node, "gridX", defaults.gridX), kVoxelGridMin, kVoxelGridMax);
        settings.gridY = std::clamp(readUint(node, "gridY", defaults.gridY), kVoxelGridMin, kVoxelGridMax);
        settings.gridZ = std::clamp(readUint(node, "gridZ", defaults.gridZ), kVoxelGridMin, kVoxelGridMax);

        settings.heightmapUri        = readString(node, "heightmapUri");
        settings.heightmapWidth      = readUint(node, "heightmapWidth",  defaults.heightmapWidth);
        settings.heightmapHeight     = readUint(node, "heightmapHeight", defaults.heightmapHeight);
        settings.terrainHeightMetres = readFloat(node, "terrainHeight",  defaults.terrainHeightMetres);

        // Through toVoxelRenderMode() rather than a raw cast: the file is
        // user-editable text, and an out-of-range value must land on a defined
        // mode rather than reach the extraction gate as a number that matches
        // neither branch and builds nothing at all.
        settings.renderMode = toVoxelRenderMode(
            readUint(node, "renderMode", static_cast<uint32_t>(defaults.renderMode)));

        // Clamped like the grid, and for the same reason: these size how much of
        // the world the page pool is asked to hold, and a hand-edited 0 leaves
        // the camera outrunning its own resident set with nothing on screen.
        settings.streamingRadius = std::clamp(
            readFloat(node, "streamingRadius", defaults.streamingRadius),
            kStreamingRadiusMin, kStreamingRadiusMax);
        settings.streamingEvictMargin = std::clamp(
            readFloat(node, "streamingEvictMargin", defaults.streamingEvictMargin),
            kStreamingEvictMarginMin, kStreamingEvictMarginMax);
        settings.streamingEnabled = readBool(node, "streamingEnabled", defaults.streamingEnabled);

        // Clamped like everything else that sizes an allocation. A budget of 0
        // would make the governor evict the whole world every frame, which looks
        // exactly like a meshing failure.
        settings.meshCacheBudgetMB = std::clamp(
            readUint(node, "meshCacheBudgetMB", defaults.meshCacheBudgetMB),
            kMeshCacheBudgetMinMB, kMeshCacheBudgetMaxMB);

        settings.lod0MaxDistance = std::clamp(
            readFloat(node, "lod0MaxDistance", defaults.lod0MaxDistance),
            kLodRingDistanceMin, kLodRingDistanceMax);
        settings.lod1MaxDistance = std::clamp(
            readFloat(node, "lod1MaxDistance", defaults.lod1MaxDistance),
            kLodRingDistanceMin, kLodRingDistanceMax);

        // The rings have to nest. A hand-edited file with LOD1 inside LOD0 would
        // give finestPermittedLod() a band of negative width, and every chunk in
        // it would be demoted straight to LOD2 -- a world that is uniformly
        // blurry for a reason nothing on screen explains.
        settings.lod1MaxDistance = std::max(settings.lod1MaxDistance, settings.lod0MaxDistance);

        return settings;
    }

    // ==========================================================================
    // THE SCULPT LAYER
    //
    // BASE64, not a JSON array of numbers. A modest stroke covers a few hundred
    // thousand texels, and "-0.42314157" plus a comma is eleven bytes against
    // four -- so the array form is roughly three times the size AND loses the
    // low bits of every float to decimal round-tripping. The blob is the raw
    // IEEE-754 bytes, which are exact and which nlohmann never has to parse as
    // numbers.
    //
    // Little-endian is assumed, as it is everywhere else in this file that
    // writes a float. The engine is x86-64 and D3D12-only; a big-endian port
    // would have to revisit far more than this.
    // ==========================================================================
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
            const size_t remaining = bytes - i;   // 1 or 2
            uint32_t triple = uint32_t(data[i]) << 16;
            if (remaining == 2) triple |= uint32_t(data[i + 1]) << 8;

            out += kBase64Alphabet[(triple >> 18) & 0x3F];
            out += kBase64Alphabet[(triple >> 12) & 0x3F];
            out += (remaining == 2) ? kBase64Alphabet[(triple >> 6) & 0x3F] : '=';
            out += '=';
        }

        return out;
    }

    /// Returns false on any character outside the alphabet. A hand-edited or
    /// truncated blob is rejected wholesale rather than decoded into a
    /// half-length delta field, which would replay as a cliff.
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

            // '=' is legal only in the final quantum, and only as the last one
            // or two characters.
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

        // Cross-checked against the rect rather than trusted. The two are
        // written together but a .scene file is user-editable text, and a blob
        // that disagrees with its own extent would be uploaded row by row
        // straight past the end of the delta buffer.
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

        // Deliberately left false: this is exactly the state that tells the
        // voxel world there are strokes waiting to be pushed into a live canvas.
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

    // ==========================================================================
    // WRITE
    // ==========================================================================
    std::string SceneSerializer::toJson(const entt::registry& registry, const std::string& sceneName) {
        json entities = json::array();

        // view<entt::entity> is every live entity, rather than a view over the
        // components written above: a multi-component view would require an
        // entity to carry all of them at once, while the whole point is that an
        // entity may be a bare transform, a light, or a full mesh. Walking each
        // entity and asking what it has is what keeps the file sparse.
        for (const entt::entity entity : registry.view<entt::entity>()) {
            json record = json::object();
            if (writeEntityRecord(registry, entity, record)) {
                entities.push_back(std::move(record));
            }
        }

        json document = {
            { "format",     "dx12engine.scene" },
            { "version",    kFormatVersion },
            { "name",       sceneName },
            { "voxelWorld", writeVoxelWorld(voxelSettingsOf(registry)) },
            { "entities",   std::move(entities) }
        };

        // Only when there is something to write. A scene nobody has sculpted
        // gets no "sculptLayer" key at all rather than an empty one, which keeps
        // the common file identical to what it was before this existed -- and
        // makes the block's presence a reliable signal that strokes exist.
        if (const SculptLayerData* sculpt = registry.ctx().find<SculptLayerData>()) {
            if (!sculpt->isEmpty()) {
                document["sculptLayer"] = writeSculptLayer(*sculpt);
            }
        }

        return document.dump(2);
    }

    // ==========================================================================
    // READ
    // ==========================================================================
    bool SceneSerializer::fromJson(entt::registry& registry, const std::string& text) {
        // Parse before clearing. The registry is the document the user currently
        // has open, and a malformed file must not cost them their work.
        const json document = json::parse(text, nullptr, /*allow_exceptions*/ false);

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

        registry.clear();

        // Unconditionally, whether or not the file carried a "voxelWorld" block:
        // registry.clear() does not touch the context, so an absent block that
        // was merely skipped here would leave the PREVIOUS document's grid in
        // place -- and every voxel modifier in the newly loaded scene would be
        // stamped into a world it was not authored against.
        const auto voxelIt = document.find("voxelWorld");
        setVoxelSettings(registry, readVoxelWorld(voxelIt != document.end() ? *voxelIt : json{}));

        // Also unconditionally, and for exactly the same reason: registry.clear()
        // leaves the context alone, so a scene with no strokes loaded over one
        // that had some would otherwise inherit them. Storing a DEFAULT (empty,
        // replayed == false) block is what makes the voxel world clear the live
        // sculpt layer rather than leave the previous scene's hills in the new
        // one -- which is why this is not guarded on the key being present.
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

        // Last, after every entity exists: the migration reads the whole
        // document's modifiers as one ordered stack, so it cannot run per record.
        if (const size_t migrated = migrateLegacyCsgStack(registry); migrated > 0) {
            LOG_INFO("[Scene] Migrated {} modifier(s) from the flat CSG stack into the "
                     "expression tree. Save the scene to make that permanent.", migrated);
        }

        return true;
    }

    // ==========================================================================
    // MIGRATION: THE FLAT STACK BECOMES A TREE
    //
    // A scene authored before the tree existed is a list of modifiers evaluated
    // in (layerOrder, uuid) order against a base field:
    //
    //     acc = BASE
    //     for each S in sort(modifiers):  acc = S.blendMode(acc, S)
    //
    // That IS a tree -- the left-deep one -- so the conversion is exact rather
    // than approximate, and the loop above is literally the old dispatch loop.
    //
    // WHY OPERATOR ENTITIES ARE SYNTHESISED, AND WHY THEY DID NOT USED TO BE.
    //
    // An earlier version of this made each modifier a ROOT, carrying its old
    // blendMode as its root operator: roots folded left to right onto the base
    // field, each joined by its own operator, so the expression came across with
    // no entity churn at all. That relied on the root join, which no longer
    // exists -- roots are now implicitly unioned (see VoxelNodeComponent) -- and
    // migrating a cave onto a Union root would fill in every cave in the scene
    // on the first load. Silent, destructive, and saved over the original.
    //
    // So the chain is built for real: one operator entity per modifier after the
    // first, left-deep, carrying the modifier's authored blendMode and radius.
    //
    //     acc = S0;  for i in 1..n:  acc = Operator(B_i)(acc, S_i)
    //
    // Still left-deep, so its Ershov number is 2 and every migrated scene runs
    // on the interpreter's accumulator fast path.
    //
    // S0's OWN blendMode IS DROPPED, and it is the one thing the conversion
    // cannot carry. It described how the first modifier met the base field, and
    // there is no base field to meet -- the first modifier IS the density. For
    // the additive shapes that is exactly what Union meant anyway; a scene whose
    // lowest-ordered modifier was a cave migrates to a cave carved out of
    // nothing, which is empty, which is what subtracting from air always was.
    //
    // A CAVE MIGRATES AS A SPHERE, which is what it always meant: the two
    // components are documented as byte-identical and separate only because the
    // two reached kernels applying opposite operators. The subtraction survives
    // on the synthesised operator above it and the component is left alone --
    // the compiler reads a cave through the Sphere primitive kind.
    //
    // Runs ONLY on a scene with no VoxelNodeComponent anywhere. A document that
    // already has a tree is left exactly as it is, which is what keeps this from
    // firing a second time on a scene that was migrated and saved.
    // ==========================================================================
    static size_t migrateLegacyCsgStack(entt::registry& registry) {
        // Already a tree. Note this tests the whole registry rather than each
        // entity: a scene where SOME modifiers are nodes and some are not is a
        // scene mid-authoring, and migrating the remainder would silently
        // reorder the user's expression.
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

        // The old dispatch order, reproduced exactly. Ties break on the UUID for
        // the reason they always did: it survives a save/load and the Play/Stop
        // round trip, so two modifiers at the same layerOrder evaluate the same
        // way every run.
        std::sort(stack.begin(), stack.end(), [](const Legacy& a, const Legacy& b) {
            if (a.layerOrder != b.layerOrder) return a.layerOrder < b.layerOrder;
            return a.uuid < b.uuid;
        });

        // Every modifier becomes a leaf node first, whatever it ends up hanging
        // under. Doing this in its own pass rather than inside the chain loop
        // keeps the two concerns apart: what a modifier IS, and where it sits.
        for (const Legacy& legacy : stack) {
            registry.emplace_or_replace<VoxelNodeComponent>(legacy.entity, VoxelNodeComponent{});
            registry.emplace_or_replace<VoxelPrimitiveComponent>(
                legacy.entity, VoxelPrimitiveComponent{ legacy.kind });
        }

        // The left-deep chain. `accumulator` is the UUID of the expression built
        // so far, which starts as the first modifier itself -- there is no base
        // to seed it with, which is the whole point of the tree being absolute.
        uint64_t accumulator = stack.front().uuid;

        for (size_t i = 1; i < stack.size(); ++i) {
            const Legacy& legacy = stack[i];

            const entt::entity combiner = registry.create();
            const uint64_t combinerUuid = makeUUID();

            registry.emplace<UUIDComponent>(combiner, UUIDComponent{ combinerUuid });
            registry.emplace<NameComponent>(combiner, NameComponent{
                kVoxelBlendModeNames[static_cast<size_t>(legacy.blendMode)] });

            // Identity. A synthesised operator must not move its subtree, and
            // an operator's transform composes onto everything beneath it.
            registry.emplace<transform>(combiner, transform{});
            registry.emplace<VoxelNodeComponent>(combiner, VoxelNodeComponent{});

            VoxelOperatorComponent op;
            op.op          = legacy.blendMode;
            op.blendRadius = legacy.blendRadius;
            op.operandA    = accumulator;   // everything below, in order
            op.operandB    = legacy.uuid;   // this modifier
            registry.emplace<VoxelOperatorComponent>(combiner, op);

            accumulator = combinerUuid;
        }

        // --------------------------------------------------------------------
        // AND THE WHOLE CHAIN GOES INTO A PROCEDURAL LAYER.
        //
        // Without this the migrated tree would be a bare root, which the
        // compiler folds by an implicit Union -- correct for the shape, and it
        // would leave the scene with no layer at all, so the first thing the
        // user did in the Outliner would sit beside the migrated world rather
        // than on top of it. A layer is what the rest of the editor now expects
        // a root to be.
        //
        // Union, because that is how the old flat stack met the base field it
        // was composited onto.
        // --------------------------------------------------------------------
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

    // ==========================================================================
    // ONE ENTITY, BACK AGAIN
    //
    // The mirror of writeEntityRecord(), and the same argument for existing:
    // fromJson() and the editor's undo of a delete have to agree on what an
    // entity is, down to the defaults a missing field takes.
    //
    // Returns entt::null only for a record that is not an object -- a record
    // that is merely sparse is a valid entity with few components.
    // ==========================================================================
    static entt::entity readEntityRecord(entt::registry& registry, const json& record) {
        {
            if (!record.is_object()) return entt::null;

            const entt::entity entity = registry.create();

            // Every entity leaves this function with an identity, whether or not the
            // file supplied one. A scene authored before UUIDs existed, or one a
            // human edited and left the field out of, still has to be selectable
            // across a Play/Stop round trip -- so a missing or malformed id is
            // minted here rather than left at zero for someone downstream to
            // trip over. The id is then only stable from this load onward, which
            // is the best that can be recovered and is stated in the log.
            uint64_t uuid = uuidFromString(readString(record, "uuid"));
            if (uuid == 0) uuid = makeUUID();
            registry.emplace<UUIDComponent>(entity, UUIDComponent{ uuid });

            registry.emplace<NameComponent>(entity, NameComponent{ readString(record, "name", "Entity") });

            if (const auto it = record.find("transform"); it != record.end() && it->is_object()) {
                transform tf;
                tf.position = readFloat3(*it, "position", { 0.0f, 0.0f, 0.0f });
                tf.rotation = readFloat3(*it, "rotation", { 0.0f, 0.0f, 0.0f });
                tf.scale    = readFloat3(*it, "scale",    { 1.0f, 1.0f, 1.0f });

                // Seed both matrices from the loaded TRS. Leaving them at
                // identity would make the first frame's motion vectors read as a
                // jump from the origin.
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
                material.inlineMaterial.baseColor    = readFloat4(*it, "baseColor", material.inlineMaterial.baseColor);
                material.inlineMaterial.emissive     = readFloat3(*it, "emissive",  material.inlineMaterial.emissive);
                material.inlineMaterial.roughness    = readFloat(*it, "roughness",  material.inlineMaterial.roughness);
                material.inlineMaterial.metallic     = readFloat(*it, "metallic",   material.inlineMaterial.metallic);

                // toTextureChannel() clamps, so a hand-edited index outside
                // 0..3 lands on R rather than reaching the shader as a mask
                // that selects nothing. readUint has already defaulted a value
                // that is not an unsigned number at all.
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
                    // Clamped rather than cast straight through: an out-of-range
                    // value would otherwise reach Jolt's shape factory as a
                    // garbage enum.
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

                // Clamped to the same range the kernel is built for. An authored
                // 64 would not crash it, but it would spend a frame's budget on
                // octaves whose amplitude is below the 8-bit density's precision.
                rock.octaves = std::clamp(readUint(*it, "octaves", rock.octaves), 1u, 8u);

                // Through the enum's own converter, never a raw cast: the file
                // is user-editable text and this value reaches a switch in a
                // kernel. Defaulting to the COMPONENT's current value rather
                // than to zero is what makes a scene written before blend modes
                // existed load with each modifier's historical behaviour --
                // Union for the rock and the sphere, SmoothSubtract for a cave.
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

            // --- the CSG tree ---------------------------------------------
            //
            // ONE-PASS AND STILL CORRECT, which is worth stating because the
            // obvious worry is the opposite. An operator can be serialised
            // before its operands, so a reader that resolved slots to entity
            // handles here would need a second patching pass. It does not: the
            // slots stay UUIDs all the way into the component, and CsgTree
            // resolves them once per tree version against an index it builds
            // itself. Order in the file is irrelevant, and a slot naming an
            // entity that no longer exists is inert rather than dangling.
            if (const auto it = record.find("voxelNode"); it != record.end() && it->is_object()) {
                VoxelNodeComponent node;
                node.enabled            = readBool(*it, "enabled",  node.enabled);
                node.expandedInOutliner = readBool(*it, "expanded", node.expandedInOutliner);

                // "rootOrder", "rootOp" and "rootBlendRadius" may still be in
                // the file and are deliberately ignored. A root has no join any
                // more, so reading them would be reading a question the
                // evaluator no longer asks.
                registry.emplace<VoxelNodeComponent>(entity, node);
            }

            if (const auto it = record.find("proceduralLayer"); it != record.end() && it->is_object()) {
                ProceduralLayerComponent layer;

                // Through the enum's own clamping converter, like every other
                // mode in this file: the value selects an operator that will
                // reach a switch in a kernel.
                layer.blendMode = toVoxelBlendMode(
                    readUint(*it, "blendMode", static_cast<uint32_t>(layer.blendMode)));
                layer.blendRadius = readFloat(*it, "blendRadius", layer.blendRadius);

                // A malformed id parses to 0, which is an EMPTY layer -- inert,
                // and visible in the Outliner as such -- rather than an edge
                // pointing somewhere arbitrary.
                layer.content    = uuidFromString(readString(*it, "content"));
                layer.layerOrder = readInt(*it, "layerOrder", layer.layerOrder);

                registry.emplace<ProceduralLayerComponent>(entity, layer);
            }

            if (const auto it = record.find("voxelOperator"); it != record.end() && it->is_object()) {
                VoxelOperatorComponent op;
                op.op = toVoxelBlendMode(readUint(*it, "op", static_cast<uint32_t>(op.op)));

                // A malformed id parses to 0, which is the empty slot -- so a
                // corrupted edge produces an operator with a missing operand
                // (inert, and visible in the Outliner as "(empty)") rather than
                // an edge pointing somewhere arbitrary.
                op.operandA = uuidFromString(readString(*it, "operandA"));
                op.operandB = uuidFromString(readString(*it, "operandB"));

                op.blendRadius = readFloat(*it, "blendRadius", op.blendRadius);
                registry.emplace<VoxelOperatorComponent>(entity, op);
            }

            if (const auto it = record.find("voxelPrimitive"); it != record.end() && it->is_object()) {
                VoxelPrimitiveComponent primitive;
                primitive.kind = toVoxelPrimitiveKind(
                    readUint(*it, "kind", static_cast<uint32_t>(primitive.kind)));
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

                // 64 bits through the JSON reader, which is why this is not
                // readUint: a generation counter past 2^32 would silently
                // truncate and make a re-frozen layer look unchanged.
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

                // Clamped through the enum's own converter rather than stored
                // raw. A .scene file is user-editable text and a 7 has to land
                // somewhere defined -- and this one reaches a switch in a kernel,
                // where "somewhere defined" is not something to leave to chance.
                heightmap.blendOp = static_cast<uint32_t>(
                    toTerrainBlendOp(readUint(*it, "blendOp", heightmap.blendOp)));

                registry.emplace<VoxelHeightmapComponent>(entity, heightmap);
            }

            return entity;
        }
    }

    // ==========================================================================
    // ONE ENTITY, PUBLICLY
    //
    // The editor's undo history is the caller. Deleting an entity has to be
    // reversible, and "reversible" means the same set of components a save would
    // preserve -- so the history stores this record and hands it straight back
    // to entityFromJson() on an undo.
    //
    // The UUID round trips, which is the whole point: the recreated entity is
    // the same object as far as every other system is concerned, so the voxel
    // world re-stamps the rock under the key it was removed from, and a redo of
    // whatever came next still finds its target.
    // ==========================================================================
    std::string SceneSerializer::entityToJson(const entt::registry& registry, entt::entity entity) {
        if (!registry.valid(entity)) return {};

        json record = json::object();
        if (!writeEntityRecord(registry, entity, record)) return {};

        return record.dump();
    }

    entt::entity SceneSerializer::entityFromJson(entt::registry& registry, const std::string& text) {
        if (text.empty()) return entt::null;

        const json record = json::parse(text, nullptr, /*allow_exceptions*/ false);
        if (record.is_discarded()) {
            LOG_ERROR("[Scene] Entity record is not valid JSON — nothing recreated.");
            return entt::null;
        }

        return readEntityRecord(registry, record);
    }

    // ==========================================================================
    // FILES
    // ==========================================================================
    bool SceneSerializer::saveToFile(const entt::registry& registry,
                                     const std::string& path,
                                     const std::string& sceneName) {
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

        const std::string text = toJson(registry, sceneName);
        file.write(text.data(), static_cast<std::streamsize>(text.size()));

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
