#include "scene/sceneSerializer.h"

#include "core/logger.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include "scene/uuid.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>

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

    // ==========================================================================
    // WRITE
    // ==========================================================================
    std::string SceneSerializer::toJson(const entt::registry& registry, const std::string& sceneName) {
        json entities = json::array();

        // view<entt::entity> is every live entity, rather than a view over the
        // components below: a multi-component view would require an entity to
        // carry all of them at once, while the whole point is that an entity may
        // be a bare transform, a light, or a full mesh. Walking each entity and
        // asking what it has is what keeps the file sparse.
        for (const entt::entity entity : registry.view<entt::entity>()) {
            json record = json::object();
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
                    { "metallic",     material->inlineMaterial.metallic }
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
                    { "blendRadius",    rock->blendRadius }
                };
                wroteAnything = true;
            }

            // An entity with nothing recognisable is not written. It would come
            // back as an empty row in the outliner that no one can act on.
            if (wroteAnything) {
                entities.push_back(std::move(record));
            }
        }

        const json document = {
            { "format",   "dx12engine.scene" },
            { "version",  kFormatVersion },
            { "name",     sceneName },
            { "entities", std::move(entities) }
        };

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

        size_t mintedIdentities = 0;

        for (const json& record : *entitiesIt) {
            if (!record.is_object()) continue;

            const entt::entity entity = registry.create();

            // Every entity leaves this loop with an identity, whether or not the
            // file supplied one. A scene authored before UUIDs existed, or one a
            // human edited and left the field out of, still has to be selectable
            // across a Play/Stop round trip -- so a missing or malformed id is
            // minted here rather than left at zero for someone downstream to
            // trip over. The id is then only stable from this load onward, which
            // is the best that can be recovered and is stated in the log.
            uint64_t uuid = uuidFromString(readString(record, "uuid"));
            if (uuid == 0) {
                uuid = makeUUID();
                ++mintedIdentities;
            }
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

                registry.emplace<VoxelRockComponent>(entity, rock);
            }
        }

        if (mintedIdentities > 0) {
            LOG_WARN("[Scene] {} carried no stable id and {} assigned one on load — "
                     "save the scene to make those ids permanent.",
                     mintedIdentities == 1 ? "1 entity"
                                           : std::to_string(mintedIdentities) + " entities",
                     mintedIdentities == 1 ? "was" : "were");
        }

        return true;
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
