#include "assets/materialLibrary.h"

#include "assets/assetManager.h"
#include "core/logger.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>

using json = nlohmann::json;

namespace {

    // Format tag and version, mirroring the .scene document so the two files can
    // be told apart by a tool that only reads the first key.
    constexpr const char* kFormatTag = "dx12engine.material";
    constexpr int kFormatVersion = 1;

    // --- readers that cannot throw ------------------------------------------
    //
    // Same rule as sceneSerializer.cpp: a .mat is text a human may have edited,
    // so one bad field defaults instead of losing the whole material. These are
    // duplicated rather than shared because the serialiser lives in engine_core
    // and this file is in engine_renderer -- lifting them into a common header
    // would put a nlohmann dependency into engine_core's public surface.

    float readFloat(const json& node, const char* key, float fallback) {
        const auto it = node.find(key);
        return (it != node.end() && it->is_number()) ? it->get<float>() : fallback;
    }

    std::string readString(const json& node, const char* key) {
        const auto it = node.find(key);
        return (it != node.end() && it->is_string()) ? it->get<std::string>() : std::string();
    }

    // Channel routing, read as an index and clamped into the enum. A hand-edited
    // "3.5" or "-1" defaults rather than reaching the shader as a mask that
    // selects nothing -- same rule as every other reader here.
    core::TextureChannel readChannel(const json& node, const char* key, core::TextureChannel fallback) {
        const auto it = node.find(key);
        if (it == node.end() || !it->is_number_unsigned()) return fallback;

        const uint32_t index = it->get<uint32_t>();
        if (index >= static_cast<uint32_t>(core::TextureChannel::Count)) return fallback;

        return static_cast<core::TextureChannel>(index);
    }

    DirectX::XMFLOAT3 readFloat3(const json& node, const char* key, const DirectX::XMFLOAT3& fallback) {
        const auto it = node.find(key);
        if (it == node.end() || !it->is_array() || it->size() != 3) return fallback;

        DirectX::XMFLOAT3 result = fallback;
        for (int i = 0; i < 3; ++i) {
            if ((*it)[i].is_number()) (&result.x)[i] = (*it)[i].get<float>();
        }
        return result;
    }

    DirectX::XMFLOAT4 readFloat4(const json& node, const char* key, const DirectX::XMFLOAT4& fallback) {
        const auto it = node.find(key);
        if (it == node.end() || !it->is_array() || it->size() != 4) return fallback;

        DirectX::XMFLOAT4 result = fallback;
        for (int i = 0; i < 4; ++i) {
            if ((*it)[i].is_number()) (&result.x)[i] = (*it)[i].get<float>();
        }
        return result;
    }
}

namespace core {

    // ==========================================================================
    // FILE FORMAT
    // ==========================================================================
    std::string materialToJson(const MaterialAsset& material) {
        const json document = {
            { "format",  kFormatTag },
            { "version", kFormatVersion },

            { "albedoUri",    material.albedoUri },
            { "normalUri",    material.normalUri },
            { "roughnessUri", material.roughnessUri },

            { "baseColor", json::array({ material.baseColor.x, material.baseColor.y,
                                         material.baseColor.z, material.baseColor.w }) },
            { "emissive",  json::array({ material.emissive.x, material.emissive.y,
                                         material.emissive.z }) },
            { "roughness", material.roughness },
            { "metallic",  material.metallic },

            // Written as plain indices rather than "G"/"B" strings: the value is
            // a channel index everywhere else in the pipeline -- component,
            // constant buffer, shader mask -- and a second spelling of it would
            // be one more place for the two to disagree.
            { "roughnessChannel", static_cast<uint32_t>(material.roughnessChannel) },
            { "metallicChannel",  static_cast<uint32_t>(material.metallicChannel) }
        };

        return document.dump(2);
    }

    bool materialFromJson(const std::string& text, MaterialAsset& outMaterial) {
        const json document = json::parse(text, nullptr, /*allow_exceptions*/ false);
        if (document.is_discarded() || !document.is_object()) {
            return false;
        }

        // Parsed into a local and copied out at the end, so a document that turns
        // out to be unreadable cannot leave the caller's material half-written.
        MaterialAsset material;
        material.albedoUri    = readString(document, "albedoUri");
        material.normalUri    = readString(document, "normalUri");
        material.roughnessUri = readString(document, "roughnessUri");
        material.baseColor    = readFloat4(document, "baseColor", material.baseColor);
        material.emissive     = readFloat3(document, "emissive",  material.emissive);
        material.roughness    = readFloat(document, "roughness",  material.roughness);
        material.metallic     = readFloat(document, "metallic",   material.metallic);

        material.roughnessChannel = readChannel(document, "roughnessChannel", material.roughnessChannel);
        material.metallicChannel  = readChannel(document, "metallicChannel",  material.metallicChannel);

        outMaterial = std::move(material);
        return true;
    }

    std::string uriToPath(const std::string& uri) {
        const std::string prefix = "file://";
        if (uri.rfind(prefix, 0) == 0) {
            return uri.substr(prefix.length());
        }
        return uri;
    }

    bool saveMaterialFile(const std::string& path, const MaterialAsset& material) {
        std::error_code error;
        const std::filesystem::path target(path);
        if (target.has_parent_path()) {
            std::filesystem::create_directories(target.parent_path(), error);
        }

        std::ofstream file(target, std::ios::binary | std::ios::trunc);
        if (!file) {
            LOG_ERROR("[Material] Cannot open '{}' for writing.", path);
            return false;
        }

        const std::string text = materialToJson(material);
        file.write(text.data(), static_cast<std::streamsize>(text.size()));

        if (!file) {
            LOG_ERROR("[Material] Write to '{}' failed.", path);
            return false;
        }
        return true;
    }

    bool loadMaterialFile(const std::string& path, MaterialAsset& outMaterial) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) return false;

        const std::streamsize size = file.tellg();
        if (size <= 0) return false;

        file.seekg(0, std::ios::beg);

        std::string text(static_cast<size_t>(size), '\0');
        if (!file.read(text.data(), size)) return false;

        return materialFromJson(text, outMaterial);
    }

    // ==========================================================================
    // LIBRARY
    // ==========================================================================
    void MaterialLibrary::initialize(AssetManager* assetManager) {
        assets = assetManager;
    }

    const MaterialAsset* MaterialLibrary::find(const std::string& uri) {
        if (uri.empty()) return nullptr;

        const auto cached = cache.find(uri);
        if (cached != cache.end()) {
            return cached->second.loaded ? &cached->second.material : nullptr;
        }

        Entry entry;
        entry.loaded = loadMaterialFile(uriToPath(uri), entry.material);

        if (!entry.loaded) {
            // Logged once, because the entry is inserted either way -- a material
            // referenced by a visible entity would otherwise print this every
            // frame for as long as the scene is open.
            LOG_WARN("[Material] Could not read '{}'; entities referencing it fall back to their "
                     "inline values.", uri);
        } else {
            requestTextures(entry.material);
        }

        const auto inserted = cache.emplace(uri, std::move(entry)).first;
        return inserted->second.loaded ? &inserted->second.material : nullptr;
    }

    const MaterialAsset& MaterialLibrary::resolve(const MaterialAssetComponent& component) {
        if (!component.materialUri.empty()) {
            if (const MaterialAsset* asset = find(component.materialUri)) {
                return *asset;
            }
        }
        return component.inlineMaterial;
    }

    void MaterialLibrary::requestTextures(const MaterialAsset& material) {
        if (!assets) return;

        for (const std::string* uri : { &material.albedoUri, &material.normalUri, &material.roughnessUri }) {
            if (!uri->empty()) {
                assets->loadTextureAsync(*uri);
            }
        }
    }

    void MaterialLibrary::requestTextures(const MaterialAssetComponent& component) {
        requestTextures(resolve(component));
    }

    uint32_t MaterialLibrary::textureIndex(const std::string& uri, uint32_t fallback) const {
        if (uri.empty() || !assets) return fallback;

        const auto handle = assets->getAsset(uri);
        if (!handle || handle->state.load() != AssetState::Ready) {
            // Still streaming, or never requested. The fallback keeps the surface
            // drawable this frame; the real index arrives on a later one, with no
            // state to reconcile because this is recomputed per draw.
            return fallback;
        }
        return handle->textureIndex.load();
    }

    renderer::MaterialData MaterialLibrary::bake(const MaterialAsset& material) const {
        renderer::MaterialData data = {};

        data.albedoColor   = material.baseColor;
        data.emissiveColor = material.emissive;
        data.roughness     = material.roughness;
        data.metallic      = material.metallic;
        data.occlusion     = 1.0f;

        // Uploaded unconditionally. Both shaders read the routing only inside the
        // `metalRoughTexIdx != 0` branch, so a material with no packed map pays
        // nothing for carrying it.
        data.roughnessChannel = static_cast<uint32_t>(material.roughnessChannel);
        data.metallicChannel  = static_cast<uint32_t>(material.metallicChannel);

        // Albedo falls back to the system fallback texture, because every shader
        // multiplies by it unconditionally once the index is non-zero and a
        // missing base map should read as "untextured", not as black.
        const uint32_t fallback = assets ? assets->getFallbackTextureIndex() : 0u;
        data.albedoTexIdx = textureIndex(material.albedoUri, fallback);

        // The optional maps fall back to 0 instead, which is the sentinel both
        // pbr.hlsl and editor_mesh.hlsl test: substituting the fallback texture
        // here would push a flat grey through the normal decode and tilt every
        // surface the same wrong way.
        data.normalTexIdx     = textureIndex(material.normalUri, 0u);
        data.metalRoughTexIdx = textureIndex(material.roughnessUri, 0u);

        data.aoTexIdx       = 0;
        data.emissiveTexIdx = 0;
        data.heightTexIdx   = 0;
        data.heightScale    = 0.0f;

        return data;
    }

    renderer::MaterialData MaterialLibrary::bake(const MaterialAssetComponent& component) {
        return bake(resolve(component));
    }

    MaterialAsset* MaterialLibrary::edit(const std::string& uri) {
        // Routed through find() so an asset that has not been read yet is loaded
        // rather than reported missing -- the inspector may be the first thing to
        // touch a material the user just dragged on.
        if (!find(uri)) return nullptr;

        return &cache.find(uri)->second.material;
    }

    bool MaterialLibrary::save(const std::string& uri, const MaterialAsset& material) {
        if (!saveMaterialFile(uriToPath(uri), material)) {
            return false;
        }

        // Republish rather than invalidate: every entity already referencing this
        // URI reads through the cache, so overwriting the entry is what makes the
        // edit visible on the next frame.
        Entry entry;
        entry.material = material;
        entry.loaded = true;
        cache[uri] = std::move(entry);

        requestTextures(material);
        return true;
    }

    void MaterialLibrary::invalidate() {
        cache.clear();
    }
}
