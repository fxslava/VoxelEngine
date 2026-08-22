#pragma once
#include "core/renderContracts.h"
#include "scene/sceneComponents.h"

#include <string>
#include <unordered_map>

namespace core {
    class AssetManager;

    class MaterialLibrary {
    public:
        void initialize(AssetManager* assetManager);

        const MaterialAsset* find(const std::string& uri);

        const MaterialAsset& resolve(const MaterialAssetComponent& component);

        renderer::MaterialData bake(const MaterialAsset& material) const;
        renderer::MaterialData bake(const MaterialAssetComponent& component);

        void requestTextures(const MaterialAsset& material);
        void requestTextures(const MaterialAssetComponent& component);

        MaterialAsset* edit(const std::string& uri);

        bool save(const std::string& uri, const MaterialAsset& material);

        void invalidate();

    private:
        uint32_t textureIndex(const std::string& uri, uint32_t fallback) const;

        AssetManager* assets = nullptr;

        struct Entry {
            MaterialAsset material;
            bool loaded = false;
        };
        std::unordered_map<std::string, Entry> cache;

        MaterialAsset fallbackMaterial;
    };

    std::string materialToJson(const MaterialAsset& material);

    bool materialFromJson(const std::string& text, MaterialAsset& outMaterial);

    bool saveMaterialFile(const std::string& path, const MaterialAsset& material);
    bool loadMaterialFile(const std::string& path, MaterialAsset& outMaterial);

    std::string uriToPath(const std::string& uri);
}
