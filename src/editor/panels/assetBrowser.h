#pragma once
#include <cstdint>
#include <imgui.h>
#include <string>
#include <vector>

namespace core { class AssetManager; class MaterialLibrary; }

namespace editor {
    class ThumbnailCache;

    inline constexpr const char* kAssetDragDropId = "EDITOR_ASSET_URI";

    enum class AssetKind : uint8_t {
        Mesh,
        Material,
        Texture,
        Heightmap,
        Other
    };

    struct AssetEntry {
        std::string uri;
        std::string relativePath;
        std::string displayName;
        std::string extension;
        AssetKind kind = AssetKind::Other;
        uintmax_t sizeBytes = 0;
    };

    class AssetBrowser {
    public:
        void initialize(core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        ThumbnailCache* thumbnailCache,
                        std::string contentRoot);

        void rescan();

        void draw(bool* open);

        void requestLoad(const AssetEntry& entry);

        bool consumeSpawnRequest(AssetEntry& out);
        std::string takeTerrainPath() { std::string out; out.swap(terrainPath); return out; }

        const AssetEntry* find(const std::string& uri) const;
        const std::vector<AssetEntry>& entries() const { return catalogue; }

    private:
        void drawToolbar();
        void drawGrid();
        bool matchesFilter(const AssetEntry& entry) const;

        ImTextureID previewFor(const AssetEntry& entry, bool hovered);

        void createMaterial();

        core::AssetManager* assets = nullptr;
        core::MaterialLibrary* materials = nullptr;
        ThumbnailCache* thumbnails = nullptr;
        std::string root = ".";

        std::vector<AssetEntry> catalogue;

        std::string selectedUri;
        char searchBuffer[128] = {};

        float tileSize = 96.0f;

        std::string terrainPath;
        bool spawnPending = false;
        AssetEntry spawnRequest;

        bool scanned = false;
        std::string scanError;
    };
}
