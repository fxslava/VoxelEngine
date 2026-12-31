#pragma once
#include <cstdint>
#include "geometry/library.h"
#include <imgui.h>
#include <string>
#include <vector>
#include <utility>

namespace core { class AssetManager; class MaterialLibrary; }

namespace editor {
    class ThumbnailCache;

    inline constexpr const char* kAssetDragDropId = "EDITOR_ASSET_URI";

    enum class AssetKind : uint8_t {
        Geology,
        Technical,
        Mesh,
        Material,
        Texture,
        Heightmap,
        Distribution,
        Graph,
        GraphInstance,
        PbrSet,
        Other
    };

    struct AssetEntry {
        std::string uri;
        std::string relativePath;
        std::string displayName;
        std::string extension;
        AssetKind kind = AssetKind::Other;
        uintmax_t sizeBytes = 0;
        uint64_t geologyId = 0;
        geometry::Asset embedded;
    };

    class AssetBrowser {
    public:
        void initialize(core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        ThumbnailCache* thumbnailCache,
                        std::string contentRoot);

        void rescan();
        void refreshDocument();
        void syncGeometry(const geometry::Library&);
        bool selectGeometry(const std::string& id, bool place);
        const std::string& selection() const { return selectedUri; }
        std::string takeGeometryPath() { return std::exchange(geometryPath, {}); }
        void remember(const std::string& path);
        std::string takeGeology() { std::string out; out.swap(geologyRequest); return out; }
        void showGeology() { filter = 1; searchBuffer[0]=0; }
        static constexpr const char* title = "Asset Manager";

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

        std::string selectedUri, geometryPath;
        geometry::Asset firstMesh;
        size_t meshCount = 0;
        char searchBuffer[128] = {};

        float tileSize = 78.0f;
        int filter = 0;
        uint64_t documentRevision = 0, distributionRevision = 0;
        std::vector<std::string> imports;
        std::string geologyRequest;

        std::string terrainPath;
        bool spawnPending = false;
        AssetEntry spawnRequest;

        bool scanned = false;
        std::string scanError;
    };
}
