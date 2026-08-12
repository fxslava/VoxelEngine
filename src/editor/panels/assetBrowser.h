#pragma once
#include <cstdint>
#include <imgui.h>
#include <string>
#include <vector>

namespace core { class AssetManager; class MaterialLibrary; }

namespace editor {

    class ThumbnailCache;

    // Drag-and-drop payload type shared by every panel that can hand an asset to
    // another. The payload itself is the asset's URI as a null-terminated string,
    // so the receiving side needs nothing from this header but the id.
    inline constexpr const char* kAssetDragDropId = "EDITOR_ASSET_URI";

    // What the browser thinks a file is, decided by extension alone. That is as
    // much as can be known without opening it, and it is enough to pick the right
    // AssetManager entry point -- which is the only decision this drives.
    enum class AssetKind : uint8_t {
        Mesh,        // .gltf / .glb
        Material,    // .mat -- authored core::MaterialAsset, see materialLibrary.h
        Texture,     // .png / .jpg / .jpeg / .tga / .bmp
        Heightmap,   // .r32 -- raw float grid, needs its dimensions supplied
        Other        // catalogued and shown, but not loadable from here
    };

    struct AssetEntry {
        std::string uri;           // "file://assets/DamagedHelmet.gltf" -- AssetManager's vocabulary
        std::string relativePath;  // "assets/DamagedHelmet.gltf"
        std::string displayName;   // "DamagedHelmet"
        std::string extension;     // lower case, with the dot
        AssetKind kind = AssetKind::Other;
        uintmax_t sizeBytes = 0;
    };

    // ==========================================================================
    // ASSET BROWSER
    //
    // Catalogues the project's content directory and is the only place the editor
    // turns a file on disk into a live AssetManager handle.
    //
    // The catalogue is a directory scan, not a database. There is no import step
    // and no .meta file: a glTF dropped into assets/ shows up on the next rescan
    // and is loadable immediately. That is the right trade while the engine has
    // exactly one mesh format and no cooked pipeline -- the moment either changes,
    // this is where the real importer goes, and AssetEntry is already the record
    // it would produce.
    //
    // URIs are stored project-relative and are what ends up in a .scene file, so
    // a scene stays loadable when the project moves.
    // ==========================================================================
    class AssetBrowser {
    public:
        /// `contentRoot` is the directory that contains assets/; the editor sets
        /// its working directory to it, so this is normally ".".
        void initialize(core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        ThumbnailCache* thumbnailCache,
                        std::string contentRoot);

        /// Rebuilds the catalogue from disk. Cheap enough to be a button rather
        /// than a file watcher -- a few hundred directory entries.
        void rescan();

        void draw(bool* open);

        /// Asks AssetManager for the file, if it is a kind that can be loaded.
        /// Idempotent: the manager caches by URI, so a second call on a loaded
        /// asset returns the existing handle rather than re-reading the file.
        void requestLoad(const AssetEntry& entry);

        /// True once for the asset the user double-clicked, which the scene turns
        /// into an entity. Consumed so the request cannot fire twice.
        bool consumeSpawnRequest(AssetEntry& out);

        const AssetEntry* find(const std::string& uri) const;
        const std::vector<AssetEntry>& entries() const { return catalogue; }

    private:
        void drawToolbar();
        void drawGrid();
        bool matchesFilter(const AssetEntry& entry) const;

        /// The tile image for `entry`, or 0 when there is nothing to show yet --
        /// the caller falls back to the flat kind-coloured block. `hovered` is
        /// passed through to the cache, where it is what licenses loading an
        /// asset that is not already resident.
        ImTextureID previewFor(const AssetEntry& entry, bool hovered);

        /// Writes a default .mat into assets/materials/ and rescans.
        ///
        /// The browser is where this belongs rather than the inspector: creating
        /// an asset is a content operation, and this is the only panel that knows
        /// the content root and can therefore produce the project-relative URI a
        /// .scene file needs.
        void createMaterial();

        core::AssetManager* assets = nullptr;
        core::MaterialLibrary* materials = nullptr;
        ThumbnailCache* thumbnails = nullptr;
        std::string root = ".";

        std::vector<AssetEntry> catalogue;

        std::string selectedUri;
        char searchBuffer[128] = {};

        float tileSize = 96.0f;

        bool spawnPending = false;
        AssetEntry spawnRequest;

        bool scanned = false;
        std::string scanError;
    };
}
