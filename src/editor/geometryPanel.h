#pragma once
#include "geometry/mesh.h"
#include "geometry/terrainExport.h"
#include <atomic>
#include <deque>
#include <future>

namespace editor {
    class EditorScene;
    class AssetBrowser;

    class GeometryPanel {
        enum class Page { Import, Library, Terrain, Box };
        Page page = Page::Library;
        bool open = false, focus = false, region = false, saveSolid = false;
        std::string added;
        uint64_t sceneVersion = 0;
        int lod = 0, axis = 0;
        float scale = 1;
        std::string selected, message;
        std::deque<std::filesystem::path> dropped;
        geometry::MeshOptions options;
        geometry::MeshReport report;
        geometry::TerrainExportOptions output;
        core::fields::WorldBounds bounds{{-10,-10,-10}, {10,10,10}};
        std::atomic<bool> cancel{false};
        std::atomic<uint64_t> done{0}, total{0}, bytes{0};
        std::future<geometry::TerrainExportResult> job;
        bool reimport = false;
        std::filesystem::path destination;
        std::shared_ptr<compute::svo::VoxelDataProvider> source;

        void show(Page target);
        void accept(EditorScene&, geometry::Mesh);
        void importFile(EditorScene&, const std::filesystem::path&);
        void drawAssets(EditorScene&, AssetBrowser&);
        void drawTerrain(EditorScene&);
    public:
        ~GeometryPanel() { shutdown(); }
        std::function<dxcompute::TerrainSampler()> capture;
        void menu(EditorScene&, const AssetBrowser&);
        void exportSelection(EditorScene&);
        void inspectAssets() { if (!job.valid()) show(Page::Library); }
        void inspectBox() { if (!job.valid()) show(Page::Box); }
        void drop(const std::wstring&);
        void draw(EditorScene&, AssetBrowser&, bool& showBrowser);
        void shutdown();
    };
}
