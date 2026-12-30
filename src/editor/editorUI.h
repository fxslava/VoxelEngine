#pragma once
#include "core/engineContext.h"
#include "core/renderContracts.h"
#include "core/grassSettings.h"
#include "scene/sceneComponents.h"
#include "editor/input/editorShortcuts.h"
#include "editor/panels/assetBrowser.h"
#include "editor/panels/cameraPanel.h"
#include "editor/panels/pickerPanel.h"
#include "editor/panels/profilerPanel.h"
#include "editor/panels/sceneHierarchy.h"
#include "editor/panels/toroidal2dInspector.h"
#include "editor/panels/toroidalCachePanel.h"
#include "editor/panels/viewportPanel.h"
#include "editor/treemapLayout.h"
#ifdef VOXEL_DX12_ONLY
#include "editor/geometryPanel.h"
#include "editor/proceduralPanel.h"
#endif

#include <DirectXMath.h>
#include <cstdint>
#include <imgui.h>
#include <string>
#include <vector>
#include <array>

namespace core { struct EngineContext; class AssetManager; class MaterialLibrary; }

namespace editor {
    class EditorCamera;
    class TerrainPanel;
    class EditorScene;
    class EditorUndo;
    class ThumbnailCache;

    enum class EditorMode {
        Edit,
        Play
    };

    class EditorUI {
    public:
#ifdef VOXEL_DX12_ONLY
        GeometryPanel geometryPanel;
#endif
        void initialize(core::EngineContext* ctx,
                        EditorScene* editorScene,
                        EditorUndo* undoHistory,
                        core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        ThumbnailCache* thumbnailCache,
                        EditorCamera* viewportCamera,
                        const std::string& contentRoot, bool useUserKeymap,
                        bool useGraphicsProfile = true);

        void render(const DirectX::XMMATRIX& view, const DirectX::XMMATRIX& projection, EditorContext input);

        // Whatever else is steering the camera this frame -- the trace replay or the
        // headless route -- so the Camera Properties panel greys out instead of fighting
        // it for the pose.
        void setCameraDrivenElsewhere(bool driven, const char* why) {
            cameraPanel.setLocked(driven, why);
        }

        // The viewport asks; EditorApp owns the camera and the render manager, so it is
        // what actually fires the two pickers and hands the readout back.
        bool consumePickRequest(float& outNdcX, float& outNdcY) {
            return viewportPanel.consumePickRequest(outNdcX, outNdcY);
        }

        void setPickReadout(const PickReadout& readout) {
            pickerPanel.setReadout(readout);
            showPickerPanel = true;
        }

        void setPickCursor(const PickCursorReadout& readout) { pickerPanel.setCursor(readout); }

        // ---- the toroidal clipmap view --------------------------------------------
        //
        // PUSH the snapshot, PULL the settings -- the panel holds no streaming manager and
        // no world config, the same as every other panel here. The shell asks
        // wantsToroidalSnapshot() first so a closed window costs nothing at all.
        // EITHER view needs the snapshot; both read the same one, so it is taken once.
        bool wantsToroidalSnapshot() const {
            return toroidalPanel.wantsSnapshot() || toroidal2d.wantsSnapshot();
        }

        void setToroidalCacheView(ToroidalCacheView view) {
            toroidalPanel.setView(std::move(view));

            // The 2D inspector BORROWS the panel's copy rather than taking its own: two
            // debug views of one table that could be a frame apart is worse than either
            // being wrong. Re-pointed every push because the vector behind it moves.
            toroidal2d.setView(&toroidalPanel.view());
        }

        const ToroidalCacheView& toroidalCacheView() const { return toroidalPanel.view(); }

        const ToroidalCacheSettings& toroidalCacheSettings() const {
            return toroidalPanel.state();
        }

        bool pickCursorDepthTest() const { return pickerPanel.cursorDepthTest(); }

        // ---- the spatial <-> memory link -------------------------------------------------
        //
        // Two halves of one idea, kept apart the way every other panel here is: the shell
        // PUSHES where the 3D cursor is, and PULLS what a memory panel was asked to select.
        // No panel holds a cursor, a cache or an engine pointer.

        // Where the cursor is, in the address the caches are keyed by: the unit's anchor
        // chunk plus its cascade.
        struct CursorCacheLink {
            bool     active = false;
            uint32_t lod = 0;
            int32_t  anchorCx = 0, anchorCy = 0, anchorCz = 0;
            uint32_t anchorMacro = 0xFFFFFFFFu;
        };

        void setCursorCacheLink(const CursorCacheLink& link) { cursorLink = link; }
        const CursorCacheLink& cursorCacheLink() const { return cursorLink; }

        // A block someone clicked in the Treemap or the Density Cache, for the shell to
        // turn into a cursor move. Carries a CHUNK, because that is what a cache block
        // knows about itself; the shell converts it to a unit at that cascade.
        struct CacheSelectionRequest {
            bool     wanted = false;
            uint32_t lod = 0;
            int32_t  cx = 0, cy = 0, cz = 0;
            const char* source = "";
        };

        bool consumeCacheSelection(CacheSelectionRequest& out) {
            if (!cacheSelection.wanted) return false;
            out = cacheSelection;
            cacheSelection = CacheSelectionRequest{};
            return true;
        }

        bool consumePickerRequest(PickerRequest& outRequest) {
            return pickerPanel.consumeRequest(outRequest);
        }

        void setSceneTexture(ImTextureID texture) { sceneTexture = texture; }

        const ViewportState& viewport() const { return viewportPanel.state(); }

        AssetBrowser&   contentBrowser() { return assetBrowser; }
#ifdef VOXEL_DX12_ONLY
        ProceduralPanel& materialPanel() { return procedural; }
#endif
        void bindWorkspace(TerrainPanel* t,EditorCamera* c) { terrain=t; camera=c; }
        ViewportPanel&  viewportControls() { return viewportPanel; }
        SceneHierarchy& hierarchy() { return sceneHierarchy; }

        const renderer::GrassSettings& grassSettings() const { return grass; }
        const renderer::GridSettings& gridSettings() const { return grid; }

        bool consumeViewportResize(uint32_t& outWidth, uint32_t& outHeight) {
            return viewportPanel.consumeResize(outWidth, outHeight);
        }

        EditorMode mode() const { return currentMode; }

        bool consumeModeToggleRequest();

        void setMode(EditorMode newMode) { currentMode = newMode; }

        bool wantsExit() const { return exitRequested; }

        void openVoxelizeConfirm(uint64_t layerUuid, uint64_t pages, uint64_t bytes) {
            voxelizePrompt.layer = layerUuid;
            voxelizePrompt.pages = pages;
            voxelizePrompt.bytes = bytes;
            voxelizePrompt.open  = layerUuid != 0;
        }

        void confirmVoxelizeWithoutPrompting(uint64_t layerUuid) {
            voxelizePrompt = VoxelizePrompt{};
            voxelizeConfirmed = layerUuid;
        }

        uint64_t consumeVoxelizeConfirmed() {
            const uint64_t layer = voxelizeConfirmed;
            voxelizeConfirmed = 0;
            return layer;
        }

        EditorShortcuts& shortcuts() { return keyboard; }

        void openProfiler() { showProfiler = true; }

        // For --toroidal-debug. The panel owns its own settings; this reaches in only to
        // set the ones a command line can name, which is the same thing a click would do.
        void openToroidalCache(ToroidalSliceMode slice, ToroidalColorMode color, int lod) {
            toroidalPanel.open(slice, color, lod);
        }

        void openToroidal2D(uint32_t lod, Toroidal2DPlane plane) {
            toroidal2d.open(lod, plane);
            toroidal2d.setView(&toroidalPanel.view());
        }

    private:
        void applyTheme();
        std::array<bool*,20> workspaceFlags();
        void drawDockHost();
        void buildDefaultLayout(ImGuiID dockspaceId, const ImVec2& size);
        void drawMenuBar();
        void drawToolbar();
        void drawStatusBar();
        void drawConsole();
        void drawStatistics();
        void drawViewportSettings();

        void drawVoxelSettings();

        void drawWorldSettings();

        void drawStreamingMetrics();
        void drawGeometryCache();

        void drawPageFeedbackHistogram();

        void drawCacheBudget(const core::GeometryCacheMetrics& metrics);

        void drawVoxelizeStorage();

        void drawCacheTreemapWindow();

        void drawCacheTreemap();

        void drawDensityCache();

        uint32_t liveCascades() const;

        void drawSvoLevels(const core::DensityArenaMetrics& metrics);

        void drawDiagnosticsDumpButton();

        void routeTraceRequests();

        void drawFallbackDebugControls();

        // The LOD isolation filter: which cascades reach the screen. Display only -- see
        // the note on VoxelRenderManager::setDrawLodMask.
        void drawLodIsolationControls();

        void drawBitstreamCache();

        void newScene();
        void openScene();
        void saveScene(bool forceDialog);

        void routeShortcuts(EditorContext input);

        core::EngineContext* context = nullptr;
        EditorScene* scene = nullptr;

        EditorUndo* undo = nullptr;

        struct VoxelizePrompt {
            uint64_t layer = 0;
            uint64_t pages = 0;
            uint64_t bytes = 0;
            bool     open  = false;
        };
        VoxelizePrompt voxelizePrompt;
        uint64_t voxelizeConfirmed = 0;

        void drawVoxelizeConfirm();

        AssetBrowser   assetBrowser;
        CameraPanel    cameraPanel;
        PickerPanel    pickerPanel;
        ProfilerPanel  profilerPanel;
        ToroidalCachePanel toroidalPanel;
        Toroidal2DInspector toroidal2d;
        SceneHierarchy sceneHierarchy;
        TerrainPanel* terrain=nullptr;
        EditorCamera* camera=nullptr;
        ViewportPanel  viewportPanel;

        EditorShortcuts keyboard;
        std::filesystem::path keymapPath;
        bool showEditorSettings = false;
        bool graphicsSaveFailed = false;
        bool motionSaveFailed = false;
        bool persistMotion = false;
        EditorAction menuHistory = EditorAction::None;

        renderer::GridSettings grid;
        renderer::GrassSettings grass;

        ImTextureID sceneTexture = 0;

        EditorMode currentMode = EditorMode::Edit;
        bool modeToggleRequested = false;

        bool showOutliner        = true;
        bool& showDetails = viewportPanel.showDetails;
        bool showContentBrowser  = true;
        bool showConsole         = true;
        bool showStatistics      = true;
        bool showViewportSettings = true;
        bool showWorldSettings   = true;
        bool showLighting        = false;
        bool showCameraPanel     = true;
        bool showPickerPanel     = false;

        bool showProfiler        = false;

        bool showStreamingMetrics = false;

        bool showGeometryCache   = true;

        bool showCacheTreemap    = false;
        bool showDensityCache    = false;
        bool showMaterials       = false;
#ifdef VOXEL_DX12_ONLY
        ProceduralPanel procedural;
#endif
        void drawMaterials();
        bool showBitstreamCache  = false;

        bool showDemoWindow      = false;

        core::GlobalVoxelSettings worldDraft;

        core::GlobalVoxelSettings worldDraftBase;

        bool worldDraftSeeded = false;

        core::VoxelMemoryBudget cacheBudgetDraft;
        core::VoxelMemoryBudget cacheBudgetBase;
        bool cacheBudgetSeeded = false;

        struct CacheTreemap {
            enum class Colour : int {
                Lod = 0,
                State,
                Chunk,
                Count
            };

            Colour colour       = Colour::Lod;
            bool   groupByChunk = true;
            bool   showMesh     = true;

            bool frozen = false;

            std::vector<core::GeometryCacheBlock> blocks;

            struct Group {
                uint32_t macroIdx  = 0;
                uint32_t cx = 0, cy = 0, cz = 0;
                uint32_t first = 0, count = 0;
                uint64_t bytes = 0, usedBytes = 0;
            };

            std::vector<uint32_t>    order;
            std::vector<Group>       groups;
            std::vector<double>      weights;
            std::vector<TreemapRect> rects;
            std::vector<TreemapRect> groupRects;

            static constexpr uint32_t kAggregate = 0xFFFFFFFFu;
            struct Cell {
                TreemapRect rect;
                uint32_t    block = kAggregate;
                uint32_t    group = 0;
            };
            std::vector<Cell> cells;
        };

        CacheTreemap cacheTreemap;

        CursorCacheLink       cursorLink;
        CacheSelectionRequest cacheSelection;

        struct DensityCacheView {
            enum class Colour : int {
                Cascade = 0,
                Status,
                Age,
                Hold,
                Count
            };

            Colour colour = Colour::Cascade;

            bool frozen = false;

            std::vector<core::DensityArenaSlot> slots;

            std::string lastDumpPath;
        };

        DensityCacheView densityCache;

        struct BitstreamCacheView {
            // "Distance" was a colour mode here and it answered a question this panel is
            // not about: L2 is a compressed tier keyed by cascade and sector, and how far
            // a sector is from the camera says nothing about whether it is worth its
            // bytes. Residency is what the panel exists to show -- the same chunk can be
            // compressed here and unpacked in the density cache, or compressed here and
            // nowhere else, and those are different amounts of memory for the same data.
            enum class Colour : int {
                Residency = 0,
                Layer,
                Size,
                Count
            };

            Colour colour = Colour::Residency;

            bool frozen = false;

            core::BitstreamCacheView snapshot;

            std::vector<double>      cascadeWeights;
            std::vector<TreemapRect> cascadeRects;

            std::vector<double>      weights;
            std::vector<TreemapRect> rects;
        };

        BitstreamCacheView bitstreamCache;

        // The flat ground grid is hidden while Pick is armed: it is a plane through the
        // volume being inspected and it reads as geometry in a wireframe view. The user's
        // own choice is remembered and put back when they leave.
        bool gridHiddenForPicker = false;
        bool gridEnabledBeforePicker = true;

        bool layoutResetRequested = false;
        bool exitRequested        = false;
    };
}
