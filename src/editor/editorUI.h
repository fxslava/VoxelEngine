#pragma once
#include "core/engineContext.h"   // GeometryCacheBlock: the treemap's snapshot buffer
#include "core/renderContracts.h"
#include "scene/sceneComponents.h"
#include "editor/input/editorShortcuts.h"
#include "editor/panels/assetBrowser.h"
#include "editor/panels/sceneHierarchy.h"
#include "editor/panels/viewportPanel.h"
#include "editor/treemapLayout.h"

#include <DirectXMath.h>
#include <cstdint>
#include <imgui.h>
#include <string>
#include <vector>

namespace core { struct EngineContext; class AssetManager; class MaterialLibrary; }

namespace editor {

    class EditorScene;
    class EditorUndo;
    class ThumbnailCache;

    // What the editor is doing with time. EDIT is the authoring state: nothing
    // simulates, and the scene is exactly what the user typed. PLAY runs the
    // physics step. The distinction is owned here because the toolbar is what
    // sets it, but EditorApp is what acts on it.
    enum class EditorMode {
        Edit,
        Play
    };

    // ==========================================================================
    // EDITOR UI
    //
    // Owns the whole editor layout: the theme, the full-screen dock host, the
    // toolbar and every panel. Nothing outside this target knows the layout
    // exists -- the engine sees only the small ViewportState struct that comes
    // back out.
    //
    // The panels themselves live in panels/ and own their own state. This type
    // decides where they sit and in what order they are submitted, and forwards
    // the few things they need from outside (the scene, the asset database, this
    // frame's camera). It never reaches into one panel on another's behalf.
    //
    // render() must be called between ImGui::NewFrame() and ImGui::Render().
    // ==========================================================================
    class EditorUI {
    public:
        void initialize(core::EngineContext* ctx,
                        EditorScene* editorScene,
                        EditorUndo* undoHistory,
                        core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        ThumbnailCache* thumbnailCache,
                        const std::string& contentRoot);

        /// `view` and `projection` are the matrices this frame's scene image was
        /// rendered with; the Viewport needs them to place its manipulator.
        void render(const DirectX::XMMATRIX& view, const DirectX::XMMATRIX& projection);

        // Descriptor of the offscreen scene target, handed over each frame.
        // Zero means "nothing to show" and the Viewport draws its placeholder.
        void setSceneTexture(ImTextureID texture) { sceneTexture = texture; }

        const ViewportState& viewport() const { return viewportPanel.state(); }

        // Panels EditorApp has to talk to: the browser to drain placement
        // requests, the viewport for the gizmo mode and drops, the hierarchy for
        // "focus the selection".
        AssetBrowser&   contentBrowser() { return assetBrowser; }
        ViewportPanel&  viewportControls() { return viewportPanel; }
        SceneHierarchy& hierarchy() { return sceneHierarchy; }

        // Authored grid state. The UI owns it; EditorApp republishes it to the
        // renderer each frame, so edits land on the very next frame.
        const renderer::GridSettings& gridSettings() const { return grid; }

        bool consumeViewportResize(uint32_t& outWidth, uint32_t& outHeight) {
            return viewportPanel.consumeResize(outWidth, outHeight);
        }

        // --- mode -------------------------------------------------------------
        EditorMode mode() const { return currentMode; }

        /// True for one frame when the toolbar's Play/Stop button was pressed.
        /// EditorApp performs the transition, because entering Play means
        /// building physics bodies and leaving it means restoring the scene --
        /// neither of which is the UI's business.
        bool consumeModeToggleRequest();

        /// Reflects the transition EditorApp actually performed. Kept separate
        /// from the request so a failed Play (no physics engine) cannot leave the
        /// button showing a state the editor is not in.
        void setMode(EditorMode newMode) { currentMode = newMode; }

        bool wantsExit() const { return exitRequested; }

        // ══ THE VOXELIZE CONFIRMATION ═════════════════════════════════════════
        //
        // ⚠️ A MODAL, AND IT IS NOT A COURTESY. Voxelizing is the largest single
        // memory commitment the user can ask for and it is IRREVERSIBLE by
        // re-authoring -- density -> AST is not invertible. The estimate has to be
        // in front of them before anything runs, which is what the old disabled
        // "Freeze to Static Layer..." item said and never got to keep.

        /// Opens the modal for @p layerUuid. The COST IS PASSED IN rather than
        /// computed here: only EditorVoxelWorld can answer it, and having this
        /// header reach for it would drag the whole compute layer into everything
        /// that draws a panel.
        void openVoxelizeConfirm(uint64_t layerUuid, uint64_t pages, uint64_t bytes) {
            voxelizePrompt.layer = layerUuid;
            voxelizePrompt.pages = pages;
            voxelizePrompt.bytes = bytes;
            voxelizePrompt.open  = layerUuid != 0;
        }

        /**
         * @brief Confirms @p layerUuid without opening the modal.
         *
         * ⚠️ FOR AN UNATTENDED RUN AND FOR NOTHING ELSE. The modal is the
         * user's only sight of what a voxelize costs before it is spent, so
         * skipping it in an interactive session would be exactly the surprise
         * this whole confirmation exists to prevent -- `--voxelize-layer` is the
         * one caller, and it has nobody to show a dialog to and nobody to click
         * it. See EditorRunOptions::voxelizeOnStartup.
         */
        void confirmVoxelizeWithoutPrompting(uint64_t layerUuid) {
            voxelizePrompt = VoxelizePrompt{};
            voxelizeConfirmed = layerUuid;
        }

        /// The layer the user CONFIRMED, once, or 0. Cleared by the read, so the
        /// caller cannot start the same migration twice by asking twice.
        uint64_t consumeVoxelizeConfirmed() {
            const uint64_t layer = voxelizeConfirmed;
            voxelizeConfirmed = 0;
            return layer;
        }

        // --- keyboard ----------------------------------------------------------
        //
        // The table is polled at the end of render(), once the panels have been
        // submitted and their focus is this frame's. Actions this type owns --
        // the file commands, the manipulator modes, the transport -- are handled
        // there and then; the rest are left latched for EditorApp, which owns the
        // camera, the document and the undo history.
        EditorShortcuts& shortcuts() { return keyboard; }

    private:
        void applyTheme();
        void drawDockHost();
        void buildDefaultLayout(ImGuiID dockspaceId, const ImVec2& size);
        void drawMenuBar();
        void drawToolbar();
        void drawStatusBar();
        void drawConsole();
        void drawStatistics();
        void drawViewportSettings();

        /// Cubes vs. smooth mesh. Drawn inside Viewport Settings.
        void drawVoxelSettings();

        /// The voxel grid the scene is authored against, plus the destructive
        /// world operations. Its own panel rather than another section of
        /// Viewport Settings: everything in there is a per-user view preference
        /// that is never saved, and everything in here is authored document
        /// state that is.
        void drawWorldSettings();

        /**
         * @brief Live counters for the tiered packet streamer.
         *
         * A diagnostic panel, not an authoring one -- there is nothing to edit
         * in it, and the streaming radii it reports are set from World
         * Settings. It exists because tiered streaming is invisible when it
         * works: the only evidence that anything is happening is that the
         * viewport never stalls, and the only way to tell a healthy stream from
         * one that is quietly thrashing is to watch the traffic.
         *
         * Off by default for the same reason.
         */
        void drawStreamingMetrics();
        void drawGeometryCache();

        /// The PageID feedback loop's request distribution, by cascade. Drawn
        /// inside the Geometry Cache panel because the decision it informs is
        /// the one made with that panel's sliders -- see the block comment on
        /// the definition.
        void drawPageFeedbackHistogram();

        /// The pool-size controls inside it. Takes the metrics it is drawn
        /// beside rather than querying again, because which of the two sliders
        /// is live is decided by which pool has capacity -- and reading that
        /// twice in one frame is how a panel ends up disagreeing with itself.
        void drawCacheBudget(const core::GeometryCacheMetrics& metrics);

        /// The WizTree view. A WINDOW OF ITS OWN since shift 19 -- it is a
        /// canvas rather than a stack of widgets, it owns a hit test, a colour
        /// scheme and a layout pass, and a map is worth reading at a size the
        /// panel that used to host it could never give it.
        void drawCacheTreemapWindow();

        /// The map's body, without the Begin/End, so the window above stays
        /// three lines.
        void drawCacheTreemap();

        /**
         * @brief The DENSITY pool: one cell per arena slot, every cascade in one
         *        grid, coloured by the shared cascade thermogradient.
         *
         * ⚠️ NOT A TREEMAP, because of the shape of the thing shown rather than
         * a preference. Area encodes SIZE, which is right for the geometry cache
         * and meaningless here: every density slot is the same 32,768 bytes at
         * every cascade (coarsePageSpace.h), so a squarified layout over equal
         * weights degenerates into a grid anyway, with a layout pass and the
         * false suggestion that the sizes mean something.
         *
         * A uniform grid says what IS true of this pool: how full it is, WHERE
         * the free slots sit, how much is held for something other than what the
         * camera is looking at -- and, across the cascade bands, whether rule 4's
         * walk up the tree had anywhere to land.
         */
        void drawDensityCache();

        /// Cascades the live chain runs, or the palette's full length when
        /// there is no voxel world to ask. Every "for each cascade" loop in the
        /// UI is bounded by this rather than by a compiled-in depth.
        uint32_t liveCascades() const;

        /// The cascade table UNDER the Density Cache's slot grid: one row per
        /// live cascade, showing what rule 4's walk up the tree would find. The
        /// grid is the picture and this is its reference, so it follows it.
        void drawDensityCascades(const core::DensityArenaMetrics& metrics);

        /// "Dump diagnostics": writes the density slots, the geometry blocks,
        /// the last PageID readback and the scout's per-ray records to disk.
        /// Drawn in the Density Cache window; see the definition for why there.
        void drawDiagnosticsDumpButton();

        /// Rule 5's control and rule 4's counters, drawn together at the bottom
        /// of the Voxel Cache panel. See the definition for why they are not two
        /// separate things.
        void drawFallbackDebugControls();

        /**
         * @brief The L2 bitstream cache: which compressed sectors are resident,
         *        how big each is, and how far it is from the camera.
         *
         * ══ THE ONE QUESTION IT ANSWERS THAT NOTHING ELSE CAN ═══════════════
         *
         * As of shift 23 the radius streamer aims at L2 rather than at L1
         * (voxelStreamer.h), and "is radius-based sector loading working" has no
         * counter that answers it. The pool's byte total rises either way. What
         * distinguishes a working radius from a broken one is the SHAPE of the
         * residency -- a ball around the viewer against a scatter of whatever the
         * camera has ever flown past -- so the default colouring is distance, and
         * the load radius is drawn on the legend as the scale.
         *
         * A treemap rather than the grid the Density Cache window uses, and for
         * the reason stated over drawCacheTreemap(): these entries are
         * variable-size by an order of magnitude (an air sector against a dense
         * one), so area has to mean bytes. The density arena's cells are uniform
         * and a grid shows that pool completely.
         */
        void drawBitstreamCache();

        // --- scene file commands, driven from the File menu --------------------
        void newScene();
        void openScene();
        void saveScene(bool forceDialog);

        /// Polls the shortcut table and acts on the actions this type owns.
        void routeShortcuts();

        core::EngineContext* context = nullptr;
        EditorScene* scene = nullptr;

        // The history, so the Edit menu can name what Ctrl+Z would undo and grey
        // itself out when there is nothing. Owned by EditorApp -- it has to
        // outlive a Play session, and it is cleared from the same place the
        // document is replaced.
        EditorUndo* undo = nullptr;

        /// The pending "Voxelize Procedural Layer" confirmation, if any.
        struct VoxelizePrompt {
            uint64_t layer = 0;
            uint64_t pages = 0;
            uint64_t bytes = 0;
            bool     open  = false;
        };
        VoxelizePrompt voxelizePrompt;
        uint64_t voxelizeConfirmed = 0;

        /// Draws the modal above. Called from render(), like every other panel.
        void drawVoxelizeConfirm();

        AssetBrowser   assetBrowser;
        SceneHierarchy sceneHierarchy;
        ViewportPanel  viewportPanel;

        EditorShortcuts keyboard;

        renderer::GridSettings grid;

        ImTextureID sceneTexture = 0;

        EditorMode currentMode = EditorMode::Edit;
        bool modeToggleRequested = false;

        bool showOutliner        = true;
        bool showDetails         = true;
        bool showContentBrowser  = true;
        bool showConsole         = true;
        bool showStatistics      = true;
        bool showViewportSettings = true;
        bool showWorldSettings   = true;
        /// Diagnostic, so off until asked for. See drawStreamingMetrics().
        bool showStreamingMetrics = false;
        /// ON by default while the cached representation is being validated:
        /// it carries the only control that can A/B it against the old path,
        /// and a diagnostic nobody can find is not a diagnostic. Drop this to
        /// false once the per-frame extraction is gone.
        bool showGeometryCache   = true;

        // ⚠️ BOTH MAPS ARE OFF BY DEFAULT, AND THAT IS THE POINT OF MOVING THEM
        // OUT. Docked at the bottom of the Geometry Cache panel, the treemap was
        // drawn -- and its whole-cache snapshot taken -- on every frame that
        // panel was open, which is every frame, because the panel above it
        // carries the A/B control. A window of its own is a window that is shut
        // when nobody is reading it, and a shut window costs nothing at all.
        bool showCacheTreemap    = false;
        bool showDensityCache    = false;
        bool showBitstreamCache  = false;

        bool showDemoWindow      = false;

        // ----------------------------------------------------------------------
        // THE WORLD SETTINGS PANEL'S WORKING COPY
        //
        // Edited freely and pushed to the world only on Apply. A live-applied
        // grid would rebuild the SVO on every frame of a drag -- each rebuild a
        // full reallocation of the page pool and a re-voxelisation -- so this is
        // one of the few places in the editor where a deliberate commit step is
        // the right answer rather than a missing one.
        //
        // Seeded from the running world the first time the panel draws, and
        // re-seeded whenever the world changes underneath it (a scene load), so
        // it never shows a grid nothing is running.
        // ----------------------------------------------------------------------
        core::GlobalVoxelSettings worldDraft;

        /// The live settings the draft was taken from. Comparing the world
        /// against THIS is what distinguishes "the user edited the draft" from
        /// "the world changed underneath it"; see the seeding block in the .cpp.
        core::GlobalVoxelSettings worldDraftBase;

        bool worldDraftSeeded = false;

        // The Geometry Cache panel's pool-size draft. Same working-copy pattern
        // as worldDraft above and for the same reason: applying reallocates a
        // VRAM pool, so it cannot happen on a slider's every frame.
        //
        // `Base` is what the draft was seeded FROM, so a change made elsewhere
        // (a scene load flipping the render mode, say) can be told apart from a
        // change the user is in the middle of typing.
        core::VoxelMemoryBudget cacheBudgetDraft;
        core::VoxelMemoryBudget cacheBudgetBase;
        bool cacheBudgetSeeded = false;

        // ----------------------------------------------------------------------
        // THE GEOMETRY CACHE TREEMAP
        //
        // Everything the WizTree view needs between frames. The scratch vectors
        // are members rather than locals because this is rebuilt every frame the
        // panel is open and each one would otherwise be a few thousand-element
        // allocation per frame for a panel whose whole job is to not perturb
        // what it is measuring.
        // ----------------------------------------------------------------------
        struct CacheTreemap {
            /// What a cell's hue means. Layer attribution is deliberately NOT
            /// here -- see the note over drawCacheTreemap().
            enum class Colour : int {
                Lod = 0,        ///< The default: the shared cascade thermogradient.
                State,          ///< Resident / Stale / Baking.
                Chunk,          ///< Hue hashed from the macro index.
                Count
            };

            Colour colour       = Colour::Lod;
            bool   groupByChunk = true;   ///< Two-level: chunks are the folders.
            bool   showMesh     = true;

            /// Stops re-reading the cache, so a cell can be studied while the
            /// bake keeps running. Without it a hovered cell moves out from
            /// under the cursor on the next publish.
            bool frozen = false;

            /// This frame's snapshot (or the frame `frozen` was set on).
            std::vector<core::GeometryCacheBlock> blocks;

            /// One chunk: the "folder" of the two-level map. `first`/`count`
            /// are a contiguous range into `order`, which is what lets a chunk
            /// own a set of blocks without a vector of its own per chunk.
            struct Group {
                uint32_t macroIdx  = 0;
                uint32_t cx = 0, cy = 0, cz = 0;
                uint32_t first = 0, count = 0;
                uint64_t bytes = 0, usedBytes = 0;
            };

            // --- layout scratch ------------------------------------------------
            std::vector<uint32_t>    order;   ///< Into `blocks`: grouped, each run sorted by size.
            std::vector<Group>       groups;  ///< Sorted by `bytes`, descending.
            std::vector<double>      weights; ///< Reused by both layout levels.
            std::vector<TreemapRect> rects;   ///< The inner level's output.
            std::vector<TreemapRect> groupRects;

            /// What was actually drawn, for the hit test. `block` indexes
            /// `blocks`, or is kAggregate for a chunk cell that was too small to
            /// subdivide and stands for the whole group.
            static constexpr uint32_t kAggregate = 0xFFFFFFFFu;
            struct Cell {
                TreemapRect rect;
                uint32_t    block = kAggregate;
                uint32_t    group = 0;  ///< Into `groups`.
            };
            std::vector<Cell> cells;
        };

        CacheTreemap cacheTreemap;

        // ----------------------------------------------------------------------
        // THE DENSITY CACHE VIEW
        //
        // Far less state than the treemap needs, and that is the whole argument
        // for it being a different view rather than the same one with a flag:
        // there is no grouping, no weighting, no layout pass and no sort. A slot
        // index IS the cell index, so the hit test is two divisions.
        // ----------------------------------------------------------------------
        struct DensityCacheView {
            /// What a cell's hue means.
            enum class Colour : int {
                Cascade = 0,  ///< The default. The shared LOD thermogradient.
                Status,       ///< Free / Resident / Ghost neighbour / Encoding.
                Age,          ///< Ticks since last use -- the LRU's own ranking.
                Hold,         ///< Why a slot cannot be taken: pinned, locked, dirty.
                Count
            };

            Colour colour = Colour::Cascade;

            /// Same argument as the treemap's: a live grid re-colours under the
            /// cursor while a bake churns the arena, and studying one slot needs
            /// the picture to hold still.
            bool frozen = false;

            /// EVERY live arena's slots, cascade-major. The pool is one cache
            /// with eleven arenas in it and the question worth asking of it --
            /// did rule 4's walk up the tree have anywhere to land -- is about
            /// the arenas TOGETHER. Each slot carries its own `lod`, which is
            /// what lets one grid hold index spaces of eleven different scales
            /// without a tooltip lying about which.
            std::vector<core::DensityArenaSlot> slots;

            /// Where the last "Dump diagnostics" landed, echoed under the
            /// button. Empty until one has been taken.
            std::string lastDumpPath;
        };

        DensityCacheView densityCache;

        // ----------------------------------------------------------------------
        // THE L2 BITSTREAM CACHE VIEW
        //
        // Between the other two in the amount of state it needs: a treemap's
        // layout scratch, but only ONE level of it -- sectors are grouped by
        // layer, and a scene has a handful of layers rather than the hundreds of
        // chunks the geometry cache groups by, so the outer level is a row of
        // headers rather than a nested map.
        // ----------------------------------------------------------------------
        struct BitstreamCacheView {
            enum class Colour : int {
                Distance = 0,   ///< The default. Metres from the camera.
                Layer,          ///< Hue per layer, for a scene with several.
                Size,           ///< Container bytes -- air sectors against dense ones.
                Count
            };

            Colour colour = Colour::Distance;

            /// Same argument as the other two views': a sector faulting in under
            /// the cursor moves the cell out from under it.
            bool frozen = false;

            core::BitstreamCacheView snapshot;

            /// Layout scratch, reused frame to frame.
            std::vector<uint32_t>    order;
            std::vector<double>      weights;
            std::vector<TreemapRect> rects;
        };

        BitstreamCacheView bitstreamCache;

        bool layoutResetRequested = false;
        bool exitRequested        = false;
    };
}
