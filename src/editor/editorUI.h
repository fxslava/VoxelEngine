#pragma once
#include "core/renderContracts.h"
#include "scene/sceneComponents.h"
#include "editor/input/editorShortcuts.h"
#include "editor/panels/assetBrowser.h"
#include "editor/panels/sceneHierarchy.h"
#include "editor/panels/viewportPanel.h"

#include <DirectXMath.h>
#include <cstdint>
#include <imgui.h>
#include <string>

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

        bool layoutResetRequested = false;
        bool exitRequested        = false;
    };
}
