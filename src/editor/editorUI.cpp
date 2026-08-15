#include "editor/editorUI.h"

#include "core/debugRegistry.h"
#include "core/debugVariable.h"
#include "core/engineContext.h"
#include "core/logger.h"
#include "editor/commands/editorUndo.h"
#include "editor/editorScene.h"
#include "editor/fileDialog.h"

#include "compute/svo/svoManager.h"   // SVO_PAGE_DIM / SVO_MAX_LODS, reported read-only

#include <ImGuizmo.h>
#include <imgui_internal.h>   // DockBuilder*: building the default layout in code

#include <windows.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

    /// Field-by-field, because GlobalVoxelSettings holds a std::string and is
    /// therefore not memcmp-able as a whole -- a padding byte or the string's
    /// internal buffer pointer would make two identical settings compare
    /// different, and the World Settings panel would show "unapplied changes"
    /// forever with Apply armed to rebuild the world on a no-op.
    ///
    /// renderMode is DELIBERATELY EXCLUDED. It is the one setting that applies
    /// instantly rather than through Apply, so it is never part of the draft's
    /// pending state. Including it would make changing the view mode read as
    /// "the world changed underneath the draft", which re-seeds the panel and
    /// silently discards whatever grid edit the user had half-typed.
    bool sameVoxelSettings(const core::GlobalVoxelSettings& a,
                           const core::GlobalVoxelSettings& b) {
        return a.worldMin.x == b.worldMin.x && a.worldMin.y == b.worldMin.y && a.worldMin.z == b.worldMin.z
            && a.worldMax.x == b.worldMax.x && a.worldMax.y == b.worldMax.y && a.worldMax.z == b.worldMax.z
            && a.gridX == b.gridX && a.gridY == b.gridY && a.gridZ == b.gridZ
            && a.heightmapUri        == b.heightmapUri
            && a.heightmapWidth      == b.heightmapWidth
            && a.heightmapHeight     == b.heightmapHeight
            && a.terrainHeightMetres == b.terrainHeightMetres;
    }

    // ======================================================================
    // PALETTE
    //
    // A five-step neutral grey ramp plus one accent, rather than a hand-picked
    // colour per widget. Every ImGuiCol_ below is assigned from this ramp, which
    // is what keeps unrelated widgets looking like they belong to the same tool:
    // depth is expressed by which step a surface sits on, never by hue.
    //
    // The greys are very slightly blue (B > R) so that the warm accent and any
    // future warning/error colours read as colour against them.
    // ======================================================================
    ImVec4 rgba(int r, int g, int b, float a = 1.0f) {
        return ImVec4(static_cast<float>(r) / 255.0f,
                      static_cast<float>(g) / 255.0f,
                      static_cast<float>(b) / 255.0f,
                      a);
    }

    const ImVec4 kShadow    = rgba(10, 11, 13);    // menu bar, title bar, empty dock space
    const ImVec4 kSurface0  = rgba(23, 24, 28);    // window background
    const ImVec4 kSurface1  = rgba(30, 32, 37);    // frames, unselected tabs, child panes
    const ImVec4 kSurface2  = rgba(41, 44, 51);    // hover
    const ImVec4 kSurface3  = rgba(55, 60, 69);    // active / pressed
    const ImVec4 kBorder    = rgba(9, 10, 12);
    const ImVec4 kText      = rgba(214, 217, 221);
    const ImVec4 kTextDim   = rgba(112, 118, 127);
    const ImVec4 kAccent    = rgba(61, 127, 193);
    const ImVec4 kAccentDim = rgba(45, 84, 125);

    ImVec4 withAlpha(const ImVec4& c, float a) { return ImVec4(c.x, c.y, c.z, a); }

    // Segoe UI at 16px instead of the bundled bitmap font. Ships with every
    // supported Windows version, so this adds no asset to deploy; if it is
    // missing for any reason the default font is used and nothing else changes.
    void installEditorFont() {
        ImGuiIO& io = ImGui::GetIO();

        char windowsDir[MAX_PATH] = {};
        if (GetWindowsDirectoryA(windowsDir, MAX_PATH) != 0) {
            const std::string fontPath = std::string(windowsDir) + "\\Fonts\\segoeui.ttf";

            const DWORD attributes = GetFileAttributesA(fontPath.c_str());
            const bool exists = attributes != INVALID_FILE_ATTRIBUTES
                             && (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0;

            if (exists && io.Fonts->AddFontFromFileTTF(fontPath.c_str(), 16.0f) != nullptr) {
                return;
            }
        }

        LOG_WARN("[Editor] Segoe UI not available; falling back to the built-in ImGui font.");
        io.Fonts->AddFontDefault();
    }
}

namespace editor {

    void EditorUI::initialize(core::EngineContext* ctx,
                              EditorScene* editorScene,
                              EditorUndo* undoHistory,
                              core::AssetManager* assetManager,
                              core::MaterialLibrary* materialLibrary,
                              ThumbnailCache* thumbnailCache,
                              const std::string& contentRoot) {
        context = ctx;
        scene   = editorScene;
        undo    = undoHistory;

        installEditorFont();
        applyTheme();

        assetBrowser.initialize(assetManager, materialLibrary, thumbnailCache, contentRoot);
        sceneHierarchy.initialize(editorScene, undoHistory, assetManager, materialLibrary, ctx,
                                  thumbnailCache);
        viewportPanel.initialize(editorScene, undoHistory);
    }

    // ==========================================================================
    // THEME
    //
    // Three rules, applied uniformly:
    //   1. Geometry is nearly square. 2 px of rounding on frames and tabs is
    //      enough to stop the corners looking sharp at 100% scale; anything more
    //      starts to read as a consumer app rather than a tool. Windows and
    //      child panes are square so docked panels tile without seams.
    //   2. Borders are darker than every surface, never lighter. A 1 px line at
    //      kBorder separates panels the way a DCC tool does, instead of the
    //      lighter outline ImGui ships with.
    //   3. Colour is reserved. The accent appears only where the user has done
    //      something -- selection, a checked box, a docking preview, the overline
    //      on the active tab. Everything else is grey.
    // ==========================================================================
    void EditorUI::applyTheme() {
        ImGuiStyle& style = ImGui::GetStyle();

        // --- geometry ---------------------------------------------------------
        style.WindowPadding     = ImVec2(8.0f, 8.0f);
        style.FramePadding      = ImVec2(8.0f, 4.0f);
        style.CellPadding       = ImVec2(6.0f, 4.0f);
        style.ItemSpacing       = ImVec2(8.0f, 5.0f);
        style.ItemInnerSpacing  = ImVec2(6.0f, 4.0f);
        style.IndentSpacing     = 20.0f;
        style.ScrollbarSize     = 12.0f;
        style.GrabMinSize       = 10.0f;

        style.WindowBorderSize  = 1.0f;
        style.ChildBorderSize   = 1.0f;
        style.PopupBorderSize   = 1.0f;
        style.FrameBorderSize   = 1.0f;
        style.TabBorderSize     = 0.0f;
        style.TabBarBorderSize  = 1.0f;
        style.TabBarOverlineSize = 2.0f;
        style.DockingSeparatorSize = 2.0f;

        style.WindowRounding    = 0.0f;
        style.ChildRounding     = 0.0f;
        style.FrameRounding     = 2.0f;
        style.PopupRounding     = 2.0f;
        style.ScrollbarRounding = 2.0f;
        style.GrabRounding      = 2.0f;
        style.TabRounding       = 2.0f;

        style.WindowTitleAlign  = ImVec2(0.0f, 0.5f);
        style.ButtonTextAlign   = ImVec2(0.5f, 0.5f);
        style.SelectableTextAlign = ImVec2(0.0f, 0.5f);
        style.WindowMenuButtonPosition = ImGuiDir_None; // no collapse arrow on docked panels
        style.SeparatorTextBorderSize  = 1.0f;

        style.AntiAliasedLines     = true;
        style.AntiAliasedLinesUseTex = true;
        style.AntiAliasedFill      = true;

        // --- colours ----------------------------------------------------------
        ImVec4* colors = style.Colors;

        colors[ImGuiCol_Text]                 = kText;
        colors[ImGuiCol_TextDisabled]         = kTextDim;
        colors[ImGuiCol_TextSelectedBg]       = withAlpha(kAccent, 0.45f);
        colors[ImGuiCol_TextLink]             = kAccent;

        colors[ImGuiCol_WindowBg]             = kSurface0;
        colors[ImGuiCol_ChildBg]              = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        colors[ImGuiCol_PopupBg]              = rgba(26, 28, 33, 0.98f);
        colors[ImGuiCol_Border]               = kBorder;
        colors[ImGuiCol_BorderShadow]         = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);

        colors[ImGuiCol_FrameBg]              = kSurface1;
        colors[ImGuiCol_FrameBgHovered]       = kSurface2;
        colors[ImGuiCol_FrameBgActive]        = kSurface3;

        colors[ImGuiCol_TitleBg]              = kShadow;
        colors[ImGuiCol_TitleBgActive]        = kShadow;
        colors[ImGuiCol_TitleBgCollapsed]     = kShadow;
        colors[ImGuiCol_MenuBarBg]            = kShadow;

        colors[ImGuiCol_ScrollbarBg]          = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        colors[ImGuiCol_ScrollbarGrab]        = kSurface2;
        colors[ImGuiCol_ScrollbarGrabHovered] = kSurface3;
        colors[ImGuiCol_ScrollbarGrabActive]  = kAccentDim;

        colors[ImGuiCol_CheckMark]            = kAccent;
        colors[ImGuiCol_SliderGrab]           = kAccentDim;
        colors[ImGuiCol_SliderGrabActive]     = kAccent;

        colors[ImGuiCol_Button]               = kSurface1;
        colors[ImGuiCol_ButtonHovered]        = kSurface2;
        colors[ImGuiCol_ButtonActive]         = kSurface3;

        // Header* also drives Selectable and TreeNode, i.e. every "this row is
        // selected" surface in the outliner -- hence the accent rather than grey.
        colors[ImGuiCol_Header]               = withAlpha(kAccent, 0.35f);
        colors[ImGuiCol_HeaderHovered]        = withAlpha(kAccent, 0.50f);
        colors[ImGuiCol_HeaderActive]         = withAlpha(kAccent, 0.70f);

        colors[ImGuiCol_Separator]            = kBorder;
        colors[ImGuiCol_SeparatorHovered]     = kAccentDim;
        colors[ImGuiCol_SeparatorActive]      = kAccent;

        colors[ImGuiCol_ResizeGrip]           = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        colors[ImGuiCol_ResizeGripHovered]    = withAlpha(kAccent, 0.5f);
        colors[ImGuiCol_ResizeGripActive]     = kAccent;

        colors[ImGuiCol_Tab]                  = kShadow;
        colors[ImGuiCol_TabHovered]           = kSurface2;
        colors[ImGuiCol_TabSelected]          = kSurface0;   // selected tab merges into its panel
        colors[ImGuiCol_TabSelectedOverline]  = kAccent;
        colors[ImGuiCol_TabDimmed]            = kShadow;
        colors[ImGuiCol_TabDimmedSelected]    = kSurface1;
        colors[ImGuiCol_TabDimmedSelectedOverline] = withAlpha(kAccent, 0.35f);

        colors[ImGuiCol_DockingPreview]       = withAlpha(kAccent, 0.60f);
        colors[ImGuiCol_DockingEmptyBg]       = kShadow;

        colors[ImGuiCol_PlotLines]            = kTextDim;
        colors[ImGuiCol_PlotLinesHovered]     = kAccent;
        colors[ImGuiCol_PlotHistogram]        = kAccentDim;
        colors[ImGuiCol_PlotHistogramHovered] = kAccent;

        colors[ImGuiCol_TableHeaderBg]        = kSurface1;
        colors[ImGuiCol_TableBorderStrong]    = kBorder;
        colors[ImGuiCol_TableBorderLight]     = rgba(36, 38, 44);
        colors[ImGuiCol_TableRowBg]           = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        colors[ImGuiCol_TableRowBgAlt]        = ImVec4(1.0f, 1.0f, 1.0f, 0.02f);

        colors[ImGuiCol_DragDropTarget]       = kAccent;
        colors[ImGuiCol_NavCursor]            = kAccent;
        colors[ImGuiCol_NavWindowingHighlight] = withAlpha(kText, 0.70f);
        colors[ImGuiCol_NavWindowingDimBg]    = ImVec4(0.0f, 0.0f, 0.0f, 0.45f);
        colors[ImGuiCol_ModalWindowDimBg]     = ImVec4(0.0f, 0.0f, 0.0f, 0.55f);
    }

    // ==========================================================================
    // FRAME
    // ==========================================================================
    void EditorUI::render(const DirectX::XMMATRIX& view, const DirectX::XMMATRIX& projection) {
#ifdef ENGINE_EDITOR
        // ImGuizmo keeps per-frame state of its own and has to be told the frame
        // started, after ImGui::NewFrame() and before any Manipulate(). It lives
        // here rather than beside NewFrame() in EditorRenderer because the
        // manipulator is a UI concern -- the renderer has no idea one exists.
        ImGuizmo::BeginFrame();
#endif

        drawDockHost();

        // The manipulator stands down while the simulation owns the transforms --
        // and, without the authoring surface, permanently.
#ifdef ENGINE_EDITOR
        viewportPanel.setManipulationEnabled(currentMode == EditorMode::Edit);
#else
        viewportPanel.setManipulationEnabled(false);
#endif
        viewportPanel.draw(sceneTexture, view, projection);

        if (showOutliner)         sceneHierarchy.drawOutliner(&showOutliner);
        if (showDetails)          sceneHierarchy.drawInspector(&showDetails);
        if (showContentBrowser)   assetBrowser.draw(&showContentBrowser);
        if (showConsole)          drawConsole();
        if (showStatistics)       drawStatistics();
        if (showViewportSettings) drawViewportSettings();
        if (showWorldSettings)    drawWorldSettings();
        if (showStreamingMetrics) drawStreamingMetrics();
        if (showGeometryCache) drawGeometryCache();
        if (showDemoWindow)       ImGui::ShowDemoWindow(&showDemoWindow);

        // Last, and that is load-bearing twice over. The Viewport's focus flag
        // has to be this frame's for the manipulator's bare-letter bindings to
        // be gated correctly, and ImGui's shortcut routing has to run after
        // every window that might claim a route has been submitted -- otherwise
        // a rename field that has not been drawn yet cannot take Ctrl+Z away
        // from the scene.
        routeShortcuts();
    }

    // ==========================================================================
    // KEYBOARD
    //
    // The half of the table this type owns: the file commands, because it owns
    // the dialogs; the manipulator modes, because it owns the Viewport panel;
    // and the transport, because it owns the request flag EditorApp acts on.
    //
    // Everything else -- undo, delete, duplicate, framing the selection -- is
    // left latched. Those need the document, the camera or the history, and none
    // of the three belongs to the UI. EditorApp drains them in the same frame.
    // ==========================================================================
    void EditorUI::routeShortcuts() {
        keyboard.poll(viewportPanel.state().focused,
                      sceneHierarchy.isOutlinerFocused(),
                      currentMode == EditorMode::Edit);

        if (keyboard.consume(EditorAction::NewScene))    newScene();
        if (keyboard.consume(EditorAction::OpenScene))   openScene();
        if (keyboard.consume(EditorAction::SaveScene))   saveScene(/*forceDialog*/ false);
        if (keyboard.consume(EditorAction::SaveSceneAs)) saveScene(/*forceDialog*/ true);

#ifdef ENGINE_EDITOR
        if (keyboard.consume(EditorAction::TogglePlay)) modeToggleRequested = true;

        // The manipulator modes moved here out of ViewportPanel's toolbar,
        // where they were three IsKeyPressed() calls with their own copy of the
        // "not while flying, not while typing" gate. That gate is now stated once,
        // in EditorShortcuts::poll(), and applies to every viewport-scoped binding
        // rather than to the three that remembered it.
        if (keyboard.consume(EditorAction::GizmoTranslate)) viewportPanel.setOperation(kGizmoTranslate);
        if (keyboard.consume(EditorAction::GizmoRotate))    viewportPanel.setOperation(kGizmoRotate);
        if (keyboard.consume(EditorAction::GizmoScale))     viewportPanel.setOperation(kGizmoScale);

        if (keyboard.consume(EditorAction::ToggleGizmoSpace)) {
            viewportPanel.setLocalSpace(!viewportPanel.isLocalSpace());
        }
        if (keyboard.consume(EditorAction::ToggleSnap)) {
            viewportPanel.setSnapEnabled(!viewportPanel.snapEnabled());
        }
#endif
    }

    // ==========================================================================
    // DOCK HOST
    //
    // One borderless window pinned to the OS window's work area, carrying the
    // menu bar, the dock space and the status bar. Panels dock into the space in
    // the middle; the host itself is NoDocking so it can never become a dock
    // target and swallow the layout.
    // ==========================================================================
    void EditorUI::drawDockHost() {
        const ImGuiViewport* mainViewport = ImGui::GetMainViewport();

        ImGui::SetNextWindowPos(mainViewport->WorkPos);
        ImGui::SetNextWindowSize(mainViewport->WorkSize);
        ImGui::SetNextWindowViewport(mainViewport->ID);

        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));

        const ImGuiWindowFlags hostFlags =
            ImGuiWindowFlags_MenuBar            | ImGuiWindowFlags_NoDocking |
            ImGuiWindowFlags_NoTitleBar         | ImGuiWindowFlags_NoCollapse |
            ImGuiWindowFlags_NoResize           | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
            ImGuiWindowFlags_NoScrollbar        | ImGuiWindowFlags_NoScrollWithMouse;

        ImGui::Begin("##EditorDockHost", nullptr, hostFlags);
        ImGui::PopStyleVar(3);

        drawMenuBar();
        drawToolbar();

        const ImGuiID dockspaceId = ImGui::GetID("EditorDockSpace");

        // The status bar is laid out as a sibling of the dock space, so the space
        // has to give back its height *plus* the item spacing between the two.
        // Miss the spacing and the host window overflows by 5 px every frame.
        // (The toolbar above needs no such allowance -- it is drawn before the
        // dock space and has already advanced the cursor past itself.)
        const float statusBarHeight = ImGui::GetFrameHeight();
        const float reserved = statusBarHeight + ImGui::GetStyle().ItemSpacing.y;

        // No node yet means no editorLayout.ini was loaded -- i.e. first run, or
        // the user asked for the default layout back.
        if (layoutResetRequested || ImGui::DockBuilderGetNode(dockspaceId) == nullptr) {
            layoutResetRequested = false;
            buildDefaultLayout(dockspaceId,
                               ImVec2(mainViewport->WorkSize.x,
                                      mainViewport->WorkSize.y - reserved));
        }

        ImGui::DockSpace(dockspaceId, ImVec2(0.0f, -reserved), ImGuiDockNodeFlags_None);

        drawStatusBar();

        ImGui::End();
    }

    void EditorUI::buildDefaultLayout(ImGuiID dockspaceId, const ImVec2& size) {
        ImGui::DockBuilderRemoveNode(dockspaceId);
        ImGui::DockBuilderAddNode(dockspaceId, ImGuiDockNodeFlags_DockSpace);
        ImGui::DockBuilderSetNodeSize(dockspaceId, size);

        // Split off the edges first and keep whatever is left as the centre, so
        // the Viewport ends up with the largest node regardless of window size.
        ImGuiID centre = dockspaceId;
        ImGuiID rightTop = ImGui::DockBuilderSplitNode(centre, ImGuiDir_Right, 0.22f, nullptr, &centre);
        const ImGuiID rightBottom = ImGui::DockBuilderSplitNode(rightTop, ImGuiDir_Down, 0.55f, nullptr, &rightTop);
        const ImGuiID bottom = ImGui::DockBuilderSplitNode(centre, ImGuiDir_Down, 0.28f, nullptr, &centre);

        ImGui::DockBuilderDockWindow("Viewport", centre);
        ImGui::DockBuilderDockWindow("World Outliner", rightTop);
        ImGui::DockBuilderDockWindow("Viewport Settings", rightTop);
        ImGui::DockBuilderDockWindow("World Settings", rightTop);
        ImGui::DockBuilderDockWindow("Details", rightBottom);
        ImGui::DockBuilderDockWindow("Statistics", rightBottom);
        ImGui::DockBuilderDockWindow("Content Browser", bottom);
        ImGui::DockBuilderDockWindow("Console", bottom);

        ImGui::DockBuilderFinish(dockspaceId);
    }

    void EditorUI::drawMenuBar() {
        if (!ImGui::BeginMenuBar()) return;

        // Every shortcut hint comes out of the binding table rather than being
        // typed here, so a rebinding cannot leave the menu advertising a key
        // that no longer does anything.
        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("New Scene", keyboard.labelFor(EditorAction::NewScene))) newScene();
            if (ImGui::MenuItem("Open Scene...", keyboard.labelFor(EditorAction::OpenScene))) openScene();
            if (ImGui::MenuItem("Save Scene", keyboard.labelFor(EditorAction::SaveScene))) saveScene(/*forceDialog*/ false);
            if (ImGui::MenuItem("Save Scene As...", keyboard.labelFor(EditorAction::SaveSceneAs))) saveScene(/*forceDialog*/ true);
            ImGui::Separator();
            if (ImGui::MenuItem("Exit", "Alt+F4")) exitRequested = true;
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Edit")) {
            // Named after what they would actually do -- "Undo Move Rock" rather
            // than a bare "Undo" -- because the whole value of a history the user
            // cannot see is being told what the next press will reach.
            const bool editable = (currentMode == EditorMode::Edit);
            const char* undoLabel = (undo && undo->undoName()) ? undo->undoName() : nullptr;
            const char* redoLabel = (undo && undo->redoName()) ? undo->redoName() : nullptr;

            const std::string undoText = undoLabel ? std::string("Undo ") + undoLabel : "Undo";
            const std::string redoText = redoLabel ? std::string("Redo ") + redoLabel : "Redo";

            if (ImGui::MenuItem(undoText.c_str(), keyboard.labelFor(EditorAction::Undo),
                                false, editable && undo && undo->canUndo())) {
                undo->undo();
            }
            if (ImGui::MenuItem(redoText.c_str(), keyboard.labelFor(EditorAction::Redo),
                                false, editable && undo && undo->canRedo())) {
                undo->redo();
            }

            ImGui::Separator();
            ImGui::MenuItem("Preferences...", nullptr, false, false);
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Window")) {
            ImGui::MenuItem("World Outliner",    nullptr, &showOutliner);
            ImGui::MenuItem("Details",           nullptr, &showDetails);
            ImGui::MenuItem("Content Browser",   nullptr, &showContentBrowser);
            ImGui::MenuItem("Console",           nullptr, &showConsole);
            ImGui::MenuItem("Statistics",        nullptr, &showStatistics);
            ImGui::MenuItem("Viewport Settings", nullptr, &showViewportSettings);
            ImGui::MenuItem("World Settings", nullptr, &showWorldSettings);
            ImGui::MenuItem("Streaming Metrics", nullptr, &showStreamingMetrics);
            ImGui::MenuItem("Geometry Cache", nullptr, &showGeometryCache);
            ImGui::Separator();
            ImGui::MenuItem("ImGui Demo", nullptr, &showDemoWindow);
            ImGui::Separator();
            if (ImGui::MenuItem("Reset Layout")) layoutResetRequested = true;
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Help")) {
            ImGui::MenuItem("Documentation", nullptr, false, false);
            ImGui::Separator();
            ImGui::TextDisabled("Dear ImGui %s", IMGUI_VERSION);
            ImGui::EndMenu();
        }

        ImGui::EndMenuBar();
    }

    // ==========================================================================
    // TOOLBAR
    //
    // One row under the menu bar carrying the two things that are always
    // relevant regardless of which panel has focus: the scene file commands and
    // the Play/Stop transport.
    //
    // Play is a *request*, not a state change. EditorApp performs the transition
    // -- it is the only thing holding the physics engine -- and calls setMode()
    // with what actually happened, so a Play that cannot start (no physics) does
    // not leave the button lit.
    // ==========================================================================
    void EditorUI::drawToolbar() {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 4.0f));
        ImGui::PushStyleColor(ImGuiCol_ChildBg, kShadow);

        const float height = ImGui::GetFrameHeight() + 8.0f;
        const bool visible = ImGui::BeginChild("##Toolbar", ImVec2(0.0f, height),
                                               ImGuiChildFlags_None,
                                               ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::PopStyleVar();

        if (visible) {
            if (ImGui::Button("New")) newScene();
            ImGui::SameLine();
            if (ImGui::Button("Open")) openScene();
            ImGui::SameLine();
            if (ImGui::Button("Save")) saveScene(/*forceDialog*/ false);

            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();

#ifdef ENGINE_EDITOR
            // Centred, because the transport is the one control whose position
            // should not move as the file buttons change width.
            const bool playing = (currentMode == EditorMode::Play);
            const char* label = playing ? "Stop" : "Play";

            const float buttonWidth = 90.0f;
            const float centred = (ImGui::GetWindowWidth() - buttonWidth) * 0.5f;
            if (centred > ImGui::GetCursorPosX()) ImGui::SetCursorPosX(centred);

            ImGui::PushStyleColor(ImGuiCol_Button,
                                  playing ? ImVec4(0.62f, 0.24f, 0.22f, 1.0f)
                                          : ImVec4(0.20f, 0.46f, 0.26f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                                  playing ? ImVec4(0.74f, 0.30f, 0.27f, 1.0f)
                                          : ImVec4(0.25f, 0.56f, 0.32f, 1.0f));

            if (ImGui::Button(label, ImVec2(buttonWidth, 0.0f))) {
                modeToggleRequested = true;
            }
            ImGui::PopStyleColor(2);

            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(playing
                    ? "Stop the simulation and restore the scene as authored"
                    : "Run physics from the current scene state");
            }

            if (playing) {
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(0.90f, 0.62f, 0.25f, 1.0f), "SIMULATING");
            }
#else
            // No transport without the authoring surface: the scene is
            // simulating from the moment it has streamed in, and a Stop the app
            // would refuse to honour is worse than no button at all.
            ImGui::TextColored(ImVec4(0.90f, 0.62f, 0.25f, 1.0f), "RUNTIME");
#endif
        }

        ImGui::EndChild();
        ImGui::PopStyleColor();
    }

    bool EditorUI::consumeModeToggleRequest() {
        if (!modeToggleRequested) return false;

        modeToggleRequested = false;
        return true;
    }

    // ==========================================================================
    // SCENE FILES
    //
    // Editing the scene while it is simulating and then saving would write the
    // simulation's output over the authored state, so every one of these is
    // refused in Play. Refusing with a log line rather than a modal is
    // deliberate: the Stop button is right there, and a dialog for something the
    // user can undo by pressing it would be noise.
    // ==========================================================================
    void EditorUI::newScene() {
        if (!scene) return;

        if (currentMode == EditorMode::Play) {
            LOG_WARN("[Editor] Stop the simulation before starting a new scene.");
            return;
        }

        scene->clear();

        // The history describes edits to entities that no longer exist. Keeping
        // it would let one Ctrl+Z resurrect a component of a deleted document
        // into an empty scene.
        if (undo) undo->clear();

        LOG_INFO("[Editor] New scene.");
    }

    void EditorUI::openScene() {
        if (!scene) return;

        if (currentMode == EditorMode::Play) {
            LOG_WARN("[Editor] Stop the simulation before opening a scene.");
            return;
        }

        const std::string path = openFileDialog(
            ImGui::GetMainViewport()->PlatformHandleRaw,
            "Open Scene",
            "Scene files\0*.scene\0JSON\0*.json\0All files\0*.*\0");

        if (path.empty()) return;   // cancelled

        // Cleared whether or not the load succeeds. fromJson() leaves the open
        // document untouched on a parse failure, so the history would still be
        // valid in that case -- but "did my undo survive that?" is not a
        // question a user should have to ask, and a load is not an edit.
        if (undo) undo->clear();

        scene->loadFromFile(path);
    }

    void EditorUI::saveScene(bool forceDialog) {
        if (!scene) return;

        if (currentMode == EditorMode::Play) {
            LOG_WARN("[Editor] Stop the simulation before saving â€” Play mode moves objects, "
                     "and saving now would overwrite the authored scene with the simulation's output.");
            return;
        }

        std::string path = scene->currentPath();
        if (forceDialog || path.empty()) {
            path = saveFileDialog(
                ImGui::GetMainViewport()->PlatformHandleRaw,
                "Save Scene",
                "Scene files\0*.scene\0JSON\0*.json\0All files\0*.*\0",
                "scene",
                path.empty() ? std::string("Untitled.scene") : path);
        }

        if (path.empty()) return;   // cancelled
        scene->saveToFile(path);
    }

    void EditorUI::drawStatusBar() {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 2.0f));
        ImGui::PushStyleColor(ImGuiCol_ChildBg, kShadow);

        const bool visible = ImGui::BeginChild("##StatusBar",
                                               ImVec2(0.0f, ImGui::GetFrameHeight()),
                                               ImGuiChildFlags_None,
                                               ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::PopStyleVar();

        if (visible) {
            const ViewportState& view = viewportPanel.state();

            ImGui::TextDisabled(currentMode == EditorMode::Play ? "Simulating" : "Ready");

            ImGui::SameLine();
            ImGui::TextDisabled("|");

            // The open document, and whether it has unsaved edits. The asterisk
            // is the whole point of EditorScene tracking a dirty flag.
            ImGui::SameLine();
            if (scene) {
                const std::string& path = scene->currentPath();
                ImGui::TextDisabled("%s%s",
                                    path.empty() ? "Untitled" : path.c_str(),
                                    scene->isDirty() ? " *" : "");
            }

            ImGui::SameLine();
            ImGui::TextDisabled("|");

            ImGui::SameLine();
            if (view.isVisible()) {
                ImGui::TextDisabled("Viewport %ux%u (%.2f:1)",
                                    view.width, view.height,
                                    static_cast<double>(view.aspectRatio()));
            } else {
                ImGui::TextDisabled("Viewport hidden");
            }

            const ImGuiIO& io = ImGui::GetIO();
            char frameInfo[64] = {};
            std::snprintf(frameInfo, sizeof(frameInfo), "%.1f FPS  %.2f ms",
                          static_cast<double>(io.Framerate),
                          io.Framerate > 0.0f ? 1000.0 / static_cast<double>(io.Framerate) : 0.0);

            const float rightAligned = ImGui::GetWindowWidth() - ImGui::CalcTextSize(frameInfo).x - 10.0f;
            ImGui::SameLine();
            if (rightAligned > ImGui::GetCursorPosX()) ImGui::SetCursorPosX(rightAligned);
            ImGui::TextDisabled("%s", frameInfo);
        }

        ImGui::EndChild();
        ImGui::PopStyleColor();
    }

    void EditorUI::drawConsole() {
        if (ImGui::Begin("Console", &showConsole)) {
            ImGui::TextDisabled("No log sink attached.");
            ImGui::Spacing();
            ImGui::TextWrapped("Engine output currently goes to the spdlog sinks "
                               "configured by core::Logger.");
        }
        ImGui::End();
    }

    // ==========================================================================
    // VIEWPORT SETTINGS
    //
    // Edits renderer::GridSettings in place. There is no apply step and no
    // command queue: EditorApp reads this struct after the UI has been submitted
    // and hands it to the renderer, so every drag lands on the next frame.
    //
    // The ranges are the interesting part. Thickness is in *pixels* because the
    // shader derives coverage from screen-space derivatives -- asking for a
    // world-space width would be meaningless for a grid that has to stay legible
    // at every distance. Fade start is clamped below fade end on edit rather than
    // in the shader, so the inspector can never express an inverted range.
    // ==========================================================================
    // ==========================================================================
    // VOXEL REPRESENTATION
    //
    // The two the engine can draw, exposed as a choice rather than as a debug
    // console command. They are mutually exclusive by construction: the flag
    // gates EXTRACTION, not just drawing, so whichever is off was never built
    // this frame and there is nothing of it to show.
    //
    // The state lives in the engine's debug registry (r_voxelSmoothMesh) rather
    // than in this panel, because VoxelRenderManager reads it when deciding what
    // to extract and IndirectVoxelPass reads it when deciding what to draw. A
    // copy here would be a third opinion for those two to disagree with.
    // ==========================================================================
    void EditorUI::drawVoxelSettings() {
        // The representation toggle moved to the World Settings panel when it
        // stopped being a debug console variable and became authored scene
        // state: it is written into the .scene file, and everything else in
        // Viewport Settings is a per-user view preference that is not. Leaving a
        // second copy here would be two controls for one value.
        ImGui::SeparatorText("Voxels");
        ImGui::TextDisabled("Render mode has moved to World Settings.");
    }

    // ==========================================================================
    // WORLD SETTINGS
    //
    // The voxel grid the scene is authored against, and the two destructive
    // operations on it.
    //
    // Everything here is DOCUMENT state -- it is written into the .scene file
    // and travels with it -- which is why it is not another section of Viewport
    // Settings next door, where everything is a per-user view preference that is
    // never saved. Getting that wrong would put "how big is the world" and "what
    // colour are the grid lines" in the same box.
    //
    // The panel edits a working copy and commits on Apply. See worldDraft.
    // ==========================================================================
    void EditorUI::drawWorldSettings() {
        if (!ImGui::Begin("World Settings", &showWorldSettings)) {
            ImGui::End();
            return;
        }

        if (!context || !context->queryVoxelSettings) {
            ImGui::TextDisabled("No voxel world (CUDA unavailable).");
            ImGui::End();
            return;
        }

        const core::GlobalVoxelSettings live = context->queryVoxelSettings();

        // Re-seeded whenever the running world stops matching what the draft was
        // taken from -- a scene load, an undo, a Stop that restored a snapshot.
        //
        // Detected by comparing against the snapshot the draft was taken FROM
        // rather than against the draft itself, which is the whole reason
        // worldDraftBase exists: comparing against the draft cannot tell "the
        // user edited this" from "the world changed underneath it", and reading
        // it the wrong way round leaves a stale draft sitting over a freshly
        // loaded scene with Apply armed to overwrite it.
        if (!worldDraftSeeded || !sameVoxelSettings(worldDraftBase, live)) {
            worldDraft       = live;
            worldDraftBase   = live;
            worldDraftSeeded = true;
        }

        // --- Representation ----------------------------------------------------
        //
        // First, because it is the control the user reaches for most and the only
        // one here that costs nothing to change: it reallocates no memory and
        // rebuilds no density, so unlike the grid below it applies INSTANTLY
        // rather than through the Apply button.
        ImGui::SeparatorText("Representation");

        int renderMode = static_cast<int>(live.renderMode);
        if (ImGui::Combo("Render mode", &renderMode,
                         core::kVoxelRenderModeNames,
                         static_cast<int>(core::VoxelRenderMode::Count))) {
            if (context->cmdApplyVoxelSettings) {
                // Applied against `live` rather than against worldDraft: this
                // control is not part of the draft, so a pending grid edit must
                // not be committed as a side effect of changing the view.
                core::GlobalVoxelSettings updated = live;
                updated.renderMode = core::toVoxelRenderMode(static_cast<uint32_t>(renderMode));
                context->cmdApplyVoxelSettings(updated);

                // The draft tracks the change so the panel does not immediately
                // report the mode as an unapplied difference.
                worldDraft.renderMode = updated.renderMode;
            }
        }

        ImGui::TextDisabled(live.renderMode == core::VoxelRenderMode::SmoothMesh
            ? "Marching Cubes surface, LOD-banded and VRAM-budgeted.\n"
              "Shell-cube extraction is skipped entirely."
            : "Discrete shell voxels, drawn indirectly per LOD.\n"
              "Marching Cubes extraction and meshing are skipped entirely.");

        ImGui::Spacing();
        ImGui::SeparatorText("Grid");

        // Not `grid` -- that is this type's viewport grid settings, and shadowing
        // it here would compile into something that looks like it edits them.
        int chunks[3] = { static_cast<int>(worldDraft.gridX),
                          static_cast<int>(worldDraft.gridY),
                          static_cast<int>(worldDraft.gridZ) };
        if (ImGui::DragInt3("Chunks (X/Y/Z)", chunks, 1.0f,
                            static_cast<int>(core::kVoxelGridMin),
                            static_cast<int>(core::kVoxelGridMax))) {
            worldDraft.gridX = static_cast<uint32_t>(std::clamp(chunks[0], (int)core::kVoxelGridMin, (int)core::kVoxelGridMax));
            worldDraft.gridY = static_cast<uint32_t>(std::clamp(chunks[1], (int)core::kVoxelGridMin, (int)core::kVoxelGridMax));
            worldDraft.gridZ = static_cast<uint32_t>(std::clamp(chunks[2], (int)core::kVoxelGridMin, (int)core::kVoxelGridMax));
        }

        ImGui::DragFloat3("World min (m)", &worldDraft.worldMin.x, 1.0f, -100000.0f, 100000.0f, "%.1f");
        ImGui::DragFloat3("World max (m)", &worldDraft.worldMax.x, 1.0f, -100000.0f, 100000.0f, "%.1f");

        // --- Derived, read-only ------------------------------------------------
        //
        // The page dimension and the LOD count are compile-time contracts shared
        // with the PTX kernels, not authored numbers, so they are reported rather
        // than offered. A scene that could ask for a 64-voxel page would be a
        // scene the kernels cannot address.
        ImGui::Spacing();
        ImGui::SeparatorText("Resolution");

        const uint32_t pageDim = compute::svo::SVO_PAGE_DIM;
        const float spanX = worldDraft.worldMax.x - worldDraft.worldMin.x;
        const float spanY = worldDraft.worldMax.y - worldDraft.worldMin.y;
        const float spanZ = worldDraft.worldMax.z - worldDraft.worldMin.z;

        const uint32_t voxelsX = worldDraft.gridX * pageDim;
        const uint32_t voxelsY = worldDraft.gridY * pageDim;
        const uint32_t voxelsZ = worldDraft.gridZ * pageDim;

        ImGui::Text("LOD0 voxels: %u x %u x %u", voxelsX, voxelsY, voxelsZ);
        ImGui::Text("Voxel size:  %.3f x %.3f x %.3f m",
                    voxelsX ? spanX / voxelsX : 0.0f,
                    voxelsY ? spanY / voxelsY : 0.0f,
                    voxelsZ ? spanZ / voxelsZ : 0.0f);
        ImGui::TextDisabled("Page %u^3, %u LOD cascades - fixed by the compute kernels.",
                            pageDim, compute::svo::SVO_MAX_LODS);

        // --- Streaming ---------------------------------------------------------
        //
        // Applied instantly like the render mode, not through Apply: the
        // streamer reads the radii on its next tick and there is nothing to
        // reallocate. Dragging the slider and watching the resident count move
        // is how you find the right value, and that only works live.
        ImGui::Spacing();
        ImGui::SeparatorText("Streaming");

        core::GlobalVoxelSettings streaming = live;
        bool streamingEdited = false;

        streamingEdited |= ImGui::Checkbox("Stream by distance", &streaming.streamingEnabled);

        ImGui::BeginDisabled(!streaming.streamingEnabled);
        streamingEdited |= ImGui::SliderFloat("Radius", &streaming.streamingRadius,
                                              core::kStreamingRadiusMin, core::kStreamingRadiusMax,
                                              "%.0f m");
        streamingEdited |= ImGui::SliderFloat("Evict margin", &streaming.streamingEvictMargin,
                                              core::kStreamingEvictMarginMin, core::kStreamingEvictMarginMax,
                                              "%.0f m");
        ImGui::EndDisabled();

        if (streamingEdited && context->cmdApplyVoxelSettings) {
            // Against `live`, like the render mode above, so a pending grid edit
            // is not committed as a side effect of moving a slider.
            context->cmdApplyVoxelSettings(streaming);

            worldDraft.streamingEnabled     = streaming.streamingEnabled;
            worldDraft.streamingRadius      = streaming.streamingRadius;
            worldDraft.streamingEvictMargin = streaming.streamingEvictMargin;
        }

        if (context->queryStreamingStats) {
            const core::VoxelStreamingStatus status = context->queryStreamingStats();

            ImGui::Spacing();
            ImGui::Text("Resident chunks: %u  (want %u)", status.residentChunks, status.desiredChunks);
            ImGui::Text("Pages in use:    %u / %u", status.pagesInUse, status.maxPages);

            // A queue that never drains means the budget is below the rate the
            // camera is generating work at, which is the number to look at when
            // the world is visibly filling in behind you.
            ImGui::Text("Queued: %u in, %u out", status.pendingLoads, status.pendingEvicts);

            if (status.pagesInUse >= status.maxPages && status.maxPages > 0) {
                ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f),
                                   "Page pool full - reduce the radius.");
            }
        }

        // --- Cached geometry ---------------------------------------------------
        //
        // Separate from the streaming radius above, and the distinction is worth
        // the words: the radius decides how much of the world has DENSITY behind
        // it, and these decide how much of that has baked GEOMETRY standing by.
        // The second is the larger number -- a surface chunk is ~7,700 vertices
        // at LOD0 and 1.31x that across all three LODs, at 60 bytes each -- and
        // it is the one that runs a card out of memory first.
        ImGui::Spacing();
        ImGui::SeparatorText("Mesh cache");

        int budgetMB = static_cast<int>(worldDraft.meshCacheBudgetMB);
        if (ImGui::SliderInt("VRAM limit", &budgetMB,
                             static_cast<int>(core::kMeshCacheBudgetMinMB),
                             static_cast<int>(core::kMeshCacheBudgetMaxMB),
                             "%d MB",
                             ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic)) {
            worldDraft.meshCacheBudgetMB = static_cast<uint32_t>(budgetMB);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Hard ceiling on cached mesh geometry.\n\n"
                              "When the LOD rings below are not enough to fit under it,\n"
                              "whole chunks are evicted furthest-first -- which is a hole\n"
                              "on the horizon, so the rings are the knob to reach for\n"
                              "before this one.");
        }

        // Logarithmic, like the radius: the useful range spans two orders of
        // magnitude and a linear grab would put every near-field value in the
        // first few pixels.
        ImGui::SliderFloat("LOD0 distance", &worldDraft.lod0MaxDistance,
                           core::kLodRingDistanceMin, core::kLodRingDistanceMax, "%.0f m",
                           ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Past this, a chunk stops keeping its finest geometry.\n"
                              "Unconditional -- it happens whether or not there is room,\n"
                              "because nothing on screen can resolve it at that range.");
        }

        ImGui::SliderFloat("LOD1 distance", &worldDraft.lod1MaxDistance,
                           core::kLodRingDistanceMin, core::kLodRingDistanceMax, "%.0f m",
                           ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Past this, a chunk keeps LOD2 only.");
        }

        // Enforced here as well as in the serialiser, because the two entry
        // points are independent: a slider drag can invert the rings just as a
        // hand-edited file can, and an inverted pair makes every chunk in the
        // gap collapse to LOD2 with nothing on screen to say why.
        worldDraft.lod1MaxDistance = std::max(worldDraft.lod1MaxDistance,
                                              worldDraft.lod0MaxDistance);

        // --- Terrain -----------------------------------------------------------
        ImGui::Spacing();
        ImGui::SeparatorText("Base terrain");

        // Empty is the default and is a real answer, not a missing one, so the
        // hint says so rather than leaving a blank box looking unconfigured.
        char uriBuffer[512];
        const size_t uriLength = std::min(worldDraft.heightmapUri.size(), sizeof(uriBuffer) - 1);
        std::memcpy(uriBuffer, worldDraft.heightmapUri.c_str(), uriLength);
        uriBuffer[uriLength] = '\0';

        if (ImGui::InputTextWithHint("Heightmap", "(empty - pristine, all-air world)",
                                     uriBuffer, sizeof(uriBuffer))) {
            worldDraft.heightmapUri = uriBuffer;
        }

        ImGui::BeginDisabled(worldDraft.heightmapUri.empty());
        {
            int size[2] = { static_cast<int>(worldDraft.heightmapWidth),
                            static_cast<int>(worldDraft.heightmapHeight) };
            if (ImGui::DragInt2("Heightmap size", size, 1.0f, 1, 16384)) {
                worldDraft.heightmapWidth  = static_cast<uint32_t>(std::max(1, size[0]));
                worldDraft.heightmapHeight = static_cast<uint32_t>(std::max(1, size[1]));
            }
            ImGui::DragFloat("Terrain height", &worldDraft.terrainHeightMetres,
                             1.0f, 1.0f, 10000.0f, "%.0f m");
            ImGui::TextDisabled("Metres of world height the heightmap's full range maps onto,\n"
                                "measured up from World min Y. The space above is build headroom.");
        }
        ImGui::EndDisabled();

        // --- Commit ------------------------------------------------------------
        ImGui::Spacing();
        ImGui::Separator();

        const bool dirtyDraft = !sameVoxelSettings(worldDraft, live);

        ImGui::BeginDisabled(!dirtyDraft || !context->cmdApplyVoxelSettings);
        if (ImGui::Button("Apply", ImVec2(120.0f, 0.0f))) {
            context->cmdApplyVoxelSettings(worldDraft);
            worldDraftSeeded = false;   // re-read whatever the world actually took
        }
        ImGui::EndDisabled();

        ImGui::SameLine();
        ImGui::BeginDisabled(!dirtyDraft);
        if (ImGui::Button("Revert", ImVec2(120.0f, 0.0f))) {
            worldDraftSeeded = false;
        }
        ImGui::EndDisabled();

        if (dirtyDraft) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.25f, 1.0f),
                               "Unapplied changes. Applying rebuilds the world.");
        }

        // --- Destructive operations --------------------------------------------
        //
        // Deliberately at the bottom, deliberately red, and deliberately spelling
        // out what survives. "Clear" that silently also deleted the user's rock
        // entities would be a data-loss bug; this one does not touch the
        // document, which is exactly why the entities come straight back.
        ImGui::Spacing();
        ImGui::SeparatorText("Danger zone");

        ImGui::BeginDisabled(!context->cmdClearVoxelWorld);

        ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.55f, 0.18f, 0.18f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.70f, 0.22f, 0.22f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive,  ImVec4(0.45f, 0.14f, 0.14f, 1.0f));

        if (ImGui::Button("Clear Voxel World", ImVec2(-1.0f, 0.0f))) {
            context->cmdClearVoxelWorld();
            LOG_INFO("[Editor] Voxel world cleared from the World Settings panel.");
        }

        ImGui::PopStyleColor(3);
        ImGui::EndDisabled();

        ImGui::TextDisabled("Zeroes the density pools, the page table, every extracted\n"
                            "mesh pool and every indirect draw count -- then re-dispatches\n"
                            "the scene's voxel modifiers into the empty result.\n"
                            "No entity is deleted; the outliner is untouched.");

        ImGui::End();
    }

    void EditorUI::drawViewportSettings() {
        if (ImGui::Begin("Viewport Settings", &showViewportSettings)) {
            drawVoxelSettings();

            ImGui::SeparatorText("Grid");
            ImGui::Checkbox("Show grid", &grid.enabled);

            ImGui::BeginDisabled(!grid.enabled);

            constexpr ImGuiColorEditFlags colorFlags =
                ImGuiColorEditFlags_AlphaBar | ImGuiColorEditFlags_AlphaPreviewHalf;

            ImGui::ColorEdit4("Minor lines", &grid.minorColor.x, colorFlags);
            ImGui::ColorEdit4("Major lines", &grid.majorColor.x, colorFlags);
            ImGui::ColorEdit4("X axis", &grid.axisXColor.x, colorFlags);
            ImGui::ColorEdit4("Z axis", &grid.axisZColor.x, colorFlags);

            ImGui::Spacing();
            ImGui::SeparatorText("Layout");

            ImGui::DragFloat("Cell size", &grid.cellSize, 0.01f, 0.01f, 1000.0f, "%.2f m");
            ImGui::DragFloat("Major every", &grid.majorEvery, 0.1f, 1.0f, 100.0f, "%.0f cells");
            ImGui::DragFloat("Plane height", &grid.height, 0.01f, -1000.0f, 1000.0f, "%.2f m");

            ImGui::Spacing();
            ImGui::SeparatorText("Lines");

            ImGui::DragFloat("Thickness", &grid.lineThickness, 0.01f, 0.1f, 8.0f, "%.2f px");
            ImGui::DragFloat("Axis thickness", &grid.axisThickness, 0.01f, 0.1f, 12.0f, "%.2f px");
            ImGui::SliderFloat("Opacity", &grid.opacity, 0.0f, 1.0f, "%.2f");

            ImGui::Spacing();
            ImGui::SeparatorText("Distance fade");

            ImGui::DragFloat("Fade start", &grid.fadeStart, 0.5f, 0.0f, 10000.0f, "%.1f m");
            ImGui::DragFloat("Fade end", &grid.fadeEnd, 0.5f, 0.0f, 20000.0f, "%.1f m");
            if (grid.fadeEnd < grid.fadeStart + 1.0f) {
                grid.fadeEnd = grid.fadeStart + 1.0f;
            }

            ImGui::EndDisabled();

            ImGui::Spacing();
            if (ImGui::Button("Reset to defaults", ImVec2(-1.0f, 0.0f))) {
                grid = renderer::GridSettings{};
            }
        }
        ImGui::End();
    }

    // ==========================================================================
    // STREAMING METRICS
    //
    // Read-only. Every number here is produced by the tiered packet streamer and
    // every control that changes them lives in World Settings, which is
    // deliberate: this panel is for answering "is it working", and a panel that
    // both diagnoses and adjusts invites the reflex of turning a knob before
    // understanding the reading.
    //
    // The layout follows the data's path rather than its structure -- disk at
    // the bottom, VRAM at the top -- because the question this panel exists to
    // answer is where a packet is stuck, and that is a question about the path.
    // ==========================================================================
    // ==========================================================================
    // GEOMETRY CACHE
    //
    // The panel that makes the persistent cache observable, and -- more
    // importantly right now -- the one control that lets it be compared against
    // the path it replaces.
    //
    // The checkbox writes r_voxelCachedGeometry through the context rather than
    // holding a bool of its own. VoxelRenderManager reads that variable when it
    // decides what to draw, so a copy here would be a second opinion for it to
    // disagree with -- the same reason the render-mode toggle lives in the
    // registry rather than in this file.
    // ==========================================================================
    void EditorUI::drawGeometryCache() {
        ImGui::SetNextWindowSize(ImVec2(410, 520), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Geometry Cache", &showGeometryCache)) {
            ImGui::End();
            return;
        }

        if (!context || !context->queryGeometryCacheMetrics) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "No voxel world.");
            ImGui::TextWrapped("CUDA is not running, so nothing is cached.");
            ImGui::End();
            return;
        }

        const core::GeometryCacheMetrics m = context->queryGeometryCacheMetrics();
        if (!m.available) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "The geometry cache is off.");
            ImGui::TextWrapped("It could not share its pools with CUDA at start-up, so the "
                               "per-frame extraction is drawing. See the console for the reason. "
                               "This cannot be turned on without a restart.");
            ImGui::End();
            return;
        }

        const auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };

        // --- THE A/B ----------------------------------------------------------
        ImGui::SeparatorText("Representation");

        bool cached = m.drawingFromCache;
        if (ImGui::Checkbox("Draw Cubes from the cache", &cached) && context->cmdSetCachedGeometry) {
            context->cmdSetCachedGeometry(cached);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("r_voxelCachedGeometry\n\n"
                              "On:  one ExecuteIndirect per LOD over the cached per-chunk blocks.\n"
                              "Off: NO CUBES AT ALL.\n\n"
                              "This used to select between the cache and a per-frame extraction, "
                              "and toggling it was the A/B. That extraction has since been "
                              "deleted, so the only thing off the cache is nothing. Useful for "
                              "telling cube geometry apart from the smooth mesh in a mixed scene; "
                              "no longer a comparison.");
        }

        ImGui::TextDisabled(cached ? "Drawing: cached blocks" : "Drawing: nothing (cubes suppressed)");

        // --- What that costs this frame --------------------------------------
        ImGui::SeparatorText("This frame");
        ImGui::Text("Chunks cached:  %u", m.cachedChunks);
        for (uint32_t lod = 0; lod < 3; ++lod) {
            ImGui::Text("LOD%u:  %6u draws   %8u cubes", lod, m.shellCommands[lod], m.drawnInstances[lod]);
        }
        if (!cached) {
            ImGui::TextDisabled("(cubes suppressed; these are what the cache WOULD draw)");
        }

        // --- The vertex pool --------------------------------------------------
        ImGui::SeparatorText("Mesh pool");
        ImGui::Text("Vertices: %llu / %u  (%.1f MiB)",
                    static_cast<unsigned long long>(m.reservedVertices), m.poolVertices, mib(m.vertexBytes));
        const float meshFill = m.poolVertices
            ? static_cast<float>(m.reservedVertices) / static_cast<float>(m.poolVertices) : 0.0f;
        ImGui::ProgressBar(meshFill, ImVec2(-1.0f, 0.0f));
        ImGui::Text("Blocks live: %u    awaiting fence: %llu",
                    m.liveBlocks, static_cast<unsigned long long>(m.deferredBlocks));

        // Reserved over live IS the size-class overhead, and it is the number
        // the class table was chosen against (1.09x measured). A figure well
        // above that means the table is wrong for this scene, not that the
        // pool is too small.
        if (m.liveVertices > 0) {
            const double overhead = static_cast<double>(m.reservedVertices) / static_cast<double>(m.liveVertices);
            ImGui::Text("Size-class overhead: %.2fx", overhead);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Reserved / asked-for. The 1.25x class table measured 1.09x;\n"
                                  "much above that means the table is wrong for this scene.");
            }
        }

        // --- The shell pool ---------------------------------------------------
        ImGui::SeparatorText("Cubes pool");
        ImGui::Text("Instances: %llu / %u  (%.1f MiB)",
                    static_cast<unsigned long long>(m.liveShellInstances), m.poolShellInstances, mib(m.shellBytes));
        const float shellFill = m.poolShellInstances
            ? static_cast<float>(m.liveShellInstances) / static_cast<float>(m.poolShellInstances) : 0.0f;
        ImGui::ProgressBar(shellFill, ImVec2(-1.0f, 0.0f));

        // --- The bake ---------------------------------------------------------
        ImGui::SeparatorText("Bake");
        ImGui::Text("Dirty: %u    in flight: %u", m.dirtyChunks, m.jobsInFlight);
        ImGui::Text("Baked: %llu    superseded: %llu",
                    static_cast<unsigned long long>(m.chunksBaked),
                    static_cast<unsigned long long>(m.chunksSuperseded));
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Superseded means a bake finished for density that had already\n"
                              "changed again. High during a drag is correct -- it is what keeps\n"
                              "a two-second drag costing one bake per round trip instead of 120.");
        }

        // A pool that cannot serve a request is the governor owing an eviction.
        // Shown only when non-zero: a permanent zero line trains the eye to
        // skip the row it needs to notice.
        if (m.allocFailures > 0) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "Allocation failures: %llu",
                               static_cast<unsigned long long>(m.allocFailures));
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("A bake asked for a block the pool could not serve.\n"
                                  "Chunks are missing geometry until something is evicted.");
            }
        }
        if (m.failedRequests > 0) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "Allocator refusals: %u (cumulative)", m.failedRequests);
        }

        ImGui::End();
    }

    void EditorUI::drawStreamingMetrics() {
        ImGui::SetNextWindowSize(ImVec2(390, 470), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Streaming Metrics", &showStreamingMetrics)) {
            ImGui::End();
            return;
        }

        if (!context || !context->queryWaterfallMetrics) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "No voxel world.");
            ImGui::TextWrapped("CUDA is not running, so there is nothing to stream.");
            ImGui::End();
            return;
        }

        const core::WaterfallMetrics m = context->queryWaterfallMetrics();
        if (!m.available) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "Packet streaming is off.");
            ImGui::TextWrapped("The packet cache directory could not be opened, or the packet "
                               "space could not be built for this grid. The density path is "
                               "unaffected -- see the console for the reason.");
            ImGui::End();
            return;
        }

        const auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };

        // --- Tier 1: VRAM ------------------------------------------------------
        ImGui::SeparatorText("Tier 1 - VRAM");
        if (!m.hasVram) {
            ImGui::TextDisabled("No VRAM ring; packets stage in RAM only.");
        } else {
            ImGui::Text("Packets:  %u resident  (want %u)", m.packetsInVram, m.desiredVram);
            ImGui::Text("Memory:   %.1f / %.1f MiB", mib(m.vramBytesUsed), mib(m.vramBytesPool));
            const float fill = m.vramBytesPool
                ? static_cast<float>(m.vramBytesUsed) / static_cast<float>(m.vramBytesPool) : 0.0f;
            ImGui::ProgressBar(fill, ImVec2(-1.0f, 0.0f));

            // Pressure is not an error -- it is the governor doing its job --
            // but a number that climbs every frame means the ring is smaller
            // than the radius is asking for, and that IS worth acting on.
            if (m.vramPressure > 0) {
                ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                                   "Pool pressure: %llu refusals",
                                   static_cast<unsigned long long>(m.vramPressure));
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Uploads refused for want of pool space. The governor evicts "
                                      "the farthest resident packet to make room. Climbing steadily "
                                      "means the streaming radius wants more than the ring holds.");
            }
        }

        // --- Transfers ---------------------------------------------------------
        ImGui::Spacing();
        ImGui::Text("  ^ up %u    v down %u", m.uploadsInFlight, m.downloadsInFlight);
        ImGui::TextDisabled("     %.1f MiB up, %.1f MiB down this session",
                            mib(m.uploadBytes), mib(m.downloadBytes));

        // --- Tier 2: RAM -------------------------------------------------------
        ImGui::Spacing();
        ImGui::SeparatorText("Tier 2 - RAM staging");
        ImGui::Text("Packets:  %u resident  (want %u)", m.packetsInRam, m.desiredRam);
        ImGui::Text("Memory:   %.1f / %.1f MiB", mib(m.ramBytesUsed), mib(m.ramBytesBudget));
        {
            const float fill = m.ramBytesBudget
                ? static_cast<float>(m.ramBytesUsed) / static_cast<float>(m.ramBytesBudget) : 0.0f;
            ImGui::ProgressBar(fill, ImVec2(-1.0f, 0.0f));
        }

        const uint64_t lookups = m.ramCacheHits + m.ramCacheMisses;
        ImGui::Text("Hit rate: %.1f%%  (%llu hits, %llu misses)",
                    lookups ? 100.0 * static_cast<double>(m.ramCacheHits) / static_cast<double>(lookups) : 0.0,
                    static_cast<unsigned long long>(m.ramCacheHits),
                    static_cast<unsigned long long>(m.ramCacheMisses));

        // --- Transfers ---------------------------------------------------------
        ImGui::Spacing();
        ImGui::Text("  ^ reads %u    v writes %u", m.diskReadsInFlight, m.diskWritesInFlight);
        ImGui::TextDisabled("     %.1f MiB read, %.1f MiB written this session",
                            mib(m.diskBytesRead), mib(m.diskBytesWritten));

        // --- Tier 3: Disk ------------------------------------------------------
        ImGui::Spacing();
        ImGui::SeparatorText("Tier 3 - Disk");
        ImGui::Text("Tracked packets: %u", m.packetsTracked);

        // Unsaved work. Not an error and not a warning -- it is the normal state
        // of an edited world -- but it is the number that says what a crash
        // would cost right now.
        if (m.dirtyPackets > 0) {
            ImGui::TextColored(ImVec4(0.55f, 0.80f, 0.95f, 1.0f),
                               "Dirty (unsaved): %u", m.dirtyPackets);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Packets whose contents differ from what is on disk. "
                                  "They are written back as they leave the streaming radius, "
                                  "and all at once on save.");
        } else {
            ImGui::TextDisabled("Dirty (unsaved): 0");
        }

        // --- Health ------------------------------------------------------------
        ImGui::Spacing();
        ImGui::SeparatorText("Health");
        ImGui::Text("Pending I/O: %u", m.pendingIo());

        if (m.failedPackets > 0) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f),
                               "Failed packets: %u", m.failedPackets);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("A packet on disk did not validate, or could not be read. "
                                  "It is retried on a backoff rather than every frame. "
                                  "See the console.");
        }

        // The one number that should never move. It is the composed state
        // machine checking the tiers against each other, and a non-zero value
        // means one of them published a residency the other could not have
        // produced -- in practice, memory freed under a transfer.
        if (m.illegalTransitions > 0) {
            ImGui::TextColored(ImVec4(1.0f, 0.25f, 0.25f, 1.0f),
                               "ILLEGAL TRANSITIONS: %llu",
                               static_cast<unsigned long long>(m.illegalTransitions));
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("This must always be zero. A packet moved between tiers by a "
                                  "route the state machine forbids. Report it with the console log.");
        } else {
            ImGui::TextDisabled("State machine: consistent");
        }

        ImGui::Spacing();
        ImGui::TextDisabled("Window: VRAM %.0f m, RAM %.0f m", m.vramRadius, m.ramRadius);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Both follow the streaming radius in World Settings.");

        ImGui::End();
    }

    void EditorUI::drawStatistics() {
        if (ImGui::Begin("Statistics", &showStatistics)) {
            const ImGuiIO& io = ImGui::GetIO();
            const ViewportState& view = viewportPanel.state();

            // Counted by walking the entity view rather than read off the
            // storage: entt's live count is spelled differently across versions,
            // and an editor scene is small enough that the walk is free.
            size_t entityCount = 0;
            if (scene) {
                for ([[maybe_unused]] const entt::entity entity : scene->registry().view<entt::entity>()) {
                    ++entityCount;
                }
            }

            if (ImGui::BeginTable("##stats", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
                const auto label = [](const char* text) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextDisabled("%s", text);
                    ImGui::TableNextColumn();
                };

                label("Frame");
                ImGui::Text("%.2f ms", io.Framerate > 0.0f ? 1000.0 / static_cast<double>(io.Framerate) : 0.0);
                label("FPS");
                ImGui::Text("%.1f", static_cast<double>(io.Framerate));
                label("Viewport");
                ImGui::Text("%u x %u", view.width, view.height);
                label("Entities");
                ImGui::Text("%zu", entityCount);
                label("UI vertices");
                ImGui::Text("%d", io.MetricsRenderVertices);
                label("UI indices");
                ImGui::Text("%d", io.MetricsRenderIndices);
                label("Visible windows");
                ImGui::Text("%d", io.MetricsRenderWindows);

                ImGui::EndTable();
            }

            ImGui::Spacing();
            ImGui::SeparatorText("Input routing");
            ImGui::TextDisabled("Viewport hovered: %s", view.hovered ? "yes" : "no");
            ImGui::TextDisabled("Viewport focused: %s", view.focused ? "yes" : "no");
            ImGui::TextDisabled("Gizmo active: %s", view.gizmoActive ? "yes" : "no");
            ImGui::TextDisabled("ImGui wants mouse: %s", ImGui::GetIO().WantCaptureMouse ? "yes" : "no");
        }
        ImGui::End();
    }
}
