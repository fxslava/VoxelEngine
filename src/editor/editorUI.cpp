#include "editor/editorUI.h"

#include "core/debugRegistry.h"
#include "core/debugVariable.h"
#include "core/engineContext.h"
#include "core/logger.h"
#include "core/pageIdFeedback.h"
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

        // The cascade views draw a thermogradient key over the image and it has
        // to be scaled to the chain that is actually running. Published before
        // the panel draws, so the key never trails the picture by a frame.
        viewportPanel.setDebugMaxLod(liveCascades());

        viewportPanel.draw(sceneTexture, view, projection);

        drawVoxelizeConfirm();

        if (showOutliner)         sceneHierarchy.drawOutliner(&showOutliner);
        if (showDetails)          sceneHierarchy.drawInspector(&showDetails);
        if (showContentBrowser)   assetBrowser.draw(&showContentBrowser);
        if (showConsole)          drawConsole();
        if (showStatistics)       drawStatistics();
        if (showViewportSettings) drawViewportSettings();
        if (showWorldSettings)    drawWorldSettings();
        if (showStreamingMetrics) drawStreamingMetrics();
        if (showGeometryCache)    drawGeometryCache();
        if (showCacheTreemap)     drawCacheTreemapWindow();
        if (showDensityCache)     drawDensityCache();
        if (showBitstreamCache)   drawBitstreamCache();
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

            // The two maps, together and after the panel whose numbers they
            // break down. Both are canvases that want a window's worth of space,
            // and both cost a whole-pool snapshot per frame they are open --
            // which is why neither is docked inside a panel that is always up.
            ImGui::MenuItem("Geometry Cache Treemap", nullptr, &showCacheTreemap);
            ImGui::MenuItem("Density Cache", nullptr, &showDensityCache);

            // ...and the tier BELOW both of those. The two above are L1 --
            // uncompressed density and baked geometry, both now filled by what is
            // on screen. This is L2: compressed sectors, filled by the radius,
            // and the only place the radius's work is visible at all.
            ImGui::MenuItem("Bitstream Cache (L2)", nullptr, &showBitstreamCache);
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

        // The mode selector is gone: Cubes is retired and Marching Cubes is the
        // only representation there is. The line stays so the panel still says
        // what the world is being drawn as.
        ImGui::TextDisabled("Marching Cubes surface, LOD-banded and VRAM-budgeted.");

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
        // at LOD0 and 1.31x that once its coarser cascades are counted, at 60
        // bytes each -- and it is the one that runs a card out of memory first.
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
        // Taller than the counters need. The treemap takes whatever is left
        // below them and a map two rows high tells you nothing, so the default
        // has to leave it real room -- this is the one panel whose useful size
        // is set by a picture rather than by its text.
        ImGui::SetNextWindowSize(ImVec2(470, 800), ImGuiCond_FirstUseEver);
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
        if (ImGui::Checkbox("Draw from the cache", &cached) && context->cmdSetCachedGeometry) {
            context->cmdSetCachedGeometry(cached);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("r_voxelCachedGeometry\n\n"
                              "On:  one ExecuteIndirect per LOD over the cached per-chunk blocks.\n"
                              "Off: Cubes draw NOTHING; the mesh falls back to the per-frame\n"
                              "     SmoothPool, which is re-meshed from density every frame.\n\n"
                              "The two representations answer this differently because their\n"
                              "per-frame paths had different fates. The Cubes extraction was\n"
                              "deleted outright once the cache drew, so off means nothing. The\n"
                              "mesh's per-frame path is still there, so for a SmoothMesh scene\n"
                              "this really is the A/B -- and it is the only runtime comparison\n"
                              "the cached draw path has.");
        }

        if (m.drawingCachedMesh) {
            ImGui::TextDisabled("Drawing: cached mesh blocks (per-frame re-mesh skipped)");
        } else if (cached) {
            ImGui::TextDisabled("Drawing: cached blocks");
        } else {
            ImGui::TextDisabled("Drawing: per-frame SmoothPool (cubes suppressed)");
        }

        drawCacheBudget(m);

        // --- What that costs this frame --------------------------------------
        ImGui::SeparatorText("This frame");
        ImGui::Text("Chunks cached:  %u", m.cachedChunks);
        // Every cascade, but only the ones with something in them. Eleven rows
        // of zeros would push the pool figures below the fold on a small world,
        // and a cascade drawing nothing is the normal state for most of the
        // chain most of the time -- see VoxelRenderExtractionConfig's bands.
        bool anyCascadeDrawn = false;
        for (uint32_t lod = 0; lod < core::GeometryCacheMetrics::kCascades; ++lod) {
            if (m.meshCommands[lod] == 0) continue;
            anyCascadeDrawn = true;
            ImGui::Text("LOD%u:  %6u mesh draws %8u verts",
                        lod, m.meshCommands[lod], m.drawnVertices[lod]);
        }
        if (!anyCascadeDrawn) ImGui::TextDisabled("No cascade drew anything this frame.");
        if (!cached) {
            ImGui::TextDisabled("(cache suppressed; these are what it WOULD draw)");
        }

        // --- The vertex pool --------------------------------------------------
        //
        // ONE OF THE TWO SECTIONS BELOW IS ALWAYS EMPTY, and saying so is the
        // point of the "not allocated" line: a zeroed pool used to be
        // indistinguishable from a pool nothing had been baked into yet, and
        // those are opposite problems.
        ImGui::SeparatorText("Mesh pool");
        if (m.poolVertices == 0) {
            ImGui::TextDisabled("Not allocated -- the render mode is Cubes.");
        } else {
            ImGui::Text("Vertices: %llu / %u  (%.1f MiB)",
                        static_cast<unsigned long long>(m.reservedVertices), m.poolVertices, mib(m.vertexBytes));
            const float meshFill = static_cast<float>(m.reservedVertices) / static_cast<float>(m.poolVertices);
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
        }

        // --- The bake ---------------------------------------------------------
        ImGui::SeparatorText("Bake");
        // ⚠️ "in flight" IS JOBS, NOT CHUNKS, and it used to read `2` against a
        // hardcoded ceiling -- which reads as "two chunks per frame" and is what
        // sent a shift looking for a throttle that was not there. The ceiling is
        // printed beside it and the pair count says what a job is worth.
        ImGui::Text("Dirty: %u chunks (%u LOD pairs)    jobs in flight: %u / %u",
                    m.dirtyChunks, m.dirtyLodPairs, m.jobsInFlight, m.maxJobsInFlight);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("A JOB carries up to 32 chunk-LOD pairs, so throughput is\n"
                              "jobs x 32 pairs resident in the pipeline, and a job takes at\n"
                              "least two ticks (estimate, then mesh).\n\n"
                              "Dirty counts CHUNKS; LOD pairs counts the cascades they owe.\n"
                              "Wide and shallow is a world streaming in; narrow and deep is\n"
                              "an edit whose chunks all owe every cascade.");
        }

        // The scheduler's two ordering facts, and they answer different
        // questions: which cascade the backlog is on, and how much of it is in
        // front of the camera. Near-field work is scheduled ahead of every
        // distant pair whatever cascade it owes -- see selectScheduleOrder().
        ImGui::Text("Near field: %u chunks    draining LOD: %s",
                    m.nearFieldChunks,
                    m.schedulingLod < 3 ? (m.schedulingLod == 0 ? "0" : (m.schedulingLod == 1 ? "1" : "2"))
                                        : "-");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("NEAR FIELD is the chunks inside the LOD1 band's outer edge.\n"
                              "They outrank every distant chunk, so this falling to zero\n"
                              "while Dirty stays high is the healthy state: everything the\n"
                              "camera sees up close is baked and the rest is background.\n"
                              "It staying high with the camera still means the near field\n"
                              "alone outruns the queue -- raise Bakes in flight.\n\n"
                              "DRAINING LOD counts DOWN over a session: 2 while the coarse\n"
                              "world is built, then 1, then 0. Stuck at 2 means the coarse\n"
                              "pass cannot finish.");
        }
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

        // --- The maps, which are now elsewhere --------------------------------
        //
        // The treemap used to be drawn here, given whatever content region was
        // left. That was always a compromise -- a map crammed under a stack of
        // counters -- and it had a cost the panel hid: this panel carries the
        // A/B control, so it is open essentially always, so the treemap's
        // whole-cache snapshot was taken on every frame of every session.
        //
        // Buttons rather than a bare mention, because a diagnostic nobody can
        // find is not a diagnostic and the Window menu is not where somebody
        // reading these counters is looking.
        ImGui::SeparatorText("Maps");
        if (ImGui::Button("Geometry Cache Treemap")) showCacheTreemap = true;
        ImGui::SameLine();
        if (ImGui::Button("Density Cache"))          showDensityCache = true;

        drawFallbackDebugControls();

        ImGui::End();
    }

    // ══════════════════ RULE 5: THE VIEWPORT'S OWN INSTRUMENT ══════════════════
    //
    // ⚠️ THE COUNTERS AND THE COLOURS BELONG TOGETHER, and separating them
    // was the temptation. `holes: 0` is a claim about the whole frame and says
    // nothing about WHERE; the tint says where and nothing about how much. Each
    // on its own is the shape of number that gets glanced at and believed.
    //
    // Everything here reads through the context hooks rather than through a
    // local copy, because the mode decides how the draw pass groups its
    // ExecuteIndirects -- a copy owned by this panel could disagree with the
    // pass for a frame, and that frame would colour the fallback run wrongly.
    void EditorUI::drawFallbackDebugControls() {
        if (!context || !context->queryVoxelFallback) return;

        const core::EngineContext::VoxelFallbackMetrics m = context->queryVoxelFallback();
        if (!m.available) return;

        ImGui::SeparatorText("Fallback (rule 4)");

        if (context->queryVoxelMeshDebugMode && context->cmdSetVoxelMeshDebugMode) {
            int mode = static_cast<int>(context->queryVoxelMeshDebugMode());
            ImGui::SetNextItemWidth(140.0f);
            if (ImGui::Combo("##voxelMeshDebug", &mode,
                             renderer::kVoxelMeshDebugModeNames,
                             IM_ARRAYSIZE(renderer::kVoxelMeshDebugModeNames))) {
                context->cmdSetVoxelMeshDebugMode(static_cast<uint32_t>(mode));
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "Tints the voxel surface in the viewport -- it does NOT replace the\n"
                    "picture, because the question is which parts of what you are looking\n"
                    "at are not the detail you asked for.\n\n"
                    "  Cache class   green  drawn at the cascade the bands asked for\n"
                    "                blue   a baked layer's region, drawn exactly\n"
                    "                yellow->red  a FALLBACK, redder the coarser it is\n"
                    "  Cascade       hue by the cascade drawn, ignoring why\n\n"
                    "Costs two extra ExecuteIndirects per cascade while on, and nothing\n"
                    "at all while off: the draw lists are already grouped by these classes.");
            }
            ImGui::SameLine();
        }

        ImGui::Text("%u exact | %u coarser | %u plugged", m.exactUnits, m.coarserUnits, m.plugUnits);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("`coarser` is a chunk drawn at a cascade its distance did not ask\n"
                              "for, because no finer block exists.\n\n"
                              "`plugged` is rule 4: the chunk's OWN density was missing, so the\n"
                              "mesher read its resident coarse parent instead and produced a\n"
                              "blockier surface confined to this chunk's own cells. It should\n"
                              "rise during a bake storm and fall back to zero as things settle.");
        }

        // ⚠️ THE ONE NUMBER ON THIS PANEL THAT IS AN ERROR RATHER THAN A
        // READING. A hole draws no pixel, raises no error and reports no PageID
        // sample -- so it is invisible in every other counter here, and the
        // chunk it leaves behind is ranked coldest by every cache it touches.
        // It does not heal on its own; it competes to stay.
        if (m.holeUnits > 0) {
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                               "%u HOLE(S) -- a chunk in a band drew nothing", m.holeUnits);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("A chunk in a band that selected no block at any cascade it is\n"
                                  "allowed to draw from. Rule 4 should make this unreachable:\n"
                                  "the mesher plugs a missing chunk from its resident parent, and\n"
                                  "rule 3 promises that parent exists.");
            }
        } else {
            ImGui::TextDisabled("0 holes");
        }

    }

    // ==========================================================================
    // THE POOL BUDGET
    //
    // The control the user came here for, and the one whose absence was the
    // blocker: a large sphere that would not render because the pool was fixed
    // in the source at a size nothing in the editor could change, and the
    // setting that looked like it should change it (World Settings > Mesh cache)
    // is a per-scene QUALITY policy that nothing reads yet.
    //
    // THREE NUMBERS, TWO KINDS OF POOL. The first two size the CACHE and only
    // one of them is live at a time -- which one follows the render mode,
    // because the cache holds a single representation. The inactive one is
    // greyed rather than hidden, so its value stays visible and editable before
    // switching modes.
    //
    // The third sizes the PER-FRAME smooth pool, which is never greyed because
    // it is not the cache: it is what a SmoothMesh scene is drawn from and the
    // number a large object actually runs out of. See core::VoxelMemoryBudget.
    //
    // APPLY IS EXPLICIT AND SAYS WHAT IT COSTS. Dragging a slider cannot
    // reallocate a pool per frame, and the reallocation drops every cached
    // chunk: the bake re-fills it over the next few seconds and the world
    // visibly re-appears. That is the design decision from SESSION_HANDOFF §4
    // (resize by re-allocating, no migration) surfaced honestly rather than
    // hidden behind a slider that seems free.
    // ==========================================================================
    void EditorUI::drawCacheBudget(const core::GeometryCacheMetrics& metrics) {
        if (!context || !context->queryVoxelMemoryBudget || !context->cmdApplyVoxelMemoryBudget) return;

        const core::VoxelMemoryBudget live = context->queryVoxelMemoryBudget();
        const bool pending = context->queryVoxelMemoryRebuildPending
                           ? context->queryVoxelMemoryRebuildPending() : false;

        // Re-seeded from the running value whenever THAT changes, not whenever
        // it differs from the draft -- the same distinction worldDraftBase
        // exists for. Comparing against the draft cannot tell "the user is
        // editing" from "the engine moved underneath them", and reading it the
        // wrong way round throws away a half-typed number every frame.
        if (!cacheBudgetSeeded || cacheBudgetBase != live) {
            cacheBudgetDraft = live;
            cacheBudgetBase  = live;
            cacheBudgetSeeded = true;
        }

        ImGui::SeparatorText("Pool budget");

        // Which pool the pool sizes below are actually backing right now. Read
        // off the metrics rather than off a mode the panel would have to be
        // told about: a pool with capacity IS the representation being cached.
        const bool meshLive = metrics.poolVertices > 0;

        ImGui::BeginDisabled(pending);

        int meshMB = static_cast<int>(cacheBudgetDraft.meshPoolMB);
        ImGui::BeginDisabled(!meshLive);
        if (ImGui::SliderInt("Mesh (MB)", &meshMB,
                             static_cast<int>(core::kVoxelPoolMinMB),
                             static_cast<int>(core::kVoxelPoolMaxMB),
                             "%d MB", ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic)) {
            cacheBudgetDraft.meshPoolMB = static_cast<uint32_t>(meshMB);
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("VRAM for cached Marching Cubes geometry.\n\n"
                              "60 bytes per vertex and ~10,000 vertices for a fully detailed\n"
                              "chunk once its coarser cascades are counted, so roughly 1.7\n"
                              "chunks per MB.\n"
                              "This is the number a large sphere runs out of.%s",
                              meshLive ? "" : "\n\nInactive: the render mode is Cubes.");
        }

        int cubesMB = static_cast<int>(cacheBudgetDraft.cubesPoolMB);
        ImGui::BeginDisabled(meshLive);
        if (ImGui::SliderInt("Cubes (MB)", &cubesMB,
                             static_cast<int>(core::kVoxelPoolMinMB),
                             static_cast<int>(core::kVoxelPoolMaxMB),
                             "%d MB", ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic)) {
            cacheBudgetDraft.cubesPoolMB = static_cast<uint32_t>(cubesMB);
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("VRAM for cached Cubes instances.\n\n"
                              "8 bytes each -- seven and a half times cheaper than a vertex --\n"
                              "so this buys far more chunks per MB than the mesh pool does.%s",
                              meshLive ? "\n\nInactive: the render mode is Mesh." : "");
        }

        // --- The pool a SmoothMesh scene is actually DRAWN from ---------------
        //
        // Under the two cache sliders and never greyed out, because it is the
        // one that decides whether geometry APPEARS. The cache holds geometry
        // between frames; this is what the frame is built into, and when a large
        // object exceeds it VramBudgetManager coarsens and then culls chunks --
        // which looks like a half-meshed object rather than like an error, so
        // nothing on screen points here.
        int smoothMB = static_cast<int>(cacheBudgetDraft.smoothPoolMB);
        if (ImGui::SliderInt("Smooth pool (MB)", &smoothMB,
                             static_cast<int>(core::kVoxelPoolMinMB),
                             static_cast<int>(core::kVoxelPoolMaxMB),
                             "%d MB", ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic)) {
            cacheBudgetDraft.smoothPoolMB = static_cast<uint32_t>(smoothMB);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("THE PER-FRAME MARCHING CUBES POOL -- not the cache.\n\n"
                              "This is what a SmoothMesh scene is drawn from, and it is the\n"
                              "number a large sphere runs out of: past it the VRAM governor\n"
                              "coarsens distant chunks and then culls them, so the object\n"
                              "looks partly meshed rather than looking like an error.\n\n"
                              "64 bytes per vertex (60 for the vertex, 4 for its index).\n"
                              "Resizing this does NOT drop the cache.");
        }

        // --- The one knob that is throughput rather than capacity -------------
        //
        // Under the pool sliders and outside the "reallocates the pool" warning
        // below, because it does NOT reallocate one: applying it drains the bake
        // stream and resizes the pipeline's own scratch, and every cached chunk
        // survives. The panel says so in its own tooltip rather than letting the
        // shared warning line speak for it.
        int bakes = static_cast<int>(cacheBudgetDraft.maxInFlightBakes);
        if (ImGui::SliderInt("Bakes in flight", &bakes,
                             static_cast<int>(core::kBakeInFlightMin),
                             static_cast<int>(core::kBakeInFlightMax),
                             "%d jobs", ImGuiSliderFlags_AlwaysClamp)) {
            cacheBudgetDraft.maxInFlightBakes = static_cast<uint32_t>(bakes);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("HOW FAST A BACKLOG CLEARS. A job carries up to 32 chunk-LOD\n"
                              "pairs and takes at least two ticks, so this times 32 is what\n"
                              "is resident in the pipeline.\n\n"
                              "2 was the old hardcoded value: about 32 pairs a frame, which\n"
                              "is ~25 seconds against the backlog a streamed world produces.\n\n"
                              "The ceiling that matters is the density arena, not this: %u\n"
                              "jobs of 32 chunks can pin %u slots, and past the arena's\n"
                              "capacity bakes are DEFERRED rather than faster.\n\n"
                              "Applying does NOT drop the cache. It costs one drain.",
                              cacheBudgetDraft.maxInFlightBakes,
                              cacheBudgetDraft.maxInFlightBakes * 32u * 11u);
        }

        const bool dirty = cacheBudgetDraft != live;

        ImGui::BeginDisabled(!dirty);
        if (ImGui::Button("Apply and save")) {
            context->cmdApplyVoxelMemoryBudget(cacheBudgetDraft);
        }
        ImGui::EndDisabled();

        ImGui::SameLine();
        ImGui::BeginDisabled(!dirty);
        if (ImGui::Button("Revert")) cacheBudgetDraft = live;
        ImGui::EndDisabled();

        ImGui::EndDisabled();   // pending

        // Only the CACHE pools' fields cost a reallocation. Saying so for a
        // change to the queue depth alone would be a warning about a cost that
        // is not being paid, which is how a panel teaches its user to ignore it.
        const bool poolsDirty = cacheBudgetDraft.meshPoolMB   != live.meshPoolMB
                             || cacheBudgetDraft.cubesPoolMB  != live.cubesPoolMB
                             || cacheBudgetDraft.smoothPoolMB != live.smoothPoolMB;

        if (pending) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "Rebuilding on the next frame...");
        } else if (poolsDirty) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "Applying REALLOCATES the pool: every cached chunk is dropped and "
                               "re-baked over the following frames.");
        } else if (dirty) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "Applying drains the bake stream once. The cache is kept.");
        } else {
            ImGui::TextDisabled("Saved to %s. Applies immediately -- no restart.",
                                core::EngineConfig::defaultPath());
        }

        drawPageFeedbackHistogram();
    }

    // ==========================================================================
    // WHAT THE SCREEN IS ASKING THE PAGER FOR
    //
    // The feedback loop has always been the hardest part of the paging system to
    // see working. Its symptoms are all indirect -- a chunk that stays coarse, a
    // slot recycled too early -- and its counters said only how many samples
    // arrived, which is nearly constant because it is a function of the
    // viewport. Now that a request carries the cascade it wanted (see
    // core/pageIdFeedback.h) the distribution can be plotted, and the
    // distribution is the diagnostic:
    //
    //   * it should MOVE as the camera does. A histogram that is stable while
    //     the camera flies is a readback that has stopped arriving, which every
    //     other counter reports as a quiet frame.
    //   * mostly LOD0 with a big backlog is when raising Bakes-in-flight helps;
    //     mostly LOD2 means the backlog is irrelevant to what is on screen.
    //   * hits against misses says whether the requests name chunks the arena is
    //     holding at all.
    //
    // Beside the Geometry Cache controls rather than in a panel of its own,
    // because the decision it informs is the one made with those sliders.
    // ==========================================================================
    void EditorUI::drawPageFeedbackHistogram() {
        if (!context || !context->queryPageFeedbackMetrics) return;

        const core::PageFeedbackMetrics feedback = context->queryPageFeedbackMetrics();
        if (!feedback.available) return;

        ImGui::Separator();
        if (!ImGui::CollapsingHeader("PageID feedback", ImGuiTreeNodeFlags_DefaultOpen)) return;

        ImGui::Text("%u unique (chunk, LOD) requests last frame", feedback.totalRequests);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("DISTINCT CHUNKS, not screen tiles. A compute pass folds the\n"
                              "per-tile buffer into a unique list before the readback, so this\n"
                              "is a few thousand rather than the ~32,000 tiles of a 1080p frame.\n\n"
                              "Zero while the camera is looking at geometry means the readback\n"
                              "is not arriving.");
        }

        // Bars rather than ImGui::PlotHistogram: labelled rows read better than
        // unlabelled buckets, and PlotHistogram cannot label one at all. The
        // scale is the largest bucket rather than the total, so a frame that is
        // 95% one cascade still shows the others.
        //
        // ⚠️ ONE ROW PER LIVE CASCADE, NOT THREE. The three-row version was
        // written when the chain was three deep and became a readout that simply
        // did not mention the deep field -- in the panel whose whole job is
        // saying which cascades the screen is asking for.
        const uint32_t cascades = std::min(
            feedback.liveCascades ? feedback.liveCascades : core::PageFeedbackMetrics::kCascades,
            core::PageFeedbackMetrics::kCascades);

        uint32_t peak = 1;
        for (uint32_t lod = 0; lod < cascades; ++lod) {
            peak = std::max(peak, feedback.requestsByLod[lod]);
        }

        for (uint32_t lod = 0; lod < cascades; ++lod) {
            const uint32_t count = feedback.requestsByLod[lod];
            const float fraction = feedback.totalRequests
                                 ? static_cast<float>(count) / static_cast<float>(feedback.totalRequests)
                                 : 0.0f;

            char overlay[64];
            snprintf(overlay, sizeof(overlay), "LOD%u  %u  (%.0f%%)", lod, count, fraction * 100.0f);

            // The shared cascade ramp, so a bar here and a band in the viewport
            // are the same colour for the same cascade.
            float rgb[3] = {};
            core::pageIdCascadeColour(lod, cascades, rgb);

            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, ImVec4(rgb[0], rgb[1], rgb[2], 1.0f));
            ImGui::ProgressBar(static_cast<float>(count) / static_cast<float>(peak),
                               ImVec2(-FLT_MIN, 0.0f), overlay);
            ImGui::PopStyleColor();
        }

        const uint64_t looked = feedback.visibleHits + feedback.visibleMisses;
        const double   hitPct = looked ? 100.0 * static_cast<double>(feedback.visibleHits)
                                             / static_cast<double>(looked) : 0.0;
        ImGui::TextDisabled("arena hits %.1f%% (%llu of %llu, cumulative)",
                            hitPct,
                            static_cast<unsigned long long>(feedback.visibleHits),
                            static_cast<unsigned long long>(looked));
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Of every request ever reported, the share that named a chunk the\n"
                              "arena was actually holding. A LOW figure is not a fault: a chunk\n"
                              "can be on screen at LOD2 with no density resident at all. ZERO\n"
                              "with a non-zero request count is -- it means the ids do not match\n"
                              "the world, which is what a stale readback after a scene load\n"
                              "looks like.");
        }

        ImGui::TextDisabled("Viewport view mode \"Page IDs\" draws the buffer itself.");
    }

    namespace {

        ImU32 hsvColour(float h, float s, float v, float a) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            ImGui::ColorConvertHSVtoRGB(h, s, v, r, g, b);
            return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
        }

        /// A cheap avalanche, so that macro indices one apart -- which
        /// neighbouring chunks always are -- land on unrelated hues rather than
        /// on a smooth ramp nobody can read as distinct.
        uint32_t hashMix(uint32_t x) {
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            x *= 0x846ca68bu;
            x ^= x >> 16;
            return x;
        }

        void formatBytes(uint64_t bytes, char* out, size_t cap) {
            if (bytes >= 1024ull * 1024ull) {
                snprintf(out, cap, "%.2f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
            } else if (bytes >= 1024ull) {
                snprintf(out, cap, "%.1f KiB", static_cast<double>(bytes) / 1024.0);
            } else {
                snprintf(out, cap, "%llu B", static_cast<unsigned long long>(bytes));
            }
        }

        const char* stateName(core::GeometryCacheState s) {
            switch (s) {
                case core::GeometryCacheState::Empty:    return "Empty";
                case core::GeometryCacheState::Baking:   return "Baking";
                case core::GeometryCacheState::Resident: return "Resident";
                case core::GeometryCacheState::Stale:    return "Stale";
            }
            return "?";
        }

    } // namespace

    // ==========================================================================
    // THE WIZTREE VIEW
    //
    // A squarified treemap over the cache's blocks, area proportional to VRAM.
    //
    // WHY A TREEMAP AND NOT A TABLE
    //
    // The counters above this already say how many bytes are resident. What they
    // cannot say is whether those bytes are a thousand even chunks or three
    // enormous ones, and that distinction is the whole difference between a
    // pool that is merely full and a pool with a pathology in it. A treemap
    // answers it in one glance because area is the encoding: an outsized block
    // is literally the biggest thing on screen.
    //
    // TWO LEVELS: CHUNKS ARE THE FOLDERS
    //
    // A chunk's blocks -- one per cascade it has been baked at -- are laid out
    // inside that chunk's own cell so they stay adjacent. Flat, they scatter
    // across the map by size and the picture stops being about the world. A cell
    // too small to subdivide is drawn whole rather than split into invisible
    // slivers, which also bounds the layout cost on a world with thousands of
    // chunks.
    //
    // ⚠️ COLOUR IS NOT LAYER ATTRIBUTION, AND CANNOT BE YET
    //
    // Colouring by originating procedural layer was the intent and is not
    // possible without new plumbing: nothing between a layer and a cached block
    // records which layer contributed it. ProceduralLayerComponent composites
    // into the terrain canvas, the canvas becomes density, density becomes a
    // mesh -- and a chunk's density is the composite of the whole stack, so for
    // most chunks the honest answer is "several". The one signal that IS
    // available -- which layers' BakeRects cover the chunk's column -- answers a
    // different question ("which layers could have contributed here"), and a map
    // that presented it as attribution would be confidently wrong. Real
    // attribution needs a layer id carried through the bake; see the handoff.
    //
    // So: LOD by default, with the other three modes being things the cache
    // genuinely knows about itself.
    // ==========================================================================
    void EditorUI::drawCacheTreemapWindow() {
        // Big by default. The map's whole claim is that area is the encoding,
        // and a 300-pixel strip cannot make an outsized block look outsized.
        ImGui::SetNextWindowSize(ImVec2(760.0f, 560.0f), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Geometry Cache Treemap", &showCacheTreemap)) {
            drawCacheTreemap();
        }
        ImGui::End();
    }

    void EditorUI::drawCacheTreemap() {
        CacheTreemap& tm = cacheTreemap;

        // --- Controls ---------------------------------------------------------
        static const char* kColourNames[] = { "LOD", "State", "Chunk" };
        static_assert(IM_ARRAYSIZE(kColourNames) == static_cast<int>(CacheTreemap::Colour::Count),
                      "colour mode names out of step with the enum");

        int colourIdx = static_cast<int>(tm.colour);
        ImGui::SetNextItemWidth(140.0f);
        if (ImGui::Combo("##treemapColour", &colourIdx, kColourNames, IM_ARRAYSIZE(kColourNames))) {
            tm.colour = static_cast<CacheTreemap::Colour>(colourIdx);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("What a cell's hue means.\n\n"
                              "NOT the procedural layer: nothing records which layer a cached\n"
                              "block came from, and most chunks are a composite of the whole\n"
                              "stack. These are things the cache knows about itself.\n\n"
                              "LOD uses the same cascade ramp as the Density Cache grid\n"
                              "and the viewport Page LODs view.");
        }

        ImGui::SameLine();
        ImGui::Checkbox("Group by chunk", &tm.groupByChunk);
        ImGui::SameLine();
        ImGui::Checkbox("Freeze", &tm.frozen);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Stops re-reading the cache. A live map re-tiles on every\n"
                              "publish, which moves the cell under the cursor away from it --\n"
                              "so studying one block during a bake needs the map to hold still.");
        }

        ImGui::Checkbox("Mesh", &tm.showMesh);

        // --- This frame's snapshot -------------------------------------------
        if (!tm.frozen) {
            if (context && context->queryGeometryCacheBlocks) context->queryGeometryCacheBlocks(tm.blocks);
            else                                             tm.blocks.clear();
        }

        // --- Filter, group, sort ---------------------------------------------
        // Descending order is a precondition of the layout, at BOTH levels: the
        // groups by total bytes, and each group's blocks within their run.
        tm.order.clear();
        tm.order.reserve(tm.blocks.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(tm.blocks.size()); ++i) {
            const core::GeometryCacheBlock& b = tm.blocks[i];
            if (b.bytes == 0) continue;
            if (!tm.showMesh) continue;
            tm.order.push_back(i);
        }

        std::sort(tm.order.begin(), tm.order.end(), [&](uint32_t a, uint32_t b) {
            const core::GeometryCacheBlock& ba = tm.blocks[a];
            const core::GeometryCacheBlock& bb = tm.blocks[b];
            if (ba.macroIdx != bb.macroIdx) return ba.macroIdx < bb.macroIdx;
            if (ba.bytes    != bb.bytes)    return ba.bytes > bb.bytes;
            // A total order, so the layout does not shuffle equal-sized blocks
            // between frames and make the map flicker.
            return ba.lod < bb.lod;
        });

        tm.groups.clear();
        for (uint32_t i = 0; i < static_cast<uint32_t>(tm.order.size()); ) {
            const core::GeometryCacheBlock& head = tm.blocks[tm.order[i]];
            CacheTreemap::Group g;
            g.macroIdx = head.macroIdx;
            g.cx = head.cx; g.cy = head.cy; g.cz = head.cz;
            g.first = i;
            while (i < tm.order.size() && tm.blocks[tm.order[i]].macroIdx == g.macroIdx) {
                g.bytes     += tm.blocks[tm.order[i]].bytes;
                g.usedBytes += tm.blocks[tm.order[i]].usedBytes;
                ++i;
            }
            g.count = i - g.first;
            tm.groups.push_back(g);
        }
        // The runs stay where they are; only the traversal order changes, which
        // is why `first` survives this sort.
        std::sort(tm.groups.begin(), tm.groups.end(),
                  [](const CacheTreemap::Group& a, const CacheTreemap::Group& b) {
                      if (a.bytes != b.bytes) return a.bytes > b.bytes;
                      return a.macroIdx < b.macroIdx;
                  });

        uint64_t totalBytes = 0, totalUsed = 0;
        for (const CacheTreemap::Group& g : tm.groups) { totalBytes += g.bytes; totalUsed += g.usedBytes; }

        char totalText[32], usedText[32];
        formatBytes(totalBytes, totalText, sizeof(totalText));
        formatBytes(totalUsed,  usedText,  sizeof(usedText));
        ImGui::Text("%llu blocks over %llu chunks -- %s reserved, %s used",
                    static_cast<unsigned long long>(tm.order.size()),
                    static_cast<unsigned long long>(tm.groups.size()),
                    totalText, usedText);

        // --- Legend -----------------------------------------------------------
        // Above the map rather than over it: a legend drawn into the canvas
        // hides exactly the cells it is explaining, and the map is the thing
        // this panel is short of room for.
        {
            const auto swatch = [](float h, float s, float v, const char* label) {
                float r = 0.0f, g = 0.0f, b = 0.0f;
                ImGui::ColorConvertHSVtoRGB(h, s, v, r, g, b);
                ImGui::ColorButton(label, ImVec4(r, g, b, 1.0f),
                                   ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop
                                   | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoBorder,
                                   ImVec2(10.0f, 10.0f));
                ImGui::SameLine(0.0f, 4.0f);
                ImGui::TextUnformatted(label);
                ImGui::SameLine(0.0f, 12.0f);
            };

            switch (tm.colour) {
                case CacheTreemap::Colour::Lod: {
                    // ⚠️ ONE SWATCH PER LIVE CASCADE, NOT THREE. The three-entry
                    // key was written against the old mip chain and left every
                    // block from LOD3 outward unnamed -- in the mode whose only
                    // job is naming them. Same ramp as the Density Cache grid
                    // and the viewport's cascade views.
                    const uint32_t cascades = liveCascades();
                    for (uint32_t lod = 0; lod < cascades; ++lod) {
                        float rgb[3] = {};
                        core::pageIdCascadeColour(lod, cascades, rgb);

                        char id[16];
                        snprintf(id, sizeof(id), "%u", lod);
                        ImGui::ColorButton(id, ImVec4(rgb[0], rgb[1], rgb[2], 1.0f),
                                           ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop
                                           | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoBorder,
                                           ImVec2(10.0f, 10.0f));
                        ImGui::SameLine(0.0f, 3.0f);
                        ImGui::TextUnformatted(id);
                        ImGui::SameLine(0.0f, 9.0f);
                    }
                    break;
                }
                case CacheTreemap::Colour::State:
                    swatch(0.33f, 0.62f, 0.78f, "Resident");
                    swatch(0.11f, 0.62f, 0.78f, "Stale");
                    swatch(0.58f, 0.62f, 0.78f, "Baking");
                    break;
                case CacheTreemap::Colour::Chunk:
                case CacheTreemap::Colour::Count:
                    break;
            }
            ImGui::TextDisabled(tm.colour == CacheTreemap::Colour::Chunk
                                    ? "one hue per chunk"
                                    : "dim = size-class waste");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Every cell's AREA is its reserved VRAM. The solid part\n"
                                  "filling it from the bottom is what the bake asked for, so\n"
                                  "the dim remainder is what the size class rounded up.");
            }
        }

        // --- The canvas -------------------------------------------------------
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        ImVec2 size = ImGui::GetContentRegionAvail();
        size.x = std::max(size.x, 64.0f);
        size.y = std::max(size.y, 140.0f);   // Never let the panel squash it to nothing.

        ImDrawList* draw = ImGui::GetWindowDrawList();
        const TreemapRect bounds{origin.x, origin.y, origin.x + size.x, origin.y + size.y};

        draw->AddRectFilled(ImVec2(bounds.x0, bounds.y0), ImVec2(bounds.x1, bounds.y1),
                            ImGui::GetColorU32(kSurface0));

        // Reserves the space and gives the hit test an item to hang off, so a
        // tooltip does not fire through an overlapping window.
        ImGui::InvisibleButton("##treemapCanvas", size);
        const bool canvasHovered = ImGui::IsItemHovered();
        const ImVec2 mouse = ImGui::GetIO().MousePos;

        if (tm.groups.empty()) {
            draw->AddText(ImVec2(bounds.x0 + 8.0f, bounds.y0 + 8.0f),
                          ImGui::GetColorU32(kTextDim),
                          tm.blocks.empty() ? "Nothing cached." : "Nothing matches the filters.");
            return;
        }

        // --- Layout -----------------------------------------------------------
        tm.cells.clear();

        const auto layoutBlocks = [&](uint32_t first, uint32_t count, const TreemapRect& cell,
                                      uint32_t groupIdx) {
            tm.weights.clear();
            tm.weights.reserve(count);
            for (uint32_t k = 0; k < count; ++k) {
                tm.weights.push_back(static_cast<double>(tm.blocks[tm.order[first + k]].bytes));
            }
            squarifiedTreemap(tm.weights, cell, tm.rects);
            for (uint32_t k = 0; k < count; ++k) {
                CacheTreemap::Cell c;
                c.rect  = tm.rects[k];
                c.block = tm.order[first + k];
                c.group = groupIdx;
                tm.cells.push_back(c);
            }
        };

        if (tm.groupByChunk) {
            tm.weights.clear();
            tm.weights.reserve(tm.groups.size());
            for (const CacheTreemap::Group& g : tm.groups) tm.weights.push_back(static_cast<double>(g.bytes));
            squarifiedTreemap(tm.weights, bounds, tm.groupRects);

            for (uint32_t gi = 0; gi < static_cast<uint32_t>(tm.groups.size()); ++gi) {
                const TreemapRect& gr = tm.groupRects[gi];
                const CacheTreemap::Group& g = tm.groups[gi];

                // Below this a subdivision produces sub-pixel slivers, so the
                // chunk is drawn as one cell instead. It is also the bound that
                // keeps the inner layout from running thousands of times on a
                // map where none of it would be visible.
                const bool subdivide = g.count > 1 && gr.width() >= 10.0f && gr.height() >= 10.0f;
                if (subdivide) {
                    // Inset by a pixel so the group's own outline reads as a
                    // container rather than as one more block edge.
                    const TreemapRect inner{gr.x0 + 1.0f, gr.y0 + 1.0f,
                                            std::max(gr.x0 + 1.0f, gr.x1 - 1.0f),
                                            std::max(gr.y0 + 1.0f, gr.y1 - 1.0f)};
                    layoutBlocks(g.first, g.count, inner, gi);
                } else {
                    CacheTreemap::Cell c;
                    c.rect  = gr;
                    c.block = g.count == 1 ? tm.order[g.first] : CacheTreemap::kAggregate;
                    c.group = gi;
                    tm.cells.push_back(c);
                }
            }
        } else {
            // Flat: one squarify over every block, which needs `order` sorted by
            // size alone rather than by chunk. Sorting a copy would be the same
            // work; sorting in place is fine because the group ranges are only
            // read in the grouped branch.
            std::sort(tm.order.begin(), tm.order.end(), [&](uint32_t a, uint32_t b) {
                const core::GeometryCacheBlock& ba = tm.blocks[a];
                const core::GeometryCacheBlock& bb = tm.blocks[b];
                if (ba.bytes != bb.bytes) return ba.bytes > bb.bytes;
                return ba.macroIdx < bb.macroIdx;
            });
            layoutBlocks(0, static_cast<uint32_t>(tm.order.size()), bounds, 0);
        }

        // --- Draw -------------------------------------------------------------
        // A cell's chunk. Not tm.groups[c.group] -- in the flat layout every
        // cell reports group 0, and the block already carries its own identity.
        const auto chunkOf = [&](const CacheTreemap::Cell& c) -> uint32_t {
            return c.block == CacheTreemap::kAggregate ? tm.groups[c.group].macroIdx
                                                       : tm.blocks[c.block].macroIdx;
        };

        const uint32_t treemapCascades = liveCascades();

        const auto colourOf = [&](const CacheTreemap::Cell& c) -> ImU32 {
            // A per-chunk value jitter in the non-Chunk modes, so two same-hue
            // neighbours are still two cells rather than one blob.
            const uint32_t h = hashMix(chunkOf(c));
            const float jitter = 0.92f + 0.16f * (static_cast<float>(h & 0xFFu) / 255.0f);

            if (c.block == CacheTreemap::kAggregate) {
                return hsvColour(0.0f, 0.0f, 0.42f * jitter, 1.0f);
            }
            const core::GeometryCacheBlock& b = tm.blocks[c.block];

            float hue = 0.0f, sat = 0.62f, val = 0.78f;
            switch (tm.colour) {
                case CacheTreemap::Colour::Lod: {
                    // The shared cascade ramp, converted to HSV so the per-chunk
                    // value jitter below still applies -- without it two same-LOD
                    // neighbours merge into one blob.
                    float rgb[3] = {};
                    core::pageIdCascadeColour(b.lod, treemapCascades, rgb);
                    ImGui::ColorConvertRGBtoHSV(rgb[0], rgb[1], rgb[2], hue, sat, val);
                    break;
                }
                case CacheTreemap::Colour::State:
                    switch (b.state) {
                        case core::GeometryCacheState::Resident: hue = 0.33f; break;
                        case core::GeometryCacheState::Stale:    hue = 0.11f; break;
                        case core::GeometryCacheState::Baking:   hue = 0.58f; break;
                        case core::GeometryCacheState::Empty:    sat = 0.0f;  break;
                    }
                    break;
                case CacheTreemap::Colour::Chunk:
                    hue = static_cast<float>(h & 0xFFFFu) / 65535.0f;
                    sat = 0.55f;
                    break;
                case CacheTreemap::Colour::Count:
                    break;
            }
            return hsvColour(hue, sat, val * jitter, 1.0f);
        };

        const ImU32 edge = ImGui::GetColorU32(withAlpha(kShadow, 0.85f));
        uint32_t hovered = UINT32_MAX;
        uint32_t tooSmall = 0;

        for (uint32_t ci = 0; ci < static_cast<uint32_t>(tm.cells.size()); ++ci) {
            const CacheTreemap::Cell& c = tm.cells[ci];
            if (c.rect.width() < 1.0f || c.rect.height() < 1.0f) { ++tooSmall; continue; }

            const ImVec2 p0(c.rect.x0, c.rect.y0);
            const ImVec2 p1(c.rect.x1, c.rect.y1);
            const ImU32 fill = colourOf(c);

            // THE WHOLE CELL IS CAPACITY; the solid band filling it from the
            // bottom is what the bake actually asked for. The dim remainder is
            // therefore the size-class round-up drawn to scale -- the same
            // internal fragmentation the "1.09x" line above summarises, except
            // here you can see WHICH blocks are paying it.
            //
            // The dim shade is the cell's own colour at reduced alpha rather
            // than a neutral grey, so a half-filled cell still reads as its
            // category at a glance.
            const ImU32 dim = (fill & 0x00FFFFFFu) | 0x66000000u;
            draw->AddRectFilled(p0, p1, dim);

            if (c.block != CacheTreemap::kAggregate) {
                const core::GeometryCacheBlock& b = tm.blocks[c.block];
                const double frac = b.bytes ? static_cast<double>(b.usedBytes) / static_cast<double>(b.bytes)
                                            : 1.0;
                const float split = p1.y - (p1.y - p0.y) * static_cast<float>(frac);
                draw->AddRectFilled(ImVec2(p0.x, split), p1, fill);
            } else {
                draw->AddRectFilled(p0, p1, fill);
            }

            if (c.rect.width() >= 3.0f && c.rect.height() >= 3.0f) {
                draw->AddRect(p0, p1, edge);
            }
            if (canvasHovered && c.rect.contains(mouse.x, mouse.y)) hovered = ci;
        }

        // The group outlines go on top of the blocks, so a chunk reads as one
        // object even where its blocks are all different colours.
        if (tm.groupByChunk) {
            const ImU32 groupEdge = ImGui::GetColorU32(withAlpha(kText, 0.22f));
            for (const TreemapRect& gr : tm.groupRects) {
                if (gr.width() < 6.0f || gr.height() < 6.0f) continue;
                draw->AddRect(ImVec2(gr.x0, gr.y0), ImVec2(gr.x1, gr.y1), groupEdge);
            }
        }

        draw->AddRect(ImVec2(bounds.x0, bounds.y0), ImVec2(bounds.x1, bounds.y1),
                      ImGui::GetColorU32(kBorder));

        // --- Hover ------------------------------------------------------------
        if (hovered != UINT32_MAX) {
            const CacheTreemap::Cell& c = tm.cells[hovered];
            draw->AddRect(ImVec2(c.rect.x0, c.rect.y0), ImVec2(c.rect.x1, c.rect.y1),
                          ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.95f)), 0.0f, 0, 2.0f);

            char reserved[32], used[32];
            ImGui::BeginTooltip();

            if (c.block == CacheTreemap::kAggregate) {
                const CacheTreemap::Group& g = tm.groups[c.group];
                formatBytes(g.bytes,     reserved, sizeof(reserved));
                formatBytes(g.usedBytes, used,     sizeof(used));

                ImGui::Text("Chunk (%u, %u, %u)", g.cx, g.cy, g.cz);
                ImGui::TextDisabled("macro #%u", g.macroIdx);
                ImGui::Separator();
                ImGui::Text("%u blocks -- too small to break down here", g.count);
                ImGui::Text("%s reserved, %s used", reserved, used);
                ImGui::TextDisabled("Turn off \"Group by chunk\", or enlarge the panel.");
            } else {
                const core::GeometryCacheBlock& b = tm.blocks[c.block];
                ImGui::Text("Chunk (%u, %u, %u)", b.cx, b.cy, b.cz);
                ImGui::TextDisabled("macro #%u", b.macroIdx);
                ImGui::Separator();

                formatBytes(b.bytes,     reserved, sizeof(reserved));
                formatBytes(b.usedBytes, used,     sizeof(used));

                ImGui::Text("LOD%u  mesh", b.lod);
                ImGui::Text("%u vertices in a %u-vertex class", b.elements, b.capacity);
                ImGui::Text("%s reserved  (%llu B exactly)",
                            reserved, static_cast<unsigned long long>(b.bytes));
                ImGui::Text("%s used  --  %.2fx overhead", used,
                            b.usedBytes ? static_cast<double>(b.bytes) / static_cast<double>(b.usedBytes) : 0.0);
                ImGui::Separator();
                ImGui::Text("State: %s     gen %llu",
                            stateName(b.state), static_cast<unsigned long long>(b.generation));
                if (totalBytes > 0) {
                    ImGui::TextDisabled("%.2f%% of everything cached",
                                        100.0 * static_cast<double>(b.bytes) / static_cast<double>(totalBytes));
                }
            }
            ImGui::EndTooltip();
        }

        // Into the canvas, not below it: the InvisibleButton already claimed
        // every remaining pixel, so an ImGui line here would push a scrollbar
        // onto the panel on exactly the frames the map is most crowded.
        if (tooSmall > 0) {
            char note[96];
            snprintf(note, sizeof(note), "%u cells below a pixel (area still counted)", tooSmall);
            draw->AddText(ImVec2(bounds.x0 + 5.0f, bounds.y1 - ImGui::GetTextLineHeight() - 4.0f),
                          ImGui::GetColorU32(withAlpha(kText, 0.75f)), note);
        }
    }

    // ==========================================================================
    // THE L2 BITSTREAM CACHE
    //
    // ══ WHY THIS IS A THIRD WINDOW AND NOT A TAB OF EITHER OTHER ONE ═════════
    //
    // The Geometry Cache treemap and the Density Cache grid are both about L1 --
    // baked triangles and uncompressed density -- and as of shift 23 both are
    // filled by the SCREEN. Neither can say anything about the radius, because
    // the radius no longer puts anything in either of them.
    //
    // This is the tier it does fill: compressed 4x4x4 sectors, read out of a
    // layer's `.voxel` into a pool that layer owns. And the question it exists
    // for cannot be answered by a number:
    //
    //     "the pool holds 340 sectors" is true of a radius that works and true
    //     of one that loads everything the camera has ever flown past.
    //
    // What separates them is WHERE those sectors are, so the default colouring is
    // distance from the viewer and the streamer's current load radius is drawn on
    // the legend as the scale. A ball is correct. A scatter with cold sectors far
    // outside the radius means residency is not being reclaimed -- which for a
    // layer that has never been saved is not a bug but the design (its sectors
    // are the only copy and may not be dropped), and the "in memory only" badge
    // is what says so.
    //
    // ══ A TREEMAP, FOR THE SAME REASON THE GEOMETRY ONE IS ══════════════════
    //
    // Entries here are variable-size by an order of magnitude: §0.12.5 measured
    // ~1,970 B a chunk, so a dense 64-chunk sector lands near 126 KiB and an air
    // sector near 7 KiB. Area therefore has to mean bytes. (The density arena's
    // slots are uniform 32,768 B at every cascade, which is exactly why THAT
    // window is a grid and this one is not.)
    // ==========================================================================
    void EditorUI::drawBitstreamCache() {
        ImGui::SetNextWindowSize(ImVec2(660.0f, 560.0f), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Bitstream Cache (L2)", &showBitstreamCache)) {
            ImGui::End();
            return;
        }

        if (!context || !context->queryBitstreamCache) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "No voxel world.");
            ImGui::TextWrapped("CUDA is not running, so there are no layers and no L2.");
            ImGui::End();
            return;
        }

        BitstreamCacheView& bv = bitstreamCache;
        if (!bv.frozen) context->queryBitstreamCache(bv.snapshot);

        const core::BitstreamCacheView& snap = bv.snapshot;

        if (!snap.available) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "No voxelized layers.");
            ImGui::TextWrapped(
                "L2 holds COMPRESSED sectors for voxelized layers, and this world has none. "
                "That is the normal state for a purely procedural scene: live CSG has no "
                "compressed form worth keeping -- shift 21 measured banking it and got 7 "
                "decodes out of 7,669 -- so its fault-in is a kernel rather than a decode, and "
                "the radius streamer has nothing to fault in here.\n\n"
                "Voxelize a layer (right-click it in the Outliner) and this fills up.");
            ImGui::End();
            return;
        }

        // --- Per layer --------------------------------------------------------
        //
        // A row each rather than a total, because each layer owns its own pool
        // and its own budget: a total would answer "how much RAM" and hide "which
        // layer", which is the only actionable half.
        for (const core::BitstreamCacheLayer& L : snap.layers) {
            char stored[32], budget[32], onDisk[32];
            formatBytes(L.storedBytes, stored, sizeof(stored));
            formatBytes(L.budgetBytes, budget, sizeof(budget));
            formatBytes(L.fileBytes,   onDisk, sizeof(onDisk));

            ImGui::SeparatorText(L.name.empty() ? "(unnamed layer)" : L.name.c_str());

            if (L.fileBacked) {
                ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.55f, 1.0f),
                                   "On disk: %u sector(s), %s", L.fileSectors, onDisk);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip(
                        "The layer has a .voxel behind it, so its sectors are WARM: the pool\n"
                        "may drop one and get it back with a read. That is what makes this a\n"
                        "cache and what makes radius streaming bounded.");
                }
            } else {
                ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                                   "In memory only -- never saved");
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip(
                        "No .voxel behind this layer, so every sector it holds is the ONLY\n"
                        "copy of that density and the pool is forbidden to drop one. The\n"
                        "residency can therefore only grow, and it will grow to the whole\n"
                        "layer.\n\n"
                        "Save the scene: the layer is written beside it and its sectors are\n"
                        "re-filed as droppable in the same step.");
                }
            }

            const float used = L.budgetBytes
                             ? (float)((double)L.storedBytes / (double)L.budgetBytes) : 0.0f;
            char overlay[64];
            snprintf(overlay, sizeof(overlay), "%s / %s -- %u sector(s), %u chunk(s)",
                     stored, budget, L.residentSectors, L.residentChunks);
            ImGui::ProgressBar(std::min(used, 1.0f), ImVec2(-FLT_MIN, 0.0f), overlay);

            ImGui::TextDisabled("Faults %llu | Evictions %llu | Unpack %llu hit / %llu decode",
                                (unsigned long long)L.sectorFaults,
                                (unsigned long long)L.poolEvictions,
                                (unsigned long long)L.unpackHits,
                                (unsigned long long)L.unpackDecodes);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "Faults are reads off disk into L2; evictions are sectors the budget\n"
                    "dropped. BOTH climbing steadily while the camera moves is the tier\n"
                    "working. Evictions climbing with a stationary camera means the budget\n"
                    "is smaller than one view's worth of sectors.\n\n"
                    "Unpack is the layer's own decode cache, one tier further in: hits\n"
                    "vastly outnumbering decodes means the compositor is walking sectors\n"
                    "in order, which is what a 64-chunk decode is for.");
            }

            // ⚠️ THE ONE NUMBER HERE THAT IS A FAULT RATHER THAN A COST. A miss
            // is a sector the file's own directory claims and the read could not
            // produce: a layer that covers a region and cannot draw it.
            if (L.sectorMisses > 0) {
                ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f),
                                   "Sector read failures: %llu -- density this layer claims and "
                                   "cannot produce.", (unsigned long long)L.sectorMisses);
            }
        }

        // --- Controls ---------------------------------------------------------
        static const char* kColourNames[] = { "Distance", "Layer", "Size" };
        static_assert(IM_ARRAYSIZE(kColourNames) == static_cast<int>(BitstreamCacheView::Colour::Count),
                      "colour mode names out of step with the enum");

        ImGui::SeparatorText("Resident sectors");
        int colourIdx = static_cast<int>(bv.colour);
        ImGui::SetNextItemWidth(140.0f);
        if (ImGui::Combo("##l2Colour", &colourIdx, kColourNames, IM_ARRAYSIZE(kColourNames))) {
            bv.colour = static_cast<BitstreamCacheView::Colour>(colourIdx);
        }
        ImGui::SameLine();
        ImGui::Checkbox("Freeze", &bv.frozen);

        if (bv.colour == BitstreamCacheView::Colour::Distance) {
            ImGui::SameLine();
            ImGui::TextDisabled("| green = at the camera, red = past the %.0f m load radius",
                                snap.loadRadius);
        }

        // --- The map ----------------------------------------------------------
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        ImVec2 avail = ImGui::GetContentRegionAvail();
        avail.x = std::max(avail.x, 64.0f);
        avail.y = std::max(avail.y, 120.0f);

        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(origin, ImVec2(origin.x + avail.x, origin.y + avail.y),
                            ImGui::GetColorU32(kSurface0));
        ImGui::InvisibleButton("##l2Canvas", avail);
        const bool canvasHovered = ImGui::IsItemHovered();
        const ImVec2 mouse = ImGui::GetIO().MousePos;

        if (snap.sectors.empty()) {
            draw->AddText(ImVec2(origin.x + 8.0f, origin.y + 8.0f),
                          ImGui::GetColorU32(kTextDim),
                          "No sectors resident. Fly towards the layer.");
            draw->AddRect(origin, ImVec2(origin.x + avail.x, origin.y + avail.y),
                          ImGui::GetColorU32(kBorder));
            ImGui::End();
            return;
        }

        // ⚠️ SORTED DESCENDING BY BYTES BEFORE THE LAYOUT, WHICH IS A
        // REQUIREMENT AND NOT A PREFERENCE: squarifiedTreemap() documents its
        // weights as having to be non-increasing, and an unsorted run produces
        // cells that overlap.
        bv.order.resize(snap.sectors.size());
        for (uint32_t i = 0; i < bv.order.size(); ++i) bv.order[i] = i;
        std::sort(bv.order.begin(), bv.order.end(), [&](uint32_t a, uint32_t b) {
            return snap.sectors[a].bytes > snap.sectors[b].bytes;
        });

        bv.weights.resize(bv.order.size());
        for (size_t i = 0; i < bv.order.size(); ++i) {
            bv.weights[i] = (double)std::max(1u, snap.sectors[bv.order[i]].bytes);
        }

        const TreemapRect bounds{ origin.x, origin.y, origin.x + avail.x, origin.y + avail.y };
        squarifiedTreemap(bv.weights, bounds, bv.rects);

        // The distance scale. The load radius when the streamer has published
        // one, and otherwise the furthest resident sector -- normalising to the
        // data is a fallback rather than the rule, because a scale that re-fits
        // itself every frame makes the same colour mean a different distance from
        // one frame to the next.
        float scale = snap.loadRadius;
        if (!(scale > 1.0f)) {
            for (const core::BitstreamCacheSector& c : snap.sectors) {
                scale = std::max(scale, c.distance);
            }
            scale = std::max(scale, 1.0f);
        }

        uint32_t hovered = UINT32_MAX;

        for (size_t i = 0; i < bv.order.size(); ++i) {
            const core::BitstreamCacheSector& c = snap.sectors[bv.order[i]];
            const TreemapRect& r = bv.rects[i];
            if (r.width() < 1.0f || r.height() < 1.0f) continue;

            float h = 0.33f, sat = 0.60f, v = 0.80f;
            switch (bv.colour) {
                case BitstreamCacheView::Colour::Distance: {
                    // Green at the viewer through amber to red past the radius,
                    // saturating rather than wrapping -- hue is circular and a
                    // ramp allowed to run past red comes back to green, which
                    // would paint the furthest sector as the nearest one.
                    const float t = std::min(1.0f, c.distance / scale);
                    h   = 0.33f * (1.0f - t);
                    sat = 0.70f;
                    v   = 0.85f;
                    break;
                }
                case BitstreamCacheView::Colour::Layer: {
                    h   = std::fmod(0.13f + 0.37f * (float)c.layer, 1.0f);
                    sat = 0.65f;
                    v   = 0.85f;
                    break;
                }
                case BitstreamCacheView::Colour::Size: {
                    // Against a full dense sector: 64 chunks at the ~1,970 B a
                    // chunk §0.12.5 measured is ~126 KiB.
                    const float t = std::min(1.0f, (float)c.bytes / (126.0f * 1024.0f));
                    h   = 0.58f;
                    sat = 0.25f + 0.55f * t;
                    v   = 0.45f + 0.45f * t;
                    break;
                }
                case BitstreamCacheView::Colour::Count:
                    break;
            }

            const ImVec2 p0(r.x0, r.y0);
            const ImVec2 p1(std::max(r.x0, r.x1 - 1.0f), std::max(r.y0, r.y1 - 1.0f));
            draw->AddRectFilled(p0, p1, hsvColour(h, sat, v, 1.0f));

            if (canvasHovered && r.contains(mouse.x, mouse.y)) hovered = (uint32_t)i;
        }

        draw->AddRect(origin, ImVec2(origin.x + avail.x, origin.y + avail.y),
                      ImGui::GetColorU32(kBorder));

        if (hovered != UINT32_MAX) {
            const core::BitstreamCacheSector& c = snap.sectors[bv.order[hovered]];
            const TreemapRect& r = bv.rects[hovered];
            draw->AddRect(ImVec2(r.x0, r.y0), ImVec2(r.x1 - 1.0f, r.y1 - 1.0f),
                          ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.95f)), 0.0f, 0, 2.0f);

            char bytes[32];
            formatBytes(c.bytes, bytes, sizeof(bytes));

            ImGui::BeginTooltip();
            ImGui::Text("Sector %u of LOD%u", c.sectorIndex, c.lod);
            if (c.layer < snap.layers.size()) {
                ImGui::TextDisabled("%s", snap.layers[c.layer].name.c_str());
            }
            ImGui::Separator();
            ImGui::Text("Chunks (%u, %u, %u) .. (%u, %u, %u)",
                        c.ox, c.oy, c.oz, c.ox + 3, c.oy + 3, c.oz + 3);
            ImGui::Text("%u of 64 slot(s) stored", c.chunks);
            ImGui::Text("%s -- %.0f B per chunk", bytes,
                        c.chunks ? (double)c.bytes / (double)c.chunks : 0.0);
            ImGui::Separator();
            ImGui::Text("%.0f m from the camera", c.distance);
            if (snap.loadRadius > 1.0f && c.distance > snap.loadRadius) {
                ImGui::TextDisabled("Past the load radius -- held until the budget wants it.");
            }
            ImGui::EndTooltip();
        }

        ImGui::End();
    }

    // --- The cascade table ----------------------------------------------------
    //
    // One row per live cascade: is there anything resident up there for rule 4's
    // walk up the tree to land on? The grid above says how full the pool is; the
    // walk crosses ELEVEN arenas, and a hole means it found nothing in any of
    // them -- which one arena's occupancy cannot distinguish from a bake that
    // never ran.
    //
    // `blends` is the column to read on a baked scene: a coarse group of a
    // frozen layer is served by decoding that layer's own bitstream, so `fills`
    // climbing while `blends` stays at zero means every group was evaluated
    // against a CSG stack the voxelize destroyed -- a far field that is fully
    // resident and made of air.
    void EditorUI::drawDensityCascades(const core::DensityArenaMetrics& metrics) {
        ImGui::SeparatorText("Cascades");

        if (!ImGui::BeginTable("##densityCascades", 6,
                               ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
            return;
        }

        ImGui::TableSetupColumn("LOD",      ImGuiTableColumnFlags_WidthFixed, 52.0f);
        ImGui::TableSetupColumn("Slots",    ImGuiTableColumnFlags_WidthStretch, 1.6f);
        ImGui::TableSetupColumn("Covers",   ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("Fills",    ImGuiTableColumnFlags_WidthStretch, 0.8f);
        ImGui::TableSetupColumn("Blends",   ImGuiTableColumnFlags_WidthStretch, 0.8f);
        ImGui::TableSetupColumn("Full",     ImGuiTableColumnFlags_WidthStretch, 0.7f);
        ImGui::TableHeadersRow();

        const uint32_t cascades = metrics.liveCascades ? metrics.liveCascades
                                                       : core::DensityArenaMetrics::kCascades;

        for (uint32_t lod = 0; lod < core::DensityArenaMetrics::kCascades; ++lod) {
            const core::DensityCascadeResidency& c = metrics.cascade[lod];
            if (!c.live) continue;

            ImGui::TableNextRow();

            // The swatch is the row's link to the grid above: the same colour a
            // slot of this cascade is painted with there.
            ImGui::TableNextColumn();
            {
                float rgb[3] = {};
                core::pageIdCascadeColour(lod, cascades, rgb);

                // Unique per row: ImGui tables push an id per COLUMN and not per
                // row, so one literal here would give every swatch the same id.
                char swatchId[24];
                snprintf(swatchId, sizeof(swatchId), "##cascadeSwatch%u", lod);
                ImGui::ColorButton(swatchId, ImVec4(rgb[0], rgb[1], rgb[2], 1.0f),
                                   ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop
                                   | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoBorder,
                                   ImVec2(10.0f, 10.0f));
                ImGui::SameLine(0.0f, 5.0f);
                ImGui::Text("%u", lod);
            }

            ImGui::TableNextColumn();
            {
                const float used = c.slots ? (float)c.inUse / (float)c.slots : 0.0f;
                char overlay[40];
                snprintf(overlay, sizeof(overlay), "%u / %u", c.inUse, c.slots);
                ImGui::ProgressBar(used, ImVec2(-FLT_MIN, 0.0f), overlay);
            }

            // ⚠️ THE SCALE, WITHOUT WHICH THE BAR LIES. 15 of 16 slots at LOD5
            // is not "nearly full" -- it is the entire world resident, because
            // that cascade has sixteen groups and each covers 32,768 chunks.
            // initializeCoarseCascade() clamps a pool to its group count, so a
            // deep cascade at 100% is the correct steady state.
            ImGui::TableNextColumn();
            if (c.chunksPerGroup > 1) {
                ImGui::Text("%llu grp x%llu",
                            (unsigned long long)c.groups, (unsigned long long)c.chunksPerGroup);
            } else {
                ImGui::Text("%llu chunk", (unsigned long long)c.groups);
            }

            ImGui::TableNextColumn();
            ImGui::Text("%llu", (unsigned long long)c.fills);

            ImGui::TableNextColumn();
            if (lod == 0) {
                ImGui::TextDisabled("--");
            } else if (c.fills > 0 && c.layerBlends == 0) {
                // Amber rather than red: correct and expected in a purely
                // procedural world, and the whole diagnosis in a baked one.
                ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "0");
            } else {
                ImGui::Text("%llu", (unsigned long long)c.layerBlends);
            }

            ImGui::TableNextColumn();
            if (c.arenaFull > 0) {
                ImGui::TextColored(ImVec4(0.95f, 0.55f, 0.35f, 1.0f),
                                   "%llu", (unsigned long long)c.arenaFull);
            } else {
                ImGui::TextDisabled("0");
            }
        }

        ImGui::EndTable();

        ImGui::TextDisabled("Every pageable cascade, which is what rule 4's fallback walks up.");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Blends: coarse groups a VoxelLayer's own bitstream went into. Zero\n"
                              "with fills climbing, on a scene whose terrain is a baked layer,\n"
                              "means the far field is resident and made of air.\n\n"
                              "Covers says the SCALE: 15/16 slots at LOD5 is the whole world\n"
                              "resident, not a cascade about to run out.");
        }
    }

    uint32_t EditorUI::liveCascades() const {
        if (context && context->queryDensityArenaMetrics) {
            const core::DensityArenaMetrics m = context->queryDensityArenaMetrics();
            if (m.available && m.liveCascades > 0) return m.liveCascades;
        }
        return core::kPageIdPaletteCascades;
    }

    // ==========================================================================
    // THE DENSITY CACHE -- ONE POOL, EVERY CASCADE, SLOT BY SLOT
    //
    // The geometry treemap sizes cells by bytes because its blocks are all
    // different sizes. Every density slot is the same 32,768 bytes at every
    // cascade (coarsePageSpace.h), so area would encode a constant: this is a
    // uniform grid, and the whole signal is in the colour and the arrangement.
    //
    // ⚠️ ONE GRID OVER ALL ELEVEN ARENAS, NOT A DROPDOWN OVER THEM. The pool is
    // one cache and the question worth asking of it -- did rule 4's walk up the
    // tree have anywhere to land -- is about the arenas TOGETHER. A filter that
    // showed one at a time could only ever answer "is THIS one full", which is
    // the reading that sends people looking at pool sizes for a hole that is a
    // missing parent. Each slot carries its own cascade, so the thermogradient
    // is what keeps eleven index spaces legible in one picture.
    //
    // Three questions no counter answers:
    //
    //   1. How much of the arena is doing work nobody asked for. Ghost
    //      neighbours -- slots held only so some other chunk's mesh can sample
    //      across a boundary -- have their own colour. A thin rind around
    //      whatever is baking is correct; a field of them is not.
    //   2. Whether the arena is held open or held shut. The Hold mode colours by
    //      the reason a slot cannot be taken. An arena that is nominally full but
    //      entirely locked is a SIZING problem; one full of pins is a caller
    //      leaking them, and the two have identical occupancy figures.
    //   3. Where the free slots are. The free list is a stack, so a healthy
    //      arena's holes cluster; holes scattered evenly mean churn.
    // ==========================================================================
    void EditorUI::drawDensityCache() {
        ImGui::SetNextWindowSize(ImVec2(660.0f, 620.0f), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Density Cache", &showDensityCache)) {
            ImGui::End();
            return;
        }

        if (!context || !context->queryDensityArenaMetrics) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f), "No voxel world.");
            ImGui::TextWrapped("CUDA is not running, so there is no density arena.");
            ImGui::End();
            return;
        }

        const core::DensityArenaMetrics m = context->queryDensityArenaMetrics();
        if (!m.available) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "The density pager is off.");
            ImGui::TextWrapped("Density is fully resident, so there is no arena to page through. "
                               "This window is about the paged path.");
            ImGui::End();
            return;
        }

        DensityCacheView& dv = densityCache;
        const uint32_t cascades = m.liveCascades ? m.liveCascades
                                                 : core::DensityArenaMetrics::kCascades;

        // --- The numbers ------------------------------------------------------
        //
        // The fine arena's, which is the one the counters below belong to. The
        // coarse arenas' occupancy is per-cascade and lives in the table.
        char poolBytes[32];
        formatBytes(static_cast<uint64_t>(m.slotCount) * m.slotBytes, poolBytes, sizeof(poolBytes));
        ImGui::Text("LOD0 arena: %u slots -- %s, %u B each", m.slotCount, poolBytes, m.slotBytes);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Uniform at every cascade. A LOD2 page covers 4x4x4 chunks of\n"
                              "world at a 4x voxel step, and is still 32 KiB -- which is why\n"
                              "one arena slot serves any cascade and this pool needs no size\n"
                              "classes, no splitting and no compaction.");
        }

        const float used = m.slotCount ? (float)m.slotsInUse / (float)m.slotCount : 0.0f;
        char overlay[48];
        snprintf(overlay, sizeof(overlay), "%u in use / %u free", m.slotsInUse, m.freeSlots);
        ImGui::ProgressBar(used, ImVec2(-FLT_MIN, 0.0f), overlay);

        ImGui::Text("Pinned %u | Locked %u | Dirty %u | Edited %u | Encoding %u",
                    m.pinnedSlots, m.lockedSlots, m.dirtySlots, m.editedSlots, m.encodingSlots);

        // ⚠️ THE GHOST LINE IS THE ONE THIS WINDOW EXISTS FOR. Coloured only
        // when it is a large share of the arena: a small rind is the correct
        // steady state, and a permanently amber row trains the eye past exactly
        // the number it is supposed to catch.
        const float ghostShare = m.slotsInUse ? (float)m.ghostSlots / (float)m.slotsInUse : 0.0f;
        if (ghostShare > 0.5f) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                               "Ghost neighbours: %u (%.0f%% of what is held)",
                               m.ghostSlots, 100.0f * ghostShare);
        } else {
            ImGui::Text("Ghost neighbours: %u (%.0f%% of what is held)",
                        m.ghostSlots, 100.0f * ghostShare);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Slots holding a chunk NOTHING ASKED TO SEE -- faulted in only so\n"
                              "a neighbour's marching cubes could sample one voxel across the\n"
                              "boundary, and deliberately not queued for meshing.\n\n"
                              "A thin rind around whatever is baking is correct. A large share\n"
                              "means the bake's halo is reaching further than the arena can\n"
                              "afford, which is a job-size or arena-size question.\n\n"
                              "Suppressed announcements: %llu -- of which %llu were later\n"
                              "wanted properly and announced after all. The second staying at\n"
                              "zero forever would mean the debt is never paid, which is holes\n"
                              "in the world rather than a saving.",
                              (unsigned long long)m.boundarySampleFaults,
                              (unsigned long long)m.deferredAnnouncements);
        }

        // The eviction walk. Low single digits is healthy; near slotCount means
        // the cold end of the LRU is full of things the lock is refusing.
        if (m.evictionSearches > 0) {
            ImGui::TextDisabled("Victim walk: %.1f slots avg over %llu searches | refusals %llu",
                                (double)m.evictionScanSteps / (double)m.evictionSearches,
                                (unsigned long long)m.evictionSearches,
                                (unsigned long long)m.workingSetRefusals);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Allocation is a pop off a free list and eviction is an unlink\n"
                                  "from an LRU list, so both are O(1) and this walk should be a\n"
                                  "few nodes. Back near the slot count means the cold end of the\n"
                                  "list is full of candidates the working-set lock is refusing --\n"
                                  "a SIZING problem, not an indexing one. Read it with refusals.");
            }
        }

        drawDiagnosticsDumpButton();

        // --- Controls ---------------------------------------------------------
        static const char* kColourNames[] = { "Cascade", "Status", "Age", "Hold" };
        static_assert(IM_ARRAYSIZE(kColourNames) == static_cast<int>(DensityCacheView::Colour::Count),
                      "colour mode names out of step with the enum");

        ImGui::SeparatorText("Slots -- every cascade");
        int colourIdx = static_cast<int>(dv.colour);
        ImGui::SetNextItemWidth(140.0f);
        if (ImGui::Combo("##densityColour", &colourIdx, kColourNames, IM_ARRAYSIZE(kColourNames))) {
            dv.colour = static_cast<DensityCacheView::Colour>(colourIdx);
        }
        ImGui::SameLine();
        ImGui::Checkbox("Freeze", &dv.frozen);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Stops re-reading the arenas. A bake churns hundreds of slots a\n"
                              "second, so a live grid re-colours under the cursor.");
        }

        // --- This frame's snapshot -------------------------------------------
        if (!dv.frozen) {
            if (context->queryDensityArenaSlots) context->queryDensityArenaSlots(dv.slots);
            else                                 dv.slots.clear();
        }

        // --- Legend -----------------------------------------------------------
        const auto swatch = [](float h, float s, float v, const char* label) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            ImGui::ColorConvertHSVtoRGB(h, s, v, r, g, b);
            ImGui::ColorButton(label, ImVec4(r, g, b, 1.0f),
                               ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop
                               | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoBorder,
                               ImVec2(10.0f, 10.0f));
            ImGui::SameLine(0.0f, 4.0f);
            ImGui::TextUnformatted(label);
            ImGui::SameLine(0.0f, 10.0f);
        };

        switch (dv.colour) {
            case DensityCacheView::Colour::Cascade: {
                // The same ramp the viewport's Page LODs key draws, so a colour
                // means one cascade everywhere in the editor.
                for (uint32_t lod = 0; lod < cascades; ++lod) {
                    float rgb[3] = {};
                    core::pageIdCascadeColour(lod, cascades, rgb);

                    char id[16];
                    snprintf(id, sizeof(id), "%u", lod);
                    ImGui::ColorButton(id, ImVec4(rgb[0], rgb[1], rgb[2], 1.0f),
                                       ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop
                                       | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoBorder,
                                       ImVec2(10.0f, 10.0f));
                    ImGui::SameLine(0.0f, 3.0f);
                    ImGui::TextUnformatted(id);
                    ImGui::SameLine(0.0f, 9.0f);
                }
                swatch(0.0f, 0.0f, 0.20f, "free");
                ImGui::NewLine();
                ImGui::TextDisabled("hot = fine, cold = coarse; free slots stay dark");
                break;
            }
            case DensityCacheView::Colour::Status:
                swatch(0.0f,  0.0f,  0.20f, "free");
                swatch(0.33f, 0.60f, 0.80f, "resident");
                swatch(0.09f, 0.85f, 0.90f, "ghost neighbour");
                swatch(0.58f, 0.65f, 0.85f, "encoding");
                ImGui::NewLine();
                ImGui::TextDisabled("what the slot is doing, not why it cannot be taken");
                break;
            case DensityCacheView::Colour::Age:
                swatch(0.33f, 0.60f, 0.85f, "just used");
                swatch(0.10f, 0.60f, 0.75f, "cold");
                swatch(0.0f,  0.0f,  0.20f, "free");
                ImGui::NewLine();
                ImGui::TextDisabled("the LRU's own ranking -- the cold end is evicted first");
                break;
            case DensityCacheView::Colour::Hold:
                swatch(0.0f,  0.0f,  0.28f, "takeable");
                swatch(0.55f, 0.70f, 0.90f, "pinned");
                swatch(0.80f, 0.55f, 0.85f, "working-set locked");
                swatch(0.02f, 0.75f, 0.85f, "unencoded edit");
                ImGui::NewLine();
                ImGui::TextDisabled("ordered by which refusal wins, which is the arena's own order");
                break;
            case DensityCacheView::Colour::Count:
                break;
        }

        // --- The grid ---------------------------------------------------------
        //
        // Square-ish cells over the available width, sized so the whole pool
        // fits without scrolling: a pool you have to scroll is a pool you cannot
        // see the shape of. Cascade-major, so each arena is a contiguous run and
        // the boundaries between them read as bands.
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        ImVec2 avail = ImGui::GetContentRegionAvail();
        avail.x = std::max(avail.x, 64.0f);
        avail.y = std::max(avail.y, 120.0f);

        // The cascade table below needs room; the grid takes what is left over
        // it rather than claiming every remaining pixel.
        const float tableHeight = ImGui::GetTextLineHeightWithSpacing()
                                * static_cast<float>(cascades + 4);
        avail.y = std::max(avail.y - tableHeight, 120.0f);

        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(origin, ImVec2(origin.x + avail.x, origin.y + avail.y),
                            ImGui::GetColorU32(kSurface0));
        ImGui::InvisibleButton("##densityGrid", avail);
        const bool gridHovered = ImGui::IsItemHovered();
        const ImVec2 mouse = ImGui::GetIO().MousePos;

        const uint32_t count = static_cast<uint32_t>(dv.slots.size());
        if (count == 0) {
            draw->AddText(ImVec2(origin.x + 8.0f, origin.y + 8.0f),
                          ImGui::GetColorU32(kTextDim), "The arenas are not reporting any slots.");
            drawDensityCascades(m);
            ImGui::End();
            return;
        }

        // Columns from the aspect ratio, so the grid fills the window rather
        // than leaving a band of dead space in whichever direction is longer.
        // The +0.5 rounds instead of truncating; truncation costs a whole column
        // and, at small counts, half the picture.
        const float aspect  = avail.x / avail.y;
        uint32_t    columns = static_cast<uint32_t>(std::sqrt((double)count * aspect) + 0.5);
        columns = std::clamp(columns, 1u, count);
        const uint32_t rows = (count + columns - 1) / columns;

        const float cellW = avail.x / (float)columns;
        const float cellH = avail.y / (float)rows;
        const float pad   = (cellW > 4.0f && cellH > 4.0f) ? 1.0f : 0.0f;

        uint32_t hovered = UINT32_MAX;

        for (uint32_t i = 0; i < count; ++i) {
            const core::DensityArenaSlot& s = dv.slots[i];
            const uint32_t col = i % columns, row = i / columns;

            const ImVec2 p0(origin.x + col * cellW, origin.y + row * cellH);
            const ImVec2 p1(p0.x + cellW - pad, p0.y + cellH - pad);

            ImU32 fill = 0;
            float h = 0.0f, sat = 0.0f, v = 0.20f;

            switch (dv.colour) {
                case DensityCacheView::Colour::Cascade: {
                    if (s.kind == core::DensitySlotKind::Free) { v = 0.20f; break; }
                    float rgb[3] = {};
                    core::pageIdCascadeColour(s.lod, cascades, rgb);
                    fill = ImGui::ColorConvertFloat4ToU32(ImVec4(rgb[0], rgb[1], rgb[2], 1.0f));
                    break;
                }

                case DensityCacheView::Colour::Status:
                    switch (s.kind) {
                        case core::DensitySlotKind::Free:           v = 0.20f; break;
                        case core::DensitySlotKind::Resident:       h = 0.33f; sat = 0.60f; v = 0.80f; break;
                        case core::DensitySlotKind::GhostNeighbour: h = 0.09f; sat = 0.85f; v = 0.90f; break;
                        case core::DensitySlotKind::Encoding:       h = 0.58f; sat = 0.65f; v = 0.85f; break;
                    }
                    break;

                case DensityCacheView::Colour::Age: {
                    if (s.kind == core::DensitySlotKind::Free) { v = 0.20f; break; }
                    // Saturating ramp. Anything colder is equally cold as far as
                    // the eviction order is concerned, and a ramp normalised to
                    // the OLDEST slot would re-scale every frame -- so the same
                    // colour would mean a different age from frame to frame.
                    const float t = std::min(1.0f, (float)s.age / 240.0f);
                    h   = 0.33f - 0.23f * t;
                    sat = 0.60f;
                    v   = 0.85f - 0.10f * t;
                    break;
                }

                case DensityCacheView::Colour::Hold:
                    // ⚠️ ORDERED BY WHICH REASON WINS, matching the arena's own
                    // rule rather than reading nicely. A pinned slot is
                    // unavailable whatever else is true of it; the working-set
                    // lock is the next hard refusal; holding an unencoded edit
                    // is last only because the first two already exclude it.
                    if (s.kind == core::DensitySlotKind::Free)      { v = 0.20f; }
                    else if (s.pins > 0)                           { h = 0.55f; sat = 0.70f; v = 0.90f; }
                    else if (s.locked)                             { h = 0.80f; sat = 0.55f; v = 0.85f; }
                    else if (s.dirty && s.edited)                  { h = 0.02f; sat = 0.75f; v = 0.85f; }
                    else                                           { v = 0.28f; }
                    break;

                case DensityCacheView::Colour::Count:
                    break;
            }

            draw->AddRectFilled(p0, p1, fill ? fill : hsvColour(h, sat, v, 1.0f));
            if (gridHovered && mouse.x >= p0.x && mouse.x < p1.x &&
                               mouse.y >= p0.y && mouse.y < p1.y) {
                hovered = i;
            }
        }

        // Where one arena ends and the next begins. Without it, eleven index
        // spaces in one picture look like one.
        {
            const ImU32 divider = ImGui::GetColorU32(withAlpha(kText, 0.35f));
            for (uint32_t i = 1; i < count; ++i) {
                if (dv.slots[i].lod == dv.slots[i - 1].lod) continue;
                const uint32_t col = i % columns, row = i / columns;
                const ImVec2 p0(origin.x + col * cellW, origin.y + row * cellH);
                draw->AddLine(p0, ImVec2(p0.x, p0.y + cellH), divider, 1.5f);
            }
        }

        draw->AddRect(origin, ImVec2(origin.x + avail.x, origin.y + avail.y),
                      ImGui::GetColorU32(kBorder));

        // --- Hover ------------------------------------------------------------
        if (hovered != UINT32_MAX) {
            const core::DensityArenaSlot& s = dv.slots[hovered];
            const uint32_t col = hovered % columns, row = hovered / columns;
            const ImVec2 p0(origin.x + col * cellW, origin.y + row * cellH);
            draw->AddRect(p0, ImVec2(p0.x + cellW - pad, p0.y + cellH - pad),
                          ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 0.95f)), 0.0f, 0, 2.0f);

            ImGui::BeginTooltip();
            ImGui::Text("LOD%u slot", static_cast<uint32_t>(s.lod));
            if (s.kind == core::DensitySlotKind::Free) {
                ImGui::TextDisabled("Free -- on the free list, next acquire may take it");
            } else {
                ImGui::Separator();
                // ⚠️ THE UNIT DEPENDS ON THE CASCADE. A coarse slot holds a
                // GROUP indexed in that cascade's own table; calling it a chunk
                // would put the reader somewhere else in the world.
                if (s.lod == 0) {
                    ImGui::Text("Chunk (%u, %u, %u)", s.cx, s.cy, s.cz);
                } else {
                    ImGui::Text("Group (%u, %u, %u) of the LOD%u grid",
                                s.cx, s.cy, s.cz, static_cast<uint32_t>(s.lod));
                }
                ImGui::TextDisabled("index #%u", s.macroIdx);
                ImGui::Separator();

                switch (s.kind) {
                    case core::DensitySlotKind::Resident:
                        ImGui::TextUnformatted("Resident -- somebody asked for this page");
                        break;
                    case core::DensitySlotKind::GhostNeighbour:
                        ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                                           "Ghost neighbour -- held only so a neighbour's");
                        ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f),
                                           "mesh can read across it. Not queued for meshing.");
                        break;
                    case core::DensitySlotKind::Encoding:
                        ImGui::TextUnformatted("Encoding -- an encode is reading this page");
                        break;
                    case core::DensitySlotKind::Free:
                        break;
                }

                ImGui::Text("Pins %u | %s | %s", s.pins,
                            s.dirty  ? "dirty" : "clean",
                            s.edited ? "edited" : "procedural");
                ImGui::Text("Last used %llu tick(s) ago", (unsigned long long)s.age);
                if (s.locked) {
                    ImGui::TextDisabled("Working-set locked: on screen too recently to evict.");
                }
                if (s.dirty && s.edited) {
                    ImGui::TextDisabled("Holds the only copy of user density -- never evicted");
                    ImGui::TextDisabled("until its encode has completed.");
                }
            }
            ImGui::EndTooltip();
        }

        // Below the grid, not above it: the grid is the picture and the table is
        // the reference for it, so the eye meets them in that order.
        drawDensityCascades(m);

        ImGui::End();
    }

    // The one control that writes to disk. Beside the density counters because
    // that is where somebody stands when the question "why is there a hole when
    // the pool is not full" comes up -- and the answer needs the scout's per-ray
    // records and the PageID readback, neither of which any panel can show whole.
    void EditorUI::drawDiagnosticsDumpButton() {
        if (!context || !context->cmdDumpDebugDiagnostics) return;

        if (ImGui::Button("Dump diagnostics")) {
            densityCache.lastDumpPath = context->cmdDumpDebugDiagnostics();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Writes logs/diagnostics/<timestamp>/ --\n\n"
                              "  density_slots.csv    every slot of every live cascade\n"
                              "  geometry_blocks.csv  what the geometry cache holds\n"
                              "  pageid_requests.csv  the last raster readback, verbatim\n"
                              "  spike_tiles.csv      the scout's per-ray outcomes\n\n"
                              "The last two are the pair that separates a hole nobody asked\n"
                              "for from one that was asked for and never arrived.\n\n"
                              "The scout readback SYNCHRONISES the CUDA context, so this\n"
                              "costs a frame. It is a button and not a per-frame readout for\n"
                              "exactly that reason.");
        }

        if (!densityCache.lastDumpPath.empty()) {
            ImGui::SameLine();
            ImGui::TextDisabled("-> %s", densityCache.lastDumpPath.c_str());
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", densityCache.lastDumpPath.c_str());
            }
        }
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

namespace editor {

// ===========================================================================
// THE VOXELIZE CONFIRMATION
//
// ⚠️ WHAT MAKES THIS A MODAL RATHER THAN A MENU ITEM. Voxelizing is:
//
//   * the largest single memory commitment the user can make -- the bytes are
//     the ONLY copy of the layer, so they are held for the session and cannot be
//     dropped to make room (bitstreamArena.h);
//   * irreversible by re-authoring, because density -> AST is not invertible;
//   * measured in seconds rather than in a frame.
//
// The old "Freeze to Static Layer..." item was left disabled for shifts with a
// TODO saying exactly this: the dialog is what the design specifies must be in
// front of the user BEFORE anything runs. The number changed -- compressed host
// RAM rather than a per-layer VRAM pool -- and the requirement did not.
// ===========================================================================
void EditorUI::drawVoxelizeConfirm() {
    static constexpr const char* kTitle = "Voxelize Procedural Layer";

    if (voxelizePrompt.open) {
        ImGui::OpenPopup(kTitle);
        voxelizePrompt.open = false;
    }

    // Centred, because it is a decision rather than a panel and it must not open
    // under the cursor where a stray click would take it.
    const ImVec2 centre = ImGui::GetMainViewport()->GetCenter();
    ImGui::SetNextWindowPos(centre, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));

    if (!ImGui::BeginPopupModal(kTitle, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;

    ImGui::TextUnformatted("Convert this layer from live CSG maths into explicit voxel density.");
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    ImGui::Text("Pages to migrate:  %llu", (unsigned long long)voxelizePrompt.pages);
    ImGui::Text("Estimated L2 RAM:  %.1f MiB",
                voxelizePrompt.bytes / (1024.0 * 1024.0));

    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("An ESTIMATE, from a measured 1,970 bytes per chunk of real "
                          "terrain. A layer over mostly-empty space costs far less "
                          "(air compresses to about 113 bytes); one over solid rock "
                          "somewhat more. The engine cannot know until it has encoded it.");
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    ImGui::TextColored(ImVec4(1.0f, 0.78f, 0.32f, 1.0f), "This cannot be undone by re-authoring.");
    ImGui::TextWrapped(
        "The layer's primitives are destroyed once every page has migrated, and "
        "density cannot be turned back into an expression. Ctrl+Z restores them. "
        "The migration runs over several seconds while the editor keeps drawing. "
        "The picture does not change while it does: the density being written is "
        "exactly what the CSG was already producing.");

    ImGui::Spacing();

    if (ImGui::Button("Voxelize", ImVec2(120, 0))) {
        voxelizeConfirmed = voxelizePrompt.layer;
        voxelizePrompt = VoxelizePrompt{};
        ImGui::CloseCurrentPopup();
    }
    ImGui::SetItemDefaultFocus();
    ImGui::SameLine();
    if (ImGui::Button("Cancel", ImVec2(120, 0))) {
        voxelizePrompt = VoxelizePrompt{};
        ImGui::CloseCurrentPopup();
    }

    ImGui::EndPopup();
}

} // namespace editor
