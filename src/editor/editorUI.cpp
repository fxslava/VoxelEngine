#include "editor/editorUI.h"

#include "core/engineContext.h"
#include "core/logger.h"

#include <imgui_internal.h>   // DockBuilder*: building the default layout in code

#include <windows.h>
#include <cstdio>
#include <string>

namespace {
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

    void EditorUI::initialize(core::EngineContext* ctx) {
        context = ctx;
        installEditorFont();
        applyTheme();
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
    void EditorUI::render() {
        drawDockHost();

        drawViewport();

        if (showOutliner)         drawOutliner();
        if (showDetails)          drawDetails();
        if (showContentBrowser)   drawContentBrowser();
        if (showConsole)          drawConsole();
        if (showStatistics)       drawStatistics();
        if (showViewportSettings) drawViewportSettings();
        if (showDemoWindow)       ImGui::ShowDemoWindow(&showDemoWindow);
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

        const ImGuiID dockspaceId = ImGui::GetID("EditorDockSpace");

        // The status bar is laid out as a sibling of the dock space, so the space
        // has to give back its height *plus* the item spacing between the two.
        // Miss the spacing and the host window overflows by 5 px every frame.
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
        ImGui::DockBuilderDockWindow("Details", rightBottom);
        ImGui::DockBuilderDockWindow("Statistics", rightBottom);
        ImGui::DockBuilderDockWindow("Content Browser", bottom);
        ImGui::DockBuilderDockWindow("Console", bottom);

        ImGui::DockBuilderFinish(dockspaceId);
    }

    void EditorUI::drawMenuBar() {
        if (!ImGui::BeginMenuBar()) return;

        if (ImGui::BeginMenu("File")) {
            ImGui::MenuItem("New Scene",  "Ctrl+N", false, false);
            ImGui::MenuItem("Open Scene", "Ctrl+O", false, false);
            ImGui::MenuItem("Save Scene", "Ctrl+S", false, false);
            ImGui::Separator();
            if (ImGui::MenuItem("Exit", "Alt+F4")) exitRequested = true;
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Edit")) {
            ImGui::MenuItem("Undo", "Ctrl+Z", false, false);
            ImGui::MenuItem("Redo", "Ctrl+Y", false, false);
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

    void EditorUI::drawStatusBar() {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 2.0f));
        ImGui::PushStyleColor(ImGuiCol_ChildBg, kShadow);

        const bool visible = ImGui::BeginChild("##StatusBar",
                                               ImVec2(0.0f, ImGui::GetFrameHeight()),
                                               ImGuiChildFlags_None,
                                               ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::PopStyleVar();

        if (visible) {
            ImGui::TextDisabled("Ready");

            ImGui::SameLine();
            ImGui::TextDisabled("|");

            ImGui::SameLine();
            if (viewportState.isVisible()) {
                ImGui::TextDisabled("Viewport %ux%u (%.2f:1)",
                                    viewportState.width, viewportState.height,
                                    static_cast<double>(viewportState.aspectRatio()));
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

    // ==========================================================================
    // VIEWPORT PANEL
    //
    // The panel is the authority on the 3D resolution: whatever the content
    // region measures this frame is what the offscreen target must become. It
    // reports the change and nothing more -- reallocating a render target in the
    // middle of an ImGui frame would free the descriptor the draw list it just
    // recorded still points at, so EditorApp applies it after present.
    //
    // Zero padding on the window makes the image go edge to edge; the size is
    // floored to whole pixels because a fractional content region would make the
    // target thrash by one pixel as the user drags a splitter.
    // ==========================================================================
    void EditorUI::drawViewport() {
        viewportState.hovered = false;
        viewportState.focused = false;

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        const bool visible = ImGui::Begin("Viewport", nullptr,
                                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::PopStyleVar();

        if (visible) {
            const ImVec2 available = ImGui::GetContentRegionAvail();
            const uint32_t width  = available.x > 1.0f ? static_cast<uint32_t>(available.x) : 0u;
            const uint32_t height = available.y > 1.0f ? static_cast<uint32_t>(available.y) : 0u;

            if (width != viewportState.width || height != viewportState.height) {
                viewportState.width  = width;
                viewportState.height = height;
                viewportResizePending = (width != 0 && height != 0);
            }

            const ImVec2 topLeft = ImGui::GetCursorScreenPos();
            const ImVec2 drawSize(static_cast<float>(width), static_cast<float>(height));

            if (viewportState.isVisible()) {
                if (sceneTexture != 0) {
                    ImGui::Image(sceneTexture, drawSize);
                } else {
                    // Never ImGui::Image() with a null id: the DX12 backend binds
                    // the value straight through as a descriptor table, and a
                    // null table is a GPU fault, not a blank rectangle.
                    drawViewportPlaceholder(topLeft, drawSize);
                    ImGui::Dummy(drawSize);
                }

                viewportState.hovered = ImGui::IsItemHovered();
                drawViewportOverlay(topLeft);
            }

            viewportState.focused = ImGui::IsWindowFocused();
        } else if (viewportState.width != 0 || viewportState.height != 0) {
            // Collapsed or tabbed away: stop claiming a size so the caller does
            // not keep a target alive for a panel nobody can see.
            viewportState.width  = 0;
            viewportState.height = 0;
        }

        ImGui::End();
    }

    void EditorUI::drawViewportPlaceholder(const ImVec2& topLeft, const ImVec2& size) {
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImVec2 bottomRight(topLeft.x + size.x, topLeft.y + size.y);

        drawList->AddRectFilled(topLeft, bottomRight, IM_COL32(20, 22, 26, 255));

        // A faint grid so an unbound viewport still reads as a 3D surface rather
        // than a broken panel.
        constexpr float cell = 32.0f;
        const ImU32 gridColor = IM_COL32(255, 255, 255, 8);
        for (float x = topLeft.x + cell; x < bottomRight.x; x += cell) {
            drawList->AddLine(ImVec2(x, topLeft.y), ImVec2(x, bottomRight.y), gridColor);
        }
        for (float y = topLeft.y + cell; y < bottomRight.y; y += cell) {
            drawList->AddLine(ImVec2(topLeft.x, y), ImVec2(bottomRight.x, y), gridColor);
        }

        const char* label = "No render target bound";
        const ImVec2 labelSize = ImGui::CalcTextSize(label);
        drawList->AddText(ImVec2(topLeft.x + (size.x - labelSize.x) * 0.5f,
                                 topLeft.y + (size.y - labelSize.y) * 0.5f),
                          IM_COL32(110, 116, 124, 255), label);
    }

    void EditorUI::drawViewportOverlay(const ImVec2& topLeft) {
        char line[96] = {};
        std::snprintf(line, sizeof(line), "%ux%u   %.0f FPS",
                      viewportState.width, viewportState.height,
                      static_cast<double>(ImGui::GetIO().Framerate));

        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImVec2 padding(8.0f, 4.0f);
        const ImVec2 textSize = ImGui::CalcTextSize(line);
        const ImVec2 boxMin(topLeft.x + 10.0f, topLeft.y + 10.0f);
        const ImVec2 boxMax(boxMin.x + textSize.x + padding.x * 2.0f,
                            boxMin.y + textSize.y + padding.y * 2.0f);

        drawList->AddRectFilled(boxMin, boxMax, IM_COL32(10, 11, 13, 170), 3.0f);
        drawList->AddText(ImVec2(boxMin.x + padding.x, boxMin.y + padding.y),
                          IM_COL32(190, 196, 204, 255), line);
    }

    bool EditorUI::consumeViewportResize(uint32_t& outWidth, uint32_t& outHeight) {
        if (!viewportResizePending) return false;

        viewportResizePending = false;
        outWidth  = viewportState.width;
        outHeight = viewportState.height;
        return true;
    }

    // ==========================================================================
    // PANELS
    //
    // Shells only. Each one owns its dock slot and its title -- which is what the
    // default layout keys off -- and states plainly what it is waiting to be
    // connected to, rather than showing invented content.
    // ==========================================================================
    void EditorUI::drawOutliner() {
        if (ImGui::Begin("World Outliner", &showOutliner)) {
            ImGui::TextDisabled("No scene loaded.");
            ImGui::Spacing();
            ImGui::TextWrapped("Entities appear here once EditorApp opens a scene "
                               "and its EnTT registry is bound to this panel.");
        }
        ImGui::End();
    }

    void EditorUI::drawDetails() {
        if (ImGui::Begin("Details", &showDetails)) {
            ImGui::TextDisabled("Nothing selected.");
        }
        ImGui::End();
    }

    void EditorUI::drawContentBrowser() {
        if (ImGui::Begin("Content Browser", &showContentBrowser)) {
            ImGui::TextDisabled("Asset database not mounted.");
        }
        ImGui::End();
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
    void EditorUI::drawViewportSettings() {
        if (ImGui::Begin("Viewport Settings", &showViewportSettings)) {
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

    void EditorUI::drawStatistics() {
        if (ImGui::Begin("Statistics", &showStatistics)) {
            const ImGuiIO& io = ImGui::GetIO();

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
                ImGui::Text("%u x %u", viewportState.width, viewportState.height);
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
            ImGui::TextDisabled("Viewport hovered: %s", viewportState.hovered ? "yes" : "no");
            ImGui::TextDisabled("Viewport focused: %s", viewportState.focused ? "yes" : "no");
            ImGui::TextDisabled("ImGui wants mouse: %s", ImGui::GetIO().WantCaptureMouse ? "yes" : "no");
        }
        ImGui::End();
    }
}
