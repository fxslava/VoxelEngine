#pragma once
#include "core/renderContracts.h"

#include <cstdint>
#include <imgui.h>

namespace core { struct EngineContext; }

namespace editor {

    // What the Viewport panel looked like on the frame that just ran. EditorApp
    // reads this to size the scene target and to decide who owns the mouse.
    struct ViewportState {
        uint32_t width  = 0;   // content region in pixels, 0 while collapsed
        uint32_t height = 0;
        bool hovered = false;  // pointer is over the rendered image itself
        bool focused = false;  // panel holds keyboard focus

        bool isVisible() const { return width != 0 && height != 0; }

        float aspectRatio() const {
            return isVisible() ? static_cast<float>(width) / static_cast<float>(height) : 1.0f;
        }
    };

    // ==========================================================================
    // EDITOR UI
    //
    // Owns the whole editor layout: the theme, the full-screen dock host and
    // every panel. Nothing outside this target knows the layout exists -- the
    // engine sees only the small ViewportState struct that comes back out.
    //
    // render() must be called between ImGui::NewFrame() and ImGui::Render().
    // ==========================================================================
    class EditorUI {
    public:
        void initialize(core::EngineContext* ctx);
        void render();

        // Descriptor of the offscreen scene target, handed over each frame.
        // Zero means "nothing to show" and the Viewport draws its placeholder.
        void setSceneTexture(ImTextureID texture) { sceneTexture = texture; }

        const ViewportState& viewport() const { return viewportState; }

        // Authored grid state. The UI owns it; EditorApp republishes it to the
        // renderer each frame, so edits land on the very next frame.
        const renderer::GridSettings& gridSettings() const { return grid; }

        // True exactly once after the Viewport's pixel size changed. The caller
        // is expected to apply it outside the ImGui frame -- the draw data
        // recorded this frame still references the old texture.
        bool consumeViewportResize(uint32_t& outWidth, uint32_t& outHeight);

        bool wantsExit() const { return exitRequested; }

    private:
        void applyTheme();
        void drawDockHost();
        void buildDefaultLayout(ImGuiID dockspaceId, const ImVec2& size);
        void drawMenuBar();
        void drawStatusBar();

        void drawViewport();
        void drawViewportPlaceholder(const ImVec2& topLeft, const ImVec2& size);
        void drawViewportOverlay(const ImVec2& topLeft);

        void drawOutliner();
        void drawDetails();
        void drawContentBrowser();
        void drawConsole();
        void drawStatistics();
        void drawViewportSettings();

        core::EngineContext* context = nullptr;
        renderer::GridSettings grid;

        ViewportState viewportState;
        ImTextureID sceneTexture = 0;
        bool viewportResizePending = false;

        bool showOutliner        = true;
        bool showDetails         = true;
        bool showContentBrowser  = true;
        bool showConsole         = true;
        bool showStatistics      = true;
        bool showViewportSettings = true;
        bool showDemoWindow      = false;

        bool layoutResetRequested = false;
        bool exitRequested        = false;
    };
}
