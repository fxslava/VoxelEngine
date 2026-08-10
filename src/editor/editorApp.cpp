#include "editor/editorApp.h"

#include "core/logger.h"

#include <imgui.h>
#include <windows.h>

namespace editor {

    EditorApp::EditorApp() : mainWindow(1600, 900) {}

    EditorApp::~EditorApp() {
        setRelativeLookMode(false);
        if (rendererLive) renderer.destroy();
    }

    bool EditorApp::initialize() {
        if (!mainWindow.initialize("DX12 Voxel Engine - Editor")) {
            LOG_ERROR("[Editor] Failed to create the main window.");
            return false;
        }

        // Escape cancels in a tool; it does not quit one. The game keeps the
        // default, where Escape is the only way out of an exclusive input grab.
        mainWindow.setCloseOnEscape(false);

        inputManager.initialize();
        mainWindow.setInputManager(&inputManager);

        settings.width        = mainWindow.getWidth();
        settings.height       = mainWindow.getHeight();
        // The 3D resolution is the Viewport panel's size, not the window's. This
        // is only the size of the first offscreen target, replaced as soon as the
        // panel has been laid out.
        settings.renderWidth  = 1280;
        settings.renderHeight = 720;
        settings.vsync        = true;
        settings.frameCount   = 2;
        settings.fullscreen   = false;

        renderer.initialize(mainWindow.getHandle(), settings);
        rendererLive = true;

        // core::window drives resize through this hook; EditorRenderer implements
        // core::iRenderer for exactly that reason.
        mainWindow.setRenderer(&renderer);

        context.device = renderer.getDevice();
        context.input  = nullptr;   // published per frame by routeInput()

        editorUI.initialize(&context);

        LOG_INFO("[Editor] EditorApp ready ({}x{}).", settings.width, settings.height);
        return true;
    }

    // ==========================================================================
    // INPUT ROUTING
    //
    // The rule is that the Viewport is the only surface the engine may read input
    // from. It is enforced by what gets published rather than by asking every
    // consumer to check a flag: context.input is the InputManager while the
    // pointer is over the rendered image, and nullptr otherwise, so a camera
    // controller reading the context cannot accidentally consume a drag that
    // belonged to a splitter or a text field.
    //
    // The one exception is a look-drag already in progress. Once the right button
    // goes down inside the Viewport the pointer is confined to the window, and
    // the scene keeps input until the button is released -- otherwise a fast
    // spin that crosses a panel edge would stall mid-motion.
    // ==========================================================================
    void EditorApp::routeInput() {
        const ImGuiIO& io = ImGui::GetIO();
        const ViewportState& viewport = editorUI.viewport();

        const bool dragInProgress = relativeLookActive && inputManager.isRightMouseDown();
        sceneInputActive = (viewport.hovered || dragInProgress) && !io.WantTextInput;

        context.input = sceneInputActive ? &inputManager : nullptr;

        setRelativeLookMode(sceneInputActive && inputManager.isRightMouseDown());

        if (relativeLookActive) {
            // Let ImGui hide the cursor for us. Fighting the Win32 backend over
            // ShowCursor()'s display counter is how that ends up stuck visible.
            ImGui::SetMouseCursor(ImGuiMouseCursor_None);
        }
    }

    // ==========================================================================
    // CAMERA
    //
    // Only ever driven while sceneInputActive is true, which is the whole point
    // of the routing above: dragging a dock splitter that happens to pass over
    // the viewport must not spin the camera.
    //
    // The wheel is read from ImGui rather than from InputManager because the
    // engine's input layer does not handle WM_MOUSEWHEEL, and ImGui's Win32
    // backend already accumulates it correctly.
    // ==========================================================================
    void EditorApp::updateCamera() {
        const ViewportState& viewport = editorUI.viewport();
        camera.setAspectRatio(viewport.aspectRatio());

        if (sceneInputActive) {
            if (inputManager.isRightMouseDown()) {
                camera.orbit(inputManager.getMouseDeltaX(), inputManager.getMouseDeltaY());
            }

            const float wheel = ImGui::GetIO().MouseWheel;
            if (wheel != 0.0f) {
                camera.zoom(wheel);
            }
        }

        renderer.setCamera(camera.getViewMatrix(), camera.getProjectionMatrix());
        renderer.setGridSettings(editorUI.gridSettings());
    }

    void EditorApp::setRelativeLookMode(bool enabled) {
        if (enabled == relativeLookActive) return;
        relativeLookActive = enabled;

        if (!enabled) {
            ClipCursor(nullptr);
            return;
        }

        RECT clientRect = {};
        GetClientRect(mainWindow.getHandle(), &clientRect);
        MapWindowPoints(mainWindow.getHandle(), nullptr, reinterpret_cast<POINT*>(&clientRect), 2);
        ClipCursor(&clientRect);
    }

    // ==========================================================================
    // FRAME
    //
    // Order is load-bearing in two places:
    //
    //   * The Viewport's requested size is collected during editorUI.render() but
    //     applied only after present. The draw list recorded this frame holds the
    //     current target's descriptor, and present() flushes the queue, so
    //     reallocating afterwards is the one point where nothing references it.
    //   * routeInput() runs after the UI has been submitted, because it needs
    //     this frame's hover state, and before ImGui::Render() (inside
    //     renderer.render()), so SetMouseCursor still lands in this frame.
    // ==========================================================================
    void EditorApp::run() {
        uint64_t frameCount = 0;

        while (mainWindow.processMessages()) {
            context.executeCommands();

            if (mainWindow.getIsMinimized() || mainWindow.getIsResizing()) {
                Sleep(10);   // nothing to draw; hand the CPU back to the OS
                continue;
            }

            renderer.beginFrame();

            editorUI.setSceneTexture(renderer.getSceneTextureId());
            editorUI.render();

            routeInput();
            updateCamera();

            uint32_t viewportWidth  = 0;
            uint32_t viewportHeight = 0;
            const bool viewportResized = editorUI.consumeViewportResize(viewportWidth, viewportHeight);

            if (!renderer.render(registry)) {
                LOG_ERROR("[Editor] Present failed{} — shutting down.",
                          renderer.isDeviceLost() ? " (device lost)" : "");
                break;
            }

            if (viewportResized) {
                renderer.resizeSceneTarget(viewportWidth, viewportHeight);
            }

            inputManager.update();

            if (editorUI.wantsExit()) {
                PostQuitMessage(0);
            }

            ++frameCount;
            if (runOptions.exitAfterFrame > 0 && frameCount >= runOptions.exitAfterFrame) {
                LOG_INFO("[Editor] Frame limit reached ({}) — shutting down.", frameCount);
                break;
            }
        }
    }
}
