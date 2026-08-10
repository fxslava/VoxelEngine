#pragma once
#include "core/engineContext.h"
#include "core/window.h"
#include "editor/editorCamera.h"
#include "editor/editorRenderer.h"
#include "editor/editorUI.h"
#include "input/inputManager.h"

#include <entt/entt.hpp>
#include <cstdint>
#include <string>

namespace editor {

    // CLI-controlled execution options, mirroring core::EngineRunOptions so the
    // editor can be smoke-tested from CI the same way DX12App is.
    struct EditorRunOptions {
        uint64_t exitAfterFrame = 0;   // 0 = run until the window closes
    };

    // ==========================================================================
    // EDITOR COMPOSITION ROOT
    //
    // The editor's equivalent of core::Engine: it owns the window, the RHI and
    // the EngineContext, and it drives the frame. It is a sibling of core::Engine
    // rather than a wrapper around it, because the two compose the frame
    // differently -- the game presents its scene, the editor presents its UI and
    // hands the scene to a panel.
    //
    // Nothing here leaks upward. No engine target includes an editor header, so
    // the layout, the theme and the input policy below stay a property of this
    // executable.
    // ==========================================================================
    class EditorApp {
    public:
        EditorApp();
        ~EditorApp();

        void setRunOptions(const EditorRunOptions& options) { runOptions = options; }

        bool initialize();
        void run();

    private:
        void routeInput();
        void setRelativeLookMode(bool enabled);
        void updateCamera();

        core::window mainWindow;
        EditorRenderer renderer;
        input::InputManager inputManager;
        core::EngineContext context;
        EditorUI editorUI;
        EditorCamera camera;

        // Empty for now: the editor has no scene yet. It exists so the render
        // path already takes the shape it will keep once one is loaded.
        entt::registry registry;

        rhi::graphicsSettings settings;
        EditorRunOptions runOptions;

        // Gates teardown. initialize() can bail before the device exists, and
        // EditorRenderer::destroy() starts by flushing a queue that would not be
        // there -- the destructor runs either way.
        bool rendererLive = false;

        // True while the Viewport owns the pointer. context.input is published
        // only in that state, so engine-side camera code physically cannot read
        // input meant for a UI panel.
        bool sceneInputActive = false;
        bool relativeLookActive = false;
    };
}
