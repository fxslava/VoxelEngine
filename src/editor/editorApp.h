#pragma once
#include "core/engineContext.h"
#include "core/renderContracts.h"
#include "core/window.h"
#include "editor/commands/editorUndo.h"
#include "editor/editorCamera.h"
#include "editor/editorPhysics.h"
#include "editor/editorRenderer.h"
#include "editor/editorScene.h"
#include "editor/editorUI.h"
#include "editor/editorVoxelWorld.h"
#include "editor/voxelizeService.h"
#include "input/inputManager.h"

#include <cstdint>
#include <string>

namespace editor {
    struct EditorRunOptions {
        uint64_t exitAfterFrame = 0;

        std::string startupScene;

        bool autoPlay = false;

        bool smoothVoxels = false;

        bool     voxelizeOnStartup = false;
        uint64_t voxelizeLayer     = 0;

        uint64_t voxelizeAfterFrame = 120;

        renderer::ViewportRenderMode viewMode = renderer::ViewportRenderMode::Count;

        bool headless = false;

        uint32_t headlessWidth  = 1920;
        uint32_t headlessHeight = 1080;

        bool dumpDiagnosticsOnExit = false;
    };

    enum class CameraDrag {
        None,
        Look,
        Pan
    };

    class EditorApp {
    public:
        EditorApp();
        ~EditorApp();

        void setRunOptions(const EditorRunOptions& options) { runOptions = options; }

        bool initialize();
        void run();

    private:
        void routeInput();
        void setCursorConfined(bool enabled);
        void updateCamera(uint64_t frameIndex);

        bool applyHeadlessCamera(uint64_t frameIndex);

        void updatePlayMode(float deltaTime);

        void enterPlayMode();

#ifdef ENGINE_EDITOR

        void processAssetRequests();

        void processSculptInput();

        void processEditorActions();

        void leavePlayMode();
#endif

        core::window mainWindow;
        EditorRenderer renderer;
        input::InputManager inputManager;
        core::EngineContext context;
        EditorUI editorUI;
        EditorCamera camera;

        EditorScene scene;

        EditorUndo undoHistory;

        EditorPhysics physicsRuntime;

        EditorVoxelWorld voxelWorld;

        VoxelizeService voxelizeService;

        EditorMode mode = EditorMode::Edit;

        bool playPending = false;

        std::string contentRoot = ".";

        rhi::graphicsSettings settings;
        EditorRunOptions runOptions;

        bool rendererLive = false;

        bool sceneInputActive = false;

        CameraDrag cameraDrag = CameraDrag::None;
        bool cursorConfined = false;
    };
}
