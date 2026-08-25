#pragma once
#include "core/asyncProgress.h"
#include "core/engineContext.h"
#include "core/renderContracts.h"
#include "core/window.h"
#include "editor/commands/editorUndo.h"
#include "editor/editorCamera.h"
#include "editor/editorPhysics.h"
#include "editor/editorRenderer.h"
#include "editor/editorScene.h"
#include "editor/editorUI.h"
#include "editor/bootTask.h"
#include "editor/editorVoxelWorld.h"
#include "editor/panels/loadingOverlay.h"
#include "editor/traceReplay.h"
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

        // The render list always builds the draw commands. This only picks its mode:
        // Mode B (hold the group) over Mode A (plug the gaps).
        bool renderListModeSet  = false;
        bool renderListSeamless = true;

        // Vista-only mode at startup: PageID feedback off, so the cubic clipmaps are the
        // only thing filling the cache. This is the configuration their seamlessness claim
        // is about, because nothing screen-space can mask a spatial hole.
        bool disableFeedback = false;

        bool traceHoles = false;

        // Record/replay: dump a per-frame geometry trace to this path.
        std::string traceGeometryPath;

        // Play a recorded trace back at startup. It owns the camera, so it wins over the
        // headless route -- which is the only way an unattended run can exercise it.
        std::string replayGeometryPath;
    };

    enum class CameraDrag {
        None,
        Look,
        Pan
    };

    enum class BootStage : uint8_t {
        Critical = 0,
        Async,
        Finalizing,
        Ready,
        Failed,
    };

    class EditorApp {
    public:
        EditorApp();
        ~EditorApp();

        void setRunOptions(const EditorRunOptions& options) { runOptions = options; }

        bool initialize();
        void run();

    private:
        bool initializeCritical();

        void queueBootSteps();

        bool finalizeBoot();

        void tickBoot();

        bool bootBusy() const {
            return bootStage == BootStage::Async || bootStage == BootStage::Finalizing;
        }

        void drawLoadingOverlay();

        void drawBakeOverlay();

        LoadingOverlayState buildLoadingState() const;

        void routeInput();
        void setCursorConfined(bool enabled);
        void updateCamera(uint64_t frameIndex);

        bool applyHeadlessCamera(uint64_t frameIndex);

        // Record and replay are owned by two different things -- the render manager and
        // this class -- so the hooks that join them into one status live here.
        void wireTraceControls();

        // Advances the loaded trace and takes the camera to the frame it lands on.
        // True when the replay owns the pose this frame.
        bool applyTraceReplay();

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

        TraceReplay traceReplay;

        BootTask bootTask;

        core::AsyncProgress bootProgress;

        LoadingOverlay loadingOverlay;

        LoadingOverlay bakeOverlay;

        BootStage bootStage = BootStage::Critical;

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
