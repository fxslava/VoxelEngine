#pragma once
#include "core/engineContext.h"
#include "core/window.h"
#include "editor/editorCamera.h"
#include "editor/editorPhysics.h"
#include "editor/editorRenderer.h"
#include "editor/editorScene.h"
#include "editor/editorUI.h"
#include "editor/editorVoxelWorld.h"
#include "input/inputManager.h"

#include <cstdint>
#include <string>

namespace editor {

    // CLI-controlled execution options, mirroring core::EngineRunOptions so the
    // editor can be smoke-tested from CI the same way DX12App is.
    struct EditorRunOptions {
        uint64_t exitAfterFrame = 0;   // 0 = run until the window closes

        // Scene to open at startup. Also what makes the editor testable without
        // a hand on the mouse: --scene with --exit-after-frame exercises load,
        // asset resolution and the draw path in one unattended run.
        std::string startupScene;

        // Enter Play as soon as the startup scene is open, rather than waiting
        // for the toolbar. Extends that same unattended run to cover body
        // construction, the fixed-step loop and the transform write-back.
        bool autoPlay = false;

        // Start with the Marching Cubes surface selected instead of discrete
        // cubes. Only the initial state -- the Viewport Settings panel owns it
        // from the first frame on.
        bool smoothVoxels = false;
    };

    // Which navigation gesture currently owns the pointer. Held as a mode rather
    // than re-tested per frame from the button states, so a drag that wanders out
    // of the Viewport -- across a dock splitter, off the window -- keeps going
    // until the button is actually released.
    enum class CameraDrag {
        None,
        Look,    // RMB -- turn in place, and the gate for WASD/EQ flight
        Pan      // MMB -- slide across the view plane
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
        void setCursorConfined(bool enabled);
        void updateCamera();

        /// Advances the simulation while playing. Under ENGINE_EDITOR it also
        /// performs the EDIT <-> PLAY transition the toolbar asked for; without
        /// it there is no transition to perform, only a simulation to step.
        void updatePlayMode(float deltaTime);

        /// Builds a Jolt body for every RigidBodyComponent and starts
        /// simulating. Present in both configurations -- it is how a runtime
        /// starts too, it just never has a button attached to it.
        void enterPlayMode();

#ifdef ENGINE_EDITOR
        /// Turns UI intent -- a dropped asset, a placement request, "frame the
        /// selection" -- into scene edits. Authoring only: nothing here has a
        /// meaning in a build with no panels to raise the requests.
        void processAssetRequests();

        void leavePlayMode();
#endif

        core::window mainWindow;
        EditorRenderer renderer;
        input::InputManager inputManager;
        core::EngineContext context;
        EditorUI editorUI;
        EditorCamera camera;

        // The open document. Declared after the renderer so it is destroyed
        // first: its entities hold bindless indices into buffers the renderer's
        // AssetManager owns.
        EditorScene scene;

        // Play mode's simulation. Independent of the renderer and the scene's
        // storage, so its order among these members does not matter -- but it
        // must be shut down before the scene it writes transforms into.
        EditorPhysics physicsRuntime;

        // CUDA, the SVO and the rock modifier. After the scene because it reads
        // the registry every frame, and its command hooks are published into
        // `context`, which both outlive it only if it is torn down first --
        // destroy() is called explicitly from the destructor for that reason.
        EditorVoxelWorld voxelWorld;

        // Held as real state in both configurations rather than as a compile-time
        // constant, so the "are we simulating?" test below reads the same either
        // way. Without ENGINE_EDITOR it starts at Edit, flips to Play once the
        // scene has streamed in, and never comes back.
        EditorMode mode = EditorMode::Edit;

        // Entry into Play, held until the startup scene's meshes have arrived.
        // Entering before then would fit every auto-sized collider to the
        // placeholder box. Under ENGINE_EDITOR this is what --play sets; without
        // it, it is set unconditionally, because there is no toolbar to press.
        bool playPending = false;

        // Directory holding assets/, and the process's working directory from
        // initialize() onward. See discoverContentRoot() in the .cpp.
        std::string contentRoot = ".";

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

        // Navigation gesture in flight, and whether the cursor is currently
        // clipped to the window because of it.
        CameraDrag cameraDrag = CameraDrag::None;
        bool cursorConfined = false;
    };
}
