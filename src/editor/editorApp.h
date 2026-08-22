#pragma once
#include "core/engineContext.h"
#include "core/renderContracts.h"   // ViewportRenderMode, for the --view-mode switch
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

        // Press "Voxelize Procedural Layer" unattended, exercising the WIRING
        // around the bake -- the estimate, the worker, the collect, the layer's
        // registration and the entity the callback creates. Not a second code
        // path: the production sequence with the mouse taken out. See
        // VoxelizeService.
        //
        // `voxelizeLayer` is the uuid of a procedural layer, or 0 for "the first
        // one in the scene", which is what --voxelize-layer with no argument
        // means.
        bool     voxelizeOnStartup = false;
        uint64_t voxelizeLayer     = 0;

        /// Frames to let the world settle before pressing it. The scene has to
        /// be loaded and the CSG tree built -- pressing on frame 1 voxelizes an
        /// empty registry.
        uint64_t voxelizeAfterFrame = 120;

        /// Initial viewport view mode, so an unattended run can reach a debug
        /// view a human would otherwise have to pick out of a combo. The
        /// Viewport panel owns it from the first frame on; `Count` means "leave
        /// it alone", so the switch's absence is not itself a setting.
        renderer::ViewportRenderMode viewMode = renderer::ViewportRenderMode::Count;

        /// Unattended operation: the camera follows a fixed route instead of the
        /// mouse, and the scene target is pinned to `headlessWidth/Height`
        /// instead of the Viewport panel's content region.
        ///
        /// Both matter for measurement rather than tidiness. Live ImGui state
        /// leaks stray gestures into a run nobody is watching, and a run that
        /// drifted the eye from (0,20,-100) to (-436,180,143) spent most of its
        /// frames off the terrain -- the drop in LOD0 draws that was read as a
        /// cache fault was the camera being somewhere else. And a Viewport that
        /// comes up collapsed gives PageIdFeedback no tiles to sample, so the
        /// visible set the eviction governor ranks against arrives empty.
        ///
        /// Implied by --exit-after-frame, which is the only way a run ends
        /// without a hand on the window.
        bool headless = false;

        /// Pixels the offscreen scene target is pinned to while `headless`.
        /// A fixed size rather than the window's, so the tile count
        /// PageIdFeedback samples is the same on every machine.
        uint32_t headlessWidth  = 1920;
        uint32_t headlessHeight = 1080;

        /// Press "Dump diagnostics" on the last frame, so an unattended run
        /// leaves the same snapshot the button produces. The button is the only
        /// other way to reach it, and a diagnostic nothing automated can take is
        /// one that is never taken on the run that had the fault in it.
        bool dumpDiagnosticsOnExit = false;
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
        void updateCamera(uint64_t frameIndex);

        /// Places the camera on the unattended route for @p frameIndex. Returns
        /// false when there is no route to follow, which is every interactive
        /// run. See kHeadlessRoute in the .cpp.
        bool applyHeadlessCamera(uint64_t frameIndex);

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

        /// Turns the Viewport panel's dab request into a world-space ray and
        /// hands it to the terrain canvas. Lives here rather than in the panel
        /// because the camera that unprojects it is EditorApp's; the unprojection
        /// itself is EditorCamera::screenPointToRay().
        void processSculptInput();

        /// Drains the shortcuts EditorUI latched but does not own: the history,
        /// because it lives here; the selection edits, because they are scene
        /// edits; and framing, because the camera is here. See routeShortcuts()
        /// in editorUI.cpp for the other half of the split.
        void processEditorActions();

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

        // The undo stacks. Owned here rather than by EditorUI because it has to
        // outlive a Play session -- the UI is told the mode, the document and
        // the history are what the mode is about -- and because this is where
        // the document is replaced, which is the one event that invalidates it.
        //
        // Declared after the scene: it holds a raw pointer to it and nothing
        // else, so it must not outlive what it points at.
        EditorUndo undoHistory;

        // Play mode's simulation. Independent of the renderer and the scene's
        // storage, so its order among these members does not matter -- but it
        // must be shut down before the scene it writes transforms into.
        EditorPhysics physicsRuntime;

        // CUDA, the SVO and the rock modifier. After the scene because it reads
        // the registry every frame, and its command hooks are published into
        // `context`, which both outlive it only if it is torn down first --
        // destroy() is called explicitly from the destructor for that reason.
        EditorVoxelWorld voxelWorld;

        // "Voxelize Procedural Layer", from the outliner's request through the
        // estimate, the confirmation and the migration to the baked entity.
        // Declared after everything it is initialized with.
        VoxelizeService voxelizeService;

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
