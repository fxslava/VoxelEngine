#include "editor/editorApp.h"

#include "core/debugRegistry.h"
#include "core/debugVariable.h"
#include "core/logger.h"
#include "scene/sceneSerializer.h"

#include <imgui.h>
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <filesystem>

namespace {

    /// The directory holding assets/, found by walking up from the executable
    /// rather than configured: the build tree puts EditorApp three levels below
    /// the content, a deployed copy has them side by side, and the same binary
    /// must work in both.
    ///
    /// It becomes the process's working directory, which is what makes the
    /// relative "file://assets/x.gltf" URIs written into .scene files resolve.
    /// An absolute path there would make a scene unopenable on another machine.
    std::string discoverContentRoot() {
        wchar_t modulePath[MAX_PATH] = {};
        if (GetModuleFileNameW(nullptr, modulePath, MAX_PATH) == 0) {
            return ".";
        }

        std::error_code error;
        std::filesystem::path directory = std::filesystem::path(modulePath).parent_path();

        // Bounded rather than "until the root": an unbounded walk on a machine
        // with an assets/ folder near the drive root would silently mount it.
        for (int depth = 0; depth < 6; ++depth) {
            if (std::filesystem::is_directory(directory / "assets", error)) {
                return directory.string();
            }

            const std::filesystem::path parent = directory.parent_path();
            if (parent.empty() || parent == directory) break;
            directory = parent;
        }

        return std::filesystem::path(modulePath).parent_path().string();
    }

    // --- The unattended camera route ---
    //
    // Three vantages over Big.scene's 2000 x 300 x 2000 m box, chosen so the run
    // crosses the LOD bands rather than sitting in one: lod0MaxDistance is 256 m
    // and lod1MaxDistance 512 m, and the waypoints sit at roughly 125 m, 580 m
    // and 840 m from the origin.
    //
    // A pose per segment, blended across the boundary, NOT a free flight. The
    // point of the route is that two runs of the same build see the same chunks
    // at the same frames; anything integrated from a delta accumulates float
    // error and stops being comparable.
    struct CameraWaypoint {
        uint64_t          untilFrame;   // last frame this vantage owns
        DirectX::XMFLOAT3 eye;
        float             yaw;          // radians; 0 looks down +Z
        float             pitch;        // radians; positive tips the view down
        float             pivotDistance;
    };

    constexpr CameraWaypoint kHeadlessRoute[] = {
        { 300, { 0.0f,   30.0f, -120.0f },  0.00f, 0.15f, 130.0f },   // ground detail
        { 600, { 350.0f, 110.0f, -450.0f }, -0.66f, 0.25f, 580.0f },  // mid-range overview
        { 900, { 0.0f,  240.0f, -800.0f },  0.00f, 0.35f, 840.0f },   // high-altitude survey
    };

    /// Frames spent easing from one vantage to the next. Long enough that the
    /// streamer and the mesh cache see a real traversal -- a teleport would ask
    /// for a whole new working set in one tick and measure the fault path
    /// instead of the steady state.
    constexpr uint64_t kWaypointBlendFrames = 60;

    /// Smoothstep, so the transition has no velocity discontinuity at either
    /// end and the eviction ranking does not see a step change in distance.
    float easeInOut(float t) {
        t = std::clamp(t, 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    float lerp(float a, float b, float t) { return a + (b - a) * t; }

    /// Shortest-arc interpolation, so a route that crosses the +/-pi seam turns
    /// the short way instead of spinning through the whole circle.
    float lerpAngle(float a, float b, float t) {
        float delta = b - a;
        while (delta >  DirectX::XM_PI) delta -= DirectX::XM_2PI;
        while (delta < -DirectX::XM_PI) delta += DirectX::XM_2PI;
        return a + delta * t;
    }
}

namespace editor {

    EditorApp::EditorApp() : mainWindow(1600, 900) {}

    EditorApp::~EditorApp() {
        setCursorConfined(false);

        // Both before the renderer: physics touches scene entities that hold
        // renderer-owned resources, and the voxel world holds CUDA views onto
        // DX12 textures the AssetManager owns.
        physicsRuntime.shutdown();
        voxelWorld.destroy();

        if (rendererLive) renderer.destroy();
    }

    bool EditorApp::initialize() {
        contentRoot = discoverContentRoot();

        std::error_code error;
        std::filesystem::current_path(contentRoot, error);
        if (error) {
            LOG_WARN("[Editor] Could not enter the content root '{}' ({}) â€” "
                     "assets will be resolved relative to wherever the process was started.",
                     contentRoot, error.message());
        }
        LOG_INFO("[Editor] Content root: {}", contentRoot);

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
        // Placeholder: the 3D resolution is the Viewport panel's size, applied
        // as soon as the panel has been laid out.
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
        context.assets = renderer.getAssets();

        // Order is load-bearing: IndirectVoxelPass captures the
        // VoxelRenderManager when the pipeline is built, so the pipeline has to
        // be built between the compute half and the DX12 half. A failure is not
        // fatal -- the editor is usable without a voxel world, and the pass
        // disables itself on a null manager.
        voxelWorld.initializeCompute(&context, renderer.getAssets());

        renderer.initializePipelines(renderer.getAssets(), voxelWorld.voxelRenderer());

        voxelWorld.initializeRenderer(renderer.getDevice(),
                                      renderer.getRtManager(),
                                      renderer.getDevice()->getSimFenceHandle());

        scene.initialize(renderer.getAssets(), renderer.getMaterials());
        undoHistory.initialize(&scene);

        // The sculpt layer lives in VRAM rather than in the registry, so it is
        // folded in just before serialisation. Installed here because EditorUI
        // triggers the save and owns neither subsystem.
        scene.setPreSaveHook([this](entt::registry& registry) {
            voxelWorld.captureSculptInto(registry);
        });

        // A voxelized layer's density is a sidecar rather than part of the
        // .scene: it is hundreds of megabytes of compressed sectors, and the
        // serialiser sits below the compute layer and may not name a VoxelLayer.
        // See EditorVoxelWorld::saveVoxelLayers().
        scene.setPostSaveHook([this](entt::registry& registry, const std::string& path) {
            voxelWorld.saveVoxelLayers(registry, path);
        });

        scene.setPostLoadHook([this](entt::registry& registry, const std::string& path) {
            voxelWorld.loadVoxelLayers(registry, path);
        });

        // Published here rather than in EditorVoxelWorld because both commands
        // need the open DOCUMENT as well as the world. The scene outlives the
        // context, so capturing it is safe for as long as these can be called.
        if (voxelWorld.isAvailable()) {
            context.cmdClearVoxelWorld = [this]() {
                voxelWorld.clearVoxelWorld(scene.registry());
            };

            context.cmdApplyVoxelSettings = [this](const core::GlobalVoxelSettings& settings) {
                voxelWorld.applyWorldSettings(settings);

                // Written back into the document too: a grid the scene does not
                // record silently reverts the next time the file is opened.
                core::SceneSerializer::setVoxelSettings(scene.registry(),
                                                        voxelWorld.worldSettings());
                scene.markDirty();
            };

            context.queryVoxelSettings = [this]() { return voxelWorld.worldSettings(); };
            context.queryStreamingStats = [this]() { return voxelWorld.streamingStatus(); };
        }

        editorUI.initialize(&context, &scene, &undoHistory,
                            renderer.getAssets(), renderer.getMaterials(), renderer.getThumbnails(),
                            contentRoot);

        voxelizeService.initialize(&scene, &undoHistory, &voxelWorld, &editorUI,
                             VoxelizeAutoStart{ runOptions.voxelizeOnStartup,
                                                 runOptions.voxelizeLayer,
                                                 runOptions.voxelizeAfterFrame });

        // Not fatal: everything except Play still works, and enterPlayMode()
        // checks again rather than half-entering the mode.
        if (physicsRuntime.initialize()) {
            context.physics = &physicsRuntime.physicsEngine();
        }

        // Reported and then ignored: an editor that refuses to launch over a bad
        // --scene leaves the user with no way to open a good one.
        if (!runOptions.startupScene.empty() && !scene.loadFromFile(runOptions.startupScene)) {
            LOG_ERROR("[Editor] Could not open the startup scene '{}'.", runOptions.startupScene);
        }

        // After the startup scene: the render mode is authored state, so a
        // loaded scene would otherwise silently undo this override.
        if (runOptions.smoothVoxels) {
            core::GlobalVoxelSettings startup = core::SceneSerializer::voxelSettingsOf(scene.registry());
            startup.renderMode = core::VoxelRenderMode::SmoothMesh;
            core::SceneSerializer::setVoxelSettings(scene.registry(), startup);
            LOG_INFO("[Editor] Voxel representation: smooth mesh (--voxel-smooth).");
        }

        // The viewport panel owns the mode from the first frame; this only seeds
        // it. Count is the "not asked for" value -- see EditorRunOptions.
        if (runOptions.viewMode != renderer::ViewportRenderMode::Count) {
            editorUI.viewportControls().setRenderMode(runOptions.viewMode);
            LOG_INFO("[Editor] Viewport mode: {} (--view-mode).",
                     renderer::kViewportRenderModeNames[static_cast<size_t>(runOptions.viewMode)]);
        }

        // Deferred to the first frame: beginPlay() fits auto-sized colliders to
        // the mesh AABB, and the scene's meshes are still streaming.
#ifdef ENGINE_EDITOR
        playPending = runOptions.autoPlay;
#else
        // No toolbar, no authoring state: a runtime build simulates the scene it
        // was given, so --play is implied rather than offered.
        playPending = true;
#endif

        LOG_INFO("[Editor] EditorApp ready ({}x{}).", settings.width, settings.height);
        return true;
    }

#ifdef ENGINE_EDITOR
    /// Drains the placement requests the Content Browser and the viewport's drop
    /// target record, keeping those panels free of any knowledge of entities and
    /// placement policy in one place.
    void EditorApp::processAssetRequests() {
        // The camera's pivot rather than the world origin: a new entity lands
        // where the user has navigated to.
        const DirectX::XMFLOAT3 position = camera.getPivot();

        std::string droppedUri;
        if (editorUI.viewportControls().consumeAssetDrop(droppedUri)) {
            const std::string name = std::filesystem::path(droppedUri).stem().string();
            const entt::entity placed = scene.instantiateMesh(droppedUri, name, position);
            scene.select(placed);

            // After the entity exists -- the record is a serialisation of it.
            undoHistory.recordCreate(placed, "Drop Asset");
            LOG_INFO("[Editor] Dropped '{}' into the viewport.", name);
        }

        AssetEntry request;
        if (editorUI.contentBrowser().consumeSpawnRequest(request)) {
            const entt::entity placed =
                scene.instantiateMesh(request.uri, request.displayName, position);
            scene.select(placed);

            undoHistory.recordCreate(placed, "Place Asset");
            LOG_INFO("[Editor] Placed '{}' at ({:.2f}, {:.2f}, {:.2f}).",
                     request.displayName, position.x, position.y, position.z);
        }
    }

    /// Turns the Viewport panel's dab request into a world-space ray and hands
    /// it to the terrain canvas. The panel knows the image rect and the brush
    /// settings; the camera that unprojects the point is owned here, which is
    /// what keeps a UI panel from having to include the voxel world and CUDA.
    void EditorApp::processSculptInput() {
        // Republished every frame: a grid change tears the canvas down and
        // rebuilds it, so a tool button that latched its state at boot would be
        // wrong ever after.
        editorUI.viewportControls().setSculptAvailable(voxelWorld.canSculpt());

        SculptDabRequest dab;
        if (!editorUI.viewportControls().consumeSculptDab(dab)) return;

        DirectX::XMFLOAT3 origin{};
        DirectX::XMFLOAT3 direction{};
        if (!camera.screenPointToRay(dab.ndcX, dab.ndcY, origin, direction)) return;

        // Normalising is TerrainCanvas::raycast()'s job -- it needs a unit
        // direction to march in metres.
        voxelWorld.sculptAlongRay(origin, direction, dab.radius, dab.strength);
    }

    /// Drains the shortcuts EditorUI latched but does not own -- those needing
    /// the document, the history or the camera. Runs after editorUI.render() has
    /// returned, which is what makes destroying an entity here safe: every
    /// window that could have named it has been submitted and closed.
    void EditorApp::processEditorActions() {
        EditorShortcuts& keys = editorUI.shortcuts();

        // History first: undoing before editing is the order that cannot leave a
        // half-applied pair on the stack.
        if (keys.consume(EditorAction::Undo)) undoHistory.undo();
        if (keys.consume(EditorAction::Redo)) undoHistory.redo();

        if (keys.consume(EditorAction::DuplicateSelection) && scene.hasSelection()) {
            editorUI.hierarchy().duplicateWithUndo(scene.selection());
        }

        if (keys.consume(EditorAction::DeleteSelection) && scene.hasSelection()) {
            // Through the panel: "record, then destroy" is stated there, and a
            // second spelling of it here is a second one to get wrong.
            editorUI.hierarchy().destroyWithUndo(scene.selection());
            scene.clearSelection();
        }

        if (keys.consume(EditorAction::ClearSelection)) {
            scene.clearSelection();
        }

        // Two routes -- the F key and the outliner's context menu -- one action,
        // performed here because the camera is owned here.
        const bool framePressed = keys.consume(EditorAction::FocusSelection);
        const bool frameRequested = editorUI.hierarchy().consumeFocusRequest();

        if ((framePressed || frameRequested) && scene.hasSelection()) {
            DirectX::XMFLOAT3 center{};
            float radius = 1.0f;
            if (scene.boundingSphere(scene.selection(), center, radius)) {
                camera.focusOn(center, radius);
            }
        }
    }
#endif // ENGINE_EDITOR

    /// Publishes the InputManager into the context only while the Viewport owns
    /// the pointer, so an engine-side consumer physically cannot read a drag that
    /// belonged to a splitter or a text field. A navigation drag already in
    /// flight keeps input until the button is released, wherever it wanders.
    void EditorApp::routeInput() {
        const ImGuiIO& io = ImGui::GetIO();
        const ViewportState& viewport = editorUI.viewport();

        sceneInputActive = (viewport.hovered || cameraDrag != CameraDrag::None) && !io.WantTextInput;

        context.input = sceneInputActive ? &inputManager : nullptr;
        setCursorConfined(cameraDrag != CameraDrag::None);
    }

    // Fly bindings (Unity / Unreal):
    //
    //   RMB drag          look: turn yaw and pitch in place
    //   RMB + W/A/S/D     fly along the view's forward and right axes
    //   RMB + E/Q         gain and lose altitude, along world up
    //   RMB + Shift       speed boost while held
    //   Wheel             fly speed, multiplicative
    //   MMB drag          pan across the view plane
    //
    // Flight is gated on the right button so W, E and R stay available as gizmo
    // shortcuts. A gesture may only BEGIN over the rendered image; once begun it
    // runs to button-release wherever the cursor goes.
    //
    // TODO: Refactor into an expanded InputManager. The bindings below read
    // ImGui directly because the engine's input layer tracks one mouse button
    // and no wheel, and so cannot express these gestures at all.
    // Returns false for an interactive run, which is the only caller that has a
    // mouse worth reading.
    bool EditorApp::applyHeadlessCamera(uint64_t frameIndex) {
        if (!runOptions.headless) return false;

        constexpr size_t kCount = sizeof(kHeadlessRoute) / sizeof(kHeadlessRoute[0]);

        size_t segment = kCount - 1;
        for (size_t i = 0; i < kCount; ++i) {
            if (frameIndex <= kHeadlessRoute[i].untilFrame) { segment = i; break; }
        }

        const CameraWaypoint& here = kHeadlessRoute[segment];

        // Hold the vantage, except across the tail of a segment that has a
        // successor -- so each waypoint is observed steadily for most of its
        // frames and the move between them is still travelled rather than cut.
        float blend = 0.0f;
        if (segment + 1 < kCount) {
            const uint64_t blendFrom = (here.untilFrame >= kWaypointBlendFrames)
                                     ? here.untilFrame - kWaypointBlendFrames : 0;
            if (frameIndex > blendFrom) {
                blend = easeInOut(static_cast<float>(frameIndex - blendFrom)
                                / static_cast<float>(kWaypointBlendFrames));
            }
        }

        const CameraWaypoint& next = kHeadlessRoute[std::min(segment + 1, kCount - 1)];

        const DirectX::XMFLOAT3 eye{ lerp(here.eye.x, next.eye.x, blend),
                                     lerp(here.eye.y, next.eye.y, blend),
                                     lerp(here.eye.z, next.eye.z, blend) };

        camera.setPose(eye,
                       lerpAngle(here.yaw,   next.yaw,   blend),
                       lerp(here.pitch,      next.pitch, blend),
                       lerp(here.pivotDistance, next.pivotDistance, blend));
        return true;
    }

    void EditorApp::updateCamera(uint64_t frameIndex) {
        const ImGuiIO& io = ImGui::GetIO();
        const ViewportState& viewport = editorUI.viewport();

        // The pinned target, not the panel's content region: headless renders at
        // a fixed resolution so the projection matches the pixels PageIdFeedback
        // actually samples, whatever the dock layout did.
        if (runOptions.headless) {
            camera.setViewportSize(runOptions.headlessWidth, runOptions.headlessHeight);
        } else {
            camera.setViewportSize(viewport.width, viewport.height);
        }

        // Every gesture below reads live ImGui state. An unattended run has no
        // hand on the mouse but does have button and key state, and acting on it
        // is what flew the camera off the terrain -- so the route is applied and
        // the gestures are not merely ignored but never reached.
        if (applyHeadlessCamera(frameIndex)) {
            cameraDrag = CameraDrag::None;
            editorUI.viewportControls().setFlySpeed(camera.getFlySpeed());
            renderer.setCamera(camera.getViewMatrix(), camera.getProjectionMatrix());
            renderer.setGridSettings(editorUI.gridSettings());
            renderer.setViewMode(editorUI.viewportControls().renderMode());
            return;
        }

        // --- end an in-flight gesture ----------------------------------------
        if ((cameraDrag == CameraDrag::Look && !ImGui::IsMouseDown(ImGuiMouseButton_Right)) ||
            (cameraDrag == CameraDrag::Pan  && !ImGui::IsMouseDown(ImGuiMouseButton_Middle))) {
            cameraDrag = CameraDrag::None;
        }

        // --- begin a gesture --------------------------------------------------
        // Not while a gizmo handle has the pointer: flying mid-manipulation
        // would leave the drag resolving against a camera that has moved.
        if (cameraDrag == CameraDrag::None && viewport.hovered && !viewport.gizmoActive) {
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                cameraDrag = CameraDrag::Look;
            } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Middle)) {
                cameraDrag = CameraDrag::Pan;
            }
        }

        switch (cameraDrag) {
        case CameraDrag::Look: camera.look(io.MouseDelta.x, io.MouseDelta.y); break;
        case CameraDrag::Pan:  camera.pan(io.MouseDelta.x, io.MouseDelta.y);  break;
        case CameraDrag::None: break;
        }

        // --- flight -----------------------------------------------------------
        if (cameraDrag == CameraDrag::Look && !io.WantTextInput) {
            float right = 0.0f;
            float up = 0.0f;
            float forward = 0.0f;

            if (ImGui::IsKeyDown(ImGuiKey_W)) forward += 1.0f;
            if (ImGui::IsKeyDown(ImGuiKey_S)) forward -= 1.0f;
            if (ImGui::IsKeyDown(ImGuiKey_D)) right   += 1.0f;
            if (ImGui::IsKeyDown(ImGuiKey_A)) right   -= 1.0f;
            if (ImGui::IsKeyDown(ImGuiKey_E)) up      += 1.0f;
            if (ImGui::IsKeyDown(ImGuiKey_Q)) up      -= 1.0f;

            camera.fly(right, up, forward, io.DeltaTime, io.KeyShift);
        }

        // Instantaneous, so no gesture state -- but still gated on the image, so
        // scrolling a docked list never touches the camera.
        if (viewport.hovered && io.MouseWheel != 0.0f) {
            camera.adjustSpeed(io.MouseWheel);
        }
        editorUI.viewportControls().setFlySpeed(camera.getFlySpeed());

        renderer.setCamera(camera.getViewMatrix(), camera.getProjectionMatrix());
        renderer.setGridSettings(editorUI.gridSettings());

        // The panel owns the selector, the renderer owns the graph. Republished
        // every frame so this frame's pick builds the next frame.
        renderer.setViewMode(editorUI.viewportControls().renderMode());
    }

    // The EDIT/PLAY distinction, in one place:
    //
    //   * Entering snapshots the scene and builds a Jolt body per RigidBody.
    //   * Leaving destroys every body and restores that snapshot, so a session
    //     cannot leave a mark on the document.
    //   * Physics is stepped only while playing. A dt = 0 step is not a pause --
    //     Jolt still resolves contacts and puts bodies to sleep.
    void EditorApp::updatePlayMode(float deltaTime) {
#ifdef ENGINE_EDITOR
        if (editorUI.consumeModeToggleRequest()) {
            if (mode == EditorMode::Edit) {
                enterPlayMode();
            } else {
                leavePlayMode();
            }
        }
#endif

        // Outside the guard, and reporting what happened rather than what was
        // asked for: a Play that could not start must leave the button alone.
        // It is also what makes the File menu refuse to save a moving scene.
        editorUI.setMode(mode);

        if (mode == EditorMode::Play) {
            physicsRuntime.step(deltaTime, scene);
        }
    }

    void EditorApp::enterPlayMode() {
        if (!physicsRuntime.isInitialized()) {
            LOG_ERROR("[Editor] Cannot enter Play: the physics engine failed to initialise.");
            return;
        }

#ifdef ENGINE_EDITOR
        // Snapshot first, so a malformed scene still has something to restore.
        // Skipped without the editor: nothing there can ask for the authored
        // state back, so taking one would serialise the scene for no reader.
        scene.captureSnapshot();
#endif

        physicsRuntime.beginPlay(scene);

        // Selection is kept; EditorUI stands the gizmo down from the mode alone.
        mode = EditorMode::Play;
    }

#ifdef ENGINE_EDITOR
    void EditorApp::leavePlayMode() {
        physicsRuntime.endPlay();

        // Restores the scene and the selection, which is re-found by UUID: the
        // registry was rebuilt, so the pre-Play handle names another entity now.
        scene.restoreSnapshot();

        mode = EditorMode::Edit;
        LOG_INFO("[Editor] Stopped â€” scene restored as authored.");
    }
#endif

    void EditorApp::setCursorConfined(bool enabled) {
        if (enabled == cursorConfined) return;
        cursorConfined = enabled;

        if (!enabled) {
            ClipCursor(nullptr);
            return;
        }

        RECT clientRect = {};
        GetClientRect(mainWindow.getHandle(), &clientRect);
        MapWindowPoints(mainWindow.getHandle(), nullptr, reinterpret_cast<POINT*>(&clientRect), 2);
        ClipCursor(&clientRect);
    }

    // Order is load-bearing in two places:
    //
    //   * The Viewport's requested size is collected during editorUI.render()
    //     but applied only after present, which is the one point at which
    //     nothing references the current target's descriptor.
    //   * routeInput() runs after the UI has been submitted (it needs this
    //     frame's hover state) and before ImGui::Render(), so SetMouseCursor
    //     still lands in this frame.
    void EditorApp::run() {
        uint64_t frameCount = 0;

        while (mainWindow.processMessages()) {
            context.executeCommands();

            if (mainWindow.getIsMinimized() || mainWindow.getIsResizing()) {
                Sleep(10);   // nothing to draw; hand the CPU back to the OS
                continue;
            }

            // Assets are published outside the recorded frame on purpose:
            // AssetManager::update() submits copy work and blocks on it, which
            // must not happen between beginFrame() and present.
            renderer.updateAssets();
            scene.resolveAssets();

            if (playPending && !scene.hasPendingAssets()) {
                playPending = false;
                enterPlayMode();
            }

            renderer.beginFrame();

            editorUI.setSceneTexture(renderer.getSceneTextureId());

            // With the PREVIOUS render's camera -- the one the image underneath
            // was drawn with. This frame's matrices would put the gizmo a frame
            // ahead of the pixels, and it would swim during an orbit.
            editorUI.render(camera.getViewMatrix(), camera.getProjectionMatrix());

#ifdef ENGINE_EDITOR
            processAssetRequests();

            // Synchronous, so the viewport drawn next shows the stroke the user
            // is still making.
            processSculptInput();

            // After processAssetRequests(), so a Delete pressed on the frame an
            // asset was dropped acts on the drop.
            processEditorActions();
#endif

            // After the UI has been submitted, so a Play/Stop press is acted on
            // this frame. ImGui's delta is the editor's clock.
            updatePlayMode(ImGui::GetIO().DeltaTime);

            // updateCamera() first: it starts and ends the navigation gesture
            // that routeInput() confines the cursor for.
            updateCamera(frameCount);
            routeInput();

            // Reconciled every frame rather than hooked onto load: an undo, a
            // Play/Stop restore and the settings panel's Apply all rewrite the
            // authored settings. Cheap on a match -- a struct comparison.
            if (voxelWorld.isAvailable()) {
                voxelWorld.applyWorldSettings(
                    core::SceneSerializer::voxelSettingsOf(scene.registry()));
            }

            // After every path that can edit a rock this frame -- the inspector
            // and the gizmo during editorUI.render(), a create or delete during
            // processAssetRequests() -- and before the render that has to show
            // the result. The dispatch inside blocks on the CUDA stream, so by
            // the time this returns the density pool is already correct.
            //
            // The bake service is drained just ahead of it: it advances the
            // "Voxelize Procedural Layer" state machine by one step, and the
            // tick below is what carries a running migration forward.
            voxelizeService.update(frameCount);

            voxelWorld.update(scene.registry());

            // Reads the density pool the line above wrote and fills the buffers
            // IndirectVoxelPass draws from. Between the edit and the render, so
            // a gizmo drag shows its result on the frame the user is looking at.
            //
            // The fence values alternate with the frame so CUDA and DX12 each
            // wait on the other's previous frame rather than the current one.
            const uint64_t waitValue   = frameCount;              // DX12 finished frame N-1
            const uint64_t signalValue = frameCount + 1;          // CUDA finishes frame N

            voxelWorld.extractForCamera(camera.getPosition(), camera.getPivot(),
                                        camera.getFovY(),
                                        renderer.hasSceneTarget() && renderer.getSceneHeight() > 0
                                            ? static_cast<float>(renderer.getSceneWidth())
                                              / static_cast<float>(renderer.getSceneHeight())
                                            : 16.0f / 9.0f,
                                        camera.getNearPlane(), camera.getFarPlane(),
                                        waitValue, signalValue);

            renderer.setSimFenceValues(waitValue, signalValue);

            // Authoring only: leaving the handle at entt::null is what keeps the
            // selection tint out of a shipped frame.
#ifdef ENGINE_EDITOR
            renderer.setSelectedEntity(scene.selection());
#endif

            uint32_t viewportWidth  = 0;
            uint32_t viewportHeight = 0;
            bool viewportResized = editorUI.consumeViewportResize(viewportWidth, viewportHeight);

            // The panel's request is CONSUMED and then overridden, not skipped:
            // leaving it latched would apply a collapsed dock layout's size the
            // moment the run stopped being headless. What the offscreen target
            // must be is the fixed resolution, because it is what the G-buffer
            // PageIdFeedback tiles is allocated at -- a Viewport that came up
            // collapsed reports zero tiles, and the visible set the eviction
            // governor ranks against arrives empty.
            if (runOptions.headless) {
                viewportWidth  = runOptions.headlessWidth;
                viewportHeight = runOptions.headlessHeight;
                viewportResized = renderer.getSceneWidth()  != viewportWidth
                               || renderer.getSceneHeight() != viewportHeight;
            }

            if (!renderer.render(scene.registry())) {
                LOG_ERROR("[Editor] Present failed{} â€” shutting down.",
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
                // Before the break, so the snapshot is of the world the run
                // actually ended on rather than of one already being torn down.
                if (runOptions.dumpDiagnosticsOnExit && context.cmdDumpDebugDiagnostics) {
                    context.cmdDumpDebugDiagnostics();
                }
                LOG_INFO("[Editor] Frame limit reached ({}) â€” shutting down.", frameCount);
                break;
            }
        }
    }
}
