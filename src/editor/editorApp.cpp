#include "scene/uuid.h"   // core::makeUUID for the baked layer entity
#include "editor/editorApp.h"

#include "core/debugRegistry.h"
#include "core/debugVariable.h"
#include "core/logger.h"
#include "scene/sceneSerializer.h"

#include <imgui.h>
#include <windows.h>

#include <filesystem>

namespace {

    /// The first procedural layer in the scene, by uuid, or 0.
    ///
    /// For `--voxelize-layer` with no argument -- a smoke test wants "whatever
    /// this scene has" rather than a uuid somebody has to look up and that
    /// changes with the fixture.
    uint64_t firstProceduralLayer(const entt::registry& registry) {
        uint64_t best = 0;
        const auto view = registry.view<const core::ProceduralLayerComponent,
                                        const core::UUIDComponent>();
        for (const entt::entity entity : view) {
            const uint64_t uuid = view.get<const core::UUIDComponent>(entity).value;

            // The LOWEST uuid rather than the first entity entt hands back:
            // entt's iteration order changes when a component is added or a pool
            // is compacted, so "the first layer" has to be a property of the
            // scene if two runs of the same fixture are to bake the same thing.
            if (uuid != 0 && (best == 0 || uuid < best)) best = uuid;
        }
        return best;
    }

    // ==========================================================================
    // CONTENT ROOT
    //
    // The directory that holds assets/. It is found by walking up from the
    // executable rather than being configured, because the same binary has to
    // work from two very different layouts: the build tree puts EditorApp under
    // out/build/<preset>/src/editor while the content sits three levels up
    // beside DX12App, and a deployed copy would have them side by side.
    //
    // The working directory is then set to it, which is what makes
    // "file://assets/x.gltf" resolve -- AssetManager treats a file:// URI as a
    // path relative to the process's current directory. Keeping the URIs
    // relative is the point: they are written into .scene files, and an absolute
    // path would make a scene unopenable on any other machine.
    //
    // Nothing else in the editor depends on the working directory. The log file
    // is opened before this runs, and shaders are found through
    // getAssetFullPath(), which is relative to the executable.
    // ==========================================================================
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
}

namespace editor {

    EditorApp::EditorApp() : mainWindow(1600, 900) {}

    EditorApp::~EditorApp() {
        setCursorConfined(false);

        // Before the renderer: shutdown() writes nothing to the GPU, but it does
        // touch the scene, and the scene's entities reference resources the
        // renderer is about to free.
        physicsRuntime.shutdown();

        // Before the renderer: the heightmap it imported into CUDA is a view onto
        // a DX12 texture the AssetManager owns, and the AssetManager belongs to
        // the renderer. Releasing the texture first would leave CUDA holding a
        // mapping of freed memory for as long as the context lives.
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
        context.assets = renderer.getAssets();

        // ----------------------------------------------------------------------
        // VOXEL BRING-UP, IN THREE STEPS THAT MUST STAY IN THIS ORDER
        //
        // The same sequence core::Engine uses. IndirectVoxelPass captures the
        // VoxelRenderManager pointer when the pipeline is built, and the shared
        // buffers behind it are created afterwards -- so the pipeline has to be
        // built between the compute half and the DX12 half, not before either.
        //
        // A false return from any of these is not a failure: the editor is fully
        // usable without a voxel world, the pass disables itself on a null
        // manager, and EditorVoxelWorld has already logged what was missing.
        // ----------------------------------------------------------------------
        voxelWorld.initializeCompute(&context, renderer.getAssets());

        renderer.initializePipelines(renderer.getAssets(), voxelWorld.voxelRenderer());

        voxelWorld.initializeRenderer(renderer.getDevice(),
                                      renderer.getRtManager(),
                                      renderer.getDevice()->getSimFenceHandle());

        scene.initialize(renderer.getAssets(), renderer.getMaterials());
        undoHistory.initialize(&scene);

        // The sculpt layer lives in VRAM, not in the registry, so it has to be
        // folded into the context just before the scene is serialised. EditorUI
        // triggers the save and owns neither subsystem; this is the only place
        // that has both.
        scene.setPreSaveHook([this](entt::registry& registry) {
            voxelWorld.captureSculptInto(registry);
        });

        // ── AND THE SIDECARS, EITHER SIDE OF THE DOCUMENT ────────────────────
        //
        // A voxelized layer's density is not in the .scene and cannot be: it is
        // hundreds of megabytes of compressed sectors, and the serialiser sits
        // below the compute layer and may not name a VoxelLayer. So it is written
        // beside the scene and read back beside it -- see
        // EditorVoxelWorld::saveVoxelLayers(). Installed here for the reason the
        // hook above is: EditorUI triggers the save and owns neither world.
        scene.setPostSaveHook([this](entt::registry& registry, const std::string& path) {
            voxelWorld.saveVoxelLayers(registry, path);
        });

        scene.setPostLoadHook([this](entt::registry& registry, const std::string& path) {
            voxelWorld.loadVoxelLayers(registry, path);
        });

        // ----------------------------------------------------------------------
        // WORLD-LEVEL VOXEL COMMANDS
        //
        // Published here rather than inside EditorVoxelWorld::initializeCompute()
        // alongside the modifier hooks, because both of these need the open
        // DOCUMENT as well as the world: the wipe re-dispatches the scene's
        // components into the emptied result, and applying settings has to write
        // them back so a save records what the user actually built.
        //
        // The scene outlives the context here (both are members of this type, and
        // `scene` is declared first), so capturing it by pointer is safe for as
        // long as anything can call these.
        // ----------------------------------------------------------------------
        if (voxelWorld.isAvailable()) {
            context.cmdClearVoxelWorld = [this]() {
                voxelWorld.clearVoxelWorld(scene.registry());
            };

            context.cmdApplyVoxelSettings = [this](const core::GlobalVoxelSettings& settings) {
                voxelWorld.applyWorldSettings(settings);

                // Written back into the document, not just into the world.
                // Applying a grid the scene does not record is a change that
                // silently reverts the next time the file is opened.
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

        // A failure here is not fatal: everything except Play still works, and
        // EditorPhysics has already logged why. enterPlayMode() checks again and
        // refuses rather than half-entering the mode.
        if (physicsRuntime.initialize()) {
            context.physics = &physicsRuntime.physicsEngine();
        }

        // A startup scene that cannot be opened is reported and then ignored: an
        // editor that refuses to launch over a bad --scene leaves the user with
        // no way to open a good one.
        if (!runOptions.startupScene.empty() && !scene.loadFromFile(runOptions.startupScene)) {
            LOG_ERROR("[Editor] Could not open the startup scene '{}'.", runOptions.startupScene);
        }

        // AFTER the startup scene, deliberately. The render mode is authored
        // state now, so a loaded scene carries its own -- and a command-line
        // override that the file silently undid would be a flag that works only
        // when you do not pass --scene. The reconciliation in the run loop picks
        // this up and pushes it into the render manager before the first
        // extraction, so no frame is spent building the other representation.
        if (runOptions.smoothVoxels) {
            core::GlobalVoxelSettings startup = core::SceneSerializer::voxelSettingsOf(scene.registry());
            startup.renderMode = core::VoxelRenderMode::SmoothMesh;
            core::SceneSerializer::setVoxelSettings(scene.registry(), startup);
            LOG_INFO("[Editor] Voxel representation: smooth mesh (--voxel-smooth).");
        }

        // Deferred to the first frame rather than run here: the scene's meshes
        // are still streaming, and beginPlay() fits every auto-sized collider to
        // the mesh AABB. Entering now would size them all off the fallback unit
        // box. See the run loop.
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
    // ==========================================================================
    // ASSET REQUESTS
    //
    // The Content Browser never touches the scene itself; it records what the
    // user asked for and this drains it. That keeps the panel free of any
    // knowledge of entities, and puts placement policy -- where a double-clicked
    // asset lands -- in one place.
    // ==========================================================================
    void EditorApp::processAssetRequests() {
        // Placed at the camera's pivot rather than at the world origin, so a new
        // entity lands on screen wherever the user has navigated to. The pivot is
        // exactly the point they are looking at.
        const DirectX::XMFLOAT3 position = camera.getPivot();

        std::string droppedUri;
        if (editorUI.viewportControls().consumeAssetDrop(droppedUri)) {
            const std::string name = std::filesystem::path(droppedUri).stem().string();
            const entt::entity placed = scene.instantiateMesh(droppedUri, name, position);
            scene.select(placed);

            // Recorded after the entity exists: the record is a serialisation of
            // it. Every path that creates an entity records one, which is what
            // makes Ctrl+Z after a misplaced drop mean what the user expects.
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

    // ==========================================================================
    // THE SCULPT BRUSH
    //
    // The panel reported a point on the image; this turns it into a world ray
    // and lets the canvas find the ground under it.
    //
    // WHY THE UNPROJECTION IS HERE. The Viewport panel knows the image rect and
    // the brush settings; EditorApp knows the camera. Splitting it this way is
    // what keeps a UI panel from having to include the camera, the voxel world
    // and CUDA in order to let someone paint a hill -- and it is the same split
    // the asset drop above uses, for the same reason.
    // ==========================================================================
    void EditorApp::processSculptInput() {
        // Republished every frame: a world can gain or lose its canvas at any
        // time (a grid change tears it down and rebuilds it), and a tool button
        // that latched its enabled state at boot would be wrong ever after.
        editorUI.viewportControls().setSculptAvailable(voxelWorld.canSculpt());

        SculptDabRequest dab;
        if (!editorUI.viewportControls().consumeSculptDab(dab)) return;

        const DirectX::XMMATRIX view = camera.getViewMatrix();
        const DirectX::XMMATRIX proj = camera.getProjectionMatrix();

        DirectX::XMVECTOR determinant{};
        const DirectX::XMMATRIX invViewProj =
            DirectX::XMMatrixInverse(&determinant, DirectX::XMMatrixMultiply(view, proj));

        // A camera with a degenerate projection -- a zero-sized viewport, most
        // likely -- has no ray to offer. Silently, because this runs per dab and
        // the condition resolves itself the moment the panel has a size.
        if (DirectX::XMVectorGetX(DirectX::XMVectorAbs(determinant)) < 1e-12f) return;

        // z = 0 is the near plane and z = 1 the far one: D3D's NDC depth range,
        // not OpenGL's [-1, 1]. Using -1 here would put the near point behind
        // the camera and flip the ray on a reversed-Z projection.
        const DirectX::XMVECTOR nearPoint = DirectX::XMVector3TransformCoord(
            DirectX::XMVectorSet(dab.ndcX, dab.ndcY, 0.0f, 1.0f), invViewProj);
        const DirectX::XMVECTOR farPoint = DirectX::XMVector3TransformCoord(
            DirectX::XMVectorSet(dab.ndcX, dab.ndcY, 1.0f, 1.0f), invViewProj);

        DirectX::XMFLOAT3 origin{};
        DirectX::XMFLOAT3 direction{};
        DirectX::XMStoreFloat3(&origin, nearPoint);
        DirectX::XMStoreFloat3(&direction, DirectX::XMVectorSubtract(farPoint, nearPoint));

        // Normalisation is TerrainCanvas::raycast()'s job -- it needs a unit
        // direction to march in metres, and doing it there rather than here
        // means every future caller gets it right by default.
        voxelWorld.sculptAlongRay(origin, direction, dab.radius, dab.strength);
    }

    // ==========================================================================
    // KEYBOARD, THE OTHER HALF
    //
    // EditorUI polls the table and acts on what it owns -- the file dialogs, the
    // manipulator modes, the transport. What it deliberately leaves latched is
    // everything that needs the document, the history or the camera, because
    // none of the three belongs to a UI layer. This drains those, in the same
    // frame the key was pressed.
    //
    // It runs after editorUI.render() has returned, which is what makes
    // destroying an entity here safe: every ImGui window that could have named
    // it has already been submitted and closed.
    // ==========================================================================
    void EditorApp::processEditorActions() {
        EditorShortcuts& keys = editorUI.shortcuts();

        // History first. A Ctrl+Z that arrives in the same frame as a Delete is
        // not a combination anyone can produce deliberately, but the order still
        // has to be fixed, and undoing before editing is the one that cannot
        // leave a half-applied pair on the stack.
        if (keys.consume(EditorAction::Undo)) undoHistory.undo();
        if (keys.consume(EditorAction::Redo)) undoHistory.redo();

        if (keys.consume(EditorAction::DuplicateSelection) && scene.hasSelection()) {
            editorUI.hierarchy().duplicateWithUndo(scene.selection());
        }

        if (keys.consume(EditorAction::DeleteSelection) && scene.hasSelection()) {
            // Through the panel rather than through EditorScene directly: the
            // panel is where "record, then destroy" is stated, and a second
            // spelling of it here is a second one to get wrong.
            editorUI.hierarchy().destroyWithUndo(scene.selection());
            scene.clearSelection();
        }

        if (keys.consume(EditorAction::ClearSelection)) {
            scene.clearSelection();
        }

        // "Frame the selection" reaches here two ways -- the F key and the
        // outliner's context menu -- and both mean the same thing. The camera is
        // owned here, so this is where either of them is performed.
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
    // The one exception is a navigation drag already in progress. Once it starts
    // inside the Viewport the pointer is confined to the window and the scene
    // keeps input until the button is released -- otherwise a fast orbit that
    // crosses a panel edge would stall mid-motion.
    // ==========================================================================
    void EditorApp::routeInput() {
        const ImGuiIO& io = ImGui::GetIO();
        const ViewportState& viewport = editorUI.viewport();

        sceneInputActive = (viewport.hovered || cameraDrag != CameraDrag::None) && !io.WantTextInput;

        context.input = sceneInputActive ? &inputManager : nullptr;
        setCursorConfined(cameraDrag != CameraDrag::None);
    }

    // ==========================================================================
    // CAMERA -- fly bindings (Unity / Unreal)
    //
    //   RMB drag          look: turn yaw and pitch in place
    //   RMB + W/A/S/D     fly along the view's forward and right axes
    //   RMB + E/Q         gain and lose altitude, along world up
    //   RMB + Shift       speed boost while held
    //   Wheel             fly speed, multiplicative
    //   MMB drag          pan across the view plane
    //
    // WASD is gated on the right button rather than being live whenever the
    // viewport has focus, and that gate is the whole reason the scheme composes
    // with the rest of the editor: W, E and R are also the gizmo mode shortcuts,
    // and the outliner wants Delete and F. Holding a button to fly is what makes
    // "is this a camera key or a UI key" answerable without a modal state anyone
    // has to track.
    //
    // Every one of these reads from ImGui rather than from InputManager, and that
    // is a deliberate narrowing rather than a shortcut. The engine's input layer
    // tracks one mouse button and no wheel, so it cannot express these gestures
    // at all -- and it is shared with the game, where adding editor-only chords
    // would be a layering violation. ImGui's Win32 backend already accumulates
    // every button, the wheel and the modifier state correctly, and it is the
    // only layer that knows whether a widget has claimed the pointer.
    //
    // A gesture may only *begin* over the rendered image, which is what stops a
    // drag on a dock splitter that happens to pass over the viewport from
    // turning the camera. Once begun it runs to button-release wherever the
    // cursor goes.
    // ==========================================================================
    void EditorApp::updateCamera() {
        const ImGuiIO& io = ImGui::GetIO();
        const ViewportState& viewport = editorUI.viewport();

        camera.setViewportSize(viewport.width, viewport.height);

        // --- end an in-flight gesture ----------------------------------------
        if ((cameraDrag == CameraDrag::Look && !ImGui::IsMouseDown(ImGuiMouseButton_Right)) ||
            (cameraDrag == CameraDrag::Pan  && !ImGui::IsMouseDown(ImGuiMouseButton_Middle))) {
            cameraDrag = CameraDrag::None;
        }

        // --- begin a gesture --------------------------------------------------
        // Not while a gizmo handle has the pointer: ImGuizmo grabs on the left
        // button, so a right-drag cannot steal an active manipulation, but
        // starting to fly while a handle is held would leave the drag resolving
        // against a camera that is no longer where it started.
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

        // The wheel needs no gesture state -- it is instantaneous -- but it still
        // has to be over the image, so scrolling a docked list never touches the
        // camera. The resulting speed is shown in the viewport overlay, because a
        // setting the wheel changes silently is one nobody discovers.
        if (viewport.hovered && io.MouseWheel != 0.0f) {
            camera.adjustSpeed(io.MouseWheel);
        }
        editorUI.viewportControls().setFlySpeed(camera.getFlySpeed());

        renderer.setCamera(camera.getViewMatrix(), camera.getProjectionMatrix());
        renderer.setGridSettings(editorUI.gridSettings());

        // The Viewport panel owns the selector; the renderer owns the graph.
        // Republished every frame alongside the camera and the grid, so the mode
        // the user picked this frame is the one the next frame is built with.
        renderer.setViewMode(editorUI.viewportControls().renderMode());
    }

    // ==========================================================================
    // PLAY MODE
    //
    // The whole of the EDIT/PLAY distinction, in one place:
    //
    //   * Entering serialises the scene to memory and builds a Jolt body for
    //     every RigidBodyComponent.
    //   * Leaving destroys every body and restores that snapshot, so a session
    //     cannot leave a mark on the document.
    //   * Physics is stepped only while playing -- not stepped with dt = 0.
    //     A zero step is not a pause: Jolt still runs contact resolution and
    //     puts bodies to sleep, and an editor sitting in EDIT should be doing
    //     none of that.
    // ==========================================================================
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

        // Outside the guard: this reports what actually happened, never what was
        // asked for -- a Play that could not start must leave the button alone --
        // and the UI needs it in both configurations. It is what makes the File
        // menu refuse to save a scene that physics is currently moving, which is
        // just as true of a runtime build as of an authoring one.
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
        // Snapshot first. If body construction throws or the scene is malformed,
        // there is still something to restore. Skipped without the editor, where
        // nothing can ever ask for the authored state back -- taking one would be
        // a JSON serialisation of the whole scene at startup for no reader.
        scene.captureSnapshot();
#endif

        physicsRuntime.beginPlay(scene);

        // Selection is kept: watching the object you were just editing is the
        // point. The gizmo is what stands down, and EditorUI does that from the
        // mode alone.
        mode = EditorMode::Play;
    }

#ifdef ENGINE_EDITOR
    void EditorApp::leavePlayMode() {
        physicsRuntime.endPlay();

        // Restores the pre-Play scene *and* the selection, which is re-found by
        // UUID -- the registry was rebuilt, so the handle held before Play now
        // names a different entity. See EditorScene::restoreSnapshot().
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

        /// --voxelize-layer fires ONCE. A latch and not an "is it running" test,
        /// because the bake takes seconds and a not-yet-started worker looks
        /// exactly like a finished one for the frame in between.
        bool voxelizeRequested = false;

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

            // The UI is submitted with the camera the *previous* render used --
            // which is the camera the image it is drawing over was rendered with.
            // Handing it this frame's freshly-updated matrices instead would put
            // the gizmo one frame ahead of the pixels underneath it, and it would
            // visibly swim during an orbit.
            editorUI.render(camera.getViewMatrix(), camera.getProjectionMatrix());

#ifdef ENGINE_EDITOR
            processAssetRequests();

            // The brush, on the frame the drag was reported. It writes the
            // canvas and recomposites synchronously, so the viewport drawn next
            // shows the stroke the user is still making -- which is the whole
            // difference between a sculpt tool and a form.
            processSculptInput();

            // After processAssetRequests(), so a Delete pressed on the same
            // frame an asset was dropped acts on the drop rather than on
            // whatever was selected before it. Both run after the UI has been
            // submitted, which is what makes destroying an entity here safe.
            processEditorActions();
#endif

            // After the UI has been submitted, so a Play/Stop press this frame is
            // acted on this frame. ImGui's delta is the editor's clock -- the
            // editor has no simulation loop of its own to take one from.
            updatePlayMode(ImGui::GetIO().DeltaTime);

            // updateCamera() first: it is what starts and ends a navigation
            // gesture, and routeInput() confines the cursor based on whether one
            // is in flight. The other order lags that by a frame.
            updateCamera();
            routeInput();

            // The world the document asks for, before the modifiers that go into
            // it. Reconciled here every frame rather than hooked onto the load
            // and new-scene paths, for the same reason the rocks below are: a
            // load is not the only thing that can change it. An undo, a Play/Stop
            // snapshot restore and the settings panel's Apply all rewrite the
            // authored settings, and a hook on one of them is a hook the other
            // three do not have.
            //
            // Cheap when nothing changed -- it is a struct comparison against
            // what the world is running on, and applyWorldSettings() returns
            // immediately on a match.
            if (voxelWorld.isAvailable()) {
                voxelWorld.applyWorldSettings(
                    core::SceneSerializer::voxelSettingsOf(scene.registry()));
            }

            // After every path that can edit a rock this frame -- the inspector
            // and the gizmo during editorUI.render(), a create or delete during
            // processAssetRequests() -- and before the render that has to show
            // the result. The dispatch inside blocks on the CUDA stream, so by
            // the time this returns the density pool is already correct.
            // ══ "VOXELIZE PROCEDURAL LAYER", DRAINED BEFORE THE VOXEL TICK ═══
            //
            // The outliner only RECORDS the request (see pendingVoxelize): the
            // migration runs against the pagers, which live here, and it spans
            // seconds of ticks rather than a frame.
            //
            // ⚠️ THE ESTIMATE IS COMPUTED AND SHOWN BEFORE ANYTHING RUNS, which
            // is the requirement the old disabled "Freeze" item stated and never
            // got to keep: a voxelized layer's bytes are the ONLY copy of it and
            // are held for the session, so it must never be a surprise.
            // ══ ...OR PRESSED BY THE COMMAND LINE ════════════════════════════
            //
            // Arms the SAME `pendingVoxelize` the outliner's menu item sets, so
            // everything below is the production path with the mouse taken out.
            // See EditorRunOptions::voxelizeOnStartup on why this exists at all:
            // the bake has unit tests, its editor wiring had a human with an eye.
            if (runOptions.voxelizeOnStartup && frameCount >= runOptions.voxelizeAfterFrame
                && !voxelizeRequested) {
                voxelizeRequested = true;

                const uint64_t target = runOptions.voxelizeLayer != 0
                                      ? runOptions.voxelizeLayer
                                      : firstProceduralLayer(scene.registry());
                if (target == 0) {
                    LOG_WARN("[Editor] --voxelize-layer: this scene has no procedural layer to "
                             "bake.");
                } else {
                    LOG_INFO("[Editor] --voxelize-layer: pressing 'Voxelize Procedural Layer' on "
                             "{:016x} at frame {}.", target, frameCount);
                    editorUI.hierarchy().pendingVoxelize = target;
                }
            }

            if (const uint64_t requested = editorUI.hierarchy().pendingVoxelize) {
                editorUI.hierarchy().pendingVoxelize = 0;

                uint64_t pages = 0, bytes = 0;
                if (voxelWorld.estimateVoxelize(scene.registry(), requested, pages, bytes)) {
                    LOG_INFO("[Editor] Voxelize estimate for {:016x}: {} pages, ~{:.1f} MiB.",
                             requested, pages, bytes / (1024.0 * 1024.0));

                    // ⚠️ THE MODAL IS SKIPPED, NOT FAKED. A headless run has
                    // nobody to show it to, and leaving it open would stall the
                    // pass forever behind a click that never comes. The estimate
                    // is still COMPUTED and logged, because the run's whole point
                    // is to exercise that call too.
                    if (runOptions.voxelizeOnStartup) {
                        editorUI.confirmVoxelizeWithoutPrompting(requested);
                    } else {
                        editorUI.openVoxelizeConfirm(requested, pages, bytes);
                    }
                } else {
                    LOG_WARN("[Editor] That layer cannot be voxelized: it has no influence "
                             "inside the world, or this world is not paged.");
                }
            }

            if (const uint64_t confirmed = editorUI.consumeVoxelizeConfirmed()) {
                // The completion callback destroys the primitives, and it is the
                // FIRST instant at which that is safe -- until the last page has
                // migrated the CSG stack is still the fallback for every chunk
                // that has not, and the two produce identical density, which is
                // why nothing flickers while the pass runs.
                //
                // ══ THE BAKED UUID IS MINTED HERE, BEFORE ANYTHING RUNS ═══════
                //
                // The engine's VoxelLayer is keyed by it, and so is the entity the
                // callback creates -- so the two are one object under two views.
                // That is what makes the outliner able to name the layer and, more
                // importantly, what makes Ctrl+Z work: undo destroys the baked
                // entity, EditorVoxelWorld::syncVoxelLayers() sees no entity
                // claiming that uuid, and the engine layer is unregistered.
                //
                // Keying the layer by the SOURCE layer's uuid instead leaves the
                // two unrelated: undo revives the primitives, the layer stays
                // registered because nothing names it, and the region is described
                // twice -- invisible for a Union and destructive for a Subtract.
                const uint64_t bakedUuid = core::makeUUID();

                EditorScene* doc = &scene;
                EditorUndo*  history = &undoHistory;
                voxelWorld.beginVoxelize(scene.registry(), confirmed, bakedUuid,
                    [doc, history](const EditorVoxelWorld::VoxelizeOutcome& outcome) {
                        entt::registry& reg = doc->registry();

                        // ══ THE ENTITY IS CREATED FIRST AND UNCONDITIONALLY ═══
                        //
                        // ⚠️ IT USED TO BE CREATED ONLY IF THE SOURCE COULD BE
                        // FOUND, AND THAT COST THE WHOLE PASS. Any path that
                        // returns from here without emplacing a UUIDComponent
                        // carrying `bakedUuid` leaves an engine layer nothing in
                        // the scene claims -- and EditorVoxelWorld::
                        // syncVoxelLayers() collects exactly that, on the very
                        // next frame, with the layer's footprint repainted back
                        // to whatever the CSG stack says. Seconds of encoding,
                        // gone, and the log line for it reads like a tidy-up.
                        //
                        // So the registration comes first and has no early
                        // return in front of it. Destroying the primitives is
                        // the part that is allowed to find nothing: the user may
                        // have deleted the source layer while the pass ran, and
                        // a baked layer with no ancestor is a perfectly good
                        // layer.
                        const entt::entity baked = reg.create();
                        reg.emplace<core::UUIDComponent>(baked,
                                                         core::UUIDComponent{ outcome.bakedUuid });

                        auto& layerComp = reg.emplace<core::VoxelLayerComponent>(baked);
                        layerComp.source = core::VoxelLayerSource::Frozen;

                        const entt::entity oldEntity = doc->findByUUID(outcome.sourceUuid);

                        const auto* oldName = (oldEntity != entt::null)
                                            ? reg.try_get<core::NameComponent>(oldEntity)
                                            : nullptr;
                        reg.emplace<core::NameComponent>(
                            baked, oldName ? oldName->name + " (Voxelized)"
                                           : std::string("Voxelized Layer"));

                        if (oldEntity == entt::null) {
                            LOG_WARN("[Editor] The layer that was voxelized ({:016x}) is no longer "
                                     "in the scene, so there are no primitives to destroy. The "
                                     "baked layer {:016x} is registered and kept.",
                                     outcome.sourceUuid, outcome.bakedUuid);
                            doc->markDirty();
                            return;
                        }

                        // Recorded as ONE composite, exactly as a Delete is: the
                        // subtree goes together or not at all.
                        history->recordDestroyTree(oldEntity, "Voxelize Procedural Layer");
                        doc->markDirty();
                    });
            }

            voxelWorld.update(scene.registry());

            // ------------------------------------------------------------------
            // VOXEL EXTRACTION
            //
            // Reads the density pool the line above just wrote and fills the
            // buffers IndirectVoxelPass draws from. It has to be here, between
            // the edit and the render, for the same reason the edit is
            // synchronous: a gizmo drag has to show its result on the frame the
            // user is looking at, not on the next one.
            //
            // The fence values alternate with the frame so CUDA and DX12 each
            // wait on the other's previous frame rather than deadlocking on the
            // current one.
            // ------------------------------------------------------------------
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

            // The selection tint is an authoring affordance; a runtime has no
            // selection to show, and leaving the renderer's handle at entt::null
            // is what keeps the tint out of the shipped frame.
#ifdef ENGINE_EDITOR
            renderer.setSelectedEntity(scene.selection());
#endif

            uint32_t viewportWidth  = 0;
            uint32_t viewportHeight = 0;
            const bool viewportResized = editorUI.consumeViewportResize(viewportWidth, viewportHeight);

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
                LOG_INFO("[Editor] Frame limit reached ({}) â€” shutting down.", frameCount);
                break;
            }
        }
    }
}
