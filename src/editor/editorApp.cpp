#include "editor/editorApp.h"

#include "core/debugRegistry.h"
#include "core/debugVariable.h"
#include "core/frameSync.h"
#include "compute/svo/voxelRenderManager.h"
#include "core/logger.h"
#include "scene/sceneSerializer.h"

#include <imgui.h>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>

namespace {
    std::string discoverContentRoot() {
        wchar_t modulePath[MAX_PATH] = {};
        if (GetModuleFileNameW(nullptr, modulePath, MAX_PATH) == 0) {
            return ".";
        }

        std::error_code error;
        std::filesystem::path directory = std::filesystem::path(modulePath).parent_path();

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

    struct CameraWaypoint {
        uint64_t          untilFrame;
        DirectX::XMFLOAT3 eye;
        float             yaw;
        float             pitch;
        float             pivotDistance;
    };

    constexpr CameraWaypoint kHeadlessRoute[] = {
        { 300, { 0.0f,   30.0f, -120.0f },  0.00f, 0.15f, 130.0f },
        { 600, { 350.0f, 110.0f, -450.0f }, -0.66f, 0.25f, 580.0f },
        { 900, { 0.0f,  240.0f, -800.0f },  0.00f, 0.35f, 840.0f },
    };

    constexpr uint64_t kWaypointBlendFrames = 60;

    constexpr uint32_t kBootAssetWaitTicks = 750;

    constexpr uint64_t kBootFrameCap = 36000;

    float easeInOut(float t) {
        t = std::clamp(t, 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    float lerp(float a, float b, float t) { return a + (b - a) * t; }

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

        physicsRuntime.shutdown();
        voxelWorld.destroy();

        if (rendererLive) renderer.destroy();
    }

    bool EditorApp::initializeCritical() {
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

        mainWindow.setCloseOnEscape(false);

        inputManager.initialize();
        mainWindow.setInputManager(&inputManager);

        settings.width        = mainWindow.getWidth();
        settings.height       = mainWindow.getHeight();

        settings.renderWidth  = 1280;
        settings.renderHeight = 720;
        settings.vsync        = true;
        settings.frameCount   = 2;
        settings.fullscreen   = false;

        renderer.initialize(mainWindow.getHandle(), settings);
        rendererLive = true;

        mainWindow.setRenderer(&renderer);

        context.device = renderer.getDevice();
        context.input  = nullptr;
        context.assets = renderer.getAssets();

        scene.initialize(renderer.getAssets(), renderer.getMaterials());
        undoHistory.initialize(&scene);

        scene.setPreSaveHook([this](entt::registry& registry) {
            voxelWorld.captureSculptInto(registry);
        });

        scene.setPostSaveHook([this](entt::registry& registry, const std::string& path) {
            voxelWorld.saveVoxelLayers(registry, path);
        });

        scene.setPostLoadHook([this](entt::registry& registry, const std::string& path) {
            voxelWorld.loadVoxelLayers(registry, path);
        });

        editorUI.initialize(&context, &scene, &undoHistory,
                            renderer.getAssets(), renderer.getMaterials(), renderer.getThumbnails(),
                            &camera, contentRoot);

        wireTraceControls();

        if (!runOptions.replayGeometryPath.empty()) {
            if (traceReplay.load(runOptions.replayGeometryPath)) {
                if (runOptions.replaySeekSet) {
                    traceReplay.seek(runOptions.replaySeekFrame);
                    traceReplay.setPlaying(false);
                    LOG_INFO("[Editor] Replaying '{}' PARKED on frame {} of {} -- the camera "
                             "holds that vantage while the live world streams in around it.",
                             runOptions.replayGeometryPath, traceReplay.currentFrame(),
                             traceReplay.frameCount());
                } else {
                    traceReplay.setPlaying(true);
                    LOG_INFO("[Editor] Replaying '{}' from startup ({} frames) -- the replay "
                             "owns the camera, so the headless route does not run.",
                             runOptions.replayGeometryPath, traceReplay.frameCount());
                }
            }
        }

        voxelizeService.initialize(&scene, &undoHistory, &voxelWorld, &editorUI,
                             VoxelizeAutoStart{ runOptions.voxelizeOnStartup,
                                                 runOptions.voxelizeLayer,
                                                 runOptions.voxelizeAfterFrame });

        if (runOptions.viewMode != renderer::ViewportRenderMode::Count) {
            editorUI.viewportControls().setRenderMode(runOptions.viewMode);
            LOG_INFO("[Editor] Viewport mode: {} (--view-mode).",
                     renderer::kViewportRenderModeNames[static_cast<size_t>(runOptions.viewMode)]);
        }

        LOG_INFO("[Editor] Window, device and UI are live ({}x{}); the rest of startup runs on "
                 "a worker while this thread keeps presenting.", settings.width, settings.height);
        return true;
    }

    bool EditorApp::initialize() {
        if (!initializeCritical()) return false;

        queueBootSteps();

        bootStage = BootStage::Async;
        if (!bootTask.start(&bootProgress)) {
            LOG_ERROR("[Editor] The startup worker would not start; finishing startup on this "
                      "thread instead.");
            bootStage = BootStage::Finalizing;
        }
        return true;
    }

    void EditorApp::queueBootSteps() {
        bootTask.addStep("Starting the compute device", [this](core::AsyncProgress& progress) {
            progress.setPhaseFraction(0.1f);

            if (!voxelWorld.initializeCompute(&context, renderer.getAssets())) {
                LOG_WARN("[Editor] The voxel world is unavailable; the editor continues without "
                         "it. Meshes, materials and physics are unaffected.");
            }

            progress.setPhaseFraction(1.0f);
            return true;
        });

        bootTask.addStep("Starting physics", [this](core::AsyncProgress& progress) {
            if (physicsRuntime.initialize()) {
                context.physics = &physicsRuntime.physicsEngine();
            }
            progress.setPhaseFraction(1.0f);
            return true;
        });

        bootTask.addStep("Loading the scene", [this](core::AsyncProgress& progress) {
            if (runOptions.startupScene.empty()) {
                progress.setPhaseFraction(1.0f);
                return true;
            }

            progress.setStatus("Loading '" + runOptions.startupScene + "'");
            progress.setPhaseFraction(0.15f);

            if (!scene.loadFromFile(runOptions.startupScene)) {
                LOG_ERROR("[Editor] Could not open the startup scene '{}'.",
                          runOptions.startupScene);
            }

            progress.setPhaseFraction(1.0f);
            return true;
        });

        bootTask.addStep("Streaming assets", [this](core::AsyncProgress& progress) {
            for (uint32_t tick = 0; tick < kBootAssetWaitTicks; ++tick) {
                const core::AssetLoadProgress assets = renderer.getAssets()->loadProgress();
                progress.setPhaseFraction(assets.fraction());

                if (assets.idle()) break;

                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }

            progress.setPhaseFraction(1.0f);
            return true;
        });
    }

    bool EditorApp::finalizeBoot() {
        voxelWorld.bindCudaContextToThisThread();

        renderer.initializePipelines(renderer.getAssets(), voxelWorld.voxelRenderer());

        voxelWorld.initializeRenderer(renderer.getDevice(),
                                      renderer.getRtManager(),
                                      renderer.getDevice()->getSimFenceHandle());

        if (voxelWorld.isAvailable()) {
            context.cmdClearVoxelWorld = [this]() {
                voxelWorld.clearVoxelWorld(scene.registry());
            };

            context.cmdApplyVoxelSettings = [this](const core::GlobalVoxelSettings& settings) {
                voxelWorld.applyWorldSettings(settings);

                core::SceneSerializer::setVoxelSettings(scene.registry(),
                                                        voxelWorld.worldSettings());
                scene.markDirty();
            };

            context.queryVoxelSettings = [this]() { return voxelWorld.worldSettings(); };
            context.queryStreamingStats = [this]() { return voxelWorld.streamingStatus(); };
        }

        // Unconditional. Every option inside is gated on its own, and not all of them come
        // from the command line any more -- record-on-startup is read from the engine
        // config, so a gate built out of runOptions alone never let it run.
        EditorVoxelWorld::StartupRenderOptions render;
        render.renderListModeSet = runOptions.renderListModeSet;
        render.seamless          = runOptions.renderListSeamless;
        render.disableFeedback = runOptions.disableFeedback;
        render.traceHoles      = runOptions.traceHoles;
        render.traceGeometryPath = runOptions.traceGeometryPath;
        voxelWorld.setStartupRenderOptions(render);

        if (runOptions.smoothVoxels) {
            core::GlobalVoxelSettings startup =
                core::SceneSerializer::voxelSettingsOf(scene.registry());
            startup.renderMode = core::VoxelRenderMode::SmoothMesh;
            core::SceneSerializer::setVoxelSettings(scene.registry(), startup);
            LOG_INFO("[Editor] Voxel representation: smooth mesh (--voxel-smooth).");
        }

#ifdef ENGINE_EDITOR
        playPending = runOptions.autoPlay;
#else

        playPending = true;
#endif

        LOG_INFO("[Editor] EditorApp ready ({}x{}).", settings.width, settings.height);
        return true;
    }

    void EditorApp::tickBoot() {
        if (bootStage == BootStage::Async) {
            if (!bootTask.poll()) return;

            if (!bootTask.succeeded()) {
                LOG_ERROR("[Editor] Startup stopped at '{}'. The editor comes up anyway, with "
                          "whatever that step was responsible for missing.",
                          bootTask.failedStep());
            }

            bootStage = BootStage::Finalizing;
            bootProgress.setStatus("Attaching the renderer");
            bootProgress.setFraction(0.97f);
            return;
        }

        if (bootStage == BootStage::Finalizing) {
            const bool ok = finalizeBoot();
            bootStage = ok ? BootStage::Ready : BootStage::Failed;
            bootProgress.finish(ok, ok ? "Ready" : "The renderer could not be attached");
        }
    }

    LoadingOverlayState EditorApp::buildLoadingState() const {
        LoadingOverlayState state;
        state.visible  = true;
        state.title    = "Starting the editor";
        state.fraction = bootProgress.fraction();
        state.status   = bootProgress.status();

        const core::AssetLoadProgress assets =
            const_cast<EditorRenderer&>(renderer).getAssets()->loadProgress();
        if (assets.inFlight > 0) {
            state.detail = std::to_string(assets.inFlight) + " asset(s) still streaming";
        }
        return state;
    }

    void EditorApp::drawLoadingOverlay() {
        loadingOverlay.draw(buildLoadingState());
    }

    void EditorApp::drawBakeOverlay() {
        bakeOverlay.setWindowId("##VoxelizeProgress");

        const core::AsyncProgress& progress = voxelWorld.voxelizeProgress();

        LoadingOverlayState state;
        state.visible       = voxelWorld.voxelizeRunning();
        state.dimBackground = false;
        state.anchor        = LoadingOverlayAnchor::BottomRight;
        state.title         = "Voxelizing layer";
        state.fraction      = progress.fraction();
        state.cancellable   = true;

        if (state.visible) {
            char label[96];
            std::snprintf(label, sizeof(label), "Layer %016llx -- %s",
                          static_cast<unsigned long long>(voxelWorld.voxelizeLayer()),
                          progress.status().c_str());
            state.status = label;
            state.detail = "The editor stays live; the bake runs on its own thread.";
        }

        bakeOverlay.draw(state);

        if (bakeOverlay.consumeCancelRequest()) voxelWorld.cancelVoxelize();
    }

#ifdef ENGINE_EDITOR

    void EditorApp::processAssetRequests() {
        const DirectX::XMFLOAT3 position = camera.getPivot();

        std::string droppedUri;
        if (editorUI.viewportControls().consumeAssetDrop(droppedUri)) {
            const std::string name = std::filesystem::path(droppedUri).stem().string();
            const entt::entity placed = scene.instantiateMesh(droppedUri, name, position);
            scene.select(placed);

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

    void EditorApp::processSculptInput() {
        editorUI.viewportControls().setSculptAvailable(voxelWorld.canSculpt());

        SculptDabRequest dab;
        if (!editorUI.viewportControls().consumeSculptDab(dab)) return;

        DirectX::XMFLOAT3 origin{};
        DirectX::XMFLOAT3 direction{};
        if (!camera.screenPointToRay(dab.ndcX, dab.ndcY, origin, direction)) return;

        voxelWorld.sculptAlongRay(origin, direction, dab.radius, dab.strength);
    }

    void EditorApp::processEditorActions() {
        EditorShortcuts& keys = editorUI.shortcuts();

        if (keys.consume(EditorAction::Undo)) undoHistory.undo();
        if (keys.consume(EditorAction::Redo)) undoHistory.redo();

        if (keys.consume(EditorAction::DuplicateSelection) && scene.hasSelection()) {
            editorUI.hierarchy().duplicateWithUndo(scene.selection());
        }

        if (keys.consume(EditorAction::DeleteSelection) && scene.hasSelection()) {
            editorUI.hierarchy().destroyWithUndo(scene.selection());
            scene.clearSelection();
        }

        if (keys.consume(EditorAction::ClearSelection)) {
            scene.clearSelection();
        }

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
#endif

    void EditorApp::routeInput() {
        const ImGuiIO& io = ImGui::GetIO();
        const ViewportState& viewport = editorUI.viewport();

        sceneInputActive = (viewport.hovered || cameraDrag != CameraDrag::None) && !io.WantTextInput;

        context.input = sceneInputActive ? &inputManager : nullptr;
        setCursorConfined(cameraDrag != CameraDrag::None);
    }

    bool EditorApp::applyHeadlessCamera(uint64_t frameIndex) {
        if (!runOptions.headless) return false;

        constexpr size_t kCount = sizeof(kHeadlessRoute) / sizeof(kHeadlessRoute[0]);

        size_t segment = kCount - 1;
        for (size_t i = 0; i < kCount; ++i) {
            if (frameIndex <= kHeadlessRoute[i].untilFrame) { segment = i; break; }
        }

        const CameraWaypoint& here = kHeadlessRoute[segment];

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

    void EditorApp::wireTraceControls() {
        context.queryGeometryTrace = [this]() {
            core::GeometryTraceStatus status;

            status.available       = voxelWorld.geometryTraceAvailable();
            status.recording       = voxelWorld.isGeometryTracing();
            status.framesWritten   = voxelWorld.geometryTraceFrames();
            status.recordPath      = voxelWorld.geometryTracePath();
            status.recordOnStartup = voxelWorld.recordTraceOnStartup();
            status.directory       = voxelWorld.traceDirectory();

            status.replayLoaded    = traceReplay.isLoaded();
            status.replayPlaying   = traceReplay.isPlaying();
            status.replayFrame     = traceReplay.currentFrame();
            status.replayFrames    = traceReplay.frameCount();
            status.replaySpeed     = traceReplay.speed();
            status.replayPath      = traceReplay.path();
            status.replayError     = traceReplay.error();
            status.replayHasCamera = traceReplay.hasCameraPose();

            if (const compute::svo::GeometryTraceFrame* frame = traceReplay.current()) {
                status.replayDrawHoles  = frame->drawHoleUnits;
                status.replayVistaHoles = frame->vistaHoleUnits;
                status.replayNeeded     = static_cast<uint32_t>(frame->needed.size());
                status.replayAdditions  = static_cast<uint32_t>(frame->additions.size());
                status.replayEvictions  = static_cast<uint32_t>(frame->evictions.size());
            }

            return status;
        };

        context.cmdBeginGeometryTrace = [this](const std::string& path) {
            // Never both at once: a trace recorded while a replay flies the camera would
            // record the replayed route, not this session driving itself.
            traceReplay.setPlaying(false);
            voxelWorld.beginGeometryTrace(path);
        };

        context.cmdEndGeometryTrace = [this]() { voxelWorld.endGeometryTrace(); };

        context.cmdSetRecordTraceOnStartup = [this](bool enabled) {
            voxelWorld.setRecordTraceOnStartup(enabled);
        };

        context.cmdLoadTraceReplay = [this](const std::string& path) {
            traceReplay.load(path);
        };
        context.cmdCloseTraceReplay = [this]() { traceReplay.close(); };

        context.cmdSetTraceReplayPlaying = [this](bool playing) {
            if (playing && voxelWorld.isGeometryTracing()) {
                LOG_WARN("[Editor] Stop recording before replaying -- a replay flying the "
                         "camera would be written into the trace as this session's own route.");
                return;
            }
            traceReplay.setPlaying(playing);
        };

        context.cmdSeekTraceReplay = [this](uint64_t frame) { traceReplay.seek(frame); };

        context.cmdSetTraceReplaySpeed = [this](float speed) { traceReplay.setSpeed(speed); };
    }

    void EditorApp::firePick() {
        pickFired = true;

        compute::render::VoxelRenderManager* renderManager = voxelWorld.voxelRenderer();
        if (!renderManager) {
            LOG_WARN("[Pick] No voxel render manager -- nothing to pick against.");
            return;
        }

        const uint32_t width  = renderer.getSceneWidth();
        const uint32_t height = renderer.getSceneHeight();
        if (width == 0 || height == 0) {
            LOG_WARN("[Pick] The scene target has no size yet; skipping the pick.");
            return;
        }

        // Pixel centre, so a pick names the middle of the pixel rather than its corner.
        const float ndcX = ((static_cast<float>(runOptions.pickPixelX) + 0.5f)
                            / static_cast<float>(width)) * 2.0f - 1.0f;
        const float ndcY = 1.0f - ((static_cast<float>(runOptions.pickPixelY) + 0.5f)
                                   / static_cast<float>(height)) * 2.0f;

        const DirectX::XMFLOAT3 eye = camera.getPosition();
        LOG_INFO("[Pick] ==== pixel ({},{}) of {}x{} -> NDC ({:.6f}, {:.6f}) ====",
                 runOptions.pickPixelX, runOptions.pickPixelY, width, height, ndcX, ndcY);
        LOG_INFO("[Pick] camera eye ({:.3f}, {:.3f}, {:.3f}) yaw {:.4f} pitch {:.4f} "
                 "fovY {:.4f} near {:.3f} far {:.1f} aspect {:.5f}",
                 eye.x, eye.y, eye.z, camera.getYaw(), camera.getPitch(), camera.getFovY(),
                 camera.getNearPlane(), camera.getFarPlane(),
                 static_cast<float>(width) / static_cast<float>(height));

        // --- Tool A: the rasterized PageID at that pixel ---
        compute::render::VoxelRenderManager::PageIdPick pagePick;
        renderManager->pickPageId(ndcX, ndcY, pagePick);
        renderManager->logPageIdPick(pagePick);
        renderManager->logPageIdNeighbourhood(pagePick, 12);

        // --- Tool B: the mathematical ray through the SVO ---
        compute::svo::PickRay ray;
        if (!compute::svo::rayFromNdc(camera.getViewMatrix(), camera.getProjectionMatrix(),
                                      ndcX, ndcY, ray)) {
            LOG_WARN("[Pick] The view-projection is singular; no ray.");
            return;
        }

        compute::svo::RayPickResult result;
        renderManager->describeRay(ray, runOptions.pickMaxChunks, result);
        renderManager->logRayPick(result, runOptions.pickMaxChunks);

        LOG_INFO("[Pick] ==== end ====");
    }

    bool EditorApp::applyTraceReplay() {
        compute::svo::TraceCameraPose pose;
        if (!traceReplay.tick(pose)) return false;

        // Checked AFTER the tick, so the cursor has actually landed on the target frame
        // and the pose applied below is that frame's -- pausing a tick early would pick
        // the frame before the one asked for.
        if (runOptions.replayUntilSet && traceReplay.isPlaying()
            && traceReplay.currentFrame() >= runOptions.replayUntilFrame) {
            traceReplay.setPlaying(false);
            LOG_INFO("[Editor] Sequential replay reached frame {} -- pausing. The cache here "
                     "is the one the flight built, evictions and all.",
                     traceReplay.currentFrame());
        }

        // A loaded-but-paused replay still owns the pose: scrubbing the slider has to move
        // the camera, and letting the mouse drift it between scrubs would make the frame
        // you land on not the frame you asked for.
        camera.setPose(DirectX::XMFLOAT3(pose.eyeX, pose.eyeY, pose.eyeZ),
                       pose.yaw, pose.pitch, pose.pivotDistance);

        if (pose.fovY > 0.0f && pose.farPlane > pose.nearPlane) {
            camera.setLens(pose.fovY, pose.nearPlane, pose.farPlane);
        }
        return true;
    }

    void EditorApp::updateCamera(uint64_t frameIndex) {
        const ImGuiIO& io = ImGui::GetIO();
        const ViewportState& viewport = editorUI.viewport();

        if (runOptions.headless) {
            camera.setViewportSize(runOptions.headlessWidth, runOptions.headlessHeight);
        } else {
            camera.setViewportSize(viewport.width, viewport.height);
        }

        // Replay first: a trace someone explicitly loaded is a more specific instruction
        // than the headless route, and letting the route win would leave the replay with
        // no way to be exercised unattended at all.
        const bool replayDriven   = applyTraceReplay();
        const bool headlessDriven = !replayDriven && applyHeadlessCamera(frameIndex);

        editorUI.setCameraDrivenElsewhere(
            headlessDriven || replayDriven,
            headlessDriven ? "The headless route owns the camera on this run."
                           : "A geometry trace replay owns the camera. Close the trace in the "
                             "viewport's Trace menu to fly manually again.");

        if (headlessDriven || replayDriven) {
            cameraDrag = CameraDrag::None;
            editorUI.viewportControls().setFlySpeed(camera.getFlySpeed());
            renderer.setCamera(camera.getViewMatrix(), camera.getProjectionMatrix());
            renderer.setGridSettings(editorUI.gridSettings());
            renderer.setViewMode(editorUI.viewportControls().renderMode());
            return;
        }

        if ((cameraDrag == CameraDrag::Look && !ImGui::IsMouseDown(ImGuiMouseButton_Right)) ||
            (cameraDrag == CameraDrag::Pan  && !ImGui::IsMouseDown(ImGuiMouseButton_Middle))) {
            cameraDrag = CameraDrag::None;
        }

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

        if (viewport.hovered && io.MouseWheel != 0.0f) {
            camera.adjustSpeed(io.MouseWheel);
        }
        editorUI.viewportControls().setFlySpeed(camera.getFlySpeed());

        renderer.setCamera(camera.getViewMatrix(), camera.getProjectionMatrix());
        renderer.setGridSettings(editorUI.gridSettings());

        renderer.setViewMode(editorUI.viewportControls().renderMode());
    }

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

        scene.captureSnapshot();
#endif

        physicsRuntime.beginPlay(scene);

        mode = EditorMode::Play;
    }

#ifdef ENGINE_EDITOR
    void EditorApp::leavePlayMode() {
        physicsRuntime.endPlay();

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

    void EditorApp::run() {
        uint64_t frameCount = 0;

        // The shared fence's timeline, which is NOT the frame counter. Coupling them made a
        // frame that presented without extracting leave the queue waiting on a value CUDA
        // never produced; this advances only by what was actually signalled.
        uint64_t simTimeline = 0;

        uint64_t bootFrames = 0;

        while (mainWindow.processMessages()) {
            context.executeCommands();

            if (mainWindow.getIsMinimized() || mainWindow.getIsResizing()) {
                Sleep(10);
                continue;
            }

            renderer.updateAssets();

            if (bootBusy()) {
                tickBoot();

                renderer.beginFrame();
                drawLoadingOverlay();

                if (!renderer.renderLoadingFrame()) {
                    LOG_ERROR("[Editor] Present failed while loading{} -- shutting down.",
                              renderer.isDeviceLost() ? " (device lost)" : "");
                    break;
                }

                inputManager.update();

                if (editorUI.wantsExit()) PostQuitMessage(0);

                if (++bootFrames >= kBootFrameCap) {
                    LOG_ERROR("[Editor] Startup has not finished after {} frames. Giving up on "
                              "the worker and coming up with whatever it managed.", bootFrames);
                    bootTask.join();
                    bootStage = BootStage::Finalizing;
                }
                continue;
            }

            scene.resolveAssets();

            if (playPending && !scene.hasPendingAssets()) {
                playPending = false;
                enterPlayMode();
            }

            renderer.beginFrame();

            editorUI.setSceneTexture(renderer.getSceneTextureId());

            editorUI.render(camera.getViewMatrix(), camera.getProjectionMatrix());

#ifdef ENGINE_EDITOR
            processAssetRequests();

            processSculptInput();

            processEditorActions();
#endif

            updatePlayMode(ImGui::GetIO().DeltaTime);

            updateCamera(frameCount);
            routeInput();

            if (voxelWorld.isAvailable()) {
                voxelWorld.applyWorldSettings(
                    core::SceneSerializer::voxelSettingsOf(scene.registry()));
            }

            voxelizeService.update(frameCount);

            drawBakeOverlay();

            voxelWorld.update(scene.registry());

            core::FrameSyncValues sync = core::frameSyncFor(simTimeline);

            const bool simSignalled =
                voxelWorld.extractForCamera(camera.getPosition(), camera.getPivot(),
                                            camera.getFovY(),
                                            renderer.hasSceneTarget() && renderer.getSceneHeight() > 0
                                                ? static_cast<float>(renderer.getSceneWidth())
                                                  / static_cast<float>(renderer.getSceneHeight())
                                                : 16.0f / 9.0f,
                                            camera.getNearPlane(), camera.getFarPlane(),
                                            sync.simWait, sync.simSignal);

            if (!simSignalled) sync = core::withoutSimulation(sync);

            renderer.setSimFenceValues(sync.drawWait, sync.drawSignal);

#ifdef ENGINE_EDITOR
            renderer.setSelectedEntity(scene.selection());
#endif

            uint32_t viewportWidth  = 0;
            uint32_t viewportHeight = 0;
            bool viewportResized = editorUI.consumeViewportResize(viewportWidth, viewportHeight);

            if (runOptions.headless) {
                viewportWidth  = runOptions.headlessWidth;
                viewportHeight = runOptions.headlessHeight;
                viewportResized = renderer.getSceneWidth()  != viewportWidth
                               || renderer.getSceneHeight() != viewportHeight;
            }

            // After the extraction, so the caches answer for the frame the camera is on;
            // before the present, so a --exit-after-frame run cannot leave without it.
            if (runOptions.replayUntilSet && replayPausedAtFrame == UINT64_MAX
                && traceReplay.isLoaded() && !traceReplay.isPlaying()) {
                replayPausedAtFrame = frameCount;
            }

            if (runOptions.pickRequested && !pickFired) {
                const bool due = runOptions.replayUntilSet
                    ? (replayPausedAtFrame != UINT64_MAX
                       && frameCount >= replayPausedAtFrame + runOptions.pickSettleFrames)
                    : (frameCount >= runOptions.pickAfterFrame);
                if (due) firePick();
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

            simTimeline = sync.drawSignal;

            ++frameCount;
            if (runOptions.exitAfterFrame > 0 && frameCount >= runOptions.exitAfterFrame) {
                if (runOptions.dumpDiagnosticsOnExit && context.cmdDumpDebugDiagnostics) {
                    context.cmdDumpDebugDiagnostics();
                }
                LOG_INFO("[Editor] Frame limit reached ({}) â€” shutting down.", frameCount);
                break;
            }
        }
    }
}
