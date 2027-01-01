#include "editor/panels/collectionLayout.h"
#include "core/vgTrace.h"
#include "editor/headlessRoute.h"
#include "editor/qualificationFlight.h"
#include "editor/editorApp.h"
#ifdef VOXEL_DX12_ONLY
#include "editor/mcpDispatcher.h"
#include "editor/mcpTransport.h"
#endif
#include "editor/brushValidation.h"
#include "editor/input/shortcutReplay.h"
#include "editor/input/cinematicPresets.h"
#include "editor/input/cameraPreference.h"
#include "editor/input/graphicsPreference.h"
#include <cstdlib>
#include "editor/input/splineReplay.h"
#include "editor/input/splineGizmoReplay.h"
#include "editor/materialRecipe.h"
#include "editor/sceneEdits.h"
#ifdef VOXEL_DX12_ONLY
#include "dxcompute/terrainSampler.h"
#include "editor/input/sectionReplay.h"
#include "editor/input/resizeReplay.h"
#include "editor/input/parameterReplay.h"
#include "rhi/dxHelper.h"
#endif

#include "core/debugRegistry.h"
#include "core/debugVariable.h"
#include "core/frameSync.h"
#include "core/graphicsOptions.h"
#ifndef VOXEL_DX12_ONLY
#include "compute/svo/voxelRenderManager.h"
#endif

#include "core/logger.h"
#include "core/profiler.h"
#include "scene/sceneSerializer.h"

#include <imgui.h>
#include <windows.h>
#include <shellapi.h>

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
        // The packaged entry point already selected the editable content
        // directory before opening the log. Never walk into a parent checkout.
        if (std::filesystem::is_regular_file(directory / "config/isolith.version"))
            return std::filesystem::current_path().string();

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

    constexpr uint32_t kBootAssetWaitTicks = 750;

    // Preflight of a cold file-backed Mountain layer can outlast 36k
    // headless ticks. Measure the deadline independently of presentation.
    constexpr auto kBootTimeout = std::chrono::minutes(3);


}

namespace editor {
    // The visual player bypasses the docking workspace. Reuse the normal scene
    // texture, the two-frame timing ring and a small sample of terrain pixels.
    static void drawFlightPlayer(ImTextureID image,const char* title,HWND hwnd) {
        using namespace wave6::readout;
        auto& io=ImGui::GetIO();
        io.MouseDrawCursor=false;
        ImGui::SetMouseCursor(ImGuiMouseCursor_None);
        auto* draw=ImGui::GetForegroundDrawList();
        const auto size=io.DisplaySize;
        if(image) draw->AddImage(image,{0,0},size);
        const auto white=IM_COL32(244,248,251,255),mint=IM_COL32(101,242,196,255);
        auto text=[&](float x,float y,float px,ImU32 color,const char* value){
            draw->AddText(ImGui::GetFont(),px,{x,y},color,value);
        };
        static bool started=false,stopped=false;
        if(elapsed<0) {
            draw->AddRectFilled({0,0},size,IM_COL32(5,15,21,164));
            float x=size.x*.12f,y=size.y*.41f;
            text(x,y,24,mint,"ISOLITH    /    MOUNTAIN    /    1080p");
            text(x,y+40,48,white,title);
            text(x,y+110,22,white,"512 MiB    /    600 us    /    8x feedback    /    0.5 texel per pixel");
            return;
        }
        if(!started) {
            started=true;
            SetForegroundWindow(hwnd);
            LOG_INFO("[Visual] Flight {} | foreground={} | scene={} | samples={}",title,
                     GetForegroundWindow()==hwnd,image!=0,validPercent.load()>=0);
        }
        if(elapsed>=15 && !stopped) {
            stopped=true;
            LOG_INFO("[Visual] Recovery {} | foreground={} | samples={}",title,
                     GetForegroundWindow()==hwnd,validPercent.load()>=0);
        }
        static double period=0,gen=0,coverage=0,peak=0;
        static unsigned frames=0,n=0;
        static char status[180]="Live sampling";
        static double prior=elapsed;
        const double dt=elapsed-prior;
        prior=elapsed;
        if(dt<=0)return;
        period+=dt;
        gen+=generationUs.load();
        peak=std::max(peak,dt);
        ++frames;
        float valid=validPercent.load();
        if(valid>=0) { coverage+=valid; ++n; }
        if(period>=.16) {
            std::snprintf(status,sizeof(status),"%.0f FPS    %.2f ms    peak %.2f ms    valid ~%.3f%%    generation %.0f us",
                          frames/period,1000*period/frames,1000*peak,n?coverage/n:0.,gen/frames);
            period=gen=coverage=peak=0;
            frames=n=0;
        }
        draw->AddRectFilled({20,20},{806,100},IM_COL32(5,14,21,211),8);
        text(36,31,23,mint,title);
        text(36,64,20,white,status);
        text(651,34,17,white,elapsed>=15?"RECOVERY":elapsed>=13.5?"BRAKING":elapsed<1.5?"ACCELERATION":"FLIGHT");
        draw->AddRectFilled({28,96},{28+770*float(std::min(1.,elapsed/17.5)),99},mint);
    }

    EditorApp::EditorApp() : mainWindow(std::getenv("ISOLITH_COMPACT_WINDOW") ? 1280 : 1600,
                                       std::getenv("ISOLITH_COMPACT_WINDOW") ? 720 : 900) {}

    EditorApp::~EditorApp() {
        splash.close();
        setCursorConfined(false);

        bootTask.join();
        editorUI.hierarchy().modelQuery.shutdown();
#ifdef VOXEL_DX12_ONLY
        editorUI.materialPanel().band.shutdown();
        driving.stop(camera);
        placer.shutdown();
#endif
        contact.shutdown();
#ifdef VOXEL_DX12_ONLY
        editorUI.geometryPanel.shutdown();
#endif
        terrainScript.shutdown();
        terrainPanel.shutdown();
        brushDispatch={};
        scene.finishFileTask();
#ifndef VOXEL_DX12_ONLY
        physicsRuntime.shutdown();
#endif
        if (rendererLive) {
            renderer.getDevice()->flush();
            // The material decoder owns resources in the voxel CUDA context.
            renderer.retirePipeline();
        }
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

        if (!mainWindow.initialize("ISOLITH Editor", !splash.visible())) {
            LOG_ERROR("[Editor] Failed to create the main window.");
            return false;
        }

        if (const char* title=wave6::readout::label()) {
            const auto hwnd=mainWindow.getHandle();
            SetWindowTextA(hwnd,title);
            MONITORINFO m{sizeof(MONITORINFO)};
            GetMonitorInfo(MonitorFromWindow(hwnd,MONITOR_DEFAULTTONEAREST),&m);
            const int w=m.rcMonitor.right-m.rcMonitor.left,h=m.rcMonitor.bottom-m.rcMonitor.top;
            const int width=std::min(w,h*16/9),height=width*9/16;
            SetWindowLongPtr(hwnd,GWL_STYLE,WS_POPUP|WS_VISIBLE);
            SetWindowPos(hwnd,HWND_TOPMOST,m.rcMonitor.left+(w-width)/2,m.rcMonitor.top+(h-height)/2,
                         width,height,SWP_FRAMECHANGED|SWP_SHOWWINDOW);
            SetForegroundWindow(hwnd);
            LOG_INFO("[Visual] {} | borderless {}x{} | 1920x1080 scene | no captures",title,width,height);
        }
        mainWindow.setCloseOnEscape(false);
#ifdef ENGINE_EDITOR
        mainWindow.setEditorHandlesKeys();
#endif

        inputManager.initialize();
        mainWindow.setInputManager(&inputManager);

        settings.width        = mainWindow.getWidth();
        settings.height       = mainWindow.getHeight();
        // The first ShowWindow can maximize before WM_SIZE has a renderer.
        // Match DXGI to the actual client, including restored Windows placement.
        RECT initialClient{};
        if (GetClientRect(mainWindow.getHandle(), &initialClient) &&
            initialClient.right > 0 && initialClient.bottom > 0) {
            settings.width = initialClient.right;
            settings.height = initialClient.bottom;
        }

        settings.renderWidth  = 1280;
        settings.renderHeight = 720;
        // CPU reuse waits on the acquired back buffer. Shared geometry has
        // a separate producer/consumer timeline (frameSyncFor).
        settings.pipelineFrames = true;
        // Scripted runs ignore interactive preferences. The device applies
        // any explicit ISOLITH_VSYNC override after these startup defaults.
        const bool scripted = runOptions.headless || runOptions.exerciseShortcuts ||
                              runOptions.exerciseCamera || runOptions.exerciseSculpt || runOptions.exerciseSplines;
        const auto savedVsync = scripted ? std::optional<bool>{} : loadVsync(graphicsProfile());
        settings.vsync = !scripted && savedVsync.value_or(settings.vsync);
        LOG_INFO("[Editor] VSync request={} source={}", settings.vsync,
                 scripted ? "scripted" : savedVsync ? "graphics.json" : "build default");
        if (runOptions.headless) {
            settings.renderWidth = runOptions.headlessWidth;
            settings.renderHeight = runOptions.headlessHeight;
        }
        settings.frameCount   = 2;
        settings.fullscreen   = false;

        bootProgress.setStatus("Initializing Direct3D 12");
        renderer.initialize(mainWindow.getHandle(), settings);
        rendererLive = true;
        // A replay must not inherit or rewrite a user's floating panel positions.
        if (runOptions.exerciseSculpt || runOptions.exerciseShortcuts || runOptions.exerciseCamera || runOptions.exerciseSplines) ImGui::GetIO().IniFilename=nullptr;

#ifdef VOXEL_DX12_ONLY
        if (sectionReplay().enabled() || collection::testing() || std::getenv("ISOLITH_GEO_RESIZE_TEST")) {
            // The save and cold-open processes share only a private replay layout.
            static const auto layout=[]() -> std::string {
                const auto* file=std::getenv("ISOLITH_REPLAY_LAYOUT");
                return file?file:"";
            }();
            ImGui::GetIO().IniFilename=layout.empty()?nullptr:layout.c_str();
        }
#endif
        mainWindow.setRenderer(&renderer);

        context.device = renderer.getDevice();
        context.input  = nullptr;
        context.assets = renderer.getAssets();

        scene.initialize(renderer.getAssets(), renderer.getMaterials());
        undoHistory.initialize(&scene);
        scene.setPrepareEditsHook([this] { return !terrainPanel.busy() && !terrainScript.busy() && voxelWorld.snapshotReady(); });

#ifndef VOXEL_DX12_ONLY
        // Legacy terrain deltas round-trip in the registry. Current sculpt
        // commands write the edit provider, never the canvas GPU mirror.
        scene.setLayerSaveHook([this](const entt::registry& r) {
            return voxelWorld.captureVoxelLayers(r);
        });
        scene.setLayerLoadHook([this](entt::registry& r, const std::filesystem::path& dir) {
            return voxelWorld.stageVoxelLayers(r,dir);
        });
        scene.setPostLoadHook([this](entt::registry& r, const std::string&) {
            voxelWorld.publishVoxelLayers(r);
        });
#endif

        bootProgress.setStatus("Setting up the editor");
        editorUI.initialize(&context, &scene, &undoHistory,
                            renderer.getAssets(), renderer.getMaterials(), renderer.getThumbnails(),
                            &camera, contentRoot, !runOptions.exerciseShortcuts && !runOptions.exerciseCamera &&
                                                  !runOptions.exerciseSculpt && !runOptions.exerciseSplines,
                            !scripted && runOptions.terrainScript.empty());

#ifndef VOXEL_DX12_ONLY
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

        rayLod = runOptions.rayLod < compute::svo::SVO_MAX_LODS ? runOptions.rayLod : 0u;
        if (rayLod != 0) {
            LOG_INFO("[Editor] Tool B marches L{} (--pick-lod): one cell is {} chunk(s).",
                     rayLod, 1u << rayLod);
        }
#endif

        voxelizeService.initialize(&scene, &undoHistory, &voxelWorld, &editorUI,
                             VoxelizeAutoStart{ runOptions.voxelizeOnStartup,
                                                 runOptions.voxelizeLayer,
                                                 runOptions.voxelizeAfterFrame });
#ifdef ENGINE_EDITOR
#ifdef VOXEL_DX12_ONLY
        DragAcceptFiles(mainWindow.getHandle(), TRUE);
        mainWindow.onFileDrop = [this](const std::wstring& path) { editorUI.geometryPanel.drop(path); };
        editorUI.geometryPanel.capture = [this] {
            if (!voxelWorld.snapshotReady()) throw std::runtime_error("Finish the pending terrain edit first.");
            return terrainSampler(true);
        };
#endif
        editorUI.hierarchy().modelQuery.capture = [this] { return terrainSampler(true); };
#endif
        contact.configure(runOptions.headless);
        editorUI.viewportControls().setTerrainContact(contact);
        contact.capture = [this](const compute::svo::CsgTree& tree) {
            return voxelWorld.captureBakeSampler(scene.registry(),tree);
        };
#ifdef VOXEL_DX12_ONLY
        driving.ground.capture=contact.capture;
        scene.setPostLoadHook([this](entt::registry&, const std::string& path) {
            driving.stop(camera);
            driving.loaded(path);
        });
#endif
        voxelizeService.setSamplerFactory([this](bool live) { return terrainSampler(live); }, &terrainPanel);

        editorUI.viewportControls().bindBrushes(terrainPanel.controller());
        editorUI.bindWorkspace(&terrainPanel,&camera);
#ifdef VOXEL_DX12_ONLY
        if(!runOptions.exerciseSculpt && !runOptions.exerciseShortcuts && runOptions.strokeReplay.empty())
            terrainPanel.setReplayBrush(true);
#endif
        if (runOptions.showProfiler) {
            editorUI.openProfiler();
            LOG_INFO("[Editor] Performance Profiler open at startup (--profiler).");
        }

#ifndef VOXEL_DX12_ONLY
        if (runOptions.showToroidal) {
            editorUI.openToroidalCache(runOptions.toroidalSlice, runOptions.toroidalColor,
                                       runOptions.toroidalLod);
            LOG_INFO("[Editor] Toroidal bitstream clipmap view open at startup: slice {}, "
                     "colour {}, cascade {} (--toroidal-debug).",
                     kToroidalSliceModeNames[(size_t)runOptions.toroidalSlice],
                     kToroidalColorModeNames[(size_t)runOptions.toroidalColor],
                     runOptions.toroidalLod < 0 ? std::string("all")
                                                : std::to_string(runOptions.toroidalLod));
        }

        if (runOptions.showToroidal2D) {
            editorUI.openToroidal2D(runOptions.toroidalLod < 0 ? 0u
                                                               : (uint32_t)runOptions.toroidalLod,
                                    runOptions.toroidal2DPlane);
            LOG_INFO("[Editor] Toroidal 2D memory inspector open at startup: cascade {}, "
                     "plane {} (--toroidal-2d).",
                     runOptions.toroidalLod < 0 ? 0 : runOptions.toroidalLod,
                     kToroidal2DPlaneNames[(size_t)runOptions.toroidal2DPlane]);
        }
#endif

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
        // Names this thread for the profiler's Y axis. Everything else defaults to the
        // Worker lane, which is what a bake or the boot task lands on.
        core::Profiler::get().setThreadLane(core::ProfileLane::MainThread);

        bool automated = runOptions.headless || runOptions.voxelizeOnStartup ||
            !runOptions.saveScenePath.empty() || !runOptions.profileDumpPath.empty() ||
            runOptions.dumpDiagnosticsOnExit || !runOptions.replayGeometryPath.empty() ||
            runOptions.probeRequested || runOptions.pickRequested;
#ifdef VOXEL_DX12_ONLY
        automated |= runOptions.exerciseEdits || runOptions.exerciseAuthoring ||
            !runOptions.captureDir.empty();
#endif
        if (!runOptions.noSplash && !automated) {
            bootProgress.setStatus("Starting the editor");
            splash.show(bootProgress);
        }
        if (!initializeCritical()) return false;

        queueBootSteps();

        bootStage = BootStage::Async;
        if (!bootTask.start(&bootProgress)) {
            LOG_ERROR("[Editor] Could not start the boot worker.");
            bootStage = BootStage::Failed;
            return false;
        }
        return true;
    }

    void EditorApp::queueBootSteps() {
#ifndef VOXEL_DX12_ONLY
        bootTask.addStep("Starting the compute device", [this](core::AsyncProgress& progress) {
            progress.setPhaseFraction(0.1f);

            if (!voxelWorld.initializeCompute(&context, renderer.getAssets())) {
                LOG_ERROR("[Editor] CUDA voxel world could not be initialized.");
                return false;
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
#endif

        bootTask.addStep("Loading the scene", [this](core::AsyncProgress& progress) {
            if (runOptions.startupScene.empty()) {
                material::load({});
                progress.setPhaseFraction(1.0f);
                return true;
            }

            progress.setStatus("Loading '" + runOptions.startupScene + "'");
            progress.setPhaseFraction(0.15f);

            if (!scene.loadFromFile(runOptions.startupScene)) {
                LOG_ERROR("[Editor] Could not open the startup scene '{}': {}",
                          runOptions.startupScene, scene.diagnostic());
                return false;
            }

            progress.setPhaseFraction(1.0f);
            return true;
        });

#ifdef VOXEL_DX12_ONLY
        bootTask.addStep("Preparing DX12 density and Marching Cubes", [this](core::AsyncProgress&) {
            if (!voxelWorld.initialize(*renderer.getDevice(), scene.registry())) return false;
            voxelWorld.setFeedbackEnabled(!runOptions.disableFeedback);
            return true;
        });
#endif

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
#ifndef VOXEL_DX12_ONLY
        if (!voxelWorld.isAvailable()) return false;
        voxelWorld.bindCudaContextToThisThread();

        renderer.initializePipelines(renderer.getAssets(), voxelWorld.voxelRenderer());

        if (!voxelWorld.initializeRenderer(renderer.getDevice(), renderer.getRtManager(),
                                           renderer.getDevice()->getSimFenceHandle())) {
            return false;
        }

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
#else
        driving.loaded(scene.currentPath());
        voxelWorld.attach(context, scene.registry());
        renderer.initializePipelines(renderer.getAssets(), context.voxelRenderer);
        const bool stockMountain = scene.registry().ctx().contains<material::MountainSample>() &&
                                   wave6::settings.enabled && wave6::settings.geology;
        if(stockMountain && !runOptions.headlessCameraSet && !runOptions.headless &&
           runOptions.terrainScript.empty() && !runOptions.exerciseCamera &&
           !runOptions.exerciseSculpt && !runOptions.exerciseShortcuts &&
           !runOptions.exerciseSplines && !runOptions.exerciseSplineGizmos)
            camera.setPose({0.f,69.94f,-30.f},0.f,.30f,6.f);
        else
            route::foundry(camera, 0);
        camera.setFlySpeed(42.0f);
#endif

        if (runOptions.headlessCameraSet && !runOptions.headless) {
            const auto& eye = runOptions.headlessEye;
            camera.setPose({eye[0], eye[1], eye[2]}, 0.f, runOptions.headlessPitch, runOptions.headlessPivot);
            camera.setFlySpeed(42.f);
        }
        // Apply once on the main thread after boot loaded the startup scene.
        // Subsequent scene opens and interactive changes belong to the editor.
        const auto option = [](const char* key, int limit) {
            const char* text = std::getenv(key);
            if (!text || !*text) return -1;
            char* end = nullptr;
            const auto v = std::strtol(text, &end, 10);
            return *end || v < 0 || v > limit ? -1 : int(v);
        };
        int preset = option("ISOLITH_PRESET", 9);
        int quality = option("ISOLITH_QUALITY", 3);
        const int stage = option("ISOLITH_STAGE", 7);
        const int diagnostic = option("ISOLITH_DIAGNOSTIC", 8);
        const int view = option("ISOLITH_VIEW", 12);
        int mode = option("ISOLITH_CAMERA_LIGHT", 3);
        const char* fixedEV = std::getenv("ISOLITH_EV");
#ifdef VOXEL_DX12_ONLY
        const bool savedLight = stockMountain && mode<0 && !runOptions.headless &&
                                runOptions.terrainScript.empty() &&
                                std::filesystem::is_regular_file(cameraLightProfile());
        if(stockMountain) {
            if(preset<0) preset=9;
            if(quality<0) quality=2;
            if(!fixedEV) fixedEV="0";
            if(mode<0) mode=1;
        }
#endif
        const bool overrides = preset > 0 || quality >= 0 || stage >= 0 || diagnostic >= 0 ||
                               view >= 0 || mode >= 0 || fixedEV;
        if (!runOptions.headless && !overrides && runOptions.terrainScript.empty())
            gCameraLight = loadCameraLight(cameraLightProfile());
        else
            gCameraLight = {};
        if (overrides) {
            auto& ctx = scene.registry().ctx();
            auto* stored = ctx.find<LightingSettings>();
            auto s = stored ? *stored : LightingSettings{};
            lighting::applyLook(s, gCameraLight, preset);
            lighting::applyQuality(s, quality);
            lighting::applyStage(s.cine, gCameraLight, stage);
            if (diagnostic >= 0) s.cine.diagnostic = diagnostic;
            if (view >= 0) s.view = view;
            if (mode >= 0) gCameraLight.mode = mode;
#ifdef VOXEL_DX12_ONLY
            if (savedLight) gCameraLight = loadCameraLight(cameraLightProfile());
#endif
            if (fixedEV && *fixedEV) {
                char* end = nullptr;
                const auto ev = std::strtof(fixedEV, &end);
                if (!*end && std::isfinite(ev)) {
                    s.exposure = std::clamp(ev, -8.f, 8.f);
                    s.cine.autoExposure = false;
                }
            }
            ctx.insert_or_assign(s);
            LOG_INFO("[Lighting] look={} stage={} view={} diagnostic={} camera light={}",
                     preset, stage, s.view, s.cine.diagnostic, gCameraLight.mode);
        }
        LOG_INFO("[Editor] EditorApp ready ({}x{}).", settings.width, settings.height);
        return true;
    }

    void EditorApp::tickBoot() {
        if (bootStage == BootStage::Async) {
            if (!bootTask.poll()) return;

            if (!bootTask.succeeded()) {
                // A failed script, scene load or save must never retry on another backend.
                computeStartupFailed = std::string_view(bootTask.failedStep()) == "Starting the compute device";
                LOG_ERROR("[Editor] Startup stopped at '{}'.", bootTask.failedStep());
                bootStage = BootStage::Failed;
                return;
            }

            bootStage = BootStage::Finalizing;
            bootProgress.setStatus("Attaching the renderer");
            bootProgress.setFraction(0.97f);
            return;
        }

        if (bootStage == BootStage::Finalizing) {
            const bool ok = finalizeBoot();
            bootStage = ok ? BootStage::Ready : BootStage::Failed;
            bootProgress.finish(ok, ok ? "Rendering the first frame" : "The renderer could not be attached");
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
            state.detail = "The editor stays live while a worker builds the layer.";
        }

        bakeOverlay.draw(state);

        if (bakeOverlay.consumeCancelRequest()) voxelWorld.cancelVoxelize();
    }

#ifdef ENGINE_EDITOR

#ifndef VOXEL_DX12_ONLY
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

#endif

    compute::svo::TerrainSampler EditorApp::terrainSampler(bool live) {
#ifdef VOXEL_DX12_ONLY
        return voxelWorld.captureSampler(scene.registry(),live);
#else
        return voxelWorld.captureSampler(live);
#endif
    }

    void EditorApp::processSculptInput(uint64_t frame, int64_t inputUs) {
        auto& viewport = editorUI.viewportControls();
        if (!terrainPanel.busy()) {
            auto path = editorUI.contentBrowser().takeTerrainPath();
            if (!path.empty()) {
                terrainPanel.selectImport(path);
                runOptions.showSculpt = true;
            }
        }
        if (runOptions.showSculpt) {
            viewport.setSculptMode(true);
            if (runOptions.startVoxelSculpt) {
                terrainPanel.setReplayBrush(true);
                runOptions.startVoxelSculpt = false;
            }
            runOptions.showSculpt = false;
        }
        terrainPanel.draw(scene, camera, viewport, [this](bool live) { return terrainSampler(live); },brushDispatch,frame,inputUs,editorUI.shortcuts());
    }

    void EditorApp::processEditorActions() {
        EditorShortcuts& keys = editorUI.shortcuts();

        if (keys.consume(EditorAction::Fullscreen)) mainWindow.toggleFullscreen();
        if (keys.consume(EditorAction::ToggleTerrainContact)) contact.toggle(!runOptions.exerciseCamera);
        if (keys.consume(EditorAction::ToggleCameraLight)) toggleCameraLight(!runOptions.exerciseCamera);
        const bool sculpt = editorUI.viewportControls().brushHistory();
        if (keys.consume(EditorAction::Undo)) {
            if (sculpt) terrainPanel.requestHistory(false);
            else undoHistory.undo();
        }
        if (keys.consume(EditorAction::Redo)) {
            if (sculpt) terrainPanel.requestHistory(true);
            else undoHistory.redo();
        }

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

        sceneInputActive = !editorUI.shortcuts().blocksNavigation() && (viewport.hovered || cameraDrag != CameraDrag::None) && !io.WantTextInput;

        context.input = sceneInputActive ? &inputManager : nullptr;
#ifdef VOXEL_DX12_ONLY
        // A replay owns only this editor's input queue. Leave the OS pointer free.
        if (sectionReplay().enabled()) return;
        if (driving.frame.possessed) {
            context.input=nullptr;
            setCursorConfined(!runOptions.headless && driving.ui.captured() &&
                              GetForegroundWindow()==mainWindow.getHandle());
            return;
        }
#endif
        setCursorConfined(cameraDrag != CameraDrag::None);
    }

    bool EditorApp::applyHeadlessCamera(uint64_t frameIndex) {
#ifdef VOXEL_DX12_ONLY
        if (runOptions.headless && std::getenv("ISOLITH_MCP_INSTANCE") && frameIndex > 0) return true;
        if (runOptions.headless && ParameterReplay::holdCamera(frameIndex)) return true;
        if (runOptions.headless || std::getenv("ISOLITH_PRESENT_FLIGHT")) {
            static const auto qualificationFov=std::getenv("ISOLITH_REVIEW_FOV");
            if(qualificationFov) {
                float degrees=float(std::atof(qualificationFov));
                if(degrees>=10 && degrees<=125)
                    camera.setLens(degrees*.01745329252f,camera.getNearPlane(),camera.getFarPlane());
            }
        }
        if (!runOptions.headless && std::getenv("ISOLITH_PRESENT_FLIGHT")) {
            static route::QualificationFlight flight(std::getenv("ISOLITH_GEO_FLIGHT"));
            runOptions.exitAfterFrame=391;
            return flight.apply(camera,frameIndex,runOptions.exitAfterFrame);
        }
#endif
        if (!runOptions.headless) return false;

        if (runOptions.exerciseSplineGizmos && frameIndex>=SplineGesture::setup) {
            SplineGizmoReplay::aim(camera);
            return true;
        }
        if (runOptions.headlessCameraSet) {
            static route::QualificationFlight flight(std::getenv("ISOLITH_GEO_FLIGHT"));
            if(flight.apply(camera,frameIndex,runOptions.exitAfterFrame)) return true;
            const float dx=runOptions.sculptTravel
                ? 6.f * route::easeInOut((float(frameIndex)-float(runOptions.sculptStart))/109.f) : 0.f;
            // Validation-only rapid head turns. Keep the editor controller unchanged.
            static const bool stress=std::getenv("ISOLITH_CINE_RESIZE_TEST")!=nullptr;
            static const bool rotate=std::getenv("ISOLITH_TURN_TEST")!=nullptr;
            float yaw=(stress || rotate) && frameIndex>=65 && frameIndex<85 ? (frameIndex-65)*.31f : 0.f;
            camera.setPose(DirectX::XMFLOAT3{ runOptions.headlessEye[0]+dx,
                                              runOptions.headlessEye[1],
                                              runOptions.headlessEye[2] },
                           terrainScript.yaw.value_or(yaw), terrainScript.pitch.value_or(runOptions.headlessPitch),
                           runOptions.headlessPivot);
            return true;
        }

#ifdef VOXEL_DX12_ONLY
        route::foundry(camera, frameIndex);
#else
        route::apply(camera, frameIndex);
#endif
        return true;
    }

#ifndef VOXEL_DX12_ONLY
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

    void EditorApp::firePickAtPixel(uint32_t px, uint32_t py) {
        const uint32_t width  = renderer.getSceneWidth();
        const uint32_t height = renderer.getSceneHeight();
        if (width == 0 || height == 0) {
            LOG_WARN("[Pick] The scene target has no size yet; skipping the pick.");
            return;
        }

        // Pixel CENTRE, matching the viewport click path -- naming the corner would fire a
        // different ray for the same nominal pixel.
        const float ndcX = ((static_cast<float>(px) + 0.5f) / static_cast<float>(width))
                         * 2.0f - 1.0f;
        const float ndcY = 1.0f - ((static_cast<float>(py) + 0.5f)
                                   / static_cast<float>(height)) * 2.0f;
        firePick(ndcX, ndcY);
    }

    void EditorApp::firePick(float ndcX, float ndcY, bool dropCursor) {
        pickFired = true;

        havePickNdc  = true;
        lastPickNdcX = ndcX;
        lastPickNdcY = ndcY;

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

        PickReadout out;
        out.valid  = true;
        out.width  = width;
        out.height = height;
        out.ndcX   = ndcX;
        out.ndcY   = ndcY;
        out.pixelX = static_cast<uint32_t>((ndcX * 0.5f + 0.5f) * static_cast<float>(width));
        out.pixelY = static_cast<uint32_t>((0.5f - ndcY * 0.5f) * static_cast<float>(height));

        const DirectX::XMFLOAT3 eye = camera.getPosition();
        out.eye[0] = eye.x; out.eye[1] = eye.y; out.eye[2] = eye.z;
        out.yaw       = camera.getYaw();
        out.pitch     = camera.getPitch();
        out.fovY      = camera.getFovY();
        out.nearPlane = camera.getNearPlane();
        out.farPlane  = camera.getFarPlane();
        out.aspect    = static_cast<float>(width) / static_cast<float>(height);

        std::string text;
        const auto line = [&text](const std::string& value) { text += value; text += '\n'; };

        char buffer[1024] = {};
        std::snprintf(buffer, sizeof(buffer),
                      "pixel (%u,%u) of %ux%u -> NDC (%.6f, %.6f)",
                      out.pixelX, out.pixelY, width, height, ndcX, ndcY);
        LOG_INFO("[Pick] ==== {} ====", buffer);
        line(buffer);

        std::snprintf(buffer, sizeof(buffer),
                      "camera eye (%.3f, %.3f, %.3f) yaw %.4f pitch %.4f fovY %.4f "
                      "near %.3f far %.1f aspect %.5f",
                      eye.x, eye.y, eye.z, out.yaw, out.pitch, out.fovY,
                      out.nearPlane, out.farPlane, out.aspect);
        LOG_INFO("[Pick] {}", buffer);
        line(buffer);

        // --- Tool A: the rasterized PageID at that pixel ---
        compute::render::VoxelRenderManager::PageIdPick pagePick;
        renderManager->pickPageId(ndcX, ndcY, pagePick);
        renderManager->logPageIdPick(pagePick);
        renderManager->logPageIdNeighbourhood(pagePick, 12);

        out.pageAvailable  = pagePick.available;
        out.pageIsGeometry = pagePick.isGeometry;
        out.pageLine       = renderManager->describePageIdPick(pagePick);
        renderManager->buildPageIdNeighbourhood(pagePick, 12, out.tileMap,
                                                out.tilesCovered, out.tilesTotal);

        // The same neighbourhood, typed, for the isometric view. Built from one snapshot
        // with the ASCII map above so the two can never describe different tiles.
        std::vector<compute::render::VoxelRenderManager::PageIdTileCell> cells;
        uint32_t tileRadius = 0;
        renderManager->buildPageIdTileGrid(pagePick, 12, cells, tileRadius);

        out.tileRadius = tileRadius;
        out.tileCells.reserve(cells.size());
        for (const auto& cell : cells) {
            IsoTileCell row;
            row.dx       = cell.dx;
            row.dy       = cell.dy;
            row.inGrid   = cell.inGrid;
            row.geometry = cell.geometry;
            row.lod      = cell.lod;
            row.picked   = cell.picked;
            out.tileCells.push_back(row);
        }

        // Bumped per pick, which is what tells the panel's projected geometry it is stale.
        // A counter rather than a hash of the tiles: two picks CAN see identical tiles --
        // clicking the same pixel twice -- and that is still a new pick.
        out.serial = ++pickSerial;

        line("");
        line("TOOL A (rasterized PageID)");
        line("  " + out.pageLine);

        // --- Tool B: the mathematical ray through the SVO ---
        compute::svo::PickRay ray;
        if (!compute::svo::rayFromNdc(camera.getViewMatrix(), camera.getProjectionMatrix(),
                                      ndcX, ndcY, ray)) {
            LOG_WARN("[Pick] The view-projection is singular; no ray.");
            out.plainText = text;
            editorUI.setPickReadout(out);
            return;
        }

        compute::svo::RayPickResult result;
        renderManager->describeRay(ray, runOptions.pickMaxChunks, result, rayLod);
        renderManager->logRayPick(result, runOptions.pickMaxChunks);

        out.rayLod        = result.lod;
        out.raySpanChunks = result.spanChunks;
        out.rayCellMetres = result.cellMetres;

        out.rayOrigin[0] = ray.origin.x; out.rayOrigin[1] = ray.origin.y;
        out.rayOrigin[2] = ray.origin.z;
        out.rayDir[0] = ray.direction.x; out.rayDir[1] = ray.direction.y;
        out.rayDir[2] = ray.direction.z;

        out.rayHitWorld       = result.hitWorld;
        out.tNear             = result.tNear;
        out.tFar              = result.tFar;
        out.chunksCrossed     = result.chunksCrossed;
        out.firstWithMatter   = result.firstWithMatter;
        out.firstWithGeometry = result.firstWithGeometry;

        line("");
        std::snprintf(buffer, sizeof(buffer),
                      "TOOL B (SVO ray)  origin (%.3f, %.3f, %.3f) dir (%.4f, %.4f, %.4f)",
                      ray.origin.x, ray.origin.y, ray.origin.z,
                      ray.direction.x, ray.direction.y, ray.direction.z);
        line(buffer);
        std::snprintf(buffer, sizeof(buffer),
                      "  world box t=%.2f..%.2f m, %u chunk(s) crossed",
                      result.tNear, result.tFar, result.chunksCrossed);
        line(buffer);
        line(std::string("  ") + compute::svo::cascadeFlagLegend());
        line("  t(m)      chunk       macro   csg want got  AABB min                    "
             "AABB max                    face            cascades");

        out.chunks.reserve(result.chunks.size());
        for (const compute::svo::RayPickChunkReport& report : result.chunks) {
            PickChunkRow row;
            row.tEnter = report.hit.tEnter;
            row.tExit  = report.hit.tExit;
            row.cx = report.hit.cx; row.cy = report.hit.cy; row.cz = report.hit.cz;
            row.macroIdx = report.hit.macroIdx;

            row.anchorCx = report.anchorCx;
            row.anchorCy = report.anchorCy;
            row.anchorCz = report.anchorCz;
            row.anchorMacroIdx = report.anchorMacroIdx;

            row.aabbMin[0] = report.hit.aabbMin.x;
            row.aabbMin[1] = report.hit.aabbMin.y;
            row.aabbMin[2] = report.hit.aabbMin.z;
            row.aabbMax[0] = report.hit.aabbMax.x;
            row.aabbMax[1] = report.hit.aabbMax.y;
            row.aabbMax[2] = report.hit.aabbMax.z;
            row.enterPoint[0] = report.hit.enterPoint.x;
            row.enterPoint[1] = report.hit.enterPoint.y;
            row.enterPoint[2] = report.hit.enterPoint.z;
            row.enterFace = report.hit.enterFaceName();

            row.csgPrims     = report.csgPrimitives;
            row.desiredLod   = report.desiredLod;
            row.finestLod    = report.finestLod;
            row.recordFound  = report.recordFound;
            row.storedMask   = report.storedMask;
            row.resolvedMask = report.resolvedMask;
            row.cascades     = compute::svo::formatCascades(report);

            if (report.finestLod < compute::svo::SVO_MAX_LODS) {
                const auto& unit = report.cascade[report.finestLod];
                row.hasDrawnUnit = true;
                row.unitMin[0] = unit.unitAabbMin.x;
                row.unitMin[1] = unit.unitAabbMin.y;
                row.unitMin[2] = unit.unitAabbMin.z;
                row.unitMax[0] = unit.unitAabbMax.x;
                row.unitMax[1] = unit.unitAabbMax.y;
                row.unitMax[2] = unit.unitAabbMax.z;
                row.unitSpanChunks = unit.unitSpanChunks;
            }

            const bool interesting = row.csgPrims > 0 || row.recordFound
                                  || !row.cascades.empty();
            if (interesting) {
                const std::string finest =
                    row.finestLod < compute::svo::SVO_MAX_LODS
                        ? ("L" + std::to_string(row.finestLod)) : std::string("--");

                std::snprintf(buffer, sizeof(buffer),
                    "  %8.2f  %3d,%2d,%3d  %7u  %3u  L%-2u %-3s  "
                    "%8.2f %8.2f %8.2f  %8.2f %8.2f %8.2f  %-14s  %s",
                    row.tEnter, row.cx, row.cy, row.cz, row.macroIdx, row.csgPrims,
                    row.desiredLod, finest.c_str(),
                    row.aabbMin[0], row.aabbMin[1], row.aabbMin[2],
                    row.aabbMax[0], row.aabbMax[1], row.aabbMax[2],
                    row.enterFace.c_str(), row.cascades.c_str());
                line(buffer);
            }

            out.chunks.push_back(std::move(row));
        }

        // Seam candidates: the cascade actually drawn changing from one chunk to the next.
        // At AABB level that is the only place a crack can be, so they are named rather
        // than left to be spotted in a 97-row table.
        for (size_t i = 1; i < out.chunks.size(); ++i) {
            const PickChunkRow& before = out.chunks[i - 1];
            const PickChunkRow& after  = out.chunks[i];
            if (before.finestLod == after.finestLod) continue;

            PickSeamRow seam;
            seam.t       = after.tEnter;
            seam.fromLod = before.finestLod;
            seam.toLod   = after.finestLod;

            char plane[192] = {};
            std::snprintf(plane, sizeof(plane), "%s at %.3f, %.3f, %.3f",
                          after.enterFace.c_str(),
                          after.enterPoint[0], after.enterPoint[1], after.enterPoint[2]);
            seam.plane = plane;

            char detail[320] = {};
            std::snprintf(detail, sizeof(detail),
                          "leaving chunk (%d,%d,%d) for (%d,%d,%d)\n"
                          "drawn block spans %u -> %u chunk(s) per axis",
                          before.cx, before.cy, before.cz, after.cx, after.cy, after.cz,
                          before.unitSpanChunks, after.unitSpanChunks);
            seam.detail = detail;

            out.seams.push_back(std::move(seam));
        }

        if (!out.seams.empty()) {
            line("");
            std::snprintf(buffer, sizeof(buffer),
                          "SEAM CANDIDATES (%zu cascade change(s) along the ray)",
                          out.seams.size());
            line(buffer);

            for (const PickSeamRow& seam : out.seams) {
                const std::string from =
                    seam.fromLod < compute::svo::SVO_MAX_LODS
                        ? ("L" + std::to_string(seam.fromLod)) : std::string("--");
                const std::string to =
                    seam.toLod < compute::svo::SVO_MAX_LODS
                        ? ("L" + std::to_string(seam.toLod)) : std::string("--");

                std::snprintf(buffer, sizeof(buffer), "  t=%8.2f  %-3s -> %-3s  %s",
                              seam.t, from.c_str(), to.c_str(), seam.plane.c_str());
                line(buffer);
                LOG_INFO("[Seam]   t={:8.2f} m  {} -> {}  {}",
                         seam.t, from, to, seam.plane);
            }

            LOG_INFO("[Pick] {} cascade change(s) along the ray -- every one is a plane where "
                     "two volumes are drawn at different resolutions, which at AABB level is "
                     "the only place a crack can be.", out.seams.size());
        }

        out.plainText = text;
        editorUI.setPickReadout(out);
        editorUI.viewportControls().setPickMarker(ndcX, ndcY);

        if (!dropCursor) {
            LOG_INFO("[Pick] ==== end (Tool B re-marched at L{}; the cursor was left where "
                     "it was) ====", result.lod);
            return;
        }

        svoCursor.lod = runOptions.cursorLod < compute::svo::SVO_MAX_LODS
                      ? runOptions.cursorLod : 0u;

        // ASK THE G-BUFFER WHERE THIS PIXEL IS, then derive the unit from the answer.
        //
        // The rasterizer already wrote the exact world point behind this pixel; a copy of
        // that one texel is a better answer than anything a march can reconstruct, and it
        // costs the same whatever the camera is looking at. The reply lands in a frame or
        // three -- resolveWorldPosProbe() places the cursor when it does.
        pendingCursor = PendingCursorPick{};
        pendingCursor.waiting = true;
        pendingCursor.id      = ++nextProbeId;

        // WHAT TO DO IF THE PROBE SAYS SKY. Captured from the march this pick already ran,
        // because by the time the answer lands the ray is gone. The camera's own cell is
        // never what anyone meant to select, so the ray's first interesting hit stands in
        // and a pick that found nothing at all leaves the cursor where it was.
        if (result.firstWithGeometry >= 0) {
            const PickChunkRow& row = out.chunks[static_cast<size_t>(result.firstWithGeometry)];
            pendingCursor.haveFallback = true;
            pendingCursor.cx = row.cx; pendingCursor.cy = row.cy; pendingCursor.cz = row.cz;
        } else if (result.firstWithMatter >= 0) {
            const PickChunkRow& row = out.chunks[static_cast<size_t>(result.firstWithMatter)];
            pendingCursor.haveFallback = true;
            pendingCursor.cx = row.cx; pendingCursor.cy = row.cy; pendingCursor.cz = row.cz;
        } else if (!out.chunks.empty()) {
            pendingCursor.haveFallback = true;
            pendingCursor.cx = out.chunks.front().cx;
            pendingCursor.cy = out.chunks.front().cy;
            pendingCursor.cz = out.chunks.front().cz;
        }

        renderer::WorldPosProbeRequest probe;
        probe.active = true;
        probe.pixelX = out.pixelX;
        probe.pixelY = out.pixelY;
        probe.id     = pendingCursor.id;
        renderer.setWorldPosProbe(probe);

        LOG_INFO("[Pick] probe {} asked for the world position at pixel ({}, {}); the cursor "
                 "lands when the readback does.", probe.id, probe.pixelX, probe.pixelY);

        LOG_INFO("[Pick] ==== end ====");
    }

    void EditorApp::setSvoCursorFromWorld(const DirectX::XMFLOAT3& world) {
        compute::render::VoxelRenderManager* renderManager = voxelWorld.voxelRenderer();
        if (!renderManager) return;

        int32_t gx = 0, gy = 0, gz = 0;
        if (!renderManager->unitAtWorld(world, svoCursor.lod, gx, gy, gz)) {
            LOG_WARN("[Pick] the world point ({:.3f}, {:.3f}, {:.3f}) is outside the chunk "
                     "grid; the cursor was left where it was.", world.x, world.y, world.z);
            return;
        }

        svoCursor.gx = gx;
        svoCursor.gy = gy;
        svoCursor.gz = gz;
        svoCursor.active = true;
        refreshSvoCursor();
    }

    void EditorApp::resolveWorldPosProbe() {
        if (!pendingCursor.waiting) return;

        compute::render::VoxelRenderManager* renderManager = voxelWorld.voxelRenderer();
        if (!renderManager) return;

        const renderer::WorldPosProbeResult& probe = renderManager->worldPosProbe();

        // Matched by id, not merely by validity. The manager keeps the LATEST answer, so
        // without this an older probe's reply would satisfy a newer click and the cursor
        // would land on the previous pixel.
        if (!probe.valid || probe.id != pendingCursor.id) return;

        pendingCursor.waiting = false;

        if (probe.isGeometry) {
            setSvoCursorFromWorld(probe.world);

            LOG_INFO("[Pick] probe {} came back at ({:.3f}, {:.3f}, {:.3f}) -- the exact "
                     "surface behind pixel ({}, {}). The cursor is on L{} unit ({},{},{}), "
                     "derived, not marched.",
                     probe.id, probe.world.x, probe.world.y, probe.world.z,
                     probe.pixelX, probe.pixelY,
                     svoCursor.lod, svoCursor.gx, svoCursor.gy, svoCursor.gz);
        } else if (pendingCursor.haveFallback) {
            // SKY IS A REAL ANSWER, not a failure: nothing was drawn at this pixel. That
            // is exactly the case a hole presents, so the ray's own finding stands in
            // rather than the cursor refusing to move.
            setSvoCursorFromChunk(pendingCursor.cx, pendingCursor.cy, pendingCursor.cz);

            LOG_INFO("[Pick] probe {} says pixel ({}, {}) is SKY -- nothing was rasterized "
                     "there. Fell back to the ray's first interesting chunk ({},{},{}); if "
                     "the ray found matter, that gap IS the hole.",
                     probe.id, probe.pixelX, probe.pixelY,
                     pendingCursor.cx, pendingCursor.cy, pendingCursor.cz);
        } else {
            LOG_INFO("[Pick] probe {} says pixel ({}, {}) is SKY and the ray crossed nothing "
                     "worth naming; the cursor was left where it was.",
                     probe.id, probe.pixelX, probe.pixelY);
        }

        for (uint32_t step = 0; step < runOptions.cursorWalk; ++step) {
            moveSvoCursor(1, 0, 0);
        }
    }

    void EditorApp::setSvoCursorFromChunk(int32_t cx, int32_t cy, int32_t cz) {
        const uint32_t span = 1u << svoCursor.lod;
        svoCursor.gx = cx / static_cast<int32_t>(span);
        svoCursor.gy = cy / static_cast<int32_t>(span);
        svoCursor.gz = cz / static_cast<int32_t>(span);
        svoCursor.active = true;
        refreshSvoCursor();
    }

    void EditorApp::moveSvoCursor(int32_t dx, int32_t dy, int32_t dz) {
        if (!svoCursor.active) return;

        svoCursor.gx += dx;
        svoCursor.gy += dy;
        svoCursor.gz += dz;
        refreshSvoCursor();
    }

    void EditorApp::setSvoCursorLod(uint32_t lod) {
        if (lod >= compute::svo::SVO_MAX_LODS) return;
        if (lod == svoCursor.lod) return;

        // Keep the cursor over the same WORLD position across a cascade change rather than
        // the same index, or changing LOD teleports it to a different part of the map.
        const int32_t oldSpan = 1 << svoCursor.lod;
        const int32_t chunkX  = svoCursor.gx * oldSpan;
        const int32_t chunkY  = svoCursor.gy * oldSpan;
        const int32_t chunkZ  = svoCursor.gz * oldSpan;

        svoCursor.lod = lod;

        const int32_t newSpan = 1 << lod;
        svoCursor.gx = chunkX / newSpan;
        svoCursor.gy = chunkY / newSpan;
        svoCursor.gz = chunkZ / newSpan;

        refreshSvoCursor();
    }

    void EditorApp::refreshSvoCursor() {
        PickCursorReadout readout;
        SvoCursorBox      box;

        compute::render::VoxelRenderManager* renderManager = voxelWorld.voxelRenderer();
        if (!svoCursor.active || !renderManager) {
            cursorBox = renderer::CursorBoxSettings{};
            editorUI.setCursorCacheLink(EditorUI::CursorCacheLink{});
            editorUI.setPickCursor(readout);
            editorUI.viewportControls().setSvoCursor(box);
            return;
        }

        compute::svo::SvoUnitReport report;
        renderManager->describeUnit(svoCursor.lod, svoCursor.gx, svoCursor.gy, svoCursor.gz,
                                    report);

        const compute::svo::UnitGridSpace space =
            compute::svo::unitGridSpaceOf(renderManager->getWorldConfig(), svoCursor.lod);

        readout.lod   = svoCursor.lod;
        readout.gridX = space.gx;
        readout.gridY = space.gy;
        readout.gridZ = space.gz;
        readout.liveCascades = compute::svo::SVO_MAX_LODS;
        if (context.queryDensityArenaMetrics) {
            const core::DensityArenaMetrics metrics = context.queryDensityArenaMetrics();
            if (metrics.available && metrics.liveCascades > 0) {
                readout.liveCascades = metrics.liveCascades;
            }
        }

        if (!report.valid) {
            // Off the edge of the unit grid. Clamp back so the cursor cannot be walked
            // into nothing and then be unrecoverable.
            svoCursor.gx = std::clamp(svoCursor.gx, 0, static_cast<int32_t>(space.gx) - 1);
            svoCursor.gy = std::clamp(svoCursor.gy, 0, static_cast<int32_t>(space.gy) - 1);
            svoCursor.gz = std::clamp(svoCursor.gz, 0, static_cast<int32_t>(space.gz) - 1);

            renderManager->describeUnit(svoCursor.lod, svoCursor.gx, svoCursor.gy,
                                        svoCursor.gz, report);
        }

        if (!report.valid) {
            cursorBox = renderer::CursorBoxSettings{};
            editorUI.setCursorCacheLink(EditorUI::CursorCacheLink{});
            editorUI.setPickCursor(readout);
            editorUI.viewportControls().setSvoCursor(box);
            return;
        }

        readout.valid = true;
        readout.gx = report.gx; readout.gy = report.gy; readout.gz = report.gz;
        readout.unitIdx     = report.unitIdx;
        readout.anchorMacro = report.anchorMacro;
        readout.anchorCx = report.anchorCx;
        readout.anchorCy = report.anchorCy;
        readout.anchorCz = report.anchorCz;
        readout.spanChunks = report.spanChunks;

        readout.aabbMin[0] = report.aabbMin.x;
        readout.aabbMin[1] = report.aabbMin.y;
        readout.aabbMin[2] = report.aabbMin.z;
        readout.aabbMax[0] = report.aabbMax.x;
        readout.aabbMax[1] = report.aabbMax.y;
        readout.aabbMax[2] = report.aabbMax.z;
        readout.sizeMetres = report.aabbMax.x - report.aabbMin.x;

        readout.csgPrims        = report.csgPrimitives;
        readout.vistaOccupied   = report.vistaOccupied;
        readout.meshedEmpty     = report.meshedEmpty;
        readout.densityResident = report.densityResident;
        readout.groupStored     = report.groupStoredRun;
        readout.groupResolved   = report.groupResolvedRun;
        readout.groupVertices   = report.groupVertices;
        readout.anchorRecordFound = report.anchorRecordFound;
        readout.storedMask   = report.storedMask;
        readout.resolvedMask = report.resolvedMask;
        readout.distanceMetres = report.distanceMetres;
        readout.desiredLod     = report.desiredLod;

        for (uint32_t level = 0; level < compute::svo::SVO_MAX_LODS; ++level) {
            readout.cascadeStored[level]   = report.cascadeStored[level];
            readout.cascadeResolved[level] = report.cascadeResolved[level];
            readout.cascadeVertices[level] = report.cascadeVertices[level];
            readout.cascadeDensity[level]  = report.cascadeDensity[level];
            readout.cascadeEmpty[level]    = report.cascadeEmpty[level];
            readout.cascadeUnitIdx[level]  = report.cascadeUnitIdx[level];
        }

        readout.queueNeeded     = report.queueNeeded;
        readout.queueAdding     = report.queueAdding;
        readout.queueEvicting   = report.queueEvicting;
        readout.queueBatching   = report.queueBatching;
        readout.queueGuaranteed = report.queueGuaranteed;

        readout.journalKnown     = report.journalKnown;
        readout.journalBatched   = report.journalBatched;
        readout.journalPublished = report.journalPublished;
        readout.journalEmpty     = report.journalEmpty;
        readout.journalEvicted   = report.journalEvicted;
        readout.journalBudgetEvicted = report.journalBudgetEvicted;
        readout.journalWithheld  = report.journalWithheld;
        readout.journalAllocFail = report.journalAllocFail;
        readout.journalRefused   = report.journalRefused;
        readout.journalVertices  = report.journalVertices;

        char text[1400] = {};
        std::snprintf(text, sizeof(text),
            "SVO CURSOR\n"
            "  L%u unit (%d,%d,%d) index %u, spans %u chunk(s) = %.2f m\n"
            "  anchor chunk (%d,%d,%d) macro %u\n"
            "  box  %.3f, %.3f, %.3f  ->  %.3f, %.3f, %.3f\n"
            "  csgPrims %u | density %s | AST %s | meshedEmpty %s\n"
            "  run %s%s, %u vertices at L%u\n"
            "  record at the anchor %s, stored 0x%03x resolved 0x%03x\n"
            "  %.1f m from the eye; the bands want L%u there\n",
            report.lod, report.gx, report.gy, report.gz, report.unitIdx,
            report.spanChunks, readout.sizeMetres,
            report.anchorCx, report.anchorCy, report.anchorCz, report.anchorMacro,
            report.aabbMin.x, report.aabbMin.y, report.aabbMin.z,
            report.aabbMax.x, report.aabbMax.y, report.aabbMax.z,
            report.csgPrimitives,
            report.densityResident ? "resident" : "MISSING",
            report.vistaOccupied ? "SOLID" : "empty",
            report.meshedEmpty ? "yes" : "no",
            report.groupStoredRun ? "stored" : "none",
            report.groupResolvedRun ? " + resolved" : "",
            report.groupVertices, report.lod,
            report.anchorRecordFound ? "yes" : "NO",
            report.storedMask, report.resolvedMask,
            report.distanceMetres, report.desiredLod);
        readout.plainText = text;

        box.active = true;
        box.min[0] = report.aabbMin.x; box.min[1] = report.aabbMin.y; box.min[2] = report.aabbMin.z;
        box.max[0] = report.aabbMax.x; box.max[1] = report.aabbMax.y; box.max[2] = report.aabbMax.z;

        // Colour is the answer at a glance: green drawable, grey measured empty, amber
        // density but nothing to draw, red nothing at all.
        box.tint = report.groupResolvedRun ? 1u
                 : report.meshedEmpty      ? 3u
                 : report.densityResident  ? 2u
                                           : 0u;

        char label[128] = {};
        if (report.groupResolvedRun) {
            std::snprintf(label, sizeof(label), "L%u (%d,%d,%d)  %.1f m  %u verts",
                          report.lod, report.gx, report.gy, report.gz,
                          readout.sizeMetres, report.groupVertices);
        } else {
            std::snprintf(label, sizeof(label), "L%u (%d,%d,%d)  %.1f m  %s",
                          report.lod, report.gx, report.gy, report.gz, readout.sizeMetres,
                          report.meshedEmpty ? "measured empty"
                                             : (report.densityResident ? "density, no run"
                                                                       : "nothing"));
        }
        box.label = label;

        // Same four answers as the label's colour, for the pass that draws the wireframe.
        static constexpr float kTints[4][3] = {
            { 0.92f, 0.35f, 0.35f },
            { 0.43f, 0.92f, 0.51f },
            { 1.00f, 0.76f, 0.31f },
            { 0.59f, 0.61f, 0.65f },
        };
        const uint32_t tint = box.tint < 4 ? box.tint : 0u;

        cursorBox.enabled = true;
        cursorBox.boxMin  = report.aabbMin;
        cursorBox.boxMax  = report.aabbMax;
        cursorBox.color   = DirectX::XMFLOAT4(kTints[tint][0], kTints[tint][1],
                                              kTints[tint][2], 1.0f);

        renderManager->logUnitPick(report);

        // VIEWPORT -> MEMORY. The panels highlight this address; they are told it rather
        // than reaching for a cursor, which is what keeps them free of engine pointers.
        EditorUI::CursorCacheLink link;
        link.active      = true;
        link.lod         = report.lod;
        link.anchorCx    = report.anchorCx;
        link.anchorCy    = report.anchorCy;
        link.anchorCz    = report.anchorCz;
        link.anchorMacro = report.anchorMacro;
        editorUI.setCursorCacheLink(link);

        editorUI.setPickCursor(readout);
        editorUI.viewportControls().setSvoCursor(box);
    }

    renderer::CursorBoxSettings EditorApp::cursorBoxForRenderer() const {
        renderer::CursorBoxSettings live = cursorBox;
        live.depthTest = editorUI.pickCursorDepthTest();
        return live;
    }

    renderer::DebugBoxSettings EditorApp::toroidalBoxesForRenderer() {
        // NOTHING AT ALL WHILE THE PANEL IS SHUT. The snapshot walks a few hundred cells and
        // the box build allocates two vectors; neither is expensive, and both are pure
        // waste on the overwhelming majority of frames.
        if (!editorUI.wantsToroidalSnapshot()) return renderer::DebugBoxSettings{};

        ToroidalCacheView view;
        voxelWorld.snapshotToroidalCache(view);
        editorUI.setToroidalCacheView(std::move(view));

        // The camera EYE, not the pivot: the slice modes cut a plane through where the
        // viewer is standing, which is the only plane whose contents they can be sure the
        // viewer is looking at.
        const DirectX::XMFLOAT3 eye = camera.getPosition();

        return buildToroidalDebugBoxes(editorUI.toroidalCacheView(),
                                       editorUI.toroidalCacheSettings(), eye);
    }

    void EditorApp::fireUnitProbe(uint64_t frameCount) {
        compute::render::VoxelRenderManager* renderManager = voxelWorld.voxelRenderer();
        if (!renderManager) return;

        probeFired = true;

        const uint32_t lod = runOptions.probeLod < compute::svo::SVO_MAX_LODS
                           ? runOptions.probeLod : 0u;

        int32_t gx = runOptions.probeX;
        int32_t gy = runOptions.probeY;
        int32_t gz = runOptions.probeZ;

        if (runOptions.probeIsChunk) {
            // A unit at L spans 2^L chunks per axis, so the chunk the readout printed is
            // somewhere inside the unit rather than the unit itself.
            const int32_t span = 1 << lod;
            gx /= span; gy /= span; gz /= span;

            LOG_INFO("[UnitProbe] chunk ({},{},{}) at L{} is unit ({},{},{}).",
                     runOptions.probeX, runOptions.probeY, runOptions.probeZ, lod,
                     gx, gy, gz);
        }

        LOG_INFO("[UnitProbe] ==== isolating L{} unit ({},{},{}) at frame {} ====",
                 lod, gx, gy, gz, frameCount);

        // Park the cursor on it too: the same box, the same readout, and a wireframe
        // around it in the viewport when someone watches the run.
        svoCursor.lod = lod;
        svoCursor.gx = gx; svoCursor.gy = gy; svoCursor.gz = gz;
        svoCursor.active = true;
        refreshSvoCursor();

        renderManager->probeUnitCascades(lod, gx, gy, gz,
                                         runOptions.probeFinestLod < lod
                                             ? runOptions.probeFinestLod : lod);

        LOG_INFO("[UnitProbe] ==== end ====");
    }

    void EditorApp::pollSvoCursorKeys() {
        if (!svoCursor.active) return;
        if (!editorUI.viewportControls().isPickMode()) return;

        auto& keys = editorUI.shortcuts();
        const int dx = int(keys.consume(EditorAction::CursorRight)) - int(keys.consume(EditorAction::CursorLeft));
        const int dy = int(keys.consume(EditorAction::CursorUp)) - int(keys.consume(EditorAction::CursorDown));
        const int dz = int(keys.consume(EditorAction::CursorForward)) - int(keys.consume(EditorAction::CursorBack));

        if (dx == 0 && dy == 0 && dz == 0) return;
        moveSvoCursor(dx, dy, dz);
    }

    void EditorApp::routeCacheSelection() {
        EditorUI::CacheSelectionRequest selection;
        if (!editorUI.consumeCacheSelection(selection)) return;
        if (!selection.wanted) return;

        // A cache block names a CHUNK and a cascade; the cursor addresses a UNIT. Setting
        // the cascade first matters: setSvoCursorFromChunk divides by the span of whatever
        // cascade is current, so doing it the other way lands on the wrong unit.
        svoCursor.lod = selection.lod < compute::svo::SVO_MAX_LODS ? selection.lod : 0u;
        setSvoCursorFromChunk(selection.cx, selection.cy, selection.cz);

        LOG_INFO("[Pick] {} selected L{} chunk ({},{},{}); the 3D cursor moved to unit "
                 "({},{},{}).",
                 selection.source, svoCursor.lod, selection.cx, selection.cy, selection.cz,
                 svoCursor.gx, svoCursor.gy, svoCursor.gz);
    }

    void EditorApp::routePickerRequests() {
        // Before the panel's own requests: a probe that landed this frame is answering a
        // click from an earlier one, and letting a fresh keypress move the cursor first
        // would have the reply immediately drag it back.
        resolveWorldPosProbe();

        routeCacheSelection();

        PickerRequest request;
        if (!editorUI.consumePickerRequest(request)) return;

        switch (request.kind) {
        case PickerRequest::Kind::SetLod:
            setSvoCursorLod(request.lod);
            break;
        case PickerRequest::Kind::Move:
            moveSvoCursor(request.dx, request.dy, request.dz);
            break;
        case PickerRequest::Kind::SetCoord:
            svoCursor.gx = request.gx;
            svoCursor.gy = request.gy;
            svoCursor.gz = request.gz;
            refreshSvoCursor();
            break;
        case PickerRequest::Kind::Clear:
            svoCursor = SvoCursor{};
            refreshSvoCursor();
            break;
        case PickerRequest::Kind::SetRayLod:
            // Same ray, coarser grid. Re-marched rather than filtered, and the cursor is
            // left alone -- changing which cascade you are TRACING is not a new pick.
            rayLod = request.lod < compute::svo::SVO_MAX_LODS ? request.lod : 0u;
            if (havePickNdc) {
                firePick(lastPickNdcX, lastPickNdcY, false);
            } else {
                LOG_INFO("[Pick] Tool B is now marching L{}; pick a pixel to trace it.",
                         rayLod);
            }
            break;
        case PickerRequest::Kind::None:
            break;
        }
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
#endif

    void EditorApp::updateCamera(uint64_t frameIndex) {
        const ImGuiIO& io = ImGui::GetIO();
        const auto start = camera.getPosition();
        auto constrain = [&](bool driven) {
#ifdef VOXEL_DX12_ONLY
            contact.update(nativeDevice(), scene, camera, {start.x,start.y,start.z}, io.DeltaTime, driven, {});
#else
            contact.update(voxelWorld.cudaManager(), scene, camera, {start.x,start.y,start.z},
                           io.DeltaTime, driven, contact.active() ? physicsRuntime.collisionDemand()
                                                                : std::vector<physics::DemandBody>{});
#endif
        };
        const ViewportState& viewport = editorUI.viewport();

        if (runOptions.headless) {
            camera.setViewportSize(runOptions.headlessWidth, runOptions.headlessHeight);
        } else {
            camera.setViewportSize(viewport.width, viewport.height);
        }

        // Replay first: a trace someone explicitly loaded is a more specific instruction
        // than the headless route, and letting the route win would leave the replay with
        // no way to be exercised unattended at all.
#ifdef VOXEL_DX12_ONLY
        if (driving.externalCamera()) {
            cameraDrag=CameraDrag::None;
            editorUI.setCameraDrivenElsewhere(true,"Eject with F8 to inspect the vehicle.");
            renderer.setGrassSettings(editorUI.grassSettings());
            renderer.setCamera(camera.getViewMatrix(),camera.getProjectionMatrix());
            renderer.setGridSettings(editorUI.gridSettings());
            renderer.setViewMode(editorUI.viewportControls().renderMode());
            return;
        }
        constexpr bool replayDriven = false;
#else
        const bool replayDriven   = applyTraceReplay();
#endif
        const bool headlessDriven = !replayDriven && applyHeadlessCamera(frameIndex);

        editorUI.setCameraDrivenElsewhere(
            headlessDriven || replayDriven,
            headlessDriven ? "The headless route owns the camera on this run."
                           : "A geometry trace replay owns the camera. Close the trace in the "
                             "viewport's Trace menu to fly manually again.");

        renderer.setGrassSettings(editorUI.grassSettings());
        if (headlessDriven || replayDriven) {
            if (replayDriven) contact.suspendReplay();
            else constrain(true);
            cameraDrag = CameraDrag::None;
            editorUI.viewportControls().setFlySpeed(camera.getFlySpeed());
            renderer.setCamera(camera.getViewMatrix(), camera.getProjectionMatrix());
            renderer.setGridSettings(editorUI.gridSettings());
#ifndef VOXEL_DX12_ONLY
            renderer.setCursorBox(cursorBoxForRenderer());
            renderer.setDebugBoxes(toroidalBoxesForRenderer());
#endif
            renderer.setViewMode(editorUI.viewportControls().renderMode());
            return;
        }

        const auto& keys = editorUI.shortcuts();
        if (keys.blocksNavigation() || viewport.gizmoActive) cameraDrag = CameraDrag::None;
        if ((cameraDrag == CameraDrag::Look && !ImGui::IsMouseDown(ImGuiMouseButton_Right)) ||
            (cameraDrag == CameraDrag::Pan  && !ImGui::IsMouseDown(ImGuiMouseButton_Middle))) {
            cameraDrag = CameraDrag::None;
        }

        if (!keys.blocksNavigation() && cameraDrag == CameraDrag::None && viewport.hovered && !viewport.gizmoActive) {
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
            const auto flight = EditorInputManager::flight();
            camera.fly(flight.right, flight.up, flight.forward, io.DeltaTime, flight.fast);
        }

        if (!viewport.gizmoActive && !keys.blocksNavigation() && !keys.wheelConsumed() && viewport.hovered && io.MouseWheel != 0.0f) {
            camera.adjustSpeed(io.MouseWheel);
        }
        contact.drawPanel(keys.labelFor(EditorAction::ToggleTerrainContact));
        constrain(false);
        editorUI.viewportControls().setFlySpeed(camera.getFlySpeed());

        renderer.setCamera(camera.getViewMatrix(), camera.getProjectionMatrix());
        renderer.setGridSettings(editorUI.gridSettings());
#ifndef VOXEL_DX12_ONLY
        renderer.setCursorBox(cursorBoxForRenderer());
        renderer.setDebugBoxes(toroidalBoxesForRenderer());
#endif

        renderer.setViewMode(editorUI.viewportControls().renderMode());
    }

#ifndef VOXEL_DX12_ONLY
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

    void EditorApp::dumpProfileReport() {
        if (runOptions.profileDumpPath.empty()) return;

        // Taken before the ring can turn over any further, and only once: the path is
        // cleared so a second exit path cannot overwrite the first one's report.
        const std::string path = runOptions.profileDumpPath;
        runOptions.profileDumpPath.clear();

        if (core::Profiler::get().writeReport(path)) {
            LOG_INFO("[Editor] --profile-dump: wrote '{}'.", path);
        } else {
            LOG_ERROR("[Editor] --profile-dump: could not write '{}'.", path);
        }
    }

    void EditorApp::run() {
        uint64_t frameCount = 0;
#ifdef VOXEL_DX12_ONLY
        McpDispatcher commands(*this);
        McpTransport transport;
        if (const auto* instance = std::getenv("ISOLITH_MCP_INSTANCE")) {
            try { transport.start(instance); }
            catch (const std::exception& e) {
                LOG_ERROR("[MCP] {}", e.what());
                bootStage = BootStage::Failed;
                return;
            }
        }
        ParameterReplay parameters;
#endif
        SplineReplay splineReplay;
        SplineGizmoReplay gizmoReplay;

#ifndef VOXEL_DX12_ONLY
        // The shared fence's timeline, which is NOT the frame counter. Coupling them made a
        // frame that presented without extracting leave the queue waiting on a value CUDA
        // never produced; this advances only by what was actually signalled.
        uint64_t simTimeline = 0;
#endif

        const auto bootDeadline = std::chrono::steady_clock::now() + kBootTimeout;

        bool sawVoxelizeStart = false;
        bool saving = false;

#ifdef VOXEL_DX12_ONLY
        ResizeReplay resizeReplay;
        const bool exerciseResize=core::graphicsOption("ISOLITH_GEO_RESIZE_TEST",0,0,1)!=0;
#else
        constexpr bool exerciseResize=false;
#endif
        while (mainWindow.processMessages()) {
            const auto clockUs=[] {
                return std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
            };
            auto inputUs=clockUs();
            // Opens the frame's slot in the ring. Everything below is measured against
            // this instant, and the GPU halves name this frame index when their results
            // come back two or three frames from now.
            core::Profiler::get().beginFrame(frameCount);

            {
                PROFILE_CPU("Command queue");
                context.executeCommands();
            }

#ifdef VOXEL_DX12_ONLY
            if (exerciseResize) resizeReplay.window(mainWindow.getHandle(),frameCount);
            if (!bootBusy() && std::getenv("ISOLITH_PRESENT_FLIGHT")) {
                HWND hwnd=mainWindow.getHandle();
                if (frameCount==15 || frameCount==132 || frameCount==244 || frameCount==320)
                    PostMessage(hwnd,WM_SYSCOMMAND,SC_MAXIMIZE,0);
                if (frameCount==91 || frameCount==206 || frameCount==288)
                    PostMessage(hwnd,WM_SYSCOMMAND,SC_RESTORE,0);
                if (frameCount==103 || frameCount==219) {
                    RECT r{0,0,902,frameCount==103?900:523};
                    AdjustWindowRectEx(&r,GetWindowLong(hwnd,GWL_STYLE),FALSE,GetWindowLong(hwnd,GWL_EXSTYLE));
                    SetWindowPos(hwnd,nullptr,0,0,r.right-r.left,r.bottom-r.top,SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE);
                }
            }
#endif
            if (mainWindow.getIsMinimized() || mainWindow.getIsResizing()) {
                core::Profiler::get().endFrame();
                Sleep(10);
                continue;
            }

            {
                PROFILE_CPU("Assets::update");
                renderer.updateAssets();
            }

            if (bootBusy()) {
                tickBoot();
                if (failedToBoot()) break;

                renderer.beginFrame();
                drawLoadingOverlay();

                if (!renderer.renderLoadingFrame()) {
                    LOG_ERROR("[Editor] Present failed while loading{} -- shutting down.",
                              renderer.isDeviceLost() ? " (device lost)" : "");
                    bootStage = BootStage::Failed;
                    break;
                }

                inputManager.update();

                if (editorUI.wantsExit()) PostQuitMessage(0);

                if (std::chrono::steady_clock::now() >= bootDeadline) {
                    LOG_ERROR("[Editor] Startup timed out after {} minutes.", kBootTimeout.count());
                    bootStage = BootStage::Failed;
                    break;
                }
                core::Profiler::get().endFrame();
                continue;
            }

#ifdef VOXEL_DX12_ONLY
            commands.tick();
            if (frameCount) transport.pump([&](const nlohmann::json& request) { return commands.dispatch(request); });
#endif
            {
                if (frameCount == 30 && !runOptions.switchScene.empty())
                    scene.beginOpen(runOptions.switchScene);
                PROFILE_CPU("Scene::resolveAssets");
                scene.resolveAssets();
            }

#ifndef VOXEL_DX12_ONLY
            if (playPending && !scene.hasPendingAssets()) {
                playPending = false;
                enterPlayMode();
            }
#endif

            {
                if (runOptions.exerciseSplines) {
                    auto& viewport = editorUI.viewportControls();
                    if (frameCount==12) {
                        scene.clearSelection();
                        viewport.setSculptMode(false);
                        ImGui::SetWindowFocus("Viewport");
                    }
                    const SplineGesture gesture{int(frameCount)};
                    const auto point = runOptions.exerciseSplineGizmos && frameCount>=SplineGesture::setup
                        ? gizmoReplay.cursor(gesture,scene,undoHistory,camera,viewport)
                        : SplineReplay::cursor(int(frameCount),viewport.imageOrigin(),viewport.imageExtent());
                    renderer.replaySplines(point,frameCount);
                    inputUs = clockUs();
                }
                if (runOptions.exerciseShortcuts || runOptions.exerciseCamera) {
                    const auto& viewport = editorUI.viewportControls();
                    auto o = viewport.imageOrigin(), s = viewport.imageExtent();
                    renderer.replayShortcuts({o.x + s.x * .5f, o.y + s.y * .5f}, frameCount, runOptions.exerciseCamera);
                }
                const bool live=!runOptions.liveSculpt.empty();
                const auto press=runOptions.sculptStart;
                const auto release=press+(live?110u:13u);
                if (!runOptions.strokeReplay.empty()) {
                    const StrokeReplay replay{runOptions.strokeReplay, int(frameCount)-int(press)};
                    const auto& viewport=editorUI.viewportControls();
                    auto o=viewport.imageOrigin(), s=viewport.imageExtent();
                    const auto f=replay.tick;
                    const float t=std::clamp(float(f)/109.f,0.f,1.f);
                    const bool outside=(replay.route=="outside" || replay.route=="outside-release") && replay.gap();
                    const ImVec2 point{o.x+s.x*(outside ? -0.02f : f < -15 ? .5f : .46f+t*.13f),o.y+s.y*.5f};
                    if (f>=-30 && f<=-12)
                        LOG_INFO("[StrokeSetup] tick={} focused={} hovered={} available={} sculpt={} ready={} tool={}",
                                 f,viewport.state().focused,viewport.state().hovered,viewport.canSculpt(),viewport.isSculptMode(),
                                 terrainPanel.brushReady(),terrainPanel.toolId());
                    if (f==-2 && replay.route=="focus") ImGui::SetWindowFocus("Sculpt Brushes");
                    if (f==-8 && replay.route=="direct" && terrainPanel.toolId()!="Sculpt.Smooth") {
                        LOG_ERROR("[StrokeSetup] Smooth shortcut failed");
                        bootStage=BootStage::Failed;
                        break;
                    }
                    if (f==-8 && replay.route=="direct")
                        terrainPanel.configureClayReplay(runOptions.clayAlpha,runOptions.clayRadius,runOptions.captureDir,true);
                    if (f==-13 && replay.route!="height" && terrainPanel.toolId()!="Sculpt.ClayBuild") {
                        LOG_ERROR("[StrokeSetup] Clay Build shortcut failed");
                        bootStage=BootStage::Failed;
                        break;
                    }
                    if (f==-13 && replay.route!="height")
                        terrainPanel.configureClayReplay(runOptions.clayAlpha,runOptions.clayRadius,runOptions.captureDir);
                    // Look away from the terrain, exercising the real picker on empty space.
                    if (replay.route=="docked" && f==78)
                        camera.setPose(camera.getPosition(),0.f,runOptions.headlessPitch,camera.getFocusDistance());
                    if (replay.sky())
                        camera.setPose(camera.getPosition(),0.f,-1.45f,camera.getFocusDistance());
                    renderer.replayStroke(point,replay);
                    inputUs=clockUs();
                    if (f>=-28 && f<=238) {
                        LOG_INFO("[SculptInput] {} mouse {:.2f} {:.2f} left {}",frameCount,point.x,point.y,replay.down());
                        if (auto edits=editsOf(scene.registry()); edits && (f==-1 || f==153 || f==198 || f==238))
                            LOG_INFO("[StrokeState] tick={} generation={} pages={} busy={}",f,edits->terrain().generation(),
                                     edits->terrain().stats().pages,terrainPanel.busy());
                    }
                } else if (runOptions.exerciseSculpt && frameCount>=press-20 && frameCount<=release+(live?20u:17u)) {
                    if (live && frameCount==press-20)
                        terrainPanel.setReplayBrush(runOptions.liveSculpt.find("voxel")!=std::string::npos);
                    if (live && frameCount==release && runOptions.liveSculpt.find("cancel-")==0)
                        terrainPanel.cancelStroke();
                    const auto& viewport=editorUI.viewportControls();
                    auto o=viewport.imageOrigin(), s=viewport.imageExtent();
                    const float t=std::clamp((float(frameCount)-float(press))/(live?109.f:12.f),0.f,1.f);
                    const ImVec2 point{o.x+s.x*(runOptions.stationarySculpt ? .5f : .47f+t*.06f),o.y+s.y*.5f};
                    const bool down=frameCount>=press && frameCount<release;
                    inputUs=clockUs();
                    const bool clay=runOptions.clayAlpha>=0;
                    if (clay && frameCount==press-10)
                        terrainPanel.configureClayReplay(runOptions.clayAlpha,runOptions.clayRadius,runOptions.captureDir);
                    renderer.replayMouse(point,down,clay && frameCount==press-14,
                                         clay && runOptions.clayCut && frameCount>=press-2 && frameCount<release);
                    LOG_INFO("[SculptInput] {} mouse {:.2f} {:.2f} left {}",frameCount,point.x,point.y,down);
                }
#ifdef VOXEL_DX12_ONLY
                if (collection::testing()) collection::replayInput(renderer,int(frameCount+1));
                else if (sectionReplay().enabled()) sectionReplay().input(frameCount,renderer,editorUI.viewportControls());
                if (runOptions.headless) driving.enqueueKeys(frameCount);
                if (exerciseResize) resizeReplay.input(renderer,editorUI.viewportControls(),frameCount);
                if(ParameterReplay::mode()) {
                    inputUs=clockUs();
                    parameters.input(frameCount,scene,undoHistory,camera,editorUI.viewportControls(),renderer);
                }
#endif
                PROFILE_CPU_LANE(core::ProfileLane::Render, "Renderer::beginFrame");
                renderer.beginFrame();
            }

            editorUI.setSceneTexture(renderer.getSceneTextureId());
#ifdef VOXEL_DX12_ONLY
            DriveAction driveAction=DriveAction::None;
            if(driving.frame.running && scene.currentPath().empty() && !driving.settings.track)
                driving.stop(camera);
            editorUI.setMode(driving.frame.possessed?EditorMode::Play:EditorMode::Edit);
#endif

            {
                PROFILE_CPU("Editor UI (build)");
                terrainPanel.prepareInput(scene,runOptions.exerciseSculpt);
                EditorContext input;
                input.frame = frameCount;
#ifdef VOXEL_DX12_ONLY
                input.captured=driving.frame.possessed;
#endif
                input.busy = terrainPanel.busy() || terrainScript.busy();
                input.brushReady = terrainPanel.brushReady();
                input.tool = terrainPanel.toolId();
                if(const auto title=wave6::readout::label())
                    drawFlightPlayer(renderer.getSceneTextureId(),title,mainWindow.getHandle());
                else editorUI.render(camera.getViewMatrix(), camera.getProjectionMatrix(), input);
#ifdef VOXEL_DX12_ONLY
                if((!runOptions.headless || driving.ui.replayKeys) && !wave6::readout::label()) {
                    auto& panel=editorUI.viewportControls();
                    driving.ui.viewport(panel.imageOrigin(),editorUI.viewport().isVisible()?panel.imageExtent():ImVec2{},editorUI.viewport().hovered);
                    driveAction=driving.ui.draw(driving.settings,driving.frame,camera);
                    if((input.busy || scene.fileBusy()) && !driving.frame.running) driveAction=DriveAction::None;
                }
#endif
                // --exit-after-frame selects headless even for a UI layout replay.
                if (!runOptions.headless || collection::testing()) voxelizeService.drawLayers();
            }

#ifdef ENGINE_EDITOR
            {
                PROFILE_CPU("Editor actions");
#ifndef VOXEL_DX12_ONLY
                processAssetRequests();
#endif
                if (!brushDispatch) {
#ifdef VOXEL_DX12_ONLY
                    auto* brushDevice=nativeDevice();
#else
                    auto* brushDevice=voxelWorld.cudaManager();
#endif
                    if (std::getenv("ISOLITH_VALIDATE_BRUSHES") && !validateBrushKernels(brushDevice))
                        throw std::runtime_error("Brush reference validation failed");
                    brushDispatch=compute::svo::makeTerrainDispatch(brushDevice,renderer.getDevice()->integratedProfile());
                }
                if (runOptions.terrainScript.empty()) {
#ifdef VOXEL_DX12_ONLY
                    if(!driving.frame.possessed)
#endif
                        processSculptInput(frameCount,inputUs);
                }
                else if (frameCount >= 12 && !scene.fileBusy() && voxelWorld.snapshotReady()) {
                    try {
                        auto& eye=runOptions.headlessEye;
                        const DirectX::XMFLOAT3 prior{eye[0],eye[1],eye[2]};
#ifdef VOXEL_DX12_ONLY
                        terrainScript.geometryDevice = nativeDevice();
#endif
                        if (terrainScript.tick(runOptions.terrainScript,frameCount,runOptions.headlessEye,scene,[this](bool live) { return terrainSampler(live); },brushDispatch,
                            [this](const std::vector<uint64_t>& ids) {
                                voxelizeService.setBakeRoots(ids);
                                editorUI.confirmVoxelizeWithoutPrompting(ids.front());
                            }, undoHistory, editorUI.hierarchy()))
                            runOptions.terrainScript.clear();
#ifdef VOXEL_DX12_ONLY
                        if (std::exchange(terrainScript.previewGeometry,false))
                            editorUI.geometryPanel.inspectAssets();
#endif
                        // Replay a requested pose through the same controller as viewport
                        // navigation. Headless runs apply their poses in applyHeadlessCamera.
                        if (!runOptions.headless && (eye[0]!=prior.x || eye[1]!=prior.y || eye[2]!=prior.z))
                            camera.setPose({eye[0],eye[1],eye[2]},terrainScript.yaw.value_or(camera.getYaw()),
                                           terrainScript.pitch.value_or(camera.getPitch()),camera.getFocusDistance());
                    } catch (const std::exception& e) {
                        LOG_ERROR("[TerrainScript] {}", e.what());
                        bootStage=BootStage::Failed;
                        break;
                    }
                }

#ifdef VOXEL_DX12_ONLY
                auto& library=geometryLibrary(scene);
                editorUI.contentBrowser().syncGeometry(library);
                const bool geometryReplay=sectionReplay().enabled() && std::getenv("ISOLITH_PLACER_INPUT") &&
                    std::getenv("ISOLITH_GEO_DIRECT");
                if(geometryReplay && frameCount==28) {
                    const bool wantSolid=!std::getenv("ISOLITH_GEO_STATIC");
                    auto entry=std::find_if(library.assets.begin(),library.assets.end(),
                        [wantSolid](const auto& item){return item.second->solid==wantSolid;});
                    if(entry==library.assets.end() || !editorUI.contentBrowser().selectGeometry(entry->first,true))
                        throw std::runtime_error("Imported mesh absent in Asset Manager");
                }
                if(geometryReplay && (frameCount==32 || frameCount==66)) placer.replayTransform(frameCount==66);
                if(frameCount==28 && sectionReplay().enabled() && std::getenv("ISOLITH_PLACER_INPUT") &&
                   std::getenv("ISOLITH_GEO_PLACER_MESH"))
                    editorUI.hierarchy().droppedAsset="file://assets/DamagedHelmet.gltf";
                placer.tick(scene,undoHistory,camera,editorUI.viewportControls(),editorUI.contentBrowser(),
                    editorUI.hierarchy().droppedAsset,
                    *renderer.getAssets(),editorUI.shortcuts(),editorUI.hierarchy().modelQuery.capture,
                    terrainPanel.busy() || (!geometryReplay && !runOptions.terrainScript.empty()) || editorUI.mode()!=EditorMode::Edit);
#endif
#ifdef VOXEL_DX12_ONLY
                if(!driving.frame.possessed)
#endif
                    processEditorActions();
#ifdef VOXEL_DX12_ONLY
                parameters.check(frameCount,scene,undoHistory,editorUI.viewportControls());
                if(sectionReplay().enabled() && std::getenv("ISOLITH_PLACER_INPUT") &&
                   (frameCount==132 || frameCount==139 || frameCount==146))
                    LOG_INFO("[Placer] frame={} history={} selection={}",frameCount,undoHistory.depth(),scene.hasSelection());
#endif
                if (runOptions.exerciseCamera && frameCount == 40) {
                    LOG_INFO("[CameraReplay] L mode={} F6 requested={}", gCameraLight.mode, contact.active());
                    if (!gCameraLight.mode || !contact.active())
                        throw std::runtime_error("Expected camera light and contact after L and F6");
                }
                if (runOptions.exerciseSplines) {
                    const auto& tool = editorUI.hierarchy().splines;
                    const bool extended = runOptions.exerciseSplineGizmos && frameCount>=SplineGesture::setup;
                    const bool passed = extended
                        ? gizmoReplay.check({int(frameCount)},scene,undoHistory,tool.active(),tool.dragging())
                        : splineReplay.check(int(frameCount),scene,tool.active(),tool.dragging());
                    if (!passed) {
                        LOG_ERROR("[SplineReplay] Input check failed at frame {} active={} dragging={} samples={}",
                                  frameCount,tool.active(),tool.dragging(),splineReplay.samples);
                        bootStage = BootStage::Failed;
                        break;
                    }
                    if (extended && frameCount+1==SplineGesture::end)
                        LOG_INFO("[SplineGizmo] PASS {} trials. Stress samples={} contact={}",
                                 SplineGesture::count,gizmoReplay.samples,contact.active());
                    if (frameCount==131)
                        LOG_INFO("[SplineReplay] PASS placement, drag, undo/redo, loop, reverse, delete. Samples={}",
                                 splineReplay.samples);
                }
                if (runOptions.exerciseShortcuts && (frameCount == 44 || frameCount == 60 ||
                    frameCount == 84 || frameCount == 94 || frameCount == 99 || frameCount == 105 || frameCount == 124)) {
                    const auto& keys = editorUI.shortcuts();
                    const auto tool = terrainPanel.toolId();
                    LOG_INFO("[ShortcutReplay] frame={} tool={} modal={} stroke={} invert={} smooth={}", frameCount,
                             tool, int(keys.modal()), keys.strokeDown(), keys.active(EditorAction::Invert),
                             keys.active(EditorAction::TemporarySmooth));
                    if (!shortcutReplay::check(int(frameCount), keys, tool, terrainPanel.busy(), terrainPanel.brush())) {
                        LOG_ERROR("[ShortcutReplay] Unexpected command state");
                        bootStage = BootStage::Failed;
                        break;
                    }
                }
            }
#endif

            {
                PROFILE_CPU("Play mode + camera");
#ifndef VOXEL_DX12_ONLY
                updatePlayMode(ImGui::GetIO().DeltaTime);
#else
                driving.tick(nativeDevice(),*renderer.getAssets(),scene,camera,driveAction,ImGui::GetIO().DeltaTime,
                             frameCount,runOptions.headless,runOptions.autoPlay,voxelWorld.geometryStats().resident);
#endif

                updateCamera(frameCount);
#ifdef VOXEL_DX12_ONLY
                if (sectionReplay().enabled()) sectionReplay().sample(frameCount,editorUI.viewportControls(),camera);
#endif
                routeInput();
            }
#ifdef ENGINE_EDITOR
            // Consume this frame's published region before camera planning.
            // Hover, release and durable commit have no frame dependency.
            { vgtrace::Scope preview("Await brush preview"); terrainPanel.awaitFramePreview(); }
#endif
            {
                auto& s = wave6::settings;
                const auto& grid = core::SceneSerializer::voxelSettingsOf(scene.registry());
                const auto edits = editsOf(scene.registry());
                const auto revision = edits ? edits->contentGeneration() : 0;
                const auto refinement = s.geology ? (1u<<s.refinement) : 1u;
                const auto pitch = (grid.worldMax.x-grid.worldMin.x)/(32.f*refinement*std::max(1u,uint32_t(grid.gridX)));
                if (revision!=materialGeometryRevision || s.ox!=grid.worldMin.x ||
                    s.oy!=grid.worldMin.y || s.oz!=grid.worldMin.z || s.step!=pitch) {
                    materialGeometryRevision = revision;
                    ++s.geometry;
                    s.ox=grid.worldMin.x; s.oy=grid.worldMin.y; s.oz=grid.worldMin.z;
                    s.step=pitch;
                }
            }

#ifndef VOXEL_DX12_ONLY
            if (voxelWorld.isAvailable()) {
                voxelWorld.applyWorldSettings(
                    core::SceneSerializer::voxelSettingsOf(scene.registry()));
            }

            {
                PROFILE_CPU("Voxelize service");
                voxelizeService.update(frameCount);
            }

            drawBakeOverlay();

            {
                PROFILE_CPU("VoxelWorld::update");
                voxelWorld.update(scene.registry());
            }

            core::FrameSyncValues sync = core::frameSyncFor(simTimeline);

            bool simSignalled = false;
            {
                // The whole voxel tick: streaming, density paging, the four-phase geometry
                // frame and the render extraction. The GPU Compute lane below it is the
                // device half of the same work.
                PROFILE_CPU("VoxelWorld::extractForCamera");

                simSignalled =
                    voxelWorld.extractForCamera(camera.getPosition(), camera.getPivot(),
                                                camera.getFovY(),
                                                renderer.hasSceneTarget() && renderer.getSceneHeight() > 0
                                                    ? static_cast<float>(renderer.getSceneWidth())
                                                      / static_cast<float>(renderer.getSceneHeight())
                                                    : 16.0f / 9.0f,
                                                camera.getNearPlane(), camera.getFarPlane(),
                                                sync.simWait, sync.simSignal);
            }

            if (!simSignalled) sync = core::withoutSimulation(sync);

            renderer.setSimFenceValues(sync.drawWait, sync.drawSignal);
#else
            {
                PROFILE_CPU("DX12 geometry");
                voxelizeService.update(frameCount);
                drawBakeOverlay();
                if (runOptions.exerciseAuthoring && frameCount >= 12 && frameCount < 164 &&
                    frameCount % 4 == 0) {
                    const float x = 5.f + float((frameCount / 4) % 6);
                    if (!voxelWorld.sculpt({x,26,6},2.5f,(frameCount & 4) ? -0.75f : 0.75f,
                                           scene.registry()))
                        throw std::runtime_error("Scripted brush command rejected");
                    scene.markDirty();
                }
                if (runOptions.exerciseEdits)
                    exerciseFoundryEdits(scene, undoHistory, frameCount);
                const uint64_t signal = voxelWorld.tick(scene.registry(), camera.getPosition(), scene.currentPath());
                // The compute queue already published its ready fence to graphics.
                renderer.setSimFenceValues(0, signal);

                const auto& mesh = voxelWorld.geometryStats();
                if (!runOptions.switchScene.empty() && frameCount % 10 == 0)
                    LOG_INFO("[Switch] frame {} scene {} sceneBudget {} requested {} effective {}",
                             frameCount, scene.currentPath(),
                             core::SceneSerializer::voxelSettingsOf(scene.registry()).meshCacheBudgetMB,
                             mesh.requestedBudgetMB, mesh.effectiveBudgetMB);
                const bool reducedDetail = mesh.minimumLod || mesh.gpu.minimumLod;
                if (!runOptions.headless && (FAILED(mesh.allocationResult) || reducedDetail)) {
                    const auto* viewport = ImGui::GetMainViewport();
                    ImGui::SetNextWindowPos({viewport->WorkPos.x + viewport->WorkSize.x * .5f,
                                             viewport->WorkPos.y + 32.f}, ImGuiCond_Always, {.5f, 0.f});
                    if (ImGui::Begin("##MeshCapacity", nullptr, ImGuiWindowFlags_AlwaysAutoResize |
                                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
                                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing)) {
                        ImGui::TextColored({1.f, .75f, .25f, 1.f}, "Mesh memory limit");
                        if (FAILED(mesh.allocationResult))
                            ImGui::Text("Allocation failed for %u MiB. Using %u MiB.",
                                        mesh.requestedBudgetMB, mesh.effectiveBudgetMB);
                        if (mesh.gpu.uncoveredPages)
                            ImGui::TextUnformatted("Scene preview unavailable. Save your work and free GPU memory.");
                        else if (reducedDetail)
                            ImGui::TextUnformatted("Showing coarser geometry. You can still edit and save.");
                    }
                    ImGui::End();
                }
            }
#endif

#ifdef ENGINE_EDITOR
            renderer.setSelectedEntity(scene.selection());
#endif

            uint32_t viewportWidth  = 0;
            uint32_t viewportHeight = 0;
            bool viewportResized = editorUI.consumeViewportResize(viewportWidth, viewportHeight);

            // --exit-after-frame selects a fixed headless resolution. The resize
            // replay still needs the actual dock dimensions between target sweeps.
            if (runOptions.headless && !exerciseResize) {
                viewportWidth  = runOptions.headlessWidth;
                viewportHeight = runOptions.headlessHeight;
                static const bool stress=std::getenv("ISOLITH_CINE_RESIZE_TEST")!=nullptr;
                if(stress && frameCount>=35 && frameCount<120) {
                    bool large=frameCount>=76;
                    viewportWidth=large ? 1365 : 713;
                    viewportHeight=large ? 767 : 401;
                }
                if(stress && (frameCount==35 || frameCount==76 || frameCount==120))
                    LOG_INFO("[CineResize] {} x {}",viewportWidth,viewportHeight);
                viewportResized = true;
            }
#ifdef VOXEL_DX12_ONLY
            if (exerciseResize) {
                if (resizeReplay.request(renderer,frameCount,viewportWidth,viewportHeight))
                    viewportResized=true;
                else if (frameCount==90) {
                    const auto& viewport=editorUI.viewportControls().state();
                    viewportWidth=viewport.width;
                    viewportHeight=viewport.height;
                    viewportResized=true;
                }
            }
#endif
            if (viewportResized && viewportWidth && viewportHeight) {
                // Keep UI layout, normalized picking and the camera tied to the display.
                viewportWidth = core::sceneDimension(viewportWidth);
                viewportHeight = core::sceneDimension(viewportHeight);
                viewportResized = renderer.getSceneWidth()  != viewportWidth
                               || renderer.getSceneHeight() != viewportHeight;
            }

#ifndef VOXEL_DX12_ONLY
            // After the extraction, so the caches answer for the frame the camera is on;
            // before the present, so a --exit-after-frame run cannot leave without it.
            if (runOptions.replayUntilSet && replayPausedAtFrame == UINT64_MAX
                && traceReplay.isLoaded() && !traceReplay.isPlaying()) {
                replayPausedAtFrame = frameCount;
            }

            pollSvoCursorKeys();
            routePickerRequests();

            // The viewport's own click, polled after updateCamera so the ray is built from
            // the pose the frame is actually drawing with.
            {
                float clickNdcX = 0.0f, clickNdcY = 0.0f;
                if (editorUI.consumePickRequest(clickNdcX, clickNdcY)) {
                    firePick(clickNdcX, clickNdcY);
                }
            }

            // Same clock as the pick, and for the same reason: under --replay-until the
            // interesting moment is not an absolute frame number, it is the frame the
            // replay PARKED on -- the cache the recorded flight built, evictions and all.
            // Probing at a fixed frame instead would read a cache that had moved on.
            if (runOptions.probeRequested && !probeFired) {
                const bool due = runOptions.replayUntilSet
                    ? (replayPausedAtFrame != UINT64_MAX
                       && frameCount >= replayPausedAtFrame + runOptions.pickSettleFrames)
                    : (frameCount >= runOptions.probeAfterFrame);
                if (due) fireUnitProbe(frameCount);
            }

            if (runOptions.pickRequested && !pickFired) {
                const bool due = runOptions.replayUntilSet
                    ? (replayPausedAtFrame != UINT64_MAX
                       && frameCount >= replayPausedAtFrame + runOptions.pickSettleFrames)
                    : (frameCount >= runOptions.pickAfterFrame);
                if (due) firePickAtPixel(runOptions.pickPixelX, runOptions.pickPixelY);
            }
#endif
            const uint64_t frame = frameCount + 1;
            if (const char* path = std::getenv("ISOLITH_AUDIT_SHOTS")) {
                const std::filesystem::path folder(path);
                if (frame%4==0 && std::filesystem::exists(folder/"request")) {
                    std::ifstream request(folder/"request");
                    unsigned index=0;
                    if(request>>index) {
                        request.close();
                        std::filesystem::remove(folder/"request");
                        renderer.captureNextFrame((folder/("window-"+std::to_string(index)+".png")).string());
                        LOG_INFO("[Window capture] {} frame {} extent {}x{}",index,frame,renderer.getSceneWidth(),renderer.getSceneHeight());
                    }
                }
            }
            if (!runOptions.captureDir.empty() &&
                (std::getenv("ISOLITH_SCRIPT_CAPTURE_ONLY") ? terrainScript.consumeCapture() :
                 (std::getenv("ISOLITH_AUDIT_SEQUENCE") && frame%15==0) ||
                 terrainScript.consumeCapture() ||
                 (std::getenv("ISOLITH_GEO_EDIT_CAPTURES") && (frame==140 || frame==146 || frame==247 || frame==253 || frame==327 || frame==333)) ||
#ifdef VOXEL_DX12_ONLY
                 ParameterReplay::capture(frame) || sectionReplay().vegetationShot(frame) ||
                 (sectionReplay().enabled() && std::getenv("ISOLITH_MATERIAL_DEMO") &&
                  (frame==111 || frame==170 || frame==183 || frame==201 || frame==232 || frame==278 || frame==330 || frame==355 || frame==405)) ||
                 (sectionReplay().enabled() && (frame == 24 || frame == 60 || frame == 67 || frame == 94 || frame == 109 || frame == 116)) ||
#endif
                 (!runOptions.strokeReplay.empty() && (frame==runOptions.sculptStart-16 || frame==runOptions.sculptStart || frame==runOptions.sculptStart+32 ||
                  frame==runOptions.sculptStart+55 || frame==runOptions.sculptStart+153 || frame==runOptions.sculptStart+198)) ||
                 (runOptions.exerciseSplines && (frame == 60 || frame == 96)) ||
                 frame == 45 || ((runOptions.exerciseSculpt || runOptions.exerciseShortcuts) && frame == 60) || frame == 85 || frame == 125 || frame == 210 ||
                 frame == 240 || frame == 300 || frame == 540 || frame == runOptions.exitAfterFrame)) {
                renderer.captureNextFrame((std::filesystem::path(runOptions.captureDir)
                    / ("frame-" + std::to_string(frame) + ".png")).string());
            }

#ifdef VOXEL_DX12_ONLY
            driving.submit(scene);
#endif
            const bool presented=renderer.render(scene.registry());
#ifdef VOXEL_DX12_ONLY
            driving.retire(scene);
#endif
            if (!presented) {
                LOG_ERROR("[Editor] Present failed{} â€” shutting down.",
                          renderer.isDeviceLost() ? " (device lost)" : "");
                if (!frameCount) bootStage = BootStage::Failed;
                break;
            }

#ifdef VOXEL_DX12_ONLY
            sectionReplay().finishVegetationFrame();
            if(ParameterReplay::exercising(frameCount) && editorUI.viewportControls().parameters.dragging())
                LOG_INFO("[ParameterReplay] frame={} input_to_render_return_us={}",frameCount,clockUs()-inputUs);
            // Test only this application's D3D device. No adapter reset or TDR.
            if (runOptions.exerciseDeviceRemoval && frameCount==64) {
                Microsoft::WRL::ComPtr<ID3D12Device5> testDevice;
                DX_CHECK(nativeDevice()->QueryInterface(IID_PPV_ARGS(&testDevice)));
                LOG_INFO("[DeviceTest] Removing editor device after frame {}",frameCount);
                testDevice->RemoveDevice();
                break;
            }
#endif
            if (runOptions.exerciseSplines && frameCount>=50 && frameCount<=66)
                LOG_INFO("[SplineReplay] frame={} input_to_render_return_us={}",frameCount,clockUs()-inputUs);

            if (splash.visible()) {
                ShowWindow(mainWindow.getHandle(), SW_SHOW);
                splash.close();
                LOG_INFO("[Editor] First editor frame presented.");
            }

            // This frame still holds the old SRV in ImGui draw data. Replace
            // the target only after submission and keep zero-sized tabs idle.
            if (viewportResized && viewportWidth && viewportHeight &&
                !renderer.resizeSceneTarget(viewportWidth, viewportHeight))
                throw std::runtime_error("Editor viewport resize failed");

            {
                PROFILE_CPU("Input::update");
                inputManager.update();
            }

            if (editorUI.wantsExit()) {
                PostQuitMessage(0);
            }

#ifndef VOXEL_DX12_ONLY
            simTimeline = sync.drawSignal;
#else
            voxelWorld.endFrame();
#endif

            ++frameCount;

            // Automated saves use the same background transaction as the file menu.
            if (voxelWorld.voxelizeRunning()) sawVoxelizeStart = true;
            const bool waitingForBake = runOptions.voxelizeOnStartup &&
                (!sawVoxelizeStart || voxelWorld.voxelizeRunning());
            if (runOptions.voxelizeOnStartup && frameCount > runOptions.voxelizeAfterFrame + 2 &&
                (!sawVoxelizeStart || voxelWorld.voxelizeProgress().failed())) {
                LOG_ERROR("[Editor] Automated voxelization did not complete");
                bootStage = BootStage::Failed;
                break;
            }
            if (runOptions.terrainScript.empty() && !runOptions.saveScenePath.empty() && frameCount >= runOptions.saveAfterFrame &&
                !waitingForBake && !terrainPanel.busy() && voxelWorld.snapshotReady() &&
                !voxelWorld.voxelizeRunning() && !scene.fileBusy() && !saving) {
                scene.beginSave(runOptions.saveScenePath);
                saving = true;
            }
            if (saving && !scene.fileBusy()) {
                if (!scene.diagnostic().empty() || scene.currentPath() != runOptions.saveScenePath) {
                    LOG_ERROR("[Editor] Automated save failed: {}", scene.diagnostic());
                    bootStage = BootStage::Failed;
                    break;
                }
                LOG_INFO("[Editor] --save-scene: wrote '{}' at frame {}.",runOptions.saveScenePath,frameCount);
                saving = false;
                runOptions.saveScenePath.clear();
                if (!runOptions.exitAfterFrame) break;
            }

            if (runOptions.exitAfterFrame > 0 && frameCount >= runOptions.exitAfterFrame &&
                !saving && !waitingForBake && !terrainPanel.busy() && runOptions.saveScenePath.empty() && runOptions.terrainScript.empty()) {
                if (runOptions.dumpDiagnosticsOnExit && context.cmdDumpDebugDiagnostics) {
                    context.cmdDumpDebugDiagnostics();
                }
                dumpProfileReport();
                LOG_INFO("[Editor] Frame limit reached ({}) â€” shutting down.", frameCount);
                break;
            }

            // Closes the ring slot and stamps the frame's wall time. A frame that broke out
            // above stays open, which costs nothing: nothing reads it, and the process is on
            // its way down.
            core::Profiler::get().endFrame();
        }
#ifdef VOXEL_DX12_ONLY
        if (bootStage == BootStage::Ready) voxelWorld.finish();
        if (runOptions.exitAfterFrame && frameCount < runOptions.exitAfterFrame)
            bootStage = BootStage::Failed;
#endif
    }
}
