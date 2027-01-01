#pragma once
#include "core/asyncProgress.h"
#include "core/engineContext.h"
#include "core/renderContracts.h"
#include "core/window.h"
#include "editor/commands/editorUndo.h"
#include "editor/editorCamera.h"
#include "editor/terrainContact.h"
#include "editor/editorRenderer.h"
#include "editor/editorScene.h"
#include "editor/editorUI.h"
#include "editor/terrainScript.h"
#include "editor/bootTask.h"
#include "editor/startupSplash.h"
#include "editor/panels/loadingOverlay.h"
#ifdef VOXEL_DX12_ONLY
#include "editor/driveRuntime.h"
#include "editor/dx12EditorWorld.h"
#include "editor/placer.h"
#else
#include "editor/editorPhysics.h"
#include "editor/editorVoxelWorld.h"
#include "editor/traceReplay.h"
#endif
#include "editor/voxelizeService.h"
#include "input/inputManager.h"

#include <cstdint>
#include "editor/panels/toroidalCachePanel.h"

#include <string>

namespace editor {
    struct EditorRunOptions {
        uint64_t exitAfterFrame = 0;
#ifdef VOXEL_DX12_ONLY
        bool exerciseDeviceRemoval = false;
        bool exerciseEdits = false;
        bool exerciseAuthoring = false;
#endif
        std::string captureDir;
        std::string terrainScript;
        bool showSculpt = false;
        bool startVoxelSculpt = false;
        bool exerciseSculpt = false;
        std::string liveSculpt;
        int clayAlpha = -1;
        float clayRadius = 0;
        bool clayCut = false;
        std::string strokeReplay;
        bool sculptTravel = false;
        bool stationarySculpt = false;
        uint32_t sculptStart = 55;

        std::string startupScene;
        std::string switchScene;

        bool autoPlay = false;

        bool smoothVoxels = false;

        bool     voxelizeOnStartup = false;
        uint64_t voxelizeLayer     = 0;

        uint64_t voxelizeAfterFrame = 120;

        // Publish the full snapshot once all requested authoring work has committed.
        std::string saveScenePath;
        uint64_t    saveAfterFrame = 0;

        renderer::ViewportRenderMode viewMode = renderer::ViewportRenderMode::Count;

        bool headless = false;
        bool noSplash = false;
        bool exerciseShortcuts = false;
        bool exerciseCamera = false;
        bool debugLayer = false;
        bool exerciseSplines = false;
        bool exerciseSplineGizmos = false;

        // Opens the Performance Profiler panel at startup. Its real purpose is unattended:
        // the timeline is ImDrawList from end to end and cannot be checked without a
        // window, so this is what lets a headless run at least DRAW it every frame.
        bool showProfiler = false;

        // Opens the toroidal bitstream clipmap view at startup. Same reason as the
        // profiler flag above: the panel and the boxes it feeds are only reachable through
        // a menu, so without this nothing unattended can prove the pass is still in the
        // graph or that the snapshot still walks. `--toroidal-slice` and
        // `--toroidal-color` pick the modes by their combo names.
        bool showToroidal = false;
        ToroidalSliceMode toroidalSlice = ToroidalSliceMode::Volume;
        ToroidalColorMode toroidalColor = ToroidalColorMode::Cascade;
        int  toroidalLod = -1;

        // The 2D memory inspector, same reasoning: a grid drawn entirely with ImDrawList
        // cannot be checked without a window, so this at least makes an unattended run
        // DRAW it every frame.
        bool showToroidal2D = false;
        Toroidal2DPlane toroidal2DPlane = Toroidal2DPlane::XZ;

        // Pin the headless camera to one pose instead of flying the route. The route's
        // furthest waypoint is (0,240,-800), which never asks for a cascade above L4, so
        // this is the only way an unattended run reaches the far field where the coarse
        // cascades draw. Wins over the route; loses to a geometry replay.
        bool  headlessCameraSet = false;
        float headlessEye[3]    = { 0.0f, 0.0f, 0.0f };
        float headlessPitch     = 0.6f;
        float headlessPivot     = 1000.0f;

        uint32_t headlessWidth  = 1920;
        uint32_t headlessHeight = 1080;

        bool dumpDiagnosticsOnExit = false;

        // Writes core::Profiler's whole ring, aggregated by (lane, depth, scope), to this
        // path on the way out. The panel is the interactive face of the same data; this is
        // the one a headless run can leave behind.
        std::string profileDumpPath;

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

        // Park the replay on one frame instead of playing it. This is the forensic mode:
        // the camera holds a recorded vantage while the live world streams in around it.
        bool     replaySeekSet = false;
        uint64_t replaySeekFrame = 0;

        // Play the replay from frame 0 and pause when it REACHES this frame.
        //
        // Not the same experiment as seeking to it. The cache is path-dependent -- every
        // eviction, addition and LRU touch of the whole flight happened before the frame
        // in question -- so a cold camera parked on the vantage builds a cache that flight
        // never had. Only the sequential walk reproduces the state under investigation.
        bool     replayUntilSet = false;
        uint64_t replayUntilFrame = 0;

        // Frames to wait after the replay pauses before picking. Zero picks immediately,
        // which is what preserves the state as the flight left it; a few frames let the
        // in-flight bakes land.
        uint64_t pickSettleFrames = 0;

        // Fire both pickers at this viewport pixel, once, on the given frame.
        //
        // The pixel is in the SCENE TARGET's pixels, so --headless-size has to match the
        // viewport the coordinate was read off. The horizontal FOV follows the aspect
        // ratio, so the same pixel in a differently shaped viewport is a different ray.
        bool     pickRequested = false;
        uint32_t pickPixelX = 0, pickPixelY = 0;
        uint64_t pickAfterFrame = 0;
        uint32_t pickMaxChunks = 512;

        // After the pick drops the cursor, step it this many units along +X, logging each.
        // The keyboard walk cannot be driven without a person, so this is what exercises
        // describeUnit, the clamping and the readout unattended.
        uint32_t cursorWalk = 0;
        uint32_t cursorLod  = 0;

        // Which cascade's grid Tool B marches. Not a filter: at L the DDA steps one unit
        // (2^L chunks) per cell, so a coarse trace crosses the volumes the coarse cascades
        // are actually cached and drawn in.
        uint32_t rayLod = 0;

        // Hand ONE unit to the mesher in isolation and dump the density it reads, then do
        // the same over the identical world box at every finer cascade. This is what
        // separates a mesher that failed from a cascade whose samples the surface passes
        // between; the cursor can say a unit is empty, but only the density says why.
        //
        // --probe-chunk names an ANCHOR CHUNK, which is what the cursor readout prints;
        // --probe-unit names the unit index at that cascade directly.
        bool     probeRequested = false;
        bool     probeIsChunk   = false;
        uint32_t probeLod       = 0;
        int32_t  probeX = 0, probeY = 0, probeZ = 0;
        uint64_t probeAfterFrame = 300;
        uint32_t probeFinestLod  = 0;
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
        friend class McpDispatcher;
    public:
        EditorApp();
        ~EditorApp();

        void setRunOptions(const EditorRunOptions& options) { runOptions = options; }

        bool initialize();
        void run();
        ID3D12Device* nativeDevice() { return renderer.getDevice()->getNativeDevice(); }
        bool failedComputeStartup() const { return computeStartupFailed; }
        bool failedToBoot() const { return bootStage == BootStage::Failed; }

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

        void dumpProfileReport();

        void routeInput();
        void setCursorConfined(bool enabled);
        void updateCamera(uint64_t frameIndex);

        bool applyHeadlessCamera(uint64_t frameIndex);

#ifndef VOXEL_DX12_ONLY
        // Record and replay are owned by two different things -- the render manager and
        // this class -- so the hooks that join them into one status live here.
        void wireTraceControls();

        // Advances the loaded trace and takes the camera to the frame it lands on.
        // True when the replay owns the pose this frame.
        bool applyTraceReplay();

        // Fires Tool A and Tool B at one pixel, logs both and fills the Picker panel.
        // Shared by the viewport click and the --pick-pixel command line.
        // `dropCursor` is false when the pick is being RE-run at a different Tool B
        // cascade: the ray is the same ray, so re-placing the 3D cursor would drag it away
        // from whatever the user was inspecting.
        void firePick(float ndcX, float ndcY, bool dropCursor = true);

        // The last pick's pixel, so Tool B can be re-marched at another cascade without
        // asking for another click, and the cascade it is marched on.
        bool  havePickNdc = false;
        float lastPickNdcX = 0.0f, lastPickNdcY = 0.0f;
        uint32_t rayLod = 0;

        void firePickAtPixel(uint32_t px, uint32_t py);

        bool pickFired = false;

        // Identifies a pick to the panel's cached drawing. See PickReadout::serial.
        uint64_t pickSerial = 0;

        // THE PICK THAT IS STILL IN FLIGHT.
        //
        // Placement reads one texel of GBuffer_WorldPos, and a texture-to-buffer copy has
        // to be fenced before the CPU may map it -- so the answer arrives a frame or three
        // after the click. Tool A and Tool B still report instantly; only the cursor waits.
        //
        // The fallback is captured NOW rather than when the answer lands, because it comes
        // out of the ray march this pick already did. Re-deriving it later would mean
        // marching a second time to learn something we were told the first time.
        struct PendingCursorPick {
            bool     waiting = false;
            uint64_t id      = 0;

            bool    haveFallback = false;
            int32_t cx = 0, cy = 0, cz = 0;
        };
        PendingCursorPick pendingCursor;

        // Monotonic, never reused, and zero means "nothing has ever been asked": the probe
        // pass matches answers to questions with it, so two clicks in the same handful of
        // frames cannot be confused for one another.
        uint64_t nextProbeId = 0;

        // Places the cursor on the unit containing an exact world point -- the O(1) path.
        // No march, no AABB test: the point came off the G-buffer, so the unit is three
        // divides away.
        void setSvoCursorFromWorld(const DirectX::XMFLOAT3& world);

        // Checks whether the in-flight probe has landed and places the cursor if it has.
        // Called once per frame; does nothing at all when nothing is pending.
        void resolveWorldPosProbe();

        // The 3D cursor. It addresses a UNIT of one cascade, not a chunk: a unit at L
        // spans 2^L chunks per axis, so stepping the chunk grid at a coarse cascade would
        // move the box a fraction of its own size.
        struct SvoCursor {
            bool     active = false;
            uint32_t lod    = 0;
            int32_t  gx = 0, gy = 0, gz = 0;
        };
        SvoCursor svoCursor;

        // The same box the viewport labels, as the renderer wants it: a world AABB, a
        // colour and the Z-test preference. The wireframe is drawn by CursorBoxPass now,
        // so it can be occluded by the scene; the panel keeps only the label.
        renderer::CursorBoxSettings cursorBox;

        // Reads the panel's live Depth Test checkbox on top of whatever the last refresh
        // decided about position and colour.
        renderer::CursorBoxSettings cursorBoxForRenderer() const;

        // Refreshes the toroidal snapshot (only while the panel is open) and turns it into
        // world-space boxes. Non-const because taking the snapshot pushes it into the UI --
        // the panel is the owner of what it displays, not a second copy in this class.
        renderer::DebugBoxSettings toroidalBoxesForRenderer();

        // Re-asks every oracle about wherever the cursor now is and pushes the answer to
        // the panel and the viewport box. Cheap: it is one unit, not a walk.
        void refreshSvoCursor();

        void moveSvoCursor(int32_t dx, int32_t dy, int32_t dz);
        void setSvoCursorLod(uint32_t lod);
        void setSvoCursorFromChunk(int32_t cx, int32_t cy, int32_t cz);

        // WASD/QE, but only when nothing else wants them: the camera takes WASD while the
        // right button is held, and a focused text field takes everything.
        void pollSvoCursorKeys();

        // Fires --probe-unit / --probe-chunk once, and parks the cursor on what it probed.
        void fireUnitProbe(uint64_t frameCount);

        bool probeFired = false;

        void routePickerRequests();

        // The memory panels' half of the link: a block clicked in the Treemap or the
        // Density Cache becomes a cursor move, so a slot of VRAM can be read back as a
        // place in the world.
        void routeCacheSelection();

        // Set when a --replay-until walk reaches its target and pauses. UINT64_MAX means
        // it has not happened yet, so the pick cannot fire early.
        uint64_t replayPausedAtFrame = UINT64_MAX;

        void updatePlayMode(float deltaTime);

        void enterPlayMode();
#endif

#ifdef ENGINE_EDITOR

#ifndef VOXEL_DX12_ONLY
        void processAssetRequests();

#endif
        void processSculptInput(uint64_t frame, int64_t inputUs);

        void processEditorActions();

        void leavePlayMode();
#endif

        core::window mainWindow;
        EditorRenderer renderer;
        input::InputManager inputManager;
        core::EngineContext context;
        EditorUI editorUI;
        EditorCamera camera;
        TerrainContact contact;

        EditorScene scene;
        TerrainPanel terrainPanel;
        TerrainScript terrainScript;
        compute::svo::TerrainDispatch brushDispatch;
        compute::svo::TerrainSampler terrainSampler(bool live = true);

        EditorUndo undoHistory;

#ifdef VOXEL_DX12_ONLY
        Dx12EditorWorld voxelWorld;
        placement::Placer placer;
        DriveRuntime driving;
#else
        EditorPhysics physicsRuntime;

        EditorVoxelWorld voxelWorld;


        TraceReplay traceReplay;
#endif

        VoxelizeService voxelizeService;
        BootTask bootTask;

        core::AsyncProgress bootProgress;
        StartupSplash splash;

        LoadingOverlay loadingOverlay;

        LoadingOverlay bakeOverlay;

        bool computeStartupFailed = false;
        BootStage bootStage = BootStage::Critical;

        EditorMode mode = EditorMode::Edit;

        bool playPending = false;

        std::string contentRoot = ".";

        rhi::graphicsSettings settings;
        EditorRunOptions runOptions;
        uint64_t materialGeometryRevision = 0;

        bool rendererLive = false;

        bool sceneInputActive = false;

        CameraDrag cameraDrag = CameraDrag::None;
        bool cursorConfined = false;
    };
}
