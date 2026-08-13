#include "editor/editorVoxelWorld.h"

#include "assets/assetManager.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelRenderManager.h"
#include "compute/svo/voxelStreamer.h"
#include "compute/svo/voxelizer.h"
#include "scene/camera.h"
#include "core/engineContext.h"
#include "core/logger.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <cmath>

using namespace DirectX;

namespace {

    // ==========================================================================
    // WORLD LAYOUT
    //
    // Authored, not hardcoded. It used to be six constants and a heightmap URI
    // right here, dispatched unconditionally at startup -- so every scene opened
    // onto the same mountain whether or not it wanted one, and there was no way
    // to express a world that did not. The description now travels with the
    // document (core::GlobalVoxelSettings, written into the .scene file) and the
    // defaults describe an EMPTY world.
    //
    // The grid still has to agree between the editor and the game for a given
    // scene: rock transforms are stored in world metres, and two different
    // configs put the same rock in two different chunks -- the authored file
    // correct and both views of it wrong. Carrying the config in the file rather
    // than in two sets of constants is what now makes them agree by construction.
    // ==========================================================================

    /// The scene grid must be at least this many chunks bigger than nothing, and
    /// its extent non-degenerate, before the SVO is asked to allocate for it.
    bool settingsAreSane(const core::GlobalVoxelSettings& s) {
        const bool gridOk = s.gridX >= core::kVoxelGridMin && s.gridX <= core::kVoxelGridMax
                         && s.gridY >= core::kVoxelGridMin && s.gridY <= core::kVoxelGridMax
                         && s.gridZ >= core::kVoxelGridMin && s.gridZ <= core::kVoxelGridMax;

        const bool spanOk = (s.worldMax.x - s.worldMin.x) >= core::kVoxelWorldSpanMin
                         && (s.worldMax.y - s.worldMin.y) >= core::kVoxelWorldSpanMin
                         && (s.worldMax.z - s.worldMin.z) >= core::kVoxelWorldSpanMin;

        return gridOk && spanOk;
    }

    /// True when the two describe the same GRID -- the part a change to which
    /// invalidates every page index in flight and forces the storage to be
    /// rebuilt. The heightmap fields are deliberately not compared here; they
    /// are a cheaper kind of change.
    bool sameGrid(const core::GlobalVoxelSettings& a, const core::GlobalVoxelSettings& b) {
        return a.gridX == b.gridX && a.gridY == b.gridY && a.gridZ == b.gridZ
            && a.worldMin.x == b.worldMin.x && a.worldMin.y == b.worldMin.y && a.worldMin.z == b.worldMin.z
            && a.worldMax.x == b.worldMax.x && a.worldMax.y == b.worldMax.y && a.worldMax.z == b.worldMax.z;
    }

    /// True when both ask for the same streaming window. Its own comparison
    /// because a change to it is the cheapest kind there is: the streamer picks
    /// new radii up on its next tick, with no reallocation and no rebuild.
    bool sameStreaming(const core::GlobalVoxelSettings& a, const core::GlobalVoxelSettings& b) {
        return a.streamingRadius      == b.streamingRadius
            && a.streamingEvictMargin == b.streamingEvictMargin
            && a.streamingEnabled     == b.streamingEnabled;
    }

    /// True when both name the same terrain -- including "neither names any".
    bool sameTerrain(const core::GlobalVoxelSettings& a, const core::GlobalVoxelSettings& b) {
        return a.heightmapUri        == b.heightmapUri
            && a.heightmapWidth      == b.heightmapWidth
            && a.heightmapHeight     == b.heightmapHeight
            && a.terrainHeightMetres == b.terrainHeightMetres;
    }

    bool sameFloat3(const XMFLOAT3& a, const XMFLOAT3& b) {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

    // Exact comparison, deliberately. The question is not "are these two rocks
    // visually similar" but "did anything the kernel reads change since the last
    // dispatch", and the values come from a slider or a gizmo that wrote them
    // bit-for-bit. A tolerance here would swallow the last increment of a slow
    // drag, which is exactly the edit the user is watching for.
    bool sameRock(const core::VoxelRockComponent& a, const core::VoxelRockComponent& b) {
        return a.radius         == b.radius
            && a.ridgeAmplitude == b.ridgeAmplitude
            && a.noiseFrequency == b.noiseFrequency
            && a.warpStrength   == b.warpStrength
            && a.octaves        == b.octaves
            && a.seed           == b.seed
            && a.blendRadius    == b.blendRadius;
    }

    /// Exact, for the same reason sameRock() is.
    bool sameSphere(const core::VoxelSphereComponent& a, const core::VoxelSphereComponent& b) {
        return a.radius      == b.radius
            && a.blendRadius == b.blendRadius
            && sameFloat3(a.centreOffset, b.centreOffset);
    }
}

namespace editor {

    compute::svo::SvoWorldConfig EditorVoxelWorld::makeWorldConfig() const {
        compute::svo::SvoWorldConfig config;
        config.gridX    = settings.gridX;
        config.gridY    = settings.gridY;
        config.gridZ    = settings.gridZ;
        config.worldMin = settings.worldMin;
        config.worldMax = settings.worldMax;
        return config;
    }

    bool EditorVoxelWorld::initializeCompute(core::EngineContext* context, core::AssetManager* assetManager) {
        ctx    = context;
        assets = assetManager;

        if (!cuda.initialize()) {
            LOG_WARN("[Editor] CUDA is unavailable - the editor runs without the voxel world. "
                     "Meshes, materials and physics are unaffected.");
            return false;
        }

        if (!simEngine.initialize(&cuda)) {
            LOG_ERROR("[Editor] SimulationEngine failed to start; voxel editing is disabled.");
            cuda.destroy();
            return false;
        }

        if (!simEngine.initializeSvo(makeWorldConfig())) {
            LOG_ERROR("[Editor] SVO storage failed to initialise; voxel editing is disabled.");
            simEngine.destroy();
            cuda.destroy();
            return false;
        }

        available = true;

        if (ctx) {
            ctx->cuda       = &cuda;
            ctx->sim        = &simEngine;
            ctx->svoManager = simEngine.getSvoManager();
            ctx->voxelizer  = simEngine.getVoxelizer();

            // The same hooks core::Engine publishes, with the same contract: the
            // edit lands before the caller returns, because the panel that raised
            // it expects the next frame to show the result of the value it is
            // currently displaying.
            ctx->cmdApplyRock = [this](uint64_t key, const core::VoxelRockComponent& rock,
                                       const core::transform& xf) {
                simEngine.applyRockModifier(key, rock, xf);
            };
            ctx->cmdRemoveRock = [this](uint64_t key) {
                simEngine.removeRockModifier(key);
            };
            ctx->cmdClearAllRocks = [this]() {
                simEngine.clearAllRockModifiers();
            };
        }

        LOG_INFO("[Editor] Voxel world up (empty): {}x{}x{} chunks over [{}, {}] m. "
                 "No terrain is generated at startup -- a scene asks for one through its "
                 "world settings.",
                 settings.gridX, settings.gridY, settings.gridZ,
                 settings.worldMin.x, settings.worldMax.x);
        return true;
    }

    compute::render::VoxelRenderManager* EditorVoxelWorld::voxelRenderer() {
        return available ? simEngine.getVoxelRenderer() : nullptr;
    }

    bool EditorVoxelWorld::initializeRenderer(rhi::graphicsDevice* device,
                                              renderer::renderTargetManager* rtManager,
                                              HANDLE simFenceSharedHandle) {
        if (!available) return false;

        if (!simEngine.initializeSvoRenderer(device, rtManager)) {
            LOG_ERROR("[Editor] The voxel renderer's DX12 half failed to initialise; "
                      "editing still works but the viewport will not show the voxels.");
            return false;
        }

        // The shared fence. Without it the queue has nothing to wait on and the
        // voxel draw races the extraction that fills its buffers.
        if (simFenceSharedHandle) {
            simEngine.registerSyncFence(simFenceSharedHandle);
        }

        rendererReady = true;

        // The render manager's buffers exist only now, so this is the earliest
        // point the authored mode can be pushed into it. Before the first
        // extraction, so the opening frame builds the representation the scene
        // asked for rather than a frame of the default one.
        if (compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer()) {
            renderer->setRenderMode(settings.renderMode, cuda.getMainStream());
        }

        // NOTHING IS LOADED HERE.
        //
        // This is where a 65 MB heightmap used to be requested unconditionally,
        // which is what made "a new scene" and "the mountain" the same thing.
        // The editor now comes up on an empty world and requests terrain only
        // when a scene's settings name one -- see updateTerrain(), which is
        // driven by settings.heightmapUri and does nothing while it is empty.
        if (terrainRequested()) {
            requestTerrainLoad();
        }
        return true;
    }

    // ==========================================================================
    // WORLD SETTINGS
    // ==========================================================================

    void EditorVoxelWorld::applyWorldSettings(const core::GlobalVoxelSettings& next) {
        if (!settingsAreSane(next)) {
            // Once per distinct bad value, not once per frame. This is
            // reconciled every frame against the open document, so a scene file
            // with a degenerate grid would otherwise fill the console at the
            // frame rate and bury whatever the user was actually reading.
            if (!rejectedSettings || !sameGrid(*rejectedSettings, next)) {
                LOG_ERROR("[Editor] Rejected voxel world settings: grid {}x{}x{} over "
                          "[{}, {}] x [{}, {}] x [{}, {}] m is outside the supported range. "
                          "The world is unchanged.",
                          next.gridX, next.gridY, next.gridZ,
                          next.worldMin.x, next.worldMax.x,
                          next.worldMin.y, next.worldMax.y,
                          next.worldMin.z, next.worldMax.z);
                rejectedSettings = next;
            }
            return;
        }
        rejectedSettings.reset();

        const bool gridChanged      = !sameGrid(settings, next);
        const bool terrainChanged   = !sameTerrain(settings, next);
        const bool modeChanged      = settings.renderMode != next.renderMode;
        const bool streamingChanged = !sameStreaming(settings, next);

        if (!gridChanged && !terrainChanged && !modeChanged && !streamingChanged) return;

        settings = next;

        if (!available) return;   // settings recorded; nothing to rebuild yet

        // The render mode is the cheap one: it reallocates nothing and rebuilds
        // no density, it only changes which extraction pass runs next frame. So
        // it is applied on its own, before the two expensive branches below, and
        // a mode switch on its own returns without touching the world.
        if (modeChanged) {
            if (compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer()) {
                renderer->setRenderMode(settings.renderMode, cuda.getMainStream());
            }
        }

        applyStreamingConfig();

        if (!gridChanged && !terrainChanged) return;

        // Anything below reallocates or zeroes memory the GPU may still be
        // reading. Both the CUDA side and the DX12 side have to be idle first --
        // see the note in SimulationEngine::clearVoxelWorld(), which does the
        // same for the same reason.
        simEngine.waitForVoxelWorkIdle();

        // The terrain always goes, whichever changed. A grid change invalidates
        // the voxelisation it produced just as surely as pointing at a different
        // heightmap does.
        releaseTerrain();

        if (gridChanged) {
            // The page table is sized by the grid and every page index in flight
            // names a cell of the OLD one, so this is a rebuild rather than a
            // reconfigure. The modifier registry goes with it: its footprints
            // are macro indices into a grid that no longer exists.
            if (!simEngine.reconfigureVoxelWorld(makeWorldConfig())) {
                LOG_ERROR("[Editor] Failed to rebuild the SVO at {}x{}x{}; voxel editing is now "
                          "disabled for this session.", settings.gridX, settings.gridY, settings.gridZ);
                available = false;
                return;
            }
        } else {
            // Same grid, different terrain: the storage stands, its contents do
            // not.
            simEngine.clearVoxelWorld();
        }

        // Forget what was written where. Every entry here describes a dispatch
        // into a world that no longer exists, and leaving one behind is a
        // modifier whose next sync finds "nothing changed" and never re-stamps
        // it -- an entity in the outliner with nothing in the viewport.
        placed.clear();
        replayPending = true;

        if (terrainRequested() && rendererReady) {
            requestTerrainLoad();
        }

        LOG_INFO("[Editor] Voxel world reconfigured: {}x{}x{} chunks over [{}, {}] m, terrain '{}'.",
                 settings.gridX, settings.gridY, settings.gridZ,
                 settings.worldMin.x, settings.worldMax.x,
                 terrainRequested() ? settings.heightmapUri : std::string("(none - empty world)"));
    }

    core::VoxelStreamingStatus EditorVoxelWorld::streamingStatus() const {
        core::VoxelStreamingStatus status{};
        if (!available) return status;

        if (const compute::svo::VoxelStreamer* streamer = simEngine.getStreamer()) {
            const compute::svo::VoxelStreamingStats& stats = streamer->stats();
            status.residentChunks = stats.residentChunks;
            status.desiredChunks  = stats.desiredChunks;
            status.pendingLoads   = stats.pendingLoads;
            status.pendingEvicts  = stats.pendingEvicts;
        }

        if (const compute::svo::SvoManager* svo = simEngine.getSvoManager()) {
            status.pagesInUse = svo->pagesInUse();
            status.maxPages   = svo->getMaxPages();
        }

        return status;
    }

    void EditorVoxelWorld::applyStreamingConfig() {
        compute::svo::VoxelStreamer* streamer = simEngine.getStreamer();
        if (!streamer) return;

        compute::svo::VoxelStreamingConfig streaming = streamer->config();
        streaming.loadRadius  = settings.streamingRadius;

        // Stored as a MARGIN in the authored settings and as an absolute radius
        // here, so the two can never be edited into the wrong order. A UI that
        // exposed both as absolutes would let the user set evict < load, and the
        // symptom is a chunk that is simultaneously wanted and unwanted --
        // loaded and evicted on alternate ticks, forever.
        streaming.evictRadius = settings.streamingRadius + settings.streamingEvictMargin;
        streaming.enabled     = settings.streamingEnabled;

        streamer->setConfig(streaming);
    }

    void EditorVoxelWorld::requestTerrainLoad() {
        if (!assets || !terrainRequested()) return;

        // Requested here rather than in the compute phase: it is a large read off
        // disk that finishes as a DX12 texture, so the device has to be up and
        // the AssetManager's upload path live before it is worth starting.
        heightmapHandle = assets->loadHeightmapAsync(settings.heightmapUri,
                                                     settings.heightmapWidth,
                                                     settings.heightmapHeight);
        warnedNoHeightmap = false;
    }

    void EditorVoxelWorld::releaseTerrain() {
        heightmapHandle.reset();

        // BEFORE the texture object is destroyed, not after. The voxeliser holds
        // it as the source every per-chunk restore is dispatched against, and a
        // restore against a destroyed texture does not fault -- it samples freed
        // memory and writes terrain-shaped garbage into the chunk.
        if (compute::svo::Voxelizer* voxelizer = simEngine.getVoxelizer()) {
            voxelizer->invalidateTerrainSource();
        }

        // Views onto the imported memory go first; the external memory handle
        // owns the mapping and must outlive them.
        if (heightmapTex)      { cuTexObjectDestroy(heightmapTex);            heightmapTex      = 0; }
        if (heightmapSurface)  { cuSurfObjectDestroy(heightmapSurface);       heightmapSurface  = 0; }
        if (heightmapMipArray) { cuMipmappedArrayDestroy(heightmapMipArray);  heightmapMipArray = nullptr; }
        if (heightmapExtMem)   { cuDestroyExternalMemory(heightmapExtMem);    heightmapExtMem   = nullptr; }

        // The SVO holds the same texture object as the world's fallback surface
        // and the tile pass samples it every frame. Clearing it here rather than
        // letting it dangle is the difference between an empty world and one
        // that draws a 2.5D landscape out of freed memory.
        if (compute::svo::SvoManager* svo = simEngine.getSvoManager()) {
            svo->setGlobalFallback(0, 0, 0, 0.0f);
        }

        terrainReady            = false;
        voxelisationStarted     = false;
        loggedWaitingForTerrain = false;
        terrainFailed           = false;   // the next terrain gets a clean verdict
    }

    // ==========================================================================
    // EXTRACTION
    //
    // What turns the density pool into something drawable. It is the engine's own
    // VoxelRenderManager doing all of it -- shell cubes or the Marching Cubes
    // surface, chosen by r_voxelSmoothMesh, budgeted by VramBudgetManager, at the
    // LOD the camera distance selects.
    //
    // Not routed through SimulationEngine::update(): that finds its camera by
    // scanning the registry for a CameraComponent marked isMain, and the editor's
    // camera is not in the document. Putting one there would serialise it into
    // every .scene file and list it in the outliner. The fence bridging it also
    // does is reproduced here rather than skipped.
    // ==========================================================================
    void EditorVoxelWorld::extractForCamera(const XMFLOAT3& eye, const XMFLOAT3& focus,
                                            float fovY, float aspect, float nearZ, float farZ,
                                            uint64_t waitValue, uint64_t signalValue) {
        if (!available || !rendererReady) return;

        compute::render::VoxelRenderManager* renderManager = simEngine.getVoxelRenderer();
        if (!renderManager) return;

        core::camera camera;
        camera.setPosition(eye.x, eye.y, eye.z);
        camera.lookAt(focus.x, focus.y, focus.z);
        camera.setPerspective(fovY, aspect, nearZ, farZ);

        // One streaming tick, from the same eye position the extraction below
        // measures its LOD bands against. Before the extraction, so a chunk that
        // arrives this tick is meshed on this frame rather than the next.
        //
        // It issues its work on its own low-priority stream and returns without
        // touching the device, so the cost here is a few integer comparisons in
        // the common case -- see VoxelStreamer's header for the three separate
        // mechanisms that keep it that way.
        if (compute::svo::VoxelStreamer* streamer = simEngine.getStreamer()) {
            streamer->update(eye);
        }

        CUstream mainStream    = cuda.getMainStream();
        CUstream extractStream = cuda.getAsyncStream();

        // 1. Wait for DX12 to be done with the shared buffers before overwriting
        //    them. Both streams: the edit runs on the main one, extraction on the
        //    async one, and both write memory D3D12 reads.
        if (waitValue > 0) {
            simEngine.waitOnSyncFence(waitValue, mainStream);
            simEngine.waitOnSyncFence(waitValue, extractStream);
        }

        renderManager->extractRenderData(camera, extractStream);

        // A periodic account of what the voxel pass will actually have to draw.
        // Cheap (three CPU-side counters), and the only way to tell "the pass ran
        // and drew the world" apart from "the pass ran" without a frame capture.
        if ((extractCount++ % 120u) == 0u) {
            const bool smooth = renderManager->isSmoothMeshEnabled();
            if (smooth) {
                LOG_INFO("[Editor] Voxel view: smooth mesh, indices per LOD {}/{}/{}",
                         renderManager->getSmoothMeshIndexCount(0),
                         renderManager->getSmoothMeshIndexCount(1),
                         renderManager->getSmoothMeshIndexCount(2));
            } else {
                LOG_INFO("[Editor] Voxel view: discrete cubes, extraction {}",
                         renderManager->isDataReady() ? "ready" : "not ready yet");
            }
        }

        // 2. The signal below runs on the main stream, so it has to be ordered
        //    after the extraction that runs on the async one -- otherwise DX12 is
        //    told the buffers are ready while they are still being filled.
        simEngine.bridgeExtractionToMainStream();

        if (signalValue > 0) {
            simEngine.signalSyncFence(signalValue, mainStream);
        }
    }

    void EditorVoxelWorld::destroy() {
        if (!available) return;

        // The command hooks close over `this`. Whoever still holds the context
        // must not be able to call into a destroyed SimulationEngine.
        if (ctx) {
            ctx->cmdApplyRock     = nullptr;
            ctx->cmdRemoveRock    = nullptr;
            ctx->cmdClearAllRocks = nullptr;
            ctx->cuda       = nullptr;
            ctx->sim        = nullptr;
            ctx->svoManager = nullptr;
            ctx->voxelizer  = nullptr;
        }

        placed.clear();
        releaseTerrain();

        simEngine.destroy();
        cuda.destroy();

        available    = false;
        terrainReady = false;
    }

    void EditorVoxelWorld::update(entt::registry& registry) {
        if (!available) return;

        updateTerrain();
        syncRocks(registry);
    }

    // ==========================================================================
    // TERRAIN
    //
    // OPTIONAL. An empty world has none, and that is now a fully supported and
    // default state rather than a broken one: RockModifierSystem restores a
    // chunk to air when there is no heightmap to restore it to (see
    // restoreBaseField()), so an edit in an empty world lands and can be taken
    // back out again.
    //
    // Everything below is therefore a no-op until a scene's settings name a
    // heightmap.
    // ==========================================================================
    void EditorVoxelWorld::updateTerrain() {
        if (!terrainRequested()) return;

        // The completion callback below is what flips terrainReady, and it runs
        // on the voxeliser's worker thread. Picking that up here, on the frame
        // after it happens, is what schedules the replay.
        if (terrainReady) {
            if (!replayPending && !loggedWaitingForTerrain) return;
            if (loggedWaitingForTerrain) {
                LOG_INFO("[Editor] Terrain is up; replaying rocks authored before it.");
                loggedWaitingForTerrain = false;
            }
            return;
        }

        if (voxelisationStarted) return;

        // Already imported, and the world was wiped out from under it -- a
        // "Clear Voxel World" on a scene that does want terrain. The texture is
        // still mapped into CUDA, so the whole asset load is skipped and the
        // voxelisation is simply dispatched again. Without this branch the
        // asset handle has long since been released (see the end of
        // dispatchVoxelisation) and the terrain would never come back.
        if (heightmapTex) {
            dispatchVoxelisation(settings.heightmapWidth, settings.heightmapHeight);
            return;
        }

        if (!heightmapHandle) return;

        if (heightmapHandle->state == core::AssetState::Failed) {
            if (!warnedNoHeightmap) {
                LOG_ERROR("[Editor] Heightmap '{}' could not be loaded. The world stays empty; "
                          "edits still work and restore to air.", settings.heightmapUri);
                warnedNoHeightmap = true;
            }
            terrainFailed = true;
            heightmapHandle.reset();
            return;
        }

        if (heightmapHandle->state != core::AssetState::Ready) return; // still streaming

        rhi::gpuTexture* texture = heightmapHandle->texture.get();
        if (!texture) {
            LOG_ERROR("[Editor] Heightmap reported Ready with no texture; voxelisation skipped. "
                      "The world stays empty and remains editable.");
            terrainFailed = true;
            heightmapHandle.reset();
            return;
        }

        const bool imported = cuda.importDx12TextureAndSurface(
            texture->getSharedHandle(),
            texture->getAllocationSize(),
            texture->getWidth(),
            texture->getHeight(),
            texture->getMipLevels(),
            texture->getFormat(),
            &heightmapExtMem,
            &heightmapMipArray,
            &heightmapTex,
            &heightmapSurface);

        if (!imported) {
            LOG_ERROR("[Editor] CUDA import of the heightmap failed; the voxel world stays empty "
                      "and remains editable.");
            terrainFailed = true;
            heightmapHandle.reset();
            return;
        }

        if (compute::svo::SvoManager* svo = simEngine.getSvoManager()) {
            svo->setGlobalFallback(heightmapTex, heightmapSurface,
                                   heightmapHandle->textureIndex.load(), settings.terrainHeightMetres);
        }

        dispatchVoxelisation(texture->getWidth(), texture->getHeight());

        // Released once the import has succeeded: CUDA now holds its own
        // mapping of the texture and a re-voxelisation goes through the
        // heightmapTex branch above rather than through the asset system again.
        heightmapHandle.reset();
    }

    void EditorVoxelWorld::dispatchVoxelisation(uint32_t width, uint32_t height) {
        compute::svo::SvoManager* svo       = simEngine.getSvoManager();
        compute::svo::Voxelizer*  voxelizer = simEngine.getVoxelizer();
        if (!svo || !voxelizer || !heightmapTex) return;

        const compute::svo::SvoWorldConfig config = svo->getWorldConfig();

        compute::svo::VoxelizeOptions opts{};
        opts.worldMinX = config.worldMin.x;
        opts.worldMinY = config.worldMin.y;
        opts.worldMinZ = config.worldMin.z;
        opts.worldMaxX = config.worldMax.x;
        opts.worldMaxZ = config.worldMax.z;

        // Not config.worldMax.y: the heightmap's full range maps onto
        // settings.terrainHeightMetres above the world floor, and the space above
        // that is headroom for the editor to build in. Passing the grid's ceiling
        // instead would stretch the terrain to fill it.
        opts.worldMaxY = config.worldMin.y + settings.terrainHeightMetres;
        opts.heightmapWidth  = width;
        opts.heightmapHeight = height;

        LOG_INFO("[Editor] Voxelising the terrain...");

        // terrainReady is set HERE, from the worker, and not next to the call.
        // voxelizeHeightmap() is asynchronous, and the terrain source the
        // per-chunk restore reads is recorded by that worker -- so treating the
        // dispatch as completion opens a window in which every rock edit is
        // restored against air instead of against the terrain that is about to
        // exist. That window is exactly where a scene's rocks land when the
        // editor opens one at startup.
        voxelizer->voxelizeHeightmap(heightmapTex, opts, [this]() {
            CUDA_CHECK(cuStreamSynchronize(cuda.getAsyncStream()));
            replayPending = true;   // rocks authored while there was no terrain
            terrainReady  = true;   // published last: it is what gates the replay
            LOG_INFO("[Editor] Terrain voxelised - voxel editing is live.");
        });

        voxelisationStarted = true;
    }

    // ==========================================================================
    // ROCK RECONCILIATION
    //
    // Runs every frame and dispatches nothing in the common case. The comparison
    // is against what was last *written into the world*, not against the previous
    // frame's registry, so a value that is dragged away and back to where it
    // started costs one dispatch out and one back rather than one per frame in
    // between.
    // ==========================================================================
    template <typename Component, typename SameFn, typename DispatchFn, typename StoreFn>
    void EditorVoxelWorld::reconcileModifier(entt::registry& registry,
                                             compute::svo::ModifierShape shape,
                                             SameFn&& same, DispatchFn&& dispatch, StoreFn&& store) {
        auto view = registry.view<Component, core::transform, core::UUIDComponent>();

        for (const entt::entity entity : view) {
            const auto& component = view.get<Component>(entity);
            auto&       xf        = view.get<core::transform>(entity);
            const uint64_t key    = view.get<core::UUIDComponent>(entity).value;

            // Zero is the debug panel's reserved key; an entity carrying it would
            // fight that rock for the same placement.
            if (key == core::EngineContext::kDebugRockKey) continue;

            auto it = placed.find(key);
            const bool isNew = (it == placed.end());

            // The shape test is what makes swapping the component on an entity
            // work: the key is unchanged and the transform is unchanged, so
            // without it the parameters of the *other* shape would be compared,
            // find nothing different, and leave the old shape in the world.
            const bool changed = isNew || replayPending
                              || it->second.shape != shape
                              || !same(it->second, component)
                              || !sameFloat3(it->second.position, xf.position)
                              || !sameFloat3(it->second.rotation, xf.rotation)
                              || !sameFloat3(it->second.scale,    xf.scale);

            if (changed) {
                // The modifier inverts this matrix to build its world -> local
                // affine, so a stale one puts the shape where the gizmo was last
                // frame. The panels edit the TRS fields and leave the matrix to
                // whoever consumes it, which here is us.
                xf.currentMatrix = xf.getMatrix();

                // Only a dispatch that actually landed is recorded. A refused one
                // -- the page pool is full, the shape is outside the world, the
                // terrain went away -- must stay uncached, or the next frame's
                // comparison finds nothing changed and it is never retried.
                // Silence, permanently, is the worst possible response to a
                // transient failure.
                if (!dispatch(key, component, xf)) {
                    if (it != placed.end()) it->second.seen = true;
                    continue;
                }

                AppliedRock& applied = placed[key];
                applied.shape    = shape;
                store(applied, component);
                applied.position = xf.position;
                applied.rotation = xf.rotation;
                applied.scale    = xf.scale;
                applied.seen     = true;
            } else {
                it->second.seen = true;
            }
        }
    }

    void EditorVoxelWorld::syncRocks(entt::registry& registry) {
        // Held only while a terrain the scene ASKED for is still voxelising. In
        // an empty world isWorldReady() is true immediately and this falls
        // straight through -- which is the whole point of the distinction: the
        // old test was `!terrainReady`, so a world with no heightmap held its
        // modifiers forever and looked, from the outliner, exactly like a world
        // whose modifiers had silently failed.
        //
        // Where the scene does want terrain, holding here keeps the log quiet
        // during the second or two a world takes to voxelise -- which is
        // precisely when a startup scene's rocks are first seen.
        if (!isWorldReady()) {
            if (!loggedWaitingForTerrain) {
                const auto pending = registry.view<core::VoxelRockComponent>().size()
                                   + registry.view<core::VoxelSphereComponent>().size();
                if (pending > 0) {
                    LOG_INFO("[Editor] {} voxel modifier(s) are waiting for the terrain to finish voxelising.",
                             static_cast<uint32_t>(pending));
                    loggedWaitingForTerrain = true;
                }
            }
            return;
        }

        for (auto& entry : placed) entry.second.seen = false;

        // Both shapes, against one cache and one key space -- which is what lets
        // the sweep below remove either without knowing which it is removing.
        reconcileModifier<core::VoxelRockComponent>(
            registry, compute::svo::ModifierShape::Rock,
            [](const AppliedRock& a, const core::VoxelRockComponent& c) { return sameRock(a.rock, c); },
            [this](uint64_t key, const core::VoxelRockComponent& c, const core::transform& xf) {
                return simEngine.applyRockModifier(key, c, xf);
            },
            [](AppliedRock& a, const core::VoxelRockComponent& c) { a.rock = c; });

        reconcileModifier<core::VoxelSphereComponent>(
            registry, compute::svo::ModifierShape::Sphere,
            [](const AppliedRock& a, const core::VoxelSphereComponent& c) { return sameSphere(a.sphere, c); },
            [this](uint64_t key, const core::VoxelSphereComponent& c, const core::transform& xf) {
                return simEngine.applySphereModifier(key, c, xf);
            },
            [](AppliedRock& a, const core::VoxelSphereComponent& c) { a.sphere = c; });

        // Whatever was not seen is an entity that was deleted, or one whose
        // modifier component was removed. Either way its density has to come out
        // of the world -- nothing else will ever mention that key again.
        for (auto it = placed.begin(); it != placed.end(); ) {
            if (it->second.seen) {
                ++it;
                continue;
            }
            simEngine.removeRockModifier(it->first);
            it = placed.erase(it);
        }

        replayPending = false;
    }

    void EditorVoxelWorld::clearRocks() {
        if (!available) return;

        simEngine.clearAllRockModifiers();
        placed.clear();
    }

    // ==========================================================================
    // THE NUKE
    //
    // clearRocks() above asks the modifier registry to take its placements back
    // out, chunk by chunk, and is correct exactly as far as that registry is an
    // accurate account of the world. This does not ask: it zeroes the storage.
    //
    // The difference is what the user sees. Density that no placement claims --
    // a voxelised terrain, a dispatch that failed after its chunks were
    // materialised, a page leaked before SvoManager could reclaim one -- is
    // invisible to the registry and survives every clearRocks() ever issued.
    // That is the geometry that "refuses to clear".
    //
    // The re-dispatch afterwards is not a separate step: dropping `placed` is
    // all it takes. syncRocks() compares the registry against that cache, so an
    // empty cache means every modifier in the document reads as new and is
    // stamped again on the very next update() -- against the freshly emptied
    // world, in the same order it would have been built in from a file.
    // ==========================================================================
    void EditorVoxelWorld::clearVoxelWorld(entt::registry& registry) {
        if (!available) return;

        simEngine.clearVoxelWorld();

        // The terrain survives a wipe of the density it produced -- the imported
        // texture is still mapped and the settings still name it -- so it has to
        // be voxelised again, exactly as on a fresh load.
        if (terrainRequested() && heightmapTex) {
            voxelisationStarted = false;
            terrainReady        = false;
        }

        placed.clear();
        replayPending = true;

        LOG_INFO("[Editor] Voxel world cleared. Re-dispatching {} modifier(s) from the scene.",
                 static_cast<uint32_t>(registry.view<core::VoxelRockComponent>().size()
                                     + registry.view<core::VoxelSphereComponent>().size()));

        // Immediately rather than next frame, so the viewport the user is
        // looking at when they press the button shows the result of pressing it.
        update(registry);
    }
}
