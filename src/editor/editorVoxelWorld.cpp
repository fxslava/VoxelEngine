#include "editor/editorVoxelWorld.h"

#include "assets/assetManager.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelRenderManager.h"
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
    // Identical to core::Engine's, and it has to stay that way. A scene authored
    // in the editor stores rock transforms in world metres; opening it in the
    // game maps those metres onto whatever grid the game booted with. Two
    // different configs would put the same rock in two different chunks -- the
    // authored file would be correct and both views of it wrong.
    // ==========================================================================
    constexpr uint32_t kGridX = 128;
    constexpr uint32_t kGridY = 20;
    constexpr uint32_t kGridZ = 128;

    constexpr float kWorldMinX = -1000.0f, kWorldMinY = -50.0f, kWorldMinZ = -1000.0f;
    constexpr float kWorldMaxX =  1000.0f, kWorldMaxY =  250.0f, kWorldMaxZ =  1000.0f;

    // The terrain the editor opens onto. Same asset, dimensions and height scale
    // the game's scene uses, for the reason above.
    constexpr const char* kHeightmapUri    = "file://assets/mountain_raw.r32";
    constexpr uint32_t    kHeightmapWidth  = 4097;
    constexpr uint32_t    kHeightmapHeight = 4097;
    constexpr float       kTerrainHeightMetres = 300.0f;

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
}

namespace editor {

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

        compute::svo::SvoWorldConfig worldConfig;
        worldConfig.gridX = kGridX;
        worldConfig.gridY = kGridY;
        worldConfig.gridZ = kGridZ;
        worldConfig.worldMin = XMFLOAT3(kWorldMinX, kWorldMinY, kWorldMinZ);
        worldConfig.worldMax = XMFLOAT3(kWorldMaxX, kWorldMaxY, kWorldMaxZ);

        if (!simEngine.initializeSvo(worldConfig)) {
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

        LOG_INFO("[Editor] Voxel world up: {}x{}x{} chunks over [{}, {}] m.",
                 kGridX, kGridY, kGridZ, kWorldMinX, kWorldMaxX);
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

        // Requested here rather than in the compute phase: it is a 65 MB read off
        // disk that finishes as a DX12 texture, so the device has to be up and
        // the AssetManager's upload path live before it is worth starting.
        if (assets) {
            heightmapHandle = assets->loadHeightmapAsync(kHeightmapUri, kHeightmapWidth, kHeightmapHeight);
        }

        rendererReady = true;
        return true;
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
        heightmapHandle.reset();

        // The texture and surface objects are views onto the imported memory, so
        // they go first; the external memory handle owns the mapping and must
        // outlive them.
        if (heightmapTex)      { cuTexObjectDestroy(heightmapTex);        heightmapTex = 0; }
        if (heightmapSurface)  { cuSurfObjectDestroy(heightmapSurface);   heightmapSurface = 0; }
        if (heightmapMipArray) { cuMipmappedArrayDestroy(heightmapMipArray); heightmapMipArray = nullptr; }
        if (heightmapExtMem)   { cuDestroyExternalMemory(heightmapExtMem);   heightmapExtMem = nullptr; }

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
    // The base field every edit is restored against. Without it
    // RockModifierSystem refuses to dispatch, because a destructive modifier
    // with nothing to restore to can only ever add.
    // ==========================================================================
    void EditorVoxelWorld::updateTerrain() {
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

        if (voxelisationStarted || !heightmapHandle) return;

        if (heightmapHandle->state == core::AssetState::Failed) {
            if (!warnedNoHeightmap) {
                LOG_ERROR("[Editor] Heightmap '{}' could not be loaded. The voxel world stays empty "
                          "and rock edits will be ignored.", kHeightmapUri);
                warnedNoHeightmap = true;
            }
            heightmapHandle.reset();
            return;
        }

        if (heightmapHandle->state != core::AssetState::Ready) return; // still streaming

        rhi::gpuTexture* texture = heightmapHandle->texture.get();
        if (!texture) {
            LOG_ERROR("[Editor] Heightmap reported Ready with no texture; voxelisation skipped.");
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
            LOG_ERROR("[Editor] CUDA import of the heightmap failed; the voxel world stays empty.");
            heightmapHandle.reset();
            return;
        }

        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        compute::svo::Voxelizer*  voxelizer = simEngine.getVoxelizer();
        if (!svo || !voxelizer) {
            heightmapHandle.reset();
            return;
        }

        svo->setGlobalFallback(heightmapTex, heightmapSurface,
                               heightmapHandle->textureIndex.load(), kTerrainHeightMetres);

        const compute::svo::SvoWorldConfig config = svo->getWorldConfig();

        compute::svo::VoxelizeOptions opts{};
        opts.worldMinX = config.worldMin.x;
        opts.worldMinY = config.worldMin.y;
        opts.worldMinZ = config.worldMin.z;
        opts.worldMaxX = config.worldMax.x;
        opts.worldMaxZ = config.worldMax.z;

        // Not config.worldMax.y: the heightmap's full range maps onto
        // kTerrainHeightMetres above the world floor, and the space above that is
        // headroom for the editor to build in. Passing the grid's ceiling instead
        // would stretch the terrain to fill it.
        opts.worldMaxY = config.worldMin.y + kTerrainHeightMetres;
        opts.heightmapWidth  = texture->getWidth();
        opts.heightmapHeight = texture->getHeight();

        LOG_INFO("[Editor] Voxelising the terrain...");

        // terrainReady is set HERE, from the worker, and not next to the call.
        // voxelizeHeightmap() is asynchronous, and the terrain source the
        // modifier tests for is recorded by that worker -- so treating the
        // dispatch as completion opens a window in which every rock edit is
        // refused. That window is exactly where a scene's rocks land when the
        // editor opens one at startup, and because a refused edit still looks
        // "already applied" to the next frame's comparison, they would never be
        // retried and the scene would come up empty.
        voxelizer->voxelizeHeightmap(heightmapTex, opts, [this]() {
            CUDA_CHECK(cuStreamSynchronize(cuda.getAsyncStream()));
            replayPending = true;   // rocks authored while there was no terrain
            terrainReady  = true;   // published last: it is what gates the replay
            LOG_INFO("[Editor] Terrain voxelised - voxel editing is live.");
        });

        voxelisationStarted = true;
        heightmapHandle.reset();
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
    void EditorVoxelWorld::syncRocks(entt::registry& registry) {
        // Held, not attempted, until the terrain is up. The modifier would refuse
        // the edit anyway, and holding here keeps the log quiet during the second
        // or two a world takes to voxelise -- which is precisely when a startup
        // scene's rocks are first seen.
        if (!terrainReady) {
            if (!loggedWaitingForTerrain) {
                const auto pending = registry.view<core::VoxelRockComponent>().size();
                if (pending > 0) {
                    LOG_INFO("[Editor] {} rock(s) are waiting for the terrain to finish voxelising.",
                             static_cast<uint32_t>(pending));
                    loggedWaitingForTerrain = true;
                }
            }
            return;
        }

        for (auto& entry : placed) entry.second.seen = false;

        auto view = registry.view<core::VoxelRockComponent, core::transform, core::UUIDComponent>();

        for (const entt::entity entity : view) {
            const auto& rock = view.get<core::VoxelRockComponent>(entity);
            auto&       xf   = view.get<core::transform>(entity);
            const uint64_t key = view.get<core::UUIDComponent>(entity).value;

            // Zero is the debug panel's reserved key; an entity carrying it would
            // fight that rock for the same placement.
            if (key == core::EngineContext::kDebugRockKey) continue;

            auto it = placed.find(key);
            const bool isNew = (it == placed.end());

            const bool changed = isNew || replayPending
                              || !sameRock(it->second.rock, rock)
                              || !sameFloat3(it->second.position, xf.position)
                              || !sameFloat3(it->second.rotation, xf.rotation)
                              || !sameFloat3(it->second.scale,    xf.scale);

            if (changed) {
                // The modifier inverts this matrix to build its world -> local
                // affine, so a stale one puts the rock where the gizmo was last
                // frame. The panels edit the TRS fields and leave the matrix to
                // whoever consumes it, which here is us.
                xf.currentMatrix = xf.getMatrix();

                // Only a dispatch that actually landed is recorded. A refused one
                // -- the page pool is full, the rock is outside the world, the
                // terrain went away -- must stay uncached, or the next frame's
                // comparison finds nothing changed and the rock is never retried.
                // Silence, permanently, is the worst possible response to a
                // transient failure.
                if (!simEngine.applyRockModifier(key, rock, xf)) {
                    if (it != placed.end()) it->second.seen = true;
                    continue;
                }

                AppliedRock& applied = placed[key];
                applied.rock     = rock;
                applied.position = xf.position;
                applied.rotation = xf.rotation;
                applied.scale    = xf.scale;
                applied.seen     = true;
            } else {
                it->second.seen = true;
            }
        }

        // Whatever was not seen is an entity that was deleted, or one whose rock
        // component was removed. Either way its density has to come out of the
        // world -- nothing else will ever mention that key again.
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
}
