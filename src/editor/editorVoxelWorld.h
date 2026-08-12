#pragma once
// AssetManager and sceneComponents by value rather than by forward declaration:
// the applied-state cache below stores a VoxelRockComponent and an AssetHandle
// handle, and neither is a pointer this could hold incomplete.
#include "assets/assetManager.h"
#include "compute/cudaManager.h"
#include "compute/simulationEngine.h"
#include "scene/sceneComponents.h"

#include <DirectXMath.h>
#include <atomic>
#include <cstdint>
#include <entt/entt.hpp>
#include <memory>
#include <unordered_map>

namespace core     { struct EngineContext; class transform; }
namespace rhi      { class graphicsDevice; }
namespace renderer { class renderTargetManager; }

namespace editor {

    // ==========================================================================
    // EDITOR VOXEL WORLD
    //
    // The editor's half of the voxel pipeline: CUDA, the SVO storage, the
    // terrain source, and the loop that turns edits in the registry into writes
    // into the global density field.
    //
    // It is the editor's counterpart to what core::Engine does around
    // SimulationEngine, and it exists as its own type for one reason: the engine
    // brings the voxel world up as a fixed part of its boot sequence, while the
    // editor has to survive without it. A machine with no CUDA, or a content
    // root with no heightmap, must still open a scene, move a mesh and save --
    // so every failure here is recorded and stepped over rather than propagated.
    // isAvailable() is what everything downstream tests.
    //
    // WHAT IT DOES NOT OWN
    //
    // No DX12 interop and no VoxelRenderManager. Those belong to whoever draws
    // the voxels; this type's contract ends at the density pool being correct.
    // That split is deliberate and is what lets the modifier work -- and be
    // tested -- in a build whose viewport cannot yet display the result.
    // ==========================================================================
    class EditorVoxelWorld {
    public:
        // ----------------------------------------------------------------------
        // TWO-PHASE BRING-UP
        //
        // The split is not cosmetic; it is the ordering core::Engine already
        // obeys, for a reason that only shows up as an empty viewport:
        //
        //   initializeCompute()  CUDA, the SVO and the modifier. No DX12 at all.
        //   -- the renderer builds its pipeline here, capturing voxelRenderer() --
        //   initializeRenderer() the voxel renderer's DX12 half: the shared
        //                        buffers CUDA and D3D12 both map.
        //
        // IndirectVoxelPass takes the VoxelRenderManager pointer at construction
        // and the buffers behind it are created afterwards, so the pipeline has
        // to be built between the two calls -- not before, or the pass gets a
        // null and stays disabled forever.
        // ----------------------------------------------------------------------

        /// Brings up CUDA and the SVO, and publishes the rock commands onto
        /// `context`. Never throws and never fails the caller: a false return
        /// means the editor runs without voxels, which is a supported state.
        bool initializeCompute(core::EngineContext* context, core::AssetManager* assetManager);

        /// Brings up the DX12 interop half and starts the terrain load. `device`
        /// and `rtManager` must be the editor's own.
        bool initializeRenderer(rhi::graphicsDevice* device,
                                renderer::renderTargetManager* rtManager,
                                HANDLE simFenceSharedHandle);

        /// The manager the render pipeline draws voxels from. Null until
        /// initializeCompute() has succeeded -- which is exactly what leaves
        /// IndirectVoxelPass disabled on a machine with no CUDA.
        compute::render::VoxelRenderManager* voxelRenderer();

        /// Runs the per-frame extraction that fills the buffers the voxel pass
        /// draws from: LOD selection, shell-cube extraction and the Marching
        /// Cubes surface, all from the engine's own VoxelRenderManager.
        ///
        /// `view`/`projection` are the editor camera's, so the LOD bands and the
        /// VRAM governor measure distance from where the user is actually
        /// looking rather than from the origin.
        void extractForCamera(const DirectX::XMFLOAT3& eye,
                              const DirectX::XMFLOAT3& focus,
                              float fovY, float aspect, float nearZ, float farZ,
                              uint64_t waitValue, uint64_t signalValue);

        void destroy();

        /// True once CUDA and the SVO storage are up. Says nothing about the
        /// terrain -- see hasTerrain().
        bool isAvailable() const { return available; }

        /// True once the heightmap has been voxelised. Until then an edit has no
        /// base field to be restored against and RockModifierSystem refuses it,
        /// so rocks authored before this are held and replayed when it flips.
        bool hasTerrain() const { return terrainReady; }

        /// True once the voxeliser has been handed the heightmap, whether or not
        /// it has finished. Distinct from hasTerrain() on purpose -- see the
        /// .cpp: conflating the two is what makes a scene's rocks silently never
        /// appear.
        bool isVoxelising() const { return voxelisationStarted && !terrainReady; }

        /// Per frame, outside the recorded frame. Drives the terrain hand-off and
        /// then reconciles the world with the registry.
        void update(entt::registry& registry);

        /// Drops every rock from the world. Called when the document the rocks
        /// belong to goes away -- a new scene, or one loaded over the top.
        void clearRocks();

        compute::SimulationEngine* simulation() { return available ? &simEngine : nullptr; }
        CudaManager* cudaManager() { return available ? &cuda : nullptr; }

        /// Rocks currently stamped into the world. For the status bar.
        uint32_t placedRockCount() const { return static_cast<uint32_t>(placed.size()); }

    private:
        /// Polls the heightmap load, imports it into CUDA and voxelises the
        /// world. A no-op once terrainReady is set.
        void updateTerrain();

        /// Reconciles the density field with the rock entities in `registry`:
        /// dispatches the ones whose transform or parameters changed, and
        /// removes the ones that are gone. This is the "instantly dispatch"
        /// half of a gizmo drag -- and it is also the whole of the mesher
        /// trigger, because the smooth mesh is rebuilt from the density pool
        /// every frame. Writing the pool IS the notification.
        void syncRocks(entt::registry& registry);

        /// The authored state of one rock as it was last written into the world.
        /// Compared field by field rather than through a dirty flag on the
        /// component: the gizmo, the inspector and the serialiser all write the
        /// transform directly, and a flag only one of them sets is a rock that
        /// silently stops following two of its three editors.
        struct AppliedRock {
            core::VoxelRockComponent rock;
            DirectX::XMFLOAT3 position{};
            DirectX::XMFLOAT3 rotation{};
            DirectX::XMFLOAT3 scale{};

            /// Cleared at the top of each sync and set as the entity is seen, so
            /// what is still false afterwards is what was deleted.
            bool seen = false;
        };

        core::EngineContext* ctx = nullptr;
        core::AssetManager*  assets = nullptr;

        CudaManager               cuda;
        compute::SimulationEngine simEngine;

        // Keyed by the entity's UUID, which is what the modifier keys placements
        // by. An entt handle would not survive the Play/Stop snapshot rebuild.
        std::unordered_map<uint64_t, AppliedRock> placed;

        std::shared_ptr<core::AssetHandle> heightmapHandle;

        // The imported heightmap. Held for the process lifetime: SvoManager keeps
        // the texture object as the world's fallback surface and the voxeliser
        // reads it on every chunk rebuild, which is every rock edit.
        CUexternalMemory  heightmapExtMem   = nullptr;
        CUmipmappedArray  heightmapMipArray = nullptr;
        CUtexObject       heightmapTex      = 0;
        CUsurfObject      heightmapSurface  = 0;

        bool available = false;

        /// True once the DX12 interop half is up. Extraction before that would
        /// write into buffers that do not exist yet.
        bool rendererReady = false;

        /// Set from voxelizeHeightmap()'s completion callback, which runs on the
        /// voxeliser's worker thread -- hence the atomic. It must NOT be set when
        /// the voxelisation is merely dispatched: the terrain source the modifier
        /// tests for is recorded by that worker, so a rock edited in the window
        /// between the two is refused.
        std::atomic<bool> terrainReady{ false };

        /// Guards against requesting the voxelisation twice.
        bool voxelisationStarted = false;

        /// Set when the terrain arrives, so the next sync re-dispatches every
        /// rock that was authored while there was nothing to stamp it against.
        bool replayPending = false;

        /// True while the terrain-not-ready message has been reported once.
        bool loggedWaitingForTerrain = false;

        /// Frames extracted, for the periodic geometry readout.
        uint32_t extractCount = 0;

        /// One complaint per condition rather than one per frame.
        bool warnedNoHeightmap = false;
    };
}
