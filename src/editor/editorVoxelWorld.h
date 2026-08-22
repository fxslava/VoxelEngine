#pragma once
// AssetManager and sceneComponents by value rather than by forward declaration:
// the applied-state cache below stores a VoxelRockComponent and an AssetHandle
// handle, and neither is a pointer this could hold incomplete.
#include "assets/assetManager.h"
// By value rather than forward-declared: streamingStatus() RETURNS a
// core::VoxelStreamingStatus, and a return type has to be complete.
#include "core/engineContext.h"
#include "compute/cudaManager.h"
#include "compute/simulationEngine.h"
#include "compute/svo/rockModifierSystem.h" // ModifierShape, for the applied-state cache
// BakeRect by value in the applied-layer cache below, so the complete type is
// needed rather than a forward declaration.
#include "compute/svo/densityArena.h"      // DensityArena::SlotView, for the arena scratch
#include "compute/svo/terrainFootprint.h"
#include "compute/svo/offlineVoxelizer.h"
#include "compute/svo/voxelizeTask.h"
// By value: the per-tick scratch below holds SvoScout::CoarseRequest, which is a
// nested type and so cannot be forward-declared.
#include "compute/svo/svoScout.h"
// The tiered packet streamer, by value. Every member below is owned outright
// rather than held behind a pointer, because their lifetimes are exactly this
// object's and the bring-up order between them is fixed -- store, then I/O
// pool, then RAM cache, then VRAM, then the coordinator on top. Declaring them
// in that order here is what makes the destructor tear them down in reverse,
// which matters: the I/O pool's workers must be joined before the store they
// are reading goes away.
#include "compute/streaming/packetIoThread.h"
#include "compute/streaming/packetStore.h"
#include "compute/streaming/ramStagingCache.h"
#include "compute/streaming/vramPacketManager.h"
#include "compute/streaming/waterfallStreamer.h"
#include "compute/streaming/waterfallBitstreamStore.h"
#include "scene/sceneComponents.h"

#include <DirectXMath.h>
#include <atomic>
#include <cstdint>
#include <entt/entt.hpp>
#include <memory>
#include <optional>
#include <string>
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
        ///
        /// The world comes up EMPTY, at core::GlobalVoxelSettings' defaults.
        /// Nothing is generated and no asset is requested; a scene that wants
        /// terrain says so through applyWorldSettings() once it is open.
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

        /// True once the heightmap has been voxelised. False forever in a world
        /// that has no heightmap, which is the default -- so this is a question
        /// about the terrain and NOT about whether editing works. See
        /// isWorldReady() for that.
        bool hasTerrain() const { return terrainReady; }

        /// True when modifiers may be dispatched: immediately in an empty world,
        /// and once the terrain has finished voxelising in one that asked for
        /// terrain.
        ///
        /// The distinction matters because it used to not exist. Every edit was
        /// gated on a voxelised heightmap, so a world with none refused all of
        /// them -- silently, and including the edits that would have cleared it.
        ///
        /// terrainFailed counts as ready, deliberately. A scene naming a
        /// heightmap that cannot be loaded gets an empty world rather than a
        /// frozen one: the restore target falls back to air, which works, and
        /// the alternative is an editor that silently refuses every edit because
        /// of a missing file it already reported in the log.
        bool isWorldReady() const {
            return available && (!terrainRequested() || terrainReady || terrainFailed);
        }

        /// True once the voxeliser has been handed the heightmap, whether or not
        /// it has finished. Distinct from hasTerrain() on purpose -- see the
        /// .cpp: conflating the two is what makes a scene's rocks silently never
        /// appear.
        bool isVoxelising() const { return voxelisationStarted && !terrainReady; }

        // ----------------------------------------------------------------------
        // WORLD SETTINGS
        // ----------------------------------------------------------------------

        /// The grid and terrain the world is currently running on.
        const core::GlobalVoxelSettings& worldSettings() const { return settings; }

        /// Live streaming figures, flattened for the World Settings readout.
        /// All zeroes when there is no streamer.
        core::VoxelStreamingStatus streamingStatus() const;

        /// Live figures for the tiered packet streamer, flattened for the
        /// Streaming Metrics window. `available` is false when the waterfall
        /// could not be brought up, which is a supported state -- the editor
        /// runs without it exactly as it runs without CUDA.
        core::WaterfallMetrics waterfallMetrics() const;

        /**
         * @brief Reconfigures the world to `next`, rebuilding whatever the
         *        change invalidates.
         *
         * Three tiers of cost, decided here rather than by the caller:
         *
         *   - grid or extent changed  -> the SVO storage is torn down and
         *                                re-created, because the page table is
         *                                sized by the grid and every page index
         *                                in flight names a cell of the old one.
         *   - heightmap changed       -> the world is wiped and the new terrain
         *                                (or no terrain) is loaded.
         *   - nothing changed         -> returns immediately.
         *
         * In every case that does work, the placement cache is dropped so the
         * next update() re-dispatches every voxel modifier in the document
         * against the new world. That is what makes a resize non-destructive to
         * the scene: the entities are the source of truth, the density is not.
         */
        void applyWorldSettings(const core::GlobalVoxelSettings& next);

        /**
         * @brief THE NUKE. Zeroes the entire voxel world -- density pools, page
         *        table, extracted mesh pools, indirect draw arguments -- and
         *        then re-dispatches the scene's live modifier components into
         *        the empty result.
         *
         * Unlike clearRocks() this does not depend on the modifier registry
         * being an accurate account of what is in the world. It is a brute-force
         * wipe of the storage itself, which is the only thing that can remove
         * density nothing on the CPU remembers writing -- a voxelised terrain, a
         * placement dropped by a failed dispatch, or a page leaked before this
         * existed.
         *
         * `registry` is re-scanned afterwards, so procedural components survive
         * the wipe and reappear on the next frame. Pass the document's registry.
         */
        void clearVoxelWorld(entt::registry& registry);

        /// Per frame, outside the recorded frame. Drives the terrain hand-off and
        /// then reconciles the world with the registry.
        void update(entt::registry& registry);

        /// Drops every rock from the world. Called when the document the rocks
        /// belong to goes away -- a new scene, or one loaded over the top.
        void clearRocks();

        // ══ "VOXELIZE PROCEDURAL LAYER" ═══════════════════════════════════════
        //
        // The migration lives here rather than in a panel because it runs against
        // the PAGERS, which this class owns the engine for, and because it spans
        // seconds of ticks -- a panel's state does not.

        /// What a layer's migration would cost, WITHOUT starting it. Fills
        /// @p outPages and @p outBytes and returns false when the layer cannot be
        /// voxelized at all (no paging, empty influence box, outside the world).
        ///
        /// ⚠️ THIS IS WHAT THE DIALOG IS FOR. A voxelized layer's bytes are the
        /// only copy of it and are held for the session, so the estimate goes in
        /// front of the user before anything runs -- the one requirement the old
        /// disabled "Freeze" item stated and the reason it was never a plain menu
        /// action.
        bool estimateVoxelize(entt::registry& registry, uint64_t layerUuid,
                              uint64_t& outPages, uint64_t& outBytes);

        /// Starts the migration. Steps forward once per update() until it
        /// finishes, at which point @p onComplete is called ONCE -- and that is
        /// where the caller destroys the primitives, because it is the first
        /// instant at which nothing needs them any more.
        /// The authored name and blend of the layer being voxelized, so the
        /// VoxelLayer composites exactly as its procedural ancestor did.
        static std::string layerName(const entt::registry& registry, uint64_t uuid);
        static core::VoxelBlendMode layerBlendMode(const entt::registry& registry, uint64_t uuid,
                                                   float& outRadius, int32_t& outOrder);

        /**
         * @brief Migrates a procedural layer onto the codec's rails.
         *
         * @param sourceUuid the LAYER BEING VOXELIZED. Its influence box is the
         *        footprint, and its name and blend are what the result inherits --
         *        a voxelized layer has to composite exactly as its ancestor did,
         *        or pressing the button changes the picture.
         *
         * @param voxelizedUuid the uuid of the entity that will REPRESENT the result,
         *        minted by the caller BEFORE this runs.
         *
         * ⚠️ TWO UUIDS, AND THE SECOND ONE IS WHAT KEEPS UNDO HONEST. The engine's
         * VoxelLayer is keyed by `voxelizedUuid`, so the scene entity the callback
         * creates and the layer it stands for are the same object under two
         * views: the outliner can resolve it, and destroying the entity -- which
         * is what Ctrl+Z does -- unregisters the layer through
         * syncVoxelLayers().
         *
         * Keying it by `sourceUuid` instead (which is what the first version did)
         * leaves the two unrelated: undo revives the primitives, the layer stays
         * registered because nothing names it, and the region composites TWICE.
         * Invisible for a Union and destructive for a Subtract.
         */
        /**
         * @brief What a finished migration hands back.
         *
         * ⚠️ A STRUCT WITH TWO NAMED FIELDS, AND NOT TWO `uint64_t` PARAMETERS,
         * BECAUSE THE SWAP HAS ALREADY HAPPENED ONCE. Shift 23 shipped this as
         * `std::function<void(uint64_t)>` and tickVoxelize() passed the BAKED
         * uuid to a lambda whose parameter was named `sourceUuid`. Both are
         * uint64_t, so nothing complained; the callback then looked the baked
         * uuid up in the scene, found nothing (its entity is the thing the
         * callback exists to create), and returned early. The result was a layer
         * the engine had just spent seconds encoding and that no entity claimed,
         * which syncVoxelLayers() collected on the very next frame:
         *
         *     [Editor] Voxel layer <uuid> has no entity in the scene any more;
         *              unregistering it and repainting its footprint.
         *
         * A silent, total loss of the pass's output, with every counter reading
         * normal. Naming the two fields is what makes that mistake unspellable.
         */
        struct VoxelizeOutcome {
            /// The layer that WAS voxelized -- the CSG subtree to destroy.
            uint64_t sourceUuid = 0;

            /// The uuid the engine keyed the resulting VoxelLayer by. The entity
            /// the callback creates MUST carry this, or the reconcile below sees
            /// a layer nothing claims and drops it.
            uint64_t voxelizedUuid = 0;
        };

        bool beginVoxelize(entt::registry& registry, uint64_t sourceUuid, uint64_t voxelizedUuid,
                           std::function<void(const VoxelizeOutcome&)> onComplete);

        /**
         * @brief Drops engine layers whose scene entity has gone.
         *
         * ⚠️ RECONCILIATION AND NOT A DESTRUCTION HOOK, for the reason syncRocks()
         * reconciles: the undo stack, the Play/Stop snapshot and a scene load all
         * replace entities wholesale, and an entt::on_destroy signal fires for
         * each of those in ways that are hard to tell apart from a real delete.
         * Asking "does a live entity still claim this layer" once a frame answers
         * all of them the same way and cannot be forgotten by a new code path.
         */
        void syncVoxelLayers(entt::registry& registry);

        // ══════════════════════════════════════════════════════════════════
        // PERSISTENCE -- THE SIDECARS BESIDE A .scene
        //
        // A voxelized layer's density is hundreds of megabytes of compressed
        // sectors. It does not go in the `.scene`, which is a hand-diffable JSON
        // document (sceneSerializer.h is explicit about that being the whole
        // reason it is written field by field), and it does not go in the
        // registry, which `engine_core` owns and which may not name a type from
        // the compute layer.
        //
        // So it goes BESIDE the scene, one `.voxel` per layer, in a directory
        // named after the scene:
        //
        //     assets/scenes/Big.scene
        //     assets/scenes/Big.layers/00000000deadbeef.voxel
        //
        // ⚠️ THE FILE IS NAMED BY THE UUID AND NOT BY THE LAYER'S NAME. The uuid
        // is what the scene entity carries and what the engine layer is keyed by
        // (§0.15.5b), it is stable across a rename, and it cannot collide. A
        // name can do none of those three.
        // ══════════════════════════════════════════════════════════════════

        /// The sidecar directory for @p scenePath. Public because the tests and
        /// the UI both want to be able to say where a layer went.
        static std::string layerDirectoryFor(const std::string& scenePath);

        /**
         * @brief Writes every registered layer beside @p scenePath.
         *
         * Called from EditorScene's post-save hook. A layer that is already
         * file-backed and already in the right place costs a path comparison;
         * one that has moved (Save As) costs a file copy; one that has never
         * been saved is serialised out of its store -- see VoxelLayer::saveTo().
         */
        void saveVoxelLayers(entt::registry& registry, const std::string& scenePath);

        /**
         * @brief Opens the sidecars beside @p scenePath for every entity that
         *        claims a layer and has no engine layer yet.
         *
         * ⚠️ READS NO DENSITY. `VoxelLayer::openFile()` takes the header and the
         * sector directory and stops, so a scene carrying a world-covering layer
         * loads at the same speed as one carrying none. The containers arrive
         * afterwards, by radius, through the streamer.
         */
        void loadVoxelLayers(entt::registry& registry, const std::string& scenePath);

        bool voxelizeRunning() const { return voxelizeTask.isRunning(); }
        float voxelizeProgress() const { return voxelizeTask.progress(); }
        uint64_t voxelizeLayer() const { return voxelizingUuid; }
        void cancelVoxelize();

        compute::SimulationEngine* simulation() { return available ? &simEngine : nullptr; }
        CudaManager* cudaManager() { return available ? &cuda : nullptr; }

        /// Rocks currently stamped into the world. For the status bar.
        uint32_t placedRockCount() const { return static_cast<uint32_t>(placed.size()); }

        /**
         * @brief Stamps one brush dab where @p dir from @p origin meets the
         *        ground.
         *
         * The whole of the sculpt tool's contract with the voxel world: the
         * editor hands over a camera ray and a brush, and gets back whether
         * anything was hit. Raycasting HERE rather than in the panel is what
         * keeps the UI layer free of the canvas, CUDA and the world config --
         * the panel knows a mouse position and a radius, and nothing else.
         *
         * @param strength Metres added at the centre. Negative digs.
         * @return False when the ray missed the ground, which is the normal
         *         result of brushing against the sky and not an error.
         */
        bool sculptAlongRay(const DirectX::XMFLOAT3& origin,
                            const DirectX::XMFLOAT3& dir,
                            float radius, float strength);

        /// True when there is a canvas to sculpt. What the tool button greys
        /// itself out on.
        bool canSculpt() const;

        /**
         * @brief Reads the sculpt layer out of VRAM into @p registry's context,
         *        ready for the serialiser.
         *
         * EditorApp installs this as EditorScene's pre-save hook. It is a
         * device-to-host copy of the touched rect and is deliberately NOT done
         * per frame: a long sculpting session's extent can be tens of megabytes,
         * and paying that continuously to be ready for a save that may never
         * come is the wrong trade.
         */
        void captureSculptInto(entt::registry& registry);

        /**
         * @brief Writes one diagnostic snapshot of the paging state to disk.
         *
         * Every density slot across every live cascade, every cached geometry
         * block, the last PageID readback verbatim, and a blocking readback of
         * the scout's per-ray tile buffer -- into a timestamped directory under
         * logs/diagnostics.
         *
         * @return the directory written, or an empty string on failure.
         */
        std::string dumpDebugDiagnostics();

    private:
        /// Pushes a freshly loaded scene's serialised strokes into the live
        /// canvas, once. Driven from update(); see the .cpp for why it needs no
        /// load hook of its own.
        void replaySculptFrom(entt::registry& registry);

    public:

    private:
        /// True when the open settings name a heightmap. False is the default
        /// and means a pristine, all-air world.
        bool terrainRequested() const { return !settings.heightmapUri.empty(); }

        /// Polls the heightmap load, imports it into CUDA and voxelises the
        /// world. A no-op in an empty world, and once terrainReady is set.
        void updateTerrain();

        /// Pushes the authored streaming window into the streamer. Cheap and
        /// idempotent: the streamer reads the radii on its next tick and there
        /// is nothing to rebuild.
        void applyStreamingConfig();

        /**
         * @brief Brings the tiered packet streamer up against the CURRENT world
         *        grid, tearing down whatever was there.
         *
         * Called once at boot and again on every grid change, because the packet
         * space is derived from the grid and every packet index the coordinator
         * holds names a cell of the old one. Failure is recorded and stepped
         * over -- the editor runs without the waterfall exactly as it runs
         * without CUDA.
         */
        void bringUpWaterfall();

        /// Flushes dirty packets, joins the I/O workers and drops the tiers.
        /// Safe to call when nothing was ever brought up.
        void shutdownWaterfall();

        /// Starts the async load of the heightmap the settings name. Requires
        /// the renderer half to be up -- it finishes as a DX12 texture.
        void requestTerrainLoad();

        /// Launches the voxelisation of the ALREADY IMPORTED heightmap.
        ///
        /// Split out of updateTerrain() so a world that has been wiped can be
        /// rebuilt without going back to the asset system: the texture stays
        /// mapped into CUDA across a clearVoxelWorld(), and only the density it
        /// produced is gone.
        void dispatchVoxelisation(uint32_t width, uint32_t height);

        /// Releases the imported heightmap texture and the state derived from
        /// it, so a different one -- or none -- can be loaded over the top.
        void releaseTerrain();

        /// Rebuilds SvoWorldConfig from `settings`. The one place the authored
        /// metres-and-chunks become the compute layer's world description.
        compute::svo::SvoWorldConfig makeWorldConfig() const;

        // ----------------------------------------------------------------------
        // THE 2.5D TERRAIN CANVAS
        // ----------------------------------------------------------------------

        /**
         * @brief Brings the global canvas up if it is not already, and reports
         *        whether one is available to composite into.
         *
         * Idempotent and cheap once it has succeeded, because it is also the
         * RECOVERY path: SimulationEngine::reconfigureVoxelWorld() destroys and
         * re-creates the SvoManager in place on any grid change, and the canvas
         * goes with it. Something has to notice that and rebuild, and a flag set
         * once at boot would not -- it would leave the world after a resize
         * drawing nothing, with no error anywhere to explain it.
         */
        bool ensureGlobalCanvas();

        /**
         * @brief Reconciles the canvas layer stack with the
         *        VoxelHeightmapComponents in `registry`.
         *
         * The terrain counterpart of syncRocks(), and deliberately the same
         * shape: compare against what was last COMPOSITED rather than against
         * last frame's registry, dispatch only what changed, and bound the
         * dispatch by the union of the old and new footprints so dragging one
         * hill does not cost an 8192^2 launch.
         *
         * Layer resolution is asynchronous. A component whose texture is still
         * loading resolves to a null handle and contributes a flat plane; the
         * transition to resolved is itself a change this notices, so the layer
         * appears when the asset lands without anything having to poll.
         */
        void syncTerrainLayers(entt::registry& registry);

        /**
         * @brief Resolves a layer's URI to a CUDA texture, loading it if this is
         *        the first component to ask for it.
         *
         * Returns 0 while the load is in flight or after it has failed -- both
         * of which are states the caller composites through rather than around.
         */
        CUtexObject resolveLayerTexture(const core::VoxelHeightmapComponent& layer);

        /// Releases every imported layer texture. Called at teardown and
        /// whenever the world is reconfigured under the cache.
        void releaseLayerTextures();

        /// Reconciles the density field with the rock entities in `registry`:
        /// dispatches the ones whose transform or parameters changed, and
        /// removes the ones that are gone. This is the "instantly dispatch"
        /// half of a gizmo drag -- and it is also the whole of the mesher
        /// trigger, because the smooth mesh is rebuilt from the density pool
        /// every frame. Writing the pool IS the notification.
        void syncRocks(entt::registry& registry);

        /**
         * @brief The per-shape half of syncRocks(), instantiated once per
         *        modifier component type.
         *
         * A template rather than one loop per shape because the two would be
         * line-for-line identical apart from three expressions, and the parts
         * that would be duplicated are the subtle ones: refreshing
         * currentMatrix before the dispatch, not caching a refused dispatch, and
         * marking `seen` on both the changed and unchanged paths. A second copy
         * that drifted on any of those would produce a shape that stops
         * following its gizmo, or one that is silently never retried -- neither
         * of which looks like a reconciliation bug from the outside.
         *
         * @param same     (const AppliedRock&, const Component&) -> bool. Tests
         *                 only the authored parameters; the transform and the
         *                 shape tag are compared here for every shape alike.
         * @param dispatch (uint64_t, const Component&, const core::transform&)
         *                 -> bool. False means the write was refused and must
         *                 not be cached.
         * @param store    (AppliedRock&, const Component&) -> void. Writes the
         *                 component into the matching member of the cache entry.
         */
        template <typename Component, typename SameFn, typename DispatchFn, typename StoreFn>
        void reconcileModifier(entt::registry& registry,
                               compute::svo::ModifierShape shape,
                               SameFn&& same, DispatchFn&& dispatch, StoreFn&& store);

        /// The authored state of one rock as it was last written into the world.
        /// Compared field by field rather than through a dirty flag on the
        /// component: the gizmo, the inspector and the serialiser all write the
        /// transform directly, and a flag only one of them sets is a rock that
        /// silently stops following two of its three editors.
        struct AppliedRock {
            /// Which of the two parameter blocks below is the authored one.
            /// Compared along with everything else, so swapping the component on
            /// an entity re-dispatches rather than being mistaken for no change.
            compute::svo::ModifierShape shape = compute::svo::ModifierShape::Rock;

            core::VoxelRockComponent   rock;
            core::VoxelSphereComponent sphere;
            core::VoxelCaveComponent   cave;

            DirectX::XMFLOAT3 position{};
            DirectX::XMFLOAT3 rotation{};
            DirectX::XMFLOAT3 scale{};

            /// Cleared at the top of each sync and set as the entity is seen, so
            /// what is still false afterwards is what was deleted.
            bool seen = false;
        };

        // ----------------------------------------------------------------------
        // TERRAIN LAYER STATE
        // ----------------------------------------------------------------------

        /**
         * @brief One heightmap texture, imported once and shared by every layer
         *        naming it.
         *
         * KEYED BY URI, NOT BY ENTITY, because two layers pointing at the same
         * file are the normal way to tile a world -- and importing a 65 MB
         * heightfield once per entity would spend VRAM linearly in a count the
         * user thinks is free.
         */
        struct ResolvedHeightmap {
            std::shared_ptr<core::AssetHandle> handle;

            CUexternalMemory extMem   = nullptr;
            CUmipmappedArray mipArray = nullptr;
            CUtexObject      tex      = 0;
            CUsurfObject     surface  = 0;

            /// The load or the import failed. Sticky, so a missing file is
            /// complained about once rather than retried every frame forever.
            bool failed = false;

            /// Swept the same way `placed` is: what no live component named
            /// this frame is released.
            bool seen = false;
        };
        std::unordered_map<std::string, ResolvedHeightmap> layerTextures;

        /**
         * @brief The authored state of one terrain layer as it was last
         *        composited into the canvas.
         *
         * Holds the RECT as well as the parameters, and that is the part worth
         * keeping: when a layer moves or is deleted, the canvas has to be
         * rebuilt over where it USED to be as well as where it is now, and by
         * then the component no longer says where that was.
         */
        struct AppliedTerrainLayer {
            core::VoxelHeightmapComponent authored;
            CUtexObject                   tex = 0;
            compute::svo::BakeRect        rect;
            bool                          seen = false;
        };
        std::unordered_map<uint64_t, AppliedTerrainLayer> appliedLayers;

        core::EngineContext* ctx = nullptr;
        core::AssetManager*  assets = nullptr;

        /// Held past initializeRenderer() because the canvas has to be rebuilt
        /// after a grid change, and that happens long after boot.
        renderer::renderTargetManager* targets = nullptr;

        /// The authored description of the world. Defaults are an empty grid
        /// with no terrain, which is what the editor now boots into.
        core::GlobalVoxelSettings settings;

        /// The last settings that failed validation, so the per-frame
        /// reconciliation complains once about a bad scene file rather than
        /// once per frame for as long as it is open.
        std::optional<core::GlobalVoxelSettings> rejectedSettings;

        /// Settings with the lifetime of the INSTALLATION rather than of the
        /// scene -- today, the geometry cache's pool sizes. Loaded in
        /// initializeCompute() so it is available before the renderer sizes its
        /// pools, and written back by cmdApplyGeometryCacheBudget. Held here
        /// rather than in EditorApp because everything in it is about the voxel
        /// world; the day something else needs a persisted setting it should
        /// move up, not be copied.
        core::EngineConfig engineConfig;

        CudaManager               cuda;
        compute::SimulationEngine simEngine;

        // ----------------------------------------------------------------------
        // THE WATERFALL
        //
        // Declared bottom-up so destruction runs top-down: the coordinator goes
        // first, then the VRAM tier, then the RAM cache, then the I/O pool --
        // whose worker threads must be joined before the store they are reading
        // is destroyed. Reordering these members is a use-after-free at exit.
        // ----------------------------------------------------------------------
        compute::streaming::FilePacketStore       packetStore;
        compute::streaming::PacketIoThreadPool    packetIo;
        compute::streaming::RamStagingCache       packetRam;
        compute::streaming::VramPacketManager     packetVram;
        compute::streaming::WaterfallStreamerSystem waterfall;

        /// The density pager's bitstream store, over the RAM tier above. Last in
        /// the group and therefore destroyed first, which is right: it pins
        /// packets in packetRam and must give them back before that shuts down.
        ///
        /// ⚠️ The pager holds a RAW POINTER to this. bringUpWaterfall() hands it
        /// over and shutdownWaterfall() takes it back, in that order and with
        /// nothing in between -- a store destroyed while the pager still names it
        /// is a use-after-free on the next eviction, a frame or two later.
        compute::streaming::WaterfallBitstreamStore packetBitstreams;

        /// True once every tier came up. False is a supported state and means
        /// the editor simply does not page packets -- the density path is
        /// unaffected, because VoxelStreamer is still what fills the page pool.
        bool waterfallReady = false;

        /// Complained about once rather than once per frame.
        bool warnedWaterfallUnavailable = false;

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

        /// Reused by the Density Cache window's slot query. A member and not a
        /// local because that hook runs every frame the window is open and the
        /// answer is one entry per arena slot -- 8,192 at the shipping defaults,
        /// which is an allocation per frame for a window whose whole job is to
        /// not perturb what it is measuring.
        std::vector<compute::svo::DensityArena::SlotView> arenaSlotScratch;

        // ── The layer bake in progress, if any ───────────────────────────────
        //
        // ⚠️ DECLARATION ORDER IS THE LIFETIME RULE HERE. The task's destructor
        // cancels and joins its worker, and that worker holds a raw pointer to
        // the voxelizer below it. Members are destroyed in REVERSE declaration
        // order, so declaring the task FIRST is what guarantees the thread is
        // joined before the scratch pool, the encoder and the stream it is using
        // are freed. Swapping these two lines is a use-after-free that only
        // reproduces when the editor is closed mid-bake.
        compute::svo::VoxelizeTask      voxelizeTask;
        compute::svo::OfflineVoxelizer  offlineVoxelizer;

        /// `allocFailures` as of the PREVIOUS heartbeat, so the bake line can
        /// print a DELTA beside the running total.
        ///
        /// ⚠️ THE TOTAL ALONE IS UNREADABLE AND HAS BEEN MISREAD. `allocFail` is
        /// cumulative and never reset, so a cold start that refused a thousand
        /// blocks and then settled prints the same large number forever -- which
        /// reads as "climbing" to anyone who does not diff two heartbeats by
        /// hand. Shift 29 lost a session to exactly that reading. The delta is
        /// the number that answers the question actually being asked, and `+0`
        /// beside a big total is the shape of a drained backlog.
        uint64_t lastAllocFailures = 0;

        /// The uuid the finished bake will be keyed by, minted by the caller
        /// before anything ran. Held for the length of the bake because the
        /// VoxelLayer is not created until the bytes exist -- see
        /// finishVoxelize().
        uint64_t voxelizingUuid = 0;

        /// The layer the pass is READING, as against `voxelizingUuid`, which is
        /// the one it is WRITING. Held for the whole pass because the completion
        /// callback needs it to find the primitives it is about to destroy --
        /// and holding it is what stopped the callback being handed the baked
        /// uuid under a parameter named `sourceUuid`. See VoxelizeOutcome.
        uint64_t voxelizingSourceUuid = 0;

        /// Where this scene's `.voxel` sidecars live, or empty for a scene that
        /// has never been saved. Set by save and by load; read by the voxelize
        /// completion path, which writes a freshly baked layer out immediately
        /// rather than waiting for the next Ctrl+S -- see saveVoxelLayers().
        std::string layerDirectory;

        /// The scout's coarse requests, drained once per tick. A member so the
        /// steady state allocates nothing -- the same reason every other
        /// per-tick scratch in this class is one.
        std::vector<compute::svo::SvoScout::CoarseRequest> scoutCoarseScratch;

        /// Where the camera was on the last extractForCamera(). Kept only so the
        /// L2 debug view can report each resident sector's distance from the
        /// viewer -- which is the one reading that says whether radius-based
        /// sector streaming is working, and which no counter can give.
        DirectX::XMFLOAT3 lastEye{ 0.0f, 0.0f, 0.0f };

        /// Called ONCE, when the bake has landed. This is where the caller
        /// destroys the primitives -- see beginVoxelize() on why it cannot happen
        /// any earlier.
        std::function<void(const VoxelizeOutcome&)> voxelizeComplete;

        /// What the finished layer inherits from its procedural ancestor, captured
        /// at beginVoxelize() while the registry is in hand.
        ///
        /// ⚠️ CAPTURED UP FRONT AND NOT LOOKED UP AT THE END. The bake runs on a
        /// worker for seconds, during which the user may rename, re-blend or
        /// delete the source layer -- and a baked layer that picked up a blend
        /// mode the user changed halfway composites differently from the layer it
        /// replaced, which is the one thing the migration promises it does not do.
        compute::svo::VoxelLayerDesc pendingLayerDesc;

        /// Collects a finished bake, builds the layer and fires the completion
        /// callback. Called from update(); a no-op while the worker is running.
        void tickVoxelize();

        /// The main-thread half: turns an OfflineVoxelizeResult into a registered
        /// VoxelLayer. False when the result was incomplete or the layer would
        /// not come up, in which case NOTHING is registered and the CSG stack is
        /// left describing the region exactly as it did.
        bool finishVoxelize(const compute::svo::OfflineVoxelizeResult& result);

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

        /// The scene asked for terrain and it could not be produced -- the file
        /// is missing, or the CUDA import failed. The world then behaves as an
        /// empty one rather than as one that is still loading; see
        /// isWorldReady().
        bool terrainFailed = false;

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
