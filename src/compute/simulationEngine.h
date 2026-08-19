#pragma once
#include "compute/cudaManager.h"
#include "compute/graph/simGraph.h"
#include "core/engineConfig.h"       // core::VoxelMemoryBudget
#include "scene/sceneComponents.h"   // core::VoxelRenderMode
#include "compute/svo/voxelLayer.h"
#include "compute/svo/densityCompositor.h"
#include "scene/simComponents.h"
#include <entt/entt.hpp>
#include <vector>
#include <memory>
#include <string>

// Forward declarations — keeps the compute layer free of DX12/SVO headers
namespace rhi                { class graphicsDevice; }
namespace renderer           { class renderTargetManager; }
namespace compute::svo       { class SvoManager; class Voxelizer; class MeshBuilder; struct SvoWorldConfig;
                               class RockModifierSystem; class VoxelStreamer;
                               class DensityPager; class IBitstreamStore;
                               class BitstreamArena; class TieredBitstreamStore;
                               class CoarsePager;
                               class SectorBitstreamStore; class CascadeSectorSpace;
                               class DensityCompositor; class VoxelLayerRegistry;
                               struct VoxelStreamingConfig; }
namespace compute::render    { class VoxelRenderManager; }
namespace core               { struct VoxelRockComponent; struct VoxelSphereComponent;
                               struct VoxelCaveComponent;
                               struct VoxelHeightmapComponent; class transform; }

namespace compute {

    // ── Particle Pool ──────────────────────────────────────────────────────────
    // A single CUDA allocator for all particle systems.
    // Hands out slices (ParticleSlice) from one large cuMemAlloc.
    // Free slots are tracked on the GPU — no CPU-side free list is needed.
    class CudaParticlePool {
    private:
        CUdeviceptr m_pool     = 0;
        size_t      m_capacity = 0;  // bytes
        size_t      m_head     = 0;  // bump pointer, in bytes

        // Conservative per-slice CUB temp reserve (~40–80 KB for 10M particles).
        static constexpr size_t CUB_TEMP_RESERVE = 1u << 20; // 1 MB
        static constexpr size_t ALIGN            = 256;

        static size_t alignUp(size_t v) { return (v + ALIGN - 1) & ~(ALIGN - 1); }

    public:
        bool          initialize(CudaManager* cuda, uint32_t maxTotalParticles);
        ParticleSlice alloc(uint32_t count);
        void          free(ParticleSlice) { /* bump allocator: reclaiming individual slices is not implemented */ }
        void          destroy();
    };

    // ── Simulation Engine ──────────────────────────────────────────────────────
    class SimulationEngine {
    private:
        // ── Sync Fence ────────────────────────────────────────────────────────
        CUexternalSemaphore m_sharedFence = nullptr;
        // Bridge async → main stream: the DX12 fence signal must not outrun extraction.
        CUevent m_extractDoneEvent = nullptr;
        // Bridge main → async stream: extraction reads the voxel pools that the
        // sim graphs (erosion etc.) write on the main stream within the same frame.
        CUevent m_simDoneEvent = nullptr;

        // ── Compute Context ───────────────────────────────────────────────────
        CudaManager* m_cuda = nullptr;

        // ── Particle Pool ─────────────────────────────────────────────────────
        CudaParticlePool m_particlePool;

        // ── Simulation Graphs ─────────────────────────────────────────────────
        std::vector<std::unique_ptr<SimGraph>> m_activeGraphs;
        std::vector<uint32_t>                  m_freeGraphIds;

        // ── SVO ───────────────────────────────────────────────────────────────
        std::unique_ptr<svo::SvoManager>            m_svoManager;
        std::unique_ptr<svo::Voxelizer>             m_voxelizer;
        std::unique_ptr<svo::MeshBuilder>           m_meshBuilder;
        std::unique_ptr<render::VoxelRenderManager> m_voxelRenderer;
        std::unique_ptr<svo::RockModifierSystem>    m_rockSystem;
        std::unique_ptr<svo::VoxelStreamer>         m_streamer;

        /// Null unless initializeSvo() was asked for an arena. See
        /// densityPagingEnabled in core::VoxelMemoryBudget -- null is the
        /// pre-shift-15 behaviour byte for byte.
        std::unique_ptr<svo::DensityPager>          m_densityPager;

        // ══ THE COMPOSITING PIPELINE ════════════════════════════════════════
        //
        // The registry is every voxelized layer in the world -- each owning its
        // own bitstreams and its own unpack cache -- and the compositor is what
        // the pager's regenerator now points at. Together they are what makes a
        // global density page OUTPUT rather than storage, which is the property
        // that lets the arena discard anything and rebuild it.
        //
        // Owned here rather than by the editor because they must outlive a scene
        // load exactly as the pager does, and because SimulationEngine is what
        // installs the regenerator that captures them.
        std::unique_ptr<svo::VoxelLayerRegistry>    m_voxelLayers;
        std::unique_ptr<svo::DensityCompositor>     m_compositor;

        // ══ THE PAGER'S ONE STORE SLOT, AND THE TWO TIERS BEHIND IT ═══════════
        //
        // Both null unless there is a pager. Declared AFTER it and destroyed in
        // destroy() after it too, because the pager holds the tiered store by raw
        // pointer and an encode completing during teardown writes through it.
        //
        // The warm cache is a plain RAM budget with no device and no disk, so it
        // survives everything the durable tier does not: a grid change tears the
        // waterfall down and rebuilds it, and setDensityBitstreamStore() re-points
        // only the durable half.
        std::unique_ptr<svo::BitstreamArena>        m_densityWarmCache;
        std::unique_ptr<svo::TieredBitstreamStore>  m_densityStore;

        /// The pager's OWN store, captured before the tiered one displaced it.
        /// What the durable tier falls back to when the waterfall detaches -- it
        /// is a HostBitstreamStore, which keeps everything, so a sculpted chunk
        /// between two grid changes is held rather than forgotten.
        svo::IBitstreamStore*                       m_pagerOwnedStore = nullptr;

        // ══ L2's SECTOR SCHEMA, OVER THE SAME POOL ═══════════════════════════
        //
        // Held by unique_ptr rather than by value so this header keeps its
        // forward declarations -- every other svo type here is forward-declared
        // and including sectorSpace.h would drag svoManager.h into everything
        // that includes the engine.
        //
        // ⚠️ THE ADDRESS IS HANDED TO BOTH PAGERS AND MUST OUTLIVE THEM. A
        // unique_ptr's pointee does not move when the unique_ptr does, which a
        // by-value member would not have guaranteed against a future reseat.
        std::unique_ptr<svo::CascadeSectorSpace>    m_sectorSpace;
        std::unique_ptr<svo::SectorBitstreamStore>  m_sectorStore;

        /// Null unless the coarse cascades were asked for. The uniform-page
        /// migration's residency half: LOD1 and LOD2 pages, keyed by GROUP,
        /// filled by CSG re-evaluation at the cascade's step. Null leaves both
        /// coarse cascades on the pre-migration per-chunk mip pools, which is
        /// what SvoManager::samplingFor() answers for a dormant cascade.
        std::unique_ptr<svo::CoarsePager>           m_coarsePager;

    public:
        // ── Lifecycle ─────────────────────────────────────────────────────────

        // Declared here and defined in the .cpp because every member above is a
        // unique_ptr to a forward-declared type: the implicit destructor would
        // be instantiated in whichever translation unit happens to construct a
        // SimulationEngine, and can only delete a complete type. This used to
        // compile only because the includers pulled the SVO headers in by
        // another route -- an accident that broke the moment a member was added
        // whose header they did not already include.
        SimulationEngine();
        ~SimulationEngine();

        SimulationEngine(const SimulationEngine&)            = delete;
        SimulationEngine& operator=(const SimulationEngine&) = delete;

        // Particle pool initialization. Called right after cuda.initialize().
        bool initialize(CudaManager* cudaManager, uint32_t maxTotalParticles = 10'000'000);

        // SVO storage initialization (CUDA only).
        // Called after initialize(), before renderer.initializePipelines().
        /**
         * @param densityArenaSlots 0 -- the default -- keeps the world entirely
         *        resident: @p maxPages pages are allocated and nothing is ever
         *        paged. Non-zero TURNS THE PAGER ON, and the page pool is then
         *        sized by this rather than by @p maxPages, which is where the
         *        1.14 GiB at the shipping defaults goes.
         *
         *        ⚠️ IT HAS TO BE DECIDED HERE AND NOT LATER. The arena reserves
         *        one page per slot for life and SvoManager's pools are one
         *        allocation each, so enabling paging after the fact would mean
         *        allocating the full pool and immediately throwing it away --
         *        which is the cost this exists to avoid. Everything else the
         *        pager needs (a store, a regenerator) can be attached
         *        afterwards; the size cannot.
         */
        /**
         * @param coarsePages  pages each cascade's pool holds, indexed by
         *        cascade. Null -- the default -- or all zero leaves every coarse
         *        cascade dormant: LOD1 and LOD2 fall back to the PRE-MIGRATION
         *        per-chunk 16^3 and 8^3 mip pages off the shared page table, and
         *        LOD3 and deeper simply do not exist, having never had a
         *        per-chunk representation to fall back to. Non-zero brings up
         *        that cascade's own page table and pool and pages GROUPS through
         *        it, so a LOD1 page covers 2x2x2 chunks (64 m), a LOD2 page
         *        4x4x4 (128 m), and a LOD10 page 1024^3 (32 km).
         *
         *        Entry 0 is ignored: LOD0 is the fine cascade and its residency
         *        is @p densityArenaSlots.
         *
         *        These are a RESIDENCY, not a capacity: full LOD1 residency over
         *        the editor's grid is 1.28 GiB, which is more than the paging
         *        work reclaims. See CoarsePagerConfig and
         *        core::VoxelMemoryBudget::coarsePages.
         *
         * @param cascadeCount entries in @p coarsePages. Entries past the
         *        engine's own SVO_MAX_LODS are ignored rather than refused --
         *        this header cannot see that constant (it forward-declares every
         *        svo type), and a config written for a deeper build should
         *        degrade rather than fail to open a scene.
         *
         *        ⚠️ REQUIRES @p densityArenaSlots. The coarse cascades page
         *        against a world whose fine cascade is paged; bringing them up
         *        over a fully-resident pool would be a half-migrated page table,
         *        which §0.8.5 names as the one state nothing can proceed from.
         */
        bool initializeSvo(const svo::SvoWorldConfig& config,
                           uint32_t maxPages  = 32768,
                           uint32_t maxChunks = 256 * 256 * 128,
                           uint32_t densityArenaSlots = 0,
                           const uint32_t* coarsePages = nullptr,
                           uint32_t cascadeCount = 0);

        // SVO render-side initialization (CUDA + DX12 interop).
        // Called after renderer.initializePipelines().
        // maxShellVoxels: classic-cube instance capacity per LOD per frame slot.
        //   Raised to 300k because the extraction kernels silently DROP voxels past
        //   this bound (render.cu), which showed up as holes in the near field at LOD0.
        //   Cost is 8 bytes per slot: 3 LODs * 2 slots * 300k * 8 B = 13.7 MiB.
        // maxMcCells: Marching Cubes cell capacity per LOD, deliberately independent
        //   of the above. A cell is 8 bytes here; the vertices it produces are billed
        //   separately against the budget below.
        // maxTotalSmoothVertices: global ceiling on smooth-mesh geometry, shared by
        //   every LOD and enforced by VramBudgetManager. This used to be reserved per
        //   LOD at the worst case (maxMcCells * 15 each), which is what made the MC
        //   budget unaffordable to raise. 0 keeps one LOD's former allocation as the
        //   whole-world budget, i.e. a 3x reduction at the defaults.
        // cacheBudget / initialRenderMode: the persistent geometry cache holds ONE
        //   representation and sizes its pool from the engine config, so both have
        //   to be known before the pool is allocated. Defaulted so a caller with no
        //   config file (core::Engine, the tests) keeps the shipping behaviour.
        bool initializeSvoRenderer(rhi::graphicsDevice*           device,
                                   renderer::renderTargetManager* rtManager,
                                   uint32_t maxTiles       = 256 * 256,
                                   uint32_t maxShellVoxels = 300000,
                                   uint32_t maxMcCells     = 256 * 256,
                                   uint32_t maxTotalSmoothVertices = 0,
                                   const core::VoxelMemoryBudget& cacheBudget = {},
                                   core::VoxelRenderMode initialRenderMode = core::VoxelRenderMode::SmoothMesh);

        // DX12 fence registration. Called once after the renderer is up.
        bool registerSyncFence(HANDLE fenceSharedHandle);

        // ── The nuke ──────────────────────────────────────────────────────────
        //
        // A brutal, guaranteed wipe of the voxel world: the density pools and
        // page table are zeroed, every extracted mesh pool and indirect draw
        // argument is reset to 0, and the modifier registry is dropped.
        //
        // Distinct from clearAllRockModifiers() below, and the distinction is
        // the point. That one asks the registry to take its own placements back
        // out chunk by chunk, and is only ever as complete as the registry is
        // accurate. This does not consult the registry at all, so it also
        // removes density nothing on the CPU remembers writing -- a voxelised
        // terrain, a dispatch that failed after materialising its chunks, a page
        // leaked before the pool could reclaim one. That density is what
        // survives every "clear" and looks, from the viewport, like geometry
        // that refuses to go away.
        //
        // The world is left EMPTY. Re-dispatching whatever should still be in it
        // is the caller's, because only the caller knows what that is -- the
        // editor simply drops its applied-state cache and lets the next
        // reconciliation pass stamp the scene's components in again.
        //
        // Blocking. It makes the GPU idle before it writes anything and does not
        // return until the wipe has landed; both are necessary, see the .cpp.
        void clearVoxelWorld();

        // Rebuilds the SVO storage at a new world configuration, in place.
        //
        // The page table is sized by the grid and every page index in existence
        // names a cell of the old one, so a grid change cannot be applied to
        // live storage -- this tears it down and brings it back up while
        // preserving the SvoManager's ADDRESS, which three other systems hold.
        //
        // Leaves the world empty and the terrain source invalidated: whatever
        // filled the old grid was built against dimensions that no longer apply.
        // Returns false if the new configuration could not be allocated, in
        // which case the voxel world is unusable and the caller should disable
        // it rather than carry on.
        bool reconfigureVoxelWorld(const svo::SvoWorldConfig& config);

        // Blocks until no voxel work is in flight anywhere in the CUDA context.
        // Public because a host that drives its own frame -- the editor -- has
        // to be able to fence before it reconfigures resources the render graph
        // has already been handed.
        void waitForVoxelWorkIdle();

    private:
        /// Orders an edit on `stream` after anything the streamer has queued.
        /// Device-side; see the .cpp for the race it closes.
        void orderEditAfterStreaming(CUstream stream);

    public:

        // ── Fence primitives ──────────────────────────────────────────────────
        //
        // update() uses these internally. They are public so a host that drives
        // extraction itself -- the editor, whose camera is not an entity in the
        // document and so cannot be found by update()'s registry scan -- can
        // reproduce the same synchronisation instead of going without it.
        //
        // All three are no-ops when no shared fence has been registered.

        // Makes `stream` wait until DX12 has signalled `value`, i.e. until it has
        // finished reading the buffers this frame is about to overwrite.
        void waitOnSyncFence(uint64_t value, CUstream stream);

        // Tells DX12 that everything queued on `stream` up to here is done.
        void signalSyncFence(uint64_t value, CUstream stream);

        // Orders the main stream after the extraction that runs on the async one.
        // Must be called between extractRenderData() and signalSyncFence(), or
        // the signal can outrun the writes it is meant to be reporting.
        void bridgeExtractionToMainStream();

        void destroy();

        // ── Particle Graphs ───────────────────────────────────────────────────

        // Allocates a slice from the pool. The caller fills SimDataBundle and passes it to createGraph.
        ParticleSlice allocParticleSlice(uint32_t count);
        uint32_t      createGraph(SimDataBundle bundle, const std::string& name = "UnnamedGraph");
        SimGraph*     getGraph(uint32_t id);
        void          destroyGraph(uint32_t id);

        // ── Per-frame ─────────────────────────────────────────────────────────

        // waitValue  — the fence value we wait on from DX12 (previous frame's render finished).
        // signalValue — the fence value we signal to DX12 (simulation finished).
        void update(entt::registry& registry, float dt, uint64_t waitValue, uint64_t signalValue);

        // ── SVO Accessors ─────────────────────────────────────────────────────

        svo::SvoManager*            getSvoManager()    const { return m_svoManager.get(); }
        svo::Voxelizer*             getVoxelizer()     const { return m_voxelizer.get(); }
        svo::MeshBuilder*           getMeshBuilder()   const { return m_meshBuilder.get(); }
        render::VoxelRenderManager* getVoxelRenderer() const { return m_voxelRenderer.get(); }
        svo::RockModifierSystem*    getRockSystem()    const { return m_rockSystem.get(); }
        svo::VoxelStreamer*         getStreamer()      const { return m_streamer.get(); }
        svo::DensityPager*          getDensityPager()  const { return m_densityPager.get(); }
        svo::DensityCompositor*     getCompositor()    const { return m_compositor.get(); }
        svo::VoxelLayerRegistry*    getVoxelLayers()   const { return m_voxelLayers.get(); }
        svo::CoarsePager*           getCoarsePager()   const { return m_coarsePager.get(); }

        /// L2's sector tier and its addressing. Both null unless paging is on and
        /// the grid was one the sector space accepted -- which is the purely
        /// procedural engine, where nothing can be voxelized.
        svo::SectorBitstreamStore*  getSectorStore()   const { return m_sectorStore.get(); }
        const svo::CascadeSectorSpace* getSectorSpace() const { return m_sectorSpace.get(); }

        /// The L2 warm cache, or null when density paging is off. For the metrics
        /// heartbeat -- the compression ratio and the budget's occupancy are the
        /// figures that say whether banking procedural density is paying for
        /// itself, and nothing else reports them.
        svo::BitstreamArena* getDensityWarmCache() const { return m_densityWarmCache.get(); }

        /**
         * @brief Points the pager's DURABLE tier at a real bitstream store.
         *
         * Separate from initializeSvo() because the store this wants -- the
         * waterfall's RAM tier -- is brought up after the SVO and is torn down
         * and rebuilt on every grid change, while the pager outlives both.
         *
         * ══ WHAT THIS SETS IS NOW THE DURABLE TIER, NOT THE WHOLE STORE ═══════
         *
         * The pager has one store slot and there are two kinds of bytes to put in
         * it (svo/bitstreamStore.h): irreproducible density, which is the save
         * format, and banked procedural density, which is a cache. So the slot
         * holds a `TieredBitstreamStore` owned here, and this call re-points its
         * DURABLE half.
         *
         * ⚠️ THAT MATTERS TO THE CALLER FOR ONE REASON: passing null no longer
         * leaves the pager with an empty store. It restores the pager's own host
         * store as the durable tier and LEAVES THE WARM CACHE ATTACHED, which is
         * what makes detaching the waterfall on a grid change safe rather than a
         * cliff. Teardown of the cache itself happens in destroy().
         *
         * ⚠️ NOTHING IS MIGRATED. Whatever the previous tier held is orphaned,
         * so this is only safe while nothing has been encoded into it -- which
         * is true at bring-up (the default store is empty) and true after a
         * grid change (every chunk index has just stopped meaning anything).
         * Refused outright while an encode is in flight.
         *
         * ⚠️ AND PASSING NULL IS STILL MANDATORY BEFORE THE STORE DIES. The
         * tiered store holds the raw pointer; a tier destroyed underneath it is a
         * use-after-free on the next eviction, which is a frame or two later and
         * nowhere near the teardown that caused it.
         *
         * @return false if there is no pager, or an encode is mid-flight.
         */
        bool setDensityBitstreamStore(svo::IBitstreamStore* store);

        /// One pager tick. Call once per frame, unconditionally -- see the
        /// definition for what happened when it was conditional. No-op without
        /// a pager, and never blocks on the device.
        void tickDensityPaging();

        /// Drives every dirty EDITED chunk through the encoder, synchronously.
        /// A save or a teardown, never a tick. No-op without a pager.
        void flushDensityToStore();

        // ── Voxel modifiers ───────────────────────────────────────────────────

        // Writes the rock identified by `key` into the world at `xf`, removing
        // its previous placement first and re-stamping any other rock that
        // shares the rebuilt chunks. Runs on the main stream, synchronously with
        // respect to the caller's frame: the edit has to be visible to the
        // extraction pass that runs later in the same frame, and it is an
        // interactive operation measured in a handful of chunks, not a per-frame
        // cost.
        //
        // `key` is the authoring tool's identity for the rock -- the editor
        // passes the entity's UUID. Two rocks sharing a key are one rock that
        // teleports.
        //
        // Returns false when nothing ended up in the world -- no CUDA, no
        // voxelised terrain to restore against, or a rock that lies outside the
        // world.
        bool applyRockModifier(uint64_t key, const core::VoxelRockComponent& rock,
                               const core::transform& xf);

        // Stamps an analytic sphere. Shares the modifier registry -- and so the
        // key space -- with applyRockModifier() above, which is what keeps a
        // sphere and a rock in the same chunks from erasing one another, and is
        // why there is no removeSphereModifier(): removal is by key, not shape.
        bool applySphereModifier(uint64_t key, const core::VoxelSphereComponent& sphere,
                                 const core::transform& xf);

        // Carves a subtractive cave, PROMOTING the macro-chunks it covers from
        // 2.5D canvas to real 3D voxels on the way: every chunk in its range is
        // given a page, seeded from the terrain canvas, and then cut.
        //
        // Shares the registry and the key space with the two above, which is a
        // correctness requirement rather than a convenience -- restoring a chunk
        // wipes every modifier in it, so a cave outside the registry would fill
        // back in the first time a neighbouring rock was dragged.
        bool applyCaveModifier(uint64_t key, const core::VoxelCaveComponent& cave,
                               const core::transform& xf);

        // Terrain has NO entry point here any more. applyHeightmapModifier()
        // used to sit at this spot and push a VoxelHeightmapComponent into the
        // 3D modifier registry, which voxelised a heightfield into every
        // macro-chunk of its AABB. Terrain is composited onto the 2D canvas
        // instead -- see compute::svo::TerrainCanvas -- and reaches the world
        // through the fallback tiles rather than through the page pool.

        // Removes one modifier of any shape and restores the terrain (and any
        // other modifier) beneath it.
        bool removeRockModifier(uint64_t key);

        // Removes every rock. What closing or reloading a scene does.
        bool clearAllRockModifiers();

        // The single-rock entry points the runtime debug panel uses.
        bool applyRockModifier(const core::VoxelRockComponent& rock, const core::transform& xf);
        bool clearRockModifier();
    };

} // namespace compute
