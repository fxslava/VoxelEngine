#pragma once
// This header is included by application composition roots (core::Engine, and
// the standalone editor) before anything else, so it has to stand on its own
// rather than rely on whatever its includer happened to pull in first.
#include "core/engineConfig.h"     // VoxelMemoryBudget, for the cache panel's hooks
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace compute::render
{
	class VoxelRenderManager;
}

// Handed out as opaque pointers only -- the context must not drag the CUDA
// headers behind svoManager.h / voxelizer.h into every consumer.
namespace compute::svo
{
	class SvoManager;
	class Voxelizer;
}

namespace rhi {
    class graphicsDevice;
    class PipelineManager;
    struct graphicsSettings;
}

namespace input {
    class InputManager;
}

namespace renderer
{
	class dx12Renderer;
}

namespace compute
{
	class SimulationEngine;
}

// Forward declarations only: engine_physics keeps every Jolt type behind a
// pimpl, so the context can hand these out without engine_renderer ever seeing
// a Jolt header.
namespace physics
{
	class PhysicsEngine;
	class VoxelCollisionBridge;
	class CharacterController;
}

class CudaManager;

namespace core {
    class AssetManager;
    class MaterialManager;
    class ParticleSystemManager;

    // ------------------------------------------------------------------------
    // What the voxel streamer is currently doing, flattened for the UI.
    //
    // A plain struct here rather than a reference to compute::svo's own stats
    // type, for the same reason the command hooks below are std::functions:
    // engine_core must not include compute/ headers, and the panel that reads
    // this must not need CUDA to compile.
    // ------------------------------------------------------------------------
    struct VoxelStreamingStatus {
        uint32_t residentChunks = 0;
        uint32_t desiredChunks  = 0;
        uint32_t pendingLoads   = 0;
        uint32_t pendingEvicts  = 0;
        uint32_t pagesInUse     = 0;
        uint32_t maxPages       = 0;
    };

    // ------------------------------------------------------------------------
    // THE TIERED PACKET STREAMER ("the waterfall"), flattened for the UI.
    //
    // A separate struct from VoxelStreamingStatus above rather than an
    // extension of it, because the two count DIFFERENT THINGS and conflating
    // them is how a readout becomes misleading: that one counts macro-chunks
    // with density pages behind them, this one counts 4x4x4 packets of
    // compressed bitstream moving between disk, RAM and VRAM. A world can
    // legitimately have thousands of packets resident and very few pages.
    //
    // Plain scalars for the same reason as above: engine_core must not include
    // compute/ headers, and the panel that draws this must compile without CUDA.
    // ------------------------------------------------------------------------
    // ==========================================================================
    // THE PERSISTENT GEOMETRY CACHE, for the debug panel.
    //
    // A plain snapshot with no pointers into engine state: the panel draws on
    // the UI's terms and must not hold a reference to a pool that a grid change
    // can free underneath it.
    // ==========================================================================
    struct GeometryCacheMetrics {
        bool available        = false;  ///< False when the cache never came up.
        bool drawingFromCache = false;  ///< What r_voxelCachedGeometry currently selects.

        // The vertex pool (Marching Cubes geometry).
        uint32_t poolVertices     = 0;
        uint64_t liveVertices     = 0;  ///< What callers asked for.
        uint64_t reservedVertices = 0;  ///< What they actually got; the size-class overhead.
        uint64_t freeListVertices = 0;  ///< Recycled capacity, not yet reused.
        uint64_t tailVertices     = 0;  ///< Never yet handed out.
        uint32_t liveBlocks       = 0;
        uint32_t failedRequests   = 0;  ///< Non-zero means an eviction is overdue.
        uint64_t vertexBytes      = 0;

        uint32_t cachedChunks   = 0;
        uint64_t deferredBlocks = 0;  ///< Awaiting their fence before reuse.

        // --- The linear store's own behaviour ---------------------------
        //
        // The only numbers that say whether LAZY COMPACTION is working. A
        // compaction count far below the promotion count is the design running
        // as intended; the two converging means the store is compacting nearly
        // every frame, which is a sizing problem and not a policy one.
        uint64_t promotions       = 0;  ///< Scratch-to-active copies, one per tick that baked.
        uint64_t compactions      = 0;  ///< Full active-to-passive copies. Expected to stay LOW.
        uint64_t swapsDeferred    = 0;  ///< Compactions refused because the passive buffer is still on screen.
        uint32_t scratchHighWater = 0;  ///< Peak scratch vertices in any one tick; sizes scratchMB.
        double   deadFraction     = 0.0;///< Dead weight in the active buffer, 0..1.


        // The bake.
        uint32_t dirtyChunks      = 0;
        uint32_t jobsInFlight     = 0;
        uint32_t maxJobsInFlight  = 0;  ///< The ceiling `jobsInFlight` is being measured against.
        uint32_t dirtyLodPairs    = 0;  ///< The backlog's DEPTH; dirtyChunks is its width.
        uint32_t nearFieldChunks  = 0;  ///< Of `dirtyChunks`, the ones scheduled ahead of everything.
        uint32_t schedulingLod    = 0;  ///< The cascade being drained; counts DOWN over a session.
        uint64_t chunksBaked      = 0;
        uint64_t chunksSuperseded = 0;  ///< High during a drag is correct.
        uint64_t allocFailures    = 0;

        // ── This frame's draw, per cascade ──────────────────────────────
        //
        // ⚠️ ELEVEN, AND THE THREE THEY REPLACE WERE WHY THE OOM WAS HARD TO
        // SEE. The heartbeat printed LOD0/1/2 and nothing else, so "the far
        // field is being drawn at a cascade that costs 64x what it should" had
        // no number attached to it -- what showed instead was `allocFail`
        // climbing, which reads as a pool too small rather than as a chain too
        // shallow.
        //
        // engine_core cannot see compute::svo::SVO_MAX_LODS, so this is its
        // own constant; VoxelRenderManager::geometryCacheMetrics() copies the
        // smaller of the two lengths and the surplus stays zero.
        static constexpr uint32_t kCascades = 11;

        uint32_t meshCommands[kCascades]  = {0};   ///< ExecuteIndirect commands, i.e. chunks drawn.
        uint32_t drawnVertices[kCascades] = {0};   ///< Triangle vertices behind them.

        /// Geometry the store REFUSED, per cascade. The total cannot answer the
        /// only question that matters about a refusal: whether what was lost was
        /// coverage or detail. Anything above cascade 0 is a hole on the horizon.
        uint64_t refusedByLod[kCascades] = {0};

        /// True when the cached mesh is what IndirectVoxelPass actually drew
        /// this frame -- and therefore also that the per-frame re-mesh was
        /// skipped. The two are the same decision (VoxelRenderManager::
        /// hasCachedMesh), which is what makes this one flag honest about both.
        bool drawingCachedMesh = false;
    };

    // ==========================================================================
    // WHAT THE SCREEN IS ASKING THE PAGER FOR, PER CASCADE
    //
    // The PageID feedback loop's counters have always answered "how many chunks
    // were reported" and never "at what detail", because the reported value was
    // a chunk index and nothing else. Now that it carries the cascade (see
    // core/pageIdFeedback.h), the distribution is available -- and it is the
    // cheapest answer to a question no other number in the engine can reach:
    //
    //   * a histogram that is nearly all LOD2 means the camera is looking at
    //     far field, and the LOD0 bake backlog is irrelevant to what is on
    //     screen;
    //   * one that is nearly all LOD0 with a large backlog is the opposite, and
    //     is when maxInFlightBakes is worth raising;
    //   * one that does not move as the camera does means the readback has
    //     stopped arriving, which every other counter reports as "quiet".
    //
    // A snapshot of the LAST frame's requests, not a running total. See
    // DensityPager::visibleByLod().
    // ==========================================================================
    struct PageFeedbackMetrics {
        bool available = false;    ///< False when there is no pager.

        /// One bucket per cascade of the live chain. ⚠️ NOT THREE: this array
        /// was three long while SVO_MAX_LODS was, and the deep chain turned the
        /// fill loop into eight uint32s written past its end.
        static constexpr uint32_t kCascades = 11;

        /// Unique (chunk, cascade) requests the last readback carried, by
        /// cascade. Deduplicated on the GPU, so these are DISTINCT CHUNKS and
        /// not screen tiles.
        uint32_t requestsByLod[kCascades] = {0};

        /// Cascades the live chain actually runs, so the panel draws the rows
        /// that exist rather than eleven of which eight are always zero.
        uint32_t liveCascades = 0;

        uint32_t totalRequests = 0;

        /// Cumulative, from the arena. Against totalRequests these say whether
        /// the requests are naming chunks the arena is actually holding.
        uint64_t visibleHits   = 0;
        uint64_t visibleMisses = 0;
    };

    /// Mirrors compute::render::ChunkMeshState for a UI that must not include a
    /// compute header. Pinned by a static_assert next to the conversion.
    enum class GeometryCacheState : uint8_t {
        Empty = 0,
        Baking,
        Resident,
        Stale
    };

    // ==========================================================================
    // ONE CACHED BLOCK, for the treemap.
    //
    // The unit is the (chunk, LOD, representation) BLOCK rather than the chunk,
    // because that is what the allocator actually hands out and therefore what
    // occupies VRAM. A chunk is a grouping over these, not a thing with a size
    // of its own.
    //
    // `bytes` is CAPACITY times stride, not the asked-for count times stride --
    // the size-class round-up is real memory nothing else can use, and a map
    // that hid it would understate the pool by the 1.09x the class table costs.
    // `usedBytes` carries the other number so the panel can show the difference
    // instead of choosing between them.
    // ==========================================================================
    struct GeometryCacheBlock {
        uint32_t macroIdx = 0;
        uint32_t cx = 0, cy = 0, cz = 0;  ///< Macro-chunk coordinates.
        uint8_t  lod = 0;

        uint32_t elements  = 0;  ///< Vertices the bake asked for.
        uint32_t capacity  = 0;  ///< What the size class gave it.
        uint64_t bytes     = 0;  ///< capacity * stride -- THE VRAM FOOTPRINT.
        uint64_t usedBytes = 0;  ///< elements  * stride.

        GeometryCacheState state = GeometryCacheState::Empty;
        uint64_t generation = 0;  ///< Bake generation the block came from.
    };

    // ==========================================================================
    // THE DENSITY ARENA, SLOT BY SLOT
    //
    // The geometry cache's treemap sizes cells by bytes because its blocks are
    // all different sizes -- that is what the size classes are for, and area is
    // the only encoding that can show a size-class pathology.
    //
    // ⚠️ THE DENSITY POOL IS THE OPPOSITE, AND THAT CHANGES THE PICTURE. Every
    // slot is the same 32768 bytes at every cascade (coarsePageSpace.h:
    // kCoarsePageBytes), allocation is a pop off a free list and eviction is an
    // unlink from an LRU list. There is nothing for area to say. So the view is
    // a UNIFORM GRID, one cell per slot in slot order, and the whole signal is
    // in the colour and the arrangement -- which is exactly what a treemap of
    // equal-area cells would degenerate into anyway, only without the layout
    // pass or the misleading suggestion that size means something.
    // ==========================================================================

    /// What one arena slot is doing. Ordered roughly by how much the slot is
    /// costing against what it is buying, because that is the order the legend
    /// reads in.
    enum class DensitySlotKind : uint8_t {
        Free = 0,

        /// Holding a chunk somebody asked for. The ordinary case.
        Resident,

        /// ⚠️ HOLDING A CHUNK NOTHING ASKED TO SEE -- faulted in only so a
        /// NEIGHBOUR's mesh could sample gx+1 across the boundary, and never
        /// announced for meshing. See DensityPager::ResidencyPurpose.
        ///
        /// This is the shift-19 decoupling made visible. Before it, every one of
        /// these was queued for a bake of its own and dragged its own halo in
        /// behind it, so the count that ought to be a thin shell around whatever
        /// is being baked was instead the whole spreading wavefront.
        GhostNeighbour,

        /// An encode is reading this slot right now, so it cannot be taken.
        Encoding,
    };

    /// One slot of the density arena, in slot order. Always slotCount long, free
    /// slots included -- where the holes are is half of what the view shows.
    struct DensityArenaSlot {
        uint32_t macroIdx = 0xFFFFFFFFu;   ///< UINT32_MAX when free.
        uint32_t cx = 0, cy = 0, cz = 0;

        /// Which arena the slot belongs to: 0 is the fine one, 1..10 are the
        /// CoarsePager's. ⚠️ AND IT REDEFINES cx/cy/cz FOR A COARSE SLOT --
        /// those are GROUP coordinates in that cascade's own table, not
        /// macro-chunk coordinates.
        uint8_t  lod = 0;

        DensitySlotKind kind = DensitySlotKind::Free;

        uint32_t pins   = 0;
        bool     dirty  = false;
        bool     edited = false;

        /// Reported on screen recently enough that the working-set lock is
        /// refusing to consider it for eviction.
        bool     locked = false;

        /// Ticks since this slot was last used, at the moment of the snapshot.
        /// The LRU's ranking, as a number a cell can be shaded by.
        uint64_t age = 0;
    };

    // ==========================================================================
    // THE L2 BITSTREAM CACHE, AS A PICTURE
    //
    // The two windows that already exist are about L1: uncompressed density
    // (DensityArenaSlot, above) and baked geometry (GeometryCacheBlock). Both are
    // filled by what is ON SCREEN as of shift 23, and both are small.
    //
    // L2 is the tier the RADIUS now streams into -- compressed 4x4x4 sectors,
    // read out of a layer's `.voxel` and held in its own budgeted pool. It is
    // where the question "is radius-based loading actually working" is answered,
    // and no counter answers it: the pool's byte total goes up either way. What
    // says it is working is WHERE the resident sectors are, which is why the
    // structure below carries each sector's distance from the camera.
    //
    // ⚠️ ONE ENTRY IS 64 CHUNKS, WHICH IS WHY THIS IS A DIFFERENT PICTURE FROM
    // THE DENSITY GRID. The arena's cells are interchangeable and uniform, so a
    // flat grid shows it completely. Sector containers are variable-size by an
    // order of magnitude (an air sector against a dense one), so area has to
    // mean something -- hence a treemap, exactly as with the geometry cache.
    // ==========================================================================

    /// One VoxelLayer's L2, summarised. The layer is the unit of ownership: each
    /// has its own pool, its own budget and its own file, so a total across them
    /// would hide the one thing worth seeing (which layer is spending the RAM).
    struct BitstreamCacheLayer {
        uint64_t uuid = 0;
        std::string name;

        /// False for a layer that has never been saved. THE FIELD THAT DECIDES
        /// WHETHER ANYTHING HERE IS A CACHE: without a file the sectors are the
        /// only copy, cannot be dropped, and the residency only grows.
        bool fileBacked = false;

        uint32_t residentSectors = 0;
        uint32_t residentChunks  = 0;

        /// Sectors and bytes the layer's `.voxel` holds. Against the two above,
        /// the share of the layer that is currently in RAM.
        uint32_t fileSectors = 0;
        uint64_t fileBytes   = 0;

        uint64_t storedBytes = 0;   ///< container bytes held
        uint64_t heldBytes   = 0;   ///< ...charged to size-class blocks
        uint64_t pooledBytes = 0;   ///< ...including free blocks in retained segments
        uint64_t budgetBytes = 0;

        uint64_t sectorFaults   = 0;   ///< reads off disk into L2
        uint64_t sectorMisses   = 0;   ///< ...that failed. MUST STAY ZERO.
        uint64_t poolEvictions  = 0;   ///< sectors the budget dropped

        /// The layer's unpack cache (L1 for the layer). Its hit rate against the
        /// decode count is what says whether the compositing pass is walking
        /// sectors in order or thrashing.
        uint64_t unpackHits    = 0;
        uint64_t unpackDecodes = 0;
    };

    /// One resident sector.
    struct BitstreamCacheSector {
        uint32_t layer = 0;         ///< index into BitstreamCacheView::layers
        uint32_t lod = 0;
        uint32_t sectorIndex = 0;

        /// Chunks the container carries -- popcount of the occupancy. Up to 64,
        /// and fewer at a footprint's edge.
        uint32_t chunks = 0;
        uint32_t bytes  = 0;

        /// Minimum-corner CHUNK coordinates of the sector in the global grid.
        uint32_t ox = 0, oy = 0, oz = 0;

        /// Metres from the camera to the sector's centre, at snapshot time. THE
        /// FIELD THE WINDOW EXISTS FOR: sectors should be a ball around the
        /// viewer, and a scatter of distant ones is residency that is not being
        /// reclaimed.
        float distance = 0.0f;
    };

    struct BitstreamCacheView {
        /// False when there is no compositor, no layer registry, or no layers --
        /// which for a purely procedural world is the normal, correct state.
        bool available = false;

        /// What the streamer is currently asking for, so the distance colouring
        /// has a scale that means something rather than being normalised to
        /// whatever happens to be furthest.
        float loadRadius = 0.0f;

        std::vector<BitstreamCacheLayer>  layers;
        std::vector<BitstreamCacheSector> sectors;
    };

    // ══════════════════ THE DENSITY CACHE IS ELEVEN CACHES ══════════════════
    //
    // The fine arena plus a CoarsePager arena per live cascade, and they are
    // what rule 4 walks up.
    //
    // ⚠️ WHICH IS WHY NO READOUT HERE MAY BE ABOUT ONE OF THEM. "The arena is
    // 2048/2048 and the picture has holes in it" reads as a sizing problem, and
    // the question it cannot answer is the one that matters: is there anything
    // COARSER resident to fall back to? A hole means the walk found nothing, and
    // nothing about the fine arena says whether the parents were never baked or
    // were baked and dropped.
    struct DensityCascadeResidency {
        bool     live = false;      ///< false for a cascade nothing brought up
        uint32_t slots = 0;
        uint32_t inUse = 0;
        uint32_t pinned = 0;

        /// Groups this cascade covers, and chunks per group. The scale, which is
        /// what makes 15/16 slots at LOD5 read as "the whole world" rather than
        /// as "nearly full".
        uint64_t groups = 0;
        uint64_t chunksPerGroup = 1;

        uint64_t fills = 0;
        uint64_t decodes = 0;      ///< ...served out of a sector rather than the CSG
        uint64_t layerBlends = 0;  ///< ...into which a VoxelLayer's own bytes went
        uint64_t evictions = 0;
        uint64_t arenaFull = 0;
    };

    /// The counters beside that grid. Everything here is cheap to read and none
    /// of it requires the slot vector, so a collapsed window costs nothing.
    struct DensityArenaMetrics {
        bool available = false;   ///< False when there is no pager.

        uint32_t slotCount     = 0;
        uint32_t slotsInUse    = 0;
        uint32_t freeSlots     = 0;
        uint32_t pinnedSlots   = 0;
        uint32_t dirtySlots    = 0;
        uint32_t editedSlots   = 0;
        uint32_t encodingSlots = 0;
        uint32_t lockedSlots   = 0;

        /// Slots held purely for a neighbour's boundary sampling. Against
        /// slotsInUse this is what the residency decoupling costs in arena
        /// occupancy -- which is the honest other side of what it saves in
        /// bake work.
        uint32_t ghostSlots    = 0;

        uint32_t slotBytes     = 0;   ///< 32768, uniform at every cascade.

        uint64_t acquires           = 0;
        uint64_t evictions          = 0;
        uint64_t uneditedDiscards   = 0;
        uint64_t acquireFailures    = 0;
        uint64_t workingSetRefusals = 0;

        /// The eviction walk's length: scanSteps / searches should sit in the
        /// low single digits. Near slotCount means the cold end of the LRU is
        /// full of candidates the lock is refusing, which is a SIZING problem
        /// and not an indexing one -- read it with workingSetRefusals.
        uint64_t evictionSearches  = 0;
        uint64_t evictionScanSteps = 0;

        /// The ghost-neighbour decoupling, counted. See
        /// DensityPagerStats::boundarySampleFaults / deferredAnnouncements: the
        /// pair says the suppression is a deferral and not a loss.
        uint64_t boundarySampleFaults = 0;
        uint64_t deferredAnnouncements = 0;

        /// Cascade 0 is the fine arena above, restated so one loop can draw all
        /// eleven; 1..10 are the CoarsePager's.
        static constexpr uint32_t kCascades = 11;
        DensityCascadeResidency cascade[kCascades];

        /// One past the deepest live cascade. What every "for each cascade"
        /// loop in the UI is bounded by, so nothing has to hardcode a depth.
        uint32_t liveCascades = 0;
    };

    struct WaterfallMetrics {
        bool available = false;   ///< False when there is no streamer at all.
        bool hasVram   = false;   ///< False on a host with no CUDA; RAM is then the top tier.

        // Residency, by tier.
        uint32_t packetsTracked = 0;
        uint32_t packetsInRam   = 0;
        uint32_t packetsInVram  = 0;
        uint32_t desiredRam     = 0;
        uint32_t desiredVram    = 0;

        // In flight, by direction.
        uint32_t diskReadsInFlight  = 0;
        uint32_t diskWritesInFlight = 0;
        uint32_t uploadsInFlight    = 0;
        uint32_t downloadsInFlight  = 0;

        // Memory.
        uint64_t ramBytesUsed   = 0;
        uint64_t ramBytesBudget = 0;
        uint64_t vramBytesUsed  = 0;
        uint64_t vramBytesPool  = 0;

        // Health. dirtyPackets is unsaved user data; the other three should all
        // be zero in a healthy session and each means something specific.
        uint32_t dirtyPackets      = 0;
        uint32_t failedPackets     = 0;
        uint64_t ramCacheMisses    = 0;
        uint64_t ramCacheHits      = 0;
        uint64_t vramPressure      = 0;  ///< Uploads refused for want of pool space.
        uint64_t illegalTransitions = 0; ///< MUST be zero. See WaterfallStats.

        // Cumulative traffic, for spotting a streamer that never settles.
        uint64_t diskBytesRead    = 0;
        uint64_t diskBytesWritten = 0;
        uint64_t uploadBytes      = 0;
        uint64_t downloadBytes    = 0;

        // The authored window, echoed back so the panel can show what the
        // numbers above are a consequence of.
        float vramRadius = 0.0f;
        float ramRadius  = 0.0f;

        uint32_t pendingIo() const {
            return diskReadsInFlight + diskWritesInFlight + uploadsInFlight + downloadsInFlight;
        }
    };

    struct EngineContext {
        rhi::graphicsDevice* device = nullptr;
        renderer::dx12Renderer* renderer = nullptr;
        rhi::PipelineManager* pipeline = nullptr;
        AssetManager* assets = nullptr;
        MaterialManager* materials = nullptr;
        input::InputManager* input = nullptr;
        CudaManager* cuda = nullptr;
        compute::SimulationEngine* sim = nullptr;
        ParticleSystemManager* particles = nullptr;
        compute::svo::SvoManager* svoManager = nullptr;
        compute::svo::Voxelizer* voxelizer = nullptr;
        compute::render::VoxelRenderManager* voxelRenderer = nullptr;

        physics::PhysicsEngine* physics = nullptr;
        physics::VoxelCollisionBridge* voxelCollision = nullptr;
        physics::CharacterController* character = nullptr;

        // Fraction of a fixed physics step left unconsumed by the last frame,
        // in [0, 1). Rendered transforms driven by physics should blend by this.
        float physicsInterpolationAlpha = 0.0f;

        std::vector<std::function<void()>> commandQueue;
        std::mutex commandMutex;

        void enqueueCommand(std::function<void()> cmd) {
            std::lock_guard<std::mutex> lock(commandMutex);
            commandQueue.push_back(std::move(cmd));
        }

        void executeCommands() {
            std::lock_guard<std::mutex> lock(commandMutex);
            for (auto& cmd : commandQueue) {
                cmd();
            }
            commandQueue.clear();
        }

        std::function<void(const rhi::graphicsSettings&)> cmdApplyGraphics;

        // ------------------------------------------------------------------------
        // Voxel rock modifier, wired by core::Engine and by the editor to their
        // SimulationEngine.
        //
        // A std::function rather than a call through `sim` for the same reason
        // cmdApplyGraphics is one: engine_core may not include compute/ headers,
        // and SimulationEngine is only forward-declared above. Every parameter is
        // an engine_core type, so the signature costs the callers nothing.
        //
        // Called straight from the ImGui panel rather than through
        // enqueueCommand(): an edit has to land before the frame's extraction
        // pass reads the voxel pools, and the command queue is drained at the
        // top of the *next* frame. Deferring would show the previous edit's
        // result against the current slider position -- a one-frame lag that
        // reads as the UI fighting the user during a drag.
        //
        // The uint64_t is the caller's identity for the rock, so several can be
        // in the world at once and each can be moved without disturbing the
        // others. The editor passes the entity's UUID; the runtime debug panel
        // owns exactly one rock and passes 0, which makeUUID() never returns.
        // ------------------------------------------------------------------------
        static constexpr uint64_t kDebugRockKey = 0;

        std::function<void(uint64_t, const VoxelRockComponent&, const transform&)> cmdApplyRock;
        std::function<void(uint64_t)> cmdRemoveRock;
        std::function<void()> cmdClearAllRocks;

        // ------------------------------------------------------------------------
        // The voxel world itself, as opposed to the modifiers written into it.
        //
        // Published by the same host that publishes the three above, through the
        // same std::function indirection and for the same reason. Null on a host
        // that has no voxel world -- a machine without CUDA -- which is what the
        // panels test before drawing the controls.
        //
        // cmdClearVoxelWorld is THE NUKE: it zeroes the density pools, the page
        // table, every extracted mesh pool and every indirect draw argument, and
        // then re-dispatches whatever the open document still says should be in
        // the world. Unlike cmdClearAllRocks it does not consult the modifier
        // registry, so it also removes density that registry never knew about.
        //
        // cmdApplyVoxelSettings reconfigures the grid. It may rebuild the SVO
        // storage outright, so it is expensive and is driven by an explicit
        // Apply button rather than by a slider's every frame.
        // ------------------------------------------------------------------------
        std::function<void()> cmdClearVoxelWorld;
        std::function<void(const GlobalVoxelSettings&)> cmdApplyVoxelSettings;

        /// The settings the voxel world is currently RUNNING on, which is not
        /// necessarily what the open scene has authored -- the two differ
        /// exactly while the user has edited the panel and not yet applied it.
        /// Null when there is no voxel world.
        std::function<GlobalVoxelSettings()> queryVoxelSettings;

        /// Live streaming figures for the World Settings readout. Null when
        /// there is no voxel world or no streamer.
        std::function<VoxelStreamingStatus()> queryStreamingStats;

        /// Live figures for the tiered packet streamer, for the Streaming
        /// Metrics window. Null when there is no voxel world; the returned
        /// struct's `available` flag covers the case where there is one but the
        /// waterfall could not be brought up (no writable cache directory, say).
        std::function<WaterfallMetrics()> queryWaterfallMetrics;

        /// Live figures for the persistent geometry cache, for its debug panel.
        /// Null when there is no voxel world; the returned struct's `available`
        /// flag covers the case where there is one but the cache is off.
        std::function<GeometryCacheMetrics()> queryGeometryCacheMetrics;

        /// Every block the geometry cache currently holds, for the treemap.
        ///
        /// Fills a caller-owned vector rather than returning one: the panel asks
        /// for this every frame it is open and the answer is thousands of
        /// elements, so the allocation is worth reusing. The callee clears it.
        /// Null when there is no voxel world.
        std::function<void(std::vector<GeometryCacheBlock>&)> queryGeometryCacheBlocks;

        /// The last frame's PageID requests, by cascade. Null when there is no
        /// voxel world; `available` false when there is one but no pager.
        std::function<PageFeedbackMetrics()> queryPageFeedbackMetrics;

        /// The density arena's counters, for the Density Cache window's readout.
        /// Cheap; safe to call every frame the window is open.
        std::function<DensityArenaMetrics()> queryDensityArenaMetrics;

        /// EVERY slot of EVERY live arena, cascade-major and in slot order
        /// within each. The density pool is one cache with eleven arenas in it,
        /// and a view of one at a time cannot answer the question the window
        /// exists for -- whether rule 4's walk up the tree had anywhere to land.
        ///
        /// ⚠️ EACH SLOT CARRIES ITS OWN `lod`, AND THAT REDEFINES ITS
        /// COORDINATES. A coarse slot's cx/cy/cz are GROUP coordinates in that
        /// cascade's table; reading them as macro chunks is the confusion that
        /// once fed a LOD2 group index to an arena keyed by chunks.
        ///
        /// O(total slots), so it is filled only while the window is open. Fills
        /// a caller-owned vector for the same reason queryGeometryCacheBlocks
        /// does.
        std::function<void(std::vector<DensityArenaSlot>&)> queryDensityArenaSlots;

        /// The L2 bitstream cache, layer by layer and sector by sector. O(resident
        /// sectors), which is hundreds rather than the arena's thousands -- but
        /// still filled only while the window is open, for the same reason the
        /// slot vector is. Fills a caller-owned view.
        std::function<void(BitstreamCacheView&)> queryBitstreamCache;

        /// Writes one diagnostic snapshot -- every density slot, every cached
        /// geometry block, the PageID request histogram and a readback of the
        /// scout's per-ray tile buffer -- to a timestamped directory, and
        /// returns the path it wrote. Empty on failure.
        ///
        /// The tile readback is the reason this exists rather than a screenshot:
        /// a hole with a non-full pool is either "the feedback never asked" or
        /// "it asked and nothing arrived", and only the per-ray outcomes
        /// separate them.
        std::function<std::string()> cmdDumpDebugDiagnostics;

        /// Flips r_voxelCachedGeometry, so the panel can A/B the cached
        /// representation against the per-frame one without a restart. A
        /// command rather than a bool the panel owns: VoxelRenderManager reads
        /// the variable when deciding what to draw, and a copy here would be a
        /// second opinion for it to disagree with.
        std::function<void(bool)> cmdSetCachedGeometry;

        // ══════════════════ THE VOXEL CACHE DEBUG VIEW ══════════════════
        //
        // Rule 5. Colours every drawn chunk by why it is being drawn at the
        // cascade it is being drawn at -- green for the detail the bands asked
        // for, blue for live CSG, and a yellow-to-red ramp for a rule-4
        // fallback.
        //
        // ⚠️ NOT A ViewportRenderMode, AND THE DIFFERENCE IS THE WHOLE
        // POINT. Those replace the picture with one G-buffer channel; this one
        // TINTS the lit scene, because the question it answers -- "which parts
        // of what I am looking at are not the detail I asked for" -- is
        // meaningless without the scene around it. It is also the only way to
        // read the fallback while FLYING, which is the case that produces it.

        /// A renderer::VoxelMeshDebugMode. Null when there is no voxel world.
        std::function<uint32_t()> queryVoxelMeshDebugMode;
        std::function<void(uint32_t)> cmdSetVoxelMeshDebugMode;

        /// What the last draw-list build resolved: units drawn exactly, units
        /// drawn coarser than asked, units that could not be drawn at all, and
        /// the outstanding debt behind them.
        ///
        /// ⚠️ `holes` MUST BE ZERO. A hole draws no pixel, raises no error
        /// and reports no PageID sample, so it is invisible in every other
        /// number the panels show. This is the only place it is counted.
        struct VoxelFallbackMetrics {
            bool available = false;

            uint32_t exactUnits   = 0;   ///< drawn at the cascade the bands asked for
            uint32_t coarserUnits = 0;   ///< drawn coarser: no finer block exists
            uint32_t plugUnits    = 0;   ///< ...whose mesh was plugged from a parent's density
            uint32_t holeUnits    = 0;   ///< drew nothing at all
        };
        std::function<VoxelFallbackMetrics()> queryVoxelFallback;

        // ------------------------------------------------------------------------
        // THE GEOMETRY CACHE'S POOL SIZES
        //
        // Not part of GlobalVoxelSettings, and the split is the point: the scene
        // says how much geometry the WORLD wants standing by, this says how much
        // VRAM the CARD may give it. Applying goes to the engine config file as
        // well as to the renderer, which is what makes the setting survive the
        // restart it used to be lost by.
        // ------------------------------------------------------------------------

        /// What the cache is running on now, plus whether a change is still
        /// waiting for its rebuild. Null when there is no voxel world.
        std::function<VoxelMemoryBudget()> queryVoxelMemoryBudget;

        /// True between an apply and the frame that services it.
        std::function<bool()> queryVoxelMemoryRebuildPending;

        /// Applies new pool sizes AND writes them to the config file.
        ///
        /// ⚠️ THIS DROPS EVERY CACHED CHUNK. The pool is re-allocated at the new
        /// size and the bake re-fills it over the following frames -- the
        /// resize-by-reallocating decision from SESSION_HANDOFF §4. The panel
        /// says so next to the button.
        std::function<void(const VoxelMemoryBudget&)> cmdApplyVoxelMemoryBudget;
    };
}