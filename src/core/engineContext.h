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

        // The shell pool (Cubes instances).
        uint32_t poolShellInstances = 0;
        uint64_t liveShellInstances = 0;
        uint64_t shellBytes         = 0;

        uint32_t cachedChunks   = 0;
        uint64_t deferredBlocks = 0;  ///< Awaiting their fence before reuse.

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

        // This frame's draw, per LOD.
        uint32_t shellCommands[3]  = {0};  ///< ExecuteIndirect commands, i.e. chunks drawn.
        uint32_t drawnInstances[3] = {0};  ///< Cubes behind them.

        uint32_t meshCommands[3]  = {0};   ///< The same, for the Marching Cubes mesh.
        uint32_t drawnVertices[3] = {0};   ///< Triangle vertices behind them.

        /// True when the cached mesh is what IndirectVoxelPass actually drew
        /// this frame -- and therefore also that the per-frame re-mesh was
        /// skipped. The two are the same decision (VoxelRenderManager::
        /// hasCachedMesh), which is what makes this one flag honest about both.
        bool drawingCachedMesh = false;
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
        uint8_t  lod   = 0;
        bool     shell = false;  ///< false: Marching Cubes vertices. true: Cubes instances.

        uint32_t elements  = 0;  ///< Vertices or instances the bake asked for.
        uint32_t capacity  = 0;  ///< What the size class gave it.
        uint64_t bytes     = 0;  ///< capacity * stride -- THE VRAM FOOTPRINT.
        uint64_t usedBytes = 0;  ///< elements  * stride.

        GeometryCacheState state = GeometryCacheState::Empty;
        uint64_t generation = 0;  ///< Bake generation the block came from.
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

        /// Flips r_voxelCachedGeometry, so the panel can A/B the cached
        /// representation against the per-frame one without a restart. A
        /// command rather than a bool the panel owns: VoxelRenderManager reads
        /// the variable when deciding what to draw, and a copy here would be a
        /// second opinion for it to disagree with.
        std::function<void(bool)> cmdSetCachedGeometry;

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