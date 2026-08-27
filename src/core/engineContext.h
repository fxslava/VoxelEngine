#pragma once

#include "core/engineConfig.h"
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

    struct VoxelStreamingStatus {
        uint32_t residentChunks = 0;
        uint32_t desiredChunks  = 0;
        uint32_t pendingLoads   = 0;
        uint32_t pendingEvicts  = 0;
        uint32_t pagesInUse     = 0;
        uint32_t maxPages       = 0;
    };

    struct GeometryCacheMetrics {
        bool available        = false;

        uint32_t poolVertices     = 0;
        uint64_t liveVertices     = 0;
        uint64_t reservedVertices = 0;
        uint64_t freeListVertices = 0;
        uint64_t tailVertices     = 0;
        uint32_t liveBlocks       = 0;
        uint32_t failedRequests   = 0;
        uint64_t vertexBytes      = 0;

        uint32_t cachedChunks   = 0;

        uint64_t promotions       = 0;
        uint64_t compactions      = 0;
        uint64_t compactionSkips  = 0;
        uint64_t compactionBlocks = 0;
        uint32_t compactGpuMicros     = 0;
        uint32_t compactGpuMicrosPeak = 0;
        uint64_t compactGpuMicrosTotal = 0;
        uint32_t scratchHighWater = 0;
        double   deadFraction     = 0.0;

        uint32_t requestedChunks = 0;
        uint32_t neededChunks    = 0;
        uint32_t additionQueue   = 0;
        uint32_t evictionQueue   = 0;
        uint32_t matchedBatch    = 0;

        const char* matchBound = "";

        uint32_t schedulingLod   = 0;
        uint64_t chunksBaked     = 0;
        uint64_t chunksEvicted   = 0;
        uint64_t allocFailures   = 0;

        // Work the frame deferred rather than lost. A victim is only surrendered as the
        // price of the addition it funds, and a mesh the pool refused is not an answer about
        // what is in the chunk -- both counters are deferrals, and both were silent losses
        // before Stage 5.5.
        uint64_t batchedChunks    = 0;
        uint64_t evictionsWithheld = 0;
        uint64_t publishesWithheld = 0;

        static constexpr uint32_t kCascades = 11;

        uint32_t meshCommands[kCascades]  = {0};
        uint32_t drawnVertices[kCascades] = {0};

        uint64_t refusedByLod[kCascades] = {0};

        bool drawingCachedMesh = false;
    };

    struct PageFeedbackMetrics {
        bool available = false;

        static constexpr uint32_t kCascades = 11;

        uint32_t requestsByLod[kCascades] = {0};

        uint32_t liveCascades = 0;

        uint32_t totalRequests = 0;

        uint64_t visibleHits   = 0;
        uint64_t visibleMisses = 0;

        bool feedbackDrivesCache = true;
        uint32_t chunksFromFeedback = 0;
        uint32_t chunksFromVista    = 0;

        // The render list manager: what the top-down walk over the vista's own units did
        // this frame. `renderHoles` is the number that matters -- a volume the traversal
        // wanted covered and could not cover.
        uint32_t renderListMode  = 0;
        uint32_t renderRoots     = 0;
        uint32_t renderEmitted   = 0;
        uint32_t renderHeldCoarse = 0;
        uint32_t renderPlugs     = 0;
        uint32_t renderHoles     = 0;
        uint32_t chunksFromPlugs = 0;
    };

    enum class GeometryCacheState : uint8_t {
        Empty = 0,
        Baking,
        Resident,
        Stale
    };

    struct GeometryCacheBlock {
        uint32_t macroIdx = 0;
        uint32_t cx = 0, cy = 0, cz = 0;
        uint8_t  lod = 0;

        uint32_t elements  = 0;
        uint32_t capacity  = 0;
        uint64_t bytes     = 0;
        uint64_t usedBytes = 0;

        GeometryCacheState state = GeometryCacheState::Empty;
        uint64_t generation = 0;
    };

    enum class DensitySlotKind : uint8_t {
        Free = 0,
        Resident,
        GhostNeighbour,
    };

    struct DensityArenaSlot {
        uint32_t macroIdx = 0xFFFFFFFFu;
        uint32_t cx = 0, cy = 0, cz = 0;

        uint8_t  lod = 0;

        DensitySlotKind kind = DensitySlotKind::Free;

        uint32_t pins   = 0;

        bool     locked = false;

        uint64_t age = 0;
    };

    struct BitstreamCacheLayer {
        uint64_t uuid = 0;
        std::string name;

        bool fileBacked = false;

        uint32_t residentSectors = 0;
        uint32_t residentChunks  = 0;

        uint32_t fileSectors = 0;
        uint64_t fileBytes   = 0;

        uint64_t storedBytes = 0;
        uint64_t heldBytes   = 0;
        uint64_t pooledBytes = 0;
        uint64_t budgetBytes = 0;

        uint64_t sectorFaults   = 0;
        uint64_t sectorMisses   = 0;
        uint64_t poolEvictions  = 0;

        uint64_t unpackHits    = 0;
        uint64_t unpackDecodes = 0;

        // The VRAM bitstream cache one tier in from the unpack cache: compressed containers
        // that never had to cross the bus again, and chunks the decoder was told to skip
        // rather than the CPU cutting them out of the container first.
        uint64_t bitstreamHits          = 0;
        uint64_t bitstreamUploads       = 0;
        uint64_t bitstreamUploadedBytes = 0;
        uint64_t chunksSkipped          = 0;
    };

    // One chunk of one container, with the two facts the L2 view is about: what it costs
    // compressed, and whether it is ALSO unpacked in the density cache right now.
    //
    // `bytes` is read out of the container's own table of contents -- the distance between
    // this chunk's data offset and the next one's -- so it is the real compressed size of
    // this chunk and not a sector total divided by a count.
    struct BitstreamCacheChunk {
        uint32_t layer       = 0;
        uint32_t lod         = 0;
        uint32_t sectorIndex = 0;

        // Page index within this cascade's own grid: a macro index at LOD0, a coarse group
        // index above it.
        uint32_t unitIdx = 0;
        uint32_t ux = 0, uy = 0, uz = 0;

        uint32_t bytes = 0;

        // Unpacked into the density cache. The compressed copy exists either way -- this
        // says whether anything is currently paying VRAM for the decoded one.
        bool resident = false;
    };

    // A cascade's share of L2. The chunks below are contiguous in the view's chunk vector,
    // which is what lets the treemap nest one cascade's chunks inside its own rectangle
    // without a second pass over everything.
    struct BitstreamCacheCascade {
        uint32_t lod      = 0;
        uint32_t sectors  = 0;
        uint32_t chunks   = 0;
        uint32_t resident = 0;
        uint64_t bytes    = 0;

        uint32_t first = 0;
        uint32_t count = 0;

        // Chunks this cascade holds beyond the view's cap, and what they weigh. Counted so
        // a capped view can say what it is not drawing rather than quietly under-reporting
        // the cascade.
        uint32_t elidedChunks = 0;
        uint64_t elidedBytes  = 0;
    };

    struct BitstreamCacheView {
        bool available = false;

        std::vector<BitstreamCacheLayer>   layers;
        std::vector<BitstreamCacheCascade> cascades;
        std::vector<BitstreamCacheChunk>   chunks;

        uint64_t totalBytes    = 0;
        uint32_t totalChunks   = 0;
        uint32_t totalResident = 0;
    };

    // What one SVO level holds. There is deliberately NO capacity field: every level draws
    // from the same flat pool, so a per-level denominator would be a number the engine does
    // not enforce -- which is exactly how a fully resident coarse level came to be read as
    // an exhausted one.
    struct DensityCascadeResidency {
        bool     live = false;
        uint32_t inUse = 0;
        uint32_t pinned = 0;

        uint64_t groups = 0;
        uint64_t chunksPerGroup = 1;

        uint64_t fills = 0;
        uint64_t decodes = 0;
        uint64_t layerBlends = 0;
        uint64_t evictions = 0;
        uint64_t arenaFull = 0;
    };

    struct DensityArenaMetrics {
        bool available = false;

        uint32_t slotCount     = 0;
        uint32_t slotsInUse    = 0;
        uint32_t freeSlots     = 0;
        uint32_t pinnedSlots   = 0;

        uint32_t ghostSlots    = 0;

        uint32_t slotBytes     = 0;

        uint64_t acquires           = 0;
        uint64_t evictions          = 0;
        uint64_t acquireFailures    = 0;


        uint64_t boundarySampleFaults = 0;
        uint64_t deferredAnnouncements = 0;

        // Resident pages whose parent is missing. The fallback walk climbs ancestors, so a
        // gap in the chain is a hole nothing above it can fill. Expected to read 0.
        uint32_t brokenMipChains = 0;
        bool     mipChainsChecked = false;

        static constexpr uint32_t kCascades = 11;
        DensityCascadeResidency cascade[kCascades];

        uint32_t liveCascades = 0;
    };

    struct WaterfallMetrics {
        bool available = false;
        bool hasVram   = false;

        uint32_t packetsTracked = 0;
        uint32_t packetsInRam   = 0;
        uint32_t packetsInVram  = 0;
        uint32_t desiredRam     = 0;
        uint32_t desiredVram    = 0;

        uint32_t diskReadsInFlight  = 0;
        uint32_t diskWritesInFlight = 0;
        uint32_t uploadsInFlight    = 0;
        uint32_t downloadsInFlight  = 0;

        uint64_t ramBytesUsed   = 0;
        uint64_t ramBytesBudget = 0;
        uint64_t vramBytesUsed  = 0;
        uint64_t vramBytesPool  = 0;

        uint32_t dirtyPackets      = 0;
        uint32_t failedPackets     = 0;
        uint64_t ramCacheMisses    = 0;
        uint64_t ramCacheHits      = 0;
        uint64_t vramPressure      = 0;
        uint64_t illegalTransitions = 0;

        uint64_t diskBytesRead    = 0;
        uint64_t diskBytesWritten = 0;
        uint64_t uploadBytes      = 0;
        uint64_t downloadBytes    = 0;

        float vramRadius = 0.0f;
        float ramRadius  = 0.0f;

        uint32_t pendingIo() const {
            return diskReadsInFlight + diskWritesInFlight + uploadsInFlight + downloadsInFlight;
        }
    };

    // What the viewport's trace controls show. Recording lives in the render manager and
    // replay lives in the editor shell, so this is the one place the two are legible
    // together -- a panel must never be able to arm both at once.
    struct GeometryTraceStatus {
        bool available = false;

        bool     recording     = false;
        uint64_t framesWritten = 0;
        std::string recordPath;

        bool recordOnStartup = false;
        std::string directory;

        bool     replayLoaded = false;
        bool     replayPlaying = false;
        uint64_t replayFrame  = 0;
        uint64_t replayFrames = 0;
        float    replaySpeed  = 1.0f;
        std::string replayPath;
        std::string replayError;

        // A version-1 trace carries no pose, so replaying one moves the camera nowhere.
        bool replayHasCamera = false;

        uint32_t replayDrawHoles  = 0;
        uint32_t replayVistaHoles = 0;
        uint32_t replayNeeded     = 0;
        uint32_t replayAdditions  = 0;
        uint32_t replayEvictions  = 0;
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

        static constexpr uint64_t kDebugRockKey = 0;

        std::function<void(uint64_t, const VoxelRockComponent&, const transform&)> cmdApplyRock;
        std::function<void(uint64_t)> cmdRemoveRock;
        std::function<void()> cmdClearAllRocks;

        std::function<void()> cmdClearVoxelWorld;
        std::function<void(const GlobalVoxelSettings&)> cmdApplyVoxelSettings;

        std::function<GlobalVoxelSettings()> queryVoxelSettings;

        std::function<VoxelStreamingStatus()> queryStreamingStats;

        std::function<WaterfallMetrics()> queryWaterfallMetrics;

        std::function<GeometryCacheMetrics()> queryGeometryCacheMetrics;

        std::function<void(std::vector<GeometryCacheBlock>&)> queryGeometryCacheBlocks;

        std::function<PageFeedbackMetrics()> queryPageFeedbackMetrics;

        std::function<DensityArenaMetrics()> queryDensityArenaMetrics;

        std::function<void(std::vector<DensityArenaSlot>&)> queryDensityArenaSlots;

        std::function<void(BitstreamCacheView&)> queryBitstreamCache;

        std::function<std::string()> cmdDumpDebugDiagnostics;

        std::function<void(bool)> cmdSetPageIdFeedback;

        // 0 = max detail with fallback plugs, 1 = seamless residency.
        std::function<void(uint32_t)> cmdSetVistaRenderMode;

        std::function<uint32_t()> queryVoxelMeshDebugMode;
        std::function<void(uint32_t)> cmdSetVoxelMeshDebugMode;

        // Which cascades are drawn. A display mask only: masking one off changes nothing
        // about what is requested, resident or meshed, which is what makes isolating a
        // cascade a way to LOOK at it rather than a way to change it.
        std::function<uint32_t()> queryVoxelDrawLodMask;
        std::function<void(uint32_t)> cmdSetVoxelDrawLodMask;

        struct VoxelFallbackMetrics {
            bool available = false;

            uint32_t exactUnits   = 0;
            uint32_t coarserUnits = 0;
            uint32_t plugUnits    = 0;
            uint32_t holeUnits    = 0;
        };
        std::function<VoxelFallbackMetrics()> queryVoxelFallback;

        std::function<VoxelMemoryBudget()> queryVoxelMemoryBudget;

        std::function<bool()> queryVoxelMemoryRebuildPending;

        std::function<void(const VoxelMemoryBudget&)> cmdApplyVoxelMemoryBudget;

        std::function<VoxelStorageSettings()> queryVoxelStorage;

        std::function<void(const VoxelStorageSettings&)> cmdApplyVoxelStorage;

        // What one baked layer actually cost, once it exists. The dialog's estimate is a
        // guess from a measured bytes-per-chunk; this is the encoder's answer.
        struct VoxelLayerStorageReport {
            bool known      = false;
            bool compressed = false;

            uint64_t chunks     = 0;
            uint64_t storedBytes = 0;

            // What the same chunks would occupy as raw dense pages. The denominator of the
            // ratio, and exactly what a raw bake writes.
            uint64_t rawBytes = 0;

            bool fileBacked = false;

            // stored / raw. Smaller is better; 1.0 is raw storage.
            float ratio() const {
                if (rawBytes == 0) return 0.0f;
                return static_cast<float>(static_cast<double>(storedBytes)
                                        / static_cast<double>(rawBytes));
            }
        };
        std::function<VoxelLayerStorageReport(uint64_t)> queryVoxelLayerStorage;

        // --- Geometry trace: record and replay ---

        std::function<GeometryTraceStatus()> queryGeometryTrace;

        // An empty path means "name it after the clock, under the configured directory".
        std::function<void(const std::string&)> cmdBeginGeometryTrace;
        std::function<void()> cmdEndGeometryTrace;

        std::function<void(bool)> cmdSetRecordTraceOnStartup;

        std::function<void(const std::string&)> cmdLoadTraceReplay;
        std::function<void()> cmdCloseTraceReplay;
        std::function<void(bool)> cmdSetTraceReplayPlaying;
        std::function<void(uint64_t)> cmdSeekTraceReplay;
        std::function<void(float)> cmdSetTraceReplaySpeed;
    };
}
