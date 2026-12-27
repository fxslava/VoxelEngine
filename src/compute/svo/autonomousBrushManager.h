#pragma once

#include "compute/svo/rockModifier.h"
#include "compute/svo/terrainAuthoring.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

class CudaManager;

namespace compute::svo {
    struct BrushChunkBox {
        int32_t minCx = 0, minCy = 0, minCz = 0;
        int32_t maxCx = -1, maxCy = -1, maxCz = -1;

        bool empty() const { return maxCx < minCx || maxCy < minCy || maxCz < minCz; }

        uint32_t spanX() const { return empty() ? 0u : uint32_t(maxCx - minCx + 1); }
        uint32_t spanY() const { return empty() ? 0u : uint32_t(maxCy - minCy + 1); }
        uint32_t spanZ() const { return empty() ? 0u : uint32_t(maxCz - minCz + 1); }

        uint32_t chunks() const { return spanX() * spanY() * spanZ(); }

        bool contains(int32_t cx, int32_t cy, int32_t cz) const {
            return !empty() && cx >= minCx && cx <= maxCx && cy >= minCy && cy <= maxCy
                            && cz >= minCz && cz <= maxCz;
        }
    };

    enum class BrushOp : uint8_t {
        Add = 0,
        Subtract,
        Smooth,
        Flatten,
        Paint,
    };

    struct BrushDab {
        BrushOp  op = BrushOp::Add;
        DirectX::XMFLOAT3 centre{};
        float    radius   = 0.0f;
        float    strength = 1.0f;
        uint8_t  material = 0;

        DirectX::XMFLOAT3 planeNormal{ 0.0f, 1.0f, 0.0f };
        float             planeOffset = 0.0f;
    };

    class SvoManager;
    class CsgTree;
    class RockModifierSystem;
    class VoxelLayerRegistry;
    class VoxelDataProvider;

    struct AutonomousBrushConfig {
        uint32_t maxScratchChunks = 256; // GPU LRU pages, separate from one transaction
        uint32_t maxQueuedDabs = 128;
        uint32_t maxChunksPerUpdate = 4;
        uint32_t cascadeCount = SVO_MAX_LODS;
    };

    struct AutonomousBrushStats {
        size_t allocatedBytes = 0, pinnedBytes = 0;
        uint32_t residentChunks = 0, dirtyChunks = 0, queueDepth = 0;
        uint64_t evictions = 0, uploads = 0, readbacks = 0, gpuHits = 0;
        uint64_t strokes = 0, dabs = 0, chunksMutated = 0, regenerated = 0;
        uint64_t backpressure = 0, staleResults = 0, errors = 0;
        uint64_t updateMicros = 0, peakUpdateMicros = 0;
    };

    // Single submitting thread (the scene owner). GPU execution, file reads and
    // persistence are asynchronous. Readers see a whole chunk and all its ancestors
    // at one provider commit. A stroke remains cancellable until endStroke.
    class AutonomousBrushManager {
    public:
        using ChunksChangedFn = std::function<void(const std::vector<ChunkRef>&)>;

        AutonomousBrushManager();
        ~AutonomousBrushManager();
        AutonomousBrushManager(const AutonomousBrushManager&) = delete;
        AutonomousBrushManager& operator=(const AutonomousBrushManager&) = delete;

        bool initialize(CudaManager*, SvoManager*, RockModifierSystem*, VoxelDataProvider*,
                        const AutonomousBrushConfig& config = {});
        void destroy();
        bool isReady() const;
        void setLayerRegistry(VoxelLayerRegistry*);
        // Capture on scene thread. Run on a worker, independently of render residency.
        // Old callbacks fail closed after teardown or changed backing revisions.
        TerrainSampler captureSampler(bool includeProcedural = true, const CsgTree* bakeTree = nullptr);
        void setChunksChangedCallback(ChunksChangedFn);
        BrushChunkBox boxOf(const BrushDab&) const;

        // A standalone dab is a stroke. False means invalid or no queue credit.
        bool applyDab(const BrushDab&);
        bool beginStroke(const BrushChunkBox&);
        bool endStroke();
        void cancelStroke();
        bool strokeOpen() const;
        void update();
        bool flushPending(); // scene/save/shutdown barrier, never in the render tick
        bool reset();        // only after draining and switching scene
        const AutonomousBrushStats& stats() const;
    private:
        struct Impl;
        std::unique_ptr<Impl> m;
    };
}
