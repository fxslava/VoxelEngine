#pragma once

#include "compute/cuda/cudaGpuProfiler.h"
#include "compute/cudaManager.h"
#include "compute/svo/meshResolution.h"
#include "compute/svo/svoManager.h"
#include "rhi/memory/renderTargetManager.h"
#include "rhi/resources/gpuResource.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::render {
    inline constexpr uint32_t kInvalidMeshHandle = 0xFFFFFFFFu;

    struct MeshSlice {
        uint32_t firstVertex = 0;
        uint32_t vertexCount = 0;
    };

    static_assert(sizeof(MeshSlice) == 8, "the indirection table's stride is written twice -- "
                                          "here and in the shader that reads it");

    struct PingPongMeshCacheConfig {
        uint32_t bufferMB = 1024;

        uint32_t bufferVertices = 0;

        uint32_t scratchMB = 128;

        uint32_t maxMeshes = 65536;
    };

    struct PendingMesh {
        uint32_t    handle             = kInvalidMeshHandle;
        CUdeviceptr writeAddress       = 0;
        uint32_t    scratchFirstVertex = 0;
        uint32_t    vertexCount        = 0;

        uint64_t submission = 0;

        bool valid() const { return handle != kInvalidMeshHandle && vertexCount != 0; }
    };

    struct PromoteResult {
        uint32_t meshesPromoted = 0;
        uint32_t meshesRefused  = 0;
        uint32_t verticesCopied = 0;
        bool     compacted      = false;
        bool     swapped        = false;

    };

    struct PingPongMeshCacheStats {
        uint32_t capacityVertices = 0;
        uint32_t liveVertices     = 0;
        uint32_t deadVertices     = 0;
        uint32_t activeHead       = 0;
        uint32_t liveMeshes       = 0;
        uint32_t scratchHighWater = 0;

        uint64_t appends          = 0;
        uint64_t invalidations    = 0;
        uint64_t promotions       = 0;
        uint64_t compactions      = 0;

        uint64_t scratchRefusals  = 0;

        uint64_t promoteRefusals  = 0;

        uint64_t promoteRefusalsByLod[svo::SVO_MAX_LODS] = {0};

        uint64_t scratchRefusalsByLod[svo::SVO_MAX_LODS] = {0};

        uint64_t compactedVertices = 0;
        uint64_t compactionBlocks  = 0;

        uint64_t compactionSkips   = 0;

        uint32_t compactGpuMicros     = 0;
        uint32_t compactGpuMicrosPeak = 0;
        uint64_t compactGpuMicrosTotal = 0;

        double deadFraction() const {
            return activeHead ? static_cast<double>(deadVertices) / static_cast<double>(activeHead) : 0.0;
        }
    };

    class PingPongMeshCache : public IMeshRunSource {
    public:
        static constexpr uint32_t kVertexStride = 60;

        bool initialize(CudaManager* cuda, renderer::renderTargetManager* rtManager,
                        const PingPongMeshCacheConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_capacityVertices != 0; }

        void beginFrame();

        PendingMesh appendMesh(uint32_t macroIdx, uint32_t lod, uint32_t vertexCount);

        bool invalidateMesh(uint32_t macroIdx, uint32_t lod);

        // Retires one PUBLISHED run by the identity it was published under. Unlike
        // invalidateMesh(), which retires whatever handle the key maps to right now, this
        // refuses to touch a handle that has already moved on to somebody else -- so a
        // stale record can never take a live mesh down with it.
        bool releaseRun(uint32_t macroIdx, uint32_t lod, uint32_t storageTag);

        uint32_t invalidateChunk(uint32_t macroIdx);

        void clear(CUstream stream);

        PromoteResult promoteScratch(CUstream stream);

        bool compactAndSwap(CUstream stream);

        // The GPU Compute lane, for the compaction's own kernels. Handed in rather than
        // reached for: the profiler belongs to the geometry manager, which owns the stream
        // these run on. Null (the default) records nothing.
        void setGpuProfiler(CudaGpuProfiler* profiler) { m_gpuProfiler = profiler; }

        // Reads the pair of events the last compaction recorded, if they have landed.
        // Never blocks: a frame whose compaction is still in flight keeps the previous
        // sample rather than stalling Phase 4 to measure itself.
        void sampleCompactTiming();

        bool publishTable(CUstream stream);

        uint32_t handleOf(uint32_t macroIdx, uint32_t lod) const;
        MeshSlice sliceOf(uint32_t handle) const;

        MeshRun resolveRun(const MeshRun& stored) const override;

        MeshRun publishedRun(const PendingMesh& reserved, uint32_t macroIdx, uint32_t lod) const;

        renderer::gpuBuffer* activeBuffer() const { return m_dxBuffer[m_active]; }
        CUdeviceptr          activeDevice() const { return m_dBuffer[m_active]; }

        renderer::gpuBuffer* indirectionBuffer() const { return m_dxTable; }
        CUdeviceptr          indirectionDevice() const { return m_dTable; }

        CUdeviceptr scratchDevice() const { return m_dScratch; }

        uint32_t capacityVertices() const { return m_capacityVertices; }
        uint32_t liveVertices()     const { return m_liveVertices; }
        uint32_t activeHead()       const { return m_head; }

        const PingPongMeshCacheConfig& config() const { return m_config; }
        const PingPongMeshCacheStats&  stats()  const { return m_stats; }

        static uint32_t meshKey(uint32_t macroIdx, uint32_t lod) {
            return (lod << 28) | (macroIdx & 0x0FFFFFFFu);
        }

        static uint32_t lodOfKey(uint32_t key) { return key >> 28; }

        static_assert(svo::SVO_MAX_LODS <= 16,
                      "a cascade past this collides with the macro index in meshKey()");

        bool validate() const;

    private:
        struct Block {
            uint32_t key         = kInvalidMeshKey;
            uint32_t firstVertex = 0;
            uint32_t vertexCount = 0;
            bool     live        = false;
            uint64_t submission = 0;
        };

        struct Pending {
            uint64_t submission = 0;
            uint32_t handle             = kInvalidMeshHandle;
            uint32_t scratchFirstVertex = 0;
            uint32_t vertexCount        = 0;
        };

        bool createBuffer(uint32_t which, const char* name, uint32_t vertices);
        uint32_t allocateHandle(uint32_t key);
        void     freeHandle(uint32_t handle);
        void     writeTable(uint32_t handle, uint32_t firstVertex, uint32_t vertexCount);
        void     killBlock(uint32_t handle);

        void     refreshStats();

        CudaManager*                   m_cuda      = nullptr;
        renderer::renderTargetManager* m_rtManager = nullptr;
        PingPongMeshCacheConfig        m_config;

        renderer::gpuBuffer* m_dxBuffer[2] = { nullptr, nullptr };
        CUdeviceptr          m_dBuffer[2]  = { 0, 0 };
        CUexternalMemory     m_extMem[2]   = { nullptr, nullptr };
        uint32_t             m_active      = 0;

        CUdeviceptr m_dScratch         = 0;
        uint32_t    m_scratchCapacity  = 0;
        uint32_t    m_scratchHead      = 0;

        renderer::gpuBuffer* m_dxTable = nullptr;
        CUdeviceptr          m_dTable  = 0;
        CUexternalMemory     m_tableExtMem = nullptr;

        std::vector<MeshSlice> m_table;
        uint32_t m_dirtyLo = UINT32_MAX;
        uint32_t m_dirtyHi = 0;

        std::vector<Block>    m_blocks;
        std::vector<uint32_t> m_freeHandles;
        std::unordered_map<uint32_t, uint32_t> m_byKey;

        std::vector<Pending> m_pending;
        uint64_t m_submission = 0;

        uint32_t m_capacityVertices = 0;
        uint32_t m_head             = 0;
        uint32_t m_liveVertices     = 0;
        uint32_t m_deadVertices     = 0;
        mutable std::vector<uint32_t> m_compactOrder;

        std::vector<uint32_t> m_hostSrcFirst;
        std::vector<uint32_t> m_hostCounts;
        std::vector<uint32_t> m_hostHandles;

        CUdeviceptr m_dSrcFirst = 0;
        CUdeviceptr m_dCounts   = 0;
        CUdeviceptr m_dDstFirst = 0;
        CUdeviceptr m_dHandles  = 0;
        CUdeviceptr m_dScanTemp = 0;
        uint32_t    m_scanCapacity = 0;

        CudaGpuProfiler* m_gpuProfiler = nullptr;

        CUevent m_compactBegin = nullptr;
        CUevent m_compactEnd   = nullptr;

        bool ensureCompactBuffers(uint32_t blockCount);
        bool compactSurvivors(CUstream stream, const std::vector<uint32_t>& replace);

        PingPongMeshCacheStats m_stats;

        static constexpr const char* kBufferAName = "PingPongMeshA";
        static constexpr const char* kBufferBName = "PingPongMeshB";
        static constexpr const char* kTableName   = "PingPongMeshTable";
    };

}
