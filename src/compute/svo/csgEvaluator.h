#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    class CsgEvaluator {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo);
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr; }

        void setTree(const entt::registry& registry, const CsgTreeContext& context);

        void adoptTree(const CsgTree& tree) { m_tree = tree; }

        const CsgTree& tree() const { return m_tree; }
        CsgTree&       tree()       { return m_tree; }

        bool hasWork() const { return m_tree.nodeCount() != 0; }

        struct DispatchStats {
            uint32_t chunks       = 0;
            uint32_t skipped      = 0;
            uint32_t emptyChunks  = 0;
            uint32_t programs     = 0;
            uint32_t launches     = 0;
            uint32_t overflowed   = 0;
            uint32_t programBytes = 0;
        };

        struct CsgFillTarget {
            CUdeviceptr pool = 0;

            uint32_t pageDim = 0;

            float voxelStep = 0.0f;

            uint32_t lod = 0;

            uint64_t onlyLayerUuid = 0;
        };

        DispatchStats evaluateInto(const std::vector<RockChunkParams>& chunkParams,
                                   const std::vector<ChunkRef>& chunks,
                                   float bandMetres,
                                   CUstream stream,
                                   const CsgFillTarget& target = {});

        const DispatchStats& lastStats() const { return m_lastStats; }

    private:
        bool ensureChunkCapacity(uint32_t count);
        bool ensureProgramCapacity(uint32_t bytes);

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        CsgTree m_tree;

        std::vector<uint8_t> m_programBlob;

        std::unordered_map<uint32_t, uint32_t> m_programByHash;

        std::unordered_map<uint32_t, std::vector<RockChunkParams>> m_groups;

        CUdeviceptr m_dChunkList = 0;
        uint32_t    m_chunkCapacity = 0;

        CUdeviceptr m_dPrograms = 0;
        uint32_t    m_programCapacity = 0;

        DispatchStats m_lastStats;
    };

}
