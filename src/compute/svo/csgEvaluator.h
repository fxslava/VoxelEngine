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

        // Preallocate private single-page evaluator scratch outside the frame loop.
        bool reserveSinglePage();
        size_t allocatedBytes() const {
            return size_t(m_chunkCapacity) * sizeof(RockChunkParams) + m_programCapacity
                 + (m_dPieceChunk ? sizeof(RockChunkParams) : 0)
                 + (m_dPieceProgram ? sizeof(CsgProgram) : 0);
        }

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

            // Chunks whose one-program compile overflowed and were filled by splitting the
            // query box instead of being skipped, and how many pieces that took. Nonzero
            // here is the far field being drawn rather than deleted.
            uint32_t subdivided   = 0;
            uint32_t pieces       = 0;

            // Pieces that still overflowed at a single voxel, so their density is a
            // truncated CSG. Should be zero; if it is not, the leaf budget is too small
            // for the primitive density of the scene and the far field is approximate.
            uint32_t truncated    = 0;
        };

        struct CsgFillTarget {
            CUdeviceptr pool = 0;

            uint32_t pageDim = 0;

            float voxelStep = 0.0f;

            uint32_t lod = 0;

            uint64_t onlyLayerUuid = 0;

            // Borrowed only for synchronous CPU compilation. GPU submissions keep
            // their evaluator's private program buffers and no scene pointers.
            const CsgTree* sourceTree = nullptr;
            bool seedDensity = false;
        };

        DispatchStats evaluateInto(const std::vector<RockChunkParams>& chunkParams,
                                   const std::vector<ChunkRef>& chunks,
                                   float bandMetres,
                                   CUstream stream,
                                   const CsgFillTarget& target = {});

        const DispatchStats& lastStats() const { return m_lastStats; }

        // How many split pieces one overflowing chunk may cost before the splitter gives
        // up and truncates. 64 is two full halvings on every axis, which takes a coarse
        // page's query box down to an eighth of its width per axis.
        static constexpr uint32_t kMaxPiecesPerChunk = 64;

    private:
        bool ensureChunkCapacity(uint32_t count);
        bool ensureProgramCapacity(uint32_t bytes);

        // The slow path for one chunk whose query box will not fit a single program.
        void evaluateSubdivided(const RockChunkParams& params, const ChunkRef& ref,
                                float bandMetres, CUstream stream,
                                const CsgFillTarget& target, DispatchStats& stats);

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        CsgTree m_tree;

        std::vector<uint8_t> m_programBlob;

        std::unordered_map<uint32_t, uint32_t> m_programByHash;

        std::unordered_map<uint32_t, std::vector<RockChunkParams>> m_groups;

        std::vector<CsgProgramPiece> m_pieces;

        std::vector<size_t> m_overflowChunks;

        // The subdivided path launches one chunk and one program at a time. Both live in
        // their own fixed-size buffers rather than sharing the batched path's: those are
        // grown by free-and-reallocate, and the batched launches are already queued on the
        // stream by the time a split runs.
        CUdeviceptr m_dPieceChunk   = 0;
        CUdeviceptr m_dPieceProgram = 0;

        CUdeviceptr m_dChunkList = 0;
        uint32_t    m_chunkCapacity = 0;

        CUdeviceptr m_dPrograms = 0;
        uint32_t    m_programCapacity = 0;

        DispatchStats m_lastStats;
    };

}
