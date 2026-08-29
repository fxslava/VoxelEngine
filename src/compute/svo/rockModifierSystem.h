#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/caveContracts.h"
#include "compute/svo/caveModifier.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/csgEvaluator.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/sphereContracts.h"
#include "compute/svo/sphereModifier.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizer.h"

#include "scene/transform.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace compute::svo {
    using RockKey = uint64_t;

    inline constexpr RockKey kSingletonRockKey = 0;

    RockGpuParams makeRockGpuParams(const core::VoxelRockComponent& rock,
                                    const core::transform& xf,
                                    float voxelSize,
                                    bool* outSingular = nullptr);

    SphereGpuParams makeSphereGpuParams(const core::VoxelSphereComponent& sphere,
                                        const core::transform& xf,
                                        float voxelSize,
                                        bool* outSingular = nullptr);

    CaveGpuParams makeCaveGpuParams(const core::VoxelCaveComponent& cave,
                                    const core::transform& xf,
                                    float voxelSize,
                                    bool* outSingular = nullptr);

    enum class ModifierShape : uint32_t {
        Rock      = 0,
        Sphere    = 1,

        Cave      = 2
    };

    class DensityCompositor;

    class RockModifierSystem {
    public:
        using ChunksChangedFn = std::function<void(const std::vector<ChunkRef>&)>;

        bool initialize(CudaManager* cuda, SvoManager* svo, Voxelizer* voxelizer);
        void destroy();

        void setChunksChangedCallback(ChunksChangedFn fn) { m_onChunksChanged = std::move(fn); }

        void setCompositor(DensityCompositor* compositor) { m_compositor = compositor; }
        DensityCompositor* compositor() const { return m_compositor; }

        void setDensityPager(DensityPager* pager) { m_pager = pager; }
        DensityPager* densityPager() const { return m_pager; }

        bool apply(RockKey key, const core::VoxelRockComponent& rock,
                   const core::transform& xf, CUstream stream);

        bool apply(RockKey key, const core::VoxelSphereComponent& sphere,
                   const core::transform& xf, CUstream stream);

        bool apply(RockKey key, const core::VoxelCaveComponent& cave,
                   const core::transform& xf, CUstream stream);

        bool remove(RockKey key, CUstream stream);

        bool clearAll(CUstream stream);

        void forgetPlacements();

        void stampPlacementsInto(CUdeviceptr dChunkList,
                                 const std::vector<RockChunkParams>& chunkParams,
                                 const std::vector<ChunkRef>& chunks, CUstream stream,
                                 bool withMips = true);

        bool regenerateChunk(int32_t cx, int32_t cy, int32_t cz,
                             uint32_t pageIndex, CUstream stream,
                             bool withMips = true);

        void regenerateMipsFor(CUdeviceptr dChunkList, uint32_t chunkCount, CUstream stream) {
            regenerateMips(dChunkList, chunkCount, stream);
        }

        std::vector<ChunkRef> chunksCoveredByPlacements(const std::vector<ChunkRef>& candidates) const;

        bool apply(const core::VoxelRockComponent& rock, const core::transform& xf,
                   CUstream stream) {
            return apply(kSingletonRockKey, rock, xf, stream);
        }
        bool clear(CUstream stream) { return remove(kSingletonRockKey, stream); }

        uint32_t lastChunkCount() const { return m_lastChunkCount; }

        uint32_t placementCount() const { return static_cast<uint32_t>(m_placements.size()); }

        bool isPlaced(RockKey key) const { return findPlacement(key) != nullptr; }

        void setCsgTree(const entt::registry& registry, const CsgTreeContext& context) {
            m_csg.setTree(registry, context);
        }

        const CsgTree& csgTree() const { return m_csg.tree(); }

        // Is there anything on the live procedural side to stamp at all? A fully baked
        // scene has an empty tree and no placements, and regenerateChunk() then costs a
        // pageable H2D copy per chunk to stamp nothing -- and a pageable copy synchronises
        // the stream it is issued on.
        bool hasGenerativeWork() const {
            return m_csg.hasWork() || !m_placements.empty();
        }

        uint32_t applyCsgEdits(CUstream stream);

        void markDensityDirty(const WorldBounds& region) { m_csg.tree().markRegionDirty(region); }

        const CsgEvaluator::DispatchStats& csgStats() const { return m_csg.lastStats(); }

        bool isReady() const;

    private:
        struct Placement {
            RockKey                  key   = kSingletonRockKey;
            ModifierShape            shape = ModifierShape::Rock;

            core::VoxelRockComponent      rock;
            core::VoxelSphereComponent    sphere;
            core::VoxelCaveComponent      cave;

            int32_t layerOrder = 0;

            core::transform          xf;

            std::vector<ChunkRef>    chunks;

            ChunkBounds              promotion;

            bool reaches(const std::vector<ChunkRef>& list) const;
        };

        bool applyResolved(RockKey key, Placement&& incoming, CUstream stream);

        bool publishEdit(const std::vector<ChunkRef>& affected, CUstream stream);

        bool ensureCapacity(uint32_t count);

        size_t materialise(const std::vector<ChunkRef>& chunks, size_t first,
                           std::vector<RockChunkParams>& outParams,
                           std::vector<ChunkRef>& outKept,
                           bool& outAllocatedPages,
                           CUstream stream);

        bool applyEditBatch(const std::vector<ChunkRef>& affected, size_t first,
                            size_t& outConsumed, CUstream stream);

        void fenceAgainstPageClears(bool pagesAllocated);

        void regenerateMips(CUdeviceptr dChunkList, uint32_t chunkCount, CUstream stream);

        bool restoreBaseField(uint32_t chunkCount, CUstream stream);

        bool rebuildAndRestamp(const std::vector<ChunkRef>& affected, CUstream stream);

        void releaseEmptiedChunks(const std::vector<ChunkRef>& affected, CUstream stream);

        Placement*       findPlacement(RockKey key);
        const Placement* findPlacement(RockKey key) const;

        bool erasePlacement(RockKey key);

        static bool overlaps(const std::vector<ChunkRef>& a, const std::vector<ChunkRef>& b);

        CudaManager* m_cuda      = nullptr;
        SvoManager*  m_svo       = nullptr;
        Voxelizer*   m_voxelizer = nullptr;

        std::vector<Placement> m_placements;

        std::vector<ChunkRef>        m_current;
        std::vector<ChunkRef>        m_affected;

        ChunksChangedFn              m_onChunksChanged;

        DensityPager* m_pager = nullptr;
        DensityCompositor*  m_compositor = nullptr;

        std::vector<RockChunkParams> m_chunkParams;

        std::vector<ChunkRef> m_chunkRefs;

        std::vector<RockChunkParams> m_regenParams;
        std::vector<ChunkRef>        m_regenChunks;
        CUdeviceptr                  m_dRegenChunk = 0;

        std::vector<ChunkRef>        m_treeCoverage;

        CsgEvaluator m_csg;

        std::vector<size_t>          m_stackOrder;

        uint32_t m_lastChunkCount = 0;

        CUdeviceptr m_dChunkList = 0;
        uint32_t    m_capacity   = 0;
    };

}
