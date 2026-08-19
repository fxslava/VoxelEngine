#pragma once
/**
 * @file voxelLayerCache.h
 * @brief A VoxelLayer's own small density cache: its bitstreams, unpacked on
 *        demand, in memory the layer owns.
 *
 * ============================================================================
 * WHY A SECOND CACHE, WHEN THE ENGINE ALREADY HAS ONE
 * ============================================================================
 *
 * Because the global `DensityArena` is about to stop being a cache at all. Under
 * the compositing pipeline it is the CANVAS -- the composited output the mesher
 * reads -- and a canvas cannot also be the store for one of its own inputs. That
 * is what shift 22 tried and what made the arena hold irreproducible data: a
 * voxelized layer's only copy lived in the same slots the compositor wanted to
 * overwrite, so every path that might rebuild a chunk had to be taught not to.
 *
 * So the layer keeps its own. The two caches answer different questions and
 * neither is a tier of the other:
 *
 *   | | global DensityArena | this |
 *   |---|---|---|
 *   | holds | the composited result | ONE layer's decoded pages |
 *   | is it reproducible | yes -- recomposite | yes -- re-decode from the layer's bytes |
 *   | who evicts | capacity, by heat | capacity, by heat |
 *   | who fills it | the compositor | this class, from the layer's own store |
 *   | lifetime | the session | the layer |
 *
 * ⚠️ AND ITS PAGES ARE ITS OWN ALLOCATION, not slices of `SvoManager`'s pool.
 * That is not tidiness. `SvoManager`'s pool is indexed by the page table the
 * mesher and every extraction kernel resolve through, and a page in it that is
 * NOT a global chunk is a page some kernel can reach by walking the table. The
 * layer's pages must be unreachable that way: they are an intermediate, read by
 * exactly one kernel (composite_layer_kernel) and by nothing else.
 *
 * ============================================================================
 * SMALL, AND DELIBERATELY ALLOWED TO MISS
 * ============================================================================
 *
 * A miss costs one decode of one sector -- the same 4x4x4 batch the global pager
 * pays, out of bytes that are already in host RAM. There is no tier below this
 * to fall through to and no way for a miss to lose anything, which is what makes
 * the budget a free parameter rather than a correctness one. The default is
 * sized for the compositing wavefront (a bake job's chunks plus their halo)
 * rather than for the layer, because a layer larger than the cache is the normal
 * case and must simply stream.
 */

#include "compute/cudaManager.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"   // SVO_PAGE_VOXELS

#include <cstdint>
#include <functional>
#include <vector>

namespace compute::svo {

    struct VoxelLayerCacheConfig {
        /// Pages held unpacked at once, and therefore this cache's whole VRAM
        /// cost: `slotCount * 32768` bytes. 64 is 2 MiB and covers a full sector,
        /// which is the unit a miss decodes -- so a compositing pass that walks a
        /// sector in order pays one decode for all 64 chunks of it.
        uint32_t slotCount = 64;
    };

    struct VoxelLayerCacheStats {
        uint64_t hits = 0;          ///< the page was already unpacked
        uint64_t decodes = 0;       ///< a sector was unpacked to serve a miss
        uint64_t pagesUnpacked = 0; ///< chunks those decodes produced
        uint64_t evictions = 0;
        uint64_t misses = 0;        ///< the layer does not hold this chunk at all
        uint64_t refusals = 0;      ///< every slot pinned; the caller retries

        /// Acquires that had to go below L2 -- i.e. the sector had been dropped
        /// (or never read) and the layer's `.voxel` produced it. Non-zero is the
        /// bounded L2 working; a figure climbing every frame in a stationary view
        /// is the L2 budget being smaller than the visible set.
        uint64_t sectorFaults = 0;
    };

    /**
     * @brief Unpacks one layer's sectors into a small pool it owns.
     *
     * Not thread-safe; driven from the frame's compositing pass.
     */
    class VoxelLayerCache {
    public:
        bool initialize(CudaManager* cuda, SectorBitstreamStore* store,
                        const SectorSpace* space,
                        const VoxelLayerCacheConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_pool != 0; }

        /**
         * @brief The device address of @p macroIdx's unpacked page, decoding it
         *        first if it is not resident.
         *
         * @return 0 when the layer does not hold this chunk, when the arena is
         *         entirely pinned, or when the decode fails. A zero is always
         *         "composite nothing here", never an error the caller must
         *         handle: the layer is one input among several, and a chunk it
         *         does not cover is a chunk it contributes nothing to.
         *
         * ⚠️ THE RETURNED POINTER IS VALID UNTIL THE NEXT acquire() THAT EVICTS.
         * Compositing launches on @p stream immediately and the arena cannot
         * evict a pinned slot, so hold a pin across the launch -- see pin()
         * below and DensityCompositor::compositeChunk() for the one caller that
         * has to.
         */
        CUdeviceptr acquire(uint32_t macroIdx, CUstream stream);

        /**
         * @brief What to call when the layer's store does not hold a sector this
         *        cache has been asked for.
         *
         * THE TIER BELOW L2, AS ONE FUNCTION. Returning true means "it is in the
         * store now"; the acquire then proceeds exactly as if it always had been.
         *
         * WARNING: THIS IS NOT AN OPTIONAL OPTIMISATION ONCE L2 IS BOUNDED. A
         * file-backed layer files its sectors Warm, so the pool may drop one at
         * any time -- and without this hook the very next acquire for that region
         * reports the layer as not covering it, and the chunk composites to air.
         * `VoxelLayer` installs it; a layer with no file installs nothing, which
         * is correct because there is nothing below it.
         *
         * Set to null (the default) restores the pre-persistence behaviour
         * exactly: a miss is a miss.
         */
        void setSectorFaultHandler(std::function<bool(uint32_t lod, uint32_t sectorIndex)> fn) {
            m_onSectorMiss = std::move(fn);
        }

        /// Refcounted, exactly as the global arena's. A pinned page is never the
        /// eviction victim, which is what lets a caller acquire several layers'
        /// pages for one chunk before launching anything.
        bool pin(uint32_t macroIdx)   { return m_arena.pin(macroIdx); }
        bool unpin(uint32_t macroIdx) { return m_arena.unpin(macroIdx); }

        /// Advances the arena's clock. Once per frame from the compositor.
        void tick() { m_arena.tick(); }

        /// Drops every unpacked page, keeping the pool. For a layer whose bytes
        /// have been replaced -- a re-voxelize over the same layer.
        void invalidate();

        const DensityArena& arena() const { return m_arena; }
        const VoxelLayerCacheStats& stats() const { return m_stats; }

        /// Bytes of VRAM this cache holds.
        size_t vramBytes() const { return (size_t)m_slotPages.size() * SVO_PAGE_VOXELS; }

    private:
        /// Decodes the sector holding @p macroIdx into as many of its slots as
        /// the arena will give, and returns the page for @p macroIdx.
        CUdeviceptr faultInSector(uint32_t macroIdx, uint32_t slot, CUstream stream);

        CUdeviceptr pageAddress(uint32_t slot) const {
            return m_pool + (size_t)slot * SVO_PAGE_VOXELS;
        }

        CudaManager*          m_cuda  = nullptr;
        SectorBitstreamStore* m_store = nullptr;
        const SectorSpace*    m_space = nullptr;

        VoxelLayerCacheConfig m_config;
        VoxelLayerCacheStats  m_stats;

        /// See setSectorFaultHandler().
        std::function<bool(uint32_t, uint32_t)> m_onSectorMiss;

        DensityArena m_arena;
        SectorDecoder m_decoder;

        /// ONE allocation for every slot, indexed by slot. Contiguous so the
        /// batch decode below can scatter into it with a page-index list, which
        /// is the same shape SectorDecoder serves the global pager with.
        CUdeviceptr m_pool = 0;

        /// Slot -> its index within m_pool. An identity mapping today; kept as a
        /// vector so the pool can grow or be shared later without every caller
        /// learning about it.
        std::vector<uint32_t> m_slotPages;

        /// Scratch for one sector's fault-in. Members so a fault does not
        /// allocate; the compositor calls this per chunk per layer.
        std::vector<uint32_t> m_faultSlots;
        std::vector<uint32_t> m_faultPages;
        std::vector<uint32_t> m_faultMacros;
        std::vector<uint8_t>  m_faultContainer;
    };

} // namespace compute::svo
