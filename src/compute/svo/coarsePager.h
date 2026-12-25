#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgEvaluator.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/globalPageManager.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/voxelLayerCache.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    class VoxelLayerRegistry;

    struct CoarsePagerConfig {
        uint32_t cascadeCount = SVO_MAX_LODS;
    };

    struct CoarsePagerStats {
        uint64_t fills[SVO_MAX_LODS]      = { 0 };

        uint64_t decodes[SVO_MAX_LODS]    = { 0 };

        uint64_t hits[SVO_MAX_LODS]       = { 0 };

        uint64_t evictions[SVO_MAX_LODS]  = { 0 };

        uint64_t arenaFull[SVO_MAX_LODS]  = { 0 };

        uint64_t refills[SVO_MAX_LODS]    = { 0 };

        uint64_t layerBlends[SVO_MAX_LODS] = { 0 };

        // Groups whose CSG would not fit one program and were filled by splitting the
        // query box, and the pieces that took. A coarse cascade's box captures 2^lod times
        // as many primitives as a chunk's, so this is where a large scene lands -- and
        // before the split existed, every one of these was filed as empty air.
        uint64_t subdivided[SVO_MAX_LODS]  = { 0 };
        uint64_t pieces[SVO_MAX_LODS]      = { 0 };

        // Pieces still over budget at a single voxel: approximate density, not missing.
        uint64_t truncated[SVO_MAX_LODS]   = { 0 };

        // Fills that wanted a layer sector L2 did not hold, so a demand ticket was filed
        // and the page was left for the next tick. A count that climbs and never converts
        // into layerBlends is a stream queue nobody is servicing.
        uint64_t sectorWaits[SVO_MAX_LODS] = { 0 };

        // The streamed path: a copy out of the toroidal cube, and a hole. In a streamed
        // world every other counter here should be flat -- `fills` and `subdivided`
        // climbing means the CSG evaluator is still being asked for the far field.
        uint64_t streamHits[SVO_MAX_LODS]   = { 0 };
        uint64_t streamMisses[SVO_MAX_LODS] = { 0 };

        // ⚠️ THE MISSES THE STREAMER CAN NEVER ANSWER: the unit is not merely unfilled, it
        // is outside the window entirely, so no amount of disk bandwidth reaches it. This
        // is the counter that separates "the read has not landed yet" from "the window is
        // in the wrong place or too small", and without it the two are one number. It read
        // 95% of every request before the window was sized to the vista's box, which was
        // the whole of the missing far field.
        //
        // It does NOT go to zero, and should not be read as if it must. What remains is the
        // boundary-sample halo -- one unit either side of every unit being baked, which
        // cascadeWindowMinDim() deliberately does not cover -- plus units named by batch
        // entries the camera has since moved away from. A step CHANGE here is the signal;
        // the floor is not.
        uint64_t streamOutside[SVO_MAX_LODS] = { 0 };
    };

    enum class CoarseResidency : uint8_t {
        AlreadyResident = 0,
        Filled,
        Refilled,
        ArenaFull,
        Invalid,

        // The window covers this group and nothing has filled it yet. A HOLE for Phase 3 to
        // cover with a coarser ancestor -- never empty space, and never a refusal.
        Missing,
    };

    const char* toString(CoarseResidency status);

    class CoarsePager {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo,
                        const CoarsePagerConfig& config = {});
        void destroy();

        void setCsgTree(const entt::registry& registry, const CsgTreeContext& context);

        const CsgTree& csgTree() const { return m_csg.tree(); }

        bool isReady() const {
            return m_cuda != nullptr && m_svo != nullptr && m_pages != nullptr;
        }

        bool handles(uint32_t lod) const {
            return lod > 0 && lod < m_config.cascadeCount && lod < SVO_MAX_LODS
                && m_svo != nullptr && m_svo->coarseCascadeReady(lod);
        }

        CoarseResidency makeResident(uint32_t lod, uint32_t groupIndex,
                                     uint32_t& outPageIndex, CUstream stream);

        // ---- THE DEFERRED FORM ---------------------------------------------------------
        //
        // The same lookup, the same page-table ledger and the same fill generation as
        // makeResident() above, with the 32 KiB copy and the coarse table upload HELD BACK.
        // It takes no CUstream because it issues nothing.
        //
        // ⚠️ THE PAGE IS NOT READABLE WHEN THIS RETURNS. `outCopy` is owed to
        // copy_pages_batched_kernel and this cascade is owed a flushCoarseTableToGPU, both
        // on the consumer's stream, before anything samples it.
        //
        // The coarse half is where the deferral pays best. makeResident() flushes the
        // cascade's page table PER GROUP, and a frame that seats two hundred groups across
        // eleven cascades issues two hundred small host-to-device copies where eleven would
        // do -- the dirty range is per cascade and accumulates, so the count collapses to
        // the number of cascades touched rather than the number of grants.
        enum class BatchedCoarseResidency : uint8_t {
            AlreadyResident = 0,
            Deferred,       // a page was taken and the table written; `outCopy` is owed
            Missing,        // a hole, and nothing was taken
            ArenaFull,
            Invalid,
        };

        BatchedCoarseResidency makeResidentBatched(uint32_t lod, uint32_t groupIndex,
                                                   uint32_t& outPageIndex,
                                                   DeferredPageCopy& outCopy);

        bool pin(uint32_t lod, uint32_t groupIndex);
        bool unpin(uint32_t lod, uint32_t groupIndex);

        void invalidateFills();

        // Mark ONE group's fill stale, so the next makeResident redoes it. This is how a
        // sector that lands after the page over it was already filled gets into the world:
        // the page holds the air it was filled with while the bytes were still on disk, and
        // its fill generation says that air is current. Returns false when the group is not
        // resident, which needs no invalidation -- it will be filled correctly next time.
        bool invalidateGroupFill(uint32_t lod, uint32_t groupIndex);

        uint64_t fillGeneration() const { return m_fillGeneration; }

        void setSectorStore(SectorBitstreamStore* store, const CascadeSectorSpace* space) {
            m_sectorStore = (store && space) ? store : nullptr;
            m_sectorSpace = (store && space) ? space : nullptr;
        }

        // WHERE A COARSE GROUP'S DENSITY COMES FROM. The only place, now.
        //
        // makeResident() copies one page out of this cascade's toroidal cube or reports a
        // hole. It does not evaluate CSG, does not decode a container, and does not read a
        // file: the bake writes all eleven cascades, so a coarse page is streamed exactly
        // like a fine one. Without a cache attached, every coarse group is Missing.
        void setToroidalCache(ToroidalPageCache* cache) { m_toroidal = cache; }
        ToroidalPageCache* toroidalCache() const { return m_toroidal; }

        void setLayerRegistry(VoxelLayerRegistry* layers) { m_layers = layers; }

        // WHERE THE COMPRESSED CONTAINERS LIVE IN VRAM. The same ring the density pager
        // reads: both pull from one SectorBitstreamStore, and makeSectorKey() puts the
        // cascade in the key, so LOD0's containers and a coarse cascade's cannot answer
        // each other's lookups. Optional -- without it the decoder re-uploads on every
        // fill, which is the behaviour this replaces.
        void setBitstreamCache(GpuBitstreamCache* cache) {
            m_bitstreams = cache;
            m_decoder.setBitstreamCache(cache);
        }
        GpuBitstreamCache* bitstreamCache() const { return m_bitstreams; }

        const SectorDecoder& decoder() const { return m_decoder; }

        void setPageManager(GlobalPageManager* pages) { m_pages = pages; }
        GlobalPageManager* pageManager() const { return m_pages; }

        void resetResidency();

        const CoarsePagerStats& stats() const { return m_stats; }

        uint32_t residentPages(uint32_t lod) const;
        // How many groups this cascade HAS, which is an address space and not a limit.
        // It was called pageCeiling(), and the editor drew it as the denominator of a
        // progress bar -- so a cascade with four groups in the whole world read as 4/4
        // full at the moment it was completely and healthily resident.
        uint32_t addressableGroups(uint32_t lod) const;
        uint32_t pinnedPages(uint32_t lod) const;

        void collectSlots(uint32_t lod, std::vector<DensityArena::SlotView>& out) const;

    private:
        PageKey keyOfGroup(uint32_t lod, uint32_t groupIndex) const;

        // ⚠️ DORMANT, AND KEPT ON PURPOSE. fillGroup / decodeGroup / blendLayersInto /
        // sliceOf are the pre-streaming coarse fill: CSG evaluation with box subdivision,
        // a masked sector decode, and a multi-layer blend with `VoxelBlendMode`. Nothing
        // calls them -- makeResident() is a lookup and a copy -- and they are not deleted
        // because they are the only implementation of coarse-cascade CSG the engine has,
        // and the far field of an UNBAKED world has no other source.
        //
        // If you reach for them: `blendLayersInto` reads a layer sector through
        // `ensureSectorResident`, which is a blocking file read on the tick thread. That is
        // the bottleneck this shift removed, and it is why they are dormant rather than
        // wired behind a flag.
        bool fillGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex, CUstream stream);

        bool decodeGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex, CUstream stream);

        // One decode's worth of "which chunk, out of which container, into which page",
        // resolved against the container's OWN header rather than a store's index of it.
        struct ContainerSlice {
            const uint8_t* bytes = nullptr;
            size_t   byteCount = 0;
            uint64_t chunkMask = 0;       // exactly one bit, at the wanted chunk's TOC index
            uint32_t containerChunks = 0;
            bool     valid = false;
        };

        // Locates `groupIndex`'s chunk inside the whole sector container it is packed in.
        // This is what replaced SectorBitstreamStore::extractPage(): that lifted the chunk
        // out on the CPU, which is a full parse-and-rebuild of a ~700 KiB container per
        // fill, and it is the one form of the operation that CANNOT survive the bytes
        // arriving by DMA straight into VRAM -- there is no host copy left to rewrite.
        static ContainerSlice sliceOf(const SectorBitstreamStore& store,
                                      const CascadeSectorSpace& space,
                                      uint32_t lod, uint32_t groupIndex,
                                      uint32_t& outSectorIndex);

        // A layer's sector keys are the same numbers as the engine store's, so sharing one
        // ring needs a discriminator in the high half of the cache key. Dense, assigned on
        // first sight and never recycled within a session, because a HASH of the uuid could
        // fold two layers onto one tag and they would then serve each other's density.
        uint32_t layerStoreTag(uint64_t uuid);

        std::unordered_map<uint64_t, uint32_t> m_layerTags;

        // `outWaiting` is set when a covering layer's sector was not in L2 and the demand
        // read could not be taken this tick. The caller must then NOT stamp the page as a
        // completed fill: a page of air stamped current is one the mesher measures as
        // empty, and a unit measured empty is one the traversal covers by drawing nothing
        // and never asks about again -- so the layer would never arrive.
        uint32_t blendLayersInto(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex,
                                 CUstream stream, bool& outWaiting);

        VoxelLayerRegistry* m_layers = nullptr;

        CUdeviceptr m_dLayerScratch = 0;

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        SectorBitstreamStore* m_sectorStore = nullptr;
        const CascadeSectorSpace* m_sectorSpace = nullptr;

        SectorDecoder m_decoder;

        GpuBitstreamCache* m_bitstreams = nullptr;

        ToroidalPageCache* m_toroidal = nullptr;

        CsgEvaluator m_csg;

        uint64_t m_treeVersion = 0;

        CoarsePagerConfig m_config;
        CoarsePagerStats  m_stats;

        GlobalPageManager* m_pages = nullptr;

        std::vector<uint64_t> m_pageFillGen;

        mutable std::vector<PageKey> m_residentScratch;

        static constexpr uint64_t kVoxelizedFillGen = UINT64_MAX;

        uint64_t m_fillGeneration = 1;

        std::vector<RockChunkParams> m_fillParams;
        std::vector<ChunkRef>        m_fillRefs;
    };

}
