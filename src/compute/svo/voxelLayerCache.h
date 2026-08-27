#pragma once

#include "compute/cuda/cudaGpuProfiler.h"
#include "compute/cudaManager.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace compute::svo {
    struct VoxelLayerCacheConfig {
        // ⚠️ MUST BE SEVERAL WHOLE SECTORS, AND 64 WAS ONE.
        //
        // faultInSector() decodes an ENTIRE sector -- kPagesPerSector == 64 pages -- for a
        // caller that asked for one of them, betting that the neighbours will be wanted
        // soon. With 64 slots that bet could never pay: each fault filled the cache exactly
        // and evicted the whole of the previous one, so 64 pages were decoded and ~1 used,
        // over and over. Measured on voxelized_rebake.scene: 731 hits against 2110
        // evictions, 4253 acquires at 0.638 ms each, 22.6 ms a frame -- which was the whole
        // of Phase 3.
        //
        // Sized in SECTORS for that reason. A slot is SVO_PAGE_VOXELS (32 KiB), so this is
        // sectors * 64 * 32 KiB of VRAM.
        // 32 is the knee, measured on voxelized_rebake.scene (frame / acquire avg):
        //   1 sector  2 MiB  49.5 ms / 0.638 ms   <- one sector's decode evicts the last
        //   16        32     41.3   / 0.237
        //   32        64     37.8   / 0.167
        //   64       128     37.6   / 0.076
        // Past 32 the acquire keeps getting cheaper but the FRAME does not -- 0.2 ms for
        // another 64 MiB -- because something else has become the bound.
        uint32_t slotCount = kPagesPerSector * 32;   // 32 sectors, 64 MiB

        // VRAM held for COMPRESSED containers, which is a different currency: a decoded
        // sector is 2 MiB of pages, the container it came from is ~700 KiB. 64 MiB is
        // roughly 90 sectors, comfortably past the 32 the unpack cache above can hold
        // decoded -- so a container is still resident whenever any of its pages might be
        // wanted again, which is the only window in which keeping it pays.
        size_t gpuBitstreamCacheBytes = 64ull * 1024 * 1024;
    };

    struct VoxelLayerCacheStats {
        uint64_t hits = 0;
        uint64_t decodes = 0;
        uint64_t pagesUnpacked = 0;
        uint64_t evictions = 0;
        uint64_t misses = 0;
        uint64_t refusals = 0;

        uint64_t sectorFaults = 0;

        // What the container never had to cross the bus for, and what the GPU was told not
        // to bother decoding.
        uint64_t bitstreamHits = 0;
        uint64_t bitstreamUploads = 0;
        uint64_t bitstreamUploadedBytes = 0;
        uint64_t chunksSkipped = 0;
    };

    class VoxelLayerCache {
    public:
        bool initialize(CudaManager* cuda, SectorBitstreamStore* store,
                        const SectorSpace* space,
                        const VoxelLayerCacheConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_pool != 0; }

        CUdeviceptr acquire(uint32_t macroIdx, CUstream stream);

        // The GPU Compute lane, for the decode dispatch. Handed in rather than reached for,
        // the same as PingPongMeshCache: the profiler belongs to the geometry manager, and
        // the decode runs on whatever stream the compositor passes down.
        void setGpuProfiler(CudaGpuProfiler* profiler) { m_gpuProfiler = profiler; }

        void setSectorFaultHandler(std::function<bool(uint32_t lod, uint32_t sectorIndex)> fn) {
            m_onSectorMiss = std::move(fn);
        }

        bool pin(uint32_t macroIdx)   { return m_arena.pin(macroIdx); }
        bool unpin(uint32_t macroIdx) { return m_arena.unpin(macroIdx); }

        void tick() { m_arena.tick(); }

        void invalidate();

        const DensityArena& arena() const { return m_arena; }

        // Filled in from the decoder's own counters at read time, so the two cannot drift.
        VoxelLayerCacheStats stats() const;

        const GpuBitstreamCache& bitstreams() const { return m_bitstreams; }

        size_t vramBytes() const {
            return (size_t)m_slotPages.size() * SVO_PAGE_VOXELS + m_bitstreams.capacityBytes();
        }

    private:
        CUdeviceptr faultInSector(uint32_t macroIdx, uint32_t slot, CUstream stream);

        CUdeviceptr pageAddress(uint32_t slot) const {
            return m_pool + (size_t)slot * SVO_PAGE_VOXELS;
        }

        CudaManager*          m_cuda  = nullptr;
        SectorBitstreamStore* m_store = nullptr;
        const SectorSpace*    m_space = nullptr;

        VoxelLayerCacheConfig m_config;
        VoxelLayerCacheStats  m_stats;

        std::function<bool(uint32_t, uint32_t)> m_onSectorMiss;

        CudaGpuProfiler* m_gpuProfiler = nullptr;

        // The layer caches keep a round-robin of their own, permanently. They are
        // not the render cache: a layer slot holds decoded bitstream pages that
        // nothing outside this class can name, so there is no global ledger to
        // plan against and no cascade order to obey. The arena chooses no slot on
        // its own -- this is the smallest policy that can be handed one.
        class RoundRobinSlots final : public IArenaResidency {
        public:
            void attach(DensityArena* arena, uint32_t slots) {
                m_arena = arena;
                m_slots = slots;
                m_cursor = 0;
                m_occupied.assign(slots, 0u);
            }

            uint32_t chooseSlot(uint32_t) override;

            void onBound(uint32_t, uint32_t slot) override {
                if (slot < m_occupied.size()) m_occupied[slot] = 1u;
            }
            void onUnbound(uint32_t, uint32_t slot) override {
                if (slot < m_occupied.size()) m_occupied[slot] = 0u;
            }

        private:
            DensityArena* m_arena = nullptr;
            uint32_t      m_slots = 0;
            uint32_t      m_cursor = 0;
            std::vector<uint8_t> m_occupied;
        };

        RoundRobinSlots m_slotPolicy;

        DensityArena m_arena;
        SectorDecoder m_decoder;

        // Compressed containers, resident in VRAM. The decoder pulls its input from here,
        // so a sector faulted twice is uploaded once -- and so a DirectStorage read has
        // somewhere to land that no consumer has to be told about.
        GpuBitstreamCache m_bitstreams;

        CUdeviceptr m_pool = 0;

        std::vector<uint32_t> m_slotPages;

        std::vector<uint32_t> m_faultSlots;
        std::vector<uint32_t> m_faultPages;
        std::vector<uint32_t> m_faultMacros;
    };

}
