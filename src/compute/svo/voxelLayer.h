#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/bitstreamArena.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/voxelLayerCache.h"
#include "compute/svo/voxelLayerFile.h"
#include "scene/sceneComponents.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace compute::svo {
    struct VoxelLayerDesc {
        uint64_t uuid = 0;

        std::string name;

        core::VoxelBlendMode blend = core::VoxelBlendMode::Union;
        float blendRadius = 0.0f;

        int32_t order = 0;

        VoxelStorageMode storage = VoxelStorageMode::Inherit;

        uint32_t minCx = 1, minCy = 1, minCz = 1;
        uint32_t maxCx = 0, maxCy = 0, maxCz = 0;

        bool footprintEmpty() const {
            return minCx > maxCx || minCy > maxCy || minCz > maxCz;
        }

        bool covers(int32_t cx, int32_t cy, int32_t cz) const {
            if (cx < 0 || cy < 0 || cz < 0) return false;
            const uint32_t ux = (uint32_t)cx, uy = (uint32_t)cy, uz = (uint32_t)cz;
            return ux >= minCx && ux <= maxCx
                && uy >= minCy && uy <= maxCy
                && uz >= minCz && uz <= maxCz;
        }

        uint64_t chunkCount() const {
            if (footprintEmpty()) return 0;
            return (uint64_t)(maxCx - minCx + 1) * (maxCy - minCy + 1) * (maxCz - minCz + 1);
        }
    };

    struct VoxelLayerSectorRef {
        uint32_t lod = 0;
        uint32_t sectorIndex = kInvalidSector;
        uint64_t occupancy = 0;
    };

    struct VoxelLayerStats {
        uint32_t storedChunks = 0;
        uint64_t storedBytes  = 0;
        uint32_t sectors      = 0;

        uint32_t fileSectors = 0;
        uint64_t fileBytes   = 0;

        uint64_t sectorFaults  = 0;
        uint64_t sectorMisses  = 0;
    };

    class VoxelLayer {
    public:
        static constexpr size_t kDefaultLayerBudgetBytes = 1024ull * 1024 * 1024;

        static constexpr size_t kFileBackedBudgetBytes = 128ull * 1024 * 1024;

        static BitstreamArenaConfig inMemoryPoolConfig() {
            BitstreamArenaConfig c;
            c.budgetBytes = kDefaultLayerBudgetBytes;
            return c;
        }

        static BitstreamArenaConfig fileBackedPoolConfig() {
            BitstreamArenaConfig c;
            c.budgetBytes = kFileBackedBudgetBytes;
            return c;
        }

        VoxelLayer() = default;
        ~VoxelLayer() { destroy(); }

        VoxelLayer(const VoxelLayer&) = delete;
        VoxelLayer& operator=(const VoxelLayer&) = delete;

        bool initialize(CudaManager* cuda, const VoxelLayerDesc& desc,
                        uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                        BitstreamArenaConfig poolConfig = inMemoryPoolConfig(),
                        const VoxelLayerCacheConfig& cacheConfig = {});

        bool openFile(CudaManager* cuda, const std::string& path,
                      uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                      BitstreamArenaConfig poolConfig = fileBackedPoolConfig(),
                      const VoxelLayerCacheConfig& cacheConfig = {});

        bool saveTo(const std::string& path);

        void destroy();

        bool isReady() const { return m_cuda != nullptr; }

        const VoxelLayerDesc& desc() const { return m_desc; }
        VoxelLayerDesc& desc() { return m_desc; }

        uint64_t uuid() const { return m_desc.uuid; }

        VoxelStorageMode storageMode() const { return m_store.storageMode(); }

        SectorBitstreamStore& store() { return m_store; }
        const SectorBitstreamStore& store() const { return m_store; }

        const SectorSpace& space() const { return m_space; }

        const BitstreamArena& pool() const { return m_pool; }

        VoxelLayerCache& cache() { return m_cache; }
        const VoxelLayerCache& cache() const { return m_cache; }

        bool holds(uint32_t macroIdx) const;

        bool ensureSectorResident(uint32_t lod, uint32_t sectorIndex);

        uint32_t sectorOfChunk(uint32_t macroIdx) const {
            return m_space.isValid() ? m_space.sectorOf(macroIdx) : kInvalidSector;
        }

        void collectTopology(std::vector<VoxelLayerSectorRef>& out) const;

        const CascadeSectorSpace& cascades() const { return m_cascades; }

        uint32_t cascadeMask() const;

        bool isFileBacked() const { return m_file.isOpen(); }

        const std::string& filePath() const { return m_file.path(); }

        void authoredGrid(uint32_t& x, uint32_t& y, uint32_t& z) const {
            x = m_grid[0]; y = m_grid[1]; z = m_grid[2];
        }

        bool covers(int32_t cx, int32_t cy, int32_t cz) const { return m_desc.covers(cx, cy, cz); }

        VoxelLayerStats stats() const;

        size_t hostBytes() const { return m_pool.totalBytes(); }

    private:
        bool bringUp(CudaManager* cuda, const VoxelLayerDesc& desc,
                     uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                     const BitstreamArenaConfig& poolConfig,
                     const VoxelLayerCacheConfig& cacheConfig);

        BitstreamClass storageClass() const {
            return m_file.isOpen() ? BitstreamClass::Warm : BitstreamClass::Voxelized;
        }

        CudaManager* m_cuda = nullptr;

        VoxelLayerDesc m_desc;

        uint32_t m_grid[3] = { 0, 0, 0 };

        VoxelLayerFile m_file;

        std::vector<uint8_t> m_faultBytes;

        mutable VoxelLayerStats m_counters;

        BitstreamArena m_pool;

        CascadeSectorSpace   m_cascades;
        SectorSpace          m_space;
        SectorBitstreamStore m_store;

        VoxelLayerCache m_cache;
    };

    class VoxelLayerRegistry {
    public:
        VoxelLayer* add(std::unique_ptr<VoxelLayer> layer);

        bool remove(uint64_t uuid);

        void clear() { m_layers.clear(); }

        VoxelLayer* find(uint64_t uuid);
        const VoxelLayer* find(uint64_t uuid) const;

        const std::vector<std::unique_ptr<VoxelLayer>>& layers() const { return m_layers; }

        bool empty() const { return m_layers.empty(); }
        size_t size() const { return m_layers.size(); }

        bool anyCovers(int32_t cx, int32_t cy, int32_t cz) const;

        size_t hostBytes() const;

    private:
        void sortByOrder();

        std::vector<std::unique_ptr<VoxelLayer>> m_layers;
    };

}
