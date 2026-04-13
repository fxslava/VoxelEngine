#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/mcContracts.h"
#include <cuda.h>
#include <cstdint>
#include <DirectXMath.h>
#include <unordered_map>
#include <mutex>
#include <vector>
#include <memory>

namespace compute::svo {

    class MeshBuilder;

    static constexpr uint32_t SVO_PAGE_EMPTY    = 0xFFFFFFFF; // Воздух
    static constexpr uint32_t SVO_PAGE_SOLID    = 0xFFFFFFFE; // Монолит
    static constexpr uint32_t SVO_PAGE_FALLBACK = 0xFFFFFFFD; // Фолбак на карту высот

    // --- Настройки LOD ---
    static constexpr uint32_t SVO_MAX_LODS = 3;
    static constexpr uint32_t SVO_LOD_DIM[SVO_MAX_LODS] = { 32, 16, 8 };
    
    // Вспомогательная функция для получения размера страницы в байтах (вокселях) для конкретного лода
    inline constexpr uint32_t getLodPageBytes(uint32_t lod) {
        return SVO_LOD_DIM[lod] * SVO_LOD_DIM[lod] * SVO_LOD_DIM[lod];
    }

    // Сохраняем константы для обратной совместимости (указывают на LOD 0)
    static constexpr uint32_t SVO_PAGE_DIM    = SVO_LOD_DIM[0];
    static constexpr uint32_t SVO_PAGE_VOXELS = getLodPageBytes(0); 
    static constexpr uint32_t SVO_PAGE_BYTES  = getLodPageBytes(0); 

    struct SvoWorldConfig {
        DirectX::XMFLOAT3 worldMin;
        DirectX::XMFLOAT3 worldMax;
        uint32_t gridX;
        uint32_t gridY;
        uint32_t gridZ;

        float getSizeX() const { return worldMax.x - worldMin.x; }
        float getSizeY() const { return worldMax.y - worldMin.y; }
        float getSizeZ() const { return worldMax.z - worldMin.z; }
        
        float getVoxelSizeX() const { return getSizeX() / (gridX * SVO_PAGE_DIM); }
        float getVoxelSizeY() const { return getSizeY() / (gridY * SVO_PAGE_DIM); }
        float getVoxelSizeZ() const { return getSizeZ() / (gridZ * SVO_PAGE_DIM); }
    };

    struct PageUpdateCmd {
        uint32_t macroIdx;
        uint32_t pageIndex;
    };

    struct PageHandle {
        uint32_t    pageIndex = 0; // Теперь храним индекс, так как он общий для всех пулов!
        int32_t     cx = 0, cy = 0, cz = 0;
        bool        isDirty = false;
    };

    class SvoManager {
    private:
        CudaManager* m_cuda    = nullptr;
        
        // --- Параллельные пулы для разных уровней детализации ---
        CUdeviceptr  m_lodPools[SVO_MAX_LODS] = { 0 };
        size_t       m_lodCapacities[SVO_MAX_LODS] = { 0 };
        
        uint32_t     m_nextFreePageIndex = 0; // Заменили m_head, теперь считаем страницами
        uint32_t     m_maxPages = 128 * 128;

        // --- Indirection Table ---
        uint32_t* m_hostPageTable   = nullptr; 
        CUdeviceptr m_devicePageTable = 0;       
        uint32_t    m_gridX = 0, m_gridY = 0, m_gridZ = 0;
        size_t      m_tableSizeBytes  = 0;

        std::vector<PageUpdateCmd> m_updateQueue;
        CUdeviceptr m_deviceUpdateQueue = 0;
        uint32_t    m_maxUpdates = 16384; 

        std::unordered_map<uint64_t, PageHandle> m_pages;
        mutable std::mutex m_mutex;

        static uint64_t encodeKey(int32_t cx, int32_t cy, int32_t cz) {
            return ((uint64_t)(cx & 0x1FFFFF))
                 | ((uint64_t)(cy & 0x1FFFFF) << 21)
                 | ((uint64_t)(cz & 0x1FFFFF) << 42);
        }

    public:
        SvoManager();
        ~SvoManager();

        bool initialize(CudaManager* cuda, uint32_t maxPages, const SvoWorldConfig& config);
        void destroy();

        PageHandle* allocPage(int32_t cx, int32_t cy, int32_t cz);
        PageHandle* getPage(int32_t cx, int32_t cy, int32_t cz);

        void markPageSolid(int32_t cx, int32_t cy, int32_t cz) const;
        void markPageFallback(int32_t cx, int32_t cy, int32_t cz) const;

        void flushTableToGPU(CUstream stream);
        void flushUpdatesToGPU(CUstream stream);

        CUdeviceptr getPageTable() const { return m_devicePageTable; }
        
        // Получить пул для конкретного уровня (по умолчанию LOD 0)
        CUdeviceptr getVoxelPool(uint32_t lod = 0) const { 
            return (lod < SVO_MAX_LODS) ? m_lodPools[lod] : 0; 
        }

        uint32_t getMaxPages() const { return m_maxPages; }
        bool pageExists(int32_t cx, int32_t cy, int32_t cz) const;
        uint32_t pageCount() const;
        const SvoWorldConfig& getWorldConfig() const { return m_config; }

        uint32_t getGridX() const { return m_gridX; }
        uint32_t getGridY() const { return m_gridY; }
        uint32_t getGridZ() const { return m_gridZ; }
        const uint32_t* getHostPageTable() const { return m_hostPageTable; }

        bool initializeMeshBuilder(CudaManager* cuda, uint32_t maxChunks = 256, uint32_t maxVertsPerChunk = 98304, uint32_t maxIndicesPerChunk = 98304);
        bool generateMesh(float voxelSize);
        void relaunched();
        const MeshResult& getMeshResult() const { return m_lastMeshResult; }

    private:
        std::unique_ptr<MeshBuilder> m_meshBuilder;
        MeshResult                   m_lastMeshResult{};
        SvoWorldConfig               m_config;
    };

} // namespace compute::svo