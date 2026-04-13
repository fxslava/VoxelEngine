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

	static constexpr uint32_t SVO_PAGE_DIM    = 32;
	static constexpr uint32_t SVO_PAGE_VOXELS = SVO_PAGE_DIM * SVO_PAGE_DIM * SVO_PAGE_DIM; // 32768
	static constexpr uint32_t SVO_PAGE_BYTES  = SVO_PAGE_VOXELS * sizeof(uint8_t);          // 32768

	struct SvoWorldConfig {
        DirectX::XMFLOAT3 worldMin;
        DirectX::XMFLOAT3 worldMax;
        uint32_t gridX;
        uint32_t gridY;
        uint32_t gridZ;

        // Удобные методы для получения размера
        float getSizeX() const { return worldMax.x - worldMin.x; }
        float getSizeY() const { return worldMax.y - worldMin.y; }
        float getSizeZ() const { return worldMax.z - worldMin.z; }
        
        // Физический размер одного вокселя
        float getVoxelSizeX() const { return getSizeX() / (gridX * SVO_PAGE_DIM); }
        float getVoxelSizeY() const { return getSizeY() / (gridY * SVO_PAGE_DIM); }
        float getVoxelSizeZ() const { return getSizeZ() / (gridZ * SVO_PAGE_DIM); }
    };

    // Команда для точечного обновления таблицы страниц
    struct PageUpdateCmd {
        uint32_t macroIdx;
        uint32_t pageIndex;
    };

	struct PageHandle {
	    CUdeviceptr gpuData = 0;
	    int32_t     cx = 0, cy = 0, cz = 0;
	    bool        isDirty = false;
	};

	class SvoManager {
	private:
        CudaManager* m_cuda    = nullptr;
	    CUdeviceptr  m_pool    = 0;
	    size_t       m_head    = 0;
	    size_t       m_capacity = 0;
		uint32_t     m_maxPages = 128 * 128;

        // --- Indirection Table (Гибридный подход) ---
        uint32_t* m_hostPageTable   = nullptr; // Pinned memory (Shadow copy)
        CUdeviceptr m_devicePageTable = 0;       // GPU memory
        uint32_t    m_gridX = 0, m_gridY = 0, m_gridZ = 0;
        size_t      m_tableSizeBytes  = 0;

        // --- Очередь команд для инкрементальных обновлений ---
        std::vector<PageUpdateCmd> m_updateQueue;
        CUdeviceptr m_deviceUpdateQueue = 0;
        uint32_t    m_maxUpdates = 16384; // Лимит команд за кадр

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

	    // Инициализация пула и таблицы страниц с заданными размерами макро-сетки
	    bool initialize(CudaManager* cuda, uint32_t maxPages, const SvoWorldConfig& config);
	    void destroy();

	    PageHandle* allocPage(int32_t cx, int32_t cy, int32_t cz);
	    PageHandle* getPage(int32_t cx, int32_t cy, int32_t cz);

		void markPageSolid(int32_t cx, int32_t cy, int32_t cz) const;
		void markPageFallback(int32_t cx, int32_t cy, int32_t cz) const;

        // --- Управление памятью GPU ---
        // Быстрое копирование всей таблицы целиком (идеально для первичной генерации мира)
        void flushTableToGPU(CUstream stream);
        
        // Точечное применение очереди изменений (идеально для разрушаемости/стриминга)
        void flushUpdatesToGPU(CUstream stream);

        CUdeviceptr getPageTable() const { return m_devicePageTable; }
        CUdeviceptr getVoxelPool() const { return m_pool; }

		uint32_t getMaxPages() const { return m_maxPages; }
	    bool pageExists(int32_t cx, int32_t cy, int32_t cz) const;
	    uint32_t pageCount() const;
		const SvoWorldConfig& getWorldConfig() const { return m_config; }

		// Геттеры для отладки
        uint32_t getGridX() const { return m_gridX; }
        uint32_t getGridY() const { return m_gridY; }
        uint32_t getGridZ() const { return m_gridZ; }
        const uint32_t* getHostPageTable() const { return m_hostPageTable; }

	    // -----------------------------------------------------------------------
	    // Marching Cubes pipeline (Без изменений)
	    // -----------------------------------------------------------------------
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