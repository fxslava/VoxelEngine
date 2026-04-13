#include "compute/svo/svoManager.h"
#include "compute/svo/meshBuilder.h"
#include "core/logger.h"

namespace compute::svo {

    SvoManager::SvoManager() = default;
    SvoManager::~SvoManager() = default;

    bool SvoManager::initialize(CudaManager* cuda, uint32_t maxPages, const SvoWorldConfig& config) {
        m_cuda = cuda;
        m_config = config;
        m_maxPages = maxPages;
        m_capacity = (size_t)maxPages * SVO_PAGE_BYTES;
        m_gridX = config.gridX; m_gridY = config.gridY; m_gridZ = config.gridZ;
        m_tableSizeBytes = (size_t)m_gridX * m_gridY * m_gridZ * sizeof(uint32_t);

        // Прогреваем ядро для инкрементальных обновлений
        m_cuda->warmupCache({ "shaders/svo.ptx|update_page_table_kernel" });

        // 1. Пул вокселей
        CUDA_CHECK(cuMemAlloc(&m_pool, m_capacity));
        CUDA_CHECK(cuMemsetD8(m_pool, 0, m_capacity));

        // 2. Таблица страниц (GPU)
        CUDA_CHECK(cuMemAlloc(&m_devicePageTable, m_tableSizeBytes));
        CUDA_CHECK(cuMemsetD32(m_devicePageTable, 0xFFFFFFFF, m_tableSizeBytes / sizeof(uint32_t)));

        // 3. Таблица страниц (CPU Shadow Copy в Pinned Memory)
        CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_hostPageTable), m_tableSizeBytes));
        std::fill_n(m_hostPageTable, m_gridX * m_gridY * m_gridZ, 0xFFFFFFFF);

        // 4. Очередь команд (GPU)
        CUDA_CHECK(cuMemAlloc(&m_deviceUpdateQueue, m_maxUpdates * sizeof(PageUpdateCmd)));
        m_updateQueue.reserve(m_maxUpdates);

        m_head = 0;
        LOG_INFO("[SvoManager] Initialized with Grid {}x{}x{} (Table Size: {:.2f} MB)", 
                 m_gridX, m_gridY, m_gridZ, m_tableSizeBytes / (1024.0 * 1024.0));
        return true;
    }

    void SvoManager::destroy() {
        if (m_pool)              { cuMemFree(m_pool);              m_pool = 0; }
        if (m_devicePageTable)   { cuMemFree(m_devicePageTable);   m_devicePageTable = 0; }
        if (m_hostPageTable)     { cuMemFreeHost(m_hostPageTable); m_hostPageTable = nullptr; }
        if (m_deviceUpdateQueue) { cuMemFree(m_deviceUpdateQueue); m_deviceUpdateQueue = 0; }
        m_head = 0;
        m_pages.clear();
    }

    PageHandle* SvoManager::allocPage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);

        uint64_t key = encodeKey(cx, cy, cz);

        auto it = m_pages.find(key);
        if (it != m_pages.end())
            return &it->second;

        if (m_head + SVO_PAGE_BYTES > m_capacity) {
            LOG_ERROR("[SvoManager] Out of pool memory at chunk ({}, {}, {})", cx, cy, cz);
            return nullptr;
        }

        uint32_t pageIndex = static_cast<uint32_t>(m_head / SVO_PAGE_BYTES);
        CUdeviceptr ptr = m_pool + m_head;
        m_head += SVO_PAGE_BYTES;

        cuMemsetD8Async(ptr, 0, SVO_PAGE_BYTES, m_cuda->getAsyncStream()); // Чуть оптимизировали

        PageHandle page{};
        page.gpuData = ptr;
        page.cx = cx; page.cy = cy; page.cz = cz;
        page.isDirty = false;

        auto [ins, ok] = m_pages.emplace(key, page);

        // --- Гибридное обновление ---
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            
            // 1. Всегда обновляем Shadow Copy на CPU
            m_hostPageTable[macroIdx] = pageIndex;

            // 2. Добавляем в очередь для точечного апдейта (если не уперлись в лимит)
            if (m_updateQueue.size() < m_maxUpdates) {
                m_updateQueue.push_back({ macroIdx, pageIndex });
            }
        }

        return &ins->second;
    }

    void SvoManager::flushTableToGPU(CUstream stream) {
        std::lock_guard<std::mutex> lk(m_mutex);
        if (m_tableSizeBytes == 0) return;

        // Копируем весь 3D-массив за одну DMA-транзакцию
        CUDA_CHECK(cuMemcpyHtoDAsync(m_devicePageTable, m_hostPageTable, m_tableSizeBytes, stream));
        
        // Поскольку таблица полностью синхронизирована, инкрементальные команды больше не нужны
        m_updateQueue.clear(); 
    }

    void SvoManager::flushUpdatesToGPU(CUstream stream) {
        std::lock_guard<std::mutex> lk(m_mutex);
        uint32_t count = static_cast<uint32_t>(m_updateQueue.size());
        
        if (count == 0) return;

        // Копируем только микро-очередь
        size_t bytes = count * sizeof(PageUpdateCmd);
        CUDA_CHECK(cuMemcpyHtoDAsync(m_deviceUpdateQueue, m_updateQueue.data(), bytes, stream));

        // Запускаем микро-ядро для точечного обновления
        uint32_t gridX = (count + 255) / 256;
        m_cuda->launchKernel(
            "shaders/svo.ptx|update_page_table_kernel",
            gridX, 1, 1,  256, 1, 1,  stream,
            m_devicePageTable, m_deviceUpdateQueue, count
        );

        m_updateQueue.clear();
    }

	PageHandle* SvoManager::getPage(int32_t cx, int32_t cy, int32_t cz) {
	    std::lock_guard<std::mutex> lk(m_mutex);
	    auto it = m_pages.find(encodeKey(cx, cy, cz));
	    return (it != m_pages.end()) ? &it->second : nullptr;
	}

	bool SvoManager::pageExists(int32_t cx, int32_t cy, int32_t cz) const {
	    std::lock_guard<std::mutex> lk(m_mutex);
	    return m_pages.count(encodeKey(cx, cy, cz)) != 0;
	}

    uint32_t SvoManager::pageCount() const {
	    std::lock_guard<std::mutex> lk(m_mutex);
	    return static_cast<uint32_t>(m_pages.size());
	}

    void SvoManager::markPageSolid(int32_t cx, int32_t cy, int32_t cz) const {
	    if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
	        uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
	        m_hostPageTable[macroIdx] = SVO_PAGE_SOLID;
	    }
	}

	void SvoManager::markPageFallback(int32_t cx, int32_t cy, int32_t cz) const {
	    if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
	        uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
	        m_hostPageTable[macroIdx] = SVO_PAGE_FALLBACK;
	    }
	}


	// ---------------------------------------------------------------------------
	// Marching Cubes pipeline
	// ---------------------------------------------------------------------------

	bool SvoManager::initializeMeshBuilder(
	    CudaManager* cuda,
	    uint32_t     maxChunks,
	    uint32_t     maxVertsPerChunk,
	    uint32_t     maxIndicesPerChunk)
	{
	    m_meshBuilder = std::make_unique<MeshBuilder>();
	    return m_meshBuilder->initialize(cuda, maxChunks, maxVertsPerChunk, maxIndicesPerChunk);
	}

	bool SvoManager::generateMesh(float voxelSize) {
	    if (!m_meshBuilder) {
            LOG_ERROR("[SvoManager] generateMesh called before initializeMeshBuilder\n");
	        return false;
	    }

	    // Собираем dirty-страницы под локом
	    std::vector<PageHandle*> dirtyPages;
	    {
	        std::lock_guard<std::mutex> lk(m_mutex);
	        dirtyPages.reserve(m_pages.size());
	        for (auto& [key, page] : m_pages)
	            if (page.isDirty) dirtyPages.push_back(&page);
	    }

	    if (dirtyPages.empty()) return false;

	    bool ok = m_meshBuilder->generateMesh(dirtyPages, voxelSize);

	    if (ok) {
	        // Сбрасываем dirty-флаги
	        std::lock_guard<std::mutex> lk(m_mutex);
	        for (PageHandle* p : dirtyPages)
	            p->isDirty = false;
	        m_lastMeshResult = m_meshBuilder->getMeshResult();
	    }

	    return ok;
	}

	void SvoManager::relaunched() {
	    if (m_meshBuilder) m_meshBuilder->relaunch();
	}

} // namespace compute::svo
