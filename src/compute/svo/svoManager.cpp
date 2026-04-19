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
        m_nextFreePageIndex = 0; // Начинаем с нулевого индекса
        m_gridX = config.gridX; m_gridY = config.gridY; m_gridZ = config.gridZ;
        m_tableSizeBytes = (size_t)m_gridX * m_gridY * m_gridZ * sizeof(uint32_t);

        m_cuda->warmupCache({ "shaders/svo.ptx|update_page_table_kernel" });

        // 1. Выделяем пулы вокселей для каждого LOD уровня
        for (uint32_t i = 0; i < SVO_MAX_LODS; ++i) {
            m_lodCapacities[i] = (size_t)m_maxPages * getLodPageBytes(i);
            CUDA_CHECK(cuMemAlloc(&m_lodPools[i], m_lodCapacities[i]));
            CUDA_CHECK(cuMemsetD8(m_lodPools[i], 0, m_lodCapacities[i]));
        }

        // 2. Таблица страниц (ОДНА ДЛЯ ВСЕХ LOD)
        CUDA_CHECK(cuMemAlloc(&m_devicePageTable, m_tableSizeBytes));
        CUDA_CHECK(cuMemsetD32(m_devicePageTable, 0xFFFFFFFF, m_tableSizeBytes / sizeof(uint32_t)));

        // 3. Таблица страниц (CPU Shadow Copy)
        CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_hostPageTable), m_tableSizeBytes));
        std::fill_n(m_hostPageTable, m_gridX * m_gridY * m_gridZ, 0xFFFFFFFF);

        // 4. Очередь команд
        CUDA_CHECK(cuMemAlloc(&m_deviceUpdateQueue, m_maxUpdates * sizeof(PageUpdateCmd)));
        m_updateQueue.reserve(m_maxUpdates);

        LOG_INFO("[SvoManager] Initialized with Grid {}x{}x{} (Table Size: {:.2f} MB)", 
                 m_gridX, m_gridY, m_gridZ, m_tableSizeBytes / (1024.0 * 1024.0));
        return true;
    }

    void SvoManager::destroy() {
        for (uint32_t i = 0; i < SVO_MAX_LODS; ++i) {
            if (m_lodPools[i]) { cuMemFree(m_lodPools[i]); m_lodPools[i] = 0; }
        }
        if (m_devicePageTable)   { cuMemFree(m_devicePageTable);   m_devicePageTable = 0; }
        if (m_hostPageTable)     { cuMemFreeHost(m_hostPageTable); m_hostPageTable = nullptr; }
        if (m_deviceUpdateQueue) { cuMemFree(m_deviceUpdateQueue); m_deviceUpdateQueue = 0; }
        
        m_nextFreePageIndex = 0;
        m_pages.clear();
    }

    PageHandle* SvoManager::allocPage(int32_t cx, int32_t cy, int32_t cz) {
        std::lock_guard<std::mutex> lk(m_mutex);

        uint64_t key = encodeKey(cx, cy, cz);

        auto it = m_pages.find(key);
        if (it != m_pages.end())
            return &it->second;

        // Проверяем, есть ли свободные страницы
        if (m_nextFreePageIndex >= m_maxPages) {
            LOG_ERROR("[SvoManager] Out of pool memory at chunk ({}, {}, {})", cx, cy, cz);
            return nullptr;
        }

        uint32_t pageIndex = m_nextFreePageIndex++;

        // Асинхронно очищаем память для этой страницы во ВСЕХ пулах лодов
        for (uint32_t i = 0; i < SVO_MAX_LODS; ++i) {
            CUdeviceptr ptr = m_lodPools[i] + (size_t)pageIndex * getLodPageBytes(i);
            cuMemsetD8Async(ptr, 0, getLodPageBytes(i), m_cuda->getAsyncStream());
        }

        PageHandle page{};
        page.pageIndex = pageIndex; // Сохраняем только индекс
        page.cx = cx; page.cy = cy; page.cz = cz;
        page.isDirty = false;

        auto [ins, ok] = m_pages.emplace(key, page);

        // --- Гибридное обновление ---
        if (cx >= 0 && cx < (int)m_gridX && cy >= 0 && cy < (int)m_gridY && cz >= 0 && cz < (int)m_gridZ) {
            uint32_t macroIdx = (cy * m_gridX * m_gridZ) + (cz * m_gridX) + cx;
            
            m_hostPageTable[macroIdx] = pageIndex;

            if (m_updateQueue.size() < m_maxUpdates) {
                m_updateQueue.push_back({ macroIdx, pageIndex });
            }
        }

        return &ins->second;
    }

    void SvoManager::flushTableToGPU(CUstream stream) {
        std::lock_guard<std::mutex> lk(m_mutex);
        if (m_tableSizeBytes == 0) return;
        CUDA_CHECK(cuMemcpyHtoDAsync(m_devicePageTable, m_hostPageTable, m_tableSizeBytes, stream));
        m_updateQueue.clear(); 
    }

    void SvoManager::flushUpdatesToGPU(CUstream stream) {
        std::lock_guard<std::mutex> lk(m_mutex);
        uint32_t count = static_cast<uint32_t>(m_updateQueue.size());
        
        if (count == 0) return;

        size_t bytes = count * sizeof(PageUpdateCmd);
        CUDA_CHECK(cuMemcpyHtoDAsync(m_deviceUpdateQueue, m_updateQueue.data(), bytes, stream));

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

    // ===========================================================================
    // Global Terrain Canvas (Fallback System)
    // ===========================================================================

    void SvoManager::setGlobalFallback(CUtexObject texObject, CUsurfObject surfObject, uint32_t srvIdx, float heightScale) {
    std::lock_guard<std::mutex> lk(m_mutex);
    
    // Если старая поверхность была создана нами, её стоит очистить (но в нашем случае за это отвечает Сцена)
    m_globalTexture = texObject;
    m_globalSurface = surfObject;
    m_globalSrvIdx = srvIdx;
    m_globalHeightScale = heightScale;
    
    LOG_INFO("[SvoManager] Global terrain resources mapped (SRV: {}, Scale: {}, Surface: {})", 
             srvIdx, heightScale, (void*)surfObject);
}

    bool SvoManager::initGlobalCanvas(renderer::renderTargetManager* rtManager, uint32_t resolution) {
        // Задел на будущее:
        // 1. Создаем DX12 текстуру через rtManager (формат R32_FLOAT, флаг UAV)
        // 2. Импортируем её через m_cuda->importDx12Surface(...)
        // 3. Сохраняем m_globalSurface, m_globalTexture и m_globalSrvIdx
        
        LOG_WARN("[SvoManager] initGlobalCanvas is not fully implemented yet.");
        return false;
    }

    void SvoManager::bakeHeightmap(CUtexObject localHeightmap, const DirectX::XMFLOAT3& localMin, const DirectX::XMFLOAT3& localMax, CUstream stream) {
        if (!m_globalSurface) {
            LOG_ERROR("[SvoManager] Cannot bake heightmap: Global Canvas Surface is not initialized!");
            return;
        }

        // В будущем разрешение будет браться из свойств m_globalHeightmap
        uint32_t canvasRes = 8192; 
        
        uint32_t blockX = 16;
        uint32_t blockY = 16;
        uint32_t gridX = (canvasRes + blockX - 1) / blockX;
        uint32_t gridY = (canvasRes + blockY - 1) / blockY;

        m_cuda->launchKernel(
            "shaders/svo.ptx|bake_local_to_global_kernel",
            gridX, gridY, 1,  blockX, blockY, 1,  stream,
            m_globalSurface, 
            localHeightmap,
            m_config.getSizeX(), m_config.getSizeZ(), // globalWorldSizeX, globalWorldSizeZ
            localMin.x, localMin.z,                   // localMinX, localMinZ
            localMax.x, localMax.z,                   // localMaxX, localMaxZ
            canvasRes
        );

        LOG_INFO("[SvoManager] Dispatched heightmap bake to Global Canvas.");
    }

} // namespace compute::svo