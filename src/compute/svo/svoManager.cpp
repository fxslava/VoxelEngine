#include "compute/svo/svoManager.h"
#include "compute/svo/meshBuilder.h"
#include <iostream>

namespace compute::svo {

    SvoManager::SvoManager() = default;  // <--- ДОБАВИТЬ ЭТО
	SvoManager::~SvoManager() = default; // <--- ДОБАВИТЬ ЭТО

	bool SvoManager::initialize(CudaManager* /*cuda*/, uint32_t maxPages) {
		m_maxPages = maxPages;
	    m_capacity = (size_t)maxPages * SVO_PAGE_BYTES;

	    CUresult res = cuMemAlloc(&m_pool, m_capacity);
	    if (res != CUDA_SUCCESS) {
	        std::cerr << "[SvoManager] cuMemAlloc failed (" << m_capacity << " bytes)\n";
	        return false;
	    }

	    cuMemsetD8(m_pool, 0, m_capacity);
	    m_head = 0;
	    return true;
	}

	void SvoManager::destroy() {
	    if (m_pool) {
	        cuMemFree(m_pool);
	        m_pool = 0;
	    }
	    m_head = 0;
	    m_pages.clear();
	}

	PageHandle* SvoManager::allocPage(int32_t cx, int32_t cy, int32_t cz) {
	    std::lock_guard<std::mutex> lk(m_mutex);

	    uint64_t key = encodeKey(cx, cy, cz);

	    auto it = m_pages.find(key);
	    if (it != m_pages.end())
	        return &it->second; // страница уже есть

	    if (m_head + SVO_PAGE_BYTES > m_capacity) {
	        std::cerr << "[SvoManager] Out of pool memory at chunk ("
	                  << cx << "," << cy << "," << cz << ")\n";
	        return nullptr;
	    }

	    CUdeviceptr ptr = m_pool + m_head;
	    m_head += SVO_PAGE_BYTES; // 4096 кратно 256 — padding не нужен

	    cuMemsetD8(ptr, 0, SVO_PAGE_BYTES);

	    PageHandle page{};
	    page.gpuData = ptr;
	    page.cx = cx; page.cy = cy; page.cz = cz;
	    page.isDirty = false;

	    auto [ins, ok] = m_pages.emplace(key, page);
	    return &ins->second;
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
	        std::cerr << "[SvoManager] generateMesh called before initializeMeshBuilder\n";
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
