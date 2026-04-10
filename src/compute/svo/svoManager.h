#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/mcContracts.h"
#include <cuda.h>
#include <cstdint>
#include <unordered_map>
#include <mutex>
#include <memory>

namespace compute::svo {

	// Forward declaration — полный include в svoManager.cpp
	class MeshBuilder;

	static constexpr uint32_t SVO_PAGE_DIM   = 32;
	static constexpr uint32_t SVO_PAGE_VOXELS = SVO_PAGE_DIM * SVO_PAGE_DIM * SVO_PAGE_DIM; // 32768
	static constexpr uint32_t SVO_PAGE_BYTES  = SVO_PAGE_VOXELS * sizeof(uint8_t);           // 32768

	// Дескриптор одной SVO-страницы 32×32×32.
	// gpuData указывает на uint8_t[32768] в пуле — плотность (0=пусто, 255=полный воксель).
	// Раскладка: [Y][Z][X] — горизонтальные слои лежат contiguously (оптимально для GPU).
	// Адрес вокселя (x, y, z): gpuData + y * 1024 + z * 32 + x.
	struct PageHandle {
	    CUdeviceptr gpuData = 0;
	    int32_t     cx = 0, cy = 0, cz = 0;
	    bool        isDirty = false;
	};

	// Менеджер разреженных SVO-страниц.
	// Используется bump-аллокатор (как CudaParticlePool) — страницы не освобождаются поштучно.
	// Поддерживает многопоточный доступ через mutex.
	class SvoManager {
	private:
	    CUdeviceptr m_pool     = 0;
	    size_t      m_head     = 0;
	    size_t      m_capacity = 0;
		uint32_t    m_maxPages = 128 * 128;

	    std::unordered_map<uint64_t, PageHandle> m_pages;
	    mutable std::mutex m_mutex;

	    // 21 бит на ось, знаковые координаты маскируются в uint21
	    static uint64_t encodeKey(int32_t cx, int32_t cy, int32_t cz) {
	        return ((uint64_t)(cx & 0x1FFFFF))
	             | ((uint64_t)(cy & 0x1FFFFF) << 21)
	             | ((uint64_t)(cz & 0x1FFFFF) << 42);
	    }

	public:
		SvoManager();  // <--- ДОБАВИТЬ ЭТО
	    ~SvoManager(); // <--- ДОБАВИТЬ ЭТО

	    // Выделяет пул на maxPages страниц и инициализирует все нулями.
	    bool initialize(CudaManager* cuda, uint32_t maxPages);
	    void destroy();

	    // Выделяет новую страницу. Возвращает nullptr если пул переполнен или страница уже есть.
	    PageHandle* allocPage(int32_t cx, int32_t cy, int32_t cz);

	    // Возвращает существующую страницу или nullptr.
	    PageHandle* getPage(int32_t cx, int32_t cy, int32_t cz);

		uint32_t getMaxPages() const { return m_maxPages; }

	    bool pageExists(int32_t cx, int32_t cy, int32_t cz) const;

	    uint32_t pageCount() const {
	        std::lock_guard<std::mutex> lk(m_mutex);
	        return static_cast<uint32_t>(m_pages.size());
	    }

	    // -----------------------------------------------------------------------
	    // Marching Cubes pipeline
	    // -----------------------------------------------------------------------

	    // Инициализирует MeshBuilder. Вызывается один раз после initialize().
	    // maxChunks         — максимум dirty-страниц за один generateMesh()
	    // maxVertsPerChunk  — бюджет вершин на чанк
	    bool initializeMeshBuilder(
	        CudaManager* cuda,
	        uint32_t     maxChunks         = 256,
	        uint32_t     maxVertsPerChunk  = 98304,
	        uint32_t     maxIndicesPerChunk = 98304
	    );

	    // Собирает все dirty-страницы, запускает MC pipeline, сбрасывает isDirty.
	    // voxelSize — мировые единицы на воксель.
	    // Возвращает false если нет dirty-страниц или pipeline завершился с ошибкой.
	    // Предназначен для периодического вызова из update().
	    bool generateMesh(float voxelSize);

	    // Повторный запуск последнего построенного графа генерации меша.
	    // Нет-оп если граф ещё не построен.
	    void relaunched();

	    // Результат последнего generateMesh() — GPU-буферы вершин и индексов.
	    const MeshResult& getMeshResult() const { return m_lastMeshResult; }

	private:
	    std::unique_ptr<MeshBuilder> m_meshBuilder;
	    MeshResult                   m_lastMeshResult{};
	};

} // namespace compute::svo
