#include "meshBuilder.h"
#include "compute/cuda/cudaAlgorithm.h" // Подключаем наши новые шаблоны
#include <iostream>

static constexpr size_t kVertexSize = 60u;

namespace compute::svo {

bool MeshBuilder::initialize(CudaManager* cuda, uint32_t maxShellVoxels) {
    m_cuda = cuda;
    m_maxShellVoxels = maxShellVoxels;
    
    // В худшем случае один воксель генерирует 5 треугольников = 15 вершин
    m_maxVertices = maxShellVoxels * 15; 

    // Загружаем и кэшируем PTX модули через CudaManager (никаких ручных cuModuleLoad!)
    m_cuda->warmupCache({
        "shaders/mc.ptx|mc_shell_count_kernel",
        "shaders/mc.ptx|mc_shell_generate_kernel"
    });

    // Аллокация промежуточных буферов
    CUDA_CHECK(cuMemAlloc(&m_dVertexCounts,   maxShellVoxels * sizeof(uint32_t)));
    CUDA_CHECK(cuMemAlloc(&m_dVertexOffsets,  maxShellVoxels * sizeof(uint32_t)));
    CUDA_CHECK(cuMemAlloc(&m_dCubTempStorage, 2 * 1024 * 1024)); // 2 MB для CUB

    // Аллокация финальных буферов меша
    CUDA_CHECK(cuMemAlloc(&m_gpuVertices, m_maxVertices * kVertexSize));
	CUDA_CHECK(cuMemAlloc(&m_gpuIndices,  m_maxVertices * sizeof(uint32_t)));

    return true;
}

void MeshBuilder::destroy() {
    if (m_gpuVertices)     cuMemFree(m_gpuVertices);
    if (m_gpuIndices)      cuMemFree(m_gpuIndices);
    if (m_dVertexCounts)   cuMemFree(m_dVertexCounts);
    if (m_dVertexOffsets)  cuMemFree(m_dVertexOffsets);
    if (m_dCubTempStorage) cuMemFree(m_dCubTempStorage);
}

bool MeshBuilder::generateMesh(render::VoxelRenderManager* renderManager, svo::SvoManager* svo, uint32_t lod) {
    if (!renderManager->isDataReady()) return false;

    CUstream stream = m_cuda->getAsyncStream();

    CUdeviceptr shellInstances    = renderManager->getShellInstanceBuf(lod);
    CUdeviceptr shellIndirectArgs = renderManager->getShellIndirectArgs(lod);

    // 1. Читаем InstanceCount используя структуру контракта
    uint32_t shellCount = 0;
    size_t countOffset = offsetof(McDrawIndirectArgs, InstanceCount);
    
    cuMemcpyDtoHAsync(&shellCount, shellIndirectArgs + countOffset, sizeof(uint32_t), stream);
    cuStreamSynchronize(stream); 

    if (shellCount == 0) return false;
    if (shellCount > m_maxShellVoxels) shellCount = m_maxShellVoxels;

    // Конфигурация SVO
    uint32_t gridX = svo->getGridX();
    uint32_t gridY = svo->getGridY();
    uint32_t gridZ = svo->getGridZ();
    int lodDim = svo::SVO_LOD_DIM[lod];
    
    CUdeviceptr pageTable = svo->getPageTable();
    CUdeviceptr lodPool = svo->getVoxelPool(lod);

    auto worldConfig = svo->getWorldConfig();
    float voxelSize = worldConfig.getVoxelSizeX() * (float)(1 << lod);
    float originX = worldConfig.worldMin.x;
    float originY = worldConfig.worldMin.y;
    float originZ = worldConfig.worldMin.z;

    uint32_t blockSize = 256;
    uint32_t gridDimX = (shellCount + blockSize - 1) / blockSize;

    // ==========================================================
    // ПАСС 1: Подсчет вершин (Count Kernel)
    // ==========================================================
    // Вызываем ядро напрямую по его KernelID
    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_shell_count_kernel",
        gridDimX, 1, 1,  blockSize, 1, 1,  stream,
        shellInstances, shellCount,
        pageTable, lodPool,
        gridX, gridY, gridZ, lodDim,
        m_dVertexCounts
    );

    // ==========================================================
    // ПАСС 2: Exclusive Prefix Scan
    // ==========================================================
    // Используем типобезопасный вызов с концептами (Mode::Numeric по умолчанию)
    compute::algo::exclusiveScan(
        m_cuda, stream, 
        m_dVertexCounts, m_dVertexOffsets, shellCount, 
        m_dCubTempStorage
    );

    // Читаем последнее смещение и последний каунт, чтобы узнать общее число вершин
    uint32_t lastOffset = 0, lastCount = 0;
    cuMemcpyDtoHAsync(&lastOffset, m_dVertexOffsets + (shellCount - 1) * sizeof(uint32_t), sizeof(uint32_t), stream);
    cuMemcpyDtoHAsync(&lastCount,  m_dVertexCounts  + (shellCount - 1) * sizeof(uint32_t), sizeof(uint32_t), stream);
    cuStreamSynchronize(stream);

    uint32_t totalVertices = lastOffset + lastCount;
	if (totalVertices == 0 || totalVertices > m_maxVertices) {
	    LOG_WARN("Слишком плотная геометрия! Превышен лимит вершин.");
	    return false; // Отменяем генерацию, спасая контекст от падения
	}

    // ==========================================================
    // ПАСС 3: Генерация меша (Generate Kernel)
    // ==========================================================
    m_cuda->launchKernel(
        "shaders/mc.ptx|mc_shell_generate_kernel",
        gridDimX, 1, 1,  blockSize, 1, 1,  stream,
        shellInstances, shellCount,
        m_dVertexOffsets,
        pageTable, lodPool,
        gridX, gridY, gridZ, lodDim,
        originX, originY, originZ, voxelSize,
        m_gpuVertices, m_gpuIndices
    );

    // Сохраняем результаты
    m_lastResult.vertices    = m_gpuVertices;
    m_lastResult.indices     = m_gpuIndices;
    m_lastResult.vertexCount = totalVertices;
    m_lastResult.indexCount  = totalVertices; // Без дедупликации совпадает
    m_lastResult.shellCount  = shellCount;

    return true;
}

} // namespace compute::svo