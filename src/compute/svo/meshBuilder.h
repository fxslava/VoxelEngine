#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/mcContracts.h"
#include "compute/graph/nodes/MarchingCubesNode.h"
#include <cuda.h>
#include <vector>
#include <memory>

namespace compute::svo {

// ---------------------------------------------------------------------------
// MeshBuilder — оркестратор Marching Cubes pipeline.
//
// Жизненный цикл:
//   initialize()       — выделяет GPU-буферы, загружает PTX
//   generateMesh()     — полный pipeline: count → prefix sum → static graph → launch
//   relaunch()         — повторный запуск сохранённого CUgraphExec без перестройки
//   destroy()          — освобождает ресурсы
//
// Pipeline generateMesh():
//   1. Для каждого dirty-чанка — cuLaunchKernel(mc_count_kernel) на stream
//      (все запуски в одном stream без sync между ними)
//   2. cuStreamSynchronize → cuMemcpyDtoH → CPU читает McChunkCount[N]
//   3. CPU exclusive prefix scan → vertexOffsets[], indexOffsets[]
//   4. Заполняем McChunkParams[i].vertexOffset / indexOffset
//   5. cuMemcpyHtoD → m_gpuMcParams
//   6. cuMemsetD32(m_gpuChunkCounters, 0, N) — обнуляем per-chunk atomicAdd счётчики
//   7. Строим статический CUgraph: N нод mc_generate_kernel + EmptyBarrier
//   8. cuGraphInstantiate → cuGraphLaunch → cuStreamSynchronize
//   9. Сохраняем CUgraphExec в m_execGraph для последующего relaunch()
// ---------------------------------------------------------------------------
class MeshBuilder {
public:
    // maxChunks          — максимальное число dirty-чанков за один вызов
    // maxVertsPerChunk   — max вершин на чанк (31³ кубов × 5 треуг × 3 верт = 148935)
    // maxIndicesPerChunk — обычно == maxVertsPerChunk (один индекс на вершину)
    bool initialize(
        CudaManager* cuda,
        uint32_t     maxChunks          = 256,
        uint32_t     maxVertsPerChunk   = 98304,  // ≈ 66% от теоретического максимума
        uint32_t     maxIndicesPerChunk = 98304
    );
    void destroy();

    // Полный pipeline. dirtyPages должен содержать указатели на PageHandle
    // из SvoManager (gpuData должен быть заполнен вокселизатором).
    // voxelSize — размер одного вокселя в мировых единицах (одинаков по всем осям).
    // После успешного завершения getMeshResult() возвращает актуальные буферы.
    // Возвращает false при GPU OOM, пустом списке или ошибке ядра.
    bool generateMesh(const std::vector<PageHandle*>& dirtyPages, float voxelSize);

    // Повторный запуск сохранённого execGraph — без перестройки топологии.
    // Используется для периодической регенерации меша из тех же вокселей.
    // Нет-оп если граф ещё не построен.
    void relaunch();

    const MeshResult& getMeshResult() const { return m_lastResult; }

private:
    // Фаза 1: count-проход, все N launch'ей в один stream без промежуточного sync.
    bool runCountPass(const std::vector<McChunkParams>& cpuParams, uint32_t chunkCount);

    // Фаза 2: CPU exclusive prefix scan над m_cpuCounts.
    void prefixScan(uint32_t chunkCount, uint32_t& totalVerts, uint32_t& totalIndices);

    // Фаза 3: построение и запуск статического CUgraph.
    bool buildAndLaunchGraph(
        const std::vector<McChunkParams>& params,
        uint32_t                          chunkCount,
        uint32_t                          totalVerts,
        uint32_t                          totalIndices
    );

    // Уничтожение текущего execGraph/graph (вызывается перед перестройкой).
    void destroyGraph();

    CudaManager* m_cuda    = nullptr;
    CUmodule     m_module  = nullptr;
    CUfunction   m_countKernel    = nullptr;
    CUfunction   m_generateKernel = nullptr;

    // --- Scratch GPU-буферы (выделяются в initialize, переиспользуются) ---
    CUdeviceptr  m_gpuCounts         = 0; // McChunkCount[maxChunks]
    CUdeviceptr  m_gpuMcParams       = 0; // McChunkParams[maxChunks]
    CUdeviceptr  m_gpuChunkCounters  = 0; // uint32_t[maxChunks] — per-chunk atomicAdd

    // --- Output GPU-буферы (bump-allocated в initialize) ---
    CUdeviceptr  m_gpuVertices = 0; // renderer::vertex[maxChunks * maxVertsPerChunk]
    CUdeviceptr  m_gpuIndices  = 0; // uint32_t[maxChunks * maxIndicesPerChunk]

    uint32_t m_maxChunks          = 0;
    uint32_t m_maxVertsPerChunk   = 0;
    uint32_t m_maxIndicesPerChunk = 0;

    // --- CPU-side буферы результата count-pass и prefix scan ---
    std::vector<McChunkCount> m_cpuCounts;
    std::vector<uint32_t>     m_vertexOffsets; // exclusive prefix sum вершин
    std::vector<uint32_t>     m_indexOffsets;

    // --- Статический граф (живёт между вызовами generateMesh) ---
    CUgraph     m_graph     = nullptr;
    CUgraphExec m_execGraph = nullptr;

    // Ноды живут пока m_execGraph жив (хранят указатели на GPU-адреса аргументов)
    std::vector<std::unique_ptr<MarchingCubesNode>> m_nodes;

    MeshResult m_lastResult{};
};

} // namespace compute::svo
