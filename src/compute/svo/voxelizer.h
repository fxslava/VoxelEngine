#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizeContracts.h"
#include <cuda.h>
#include <functional>
#include <cstdint>

namespace compute::svo {

struct VoxelizeOptions {
    float    worldMinX, worldMinY, worldMinZ;
    float    worldMaxX, worldMaxY, worldMaxZ;
    uint32_t heightmapWidth = 1024;          // размер текстуры высотной карты (NEW)
    uint32_t heightmapHeight = 1024;         // размер текстуры высотной карты (NEW)
};

// Фабрика-вокселизатор: строит SVO-страницы из карты высот.
//
// Порядок работы:
//   1. Аналитические ядра (analyze_mark → analyze_expand_diagonal → analyze_compact)
//      определяют список активных чанков с учётом diagonal gap prevention.
//   2. CPU читает chunkCount, выделяет PageHandle через SvoManager.
//   3. Динамически строится CUgraph: N нод вокселизации (параллельно) + EmptyBarrier.
//   4. Graph запускается, синхронизируется, callback вызывается из worker thread.
class Voxelizer {
public:
    bool initialize(CudaManager* cuda, SvoManager* svo, uint32_t maxChunks);
    void destroy();

    // Асинхронный запуск — std::thread().detach(), как в AssetManager.
    // onComplete вызывается из worker thread после cuStreamSynchronize.
    void voxelizeHeightmap(
        CUtexObject                   heightmapTex,
        const VoxelizeOptions&        opts,
        std::function<void()>         onComplete = nullptr
    );

private:
    void voxelizeHeightmapSync(
        CUtexObject            tex,
        VoxelizeOptions        opts,
        std::function<void()>  onComplete
    );

    void buildAndLaunchGraph(
        const std::vector<VoxelizeChunkParams>& chunks,
        CUtexObject                              tex
    );

    CudaManager* m_cuda = nullptr;
    SvoManager*  m_svo  = nullptr;
    CUmodule     m_module = nullptr;        // voxelize.ptx
    CUmodule     m_minmaxModule = nullptr;  // minmax.ptx
    CUmodule     m_pyramidModule = nullptr; // pyramid.ptx

    CUfunction m_analyzeMarkKernel    = nullptr;
    CUfunction m_analyzeExpandKernel  = nullptr;
    CUfunction m_analyzeCompactKernel = nullptr;
    CUfunction m_voxelizeKernel       = nullptr;

    // Scratch-буферы (выделяются один раз в initialize)
    CUdeviceptr m_isActiveBuf    = 0; // uint8_t[maxChunks], pad до 4-байтовой границы
    CUdeviceptr m_chunkCountBuf  = 0; // uint32_t
    CUdeviceptr m_chunkListBuf   = 0; // VoxelizeChunkParams[maxChunks]

    uint32_t    m_maxChunks      = 0;
};

} // namespace compute::svo
