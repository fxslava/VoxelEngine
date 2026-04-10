#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/svo/voxelizeContracts.h"
#include <cuda.h>

namespace compute {

// Нода вокселизации одного чанка 32×32×32 из карты высот.
// Реализует iSimNode для совместимости с SimGraph (будущая интеграция
// инкрементальной вокселизации), но основной path — buildStandaloneNode(),
// вызываемый из Voxelizer при построении динамического CUgraph.
class VoxelizationNode : public iSimNode {
public:
    VoxelizationNode() : iSimNode("Voxelization") {}

    bool initialize(CudaManager* cuda) override {
        CUmodule mod = cuda->loadFatbin("shaders/voxelize.ptx");
        if (!mod) return false;
        kernel = cuda->getKernel(mod, "voxelize_chunk_kernel");
        return kernel != nullptr;
    }

    // Основной entry point: добавляет ноду ядра вокселизации в уже созданный CUgraph.
    // params.outDensity должен быть заполнен (PageHandle::gpuData) до вызова.
    CUgraphNode buildStandaloneNode(
        CUgraph                         graph,
        const std::vector<CUgraphNode>& deps,
        const svo::VoxelizeChunkParams& params
    ) {
        // Параметры стабильны в структуре params (передаётся по значению в Voxelizer)
        // Копируем в стабильные члены для хранения указателей
        m_params = params;

        void* args[] = {
            &m_texObj,
            &m_params.worldMinX,
            &m_params.worldMinY, // [ИСПРАВЛЕНО] Добавлен недостающий параметр
            &m_params.worldMinZ,
            &m_params.worldSizeX,
            &m_params.worldSizeZ,
            &m_params.texScaleX,
            &m_params.texScaleZ,
            &m_params.heightmapMaxY,
            &m_params.chunkMinY,
            &m_params.chunkSizeY,
            &m_params.outDensity
        };

        CUDA_KERNEL_NODE_PARAMS nodeParams = {};
        nodeParams.func         = kernel;
        nodeParams.gridDimX     = 1;
        nodeParams.gridDimY     = 1;
        nodeParams.gridDimZ     = 1;
        nodeParams.blockDimX    = 32; // threadIdx.x = X-колонка
        nodeParams.blockDimY    = 32; // threadIdx.y = Z-колонка
        nodeParams.blockDimZ    = 1;
        nodeParams.sharedMemBytes = 0;
        nodeParams.kernelParams = args;
        nodeParams.extra        = nullptr;

        CUgraphNode node = nullptr;
        cuGraphAddKernelNode(&node, graph, deps.data(), deps.size(), &nodeParams);
        m_graphNode = node;
        return node;
    }

    // Устанавливает texture object, который будет использоваться при buildStandaloneNode.
    void setHeightmapTexture(CUtexObject tex) { m_texObj = tex; }

    // --- iSimNode interface (unused in voxelization path) ---

    CUgraphNode buildGraphNode(
        CUgraph graph,
        const std::vector<CUgraphNode>& deps,
        const SimDataBundle& bundle,
        float dt) override
    {
        // Не реализован для per-frame использования
        return nullptr;
    }

    void updateRuntimeParams(CUgraphExec, const SimDataBundle&, float) override {}

private:
    svo::VoxelizeChunkParams m_params{};
    CUtexObject              m_texObj = 0;
};

} // namespace compute