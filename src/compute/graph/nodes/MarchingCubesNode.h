#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/svo/mcContracts.h"
#include <cuda.h>
#include <vector>

namespace compute {

// Нода генерации меша одного чанка 32×32×32 через Marching Cubes.
// Используется как standalone-нода в статическом CUgraph из MeshBuilder.
// Паттерн идентичен VoxelizationNode: основной path — buildStandaloneNode(),
// buildGraphNode() возвращает nullptr (нода не для per-frame SimGraph).
class MarchingCubesNode : public iSimNode {
public:
    MarchingCubesNode() : iSimNode("MarchingCubes") {}

    // Инициализация для standalone-использования (не через MeshBuilder).
    // MeshBuilder использует setKernelDirect() для инъекции уже загруженного ядра.
    bool initialize(CudaManager* cuda) override {
        CUmodule mod = cuda->loadFatbin("shaders/mc.ptx");
        if (!mod) return false;
        kernel = cuda->getKernel(mod, "mc_generate_kernel");
        return kernel != nullptr;
    }

    // Инъекция указателя на GPU-элемент массива McChunkParams[N].
    // MeshBuilder вызывает после cuMemcpyHtoD всего массива.
    void setGpuParamsPtr(CUdeviceptr ptr) { m_gpuParamsPtr = ptr; }

    // Инъекция GPU-буфера per-chunk счётчиков (uint32_t[N], обнулён перед графом).
    void setPerChunkCounters(CUdeviceptr counters) { m_perChunkCounters = counters; }

    // Основной entry point.
    // params — CPU-копия для хранения (не нужна ядру напрямую, оно читает через m_gpuParamsPtr).
    // deps   — зависимости в CUgraph (обычно пусто — все ноды параллельны).
    CUgraphNode buildStandaloneNode(
        CUgraph                         graph,
        const std::vector<CUgraphNode>& deps,
        uint32_t                        chunkIndex
    ) {
        m_chunkIndex = chunkIndex;

        // args: (const McChunkParams*, uint32_t*, uint32_t)
        void* args[] = {
            &m_gpuParamsPtr,      // CUdeviceptr — ядро получает указатель на GPU-элемент
            &m_perChunkCounters,  // CUdeviceptr — uint32_t[N] на GPU
            &m_chunkIndex
        };

        CUDA_KERNEL_NODE_PARAMS nodeParams = {};
        nodeParams.func           = kernel;
        nodeParams.gridDimX       = 4;  // 4×4×4 блока × 8³ потоков = 32768 → покрывает 31³ кубов
        nodeParams.gridDimY       = 4;
        nodeParams.gridDimZ       = 4;
        nodeParams.blockDimX      = 8;
        nodeParams.blockDimY      = 8;
        nodeParams.blockDimZ      = 8;
        nodeParams.sharedMemBytes = 0;
        nodeParams.kernelParams   = args;
        nodeParams.extra          = nullptr;

        CUgraphNode node = nullptr;
        cuGraphAddKernelNode(&node, graph, deps.data(), deps.size(), &nodeParams);
        m_graphNode = node;
        return node;
    }

    // --- iSimNode interface (не используется в MC-пути) ---
    CUgraphNode buildGraphNode(
        CUgraph, const std::vector<CUgraphNode>&,
        const SimDataBundle&, float) override { return nullptr; }

    void updateRuntimeParams(CUgraphExec, const SimDataBundle&, float) override {}

private:
    CUdeviceptr m_gpuParamsPtr      = 0; // указатель на McChunkParams[i] в GPU-буфере
    CUdeviceptr m_perChunkCounters  = 0; // uint32_t[N] per-chunk atomicAdd счётчики
    uint32_t    m_chunkIndex        = 0;
};

} // namespace compute
