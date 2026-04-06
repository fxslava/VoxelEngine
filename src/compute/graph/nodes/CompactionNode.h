#pragma once
#include "compute/graph/iSimNode.h"
#include <cuda.h>

namespace compute {

// Уплотняет живые частицы из front → back через 3-уровневую параллельную
// префиксную сумму (Hillis-Steele) + scatter.
//
// 8 узлов в графе:
//   1. build_alive_mask          (front → aliveMask)
//   2. block_exclusive_scan L0   (aliveMask → prefixSums + blockSumsL0)
//   3. block_exclusive_scan L1   (blockSumsL0 → blockSumsL0, blockSumsL1)
//   4. block_exclusive_scan L2   (blockSumsL1 → blockSumsL1)
//   5. propagate L1              (blockSumsL1 → blockSumsL0)
//   6. propagate L0              (blockSumsL0 → prefixSums)
//   7. write_compacted_count     (prefixSums + aliveMask → *compactedCount)
//   8. scatter_alive             (front → back по prefixSums)
//
// Покрывает до ~1 млрд частиц (1024^3). Для 10M: L0=9766 блоков, L1=10, L2=1.
// Промежуточные буферы (blockSumsL0, blockSumsL1) живут в cubTemp (~80 КБ из 1 МБ).

class CompactionNode : public iSimNode {
private:
    static constexpr uint32_t SCAN_BLOCK_SIZE = 1024;

    CUfunction m_maskKernel      = nullptr;
    CUfunction m_scanKernel      = nullptr;
    CUfunction m_propagateKernel = nullptr;
    CUfunction m_countKernel     = nullptr;
    CUfunction m_scatterKernel   = nullptr;

    // Хэндлы узлов графа
    CUgraphNode m_maskNode    = nullptr;
    CUgraphNode m_scanL0Node  = nullptr;
    CUgraphNode m_scanL1Node  = nullptr;
    CUgraphNode m_scanL2Node  = nullptr;
    CUgraphNode m_propL1Node  = nullptr;
    CUgraphNode m_propL0Node  = nullptr;
    CUgraphNode m_countNode   = nullptr;
    CUgraphNode m_scatterNode = nullptr;

    // Стабильные члены для cuGraphExecKernelNodeSetParams
    CUdeviceptr m_positionsFront  = 0;
    CUdeviceptr m_velocitiesFront = 0;
    CUdeviceptr m_positionsBack   = 0;
    CUdeviceptr m_velocitiesBack  = 0;
    CUdeviceptr m_aliveMask       = 0;
    CUdeviceptr m_prefixSums      = 0;
    CUdeviceptr m_compactedCount  = 0;

    // Промежуточные буферы в cubTemp
    CUdeviceptr m_blockSumsL0    = 0;
    CUdeviceptr m_blockSumsL1    = 0;
    CUdeviceptr m_nullPtr        = 0; // для blockSums=NULL на последнем уровне

    uint32_t m_count        = 0;
    uint32_t m_numBlocksL0  = 0;
    uint32_t m_numBlocksL1  = 0;

    static size_t alignUp(size_t v, size_t a = 256) { return (v + a - 1) & ~(a - 1); }

public:
    CompactionNode() : iSimNode("Compaction") {}

    bool initialize(CudaManager* cuda) override {
        CUmodule mod = cuda->loadFatbin("shaders/compact.ptx");
        if (!mod) return false;
        m_maskKernel      = cuda->getKernel(mod, "build_alive_mask_kernel");
        m_scanKernel      = cuda->getKernel(mod, "block_exclusive_scan_kernel");
        m_propagateKernel = cuda->getKernel(mod, "propagate_block_sums_kernel");
        m_countKernel     = cuda->getKernel(mod, "write_compacted_count_kernel");
        m_scatterKernel   = cuda->getKernel(mod, "scatter_alive_kernel");
        return m_maskKernel && m_scanKernel && m_propagateKernel
            && m_countKernel && m_scatterKernel;
    }

    CUgraphNode buildGraphNode(
        CUgraph graph,
        const std::vector<CUgraphNode>& deps,
        const SimDataBundle& bundle,
        float dt) override
    {
        m_count          = bundle.particles.count;
        m_aliveMask      = bundle.particles.aliveMask;
        m_prefixSums     = bundle.particles.prefixSums;
        m_compactedCount = bundle.particles.compactedCount;

        uint32_t front    = bundle.particles.frame % 2;
        m_positionsFront  = bundle.particles.positions[front];
        m_velocitiesFront = bundle.particles.velocities[front];
        m_positionsBack   = bundle.particles.positions[1 - front];
        m_velocitiesBack  = bundle.particles.velocities[1 - front];

        // Размеры иерархии
        m_numBlocksL0 = (m_count + SCAN_BLOCK_SIZE - 1) / SCAN_BLOCK_SIZE;
        m_numBlocksL1 = (m_numBlocksL0 + SCAN_BLOCK_SIZE - 1) / SCAN_BLOCK_SIZE;

        // Раскладка промежуточных буферов в cubTemp
        size_t offL0 = 0;
        size_t sizeL0 = alignUp((size_t)m_numBlocksL0 * sizeof(uint32_t));
        size_t offL1 = sizeL0;
        size_t sizeL1 = alignUp((size_t)m_numBlocksL1 * sizeof(uint32_t));

        m_blockSumsL0 = bundle.particles.cubTemp + offL0;
        m_blockSumsL1 = bundle.particles.cubTemp + offL1;

        uint32_t gridX = (m_count + 255) / 256;

        // ── 1. build_alive_mask ──
        {
            void* args[] = { &m_positionsFront, &m_aliveMask, &m_count };
            CUDA_KERNEL_NODE_PARAMS p = {};
            p.func = m_maskKernel;
            p.gridDimX = gridX; p.gridDimY = 1; p.gridDimZ = 1;
            p.blockDimX = 256;  p.blockDimY = 1; p.blockDimZ = 1;
            p.kernelParams = args;
            cuGraphAddKernelNode(&m_maskNode, graph, deps.data(), deps.size(), &p);
        }

        // ── 2. block_exclusive_scan L0 (aliveMask → prefixSums, blockSumsL0) ──
        {
            void* args[] = { &m_aliveMask, &m_prefixSums, &m_blockSumsL0, &m_count };
            CUDA_KERNEL_NODE_PARAMS p = {};
            p.func = m_scanKernel;
            p.gridDimX = m_numBlocksL0; p.gridDimY = 1; p.gridDimZ = 1;
            p.blockDimX = SCAN_BLOCK_SIZE; p.blockDimY = 1; p.blockDimZ = 1;
            p.sharedMemBytes = 2 * SCAN_BLOCK_SIZE * sizeof(uint32_t);
            p.kernelParams = args;
            cuGraphAddKernelNode(&m_scanL0Node, graph, &m_maskNode, 1, &p);
        }

        // ── 3. block_exclusive_scan L1 (blockSumsL0 in-place, blockSumsL1) ──
        {
            uint32_t scanGridL1 = (m_numBlocksL0 < 1) ? 1 : m_numBlocksL1;
            void* args[] = { &m_blockSumsL0, &m_blockSumsL0, &m_blockSumsL1, &m_numBlocksL0 };
            CUDA_KERNEL_NODE_PARAMS p = {};
            p.func = m_scanKernel;
            p.gridDimX = scanGridL1; p.gridDimY = 1; p.gridDimZ = 1;
            p.blockDimX = SCAN_BLOCK_SIZE; p.blockDimY = 1; p.blockDimZ = 1;
            p.sharedMemBytes = 2 * SCAN_BLOCK_SIZE * sizeof(uint32_t);
            p.kernelParams = args;
            cuGraphAddKernelNode(&m_scanL1Node, graph, &m_scanL0Node, 1, &p);
        }

        // ── 4. block_exclusive_scan L2 (blockSumsL1 in-place, no blockSums output) ──
        {
            void* args[] = { &m_blockSumsL1, &m_blockSumsL1, &m_nullPtr, &m_numBlocksL1 };
            CUDA_KERNEL_NODE_PARAMS p = {};
            p.func = m_scanKernel;
            p.gridDimX = 1; p.gridDimY = 1; p.gridDimZ = 1;
            p.blockDimX = SCAN_BLOCK_SIZE; p.blockDimY = 1; p.blockDimZ = 1;
            p.sharedMemBytes = 2 * SCAN_BLOCK_SIZE * sizeof(uint32_t);
            p.kernelParams = args;
            cuGraphAddKernelNode(&m_scanL2Node, graph, &m_scanL1Node, 1, &p);
        }

        // ── 5. propagate L1 (blockSumsL1 → blockSumsL0) ──
        {
            uint32_t propGridL1 = (m_numBlocksL0 < 1) ? 1 : m_numBlocksL1;
            void* args[] = { &m_blockSumsL1, &m_blockSumsL0, &m_numBlocksL0 };
            CUDA_KERNEL_NODE_PARAMS p = {};
            p.func = m_propagateKernel;
            p.gridDimX = propGridL1; p.gridDimY = 1; p.gridDimZ = 1;
            p.blockDimX = SCAN_BLOCK_SIZE; p.blockDimY = 1; p.blockDimZ = 1;
            p.kernelParams = args;
            cuGraphAddKernelNode(&m_propL1Node, graph, &m_scanL2Node, 1, &p);
        }

        // ── 6. propagate L0 (blockSumsL0 → prefixSums) ──
        {
            void* args[] = { &m_blockSumsL0, &m_prefixSums, &m_count };
            CUDA_KERNEL_NODE_PARAMS p = {};
            p.func = m_propagateKernel;
            p.gridDimX = m_numBlocksL0; p.gridDimY = 1; p.gridDimZ = 1;
            p.blockDimX = SCAN_BLOCK_SIZE; p.blockDimY = 1; p.blockDimZ = 1;
            p.kernelParams = args;
            cuGraphAddKernelNode(&m_propL0Node, graph, &m_propL1Node, 1, &p);
        }

        // ── 7. write_compacted_count ──
        {
            void* args[] = { &m_prefixSums, &m_aliveMask, &m_compactedCount, &m_count };
            CUDA_KERNEL_NODE_PARAMS p = {};
            p.func = m_countKernel;
            p.gridDimX = 1; p.gridDimY = 1; p.gridDimZ = 1;
            p.blockDimX = 1; p.blockDimY = 1; p.blockDimZ = 1;
            p.kernelParams = args;
            cuGraphAddKernelNode(&m_countNode, graph, &m_propL0Node, 1, &p);
        }

        // ── 8. scatter_alive ──
        {
            void* args[] = {
                &m_positionsFront, &m_velocitiesFront,
                &m_positionsBack,  &m_velocitiesBack,
                &m_aliveMask, &m_prefixSums, &m_count
            };
            CUDA_KERNEL_NODE_PARAMS p = {};
            p.func = m_scatterKernel;
            p.gridDimX = gridX; p.gridDimY = 1; p.gridDimZ = 1;
            p.blockDimX = 256;  p.blockDimY = 1; p.blockDimZ = 1;
            p.kernelParams = args;
            cuGraphAddKernelNode(&m_scatterNode, graph, &m_countNode, 1, &p);
        }

        m_graphNode = m_scatterNode;
        return m_scatterNode;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float dt) override
    {
        if (!execGraph || !m_maskNode) return;

        // Ping-pong: front/back меняются каждый кадр
        uint32_t front    = bundle.particles.frame % 2;
        m_positionsFront  = bundle.particles.positions[front];
        m_velocitiesFront = bundle.particles.velocities[front];
        m_positionsBack   = bundle.particles.positions[1 - front];
        m_velocitiesBack  = bundle.particles.velocities[1 - front];

        uint32_t gridX = (m_count + 255) / 256;

        // Обновляем mask (positionsFront сменился)
        {
            void* args[] = { &m_positionsFront, &m_aliveMask, &m_count };
            CUDA_KERNEL_NODE_PARAMS p = {};
            p.func = m_maskKernel;
            p.gridDimX = gridX; p.gridDimY = 1; p.gridDimZ = 1;
            p.blockDimX = 256;  p.blockDimY = 1; p.blockDimZ = 1;
            p.kernelParams = args;
            cuGraphExecKernelNodeSetParams(execGraph, m_maskNode, &p);
        }

        // Scan/propagate/count узлы: все буферы (aliveMask, prefixSums, cubTemp,
        // blockSumsL0/L1, compactedCount) — фиксированные адреса → обновление не нужно

        // Обновляем scatter (front/back сменились)
        {
            void* args[] = {
                &m_positionsFront, &m_velocitiesFront,
                &m_positionsBack,  &m_velocitiesBack,
                &m_aliveMask, &m_prefixSums, &m_count
            };
            CUDA_KERNEL_NODE_PARAMS p = {};
            p.func = m_scatterKernel;
            p.gridDimX = gridX; p.gridDimY = 1; p.gridDimZ = 1;
            p.blockDimX = 256;  p.blockDimY = 1; p.blockDimZ = 1;
            p.kernelParams = args;
            cuGraphExecKernelNodeSetParams(execGraph, m_scatterNode, &p);
        }
    }
};

} // namespace compute
