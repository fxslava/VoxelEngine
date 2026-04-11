#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/cudaManager.h"
#include "core/logger.h"
#include <cuda.h>

namespace compute {

class CompactionNode : public iSimNode {
private:
    static constexpr uint32_t SCAN_BLOCK_SIZE = 1024;

    // Сохраняем только те ноды, которые зависят от ping-pong буфера (кадров)
    CUgraphNode m_maskNode    = nullptr;
    CUgraphNode m_scatterNode = nullptr;
    
    uint32_t m_count = 0;
    CudaManager* m_cuda = nullptr;

    static size_t alignUp(size_t v, size_t a = 256) { return (v + a - 1) & ~(a - 1); }

public:
    CompactionNode() : iSimNode("Compaction") {}

    bool initialize(CudaManager* cuda) override {
        m_cuda = cuda;
        cuda->warmupCache({
            "shaders/compact.ptx|build_alive_mask_kernel",
            "shaders/compact.ptx|block_exclusive_scan_kernel",
            "shaders/compact.ptx|propagate_block_sums_kernel",
            "shaders/compact.ptx|write_compacted_count_kernel",
            "shaders/compact.ptx|scatter_alive_kernel"
        });
        return true;
    }

    CUgraphNode buildGraphNode(
        CUgraph graph,
        const std::vector<CUgraphNode>& deps,
        const SimDataBundle& bundle,
        float dt) override
    {
        m_count = bundle.particles.count;
        if (m_count == 0) return nullptr;

        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr posFront = bundle.particles.positions[front];
        CUdeviceptr velFront = bundle.particles.velocities[front];
        CUdeviceptr posBack  = bundle.particles.positions[1 - front];
        CUdeviceptr velBack  = bundle.particles.velocities[1 - front];

        CUdeviceptr aliveMask      = bundle.particles.aliveMask;
        CUdeviceptr prefixSums     = bundle.particles.prefixSums;
        CUdeviceptr compactedCount = bundle.particles.compactedCount;

        uint32_t numBlocksL0 = (m_count + SCAN_BLOCK_SIZE - 1) / SCAN_BLOCK_SIZE;
        uint32_t numBlocksL1 = (numBlocksL0 + SCAN_BLOCK_SIZE - 1) / SCAN_BLOCK_SIZE;

        size_t sizeL0 = alignUp((size_t)numBlocksL0 * sizeof(uint32_t));
        CUdeviceptr blockSumsL0 = bundle.particles.cubTemp;
        CUdeviceptr blockSumsL1 = bundle.particles.cubTemp + sizeL0;
        CUdeviceptr nullPtr     = 0;

        uint32_t gridX = (m_count + 255) / 256;

        // 1. mask
        m_maskNode = m_cuda->addGraphNode(graph, deps,
            "shaders/compact.ptx|build_alive_mask_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            posFront, aliveMask, m_count);

        // 2. scan L0
        CUgraphNode scanL0Node = m_cuda->addGraphNode(graph, {m_maskNode},
            "shaders/compact.ptx|block_exclusive_scan_kernel",
            numBlocksL0, 1, 1,  SCAN_BLOCK_SIZE, 1, 1,  2 * SCAN_BLOCK_SIZE * sizeof(uint32_t),
            aliveMask, prefixSums, blockSumsL0, m_count);

        // 3. scan L1
        uint32_t scanGridL1 = (numBlocksL0 < 1) ? 1 : numBlocksL1;
        CUgraphNode scanL1Node = m_cuda->addGraphNode(graph, {scanL0Node},
            "shaders/compact.ptx|block_exclusive_scan_kernel",
            scanGridL1, 1, 1,  SCAN_BLOCK_SIZE, 1, 1,  2 * SCAN_BLOCK_SIZE * sizeof(uint32_t),
            blockSumsL0, blockSumsL0, blockSumsL1, numBlocksL0);

        // 4. scan L2
        CUgraphNode scanL2Node = m_cuda->addGraphNode(graph, {scanL1Node},
            "shaders/compact.ptx|block_exclusive_scan_kernel",
            1, 1, 1,  SCAN_BLOCK_SIZE, 1, 1,  2 * SCAN_BLOCK_SIZE * sizeof(uint32_t),
            blockSumsL1, blockSumsL1, nullPtr, numBlocksL1);

        // 5. prop L1
        uint32_t propGridL1 = (numBlocksL0 < 1) ? 1 : numBlocksL1;
        CUgraphNode propL1Node = m_cuda->addGraphNode(graph, {scanL2Node},
            "shaders/compact.ptx|propagate_block_sums_kernel",
            propGridL1, 1, 1,  SCAN_BLOCK_SIZE, 1, 1,  0,
            blockSumsL1, blockSumsL0, numBlocksL0);

        // 6. prop L0
        CUgraphNode propL0Node = m_cuda->addGraphNode(graph, {propL1Node},
            "shaders/compact.ptx|propagate_block_sums_kernel",
            numBlocksL0, 1, 1,  SCAN_BLOCK_SIZE, 1, 1,  0,
            blockSumsL0, prefixSums, m_count);

        // 7. count
        CUgraphNode countNode = m_cuda->addGraphNode(graph, {propL0Node},
            "shaders/compact.ptx|write_compacted_count_kernel",
            1, 1, 1,  1, 1, 1,  0,
            prefixSums, aliveMask, compactedCount, m_count);

        // 8. scatter
        m_scatterNode = m_cuda->addGraphNode(graph, {countNode},
            "shaders/compact.ptx|scatter_alive_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            posFront, velFront, posBack, velBack, aliveMask, prefixSums, m_count);

        return m_scatterNode;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float dt) override
    {
        if (!execGraph || !m_maskNode || m_count == 0) return;

        // Ping-pong: вытаскиваем актуальные буферы для текущего кадра
        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr posFront = bundle.particles.positions[front];
        CUdeviceptr velFront = bundle.particles.velocities[front];
        CUdeviceptr posBack  = bundle.particles.positions[1 - front];
        CUdeviceptr velBack  = bundle.particles.velocities[1 - front];

        uint32_t gridX = (m_count + 255) / 256;

        // Обновляем только те ноды, которые зависят от ping-pong буферов
        m_cuda->updateGraphNode(execGraph, m_maskNode,
            "shaders/compact.ptx|build_alive_mask_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            posFront, bundle.particles.aliveMask, m_count);

        m_cuda->updateGraphNode(execGraph, m_scatterNode,
            "shaders/compact.ptx|scatter_alive_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            posFront, velFront, posBack, velBack, 
            bundle.particles.aliveMask, bundle.particles.prefixSums, m_count);
    }
};

} // namespace compute