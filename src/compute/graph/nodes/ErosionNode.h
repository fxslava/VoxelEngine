#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/cudaManager.h"
#include <cuda.h>

namespace compute {

class ErosionNode : public iSimNode {
private:
    CudaManager* m_cuda = nullptr;

    DirectX::XMFLOAT3 m_aabbMin = {0,0,0};
    DirectX::XMFLOAT3 m_aabbMax = {0,0,0};
    
    CUtexObject  m_tex = 0;
    CUsurfObject m_surf = 0;
    uint32_t m_width = 0;
    uint32_t m_height = 0;

    // [NEW] Буфер для накопления дельт
    CUdeviceptr m_dDeltas = 0;
    uint32_t m_deltasSize = 0;

    // Внутренние ноды графа
    CUgraphNode m_memsetNode = nullptr;
    CUgraphNode m_erosionNode = nullptr;
    CUgraphNode m_applyNode = nullptr;

    uint32_t m_count = 0;
    float m_currentDt = 0.016f;

    float m_friction = 0.0f;        
    float m_inertia = 0.1f;        
    float m_capacityFactor = 10.0f;  
    float m_dissolveRate = 0.00001f;    
    float m_depositionRate = 0.000001f;  
    float m_evaporationRate = 0.2f; 

public:
    ErosionNode() : iSimNode("Erosion") {}

    ~ErosionNode() {
        if (m_dDeltas) cuMemFree(m_dDeltas);
    }

    void setTerrainParams(DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max) {
        m_aabbMin = min; m_aabbMax = max;
    }
    
    void setSurface(CUtexObject tex, CUsurfObject surf, uint32_t w, uint32_t h) { 
        m_tex = tex; m_surf = surf; m_width = w; m_height = h; 
        
        // Выделяем память под буфер дельт, если размер карты изменился
        uint32_t newSize = w * h * sizeof(float);
        if (m_deltasSize != newSize) {
            if (m_dDeltas) cuMemFree(m_dDeltas);
            cuMemAlloc(&m_dDeltas, newSize);
            m_deltasSize = newSize;
        }
    }

    bool initialize(CudaManager* cuda) override {
        m_cuda = cuda;
        m_cuda->warmupCache({
            "shaders/erosion.ptx|erosion_step_kernel",
            "shaders/erosion.ptx|apply_erosion_deltas_kernel"
        });
        return true;
    }

    CUgraphNode buildGraphNode(CUgraph graph, const std::vector<CUgraphNode>& deps, const SimDataBundle& bundle, float dt) override {
        m_count = bundle.particles.count;
        m_currentDt = dt * 0.1f;
        if (m_count == 0 || !m_surf || !m_dDeltas) return nullptr;

        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr positions  = bundle.particles.positions[front];
        CUdeviceptr velocities = bundle.particles.velocities[front];

        // 1. Нода очистки буфера (Memset)
        CUDA_MEMSET_NODE_PARAMS memsetParams = {};
        memsetParams.dst = m_dDeltas;
        memsetParams.value = 0;
        memsetParams.elementSize = sizeof(float);
        memsetParams.width = m_width * m_height;
        memsetParams.height = 1;

        std::vector<CUgraphNode> currentDeps = deps;
        if (currentDeps.empty()) {
            cuGraphAddMemsetNode(&m_memsetNode, graph, nullptr, 0, &memsetParams, m_cuda->getContext());
        } else {
            cuGraphAddMemsetNode(&m_memsetNode, graph, currentDeps.data(), currentDeps.size(), &memsetParams, m_cuda->getContext());
        }

        // 2. Нода симуляции частиц (пишет в m_dDeltas)
        uint32_t gridX = (m_count + 255) / 256;
        m_erosionNode = m_cuda->addGraphNode(graph, {m_memsetNode},
            "shaders/erosion.ptx|erosion_step_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            positions, velocities, 
            m_tex, m_dDeltas, m_width, m_height, 
            m_count, m_aabbMin, m_aabbMax, m_currentDt, 
            m_friction, m_inertia, m_capacityFactor, 
            m_dissolveRate, m_depositionRate, m_evaporationRate);

        // 3. Нода применения изменений к поверхности (пишет в m_surf)
        uint32_t applyGridX = (m_width + 15) / 16;
        uint32_t applyGridY = (m_height + 15) / 16;
        m_applyNode = m_cuda->addGraphNode(graph, {m_erosionNode},
            "shaders/erosion.ptx|apply_erosion_deltas_kernel",
            applyGridX, applyGridY, 1,  16, 16, 1,  0,
            m_surf, m_dDeltas, m_width, m_height);

        // Хвост нашего мини-графа становится зависимостью для следующих нод (например, Термальной Эрозии)
        m_graphNode = m_applyNode;
        return m_graphNode;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float dt) override {
        if (!m_graphNode || !execGraph || m_count == 0 || !m_surf || !m_dDeltas) return;

        m_currentDt = dt * 0.1f;
        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr positions  = bundle.particles.positions[front];
        CUdeviceptr velocities = bundle.particles.velocities[front];

        CUDA_MEMSET_NODE_PARAMS memsetParams = {};
        memsetParams.dst = m_dDeltas;
        memsetParams.value = 0;
        memsetParams.elementSize = sizeof(float);
        memsetParams.width = m_width * m_height;
        memsetParams.height = 1;
        cuGraphExecMemsetNodeSetParams(execGraph, m_memsetNode, &memsetParams, m_cuda->getContext());

        uint32_t gridX = (m_count + 255) / 256;
        m_cuda->updateGraphNode(execGraph, m_erosionNode,
            "shaders/erosion.ptx|erosion_step_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            positions, velocities, 
            m_tex, m_dDeltas, m_width, m_height, 
            m_count, m_aabbMin, m_aabbMax, m_currentDt, 
            m_friction, m_inertia, m_capacityFactor, 
            m_dissolveRate, m_depositionRate, m_evaporationRate);

        uint32_t applyGridX = (m_width + 15) / 16;
        uint32_t applyGridY = (m_height + 15) / 16;
        m_cuda->updateGraphNode(execGraph, m_applyNode,
            "shaders/erosion.ptx|apply_erosion_deltas_kernel",
            applyGridX, applyGridY, 1,  16, 16, 1,  0,
            m_surf, m_dDeltas, m_width, m_height);
    }
};

} // namespace compute