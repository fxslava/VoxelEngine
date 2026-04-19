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
    CUsurfObject m_surface = 0;

    uint32_t m_count = 0;
    float m_currentDt = 0.016f;

    // --- Настройки Эрозии ---
    float m_friction = 0.1f;        // Потеря скорости
    float m_inertia = 0.05f;        // Инерция (насколько капля неохотно меняет направление)
    float m_capacityFactor = 4.0f;  // K_capacity: Макс. осадок, который унесет капля
    float m_dissolveRate = 0.1f;    // K_dissolve: Как быстро капля отрывает грунт
    float m_depositionRate = 0.1f;  // K_deposit: Как быстро капля роняет грунт
    float m_evaporationRate = 0.2f; // Как быстро капля сохнет

public:
    ErosionNode() : iSimNode("Erosion") {}

    void setTerrainParams(DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max) {
        m_aabbMin = min; m_aabbMax = max;
    }
    
    void setSurface(CUsurfObject surf) { m_surface = surf; }

    // Метод для тюнинга эрозии из UI
    void setErosionParams(float friction, float inertia, float capacity, float dissolve, float deposit, float evap) {
        m_friction = friction; m_inertia = inertia; 
        m_capacityFactor = capacity; m_dissolveRate = dissolve; 
        m_depositionRate = deposit; m_evaporationRate = evap;
    }

    bool initialize(CudaManager* cuda) override {
        m_cuda = cuda;
        m_cuda->warmupCache({
            "shaders/erosion.ptx|erosion_step_kernel"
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
        m_currentDt = dt;
        if (m_count == 0 || !m_surface) return nullptr;

        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr positions  = bundle.particles.positions[front];
        CUdeviceptr velocities = bundle.particles.velocities[front];

        uint32_t gridX = (m_count + 255) / 256;

        m_graphNode = m_cuda->addGraphNode(graph, deps,
            "shaders/erosion.ptx|erosion_step_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            positions, velocities, m_surface, m_count, 
            m_aabbMin, m_aabbMax, m_currentDt, 
            m_friction, m_inertia, m_capacityFactor, 
            m_dissolveRate, m_depositionRate, m_evaporationRate);

        return m_graphNode;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float dt) override
    {
        if (!m_graphNode || !execGraph || m_count == 0 || !m_surface) return;

        m_currentDt = dt;

        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr positions  = bundle.particles.positions[front];
        CUdeviceptr velocities = bundle.particles.velocities[front];

        uint32_t gridX = (m_count + 255) / 256;

        m_cuda->updateGraphNode(execGraph, m_graphNode,
            "shaders/erosion.ptx|erosion_step_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            positions, velocities, m_surface, m_count, 
            m_aabbMin, m_aabbMax, m_currentDt, 
            m_friction, m_inertia, m_capacityFactor, 
            m_dissolveRate, m_depositionRate, m_evaporationRate);
    }
};

} // namespace compute