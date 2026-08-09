#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/cudaManager.h"
#include <cuda.h>

namespace compute {

class ThermalErosionNode : public iSimNode {
private:
    CudaManager* m_cuda = nullptr;

    CUsurfObject m_surface = 0;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    float m_currentDt = 0.016f;

    // Thermal erosion parameters
    float m_talusThreshold = 0.001f; // How steep a slope must be before material slides
    float m_thermalRate = 0.1f;      // How quickly it slides

public:
    ThermalErosionNode() : iSimNode("ThermalErosion") {}

    void setSurface(CUsurfObject surf, uint32_t w, uint32_t h) { 
        m_surface = surf; m_width = w; m_height = h; 
    }

    void setThermalParams(float talus, float rate) {
        m_talusThreshold = talus; m_thermalRate = rate;
    }

    bool initialize(CudaManager* cuda) override {
        m_cuda = cuda;
        m_cuda->warmupCache({
            "shaders/thermal_erosion.ptx|thermal_erosion_kernel"
        });
        return true;
    }

    CUgraphNode buildGraphNode(CUgraph graph, const std::vector<CUgraphNode>& deps, const SimDataBundle& /*bundle*/, float dt) override {
        m_currentDt = dt;
        if (!m_surface || m_width == 0 || m_height == 0) return nullptr;

        // IMPORTANT: launch a 2D grid of blocks, not 1D over particles!
        uint32_t gridX = (m_width + 15) / 16;
        uint32_t gridY = (m_height + 15) / 16;

        m_graphNode = m_cuda->addGraphNode(graph, deps,
            "shaders/thermal_erosion.ptx|thermal_erosion_kernel",
            gridX, gridY, 1,  16, 16, 1,  0,
            m_surface, m_width, m_height, m_currentDt, 
            m_talusThreshold, m_thermalRate);

        return m_graphNode;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& /*bundle*/, float dt) override {
        if (!m_graphNode || !execGraph || !m_surface) return;

        m_currentDt = dt;

        uint32_t gridX = (m_width + 15) / 16;
        uint32_t gridY = (m_height + 15) / 16;

        m_cuda->updateGraphNode(execGraph, m_graphNode,
            "shaders/thermal_erosion.ptx|thermal_erosion_kernel",
            gridX, gridY, 1,  16, 16, 1,  0,
            m_surface, m_width, m_height, m_currentDt, 
            m_talusThreshold, m_thermalRate);
    }
};

} // namespace compute