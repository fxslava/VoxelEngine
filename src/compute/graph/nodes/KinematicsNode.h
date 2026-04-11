#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/cudaManager.h"
#include <cuda.h>

namespace compute {

class KinematicsNode : public iSimNode {
private:
    DirectX::XMFLOAT3 m_gravity   = {0.0f, -9.81f, 0.0f};
    uint32_t m_count     = 0;
    float    m_currentDt = 0.016f;

    CudaManager* m_cuda = nullptr;

public:
    KinematicsNode() : iSimNode("Kinematics") {}

    void setGravity(DirectX::XMFLOAT3 g) { m_gravity = g; }

    bool initialize(CudaManager* cuda) override {
        m_cuda = cuda;
        m_cuda->warmupCache({
            "shaders/kinematics.ptx|integrate_kinematics_kernel"
        });
        return true;
    }

    CUgraphNode buildGraphNode(
        CUgraph graph,
        const std::vector<CUgraphNode>& deps,
        const SimDataBundle& bundle,
        float dt) override
    {
        m_count     = bundle.particles.count;
        m_currentDt = dt;
        if (m_count == 0) return nullptr;

        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr positions  = bundle.particles.positions[front];
        CUdeviceptr velocities = bundle.particles.velocities[front];

        uint32_t gridX = (m_count + 255) / 256;

        m_graphNode = m_cuda->addGraphNode(graph, deps,
            "shaders/kinematics.ptx|integrate_kinematics_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            positions, velocities, m_count, m_currentDt, m_gravity);

        return m_graphNode;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float dt) override
    {
        if (!m_graphNode || !execGraph || m_count == 0) return;

        m_currentDt = dt;

        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr positions  = bundle.particles.positions[front];
        CUdeviceptr velocities = bundle.particles.velocities[front];

        uint32_t gridX = (m_count + 255) / 256;

        m_cuda->updateGraphNode(execGraph, m_graphNode,
            "shaders/kinematics.ptx|integrate_kinematics_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            positions, velocities, m_count, m_currentDt, m_gravity);
    }
};

} // namespace compute