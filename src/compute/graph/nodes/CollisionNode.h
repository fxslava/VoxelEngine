#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/cudaManager.h"
#include "rhi/resources/gpuTexture.h"
#include <cuda.h>

namespace compute {

class CollisionNode : public iSimNode {
private:
    CudaManager* m_cuda = nullptr;

    // Collision settings
    DirectX::XMFLOAT3 m_aabbMin = {0,0,0};
    DirectX::XMFLOAT3 m_aabbMax = {0,0,0};
    float m_heightScale = 300.0f;
    float m_bounce = 0.0f;
    float m_friction = 0.8f;
    uint32_t m_count = 0;

    // CUDA resources for the texture
    CUtexObject m_texObject = 0;

public:
    CollisionNode() : iSimNode("HeightmapCollision") {}
    ~CollisionNode() {}

    bool initialize(CudaManager* cuda) override {
        m_cuda = cuda;
        m_cuda->warmupCache({
            "shaders/collision.ptx|collide_heightmap_kernel"
        });
        return true;
    }

    // Called externally before the graph is built!
    void setHeightmap(CUtexObject texObject) {
        m_texObject = texObject;
    }

    void setTerrainParams(DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max, float scale) {
        m_aabbMin = min; m_aabbMax = max; m_heightScale = scale;
    }

    CUgraphNode buildGraphNode(
        CUgraph graph,
        const std::vector<CUgraphNode>& deps,
        const SimDataBundle& bundle,
        float /*dt*/) override
    {
        m_count = bundle.particles.count;
        if (m_count == 0) return nullptr;

        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr positions = bundle.particles.positions[front];
        CUdeviceptr velocities = bundle.particles.velocities[front];

        uint32_t gridX = (m_count + 255) / 256;

        m_graphNode = m_cuda->addGraphNode(graph, deps,
            "shaders/collision.ptx|collide_heightmap_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            positions, velocities, m_texObject, m_count, 
            m_aabbMin, m_aabbMax, m_heightScale, m_bounce, m_friction);

        return m_graphNode;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float /*dt*/) override
    {
        if (!m_graphNode || !execGraph || m_count == 0) return;

        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr positions = bundle.particles.positions[front];
        CUdeviceptr velocities = bundle.particles.velocities[front];

        uint32_t gridX = (m_count + 255) / 256;

        m_cuda->updateGraphNode(execGraph, m_graphNode,
            "shaders/collision.ptx|collide_heightmap_kernel",
            gridX, 1, 1,  256, 1, 1,  0,
            positions, velocities, m_texObject, m_count, 
            m_aabbMin, m_aabbMax, m_heightScale, m_bounce, m_friction);
    }
};

} // namespace compute