#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/cudaManager.h"
#include <cuda.h>

namespace compute {

class ErosionEmitterNode : public iSimNode {
private:
    CudaManager* m_cuda = nullptr;

    // Emitter parameters
    float    spawnRate       = 500000.0f; // Droplets per second
    float    fractionalSpawn = 0.0f;
    uint32_t currentSpawnCount = 0;
    uint32_t frameCounter    = 0;

    DirectX::XMFLOAT3 areaMin = {0,0,0};
    DirectX::XMFLOAT3 areaMax = {0,0,0};
    float initialWaterVolume  = 1.0f; // Initial water volume (pos.w)

    uint32_t m_maxParticles = 0;
    CUtexObject m_heightmapTex = 0;

public:
    ErosionEmitterNode() : iSimNode("ErosionEmitter") {}

    void setSpawnArea(DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max) { areaMin = min; areaMax = max; }
    void setSpawnRate(float rate) { spawnRate = rate; }
    void setHeightmap(CUtexObject tex) { m_heightmapTex = tex; }
    void setInitialWater(float vol) { initialWaterVolume = vol; }

    bool initialize(CudaManager* cuda) override {
        m_cuda = cuda;
        m_cuda->warmupCache({
            "shaders/erosion_emitter.ptx|emit_erosion_drops_kernel"
        });
        return true;
    }

    CUgraphNode buildGraphNode(
        CUgraph graph,
        const std::vector<CUgraphNode>& deps,
        const SimDataBundle& bundle,
        float dt) override
    {
        frameCounter++;

        float spawnExact  = spawnRate * dt + fractionalSpawn;
        currentSpawnCount = static_cast<uint32_t>(spawnExact);
        fractionalSpawn   = spawnExact - currentSpawnCount;

        m_maxParticles = bundle.particles.count;

        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr positionsBack  = bundle.particles.positions[1 - front];
        CUdeviceptr velocitiesBack = bundle.particles.velocities[1 - front];
        CUdeviceptr compactedCount = bundle.particles.compactedCount;

        uint32_t maxGridX = (m_maxParticles + 255) / 256;

        m_graphNode = m_cuda->addGraphNode(graph, deps,
            "shaders/erosion_emitter.ptx|emit_erosion_drops_kernel",
            maxGridX, 1, 1,  256, 1, 1,  0,
            positionsBack, velocitiesBack, compactedCount, 
            currentSpawnCount, m_maxParticles, 
            areaMin, areaMax, initialWaterVolume, frameCounter, m_heightmapTex);

        return m_graphNode;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float dt) override
    {
        if (!m_graphNode || !execGraph) return;

        frameCounter++;

        float spawnExact  = spawnRate * dt + fractionalSpawn;
        currentSpawnCount = static_cast<uint32_t>(spawnExact);
        fractionalSpawn   = spawnExact - currentSpawnCount;

        uint32_t front = bundle.particles.frame % 2;
        CUdeviceptr positionsBack  = bundle.particles.positions[1 - front];
        CUdeviceptr velocitiesBack = bundle.particles.velocities[1 - front];
        CUdeviceptr compactedCount = bundle.particles.compactedCount;

        uint32_t maxGridX = (m_maxParticles + 255) / 256;

        m_cuda->updateGraphNode(execGraph, m_graphNode,
            "shaders/erosion_emitter.ptx|emit_erosion_drops_kernel",
            maxGridX, 1, 1,  256, 1, 1,  0,
            positionsBack, velocitiesBack, compactedCount, 
            currentSpawnCount, m_maxParticles, 
            areaMin, areaMax, initialWaterVolume, frameCounter, m_heightmapTex);
    }
};

} // namespace compute