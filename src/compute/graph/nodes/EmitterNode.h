#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/cudaManager.h"
#include <cuda.h>

namespace compute {

class EmitterNode : public iSimNode {
private:
    CudaManager* m_cuda = nullptr;

    // Параметры эмиттера
    float    spawnRate       = 1000000.0f; // Частиц в секунду
    float    fractionalSpawn = 0.0f;
    uint32_t currentSpawnCount = 0;
    uint32_t frameCounter    = 0;

    DirectX::XMFLOAT3 areaMin = {-50.0f, 100.0f, -50.0f};
    DirectX::XMFLOAT3 areaMax = { 50.0f, 100.0f,  50.0f};
    float  baseLife = 10.0f;

    uint32_t m_maxParticles = 0;

public:
    EmitterNode() : iSimNode("VolumeEmitter") {}

    void setBounds(DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max) { areaMin = min; areaMax = max; }
    void setSpawnRate(float rate) { spawnRate = rate; }

    bool initialize(CudaManager* cuda) override {
        m_cuda = cuda;
        m_cuda->warmupCache({
            "shaders/emitter.ptx|emit_particles_kernel"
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

        // Фиксируем СТРОГО максимальный размер сетки, чтобы граф не сломался при обновлении
        uint32_t maxGridX = (m_maxParticles + 255) / 256;

        m_graphNode = m_cuda->addGraphNode(graph, deps,
            "shaders/emitter.ptx|emit_particles_kernel",
            maxGridX, 1, 1,  256, 1, 1,  0,
            positionsBack, velocitiesBack, compactedCount, 
            currentSpawnCount, m_maxParticles, 
            areaMin, areaMax, baseLife, frameCounter);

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

        // Используем тот же максимальный размер сетки
        uint32_t maxGridX = (m_maxParticles + 255) / 256;

        m_cuda->updateGraphNode(execGraph, m_graphNode,
            "shaders/emitter.ptx|emit_particles_kernel",
            maxGridX, 1, 1,  256, 1, 1,  0,
            positionsBack, velocitiesBack, compactedCount, 
            currentSpawnCount, m_maxParticles, 
            areaMin, areaMax, baseLife, frameCounter);
    }
};

} // namespace compute