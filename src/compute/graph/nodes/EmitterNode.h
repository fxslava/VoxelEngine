#pragma once
#include "compute/graph/iSimNode.h"
#include <cuda.h>

namespace compute {

class EmitterNode : public iSimNode {
private:
    CUfunction m_kernel = nullptr;

    // Параметры эмиттера
    float    spawnRate       = 1000.0f; // Частиц в секунду
    float    fractionalSpawn = 0.0f;
    uint32_t currentSpawnCount = 0;
    uint32_t frameCounter    = 0;

    // Зона спавна
    DirectX::XMFLOAT3 areaMin = {-50.0f, 100.0f, -50.0f};
    DirectX::XMFLOAT3 areaMax = { 50.0f, 100.0f,  50.0f};
    float  baseLife = 5.0f;

    // Стабильные члены для cuGraphExecKernelNodeSetParams.
    // Эмиттер пишет в back начиная с *compactedCount — без atomicAdd, без ring buffer.
    CUdeviceptr m_positionsBack  = 0;
    CUdeviceptr m_velocitiesBack = 0;
    CUdeviceptr m_compactedCount = 0; // uint32_t* на device
    uint32_t    m_maxParticles   = 0;

public:
    EmitterNode() : iSimNode("VolumeEmitter") {}

    void setBounds(DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max) { areaMin = min; areaMax = max; }
    void setSpawnRate(float rate) { spawnRate = rate; }

    bool initialize(CudaManager* cuda) override {
        CUmodule m_module = cuda->loadFatbin("shaders/emitter.ptx");
        if (!m_module) return false;
        m_kernel = cuda->getKernel(m_module, "emit_particles_kernel");
        return m_kernel != nullptr;
    }

    CUgraphNode buildGraphNode(
        CUgraph graph,
        const std::vector<CUgraphNode>& deps,
        const SimDataBundle& bundle,
        float dt) override
    {
        frameCounter++;

        // Расчёт количества частиц с защитой от дробных остатков
        float spawnExact  = spawnRate * dt + fractionalSpawn;
        currentSpawnCount = static_cast<uint32_t>(spawnExact);
        fractionalSpawn   = spawnExact - currentSpawnCount;

        // Эмиттер пишет в back — буфер, куда CompactionNode уже сложил живых
        uint32_t front   = bundle.particles.frame % 2;
        m_positionsBack  = bundle.particles.positions[1 - front];
        m_velocitiesBack = bundle.particles.velocities[1 - front];
        m_compactedCount = bundle.particles.compactedCount;
        m_maxParticles   = bundle.particles.count;

        uint32_t safeGridX = (currentSpawnCount == 0) ? 1 : (currentSpawnCount + 255) / 256;

        void* args[] = {
            &m_positionsBack,
            &m_velocitiesBack,
            &m_compactedCount,   // kernel: uint32_t* — читает *compactedCount для стартового слота
            &currentSpawnCount,
            &m_maxParticles,
            &areaMin,
            &areaMax,
            &baseLife,
            &frameCounter
        };

        CUDA_KERNEL_NODE_PARAMS desc = {};
        desc.func           = m_kernel;
        desc.gridDimX       = safeGridX;
        desc.gridDimY       = 1; desc.gridDimZ = 1;
        desc.blockDimX      = 256;
        desc.blockDimY      = 1; desc.blockDimZ = 1;
        desc.sharedMemBytes = 0;
        desc.kernelParams   = args;
        desc.extra          = nullptr;

        CUgraphNode node;
        cuGraphAddKernelNode(&node, graph, deps.data(), deps.size(), &desc);
        m_graphNode = node;
        return node;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float dt) override
    {
        if (!m_graphNode || !execGraph) return;

        frameCounter++;

        // Пересчитываем спавн с новым dt
        float spawnExact  = spawnRate * dt + fractionalSpawn;
        currentSpawnCount = static_cast<uint32_t>(spawnExact);
        fractionalSpawn   = spawnExact - currentSpawnCount;

        // frame уже инкрементирован SimGraph::updateRuntimeParams — back = 1-frame%2
        uint32_t front   = bundle.particles.frame % 2;
        m_positionsBack  = bundle.particles.positions[1 - front];
        m_velocitiesBack = bundle.particles.velocities[1 - front];

        uint32_t safeGridX = (currentSpawnCount == 0) ? 1 : (currentSpawnCount + 255) / 256;

        void* args[] = {
            &m_positionsBack,
            &m_velocitiesBack,
            &m_compactedCount,
            &currentSpawnCount,
            &m_maxParticles,
            &areaMin,
            &areaMax,
            &baseLife,
            &frameCounter
        };

        // Обновляем размеры сетки на лету — без перезапекания
        CUDA_KERNEL_NODE_PARAMS desc = {};
        desc.func           = m_kernel;
        desc.gridDimX       = safeGridX;
        desc.gridDimY       = 1; desc.gridDimZ = 1;
        desc.blockDimX      = 256;
        desc.blockDimY      = 1; desc.blockDimZ = 1;
        desc.sharedMemBytes = 0;
        desc.kernelParams   = args;
        desc.extra          = nullptr;

        cuGraphExecKernelNodeSetParams(execGraph, m_graphNode, &desc);
    }
};

} // namespace compute
