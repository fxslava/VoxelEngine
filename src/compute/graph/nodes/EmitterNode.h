#pragma once
#include "compute/graph/iSimNode.h"
#include <vector>
#include <vector_types.h> // float3, float4 (CUDA Driver API не включает их автоматически)

namespace compute {

class EmitterNode : public iSimNode {
private:
    CUmodule m_module = nullptr;
    CUfunction m_kernel = nullptr;
    
    // Параметры эмиттера
    float spawnRate = 1000.0f; // Частиц в секунду
    float fractionalSpawn = 0.0f;
    uint32_t currentSpawnOffset = 0;
    uint32_t frameCounter = 0;

    // Зона спавна
    float3 areaMin = {-50.0f, 100.0f, -50.0f};
    float3 areaMax = { 50.0f, 100.0f,  50.0f};
    float baseLife = 5.0f;

public:
    EmitterNode() : iSimNode("VolumeEmitter") {}

    // Настройка зоны извне
    void setBounds(float3 min, float3 max) { areaMin = min; areaMax = max; }
    void setSpawnRate(float rate) { spawnRate = rate; }

    bool initialize(CudaManager* cuda) override {
        m_module = cuda->loadFatbin("kernels/emitter.ptx");
        if (!m_module) return false;
        m_kernel = cuda->getKernel(m_module, "emit_particles_kernel");
        return m_kernel != nullptr;
    }

    CUgraphNode buildGraphNode(
        CUgraph graph, 
        const std::vector<CUgraphNode>& deps, 
        const ParticleSoA& particles, 
        const EnvironmentPayload& env,
        float dt) override 
    {
        frameCounter++;

        // Считаем, сколько частиц нужно заспавнить в этом кадре
        float spawnThisFrameExact = spawnRate * dt + fractionalSpawn;
        uint32_t spawnCount = static_cast<uint32_t>(spawnThisFrameExact);
        fractionalSpawn = spawnThisFrameExact - spawnCount; // Сохраняем остаток на следующий кадр

        if (spawnCount == 0) return nullptr; // Если спавнить нечего, узел не добавляем

        // Подготавливаем аргументы ядра
        void* args[] = {
            (void*)&particles.positions,
            (void*)&particles.velocities,
            &currentSpawnOffset,
            &spawnCount,
            (void*)&particles.maxParticles,
            &areaMin,
            &areaMax,
            &baseLife,
            &frameCounter
        };

        CUDA_KERNEL_NODE_PARAMS desc = {};
        desc.func = m_kernel;
        desc.gridDimX = (spawnCount + 255) / 256;
        desc.gridDimY = 1; desc.gridDimZ = 1;
        desc.blockDimX = 256;
        desc.blockDimY = 1; desc.blockDimZ = 1;
        desc.kernelParams = args;

        CUgraphNode node;
        cuGraphAddKernelNode(&node, graph, deps.data(), deps.size(), &desc);

        // Сдвигаем курсор кольцевого буфера для следующего кадра (на CPU стороне)
        currentSpawnOffset = (currentSpawnOffset + spawnCount) % particles.maxParticles;

        return node;
    }
};

} // namespace compute