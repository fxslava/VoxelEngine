#pragma once
#include "compute/graph/iSimNode.h"
#include <cuda.h> // Строго Driver API
#include <vector>
#include <vector_types.h> 

namespace compute {

class EmitterNode : public iSimNode {
private:
    CUfunction m_kernel = nullptr;
    
    // Параметры эмиттера
    float spawnRate = 1000.0f; // Частиц в секунду
    float fractionalSpawn = 0.0f;
    uint32_t currentSpawnOffset = 0;
    uint32_t currentSpawnCount = 0;
    uint32_t frameCounter = 0;

    // Зона спавна
    float3 areaMin = {-50.0f, 100.0f, -50.0f};
    float3 areaMax = { 50.0f, 100.0f,  50.0f};
    float baseLife = 5.0f;

public:
    EmitterNode() : iSimNode("VolumeEmitter") {}

    void setBounds(float3 min, float3 max) { areaMin = min; areaMax = max; }
    void setSpawnRate(float rate) { spawnRate = rate; }

    bool initialize(CudaManager* cuda) override {
        // Мы предполагаем, что CudaManager кеширует модули, поэтому повторная загрузка безопасна
        CUmodule m_module = cuda->loadFatbin("shaders/emitter.ptx");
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

        // Расчет количества частиц с защитой от дробных остатков
        float spawnThisFrameExact = spawnRate * dt + fractionalSpawn;
        currentSpawnCount = static_cast<uint32_t>(spawnThisFrameExact);
		fractionalSpawn = spawnThisFrameExact - currentSpawnCount;

		uint32_t safeGridX = (currentSpawnCount == 0) ? 1 : (currentSpawnCount + 255) / 256;
    	void* args[] = {
            (void*)&particles.positions,
            (void*)&particles.velocities,
            &currentSpawnOffset,
            &currentSpawnCount,
            (void*)&particles.maxParticles,
            &areaMin,
            &areaMax,
            &baseLife,
            &frameCounter
        };

        CUDA_KERNEL_NODE_PARAMS desc = {};
        desc.func = m_kernel;
        desc.gridDimX = safeGridX;
        desc.gridDimY = 1; 
        desc.gridDimZ = 1;
        desc.blockDimX = 256;
        desc.blockDimY = 1; 
        desc.blockDimZ = 1;
        desc.sharedMemBytes = 0;
        desc.kernelParams = args;
        desc.extra = nullptr;

        CUgraphNode node;
        cuGraphAddKernelNode(&node, graph, deps.data(), deps.size(), &desc);

        // Сдвигаем курсор кольцевого буфера
        currentSpawnOffset = (currentSpawnOffset + currentSpawnCount) % particles.maxParticles;

        m_graphNode = node;

        return node;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const ParticleSoA& particles, const EnvironmentPayload& env, float dt) override 
    {
        if (!m_graphNode || !execGraph) return;

        frameCounter++;

        // Пересчитываем спавн с новым dt
        float spawnThisFrameExact = spawnRate * dt + fractionalSpawn;
        currentSpawnCount = static_cast<uint32_t>(spawnThisFrameExact);
        fractionalSpawn = spawnThisFrameExact - currentSpawnCount;

        uint32_t safeGridX = (currentSpawnCount == 0) ? 1 : (currentSpawnCount + 255) / 256;

        // Пересобираем массив аргументов (указатели на члены класса!)
        void* args[] = {
            (void*)&particles.positions,
            (void*)&particles.velocities,
            &currentSpawnOffset,
            &currentSpawnCount,
            (void*)&particles.maxParticles,
            &areaMin,
            &areaMax,
            &baseLife,
            &frameCounter
        };

        // Заполняем структуру для обновления
        CUDA_KERNEL_NODE_PARAMS desc = {};
        desc.func = m_kernel;
        desc.gridDimX = safeGridX; // Обновляем размеры сетки на лету!
        desc.gridDimY = 1; desc.gridDimZ = 1;
        desc.blockDimX = 256;
        desc.blockDimY = 1; desc.blockDimZ = 1;
        desc.sharedMemBytes = 0;
        desc.kernelParams = args;
        desc.extra = nullptr;

        // Магия мгновенного обновления параметров без перезапекания
        cuGraphExecKernelNodeSetParams(execGraph, m_graphNode, &desc);

        currentSpawnOffset = (currentSpawnOffset + currentSpawnCount) % particles.maxParticles;
    }
};

} // namespace compute