#pragma once
#include <entt/entt.hpp>
#include <string>
#include <vector>
#include <random>

#include "scene/components.h"
#include "compute/graph/nodes/KinematicsNode.h"
#include "compute/graph/nodes/CompactionNode.h"
#include "compute/graph/nodes/EmitterNode.h"
#include "compute/graph/nodes/ExtractionNode.h"
#include "compute/graph/nodes/CollisionNode.h"
#include "compute/graph/nodes/ErosionNode.h"        // [NEW]
#include "compute/graph/nodes/ErosionEmitterNode.h" // [NEW]
#include "compute/graph/simGraph.h"
#include "compute/simulationEngine.h"

#include "core/engineContext.h"
#include "renderer/memory/bufferDesc.h"
#include "renderer/dx12Renderer.h"
#include "rhi/memory/bindlessRegistry.h"

namespace core {

    class ParticleSystemManager {
    private:
        EngineContext* ctx = nullptr;
        entt::registry* registry = nullptr;

        // --- [NEW] DRY Хелпер: Общая база для любой CUDA-симуляции частиц ---
        struct CudaParticleBase {
            entt::entity entity;
            uint32_t graphId;
            compute::SimGraph* graph;
            compute::RenderPayload rp;
        };

        CudaParticleBase createCudaParticleBase(entt::registry& reg, uint32_t count, float size, const std::string& namePrefix);

    public:
        void initialize(EngineContext* context) {
            ctx = context;
        }

        entt::entity spawnBoxEmitter(
            entt::registry& registry, 
            uint32_t count,
            DirectX::XMFLOAT3 min,
            DirectX::XMFLOAT3 max,
            float size = 0.05f);

        entt::entity spawnCudaEmitter(
            entt::registry& registry, 
            uint32_t count,
            DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max, 
            float size,
            CUtexObject heightmapCudaTex,
            DirectX::XMFLOAT3 terrainMin,          
            DirectX::XMFLOAT3 terrainMax,          
            float terrainScale);

        entt::entity spawnErosionSystem(
            entt::registry& registry, 
            uint32_t count, 
            CUtexObject heightmapTex, 
            CUsurfObject heightmapSurf,
            uint32_t mapWidth, uint32_t mapHeight,
            DirectX::XMFLOAT3 terrainMin, 
            DirectX::XMFLOAT3 terrainMax,
            float size = 0.05f); // Добавил size, чтобы капли можно было рендерить

        void update(entt::registry& registry);
    };
}