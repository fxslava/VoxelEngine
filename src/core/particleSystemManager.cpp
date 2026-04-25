#include "particleSystemManager.h"

#include "compute/graph/nodes/ThermalErosionNode.h"

namespace core {

    // =========================================================================
    // DRY HELPER: Вся DX12/CUDA/ECS магия живет здесь (Вызывается 1 раз для системы)
    // =========================================================================
    ParticleSystemManager::CudaParticleBase ParticleSystemManager::createCudaParticleBase(
        entt::registry& reg, uint32_t count, float size, const std::string& namePrefix) 
    {
        CudaParticleBase base;
        base.entity = reg.create();
        std::string name = namePrefix + "_" + std::to_string(static_cast<uint32_t>(base.entity));

        // 1. DX12 Буфер (uav=true, isShared=true)
        renderer::bufferDesc rDesc = renderer::bufferDesc::structured(count, sizeof(compute::RenderParticle), true, true);
        rhi::gpuBuffer* renderBuf = ctx->renderer->getRtManager()->getPersistentBuffer(rDesc, name + "_Render");

        // 2. Импорт памяти в CUDA
        CUexternalMemory extMem = nullptr;
        CUdeviceptr cudaRenderPtr = ctx->cuda->importDx12Buffer(
            renderBuf->getSharedHandle(),
            static_cast<size_t>(count) * sizeof(compute::RenderParticle),
            &extMem
        );

        // 3. Счетчик рендера
        CUdeviceptr cudaRenderCount = 0;
        cuMemAlloc(&cudaRenderCount, sizeof(uint32_t));
        cuMemsetD32(cudaRenderCount, 0, 1);

        // 4. Payload для ExtractionNode
        base.rp.renderBuffer       = cudaRenderPtr;
        base.rp.renderCount        = cudaRenderCount;
        base.rp.maxRenderParticles = count;
        base.rp.decimationFactor   = 1;

        // 5. Граф симуляции
        compute::ParticleSlice slice = ctx->sim->allocParticleSlice(count);
        compute::SimDataBundle bundle{};
        bundle.particles = slice;
        
        base.graphId = ctx->sim->createGraph(bundle, name);
        base.graph = ctx->sim->getGraph(base.graphId);

        // 6. Bindless-индекс для рендера
        rhi::bindlessIndex srvIdx = ctx->device->getRegistry()->allocate();
        ctx->device->getRegistry()->createSrvBuffer(
            ctx->device->getNativeDevice(),
            renderBuf->getNative(),
            count, 
            sizeof(compute::RenderParticle), 
            srvIdx
        );

        // 7. Компоненты ECS
        CudaParticleRenderComponent renderComp{};
        renderComp.renderBuffer    = renderBuf;
        renderComp.cudaExtMem      = extMem;
        renderComp.cudaRenderBuf   = cudaRenderPtr;
        renderComp.cudaRenderCount = cudaRenderCount;
        renderComp.srvIndex        = srvIdx.index;
        renderComp.maxParticles    = count;
        renderComp.particleSize    = size;
        reg.emplace<CudaParticleRenderComponent>(base.entity, renderComp);

        scene::LagrangianSimulationComponent simComp{};
        simComp.graphId = base.graphId;
        simComp.data    = bundle;
        reg.emplace<scene::LagrangianSimulationComponent>(base.entity, simComp);

        return base;
    }

    // =========================================================================
    // Обычные CPU Частицы (Без изменений)
    // =========================================================================
    entt::entity ParticleSystemManager::spawnBoxEmitter(entt::registry& registry, uint32_t count, 
                                 DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max, float size) {
        
        auto entity = registry.create();
        std::string bufferName = "ParticleSystem_" + std::to_string(static_cast<uint32_t>(entity));

        renderer::bufferDesc pDesc = renderer::bufferDesc::structured(count, sizeof(ParticleGPU));
        pDesc.isUAV = true; 
        
        rhi::gpuBuffer* pBuffer = ctx->renderer->getRtManager()->getPersistentBuffer(pDesc, bufferName);

        rhi::bindlessIndex srvIdx = ctx->device->getRegistry()->allocate();
        ctx->device->getRegistry()->createSrvBuffer(
            ctx->device->getNativeDevice(), pBuffer->getNative(), count, sizeof(ParticleGPU), srvIdx
        );

        ParticleRenderComponent render{};
        render.renderBuffer = pBuffer;
        render.srvIndex = srvIdx.index;
        render.maxParticles = count;
        render.particleSize = size;
        registry.emplace<ParticleRenderComponent>(entity, render);

        CPUBoxEmitterComponent cpu{};
        cpu.boxMin = min; cpu.boxMax = max; cpu.needsUpdate = true;
        registry.emplace<CPUBoxEmitterComponent>(entity, cpu);

        return entity;
    }

    // =========================================================================
    // Дождь (Обычная кинематика + Коллизии)
    // =========================================================================
    entt::entity ParticleSystemManager::spawnCudaEmitter(entt::registry& registry, uint32_t count, 
                                  DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max, float size,
                                  CUtexObject heightmapCudaTex,
                                  DirectX::XMFLOAT3 terrainMin, DirectX::XMFLOAT3 terrainMax, float terrainScale)
    {
        // 1. Получаем готовую "базу"
        auto base = createCudaParticleBase(registry, count, size, "CudaRainSystem");

        // 2. Навешиваем ноды
        auto* kinNode       = base.graph->addNode<compute::KinematicsNode>();
        auto* collisionNode = base.graph->addNode<compute::CollisionNode>();
        auto* compactNode   = base.graph->addNode<compute::CompactionNode>();
        auto* emitNode      = base.graph->addNode<compute::EmitterNode>();
        auto* extractNode   = base.graph->addNode<compute::ExtractionNode>();

        if (heightmapCudaTex) { collisionNode->setHeightmap(heightmapCudaTex); }
        collisionNode->setTerrainParams(terrainMin, terrainMax, terrainScale);
        
        emitNode->setBounds({min.x, min.y, min.z}, {max.x, max.y, max.z});
        extractNode->setRenderPayload(base.rp);

        // 3. Задаем зависимости
        base.graph->addDependency(kinNode,       collisionNode);
        base.graph->addDependency(collisionNode, compactNode);
        base.graph->addDependency(compactNode,   emitNode);
        base.graph->addDependency(compactNode,   extractNode);

        return base.entity;
    }

    // =========================================================================
    // Эрозия (Специализированный эмиттер + Модификация ландшафта)
    // =========================================================================
    entt::entity ParticleSystemManager::spawnErosionSystem(entt::registry& registry, uint32_t count, 
                                     CUtexObject heightmapTex, 
                                     CUsurfObject heightmapSurf,
                                     uint32_t mapWidth, uint32_t mapHeight, // <-- Новое
                                     DirectX::XMFLOAT3 terrainMin, DirectX::XMFLOAT3 terrainMax,
                                     float size)
    {
        // 1. Получаем готовую "базу"
        auto base = createCudaParticleBase(registry, count, size, "ErosionSystem");

        // 2. Навешиваем ноды эрозии
        auto* erosionNode = base.graph->addNode<compute::ErosionNode>();
        //auto* thermalNode = base.graph->addNode<compute::ThermalErosionNode>();
        auto* compactNode = base.graph->addNode<compute::CompactionNode>();
        auto* emitNode    = base.graph->addNode<compute::ErosionEmitterNode>();
        auto* extractNode = base.graph->addNode<compute::ExtractionNode>(); // Можно отключить, если не хочешь рендерить капли

        erosionNode->setSurface(heightmapTex, heightmapSurf, mapWidth, mapHeight);
        erosionNode->setTerrainParams(terrainMin, terrainMax); // Предполагается, что ErosionNode принимает этот метод

        //thermalNode->setSurface(heightmapSurf, mapWidth, mapHeight);

        emitNode->setHeightmap(heightmapTex);
        emitNode->setSpawnArea(terrainMin, terrainMax); // Предполагается, что ErosionEmitterNode принимает этот метод

        extractNode->setRenderPayload(base.rp);

        // 3. Задаем зависимости (Капля течет/разрушает -> Сохнет(Удаляется) -> Новая спавнится -> Рендер)
        //base.graph->addDependency(erosionNode, thermalNode);
        //base.graph->addDependency(thermalNode, compactNode);
        base.graph->addDependency(erosionNode, compactNode);
        base.graph->addDependency(compactNode, emitNode);
        base.graph->addDependency(compactNode, extractNode);

        return base.entity;
    }

    // =========================================================================
    // Обновление CPU Частиц
    // =========================================================================
    void ParticleSystemManager::update(entt::registry& registry) {
        auto view = registry.view<ParticleRenderComponent, CPUBoxEmitterComponent>();

        bool needUploadWait = false;
        for (auto entity : view) {
            auto& render = view.get<ParticleRenderComponent>(entity);
            auto& cpuSim = view.get<CPUBoxEmitterComponent>(entity);

            if (cpuSim.needsUpdate) {
                std::vector<ParticleGPU> cpuData(render.maxParticles);
                
                std::mt19937 rng(static_cast<uint32_t>(entity)); 
                std::uniform_real_distribution<float> distX(cpuSim.boxMin.x, cpuSim.boxMax.x);
                std::uniform_real_distribution<float> distY(cpuSim.boxMin.y, cpuSim.boxMax.y);
                std::uniform_real_distribution<float> distZ(cpuSim.boxMin.z, cpuSim.boxMax.z);

                for (uint32_t i = 0; i < render.maxParticles; ++i) {
                    cpuData[i].position = { distX(rng), distY(rng), distZ(rng) };
                    cpuData[i].life = 1.0f; 
                }

                ctx->renderer->getStager()->uploadBuffer(
                    render.renderBuffer, 
                    cpuData.data(), 
                    cpuData.size() * sizeof(ParticleGPU)
                );
                
                cpuSim.needsUpdate = false;
                needUploadWait = true;
            }
        }

        if (needUploadWait) {
            ctx->renderer->getStager()->submitAndWait();
        }
    }
}
