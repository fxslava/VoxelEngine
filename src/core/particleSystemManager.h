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

    public:
        void initialize(EngineContext* context) {
            ctx = context;
        }

        entt::entity spawnBoxEmitter(entt::registry& registry, uint32_t count, 
                                     DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max, 
                                     float size = 0.05f) {
            
            auto entity = registry.create();

            // 1. Генерируем уникальное имя для rtManager
            std::string bufferName = "ParticleSystem_" + std::to_string(static_cast<uint32_t>(entity));

            // 2. Просим персистентный буфер у renderTargetManager
            renderer::bufferDesc pDesc = renderer::bufferDesc::structured(count, sizeof(ParticleGPU));
            pDesc.isUAV = true; // Для CUDA в будущем
            
            rhi::gpuBuffer* pBuffer = ctx->renderer->getRtManager()->getPersistentBuffer(pDesc, bufferName);

            // 3. Выделяем Bindless-индекс
            rhi::bindlessIndex srvIdx = ctx->device->getRegistry()->allocate();
            ctx->device->getRegistry()->createSrvBuffer(
                ctx->device->getNativeDevice(), 
                pBuffer->getNative(), 
                count, 
                sizeof(ParticleGPU), 
                srvIdx
            );

            // 4. Вешаем компоненты
            ParticleRenderComponent render{};
            render.renderBuffer = pBuffer;
            render.srvIndex = srvIdx.index;
            render.maxParticles = count;
            render.particleSize = size;
            registry.emplace<ParticleRenderComponent>(entity, render);

            CPUBoxEmitterComponent cpu{};
            cpu.boxMin = min;
            cpu.boxMax = max;
            cpu.needsUpdate = true;
            registry.emplace<CPUBoxEmitterComponent>(entity, cpu);

            return entity;
        }

        // [ИЗМЕНЕНО] Добавили параметры ландшафта в конец
        entt::entity spawnCudaEmitter(entt::registry& registry, uint32_t count, 
                                      DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max, 
                                      float size,
                                      rhi::gpuTexture* heightmapTex,         // [NEW]
                                      DirectX::XMFLOAT3 terrainMin,          // [NEW]
                                      DirectX::XMFLOAT3 terrainMax,          // [NEW]
                                      float terrainScale)                    // [NEW]
        {
            
            auto entity = registry.create();
            std::string name = "CudaParticleSystem_" + std::to_string(static_cast<uint32_t>(entity));

            // 1. Shared DX12 буфер (Используем твою новую сигнатуру: uav=true, isShared=true)
            renderer::bufferDesc rDesc = renderer::bufferDesc::structured(count, sizeof(compute::RenderParticle), true, true);
            rhi::gpuBuffer* renderBuf = ctx->renderer->getRtManager()->getPersistentBuffer(rDesc, name + "_Render");

            // 2. Импорт памяти в CUDA
            // ВАЖНО: Убедись, что importDx12Buffer принимает третий аргумент (CUexternalMemory*)
            CUexternalMemory extMem = nullptr;
            CUdeviceptr cudaRenderPtr = ctx->cuda->importDx12Buffer(
                renderBuf->getSharedHandle(),
                static_cast<size_t>(count) * sizeof(compute::RenderParticle),
                &extMem
            );

            // 3. Выделяем счетчик для рендера в "чистой" памяти CUDA
            CUdeviceptr cudaRenderCount = 0;
            cuMemAlloc(&cudaRenderCount, sizeof(uint32_t));
            cuMemsetD32(cudaRenderCount, 0, 1);

            // 4. Формируем Payload для ExtractionNode
            compute::RenderPayload rp{};
            rp.renderBuffer       = cudaRenderPtr;
            rp.renderCount        = cudaRenderCount;
            rp.maxRenderParticles = count;
            rp.decimationFactor   = 1;

            // 5. Выделяем слайс памяти пула и создаем граф симуляции
            compute::ParticleSlice slice = ctx->sim->allocParticleSlice(count);
            compute::SimDataBundle bundle{};
            bundle.particles = slice;
            
            uint32_t graphId = ctx->sim->createGraph(bundle, name);
            compute::SimGraph* graph = ctx->sim->getGraph(graphId);

            // 6. Собираем ноды графа
            auto* kinNode      = graph->addNode<compute::KinematicsNode>();

            auto* collisionNode = graph->addNode<compute::CollisionNode>();
            if (heightmapTex) {
                collisionNode->setHeightmap(heightmapTex);
            }
            collisionNode->setTerrainParams(terrainMin, terrainMax, terrainScale);

            auto* compactNode  = graph->addNode<compute::CompactionNode>();

            auto* emitNode  = graph->addNode<compute::EmitterNode>();
            emitNode->setBounds({min.x, min.y, min.z}, {max.x, max.y, max.z});

            auto* extractNode = graph->addNode<compute::ExtractionNode>();
            extractNode->setRenderPayload(rp);

            // 7. Устанавливаем зависимости между нодами
            // Kinematics → Collision → Compaction → Emitter
            //                                     → Extraction
            graph->addDependency(kinNode,     collisionNode);
            graph->addDependency(collisionNode, compactNode);
            graph->addDependency(compactNode, emitNode);
            graph->addDependency(compactNode, extractNode);

            // 8. Регистрируем буфер в Bindless-куче для DX12 рендера
            rhi::bindlessIndex srvIdx = ctx->device->getRegistry()->allocate();
            ctx->device->getRegistry()->createSrvBuffer(
                ctx->device->getNativeDevice(),
                renderBuf->getNative(),
                count, 
                sizeof(compute::RenderParticle), 
                srvIdx
            );

            // 9. Вешаем компоненты на Entity
            CudaParticleRenderComponent renderComp{};
            renderComp.renderBuffer    = renderBuf;
            renderComp.cudaExtMem      = extMem;
            renderComp.cudaRenderBuf   = cudaRenderPtr;
            renderComp.cudaRenderCount = cudaRenderCount;
            renderComp.srvIndex        = srvIdx.index;
            renderComp.maxParticles    = count;
            renderComp.particleSize    = size;
            registry.emplace<CudaParticleRenderComponent>(entity, renderComp);

            scene::LagrangianSimulationComponent simComp{};
            simComp.graphId = graphId;
            simComp.data    = bundle;
            registry.emplace<scene::LagrangianSimulationComponent>(entity, simComp);

            return entity;
        }

        void update(entt::registry& registry) {
            auto view = registry.view<ParticleRenderComponent, CPUBoxEmitterComponent>();

            bool needUploadWait = false;
            for (auto entity : view) {
                auto& render = view.get<ParticleRenderComponent>(entity);
                auto& cpuSim = view.get<CPUBoxEmitterComponent>(entity);

                if (cpuSim.needsUpdate) {
                    std::vector<ParticleGPU> cpuData(render.maxParticles);
                    
                    std::mt19937 rng(static_cast<uint32_t>(entity)); // Сид на основе ID сущности
                    std::uniform_real_distribution<float> distX(cpuSim.boxMin.x, cpuSim.boxMax.x);
                    std::uniform_real_distribution<float> distY(cpuSim.boxMin.y, cpuSim.boxMax.y);
                    std::uniform_real_distribution<float> distZ(cpuSim.boxMin.z, cpuSim.boxMax.z);

                    for (uint32_t i = 0; i < render.maxParticles; ++i) {
                        cpuData[i].position = { distX(rng), distY(rng), distZ(rng) };
                        cpuData[i].life = 1.0f; // Делаем частицу видимой
                    }

                    // Копируем данные в персистентный буфер через Stager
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
	            // Если была заливка данных, ждем её завершения
	            ctx->renderer->getStager()->submitAndWait();
            }
        }
    };
}
