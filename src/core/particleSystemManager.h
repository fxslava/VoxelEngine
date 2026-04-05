#pragma once
#include <entt/entt.hpp>
#include <string>
#include <vector>
#include <random>
#include "scene/components.h"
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

        void update(entt::registry& registry) {
            auto view = registry.view<ParticleRenderComponent, CPUBoxEmitterComponent>();
            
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
                }
            }
            
            // Если была заливка данных, ждем её завершения
            ctx->renderer->getStager()->submitAndWait();
        }
    };
}
