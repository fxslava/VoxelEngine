#pragma once
#include "compute/cudaManager.h"
#include "compute/graph/simGraph.h" // Для доступа к методам графа
#include "scene/simComponents.h"
#include <entt/entt.hpp>
#include <iostream>

namespace compute {

    class SimulationEngine {
    private:
        CudaManager* cuda = nullptr;
        CUexternalSemaphore sharedFence = nullptr;

        std::vector<std::unique_ptr<SimGraph>> activeGraphs;
        std::vector<uint32_t> freeGraphIds;

    public:
        bool initialize(CudaManager* cudaManager) {
            cuda = cudaManager;
            return cuda != nullptr && cuda->isAvailable();
        }

        uint32_t createGraph(const std::string& name = "UnnamedGraph") {
            uint32_t id;
            if (!freeGraphIds.empty()) {
                id = freeGraphIds.back();
                freeGraphIds.pop_back();
                activeGraphs[id] = std::make_unique<SimGraph>(name);
            } else {
                id = static_cast<uint32_t>(activeGraphs.size());
                activeGraphs.push_back(std::make_unique<SimGraph>(name));
            }
            
            activeGraphs[id]->initialize(cuda);
            return id;
        }

        SimGraph* getGraph(uint32_t id) {
            if (id < activeGraphs.size()) {
                return activeGraphs[id].get();
            }
            return nullptr;
        }

        // Регистрация DX12 Fence. Вызывается один раз при инициализации рендера.
        bool registerSyncFence(HANDLE fenceSharedHandle) {
            if (!cuda) return false;
            sharedFence = cuda->importDx12Fence(fenceSharedHandle);
            return sharedFence != nullptr;
        }

        void destroy() {
            if (sharedFence) {
                cuDestroyExternalSemaphore(sharedFence);
                sharedFence = nullptr;
            }
            // Очистка остальных глобальных ресурсов
            activeGraphs.clear();
        }

        void destroyGraph(uint32_t id) {
            if (id < activeGraphs.size() && activeGraphs[id]) {
                activeGraphs[id]->destroy();
                activeGraphs[id].reset(); // Освобождаем память
                freeGraphIds.push_back(id); // Возвращаем ID в пул
            }
        }

        // Обновление симуляции. 
        // waitValue - значение Fence, которое мы ждем от DX12 (рендер предыдущего кадра завершен).
        // signalValue - значение Fence, которое мы сигнализируем DX12 (симуляция завершена, можно рисовать).
        void update(entt::registry& registry, float dt, uint64_t waitValue, uint64_t signalValue) {
            if (!cuda || !cuda->isAvailable()) return;

            CUstream stream = cuda->getMainStream();

            // 1. Ждем, пока DX12 освободит буферы (асинхронно на GPU)
            if (sharedFence && waitValue > 0) {
                CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS waitParams = {};
                waitParams.params.fence.value = waitValue;
                
                // Ставим барьер в CUDA stream. Все последующие операции в stream 
                // не начнутся, пока DX12 не просигнализирует этот waitValue.
                cuWaitExternalSemaphoresAsync(&sharedFence, &waitParams, 1, stream);
            }

            // 2. Итерация по всем системам частиц (ECS)
            auto view = registry.view<scene::LagrangianSimulationComponent>();
            for (auto entity : view) {
                auto& simComp = view.get<scene::LagrangianSimulationComponent>(entity);
                if (simComp.graphId == 0xFFFFFFFF) continue;

                SimGraph* graph = getGraph(simComp.graphId);
                if (!graph) continue;

                if (!simComp.isGraphBaked) {
                    // Запекаем один раз!
                    graph->bake(dt); 
                    simComp.isGraphBaked = true;
                } else {
                    // ГОРЯЧЕЕ ОБНОВЛЕНИЕ ПАРАМЕТРОВ (без перезапекания)
                    graph->updateRuntimeParams(dt);
                }

                graph->launch(stream);
            }

            // 3. Сигнализируем DX12, что мы закончили модифицировать буферы
            if (sharedFence && signalValue > 0) {
                CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sigParams = {};
                sigParams.params.fence.value = signalValue;
                
                // Ставим сигнал в CUDA stream. Когда все графы отработают, 
                // CUDA пнет Fence, и DX12 Graphic Queue сможет начать отрисовку.
                cuSignalExternalSemaphoresAsync(&sharedFence, &sigParams, 1, stream);
            }
        }
    };

}