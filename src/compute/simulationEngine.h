#pragma once
#include "compute/cudaManager.h"
#include <entt/entt.hpp>

namespace compute {

    class SimulationEngine {
    private:
        CudaManager* cuda = nullptr;
        
        // TODO: Здесь будут глобальные семафоры (ID3D12Fence <-> CUexternalSemaphore)
        // для синхронизации кадров между DX12 и CUDA.

    public:
        bool initialize(CudaManager* cudaManager) {
            cuda = cudaManager;
            return cuda != nullptr && cuda->isAvailable();
        }

        void destroy() {
            // Очистка глобальных ресурсов симуляции
        }

        void update(entt::registry& registry, float dt) {
            if (!cuda || !cuda->isAvailable()) return;

            CUstream stream = cuda->getMainStream();

            // 1. TODO: Wait for DX12 Fence (ждем пока рендер освободит буферы)

            // 2. Итерация по всем системам частиц
            /*
            auto view = registry.view<scene::LagrangianSimulationComponent>();
            for (auto entity : view) {
                auto& sim = view.get<scene::LagrangianSimulationComponent>(entity);
                
                if (!sim.isGraphBaked) {
                    sim.graph.bake();
                    sim.isGraphBaked = true;
                }

                // Запускаем весь пайплайн частиц одним вызовом
                sim.graph.launch(stream);
            }
            */

            // 3. TODO: Signal DX12 Fence (говорим рендеру, что частицы сдвинуты)
        }
    };

}