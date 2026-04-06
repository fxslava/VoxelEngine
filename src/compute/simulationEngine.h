#pragma once
#include "compute/cudaManager.h"
#include "compute/graph/simGraph.h"
#include "scene/simComponents.h"
#include <entt/entt.hpp>
#include <iostream>

namespace compute {

    // Единый CUDA-аллокатор для всех систем частиц.
    // Выдаёт слайсы (ParticleSlice) из одного большого cuMemAlloc.
    // Свободные слоты ВНУТРИ слайса отслеживаются GPU через compactedCount —
    // CPU-side free list для частиц не нужен.
    class CudaParticlePool {
    private:
        CUdeviceptr pool     = 0;
        size_t      capacity = 0;  // байт
        size_t      head     = 0;  // bump pointer в байтах

        // Консервативный резерв CUB temp на слайс (реальный размер ~40-80 КБ для 10M).
        // CompactionNode уточняет cubTempBytes через dry run при необходимости.
        static constexpr size_t CUB_TEMP_RESERVE = 1u << 20; // 1 МБ
        static constexpr size_t ALIGN            = 256;

        static size_t alignUp(size_t v) { return (v + ALIGN - 1) & ~(ALIGN - 1); }

    public:
        bool initialize(CudaManager* /*cuda*/, uint32_t maxTotalParticles) {
            // 72 байт/частицу (4×float4 ping-pong + 2×uint32 scratch) + CUB overhead на слайс
            capacity = (size_t)maxTotalParticles * 72 + CUB_TEMP_RESERVE * 16;
            CUresult res = cuMemAlloc(&pool, capacity);
            if (res != CUDA_SUCCESS) {
                std::cerr << "[CudaParticlePool] cuMemAlloc failed (" << capacity << " bytes)\n";
                return false;
            }
            cuMemsetD8(pool, 0, capacity);
            return true;
        }

        // Выделяет слайс для одной системы частиц (bump allocator).
        // Возвращает ParticleSlice с нулевыми positions при нехватке памяти.
        ParticleSlice alloc(uint32_t count) {
            ParticleSlice slice{};
            slice.count = count;
            slice.frame = 0;

            size_t pos_sz    = alignUp((size_t)count * 16); // float4
            size_t vel_sz    = alignUp((size_t)count * 16);
            size_t mask_sz   = alignUp((size_t)count *  4); // uint32
            size_t prefix_sz = alignUp((size_t)count *  4);
            size_t cnt_sz    = alignUp(4);                  // compactedCount (uint32)
            size_t cub_sz    = alignUp(CUB_TEMP_RESERVE);

            // 2 ping-pong × (pos + vel) + mask + prefix + compactedCount + cubTemp
            size_t total = pos_sz * 2 + vel_sz * 2 + mask_sz + prefix_sz + cnt_sz + cub_sz;

            if (head + total > capacity) {
                std::cerr << "[CudaParticlePool] Out of pool memory for " << count << " particles\n";
                return slice; // slice.positions[0] == 0 — признак ошибки
            }

            CUdeviceptr base = pool + head;
            size_t off = 0;

            slice.positions[0]   = base + off; off += pos_sz;
            slice.positions[1]   = base + off; off += pos_sz;
            slice.velocities[0]  = base + off; off += vel_sz;
            slice.velocities[1]  = base + off; off += vel_sz;
            slice.aliveMask      = base + off; off += mask_sz;
            slice.prefixSums     = base + off; off += prefix_sz;
            slice.compactedCount = base + off; off += cnt_sz;
            slice.cubTemp        = base + off;
            slice.cubTempBytes   = CUB_TEMP_RESERVE;

            head += total;
            return slice;
        }

        // Bump-аллокатор: рекламация отдельных слайсов не реализована.
        // Полный сброс — через destroy()+initialize().
        void free(ParticleSlice) { /* no-op */ }

        void destroy() {
            if (pool) { cuMemFree(pool); pool = 0; }
            head = 0;
        }
    };

    class SimulationEngine {
    private:
        CudaManager* cuda = nullptr;
        CUexternalSemaphore sharedFence = nullptr;

        std::vector<std::unique_ptr<SimGraph>> activeGraphs;
        std::vector<uint32_t> freeGraphIds;

        CudaParticlePool particlePool;

    public:
        bool initialize(CudaManager* cudaManager, uint32_t maxTotalParticles = 10'000'000) {
            cuda = cudaManager;
            if (!cuda || !cuda->isAvailable()) return false;
            return particlePool.initialize(cuda, maxTotalParticles);
        }

        // Аллоцирует слайс из пула. Caller заполняет SimDataBundle и передаёт в createGraph.
        ParticleSlice allocParticleSlice(uint32_t count) {
            return particlePool.alloc(count);
        }

        uint32_t createGraph(SimDataBundle bundle, const std::string& name = "UnnamedGraph") {
            uint32_t id;
            if (!freeGraphIds.empty()) {
                id = freeGraphIds.back();
                freeGraphIds.pop_back();
                activeGraphs[id] = std::make_unique<SimGraph>(name);
            } else {
                id = static_cast<uint32_t>(activeGraphs.size());
                activeGraphs.push_back(std::make_unique<SimGraph>(name));
            }

            activeGraphs[id]->initialize(cuda, bundle);
            return id;
        }

        SimGraph* getGraph(uint32_t id) {
            if (id < activeGraphs.size())
                return activeGraphs[id].get();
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
            activeGraphs.clear();
            particlePool.destroy();
        }

        void destroyGraph(uint32_t id) {
            if (id < activeGraphs.size() && activeGraphs[id]) {
                activeGraphs[id]->destroy();
                activeGraphs[id].reset();
                freeGraphIds.push_back(id);
                // Caller возвращает слайс через particlePool.free(simComp.data.particles)
            }
        }

        // Обновление симуляции.
        // waitValue  — значение Fence, которое ждём от DX12 (рендер предыдущего кадра завершён).
        // signalValue — значение Fence, которое сигнализируем DX12 (симуляция завершена).
        void update(entt::registry& registry, float dt, uint64_t waitValue, uint64_t signalValue) {
            if (!cuda || !cuda->isAvailable()) return;

            CUstream stream = cuda->getMainStream();

            // 1. Ждём, пока DX12 освободит буферы (асинхронно на GPU)
            if (sharedFence && waitValue > 0) {
                CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS waitParams = {};
                waitParams.params.fence.value = waitValue;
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
                cuSignalExternalSemaphoresAsync(&sharedFence, &sigParams, 1, stream);
            }
        }
    };

}
