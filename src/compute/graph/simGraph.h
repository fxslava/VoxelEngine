#pragma once
#include "compute/graph/iSimNode.h"
#include <vector>
#include <memory>
#include <iostream>
#include <cuda.h>

namespace compute {

    class SimGraph {
    private:
        std::string graphName;
        std::vector<std::unique_ptr<iSimNode>> nodes;
        CudaManager* cudaManager = nullptr;

        CUgraph     currentGraph    = nullptr;
        CUgraphExec executableGraph = nullptr;

        SimDataBundle m_bundle{};

        // Вспомогательный метод для человекочитаемого вывода ошибок Driver API
        void logCudaError(CUresult res, const char* contextMsg) {
            const char* errName = nullptr;
            const char* errStr  = nullptr;
            cuGetErrorName(res, &errName);
            cuGetErrorString(res, &errStr);
            std::cerr << "[SimGraph Error] " << contextMsg << ": "
                      << (errName ? errName : "Unknown") << " - "
                      << (errStr  ? errStr  : "No details") << std::endl;
        }

    public:
        std::string getName() const { return graphName; }

        SimGraph(std::string name) : graphName(std::move(name)) {}

        // Принимает bundle снаружи — граф не владеет памятью частиц
        void initialize(CudaManager* cuda, SimDataBundle bundle) {
            cudaManager = cuda;
            m_bundle    = bundle;
        }

        template<typename T, typename... Args>
        T* addNode(Args&&... args) {
            auto node = std::make_unique<T>(std::forward<Args>(args)...);

            // Инициализируем ноду сразу при добавлении
            if (!node->initialize(cudaManager)) {
                std::cerr << "[SimGraph] Failed to initialize node: " << node->getName() << "\n";
                return nullptr;
            }

            T* ptr = node.get();
            nodes.push_back(std::move(node));
            return ptr;
        }

        // Запекаем граф один раз. m_bundle.particles.frame == 0 при первом вызове.
        bool bake(float dt) {
            if (executableGraph) { cuGraphExecDestroy(executableGraph); executableGraph = nullptr; }
            if (currentGraph)    { cuGraphDestroy(currentGraph);        currentGraph    = nullptr; }

            CUresult res = cuGraphCreate(&currentGraph, 0);
            if (res != CUDA_SUCCESS) {
                logCudaError(res, "Failed to create CUgraph");
                return false;
            }

            // Линейное построение зависимостей (Node1 -> Node2 -> Node3 -> ...)
            std::vector<CUgraphNode> currentDeps;
            for (auto& node : nodes) {
                CUgraphNode newNode = node->buildGraphNode(currentGraph, currentDeps, m_bundle, dt);
                if (newNode) {
                    currentDeps.clear();
                    currentDeps.push_back(newNode);
                }
            }

            // CUDA 12/13: трёхаргументная версия
            res = cuGraphInstantiate(&executableGraph, currentGraph, 0);
            if (res != CUDA_SUCCESS) {
                logCudaError(res, "Failed to instantiate executable graph");
                return false;
            }

            return true;
        }

        void launch(CUstream stream) {
            if (executableGraph)
                cuGraphLaunch(executableGraph, stream);
        }

        // Инкрементирует frame перед обходом нод — ноды видят актуальный ping-pong индекс
        void updateRuntimeParams(float dt) {
            if (!executableGraph) return;
            m_bundle.particles.frame++;
            for (auto& node : nodes)
                node->updateRuntimeParams(executableGraph, m_bundle, dt);
        }

        void destroy() {
            if (executableGraph) { cuGraphExecDestroy(executableGraph); executableGraph = nullptr; }
            if (currentGraph)    { cuGraphDestroy(currentGraph);        currentGraph    = nullptr; }
            nodes.clear();
        }
    };

} // namespace compute
