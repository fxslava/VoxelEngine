#pragma once
#include "compute/graph/iSimNode.h" // Убедись, что путь правильный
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
        
        CUgraph currentGraph = nullptr;
        CUgraphExec executableGraph = nullptr;

        ParticleSoA particleData{};
        EnvironmentPayload envData{};

        // Вспомогательный метод для человекочитаемого вывода ошибок Driver API
        void logCudaError(CUresult res, const char* contextMsg) {
            const char* errName = nullptr;
            const char* errStr = nullptr;
            cuGetErrorName(res, &errName);
            cuGetErrorString(res, &errStr);
            std::cerr << "[SimGraph Error] " << contextMsg << ": " 
                      << (errName ? errName : "Unknown") << " - " 
                      << (errStr ? errStr : "No details") << std::endl;
        }

    public:
        std::string getName() const { return graphName; }

        SimGraph(std::string name) : graphName(name) {}

        void initialize(CudaManager* cuda) { 
            cudaManager = cuda; 
        }
        
        void setParticles(const ParticleSoA& p) { particleData = p; }
        void setEnvironment(const EnvironmentPayload& env) { envData = env; }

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

        // Передаем dt снаружи, чтобы не хардкодить
        bool bake(float dt) {
            if (executableGraph) { cuGraphExecDestroy(executableGraph); executableGraph = nullptr; }
            if (currentGraph) { cuGraphDestroy(currentGraph); currentGraph = nullptr; }

            CUresult res = cuGraphCreate(&currentGraph, 0);
            if (res != CUDA_SUCCESS) {
                logCudaError(res, "Failed to create CUgraph");
                return false;
            }

            std::vector<CUgraphNode> currentDeps;
            
            // Линейное построение зависимостей (Node1 -> Node2 -> Node3)
            for (auto& node : nodes) {
                CUgraphNode newNode = node->buildGraphNode(currentGraph, currentDeps, particleData, envData, dt);
                
                // Цепляем зависимость, только если узел реально добавился
                if (newNode) {
                    currentDeps.clear();
                    currentDeps.push_back(newNode);
                }
            }

            // НОВАЯ СИГНАТУРА ДЛЯ CUDA 12/13 (Всего 3 аргумента)
            res = cuGraphInstantiate(&executableGraph, currentGraph, 0);
            if (res != CUDA_SUCCESS) {
                logCudaError(res, "Failed to instantiate executable graph");
                return false;
            }
            
            return true;
        }

        void launch(CUstream stream) {
            if (executableGraph) {
                // Запускаем скомпилированный граф без оверхеда на CPU
                cuGraphLaunch(executableGraph, stream);
            }
        }

        void updateRuntimeParams(float dt) {
            if (!executableGraph) return;
            
            for (auto& node : nodes) {
                node->updateRuntimeParams(executableGraph, particleData, envData, dt);
            }
        }

        void destroy() {
            if (executableGraph) { cuGraphExecDestroy(executableGraph); executableGraph = nullptr; }
            if (currentGraph) { cuGraphDestroy(currentGraph); currentGraph = nullptr; }
            nodes.clear();
        }
    };

} // namespace compute