#pragma once
#include "compute/graph/iSimNode.h"
#include <vector>
#include <memory>
#include <unordered_map>
#include <unordered_set>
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

        // Явный граф зависимостей: dependent → [dependencies]
        // Ключ — нода, значение — список нод, которые должны завершиться перед ней.
        std::unordered_map<iSimNode*, std::vector<iSimNode*>> dependencyMap;

        // Топологический порядок для updateRuntimeParams (заполняется при bake)
        std::vector<iSimNode*> sortedNodes;

        void logCudaError(CUresult res, const char* contextMsg) {
            const char* errName = nullptr;
            const char* errStr  = nullptr;
            cuGetErrorName(res, &errName);
            cuGetErrorString(res, &errStr);
            std::cerr << "[SimGraph Error] " << contextMsg << ": "
                      << (errName ? errName : "Unknown") << " - "
                      << (errStr  ? errStr  : "No details") << std::endl;
        }

        // Топологическая сортировка (Kahn's algorithm).
        // Возвращает false при обнаружении цикла.
        bool topologicalSort(std::vector<iSimNode*>& sorted) const {
            // Строим in-degree и adjacency (dependency → dependents)
            std::unordered_map<iSimNode*, int> inDegree;
            std::unordered_map<iSimNode*, std::vector<iSimNode*>> dependents;

            for (auto& n : nodes) {
                inDegree[n.get()] = 0;
            }

            for (auto& [dependent, deps] : dependencyMap) {
                inDegree[dependent] = static_cast<int>(deps.size());
                for (auto* dep : deps) {
                    dependents[dep].push_back(dependent);
                }
            }

            // Seed: ноды без входящих зависимостей
            std::vector<iSimNode*> queue;
            for (auto& n : nodes) {
                if (inDegree[n.get()] == 0)
                    queue.push_back(n.get());
            }

            sorted.clear();
            while (!queue.empty()) {
                iSimNode* current = queue.back();
                queue.pop_back();
                sorted.push_back(current);

                for (auto* dep : dependents[current]) {
                    if (--inDegree[dep] == 0)
                        queue.push_back(dep);
                }
            }

            return sorted.size() == nodes.size();
        }

    public:
        std::string getName() const { return graphName; }

        SimGraph(std::string name) : graphName(std::move(name)) {}

        void initialize(CudaManager* cuda, SimDataBundle bundle) {
            cudaManager = cuda;
            m_bundle    = bundle;
        }

        template<typename T, typename... Args>
        T* addNode(Args&&... args) {
            auto node = std::make_unique<T>(std::forward<Args>(args)...);

            if (!node->initialize(cudaManager)) {
                std::cerr << "[SimGraph] Failed to initialize node: " << node->getName() << "\n";
                return nullptr;
            }

            T* ptr = node.get();
            nodes.push_back(std::move(node));
            return ptr;
        }

        // Устанавливает зависимость: dependent выполняется ПОСЛЕ dependency.
        // Вызывается снаружи (particleSystemManager / SimulationEngine).
        void addDependency(iSimNode* dependency, iSimNode* dependent) {
            dependencyMap[dependent].push_back(dependency);
        }

        bool bake(float dt) {
            if (executableGraph) { cuGraphExecDestroy(executableGraph); executableGraph = nullptr; }
            if (currentGraph)    { cuGraphDestroy(currentGraph);        currentGraph    = nullptr; }

            CUresult res = cuGraphCreate(&currentGraph, 0);
            if (res != CUDA_SUCCESS) {
                logCudaError(res, "Failed to create CUgraph");
                return false;
            }

            // Топологическая сортировка для определения порядка построения
            if (!topologicalSort(sortedNodes)) {
                std::cerr << "[SimGraph] Dependency cycle detected in graph '" << graphName << "'!\n";
                return false;
            }

            // Маппинг iSimNode* → CUgraphNode для разрешения зависимостей
            std::unordered_map<iSimNode*, CUgraphNode> builtNodes;

            for (auto* node : sortedNodes) {
                // Собираем CUgraphNode зависимостей для данной ноды
                std::vector<CUgraphNode> cudaDeps;
                auto it = dependencyMap.find(node);
                if (it != dependencyMap.end()) {
                    for (auto* dep : it->second) {
                        auto jt = builtNodes.find(dep);
                        if (jt != builtNodes.end())
                            cudaDeps.push_back(jt->second);
                    }
                }

                CUgraphNode graphNode = node->buildGraphNode(currentGraph, cudaDeps, m_bundle, dt);
                if (graphNode)
                    builtNodes[node] = graphNode;
            }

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

        void updateRuntimeParams(float dt) {
            if (!executableGraph) return;
            m_bundle.particles.frame++;
            for (auto* node : sortedNodes)
                node->updateRuntimeParams(executableGraph, m_bundle, dt);
        }

        void destroy() {
            if (executableGraph) { cuGraphExecDestroy(executableGraph); executableGraph = nullptr; }
            if (currentGraph)    { cuGraphDestroy(currentGraph);        currentGraph    = nullptr; }
            nodes.clear();
            dependencyMap.clear();
            sortedNodes.clear();
        }
    };

} // namespace compute
