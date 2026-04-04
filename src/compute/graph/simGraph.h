#pragma once
#include "iSimNode.h"
#include <vector>
#include <memory>
#include <iostream>

namespace compute {

    class SimGraph {
    private:
        std::vector<std::unique_ptr<iSimNode>> nodes;
        CudaManager* cudaManager = nullptr;
        
        CUgraph currentGraph = nullptr;
        CUgraphExec executableGraph = nullptr;

        ParticleSoA particleData{};
        EnvironmentPayload envData{};

    public:
        void initialize(CudaManager* cuda) { cudaManager = cuda; }
        
        void setParticles(const ParticleSoA& p) { particleData = p; }
        void setEnvironment(const EnvironmentPayload& env) { envData = env; }

        template<typename T, typename... Args>
        T* addNode(Args&&... args) {
            auto node = std::make_unique<T>(std::forward<Args>(args)...);
            node->initialize(cudaManager);
            T* ptr = node.get();
            nodes.push_back(std::move(node));
            return ptr;
        }

        bool bake() {
            if (executableGraph) { cuGraphExecDestroy(executableGraph); executableGraph = nullptr; }
            if (currentGraph) { cuGraphDestroy(currentGraph); currentGraph = nullptr; }

            cuGraphCreate(&currentGraph, 0);

            std::vector<CUgraphNode> currentDeps;
            
            // Линейное построение зависимостей (Node1 -> Node2 -> Node3)
            for (auto& node : nodes) {
                // Hardcode dt для запекания. В будущем можно передавать через параметры ядра (CUDA Graph Node Params Update)
                CUgraphNode newNode = node->buildGraphNode(currentGraph, currentDeps, particleData, envData, 0.016f);
                currentDeps.clear();
                if (newNode) currentDeps.push_back(newNode);
            }

            CUgraphNode errorNode;
            char logBuffer[1024];
            if (cuGraphInstantiate(&executableGraph, currentGraph, &errorNode, logBuffer, sizeof(logBuffer)) != CUDA_SUCCESS) {
                std::cerr << "[SimGraph] Failed to instantiate graph! Log: " << logBuffer << "\n";
                return false;
            }
            return true;
        }

        void launch(CUstream stream) {
            if (executableGraph) {
                cuGraphLaunch(executableGraph, stream);
            }
        }

        void destroy() {
            if (executableGraph) { cuGraphExecDestroy(executableGraph); executableGraph = nullptr; }
            if (currentGraph) { cuGraphDestroy(currentGraph); currentGraph = nullptr; }
            nodes.clear();
        }
    };

}