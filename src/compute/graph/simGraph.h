#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/cudaHelper.h" // Our error-handling helper
#include "core/logger.h"        // spdlog
#include <vector>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <string>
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

        // Explicit dependency graph: dependent → [dependencies]
        // Key — a node; value — the list of nodes that must complete before it.
        std::unordered_map<iSimNode*, std::vector<iSimNode*>> dependencyMap;

        // Topological order for updateRuntimeParams (filled during bake)
        std::vector<iSimNode*> sortedNodes;

        // Topological sort (Kahn's algorithm).
        // Returns false when a cycle is detected.
        bool topologicalSort(std::vector<iSimNode*>& sorted) const {
            // Build in-degree and adjacency (dependency → dependents)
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

            // Seed: nodes with no incoming dependencies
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
                LOG_ERROR("[SimGraph] Failed to initialize node: {}", node->getName());
                return nullptr;
            }

            T* ptr = node.get();
            nodes.push_back(std::move(node));
            return ptr;
        }

        // Sets a dependency: dependent runs AFTER dependency.
        // Called externally (particleSystemManager / SimulationEngine).
        void addDependency(iSimNode* dependency, iSimNode* dependent) {
            dependencyMap[dependent].push_back(dependency);
        }

        bool bake(float dt) {
            if (executableGraph) { CUDA_CHECK(cuGraphExecDestroy(executableGraph)); executableGraph = nullptr; }
            if (currentGraph)    { CUDA_CHECK(cuGraphDestroy(currentGraph));        currentGraph    = nullptr; }

            CUDA_CHECK(cuGraphCreate(&currentGraph, 0));

            // Topological sort to determine build order
            if (!topologicalSort(sortedNodes)) {
                LOG_ERROR("[SimGraph] Dependency cycle detected in graph '{}'!", graphName);
                return false;
            }

            // Map iSimNode* → CUgraphNode for dependency resolution
            std::unordered_map<iSimNode*, CUgraphNode> builtNodes;

            for (auto* node : sortedNodes) {
                // Collect the CUgraphNode dependencies for this node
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

            // Instantiate the executable graph
            CUDA_CHECK(cuGraphInstantiate(&executableGraph, currentGraph, 0));

            LOG_INFO("[SimGraph] Graph '{}' baked successfully with {} nodes.", graphName, sortedNodes.size());
            return true;
        }

        void launch(CUstream stream) {
            if (executableGraph) {
                CUDA_CHECK(cuGraphLaunch(executableGraph, stream));
            }
        }

        void updateRuntimeParams(float dt) {
            if (!executableGraph) return;
            
            m_bundle.particles.frame++;
            
            for (auto* node : sortedNodes) {
                node->updateRuntimeParams(executableGraph, m_bundle, dt);
            }
        }

        void destroy() {
            if (executableGraph) { CUDA_CHECK(cuGraphExecDestroy(executableGraph)); executableGraph = nullptr; }
            if (currentGraph)    { CUDA_CHECK(cuGraphDestroy(currentGraph));        currentGraph    = nullptr; }
            nodes.clear();
            dependencyMap.clear();
            sortedNodes.clear();
            LOG_INFO("[SimGraph] Graph '{}' destroyed.", graphName);
        }
    };

} // namespace compute