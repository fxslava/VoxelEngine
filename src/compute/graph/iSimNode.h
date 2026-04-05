#pragma once
#include "compute/cudaManager.h"
#include "compute/contracts/simContracts.h"
#include <string>
#include <vector>

namespace compute {

    class iSimNode {
    protected:
        std::string nodeName;
        CUfunction kernel = nullptr;
        
        // Храним хэндл узла после его создания, чтобы обновлять его параметры
        CUgraphNode m_graphNode = nullptr; 

    public:
        iSimNode(const std::string& name) : nodeName(name) {}
        virtual ~iSimNode() = default;

        virtual bool initialize(CudaManager* cuda) = 0;

        virtual CUgraphNode buildGraphNode(
            CUgraph graph, 
            const std::vector<CUgraphNode>& dependencies, 
            const ParticleSoA& particles, 
            const EnvironmentPayload& env,
            float deltaTime) = 0;

        // [NEW] Метод горячего обновления параметров
        virtual void updateRuntimeParams(
            CUgraphExec execGraph, 
            const ParticleSoA& particles, 
            const EnvironmentPayload& env, 
            float dt) = 0;

        const std::string& getName() const { return nodeName; }
    };

}