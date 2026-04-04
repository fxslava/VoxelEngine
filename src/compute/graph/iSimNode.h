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

    public:
        iSimNode(const std::string& name) : nodeName(name) {}
        virtual ~iSimNode() = default;

        virtual bool initialize(CudaManager* cuda) = 0;

        // Строит узел внутри переданного графа и возвращает его хэндл
        virtual CUgraphNode buildGraphNode(
            CUgraph graph, 
            const std::vector<CUgraphNode>& dependencies, 
            const ParticleSoA& particles, 
            const EnvironmentPayload& env,
            float deltaTime
        ) = 0;

        const std::string& getName() const { return nodeName; }
    };

}