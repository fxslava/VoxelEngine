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

        // Store the node handle after creation so its parameters can be updated
        CUgraphNode m_graphNode = nullptr;

    public:
        iSimNode(const std::string& name) : nodeName(name) {}
        virtual ~iSimNode() = default;

        virtual bool initialize(CudaManager* cuda) = 0;

        virtual CUgraphNode buildGraphNode(
            CUgraph graph,
            const std::vector<CUgraphNode>& dependencies,
            const SimDataBundle& bundle,
            float deltaTime) = 0;

        // Hot parameter update without re-baking.
        // Called every frame after SimGraph::updateRuntimeParams increments the frame.
        virtual void updateRuntimeParams(
            CUgraphExec execGraph,
            const SimDataBundle& bundle,
            float dt) = 0;

        const std::string& getName() const { return nodeName; }

        void setKernelDirect(CUfunction k) { kernel = k; }
    };

}
