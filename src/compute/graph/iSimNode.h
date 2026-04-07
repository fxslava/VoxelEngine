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
            const SimDataBundle& bundle,
            float deltaTime) = 0;

        // Горячее обновление параметров без перезапекания.
        // Вызывается каждый кадр после SimGraph::updateRuntimeParams инкрементирует frame.
        virtual void updateRuntimeParams(
            CUgraphExec execGraph,
            const SimDataBundle& bundle,
            float dt) = 0;

        const std::string& getName() const { return nodeName; }

        void setKernelDirect(CUfunction k) { kernel = k; }
    };

}
