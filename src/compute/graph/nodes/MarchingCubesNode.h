#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/svo/mcContracts.h"
#include <cuda.h>
#include <vector>

namespace compute {
class MarchingCubesNode : public iSimNode {
public:
    MarchingCubesNode() : iSimNode("MarchingCubes") {}

    bool initialize(CudaManager* cuda) override {
        CUmodule mod = cuda->loadFatbin("shaders/mc.ptx");
        if (!mod) return false;
        kernel = cuda->getKernel(mod, "mc_generate_kernel");
        return kernel != nullptr;
    }

    void setGpuParamsPtr(CUdeviceptr ptr) { m_gpuParamsPtr = ptr; }

    void setPerChunkCounters(CUdeviceptr counters) { m_perChunkCounters = counters; }

    CUgraphNode buildStandaloneNode(
        CUgraph                         graph,
        const std::vector<CUgraphNode>& deps,
        uint32_t                        chunkIndex
    ) {
        m_chunkIndex = chunkIndex;

        void* args[] = {
            &m_gpuParamsPtr,
            &m_perChunkCounters,
            &m_chunkIndex
        };

        CUDA_KERNEL_NODE_PARAMS nodeParams = {};
        nodeParams.func           = kernel;
        nodeParams.gridDimX       = 4;
        nodeParams.gridDimY       = 4;
        nodeParams.gridDimZ       = 4;
        nodeParams.blockDimX      = 8;
        nodeParams.blockDimY      = 8;
        nodeParams.blockDimZ      = 8;
        nodeParams.sharedMemBytes = 0;
        nodeParams.kernelParams   = args;
        nodeParams.extra          = nullptr;

        CUgraphNode node = nullptr;
        cuGraphAddKernelNode(&node, graph, deps.data(), deps.size(), &nodeParams);
        m_graphNode = node;
        return node;
    }

    CUgraphNode buildGraphNode(
        CUgraph, const std::vector<CUgraphNode>&,
        const SimDataBundle&, float) override { return nullptr; }

    void updateRuntimeParams(CUgraphExec, const SimDataBundle&, float) override {}

private:
    CUdeviceptr m_gpuParamsPtr      = 0;
    CUdeviceptr m_perChunkCounters  = 0;
    uint32_t    m_chunkIndex        = 0;
};

}
