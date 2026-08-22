#pragma once
#include "compute/graph/iSimNode.h"
#include <cuda.h>

namespace compute {
class ExtractionNode : public iSimNode {
private:
    RenderPayload m_renderPayload;

    uint32_t    m_maxSimParticles   = 0;
    uint32_t    m_maxRenderParticles = 0;
    uint32_t    m_decimation        = 1;
    CUdeviceptr m_positionsBack     = 0;

public:
    ExtractionNode() : iSimNode("RenderExtraction") {}

    void setRenderPayload(const RenderPayload& payload) {
        m_renderPayload      = payload;
        m_maxRenderParticles = payload.maxRenderParticles;
        m_decimation         = payload.decimationFactor;
    }

    bool initialize(CudaManager* cuda) override {
        CUmodule m_module = cuda->loadFatbin("shaders/extract.ptx");
        if (!m_module) return false;
        kernel = cuda->getKernel(m_module, "extract_for_render_kernel");
        return kernel != nullptr;
    }

    CUgraphNode buildGraphNode(
        CUgraph graph,
        const std::vector<CUgraphNode>& deps,
        const SimDataBundle& bundle,
        float ) override
    {
        m_maxSimParticles = bundle.particles.count;

        uint32_t front  = bundle.particles.frame % 2;
        m_positionsBack = bundle.particles.positions[1 - front];

        CUDA_MEMSET_NODE_PARAMS memsetParams = {};
        memsetParams.dst         = m_renderPayload.renderCount;
        memsetParams.elementSize = sizeof(uint32_t);
        memsetParams.width       = 1;
        memsetParams.height      = 1;
        memsetParams.value       = 0;

        CUcontext currentCtx = nullptr;
        cuCtxGetCurrent(&currentCtx);

        CUgraphNode memsetNode;

        cuGraphAddMemsetNode(&memsetNode, graph, deps.data(), deps.size(), &memsetParams, currentCtx);

        void* args[] = {
            &m_positionsBack,
            (void*)&m_renderPayload.renderBuffer,
            (void*)&m_renderPayload.renderCount,
            &m_maxSimParticles,
            &m_maxRenderParticles,
            &m_decimation
        };

        CUDA_KERNEL_NODE_PARAMS kernelParams = {};
        kernelParams.func         = kernel;
        kernelParams.gridDimX     = (m_maxSimParticles + 255) / 256;
        kernelParams.gridDimY     = 1; kernelParams.gridDimZ = 1;
        kernelParams.blockDimX    = 256;
        kernelParams.blockDimY    = 1; kernelParams.blockDimZ = 1;
        kernelParams.kernelParams = args;

        CUgraphNode extractNode;
        cuGraphAddKernelNode(&extractNode, graph, &memsetNode, 1, &kernelParams);
        m_graphNode = extractNode;
        return extractNode;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float ) override
    {
        if (!m_graphNode || !execGraph) return;

        uint32_t front  = bundle.particles.frame % 2;
        m_positionsBack = bundle.particles.positions[1 - front];

        void* args[] = {
            &m_positionsBack,
            (void*)&m_renderPayload.renderBuffer,
            (void*)&m_renderPayload.renderCount,
            &m_maxSimParticles,
            &m_maxRenderParticles,
            &m_decimation
        };

        CUDA_KERNEL_NODE_PARAMS updateParams = {};
        updateParams.func         = kernel;
        updateParams.gridDimX     = (m_maxSimParticles + 255) / 256;
        updateParams.gridDimY     = 1; updateParams.gridDimZ = 1;
        updateParams.blockDimX    = 256;
        updateParams.blockDimY    = 1; updateParams.blockDimZ = 1;
        updateParams.kernelParams = args;

        cuGraphExecKernelNodeSetParams(execGraph, m_graphNode, &updateParams);
    }

    void setDecimation(uint32_t value) { m_decimation = (value > 0) ? value : 1; }
};

}
