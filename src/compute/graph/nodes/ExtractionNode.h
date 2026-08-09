#pragma once
#include "compute/graph/iSimNode.h"
#include <cuda.h>

namespace compute {

class ExtractionNode : public iSimNode {
private:
    RenderPayload m_renderPayload;

    // Keep the parameters as class members so their pointers stay stable for SetParams
    uint32_t    m_maxSimParticles   = 0;
    uint32_t    m_maxRenderParticles = 0;
    uint32_t    m_decimation        = 1;
    CUdeviceptr m_positionsBack     = 0; // back buffer: positions[1-frame%2]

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
        float /*dt*/) override
    {
        m_maxSimParticles = bundle.particles.count;

        uint32_t front  = bundle.particles.frame % 2;
        m_positionsBack = bundle.particles.positions[1 - front];

        // 1. Counter reset node (Memset)
        CUDA_MEMSET_NODE_PARAMS memsetParams = {};
        memsetParams.dst         = m_renderPayload.renderCount;
        memsetParams.elementSize = sizeof(uint32_t);
        memsetParams.width       = 1;
        memsetParams.height      = 1;
        memsetParams.value       = 0;

        // Get the active CUDA context for the current thread
        CUcontext currentCtx = nullptr;
        cuCtxGetCurrent(&currentCtx);

        CUgraphNode memsetNode;
        // Pass currentCtx as the sixth argument!
        cuGraphAddMemsetNode(&memsetNode, graph, deps.data(), deps.size(), &memsetParams, currentCtx);

        // 2. Extraction kernel node (depends on the memset)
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

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float /*dt*/) override
    {
        if (!m_graphNode || !execGraph) return;

        // frame has already been incremented — back = 1-frame%2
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

    // Method for dynamically changing render quality
    void setDecimation(uint32_t value) { m_decimation = (value > 0) ? value : 1; }
};

} // namespace compute
