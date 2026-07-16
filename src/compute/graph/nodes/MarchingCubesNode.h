#pragma once
#include "compute/graph/iSimNode.h"
#include "compute/svo/mcContracts.h"
#include <cuda.h>
#include <vector>

namespace compute {

// Node that generates the mesh of a single 32×32×32 chunk via Marching Cubes.
// Used as a standalone node in a static CUgraph owned by MeshBuilder.
// The pattern matches VoxelizationNode: the main path is buildStandaloneNode(),
// buildGraphNode() returns nullptr (the node is not for the per-frame SimGraph).
class MarchingCubesNode : public iSimNode {
public:
    MarchingCubesNode() : iSimNode("MarchingCubes") {}

    // Initialization for standalone use (not via MeshBuilder).
    // MeshBuilder uses setKernelDirect() to inject an already-loaded kernel.
    bool initialize(CudaManager* cuda) override {
        CUmodule mod = cuda->loadFatbin("shaders/mc.ptx");
        if (!mod) return false;
        kernel = cuda->getKernel(mod, "mc_generate_kernel");
        return kernel != nullptr;
    }

    // Injects the pointer to the GPU element of the McChunkParams[N] array.
    // MeshBuilder calls this after cuMemcpyHtoD of the whole array.
    void setGpuParamsPtr(CUdeviceptr ptr) { m_gpuParamsPtr = ptr; }

    // Injects the GPU buffer of per-chunk counters (uint32_t[N], zeroed before the graph).
    void setPerChunkCounters(CUdeviceptr counters) { m_perChunkCounters = counters; }

    // Main entry point.
    // params — a CPU copy kept for storage (the kernel reads via m_gpuParamsPtr instead).
    // deps   — dependencies within the CUgraph (usually empty — all nodes are parallel).
    CUgraphNode buildStandaloneNode(
        CUgraph                         graph,
        const std::vector<CUgraphNode>& deps,
        uint32_t                        chunkIndex
    ) {
        m_chunkIndex = chunkIndex;

        // args: (const McChunkParams*, uint32_t*, uint32_t)
        void* args[] = {
            &m_gpuParamsPtr,      // CUdeviceptr — the kernel receives a pointer to the GPU element
            &m_perChunkCounters,  // CUdeviceptr — uint32_t[N] on the GPU
            &m_chunkIndex
        };

        CUDA_KERNEL_NODE_PARAMS nodeParams = {};
        nodeParams.func           = kernel;
        nodeParams.gridDimX       = 4;  // 4×4×4 blocks × 8³ threads = 32768 → covers 31³ cells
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

    // --- iSimNode interface (unused in the MC path) ---
    CUgraphNode buildGraphNode(
        CUgraph, const std::vector<CUgraphNode>&,
        const SimDataBundle&, float) override { return nullptr; }

    void updateRuntimeParams(CUgraphExec, const SimDataBundle&, float) override {}

private:
    CUdeviceptr m_gpuParamsPtr      = 0; // pointer to McChunkParams[i] in the GPU buffer
    CUdeviceptr m_perChunkCounters  = 0; // uint32_t[N] per-chunk atomicAdd counters
    uint32_t    m_chunkIndex        = 0;
};

} // namespace compute
