#pragma once
#include "compute/graph/iSimNode.h"
#include "rhi/resources/gpuTexture.h"
#include <cuda.h>

namespace compute {

class CollisionNode : public iSimNode {
private:
    CUfunction m_kernel = nullptr;
    CudaManager* m_cuda = nullptr;

    // Настройки коллизии
    DirectX::XMFLOAT3 m_aabbMin = {0,0,0};
    DirectX::XMFLOAT3 m_aabbMax = {0,0,0};
    float m_heightScale = 300.0f;
    float m_bounce = 0.0f;
    float m_friction = 0.8f;
    uint32_t m_count = 0;

    // CUDA ресурсы для текстуры
    CUtexObject      m_texObject = 0;
    CUexternalMemory m_extMem    = nullptr;
    CUmipmappedArray m_mipArray  = nullptr;

    CUdeviceptr m_positions = 0;
    CUdeviceptr m_velocities = 0;

public:
    CollisionNode() : iSimNode("HeightmapCollision") {}

    ~CollisionNode() {
        if (m_texObject) cuTexObjectDestroy(m_texObject);
        if (m_mipArray) cuMipmappedArrayDestroy(m_mipArray);
        if (m_extMem) cuDestroyExternalMemory(m_extMem);
    }

    bool initialize(CudaManager* cuda) override {
        m_cuda = cuda;
        CUmodule m_module = cuda->loadFatbin("shaders/collision.ptx");
        if (!m_module) return false;
        m_kernel = cuda->getKernel(m_module, "collide_heightmap_kernel");
        return m_kernel != nullptr;
    }

    // Вызывается снаружи перед сборкой графа!
    bool setHeightmap(rhi::gpuTexture* texture) {
        if (!m_cuda || !texture || !texture->getSharedHandle()) return false;

        m_texObject = m_cuda->importDx12Texture(
            texture->getSharedHandle(),
            texture->getAllocationSize(),
            texture->getWidth(),
            texture->getHeight(),
            texture->getMipLevels(),
            texture->getFormat(),
            &m_extMem,
            &m_mipArray
        );
        return m_texObject != 0;
    }

    void setTerrainParams(DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max, float scale) {
        m_aabbMin = min; m_aabbMax = max; m_heightScale = scale;
    }

    CUgraphNode buildGraphNode(
        CUgraph graph,
        const std::vector<CUgraphNode>& deps,
        const SimDataBundle& bundle,
        float dt) override
    {
        m_count = bundle.particles.count;

        // НОВОЕ: Коллизии обрабатываются In-Place в буфере BACK (результат кинематики)
		uint32_t front = bundle.particles.frame % 2;
		uint32_t back = 1 - front; 
		m_positions = bundle.particles.positions[front];
		m_velocities = bundle.particles.velocities[front];

        void* args[] = {
            &m_positions,
            &m_velocities,
            &m_texObject,
            &m_count,
            &m_aabbMin,
            &m_aabbMax,
            &m_heightScale,
            &m_bounce,
            &m_friction
        };

        CUDA_KERNEL_NODE_PARAMS params = {};
        params.func         = m_kernel;
        params.gridDimX     = (m_count + 255) / 256;
        params.gridDimY     = 1; params.gridDimZ = 1;
        params.blockDimX    = 256;
        params.blockDimY    = 1; params.blockDimZ = 1;
        params.kernelParams = args;

        CUgraphNode node;
        cuGraphAddKernelNode(&node, graph, deps.data(), deps.size(), &params);
        m_graphNode = node;
        return node;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const SimDataBundle& bundle, float dt) override
    {
        if (!m_graphNode || !execGraph) return;

        // НОВОЕ: Коллизии обрабатываются In-Place в буфере BACK (результат кинематики)
		uint32_t front = bundle.particles.frame % 2;
		uint32_t back = 1 - front; 
		m_positions = bundle.particles.positions[front];
		m_velocities = bundle.particles.velocities[front];

        void* args[] = {
            &m_positions,
            &m_velocities,
            &m_texObject,
            &m_count,
            &m_aabbMin,
            &m_aabbMax,
            &m_heightScale,
            &m_bounce,
            &m_friction
        };

        CUDA_KERNEL_NODE_PARAMS updateParams = {};
        updateParams.func         = m_kernel;
        updateParams.gridDimX     = (m_count + 255) / 256;
        updateParams.gridDimY     = 1; updateParams.gridDimZ = 1;
        updateParams.blockDimX    = 256;
        updateParams.blockDimY    = 1; updateParams.blockDimZ = 1;
        updateParams.kernelParams = args;

        cuGraphExecKernelNodeSetParams(execGraph, m_graphNode, &updateParams);
    }
};

} // namespace compute