#pragma once
#include "compute/graph/iSimNode.h"
#include <cuda.h>

namespace compute {

class KinematicsNode : public iSimNode {
private:
    float3 m_gravity = {0.0f, -9.81f, 0.0f};
    uint32_t m_maxParticles = 0;
    float m_currentDt = 0.016f;

public:
    KinematicsNode() : iSimNode("Kinematics") {}

    void setGravity(float3 g) { m_gravity = g; }

    bool initialize(CudaManager* cuda) override {
        CUmodule m_module = cuda->loadFatbin("shaders/kinematics.ptx");
        if (!m_module) return false;
        
        kernel = cuda->getKernel(m_module, "integrate_kinematics_kernel");
        return kernel != nullptr;
    }

    CUgraphNode buildGraphNode(
        CUgraph graph, 
        const std::vector<CUgraphNode>& deps, 
        const ParticleSoA& particles, 
        const EnvironmentPayload& env,
        float dt) override 
    {
        m_maxParticles = particles.maxParticles;
        m_currentDt = dt;

        void* args[] = {
            (void*)&particles.positions,
            (void*)&particles.velocities,
            &m_maxParticles,
            &m_currentDt,
            &m_gravity
        };

        CUDA_KERNEL_NODE_PARAMS params = {};
        params.func = kernel;
        params.gridDimX = (m_maxParticles + 255) / 256;
        params.gridDimY = 1; params.gridDimZ = 1;
        params.blockDimX = 256;
        params.blockDimY = 1; params.blockDimZ = 1;
        params.kernelParams = args;

        CUgraphNode node;
        cuGraphAddKernelNode(&node, graph, deps.data(), deps.size(), &params);
        
        m_graphNode = node;
        return node;
    }

    void updateRuntimeParams(CUgraphExec execGraph, const ParticleSoA& particles, const EnvironmentPayload& env, float dt) override 
    {
        if (!m_graphNode || !execGraph) return;

        m_currentDt = dt;

        void* args[] = {
            (void*)&particles.positions,
            (void*)&particles.velocities,
            &m_maxParticles,
            &m_currentDt,
            &m_gravity
        };

        CUDA_KERNEL_NODE_PARAMS updateParams = {};
        updateParams.func = kernel;
        updateParams.gridDimX = (m_maxParticles + 255) / 256;
        updateParams.gridDimY = 1; updateParams.gridDimZ = 1;
        updateParams.blockDimX = 256;
        updateParams.blockDimY = 1; updateParams.blockDimZ = 1;
        updateParams.kernelParams = args;

        cuGraphExecKernelNodeSetParams(execGraph, m_graphNode, &updateParams);
    }
};

} // namespace compute