#pragma once
#include "compute/graph/simGraph.h"
#include "rhi/resources/gpuBuffer.h"
#include <cuda.h>

namespace scene {

    // Вешается на Entity. Владеет DX12 памятью и её проекцией в CUDA.
    struct LagrangianSimulationComponent {
        compute::SimGraph graph;
        
        // Разделяемые буферы DX12
        rhi::gpuBuffer positionsBuffer;
        rhi::gpuBuffer velocitiesBuffer;
        
        // Хэндлы памяти для CUDA (нужно для освобождения ресурсов)
        CUexternalMemory extMemPositions = nullptr;
        CUexternalMemory extMemVelocities = nullptr;

        uint32_t maxParticles = 0;
        bool isGraphBaked = false;
    };

}