#pragma once
#include "compute/contracts/simContracts.h"

namespace scene {

    // Attached to an Entity. Holds a reference to the graph and a memory slice in CudaParticlePool.
    // The data.particles slice is an owning reference: on destroyGraph the caller returns it to the pool.
    struct LagrangianSimulationComponent {
        uint32_t graphId = 0xFFFFFFFF; // 0xFFFFFFFF — not initialized
        compute::SimDataBundle data;   // particle slice + terrain handles
        bool isGraphBaked = false;
    };

}
