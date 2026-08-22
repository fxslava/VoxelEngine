#pragma once
#include "compute/contracts/simContracts.h"

namespace scene {
    struct LagrangianSimulationComponent {
        uint32_t graphId = 0xFFFFFFFF;
        compute::SimDataBundle data;
        bool isGraphBaked = false;
    };

}
