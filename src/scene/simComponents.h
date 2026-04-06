#pragma once
#include "compute/contracts/simContracts.h"

namespace scene {

    // Вешается на Entity. Хранит ссылку на граф и слайс памяти в CudaParticlePool.
    // Слайс data.particles — владеющая ссылка: при destroyGraph caller возвращает его в пул.
    struct LagrangianSimulationComponent {
        uint32_t graphId = 0xFFFFFFFF; // 0xFFFFFFFF — не инициализировано
        compute::SimDataBundle data;   // слайс частиц + terrain хэндлы
        bool isGraphBaked = false;
    };

}
